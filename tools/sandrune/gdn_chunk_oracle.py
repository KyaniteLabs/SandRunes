#!/usr/bin/env python3
"""
Moonshot FlashKDA-inspired Chunk-16 Gated Delta Net (GDN / KDA)
Mixed-Precision & Replay Numerical Oracle (CPU-only).

Matches Sandrune's exact tensor convention and edge semantics from:
  ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp

Conventions:
  - State matrix S has shape (S_V, S_V): key row r in [0, S_V), value col c in [0, S_V).
  - Inputs q, k, v have shape (n_tokens, S_V); beta has shape (n_tokens,).
  - Input g is pre-exp log-decay:
      KDA == 0: shape (n_tokens,), scalar log-decay broadcast across key rows.
      KDA == 1: shape (n_tokens, S_V), per-key-channel vector log-decay.
  - Sequential recurrence per token t:
      g_exp     = exp(g[t])
      kv        = (g_exp * k[t]) @ S
      delta     = (v[t] - kv) * beta[t]
      S_new     = diag(g_exp) @ S + outer(k[t], delta)
      attn[t]   = (q[t] @ S_new) * scale
  - Chunked WY / triangular-solve reformulation (C in {8, 16}):
      Uses prefix-difference G_t - G_s <= 0 so exp(G_t - G_s) in [0, 1] never
      overflows on t >= s. For C = 16 (and chunk length L > 8), the L x L
      unit-lower-triangular solve is explicitly decomposed into two <= 8x8
      diagonal block forward substitutions plus one <= 8x8 off-diagonal block
      matrix multiply, matching AGX 0x6f 8x8x8 cooperative-matrix tiling.

Usage:
  uv run --no-project --with numpy python3 tools/sandrune/gdn_chunk_oracle.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_RECEIPT_PATH = Path(__file__).resolve().parent / "receipts" / "gdn_chunk_oracle_receipt.json"

VALID_REGIMES = (
    "fp64_chunk",
    "fp32_chunk",
    "agx_0x6f_hybrid",
    "naive_fp16",
    "naive_reciprocal",
)

DECAY_RANGES: dict[str, tuple[float, float]] = {
    "normal": (-0.5, -0.01),
    "weak": (-1e-4, 0.0),
    "extreme": (-20.0, -2.0),
}


@dataclass
class GDNOutputs:
    """Outputs matching gated_delta_net.comp attention, state, and snapshot slots."""

    attn_out: np.ndarray          # (n_tokens, S_V)
    final_state: np.ndarray       # (S_V, S_V) state after all main tokens
    post_replay_state: np.ndarray # (S_V, S_V) state after replay tokens (or s0)
    state_out: np.ndarray         # (S_V, S_V) matches K==1 output slot semantics
    snapshots: np.ndarray         # (K, S_V, S_V) snapshot ring buffer
    written_slots: np.ndarray     # (K,) bool mask of slots written by execution


@dataclass
class GDNInputs:
    """Single-sequence, single-head GDN/KDA workload."""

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


def _as_dtype(arr: np.ndarray | None, dtype: np.dtype[Any]) -> np.ndarray | None:
    if arr is None:
        return None
    return np.asarray(arr, dtype=dtype)


def _expand_g(g: np.ndarray, kda: int, sv: int) -> np.ndarray:
    """Normalize log-decay g to shape (n_tokens, sv) or (n_tokens, 1) when scalar."""
    if kda == 0:
        if g.ndim == 1:
            return g[:, None]
        return g
    if g.ndim != 2 or g.shape[1] != sv:
        raise ValueError(f"Expected KDA=1 g shape (T, {sv}), got {g.shape}")
    return g


def _init_snapshots(
    K: int,
    sv: int,
    dtype: np.dtype[Any],
    initial_snapshots: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if initial_snapshots is not None:
        snaps = np.array(initial_snapshots, dtype=dtype, copy=True)
        if snaps.shape != (K, sv, sv):
            raise ValueError(f"initial_snapshots shape {snaps.shape} != ({K}, {sv}, {sv})")
    else:
        snaps = np.zeros((K, sv, sv), dtype=dtype)
    written = np.zeros((K,), dtype=bool)
    return snaps, written


def gdn_sequential_ref(
    inp: GDNInputs,
    dtype: Any = np.float64,
) -> GDNOutputs:
    """
    Exact token-by-token sequential GDN/KDA baseline matching gated_delta_net.comp.

    Supports FP64, FP32, and FP16 accumulation, KDA in {0, 1}, nonzero s0,
    replay tokens (with n_rep clamped to [0, n_pend] and keep flag), and K >= 1
    snapshot ring slots.
    """
    dt = np.dtype(dtype)
    n_tokens, sv = inp.q.shape
    scale = dt.type(inp.scale)

    q = np.asarray(inp.q, dtype=dt)
    k = np.asarray(inp.k, dtype=dt)
    v = np.asarray(inp.v, dtype=dt)
    g = np.asarray(inp.g, dtype=dt)
    beta = np.asarray(inp.beta, dtype=dt)
    S = np.array(inp.s0, dtype=dt, copy=True)

    snaps, written = _init_snapshots(inp.K, sv, dt, inp.initial_snapshots)
    has_replay = any(buf is not None for buf in (inp.pk, inp.pv, inp.pg, inp.p_beta)) or (int(inp.n_pend) > 0)
    n_r = min(max(int(inp.n_rep), 0), int(inp.n_pend)) if has_replay else 0

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if has_replay and n_r > 0:
            if inp.pk is None or inp.pv is None or inp.pg is None or inp.p_beta is None:
                raise RuntimeError("Pending replay tensors (pk, pv, pg, p_beta) must not be None when n_r > 0")
            pk = np.asarray(inp.pk, dtype=dt)
            pv = np.asarray(inp.pv, dtype=dt)
            pg = np.asarray(inp.pg, dtype=dt)
            p_beta = np.asarray(inp.p_beta, dtype=dt)
            for t in range(n_r):
                g_exp = np.exp(pg[t]) if inp.kda != 0 else np.exp(pg[t])
                if inp.kda == 0:
                    S_dec = S * g_exp
                else:
                    S_dec = S * g_exp[:, None]
                kv = pk[t] @ S_dec
                delta = (pv[t] - kv) * p_beta[t]
                S = S_dec + np.outer(pk[t], delta)

        post_replay_state = S.copy()
        if has_replay and inp.keep:
            snaps[0] = post_replay_state
            written[0] = True

        attn_out = np.empty((n_tokens, sv), dtype=dt)
        for t in range(n_tokens):
            g_exp = np.exp(g[t])
            if inp.kda == 0:
                S_dec = S * g_exp
            else:
                S_dec = S * g_exp[:, None]
            kv = k[t] @ S_dec
            delta = (v[t] - kv) * beta[t]
            S = S_dec + np.outer(k[t], delta)
            attn_out[t] = (q[t] @ S) * scale

            if inp.K > 1:
                target_slot = n_tokens - 1 - t
                if 0 <= target_slot < inp.K:
                    snaps[target_slot] = S.copy()
                    written[target_slot] = True

        final_state = S.copy()
        if inp.K == 1:
            if has_replay and inp.keep:
                state_out = post_replay_state.copy()
            else:
                state_out = final_state.copy()
            snaps[0] = state_out
            written[0] = True
        else:
            state_out = snaps[0].copy() if written[0] else final_state.copy()

    return GDNOutputs(
        attn_out=attn_out,
        final_state=final_state,
        post_replay_state=post_replay_state,
        state_out=state_out,
        snapshots=snaps,
        written_slots=written,
    )


def _gemm(A: np.ndarray, B: np.ndarray, regime: str) -> np.ndarray:
    """Execute matrix multiplication with regime-accurate operand & accumulation types."""
    if regime == "fp64_chunk":
        return np.matmul(A.astype(np.float64, copy=False), B.astype(np.float64, copy=False))
    if regime in ("fp32_chunk", "naive_reciprocal"):
        return np.matmul(A.astype(np.float32, copy=False), B.astype(np.float32, copy=False))
    if regime == "agx_0x6f_hybrid":
        a16 = A.astype(np.float16).astype(np.float32)
        b16 = B.astype(np.float16).astype(np.float32)
        return np.matmul(a16, b16)
    if regime == "naive_fp16":
        a16 = A.astype(np.float16)
        b16 = B.astype(np.float16)
        return np.matmul(a16, b16).astype(np.float16)
    raise ValueError(f"Unknown regime: {regime}")


def _forward_sub_unit_lower(A: np.ndarray, rhs: np.ndarray, solve_dtype: np.dtype[Any]) -> np.ndarray:
    """
    Solve A @ U = rhs for unit-lower-triangular A of shape (m, m) (m <= 8).
    """
    m = A.shape[0]
    U = np.empty_like(rhs, dtype=solve_dtype)
    A_cast = A.astype(solve_dtype, copy=False)
    rhs_cast = rhs.astype(solve_dtype, copy=False)
    for i in range(m):
        acc = rhs_cast[i].copy()
        if i > 0:
            acc = acc - np.matmul(A_cast[i, :i], U[:i])
        U[i] = acc
    return U


def _solve_triangular_chunk(
    A: np.ndarray,
    rhs: np.ndarray,
    chunk_size: int,
    regime: str,
) -> np.ndarray:
    """
    Solve unit-lower-triangular system A @ U = rhs for chunk length L <= chunk_size.

    For chunk_size == 16 and L > 8, explicitly decomposes the L x L system into:
      1. First 8x8 diagonal block forward substitution: A_00 U_0 = rhs_0
      2. Off-diagonal block GEMM: rhs_1' = rhs_1 - A_10 @ U_0  (8x8xS_V tiled)
      3. Second (L-8)x(L-8) diagonal block forward substitution: A_11 U_1 = rhs_1'
    """
    L = A.shape[0]
    if regime == "fp64_chunk":
        solve_dt = np.dtype(np.float64)
    elif regime in ("fp32_chunk", "agx_0x6f_hybrid", "naive_reciprocal"):
        solve_dt = np.dtype(np.float32)
    elif regime == "naive_fp16":
        solve_dt = np.dtype(np.float16)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    if chunk_size == 8 or L <= 8:
        return _forward_sub_unit_lower(A, rhs, solve_dt)

    if chunk_size != 16 or L > 16:
        raise ValueError(f"Unsupported chunk_size={chunk_size}, L={L}")

    U0 = _forward_sub_unit_lower(A[:8, :8], rhs[:8], solve_dt)
    off_diag = _gemm(A[8:, :8], U0, regime).astype(solve_dt, copy=False)
    rhs1_adj = rhs[8:].astype(solve_dt, copy=False) - off_diag
    U1 = _forward_sub_unit_lower(A[8:, 8:], rhs1_adj, solve_dt)
    return np.concatenate([U0, U1], axis=0)


def _regime_dtypes(regime: str) -> tuple[np.dtype[Any], np.dtype[Any]]:
    """Return (operand_dtype, accum_state_dtype) for a precision regime."""
    if regime == "fp64_chunk":
        return np.dtype(np.float64), np.dtype(np.float64)
    if regime in ("fp32_chunk", "naive_reciprocal"):
        return np.dtype(np.float32), np.dtype(np.float32)
    if regime == "agx_0x6f_hybrid":
        return np.dtype(np.float16), np.dtype(np.float32)
    if regime == "naive_fp16":
        return np.dtype(np.float16), np.dtype(np.float16)
    raise ValueError(f"Unknown regime: {regime}")


def _compute_intra_decays_kda0(
    G: np.ndarray,
    L: int,
    regime: str,
    state_dt: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute intra-chunk causal decay matrices for KDA == 0 (scalar log-decay).

    Returns:
      decay_causal: (L, L) lower-triangular (t >= s) exp(G_t - G_s)
      decay_strict: (L, L) strictly lower-triangular (t > s) exp(G_t - G_s)
      d_start:      (L, 1) exp(G_t)
      d_end:        (L, 1) exp(G_{L-1} - G_s)
    """
    G1 = G[:, 0]
    tril_0 = np.tril(np.ones((L, L), dtype=bool), k=0)
    tril_m1 = np.tril(np.ones((L, L), dtype=bool), k=-1)

    if regime == "naive_reciprocal":
        exp_G = np.exp(G1)
        inv_exp_G = np.exp(-G1)
        raw = exp_G[:, None] * inv_exp_G[None, :]
        decay_causal = np.where(tril_0, raw, state_dt.type(0.0)).astype(state_dt)
        decay_strict = np.where(tril_m1, raw, state_dt.type(0.0)).astype(state_dt)
        d_start = exp_G[:, None].astype(state_dt)
        d_end = (exp_G[L - 1] * inv_exp_G)[:, None].astype(state_dt)
        return decay_causal, decay_strict, d_start, d_end

    diff = G1[:, None] - G1[None, :]
    neg_inf = state_dt.type(-np.inf)
    decay_causal = np.exp(np.where(tril_0, diff, neg_inf)).astype(state_dt)
    decay_strict = np.exp(np.where(tril_m1, diff, neg_inf)).astype(state_dt)
    d_start = np.exp(G1)[:, None].astype(state_dt)
    d_end = np.exp(G1[L - 1] - G1)[:, None].astype(state_dt)
    return decay_causal, decay_strict, d_start, d_end


def _compute_gram_kda1(
    q_c: np.ndarray | None,
    k_c: np.ndarray,
    G: np.ndarray,
    L: int,
    regime: str,
    op_dt: np.dtype[Any],
    state_dt: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """
    Compute intra-chunk Gram matrices M_raw (t > s) and C_QK (t >= s) plus
    inter-chunk decays d_start (L, S_V) and d_end (L, S_V) for KDA == 1.
    """
    tril_0 = np.tril(np.ones((L, L), dtype=bool), k=0)
    tril_m1 = np.tril(np.ones((L, L), dtype=bool), k=-1)

    if regime == "naive_reciprocal":
        exp_G = np.exp(G)
        inv_exp_G = np.exp(-G)
        decay_3d_0 = np.where(
            tril_0[:, :, None],
            exp_G[:, None, :] * inv_exp_G[None, :, :],
            state_dt.type(0.0),
        ).astype(state_dt)
        decay_3d_m1 = np.where(
            tril_m1[:, :, None],
            decay_3d_0,
            state_dt.type(0.0),
        ).astype(state_dt)
        d_start = exp_G.astype(state_dt)
        d_end = (exp_G[L - 1][None, :] * inv_exp_G).astype(state_dt)
    else:
        diff = G[:, None, :] - G[None, :, :]
        neg_inf = state_dt.type(-np.inf)
        decay_3d_0 = np.exp(np.where(tril_0[:, :, None], diff, neg_inf)).astype(state_dt)
        decay_3d_m1 = np.exp(np.where(tril_m1[:, :, None], diff, neg_inf)).astype(state_dt)
        d_start = np.exp(G).astype(state_dt)
        d_end = np.exp(G[L - 1][None, :] - G).astype(state_dt)

    if regime == "agx_0x6f_hybrid":
        k_op = k_c.astype(op_dt).astype(state_dt)
        k_w = (k_op[:, None, :] * decay_3d_m1).astype(op_dt).astype(state_dt)
        M_raw = np.sum(k_w * k_op[None, :, :], axis=-1, dtype=state_dt)
        if q_c is not None:
            q_op = q_c.astype(op_dt).astype(state_dt)
            q_w = (q_op[:, None, :] * decay_3d_0).astype(op_dt).astype(state_dt)
            C_QK = np.sum(q_w * k_op[None, :, :], axis=-1, dtype=state_dt)
        else:
            C_QK = None
    elif regime == "naive_fp16":
        k_op = k_c.astype(np.float16)
        k_w = (k_op[:, None, :] * decay_3d_m1.astype(np.float16)).astype(np.float16)
        M_raw = np.sum(k_w * k_op[None, :, :], axis=-1, dtype=np.float16)
        if q_c is not None:
            q_op = q_c.astype(np.float16)
            q_w = (q_op[:, None, :] * decay_3d_0.astype(np.float16)).astype(np.float16)
            C_QK = np.sum(q_w * k_op[None, :, :], axis=-1, dtype=np.float16)
        else:
            C_QK = None
    else:
        k_op = k_c.astype(state_dt, copy=False)
        M_raw = np.sum((k_op[:, None, :] * decay_3d_m1) * k_op[None, :, :], axis=-1, dtype=state_dt)
        if q_c is not None:
            q_op = q_c.astype(state_dt, copy=False)
            C_QK = np.sum((q_op[:, None, :] * decay_3d_0) * k_op[None, :, :], axis=-1, dtype=state_dt)
        else:
            C_QK = None

    return M_raw, C_QK, d_start, d_end


def _run_chunk_sequence(
    q: np.ndarray | None,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    S: np.ndarray,
    scale: float,
    kda: int,
    chunk_size: int,
    regime: str,
    emit_output: bool,
    snaps: np.ndarray | None = None,
    written: np.ndarray | None = None,
    total_main_tokens: int = 0,
    K: int = 1,
) -> tuple[np.ndarray | None, np.ndarray]:
    """
    Execute chunked WY recurrence across a sequence of tokens (used for both
    replay tokens with emit_output=False and main tokens with emit_output=True).
    """
    n_tokens, sv = k.shape
    op_dt, state_dt = _regime_dtypes(regime)

    g_exp_dim = _expand_g(g, kda, sv)
    # In agx_0x6f_hybrid, g and S remain in float32 while q, k, v, beta are quantized to float16
    q_in = q.astype(op_dt, copy=False) if (q is not None and emit_output) else None
    k_in = k.astype(op_dt, copy=False)
    v_in = v.astype(op_dt, copy=False)
    beta_in = beta.astype(op_dt, copy=False)
    g_in = g_exp_dim.astype(state_dt, copy=False)
    S_cur = S.astype(state_dt, copy=True)

    attn_out = np.empty((n_tokens, sv), dtype=state_dt) if emit_output else None
    eye_full = np.eye(chunk_size, dtype=state_dt)

    for t0 in range(0, n_tokens, chunk_size):
        L = min(chunk_size, n_tokens - t0)
        k_c = k_in[t0 : t0 + L]
        v_c = v_in[t0 : t0 + L]
        beta_c = beta_in[t0 : t0 + L]
        g_c = g_in[t0 : t0 + L]
        q_c = q_in[t0 : t0 + L] if q_in is not None else None

        # Cumulative log-decay inside chunk in state_dt
        G = np.cumsum(g_c, axis=0, dtype=state_dt)

        if kda == 0:
            decay_causal, decay_strict, d_start, d_end = _compute_intra_decays_kda0(
                G, L, regime, state_dt
            )
            KKT = _gemm(k_c, k_c.T, regime).astype(state_dt, copy=False)
            M_raw = decay_strict * KKT
            if q_c is not None:
                QKT = _gemm(q_c, k_c.T, regime).astype(state_dt, copy=False)
                C_QK = decay_causal * QKT
            else:
                C_QK = None
        else:
            M_raw, C_QK, d_start, d_end = _compute_gram_kda1(
                q_c, k_c, G, L, regime, op_dt, state_dt
            )

        beta_state = beta_c.astype(state_dt, copy=False)
        A = eye_full[:L, :L] + beta_state[:, None] * M_raw

        # State projection: P_state = (k_c * exp(G)) @ S_cur
        K_start = k_c.astype(state_dt, copy=False) * d_start
        P_state = _gemm(K_start, S_cur, regime).astype(state_dt, copy=False)
        W_rhs = beta_state[:, None] * (v_c.astype(state_dt, copy=False) - P_state)

        # Solve A @ U = W_rhs via C=8 or C=16 (8x8 + 8x8 off-diag GEMM + 8x8)
        U = _solve_triangular_chunk(A, W_rhs, chunk_size, regime)

        if emit_output and q_c is not None and C_QK is not None and attn_out is not None:
            Q_decay = q_c.astype(state_dt, copy=False) * d_start
            state_attn = _gemm(Q_decay, S_cur, regime).astype(state_dt, copy=False)
            intra_attn = _gemm(C_QK, U, regime).astype(state_dt, copy=False)
            attn_out[t0 : t0 + L] = (state_attn + intra_attn) * state_dt.type(scale)

        # End-of-chunk state update
        d_chunk = np.exp(G[L - 1]).astype(state_dt, copy=False)
        K_end = k_c.astype(state_dt, copy=False) * d_end
        if kda == 0:
            S_dec = S_cur * d_chunk[0]
        else:
            S_dec = S_cur * d_chunk[:, None]
        S_next = S_dec + _gemm(K_end.T, U, regime).astype(state_dt, copy=False)

        # Snapshot extraction for K > 1 when trailing slots overlap this chunk
        if emit_output and K > 1 and snaps is not None and written is not None:
            for tau in range(L):
                t_global = t0 + tau
                target_slot = total_main_tokens - 1 - t_global
                if 0 <= target_slot < K:
                    if tau == L - 1:
                        snaps[target_slot] = S_next.copy()
                    else:
                        if regime == "naive_reciprocal":
                            if kda == 0:
                                exp_G_tau = np.exp(G[tau, 0])
                                d_to_tau = (exp_G_tau * np.exp(-G[: tau + 1, 0]))[:, None]
                                S_tau_dec = S_cur * exp_G_tau
                            else:
                                exp_G_tau = np.exp(G[tau])
                                d_to_tau = exp_G_tau[None, :] * np.exp(-G[: tau + 1])
                                S_tau_dec = S_cur * exp_G_tau[:, None]
                        else:
                            if kda == 0:
                                d_to_tau = np.exp(G[tau, 0] - G[: tau + 1, 0])[:, None]
                                S_tau_dec = S_cur * np.exp(G[tau, 0])
                            else:
                                d_to_tau = np.exp(G[tau][None, :] - G[: tau + 1])
                                S_tau_dec = S_cur * np.exp(G[tau])[:, None]
                        K_to_tau = k_c[: tau + 1].astype(state_dt, copy=False) * d_to_tau.astype(state_dt)
                        snaps[target_slot] = S_tau_dec + _gemm(K_to_tau.T, U[: tau + 1], regime).astype(
                            state_dt, copy=False
                        )
                    written[target_slot] = True

        S_cur = S_next

    return attn_out, S_cur


def gdn_chunked(
    inp: GDNInputs,
    chunk_size: int = 16,
    regime: str = "fp64_chunk",
) -> GDNOutputs:
    """
    Chunked WY / triangular-solve GDN/KDA oracle supporting C in {8, 16},
    KDA in {0, 1}, replay + keep, partial tails, nonzero s0, and K >= 1 snapshots.
    """
    if chunk_size not in (8, 16):
        raise ValueError(f"chunk_size must be 8 or 16, got {chunk_size}")
    if regime not in VALID_REGIMES:
        raise ValueError(f"Invalid regime '{regime}', expected one of {VALID_REGIMES}")

    n_tokens, sv = inp.q.shape
    op_dt, state_dt = _regime_dtypes(regime)
    snaps, written = _init_snapshots(inp.K, sv, state_dt, inp.initial_snapshots)

    # Initial state quantization matches regime rules:
    # agx_0x6f_hybrid keeps S in fp32; naive_fp16 keeps S in fp16.
    S = np.array(inp.s0, dtype=state_dt, copy=True)

    has_replay = any(buf is not None for buf in (inp.pk, inp.pv, inp.pg, inp.p_beta)) or (int(inp.n_pend) > 0)
    n_r = min(max(int(inp.n_rep), 0), int(inp.n_pend)) if has_replay else 0

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if has_replay and n_r > 0:
            if inp.pk is None or inp.pv is None or inp.pg is None or inp.p_beta is None:
                raise RuntimeError("Pending replay tensors (pk, pv, pg, p_beta) must not be None when n_r > 0")
            _, S = _run_chunk_sequence(
                q=None,
                k=inp.pk[:n_r],
                v=inp.pv[:n_r],
                g=inp.pg[:n_r],
                beta=inp.p_beta[:n_r],
                S=S,
                scale=inp.scale,
                kda=inp.kda,
                chunk_size=chunk_size,
                regime=regime,
                emit_output=False,
            )

        post_replay_state = S.copy()
        if has_replay and inp.keep:
            snaps[0] = post_replay_state
            written[0] = True

        if n_tokens > 0:
            attn_out, S = _run_chunk_sequence(
                q=inp.q,
                k=inp.k,
                v=inp.v,
                g=inp.g,
                beta=inp.beta,
                S=S,
                scale=inp.scale,
                kda=inp.kda,
                chunk_size=chunk_size,
                regime=regime,
                emit_output=True,
                snaps=snaps,
                written=written,
                total_main_tokens=n_tokens,
                K=inp.K,
            )
            if attn_out is None:
                raise RuntimeError("_run_chunk_sequence returned None attn_out with emit_output=True")
        else:
            attn_out = np.empty((0, sv), dtype=state_dt)

        final_state = S.copy()
        if inp.K == 1:
            if has_replay and inp.keep:
                state_out = post_replay_state.copy()
            else:
                state_out = final_state.copy()
            snaps[0] = state_out
            written[0] = True
        else:
            state_out = snaps[0].copy() if written[0] else final_state.copy()

    return GDNOutputs(
        attn_out=attn_out,
        final_state=final_state,
        post_replay_state=post_replay_state,
        state_out=state_out,
        snapshots=snaps,
        written_slots=written,
    )


def make_synthetic_inputs(
    n_tokens: int,
    sv: int = 128,
    kda: int = 0,
    decay_regime: str = "normal",
    seed: int = 42,
    nonzero_s0: bool = False,
    K: int = 1,
    n_pend: int = 0,
    n_rep: int = 0,
    keep: bool = False,
    correlated: bool = False,
    v_range: tuple[float, float] = (-1.0, 1.0),
) -> GDNInputs:
    """Generate realistic L2-normalized q/k GDN/KDA inputs matching ggml conventions."""
    if decay_regime not in DECAY_RANGES:
        raise ValueError(f"Unknown decay_regime={decay_regime}")

    rng = np.random.default_rng(seed)
    g_lo, g_hi = DECAY_RANGES[decay_regime]

    def _norm_vec(shape: tuple[int, ...]) -> np.ndarray:
        x = rng.standard_normal(shape, dtype=np.float64)
        norms = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-12)
        return x / norms

    q = _norm_vec((n_tokens, sv))
    if correlated:
        # Identical unit keys stress cancellation in triangular solve (mirrors test-backend-ops)
        k = np.zeros((n_tokens, sv), dtype=np.float64)
        k[:, 0] = 1.0
        g_shape = (n_tokens, sv) if kda != 0 else (n_tokens,)
        g = rng.uniform(-1e-4, 0.0, size=g_shape)
        beta = np.full((n_tokens,), 0.9, dtype=np.float64)
    else:
        k = _norm_vec((n_tokens, sv))
        g_shape = (n_tokens, sv) if kda != 0 else (n_tokens,)
        g = rng.uniform(g_lo, g_hi, size=g_shape)
        beta = rng.uniform(0.05, 0.95, size=(n_tokens,))

    v_lo, v_hi = v_range
    v = rng.uniform(v_lo, v_hi, size=(n_tokens, sv))
    s0 = rng.normal(0.0, 1.0 / math.sqrt(sv), size=(sv, sv)) if nonzero_s0 else np.zeros((sv, sv), dtype=np.float64)
    scale = 1.0 / math.sqrt(sv)

    pk = pv = pg = p_beta = None
    if n_pend > 0:
        pk = _norm_vec((n_pend, sv))
        pv = rng.uniform(v_lo, v_hi, size=(n_pend, sv))
        pg_shape = (n_pend, sv) if kda != 0 else (n_pend,)
        pg = rng.uniform(g_lo, g_hi, size=pg_shape)
        p_beta = rng.uniform(0.05, 0.95, size=(n_pend,))

    return GDNInputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        s0=s0,
        scale=scale,
        kda=kda,
        K=K,
        pk=pk,
        pv=pv,
        pg=pg,
        p_beta=p_beta,
        n_rep=n_rep,
        n_pend=n_pend,
        keep=keep,
    )


def _safe_json_float(x: float) -> float | None:
    if math.isfinite(x):
        return float(x)
    return None


def compute_error_metrics(got: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    """Compute exact finiteness, max/mean abs & rel errors, and NMSE against ref."""
    got64 = np.asarray(got, dtype=np.float64)
    ref64 = np.asarray(ref, dtype=np.float64)

    nan_count = int(np.isnan(got64).sum())
    inf_count = int(np.isinf(got64).sum())
    all_finite = (nan_count == 0) and (inf_count == 0)

    if got64.size == 0:
        return {
            "all_finite": True,
            "nan_count": 0,
            "inf_count": 0,
            "max_abs_err": 0.0,
            "mean_abs_err": 0.0,
            "max_rel_err": 0.0,
            "mean_rel_err": 0.0,
            "nmse": 0.0,
        }

    if not all_finite:
        return {
            "all_finite": False,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "max_abs_err": None,
            "mean_abs_err": None,
            "max_rel_err": None,
            "mean_rel_err": None,
            "nmse": None,
        }

    diff = np.abs(got64 - ref64)
    denom = np.maximum(np.abs(ref64), 1e-3)
    rel = diff / denom
    ref_sq = float(np.sum(ref64 * ref64))
    err_sq = float(np.sum((got64 - ref64) ** 2))
    nmse = err_sq / max(ref_sq, 1e-30)

    return {
        "all_finite": True,
        "nan_count": 0,
        "inf_count": 0,
        "max_abs_err": _safe_json_float(float(np.max(diff))),
        "mean_abs_err": _safe_json_float(float(np.mean(diff))),
        "max_rel_err": _safe_json_float(float(np.max(rel))),
        "mean_rel_err": _safe_json_float(float(np.mean(rel))),
        "nmse": _safe_json_float(nmse),
    }


def _merge_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate error metrics across a sweep slice."""
    total = len(records)
    finite_recs = [r for r in records if r["all_finite"]]
    nan_total = sum(r["nan_count"] for r in records)
    inf_total = sum(r["inf_count"] for r in records)
    all_finite = len(finite_recs) == total

    if not finite_recs:
        return {
            "cases": total,
            "finite_cases": 0,
            "finite_rate": 0.0,
            "all_finite": False,
            "nan_count": nan_total,
            "inf_count": inf_total,
            "max_abs_err": None,
            "mean_abs_err": None,
            "max_rel_err": None,
            "mean_rel_err": None,
            "max_nmse": None,
            "pass_1e3": 0.0,
            "pass_5e3": 0.0,
        }

    max_abs = max(r["max_abs_err"] for r in finite_recs)
    mean_abs = sum(r["mean_abs_err"] for r in finite_recs) / len(finite_recs)
    max_rel = max(r["max_rel_err"] for r in finite_recs)
    mean_rel = sum(r["mean_rel_err"] for r in finite_recs) / len(finite_recs)
    max_nmse = max(r["nmse"] for r in finite_recs)

    pass_1e3 = sum(1 for r in finite_recs if r["max_abs_err"] <= 1e-3) / total
    pass_5e3 = sum(1 for r in finite_recs if r["max_abs_err"] <= 5e-3) / total

    return {
        "cases": total,
        "finite_cases": len(finite_recs),
        "finite_rate": len(finite_recs) / total,
        "all_finite": all_finite,
        "nan_count": nan_total,
        "inf_count": inf_total,
        "max_abs_err": max_abs if all_finite else None,
        "mean_abs_err": mean_abs if all_finite else None,
        "max_rel_err": max_rel if all_finite else None,
        "mean_rel_err": mean_rel if all_finite else None,
        "max_nmse": max_nmse if all_finite else None,
        "pass_1e3": pass_1e3,
        "pass_5e3": pass_5e3,
    }


def _evaluate_verdict(
    regime: str,
    attn_summary: dict[str, Any],
    state_summary: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Return (PASS|KILL, rationale) checking both attn_out and state/snapshots."""
    if not attn_summary["all_finite"]:
        return "KILL", f"attn non-finite (nan={attn_summary['nan_count']}, inf={attn_summary['inf_count']})"
    if state_summary is not None and not state_summary["all_finite"]:
        return "KILL", f"state non-finite (nan={state_summary['nan_count']}, inf={state_summary['inf_count']})"

    attn_max = attn_summary["max_abs_err"]
    state_max = state_summary["max_abs_err"] if state_summary is not None else 0.0
    worst_max = max(attn_max, state_max)

    if regime == "fp64_chunk":
        if worst_max < 1e-12:
            return "PASS", f"attn={attn_max:.2e}, state={state_max:.2e} (<1e-12)"
        return "KILL", f"worst_max={worst_max:.2e} >= 1e-12"
    if regime in ("fp32_chunk", "naive_reciprocal"):
        if worst_max <= 1e-3:
            return "PASS", f"attn={attn_max:.2e}, state={state_max:.2e} (<=1e-3)"
        return "KILL", f"worst_max={worst_max:.2e} > 1e-3"
    if regime in ("agx_0x6f_hybrid", "naive_fp16"):
        if worst_max <= 5e-3:
            return "PASS", (
                f"attn={attn_max:.2e}, state={state_max:.2e} <= 5e-3 "
                f"(attn<=1e-3: {attn_summary['pass_1e3']*100:.0f}%)"
            )
        return "KILL", (
            f"worst_max={worst_max:.2e} > 5e-3 "
            f"(attn={attn_max:.2e}, state={state_max:.2e})"
        )
    raise ValueError(f"Unknown regime: {regime}")


def quantify_naive_reciprocal_threshold(sv: int = 128) -> dict[str, Any]:
    """
    Quantify the exact prefix-sum threshold where naive exp(-G_s) * exp(G_t)
    overflows / underflows / emits NaN under extreme decay (g in [-20, -2]).
    """
    # IEEE-754 thresholds: exp(x) overflows to Inf at x > ln(FLT_MAX)
    fp32_overflow_g = math.log(float(np.finfo(np.float32).max))      # ~88.7228
    fp32_underflow_g = -math.log(float(np.finfo(np.float32).smallest_subnormal))  # ~103.2789
    fp16_overflow_g = math.log(float(np.finfo(np.float16).max))      # ~11.0899

    findings: dict[str, Any] = {
        "fp32_exp_neg_G_overflow_threshold": -fp32_overflow_g,
        "fp32_exp_G_subnormal_zero_threshold": -fp32_underflow_g,
        "fp16_exp_neg_G_overflow_threshold": -fp16_overflow_g,
        "chunk_results": {},
    }
    for C in (8, 16):
        inp = make_synthetic_inputs(
            n_tokens=C,
            sv=sv,
            kda=1,
            decay_regime="extreme",
            seed=9000 + C,
        )
        # Inspect exact G_s where exp(-G_s) first overflows in FP32
        G_f32 = np.cumsum(inp.g.astype(np.float32), axis=0)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            exp_neg = np.exp(-G_f32)
        inf_tokens = np.where(np.isinf(exp_neg).any(axis=1))[0]
        first_inf_tok = int(inf_tokens[0]) if len(inf_tokens) > 0 else None

        out_nr = gdn_chunked(inp, chunk_size=C, regime="naive_reciprocal")
        out_safe = gdn_chunked(inp, chunk_size=C, regime="fp32_chunk")
        m_nr = compute_error_metrics(out_nr.attn_out, out_safe.attn_out)
        findings["chunk_results"][f"C={C}"] = {
            "first_exp_neg_inf_token": first_inf_tok,
            "min_G_at_chunk_end": float(np.min(G_f32[-1])),
            "attn_all_finite": m_nr["all_finite"],
            "attn_nan_count": m_nr["nan_count"],
            "attn_inf_count": m_nr["inf_count"],
        }
    return findings


def run_oracle_sweep(sv: int = 128) -> dict[str, Any]:
    """Run the full precision, length, KDA, decay, replay, and snapshot sweep."""
    t_start = time.perf_counter()
    lengths = [1, 8, 15, 16, 17, 32, 64, 128, 512]
    kda_modes = [0, 1]
    decay_regimes = ["normal", "weak", "extreme"]
    chunk_sizes = [8, 16]

    # Build workload matrix:
    # - 9 lengths x 2 KDA x 3 decay = 54 core cases (with nonzero_s0 on alternating/odd lengths)
    # - Plus explicit edge cases: nonzero_s0 + replay(keep=True/False) + K>1 snapshots across chunk boundaries
    workloads: list[tuple[str, GDNInputs]] = []
    for kda in kda_modes:
        for decay in decay_regimes:
            for idx, n_tok in enumerate(lengths):
                nz_s0 = (idx % 2 == 1)
                inp = make_synthetic_inputs(
                    n_tokens=n_tok,
                    sv=sv,
                    kda=kda,
                    decay_regime=decay,
                    seed=1000 + kda * 100 + decay_regimes.index(decay) * 20 + idx,
                    nonzero_s0=nz_s0,
                    K=1,
                )
                workloads.append((f"n={n_tok}_kda={kda}_{decay}_s0={int(nz_s0)}", inp))

            # Edge workload: replay + keep=True + K=1 + partial chunk
            workloads.append((
                f"replay_keep_n=17_kda={kda}_{decay}",
                make_synthetic_inputs(
                    n_tokens=17, sv=sv, kda=kda, decay_regime=decay,
                    seed=2000 + kda * 10 + decay_regimes.index(decay),
                    nonzero_s0=True, K=1, n_pend=6, n_rep=5, keep=True,
                ),
            ))
            # Edge workload: replay + keep=False + K=5 snapshot ring crossing chunk boundary
            workloads.append((
                f"replay_snaps_K5_n=21_kda={kda}_{decay}",
                make_synthetic_inputs(
                    n_tokens=21, sv=sv, kda=kda, decay_regime=decay,
                    seed=3000 + kda * 10 + decay_regimes.index(decay),
                    nonzero_s0=True, K=5, n_pend=8, n_rep=6, keep=False,
                ),
            ))

        # Additional stress workloads matching test-backend-ops.cpp:
        # 1) correlated identical unit keys + weak decay
        workloads.append((
            f"correlated_n=64_kda={kda}_weak",
            make_synthetic_inputs(
                n_tokens=64, sv=sv, kda=kda, decay_regime="weak",
                seed=4000 + kda, nonzero_s0=True, correlated=True,
            ),
        ))
        # 2) positively biased v ~ U[-0.3, 5.0] + weak decay over 512 tokens
        workloads.append((
            f"v_pos_bias_n=512_kda={kda}_weak",
            make_synthetic_inputs(
                n_tokens=512, sv=sv, kda=kda, decay_regime="weak",
                seed=4100 + kda, nonzero_s0=True, v_range=(-0.3, 5.0),
            ),
        ))

    # Compute sequential baselines (FP64 and FP32) once per workload
    seq_fp64: list[GDNOutputs] = []
    seq_fp32: list[GDNOutputs] = []
    for _, inp in workloads:
        seq_fp64.append(gdn_sequential_ref(inp, dtype=np.float64))
        seq_fp32.append(gdn_sequential_ref(inp, dtype=np.float32))

    # Group metrics by (C, kda, regime) and also by (C, kda, regime, decay)
    table_rows: list[dict[str, Any]] = []
    decay_breakdown: list[dict[str, Any]] = []
    fp32_vs_fp32seq_rows: list[dict[str, Any]] = []

    for C in chunk_sizes:
        for kda in kda_modes:
            for regime in VALID_REGIMES:
                attn_recs_vs_64: list[dict[str, Any]] = []
                state_recs_vs_64: list[dict[str, Any]] = []
                attn_recs_vs_32: list[dict[str, Any]] = []
                by_decay_attn: dict[str, list[dict[str, Any]]] = {d: [] for d in decay_regimes}
                by_decay_state: dict[str, list[dict[str, Any]]] = {d: [] for d in decay_regimes}

                for (label, inp), ref64, ref32 in zip(workloads, seq_fp64, seq_fp32):
                    if inp.kda != kda:
                        continue
                    out = gdn_chunked(inp, chunk_size=C, regime=regime)

                    m_attn_64 = compute_error_metrics(out.attn_out, ref64.attn_out)
                    # Verify both state_out and all written snapshot slots
                    written_mask = ref64.written_slots
                    m_state_64 = compute_error_metrics(
                        out.snapshots[written_mask],
                        ref64.snapshots[written_mask],
                    )
                    attn_recs_vs_64.append(m_attn_64)
                    state_recs_vs_64.append(m_state_64)

                    for d_name in decay_regimes:
                        if f"_{d_name}" in label:
                            by_decay_attn[d_name].append(m_attn_64)
                            by_decay_state[d_name].append(m_state_64)
                            break

                    if regime == "fp32_chunk":
                        attn_recs_vs_32.append(compute_error_metrics(out.attn_out, ref32.attn_out))

                agg_attn = _merge_metrics(attn_recs_vs_64)
                agg_state = _merge_metrics(state_recs_vs_64)
                verdict, rationale = _evaluate_verdict(regime, agg_attn, agg_state)

                table_rows.append({
                    "chunk_size": C,
                    "kda": kda,
                    "regime": regime,
                    "verdict": verdict,
                    "rationale": rationale,
                    "attn_vs_fp64": agg_attn,
                    "state_vs_fp64": agg_state,
                })

                if regime == "fp32_chunk":
                    fp32_vs_fp32seq_rows.append({
                        "chunk_size": C,
                        "kda": kda,
                        "attn_vs_fp32_seq": _merge_metrics(attn_recs_vs_32),
                    })

                for d_name in decay_regimes:
                    d_agg_a = _merge_metrics(by_decay_attn[d_name])
                    d_agg_s = _merge_metrics(by_decay_state[d_name])
                    d_verdict, _ = _evaluate_verdict(regime, d_agg_a, d_agg_s)
                    decay_breakdown.append({
                        "chunk_size": C,
                        "kda": kda,
                        "regime": regime,
                        "decay": d_name,
                        "verdict": d_verdict,
                        "attn_vs_fp64": d_agg_a,
                        "state_vs_fp64": d_agg_s,
                    })

    naive_recip_analysis = quantify_naive_reciprocal_threshold(sv=sv)
    elapsed_s = time.perf_counter() - t_start

    return {
        "oracle": "Sandrune Moonshot FlashKDA Chunk-16 GDN/KDA Mixed-Precision & Replay Oracle",
        "sv": sv,
        "lengths": lengths,
        "workloads_per_kda": len(workloads) // 2,
        "total_workloads": len(workloads),
        "elapsed_seconds": round(elapsed_s, 3),
        "summary_table": table_rows,
        "fp32_chunk_vs_fp32_seq": fp32_vs_fp32seq_rows,
        "decay_breakdown": decay_breakdown,
        "naive_reciprocal_threshold_analysis": naive_recip_analysis,
    }


def _fmt_num(val: float | None, fmt: str = ".2e") -> str:
    if val is None:
        return "NON-FINITE"
    return format(val, fmt)


def print_receipt_summary(receipt: dict[str, Any]) -> None:
    """Print crisp summary tables to stdout."""
    print(
        f"=== FlashKDA GDN/KDA Chunk Oracle (S_V={receipt['sv']}, "
        f"workloads={receipt['total_workloads']}, elapsed={receipt['elapsed_seconds']}s) ==="
    )
    header = (
        f"{'C':>2} | {'KDA':>3} | {'Regime':<16} | {'Verdict':<7} | "
        f"{'MaxAbs':>10} | {'MeanAbs':>10} | {'MaxRel':>10} | "
        f"{'Finite':>6} | {'<=1e-3':>6} | {'<=5e-3':>6} | {'StateMaxAbs':>11}"
    )
    print(header)
    print("-" * len(header))
    for row in receipt["summary_table"]:
        a = row["attn_vs_fp64"]
        s = row["state_vs_fp64"]
        print(
            f"{row['chunk_size']:>2} | {row['kda']:>3} | {row['regime']:<16} | {row['verdict']:<7} | "
            f"{_fmt_num(a['max_abs_err']):>10} | {_fmt_num(a['mean_abs_err']):>10} | "
            f"{_fmt_num(a['max_rel_err']):>10} | {a['finite_rate']*100:>5.0f}% | "
            f"{a['pass_1e3']*100:>5.0f}% | {a['pass_5e3']*100:>5.0f}% | "
            f"{_fmt_num(s['max_abs_err']):>11}"
        )

    print("\n--- fp32_chunk vs fp32_seq ---")
    for row in receipt["fp32_chunk_vs_fp32_seq"]:
        m = row["attn_vs_fp32_seq"]
        print(
            f"C={row['chunk_size']:>2} KDA={row['kda']}: max_abs={_fmt_num(m['max_abs_err'])}, "
            f"mean_abs={_fmt_num(m['mean_abs_err'])}, max_rel={_fmt_num(m['max_rel_err'])}, "
            f"max_nmse={_fmt_num(m['max_nmse'])}"
        )

    nr = receipt["naive_reciprocal_threshold_analysis"]
    print("\n--- Naive Reciprocal (exp(-G_s) * exp(G_t)) Under Extreme Decay g in [-20, -2] ---")
    print(
        f"FP32 exp(-G_s) overflow threshold: G_s < {nr['fp32_exp_neg_G_overflow_threshold']:.2f}; "
        f"exp(G_t) underflow threshold: G_t < {nr['fp32_exp_G_subnormal_zero_threshold']:.2f}"
    )
    for cname, info in nr["chunk_results"].items():
        print(
            f"{cname}: first exp(-G_s)=Inf at token {info['first_exp_neg_inf_token']}, "
            f"min(G_end)={info['min_G_at_chunk_end']:.2f}, "
            f"all_finite={info['attn_all_finite']}, nan={info['attn_nan_count']}, inf={info['attn_inf_count']}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Moonshot FlashKDA GDN/KDA Chunk-16 Oracle")
    ap.add_argument("--sv", type=int, default=128, help="Head state dimension S_V (default: 128)")
    ap.add_argument(
        "--receipt",
        type=Path,
        default=DEFAULT_RECEIPT_PATH,
        help=f"Output JSON receipt path (default: {DEFAULT_RECEIPT_PATH})",
    )
    args = ap.parse_args()

    receipt = run_oracle_sweep(sv=args.sv)
    print_receipt_summary(receipt)

    args.receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nReceipt written to {args.receipt}")

    # Gate: fp64_chunk MUST pass every (C, KDA) check
    fp64_failures = [
        r for r in receipt["summary_table"]
        if r["regime"] == "fp64_chunk" and r["verdict"] != "PASS"
    ]
    if fp64_failures:
        print(f"ERROR: fp64_chunk failed gate: {fp64_failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
