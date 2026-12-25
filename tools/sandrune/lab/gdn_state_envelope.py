#!/usr/bin/env python3
"""Closed-form and empirical state-summary error envelopes for GATED_DELTA_NET."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import random
import struct
import sys
from typing import Any, Sequence

try:
    from . import _lab_common as _lc
except ImportError:
    import _lab_common as _lc  # type: ignore[no-redef]

DEFAULT_CHUNK_SIZE = 16
FP16_MAX_FINITE = 65504.0
FP16_OVERFLOW_THRESHOLD = 65520.0
BF16_MAX_FINITE = 3.3895313892515355e38
FP32_MAX_FINITE = 3.4028234663852886e38
_MAX_SAFE_EXP_ARG = 700.0
_require_int = _lc.require_int
_require_finite_float = _lc.require_finite_float


@dataclass(frozen=True)
class PrecisionSpec:
    name: str
    mantissa_bits: int
    unit_roundoff: float
    max_finite: float
    min_normal: float
    subnormal_floor: float
    is_int_rowwise: bool = False

    def matrix_rel_eps(self, head_dim: int) -> float:
        return ((math.sqrt(float(head_dim)) / 254.0) + 1e-12) if self.is_int_rowwise else self.unit_roundoff

    def vector_rel_eps(self) -> float:
        return ((1.0 / 254.0) + 1e-12) if self.is_int_rowwise else self.unit_roundoff


PRECISION_SPECS: dict[str, PrecisionSpec] = {
    "fp64": PrecisionSpec("fp64", 53, 2.0**-53, 1.7976931348623157e308, 2.0**-1022, 2.0**-1075),
    "fp32": PrecisionSpec("fp32", 24, 2.0**-24, FP32_MAX_FINITE, 2.0**-126, 2.0**-150),
    "split16_f32": PrecisionSpec("split16_f32", 22, 2.0**-21, FP16_MAX_FINITE, 2.0**-14, 2.0**-25),
    "fp16": PrecisionSpec("fp16", 11, 2.0**-11, FP16_MAX_FINITE, 2.0**-14, 2.0**-25),
    "bf16": PrecisionSpec("bf16", 8, 2.0**-8, BF16_MAX_FINITE, 2.0**-126, 2.0**-134),
    "int8": PrecisionSpec("int8", 7, 1.0 / 254.0, FP32_MAX_FINITE, 0.0, 0.0, is_int_rowwise=True),
}


def _require_precision(name: object, role: str) -> PrecisionSpec:
    if not isinstance(name, str) or name not in PRECISION_SPECS:
        raise ValueError(f"{role} must be one of ({', '.join(sorted(PRECISION_SPECS))}); got {name!r}")
    return PRECISION_SPECS[name]


def _require_seq(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence (got {type(value).__name__})")
    return value


def _gamma(n: int, u: float) -> float:
    nu = float(n) * u
    return math.inf if nu >= 1.0 else (nu / (1.0 - nu))


def _safe_exp(x: float, name: str = "log_g") -> float:
    return math.exp(_require_finite_float(x, name, max_value=_MAX_SAFE_EXP_ARG))


def quantize_fp32(x: float) -> float:
    if not math.isfinite(x):
        return x
    if abs(x) > 3.4028235677973366e38:
        return math.copysign(math.inf, x)
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def quantize_fp16(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    if abs(x) >= FP16_OVERFLOW_THRESHOLD:
        return math.copysign(math.inf, x)
    return float(struct.unpack("<e", struct.pack("<e", x))[0])


def quantize_bf16(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    x32 = quantize_fp32(x)
    if not math.isfinite(x32):
        return x32
    raw = struct.unpack("<I", struct.pack("<f", x32))[0]
    if (raw & 0x7FFFFFFF) == 0:
        return x32
    rounded = (raw + 0x7FFF + ((raw >> 16) & 1)) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", rounded))[0])


def quantize_split16(x: float) -> float:
    hi = quantize_fp16(x)
    return hi if not math.isfinite(hi) else (hi + quantize_fp16(x - hi))


_SCALAR_QUANTS = {
    "fp64": float,
    "fp32": quantize_fp32,
    "fp16": quantize_fp16,
    "bf16": quantize_bf16,
    "split16_f32": quantize_split16,
    "int8": float,
}


def quantize_scalar(x: float, precision: str) -> float:
    fn = _SCALAR_QUANTS.get(precision)
    if fn is None:
        raise ValueError(f"Unsupported scalar precision: {precision!r}")
    return x if (precision == "int8" and not math.isfinite(x)) else fn(x)


def quantize_vector(vec: Sequence[float], precision: str) -> list[float]:
    if precision == "int8":
        amax = max((abs(v) for v in vec), default=0.0)
        if not math.isfinite(amax):
            return [math.nan for _ in vec]
        if amax == 0.0:
            return [0.0 for _ in vec]
        scale, inv_scale = amax / 127.0, 127.0 / amax
        return [float(max(-127, min(127, int(round(v * inv_scale))))) * scale for v in vec]
    return [quantize_scalar(v, precision) for v in vec]


def quantize_matrix(mat: Sequence[Sequence[float]], precision: str) -> list[list[float]]:
    return [quantize_vector(row, precision) for row in mat]


def step_operator_norm(log_g: float, beta: float, k_norm: float) -> float:
    g_exp = _safe_exp(log_g, "log_g")
    beta_v = _require_finite_float(beta, "beta", min_value=0.0)
    k_v = _require_finite_float(k_norm, "k_norm", min_value=0.0)
    return g_exp * max(1.0, abs(1.0 - beta_v * (k_v * k_v)))


@dataclass(frozen=True)
class ChunkEnvelopeStep:
    chunk_index: int
    start_step: int
    end_step: int
    spectral_amp: float
    wy_amplification: float
    state_norm_bound: float
    local_error_bound: float
    cumulative_error_bound: float
    overflow_risk: bool


@dataclass(frozen=True)
class GDNEnvelopeResult:
    mode: str
    num_steps: int
    head_dim: int
    chunk_size: int
    gemm_prec: str
    trisolve_prec: str
    state_prec: str
    compute_prec: str
    init_state_norm: float
    max_step_rho: float
    cumulative_spectral_product: float
    max_wy_amplification: float
    max_state_norm_bound: float
    final_state_norm_bound: float
    final_abs_bound: float
    final_rel_bound: float
    overflow_risk: bool
    overflow_reasons: tuple[str, ...]
    stable_contractive: bool
    chunk_summaries: tuple[ChunkEnvelopeStep, ...]


@dataclass(frozen=True)
class PrecisionGateDecision:
    verdict: str
    reasons: tuple[str, ...]
    tolerance_rel: float
    tolerance_abs: float | None
    selected_envelope: GDNEnvelopeResult
    candidates: dict[str, GDNEnvelopeResult]
    state_compression_envelopes: dict[str, GDNEnvelopeResult]


@dataclass(frozen=True)
class TrajectoryDriftReceipt:
    mode: str
    num_steps: int
    head_dim: int
    chunk_size: int
    gemm_prec: str
    trisolve_prec: str
    state_prec: str
    compute_prec: str
    envelope: GDNEnvelopeResult
    empirical_chunk_errors: tuple[float, ...]
    envelope_chunk_bounds: tuple[float, ...]
    final_state_norm_fp64: float
    final_empirical_error: float
    max_empirical_error: float
    max_envelope_bound: float
    relative_empirical_error: float
    relative_envelope_bound: float
    tightness_ratio: float
    envelope_violations: int
    overflow_observed: bool


def _dot_q(a: Sequence[float], b: Sequence[float], prec: str) -> float:
    acc = 0.0
    for av, bv in zip(a, b):
        acc = quantize_scalar(acc + quantize_scalar(av * bv, prec), prec)
    return acc


def _vec_l2(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _mat_fro(mat: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(x * x for row in mat for x in row))


def _mat_diff_fro(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum((va - vb) ** 2 for ra, rb in zip(a, b) for va, vb in zip(ra, rb)))


def _solve_lower_unit_block(l_mat: Sequence[Sequence[float]], rhs: Sequence[Sequence[float]], prec: str) -> list[list[float]]:
    c_len = len(rhs)
    d_dim = len(rhs[0]) if c_len > 0 else 0
    u_out = [[0.0] * d_dim for _ in range(c_len)]
    for r in range(c_len):
        for j in range(d_dim):
            acc = quantize_scalar(rhs[r][j], prec)
            for c in range(r):
                acc = quantize_scalar(acc - quantize_scalar(l_mat[r][c] * u_out[c][j], prec), prec)
            u_out[r][j] = acc
    return u_out


def _solve_chunk_wy_two_8x8(l_mat: Sequence[Sequence[float]], rhs: Sequence[Sequence[float]], prec: str) -> list[list[float]]:
    c_len = len(rhs)
    if c_len == 0:
        return []
    if c_len <= 8:
        return _solve_lower_unit_block(l_mat, rhs, prec)
    c0, d_dim = 8, len(rhs[0])
    u_top = _solve_lower_unit_block([row[:c0] for row in l_mat[:c0]], rhs[:c0], prec)
    rhs_bot: list[list[float]] = []
    for r in range(c_len - c0):
        l_row = l_mat[c0 + r]
        row_out: list[float] = []
        for j in range(d_dim):
            dot_val = 0.0
            for c in range(c0):
                dot_val = quantize_scalar(dot_val + quantize_scalar(l_row[c] * u_top[c][j], prec), prec)
            row_out.append(quantize_scalar(rhs[c0 + r][j] - dot_val, prec))
        rhs_bot.append(row_out)
    return u_top + _solve_lower_unit_block([row[c0:c_len] for row in l_mat[c0:c_len]], rhs_bot, prec)


def _validate_envelope_inputs(
    k_norms: Sequence[float], v_norms: Sequence[float], betas: Sequence[float], log_gs: Sequence[float],
    *, head_dim: int, chunk_size: int, init_state_norm: float, init_error: float,
    mode: str, gemm_prec: str, trisolve_prec: str, state_prec: str, compute_prec: str,
) -> tuple[Any, ...]:
    if mode not in ("state_compressed", "chunk16_wy"):
        raise ValueError(f"mode must be 'state_compressed' or 'chunk16_wy' (got {mode!r})")
    d_val = _require_int(head_dim, "head_dim", min_value=1)
    c_val = _require_int(chunk_size, "chunk_size", min_value=1, max_value=64)
    init_s = _require_finite_float(init_state_norm, "init_state_norm", min_value=0.0)
    init_e = _require_finite_float(init_error, "init_error", min_value=0.0)
    specs = (_require_precision(gemm_prec, "gemm_prec"), _require_precision(trisolve_prec, "trisolve_prec"),
             _require_precision(state_prec, "state_prec"), _require_precision(compute_prec, "compute_prec"))
    kn_s, vn_s, bt_s, lg_s = (_require_seq(k_norms, "k_norms"), _require_seq(v_norms, "v_norms"),
                              _require_seq(betas, "betas"), _require_seq(log_gs, "log_gs"))
    n_steps = len(kn_s)
    if n_steps == 0:
        raise ValueError("trajectory must contain at least 1 step")
    if len(vn_s) != n_steps or len(bt_s) != n_steps or len(lg_s) != n_steps:
        raise ValueError("k_norms, v_norms, betas, and log_gs must have equal length")
    kn = tuple(_require_finite_float(x, f"k_norms[{i}]", min_value=0.0) for i, x in enumerate(kn_s))
    vn = tuple(_require_finite_float(x, f"v_norms[{i}]", min_value=0.0) for i, x in enumerate(vn_s))
    bt = tuple(_require_finite_float(x, f"betas[{i}]", min_value=0.0) for i, x in enumerate(bt_s))
    lg = tuple(_require_finite_float(x, f"log_gs[{i}]", max_value=_MAX_SAFE_EXP_ARG) for i, x in enumerate(lg_s))
    return (kn, vn, bt, lg, d_val, c_val, init_s, init_e, *specs)


def _validate_key_gram_abs(key_gram_abs: Sequence[Sequence[Sequence[float]]] | None, n_steps: int, c_val: int) -> tuple[tuple[tuple[float, ...], ...], ...] | None:
    if key_gram_abs is None:
        return None
    outer = _require_seq(key_gram_abs, "key_gram_abs")
    num_chunks = (n_steps + c_val - 1) // c_val
    if len(outer) != num_chunks:
        raise ValueError(f"key_gram_abs chunk count ({len(outer)}) != expected ({num_chunks})")
    chunks: list[tuple[tuple[float, ...], ...]] = []
    for ci, start in enumerate(range(0, n_steps, c_val)):
        clen = min(n_steps, start + c_val) - start
        mat_s = _require_seq(outer[ci], f"key_gram_abs[{ci}]")
        if len(mat_s) != clen:
            raise ValueError(f"key_gram_abs[{ci}] rows ({len(mat_s)}) != chunk_len ({clen})")
        rows: list[tuple[float, ...]] = []
        for r in range(clen):
            rs = _require_seq(mat_s[r], f"key_gram_abs[{ci}][{r}]")
            if len(rs) != clen:
                raise ValueError(f"key_gram_abs[{ci}][{r}] cols ({len(rs)}) != chunk_len ({clen})")
            rows.append(tuple(_require_finite_float(rs[c], f"key_gram_abs[{ci}][{r}][{c}]", min_value=0.0) for c in range(clen)))
        chunks.append(tuple(rows))
    return tuple(chunks)


def compute_gdn_state_envelope(
    k_norms: Sequence[float], v_norms: Sequence[float], betas: Sequence[float], log_gs: Sequence[float],
    *, head_dim: int = 128, chunk_size: int = DEFAULT_CHUNK_SIZE, init_state_norm: float = 0.0,
    init_error: float = 0.0, mode: str = "chunk16_wy", gemm_prec: str = "fp16",
    trisolve_prec: str = "fp32", state_prec: str = "fp32", compute_prec: str = "fp32",
    key_gram_abs: Sequence[Sequence[Sequence[float]]] | None = None,
) -> GDNEnvelopeResult:
    kn, vn, bt, lg, d_val, c_val, init_s, init_e, spec_gemm, spec_tri, spec_state, spec_comp = _validate_envelope_inputs(
        k_norms, v_norms, betas, log_gs, head_dim=head_dim, chunk_size=chunk_size,
        init_state_norm=init_state_norm, init_error=init_error, mode=mode,
        gemm_prec=gemm_prec, trisolve_prec=trisolve_prec, state_prec=state_prec, compute_prec=compute_prec,
    )
    n_steps = len(kn)
    validated_gram = _validate_key_gram_abs(key_gram_abs, n_steps, c_val)
    sqrt_d, d_float = math.sqrt(float(d_val)), float(d_val)
    rhos = [step_operator_norm(lg[t], bt[t], kn[t]) for t in range(n_steps)]
    max_step_rho = max(rhos)
    cum_spectral = 1.0
    for rho in rhos:
        cum_spectral *= rho

    m_curr, e_curr, max_state_bound, max_wy_amp = init_s, init_e, init_s, 1.0
    overflow_reasons: list[str] = []
    chunk_rows: list[ChunkEnvelopeStep] = []

    def _flag(reason: str) -> None:
        if reason not in overflow_reasons:
            overflow_reasons.append(reason)

    if init_s + init_e > spec_state.max_finite:
        _flag(f"initial state exceeds {spec_state.name} max_finite")

    u_c, sub_c = spec_comp.unit_roundoff, spec_comp.subnormal_floor
    eps_state_mat, sub_state = spec_state.matrix_rel_eps(d_val), spec_state.subnormal_floor
    g_2_c, g_d_c = _gamma(2, u_c), _gamma(d_val, u_c)

    if mode == "state_compressed":
        g_dc = _gamma(d_val + 1, u_c)
        for start in range(0, n_steps, c_val):
            end = min(n_steps, start + c_val)
            chunk_rho, local_acc = 1.0, 0.0
            for t in range(start, end):
                g_t, rho_t, k_t, v_t, b_t = math.exp(lg[t]), rhos[t], kn[t], vn[t], bt[t]
                hat_m = m_curr + e_curr
                dk = spec_comp.vector_rel_eps() * k_t + sqrt_d * sub_c
                dv = spec_comp.vector_rel_eps() * v_t + sqrt_d * sub_c
                db, dg = u_c * b_t + sub_c, u_c * g_t + sub_c
                k_hat, v_hat, b_hat = k_t + dk, v_t + dv, b_t + db
                err_dec = g_t * u_c * hat_m + dg * hat_m * (1.0 + u_c) + d_float * sub_c
                s_dec = g_t * hat_m + err_dec
                err_kv = g_dc * k_hat * s_dec + k_t * err_dec + dk * s_dec + sqrt_d * float(d_val + 1) * sub_c
                kv_ex = k_t * g_t * hat_m
                diff_vk_err = dv + err_kv + u_c * (v_hat + kv_ex + err_kv) + sqrt_d * sub_c
                diff_vk = v_t + kv_ex
                delta_ex = b_t * diff_vk
                delta_err = b_hat * diff_vk_err + db * diff_vk + u_c * (b_hat * (diff_vk + diff_vk_err)) + sqrt_d * 2.0 * sub_c
                delta_hat = delta_ex + delta_err
                outer_err = k_hat * delta_err + dk * delta_ex + u_c * (k_hat * delta_hat) + d_float * sub_c
                s_tmp_b = s_dec + k_hat * delta_hat + outer_err
                eta_comp = err_dec + outer_err + g_2_c * s_tmp_b + d_float * 2.0 * sub_c
                m_next = rho_t * m_curr + b_t * k_t * v_t
                s_tight = min(s_tmp_b, m_next + rho_t * e_curr + eta_comp)
                if not math.isfinite(s_tight) or s_tight > spec_comp.max_finite:
                    _flag(f"step {t} compute state exceeds {spec_comp.name} max_finite")
                if s_tight > spec_state.max_finite:
                    _flag(f"step {t} compressed state exceeds {spec_state.name} max_finite")
                eta_t = eta_comp + eps_state_mat * s_tight + d_float * sub_state
                m_curr, e_curr = m_next, rho_t * e_curr + eta_t
                chunk_rho *= rho_t
                local_acc = rho_t * local_acc + eta_t
                max_state_bound = max(max_state_bound, m_curr)
                if (not math.isfinite(g_d_c)) or (not math.isfinite(e_curr)):
                    _flag(f"step {t} cumulative bound overflowed")
            chunk_rows.append(ChunkEnvelopeStep(start // c_val, start, end - 1, chunk_rho, 1.0, m_curr, local_acc, e_curr, bool(overflow_reasons)))
    else:
        eps_gv, eps_gm, sub_g = spec_gemm.vector_rel_eps(), spec_gemm.matrix_rel_eps(d_val), spec_gemm.subnormal_floor
        u_tri, sub_tri = spec_tri.unit_roundoff, spec_tri.subnormal_floor
        g_2_tri, g_4_tri, g_5_tri = _gamma(2, u_tri), _gamma(4, u_tri), _gamma(5, u_tri)
        for start in range(0, n_steps, c_val):
            end = min(n_steps, start + c_val)
            clen, ci = end - start, start // c_val
            hat_m0 = m_curr + e_curr
            if hat_m0 > spec_gemm.max_finite:
                _flag(f"chunk {ci} input state exceeds {spec_gemm.name} max_finite")
            prefix_g: list[float] = []
            acc_g = 0.0
            for off in range(clen):
                acc_g += lg[start + off]
                prefix_g.append(acc_g)
            dk = [eps_gv * kn[start + r] + sqrt_d * sub_g for r in range(clen)]
            dv = [spec_tri.vector_rel_eps() * vn[start + r] + sqrt_d * sub_tri for r in range(clen)]
            k_til = [kn[start + r] + dk[r] for r in range(clen)]
            d_s0 = eps_gm * hat_m0 + d_float * sub_g
            s0_til = hat_m0 + d_s0
            m_l = [[0.0] * clen for _ in range(clen)]
            e_l = [[0.0] * clen for _ in range(clen)]
            til_l = [[0.0] * clen for _ in range(clen)]
            for r in range(clen):
                b_r = bt[start + r]
                for c in range(r):
                    dg_rc = prefix_g[r] - prefix_g[c]
                    if dg_rc > _MAX_SAFE_EXP_ARG:
                        _flag(f"chunk {ci} decay exp(G_r - G_c) overflows")
                        dec_rc = math.inf
                    else:
                        dec_rc = math.exp(dg_rc)
                    w_rc = b_r * dec_rc
                    gram_rc = kn[start + r] * kn[start + c] if validated_gram is None else min(kn[start + r] * kn[start + c], validated_gram[ci][r][c])
                    base_ml = w_rc * gram_rc
                    e_dot = kn[start + r] * dk[c] + dk[r] * k_til[c] + g_d_c * k_til[r] * k_til[c] + d_float * sub_c
                    err_l = w_rc * e_dot + g_4_tri * (base_ml + w_rc * e_dot) + 3.0 * sub_tri
                    m_l[r][c], e_l[r][c], til_l[r][c] = base_ml, err_l, base_ml + err_l
            phi = [1.0] * clen
            for r in range(clen):
                phi[r] = 1.0 + sum(m_l[r][c] * phi[c] for c in range(r))
            chunk_wy_amp = max(phi)
            max_wy_amp = max(max_wy_amp, chunk_wy_amp)
            r_b, e_r = [0.0] * clen, [0.0] * clen
            for r in range(clen):
                b_r, k_r, v_r, g_dec = bt[start + r], kn[start + r], vn[start + r], math.exp(prefix_g[r])
                r_ex = b_r * (v_r + g_dec * k_r * hat_m0)
                e_ks = k_r * d_s0 + dk[r] * s0_til + g_d_c * k_til[r] * s0_til + sqrt_d * d_float * sub_c
                e_sub = dv[r] + g_dec * e_ks + g_2_tri * g_dec * (k_til[r] * s0_til + e_ks)
                err_r = b_r * e_sub + g_5_tri * (r_ex + b_r * e_sub) + sqrt_d * 4.0 * sub_tri
                r_b[r], e_r[r] = r_ex, err_r
                if r_ex + err_r > spec_tri.max_finite:
                    _flag(f"chunk {ci} RHS exceeds {spec_tri.name} max_finite")
            u_b, e_u, u_hat = [0.0] * clen, [0.0] * clen, [0.0] * clen
            g_solve_tri = _gamma(clen + 3, u_tri)
            for r in range(clen):
                u_b[r] = r_b[r] + sum(m_l[r][c] * u_b[c] for c in range(r))
                sum_el_u = sum(e_l[r][c] * u_b[c] for c in range(r))
                sum_l_uh = sum(til_l[r][c] * u_hat[c] for c in range(r))
                rhs_err = e_r[r] + sum_el_u + g_solve_tri * (r_b[r] + e_r[r] + sum_l_uh) + sqrt_d * float(clen + 3) * sub_tri
                e_u[r] = rhs_err + sum(til_l[r][c] * e_u[c] for c in range(r))
                u_hat[r] = u_b[r] + e_u[r]
                if u_hat[r] > spec_tri.max_finite:
                    _flag(f"chunk {ci} U[{r}] exceeds {spec_tri.name} max_finite")
                if u_hat[r] > spec_gemm.max_finite:
                    _flag(f"chunk {ci} U[{r}] exceeds {spec_gemm.name} max_finite")
            g_end = prefix_g[clen - 1]
            g_tot = math.exp(g_end)
            g_carry_c = _gamma(clen + 3, u_c)
            eta_comp, wy_carry = 0.0, g_tot * hat_m0
            for r in range(clen):
                diff_end = g_end - prefix_g[r]
                if diff_end > _MAX_SAFE_EXP_ARG:
                    _flag(f"chunk {ci} tail decay exp(G_end - G_r) overflows")
                    d_r = math.inf
                else:
                    d_r = math.exp(diff_end)
                k_dec_r = d_r * kn[start + r]
                dk_dec_r = d_r * dk[r] + g_2_c * k_dec_r + eps_gv * (k_dec_r + d_r * dk[r]) + sqrt_d * 2.0 * sub_g
                u_g_hat = u_hat[r] + eps_gv * u_hat[r] + sqrt_d * sub_g
                du_r = e_u[r] + eps_gv * u_hat[r] + sqrt_d * sub_g
                eta_comp += k_dec_r * du_r + dk_dec_r * u_g_hat
                wy_carry += (k_dec_r + dk_dec_r) * u_g_hat
            eta_comp += g_carry_c * (g_tot * hat_m0 + wy_carry) + g_tot * u_c * hat_m0 + d_float * float(clen + 4) * sub_c
            chunk_rho, m_step = 1.0, m_curr
            for off in range(clen):
                t = start + off
                chunk_rho *= rhos[t]
                m_step = rhos[t] * m_step + bt[t] * kn[t] * vn[t]
                max_state_bound = max(max_state_bound, m_step)
            s_tight = min(wy_carry + eta_comp, m_step + chunk_rho * e_curr + eta_comp)
            if not math.isfinite(s_tight) or s_tight > spec_comp.max_finite:
                _flag(f"chunk {ci} accum state exceeds {spec_comp.name} max_finite")
            if s_tight > spec_state.max_finite:
                _flag(f"chunk {ci} carry state exceeds {spec_state.name} max_finite")
            eta_chunk = eta_comp + eps_state_mat * s_tight + d_float * sub_state
            m_curr, e_curr = m_step, chunk_rho * e_curr + eta_chunk
            if not math.isfinite(e_curr):
                _flag(f"chunk {ci} cumulative bound overflowed")
            chunk_rows.append(ChunkEnvelopeStep(ci, start, end - 1, chunk_rho, chunk_wy_amp, m_curr, eta_chunk, e_curr, bool(overflow_reasons)))

    return GDNEnvelopeResult(
        mode, n_steps, d_val, c_val, spec_gemm.name, spec_tri.name, spec_state.name, spec_comp.name,
        init_s, max_step_rho, cum_spectral, max_wy_amp, max_state_bound, m_curr, e_curr,
        e_curr / max(m_curr, 1e-12), bool(overflow_reasons), tuple(overflow_reasons), max_step_rho <= 1.0, tuple(chunk_rows),
    )


def generate_gdn_trajectory(
    num_steps: int, head_dim: int, *, decay_regime: str = "normal",
    log_g_range: tuple[float, float] | None = None, beta_scale: float = 0.75,
    k_norm_scale: float = 0.9, v_norm_scale: float = 1.0, init_state_scale: float = 0.25, seed: int = 42,
) -> tuple[list[list[float]], list[list[float]], list[float], list[float], list[list[float]]]:
    n_steps, d_val = _require_int(num_steps, "num_steps", min_value=1), _require_int(head_dim, "head_dim", min_value=1)
    beta_v = _require_finite_float(beta_scale, "beta_scale", min_value=0.0)
    k_sc = _require_finite_float(k_norm_scale, "k_norm_scale", min_value=0.0)
    v_sc = _require_finite_float(v_norm_scale, "v_norm_scale", min_value=0.0)
    s0_sc = _require_finite_float(init_state_scale, "init_state_scale", min_value=0.0)
    rng = random.Random(_require_int(seed, "seed"))
    presets = {"normal": (-0.5, -0.02), "weak": (-0.01, -0.0005), "extreme": (-6.0, -2.0), "expansive_decay": (0.04, 0.12)}
    if log_g_range is not None:
        rg = _require_seq(log_g_range, "log_g_range")
        if len(rg) != 2:
            raise ValueError("log_g_range must have length 2")
        g_lo = _require_finite_float(rg[0], "log_g_range[0]", max_value=_MAX_SAFE_EXP_ARG)
        g_hi = _require_finite_float(rg[1], "log_g_range[1]", min_value=g_lo, max_value=_MAX_SAFE_EXP_ARG)
    else:
        if decay_regime not in presets:
            raise ValueError(f"decay_regime must be one of ({', '.join(sorted(presets))}); got {decay_regime!r}")
        g_lo, g_hi = presets[decay_regime]
    k_seq: list[list[float]] = []
    v_seq: list[list[float]] = []
    betas: list[float] = []
    log_gs: list[float] = []
    for _ in range(n_steps):
        rk = [rng.gauss(0.0, 1.0) for _ in range(d_val)]
        tk = k_sc * (0.8 + 0.2 * rng.random()) / (_vec_l2(rk) or 1.0)
        k_seq.append([x * tk for x in rk])
        rv = [rng.gauss(0.0, 1.0) for _ in range(d_val)]
        tv = v_sc * (0.7 + 0.3 * rng.random()) / (_vec_l2(rv) or 1.0)
        v_seq.append([x * tv for x in rv])
        betas.append(beta_v * (0.85 + 0.15 * rng.random()))
        log_gs.append(rng.uniform(g_lo, g_hi))
    s0 = [[rng.gauss(0.0, 1.0) * (s0_sc / float(d_val)) for _ in range(d_val)] for _ in range(d_val)]
    return k_seq, v_seq, betas, log_gs, s0


def gdn_sequential_fp64_trajectory(
    k_seq: Sequence[Sequence[float]], v_seq: Sequence[Sequence[float]], betas: Sequence[float],
    log_gs: Sequence[float], s0: Sequence[Sequence[float]],
) -> list[list[list[float]]]:
    d_val = len(s0)
    s_curr = [[float(x) for x in row] for row in s0]
    states: list[list[list[float]]] = []
    for t in range(len(k_seq)):
        g_exp = math.exp(log_gs[t])
        s_dec = [[val * g_exp for val in row] for row in s_curr]
        k_t, v_t, b_t = k_seq[t], v_seq[t], betas[t]
        kv = [sum(k_t[i] * s_dec[i][j] for i in range(d_val)) for j in range(d_val)]
        delta = [(v_t[j] - kv[j]) * b_t for j in range(d_val)]
        s_curr = [[s_dec[i][j] + k_t[i] * delta[j] for j in range(d_val)] for i in range(d_val)]
        states.append(s_curr)
    return states


def _simulate_quantized_sequential(
    k_seq: Sequence[Sequence[float]], v_seq: Sequence[Sequence[float]], betas: Sequence[float],
    log_gs: Sequence[float], s0: Sequence[Sequence[float]],
    *, state_prec: str, compute_prec: str, chunk_size: int,
) -> tuple[list[list[list[float]]], bool]:
    d_val = len(s0)
    s_curr = quantize_matrix(s0, state_prec)
    overflow_obs = any(not math.isfinite(x) for row in s_curr for x in row)
    chunk_states: list[list[list[float]]] = []
    for start in range(0, len(k_seq), chunk_size):
        for t in range(start, min(len(k_seq), start + chunk_size)):
            k_c = [quantize_scalar(x, compute_prec) for x in k_seq[t]]
            v_c = [quantize_scalar(x, compute_prec) for x in v_seq[t]]
            b_c, g_c = quantize_scalar(betas[t], compute_prec), quantize_scalar(math.exp(log_gs[t]), compute_prec)
            s_dec = [[quantize_scalar(val * g_c, compute_prec) for val in row] for row in s_curr]
            kv = [_dot_q(k_c, [s_dec[i][j] for i in range(d_val)], compute_prec) for j in range(d_val)]
            delta = [quantize_scalar(quantize_scalar(v_c[j] - kv[j], compute_prec) * b_c, compute_prec) for j in range(d_val)]
            s_curr = quantize_matrix(
                [[quantize_scalar(s_dec[i][j] + quantize_scalar(k_c[i] * delta[j], compute_prec), compute_prec) for j in range(d_val)] for i in range(d_val)],
                state_prec,
            )
            if any(not math.isfinite(x) for row in s_curr for x in row):
                overflow_obs = True
        chunk_states.append(s_curr)
    return chunk_states, overflow_obs


def _simulate_quantized_chunk16_wy(
    k_seq: Sequence[Sequence[float]], v_seq: Sequence[Sequence[float]], betas: Sequence[float],
    log_gs: Sequence[float], s0: Sequence[Sequence[float]],
    *, gemm_prec: str, trisolve_prec: str, state_prec: str, compute_prec: str, chunk_size: int,
) -> tuple[list[list[list[float]]], bool]:
    d_val = len(s0)
    s_curr = quantize_matrix(s0, state_prec)
    overflow_obs = any(not math.isfinite(x) for row in s_curr for x in row)
    chunk_states: list[list[list[float]]] = []
    for start in range(0, len(k_seq), chunk_size):
        end = min(len(k_seq), start + chunk_size)
        clen = end - start
        k_blk, v_blk = [list(k_seq[start + r]) for r in range(clen)], [list(v_seq[start + r]) for r in range(clen)]
        b_blk, lg_blk = [betas[start + r] for r in range(clen)], [log_gs[start + r] for r in range(clen)]
        prefix_g: list[float] = []
        acc_g = 0.0
        for g in lg_blk:
            acc_g += g
            prefix_g.append(acc_g)
        k_gemm, s0_gemm = quantize_matrix(k_blk, gemm_prec), quantize_matrix(s_curr, gemm_prec)
        l_mat = [[0.0] * clen for _ in range(clen)]
        for r in range(clen):
            b_tri = quantize_scalar(b_blk[r], trisolve_prec)
            for c in range(r):
                dot_tri = quantize_scalar(_dot_q(k_gemm[r], k_gemm[c], compute_prec), trisolve_prec)
                dec_tri = quantize_scalar(math.exp(prefix_g[r] - prefix_g[c]), trisolve_prec)
                l_mat[r][c] = quantize_scalar(quantize_scalar(b_tri * dec_tri, trisolve_prec) * dot_tri, trisolve_prec)
        rhs = [[0.0] * d_val for _ in range(clen)]
        for r in range(clen):
            b_tri, dec_tri = quantize_scalar(b_blk[r], trisolve_prec), quantize_scalar(math.exp(prefix_g[r]), trisolve_prec)
            for j in range(d_val):
                ks_tri = quantize_scalar(_dot_q(k_gemm[r], [s0_gemm[i][j] for i in range(d_val)], compute_prec), trisolve_prec)
                v_tri = quantize_scalar(v_blk[r][j], trisolve_prec)
                rhs[r][j] = quantize_scalar(quantize_scalar(v_tri - quantize_scalar(dec_tri * ks_tri, trisolve_prec), trisolve_prec) * b_tri, trisolve_prec)
        u_gemm = quantize_matrix(_solve_chunk_wy_two_8x8(l_mat, rhs, trisolve_prec), gemm_prec)
        k_dec_g = quantize_matrix(
            [[quantize_scalar(quantize_scalar(math.exp(prefix_g[clen - 1] - prefix_g[r]), compute_prec) * quantize_scalar(k_blk[r][i], compute_prec), compute_prec) for i in range(d_val)] for r in range(clen)],
            gemm_prec,
        )
        g_end = quantize_scalar(math.exp(prefix_g[clen - 1]), compute_prec)
        s_next: list[list[float]] = []
        for i in range(d_val):
            row_n: list[float] = []
            for j in range(d_val):
                base = quantize_scalar(quantize_scalar(s_curr[i][j], compute_prec) * g_end, compute_prec)
                delta = _dot_q([k_dec_g[r][i] for r in range(clen)], [u_gemm[r][j] for r in range(clen)], compute_prec)
                row_n.append(quantize_scalar(base + delta, compute_prec))
            s_next.append(row_n)
        s_curr = quantize_matrix(s_next, state_prec)
        if any(not math.isfinite(x) for row in s_curr for x in row):
            overflow_obs = True
        chunk_states.append(s_curr)
    return chunk_states, overflow_obs


def simulate_gdn_trajectory_drift(
    k_seq: Sequence[Sequence[float]], v_seq: Sequence[Sequence[float]], betas: Sequence[float],
    log_gs: Sequence[float], s0: Sequence[Sequence[float]],
    *, mode: str = "chunk16_wy", chunk_size: int = DEFAULT_CHUNK_SIZE, gemm_prec: str = "fp16",
    trisolve_prec: str = "fp32", state_prec: str = "fp32", compute_prec: str = "fp32",
) -> TrajectoryDriftReceipt:
    n_steps, d_val = len(k_seq), len(s0)
    if n_steps == 0 or d_val == 0:
        raise ValueError("trajectory and s0 must be non-empty")
    for idx, row in enumerate(s0):
        if len(row) != d_val:
            raise ValueError(f"s0[{idx}] length {len(row)} != head_dim {d_val}")
        for x in row:
            _require_finite_float(x, f"s0[{idx}]")
    key_gram_abs: list[list[list[float]]] | None = None
    if mode == "chunk16_wy":
        key_gram_abs = []
        for start in range(0, n_steps, chunk_size):
            clen = min(n_steps, start + chunk_size) - start
            key_gram_abs.append([
                [abs(sum(k_seq[start + r][di] * k_seq[start + c][di] for di in range(d_val))) for c in range(clen)]
                for r in range(clen)
            ])
    envelope = compute_gdn_state_envelope(
        [_vec_l2(r) for r in k_seq], [_vec_l2(r) for r in v_seq], betas, log_gs,
        head_dim=d_val, chunk_size=chunk_size, init_state_norm=_mat_fro(s0), init_error=0.0,
        mode=mode, gemm_prec=gemm_prec, trisolve_prec=trisolve_prec, state_prec=state_prec,
        compute_prec=compute_prec, key_gram_abs=key_gram_abs,
    )
    ref_states = gdn_sequential_fp64_trajectory(k_seq, v_seq, betas, log_gs, s0)
    if mode == "state_compressed":
        sim_chunks, ov = _simulate_quantized_sequential(k_seq, v_seq, betas, log_gs, s0, state_prec=state_prec, compute_prec=compute_prec, chunk_size=chunk_size)
    else:
        sim_chunks, ov = _simulate_quantized_chunk16_wy(k_seq, v_seq, betas, log_gs, s0, gemm_prec=gemm_prec, trisolve_prec=trisolve_prec, state_prec=state_prec, compute_prec=compute_prec, chunk_size=chunk_size)
    emp_errs = [_mat_diff_fro(s_sim, ref_states[c.end_step]) for c, s_sim in zip(envelope.chunk_summaries, sim_chunks)]
    env_bounds = [c.cumulative_error_bound for c in envelope.chunk_summaries]
    violations = sum(1 for e, b in zip(emp_errs, env_bounds) if not math.isfinite(e) or (math.isfinite(b) and e > b * (1.0 + 1e-11)))
    final_ref = _mat_fro(ref_states[-1])
    max_emp, max_env = max(emp_errs), max(env_bounds)
    tightness = (max_emp / max_env) if (max_env > 0.0 and math.isfinite(max_env)) else 0.0
    return TrajectoryDriftReceipt(
        mode, n_steps, d_val, chunk_size, gemm_prec, trisolve_prec, state_prec, compute_prec,
        envelope, tuple(emp_errs), tuple(env_bounds), final_ref, emp_errs[-1], max_emp, max_env,
        emp_errs[-1] / max(final_ref, 1e-12), envelope.final_rel_bound, tightness, violations, ov,
    )


def classify_precision_regime(
    k_norms: Sequence[float], v_norms: Sequence[float], betas: Sequence[float], log_gs: Sequence[float],
    *, head_dim: int = 128, chunk_size: int = DEFAULT_CHUNK_SIZE, init_state_norm: float = 0.0,
    max_rel_error: float = 5e-2, max_abs_error: float | None = None,
    max_spectral_step: float = 1.0, max_wy_amplification: float = 64.0,
) -> PrecisionGateDecision:
    rel_tol = _require_finite_float(max_rel_error, "max_rel_error", min_value=0.0)
    abs_tol = None if max_abs_error is None else _require_finite_float(max_abs_error, "max_abs_error", min_value=0.0)
    spec_cap = _require_finite_float(max_spectral_step, "max_spectral_step", min_value=0.0)
    wy_cap = _require_finite_float(max_wy_amplification, "max_wy_amplification", min_value=1.0)
    candidates = {
        label: compute_gdn_state_envelope(k_norms, v_norms, betas, log_gs, head_dim=head_dim, chunk_size=chunk_size, init_state_norm=init_state_norm, mode="chunk16_wy", gemm_prec=gp, trisolve_prec=tp, state_prec=sp, compute_prec="fp32")
        for label, (gp, tp, sp) in (("fp16_coopmat", ("fp16", "fp32", "fp32")), ("split16_f32", ("split16_f32", "fp32", "fp32")), ("fp32_state", ("fp32", "fp32", "fp32")))
    }
    state_envs = {
        sp: compute_gdn_state_envelope(k_norms, v_norms, betas, log_gs, head_dim=head_dim, chunk_size=chunk_size, init_state_norm=init_state_norm, mode="chunk16_wy", gemm_prec="fp16" if sp in ("fp16", "split16_f32") else "fp32", trisolve_prec="fp32", state_prec=sp, compute_prec="fp32")
        for sp in ("fp32", "split16_f32", "fp16", "bf16", "int8")
    }

    def _ok(env: GDNEnvelopeResult) -> bool:
        return (not env.overflow_risk) and math.isfinite(env.final_abs_bound) and math.isfinite(env.final_rel_bound) and env.final_rel_bound <= rel_tol and (abs_tol is None or env.final_abs_bound <= abs_tol)

    ref = candidates["fp32_state"]
    fails: list[str] = []
    if ref.max_step_rho > spec_cap:
        fails.append(f"expansive transition norm max_step_rho={ref.max_step_rho:.4f} > {spec_cap:.4f}")
    if ref.max_wy_amplification > wy_cap:
        fails.append(f"WY amplification {ref.max_wy_amplification:.2f} > {wy_cap:.2f}")
    if fails or not _ok(ref):
        if not _ok(ref):
            fails.append(f"fp32_state envelope exceeds budget (rel={ref.final_rel_bound:.3e} > tol={rel_tol:.3e})")
        return PrecisionGateDecision("unstable_fail_closed", tuple(fails), rel_tol, abs_tol, ref, candidates, state_envs)
    reasons: list[str] = []
    for label, verdict in (("fp16_coopmat", "safe_fp16_coopmat"), ("split16_f32", "require_split16_f32")):
        env = candidates[label]
        if _ok(env):
            reasons.append(f"{label} within budget (rel={env.final_rel_bound:.3e} <= {rel_tol:.3e})")
            return PrecisionGateDecision(verdict, tuple(reasons), rel_tol, abs_tol, env, candidates, state_envs)
        reasons.append(f"{label} rejected: {','.join(env.overflow_reasons) if env.overflow_risk else f'rel={env.final_rel_bound:.3e} > {rel_tol:.3e}'}")
    reasons.append(f"fp32_state within budget (rel={ref.final_rel_bound:.3e} <= {rel_tol:.3e})")
    return PrecisionGateDecision("require_fp32_state", tuple(reasons), rel_tol, abs_tol, ref, candidates, state_envs)


def run_self_test() -> dict[str, object]:
    k_seq, v_seq, betas, log_gs, s0 = generate_gdn_trajectory(32, 8, decay_regime="normal", beta_scale=0.65, seed=7)
    r_fp64 = simulate_gdn_trajectory_drift(k_seq, v_seq, betas, log_gs, s0, mode="chunk16_wy", gemm_prec="fp64", trisolve_prec="fp64", state_prec="fp64", compute_prec="fp64")
    if r_fp64.final_empirical_error > 1e-11:
        raise RuntimeError(f"self-test fp64 WY algebraic error too high: {r_fp64.final_empirical_error}")
    summary: dict[str, object] = {"fp64_wy_error": r_fp64.final_empirical_error}
    for mode, gp, tp, sp in (
        ("chunk16_wy", "fp16", "fp32", "fp32"), ("chunk16_wy", "split16_f32", "fp32", "fp32"), ("chunk16_wy", "fp16", "fp16", "fp32"),
        ("state_compressed", "fp32", "fp32", "fp16"), ("state_compressed", "fp32", "fp32", "bf16"), ("state_compressed", "fp32", "fp32", "int8"),
    ):
        rec = simulate_gdn_trajectory_drift(k_seq, v_seq, betas, log_gs, s0, mode=mode, gemm_prec=gp, trisolve_prec=tp, state_prec=sp, compute_prec="fp32")
        if rec.envelope_violations != 0:
            raise RuntimeError(f"self-test envelope violation in {(mode, gp, tp, sp)}: emp={rec.max_empirical_error} > env={rec.max_envelope_bound}")
        summary[f"{mode}:{gp}/{tp}/{sp}"] = {"emp_err": round(rec.final_empirical_error, 8), "env_bound": round(rec.envelope.final_abs_bound, 8), "tightness": round(rec.tightness_ratio, 4), "violations": rec.envelope_violations}
    gate_safe = classify_precision_regime([_vec_l2(r) for r in k_seq], [_vec_l2(r) for r in v_seq], betas, log_gs, head_dim=8, init_state_norm=_mat_fro(s0), max_rel_error=5e-2)
    gate_unstable = classify_precision_regime([1.6] * 16, [1.0] * 16, [1.0] * 16, [-0.01] * 16, head_dim=128)
    if gate_safe.verdict != "safe_fp16_coopmat" or gate_unstable.verdict != "unstable_fail_closed":
        raise RuntimeError(f"unexpected gates: safe={gate_safe.verdict}, unstable={gate_unstable.verdict}")
    summary["gate_safe"], summary["gate_unstable"] = gate_safe.verdict, gate_unstable.verdict
    return summary


def build_report_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for regime in ("normal", "weak", "extreme"):
        k_seq, v_seq, betas, log_gs, s0 = generate_gdn_trajectory(48, 8, decay_regime=regime, beta_scale=0.75, seed=42)
        for mode, gp, tp, sp in (
            ("chunk16_wy", "fp16", "fp32", "fp32"), ("chunk16_wy", "split16_f32", "fp32", "fp32"),
            ("chunk16_wy", "fp16", "fp16", "fp32"), ("chunk16_wy", "fp32", "fp32", "bf16"),
            ("chunk16_wy", "fp32", "fp32", "int8"), ("state_compressed", "fp32", "fp32", "fp16"),
            ("state_compressed", "fp32", "fp32", "bf16"), ("state_compressed", "fp32", "fp32", "int8"),
        ):
            rec = simulate_gdn_trajectory_drift(k_seq, v_seq, betas, log_gs, s0, mode=mode, gemm_prec=gp, trisolve_prec=tp, state_prec=sp, compute_prec="fp32")
            rows.append({
                "regime": regime, "mode": mode, "prec": f"{gp}/{tp}/{sp}",
                "final_norm_fp64": round(rec.final_state_norm_fp64, 6), "max_emp_err": rec.max_empirical_error,
                "max_env_bound": rec.max_envelope_bound, "rel_emp": rec.relative_empirical_error,
                "rel_env": rec.relative_envelope_bound, "tightness": round(rec.tightness_ratio, 4), "violations": rec.envelope_violations,
            })
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FlashQLA / Chunk-16 GDN state-summary error envelope & regime gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    payload: dict[str, object] = {}
    if args.self_test or not args.report:
        st = run_self_test()
        payload["self_test"] = st
        if not args.json:
            print(f"[PASS] self-test: fp64_wy_err={st['fp64_wy_error']:.2e}, gates=({st['gate_safe']}, {st['gate_unstable']})")
    if args.report:
        rows = build_report_rows()
        payload["report"] = rows
        if not args.json:
            print(f"{'Regime':<9} {'Mode':<17} {'Gemm/Tri/State':<19} {'EmpErr':>11} {'EnvBound':>11} {'RelEmp':>10} {'Tight':>7} {'Viol':>4}")
            for r in rows:
                print(f"{r['regime']:<9} {r['mode']:<17} {r['prec']:<19} {r['max_emp_err']:>11.3e} {r['max_env_bound']:>11.3e} {r['rel_emp']:>10.3e} {r['tightness']:>7.4f} {r['violations']:>4d}")
    if args.json:
        print(_lc.serialize_json_strict(payload, trailing_nl=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
