#!/usr/bin/env python3
"""
Closed-form and empirical state-summary error envelopes for GATED_DELTA_NET.

Primary algorithmic sources:
  - QwenLM/FlashQLA (MIT): state-summary quantization and chunked state
    compression error budgeting under decay and Delta-rule transitions.
  - Sandrune Beat 4 (tools/sandrune/gdn_chunk_oracle.py): chunk-16 two-8x8
    WY triangular solve with prefix-difference decay exp(G_r - G_c) and
    mixed-precision GEMM / SPLIT16 / FP32 state accumulation.

Pure Python standard library only (zero numpy/third-party deps, zero bare assert).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import random
import struct
import sys
from typing import Sequence

DEFAULT_CHUNK_SIZE = 16
FP16_MAX_FINITE = 65504.0
FP16_OVERFLOW_THRESHOLD = 65520.0
BF16_MAX_FINITE = 3.3895313892515355e38
FP32_MAX_FINITE = 3.4028234663852886e38
_MAX_SAFE_EXP_ARG = 700.0


@dataclass(frozen=True)
class PrecisionSpec:
    """Floating-point or rowwise integer mantissa precision parameters."""

    name: str
    mantissa_bits: int
    unit_roundoff: float
    max_finite: float
    min_normal: float
    subnormal_floor: float
    is_int_rowwise: bool = False

    def matrix_rel_eps(self, head_dim: int) -> float:
        """Return Frobenius relative error constant for a d-column row/matrix."""
        if self.is_int_rowwise:
            # Symmetric INT8 per-row quantization: |err_ij| <= row_amax / 254,
            # summing d columns gives ||Delta row||_2 <= sqrt(d)/254 * ||row||_2.
            return (math.sqrt(float(head_dim)) / 254.0) + 1e-12
        return self.unit_roundoff

    def vector_rel_eps(self) -> float:
        """Return Euclidean relative error constant for a d-vector."""
        if self.is_int_rowwise:
            return (1.0 / 254.0) + 1e-12
        return self.unit_roundoff


PRECISION_SPECS: dict[str, PrecisionSpec] = {
    "fp64": PrecisionSpec(
        name="fp64",
        mantissa_bits=53,
        unit_roundoff=2.0**-53,
        max_finite=1.7976931348623157e308,
        min_normal=2.0**-1022,
        subnormal_floor=2.0**-1075,
    ),
    "fp32": PrecisionSpec(
        name="fp32",
        mantissa_bits=24,
        unit_roundoff=2.0**-24,
        max_finite=FP32_MAX_FINITE,
        min_normal=2.0**-126,
        subnormal_floor=2.0**-150,
    ),
    "split16_f32": PrecisionSpec(
        name="split16_f32",
        mantissa_bits=22,
        unit_roundoff=2.0**-21,
        max_finite=FP16_MAX_FINITE,
        min_normal=2.0**-14,
        subnormal_floor=2.0**-25,
    ),
    "fp16": PrecisionSpec(
        name="fp16",
        mantissa_bits=11,
        unit_roundoff=2.0**-11,
        max_finite=FP16_MAX_FINITE,
        min_normal=2.0**-14,
        subnormal_floor=2.0**-25,
    ),
    "bf16": PrecisionSpec(
        name="bf16",
        mantissa_bits=8,
        unit_roundoff=2.0**-8,
        max_finite=BF16_MAX_FINITE,
        min_normal=2.0**-126,
        subnormal_floor=2.0**-134,
    ),
    "int8": PrecisionSpec(
        name="int8",
        mantissa_bits=7,
        unit_roundoff=1.0 / 254.0,
        max_finite=FP32_MAX_FINITE,
        min_normal=0.0,
        subnormal_floor=0.0,
        is_int_rowwise=True,
    ),
}


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__}: {value!r})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {value})")
    return value


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number (got {type(value).__name__}: {value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite (got {value!r})")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {result})")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {result})")
    return result


def _require_precision(name: object, role: str) -> PrecisionSpec:
    if not isinstance(name, str) or name not in PRECISION_SPECS:
        valid = ", ".join(sorted(PRECISION_SPECS))
        raise ValueError(f"{role} must be one of ({valid}); got {name!r}")
    return PRECISION_SPECS[name]


def _require_seq(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence (got {type(value).__name__})")
    return value


def _gamma(n: int, u: float) -> float:
    """Higham cumulative rounding factor (n * u) / (1 - n * u), inf when n * u >= 1."""
    nu = float(n) * u
    if nu >= 1.0:
        return math.inf
    return nu / (1.0 - nu)


def _safe_exp(x: float, name: str = "log_g") -> float:
    val = _require_finite_float(x, name, max_value=_MAX_SAFE_EXP_ARG)
    return math.exp(val)


def quantize_fp32(x: float) -> float:
    """Round finite/inf float to IEEE-754 binary32 in pure Python."""
    if not math.isfinite(x):
        return x
    if abs(x) > 3.4028235677973366e38:
        return math.copysign(math.inf, x)
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def quantize_fp16(x: float) -> float:
    """Round float to IEEE-754 binary16 with explicit overflow boundary guard."""
    if math.isnan(x):
        return math.nan
    if math.isinf(x):
        return x
    if abs(x) >= FP16_OVERFLOW_THRESHOLD:
        return math.copysign(math.inf, x)
    return float(struct.unpack("<e", struct.pack("<e", x))[0])


def quantize_bf16(x: float) -> float:
    """Round float to IEEE bfloat16 (round-to-nearest-even on top 16 bits of fp32)."""
    if math.isnan(x):
        return math.nan
    if math.isinf(x):
        return x
    x32 = quantize_fp32(x)
    if not math.isfinite(x32):
        return x32
    raw = struct.unpack("<I", struct.pack("<f", x32))[0]
    if (raw & 0x7FFFFFFF) == 0:
        return x32
    lsb = (raw >> 16) & 1
    rounded = (raw + 0x7FFF + lsb) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", rounded))[0])


def quantize_split16(x: float) -> float:
    """Beat 4 SPLIT16 pair quantization: hi=fp16(x), lo=fp16(x-hi), sum=hi+lo."""
    hi = quantize_fp16(x)
    if not math.isfinite(hi):
        return hi
    lo = quantize_fp16(x - hi)
    return hi + lo


def quantize_scalar(x: float, precision: str) -> float:
    """Quantize a scalar to the named floating-point precision."""
    if precision == "fp64":
        return float(x)
    if precision == "fp32":
        return quantize_fp32(x)
    if precision == "fp16":
        return quantize_fp16(x)
    if precision == "bf16":
        return quantize_bf16(x)
    if precision == "split16_f32":
        return quantize_split16(x)
    if precision == "int8":
        if not math.isfinite(x):
            return x
        return float(x)
    raise ValueError(f"Unsupported scalar precision: {precision!r}")


def quantize_vector(vec: Sequence[float], precision: str) -> list[float]:
    """Quantize a 1-D vector in pure Python according to precision."""
    if precision == "int8":
        amax = max((abs(v) for v in vec), default=0.0)
        if not math.isfinite(amax):
            return [math.nan for _ in vec]
        if amax == 0.0:
            return [0.0 for _ in vec]
        scale = amax / 127.0
        inv_scale = 127.0 / amax
        out: list[float] = []
        for v in vec:
            q = int(round(v * inv_scale))
            q = max(-127, min(127, q))
            out.append(float(q) * scale)
        return out
    return [quantize_scalar(v, precision) for v in vec]


def quantize_matrix(mat: Sequence[Sequence[float]], precision: str) -> list[list[float]]:
    """Quantize a 2-D matrix (rowwise symmetric scaling for int8, entrywise for float)."""
    return [quantize_vector(row, precision) for row in mat]


def step_operator_norm(log_g: float, beta: float, k_norm: float) -> float:
    """
    Exact spectral norm of the single-step GDN transition operator
    A_t = exp(log_g) * (I - beta * k k^T):

        ||A_t||_2 = exp(log_g) * max(1, |1 - beta * ||k||_2^2|).
    """
    g_exp = _safe_exp(log_g, "log_g")
    beta_v = _require_finite_float(beta, "beta", min_value=0.0)
    k_v = _require_finite_float(k_norm, "k_norm", min_value=0.0)
    householder_spec = max(1.0, abs(1.0 - beta_v * (k_v * k_v)))
    return g_exp * householder_spec


@dataclass(frozen=True)
class ChunkEnvelopeStep:
    """Per-chunk error budget summary for GDN state-error envelope."""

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
    """Complete closed-form GDN state-error envelope across a trajectory."""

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
    """Fail-closed precision regime selection for Chunk-16 GDN / FlashQLA."""

    verdict: str
    reasons: tuple[str, ...]
    tolerance_rel: float
    tolerance_abs: float | None
    selected_envelope: GDNEnvelopeResult
    candidates: dict[str, GDNEnvelopeResult]
    state_compression_envelopes: dict[str, GDNEnvelopeResult]


@dataclass(frozen=True)
class TrajectoryDriftReceipt:
    """Comparison of exact FP64 GDN trajectory against quantized simulator & envelope."""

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
        prod = quantize_scalar(av * bv, prec)
        acc = quantize_scalar(acc + prod, prec)
    return acc


def _vec_l2(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _mat_fro(mat: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(x * x for row in mat for x in row))


def _mat_diff_fro(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    total = 0.0
    for ra, rb in zip(a, b):
        for va, vb in zip(ra, rb):
            d = va - vb
            total += d * d
    return math.sqrt(total)


def _solve_lower_unit_block(
    l_mat: Sequence[Sequence[float]],
    rhs: Sequence[Sequence[float]],
    prec: str,
) -> list[list[float]]:
    """Solve (I + L) U = rhs where L is strictly lower triangular in prec."""
    c_len = len(rhs)
    d_dim = len(rhs[0]) if c_len > 0 else 0
    u_out = [[0.0] * d_dim for _ in range(c_len)]
    for r in range(c_len):
        for j in range(d_dim):
            acc = quantize_scalar(rhs[r][j], prec)
            for c in range(r):
                term = quantize_scalar(l_mat[r][c] * u_out[c][j], prec)
                acc = quantize_scalar(acc - term, prec)
            u_out[r][j] = acc
    return u_out


def _solve_chunk_wy_two_8x8(
    l_mat: Sequence[Sequence[float]],
    rhs: Sequence[Sequence[float]],
    prec: str,
) -> list[list[float]]:
    """
    Solve (I + L) U = rhs using Beat 4's split two-8x8 + 8x8 off-diagonal GEMM.
    """
    c_len = len(rhs)
    if c_len == 0:
        return []
    d_dim = len(rhs[0])
    if c_len <= 8:
        return _solve_lower_unit_block(l_mat, rhs, prec)

    c0 = 8
    l00 = [row[:c0] for row in l_mat[:c0]]
    u_top = _solve_lower_unit_block(l00, rhs[:c0], prec)

    c1 = c_len - c0
    rhs_bot = [[0.0] * d_dim for _ in range(c1)]
    for r in range(c1):
        l_row = l_mat[c0 + r]
        for j in range(d_dim):
            dot_val = 0.0
            for c in range(c0):
                prod = quantize_scalar(l_row[c] * u_top[c][j], prec)
                dot_val = quantize_scalar(dot_val + prod, prec)
            rhs_bot[r][j] = quantize_scalar(rhs[c0 + r][j] - dot_val, prec)

    l11 = [row[c0:c_len] for row in l_mat[c0:c_len]]
    u_bot = _solve_lower_unit_block(l11, rhs_bot, prec)
    return u_top + u_bot


def _validate_envelope_inputs(
    k_norms: Sequence[float],
    v_norms: Sequence[float],
    betas: Sequence[float],
    log_gs: Sequence[float],
    *,
    head_dim: int,
    chunk_size: int,
    init_state_norm: float,
    init_error: float,
    mode: str,
    gemm_prec: str,
    trisolve_prec: str,
    state_prec: str,
    compute_prec: str,
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    int,
    int,
    float,
    float,
    PrecisionSpec,
    PrecisionSpec,
    PrecisionSpec,
    PrecisionSpec,
]:
    if mode not in ("state_compressed", "chunk16_wy"):
        raise ValueError(f"mode must be 'state_compressed' or 'chunk16_wy' (got {mode!r})")
    d_val = _require_int(head_dim, "head_dim", min_value=1)
    c_val = _require_int(chunk_size, "chunk_size", min_value=1, max_value=64)
    init_s = _require_finite_float(init_state_norm, "init_state_norm", min_value=0.0)
    init_e = _require_finite_float(init_error, "init_error", min_value=0.0)

    spec_gemm = _require_precision(gemm_prec, "gemm_prec")
    spec_tri = _require_precision(trisolve_prec, "trisolve_prec")
    spec_state = _require_precision(state_prec, "state_prec")
    spec_comp = _require_precision(compute_prec, "compute_prec")

    kn_seq = _require_seq(k_norms, "k_norms")
    vn_seq = _require_seq(v_norms, "v_norms")
    bt_seq = _require_seq(betas, "betas")
    lg_seq = _require_seq(log_gs, "log_gs")
    n_steps = len(kn_seq)
    if n_steps == 0:
        raise ValueError("trajectory must contain at least 1 step")
    if len(vn_seq) != n_steps or len(bt_seq) != n_steps or len(lg_seq) != n_steps:
        raise ValueError("k_norms, v_norms, betas, and log_gs must have equal length")

    kn = tuple(_require_finite_float(x, f"k_norms[{i}]", min_value=0.0) for i, x in enumerate(kn_seq))
    vn = tuple(_require_finite_float(x, f"v_norms[{i}]", min_value=0.0) for i, x in enumerate(vn_seq))
    bt = tuple(_require_finite_float(x, f"betas[{i}]", min_value=0.0) for i, x in enumerate(bt_seq))
    lg = tuple(
        _require_finite_float(x, f"log_gs[{i}]", max_value=_MAX_SAFE_EXP_ARG)
        for i, x in enumerate(lg_seq)
    )
    return kn, vn, bt, lg, d_val, c_val, init_s, init_e, spec_gemm, spec_tri, spec_state, spec_comp


def _validate_key_gram_abs(
    key_gram_abs: Sequence[Sequence[Sequence[float]]] | None,
    n_steps: int,
    c_val: int,
) -> tuple[tuple[tuple[float, ...], ...], ...] | None:
    """Validate optional per-chunk |k_r^T k_c| matrices."""
    if key_gram_abs is None:
        return None
    outer = _require_seq(key_gram_abs, "key_gram_abs")
    num_chunks = (n_steps + c_val - 1) // c_val
    if len(outer) != num_chunks:
        raise ValueError(
            f"key_gram_abs chunk count ({len(outer)}) != expected ({num_chunks})"
        )
    validated_chunks: list[tuple[tuple[float, ...], ...]] = []
    for chunk_idx, start in enumerate(range(0, n_steps, c_val)):
        clen = min(n_steps, start + c_val) - start
        mat_seq = _require_seq(outer[chunk_idx], f"key_gram_abs[{chunk_idx}]")
        if len(mat_seq) != clen:
            raise ValueError(
                f"key_gram_abs[{chunk_idx}] rows ({len(mat_seq)}) != chunk_len ({clen})"
            )
        rows: list[tuple[float, ...]] = []
        for r in range(clen):
            row_seq = _require_seq(mat_seq[r], f"key_gram_abs[{chunk_idx}][{r}]")
            if len(row_seq) != clen:
                raise ValueError(
                    f"key_gram_abs[{chunk_idx}][{r}] cols ({len(row_seq)}) != chunk_len ({clen})"
                )
            rows.append(
                tuple(
                    _require_finite_float(
                        row_seq[c], f"key_gram_abs[{chunk_idx}][{r}][{c}]", min_value=0.0
                    )
                    for c in range(clen)
                )
            )
        validated_chunks.append(tuple(rows))
    return tuple(validated_chunks)


def compute_gdn_state_envelope(
    k_norms: Sequence[float],
    v_norms: Sequence[float],
    betas: Sequence[float],
    log_gs: Sequence[float],
    *,
    head_dim: int = 128,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    init_state_norm: float = 0.0,
    init_error: float = 0.0,
    mode: str = "chunk16_wy",
    gemm_prec: str = "fp16",
    trisolve_prec: str = "fp32",
    state_prec: str = "fp32",
    compute_prec: str = "fp32",
    key_gram_abs: Sequence[Sequence[Sequence[float]]] | None = None,
) -> GDNEnvelopeResult:
    """
    Compute rigorous closed-form worst-case Frobenius drift envelope for GDN.

    Supports both:
      - `state_compressed`: per-step compute in `compute_prec` + state carry
        quantized to `state_prec` every token (FlashQLA step summary model).
      - `chunk16_wy`: chunk-C WY triangular decomposition with `gemm_prec` matrix
        operands, `trisolve_prec` forward substitution, `compute_prec` outer-
        product carry, and `state_prec` compression only at chunk boundaries.
        When `key_gram_abs` (`|k_r^T k_c|` per chunk) is provided, tightens
        off-diagonal `L_{r,c}` bounds instead of assuming rank-1 alignment.
    """
    (
        kn,
        vn,
        bt,
        lg,
        d_val,
        c_val,
        init_s,
        init_e,
        spec_gemm,
        spec_tri,
        spec_state,
        spec_comp,
    ) = _validate_envelope_inputs(
        k_norms,
        v_norms,
        betas,
        log_gs,
        head_dim=head_dim,
        chunk_size=chunk_size,
        init_state_norm=init_state_norm,
        init_error=init_error,
        mode=mode,
        gemm_prec=gemm_prec,
        trisolve_prec=trisolve_prec,
        state_prec=state_prec,
        compute_prec=compute_prec,
    )
    n_steps = len(kn)
    validated_gram = _validate_key_gram_abs(key_gram_abs, n_steps, c_val)
    sqrt_d = math.sqrt(float(d_val))
    d_float = float(d_val)
    rhos = [step_operator_norm(lg[t], bt[t], kn[t]) for t in range(n_steps)]
    max_step_rho = max(rhos)
    cum_spectral = 1.0
    for rho in rhos:
        cum_spectral *= rho

    m_curr = init_s
    e_curr = init_e
    max_state_bound = init_s
    max_wy_amp = 1.0
    overflow_reasons: list[str] = []
    chunk_rows: list[ChunkEnvelopeStep] = []

    def _flag_overflow(reason: str) -> None:
        if reason not in overflow_reasons:
            overflow_reasons.append(reason)

    if init_s + init_e > spec_state.max_finite:
        _flag_overflow(f"initial state exceeds {spec_state.name} max_finite")

    u_c = spec_comp.unit_roundoff
    sub_c = spec_comp.subnormal_floor
    eps_state_mat = spec_state.matrix_rel_eps(d_val)
    sub_state = spec_state.subnormal_floor

    if mode == "state_compressed":
        g_2_c = _gamma(2, u_c)
        g_d_c = _gamma(d_val, u_c)
        g_dc = _gamma(d_val + 1, u_c)
        for start in range(0, n_steps, c_val):
            end = min(n_steps, start + c_val)
            chunk_rho = 1.0
            local_acc = 0.0
            for t in range(start, end):
                g_t = math.exp(lg[t])
                rho_t = rhos[t]
                k_t = kn[t]
                v_t = vn[t]
                b_t = bt[t]
                hat_m_prev = m_curr + e_curr

                dk = spec_comp.vector_rel_eps() * k_t + sqrt_d * sub_c
                dv = spec_comp.vector_rel_eps() * v_t + sqrt_d * sub_c
                db = u_c * b_t + sub_c
                dg = u_c * g_t + sub_c
                k_hat = k_t + dk
                v_hat = v_t + dv
                b_hat = b_t + db

                # S_dec = Q_c(S_hat * Q_c(g_t))
                err_dec = (
                    g_t * u_c * hat_m_prev
                    + dg * hat_m_prev * (1.0 + u_c)
                    + d_float * sub_c
                )
                s_dec_norm = g_t * hat_m_prev + err_dec

                # kv = dot_c(k_c, S_dec)
                err_kv = (
                    g_dc * k_hat * s_dec_norm
                    + k_t * err_dec
                    + dk * s_dec_norm
                    + sqrt_d * float(d_val + 1) * sub_c
                )
                kv_exact = k_t * g_t * hat_m_prev
                kv_hat = kv_exact + err_kv

                # delta = Q_c(Q_c(v_c - kv) * beta_c)
                diff_vk_norm = v_t + kv_exact
                diff_vk_err = dv + err_kv + u_c * (v_hat + kv_hat) + sqrt_d * sub_c
                delta_exact = b_t * diff_vk_norm
                delta_err = (
                    b_hat * diff_vk_err
                    + db * diff_vk_norm
                    + u_c * (b_hat * (diff_vk_norm + diff_vk_err))
                    + sqrt_d * 2.0 * sub_c
                )
                delta_hat = delta_exact + delta_err

                # S_tmp = Q_c(S_dec + Q_c(k_c * delta))
                outer_err = (
                    k_hat * delta_err
                    + dk * delta_exact
                    + u_c * (k_hat * delta_hat)
                    + d_float * sub_c
                )
                s_tmp_bound = s_dec_norm + k_hat * delta_hat + outer_err
                eta_comp = (
                    err_dec
                    + outer_err
                    + g_2_c * s_tmp_bound
                    + d_float * 2.0 * sub_c
                )

                m_next = rho_t * m_curr + b_t * k_t * v_t
                s_tmp_tight_bound = min(s_tmp_bound, m_next + rho_t * e_curr + eta_comp)
                if not math.isfinite(s_tmp_tight_bound) or s_tmp_tight_bound > spec_comp.max_finite:
                    _flag_overflow(f"step {t} compute state exceeds {spec_comp.name} max_finite")
                if s_tmp_tight_bound > spec_state.max_finite:
                    _flag_overflow(f"step {t} compressed state exceeds {spec_state.name} max_finite")

                eta_compress = eps_state_mat * s_tmp_tight_bound + d_float * sub_state
                eta_t = eta_comp + eta_compress

                m_curr = m_next
                e_curr = rho_t * e_curr + eta_t
                chunk_rho *= rho_t
                local_acc = rho_t * local_acc + eta_t
                if m_curr > max_state_bound:
                    max_state_bound = m_curr
                if (not math.isfinite(g_d_c)) or (not math.isfinite(e_curr)):
                    _flag_overflow(f"step {t} cumulative bound overflowed")

            chunk_rows.append(
                ChunkEnvelopeStep(
                    chunk_index=start // c_val,
                    start_step=start,
                    end_step=end - 1,
                    spectral_amp=chunk_rho,
                    wy_amplification=1.0,
                    state_norm_bound=m_curr,
                    local_error_bound=local_acc,
                    cumulative_error_bound=e_curr,
                    overflow_risk=bool(overflow_reasons),
                )
            )
    else:
        eps_gemm_vec = spec_gemm.vector_rel_eps()
        eps_gemm_mat = spec_gemm.matrix_rel_eps(d_val)
        sub_g = spec_gemm.subnormal_floor
        u_tri = spec_tri.unit_roundoff
        sub_tri = spec_tri.subnormal_floor
        g_2_tri = _gamma(2, u_tri)
        g_4_tri = _gamma(4, u_tri)
        g_5_tri = _gamma(5, u_tri)
        g_d_c = _gamma(d_val, u_c)
        g_2_c = _gamma(2, u_c)
        # Step rounding for intermediate GEMM input & chunk accumulation.
        for start in range(0, n_steps, c_val):
            end = min(n_steps, start + c_val)
            clen = end - start
            hat_m0 = m_curr + e_curr
            if hat_m0 > spec_gemm.max_finite:
                _flag_overflow(f"chunk {start // c_val} input state exceeds {spec_gemm.name} max_finite")

            # Exact prefix sums G_r = sum_{j=0}^r log_g[start + j] inside chunk.
            prefix_g: list[float] = []
            acc_g = 0.0
            for offset in range(clen):
                acc_g += lg[start + offset]
                prefix_g.append(acc_g)

            # Input quantization error bounds in gemm_prec.
            dk = [eps_gemm_vec * kn[start + r] + sqrt_d * sub_g for r in range(clen)]
            dv = [spec_tri.vector_rel_eps() * vn[start + r] + sqrt_d * sub_tri for r in range(clen)]
            k_til = [kn[start + r] + dk[r] for r in range(clen)]
            d_s0 = eps_gemm_mat * hat_m0 + d_float * sub_g
            s0_til = hat_m0 + d_s0

            # Build bounds for strictly lower triangular L_{r,c} and perturbations eL_{r,c}.
            m_l = [[0.0] * clen for _ in range(clen)]
            tilde_m_l = [[0.0] * clen for _ in range(clen)]
            e_l = [[0.0] * clen for _ in range(clen)]
            for r in range(clen):
                b_r = bt[start + r]
                for c in range(r):
                    diff_g = prefix_g[r] - prefix_g[c]
                    if diff_g > _MAX_SAFE_EXP_ARG:
                        _flag_overflow(f"chunk {start // c_val} decay exp(G_r - G_c) overflows")
                        dec_rc = math.inf
                    else:
                        dec_rc = math.exp(diff_g)
                    w_rc = b_r * dec_rc
                    gram_rc = (
                        kn[start + r] * kn[start + c]
                        if validated_gram is None
                        else min(kn[start + r] * kn[start + c], validated_gram[start // c_val][r][c])
                    )
                    base_ml = w_rc * gram_rc
                    # Error in dot_c(k_g[r], k_g[c]) plus trisolve scalar ops.
                    e_dot = (
                        kn[start + r] * dk[c]
                        + dk[r] * k_til[c]
                        + g_d_c * k_til[r] * k_til[c]
                        + d_float * sub_c
                    )
                    err_l_rc = (
                        w_rc * e_dot
                        + g_4_tri * (base_ml + w_rc * e_dot)
                        + 3.0 * sub_tri
                    )
                    m_l[r][c] = base_ml
                    e_l[r][c] = err_l_rc
                    tilde_m_l[r][c] = base_ml + err_l_rc

            # Forward-substitution amplification phi_r = 1 + sum_{c<r} m_l[r][c] * phi_c.
            phi = [1.0] * clen
            for r in range(clen):
                phi[r] = 1.0 + sum(m_l[r][c] * phi[c] for c in range(r))
            chunk_wy_amp = max(phi)
            if chunk_wy_amp > max_wy_amp:
                max_wy_amp = chunk_wy_amp

            # Right-hand side R_r = beta_r * (v_r - exp(G_r) * k_r^T S_0) and error eR_r.
            r_bound = [0.0] * clen
            e_r = [0.0] * clen
            for r in range(clen):
                b_r = bt[start + r]
                k_r = kn[start + r]
                v_r = vn[start + r]
                g_decay = math.exp(prefix_g[r])
                r_exact_norm = b_r * (v_r + g_decay * k_r * hat_m0)
                e_ks = (
                    k_r * d_s0
                    + dk[r] * s0_til
                    + g_d_c * k_til[r] * s0_til
                    + sqrt_d * d_float * sub_c
                )
                e_sub_term = dv[r] + g_decay * e_ks + g_2_tri * g_decay * (k_til[r] * s0_til + e_ks)
                err_r_val = (
                    b_r * e_sub_term
                    + g_5_tri * (r_exact_norm + b_r * e_sub_term)
                    + sqrt_d * 4.0 * sub_tri
                )
                r_bound[r] = r_exact_norm
                e_r[r] = err_r_val
                if r_exact_norm + err_r_val > spec_tri.max_finite:
                    _flag_overflow(f"chunk {start // c_val} RHS exceeds {spec_tri.name} max_finite")

            # Rowwise induction for exact ||U_r|| <= u_bound[r] and error e_u[r].
            u_bound = [0.0] * clen
            e_u = [0.0] * clen
            u_hat_bound = [0.0] * clen
            g_solve_tri = _gamma(clen + 3, u_tri)
            for r in range(clen):
                u_bound[r] = r_bound[r] + sum(m_l[r][c] * u_bound[c] for c in range(r))
                sum_el_u = sum(e_l[r][c] * u_bound[c] for c in range(r))
                sum_l_uhat = sum(tilde_m_l[r][c] * u_hat_bound[c] for c in range(r))
                rhs_err = (
                    e_r[r]
                    + sum_el_u
                    + g_solve_tri * (r_bound[r] + e_r[r] + sum_l_uhat)
                    + sqrt_d * float(clen + 3) * sub_tri
                )
                e_u[r] = rhs_err + sum(tilde_m_l[r][c] * e_u[c] for c in range(r))
                u_hat_bound[r] = u_bound[r] + e_u[r]
                if u_hat_bound[r] > spec_tri.max_finite:
                    _flag_overflow(f"chunk {start // c_val} U[{r}] exceeds {spec_tri.name} max_finite")
                if u_hat_bound[r] > spec_gemm.max_finite:
                    _flag_overflow(f"chunk {start // c_val} U[{r}] exceeds {spec_gemm.name} max_finite")

            # Inter-chunk state carry: S_next = exp(G_{C-1}) * S_0 + K_dec^T U.
            g_end = prefix_g[clen - 1]
            g_total_decay = math.exp(g_end)
            g_carry_c = _gamma(clen + 3, u_c)
            eta_comp = 0.0
            wy_carry_norm = g_total_decay * hat_m0
            for r in range(clen):
                diff_end = g_end - prefix_g[r]
                if diff_end > _MAX_SAFE_EXP_ARG:
                    _flag_overflow(f"chunk {start // c_val} tail decay exp(G_end - G_r) overflows")
                    d_r = math.inf
                else:
                    d_r = math.exp(diff_end)
                k_r = kn[start + r]
                k_dec_r = d_r * k_r
                dk_dec_r = (
                    d_r * dk[r]
                    + g_2_c * k_dec_r
                    + eps_gemm_vec * (k_dec_r + d_r * dk[r])
                    + sqrt_d * 2.0 * sub_g
                )
                du_r = (
                    e_u[r]
                    + eps_gemm_vec * u_hat_bound[r]
                    + sqrt_d * sub_g
                )
                u_g_hat_r = u_hat_bound[r] + eps_gemm_vec * u_hat_bound[r] + sqrt_d * sub_g
                k_dec_til_r = k_dec_r + dk_dec_r
                eta_comp += k_dec_r * du_r + dk_dec_r * u_g_hat_r
                wy_carry_norm += k_dec_til_r * u_g_hat_r

            eta_comp += (
                g_carry_c * (g_total_decay * hat_m0 + wy_carry_norm)
                + g_total_decay * u_c * hat_m0
                + d_float * float(clen + 4) * sub_c
            )

            # Exact spectral propagation across the clen steps inside chunk.
            chunk_rho = 1.0
            m_step = m_curr
            for offset in range(clen):
                t = start + offset
                rho_t = rhos[t]
                chunk_rho *= rho_t
                m_step = rho_t * m_step + bt[t] * kn[t] * vn[t]
                if m_step > max_state_bound:
                    max_state_bound = m_step

            s_accum_tight = min(wy_carry_norm + eta_comp, m_step + chunk_rho * e_curr + eta_comp)
            if not math.isfinite(s_accum_tight) or s_accum_tight > spec_comp.max_finite:
                _flag_overflow(f"chunk {start // c_val} accum state exceeds {spec_comp.name} max_finite")
            if s_accum_tight > spec_state.max_finite:
                _flag_overflow(f"chunk {start // c_val} carry state exceeds {spec_state.name} max_finite")

            eta_compress = eps_state_mat * s_accum_tight + d_float * sub_state
            eta_chunk = eta_comp + eta_compress

            m_curr = m_step
            e_curr = chunk_rho * e_curr + eta_chunk
            if not math.isfinite(e_curr):
                _flag_overflow(f"chunk {start // c_val} cumulative bound overflowed")

            chunk_rows.append(
                ChunkEnvelopeStep(
                    chunk_index=start // c_val,
                    start_step=start,
                    end_step=end - 1,
                    spectral_amp=chunk_rho,
                    wy_amplification=chunk_wy_amp,
                    state_norm_bound=m_curr,
                    local_error_bound=eta_chunk,
                    cumulative_error_bound=e_curr,
                    overflow_risk=bool(overflow_reasons),
                )
            )

    rel_bound = e_curr / max(m_curr, 1e-12)
    return GDNEnvelopeResult(
        mode=mode,
        num_steps=n_steps,
        head_dim=d_val,
        chunk_size=c_val,
        gemm_prec=spec_gemm.name,
        trisolve_prec=spec_tri.name,
        state_prec=spec_state.name,
        compute_prec=spec_comp.name,
        init_state_norm=init_s,
        max_step_rho=max_step_rho,
        cumulative_spectral_product=cum_spectral,
        max_wy_amplification=max_wy_amp,
        max_state_norm_bound=max_state_bound,
        final_state_norm_bound=m_curr,
        final_abs_bound=e_curr,
        final_rel_bound=rel_bound,
        overflow_risk=bool(overflow_reasons),
        overflow_reasons=tuple(overflow_reasons),
        stable_contractive=(max_step_rho <= 1.0),
        chunk_summaries=tuple(chunk_rows),
    )


def generate_gdn_trajectory(
    num_steps: int,
    head_dim: int,
    *,
    decay_regime: str = "normal",
    log_g_range: tuple[float, float] | None = None,
    beta_scale: float = 0.75,
    k_norm_scale: float = 0.9,
    v_norm_scale: float = 1.0,
    init_state_scale: float = 0.25,
    seed: int = 42,
) -> tuple[
    list[list[float]],
    list[list[float]],
    list[float],
    list[float],
    list[list[float]],
]:
    """Generate deterministic pure-Python GDN sequence (K, V, beta, log_g, S0)."""
    n_steps = _require_int(num_steps, "num_steps", min_value=1)
    d_val = _require_int(head_dim, "head_dim", min_value=1)
    beta_v = _require_finite_float(beta_scale, "beta_scale", min_value=0.0)
    k_sc = _require_finite_float(k_norm_scale, "k_norm_scale", min_value=0.0)
    v_sc = _require_finite_float(v_norm_scale, "v_norm_scale", min_value=0.0)
    s0_sc = _require_finite_float(init_state_scale, "init_state_scale", min_value=0.0)
    seed_i = _require_int(seed, "seed")

    preset_ranges = {
        "normal": (-0.5, -0.02),
        "weak": (-0.01, -0.0005),
        "extreme": (-6.0, -2.0),
        "expansive_decay": (0.04, 0.12),
    }
    if log_g_range is not None:
        rg_seq = _require_seq(log_g_range, "log_g_range")
        if len(rg_seq) != 2:
            raise ValueError("log_g_range must have length 2")
        g_lo = _require_finite_float(rg_seq[0], "log_g_range[0]", max_value=_MAX_SAFE_EXP_ARG)
        g_hi = _require_finite_float(rg_seq[1], "log_g_range[1]", min_value=g_lo, max_value=_MAX_SAFE_EXP_ARG)
    else:
        if decay_regime not in preset_ranges:
            valid = ", ".join(sorted(preset_ranges))
            raise ValueError(f"decay_regime must be one of ({valid}); got {decay_regime!r}")
        g_lo, g_hi = preset_ranges[decay_regime]

    rng = random.Random(seed_i)
    k_seq: list[list[float]] = []
    v_seq: list[list[float]] = []
    betas: list[float] = []
    log_gs: list[float] = []

    for _t in range(n_steps):
        raw_k = [rng.gauss(0.0, 1.0) for _ in range(d_val)]
        nrm_k = _vec_l2(raw_k) or 1.0
        target_kn = k_sc * (0.8 + 0.2 * rng.random())
        k_seq.append([x * (target_kn / nrm_k) for x in raw_k])

        raw_v = [rng.gauss(0.0, 1.0) for _ in range(d_val)]
        nrm_v = _vec_l2(raw_v) or 1.0
        target_vn = v_sc * (0.7 + 0.3 * rng.random())
        v_seq.append([x * (target_vn / nrm_v) for x in raw_v])

        betas.append(beta_v * (0.85 + 0.15 * rng.random()))
        log_gs.append(rng.uniform(g_lo, g_hi))

    s0 = [[rng.gauss(0.0, 1.0) * (s0_sc / float(d_val)) for _ in range(d_val)] for _ in range(d_val)]
    return k_seq, v_seq, betas, log_gs, s0


def gdn_sequential_fp64_trajectory(
    k_seq: Sequence[Sequence[float]],
    v_seq: Sequence[Sequence[float]],
    betas: Sequence[float],
    log_gs: Sequence[float],
    s0: Sequence[Sequence[float]],
) -> list[list[list[float]]]:
    """Compute exact FP64 step-by-step states matching gdn_chunk_oracle.py."""
    n_steps = len(k_seq)
    d_val = len(s0)
    s_curr = [[float(x) for x in row] for row in s0]
    states: list[list[list[float]]] = []
    for t in range(n_steps):
        g_exp = math.exp(log_gs[t])
        s_dec = [[val * g_exp for val in row] for row in s_curr]
        k_t = k_seq[t]
        v_t = v_seq[t]
        b_t = betas[t]
        kv = [0.0] * d_val
        for i in range(d_val):
            ki = k_t[i]
            row = s_dec[i]
            for j in range(d_val):
                kv[j] += ki * row[j]
        delta = [(v_t[j] - kv[j]) * b_t for j in range(d_val)]
        s_next = [
            [s_dec[i][j] + k_t[i] * delta[j] for j in range(d_val)]
            for i in range(d_val)
        ]
        s_curr = s_next
        states.append(s_curr)
    return states


def _simulate_quantized_sequential(
    k_seq: Sequence[Sequence[float]],
    v_seq: Sequence[Sequence[float]],
    betas: Sequence[float],
    log_gs: Sequence[float],
    s0: Sequence[Sequence[float]],
    *,
    state_prec: str,
    compute_prec: str,
    chunk_size: int,
) -> tuple[list[list[list[float]]], bool]:
    n_steps = len(k_seq)
    d_val = len(s0)
    s_curr = quantize_matrix(s0, state_prec)
    chunk_states: list[list[list[float]]] = []
    overflow_obs = any(not math.isfinite(x) for row in s_curr for x in row)

    for start in range(0, n_steps, chunk_size):
        end = min(n_steps, start + chunk_size)
        for t in range(start, end):
            k_c = [quantize_scalar(x, compute_prec) for x in k_seq[t]]
            v_c = [quantize_scalar(x, compute_prec) for x in v_seq[t]]
            b_c = quantize_scalar(betas[t], compute_prec)
            g_c = quantize_scalar(math.exp(log_gs[t]), compute_prec)

            s_dec = [
                [quantize_scalar(val * g_c, compute_prec) for val in row]
                for row in s_curr
            ]
            kv = [0.0] * d_val
            for j in range(d_val):
                acc = 0.0
                for i in range(d_val):
                    prod = quantize_scalar(k_c[i] * s_dec[i][j], compute_prec)
                    acc = quantize_scalar(acc + prod, compute_prec)
                kv[j] = acc

            delta = [
                quantize_scalar(quantize_scalar(v_c[j] - kv[j], compute_prec) * b_c, compute_prec)
                for j in range(d_val)
            ]
            s_tmp = [
                [
                    quantize_scalar(
                        s_dec[i][j] + quantize_scalar(k_c[i] * delta[j], compute_prec),
                        compute_prec,
                    )
                    for j in range(d_val)
                ]
                for i in range(d_val)
            ]
            s_curr = quantize_matrix(s_tmp, state_prec)
            if any(not math.isfinite(x) for row in s_curr for x in row):
                overflow_obs = True
        chunk_states.append(s_curr)
    return chunk_states, overflow_obs


def _simulate_quantized_chunk16_wy(
    k_seq: Sequence[Sequence[float]],
    v_seq: Sequence[Sequence[float]],
    betas: Sequence[float],
    log_gs: Sequence[float],
    s0: Sequence[Sequence[float]],
    *,
    gemm_prec: str,
    trisolve_prec: str,
    state_prec: str,
    compute_prec: str,
    chunk_size: int,
) -> tuple[list[list[list[float]]], bool]:
    n_steps = len(k_seq)
    d_val = len(s0)
    s_curr = quantize_matrix(s0, state_prec)
    chunk_states: list[list[list[float]]] = []
    overflow_obs = any(not math.isfinite(x) for row in s_curr for x in row)

    for start in range(0, n_steps, chunk_size):
        end = min(n_steps, start + chunk_size)
        clen = end - start
        k_block = [list(k_seq[start + r]) for r in range(clen)]
        v_block = [list(v_seq[start + r]) for r in range(clen)]
        b_block = [betas[start + r] for r in range(clen)]
        lg_block = [log_gs[start + r] for r in range(clen)]

        prefix_g: list[float] = []
        acc_g = 0.0
        for r in range(clen):
            acc_g += lg_block[r]
            prefix_g.append(acc_g)

        k_gemm = quantize_matrix(k_block, gemm_prec)
        s0_gemm = quantize_matrix(s_curr, gemm_prec)

        # Build L (strictly lower triangular) via dot_c(K_gemm, K_gemm^T) + prefix-difference decay.
        l_mat = [[0.0] * clen for _ in range(clen)]
        for r in range(clen):
            b_tri = quantize_scalar(b_block[r], trisolve_prec)
            for c in range(r):
                dot_rc = _dot_q(k_gemm[r], k_gemm[c], compute_prec)
                dot_tri = quantize_scalar(dot_rc, trisolve_prec)
                dec_tri = quantize_scalar(math.exp(prefix_g[r] - prefix_g[c]), trisolve_prec)
                scale_tri = quantize_scalar(b_tri * dec_tri, trisolve_prec)
                l_mat[r][c] = quantize_scalar(scale_tri * dot_tri, trisolve_prec)

        # Build R_r = beta_r * (v_r - exp(G_r) * k_r^T S_0).
        rhs = [[0.0] * d_val for _ in range(clen)]
        for r in range(clen):
            b_tri = quantize_scalar(b_block[r], trisolve_prec)
            dec_tri = quantize_scalar(math.exp(prefix_g[r]), trisolve_prec)
            for j in range(d_val):
                acc = 0.0
                for i in range(d_val):
                    prod = quantize_scalar(k_gemm[r][i] * s0_gemm[i][j], compute_prec)
                    acc = quantize_scalar(acc + prod, compute_prec)
                ks_tri = quantize_scalar(acc, trisolve_prec)
                scaled_ks = quantize_scalar(dec_tri * ks_tri, trisolve_prec)
                v_tri = quantize_scalar(v_block[r][j], trisolve_prec)
                rhs[r][j] = quantize_scalar(
                    quantize_scalar(v_tri - scaled_ks, trisolve_prec) * b_tri,
                    trisolve_prec,
                )

        # Beat 4 split two-8x8 + 8x8 off-diagonal GEMM solve for (I + L) U = R.
        u_mat = _solve_chunk_wy_two_8x8(l_mat, rhs, trisolve_prec)
        u_gemm = quantize_matrix(u_mat, gemm_prec)

        k_dec = [
            [
                quantize_scalar(
                    quantize_scalar(math.exp(prefix_g[clen - 1] - prefix_g[r]), compute_prec)
                    * quantize_scalar(k_block[r][i], compute_prec),
                    compute_prec,
                )
                for i in range(d_val)
            ]
            for r in range(clen)
        ]
        k_dec_gemm = quantize_matrix(k_dec, gemm_prec)

        g_end = quantize_scalar(math.exp(prefix_g[clen - 1]), compute_prec)
        s_next_acc = [[0.0] * d_val for _ in range(d_val)]
        for i in range(d_val):
            for j in range(d_val):
                base = quantize_scalar(
                    quantize_scalar(s_curr[i][j], compute_prec) * g_end,
                    compute_prec,
                )
                delta_acc = 0.0
                for r in range(clen):
                    term = quantize_scalar(k_dec_gemm[r][i] * u_gemm[r][j], compute_prec)
                    delta_acc = quantize_scalar(delta_acc + term, compute_prec)
                s_next_acc[i][j] = quantize_scalar(base + delta_acc, compute_prec)

        s_curr = quantize_matrix(s_next_acc, state_prec)
        if any(not math.isfinite(x) for row in s_curr for x in row):
            overflow_obs = True
        chunk_states.append(s_curr)

    return chunk_states, overflow_obs


def simulate_gdn_trajectory_drift(
    k_seq: Sequence[Sequence[float]],
    v_seq: Sequence[Sequence[float]],
    betas: Sequence[float],
    log_gs: Sequence[float],
    s0: Sequence[Sequence[float]],
    *,
    mode: str = "chunk16_wy",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    gemm_prec: str = "fp16",
    trisolve_prec: str = "fp32",
    state_prec: str = "fp32",
    compute_prec: str = "fp32",
) -> TrajectoryDriftReceipt:
    """
    Simulate exact FP64 vs quantized GDN trajectory and verify envelope soundness.
    """
    n_steps = len(k_seq)
    if n_steps == 0:
        raise ValueError("trajectory must contain at least 1 step")
    d_val = len(s0)
    if d_val == 0:
        raise ValueError("s0 must be non-empty square matrix")
    for idx, row in enumerate(s0):
        if len(row) != d_val:
            raise ValueError(f"s0[{idx}] length {len(row)} != head_dim {d_val}")
        for x in row:
            _require_finite_float(x, f"s0[{idx}]")

    k_norms = [_vec_l2(row) for row in k_seq]
    v_norms = [_vec_l2(row) for row in v_seq]
    init_s_norm = _mat_fro(s0)

    key_gram_abs: list[list[list[float]]] | None = None
    if mode == "chunk16_wy":
        key_gram_abs = []
        for start in range(0, n_steps, chunk_size):
            end = min(n_steps, start + chunk_size)
            clen = end - start
            gram_mat: list[list[float]] = []
            for r in range(clen):
                kr = k_seq[start + r]
                row_vals = [
                    abs(sum(kr[di] * k_seq[start + c][di] for di in range(d_val)))
                    for c in range(clen)
                ]
                gram_mat.append(row_vals)
            key_gram_abs.append(gram_mat)

    envelope = compute_gdn_state_envelope(
        k_norms,
        v_norms,
        betas,
        log_gs,
        head_dim=d_val,
        chunk_size=chunk_size,
        init_state_norm=init_s_norm,
        init_error=0.0,
        mode=mode,
        gemm_prec=gemm_prec,
        trisolve_prec=trisolve_prec,
        state_prec=state_prec,
        compute_prec=compute_prec,
        key_gram_abs=key_gram_abs,
    )

    ref_states = gdn_sequential_fp64_trajectory(k_seq, v_seq, betas, log_gs, s0)
    if mode == "state_compressed":
        sim_chunks, overflow_obs = _simulate_quantized_sequential(
            k_seq,
            v_seq,
            betas,
            log_gs,
            s0,
            state_prec=state_prec,
            compute_prec=compute_prec,
            chunk_size=chunk_size,
        )
    else:
        sim_chunks, overflow_obs = _simulate_quantized_chunk16_wy(
            k_seq,
            v_seq,
            betas,
            log_gs,
            s0,
            gemm_prec=gemm_prec,
            trisolve_prec=trisolve_prec,
            state_prec=state_prec,
            compute_prec=compute_prec,
            chunk_size=chunk_size,
        )

    emp_errs: list[float] = []
    env_bounds: list[float] = []
    violations = 0
    for c_row, s_sim in zip(envelope.chunk_summaries, sim_chunks):
        s_ref = ref_states[c_row.end_step]
        err = _mat_diff_fro(s_sim, s_ref)
        bound = c_row.cumulative_error_bound
        emp_errs.append(err)
        env_bounds.append(bound)
        if not math.isfinite(err) or (math.isfinite(bound) and err > bound * (1.0 + 1e-11)):
            violations += 1

    final_ref_norm = _mat_fro(ref_states[-1])
    final_emp_err = emp_errs[-1]
    max_emp = max(emp_errs)
    max_env = max(env_bounds)
    tightness = (max_emp / max_env) if (max_env > 0.0 and math.isfinite(max_env)) else 0.0
    rel_emp = final_emp_err / max(final_ref_norm, 1e-12)

    return TrajectoryDriftReceipt(
        mode=mode,
        num_steps=n_steps,
        head_dim=d_val,
        chunk_size=chunk_size,
        gemm_prec=gemm_prec,
        trisolve_prec=trisolve_prec,
        state_prec=state_prec,
        compute_prec=compute_prec,
        envelope=envelope,
        empirical_chunk_errors=tuple(emp_errs),
        envelope_chunk_bounds=tuple(env_bounds),
        final_state_norm_fp64=final_ref_norm,
        final_empirical_error=final_emp_err,
        max_empirical_error=max_emp,
        max_envelope_bound=max_env,
        relative_empirical_error=rel_emp,
        relative_envelope_bound=envelope.final_rel_bound,
        tightness_ratio=tightness,
        envelope_violations=violations,
        overflow_observed=overflow_obs,
    )


def classify_precision_regime(
    k_norms: Sequence[float],
    v_norms: Sequence[float],
    betas: Sequence[float],
    log_gs: Sequence[float],
    *,
    head_dim: int = 128,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    init_state_norm: float = 0.0,
    max_rel_error: float = 5e-2,
    max_abs_error: float | None = None,
    max_spectral_step: float = 1.0,
    max_wy_amplification: float = 64.0,
) -> PrecisionGateDecision:
    """
    Fail-closed precision regime gate for Chunk-16 GDN / FlashQLA workloads.

    Verdicts:
      - `safe_fp16_coopmat`: FP16 GEMM + FP32 tri-solve + FP32 state passes bounds.
      - `require_split16_f32`: FP16 GEMM fails tolerance/range, SPLIT16 passes.
      - `require_fp32_state`: Both FP16 and SPLIT16 exceed tolerance/FP16 range, FP32 passes.
      - `unstable_fail_closed`: Expansive spectral transition (`rho_t > max_spectral_step`),
        ill-conditioned WY solve, or even FP32 exceeds error budget.
    """
    rel_tol = _require_finite_float(max_rel_error, "max_rel_error", min_value=0.0)
    abs_tol = (
        None
        if max_abs_error is None
        else _require_finite_float(max_abs_error, "max_abs_error", min_value=0.0)
    )
    spec_step_cap = _require_finite_float(max_spectral_step, "max_spectral_step", min_value=0.0)
    wy_cap = _require_finite_float(max_wy_amplification, "max_wy_amplification", min_value=1.0)

    candidates_cfg = {
        "fp16_coopmat": ("fp16", "fp32", "fp32"),
        "split16_f32": ("split16_f32", "fp32", "fp32"),
        "fp32_state": ("fp32", "fp32", "fp32"),
    }
    candidates: dict[str, GDNEnvelopeResult] = {}
    for label, (g_p, t_p, s_p) in candidates_cfg.items():
        candidates[label] = compute_gdn_state_envelope(
            k_norms,
            v_norms,
            betas,
            log_gs,
            head_dim=head_dim,
            chunk_size=chunk_size,
            init_state_norm=init_state_norm,
            mode="chunk16_wy",
            gemm_prec=g_p,
            trisolve_prec=t_p,
            state_prec=s_p,
            compute_prec="fp32",
        )

    state_comp_envs: dict[str, GDNEnvelopeResult] = {}
    for s_p in ("fp32", "split16_f32", "fp16", "bf16", "int8"):
        state_comp_envs[s_p] = compute_gdn_state_envelope(
            k_norms,
            v_norms,
            betas,
            log_gs,
            head_dim=head_dim,
            chunk_size=chunk_size,
            init_state_norm=init_state_norm,
            mode="chunk16_wy",
            gemm_prec="fp16" if s_p in ("fp16", "split16_f32") else "fp32",
            trisolve_prec="fp32",
            state_prec=s_p,
            compute_prec="fp32",
        )

    ref_env = candidates["fp32_state"]
    fail_reasons: list[str] = []
    if ref_env.max_step_rho > spec_step_cap:
        fail_reasons.append(
            f"expansive transition norm max_step_rho={ref_env.max_step_rho:.4f} > {spec_step_cap:.4f}"
        )
    if ref_env.max_wy_amplification > wy_cap:
        fail_reasons.append(
            f"WY amplification {ref_env.max_wy_amplification:.2f} > {wy_cap:.2f}"
        )

    def _within_budget(env: GDNEnvelopeResult) -> bool:
        if env.overflow_risk:
            return False
        if not math.isfinite(env.final_abs_bound) or not math.isfinite(env.final_rel_bound):
            return False
        if env.final_rel_bound > rel_tol:
            return False
        if abs_tol is not None and env.final_abs_bound > abs_tol:
            return False
        return True

    if fail_reasons or not _within_budget(ref_env):
        if not _within_budget(ref_env):
            fail_reasons.append(
                f"fp32_state envelope exceeds budget (rel={ref_env.final_rel_bound:.3e} > tol={rel_tol:.3e})"
            )
        return PrecisionGateDecision(
            verdict="unstable_fail_closed",
            reasons=tuple(fail_reasons),
            tolerance_rel=rel_tol,
            tolerance_abs=abs_tol,
            selected_envelope=ref_env,
            candidates=candidates,
            state_compression_envelopes=state_comp_envs,
        )

    reasons: list[str] = []
    env_fp16 = candidates["fp16_coopmat"]
    if _within_budget(env_fp16):
        reasons.append(
            f"fp16_coopmat within budget (rel={env_fp16.final_rel_bound:.3e} <= {rel_tol:.3e})"
        )
        return PrecisionGateDecision(
            verdict="safe_fp16_coopmat",
            reasons=tuple(reasons),
            tolerance_rel=rel_tol,
            tolerance_abs=abs_tol,
            selected_envelope=env_fp16,
            candidates=candidates,
            state_compression_envelopes=state_comp_envs,
        )

    reasons.append(
        "fp16_coopmat rejected: "
        + (
            ",".join(env_fp16.overflow_reasons)
            if env_fp16.overflow_risk
            else f"rel={env_fp16.final_rel_bound:.3e} > {rel_tol:.3e}"
        )
    )
    env_split16 = candidates["split16_f32"]
    if _within_budget(env_split16):
        reasons.append(
            f"split16_f32 within budget (rel={env_split16.final_rel_bound:.3e} <= {rel_tol:.3e})"
        )
        return PrecisionGateDecision(
            verdict="require_split16_f32",
            reasons=tuple(reasons),
            tolerance_rel=rel_tol,
            tolerance_abs=abs_tol,
            selected_envelope=env_split16,
            candidates=candidates,
            state_compression_envelopes=state_comp_envs,
        )

    reasons.append(
        "split16_f32 rejected: "
        + (
            ",".join(env_split16.overflow_reasons)
            if env_split16.overflow_risk
            else f"rel={env_split16.final_rel_bound:.3e} > {rel_tol:.3e}"
        )
    )
    reasons.append(
        f"fp32_state within budget (rel={ref_env.final_rel_bound:.3e} <= {rel_tol:.3e})"
    )
    return PrecisionGateDecision(
        verdict="require_fp32_state",
        reasons=tuple(reasons),
        tolerance_rel=rel_tol,
        tolerance_abs=abs_tol,
        selected_envelope=ref_env,
        candidates=candidates,
        state_compression_envelopes=state_comp_envs,
    )


def run_self_test() -> dict[str, object]:
    """Run built-in soundness, tightness, and gate classification checks."""
    k_seq, v_seq, betas, log_gs, s0 = generate_gdn_trajectory(
        32, 8, decay_regime="normal", beta_scale=0.65, seed=7
    )
    r_fp64 = simulate_gdn_trajectory_drift(
        k_seq,
        v_seq,
        betas,
        log_gs,
        s0,
        mode="chunk16_wy",
        gemm_prec="fp64",
        trisolve_prec="fp64",
        state_prec="fp64",
        compute_prec="fp64",
    )
    if r_fp64.final_empirical_error > 1e-11:
        raise RuntimeError(
            f"self-test fp64 WY algebraic error too high: {r_fp64.final_empirical_error}"
        )

    summary: dict[str, object] = {"fp64_wy_error": r_fp64.final_empirical_error}
    configs = [
        ("chunk16_wy", "fp16", "fp32", "fp32"),
        ("chunk16_wy", "split16_f32", "fp32", "fp32"),
        ("chunk16_wy", "fp16", "fp16", "fp32"),
        ("state_compressed", "fp32", "fp32", "fp16"),
        ("state_compressed", "fp32", "fp32", "bf16"),
        ("state_compressed", "fp32", "fp32", "int8"),
    ]
    for mode, gp, tp, sp in configs:
        rec = simulate_gdn_trajectory_drift(
            k_seq,
            v_seq,
            betas,
            log_gs,
            s0,
            mode=mode,
            gemm_prec=gp,
            trisolve_prec=tp,
            state_prec=sp,
            compute_prec="fp32",
        )
        if rec.envelope_violations != 0:
            raise RuntimeError(
                f"self-test envelope violation in {(mode, gp, tp, sp)}: "
                f"emp={rec.max_empirical_error} > env={rec.max_envelope_bound}"
            )
        summary[f"{mode}:{gp}/{tp}/{sp}"] = {
            "emp_err": round(rec.final_empirical_error, 8),
            "env_bound": round(rec.envelope.final_abs_bound, 8),
            "tightness": round(rec.tightness_ratio, 4),
            "violations": rec.envelope_violations,
        }

    k_norms = [_vec_l2(r) for r in k_seq]
    v_norms = [_vec_l2(r) for r in v_seq]
    gate_safe = classify_precision_regime(
        k_norms, v_norms, betas, log_gs, head_dim=8, init_state_norm=_mat_fro(s0), max_rel_error=5e-2
    )
    if gate_safe.verdict != "safe_fp16_coopmat":
        raise RuntimeError(f"expected safe_fp16_coopmat, got {gate_safe.verdict}")

    gate_unstable = classify_precision_regime(
        [1.6] * 16, [1.0] * 16, [1.0] * 16, [-0.01] * 16, head_dim=128
    )
    if gate_unstable.verdict != "unstable_fail_closed":
        raise RuntimeError(f"expected unstable_fail_closed, got {gate_unstable.verdict}")

    summary["gate_safe"] = gate_safe.verdict
    summary["gate_unstable"] = gate_unstable.verdict
    return summary


def build_report_rows() -> list[dict[str, object]]:
    """Generate benchmark comparison table across decay regimes and precisions."""
    rows: list[dict[str, object]] = []
    for regime in ("normal", "weak", "extreme"):
        k_seq, v_seq, betas, log_gs, s0 = generate_gdn_trajectory(
            48, 8, decay_regime=regime, beta_scale=0.75, seed=42
        )
        for mode, gp, tp, sp in (
            ("chunk16_wy", "fp16", "fp32", "fp32"),
            ("chunk16_wy", "split16_f32", "fp32", "fp32"),
            ("chunk16_wy", "fp16", "fp16", "fp32"),
            ("chunk16_wy", "fp32", "fp32", "bf16"),
            ("chunk16_wy", "fp32", "fp32", "int8"),
            ("state_compressed", "fp32", "fp32", "fp16"),
            ("state_compressed", "fp32", "fp32", "bf16"),
            ("state_compressed", "fp32", "fp32", "int8"),
        ):
            rec = simulate_gdn_trajectory_drift(
                k_seq,
                v_seq,
                betas,
                log_gs,
                s0,
                mode=mode,
                gemm_prec=gp,
                trisolve_prec=tp,
                state_prec=sp,
                compute_prec="fp32",
            )
            rows.append(
                {
                    "regime": regime,
                    "mode": mode,
                    "prec": f"{gp}/{tp}/{sp}",
                    "final_norm_fp64": round(rec.final_state_norm_fp64, 6),
                    "max_emp_err": rec.max_empirical_error,
                    "max_env_bound": rec.max_envelope_bound,
                    "rel_emp": rec.relative_empirical_error,
                    "rel_env": rec.relative_envelope_bound,
                    "tightness": round(rec.tightness_ratio, 4),
                    "violations": rec.envelope_violations,
                }
            )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="FlashQLA / Chunk-16 GDN state-summary error envelope & regime gate"
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in soundness checks")
    ap.add_argument("--report", action="store_true", help="Print precision/regime envelope table")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    run_st = args.self_test or not args.report
    payload: dict[str, object] = {}

    if run_st:
        st = run_self_test()
        payload["self_test"] = st
        if not args.json:
            print(
                f"[PASS] self-test: fp64_wy_err={st['fp64_wy_error']:.2e}, "
                f"gates=({st['gate_safe']}, {st['gate_unstable']})"
            )

    if args.report:
        rows = build_report_rows()
        payload["report"] = rows
        if not args.json:
            print(
                f"{'Regime':<9} {'Mode':<17} {'Gemm/Tri/State':<19} "
                f"{'EmpErr':>11} {'EnvBound':>11} {'RelEmp':>10} {'Tight':>7} {'Viol':>4}"
            )
            for r in rows:
                print(
                    f"{r['regime']:<9} {r['mode']:<17} {r['prec']:<19} "
                    f"{r['max_emp_err']:>11.3e} {r['max_env_bound']:>11.3e} "
                    f"{r['rel_emp']:>10.3e} {r['tightness']:>7.4f} {r['violations']:>4d}"
                )

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
