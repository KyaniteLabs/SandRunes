#!/usr/bin/env python3
"""Stack 2: M3.5 Geometric KV (SPH2_PAIR16 / SPH3_PAIR64) + DiscQuant (#097) Equal-Byte Bridge.

Implements:
  1. Locked M3.5 wire formats in pure Python (+ optional NumPy acceleration):
       - SPH2_PAIR16: 16 x f16vec2 LUT (64 B), 34 B/vec (2 B fp16 d + 32 B qs), 2.125 bpb
       - SPH3_PAIR64: 64 x f16vec2 LUT (256 B), 50 B/vec (2 B fp16 d + 32 B qs + 16 B qh), 3.125 bpb
  2. Equilibrated RHT + DiscQuant query-weighted discrepancy-aware codebook selection:
       E[(q^T (k - k_hat))^2] = E[(k - k_hat)^T Sigma_q (k - k_hat)]
     producing strictly identical wire bytes (34 B/vec and 50 B/vec) with zero extra metadata.
  3. Honest head-to-head falsification across realistic attention-head K/V regimes.

Strict ASCII, zero bare asserts, allow_nan=False JSON output.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

try:
    import numpy as np  # type: ignore[import-not-found]

    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False


HEAD_DIM = 128
NUM_PAIRS = HEAD_DIM // 2  # 64 2D pairs per 128-dim vector

SPH2_PAIR16_BYTES_PER_VEC = 34
SPH3_PAIR64_BYTES_PER_VEC = 50
SPH2_PAIR16_LUT_BYTES = 64
SPH3_PAIR64_LUT_BYTES = 256

# Locked M3.5 S^{127} 2D Lloyd-Max centroids stored as exact IEEE-754 binary16 (hx, hy) pairs.
SPH2_PAIR16_LUT_U16: tuple[tuple[int, int], ...] = (
    (0x8256, 0x0C45), (0x2980, 0xAC9A), (0xA8F0, 0xAC60), (0x2D0C, 0x162E),
    (0xAD6A, 0x93A5), (0xA92E, 0x2C5A), (0x2946, 0x2CBD), (0xA613, 0xB12E),
    (0xB1A3, 0x9B83), (0x30EA, 0xAB5C), (0x2DB3, 0xB0D6), (0xAFFF, 0xAED0),
    (0xB023, 0x2E84), (0x2D92, 0x30E6), (0xA759, 0x3130), (0x30EC, 0x2B84),
)

SPH3_PAIR64_LUT_U16: tuple[tuple[int, int], ...] = (
    (0x0E7F, 0x22BD), (0x25C0, 0xA603), (0xA469, 0xA656), (0x2986, 0x227B),
    (0xA90A, 0x2389), (0xA5DD, 0x2AD0), (0x2499, 0x2A45), (0x9417, 0xAC18),
    (0xAB1F, 0xA5A2), (0x2C48, 0xA5E9), (0x2958, 0xABC5), (0xA9AA, 0xABEE),
    (0xAC38, 0x2A51), (0x2BEB, 0x2A72), (0x9C70, 0x2DF7), (0x2DD3, 0x2423),
    (0xAD5D, 0x2000), (0x28C2, 0x2D70), (0xAA21, 0x2E0F), (0xA785, 0xAEC6),
    (0x248A, 0xAECC), (0xADC3, 0xA99E), (0x2DD9, 0xABE8), (0x2F7D, 0xA4CF),
    (0xB00B, 0xA109), (0x2EC3, 0x2BAA), (0xAF65, 0x2990), (0x2C0C, 0xAE5E),
    (0xAD08, 0xADF0), (0xADED, 0x2DAB), (0x2CF5, 0x2E81), (0xA77B, 0x308D),
    (0x271C, 0x302F), (0xB16B, 0x2824), (0x30CA, 0x28B6), (0x9DCB, 0xB105),
    (0x2D16, 0x310A), (0xAD86, 0x309A), (0xAC37, 0xB0C2), (0x2AE1, 0xB0DC),
    (0x3097, 0xAC9C), (0xB036, 0xAC72), (0xAFEE, 0xAFF2), (0x2EFE, 0xAFAF),
    (0x3160, 0xA47E), (0xB199, 0xA87C), (0xB099, 0x2E45), (0x303B, 0x2EC8),
    (0x3266, 0x2E51), (0xB2E8, 0x2E0F), (0xB05E, 0xB22C), (0x2F5E, 0xB23C),
    (0x2111, 0x31DE), (0x30D3, 0x31C1), (0xB0DB, 0x31AE), (0x2B63, 0x338E),
    (0xAB86, 0x32FC), (0xB3AC, 0x9E20), (0x3344, 0x25CB), (0xAA26, 0xB309),
    (0x2881, 0xB31E), (0xB273, 0xAEF9), (0x31BC, 0xB075), (0x330B, 0xAC46),
)


def _u16_to_f16_float(u16: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0])


def _float_to_f16_u16(val: float) -> int:
    if not math.isfinite(val):
        raise ValueError(f"Non-finite scalar cannot convert to float16: {val!r}")
    val = max(-65504.0, min(65504.0, val))
    return int(struct.unpack("<H", struct.pack("<e", float(val)))[0])


def _round_f16(val: float) -> float:
    return _u16_to_f16_float(_float_to_f16_u16(val))


def _unpack_centroids(lut: tuple[tuple[int, int], ...]) -> tuple[tuple[float, float], ...]:
    return tuple((_u16_to_f16_float(hx), _u16_to_f16_float(hy)) for hx, hy in lut)


def _pack_u32(lut: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    return tuple(((hy & 0xFFFF) << 16) | (hx & 0xFFFF) for hx, hy in lut)


SPH2_PAIR16_CENTROIDS = _unpack_centroids(SPH2_PAIR16_LUT_U16)
SPH3_PAIR64_CENTROIDS = _unpack_centroids(SPH3_PAIR64_LUT_U16)
SPH2_PAIR16_PACKED_U32 = _pack_u32(SPH2_PAIR16_LUT_U16)
SPH3_PAIR64_PACKED_U32 = _pack_u32(SPH3_PAIR64_LUT_U16)


def _mode_table(mode: str) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[float, float], ...], int, int]:
    if mode == "SPH2_PAIR16":
        return SPH2_PAIR16_LUT_U16, SPH2_PAIR16_CENTROIDS, SPH2_PAIR16_BYTES_PER_VEC, 16
    if mode == "SPH3_PAIR64":
        return SPH3_PAIR64_LUT_U16, SPH3_PAIR64_CENTROIDS, SPH3_PAIR64_BYTES_PER_VEC, 64
    raise ValueError(f"Unsupported mode {mode!r}")


def lut_bytes_for_mode(mode: str) -> bytes:
    """Return exact packed f16vec2 LUT bytes (64 B for SPH2_PAIR16, 256 B for SPH3_PAIR64)."""
    table, _, _, _ = _mode_table(mode)
    out = bytearray()
    for hx, hy in table:
        out.extend(struct.pack("<HH", hx, hy))
    return bytes(out)


def _validate_vec128(vec: Sequence[float]) -> list[float]:
    if len(vec) != HEAD_DIM:
        raise ValueError(f"Expected {HEAD_DIM}-element vector, got {len(vec)}")
    out = [float(v) for v in vec]
    for i, v in enumerate(out):
        if not math.isfinite(v):
            raise ValueError(f"Non-finite element at index {i}: {v!r}")
    return out


def _pack_sph_pair_block(d_f16_u16: int, pair_indices: Sequence[int], mode: str) -> bytes:
    _, _, n_bytes, n_cb = _mode_table(mode)
    if len(pair_indices) != NUM_PAIRS:
        raise ValueError(f"Expected {NUM_PAIRS} pair indices, got {len(pair_indices)}")
    out = bytearray(n_bytes)
    struct.pack_into("<H", out, 0, d_f16_u16 & 0xFFFF)
    for g in range(32):
        i0, i1 = int(pair_indices[2 * g]), int(pair_indices[2 * g + 1])
        if not (0 <= i0 < n_cb and 0 <= i1 < n_cb):
            raise ValueError(f"{mode} index out of range [0, {n_cb - 1}]: {i0}, {i1}")
        out[2 + g] = (i0 & 0x0F) | ((i1 & 0x0F) << 4)
    if n_cb == 64:
        for h in range(16):
            j = [int(pair_indices[4 * h + k]) for k in range(4)]
            out[34 + h] = (
                ((j[0] >> 4) & 0x03)
                | (((j[1] >> 4) & 0x03) << 2)
                | (((j[2] >> 4) & 0x03) << 4)
                | (((j[3] >> 4) & 0x03) << 6)
            )
    return bytes(out)


def _unpack_sph_pair_block(buf: bytes, mode: str) -> tuple[float, list[int]]:
    _, _, n_bytes, n_cb = _mode_table(mode)
    if len(buf) != n_bytes:
        raise ValueError(f"Expected {n_bytes} B block, got {len(buf)}")
    d_val = _u16_to_f16_float(struct.unpack_from("<H", buf, 0)[0])
    indices = [0] * NUM_PAIRS
    for g in range(32):
        b = buf[2 + g]
        indices[2 * g] = b & 0x0F
        indices[2 * g + 1] = (b >> 4) & 0x0F
    if n_cb == 64:
        for h in range(16):
            qb = buf[34 + h]
            for k in range(4):
                indices[4 * h + k] |= ((qb >> (2 * k)) & 0x03) << 4
    return d_val, indices


def pack_sph2_pair16_block(d_f16_u16: int, pair_indices: Sequence[int]) -> bytes:
    """Pack 1 float16 norm (2 B) + 64 4-bit pair indices (32 B qs) = 34 B."""
    return _pack_sph_pair_block(d_f16_u16, pair_indices, "SPH2_PAIR16")


def unpack_sph2_pair16_block(buf: bytes) -> tuple[float, list[int]]:
    """Unpack 34 B SPH2_PAIR16 wire block into (d_fp16_float, 64 pair_indices)."""
    return _unpack_sph_pair_block(buf, "SPH2_PAIR16")


def pack_sph3_pair64_block(d_f16_u16: int, pair_indices: Sequence[int]) -> bytes:
    """Pack 1 float16 norm (2 B) + 32 B qs (low 4b) + 16 B qh (high 2b) = 50 B."""
    return _pack_sph_pair_block(d_f16_u16, pair_indices, "SPH3_PAIR64")


def unpack_sph3_pair64_block(buf: bytes) -> tuple[float, list[int]]:
    """Unpack 50 B SPH3_PAIR64 wire block into (d_fp16_float, 64 pair_indices)."""
    return _unpack_sph_pair_block(buf, "SPH3_PAIR64")


def _nearest_pair_indices(
    u: Sequence[float],
    centroids: Sequence[tuple[float, float]],
) -> list[int]:
    """Exact tie-breaking 2D nearest centroid search matching GLSL shader."""
    indices: list[int] = []
    c_norms = [cx * cx + cy * cy for cx, cy in centroids]
    for p in range(NUM_PAIRS):
        u0, u1 = u[2 * p], u[2 * p + 1]
        best_idx = 0
        c0x, c0y = centroids[0]
        best_score = 2.0 * (u0 * c0x + u1 * c0y) - c_norms[0]
        for c in range(1, len(centroids)):
            cx, cy = centroids[c]
            score = 2.0 * (u0 * cx + u1 * cy) - c_norms[c]
            if score > best_score:
                best_score = score
                best_idx = c
        indices.append(best_idx)
    return indices


def encode_sph_pair_nearest(vec: Sequence[float], mode: str) -> bytes:
    """Encode a 128-element rotated vector to SPH2_PAIR16 (34 B) or SPH3_PAIR64 (50 B)."""
    _, cb, _, _ = _mode_table(mode)
    vals = _validate_vec128(vec)
    norm = math.sqrt(sum(v * v for v in vals))
    inv_norm = 1.0 / max(norm, 1e-8)
    u = [v * inv_norm for v in vals]
    return _pack_sph_pair_block(_float_to_f16_u16(norm), _nearest_pair_indices(u, cb), mode)


def decode_sph_pair(buf: bytes, mode: str) -> list[float]:
    """Decode 34 B SPH2_PAIR16 or 50 B SPH3_PAIR64 wire block into 128 floats."""
    _, cb, _, _ = _mode_table(mode)
    d_val, indices = _unpack_sph_pair_block(buf, mode)
    out = [0.0] * HEAD_DIM
    for p, idx in enumerate(indices):
        cx, cy = cb[idx]
        out[2 * p] = d_val * cx
        out[2 * p + 1] = d_val * cy
    return out


def fwht_vec(vec: Sequence[float]) -> list[float]:
    """Orthonormal Sylvester Walsh-Hadamard transform (H^2 = I) in pure Python."""
    n = len(vec)
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT length must be a power of 2, got {n}")
    buf = [float(v) for v in vec]
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                a, b = buf[j], buf[j + h]
                buf[j] = a + b
                buf[j + h] = a - b
        h = step
    inv_sqrt = 1.0 / math.sqrt(float(n))
    return [v * inv_sqrt for v in buf]


def hadamard_matrix_py(n: int = HEAD_DIM) -> list[list[float]]:
    """Explicit Sylvester orthonormal Walsh-Hadamard matrix matching ggml_gen_hadamard."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of 2, got {n}")
    mat = [[0.0] * n for _ in range(n)]
    mat[0][0] = 1.0 / math.sqrt(float(n))
    s = 1
    while s < n:
        for i in range(s):
            for j in range(s):
                v = mat[i][j]
                mat[i + s][j] = v
                mat[i][j + s] = v
                mat[i + s][j + s] = -v
        s *= 2
    return mat


@dataclass(frozen=True)
class DiscQuantCalibration:
    """Calibrated equilibration + rotated query second-moment operator."""

    head_dim: int
    d_k: tuple[float, ...]
    sigma_qt: tuple[tuple[float, ...], ...]
    sigma_qt_shrink: tuple[tuple[float, ...], ...]
    n_calib_q: int
    n_calib_k: int
    equilibrated: bool
    sigma_trace: float
    sigma_top_eig_ratio: float
    ledoit_wolf_rho: float
    effective_shrink_rho: float


def _require_numpy() -> Any:
    if not _HAS_NUMPY:
        raise RuntimeError("NumPy is required for fast matrix calibration/evaluation")
    return np


def compute_equilibration_scales_np(
    q_cal: Any,
    k_cal: Any,
    *,
    clamp_min: float = 0.1,
    clamp_max: float = 10.0,
) -> Any:
    """Match Sandrune Phase 2 D_K = clip((E[K^2] / E[Q^2])^{1/4} / gm, [0.1, 10.0])."""
    nplib = _require_numpy()
    q2 = nplib.mean(q_cal.astype(nplib.float64) ** 2, axis=0) + 1e-8
    k2 = nplib.mean(k_cal.astype(nplib.float64) ** 2, axis=0) + 1e-8
    raw = nplib.power(k2 / q2, 0.25)
    gm = math.exp(float(nplib.mean(nplib.log(nplib.maximum(raw, 1e-12)))))
    return nplib.clip(raw / max(gm, 1e-12), clamp_min, clamp_max).astype(nplib.float64)


def build_discquant_calibration_np(
    q_cal: Any,
    k_cal: Any,
    *,
    equilibrate: bool = True,
    min_shrink_rho: float = 0.30,
) -> tuple[DiscQuantCalibration, Any, Any, Any, Any]:
    """Build rotated query second-moment operator Sigma_qt and Ledoit-Wolf damped Sigma_qt_shrink."""
    nplib = _require_numpy()
    qf = nplib.asarray(q_cal, dtype=nplib.float64)
    kf = nplib.asarray(k_cal, dtype=nplib.float64)
    if qf.ndim != 2 or kf.ndim != 2 or qf.shape[1] != HEAD_DIM or kf.shape[1] != HEAD_DIM:
        raise ValueError(f"Expected [N, {HEAD_DIM}] matrices, got q={qf.shape}, k={kf.shape}")
    d_k = compute_equilibration_scales_np(qf, kf) if equilibrate else nplib.ones(HEAD_DIM, dtype=nplib.float64)
    h_mat = nplib.asarray(hadamard_matrix_py(HEAD_DIM), dtype=nplib.float64)
    q_tilde = (qf * d_k[None, :]) @ h_mat
    n_q = float(qf.shape[0])
    sigma_qt = (q_tilde.T @ q_tilde) / n_q
    sigma_qt = 0.5 * (sigma_qt + sigma_qt.T)

    # Analytical Ledoit-Wolf shrinkage toward isotropic (tr/D)*I
    tr = float(nplib.trace(sigma_qt))
    mu = tr / float(HEAD_DIM)
    frob_sig2 = float(nplib.sum(sigma_qt * sigma_qt))
    delta2 = max(0.0, frob_sig2 - float(HEAD_DIM) * mu * mu)
    norms2 = nplib.sum(q_tilde * q_tilde, axis=1)
    beta2 = max(0.0, (float(nplib.mean(norms2 * norms2)) - frob_sig2) / n_q)
    rho_lw = min(1.0, beta2 / max(delta2, 1e-18))
    rho_eff = max(float(min_shrink_rho), rho_lw)
    sigma_qt_shrink = (1.0 - rho_eff) * sigma_qt + rho_eff * mu * nplib.eye(HEAD_DIM, dtype=nplib.float64)
    sigma_qt_shrink = 0.5 * (sigma_qt_shrink + sigma_qt_shrink.T)

    eigs = nplib.linalg.eigvalsh(sigma_qt)
    top_ratio = float(max(0.0, float(eigs[-1])) / max(tr, 1e-12))
    cal = DiscQuantCalibration(
        head_dim=HEAD_DIM,
        d_k=tuple(float(x) for x in d_k.tolist()),
        sigma_qt=tuple(tuple(float(v) for v in row) for row in sigma_qt.tolist()),
        sigma_qt_shrink=tuple(tuple(float(v) for v in row) for row in sigma_qt_shrink.tolist()),
        n_calib_q=int(qf.shape[0]),
        n_calib_k=int(kf.shape[0]),
        equilibrated=bool(equilibrate),
        sigma_trace=tr,
        sigma_top_eig_ratio=top_ratio,
        ledoit_wolf_rho=rho_lw,
        effective_shrink_rho=rho_eff,
    )
    return cal, d_k, h_mat, sigma_qt, sigma_qt_shrink


def _quadratic_loss_batch(errs: Any, sigma_qt: Any) -> Any:
    return _require_numpy().sum((errs @ sigma_qt) * errs, axis=1)


def _float_array_to_f16_u16_np(vals: Any) -> tuple[list[int], Any]:
    nplib = _require_numpy()
    f16_arr = nplib.clip(vals, -65504.0, 65504.0).astype(nplib.float16)
    return [int(x) for x in f16_arr.view(nplib.uint16).tolist()], f16_arr.astype(nplib.float64)


def _block2_ldlq_warmstart_batch_np(u_batch: Any, cb: Any, sigma_qt: Any) -> Any:
    """Vectorized backward 2x2 block-Cholesky LDLQ pass for u_batch [N, 128]."""
    nplib = _require_numpy()
    n_rows = u_batch.shape[0]
    jitter = max(1e-10, 1e-6 * (float(nplib.trace(sigma_qt)) / float(HEAD_DIM)))
    lt = nplib.linalg.cholesky(sigma_qt + jitter * nplib.eye(HEAD_DIM, dtype=nplib.float64)).T
    u_hat = nplib.zeros((n_rows, HEAD_DIM), dtype=nplib.float64)
    indices = nplib.zeros((n_rows, NUM_PAIRS), dtype=nplib.int64)
    for p in range(NUM_PAIRS - 1, -1, -1):
        sl = slice(2 * p, 2 * p + 2)
        lpp = lt[sl, sl]
        u_target = u_batch[:, sl].copy()
        if p < NUM_PAIRS - 1:
            rhs = (u_batch[:, 2 * p + 2 :] - u_hat[:, 2 * p + 2 :]) @ lt[sl, 2 * p + 2 :].T
            u_target = u_target + nplib.linalg.solve(lpp, rhs.T).T
        z_cb = cb @ lpp.T
        scores = 2.0 * ((u_target @ lpp.T) @ z_cb.T) - nplib.sum(z_cb * z_cb, axis=1)[None, :]
        best = nplib.argmax(scores, axis=1)
        indices[:, p] = best
        u_hat[:, sl] = cb[best]
    return indices


def _optimal_fp16_radius_batch_np(
    y_batch: Any,
    u_hat_batch: Any,
    sigma_qt: Any,
    fallback_r_f16: Any,
) -> tuple[list[int], Any]:
    """Vectorized argmin_{r >= 0} (y - r u_hat)^T Sigma_qt (y - r u_hat) rounded to fp16."""
    nplib = _require_numpy()
    su = u_hat_batch @ sigma_qt
    denom = nplib.sum(u_hat_batch * su, axis=1)
    num = nplib.sum(y_batch * su, axis=1)
    r_opt = nplib.where(denom > 1e-18, nplib.maximum(0.0, num / nplib.maximum(denom, 1e-18)), fallback_r_f16)
    r_opt_u16, r_opt_f16 = _float_array_to_f16_u16_np(r_opt)
    fb_u16, fb_f16 = _float_array_to_f16_u16_np(fallback_r_f16)
    loss_opt = _quadratic_loss_batch(y_batch - r_opt_f16[:, None] * u_hat_batch, sigma_qt)
    loss_fb = _quadratic_loss_batch(y_batch - fb_f16[:, None] * u_hat_batch, sigma_qt)
    use_opt = loss_opt <= loss_fb
    out_f16 = nplib.where(use_opt, r_opt_f16, fb_f16)
    out_u16 = [r_opt_u16[i] if bool(use_opt[i]) else fb_u16[i] for i in range(len(use_opt))]
    return out_u16, out_f16


def _apply_better_candidate(
    cur_idx: Any,
    cur_r_f16: Any,
    cur_r_u16: list[int],
    best_loss: Any,
    cand_idx: Any,
    cand_r_f16: Any,
    cand_r_u16: list[int],
    cand_loss: Any,
) -> None:
    mask = cand_loss < best_loss
    cur_idx[mask] = cand_idx[mask]
    cur_r_f16[mask] = cand_r_f16[mask]
    best_loss[mask] = cand_loss[mask]
    for i in range(len(mask)):
        if bool(mask[i]):
            cur_r_u16[i] = cand_r_u16[i]


def encode_sph_pair_discquant_batch_np(
    y_batch: Any,
    mode: str,
    sigma_qt: Any,
    *,
    variant: str = "discquant_full",
    n_sweeps: int = 3,
) -> list[bytes]:
    """Vectorized batch encoder for y_batch [N, 128] -> list of exact 34 B / 50 B blocks."""
    nplib = _require_numpy()
    yf = nplib.asarray(y_batch, dtype=nplib.float64)
    if yf.ndim != 2 or yf.shape[1] != HEAD_DIM:
        raise ValueError(f"Expected [N, {HEAD_DIM}], got {yf.shape}")
    _, centroids, _, _ = _mode_table(mode)
    cb = nplib.asarray(centroids, dtype=nplib.float64)
    n_rows = yf.shape[0]

    norms = nplib.linalg.norm(yf, axis=1)
    r_u16_raw, r_f16_raw = _float_array_to_f16_u16_np(norms)
    u = yf / nplib.maximum(norms, 1e-8)[:, None]
    u_pairs = u.reshape(n_rows, NUM_PAIRS, 2)
    cb_n2 = nplib.sum(cb * cb, axis=1)

    idx_nn = nplib.argmax(2.0 * nplib.einsum("npd,md->npm", u_pairs, cb) - cb_n2[None, None, :], axis=2)
    if variant == "nearest":
        return [_pack_sph_pair_block(r_u16_raw[i], idx_nn[i].tolist(), mode) for i in range(n_rows)]

    loss_nn = _quadratic_loss_batch(yf - r_f16_raw[:, None] * cb[idx_nn].reshape(n_rows, HEAD_DIM), sigma_qt)
    w_blocks = nplib.stack([sigma_qt[2 * p : 2 * p + 2, 2 * p : 2 * p + 2] for p in range(NUM_PAIRS)], axis=0)
    w_cb_all = nplib.einsum("pab,mb->pma", w_blocks, cb)
    quad_all = nplib.sum(w_cb_all * cb[None, :, :], axis=2)

    idx_diag = nplib.zeros((n_rows, NUM_PAIRS), dtype=nplib.int64)
    for p in range(NUM_PAIRS):
        obj = quad_all[p][None, :] - 2.0 * (u_pairs[:, p, :] @ w_cb_all[p].T)
        euc = cb_n2[None, :] - 2.0 * (u_pairs[:, p, :] @ cb.T)
        idx_diag[:, p] = nplib.argmin(obj + 1e-12 * euc, axis=1)
    u_diag = cb[idx_diag].reshape(n_rows, HEAD_DIM)
    r_u16_diag, r_f16_diag = _optimal_fp16_radius_batch_np(yf, u_diag, sigma_qt, r_f16_raw)
    loss_diag = _quadratic_loss_batch(yf - r_f16_diag[:, None] * u_diag, sigma_qt)

    if variant == "discquant_diag2x2":
        return [
            _pack_sph_pair_block(r_u16_diag[i], idx_diag[i].tolist(), mode)
            if float(loss_diag[i]) <= float(loss_nn[i])
            else _pack_sph_pair_block(r_u16_raw[i], idx_nn[i].tolist(), mode)
            for i in range(n_rows)
        ]
    if variant != "discquant_full":
        raise ValueError(f"Unknown variant {variant!r}")

    idx_ldlq = _block2_ldlq_warmstart_batch_np(u, cb, sigma_qt)
    u_ldlq = cb[idx_ldlq].reshape(n_rows, HEAD_DIM)
    r_u16_ldlq, r_f16_ldlq = _optimal_fp16_radius_batch_np(yf, u_ldlq, sigma_qt, r_f16_raw)
    loss_ldlq = _quadratic_loss_batch(yf - r_f16_ldlq[:, None] * u_ldlq, sigma_qt)

    cur_idx, cur_r_f16, cur_r_u16, best_loss = idx_nn.copy(), r_f16_raw.copy(), list(r_u16_raw), loss_nn.copy()
    _apply_better_candidate(cur_idx, cur_r_f16, cur_r_u16, best_loss, idx_diag, r_f16_diag, r_u16_diag, loss_diag)
    _apply_better_candidate(cur_idx, cur_r_f16, cur_r_u16, best_loss, idx_ldlq, r_f16_ldlq, r_u16_ldlq, loss_ldlq)
    cur_u = cb[cur_idx].reshape(n_rows, HEAD_DIM).copy()
    row_arange = nplib.arange(n_rows)

    for _sweep in range(max(1, n_sweeps)):
        any_changed = False
        g = (cur_r_f16[:, None] * cur_u - yf) @ sigma_qt
        r2 = cur_r_f16 * cur_r_f16
        for p in range(NUM_PAIRS):
            sl = slice(2 * p, 2 * p + 2)
            c_old = cur_u[:, sl].copy()
            rhs = cur_r_f16[:, None] * (c_old @ w_blocks[p]) - g[:, sl]
            scores = r2[:, None] * quad_all[p][None, :] - (2.0 * cur_r_f16)[:, None] * (rhs @ cb.T)
            old_i = cur_idx[:, p]
            new_i = nplib.argmin(scores, axis=1)
            improve = (new_i != old_i) & (scores[row_arange, new_i] < scores[row_arange, old_i] - 1e-13)
            if bool(nplib.any(improve)):
                any_changed = True
                rows_imp = nplib.where(improve)[0]
                c_new = cb[new_i[rows_imp]]
                cur_idx[rows_imp, p] = new_i[rows_imp]
                cur_u[rows_imp, sl] = c_new
                g[rows_imp] = g[rows_imp] + (cur_r_f16[rows_imp, None] * (c_new - c_old[rows_imp])) @ sigma_qt[sl, :]

        cand_r_u16, cand_r_f16 = _optimal_fp16_radius_batch_np(yf, cur_u, sigma_qt, cur_r_f16)
        cand_loss = _quadratic_loss_batch(yf - cand_r_f16[:, None] * cur_u, sigma_qt)
        for i in range(n_rows):
            if float(cand_loss[i]) <= float(best_loss[i]):
                best_loss[i], cur_r_f16[i], cur_r_u16[i] = cand_loss[i], cand_r_f16[i], cand_r_u16[i]
        if not any_changed:
            break

    final_loss = _quadratic_loss_batch(yf - cur_r_f16[:, None] * cur_u, sigma_qt)
    return [
        _pack_sph_pair_block(r_u16_raw[i], idx_nn[i].tolist(), mode)
        if float(loss_nn[i]) < float(final_loss[i])
        else _pack_sph_pair_block(cur_r_u16[i], cur_idx[i].tolist(), mode)
        for i in range(n_rows)
    ]


def encode_sph_pair_discquant_np(
    y: Any,
    mode: str,
    sigma_qt: Any,
    *,
    variant: str = "discquant_full",
    n_sweeps: int = 3,
) -> bytes:
    """Encode 1 rotated vector y[128] to exact 34 B (SPH2_PAIR16) or 50 B (SPH3_PAIR64) bytes."""
    yf = _require_numpy().asarray(y, dtype=_require_numpy().float64)
    if yf.shape != (HEAD_DIM,):
        raise ValueError(f"Expected ({HEAD_DIM},), got {yf.shape}")
    return encode_sph_pair_discquant_batch_np(yf[None, :], mode, sigma_qt, variant=variant, n_sweeps=n_sweeps)[0]


def encode_sph_pair_discquant_py(
    y: Sequence[float],
    mode: str,
    sigma_qt: Sequence[Sequence[float]],
    *,
    n_sweeps: int = 2,
) -> bytes:
    """Pure-Python fallback of DiscQuant full coordinate-descent encoder (zero external deps)."""
    _, cb, _, _ = _mode_table(mode)
    vals = _validate_vec128(y)
    norm = math.sqrt(sum(v * v for v in vals))
    r_u16 = _float_to_f16_u16(norm)
    cur_r = _u16_to_f16_float(r_u16)
    inv_norm = 1.0 / max(norm, 1e-8)
    cur_idx = _nearest_pair_indices([v * inv_norm for v in vals], cb)
    cur_u = [0.0] * HEAD_DIM
    for p, idx in enumerate(cur_idx):
        cur_u[2 * p], cur_u[2 * p + 1] = cb[idx]

    def _loss(r_val: float, u_vec: Sequence[float]) -> float:
        err = [r_val * u_vec[i] - vals[i] for i in range(HEAD_DIM)]
        return sum(err[i] * sum(sigma_qt[i][j] * err[j] for j in range(HEAD_DIM)) for i in range(HEAD_DIM))

    nn_loss = best_loss = _loss(cur_r, cur_u)
    nn_idx, nn_r_u16 = list(cur_idx), r_u16

    for _ in range(max(1, n_sweeps)):
        err = [cur_r * cur_u[i] - vals[i] for i in range(HEAD_DIM)]
        g = [sum(sigma_qt[i][j] * err[j] for j in range(HEAD_DIM)) for i in range(HEAD_DIM)]
        changed = False
        for p in range(NUM_PAIRS):
            i0, i1 = 2 * p, 2 * p + 1
            w00, w01, w11 = sigma_qt[i0][i0], sigma_qt[i0][i1], sigma_qt[i1][i1]
            old_i = cur_idx[p]
            c_old0, c_old1 = cb[old_i]
            rhs0 = cur_r * (w00 * c_old0 + w01 * c_old1) - g[i0]
            rhs1 = cur_r * (w01 * c_old0 + w11 * c_old1) - g[i1]
            r2 = cur_r * cur_r
            best_i = old_i
            best_sc = r2 * (c_old0 * (w00 * c_old0 + w01 * c_old1) + c_old1 * (w01 * c_old0 + w11 * c_old1)) - 2.0 * cur_r * (c_old0 * rhs0 + c_old1 * rhs1)
            for c_i, (cx, cy) in enumerate(cb):
                sc = r2 * (cx * (w00 * cx + w01 * cy) + cy * (w01 * cx + w11 * cy)) - 2.0 * cur_r * (cx * rhs0 + cy * rhs1)
                if sc < best_sc - 1e-14:
                    best_sc, best_i = sc, c_i
            if best_i != old_i:
                c_new0, c_new1 = cb[best_i]
                d0, d1 = cur_r * (c_new0 - c_old0), cur_r * (c_new1 - c_old1)
                cur_idx[p], cur_u[i0], cur_u[i1] = best_i, c_new0, c_new1
                for r_row in range(HEAD_DIM):
                    g[r_row] += sigma_qt[r_row][i0] * d0 + sigma_qt[r_row][i1] * d1
                changed = True

        su = [sum(sigma_qt[i][j] * cur_u[j] for j in range(HEAD_DIM)) for i in range(HEAD_DIM)]
        denom = sum(cur_u[i] * su[i] for i in range(HEAD_DIM))
        if denom > 1e-18:
            cand_u16 = _float_to_f16_u16(max(0.0, sum(vals[i] * su[i] for i in range(HEAD_DIM)) / denom))
            cand_r = _u16_to_f16_float(cand_u16)
            cand_loss = _loss(cand_r, cur_u)
            if cand_loss <= best_loss:
                best_loss, r_u16, cur_r = cand_loss, cand_u16, cand_r
        if not changed:
            break

    if nn_loss < _loss(cur_r, cur_u):
        return _pack_sph_pair_block(nn_r_u16, nn_idx, mode)
    return _pack_sph_pair_block(r_u16, cur_idx, mode)


def _apply_rope_np(x: Any, positions: Any, theta_base: float = 10000.0) -> Any:
    nplib = _require_numpy()
    half = HEAD_DIM // 2
    inv_freq = 1.0 / (theta_base ** (nplib.arange(0, half, dtype=nplib.float64) / float(half)))
    angles = positions[:, None] * inv_freq[None, :]
    cos_a, sin_a = nplib.cos(angles), nplib.sin(angles)
    x0, x1 = x[:, 0::2], x[:, 1::2]
    out = nplib.empty_like(x)
    out[:, 0::2] = x0 * cos_a - x1 * sin_a
    out[:, 1::2] = x0 * sin_a + x1 * cos_a
    return out


def _student_t_samples_np(rng: Any, shape: tuple[int, ...], df: float = 4.0) -> Any:
    nplib = _require_numpy()
    return rng.standard_normal(shape) / nplib.sqrt(nplib.maximum(rng.chisquare(df, size=shape) / df, 1e-6))


def generate_attention_regime_np(
    regime: str,
    *,
    seed: int = 20261214,
    n_cal_q: int = 512,
    n_cal_k: int = 512,
    n_eval_q: int = 128,
    n_eval_k: int = 512,
) -> dict[str, Any]:
    """Generate strictly disjoint calibration and held-out evaluation (Q, K, V) batches."""
    nplib = _require_numpy()
    rng = nplib.random.default_rng(seed)
    chan_scales = nplib.exp(rng.normal(0.0, 0.55, size=HEAD_DIM))
    chan_scales[[2, 3, 18, 19]] *= 4.5

    if regime in ("correlated_heavy_tail_rope_equil", "correlated_heavy_tail_rope_inspan"):
        rank = 24
        u_basis, _ = nplib.linalg.qr(rng.standard_normal((HEAD_DIM, rank)))
        eig_q = nplib.concatenate([nplib.geomspace(4.0, 0.25, rank), nplib.full(HEAD_DIM - rank, 0.015)])
        eig_k = nplib.concatenate([nplib.geomspace(3.0, 0.20, rank), nplib.full(HEAD_DIM - rank, 0.08)])
        full_q_mat, _ = nplib.linalg.qr(
            nplib.concatenate([u_basis, rng.standard_normal((HEAD_DIM, HEAD_DIM - rank))], axis=1)
        )

        def _sample(nq: int, nk: int, lo: int, hi: int) -> tuple[Any, Any, Any]:
            q_pre = (_student_t_samples_np(rng, (nq, HEAD_DIM), df=5.0) * nplib.sqrt(eig_q)[None, :]) @ full_q_mat.T
            k_pre = ((_student_t_samples_np(rng, (nk, HEAD_DIM), df=4.0) * nplib.sqrt(eig_k)[None, :]) @ full_q_mat.T) * chan_scales[None, :]
            return (
                _apply_rope_np(q_pre, rng.integers(lo, hi, size=nq)),
                _apply_rope_np(k_pre, rng.integers(lo, hi, size=nk)),
                _student_t_samples_np(rng, (nk, HEAD_DIM), df=5.0) * 0.5,
            )

        if regime == "correlated_heavy_tail_rope_equil":
            q_cal, k_cal, _ = _sample(n_cal_q, n_cal_k, 0, 512)
            q_ev, k_ev, v_ev = _sample(n_eval_q, n_eval_k, 2048, 2560)
        else:
            q_cal, k_cal, _ = _sample(n_cal_q, n_cal_k, 0, 2048)
            q_ev, k_ev, v_ev = _sample(n_eval_q, n_eval_k, 0, 2048)

    elif regime == "rope_freq_band_anisotropic":
        half = HEAD_DIM // 2
        band_q = nplib.repeat(nplib.geomspace(2.5, 0.08, half), 2)
        band_k = nplib.repeat(nplib.geomspace(1.4, 0.6, half), 2) * chan_scales

        def _sample_band(nq: int, nk: int, pos_offset: int) -> tuple[Any, Any, Any]:
            q_pre = _student_t_samples_np(rng, (nq, HEAD_DIM), df=5.0) * band_q[None, :]
            k_pre = _student_t_samples_np(rng, (nk, HEAD_DIM), df=4.0) * band_k[None, :]
            return (
                _apply_rope_np(q_pre, rng.integers(pos_offset, pos_offset + 256, size=nq)),
                _apply_rope_np(k_pre, rng.integers(pos_offset, pos_offset + 256, size=nk)),
                _student_t_samples_np(rng, (nk, HEAD_DIM), df=5.0) * 0.5,
            )

        q_cal, k_cal, _ = _sample_band(n_cal_q, n_cal_k, 0)
        q_ev, k_ev, v_ev = _sample_band(n_eval_q, n_eval_k, 2048)

    elif regime == "near_isotropic_control":
        mild = nplib.exp(rng.normal(0.0, 0.12, size=HEAD_DIM))
        q_cal = rng.standard_normal((n_cal_q, HEAD_DIM))
        k_cal = rng.standard_normal((n_cal_k, HEAD_DIM)) * mild[None, :]
        q_ev = rng.standard_normal((n_eval_q, HEAD_DIM))
        k_ev = rng.standard_normal((n_eval_k, HEAD_DIM)) * mild[None, :]
        v_ev = rng.standard_normal((n_eval_k, HEAD_DIM)) * 0.5

    elif regime == "shifted_query_stress":
        rank = 20
        u_all, _ = nplib.linalg.qr(rng.standard_normal((HEAD_DIM, HEAD_DIM)))
        eig_a = nplib.concatenate([nplib.geomspace(3.5, 0.3, rank), nplib.full(HEAD_DIM - rank, 0.02)])
        eig_b = nplib.concatenate([nplib.full(rank, 0.05), nplib.geomspace(3.0, 0.3, rank), nplib.full(HEAD_DIM - 2 * rank, 0.05)])
        q_cal = (_student_t_samples_np(rng, (n_cal_q, HEAD_DIM), df=5.0) * nplib.sqrt(eig_a)[None, :]) @ u_all.T
        k_cal = (_student_t_samples_np(rng, (n_cal_k, HEAD_DIM), df=4.0) @ u_all.T) * chan_scales[None, :]
        n_half = n_eval_q // 2
        q_ev = nplib.concatenate([
            (_student_t_samples_np(rng, (n_half, HEAD_DIM), df=5.0) * nplib.sqrt(eig_a)[None, :]) @ u_all.T,
            (_student_t_samples_np(rng, (n_eval_q - n_half, HEAD_DIM), df=5.0) * nplib.sqrt(eig_b)[None, :]) @ u_all.T,
        ], axis=0)
        k_ev = (_student_t_samples_np(rng, (n_eval_k, HEAD_DIM), df=4.0) @ u_all.T) * chan_scales[None, :]
        v_ev = _student_t_samples_np(rng, (n_eval_k, HEAD_DIM), df=5.0) * 0.5
    else:
        raise ValueError(f"Unknown attention regime {regime!r}")

    return {"q_cal": q_cal, "k_cal": k_cal, "q_eval": q_ev, "k_eval": k_ev, "v_eval": v_ev}


def _softmax_rows_np(logits: Any) -> Any:
    nplib = _require_numpy()
    e = nplib.exp(logits - nplib.max(logits, axis=-1, keepdims=True))
    return e / nplib.sum(e, axis=-1, keepdims=True)


def _evaluate_attention_metrics_np(q_eval: Any, k_eval: Any, v_eval: Any, k_hat: Any, v_hat: Any) -> dict[str, float]:
    nplib = _require_numpy()
    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    logits_ref = (q_eval @ k_eval.T) * scale
    logits_hat = (q_eval @ k_hat.T) * scale
    logit_sq = (logits_ref - logits_hat) ** 2
    per_q_rmse = nplib.sqrt(nplib.mean(logit_sq, axis=1))
    p_ref = _softmax_rows_np(logits_ref)
    p_hat = _softmax_rows_np(logits_hat)
    kld_per_q = nplib.maximum(0.0, nplib.sum(p_ref * (nplib.log(nplib.maximum(p_ref, 1e-30)) - nplib.log(nplib.maximum(p_hat, 1e-30))), axis=1))
    out_ref = p_ref @ v_eval
    return {
        "unweighted_k_mse": float(nplib.mean((k_eval - k_hat) ** 2)),
        "mean_attn_logit_mse": float(nplib.mean(logit_sq)),
        "p95_query_logit_rmse": float(nplib.quantile(per_q_rmse, 0.95)),
        "worst_query_logit_rmse": float(nplib.max(per_q_rmse)),
        "mean_attn_kld_proxy": float(nplib.mean(kld_per_q)),
        "p95_attn_kld_proxy": float(nplib.quantile(kld_per_q, 0.95)),
        "attn_out_mse_konly": float(nplib.mean((out_ref - p_hat @ v_eval) ** 2)),
        "attn_out_mse_kv": float(nplib.mean((out_ref - p_hat @ v_hat) ** 2)),
    }


def _quantize_batch_via_wire_np(vecs: Any, mode: str, d_scale: Any, h_mat: Any, sigma_qt: Any, variant: str) -> tuple[Any, int]:
    """Equilibrate -> FWHT -> Wire Encode -> Wire Decode -> Inverse FWHT -> Un-equilibrate."""
    nplib = _require_numpy()
    _, _, expected_bytes, _ = _mode_table(mode)
    y = (vecs / d_scale[None, :]) @ h_mat
    wires = encode_sph_pair_discquant_batch_np(y, mode, sigma_qt, variant=variant)
    y_hat = nplib.empty_like(y)
    wire_bytes_seen: set[int] = set()
    for i, wire in enumerate(wires):
        wire_bytes_seen.add(len(wire))
        y_hat[i] = nplib.asarray(decode_sph_pair(wire, mode), dtype=nplib.float64)
    if wire_bytes_seen != {expected_bytes}:
        raise RuntimeError(f"Wire byte mismatch for {mode}/{variant}: {wire_bytes_seen} != {{{expected_bytes}}}")
    return (y_hat @ h_mat) * d_scale[None, :], expected_bytes


_METRIC_KEYS = (
    "unweighted_k_mse",
    "mean_attn_logit_mse",
    "p95_query_logit_rmse",
    "worst_query_logit_rmse",
    "mean_attn_kld_proxy",
    "p95_attn_kld_proxy",
    "attn_out_mse_konly",
    "attn_out_mse_kv",
)


def run_discquant_falsification(
    *,
    seeds: Sequence[int] = (20261214, 20261215),
    n_cal_q: int = 512,
    n_cal_k: int = 512,
    n_eval_q: int = 128,
    n_eval_k: int = 512,
) -> dict[str, Any]:
    """Run honest equal-byte head-to-head falsification of DiscQuant + SPH2_PAIR16/SPH3_PAIR64."""
    nplib = _require_numpy()
    t0 = time.monotonic()
    regimes = (
        "correlated_heavy_tail_rope_inspan",
        "correlated_heavy_tail_rope_equil",
        "rope_freq_band_anisotropic",
        "near_isotropic_control",
        "shifted_query_stress",
    )
    realistic_regimes = regimes[:3]
    modes = ("SPH2_PAIR16", "SPH3_PAIR64")
    variants = ("nearest", "discquant_diag2x2", "discquant_raw", "discquant_shrink_lw")
    results: dict[str, Any] = {}

    for regime in regimes:
        results[regime] = {}
        for mode in modes:
            _, _, bytes_per_vec, _ = _mode_table(mode)
            agg: dict[str, list[dict[str, float]]] = {v: [] for v in variants}
            cal_stats: list[dict[str, float]] = []
            for seed in seeds:
                data = generate_attention_regime_np(regime, seed=seed, n_cal_q=n_cal_q, n_cal_k=n_cal_k, n_eval_q=n_eval_q, n_eval_k=n_eval_k)
                cal, d_k, h_mat, sigma_qt, sigma_qt_shrink = build_discquant_calibration_np(data["q_cal"], data["k_cal"], equilibrate=True)
                cal_stats.append({
                    "sigma_top_eig_ratio": cal.sigma_top_eig_ratio,
                    "ledoit_wolf_rho": cal.ledoit_wolf_rho,
                    "effective_shrink_rho": cal.effective_shrink_rho,
                })
                v_hat, _ = _quantize_batch_via_wire_np(data["v_eval"], mode, nplib.ones(HEAD_DIM), h_mat, nplib.eye(HEAD_DIM), "nearest")
                var_map = {
                    "nearest": (sigma_qt_shrink, "nearest"),
                    "discquant_diag2x2": (sigma_qt, "discquant_diag2x2"),
                    "discquant_raw": (sigma_qt, "discquant_full"),
                    "discquant_shrink_lw": (sigma_qt_shrink, "discquant_full"),
                }
                for var, (sig_op, enc_kind) in var_map.items():
                    k_hat, b_vec = _quantize_batch_via_wire_np(data["k_eval"], mode, d_k, h_mat, sig_op, enc_kind)
                    if b_vec != bytes_per_vec:
                        raise RuntimeError(f"Equal-byte violation: {b_vec} != {bytes_per_vec}")
                    agg[var].append(_evaluate_attention_metrics_np(data["q_eval"], data["k_eval"], data["v_eval"], k_hat, v_hat))

            summary: dict[str, Any] = {
                "bytes_per_vec": bytes_per_vec,
                "lut_bytes": SPH2_PAIR16_LUT_BYTES if mode == "SPH2_PAIR16" else SPH3_PAIR64_LUT_BYTES,
                **{k: round(sum(c[k] for c in cal_stats) / float(len(cal_stats)), 6) for k in cal_stats[0]},
                "variants": {
                    var: {k: round(sum(r[k] for r in agg[var]) / float(len(agg[var])), 8) for k in _METRIC_KEYS}
                    for var in variants
                },
            }
            base = summary["variants"]["nearest"]
            for var in variants[1:]:
                cur = summary["variants"][var]
                cur["deltas_vs_nearest"] = {
                    f"{k}_delta_pct": round((cur[k] - base[k]) / max(base[k], 1e-18) * 100.0, 3)
                    for k in _METRIC_KEYS
                }
            results[regime][mode] = summary

    def _eval_variant(vname: str) -> dict[str, Any]:
        checks_v: list[dict[str, Any]] = []
        wins = 0
        for mode in modes:
            for regime in realistic_regimes:
                d = results[regime][mode]["variants"][vname]["deltas_vs_nearest"]
                passed = (
                    d["mean_attn_logit_mse_delta_pct"] <= -5.0
                    and d["mean_attn_kld_proxy_delta_pct"] <= -5.0
                    and d["worst_query_logit_rmse_delta_pct"] <= 5.0
                )
                wins += int(passed)
                checks_v.append({
                    "regime": regime,
                    "mode": mode,
                    "variant": vname,
                    "mean_attn_logit_mse_delta_pct": d["mean_attn_logit_mse_delta_pct"],
                    "mean_attn_kld_proxy_delta_pct": d["mean_attn_kld_proxy_delta_pct"],
                    "worst_query_logit_rmse_delta_pct": d["worst_query_logit_rmse_delta_pct"],
                    "unweighted_k_mse_delta_pct": d["unweighted_k_mse_delta_pct"],
                    "passes_realistic_gate": passed,
                })
        iso_reg = any(
            results["near_isotropic_control"][m]["variants"][vname]["deltas_vs_nearest"]["mean_attn_logit_mse_delta_pct"] > 2.0
            or results["near_isotropic_control"][m]["variants"][vname]["deltas_vs_nearest"]["mean_attn_kld_proxy_delta_pct"] > 2.0
            for m in modes
        )
        shift_reg = any(
            results["shifted_query_stress"][m]["variants"][vname]["deltas_vs_nearest"]["worst_query_logit_rmse_delta_pct"] > 5.0
            or results["shifted_query_stress"][m]["variants"][vname]["deltas_vs_nearest"]["mean_attn_kld_proxy_delta_pct"] > 5.0
            for m in modes
        )
        total = len(realistic_regimes) * len(modes)
        if wins == 0 and (iso_reg or shift_reg):
            verdict = "KILL"
        elif wins == 0 or iso_reg or shift_reg or wins < total:
            verdict = "MIXED"
        else:
            verdict = "PASS"
        return {
            "verdict": verdict,
            "realistic_gate_passes": wins,
            "realistic_gate_total": total,
            "near_isotropic_control_regressed": iso_reg,
            "shifted_query_stress_regressed": shift_reg,
            "checks": checks_v,
        }

    eval_diag = _eval_variant("discquant_diag2x2")
    eval_raw = _eval_variant("discquant_raw")
    eval_shrink = _eval_variant("discquant_shrink_lw")
    if eval_shrink["verdict"] == "PASS":
        overall_verdict = "PASS"
    elif eval_shrink["realistic_gate_passes"] > 0 or eval_diag["realistic_gate_passes"] > 0:
        overall_verdict = "MIXED"
    else:
        overall_verdict = "KILL"

    return {
        "schema_version": 1,
        "bridge_name": "m35_discquant_sph_pair_equal_byte_bridge",
        "equal_byte_verified": True,
        "bytes_per_vec": {"SPH2_PAIR16": SPH2_PAIR16_BYTES_PER_VEC, "SPH3_PAIR64": SPH3_PAIR64_BYTES_PER_VEC},
        "lut_bytes": {"SPH2_PAIR16": SPH2_PAIR16_LUT_BYTES, "SPH3_PAIR64": SPH3_PAIR64_LUT_BYTES},
        "seeds": list(seeds),
        "sample_counts": {"n_cal_q": n_cal_q, "n_cal_k": n_cal_k, "n_eval_q": n_eval_q, "n_eval_k": n_eval_k},
        "verdict": overall_verdict,
        "variant_verdicts": {
            name: {k: v for k, v in ev.items() if k != "checks"}
            for name, ev in (("discquant_diag2x2", eval_diag), ("discquant_raw", eval_raw), ("discquant_shrink_lw", eval_shrink))
        },
        "checks": eval_shrink["checks"] + eval_diag["checks"] + eval_raw["checks"],
        "regimes": results,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="M3.5 SPH2_PAIR16/SPH3_PAIR64 + DiscQuant Equal-Byte Falsification")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON receipt output path")
    ap.add_argument("--n-eval-k", type=int, default=512, help="Number of held-out K/V vectors per seed")
    ap.add_argument("--n-eval-q", type=int, default=128, help="Number of held-out queries per seed")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_discquant_falsification(n_eval_q=args.n_eval_q, n_eval_k=args.n_eval_k)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verdict: {report['verdict']} | Variant verdicts: {json.dumps(report['variant_verdicts'], allow_nan=False)}")
    for c in report["checks"]:
        print(
            f"  {c['variant']:19s} {c['regime']:34s} {c['mode']:11s} "
            f"logit_mse={c['mean_attn_logit_mse_delta_pct']:+6.2f}% "
            f"kld={c['mean_attn_kld_proxy_delta_pct']:+6.2f}% "
            f"worst_q={c['worst_query_logit_rmse_delta_pct']:+6.2f}% "
            f"unw_k={c['unweighted_k_mse_delta_pct']:+6.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
