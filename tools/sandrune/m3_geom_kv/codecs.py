"""Vectorized PyTorch KV-cache codecs: exact Sandrune baselines + geometric candidates.

Every codec operates on [B, H_kv, T, D] (D = 128) tensors and returns an
algebraically exact effective (K, V) pair in the input dtype so downstream
scaled dot-product attention (SDPA) computes the exact quantized-KV result
without altering attention implementations.

Byte accounting assumes head_dim D = 128:
  - 4.50 bpb tier budget: <= 72 bytes / 128-dim vector
  - 3.50 bpb tier budget: <= 56 bytes / 128-dim vector
  - 2.50 bpb tier budget: <= 40 bytes / 128-dim vector
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
from typing import Any

import torch
import torch.nn.functional as F

from . import HEAD_DIM, KVALUES_IQ4NL
from .discquant_kv_bridge import SPH2_PAIR16_CENTROIDS, SPH3_PAIR64_CENTROIDS

KVALUES_SPH2_PAIR16 = SPH2_PAIR16_CENTROIDS
KVALUES_SPH3_PAIR64 = SPH3_PAIR64_CENTROIDS


@dataclasses.dataclass(frozen=True)
class CodecSpec:
    name: str
    family: str
    tier_bpb: float
    bytes_k_per_vec: float
    bytes_v_per_vec: float
    head_dim: int = HEAD_DIM
    description: str = ""

    @property
    def bpb_k(self) -> float:
        return (self.bytes_k_per_vec * 8.0) / float(self.head_dim)

    @property
    def bpb_v(self) -> float:
        return (self.bytes_v_per_vec * 8.0) / float(self.head_dim)

    @property
    def bpb_avg(self) -> float:
        return 0.5 * (self.bpb_k + self.bpb_v)


# ---------------------------------------------------------------------------
# Deterministic Walsh-Hadamard & RHT transforms
# ---------------------------------------------------------------------------

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_SIGN_CACHE: dict[tuple[str, int, int, int, str, str], torch.Tensor] = {}
_QJL_PROJ_CACHE: dict[tuple[str, int, int, int, str, str], torch.Tensor] = {}
_CODEBOOK_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def hadamard_matrix(n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return exact Sylvester orthonormal Walsh-Hadamard matrix matching ggml_gen_hadamard."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of 2, got {n}")
    dev = torch.device(device)
    key = (n, str(dev), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached

    # Build in float64 on CPU for machine-epsilon exactness, then cast.
    h = torch.tensor([[1.0]], dtype=torch.float64)
    s = 1
    while s < n:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
        s *= 2
    h = (h / math.sqrt(float(n))).to(device=dev, dtype=dtype)
    _HADAMARD_CACHE[key] = h
    return h


def fwht_butterfly(x: torch.Tensor, block_size: int = HEAD_DIM) -> torch.Tensor:
    """Explicit O(D log D) butterfly FWHT matching ggml_gen_hadamard (used in tests/cross-checks)."""
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} not divisible by block_size={block_size}")
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be power of 2, got {block_size}")
    orig_shape = x.shape
    y = x.float().reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
    stages = int(math.log2(block_size))
    for _ in range(stages):
        y = y.reshape(*y.shape[:-1], y.shape[-1] // 2, 2)
        a = y[..., 0]
        b = y[..., 1]
        y = torch.cat([a + b, a - b], dim=-1)
    y = y / math.sqrt(float(block_size))
    return y.reshape(orig_shape).to(x.dtype)


def fwht(x: torch.Tensor, block_size: int = HEAD_DIM) -> torch.Tensor:
    """Fast orthonormal Walsh-Hadamard transform along last dimension in blocks of block_size."""
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} not divisible by block_size={block_size}")
    orig_shape = x.shape
    n_blocks = orig_shape[-1] // block_size
    x_blk = x.float().reshape(-1, block_size)
    h = hadamard_matrix(block_size, device=x.device, dtype=torch.float32)
    y = x_blk @ h
    return y.reshape(*orig_shape[:-1], n_blocks * block_size)


def rademacher_signs(
    tag: str,
    layer_idx: int,
    n_kv_heads: int,
    head_dim: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic +/-1 Rademacher vector of shape [1, n_kv_heads, 1, head_dim]."""
    key = (tag, int(layer_idx), int(n_kv_heads), int(head_dim), str(torch.device(device)), str(dtype))
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    seed_bytes = hashlib.sha256(f"m3-rht:{tag}:L{layer_idx}:H{n_kv_heads}:D{head_dim}".encode()).digest()
    seed = int.from_bytes(seed_bytes[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (1, n_kv_heads, 1, head_dim), generator=gen, dtype=torch.int8)
    signs = (bits * 2 - 1).to(device=device, dtype=dtype)
    _SIGN_CACHE[key] = signs
    return signs


def rht_forward(
    x: torch.Tensor,
    layer_idx: int,
    tag: str,
    block_size: int = HEAD_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply y = H_{block_size} (S * x). Returns (y_fp32, signs)."""
    n_kv_heads = x.shape[1]
    d = x.shape[-1]
    signs = rademacher_signs(tag, layer_idx, n_kv_heads, d, x.device, torch.float32)
    y = fwht(x.float() * signs, block_size=block_size)
    return y, signs


def rht_inverse(y: torch.Tensor, signs: torch.Tensor, block_size: int = HEAD_DIM) -> torch.Tensor:
    """Invert y = H_{block_size}(S * x) -> x = S * H_{block_size}(y)."""
    return fwht(y.float(), block_size=block_size) * signs


# ---------------------------------------------------------------------------
# Analytical Lloyd-Max codebooks (Beta sphere & Recursive Polar angles)
# ---------------------------------------------------------------------------


def _lloyd_max_1d(
    grid: torch.Tensor,
    pdf: torch.Tensor,
    n_levels: int,
    n_iters: int = 250,
) -> torch.Tensor:
    """Deterministic 1D Lloyd-Max quantizer on a discrete PDF grid."""
    pdf = pdf.clamp_min(0.0)
    dx = grid[1] - grid[0]
    cdf = torch.cumsum(pdf * dx, dim=0)
    cdf = cdf / cdf[-1].clamp_min(1e-30)

    # Quantile initialization guarantees well-separated starting centroids.
    probs = (torch.arange(n_levels, dtype=torch.float64) + 0.5) / float(n_levels)
    idx = torch.searchsorted(cdf, probs).clamp(0, len(grid) - 1)
    centroids = grid[idx].clone()

    for _ in range(n_iters):
        bounds = 0.5 * (centroids[:-1] + centroids[1:])
        assign = torch.bucketize(grid, bounds)
        new_c = centroids.clone()
        for q in range(n_levels):
            mask = assign == q
            w = pdf[mask]
            w_sum = w.sum()
            if w_sum > 1e-30:
                new_c[q] = (grid[mask] * w).sum() / w_sum
        if torch.max(torch.abs(new_c - centroids)) < 1e-12:
            centroids = new_c
            break
        centroids = new_c
    return centroids


def beta_sphere_codebook(
    bits: int,
    head_dim: int = HEAD_DIM,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact analytical Lloyd-Max centroids for coordinate u_i on S^{D-1}."""
    key = ("beta_sphere", int(bits), int(head_dim), str(torch.device(device)), str(dtype))
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached
    n_levels = 1 << bits
    # Distribution concentrates around +/- 4/sqrt(D); support beyond 8/sqrt(D) is < 1e-14.
    limit = min(0.999999, 8.0 / math.sqrt(float(head_dim)))
    grid = torch.linspace(-limit, limit, 20001, dtype=torch.float64)
    exp_val = 0.5 * float(head_dim - 3)
    log_pdf = exp_val * torch.log1p(-(grid * grid))
    log_pdf = log_pdf - log_pdf.max()
    pdf = torch.exp(log_pdf)
    centroids = _lloyd_max_1d(grid, pdf, n_levels=n_levels, n_iters=300)
    # Symmetrize to machine precision around 0.
    centroids = 0.5 * (centroids - torch.flip(centroids, dims=[0]))
    res = centroids.to(device=device, dtype=dtype)
    _CODEBOOK_CACHE[key] = res
    return res


def gaussian_lloyd_max_codebook(
    bits: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Standard N(0, 1) Lloyd-Max centroids (zero-mean, symmetric)."""
    key = ("gauss_lloyd", int(bits), str(torch.device(device)), str(dtype))
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached
    n_levels = 1 << bits
    grid = torch.linspace(-6.0, 6.0, 20001, dtype=torch.float64)
    pdf = torch.exp(-0.5 * grid * grid)
    centroids = _lloyd_max_1d(grid, pdf, n_levels=n_levels, n_iters=300)
    centroids = 0.5 * (centroids - torch.flip(centroids, dims=[0]))
    res = centroids.to(device=device, dtype=dtype)
    _CODEBOOK_CACHE[key] = res
    return res


def polar_angle_codebook(
    level: int,
    bits: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Analytical PolarQuant angle codebook: level=0 on [-pi, pi), level>=1 on [0, pi/2]."""
    key = ("polar_angle", int(level), int(bits), str(torch.device(device)), str(dtype))
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached
    n_levels = 1 << bits
    if level == 0:
        step = (2.0 * math.pi) / float(n_levels)
        centroids = -math.pi + (torch.arange(n_levels, dtype=torch.float64) + 0.5) * step
    else:
        # At tree level l >= 1, each child radius is sqrt(chi^2_m) with m = 2^l,
        # so theta = atan2(b, a) in [0, pi/2] has p(theta) ~ sin(theta)^(m-1) cos(theta)^(m-1).
        m = 1 << level
        eps = 1e-6
        grid = torch.linspace(eps, 0.5 * math.pi - eps, 12001, dtype=torch.float64)
        if m == 1:
            pdf = torch.ones_like(grid)
        else:
            log_pdf = float(m - 1) * (torch.log(torch.sin(grid)) + torch.log(torch.cos(grid)))
            log_pdf = log_pdf - log_pdf.max()
            pdf = torch.exp(log_pdf)
        centroids = _lloyd_max_1d(grid, pdf, n_levels=n_levels, n_iters=250)
    res = centroids.to(device=device, dtype=dtype)
    _CODEBOOK_CACHE[key] = res
    return res


def _nearest_codebook_quantize(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """Quantize tensor elementwise to nearest sorted 1D centroids."""
    bounds = 0.5 * (centroids[:-1] + centroids[1:])
    idx = torch.bucketize(x.contiguous(), bounds)
    return centroids[idx]


# ---------------------------------------------------------------------------
# Exact Sandrune quantizers (copy_to_quant.comp + flash_attn_dequant.glsl)
# ---------------------------------------------------------------------------


def quant_dequant_q4_0(x: torch.Tensor) -> torch.Tensor:
    """Exact Q4_0 per-32 block quant/dequant matching copy_to_quant.comp:50-73."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    abs_xb = xb.abs()
    idx_max = abs_xb.argmax(dim=-1, keepdim=True)
    vmax = torch.gather(xb, -1, idx_max)
    d = vmax / -8.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    d_fp16 = d.to(torch.float16).float()
    # GLSL: min(15, int(x * id + 8.5)) where int() truncates toward zero.
    scaled = xb * inv_d + 8.5
    xi = torch.clamp(torch.trunc(scaled), 0.0, 15.0)
    out = d_fp16 * (xi - 8.0)
    return out.reshape(orig_shape).to(x.dtype)


def quant_dequant_iq4_nl(x: torch.Tensor) -> torch.Tensor:
    """Exact IQ4_NL per-32 block quant/dequant matching copy_to_quant.comp:253-286."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    kvals = torch.tensor(KVALUES_IQ4NL, device=x.device, dtype=torch.float32)
    mids = 0.5 * (kvals[:-1] + kvals[1:])

    idx_max = xb.abs().argmax(dim=-1, keepdim=True)
    vmax = torch.gather(xb, -1, idx_max)
    d_init = vmax / -127.0
    inv_d = torch.where(d_init != 0.0, 1.0 / d_init, torch.zeros_like(d_init))

    # Nearest codebook index matching copy_to_quant.comp best_index (exact midpoints choose upper idx).
    q_idx = torch.bucketize((xb * inv_d).contiguous(), mids, right=True)
    v = kvals[q_idx]
    w = xb * xb
    sumqx = (w * v * xb).sum(dim=-1, keepdim=True)
    sumq2 = (w * v * v).sum(dim=-1, keepdim=True)
    d_opt = torch.where(sumq2 > 0.0, sumqx / sumq2, d_init)
    d_fp16 = d_opt.to(torch.float16).float()
    out = d_fp16 * v
    return out.reshape(orig_shape).to(x.dtype)


def quant_dequant_q8_0(x: torch.Tensor) -> torch.Tensor:
    """Exact Q8_0 per-32 block quant/dequant matching copy_to_quant.comp:164-183."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    d = amax / 127.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    d_fp16 = d.to(torch.float16).float()
    qs = torch.clamp(torch.round(xb * inv_d), -127.0, 127.0)
    out = d_fp16 * qs
    return out.reshape(orig_shape).to(x.dtype)


def quant_dequant_uniform_qk32(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Matched QK=32 symmetric uniform scalar quantizer for bits in {2, 3, 4}."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    levels = (1 << bits) - 1
    half = 0.5 * float(levels)  # 1.5 for 2b (-1.5,-0.5,+0.5,+1.5), 3.5 for 3b, 7.5 for 4b
    amax = xb.abs().amax(dim=-1, keepdim=True)
    d = (amax / half).to(torch.float16).float()
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    # Centered mid-riser symmetric grid: q in {0..2^b-1}, value = (q - half) * d.
    q = torch.clamp(torch.round(xb * inv_d + half), 0.0, float(levels))
    out = d * (q - half)
    return out.reshape(orig_shape).to(x.dtype)


def quant_dequant_lloydmax_qk32(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Matched QK=32 Gaussian Lloyd-Max block quantizer (sub-4b analogue to IQ4_NL)."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    centroids = gaussian_lloyd_max_codebook(bits, device=x.device, dtype=torch.float32)
    cmax = float(centroids[-1].item())
    amax = xb.abs().amax(dim=-1, keepdim=True)
    # Initial scale matches 99.5% tail to outer centroid (~2.5-3 sigma) then LS-refines.
    rms = torch.sqrt((xb * xb).mean(dim=-1, keepdim=True) + 1e-12)
    d_init = torch.maximum(rms, amax / max(cmax * 1.1, 1e-6))
    inv_d = torch.where(d_init > 0.0, 1.0 / d_init, torch.zeros_like(d_init))
    v = _nearest_codebook_quantize(xb * inv_d, centroids)
    w = xb * xb
    sumqx = (w * v * xb).sum(dim=-1, keepdim=True)
    sumq2 = (w * v * v).sum(dim=-1, keepdim=True)
    d_opt = torch.where(sumq2 > 0.0, sumqx / sumq2, d_init)
    d_fp16 = d_opt.to(torch.float16).float()
    return (d_fp16 * v).reshape(orig_shape).to(x.dtype)


# ---------------------------------------------------------------------------
# G1 / G2: Spherical RHT & TurboQuant-Prod (Gaussian QJL)
# ---------------------------------------------------------------------------


def gaussian_qjl_matrix(
    tag: str,
    layer_idx: int,
    n_kv_heads: int,
    head_dim: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic i.i.d. N(0, 1) projection matrix [n_kv_heads, head_dim, head_dim] for exact QJL."""
    key = (tag, int(layer_idx), int(n_kv_heads), int(head_dim), str(torch.device(device)), str(dtype))
    cached = _QJL_PROJ_CACHE.get(key)
    if cached is not None:
        return cached
    seed_bytes = hashlib.sha256(f"m3-gauss-qjl:{tag}:L{layer_idx}:H{n_kv_heads}:D{head_dim}".encode()).digest()
    seed = int.from_bytes(seed_bytes[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn((n_kv_heads, head_dim, head_dim), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    _QJL_PROJ_CACHE[key] = mat
    return mat


def spherical_mse_quant(y_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantize already-rotated vectors [..., D] via 1 FP16 norm + Beta(D) Lloyd-Max."""
    d = y_rot.shape[-1]
    norm = torch.linalg.vector_norm(y_rot, dim=-1, keepdim=True)
    r_fp16 = norm.to(torch.float16).float()
    u = y_rot / norm.clamp_min(1e-8)
    centroids = beta_sphere_codebook(bits, head_dim=d, device=y_rot.device, dtype=torch.float32)
    u_hat = _nearest_codebook_quantize(u, centroids)
    return r_fp16 * u_hat


def spherical_pair_quant(y_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantize already-rotated 128-dim vectors via locked M3.5 SPH2_PAIR16 (2b) / SPH3_PAIR64 (3b)."""
    if y_rot.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected last dim {HEAD_DIM} for pair VQ, got {y_rot.shape[-1]}")
    if bits == 2:
        cb_vals = KVALUES_SPH2_PAIR16
    elif bits == 3:
        cb_vals = KVALUES_SPH3_PAIR64
    else:
        raise ValueError(f"spherical_pair_quant supports bits in (2, 3), got {bits}")

    yf = y_rot.float()
    norm = torch.linalg.vector_norm(yf, dim=-1, keepdim=True)
    r_fp16 = norm.to(torch.float16).float()
    u = yf / norm.clamp_min(1e-8)

    orig_shape = u.shape
    u_pairs = u.reshape(-1, 2)
    cb = torch.tensor(cb_vals, device=y_rot.device, dtype=torch.float32)
    cb_n2 = (cb * cb).sum(dim=-1)
    scores = 2.0 * (u_pairs @ cb.t()) - cb_n2.unsqueeze(0)
    idx = scores.argmax(dim=-1)
    u_hat = cb[idx].reshape(orig_shape)
    return (r_fp16 * u_hat).to(y_rot.dtype)


def turbo_prod_quant(
    y_rot: torch.Tensor,
    bits: int,
    layer_idx: int,
    tag: str,
) -> torch.Tensor:
    """TurboQuant-Prod in rotated space: (b-1)-bit Spherical MSE + 1-bit exact Gaussian QJL residual.

    For Pi ~ N(0, 1)^{D x D}, E[ (sqrt(pi/2) / D) * ||r|| * Pi^T sign(Pi r) ] == r exactly for every r.
    """
    if bits < 2:
        raise ValueError(f"TurboQuant-Prod requires bits >= 2 (got {bits})")
    d = y_rot.shape[-1]
    y_mse = spherical_mse_quant(y_rot, bits=bits - 1)
    res = (y_rot - y_mse).float()
    r_res = torch.linalg.vector_norm(res, dim=-1, keepdim=True).to(torch.float16).float()
    scale = math.sqrt(0.5 * math.pi) / float(d)
    if res.ndim == 4:
        h_kv = res.shape[1]
        pi_mat = gaussian_qjl_matrix(tag, layer_idx, h_kv, d, res.device, torch.float32)  # [H, D, D]
        proj = torch.einsum("bhtd,hmd->bhtm", res, pi_mat)
        z = torch.where(proj >= 0.0, 1.0, -1.0)
        res_eff = scale * r_res * torch.einsum("bhtm,hmd->bhtd", z, pi_mat)
    else:
        pi_mat = gaussian_qjl_matrix(tag, layer_idx, 1, d, res.device, torch.float32)[0]  # [D, D]
        proj = res @ pi_mat.t()
        z = torch.where(proj >= 0.0, 1.0, -1.0)
        res_eff = scale * r_res * (z @ pi_mat)
    return y_mse + res_eff


# ---------------------------------------------------------------------------
# G3: Recursive 2D PolarQuant on RHT
# ---------------------------------------------------------------------------

# Total bits per D=128 vector:
#   4b: 64*4 + 32*5 + 16*5 + 8*4 + 4*4 + 2*4 + 1*4 + 16(root) = 572 bits <= 576 bits (71.5 B)
#   3b: 64*3 + 32*4 + 16*4 + 8*3 + 4*3 + 2*3 + 1*3 + 16(root) = 445 bits <= 448 bits (55.625 B)
#   2b: 64*2 + 32*3 + 16*3 + 8*2 + 4*2 + 2*2 + 1*2 + 16(root) = 318 bits <= 320 bits (39.75 B)
POLAR_LEVEL_BITS: dict[int, tuple[int, ...]] = {
    4: (4, 5, 5, 4, 4, 4, 4),
    3: (3, 4, 4, 3, 3, 3, 3),
    2: (2, 3, 3, 2, 2, 2, 2),
}


def polar_recursive_bit_count(bits: int) -> int:
    sched = POLAR_LEVEL_BITS[bits]
    total = 16  # 1x fp16 root radius
    n_pairs = 64
    for b_l in sched:
        total += n_pairs * b_l
        n_pairs //= 2
    return total


def polar_recursive_quant(y_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Recursive 7-level 2D polar quantization in rotated space (D = 128)."""
    if y_rot.shape[-1] != 128:
        raise ValueError(f"Polar recursive assumes D=128, got {y_rot.shape[-1]}")
    sched = POLAR_LEVEL_BITS[bits]
    curr = y_rot
    q_thetas: list[torch.Tensor] = []

    for lvl, b_l in enumerate(sched):
        paired = curr.reshape(*curr.shape[:-1], curr.shape[-1] // 2, 2)
        a = paired[..., 0]
        b = paired[..., 1]
        r = torch.hypot(a, b)
        theta = torch.atan2(b, a)
        centroids = polar_angle_codebook(lvl, b_l, device=y_rot.device, dtype=torch.float32)
        q_thetas.append(_nearest_codebook_quantize(theta, centroids))
        curr = r

    # curr now has shape [..., 1] = ||y_rot||_2; quantize root radius to fp16.
    curr = curr.to(torch.float16).float()

    for lvl in range(len(sched) - 1, -1, -1):
        th = q_thetas[lvl]
        a = curr * torch.cos(th)
        b = curr * torch.sin(th)
        curr = torch.stack([a, b], dim=-1).reshape(*curr.shape[:-1], curr.shape[-1] * 2)
    return curr


# ---------------------------------------------------------------------------
# G4: 4D D4 Spherical Lattice VQ on RHT
# ---------------------------------------------------------------------------

# Exact Jacobi 4-square even-shell maxima <= 2^(4*b):
#   b=2 (M=256): exact 256-point shell codebook (norm2 <= 8 gives 169 + 87 from norm2 == 10)
#   b=3 (M=4096): norm2 <= 40 contains 3,961 D4 lattice points <= 4096
#   b=4 (M=65536): norm2 <= 160 contains 63,121 D4 lattice points <= 65536
D4_R2_MAX: dict[int, int] = {2: 10, 3: 40, 4: 160}

# Optimal scale alpha for unit vectors on S^{127} (calibrated offline & verified in test_m3_unit.py):
# Chosen so D4 Voronoi quantizer minimizes E[||u - u_hat||^2] inside finite shell M <= 2^(4*b).
_D4_ALPHA_CACHE: dict[int, float] = {}


def d4_codebook_256(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return exact antipodal-symmetric 255-entry D4 codebook (169 points ||v||^2<=8 + 43 antipodal pairs from ||v||^2==10)."""
    key = ("d4_255_sym", str(torch.device(device)), str(dtype))
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached
    inner: list[tuple[int, int, int, int]] = []
    outer_pos: list[tuple[int, int, int, int]] = []
    for v in itertools.product(range(-3, 4), repeat=4):
        if sum(v) % 2 != 0:
            continue
        n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
        if n2 <= 8:
            inner.append(v)
        elif n2 == 10:
            neg_v = (-v[0], -v[1], -v[2], -v[3])
            if v > neg_v:
                outer_pos.append(v)
    assert len(inner) == 169
    assert len(outer_pos) == 72
    # Select 43 evenly spaced pairs across sorted outer shell (balanced across coord permutations).
    outer_pos.sort()
    chosen_pairs = [outer_pos[(i * 72) // 43] for i in range(43)]
    sel = list(inner)
    for v in chosen_pairs:
        sel.append(v)
        sel.append((-v[0], -v[1], -v[2], -v[3]))
    assert len(sel) == 255
    cb = torch.tensor(sel, device=device, dtype=dtype)
    _CODEBOOK_CACHE[key] = cb
    return cb


def conway_sloane_nearest_d4(z: torch.Tensor) -> torch.Tensor:
    """Exact O(1) Conway-Sloane nearest D4 lattice point in Z^4 (even coordinate sum)."""
    f = torch.round(z)
    diff = z - f
    parity = (f.sum(dim=-1).to(torch.int64) & 1) != 0
    if parity.any():
        worst_idx = diff.abs().argmax(dim=-1, keepdim=True)
        delta = torch.where(torch.gather(diff, -1, worst_idx) >= 0.0, 1.0, -1.0)
        flip = torch.zeros_like(f)
        flip.scatter_(-1, worst_idx, delta)
        f = torch.where(parity.unsqueeze(-1), f + flip, f)
    return f


def _d4_quant_given_alpha(u_4d: torch.Tensor, bits: int, alpha: float) -> torch.Tensor:
    if bits == 2:
        cb = d4_codebook_256(device=u_4d.device, dtype=torch.float32) * alpha
        cb_norm2 = (cb * cb).sum(dim=-1)  # [256]
        flat = u_4d.reshape(-1, 4)
        out = torch.empty_like(flat)
        chunk = 65536
        for start in range(0, flat.shape[0], chunk):
            sub = flat[start : start + chunk]
            scores = 2.0 * (sub @ cb.t()) - cb_norm2.unsqueeze(0)
            idx = scores.argmax(dim=-1)
            out[start : start + chunk] = cb[idx]
        return out.reshape_as(u_4d)

    r2_max = float(D4_R2_MAX[bits])
    z = u_4d / alpha
    f = conway_sloane_nearest_d4(z)
    norm2 = (f * f).sum(dim=-1)
    oob = norm2 > r2_max
    if oob.any():
        # Covering radius of D4 is 1.0, so projecting z to radius sqrt(r2_max) - 1.05
        # guarantees nearest_d4(z_proj) has norm <= sqrt(r2_max).
        safe_r = math.sqrt(r2_max) - 1.05
        z_norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(1e-8)
        z_proj = torch.where(oob.unsqueeze(-1), z * (safe_r / z_norm), z)
        f = conway_sloane_nearest_d4(z_proj)
        # Safety clamp if floating-point rounding hit boundary.
        norm2_after = (f * f).sum(dim=-1)
        still_oob = norm2_after > r2_max
        if still_oob.any():
            z_proj2 = z * ((safe_r - 0.5) / z_norm)
            f2 = conway_sloane_nearest_d4(z_proj2)
            f = torch.where(still_oob.unsqueeze(-1), f2, f)
    return f * alpha


def optimal_d4_alpha(bits: int) -> float:
    """Deterministically calibrate optimal D4 step alpha on S^{127} unit vectors."""
    if bits in _D4_ALPHA_CACHE:
        return _D4_ALPHA_CACHE[bits]
    gen = torch.Generator(device="cpu").manual_seed(20261212 + bits)
    g = torch.randn(4096, 128, generator=gen, dtype=torch.float32)
    u = g / torch.linalg.vector_norm(g, dim=-1, keepdim=True)
    u_4d = u.reshape(-1, 32, 4)

    # Search grid over normalized alpha_rel = alpha * sqrt(128).
    if bits == 2:
        grid = [0.48 + 0.02 * i for i in range(20)]
    elif bits == 3:
        grid = [0.24 + 0.015 * i for i in range(18)]
    else:
        grid = [0.12 + 0.01 * i for i in range(18)]

    best_alpha = grid[0] / math.sqrt(float(HEAD_DIM))
    best_mse = float("inf")
    for a_rel in grid:
        alpha = a_rel / math.sqrt(float(HEAD_DIM))
        u_hat = _d4_quant_given_alpha(u_4d, bits, alpha)
        mse = float(((u_4d - u_hat) ** 2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    # Local refinement +/- 5%
    for mult in (0.94, 0.97, 1.0, 1.03, 1.06):
        alpha = best_alpha * mult
        u_hat = _d4_quant_given_alpha(u_4d, bits, alpha)
        mse = float(((u_4d - u_hat) ** 2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    _D4_ALPHA_CACHE[bits] = best_alpha
    return best_alpha


def d4_lattice_quant(y_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """4D D4 spherical lattice VQ in rotated space (D = 128)."""
    if y_rot.shape[-1] % 4 != 0:
        raise ValueError(f"D4 lattice requires head_dim % 4 == 0, got {y_rot.shape[-1]}")
    alpha = optimal_d4_alpha(bits)
    norm = torch.linalg.vector_norm(y_rot, dim=-1, keepdim=True)
    r_fp16 = norm.to(torch.float16).float()
    u = y_rot / norm.clamp_min(1e-8)
    u_4d = u.reshape(*u.shape[:-1], u.shape[-1] // 4, 4)
    u_hat = _d4_quant_given_alpha(u_4d, bits=bits, alpha=alpha).reshape_as(u)
    return r_fp16 * u_hat


# ---------------------------------------------------------------------------
# G5a / G5b: Equilibrated RHT & RoPE/NoPE Subspace-Split Geometry
# ---------------------------------------------------------------------------


def rope_nope_indices(head_dim: int = HEAD_DIM, partial_rotary_factor: float = 0.5) -> tuple[list[int], list[int]]:
    """Exact LFM3 zero-tail partial RoPE vs NoPE index partition.

    In Lfm3RotaryEmbedding: first (partial_rotary_factor * head_dim // 2) frequencies
    are active and replicated across [0..D/2) and [D/2..D). Thus for factor=0.5, D=128:
      RoPE = [0..31] + [64..95]   (64 dims)
      NoPE = [32..63] + [96..127] (64 dims)
    """
    half = head_dim // 2
    rope_angles = int(partial_rotary_factor * head_dim) // 2
    rope = list(range(0, rope_angles)) + list(range(half, half + rope_angles))
    nope = list(range(rope_angles, half)) + list(range(half + rope_angles, head_dim))
    return rope, nope


def split_rope_nope_quant(
    x: torch.Tensor,
    layer_idx: int,
    tag: str,
    bits_rope: int,
    bits_nope: int,
    use_turbo_prod: bool = False,
    partial_rotary_factor: float = 0.5,
) -> torch.Tensor:
    """Block-split RHT respecting exact RoPE vs NoPE subspaces (each 64 dims -> H_64)."""
    d = x.shape[-1]
    rope_idx, nope_idx = rope_nope_indices(d, partial_rotary_factor)
    if len(rope_idx) != 64 or len(nope_idx) != 64:
        raise ValueError(f"Expected 64/64 split, got {len(rope_idx)}/{len(nope_idx)}")
    r_idx_t = torch.tensor(rope_idx, device=x.device, dtype=torch.long)
    n_idx_t = torch.tensor(nope_idx, device=x.device, dtype=torch.long)

    x_rope = x.index_select(-1, r_idx_t)
    x_nope = x.index_select(-1, n_idx_t)

    y_r, s_r = rht_forward(x_rope, layer_idx=layer_idx, tag=f"{tag}_rope64", block_size=64)
    y_n, s_n = rht_forward(x_nope, layer_idx=layer_idx, tag=f"{tag}_nope64", block_size=64)

    if use_turbo_prod and bits_rope >= 2:
        yr_hat = turbo_prod_quant(y_r, bits=bits_rope, layer_idx=layer_idx, tag=f"{tag}_rope64")
    else:
        yr_hat = spherical_mse_quant(y_r, bits=bits_rope)

    if use_turbo_prod and bits_nope >= 2:
        yn_hat = turbo_prod_quant(y_n, bits=bits_nope, layer_idx=layer_idx, tag=f"{tag}_nope64")
    else:
        yn_hat = spherical_mse_quant(y_n, bits=bits_nope)

    xr_hat = rht_inverse(yr_hat, s_r, block_size=64)
    xn_hat = rht_inverse(yn_hat, s_n, block_size=64)

    out = torch.empty_like(x, dtype=torch.float32)
    out.index_copy_(-1, r_idx_t, xr_hat)
    out.index_copy_(-1, n_idx_t, xn_hat)
    return out.to(x.dtype)


# ---------------------------------------------------------------------------
# Unified Arm / Codec Registry
# ---------------------------------------------------------------------------


class BaseKVCodec:
    """Callable KV codec transforming a single K or V tensor [B, H_kv, T, D]."""

    def __init__(self, spec: CodecSpec) -> None:
        self.spec = spec

    def transform_k(self, k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        raise NotImplementedError

    def transform_v(self, v: torch.Tensor, layer_idx: int) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, x: torch.Tensor, layer_idx: int, kind: str) -> torch.Tensor:
        if kind == "k":
            return self.transform_k(x, layer_idx)
        if kind == "v":
            return self.transform_v(x, layer_idx)
        raise ValueError(f"Unknown kind {kind!r}")


class IdentityKVCodec(BaseKVCodec):
    def __init__(self) -> None:
        super().__init__(CodecSpec("identity", "reference", 16.0, 256.0, 256.0, description="Uncompressed BF16/FP16 reference"))

    def transform_k(self, k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return k

    def transform_v(self, v: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return v


class SandruneBaselineCodec(BaseKVCodec):
    """Exact replica of src/llama-kv-cache.cpp + copy_to_quant.comp (with optional diagonal equilibration)."""

    def __init__(
        self,
        name: str,
        quant_fn_name: str,
        rotate: bool,
        tier_bpb: float,
        bytes_per_vec: float,
        desc: str,
        *,
        calib_scales_k: dict[int, torch.Tensor] | None = None,
        calib_scales_v: dict[int, torch.Tensor] | None = None,
        family: str = "baseline",
    ) -> None:
        super().__init__(CodecSpec(name, family, tier_bpb, bytes_per_vec, bytes_per_vec, description=desc))
        self.quant_fn_name = quant_fn_name
        self.rotate = rotate
        self.calib_scales_k = calib_scales_k or {}
        self.calib_scales_v = calib_scales_v or {}

    def _apply_quant(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_fn_name == "q4_0":
            return quant_dequant_q4_0(x)
        if self.quant_fn_name == "iq4_nl":
            return quant_dequant_iq4_nl(x)
        if self.quant_fn_name == "q8_0":
            return quant_dequant_q8_0(x)
        if self.quant_fn_name == "u3_qk32":
            return quant_dequant_uniform_qk32(x, 3)
        if self.quant_fn_name == "ll3_qk32":
            return quant_dequant_lloydmax_qk32(x, 3)
        if self.quant_fn_name == "u2_qk32":
            return quant_dequant_uniform_qk32(x, 2)
        if self.quant_fn_name == "ll2_qk32":
            return quant_dequant_lloydmax_qk32(x, 2)
        raise ValueError(f"Unknown baseline quantizer {self.quant_fn_name!r}")

    def transform_k(self, k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        d_scale = self.calib_scales_k.get(layer_idx)
        d_t = d_scale.to(device=k.device, dtype=torch.float32) if d_scale is not None else None
        x = (k.float() / d_t) if d_t is not None else k
        if not self.rotate:
            out = self._apply_quant(x)
        else:
            # llama-kv-cache.cpp:328-336 -> n_rot_k = 128 for head_dim=128
            y = fwht(x, block_size=128)
            yq = self._apply_quant(y)
            out = fwht(yq, block_size=128)
        if d_t is not None:
            out = out.float() * d_t
        return out.to(k.dtype)

    def transform_v(self, v: torch.Tensor, layer_idx: int) -> torch.Tensor:
        d_scale = self.calib_scales_v.get(layer_idx)
        d_t = d_scale.to(device=v.device, dtype=torch.float32) if d_scale is not None else None
        x = (v.float() / d_t) if d_t is not None else v
        if not self.rotate:
            out = self._apply_quant(x)
        else:
            # llama-kv-cache.cpp:337-344 -> n_rot_v = 64
            y = fwht(x, block_size=64)
            yq = self._apply_quant(y)
            out = fwht(yq, block_size=64)
        if d_t is not None:
            out = out.float() * d_t
        return out.to(v.dtype)


class GeometricKVCodec(BaseKVCodec):
    """Unified wrapper for G1..G5 geometric KV codecs."""

    def __init__(
        self,
        name: str,
        family: str,
        mode: str,
        bits_k: int,
        bits_v: int,
        tier_bpb: float,
        bytes_k: float,
        bytes_v: float,
        *,
        calib_scales_k: dict[int, torch.Tensor] | None = None,
        calib_scales_v: dict[int, torch.Tensor] | None = None,
        partial_rope_layers: set[int] | None = None,
        two_stage_rht: bool = False,
        desc: str = "",
    ) -> None:
        super().__init__(CodecSpec(name, family, tier_bpb, bytes_k, bytes_v, description=desc))
        self.mode = mode
        self.bits_k = bits_k
        self.bits_v = bits_v
        self.calib_scales_k = calib_scales_k or {}
        self.calib_scales_v = calib_scales_v or {}
        self.partial_rope_layers = partial_rope_layers or set()
        self.two_stage_rht = two_stage_rht

    def _rht_fwd(self, x: torch.Tensor, layer_idx: int, tag: str) -> tuple[torch.Tensor, Any]:
        if not self.two_stage_rht:
            return rht_forward(x, layer_idx=layer_idx, tag=tag, block_size=x.shape[-1])
        y1, s1 = rht_forward(x, layer_idx=layer_idx, tag=f"{tag}_s1", block_size=x.shape[-1])
        y2, s2 = rht_forward(y1, layer_idx=layer_idx, tag=f"{tag}_s2", block_size=x.shape[-1])
        return y2, (s1, s2)

    def _rht_inv(self, y: torch.Tensor, state: Any) -> torch.Tensor:
        if not self.two_stage_rht:
            return rht_inverse(y, state, block_size=y.shape[-1])
        s1, s2 = state
        y1 = rht_inverse(y, s2, block_size=y.shape[-1])
        return rht_inverse(y1, s1, block_size=y.shape[-1])

    def _apply_scale(self, x: torch.Tensor, layer_idx: int, scales_map: dict[int, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        d_scale = scales_map.get(layer_idx)
        if d_scale is None:
            return x.float(), None
        d_t = d_scale.to(device=x.device, dtype=torch.float32)
        return x.float() / d_t, d_t

    def _quant_in_mode(self, x: torch.Tensor, layer_idx: int, kind: str, bits: int, use_turbo: bool) -> torch.Tensor:
        # Share paired RHT/QJL basis seeds across comparable geometric arms (Finding #10).
        shared_basis_tag = f"shared_rht2_{kind}" if self.two_stage_rht else f"shared_rht_{kind}"
        if self.mode == "split_rope_nope" and kind == "k" and layer_idx in self.partial_rope_layers:
            # Asymmetric split option: bits_k can be integer (both 64-dim halves equal).
            return split_rope_nope_quant(
                x,
                layer_idx=layer_idx,
                tag=f"shared_split_{kind}",
                bits_rope=bits,
                bits_nope=bits,
                use_turbo_prod=use_turbo,
                partial_rotary_factor=0.5,
            )

        scales_map = self.calib_scales_k if kind == "k" else self.calib_scales_v
        x_eq, d_t = self._apply_scale(x, layer_idx, scales_map)
        y, rht_state = self._rht_fwd(x_eq, layer_idx=layer_idx, tag=shared_basis_tag)

        if self.mode in ("spherical", "equil_sph", "split_rope_nope"):
            y_hat = spherical_mse_quant(y, bits=bits)
        elif self.mode in ("sph_pair", "equil_sph_pair"):
            y_hat = spherical_pair_quant(y, bits=bits)
        elif self.mode in ("turbo_prod", "equil_turbo_prod"):
            if use_turbo:
                y_hat = turbo_prod_quant(y, bits=bits, layer_idx=layer_idx, tag=f"shared_qjl_{kind}")
            else:
                y_hat = spherical_mse_quant(y, bits=bits)
        elif self.mode == "polar":
            y_hat = polar_recursive_quant(y, bits=bits)
        elif self.mode == "d4":
            y_hat = d4_lattice_quant(y, bits=bits)
        elif self.mode == "equil_rht_ll3_qk32":
            y_hat = quant_dequant_lloydmax_qk32(y, bits=bits)
        else:
            raise ValueError(f"Unknown geometric mode {self.mode!r}")

        x_hat = self._rht_inv(y_hat, rht_state)
        if d_t is not None:
            x_hat = x_hat * d_t
        return x_hat.to(x.dtype)

    def transform_k(self, k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        use_turbo = self.mode in ("turbo_prod", "equil_turbo_prod")
        return self._quant_in_mode(k, layer_idx, "k", self.bits_k, use_turbo=use_turbo)

    def transform_v(self, v: torch.Tensor, layer_idx: int) -> torch.Tensor:
        # Inner-product unbiased QJL is specifically for K; V uses optimal MSE geometry.
        return self._quant_in_mode(v, layer_idx, "v", self.bits_v, use_turbo=False)


class AsymmetricKVCodec(BaseKVCodec):
    """Combine independent K and V codecs (for Axis 2 asymmetric / selective schedules)."""

    def __init__(self, name: str, codec_k: BaseKVCodec, codec_v: BaseKVCodec, tier_bpb: float, desc: str = "") -> None:
        super().__init__(
            CodecSpec(
                name=name,
                family="selective_asym",
                tier_bpb=tier_bpb,
                bytes_k_per_vec=codec_k.spec.bytes_k_per_vec,
                bytes_v_per_vec=codec_v.spec.bytes_v_per_vec,
                description=desc,
            )
        )
        self.codec_k = codec_k
        self.codec_v = codec_v

    def transform_k(self, k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self.codec_k.transform_k(k, layer_idx)

    def transform_v(self, v: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self.codec_v.transform_v(v, layer_idx)


def build_codec(
    name: str,
    *,
    calib_scales_k: dict[int, torch.Tensor] | None = None,
    calib_scales_v: dict[int, torch.Tensor] | None = None,
    partial_rope_layers: set[int] | None = None,
) -> BaseKVCodec:
    """Factory returning any named baseline or geometric KV codec with verified byte counts."""
    if name == "identity":
        return IdentityKVCodec()

    # Baselines (exact Sandrune + matched-bpb sub-4b)
    if name == "norot_q4_0":
        return SandruneBaselineCodec(name, "q4_0", False, 4.5, 72.0, "Unrotated Q4_0 control (4.50 bpb)")
    if name == "norot_iq4_nl":
        return SandruneBaselineCodec(name, "iq4_nl", False, 4.5, 72.0, "Unrotated IQ4_NL control (4.50 bpb)")
    if name == "sandrune_rot_q4_0":
        return SandruneBaselineCodec(name, "q4_0", True, 4.5, 72.0, "Existing Sandrune H128/H64 + Q4_0 (4.50 bpb)")
    if name == "sandrune_rot_iq4_nl":
        return SandruneBaselineCodec(name, "iq4_nl", True, 4.5, 72.0, "Existing Sandrune H128/H64 + IQ4_NL (4.50 bpb)")
    if name == "sandrune_rot_q8_0":
        return SandruneBaselineCodec(name, "q8_0", True, 8.5, 136.0, "Sandrune H128/H64 + Q8_0 (8.50 bpb)")
    if name == "sandrune_rot_u3_qk32":
        return SandruneBaselineCodec(name, "u3_qk32", True, 3.5, 56.0, "Sandrune H128/H64 + Uniform-3b QK=32 (3.50 bpb)")
    if name == "sandrune_rot_ll3_qk32":
        return SandruneBaselineCodec(name, "ll3_qk32", True, 3.5, 56.0, "Sandrune H128/H64 + LloydMax-3b QK=32 (3.50 bpb)")
    if name == "sandrune_rot_u2_qk32":
        return SandruneBaselineCodec(name, "u2_qk32", True, 2.5, 40.0, "Sandrune H128/H64 + Uniform-2b QK=32 (2.50 bpb)")
    if name == "sandrune_rot_ll2_qk32":
        return SandruneBaselineCodec(name, "ll2_qk32", True, 2.5, 40.0, "Sandrune H128/H64 + LloydMax-2b QK=32 (2.50 bpb)")

    # Equilibrated Sandrune baselines (zero FA inner-loop shader changes; de-confounds K/V equilibration vs Spherical/D4)
    if name == "equil_sandrune_rot_q4_0":
        return SandruneBaselineCodec(
            name, "q4_0", True, 4.5, 72.0,
            "Equilibrated Sandrune H128/H64 + Q4_0 (4.50 bpb)",
            calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v, family="equil_baseline",
        )
    if name == "equil_sandrune_rot_iq4_nl":
        return SandruneBaselineCodec(
            name, "iq4_nl", True, 4.5, 72.0,
            "Equilibrated Sandrune H128/H64 + IQ4_NL (4.50 bpb)",
            calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v, family="equil_baseline",
        )
    if name == "equil_sandrune_rot_q8_0":
        return SandruneBaselineCodec(
            name, "q8_0", True, 8.5, 136.0,
            "Equilibrated Sandrune H128/H64 + Q8_0 (8.50 bpb)",
            calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v, family="equil_baseline",
        )
    if name == "equil_sandrune_rot_ll3_qk32":
        return SandruneBaselineCodec(
            name, "ll3_qk32", True, 3.5, 56.0,
            "Equilibrated Sandrune H128/H64 + LloydMax-3b QK=32 (3.50 bpb)",
            calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v, family="equil_baseline",
        )
    if name == "equil_sandrune_rot_ll2_qk32":
        return SandruneBaselineCodec(
            name, "ll2_qk32", True, 2.5, 40.0,
            "Equilibrated Sandrune H128/H64 + LloydMax-2b QK=32 (2.50 bpb)",
            calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v, family="equil_baseline",
        )
    if name == "equil_rht_ll3_qk32":
        return GeometricKVCodec(
            name, "equil_rht_qk32", "equil_rht_ll3_qk32", 3, 3, 3.5, 56.0, 56.0,
            calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v,
            desc="Matched-rotation ablation: Equilibrated RHT (shared seed) + LloydMax-3b QK=32 (3.50 bpb / 56.0 B)",
        )
    if name == "geom_equil_d4_2b":
        return GeometricKVCodec(
            name, "G4_equil_d4_lattice", "d4", 2, 2, 2.5, 34.0, 34.0,
            calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v,
            desc="Diagonal-equilibrated RHT + 4D D4 spherical lattice VQ (2.125 bpb / 34.0 B)",
        )

    # Tier helper tables
    tier_budget = {4: 4.5, 3: 3.5, 2: 2.5}
    max_bytes = {4: 72.0, 3: 56.0, 2: 40.0}

    for bits in (4, 3, 2):
        # G1: Spherical RHT
        if name == f"geom_rht_spherical_{bits}b":
            b_vec = 2.0 + 16.0 * bits  # 66, 50, 34 B
            assert b_vec <= max_bytes[bits]
            return GeometricKVCodec(name, "G1_spherical_rht", "spherical", bits, bits, tier_budget[bits], b_vec, b_vec, desc=f"RHT + 1 fp16 norm + {bits}b Beta(128) Lloyd-Max")

        if name == f"geom_rht2_spherical_{bits}b":
            b_vec = 2.0 + 16.0 * bits
            assert b_vec <= max_bytes[bits]
            return GeometricKVCodec(name, "G1_spherical_rht2", "spherical", bits, bits, tier_budget[bits], b_vec, b_vec, two_stage_rht=True, desc=f"2-stage RHT + 1 fp16 norm + {bits}b Beta(128) Lloyd-Max")

        # G2: TurboQuant-Prod (K: (b-1)b Sph + 1b QJL, V: b-bit Sph)
        if name == f"geom_rht_turbo_prod_{bits}b":
            bk = 2.0 + 16.0 * (bits - 1) + 2.0 + 16.0  # 68, 52, 36 B
            bv = 2.0 + 16.0 * bits  # 66, 50, 34 B
            assert 0.5 * (bk + bv) <= max_bytes[bits]
            return GeometricKVCodec(name, "G2_turbo_prod", "turbo_prod", bits, bits, tier_budget[bits], bk, bv, desc=f"TurboQuant-Prod: K={bits-1}b Sph + 1b Gaussian-QJL, V={bits}b Sph")

        # G3: Recursive PolarQuant
        if name == f"geom_polar_recursive_{bits}b":
            b_vec = polar_recursive_bit_count(bits) / 8.0  # 71.5, 55.625, 39.75 B
            assert b_vec <= max_bytes[bits]
            return GeometricKVCodec(name, "G3_polar_recursive", "polar", bits, bits, tier_budget[bits], b_vec, b_vec, desc=f"Recursive 7-level 2D PolarQuant on RHT ({b_vec:.3f} B)")

        # G4: 4D D4 Spherical Lattice VQ
        if name == f"geom_d4_lattice_{bits}b":
            b_vec = 2.0 + 16.0 * bits  # 66, 50, 34 B
            assert b_vec <= max_bytes[bits]
            return GeometricKVCodec(name, "G4_d4_lattice", "d4", bits, bits, tier_budget[bits], b_vec, b_vec, desc=f"4D D4 spherical lattice VQ on RHT ({b_vec:.1f} B)")

        # G5a: Diagonal-Equilibrated RHT Spherical & TurboQuant-Prod
        if name == f"geom_equil_rht_sph_{bits}b":
            b_vec = 2.0 + 16.0 * bits
            assert b_vec <= max_bytes[bits]
            return GeometricKVCodec(
                name, "G5a_equil_rht_sph", "equil_sph", bits, bits, tier_budget[bits], b_vec, b_vec,
                calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v,
                desc=f"Diagonal-equilibrated RHT + {bits}b Spherical",
            )

        if name == f"geom_equil_turbo_prod_{bits}b":
            bk = 2.0 + 16.0 * (bits - 1) + 2.0 + 16.0
            bv = 2.0 + 16.0 * bits
            assert 0.5 * (bk + bv) <= max_bytes[bits]
            return GeometricKVCodec(
                name, "G5a_equil_turbo_prod", "equil_turbo_prod", bits, bits, tier_budget[bits], bk, bv,
                calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v,
                desc=f"Diagonal-equilibrated TurboQuant-Prod ({bits}b tier)",
            )

        # G5b: Split RoPE/NoPE Subspace Geometry (2x 64-dim blocks -> 4 B metadata)
        if name == f"geom_split_rope_nope_{bits}b":
            bk = 4.0 + 16.0 * bits  # 68, 52, 36 B on partial-RoPE layers
            bv = 2.0 + 16.0 * bits
            assert 0.5 * (bk + bv) <= max_bytes[bits]
            return GeometricKVCodec(
                name, "G5b_split_rope_nope", "split_rope_nope", bits, bits, tier_budget[bits], bk, bv,
                partial_rope_layers=partial_rope_layers,
                desc=f"Block-split H64 RoPE/NoPE RHT + {bits}b Spherical",
            )

    # M3.5 locked 2D Pair-VQ (SPH2_PAIR16: 34 B/vec, SPH3_PAIR64: 50 B/vec)
    for bits, cname in ((2, "SPH2_PAIR16"), (3, "SPH3_PAIR64")):
        b_vec = 2.0 + 16.0 * bits
        if name == f"geom_sph_pair_{bits}b":
            return GeometricKVCodec(
                name, "M35_sph_pair", "sph_pair", bits, bits, tier_budget[bits], b_vec, b_vec,
                desc=f"M3.5 RHT + {cname} ({int(b_vec)} B/vec)",
            )
        if name == f"geom_equil_sph_pair_{bits}b":
            return GeometricKVCodec(
                name, "M35_equil_sph_pair", "equil_sph_pair", bits, bits, tier_budget[bits], b_vec, b_vec,
                calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v,
                desc=f"M3.5 Equilibrated RHT + {cname} ({int(b_vec)} B/vec)",
            )

    raise ValueError(f"Unknown codec name: {name!r}")
