"""Vectorized PyTorch KV-cache codecs: exact Sandrune baselines + geometric candidates.

Every codec operates on [B, H_kv, T, D] (D = 128) tensors and returns an
algebraically exact effective (K, V) pair in the input dtype.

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
from typing import Any, Callable

import torch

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


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_SIGN_CACHE: dict[tuple[str, int, int, int, str, str], torch.Tensor] = {}
_QJL_PROJ_CACHE: dict[tuple[str, int, int, int, str, str], torch.Tensor] = {}
_CODEBOOK_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_D4_ALPHA_CACHE: dict[int, float] = {}


def _seeded_gen(prefix: str, tag: str, layer_idx: int, n_kv_heads: int, head_dim: int) -> torch.Generator:
    digest = hashlib.sha256(f"{prefix}:{tag}:L{layer_idx}:H{n_kv_heads}:D{head_dim}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF
    return torch.Generator(device="cpu").manual_seed(seed)


def hadamard_matrix(n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return exact Sylvester orthonormal Walsh-Hadamard matrix matching ggml_gen_hadamard."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of 2, got {n}")
    dev = torch.device(device)
    key = (n, str(dev), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float64)
    s = 1
    while s < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        s *= 2
    h = (h / math.sqrt(float(n))).to(device=dev, dtype=dtype)
    _HADAMARD_CACHE[key] = h
    return h


def fwht_butterfly(x: torch.Tensor, block_size: int = HEAD_DIM) -> torch.Tensor:
    """Explicit O(D log D) butterfly FWHT matching ggml_gen_hadamard."""
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} not divisible by block_size={block_size}")
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be power of 2, got {block_size}")
    orig_shape = x.shape
    y = x.float().reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
    for _ in range(int(math.log2(block_size))):
        y = y.reshape(*y.shape[:-1], y.shape[-1] // 2, 2)
        a, b = y[..., 0], y[..., 1]
        y = torch.cat([a + b, a - b], dim=-1)
    return (y / math.sqrt(float(block_size))).reshape(orig_shape).to(x.dtype)


def fwht(x: torch.Tensor, block_size: int = HEAD_DIM) -> torch.Tensor:
    """Fast orthonormal Walsh-Hadamard transform along last dimension in blocks of block_size."""
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} not divisible by block_size={block_size}")
    orig_shape = x.shape
    h = hadamard_matrix(block_size, device=x.device, dtype=torch.float32)
    return (x.float().reshape(-1, block_size) @ h).reshape(orig_shape)


def rademacher_signs(
    tag: str, layer_idx: int, n_kv_heads: int, head_dim: int,
    device: torch.device | str, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic +/-1 Rademacher vector of shape [1, n_kv_heads, 1, head_dim]."""
    key = (tag, int(layer_idx), int(n_kv_heads), int(head_dim), str(torch.device(device)), str(dtype))
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    gen = _seeded_gen("m3-rht", tag, layer_idx, n_kv_heads, head_dim)
    bits = torch.randint(0, 2, (1, n_kv_heads, 1, head_dim), generator=gen, dtype=torch.int8)
    signs = (bits * 2 - 1).to(device=device, dtype=dtype)
    _SIGN_CACHE[key] = signs
    return signs


def rht_forward(
    x: torch.Tensor, layer_idx: int, tag: str, block_size: int = HEAD_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply y = H_{block_size} (S * x). Returns (y_fp32, signs)."""
    signs = rademacher_signs(tag, layer_idx, x.shape[1], x.shape[-1], x.device, torch.float32)
    return fwht(x.float() * signs, block_size=block_size), signs


def rht_inverse(y: torch.Tensor, signs: torch.Tensor, block_size: int = HEAD_DIM) -> torch.Tensor:
    """Invert y = H_{block_size}(S * x) -> x = S * H_{block_size}(y)."""
    return fwht(y.float(), block_size=block_size) * signs


def _lloyd_max_1d(grid: torch.Tensor, pdf: torch.Tensor, n_levels: int, n_iters: int = 250) -> torch.Tensor:
    """Deterministic 1D Lloyd-Max quantizer on a discrete PDF grid."""
    pdf = pdf.clamp_min(0.0)
    cdf = torch.cumsum(pdf * (grid[1] - grid[0]), dim=0)
    cdf = cdf / cdf[-1].clamp_min(1e-30)
    probs = (torch.arange(n_levels, dtype=torch.float64) + 0.5) / float(n_levels)
    centroids = grid[torch.searchsorted(cdf, probs).clamp(0, len(grid) - 1)].clone()
    for _ in range(n_iters):
        assign = torch.bucketize(grid, 0.5 * (centroids[:-1] + centroids[1:]))
        new_c = centroids.clone()
        for q in range(n_levels):
            mask = assign == q
            w = pdf[mask]
            w_sum = w.sum()
            if w_sum > 1e-30:
                new_c[q] = (grid[mask] * w).sum() / w_sum
        if torch.max(torch.abs(new_c - centroids)) < 1e-12:
            return new_c
        centroids = new_c
    return centroids


def _cached_sym_lloyd(
    key: tuple[Any, ...], grid: torch.Tensor, pdf: torch.Tensor,
    n_levels: int, n_iters: int, device: torch.device | str, dtype: torch.dtype, symmetrize: bool = True,
) -> torch.Tensor:
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached
    centroids = _lloyd_max_1d(grid, pdf, n_levels=n_levels, n_iters=n_iters)
    if symmetrize:
        centroids = 0.5 * (centroids - torch.flip(centroids, dims=[0]))
    res = centroids.to(device=device, dtype=dtype)
    _CODEBOOK_CACHE[key] = res
    return res


def beta_sphere_codebook(
    bits: int, head_dim: int = HEAD_DIM, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact analytical Lloyd-Max centroids for coordinate u_i on S^{D-1}."""
    key = ("beta_sphere", int(bits), int(head_dim), str(torch.device(device)), str(dtype))
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]
    limit = min(0.999999, 8.0 / math.sqrt(float(head_dim)))
    grid = torch.linspace(-limit, limit, 20001, dtype=torch.float64)
    log_pdf = (0.5 * float(head_dim - 3)) * torch.log1p(-(grid * grid))
    return _cached_sym_lloyd(key, grid, torch.exp(log_pdf - log_pdf.max()), 1 << bits, 300, device, dtype)


def gaussian_lloyd_max_codebook(
    bits: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Standard N(0, 1) Lloyd-Max centroids (zero-mean, symmetric)."""
    key = ("gauss_lloyd", int(bits), str(torch.device(device)), str(dtype))
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]
    grid = torch.linspace(-6.0, 6.0, 20001, dtype=torch.float64)
    return _cached_sym_lloyd(key, grid, torch.exp(-0.5 * grid * grid), 1 << bits, 300, device, dtype)


def polar_angle_codebook(
    level: int, bits: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Analytical PolarQuant angle codebook: level=0 on [-pi, pi), level>=1 on [0, pi/2]."""
    key = ("polar_angle", int(level), int(bits), str(torch.device(device)), str(dtype))
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]
    n_levels = 1 << bits
    if level == 0:
        step = (2.0 * math.pi) / float(n_levels)
        res = (-math.pi + (torch.arange(n_levels, dtype=torch.float64) + 0.5) * step).to(device=device, dtype=dtype)
        _CODEBOOK_CACHE[key] = res
        return res
    m = 1 << level
    eps = 1e-6
    grid = torch.linspace(eps, 0.5 * math.pi - eps, 12001, dtype=torch.float64)
    if m == 1:
        pdf = torch.ones_like(grid)
    else:
        log_pdf = float(m - 1) * (torch.log(torch.sin(grid)) + torch.log(torch.cos(grid)))
        pdf = torch.exp(log_pdf - log_pdf.max())
    return _cached_sym_lloyd(key, grid, pdf, n_levels, 250, device, dtype, symmetrize=False)


def _nearest_codebook_quantize(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    bounds = 0.5 * (centroids[:-1] + centroids[1:])
    return centroids[torch.bucketize(x.contiguous(), bounds)]


def _ls_refine_fp16(xb: torch.Tensor, v: torch.Tensor, d_init: torch.Tensor) -> torch.Tensor:
    w = xb * xb
    sumqx = (w * v * xb).sum(dim=-1, keepdim=True)
    sumq2 = (w * v * v).sum(dim=-1, keepdim=True)
    return torch.where(sumq2 > 0.0, sumqx / sumq2, d_init).to(torch.float16).float() * v


def quant_dequant_q4_0(x: torch.Tensor) -> torch.Tensor:
    """Exact Q4_0 per-32 block quant/dequant matching copy_to_quant.comp:50-73."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    d = torch.gather(xb, -1, xb.abs().argmax(dim=-1, keepdim=True)) / -8.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    xi = torch.clamp(torch.trunc(xb * inv_d + 8.5), 0.0, 15.0)
    return (d.to(torch.float16).float() * (xi - 8.0)).reshape(orig_shape).to(x.dtype)


def quant_dequant_iq4_nl(x: torch.Tensor) -> torch.Tensor:
    """Exact IQ4_NL per-32 block quant/dequant matching copy_to_quant.comp:253-286."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    kvals = torch.tensor(KVALUES_IQ4NL, device=x.device, dtype=torch.float32)
    mids = 0.5 * (kvals[:-1] + kvals[1:])
    d_init = torch.gather(xb, -1, xb.abs().argmax(dim=-1, keepdim=True)) / -127.0
    inv_d = torch.where(d_init != 0.0, 1.0 / d_init, torch.zeros_like(d_init))
    v = kvals[torch.bucketize((xb * inv_d).contiguous(), mids, right=True)]
    return _ls_refine_fp16(xb, v, d_init).reshape(orig_shape).to(x.dtype)


def quant_dequant_q8_0(x: torch.Tensor) -> torch.Tensor:
    """Exact Q8_0 per-32 block quant/dequant matching copy_to_quant.comp:164-183."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    d = xb.abs().amax(dim=-1, keepdim=True) / 127.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    return (d.to(torch.float16).float() * torch.clamp(torch.round(xb * inv_d), -127.0, 127.0)).reshape(orig_shape).to(x.dtype)


def quant_dequant_uniform_qk32(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Matched QK=32 symmetric uniform scalar quantizer for bits in {2, 3, 4}."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    levels = (1 << bits) - 1
    half = 0.5 * float(levels)
    d = (xb.abs().amax(dim=-1, keepdim=True) / half).to(torch.float16).float()
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    q = torch.clamp(torch.round(xb * inv_d + half), 0.0, float(levels))
    return (d * (q - half)).reshape(orig_shape).to(x.dtype)


def quant_dequant_lloydmax_qk32(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Matched QK=32 Gaussian Lloyd-Max block quantizer (sub-4b analogue to IQ4_NL)."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0
    xb = x.float().reshape(-1, 32)
    centroids = gaussian_lloyd_max_codebook(bits, device=x.device, dtype=torch.float32)
    rms = torch.sqrt((xb * xb).mean(dim=-1, keepdim=True) + 1e-12)
    d_init = torch.maximum(rms, xb.abs().amax(dim=-1, keepdim=True) / max(float(centroids[-1].item()) * 1.1, 1e-6))
    inv_d = torch.where(d_init > 0.0, 1.0 / d_init, torch.zeros_like(d_init))
    v = _nearest_codebook_quantize(xb * inv_d, centroids)
    return _ls_refine_fp16(xb, v, d_init).reshape(orig_shape).to(x.dtype)


def gaussian_qjl_matrix(
    tag: str, layer_idx: int, n_kv_heads: int, head_dim: int,
    device: torch.device | str, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic i.i.d. N(0, 1) projection matrix [n_kv_heads, head_dim, head_dim] for exact QJL."""
    key = (tag, int(layer_idx), int(n_kv_heads), int(head_dim), str(torch.device(device)), str(dtype))
    cached = _QJL_PROJ_CACHE.get(key)
    if cached is not None:
        return cached
    gen = _seeded_gen("m3-gauss-qjl", tag, layer_idx, n_kv_heads, head_dim)
    mat = torch.randn((n_kv_heads, head_dim, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    _QJL_PROJ_CACHE[key] = mat
    return mat


def spherical_mse_quant(y_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantize already-rotated vectors [..., D] via 1 FP16 norm + Beta(D) Lloyd-Max."""
    norm = torch.linalg.vector_norm(y_rot, dim=-1, keepdim=True)
    centroids = beta_sphere_codebook(bits, head_dim=y_rot.shape[-1], device=y_rot.device, dtype=torch.float32)
    return norm.to(torch.float16).float() * _nearest_codebook_quantize(y_rot / norm.clamp_min(1e-8), centroids)


def spherical_pair_quant(y_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantize already-rotated 128-dim vectors via locked M3.5 SPH2_PAIR16 (2b) / SPH3_PAIR64 (3b)."""
    if y_rot.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected last dim {HEAD_DIM} for pair VQ, got {y_rot.shape[-1]}")
    if bits not in (2, 3):
        raise ValueError(f"spherical_pair_quant supports bits in (2, 3), got {bits}")
    cb_vals = KVALUES_SPH2_PAIR16 if bits == 2 else KVALUES_SPH3_PAIR64
    yf = y_rot.float()
    norm = torch.linalg.vector_norm(yf, dim=-1, keepdim=True)
    u = yf / norm.clamp_min(1e-8)
    cb = torch.tensor(cb_vals, device=y_rot.device, dtype=torch.float32)
    idx = (2.0 * (u.reshape(-1, 2) @ cb.t()) - (cb * cb).sum(dim=-1).unsqueeze(0)).argmax(dim=-1)
    return (norm.to(torch.float16).float() * cb[idx].reshape(u.shape)).to(y_rot.dtype)


def turbo_prod_quant(y_rot: torch.Tensor, bits: int, layer_idx: int, tag: str) -> torch.Tensor:
    """TurboQuant-Prod in rotated space: (b-1)-bit Spherical MSE + 1-bit exact Gaussian QJL residual."""
    if bits < 2:
        raise ValueError(f"TurboQuant-Prod requires bits >= 2 (got {bits})")
    d = y_rot.shape[-1]
    y_mse = spherical_mse_quant(y_rot, bits=bits - 1)
    res = (y_rot - y_mse).float()
    r_res = torch.linalg.vector_norm(res, dim=-1, keepdim=True).to(torch.float16).float()
    scale = math.sqrt(0.5 * math.pi) / float(d)
    if res.ndim == 4:
        pi_mat = gaussian_qjl_matrix(tag, layer_idx, res.shape[1], d, res.device, torch.float32)
        z = torch.where(torch.einsum("bhtd,hmd->bhtm", res, pi_mat) >= 0.0, 1.0, -1.0)
        return y_mse + scale * r_res * torch.einsum("bhtm,hmd->bhtd", z, pi_mat)
    pi_mat = gaussian_qjl_matrix(tag, layer_idx, 1, d, res.device, torch.float32)[0]
    z = torch.where(res @ pi_mat.t() >= 0.0, 1.0, -1.0)
    return y_mse + scale * r_res * (z @ pi_mat)


_FWHT_RESIDUAL_PROJECTION_CACHE: dict[tuple[str, int, int], float] = {}


def turbo_fwht_bytes(bits: int) -> tuple[float, float]:
    """Exact per-vector byte budget of the v(N+1) FWHT-residual codec: K = fp16 norm + 1b Spherical + fp16 ||r||_2 + `bits`b residual, V = (`bits`+1)b Spherical."""
    return 20.0 + 16.0 * int(bits), 18.0 + 16.0 * int(bits)


def turbo_fwht_residual_projection(residual_quant: str, bits: int, head_dim: int = HEAD_DIM) -> float:
    """Calibrated Lloyd-Max projection ratio E[<u, u_hat>] / E[|u|^2] of the residual code on S^{D-1}."""
    key = (residual_quant, int(bits), int(head_dim))
    cached = _FWHT_RESIDUAL_PROJECTION_CACHE.get(key)
    if cached is not None:
        return cached
    g = torch.randn(4096, head_dim, generator=torch.Generator(device="cpu").manual_seed(20261229 + bits), dtype=torch.float32)
    u = g / torch.linalg.vector_norm(g, dim=-1, keepdim=True)
    u_hat = d4_lattice_quant(u, bits=bits) if residual_quant == "d4" else spherical_mse_quant(u, bits=bits)
    ratio = float(((u * u_hat).sum(dim=-1) / (u * u).sum(dim=-1)).mean().item())
    _FWHT_RESIDUAL_PROJECTION_CACHE[key] = ratio
    return ratio


def turbo_fwht_quant(
    y_rot: torch.Tensor, bits: int, layer_idx: int, tag: str, *, residual_quant: str = "beta_lm", debias: bool = True,
) -> torch.Tensor:
    """v(N+1) structured residual codec: 1-bit Spherical base + `bits`-bit antipodal residual on an independently seeded O(D log D) RHT.

    Replaces turbo_prod_quant's dense O(D^2) 1-bit Gaussian QJL (per-coordinate variance (pi/2)||r||^2/D) with a
    deterministic Lloyd-Max (or D4) code on the Rademacher-FWHT-rotated residual r = y_rot - y_base. The residual is
    re-rotated with an independent seed (Gaussianising it for the scalar code) and reconstructed from its exact fp16
    ||r||_2 scale; the calibrated projection ratio compensates radial shrinkage so E[<q, k_hat>] = <q, k_rot>.
    """
    if bits < 2:
        raise ValueError(f"turbo_fwht_quant requires residual bits >= 2 (got {bits})")
    if residual_quant not in ("beta_lm", "d4"):
        raise ValueError(f"residual_quant must be 'beta_lm' or 'd4', got {residual_quant!r}")
    d = y_rot.shape[-1]
    y_base = spherical_mse_quant(y_rot, bits=1)
    res = y_rot.float() - y_base.float()
    r_rot, signs = rht_forward(res.reshape(-1, 1, 1, d) if res.ndim != 4 else res, layer_idx=layer_idx, tag=f"{tag}_fwht_res", block_size=d)
    r_hat = d4_lattice_quant(r_rot, bits=bits) if residual_quant == "d4" else spherical_mse_quant(r_rot, bits=bits)
    if debias:
        r_hat = r_hat / turbo_fwht_residual_projection(residual_quant, bits, d)
    r_rec = rht_inverse(r_hat, signs, block_size=d)
    if res.ndim != 4:
        r_rec = r_rec.reshape(res.shape)
    return y_base + r_rec.to(y_base.dtype)


POLAR_LEVEL_BITS: dict[int, tuple[int, ...]] = {
    4: (4, 5, 5, 4, 4, 4, 4),
    3: (3, 4, 4, 3, 3, 3, 3),
    2: (2, 3, 3, 2, 2, 2, 2),
}


def polar_recursive_bit_count(bits: int) -> int:
    total, n_pairs = 16, 64
    for b_l in POLAR_LEVEL_BITS[bits]:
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
        a, b = paired[..., 0], paired[..., 1]
        centroids = polar_angle_codebook(lvl, b_l, device=y_rot.device, dtype=torch.float32)
        q_thetas.append(_nearest_codebook_quantize(torch.atan2(b, a), centroids))
        curr = torch.hypot(a, b)
    curr = curr.to(torch.float16).float()
    for lvl in range(len(sched) - 1, -1, -1):
        th = q_thetas[lvl]
        curr = torch.stack([curr * torch.cos(th), curr * torch.sin(th)], dim=-1).reshape(*curr.shape[:-1], curr.shape[-1] * 2)
    return curr


D4_R2_MAX: dict[int, int] = {2: 10, 3: 40, 4: 160}


def d4_codebook_256(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return exact antipodal-symmetric 255-entry D4 codebook."""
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
        elif n2 == 10 and v > (-v[0], -v[1], -v[2], -v[3]):
            outer_pos.append(v)
    assert len(inner) == 169 and len(outer_pos) == 72
    outer_pos.sort()
    sel = list(inner)
    for i in range(43):
        v = outer_pos[(i * 72) // 43]
        sel.extend((v, (-v[0], -v[1], -v[2], -v[3])))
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
        flip = torch.zeros_like(f).scatter_(-1, worst_idx, delta)
        f = torch.where(parity.unsqueeze(-1), f + flip, f)
    return f


def _d4_quant_given_alpha(u_4d: torch.Tensor, bits: int, alpha: float) -> torch.Tensor:
    if bits == 2:
        cb = d4_codebook_256(device=u_4d.device, dtype=torch.float32) * alpha
        cb_norm2 = (cb * cb).sum(dim=-1)
        flat = u_4d.reshape(-1, 4)
        out = torch.empty_like(flat)
        for start in range(0, flat.shape[0], 65536):
            sub = flat[start : start + 65536]
            out[start : start + 65536] = cb[(2.0 * (sub @ cb.t()) - cb_norm2.unsqueeze(0)).argmax(dim=-1)]
        return out.reshape_as(u_4d)
    r2_max = float(D4_R2_MAX[bits])
    z = u_4d / alpha
    f = conway_sloane_nearest_d4(z)
    oob = (f * f).sum(dim=-1) > r2_max
    if oob.any():
        safe_r = math.sqrt(r2_max) - 1.05
        z_norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(1e-8)
        f = conway_sloane_nearest_d4(torch.where(oob.unsqueeze(-1), z * (safe_r / z_norm), z))
        still_oob = (f * f).sum(dim=-1) > r2_max
        if still_oob.any():
            f = torch.where(still_oob.unsqueeze(-1), conway_sloane_nearest_d4(z * ((safe_r - 0.5) / z_norm)), f)
    return f * alpha


def optimal_d4_alpha(bits: int) -> float:
    """Deterministically calibrate optimal D4 step alpha on S^{127} unit vectors."""
    if bits in _D4_ALPHA_CACHE:
        return _D4_ALPHA_CACHE[bits]
    g = torch.randn(4096, 128, generator=torch.Generator(device="cpu").manual_seed(20261212 + bits), dtype=torch.float32)
    u_4d = (g / torch.linalg.vector_norm(g, dim=-1, keepdim=True)).reshape(-1, 32, 4)
    grid = [0.48 + 0.02 * i for i in range(20)] if bits == 2 else ([0.24 + 0.015 * i for i in range(18)] if bits == 3 else [0.12 + 0.01 * i for i in range(18)])
    inv_sqrt_d = 1.0 / math.sqrt(float(HEAD_DIM))
    best_alpha, best_mse = grid[0] * inv_sqrt_d, float("inf")
    for alpha in [a * inv_sqrt_d for a in grid]:
        mse = float(((u_4d - _d4_quant_given_alpha(u_4d, bits, alpha)) ** 2).mean().item())
        if mse < best_mse:
            best_mse, best_alpha = mse, alpha
    for mult in (0.94, 0.97, 1.0, 1.03, 1.06):
        alpha = best_alpha * mult
        mse = float(((u_4d - _d4_quant_given_alpha(u_4d, bits, alpha)) ** 2).mean().item())
        if mse < best_mse:
            best_mse, best_alpha = mse, alpha
    _D4_ALPHA_CACHE[bits] = best_alpha
    return best_alpha


def d4_lattice_quant(y_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """4D D4 spherical lattice VQ in rotated space (D = 128)."""
    if y_rot.shape[-1] % 4 != 0:
        raise ValueError(f"D4 lattice requires head_dim % 4 == 0, got {y_rot.shape[-1]}")
    norm = torch.linalg.vector_norm(y_rot, dim=-1, keepdim=True)
    u = y_rot / norm.clamp_min(1e-8)
    u_hat = _d4_quant_given_alpha(u.reshape(*u.shape[:-1], u.shape[-1] // 4, 4), bits=bits, alpha=optimal_d4_alpha(bits)).reshape_as(u)
    return norm.to(torch.float16).float() * u_hat


def rope_nope_indices(head_dim: int = HEAD_DIM, partial_rotary_factor: float = 0.5) -> tuple[list[int], list[int]]:
    """Exact LFM3 zero-tail partial RoPE vs NoPE index partition."""
    half = head_dim // 2
    rope_angles = int(partial_rotary_factor * head_dim) // 2
    return (
        list(range(0, rope_angles)) + list(range(half, half + rope_angles)),
        list(range(rope_angles, half)) + list(range(half + rope_angles, head_dim)),
    )


def split_rope_nope_quant(
    x: torch.Tensor, layer_idx: int, tag: str, bits_rope: int, bits_nope: int,
    use_turbo_prod: bool = False, partial_rotary_factor: float = 0.5,
) -> torch.Tensor:
    """Block-split RHT respecting exact RoPE vs NoPE subspaces (each 64 dims -> H_64)."""
    rope_idx, nope_idx = rope_nope_indices(x.shape[-1], partial_rotary_factor)
    if len(rope_idx) != 64 or len(nope_idx) != 64:
        raise ValueError(f"Expected 64/64 split, got {len(rope_idx)}/{len(nope_idx)}")
    r_idx_t = torch.tensor(rope_idx, device=x.device, dtype=torch.long)
    n_idx_t = torch.tensor(nope_idx, device=x.device, dtype=torch.long)

    def _quant_half(sub: torch.Tensor, suffix: str, bits: int) -> torch.Tensor:
        y, s = rht_forward(sub, layer_idx=layer_idx, tag=f"{tag}_{suffix}", block_size=64)
        y_hat = turbo_prod_quant(y, bits=bits, layer_idx=layer_idx, tag=f"{tag}_{suffix}") if (use_turbo_prod and bits >= 2) else spherical_mse_quant(y, bits=bits)
        return rht_inverse(y_hat, s, block_size=64)

    out = torch.empty_like(x, dtype=torch.float32)
    out.index_copy_(-1, r_idx_t, _quant_half(x.index_select(-1, r_idx_t), "rope64", bits_rope))
    out.index_copy_(-1, n_idx_t, _quant_half(x.index_select(-1, n_idx_t), "nope64", bits_nope))
    return out.to(x.dtype)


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


_BASELINE_QUANT_FNS = {
    "q4_0": quant_dequant_q4_0,
    "iq4_nl": quant_dequant_iq4_nl,
    "q8_0": quant_dequant_q8_0,
    "u3_qk32": lambda x: quant_dequant_uniform_qk32(x, 3),
    "ll3_qk32": lambda x: quant_dequant_lloydmax_qk32(x, 3),
    "u2_qk32": lambda x: quant_dequant_uniform_qk32(x, 2),
    "ll2_qk32": lambda x: quant_dequant_lloydmax_qk32(x, 2),
}


class SandruneBaselineCodec(BaseKVCodec):
    """Exact replica of src/llama-kv-cache.cpp + copy_to_quant.comp."""

    def __init__(
        self, name: str, quant_fn_name: str, rotate: bool, tier_bpb: float, bytes_per_vec: float, desc: str,
        *, calib_scales_k: dict[int, torch.Tensor] | None = None, calib_scales_v: dict[int, torch.Tensor] | None = None,
        family: str = "baseline",
    ) -> None:
        super().__init__(CodecSpec(name, family, tier_bpb, bytes_per_vec, bytes_per_vec, description=desc))
        self.quant_fn_name = quant_fn_name
        self.rotate = rotate
        self.calib_scales_k = calib_scales_k or {}
        self.calib_scales_v = calib_scales_v or {}

    def _apply_quant(self, x: torch.Tensor) -> torch.Tensor:
        fn = _BASELINE_QUANT_FNS.get(self.quant_fn_name)
        if fn is None:
            raise ValueError(f"Unknown baseline quantizer {self.quant_fn_name!r}")
        return fn(x)

    def _transform(self, x: torch.Tensor, layer_idx: int, rot_block: int, scales_map: dict[int, torch.Tensor]) -> torch.Tensor:
        d_scale = scales_map.get(layer_idx)
        d_t = d_scale.to(device=x.device, dtype=torch.float32) if d_scale is not None else None
        cur = (x.float() / d_t) if d_t is not None else x
        out = fwht(self._apply_quant(fwht(cur, block_size=rot_block)), block_size=rot_block) if self.rotate else self._apply_quant(cur)
        return (out.float() * d_t if d_t is not None else out).to(x.dtype)

    def transform_k(self, k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self._transform(k, layer_idx, 128, self.calib_scales_k)

    def transform_v(self, v: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self._transform(v, layer_idx, 64, self.calib_scales_v)


class GeometricKVCodec(BaseKVCodec):
    """Unified wrapper for G1..G5 geometric KV codecs."""

    def __init__(
        self, name: str, family: str, mode: str, bits_k: int, bits_v: int,
        tier_bpb: float, bytes_k: float, bytes_v: float,
        *, calib_scales_k: dict[int, torch.Tensor] | None = None, calib_scales_v: dict[int, torch.Tensor] | None = None,
        partial_rope_layers: set[int] | None = None, two_stage_rht: bool = False, desc: str = "",
    ) -> None:
        super().__init__(CodecSpec(name, family, tier_bpb, bytes_k, bytes_v, description=desc))
        self.mode, self.bits_k, self.bits_v = mode, bits_k, bits_v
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
        return rht_inverse(rht_inverse(y, s2, block_size=y.shape[-1]), s1, block_size=y.shape[-1])

    def _quant_in_mode(self, x: torch.Tensor, layer_idx: int, kind: str, bits: int, use_turbo: bool) -> torch.Tensor:
        if self.mode == "split_rope_nope" and kind == "k" and layer_idx in self.partial_rope_layers:
            return split_rope_nope_quant(x, layer_idx=layer_idx, tag=f"shared_split_{kind}", bits_rope=bits, bits_nope=bits, use_turbo_prod=use_turbo, partial_rotary_factor=0.5)
        d_scale = (self.calib_scales_k if kind == "k" else self.calib_scales_v).get(layer_idx)
        d_t = d_scale.to(device=x.device, dtype=torch.float32) if d_scale is not None else None
        x_eq = (x.float() / d_t) if d_t is not None else x.float()
        y, rht_state = self._rht_fwd(x_eq, layer_idx=layer_idx, tag=f"shared_rht{'2' if self.two_stage_rht else ''}_{kind}")
        if self.mode in ("spherical", "equil_sph", "split_rope_nope"):
            y_hat = spherical_mse_quant(y, bits=bits)
        elif self.mode in ("sph_pair", "equil_sph_pair"):
            y_hat = spherical_pair_quant(y, bits=bits)
        elif self.mode in ("turbo_prod", "equil_turbo_prod"):
            y_hat = turbo_prod_quant(y, bits=bits, layer_idx=layer_idx, tag=f"shared_qjl_{kind}") if use_turbo else spherical_mse_quant(y, bits=bits)
        elif self.mode in ("turbo_fwht", "equil_turbo_fwht"):
            y_hat = turbo_fwht_quant(y, bits=bits, layer_idx=layer_idx, tag=f"shared_fwht_{kind}") if use_turbo else spherical_mse_quant(y, bits=bits)
        elif self.mode == "polar":
            y_hat = polar_recursive_quant(y, bits=bits)
        elif self.mode == "d4":
            y_hat = d4_lattice_quant(y, bits=bits)
        elif self.mode == "equil_rht_ll3_qk32":
            y_hat = quant_dequant_lloydmax_qk32(y, bits=bits)
        else:
            raise ValueError(f"Unknown geometric mode {self.mode!r}")
        x_hat = self._rht_inv(y_hat, rht_state)
        return (x_hat * d_t if d_t is not None else x_hat).to(x.dtype)

    def transform_k(self, k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self._quant_in_mode(k, layer_idx, "k", self.bits_k, use_turbo=self.mode in ("turbo_prod", "equil_turbo_prod", "turbo_fwht", "equil_turbo_fwht"))

    def transform_v(self, v: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self._quant_in_mode(v, layer_idx, "v", self.bits_v, use_turbo=False)


class AsymmetricKVCodec(BaseKVCodec):
    """Combine independent K and V codecs (for Axis 2 asymmetric / selective schedules)."""

    def __init__(self, name: str, codec_k: BaseKVCodec, codec_v: BaseKVCodec, tier_bpb: float, desc: str = "") -> None:
        super().__init__(CodecSpec(name, "selective_asym", tier_bpb, codec_k.spec.bytes_k_per_vec, codec_v.spec.bytes_v_per_vec, description=desc))
        self.codec_k, self.codec_v = codec_k, codec_v

    def transform_k(self, k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self.codec_k.transform_k(k, layer_idx)

    def transform_v(self, v: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self.codec_v.transform_v(v, layer_idx)


_BASELINE_SPECS: dict[str, tuple[str, bool, float, float, str, bool]] = {
    "norot_q4_0": ("q4_0", False, 4.5, 72.0, "Unrotated Q4_0 control (4.50 bpb)", False),
    "norot_iq4_nl": ("iq4_nl", False, 4.5, 72.0, "Unrotated IQ4_NL control (4.50 bpb)", False),
    "sandrune_rot_q4_0": ("q4_0", True, 4.5, 72.0, "Existing Sandrune H128/H64 + Q4_0 (4.50 bpb)", False),
    "sandrune_rot_iq4_nl": ("iq4_nl", True, 4.5, 72.0, "Existing Sandrune H128/H64 + IQ4_NL (4.50 bpb)", False),
    "sandrune_rot_q8_0": ("q8_0", True, 8.5, 136.0, "Sandrune H128/H64 + Q8_0 (8.50 bpb)", False),
    "sandrune_rot_u3_qk32": ("u3_qk32", True, 3.5, 56.0, "Sandrune H128/H64 + Uniform-3b QK=32 (3.50 bpb)", False),
    "sandrune_rot_ll3_qk32": ("ll3_qk32", True, 3.5, 56.0, "Sandrune H128/H64 + LloydMax-3b QK=32 (3.50 bpb)", False),
    "sandrune_rot_u2_qk32": ("u2_qk32", True, 2.5, 40.0, "Sandrune H128/H64 + Uniform-2b QK=32 (2.50 bpb)", False),
    "sandrune_rot_ll2_qk32": ("ll2_qk32", True, 2.5, 40.0, "Sandrune H128/H64 + LloydMax-2b QK=32 (2.50 bpb)", False),
    "equil_sandrune_rot_q4_0": ("q4_0", True, 4.5, 72.0, "Equilibrated Sandrune H128/H64 + Q4_0 (4.50 bpb)", True),
    "equil_sandrune_rot_iq4_nl": ("iq4_nl", True, 4.5, 72.0, "Equilibrated Sandrune H128/H64 + IQ4_NL (4.50 bpb)", True),
    "equil_sandrune_rot_q8_0": ("q8_0", True, 8.5, 136.0, "Equilibrated Sandrune H128/H64 + Q8_0 (8.50 bpb)", True),
    "equil_sandrune_rot_ll3_qk32": ("ll3_qk32", True, 3.5, 56.0, "Equilibrated Sandrune H128/H64 + LloydMax-3b QK=32 (3.50 bpb)", True),
    "equil_sandrune_rot_ll2_qk32": ("ll2_qk32", True, 2.5, 40.0, "Equilibrated Sandrune H128/H64 + LloydMax-2b QK=32 (2.50 bpb)", True),
}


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
    if name in _BASELINE_SPECS:
        qfn, rot, tier, bvec, desc, eq = _BASELINE_SPECS[name]
        return SandruneBaselineCodec(
            name, qfn, rot, tier, bvec, desc,
            calib_scales_k=calib_scales_k if eq else None,
            calib_scales_v=calib_scales_v if eq else None,
            family="equil_baseline" if eq else "baseline",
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

    tier_budget = {4: 4.5, 3: 3.5, 2: 2.5}
    max_bytes = {4: 72.0, 3: 56.0, 2: 40.0}
    if name in ("geom_rht_turbo_fwht_2b", "geom_equil_turbo_fwht_2b", "geom_rht_turbo_fwht_3b", "geom_equil_turbo_fwht_3b"):
        fw_bits = 3 if name.endswith("3b") else 2
        fw_eq = name.startswith("geom_equil_")
        fw_k, fw_v = turbo_fwht_bytes(fw_bits)
        assert 0.5 * (fw_k + fw_v) <= max_bytes[fw_bits + 1]
        return GeometricKVCodec(
            name, "G6_equil_turbo_fwht" if fw_eq else "G6_turbo_fwht", "equil_turbo_fwht" if fw_eq else "turbo_fwht", fw_bits, fw_bits + 1,
            tier_budget[fw_bits + 1], fw_k, fw_v,
            calib_scales_k=calib_scales_k if fw_eq else None, calib_scales_v=calib_scales_v if fw_eq else None,
            desc=f"v(N+1) TurboQuant-FWHT: K=1b Sph + {fw_bits}b FWHT-antipodal residual (O(D log D), no QJL), V={fw_bits + 1}b Sph ({fw_k:.0f}/{fw_v:.0f} B)",
        )
    for bits in (4, 3, 2):
        b_vec = 2.0 + 16.0 * bits
        b_turbo_k = 2.0 + 16.0 * (bits - 1) + 2.0 + 16.0
        b_polar = polar_recursive_bit_count(bits) / 8.0
        geom_table = (
            (f"geom_rht_spherical_{bits}b", "G1_spherical_rht", "spherical", b_vec, b_vec, False, False, False, f"RHT + 1 fp16 norm + {bits}b Beta(128) Lloyd-Max"),
            (f"geom_rht2_spherical_{bits}b", "G1_spherical_rht2", "spherical", b_vec, b_vec, False, True, False, f"2-stage RHT + 1 fp16 norm + {bits}b Beta(128) Lloyd-Max"),
            (f"geom_rht_turbo_prod_{bits}b", "G2_turbo_prod", "turbo_prod", b_turbo_k, b_vec, False, False, False, f"TurboQuant-Prod: K={bits-1}b Sph + 1b Gaussian-QJL, V={bits}b Sph"),
            (f"geom_polar_recursive_{bits}b", "G3_polar_recursive", "polar", b_polar, b_polar, False, False, False, f"Recursive 7-level 2D PolarQuant on RHT ({b_polar:.3f} B)"),
            (f"geom_d4_lattice_{bits}b", "G4_d4_lattice", "d4", b_vec, b_vec, False, False, False, f"4D D4 spherical lattice VQ on RHT ({b_vec:.1f} B)"),
            (f"geom_equil_rht_sph_{bits}b", "G5a_equil_rht_sph", "equil_sph", b_vec, b_vec, True, False, False, f"Diagonal-equilibrated RHT + {bits}b Spherical"),
            (f"geom_equil_turbo_prod_{bits}b", "G5a_equil_turbo_prod", "equil_turbo_prod", b_turbo_k, b_vec, True, False, False, f"Diagonal-equilibrated TurboQuant-Prod ({bits}b tier)"),
            (f"geom_split_rope_nope_{bits}b", "G5b_split_rope_nope", "split_rope_nope", 4.0 + 16.0 * bits, b_vec, False, False, True, f"Block-split H64 RoPE/NoPE RHT + {bits}b Spherical"),
        )
        for gname, fam, mode, bk, bv, use_eq, two_st, use_pr, desc in geom_table:
            if name == gname:
                assert 0.5 * (bk + bv) <= max_bytes[bits]
                return GeometricKVCodec(
                    name, fam, mode, bits, bits, tier_budget[bits], bk, bv,
                    calib_scales_k=calib_scales_k if use_eq else None,
                    calib_scales_v=calib_scales_v if use_eq else None,
                    partial_rope_layers=partial_rope_layers if use_pr else None,
                    two_stage_rht=two_st,
                    desc=desc,
                )

    for bits, cname in ((2, "SPH2_PAIR16"), (3, "SPH3_PAIR64")):
        b_vec = 2.0 + 16.0 * bits
        if name == f"geom_sph_pair_{bits}b":
            return GeometricKVCodec(name, "M35_sph_pair", "sph_pair", bits, bits, tier_budget[bits], b_vec, b_vec, desc=f"M3.5 RHT + {cname} ({int(b_vec)} B/vec)")
        if name == f"geom_equil_sph_pair_{bits}b":
            return GeometricKVCodec(name, "M35_equil_sph_pair", "equil_sph_pair", bits, bits, tier_budget[bits], b_vec, b_vec, calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v, desc=f"M3.5 Equilibrated RHT + {cname} ({int(b_vec)} B/vec)")

    raise ValueError(f"Unknown codec name: {name!r}")


SELECTIVE_D4_TIER_BYTES: dict[str, tuple[float, float]] = {
    "iq4_nl": (72.0, 72.0),  # equil_sandrune_rot_iq4_nl (4.50 bpb) protected tier
    "sph3": (50.0, 50.0),  # geom_equil_rht_sph_3b (3.125 bpb) intermediate tier
    "d4_2b": (34.0, 34.0),  # geom_equil_d4_2b (2.125 bpb) compressed tier
}


def plan_selective_d4_tiers(
    safety: dict[tuple[int, str], bool], attn_layers: list[int], *, effective_bpb: Callable[[dict[int, tuple[str, str]]], float],
    budget_bpb: float, sensitivity: dict[tuple[int, str], float] | None = None, three_tier: bool = False,
) -> tuple[dict[int, tuple[str, str]], list[str]]:
    """Slot-weighted selective D4 allocator: safe=false components at 'iq4_nl', safe=true at 'd4_2b'.

    `effective_bpb` receives the candidate per-layer (K tier, V tier) map and must return the maximum slot-weighted
    exact-or-padded bpb across every evaluation sequence length. With `three_tier`, safe components are upgraded
    greedily from 'd4_2b' to 'sph3' in descending measured sensitivity while the budget holds. Fails closed when even
    the two-tier protection plan exceeds the budget.
    """
    tiers = {il: (("d4_2b" if safety.get((il, "k"), False) else "iq4_nl"), ("d4_2b" if safety.get((il, "v"), False) else "iq4_nl")) for il in attn_layers}
    if effective_bpb(tiers) > budget_bpb + 1e-6:
        raise ValueError(f"selective D4 protection plan exceeds budget {budget_bpb} bpb (eff={effective_bpb(tiers):.4f})")
    upgraded: list[str] = []
    if three_tier:
        sens = sensitivity or {}
        ranked = sorted(((il, r) for il in attn_layers for r in ("k", "v")), key=lambda ir: sens.get(ir, 0.0), reverse=True)
        for il, role in ranked:
            if not safety.get((il, role), False):
                continue
            prev = tiers[il]
            tiers[il] = ("sph3", prev[1]) if role == "k" else (prev[0], "sph3")
            if effective_bpb(tiers) <= budget_bpb + 1e-6:
                upgraded.append(f"L{il:02d}_{role}")
            else:
                tiers[il] = prev
    return tiers, upgraded
