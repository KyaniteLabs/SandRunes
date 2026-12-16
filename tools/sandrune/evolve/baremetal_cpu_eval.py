#!/usr/bin/env python3
"""Native Bare-Metal CPU ISA Evolve backend for Q4_0, Q8_0, Q4_K, and Q6_K matvec micro-kernels.

Compiles candidate C17 micro-kernels directly against baremetal/core/quant.c and
baremetal/include/model.h, checks strict numerical parity against the canonical scalar
reference (NMSE < 1e-10, max_rel <= 1e-5, and exact max_ab_diff == 0.0 when A and B
share SIMD width), measures an empirical A/A noise floor, and evaluates candidates via
paired ABBA/BAAB wall-clock timing (CLOCK_MONOTONIC_RAW) using a single consistent
paired log-ratio Student-t estimator for both speedup and 95% confidence interval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BM_ROOT = _REPO_ROOT / "baremetal"

VALID_QUANTS = ("q4_0", "q8_0", "q4_K", "q6_K")
VALID_ISAS = ("avx2", "neon", "scalar")
VALID_ROWS_PER_ITER = (1, 2, 4, 8)
VALID_K_UNROLL = (1, 2, 4)
VALID_PREFETCH_DIST = (0, 1, 2, 4)
VALID_SIMD_WIDTH = (128, 256)
VALID_ACCUM_CHAINS = (1, 2, 4)

# Quantized activation block layout matching baremetal/include/model.h
_ACT_LAYOUT: Dict[str, Tuple[int, int]] = {
    "q4_0": (32, 34),    # block_q8_0: 2B fp16 d + 32B int8 qs
    "q8_0": (32, 34),    # block_q8_0
    "q4_K": (256, 292),  # block_q8_K: 4B float d + 256B int8 qs + 32B int16 bsums
    "q6_K": (256, 292),  # block_q8_K
}


def compute_cpu_matvec_traffic_bytes(quant_type: str, m: int, k: int) -> Dict[str, int]:
    """Count full A (weights) + B (quantized activations) + C (f32 outputs) memory traffic in bytes."""
    if quant_type not in VALID_QUANTS:
        raise ValueError(f"Unsupported quant_type {quant_type!r}")
    spec = QUANT_LAYOUT[quant_type]
    blk_k = int(spec["block_k"])
    w_bytes = int(m) * (int(k) // blk_k) * int(spec["block_bytes"])
    act_blk_k, act_blk_bytes = _ACT_LAYOUT[quant_type]
    b_bytes = ((int(k) + act_blk_k - 1) // act_blk_k) * act_blk_bytes
    c_bytes = int(m) * 4
    return {
        "weight_bytes": w_bytes,
        "activation_bytes": b_bytes,
        "output_bytes": c_bytes,
        "total_bytes": w_bytes + b_bytes + c_bytes,
    }

DEFAULT_PARITY_NMSE_LIMIT = 1e-10
DEFAULT_PARITY_MAX_REL_LIMIT = 1e-5


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta I_x(a, b) via Lentz's method."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) using math.lgamma."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_975(df: int) -> float:
    """Exact two-sided 95% Student-t critical value t_{0.975, df} for any df >= 1."""
    if df < 1:
        raise ValueError("degrees of freedom must be >= 1")
    lo = 1.95
    hi = 13.0
    a = 0.5 * float(df)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        x = float(df) / (float(df) + mid * mid)
        two_sided_p = _reg_inc_beta(a, 0.5, x)
        if two_sided_p > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def validate_isa_for_host(
    isa: str,
    *,
    host_machine: Optional[str] = None,
    host_isa: Optional[str] = None,
) -> None:
    """Fail closed when requested target ISA cannot execute honestly on the current host."""
    if isa not in VALID_ISAS:
        raise ValueError(f"Unsupported isa {isa!r}; expected one of {VALID_ISAS}")
    if isa == "scalar":
        return
    mach = (host_machine if host_machine is not None else platform.machine()).lower()
    if isa == "neon":
        if mach not in ("aarch64", "arm64"):
            raise ValueError(f"ISA 'neon' requires an aarch64/arm64 host (current host: {mach!r})")
        return
    if isa == "avx2":
        if mach not in ("x86_64", "amd64"):
            raise ValueError(f"ISA 'avx2' requires an x86_64 host (current host: {mach!r})")
        detected = host_isa if host_isa is not None else (detect_host_isa() if host_machine is None else "avx2")
        if detected != "avx2":
            raise ValueError(f"ISA 'avx2' requires AVX2+FMA CPU support (detected host ISA: {detected!r})")


def _scalar_no_vec_flags(compiler: str) -> List[str]:
    """Return compiler-appropriate flags to genuinely disable loop and SLP vectorization."""
    name = Path(compiler).name.lower()
    is_clang = "clang" in name
    if not is_clang:
        try:
            ver = subprocess.run([compiler, "--version"], text=True, capture_output=True, timeout=5)
            is_clang = "clang" in (ver.stdout + ver.stderr).lower()
        except OSError:
            is_clang = False
    if is_clang:
        return ["-fno-tree-vectorize", "-fno-slp-vectorize"]
    return ["-fno-tree-vectorize", "-fno-tree-slp-vectorize"]


def _host_support_sources(isa: str, host_machine: str) -> List[Tuple[Path, List[str]]]:
    """Return arch-specific bare-metal SIMD object sources needed by quant.c on host_machine."""
    del isa  # quant.c dispatch symbols depend on the host target architecture
    mach = host_machine.lower()
    if mach in ("x86_64", "amd64"):
        return [(_BM_ROOT / "kernels" / "x86_64" / "avx2.c", ["-mavx2", "-mfma"])]
    if mach in ("aarch64", "arm64"):
        return [(_BM_ROOT / "arch" / "aarch64" / "simd_neon.c", [])]
    return []

QUANT_LAYOUT: Dict[str, Dict[str, Any]] = {
    "q4_0": {
        "block_k": 32,
        "block_bytes": 18,
        "w_struct": "struct bm_block_q4_0",
        "x_struct": "struct bm_block_q8_0",
        "ref_dot": "bm_dot_q4_0_q8_0_scalar",
        "quant_x": "bm_quantize_row_q8_0",
    },
    "q8_0": {
        "block_k": 32,
        "block_bytes": 34,
        "w_struct": "struct bm_block_q8_0",
        "x_struct": "struct bm_block_q8_0",
        "ref_dot": "bm_dot_q8_0_q8_0_scalar",
        "quant_x": "bm_quantize_row_q8_0",
    },
    "q4_K": {
        "block_k": 256,
        "block_bytes": 144,
        "w_struct": "struct bm_block_q4_K",
        "x_struct": "struct bm_block_q8_K",
        "ref_dot": "bm_dot_q4_K_q8_K_scalar",
        "quant_x": "bm_quantize_row_q8_K",
    },
    "q6_K": {
        "block_k": 256,
        "block_bytes": 210,
        "w_struct": "struct bm_block_q6_K",
        "x_struct": "struct bm_block_q8_K",
        "ref_dot": "bm_dot_q6_K_q8_K_scalar",
        "quant_x": "bm_quantize_row_q8_K",
    },
}


def detect_host_isa() -> str:
    """Detect the highest supported bare-metal CPU SIMD ISA on the current host."""
    mach = platform.machine().lower()
    if mach in ("aarch64", "arm64"):
        return "neon"
    if mach in ("x86_64", "amd64"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            txt = cpuinfo.read_text(encoding="utf-8", errors="ignore").lower()
            if " avx2" in txt and " fma" in txt:
                return "avx2"
    return "scalar"


def detect_compiler() -> str:
    """Select an available C compiler (clang or gcc) for native bare-metal micro-kernel eval."""
    for cand in ("clang", "gcc", "cc"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No C compiler (clang/gcc/cc) found on PATH for baremetal_cpu_eval")


@dataclass(frozen=True)
class BaremetalCpuGenome:
    """Searchable bare-metal CPU matvec micro-kernel parameters."""

    quant_type: str
    isa: str
    rows_per_iter: int = 1
    k_unroll: int = 1
    prefetch_dist: int = 0
    simd_width: int = 256
    accum_chains: int = 1

    def __post_init__(self) -> None:
        if self.quant_type not in VALID_QUANTS:
            raise ValueError(f"Unsupported quant_type {self.quant_type!r}; expected one of {VALID_QUANTS}")
        if self.isa not in VALID_ISAS:
            raise ValueError(f"Unsupported isa {self.isa!r}; expected one of {VALID_ISAS}")
        if type(self.rows_per_iter) is not int or self.rows_per_iter not in VALID_ROWS_PER_ITER:
            raise ValueError(f"Invalid rows_per_iter {self.rows_per_iter!r}; expected {VALID_ROWS_PER_ITER}")
        if type(self.k_unroll) is not int or self.k_unroll not in VALID_K_UNROLL:
            raise ValueError(f"Invalid k_unroll {self.k_unroll!r}; expected {VALID_K_UNROLL}")
        if type(self.prefetch_dist) is not int or self.prefetch_dist not in VALID_PREFETCH_DIST:
            raise ValueError(f"Invalid prefetch_dist {self.prefetch_dist!r}; expected {VALID_PREFETCH_DIST}")
        if type(self.simd_width) is not int or self.simd_width not in VALID_SIMD_WIDTH:
            raise ValueError(f"Invalid simd_width {self.simd_width!r}; expected {VALID_SIMD_WIDTH}")
        if self.isa != "avx2" and self.simd_width != 128:
            raise ValueError(f"simd_width={self.simd_width} requires isa='avx2', got isa={self.isa!r}")
        if type(self.accum_chains) is not int or self.accum_chains not in VALID_ACCUM_CHAINS:
            raise ValueError(f"Invalid accum_chains {self.accum_chains!r}; expected {VALID_ACCUM_CHAINS}")

    def canonical_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def genome_id(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def mutate_axis(self, rng: random.Random, axis: Optional[str] = None) -> Tuple["BaremetalCpuGenome", str]:
        d = self.canonical_dict()
        width_choices = (128, 256) if self.isa == "avx2" else (128,)
        choices: Dict[str, Tuple[int, ...]] = {
            "rows_per_iter": VALID_ROWS_PER_ITER,
            "k_unroll": VALID_K_UNROLL,
            "prefetch_dist": VALID_PREFETCH_DIST,
            "simd_width": width_choices,
            "accum_chains": VALID_ACCUM_CHAINS,
        }
        keys = [k for k, vals in choices.items() if len(vals) > 1]
        key = axis if (axis in keys) else rng.choice(keys)
        alts = [v for v in choices[key] if v != d[key]]
        d[key] = rng.choice(alts)
        return BaremetalCpuGenome(**d), key

    def mutate(self, rng: random.Random) -> "BaremetalCpuGenome":
        child, _ = self.mutate_axis(rng)
        return child


@dataclass(frozen=True)
class CpuAbbaResult:
    """Paired ABBA/BAAB evaluation result with parity against baremetal/core/quant.c."""

    ok: bool
    quant_type: str
    isa: str
    m: int
    k: int
    a_id: str
    b_id: str
    a_parity_ok: bool
    b_parity_ok: bool
    ab_parity_ok: bool
    a_nmse: float
    b_nmse: float
    a_max_abs: float
    b_max_abs: float
    max_ab_diff: float
    a_median_us: float
    b_median_us: float
    a_gflops: float
    b_gflops: float
    a_gbps: float
    b_gbps: float
    speedup_pct: float
    ci95_low_pct: float
    ci95_high_pct: float
    rounds: int
    iters_per_sample: int
    baab_alternation: bool
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def baseline_cpu_genome(quant_type: str, isa: Optional[str] = None) -> BaremetalCpuGenome:
    sel_isa = isa if isa is not None else detect_host_isa()
    width = 256 if sel_isa == "avx2" else 128
    return BaremetalCpuGenome(
        quant_type=quant_type,
        isa=sel_isa,
        rows_per_iter=1,
        k_unroll=1,
        prefetch_dist=0,
        simd_width=width,
    )


def seed_cpu_genomes(quant_type: str, isa: Optional[str] = None) -> List[BaremetalCpuGenome]:
    sel_isa = isa if isa is not None else detect_host_isa()
    width = 256 if sel_isa == "avx2" else 128
    raw = [
        BaremetalCpuGenome(quant_type, sel_isa, rows_per_iter=1, k_unroll=1, prefetch_dist=0, simd_width=width),
        BaremetalCpuGenome(quant_type, sel_isa, rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=width),
        BaremetalCpuGenome(quant_type, sel_isa, rows_per_iter=4, k_unroll=2, prefetch_dist=2, simd_width=width),
        BaremetalCpuGenome(quant_type, sel_isa, rows_per_iter=4, k_unroll=4, prefetch_dist=2, simd_width=width),
        BaremetalCpuGenome(quant_type, sel_isa, rows_per_iter=8, k_unroll=2, prefetch_dist=2, simd_width=width),
        BaremetalCpuGenome(quant_type, sel_isa, rows_per_iter=2, k_unroll=4, prefetch_dist=4, simd_width=width),
    ]
    if sel_isa == "avx2":
        raw.append(
            BaremetalCpuGenome(quant_type, sel_isa, rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=128)
        )
    seen: set[str] = set()
    uniq: List[BaremetalCpuGenome] = []
    for g in raw:
        gid = g.genome_id()
        if gid not in seen:
            seen.add(gid)
            uniq.append(g)
    return uniq


def _block_dot_helper_c(quant_type: str, isa: str, simd_width: int, tag: str) -> str:
    """Emit a single-block dot helper for (quant_type, isa, simd_width)."""
    if isa == "scalar":
        if quant_type == "q4_0":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q4_0 * wb, const struct bm_block_q8_0 * xb) {{
    int32_t sumi = 0;
    for (uint32_t j = 0; j < 16u; ++j) {{
        const int32_t v0 = (int32_t)(wb->qs[j] & 0x0Fu) - 8;
        const int32_t v1 = (int32_t)(wb->qs[j] >> 4) - 8;
        sumi += v0 * (int32_t)xb->qs[j] + v1 * (int32_t)xb->qs[j + 16u];
    }}
    return (float)sumi * (bm_fp16_to_f32(wb->d) * bm_fp16_to_f32(xb->d));
}}
"""
        if quant_type == "q8_0":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q8_0 * wb, const struct bm_block_q8_0 * xb) {{
    int32_t sumi = 0;
    for (uint32_t j = 0; j < BM_QK_32; ++j) {{
        sumi += (int32_t)wb->qs[j] * (int32_t)xb->qs[j];
    }}
    return (float)sumi * (bm_fp16_to_f32(wb->d) * bm_fp16_to_f32(xb->d));
}}
"""
        if quant_type == "q4_K":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q4_K * wb, const struct bm_block_q8_K * xb) {{
    uint8_t sc[8], mn[8];
    for (uint32_t j = 0; j < 8u; ++j) {{
        ev_get_scale_min_k4(j, wb->scales, &sc[j], &mn[j]);
    }}
    int32_t sum_min = 0;
    for (uint32_t j = 0; j < BM_QK_K / 16u; ++j) {{
        sum_min += (int32_t)xb->bsums[j] * (int32_t)mn[j / 2u];
    }}
    int32_t sum_q = 0;
    const uint8_t * q4 = wb->qs;
    const int8_t * q8 = xb->qs;
    for (uint32_t g = 0; g < 4u; ++g) {{
        int32_t s_lo = 0, s_hi = 0;
        for (uint32_t l = 0; l < 32u; ++l) {{
            s_lo += (int32_t)(q4[l] & 0x0Fu) * (int32_t)q8[l];
            s_hi += (int32_t)(q4[l] >> 4) * (int32_t)q8[32u + l];
        }}
        sum_q += (int32_t)sc[g * 2u + 0u] * s_lo + (int32_t)sc[g * 2u + 1u] * s_hi;
        q4 += 32u;
        q8 += 64u;
    }}
    const float d = bm_fp16_to_f32(wb->d) * xb->d;
    const float dmin = bm_fp16_to_f32(wb->dmin) * xb->d;
    return d * (float)sum_q - dmin * (float)sum_min;
}}
"""
        return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q6_K * wb, const struct bm_block_q8_K * xb) {{
    const uint8_t * ql = wb->ql;
    const uint8_t * qh = wb->qh;
    const int8_t * sc = wb->scales;
    const int8_t * q8 = xb->qs;
    int32_t block_sum = 0;
    for (uint32_t half = 0; half < 2u; ++half) {{
        int32_t s[8] = {{0,0,0,0,0,0,0,0}};
        for (uint32_t l = 0; l < 32u; ++l) {{
            const uint32_t is = l / 16u;
            const int32_t q1 = (int32_t)((ql[l] & 0x0Fu) | ((qh[l] & 0x03u) << 4)) - 32;
            const int32_t q2 = (int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 0x03u) << 4)) - 32;
            const int32_t q3 = (int32_t)((ql[l] >> 4) | (((qh[l] >> 4) & 0x03u) << 4)) - 32;
            const int32_t q4 = (int32_t)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 0x03u) << 4)) - 32;
            s[is + 0u] += q1 * (int32_t)q8[l];
            s[is + 2u] += q2 * (int32_t)q8[l + 32u];
            s[is + 4u] += q3 * (int32_t)q8[l + 64u];
            s[is + 6u] += q4 * (int32_t)q8[l + 96u];
        }}
        for (uint32_t j = 0; j < 8u; ++j) {{
            block_sum += (int32_t)sc[j] * s[j];
        }}
        ql += 64u;
        qh += 32u;
        sc += 8u;
        q8 += 128u;
    }}
    return (bm_fp16_to_f32(wb->d) * xb->d) * (float)block_sum;
}}
"""

    if isa == "avx2" and simd_width == 256:
        if quant_type == "q4_0":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q4_0 * wb, const struct bm_block_q8_0 * xb) {{
    const v16i16 ones = {{1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1}};
    const v32i8 off = {{
        8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
        8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8
    }};
    v16u8 raw16;
    bm_memcpy(&raw16, wb->qs, sizeof(raw16));
    v16u8 lo = raw16 & (uint8_t)0x0Fu;
    v16u8 hi = raw16 >> (uint8_t)4;
    v32i8 qx = __builtin_shufflevector(
        (v16i8)lo, (v16i8)hi,
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31) - off;
    v32i8 qy;
    bm_memcpy(&qy, xb->qs, sizeof(qy));
    v32c qxc = (v32c)qx;
    v32c qyc = (v32c)qy;
    v32c ax = __builtin_ia32_psignb256(qxc, qxc);
    v32c sy = __builtin_ia32_psignb256(qyc, qxc);
    v16i16 dot16 = __builtin_ia32_pmaddubsw256(ax, sy);
    v8i32 dot32 = __builtin_ia32_pmaddwd256(dot16, ones);
    return (float)ev_hsum_v8i32(dot32) * (bm_fp16_to_f32(wb->d) * bm_fp16_to_f32(xb->d));
}}
"""
        if quant_type == "q8_0":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q8_0 * wb, const struct bm_block_q8_0 * xb) {{
    const v16i16 ones = {{1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1}};
    v32i8 qx, qy;
    bm_memcpy(&qx, wb->qs, sizeof(qx));
    bm_memcpy(&qy, xb->qs, sizeof(qy));
    v32c qxc = (v32c)qx;
    v32c qyc = (v32c)qy;
    v32c ax = __builtin_ia32_psignb256(qxc, qxc);
    v32c sy = __builtin_ia32_psignb256(qyc, qxc);
    v16i16 dot16 = __builtin_ia32_pmaddubsw256(ax, sy);
    v8i32 dot32 = __builtin_ia32_pmaddwd256(dot16, ones);
    return (float)ev_hsum_v8i32(dot32) * (bm_fp16_to_f32(wb->d) * bm_fp16_to_f32(xb->d));
}}
"""
        if quant_type == "q4_K":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q4_K * wb, const struct bm_block_q8_K * xb) {{
    uint8_t sc[8], mn[8];
    for (uint32_t j = 0; j < 8u; ++j) {{
        ev_get_scale_min_k4(j, wb->scales, &sc[j], &mn[j]);
    }}
    int32_t sum_min = 0;
    for (uint32_t j = 0; j < BM_QK_K / 16u; ++j) {{
        sum_min += (int32_t)xb->bsums[j] * (int32_t)mn[j / 2u];
    }}
    v8i32 acc_i = {{0,0,0,0,0,0,0,0}};
    const uint8_t * q4 = wb->qs;
    const int8_t * q8 = xb->qs;
    for (uint32_t g = 0; g < 4u; ++g) {{
        v32u8 raw32;
        v32i8 q8_lo, q8_hi;
        bm_memcpy(&raw32, q4, sizeof(raw32));
        bm_memcpy(&q8_lo, q8, sizeof(q8_lo));
        bm_memcpy(&q8_hi, q8 + 32u, sizeof(q8_hi));
        v32u8 lo = raw32 & (uint8_t)0x0Fu;
        v32u8 hi = raw32 >> (uint8_t)4;
        v16i16 p_lo = __builtin_ia32_pmaddubsw256((v32c)lo, (v32c)q8_lo);
        v16i16 p_hi = __builtin_ia32_pmaddubsw256((v32c)hi, (v32c)q8_hi);
        int16_t s0 = (int16_t)sc[g * 2u + 0u];
        int16_t s1 = (int16_t)sc[g * 2u + 1u];
        v16i16 vs0 = {{s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0}};
        v16i16 vs1 = {{s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1}};
        acc_i = acc_i + __builtin_ia32_pmaddwd256(p_lo, vs0);
        acc_i = acc_i + __builtin_ia32_pmaddwd256(p_hi, vs1);
        q4 += 32u;
        q8 += 64u;
    }}
    const float d = bm_fp16_to_f32(wb->d) * xb->d;
    const float dmin = bm_fp16_to_f32(wb->dmin) * xb->d;
    return d * (float)ev_hsum_v8i32(acc_i) - dmin * (float)sum_min;
}}
"""
        return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q6_K * wb, const struct bm_block_q8_K * xb) {{
    const uint8_t * ql = wb->ql;
    const uint8_t * qh = wb->qh;
    const int8_t * sc = wb->scales;
    const int8_t * q8 = xb->qs;
    int32_t sc_bsum = 0;
    for (uint32_t j = 0; j < 16u; ++j) {{
        sc_bsum += (int32_t)sc[j] * (int32_t)xb->bsums[j];
    }}
    v8i32 acc_i = {{0,0,0,0,0,0,0,0}};
    for (uint32_t half = 0; half < 2u; ++half) {{
        v32u8 ql0, ql1, qhv;
        v32i8 y0, y1, y2, y3;
        bm_memcpy(&ql0, ql + 0u, sizeof(ql0));
        bm_memcpy(&ql1, ql + 32u, sizeof(ql1));
        bm_memcpy(&qhv, qh, sizeof(qhv));
        bm_memcpy(&y0, q8 + 0u, sizeof(y0));
        bm_memcpy(&y1, q8 + 32u, sizeof(y1));
        bm_memcpy(&y2, q8 + 64u, sizeof(y2));
        bm_memcpy(&y3, q8 + 96u, sizeof(y3));
        v32u8 u0 = (ql0 & (uint8_t)0x0Fu) | ((qhv & (uint8_t)0x03u) << (uint8_t)4);
        v32u8 u1 = (ql1 & (uint8_t)0x0Fu) | (((qhv >> (uint8_t)2) & (uint8_t)0x03u) << (uint8_t)4);
        v32u8 u2 = (ql0 >> (uint8_t)4) | (((qhv >> (uint8_t)4) & (uint8_t)0x03u) << (uint8_t)4);
        v32u8 u3 = (ql1 >> (uint8_t)4) | (((qhv >> (uint8_t)6) & (uint8_t)0x03u) << (uint8_t)4);
        v16i16 p0 = __builtin_ia32_pmaddubsw256((v32c)u0, (v32c)y0);
        v16i16 p1 = __builtin_ia32_pmaddubsw256((v32c)u1, (v32c)y1);
        v16i16 p2 = __builtin_ia32_pmaddubsw256((v32c)u2, (v32c)y2);
        v16i16 p3 = __builtin_ia32_pmaddubsw256((v32c)u3, (v32c)y3);
        int16_t s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
        int16_t s4 = sc[4], s5 = sc[5], s6 = sc[6], s7 = sc[7];
        v16i16 vs01 = {{s0,s0,s0,s0,s0,s0,s0,s0, s1,s1,s1,s1,s1,s1,s1,s1}};
        v16i16 vs23 = {{s2,s2,s2,s2,s2,s2,s2,s2, s3,s3,s3,s3,s3,s3,s3,s3}};
        v16i16 vs45 = {{s4,s4,s4,s4,s4,s4,s4,s4, s5,s5,s5,s5,s5,s5,s5,s5}};
        v16i16 vs67 = {{s6,s6,s6,s6,s6,s6,s6,s6, s7,s7,s7,s7,s7,s7,s7,s7}};
        acc_i = acc_i + __builtin_ia32_pmaddwd256(p0, vs01);
        acc_i = acc_i + __builtin_ia32_pmaddwd256(p1, vs23);
        acc_i = acc_i + __builtin_ia32_pmaddwd256(p2, vs45);
        acc_i = acc_i + __builtin_ia32_pmaddwd256(p3, vs67);
        ql += 64u;
        qh += 32u;
        sc += 8u;
        q8 += 128u;
    }}
    const int32_t block_sum = ev_hsum_v8i32(acc_i) - 32 * sc_bsum;
    return (bm_fp16_to_f32(wb->d) * xb->d) * (float)block_sum;
}}
"""

    # 128-bit portable SIMD (NEON / SSE2 / AVX2-128) using GNU vector extensions
    if quant_type == "q4_0":
        return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q4_0 * wb, const struct bm_block_q8_0 * xb) {{
    const v8i8 off = {{8,8,8,8,8,8,8,8}};
    int32_t sumi = 0;
    for (uint32_t j = 0; j < 16u; j += 8u) {{
        v8u8 raw;
        v8i8 x0, x1;
        bm_memcpy(&raw, wb->qs + j, sizeof(raw));
        bm_memcpy(&x0, xb->qs + j, sizeof(x0));
        bm_memcpy(&x1, xb->qs + j + 16u, sizeof(x1));
        v8i8 v0 = (v8i8)(raw & (uint8_t)0x0Fu) - off;
        v8i8 v1 = (v8i8)(raw >> (uint8_t)4) - off;
        sumi += ev_dot8_i8(v0, x0) + ev_dot8_i8(v1, x1);
    }}
    return (float)sumi * (bm_fp16_to_f32(wb->d) * bm_fp16_to_f32(xb->d));
}}
"""
    if quant_type == "q8_0":
        return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q8_0 * wb, const struct bm_block_q8_0 * xb) {{
    int32_t sumi = 0;
    for (uint32_t j = 0; j < BM_QK_32; j += 8u) {{
        v8i8 qw, qx;
        bm_memcpy(&qw, wb->qs + j, sizeof(qw));
        bm_memcpy(&qx, xb->qs + j, sizeof(qx));
        sumi += ev_dot8_i8(qw, qx);
    }}
    return (float)sumi * (bm_fp16_to_f32(wb->d) * bm_fp16_to_f32(xb->d));
}}
"""
    if quant_type == "q4_K":
        return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q4_K * wb, const struct bm_block_q8_K * xb) {{
    uint8_t sc[8], mn[8];
    for (uint32_t j = 0; j < 8u; ++j) {{
        ev_get_scale_min_k4(j, wb->scales, &sc[j], &mn[j]);
    }}
    int32_t sum_min = 0;
    for (uint32_t j = 0; j < BM_QK_K / 16u; ++j) {{
        sum_min += (int32_t)xb->bsums[j] * (int32_t)mn[j / 2u];
    }}
    int32_t sum_q = 0;
    const uint8_t * q4 = wb->qs;
    const int8_t * q8 = xb->qs;
    for (uint32_t g = 0; g < 4u; ++g) {{
        int32_t s_lo = 0, s_hi = 0;
        for (uint32_t l = 0; l < 32u; l += 8u) {{
            v8u8 raw;
            v8i8 y_lo, y_hi;
            bm_memcpy(&raw, q4 + l, sizeof(raw));
            bm_memcpy(&y_lo, q8 + l, sizeof(y_lo));
            bm_memcpy(&y_hi, q8 + 32u + l, sizeof(y_hi));
            s_lo += ev_dot8_u8_i8(raw & (uint8_t)0x0Fu, y_lo);
            s_hi += ev_dot8_u8_i8(raw >> (uint8_t)4, y_hi);
        }}
        sum_q += (int32_t)sc[g * 2u + 0u] * s_lo + (int32_t)sc[g * 2u + 1u] * s_hi;
        q4 += 32u;
        q8 += 64u;
    }}
    const float d = bm_fp16_to_f32(wb->d) * xb->d;
    const float dmin = bm_fp16_to_f32(wb->dmin) * xb->d;
    return d * (float)sum_q - dmin * (float)sum_min;
}}
"""
    return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q6_K * wb, const struct bm_block_q8_K * xb) {{
    const v8i8 off32 = {{32,32,32,32,32,32,32,32}};
    const uint8_t * ql = wb->ql;
    const uint8_t * qh = wb->qh;
    const int8_t * sc = wb->scales;
    const int8_t * q8 = xb->qs;
    int32_t block_sum = 0;
    for (uint32_t half = 0; half < 2u; ++half) {{
        int32_t s[8] = {{0,0,0,0,0,0,0,0}};
        for (uint32_t l = 0; l < 32u; l += 8u) {{
            const uint32_t is = l / 16u;
            v8u8 l0, l1, hv;
            v8i8 y0, y1, y2, y3;
            bm_memcpy(&l0, ql + l, sizeof(l0));
            bm_memcpy(&l1, ql + 32u + l, sizeof(l1));
            bm_memcpy(&hv, qh + l, sizeof(hv));
            bm_memcpy(&y0, q8 + l, sizeof(y0));
            bm_memcpy(&y1, q8 + 32u + l, sizeof(y1));
            bm_memcpy(&y2, q8 + 64u + l, sizeof(y2));
            bm_memcpy(&y3, q8 + 96u + l, sizeof(y3));
            v8i8 q1 = (v8i8)((l0 & (uint8_t)0x0Fu) | ((hv & (uint8_t)0x03u) << (uint8_t)4)) - off32;
            v8i8 q2 = (v8i8)((l1 & (uint8_t)0x0Fu) | (((hv >> (uint8_t)2) & (uint8_t)0x03u) << (uint8_t)4)) - off32;
            v8i8 q3 = (v8i8)((l0 >> (uint8_t)4) | (((hv >> (uint8_t)4) & (uint8_t)0x03u) << (uint8_t)4)) - off32;
            v8i8 q4 = (v8i8)((l1 >> (uint8_t)4) | (((hv >> (uint8_t)6) & (uint8_t)0x03u) << (uint8_t)4)) - off32;
            s[is + 0u] += ev_dot8_i8(q1, y0);
            s[is + 2u] += ev_dot8_i8(q2, y1);
            s[is + 4u] += ev_dot8_i8(q3, y2);
            s[is + 6u] += ev_dot8_i8(q4, y3);
        }}
        for (uint32_t j = 0; j < 8u; ++j) {{
            block_sum += (int32_t)sc[j] * s[j];
        }}
        ql += 64u;
        qh += 32u;
        sc += 8u;
        q8 += 128u;
    }}
    return (bm_fp16_to_f32(wb->d) * xb->d) * (float)block_sum;
}}
"""


def emit_c_kernel(genome: BaremetalCpuGenome, fn_name: str) -> str:
    """Emit a freestanding-compatible C17 matvec micro-kernel for a BaremetalCpuGenome."""
    spec = QUANT_LAYOUT[genome.quant_type]
    w_t = spec["w_struct"]
    x_t = spec["x_struct"]
    blk_k = spec["block_k"]
    r_tile = genome.rows_per_iter
    ku = genome.k_unroll
    pf = genome.prefetch_dist
    chains = genome.accum_chains
    step = max(ku, chains)
    tag = fn_name

    blk_fn = _block_dot_helper_c(genome.quant_type, genome.isa, genome.simd_width, tag)

    row_ptrs = "\n".join(
        f"        const {w_t} * w{ri} = w_base + (size_t)(r + {ri}u) * nb;"
        for ri in range(r_tile)
    )
    if chains == 1:
        acc_decls = "\n".join(
            f"        float acc{ri} = 0.0f;"
            for ri in range(r_tile)
        )
    else:
        acc_decls = "\n".join(
            f"        float acc{ri}_{ci} = 0.0f;"
            for ri in range(r_tile)
            for ci in range(chains)
        )
    pf_lines: List[str] = []
    if pf > 0:
        pf_lines.append(f"            if (ib + {pf}u < nb) {{")
        for ri in range(r_tile):
            pf_lines.append(f"                __builtin_prefetch(&w{ri}[ib + {pf}u], 0, 1);")
        pf_lines.append(f"                __builtin_prefetch(&x_q[ib + {pf}u], 0, 3);")
        pf_lines.append("            }")
    pf_block = "\n".join(pf_lines)

    unroll_body_lines: List[str] = []
    for u in range(step):
        unroll_body_lines.append(f"            const {x_t} * xu{u} = &x_q[ib + {u}u];")
        ci = u % chains
        for ri in range(r_tile):
            acc_var = f"acc{ri}" if chains == 1 else f"acc{ri}_{ci}"
            unroll_body_lines.append(f"            {acc_var} += bm_ev_blk_{tag}(&w{ri}[ib + {u}u], xu{u});")
    unroll_body = "\n".join(unroll_body_lines)

    rem_body = "\n".join(
        f"            {'acc' + str(ri) if chains == 1 else 'acc' + str(ri) + '_0'} += bm_ev_blk_{tag}(&w{ri}[ib], &x_q[ib]);"
        for ri in range(r_tile)
    )
    if chains == 1:
        store_lines = "\n".join(
            f"        y[r + {ri}u] = acc{ri};"
            for ri in range(r_tile)
        )
    else:
        store_lines = "\n".join(
            f"        y[r + {ri}u] = " + " + ".join(f"acc{ri}_{ci}" for ci in range(chains)) + ";"
            for ri in range(r_tile)
        )
    vzero = "    __builtin_ia32_vzeroupper();\n" if (genome.isa == "avx2" and genome.simd_width == 256) else ""

    return f"""{blk_fn}
static void {fn_name}(const void * w_void, const void * x_void, float * y, uint32_t m, uint32_t k) {{
    const {w_t} * w_base = (const {w_t} *)w_void;
    const {x_t} * x_q = (const {x_t} *)x_void;
    const uint32_t nb = k / {blk_k}u;
    uint32_t r = 0u;
    for (; r + {r_tile}u <= m; r += {r_tile}u) {{
{row_ptrs}
{acc_decls}
        uint32_t ib = 0u;
        for (; ib + {step}u <= nb; ib += {step}u) {{
{pf_block}
{unroll_body}
        }}
        for (; ib < nb; ++ib) {{
{rem_body}
        }}
{store_lines}
    }}
    for (; r < m; ++r) {{
        const {w_t} * wr = w_base + (size_t)r * nb;
        float acc = 0.0f;
        for (uint32_t ib = 0u; ib < nb; ++ib) {{
            acc += bm_ev_blk_{tag}(&wr[ib], &x_q[ib]);
        }}
        y[r] = acc;
    }}
{vzero}}}
"""


def _emit_harness_source(a: BaremetalCpuGenome, b: BaremetalCpuGenome) -> str:
    spec = QUANT_LAYOUT[a.quant_type]
    w_t = spec["w_struct"]
    x_t = spec["x_struct"]
    blk_k = spec["block_k"]
    ref_dot = spec["ref_dot"]
    quant_x = spec["quant_x"]

    uses_avx2_256 = (a.isa == "avx2" and a.simd_width == 256) or (b.isa == "avx2" and b.simd_width == 256)
    uses_128 = (
        (a.isa != "scalar" and not (a.isa == "avx2" and a.simd_width == 256))
        or (b.isa != "scalar" and not (b.isa == "avx2" and b.simd_width == 256))
    )

    helper_parts: List[str] = []
    if uses_128:
        helper_parts.append(
            "__extension__ typedef int16_t v8i16 __attribute__((vector_size(16), aligned(1)));\n"
            "__extension__ typedef int8_t v8i8 __attribute__((vector_size(8), aligned(1)));\n"
            "__extension__ typedef uint8_t v8u8 __attribute__((vector_size(8), aligned(1)));\n"
        )
        if a.quant_type in ("q4_0", "q8_0", "q6_K"):
            helper_parts.append(
                "static inline int32_t ev_dot8_i8(v8i8 a, v8i8 b) {\n"
                "    v8i16 va = __builtin_convertvector(a, v8i16);\n"
                "    v8i16 vb = __builtin_convertvector(b, v8i16);\n"
                "    v8i16 prod = va * vb;\n"
                "    int16_t tmp[8];\n"
                "    bm_memcpy(tmp, &prod, sizeof(tmp));\n"
                "    return (int32_t)tmp[0] + (int32_t)tmp[1] + (int32_t)tmp[2] + (int32_t)tmp[3]\n"
                "         + (int32_t)tmp[4] + (int32_t)tmp[5] + (int32_t)tmp[6] + (int32_t)tmp[7];\n"
                "}\n"
            )
        if a.quant_type == "q4_K":
            helper_parts.append(
                "static inline int32_t ev_dot8_u8_i8(v8u8 a, v8i8 b) {\n"
                "    v8i16 va = __builtin_convertvector(a, v8i16);\n"
                "    v8i16 vb = __builtin_convertvector(b, v8i16);\n"
                "    v8i16 prod = va * vb;\n"
                "    int16_t tmp[8];\n"
                "    bm_memcpy(tmp, &prod, sizeof(tmp));\n"
                "    return (int32_t)tmp[0] + (int32_t)tmp[1] + (int32_t)tmp[2] + (int32_t)tmp[3]\n"
                "         + (int32_t)tmp[4] + (int32_t)tmp[5] + (int32_t)tmp[6] + (int32_t)tmp[7];\n"
                "}\n"
            )
    if a.quant_type == "q4_K":
        helper_parts.append(
            "static inline void ev_get_scale_min_k4(uint32_t j, const uint8_t q[BM_K_SCALE_SIZE], uint8_t * out_d, uint8_t * out_m) {\n"
            "    if (j < 4u) {\n"
            "        *out_d = (uint8_t)(q[j] & 63u);\n"
            "        *out_m = (uint8_t)(q[j + 4u] & 63u);\n"
            "    } else {\n"
            "        *out_d = (uint8_t)((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));\n"
            "        *out_m = (uint8_t)((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));\n"
            "    }\n"
            "}\n"
        )
    if uses_avx2_256:
        helper_parts.append(
            "__extension__ typedef int32_t v8i32 __attribute__((vector_size(32), aligned(1)));\n"
            "__extension__ typedef int16_t v16i16 __attribute__((vector_size(32), aligned(1)));\n"
            "__extension__ typedef char v32c __attribute__((vector_size(32), aligned(1)));\n"
            "__extension__ typedef int8_t v32i8 __attribute__((vector_size(32), aligned(1)));\n"
            "__extension__ typedef uint8_t v32u8 __attribute__((vector_size(32), aligned(1)));\n"
            "__extension__ typedef int8_t v16i8 __attribute__((vector_size(16), aligned(1)));\n"
            "__extension__ typedef uint8_t v16u8 __attribute__((vector_size(16), aligned(1)));\n"
            "static inline int32_t ev_hsum_v8i32(v8i32 v) {\n"
            "    int32_t arr[8];\n"
            "    bm_memcpy(arr, &v, sizeof(arr));\n"
            "    return ((arr[0] + arr[1]) + (arr[2] + arr[3])) + ((arr[4] + arr[5]) + (arr[6] + arr[7]));\n"
            "}\n"
        )
    helpers_src = "\n".join(helper_parts)

    init_weights = ""
    if a.quant_type == "q4_0":
        init_weights = """
    for (uint32_t r = 0u; r < m; ++r) {
        struct bm_block_q4_0 * row = w_buf + (size_t)r * nb;
        for (uint32_t ib = 0u; ib < nb; ++ib) {
            uint32_t h = (r * 1664525u + ib * 1013904223u + 0x12345u);
            row[ib].d = bm_f32_to_fp16(0.05f + 0.01f * (float)(h & 7u));
            for (uint32_t j = 0u; j < 16u; ++j) {
                h = h * 1664525u + 1013904223u;
                row[ib].qs[j] = (uint8_t)((h >> 24) & 0xFFu);
            }
        }
    }
"""
    elif a.quant_type == "q8_0":
        init_weights = """
    for (uint32_t r = 0u; r < m; ++r) {
        struct bm_block_q8_0 * row = w_buf + (size_t)r * nb;
        for (uint32_t ib = 0u; ib < nb; ++ib) {
            uint32_t h = (r * 1664525u + ib * 1013904223u + 0x54321u);
            row[ib].d = bm_f32_to_fp16(0.03f + 0.005f * (float)(h & 7u));
            for (uint32_t j = 0u; j < 32u; ++j) {
                h = h * 1664525u + 1013904223u;
                row[ib].qs[j] = (int8_t)(((int32_t)((h >> 24) & 0xFFu)) - 128);
            }
        }
    }
"""
    elif a.quant_type == "q4_K":
        init_weights = """
    for (uint32_t r = 0u; r < m; ++r) {
        struct bm_block_q4_K * row = w_buf + (size_t)r * nb;
        for (uint32_t ib = 0u; ib < nb; ++ib) {
            uint32_t h = (r * 1664525u + ib * 1013904223u + 0x99887u);
            row[ib].d = bm_f32_to_fp16(0.04f + 0.005f * (float)(h & 7u));
            row[ib].dmin = bm_f32_to_fp16(0.02f + 0.003f * (float)((h >> 4) & 7u));
            for (uint32_t j = 0u; j < BM_K_SCALE_SIZE; ++j) {
                h = h * 1664525u + 1013904223u;
                row[ib].scales[j] = (uint8_t)((h >> 24) & 0xFFu);
            }
            for (uint32_t j = 0u; j < 128u; ++j) {
                h = h * 1664525u + 1013904223u;
                row[ib].qs[j] = (uint8_t)((h >> 24) & 0xFFu);
            }
        }
    }
"""
    else:
        init_weights = """
    for (uint32_t r = 0u; r < m; ++r) {
        struct bm_block_q6_K * row = w_buf + (size_t)r * nb;
        for (uint32_t ib = 0u; ib < nb; ++ib) {
            uint32_t h = (r * 1664525u + ib * 1013904223u + 0x77665u);
            row[ib].d = bm_f32_to_fp16(0.03f + 0.004f * (float)(h & 7u));
            for (uint32_t j = 0u; j < 128u; ++j) {
                h = h * 1664525u + 1013904223u;
                row[ib].ql[j] = (uint8_t)((h >> 24) & 0xFFu);
            }
            for (uint32_t j = 0u; j < 64u; ++j) {
                h = h * 1664525u + 1013904223u;
                row[ib].qh[j] = (uint8_t)((h >> 24) & 0xFFu);
            }
            for (uint32_t j = 0u; j < 16u; ++j) {
                h = h * 1664525u + 1013904223u;
                row[ib].scales[j] = (int8_t)(((int32_t)((h >> 24) % 61u)) - 30);
            }
        }
    }
"""

    ka = emit_c_kernel(a, "kernel_a")
    kb = emit_c_kernel(b, "kernel_b")

    return f"""#define _POSIX_C_SOURCE 200809L
#include "model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

{helpers_src}
{ka}
{kb}

static double now_us(void) {{
    struct timespec ts;
#ifdef CLOCK_MONOTONIC_RAW
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

typedef void (*matvec_fn)(const void *, const void *, float *, uint32_t, uint32_t);

static double bench_one(matvec_fn fn, const void * w, const void * xq, float * y, uint32_t m, uint32_t k, uint32_t iters) {{
    double t0 = now_us();
    for (uint32_t it = 0u; it < iters; ++it) {{
        fn(w, xq, y, m, k);
        __asm__ __volatile__("" : : "r"(y) : "memory");
    }}
    double t1 = now_us();
    return (t1 - t0) / (double)iters;
}}

static void compute_err(const float * got, const float * ref, uint32_t m, double * out_nmse, double * out_max_abs, double * out_max_rel, int * out_nan) {{
    double num = 0.0, den = 0.0, ma = 0.0, mr = 0.0;
    int bad = 0;
    for (uint32_t i = 0u; i < m; ++i) {{
        if (!isfinite(got[i]) || !isfinite(ref[i])) {{
            ++bad;
            continue;
        }}
        double d = (double)got[i] - (double)ref[i];
        double ad = fabs(d);
        double scale = fabs((double)ref[i]);
        if (scale < 1.0) scale = 1.0;
        double rel = ad / scale;
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
        if (ad > ma) ma = ad;
        if (rel > mr) mr = rel;
    }}
    *out_nmse = (den > 0.0) ? (num / den) : num;
    *out_max_abs = ma;
    *out_max_rel = mr;
    *out_nan = bad;
}}

/* Stub needed only because baremetal/core/quant.c calls bm_smp_parallel_for in bm_gemv_dispatch */
void bm_smp_parallel_for(uint32_t lo, uint32_t hi, bm_smp_fn fn, void * ctx) {{
    if (fn && lo < hi) fn(ctx, lo, hi, 0u);
}}

int main(int argc, char ** argv) {{
    if (argc < 5) {{
        fprintf(stderr, "usage: eval m k rounds iters\\n");
        return 2;
    }}
    const uint32_t m = (uint32_t)strtoul(argv[1], NULL, 10);
    const uint32_t k = (uint32_t)strtoul(argv[2], NULL, 10);
    const uint32_t rounds = (uint32_t)strtoul(argv[3], NULL, 10);
    const uint32_t iters = (uint32_t)strtoul(argv[4], NULL, 10);
    if (m == 0u || k == 0u || (k % {blk_k}u) != 0u || rounds == 0u || iters == 0u) {{
        fprintf(stderr, "invalid dimensions\\n");
        return 2;
    }}
    const uint32_t nb = k / {blk_k}u;
    {w_t} * w_buf = ({w_t} *)calloc((size_t)m * nb, sizeof({w_t}));
    float * x_f32 = (float *)calloc(k, sizeof(float));
    {x_t} * x_q = ({x_t} *)calloc(nb, sizeof({x_t}));
    float * y_ref = (float *)calloc(m, sizeof(float));
    float * y_a = (float *)calloc(m, sizeof(float));
    float * y_b = (float *)calloc(m, sizeof(float));
    if (!w_buf || !x_f32 || !x_q || !y_ref || !y_a || !y_b) {{
        return 3;
    }}

    for (uint32_t i = 0u; i < k; ++i) {{
        x_f32[i] = sinf((float)i * 0.137f) * 2.3f + cosf((float)i * 0.051f);
    }}
    {quant_x}(x_f32, x_q, k);
{init_weights}
    /* Canonical scalar reference directly from baremetal/core/quant.c */
    for (uint32_t r = 0u; r < m; ++r) {{
        y_ref[r] = {ref_dot}(w_buf + (size_t)r * nb, x_q, k);
    }}

    kernel_a(w_buf, x_q, y_a, m, k);
    kernel_b(w_buf, x_q, y_b, m, k);

    double a_nmse = 0.0, a_ma = 0.0, a_mr = 0.0, b_nmse = 0.0, b_ma = 0.0, b_mr = 0.0;
    int a_nan = 0, b_nan = 0;
    compute_err(y_a, y_ref, m, &a_nmse, &a_ma, &a_mr, &a_nan);
    compute_err(y_b, y_ref, m, &b_nmse, &b_ma, &b_mr, &b_nan);

    double max_ab = 0.0, max_ab_rel = 0.0;
    for (uint32_t r = 0u; r < m; ++r) {{
        double ad = fabs((double)y_a[r] - (double)y_b[r]);
        double scale = fabs((double)y_a[r]);
        if (scale < 1.0) scale = 1.0;
        double rel = ad / scale;
        if (ad > max_ab) max_ab = ad;
        if (rel > max_ab_rel) max_ab_rel = rel;
    }}

    /* Warmup */
    for (uint32_t w = 0u; w < 3u; ++w) {{
        kernel_a(w_buf, x_q, y_a, m, k);
        kernel_b(w_buf, x_q, y_b, m, k);
    }}

    double * sa = (double *)calloc((size_t)rounds * 2u, sizeof(double));
    double * sb = (double *)calloc((size_t)rounds * 2u, sizeof(double));
    if (!sa || !sb) return 3;

    for (uint32_t rd = 0u; rd < rounds; ++rd) {{
        if ((rd & 1u) == 0u) {{
            /* ABBA */
            sa[rd * 2u + 0u] = bench_one(kernel_a, w_buf, x_q, y_a, m, k, iters);
            sb[rd * 2u + 0u] = bench_one(kernel_b, w_buf, x_q, y_b, m, k, iters);
            sb[rd * 2u + 1u] = bench_one(kernel_b, w_buf, x_q, y_b, m, k, iters);
            sa[rd * 2u + 1u] = bench_one(kernel_a, w_buf, x_q, y_a, m, k, iters);
        }} else {{
            /* BAAB */
            sb[rd * 2u + 0u] = bench_one(kernel_b, w_buf, x_q, y_b, m, k, iters);
            sa[rd * 2u + 0u] = bench_one(kernel_a, w_buf, x_q, y_a, m, k, iters);
            sa[rd * 2u + 1u] = bench_one(kernel_a, w_buf, x_q, y_a, m, k, iters);
            sb[rd * 2u + 1u] = bench_one(kernel_b, w_buf, x_q, y_b, m, k, iters);
        }}
    }}

    printf("{{\\"a_nmse\\":%.12e,\\"b_nmse\\":%.12e,\\"a_max_abs\\":%.12e,\\"b_max_abs\\":%.12e,"
           "\\"a_max_rel\\":%.12e,\\"b_max_rel\\":%.12e,\\"max_ab_rel\\":%.12e,"
           "\\"a_nan\\":%d,\\"b_nan\\":%d,\\"max_ab_diff\\":%.12e,\\"a_samples_us\\":[",
           a_nmse, b_nmse, a_ma, b_ma, a_mr, b_mr, max_ab_rel, a_nan, b_nan, max_ab);
    for (uint32_t i = 0u; i < rounds * 2u; ++i) {{
        if (i > 0u) printf(",");
        printf("%.6f", sa[i]);
    }}
    printf("],\\"b_samples_us\\":[");
    for (uint32_t i = 0u; i < rounds * 2u; ++i) {{
        if (i > 0u) printf(",");
        printf("%.6f", sb[i]);
    }}
    printf("]}}\\n");

    free(sa); free(sb);
    free(w_buf); free(x_f32); free(x_q); free(y_ref); free(y_a); free(y_b);
    return 0;
}}
"""


def _paired_ci95_pct(a_samples: Sequence[float], b_samples: Sequence[float]) -> Tuple[float, float, float]:
    """Compute paired geometric-mean speedup % and two-sided Student-t 95% CI from ABBA/BAAB samples.

    Uses one consistent paired log-ratio estimator d_i = log(a_i / b_i) for both the point
    estimate and CI bounds, guaranteeing ci95_low_pct <= speedup_pct <= ci95_high_pct.
    """
    n = len(a_samples)
    if n != len(b_samples) or n < 2:
        raise ValueError("Paired samples must have equal length >= 2")
    log_ratios: List[float] = []
    for av, bv in zip(a_samples, b_samples):
        if av <= 0.0 or bv <= 0.0 or not math.isfinite(av) or not math.isfinite(bv):
            raise ValueError("Timing samples must be finite and strictly positive")
        log_ratios.append(math.log(av / bv))

    mean_d = statistics.fmean(log_ratios)
    sd_d = statistics.stdev(log_ratios)
    t_crit = _student_t_975(n - 1)
    half = t_crit * sd_d / math.sqrt(float(n))

    speedup_pct = (math.exp(mean_d) - 1.0) * 100.0
    ci_lo_pct = (math.exp(mean_d - half) - 1.0) * 100.0
    ci_hi_pct = (math.exp(mean_d + half) - 1.0) * 100.0
    return speedup_pct, ci_lo_pct, ci_hi_pct


def evaluate_abba_pair(
    a: BaremetalCpuGenome,
    b: BaremetalCpuGenome,
    *,
    m: int = 512,
    k: int = 1024,
    rounds: int = 6,
    iters_per_sample: int = 10,
    cc: Optional[str] = None,
    nmse_limit: float = DEFAULT_PARITY_NMSE_LIMIT,
    max_rel_limit: float = DEFAULT_PARITY_MAX_REL_LIMIT,
) -> CpuAbbaResult:
    """Compile and execute a live paired ABBA/BAAB comparison against baremetal/core/quant.c."""
    if a.quant_type != b.quant_type:
        raise ValueError(f"Mismatched quant types: {a.quant_type!r} vs {b.quant_type!r}")
    if a.isa != b.isa:
        raise ValueError(f"Mismatched ISAs: {a.isa!r} vs {b.isa!r}")
    validate_isa_for_host(a.isa)
    spec = QUANT_LAYOUT[a.quant_type]
    blk_k = int(spec["block_k"])
    if m < 1 or k < blk_k or (k % blk_k) != 0:
        raise ValueError(f"Invalid shape m={m}, k={k} for {a.quant_type} (block_k={blk_k})")
    if rounds < 2 or iters_per_sample < 1:
        raise ValueError("rounds must be >= 2 (for ABBA/BAAB alternation) and iters_per_sample >= 1")

    compiler = cc if cc is not None else detect_compiler()
    harness_src = _emit_harness_source(a, b)
    host_mach = platform.machine().lower()

    with tempfile.TemporaryDirectory(prefix="bm_cpu_evolve_") as td:
        tdir = Path(td)
        src_path = tdir / "harness.c"
        bin_path = tdir / "eval_bin"
        src_path.write_text(harness_src, encoding="utf-8")

        harness_flags: List[str] = []
        core_flags: List[str] = []
        if a.isa == "avx2":
            harness_flags.extend(["-mavx2", "-mfma"])
            core_flags.extend(["-mavx2", "-mfma"])
        elif a.isa == "scalar":
            harness_flags.extend(_scalar_no_vec_flags(compiler))
            if host_mach in ("x86_64", "amd64"):
                harness_flags.append("-mno-avx")
                core_flags.append("-mno-avx")

        compile_plan: List[Tuple[Path, List[str]]] = [
            (src_path, harness_flags),
            (_BM_ROOT / "core" / "quant.c", core_flags),
            (_BM_ROOT / "core" / "mem.c", core_flags),
        ]
        compile_plan.extend(_host_support_sources(a.isa, host_mach))

        objs: List[str] = []
        base_cflags = [
            "-std=c17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
            f"-I{_BM_ROOT / 'include'}",
        ]
        for idx, (src_file, s_flags) in enumerate(compile_plan):
            obj = tdir / f"o{idx}.o"
            c_res = subprocess.run(
                [compiler, *base_cflags, *s_flags, "-c", str(src_file), "-o", str(obj)],
                text=True,
                capture_output=True,
            )
            if c_res.returncode != 0:
                return CpuAbbaResult(
                    ok=False, quant_type=a.quant_type, isa=a.isa, m=m, k=k,
                    a_id=a.genome_id(), b_id=b.genome_id(),
                    a_parity_ok=False, b_parity_ok=False, ab_parity_ok=False,
                    a_nmse=1.0, b_nmse=1.0, a_max_abs=1.0, b_max_abs=1.0, max_ab_diff=1.0,
                    a_median_us=0.0, b_median_us=0.0, a_gflops=0.0, b_gflops=0.0,
                    a_gbps=0.0, b_gbps=0.0, speedup_pct=0.0, ci95_low_pct=0.0, ci95_high_pct=0.0,
                    rounds=rounds, iters_per_sample=iters_per_sample, baab_alternation=True,
                    error=f"compile failed ({src_file.name}): {c_res.stderr.strip()}",
                )
            objs.append(str(obj))

        l_res = subprocess.run(
            [compiler, *objs, "-lm", "-o", str(bin_path)],
            text=True,
            capture_output=True,
        )
        if l_res.returncode != 0:
            return CpuAbbaResult(
                ok=False, quant_type=a.quant_type, isa=a.isa, m=m, k=k,
                a_id=a.genome_id(), b_id=b.genome_id(),
                a_parity_ok=False, b_parity_ok=False, ab_parity_ok=False,
                a_nmse=1.0, b_nmse=1.0, a_max_abs=1.0, b_max_abs=1.0, max_ab_diff=1.0,
                a_median_us=0.0, b_median_us=0.0, a_gflops=0.0, b_gflops=0.0,
                a_gbps=0.0, b_gbps=0.0, speedup_pct=0.0, ci95_low_pct=0.0, ci95_high_pct=0.0,
                rounds=rounds, iters_per_sample=iters_per_sample, baab_alternation=True,
                error=f"link failed: {l_res.stderr.strip()}",
            )

        r_res = subprocess.run(
            [str(bin_path), str(m), str(k), str(rounds), str(iters_per_sample)],
            text=True,
            capture_output=True,
            timeout=60,
        )
        if r_res.returncode != 0:
            return CpuAbbaResult(
                ok=False, quant_type=a.quant_type, isa=a.isa, m=m, k=k,
                a_id=a.genome_id(), b_id=b.genome_id(),
                a_parity_ok=False, b_parity_ok=False, ab_parity_ok=False,
                a_nmse=1.0, b_nmse=1.0, a_max_abs=1.0, b_max_abs=1.0, max_ab_diff=1.0,
                a_median_us=0.0, b_median_us=0.0, a_gflops=0.0, b_gflops=0.0,
                a_gbps=0.0, b_gbps=0.0, speedup_pct=0.0, ci95_low_pct=0.0, ci95_high_pct=0.0,
                rounds=rounds, iters_per_sample=iters_per_sample, baab_alternation=True,
                error=f"runner failed (rc={r_res.returncode}): {r_res.stderr.strip()}",
            )

    payload = json.loads(r_res.stdout.strip())
    a_samples = [float(v) for v in payload["a_samples_us"]]
    b_samples = [float(v) for v in payload["b_samples_us"]]
    a_med = statistics.median(a_samples)
    b_med = statistics.median(b_samples)
    speedup_pct, ci_lo, ci_hi = _paired_ci95_pct(a_samples, b_samples)

    a_nmse = float(payload["a_nmse"])
    b_nmse = float(payload["b_nmse"])
    a_ma = float(payload["a_max_abs"])
    b_ma = float(payload["b_max_abs"])
    a_mr = float(payload["a_max_rel"])
    b_mr = float(payload["b_max_rel"])
    max_ab = float(payload["max_ab_diff"])
    max_ab_rel = float(payload["max_ab_rel"])
    a_nan = int(payload["a_nan"])
    b_nan = int(payload["b_nan"])

    a_parity = (
        a_nan == 0
        and math.isfinite(a_nmse) and a_nmse < nmse_limit
        and math.isfinite(a_mr) and a_mr <= max_rel_limit
    )
    b_parity = (
        b_nan == 0
        and math.isfinite(b_nmse) and b_nmse < nmse_limit
        and math.isfinite(b_mr) and b_mr <= max_rel_limit
    )
    if a.simd_width == b.simd_width and a.accum_chains == b.accum_chains:
        ab_parity = (a_parity and b_parity and math.isfinite(max_ab) and max_ab == 0.0)
    else:
        ab_parity = (a_parity and b_parity and math.isfinite(max_ab_rel) and max_ab_rel <= max_rel_limit)

    flops = 2.0 * float(m) * float(k)
    traffic = compute_cpu_matvec_traffic_bytes(a.quant_type, m, k)
    total_bytes = float(traffic["total_bytes"])
    a_gflops = (flops / (a_med * 1e-6)) / 1e9 if a_med > 0.0 else 0.0
    b_gflops = (flops / (b_med * 1e-6)) / 1e9 if b_med > 0.0 else 0.0
    a_gbps = (total_bytes / (a_med * 1e-6)) / 1e9 if a_med > 0.0 else 0.0
    b_gbps = (total_bytes / (b_med * 1e-6)) / 1e9 if b_med > 0.0 else 0.0

    return CpuAbbaResult(
        ok=True,
        quant_type=a.quant_type,
        isa=a.isa,
        m=m,
        k=k,
        a_id=a.genome_id(),
        b_id=b.genome_id(),
        a_parity_ok=a_parity,
        b_parity_ok=b_parity,
        ab_parity_ok=ab_parity,
        a_nmse=a_nmse,
        b_nmse=b_nmse,
        a_max_abs=a_ma,
        b_max_abs=b_ma,
        max_ab_diff=max_ab,
        a_median_us=a_med,
        b_median_us=b_med,
        a_gflops=a_gflops,
        b_gflops=b_gflops,
        a_gbps=a_gbps,
        b_gbps=b_gbps,
        speedup_pct=speedup_pct,
        ci95_low_pct=ci_lo,
        ci95_high_pct=ci_hi,
        rounds=rounds,
        iters_per_sample=iters_per_sample,
        baab_alternation=True,
    )


def measure_aa_noise_floor(
    baseline: BaremetalCpuGenome,
    *,
    m: int = 512,
    k: int = 1024,
    rounds: int = 6,
    iters_per_sample: int = 10,
    cc: Optional[str] = None,
) -> Dict[str, Any]:
    """Run an A/A baseline-vs-baseline ABBA/BAAB calibration to bound timing noise."""
    aa = evaluate_abba_pair(
        baseline,
        baseline,
        m=m,
        k=k,
        rounds=rounds,
        iters_per_sample=iters_per_sample,
        cc=cc,
    )
    if not aa.ok or not aa.ab_parity_ok:
        raise RuntimeError(f"A/A noise floor calibration failed: {aa.error or 'parity mismatch'}")
    noise_floor_pct = max(abs(aa.speedup_pct), abs(aa.ci95_low_pct), abs(aa.ci95_high_pct))
    return {
        "quant_type": baseline.quant_type,
        "isa": baseline.isa,
        "baseline_id": baseline.genome_id(),
        "aa_speedup_pct": round(aa.speedup_pct, 4),
        "aa_ci95_low_pct": round(aa.ci95_low_pct, 4),
        "aa_ci95_high_pct": round(aa.ci95_high_pct, 4),
        "noise_floor_pct": round(noise_floor_pct, 4),
        "baseline_median_us": round(aa.a_median_us, 4),
        "max_ab_diff": aa.max_ab_diff,
    }


def generate_candidate_pool(
    quant_type: str,
    *,
    isa: str,
    budget: int,
    seed: int = 42,
) -> List[BaremetalCpuGenome]:
    """Generate up to budget seed-dependent unique non-baseline genomes across the full ISA search space."""
    if quant_type not in VALID_QUANTS:
        raise ValueError(f"Unsupported quant_type {quant_type!r}")
    if isa not in VALID_ISAS:
        raise ValueError(f"Unsupported isa {isa!r}")
    if budget < 1:
        raise ValueError("budget must be >= 1")

    base = baseline_cpu_genome(quant_type, isa=isa)
    width_choices = VALID_SIMD_WIDTH if isa == "avx2" else (128,)
    max_space = (
        len(VALID_ROWS_PER_ITER)
        * len(VALID_K_UNROLL)
        * len(VALID_PREFETCH_DIST)
        * len(width_choices)
        * len(VALID_ACCUM_CHAINS)
    )
    target = min(budget, max_space - 1)

    rng = random.Random(seed)
    seed_pool = [
        g for g in seed_cpu_genomes(quant_type, isa=isa) if g.genome_id() != base.genome_id()
    ]
    rng.shuffle(seed_pool)
    # Use a small seed-shuffled starter subset (at most 1/3 of budget) so mutation varies genuinely across seeds.
    init_seed_quota = min(len(seed_pool), max(1, target // 3))
    candidates: List[BaremetalCpuGenome] = list(seed_pool[:init_seed_quota])
    seen: set[str] = {base.genome_id()} | {g.genome_id() for g in candidates}

    attempts = 0
    max_attempts = max(target * 32, max_space * 4)
    while len(candidates) < target and len(seen) < max_space and attempts < max_attempts:
        attempts += 1
        parent = rng.choice(candidates) if candidates else base
        child = parent.mutate(rng)
        cid = child.genome_id()
        if cid not in seen:
            seen.add(cid)
            candidates.append(child)

    if len(candidates) < target and len(seen) < max_space:
        remaining: List[BaremetalCpuGenome] = []
        for rows in VALID_ROWS_PER_ITER:
            for ku in VALID_K_UNROLL:
                for pf in VALID_PREFETCH_DIST:
                    for sw in width_choices:
                        for ac in VALID_ACCUM_CHAINS:
                            cand = BaremetalCpuGenome(
                                quant_type=quant_type,
                                isa=isa,
                                rows_per_iter=rows,
                                k_unroll=ku,
                                prefetch_dist=pf,
                                simd_width=sw,
                                accum_chains=ac,
                            )
                            if cand.genome_id() not in seen:
                                remaining.append(cand)
        rng.shuffle(remaining)
        for cand in remaining:
            if len(candidates) >= target:
                break
            seen.add(cand.genome_id())
            candidates.append(cand)

    return candidates[:target]


def search_baremetal_cpu_kernels(
    quant_type: str,
    *,
    isa: Optional[str] = None,
    m: int = 512,
    k: int = 1024,
    budget: int = 6,
    rounds: int = 6,
    iters_per_sample: int = 10,
    seed: int = 42,
    cc: Optional[str] = None,
) -> Dict[str, Any]:
    """Adaptive evolutionary search over native bare-metal CPU matvec kernels with A/A noise gating."""
    if quant_type not in VALID_QUANTS:
        raise ValueError(f"Unsupported quant_type {quant_type!r}")
    if budget < 1:
        raise ValueError("budget must be >= 1")

    base = baseline_cpu_genome(quant_type, isa=isa)
    validate_isa_for_host(base.isa)
    aa_cal = measure_aa_noise_floor(base, m=m, k=k, rounds=rounds, iters_per_sample=iters_per_sample, cc=cc)
    noise_floor = float(aa_cal["noise_floor_pct"])
    traffic = compute_cpu_matvec_traffic_bytes(quant_type, m, k)

    rng = random.Random(seed)
    init_count = min(budget, max(2, budget // 3)) if budget >= 2 else 1
    initial_seeds = generate_candidate_pool(quant_type, isa=base.isa, budget=init_count, seed=seed)

    evaluations: List[Dict[str, Any]] = []
    evaluated_ids: set[str] = {base.genome_id()}
    elites: List[Tuple[float, BaremetalCpuGenome]] = []
    best_genome = base
    best_speedup = 0.0
    best_eval: Optional[CpuAbbaResult] = None
    adaptive_mutations = 0

    axes = (
        ("rows_per_iter", "k_unroll", "prefetch_dist", "simd_width", "accum_chains")
        if base.isa == "avx2"
        else ("rows_per_iter", "k_unroll", "prefetch_dist", "accum_chains")
    )
    axis_pulls: Dict[str, int] = {ax: 0 for ax in axes}
    axis_rewards: Dict[str, float] = {ax: 0.0 for ax in axes}
    total_axis_pulls = 0

    def _select_axis() -> str:
        unpulled = [ax for ax in axes if axis_pulls[ax] == 0]
        if unpulled:
            return rng.choice(unpulled)
        best_ax = axes[0]
        best_ucb = -1.0
        for ax in axes:
            mean_r = axis_rewards[ax] / float(axis_pulls[ax])
            ucb = mean_r + math.sqrt(2.0 * math.log(float(total_axis_pulls) + 1.0) / float(axis_pulls[ax]))
            if ucb > best_ucb:
                best_ucb = ucb
                best_ax = ax
        return best_ax

    def _run_and_record(cand: BaremetalCpuGenome, source: str, mutated_axis: Optional[str]) -> None:
        nonlocal best_genome, best_speedup, best_eval, total_axis_pulls
        evaluated_ids.add(cand.genome_id())
        res = evaluate_abba_pair(base, cand, m=m, k=k, rounds=rounds, iters_per_sample=iters_per_sample, cc=cc)
        admitted = (
            res.ok
            and res.ab_parity_ok
            and res.speedup_pct > noise_floor
            and res.ci95_low_pct > 0.0
        )
        evaluations.append({
            "genome": cand.canonical_dict(),
            "genome_id": cand.genome_id(),
            "source": source,
            "mutated_axis": mutated_axis,
            "admitted": admitted,
            "result": res.to_dict(),
        })
        if res.ok and res.ab_parity_ok:
            elites.append((res.speedup_pct, cand))
            elites.sort(key=lambda pair: pair[0], reverse=True)
        if mutated_axis is not None and mutated_axis in axis_pulls:
            axis_pulls[mutated_axis] += 1
            total_axis_pulls += 1
            reward = max(0.0, res.speedup_pct - noise_floor) if (res.ok and res.ab_parity_ok) else 0.0
            axis_rewards[mutated_axis] += reward
        if admitted and res.speedup_pct > best_speedup:
            best_speedup = res.speedup_pct
            best_genome = cand
            best_eval = res

    for seed_cand in initial_seeds:
        if len(evaluations) >= budget:
            break
        _run_and_record(seed_cand, "seeded", None)

    # Feedback-driven adaptive evolutionary phase over remaining budget
    while len(evaluations) < budget:
        top_elites = [g for _, g in elites[:3]] or [base]
        picked_cand: Optional[BaremetalCpuGenome] = None
        picked_axis: Optional[str] = None
        for _ in range(64):
            parent = rng.choice(top_elites) if rng.random() < 0.8 else rng.choice([g for _, g in elites] or [base])
            ax = _select_axis()
            child, actual_ax = parent.mutate_axis(rng, axis=ax)
            if child.genome_id() not in evaluated_ids:
                picked_cand = child
                picked_axis = actual_ax
                break
        if picked_cand is None:
            # Exhaustive fallback if local neighborhood is saturated
            fallback_pool = generate_candidate_pool(quant_type, isa=base.isa, budget=budget + len(evaluated_ids), seed=seed + len(evaluations))
            picked_cand = next((g for g in fallback_pool if g.genome_id() not in evaluated_ids), None)
            if picked_cand is None:
                break
        adaptive_mutations += 1
        _run_and_record(picked_cand, "adaptive_mutation", picked_axis)

    return {
        "quant_type": quant_type,
        "isa": base.isa,
        "shape": {"m": m, "k": k},
        "traffic_bytes": traffic,
        "baseline": base.canonical_dict(),
        "aa_calibration": aa_cal,
        "noise_floor_pct": noise_floor,
        "best_genome": best_genome.canonical_dict(),
        "best_genome_id": best_genome.genome_id(),
        "best_speedup_pct": round(best_speedup, 4),
        "winner_admitted": best_eval is not None,
        "adaptive_mutations": adaptive_mutations,
        "axis_credits": {
            ax: {
                "pulls": axis_pulls[ax],
                "mean_reward": round(axis_rewards[ax] / float(axis_pulls[ax]), 4) if axis_pulls[ax] > 0 else 0.0,
            }
            for ax in axes
        },
        "evaluations": evaluations,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SandRunes Bare-Metal Native CPU ISA Evolve Evaluator")
    ap.add_argument("--quant", default="q4_0", choices=list(VALID_QUANTS))
    ap.add_argument("--isa", default=None, choices=list(VALID_ISAS))
    ap.add_argument("--m", type=int, default=512)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--budget", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    report = search_baremetal_cpu_kernels(
        args.quant,
        isa=args.isa,
        m=args.m,
        k=args.k,
        budget=args.budget,
        rounds=args.rounds,
        iters_per_sample=args.iters,
        seed=args.seed,
    )
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"BAREMETAL_CPU_EVOLVE quant={report['quant_type']} isa={report['isa']} "
        f"aa_noise={report['noise_floor_pct']:.2f}% best_id={report['best_genome_id']} "
        f"speedup={report['best_speedup_pct']:+.2f}% admitted={report['winner_admitted']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
