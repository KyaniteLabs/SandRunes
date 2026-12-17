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
from datetime import datetime, timezone
from functools import lru_cache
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
MAX_AUTO_THREADS = 64
ROOF_FLOOR_PCT = 99.0
ROOF_GOAL_PCT = 99.9
ROOF_ANOMALY_PCT = 100.5
COLD_DRAM_THRESHOLD_BYTES = 64 * 1024 * 1024
MAX_COLD_POOL_SLOTS = 4096
MAX_COLD_POOL_MIB = 16384


def _host_available_ram_bytes() -> Optional[int]:
    """Return Linux MemAvailable in bytes when readable, else macOS/POSIX physical RAM fallback."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        val = int(parts[1]) * 1024
                        if val > 0:
                            return val
        except (OSError, ValueError):
            pass

    if platform.system().lower() == "darwin":
        try:
            res = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                text=True,
                capture_output=True,
                timeout=5,
            )
            if res.returncode == 0:
                val = int(res.stdout.strip())
                if val > 0:
                    return val
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    if hasattr(os, "sysconf"):
        try:
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and page_size > 0:
                return pages * page_size
        except (OSError, ValueError, AttributeError):
            pass

    return None


@lru_cache(maxsize=1)
def host_cache_bytes() -> int:
    """Bound cache residency using distinct data and unified cache instances."""
    caches = {}
    for index in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cache/index*"):
        try:
            if (index / "type").read_text().strip() not in ("Data", "Unified"):
                continue
            key = ((index / "level").read_text(), (index / "shared_cpu_list").read_text())
            size = (index / "size").read_text().strip()
            unit = {"K": 1 << 10, "M": 1 << 20}.get(size[-1:], 1)
            caches[key] = int(size[:-1] if unit > 1 else size) * unit
        except (OSError, ValueError):
            return 0
    if caches:
        return sum(caches.values())
    try:
        cache = os.sysconf("SC_LEVEL3_CACHE_SIZE")
    except (OSError, ValueError):
        cache = 0
    return max(0, cache)


def generated_at() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def compute_cold_pool_slots(weight_bytes: int, cold_pool_mib: int = 0) -> int:
    """Compute number of weight buffer copies required to exceed cold_pool_mib (0 = single buffer)."""
    if type(weight_bytes) is not int or weight_bytes <= 0:
        raise ValueError(f"weight_bytes must be a positive int, got {weight_bytes!r}")
    if type(cold_pool_mib) is not int or cold_pool_mib < 0 or cold_pool_mib > MAX_COLD_POOL_MIB:
        raise ValueError(f"cold_pool_mib must be an int in [0, {MAX_COLD_POOL_MIB}], got {cold_pool_mib!r}")
    if cold_pool_mib == 0:
        return 1
    cold_pool_bytes = cold_pool_mib * 1024 * 1024
    avail = _host_available_ram_bytes()
    if avail is not None and avail > 0:
        safe_cap = max(weight_bytes, avail // 2)
        cold_pool_bytes = min(cold_pool_bytes, safe_cap)
    slots = (cold_pool_bytes + weight_bytes - 1) // weight_bytes
    return max(1, min(MAX_COLD_POOL_SLOTS, slots))


def classify_calibration_status(
    pct_empirical_roof: Optional[float],
    effective_working_set_bytes: int,
    *,
    cold_threshold_bytes: int = COLD_DRAM_THRESHOLD_BYTES,
) -> str:
    """Classify physical DRAM roof calibration honesty relative to working-set residency."""
    if type(effective_working_set_bytes) is not int or effective_working_set_bytes < 0:
        raise ValueError(f"effective_working_set_bytes must be a non-negative int, got {effective_working_set_bytes!r}")
    if pct_empirical_roof is None:
        return "uncalibrated"
    if type(pct_empirical_roof) not in (int, float) or not math.isfinite(float(pct_empirical_roof)):
        raise ValueError(f"pct_empirical_roof must be finite float or None, got {pct_empirical_roof!r}")
    pct = float(pct_empirical_roof)
    if effective_working_set_bytes >= cold_threshold_bytes and pct > ROOF_ANOMALY_PCT:
        return "roof_under_calibrated"
    if effective_working_set_bytes < cold_threshold_bytes and pct > 100.0:
        return "cache_assisted_over_100"
    return "valid_dram_bound"

_FLAG_PROBE_CACHE: Dict[Tuple[str, str], bool] = {}


def resolve_thread_count(threads: int = 0) -> int:
    """Resolve threads (0 = auto-detect online cores capped at MAX_AUTO_THREADS, >= 1 = explicit)."""
    if type(threads) is not int or threads < 0:
        raise ValueError(f"threads must be a non-negative integer, got {threads!r}")
    if threads > 0:
        return threads
    detected = 0
    if hasattr(os, "sched_getaffinity"):
        try:
            detected = len(os.sched_getaffinity(0))
        except OSError:
            detected = 0
    if detected <= 0:
        detected = os.cpu_count() or 1
    return max(1, min(int(detected), MAX_AUTO_THREADS))


def _compiler_supports_flag(compiler: str, flag: str) -> bool:
    """Probe whether the C compiler accepts a target flag cleanly."""
    key = (compiler, flag)
    if key in _FLAG_PROBE_CACHE:
        return _FLAG_PROBE_CACHE[key]
    try:
        res = subprocess.run(
            [compiler, flag, "-x", "c", "-fsyntax-only", "-"],
            input="int bm_flag_probe(void) { return 0; }\n",
            text=True,
            capture_output=True,
            timeout=20,
        )
        supported = res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        supported = False
    _FLAG_PROBE_CACHE[key] = supported
    return supported


def _host_cpu_features(
    *,
    host_system: Optional[str] = None,
    cpuinfo_text: Optional[str] = None,
) -> set[str]:
    """Collect lowercase host CPU ISA feature tokens on Linux or macOS."""
    tokens: set[str] = set()
    if cpuinfo_text is not None:
        lines = cpuinfo_text.splitlines()
        matched_field = False
        for line in lines:
            low = line.lower()
            if low.startswith(("flags", "features")) and ":" in low:
                matched_field = True
                tokens.update(low.split(":", 1)[1].split())
        if not matched_field:
            tokens.update(cpuinfo_text.lower().split())
        return tokens

    sys_name = (host_system if host_system is not None else platform.system()).lower()
    if sys_name == "linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            txt = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            return _host_cpu_features(host_system="linux", cpuinfo_text=txt)
    elif sys_name == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
                text=True,
                capture_output=True,
                timeout=5,
            )
            if out.returncode == 0:
                tokens.update(out.stdout.lower().split())
        except OSError:
            pass
    return tokens


def _neon_compile_flags(
    compiler: str,
    *,
    host_system: Optional[str] = None,
    host_machine: Optional[str] = None,
    cpuinfo_text: Optional[str] = None,
) -> List[str]:
    """Return safe ARM64 NEON/SDOT/FP16 compile flags for Linux aarch64 and macOS arm64."""
    sys_name = (host_system if host_system is not None else platform.system()).lower()
    mach = (host_machine if host_machine is not None else platform.machine()).lower()
    if mach not in ("aarch64", "arm64"):
        return []

    is_mock = (host_system is not None or host_machine is not None or cpuinfo_text is not None)
    if sys_name == "darwin":
        candidates = ["-mcpu=apple-m1", "-march=armv8.2-a+dotprod+fp16"]
        if is_mock:
            return [candidates[0]]
        for flag in candidates:
            if _compiler_supports_flag(compiler, flag):
                return [flag]
        return []

    feats = _host_cpu_features(host_system=sys_name, cpuinfo_text=cpuinfo_text)
    has_dp = "asimddp" in feats
    has_fp16 = "asimdhp" in feats
    candidates: List[str] = []
    if has_dp and has_fp16:
        candidates = ["-march=armv8.2-a+dotprod+fp16", "-march=armv8.2-a+dotprod"]
    elif has_dp:
        candidates = ["-march=armv8.2-a+dotprod"]
    elif has_fp16:
        candidates = ["-march=armv8.2-a+fp16"]

    if not candidates:
        return []
    if is_mock:
        return [candidates[0]]
    for flag in candidates:
        if _compiler_supports_flag(compiler, flag):
            return [flag]
    return []


def _avx2_compile_flags(
    compiler: str,
    *,
    host_system: Optional[str] = None,
    host_machine: Optional[str] = None,
    cpuinfo_text: Optional[str] = None,
) -> List[str]:
    """Return safe x86_64 AVX2/FMA plus host-supported F16C/AVX-VNNI compile flags."""
    flags = ["-mavx2", "-mfma"]
    mach = (host_machine if host_machine is not None else platform.machine()).lower()
    if mach not in ("x86_64", "amd64"):
        return flags
    is_mock = (host_system is not None or host_machine is not None or cpuinfo_text is not None)
    feats = _host_cpu_features(host_system=host_system, cpuinfo_text=cpuinfo_text)
    if "f16c" in feats and (is_mock or _compiler_supports_flag(compiler, "-mf16c")):
        flags.append("-mf16c")
    if "avx_vnni" in feats and (is_mock or _compiler_supports_flag(compiler, "-mavxvnni")):
        flags.append("-mavxvnni")
    return flags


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


def detect_host_isa(*, hardware: bool = False) -> str:
    """Detect the hardware ISA or the fastest ISA supported by the code generator."""
    mach = platform.machine().lower()
    if mach in ("aarch64", "arm64"):
        return "neon"
    if mach in ("x86_64", "amd64"):
        feats = _host_cpu_features()
        if hardware and "avx512f" in feats:
            return "avx512"
        if "avx2" in feats and "fma" in feats:
            return "avx2"
        if hardware and "sse4_2" in feats:
            return "sse4_2"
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
    threads: int = 1
    cold_pool_mib: int = 0
    cold_pool_slots: int = 1
    cold_pool_visited_slots: int = 1
    effective_working_set_bytes: int = 0
    effective_working_set_mib: float = 0.0
    cache_assisted: bool = True
    samples_b_us: Tuple[float, ...] = ()
    candidate_weight_bytes: int = 0
    generated_at: str = ""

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
    return ((float)sumi * ev_fp16_to_f32(wb->d)) * ev_fp16_to_f32(xb->d);
}}
"""
        if quant_type == "q8_0":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q8_0 * wb, const struct bm_block_q8_0 * xb) {{
    int32_t sumi = 0;
    for (uint32_t j = 0; j < BM_QK_32; ++j) {{
        sumi += (int32_t)wb->qs[j] * (int32_t)xb->qs[j];
    }}
    return (float)sumi * (ev_fp16_to_f32(wb->d) * ev_fp16_to_f32(xb->d));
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
    const float d = ev_fp16_to_f32(wb->d) * xb->d;
    const float dmin = ev_fp16_to_f32(wb->dmin) * xb->d;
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
    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)block_sum;
}}
"""

    if isa == "avx2" and simd_width == 256:
        if quant_type == "q4_0":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q4_0 * wb, const struct bm_block_q8_0 * xb) {{
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m128i raw16 = _mm_loadu_si128((const __m128i *)wb->qs);
    const __m128i lo16 = _mm_and_si128(raw16, m4b);
    const __m128i hi16 = _mm_and_si128(_mm_srli_epi16(raw16, 4), m4b);
    const __m256i qu = _mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi16, 1);
    const __m256i qy = _mm256_loadu_si256((const __m256i *)xb->qs);
    const __m256i dot_u = ev_dot32_u8_s8(qu, qy);
    const __m256i dot_8 = ev_dot32_u8_s8(_mm256_set1_epi8(8), qy);
    const int32_t sumi = ev_hsum_v8i32(dot_u) - ev_hsum_v8i32(dot_8);
    return ((float)sumi * ev_fp16_to_f32(wb->d)) * ev_fp16_to_f32(xb->d);
}}
"""
        if quant_type == "q8_0":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q8_0 * wb, const struct bm_block_q8_0 * xb) {{
    const __m256i qx = _mm256_loadu_si256((const __m256i *)wb->qs);
    const __m256i qy = _mm256_loadu_si256((const __m256i *)xb->qs);
    const __m256i dot32 = ev_dot32_s8_s8(qx, qy);
    return (float)ev_hsum_v8i32(dot32) * (ev_fp16_to_f32(wb->d) * ev_fp16_to_f32(xb->d));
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
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    __m256i acc_i = _mm256_setzero_si256();
    const uint8_t * q4 = wb->qs;
    const int8_t * q8 = xb->qs;
    for (uint32_t g = 0; g < 4u; ++g) {{
        const __m256i raw32 = _mm256_loadu_si256((const __m256i *)q4);
        const __m256i q8_lo = _mm256_loadu_si256((const __m256i *)q8);
        const __m256i q8_hi = _mm256_loadu_si256((const __m256i *)(q8 + 32u));
        const __m256i lo = _mm256_and_si256(raw32, m4b);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), m4b);
        const __m256i p_lo = _mm256_maddubs_epi16(lo, q8_lo);
        const __m256i p_hi = _mm256_maddubs_epi16(hi, q8_hi);
        const __m256i vs0 = _mm256_set1_epi16((int16_t)sc[g * 2u + 0u]);
        const __m256i vs1 = _mm256_set1_epi16((int16_t)sc[g * 2u + 1u]);
        acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p_lo, vs0));
        acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p_hi, vs1));
        q4 += 32u;
        q8 += 64u;
    }}
    const float d = ev_fp16_to_f32(wb->d) * xb->d;
    const float dmin = ev_fp16_to_f32(wb->dmin) * xb->d;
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
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i m2b = _mm256_set1_epi8(0x03);
    __m256i acc_i = _mm256_setzero_si256();
    for (uint32_t half = 0; half < 2u; ++half) {{
        const __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + 0u));
        const __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32u));
        const __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
        const __m256i y0 = _mm256_loadu_si256((const __m256i *)(q8 + 0u));
        const __m256i y1 = _mm256_loadu_si256((const __m256i *)(q8 + 32u));
        const __m256i y2 = _mm256_loadu_si256((const __m256i *)(q8 + 64u));
        const __m256i y3 = _mm256_loadu_si256((const __m256i *)(q8 + 96u));
        const __m256i u0 = _mm256_or_si256(
            _mm256_and_si256(ql0, m4b),
            _mm256_slli_epi16(_mm256_and_si256(qhv, m2b), 4));
        const __m256i u1 = _mm256_or_si256(
            _mm256_and_si256(ql1, m4b),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2b), 4));
        const __m256i u2 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4b),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2b), 4));
        const __m256i u3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4b),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2b), 4));
        const __m256i p0 = _mm256_maddubs_epi16(u0, y0);
        const __m256i p1 = _mm256_maddubs_epi16(u1, y1);
        const __m256i p2 = _mm256_maddubs_epi16(u2, y2);
        const __m256i p3 = _mm256_maddubs_epi16(u3, y3);
        const __m256i vs01 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_set1_epi16((int16_t)sc[0])), _mm_set1_epi16((int16_t)sc[1]), 1);
        const __m256i vs23 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_set1_epi16((int16_t)sc[2])), _mm_set1_epi16((int16_t)sc[3]), 1);
        const __m256i vs45 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_set1_epi16((int16_t)sc[4])), _mm_set1_epi16((int16_t)sc[5]), 1);
        const __m256i vs67 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_set1_epi16((int16_t)sc[6])), _mm_set1_epi16((int16_t)sc[7]), 1);
        acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p0, vs01));
        acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p1, vs23));
        acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p2, vs45));
        acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p3, vs67));
        ql += 64u;
        qh += 32u;
        sc += 8u;
        q8 += 128u;
    }}
    const int32_t block_sum = ev_hsum_v8i32(acc_i) - 32 * sc_bsum;
    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)block_sum;
}}
"""

    if isa == "avx2" and simd_width == 128:
        if quant_type == "q4_0":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q4_0 * wb, const struct bm_block_q8_0 * xb) {{
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m128i s8b = _mm_set1_epi8(8);
    const __m128i raw16 = _mm_loadu_si128((const __m128i *)wb->qs);
    const __m128i v0 = _mm_sub_epi8(_mm_and_si128(raw16, m4b), s8b);
    const __m128i v1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw16, 4), m4b), s8b);
    const __m128i x0 = _mm_loadu_si128((const __m128i *)xb->qs);
    const __m128i x1 = _mm_loadu_si128((const __m128i *)(xb->qs + 16u));
    const __m128i dot = _mm_add_epi32(ev_dot16_s8_s8(v0, x0), ev_dot16_s8_s8(v1, x1));
    return ((float)ev_hsum_v4i32(dot) * ev_fp16_to_f32(wb->d)) * ev_fp16_to_f32(xb->d);
}}
"""
        if quant_type == "q8_0":
            return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q8_0 * wb, const struct bm_block_q8_0 * xb) {{
    const __m128i w0 = _mm_loadu_si128((const __m128i *)wb->qs);
    const __m128i w1 = _mm_loadu_si128((const __m128i *)(wb->qs + 16u));
    const __m128i x0 = _mm_loadu_si128((const __m128i *)xb->qs);
    const __m128i x1 = _mm_loadu_si128((const __m128i *)(xb->qs + 16u));
    const __m128i dot = _mm_add_epi32(ev_dot16_s8_s8(w0, x0), ev_dot16_s8_s8(w1, x1));
    return (float)ev_hsum_v4i32(dot) * (ev_fp16_to_f32(wb->d) * ev_fp16_to_f32(xb->d));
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
    const __m128i m4b = _mm_set1_epi8(0x0F);
    __m128i acc_i = _mm_setzero_si128();
    const uint8_t * q4 = wb->qs;
    const int8_t * q8 = xb->qs;
    for (uint32_t g = 0; g < 4u; ++g) {{
        const __m128i vs0 = _mm_set1_epi16((int16_t)sc[g * 2u + 0u]);
        const __m128i vs1 = _mm_set1_epi16((int16_t)sc[g * 2u + 1u]);
        for (uint32_t l = 0; l < 32u; l += 16u) {{
            const __m128i raw = _mm_loadu_si128((const __m128i *)(q4 + l));
            const __m128i y_lo = _mm_loadu_si128((const __m128i *)(q8 + l));
            const __m128i y_hi = _mm_loadu_si128((const __m128i *)(q8 + 32u + l));
            const __m128i lo = _mm_and_si128(raw, m4b);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4b);
            acc_i = _mm_add_epi32(acc_i, _mm_madd_epi16(_mm_maddubs_epi16(lo, y_lo), vs0));
            acc_i = _mm_add_epi32(acc_i, _mm_madd_epi16(_mm_maddubs_epi16(hi, y_hi), vs1));
        }}
        q4 += 32u;
        q8 += 64u;
    }}
    const float d = ev_fp16_to_f32(wb->d) * xb->d;
    const float dmin = ev_fp16_to_f32(wb->dmin) * xb->d;
    return d * (float)ev_hsum_v4i32(acc_i) - dmin * (float)sum_min;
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
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m128i m2b = _mm_set1_epi8(0x03);
    __m128i acc_i = _mm_setzero_si128();
    for (uint32_t half = 0; half < 2u; ++half) {{
        for (uint32_t is = 0; is < 2u; ++is) {{
            const uint32_t off = is * 16u;
            const __m128i l0 = _mm_loadu_si128((const __m128i *)(ql + off));
            const __m128i l1 = _mm_loadu_si128((const __m128i *)(ql + 32u + off));
            const __m128i hv = _mm_loadu_si128((const __m128i *)(qh + off));
            const __m128i u0 = _mm_or_si128(_mm_and_si128(l0, m4b), _mm_slli_epi16(_mm_and_si128(hv, m2b), 4));
            const __m128i u1 = _mm_or_si128(_mm_and_si128(l1, m4b), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hv, 2), m2b), 4));
            const __m128i u2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0, 4), m4b), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hv, 4), m2b), 4));
            const __m128i u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1, 4), m4b), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hv, 6), m2b), 4));
            acc_i = _mm_add_epi32(acc_i, _mm_madd_epi16(_mm_maddubs_epi16(u0, _mm_loadu_si128((const __m128i *)(q8 + off))), _mm_set1_epi16((int16_t)sc[is + 0u])));
            acc_i = _mm_add_epi32(acc_i, _mm_madd_epi16(_mm_maddubs_epi16(u1, _mm_loadu_si128((const __m128i *)(q8 + 32u + off))), _mm_set1_epi16((int16_t)sc[is + 2u])));
            acc_i = _mm_add_epi32(acc_i, _mm_madd_epi16(_mm_maddubs_epi16(u2, _mm_loadu_si128((const __m128i *)(q8 + 64u + off))), _mm_set1_epi16((int16_t)sc[is + 4u])));
            acc_i = _mm_add_epi32(acc_i, _mm_madd_epi16(_mm_maddubs_epi16(u3, _mm_loadu_si128((const __m128i *)(q8 + 96u + off))), _mm_set1_epi16((int16_t)sc[is + 6u])));
        }}
        ql += 64u;
        qh += 32u;
        sc += 8u;
        q8 += 128u;
    }}
    const int32_t block_sum = ev_hsum_v4i32(acc_i) - 32 * sc_bsum;
    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)block_sum;
}}
"""

    # True 128-bit ARM64 NEON + SDOT (vdotq_s32 + vaddvq_s32) with ARMv8.0 zero-spill fallback
    if quant_type == "q4_0":
        return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q4_0 * wb, const struct bm_block_q8_0 * xb) {{
    const uint8x16_t m4b = vdupq_n_u8(0x0Fu);
    const int8x16_t s8b = vdupq_n_s8(8);
    const uint8x16_t raw = vld1q_u8(wb->qs);
    const int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4b)), s8b);
    const int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), s8b);
    const int8x16_t x0 = vld1q_s8(xb->qs);
    const int8x16_t x1 = vld1q_s8(xb->qs + 16u);
    int32x4_t dot = vdupq_n_s32(0);
    dot = ev_neon_dot16_s8(dot, v0, x0);
    dot = ev_neon_dot16_s8(dot, v1, x1);
    return ((float)ev_neon_hsum_s32(dot) * ev_fp16_to_f32(wb->d)) * ev_fp16_to_f32(xb->d);
}}
"""
    if quant_type == "q8_0":
        return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q8_0 * wb, const struct bm_block_q8_0 * xb) {{
    const int8x16_t w0 = vld1q_s8(wb->qs);
    const int8x16_t w1 = vld1q_s8(wb->qs + 16u);
    const int8x16_t x0 = vld1q_s8(xb->qs);
    const int8x16_t x1 = vld1q_s8(xb->qs + 16u);
    int32x4_t dot = vdupq_n_s32(0);
    dot = ev_neon_dot16_s8(dot, w0, x0);
    dot = ev_neon_dot16_s8(dot, w1, x1);
    return (float)ev_neon_hsum_s32(dot) * (ev_fp16_to_f32(wb->d) * ev_fp16_to_f32(xb->d));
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
    const uint8x16_t m4b = vdupq_n_u8(0x0Fu);
    const int32x4_t z0 = vdupq_n_s32(0);
    int32x4_t acc_q = z0;
    const uint8_t * q4 = wb->qs;
    const int8_t * q8 = xb->qs;
    for (uint32_t g = 0; g < 4u; ++g) {{
        const uint8x16_t r0 = vld1q_u8(q4);
        const uint8x16_t r1 = vld1q_u8(q4 + 16u);
        const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(r0, m4b));
        const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(r1, m4b));
        const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(r0, 4));
        const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(r1, 4));
        int32x4_t s_lo = ev_neon_dot16_s8(z0, lo0, vld1q_s8(q8));
        s_lo = ev_neon_dot16_s8(s_lo, lo1, vld1q_s8(q8 + 16u));
        int32x4_t s_hi = ev_neon_dot16_s8(z0, hi0, vld1q_s8(q8 + 32u));
        s_hi = ev_neon_dot16_s8(s_hi, hi1, vld1q_s8(q8 + 48u));
        acc_q = vmlaq_n_s32(acc_q, s_lo, (int32_t)sc[g * 2u + 0u]);
        acc_q = vmlaq_n_s32(acc_q, s_hi, (int32_t)sc[g * 2u + 1u]);
        q4 += 32u;
        q8 += 64u;
    }}
    const float d = ev_fp16_to_f32(wb->d) * xb->d;
    const float dmin = ev_fp16_to_f32(wb->dmin) * xb->d;
    return d * (float)ev_neon_hsum_s32(acc_q) - dmin * (float)sum_min;
}}
"""
    return f"""
static inline float bm_ev_blk_{tag}(const struct bm_block_q6_K * wb, const struct bm_block_q8_K * xb) {{
    const uint8x16_t m4b = vdupq_n_u8(0x0Fu);
    const uint8x16_t m2b = vdupq_n_u8(0x03u);
    const int8x16_t off32 = vdupq_n_s8(32);
    const int32x4_t z0 = vdupq_n_s32(0);
    const uint8_t * ql = wb->ql;
    const uint8_t * qh = wb->qh;
    const int8_t * sc = wb->scales;
    const int8_t * q8 = xb->qs;
    int32x4_t acc_b = z0;
    for (uint32_t half = 0; half < 2u; ++half) {{
        for (uint32_t is = 0; is < 2u; ++is) {{
            const uint32_t off = is * 16u;
            const uint8x16_t l0 = vld1q_u8(ql + off);
            const uint8x16_t l1 = vld1q_u8(ql + 32u + off);
            const uint8x16_t hv = vld1q_u8(qh + off);
            const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4b), vshlq_n_u8(vandq_u8(hv, m2b), 4))), off32);
            const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 2), m2b), 4))), off32);
            const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 4), m2b), 4))), off32);
            const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(hv, 6), 4))), off32);
            acc_b = vmlaq_n_s32(acc_b, ev_neon_dot16_s8(z0, q1, vld1q_s8(q8 + off)), (int32_t)sc[is + 0u]);
            acc_b = vmlaq_n_s32(acc_b, ev_neon_dot16_s8(z0, q2, vld1q_s8(q8 + 32u + off)), (int32_t)sc[is + 2u]);
            acc_b = vmlaq_n_s32(acc_b, ev_neon_dot16_s8(z0, q3, vld1q_s8(q8 + 64u + off)), (int32_t)sc[is + 4u]);
            acc_b = vmlaq_n_s32(acc_b, ev_neon_dot16_s8(z0, q4, vld1q_s8(q8 + 96u + off)), (int32_t)sc[is + 6u]);
        }}
        ql += 64u;
        qh += 32u;
        sc += 8u;
        q8 += 128u;
    }}
    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)ev_neon_hsum_s32(acc_b);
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
    vzero = "    _mm256_zeroupper();\n" if (genome.isa == "avx2" and genome.simd_width == 256) else ""

    return f"""{blk_fn}
static void {fn_name}_range(const void * w_void, const void * x_void, float * y, uint32_t r_lo, uint32_t r_hi, uint32_t k) {{
    const {w_t} * w_base = (const {w_t} *)w_void;
    const {x_t} * x_q = (const {x_t} *)x_void;
    const uint32_t nb = k / {blk_k}u;
    uint32_t r = r_lo;
    for (; r + {r_tile}u <= r_hi; r += {r_tile}u) {{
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
    for (; r < r_hi; ++r) {{
        const {w_t} * wr = w_base + (size_t)r * nb;
        float acc = 0.0f;
        for (uint32_t ib = 0u; ib < nb; ++ib) {{
            acc += bm_ev_blk_{tag}(&wr[ib], &x_q[ib]);
        }}
        y[r] = acc;
    }}
{vzero}}}

static void {fn_name}(const void * w_void, const void * x_void, float * y, uint32_t m, uint32_t k) {{
    {fn_name}_range(w_void, x_void, y, 0u, m, k);
}}
"""


def _portable_barrier_c() -> str:
    """Emit a portable C17 atomic epoch spin-yield barrier (works on Linux and macOS without pthread_barrier_t)."""
    return """
typedef struct {
    atomic_uint arrived;
    atomic_uint epoch;
    uint32_t count;
} bm_barrier_t;

static inline void bm_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" : : : "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" : : : "memory");
#else
    __asm__ __volatile__("" : : : "memory");
#endif
}

static inline void bm_barrier_init(bm_barrier_t * b, uint32_t count) {
    atomic_init(&b->arrived, 0u);
    atomic_init(&b->epoch, 0u);
    b->count = count;
}

static inline void bm_barrier_wait(bm_barrier_t * b) {
    const uint32_t ep = atomic_load_explicit(&b->epoch, memory_order_relaxed);
    if (atomic_fetch_add_explicit(&b->arrived, 1u, memory_order_acq_rel) + 1u == b->count) {
        atomic_store_explicit(&b->arrived, 0u, memory_order_relaxed);
        atomic_store_explicit(&b->epoch, ep + 1u, memory_order_release);
        return;
    }
    uint32_t spins = 0u;
    while (atomic_load_explicit(&b->epoch, memory_order_acquire) == ep) {
        if (++spins < 4096u) {
            bm_cpu_relax();
        } else {
            sched_yield();
        }
    }
}
"""


def _emit_harness_source(a: BaremetalCpuGenome, b: BaremetalCpuGenome) -> str:
    spec = QUANT_LAYOUT[a.quant_type]
    w_t = spec["w_struct"]
    x_t = spec["x_struct"]
    blk_k = spec["block_k"]
    ref_dot = spec["ref_dot"]
    quant_x = spec["quant_x"]

    uses_avx2 = (a.isa == "avx2") or (b.isa == "avx2")
    uses_avx2_256 = (a.isa == "avx2" and a.simd_width == 256) or (b.isa == "avx2" and b.simd_width == 256)
    uses_avx2_128 = (a.isa == "avx2" and a.simd_width == 128) or (b.isa == "avx2" and b.simd_width == 128)
    uses_neon = (a.isa == "neon") or (b.isa == "neon")

    extra_includes: List[str] = []
    if uses_avx2:
        extra_includes.append("#include <immintrin.h>")
    if uses_neon:
        extra_includes.append("#include <arm_neon.h>")
    extra_inc_src = ("\n".join(extra_includes) + "\n") if extra_includes else ""

    fp16_fast_branches: List[str] = []
    if uses_avx2:
        fp16_fast_branches.append(
            "#if defined(__F16C__)\n"
            "    return _cvtsh_ss(h);\n"
            "#else"
        )
    elif uses_neon:
        fp16_fast_branches.append(
            "#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)\n"
            "    uint16x4_t vh = vdup_n_u16(h);\n"
            "    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vh)), 0);\n"
            "#else"
        )

    fp16_pre = ("\n".join(fp16_fast_branches) + "\n") if fp16_fast_branches else ""
    fp16_post = "\n#endif" if fp16_fast_branches else ""

    helper_parts: List[str] = [
        f"""static inline __attribute__((unused)) float ev_fp16_to_f32(uint16_t h) {{
{fp16_pre}    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const uint32_t scale_bits = 0x07800000u;
    float exp_scale = 0.0f;
    bm_memcpy(&exp_scale, &scale_bits, sizeof(exp_scale));
    const uint32_t norm_bits = (two_w >> 4) + exp_offset;
    float norm_f = 0.0f;
    bm_memcpy(&norm_f, &norm_bits, sizeof(norm_f));
    const float normalized = norm_f * exp_scale;
    const uint32_t denorm_bits = (two_w >> 17) | (126u << 23);
    float denorm_f = 0.0f;
    bm_memcpy(&denorm_f, &denorm_bits, sizeof(denorm_f));
    const float denormalized = denorm_f - 0.5f;
    uint32_t out_bits = 0u;
    if (two_w < (1u << 27)) {{
        bm_memcpy(&out_bits, &denormalized, sizeof(out_bits));
    }} else {{
        bm_memcpy(&out_bits, &normalized, sizeof(out_bits));
    }}
    out_bits |= sign;
    float out_f = 0.0f;
    bm_memcpy(&out_f, &out_bits, sizeof(out_f));
    return out_f;{fp16_post}
}}
"""
    ]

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

    if uses_avx2:
        helper_parts.append(
            "static inline __attribute__((unused)) int32_t ev_hsum_v4i32(__m128i s4) {\n"
            "    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));\n"
            "    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(0, 1, 0, 1)));\n"
            "    return _mm_cvtsi128_si32(s1);\n"
            "}\n"
        )
    if uses_avx2_128 and a.quant_type in ("q4_0", "q8_0"):
        helper_parts.append(
            "static inline __attribute__((unused)) __m128i ev_dot16_s8_s8(__m128i qx, __m128i qy) {\n"
            "    __m128i ax = _mm_sign_epi8(qx, qx);\n"
            "    __m128i sy = _mm_sign_epi8(qy, qx);\n"
            "#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))\n"
            "    return _mm_dpbusd_epi32(_mm_setzero_si128(), ax, sy);\n"
            "#else\n"
            "    __m128i dot16 = _mm_maddubs_epi16(ax, sy);\n"
            "    return _mm_madd_epi16(dot16, _mm_set1_epi16(1));\n"
            "#endif\n"
            "}\n"
        )
    if uses_avx2_256:
        helper_parts.append(
            "static inline __attribute__((unused)) int32_t ev_hsum_v8i32(__m256i v) {\n"
            "    __m128i lo = _mm256_castsi256_si128(v);\n"
            "    __m128i hi = _mm256_extracti128_si256(v, 1);\n"
            "    return ev_hsum_v4i32(_mm_add_epi32(lo, hi));\n"
            "}\n"
            "static inline __attribute__((unused)) __m256i ev_dot32_u8_s8(__m256i qu, __m256i qy) {\n"
            "#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))\n"
            "    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), qu, qy);\n"
            "#else\n"
            "    __m256i dot16 = _mm256_maddubs_epi16(qu, qy);\n"
            "    return _mm256_madd_epi16(dot16, _mm256_set1_epi16(1));\n"
            "#endif\n"
            "}\n"
            "static inline __attribute__((unused)) __m256i ev_dot32_s8_s8(__m256i qx, __m256i qy) {\n"
            "    __m256i ax = _mm256_sign_epi8(qx, qx);\n"
            "    __m256i sy = _mm256_sign_epi8(qy, qx);\n"
            "    return ev_dot32_u8_s8(ax, sy);\n"
            "}\n"
        )
    if uses_neon:
        helper_parts.append(
            "static inline __attribute__((unused)) int32x4_t ev_neon_dot16_s8(int32x4_t acc, int8x16_t a, int8x16_t b) {\n"
            "#if defined(__ARM_FEATURE_DOTPROD)\n"
            "    return vdotq_s32(acc, a, b);\n"
            "#else\n"
            "    int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));\n"
            "    int16x8_t p1 = vmlal_s8(p0, vget_high_s8(a), vget_high_s8(b));\n"
            "    return vpadalq_s16(acc, p1);\n"
            "#endif\n"
            "}\n"
            "static inline __attribute__((unused)) int32_t ev_neon_hsum_s32(int32x4_t v) {\n"
            "#if defined(__ARM_FEATURE_DOTPROD)\n"
            "    return vaddvq_s32(v);\n"
            "#else\n"
            "    return (int32_t)vaddlvq_s32(v);\n"
            "#endif\n"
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
    barrier_src = _portable_barrier_c()

    return f"""#define _POSIX_C_SOURCE 200809L
#include "model.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
{extra_inc_src}
{helpers_src}
{ka}
{kb}
{barrier_src}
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
typedef void (*matvec_range_fn)(const void *, const void *, float *, uint32_t, uint32_t, uint32_t);

typedef struct {{
    matvec_fn full_fn;
    matvec_range_fn range_fn;
}} matvec_pair_t;

typedef struct bm_pool bm_pool_t;

typedef struct {{
    bm_pool_t * pool;
    uint32_t tid;
}} bm_worker_arg_t;

struct bm_pool {{
    uint32_t n_threads;
    pthread_t * workers;
    bm_worker_arg_t * args;
    bm_barrier_t bar_start;
    bm_barrier_t bar_step;
    matvec_range_fn fn;
    const void * w;
    const void * xq;
    float * y;
    uint32_t m;
    uint32_t k;
    uint32_t iters;
    size_t w_slot_bytes;
    uint32_t w_pool_slots;
    uint32_t w_slot_start;
    int stop;
}};

static inline void bm_row_slice(uint32_t m, uint32_t n_threads, uint32_t tid, uint32_t * out_lo, uint32_t * out_hi) {{
    uint32_t gran = 32u;
    if (m < gran * n_threads) gran = 16u;
    if (m < gran * n_threads) gran = 8u;
    const uint32_t n_chunks = (m + gran - 1u) / gran;
    const uint32_t base_c = n_chunks / n_threads;
    const uint32_t rem_c = n_chunks % n_threads;
    const uint32_t c_lo = tid * base_c + (tid < rem_c ? tid : rem_c);
    const uint32_t c_hi = c_lo + base_c + (tid < rem_c ? 1u : 0u);
    uint32_t r_lo = c_lo * gran;
    uint32_t r_hi = c_hi * gran;
    if (r_lo > m) r_lo = m;
    if (r_hi > m) r_hi = m;
    *out_lo = r_lo;
    *out_hi = r_hi;
}}

static void * bm_worker_main(void * arg_void) {{
    bm_worker_arg_t * arg = (bm_worker_arg_t *)arg_void;
    bm_pool_t * pool = arg->pool;
    const uint32_t tid = arg->tid;
    for (;;) {{
        bm_barrier_wait(&pool->bar_start);
        if (pool->stop) {{
            return NULL;
        }}
        uint32_t r_lo = 0u, r_hi = 0u;
        bm_row_slice(pool->m, pool->n_threads, tid, &r_lo, &r_hi);
        const uint32_t iters = pool->iters;
        matvec_range_fn fn = pool->fn;
        const void * w = pool->w;
        const void * xq = pool->xq;
        float * y = pool->y;
        const uint32_t k = pool->k;
        const size_t w_slot_bytes = pool->w_slot_bytes;
        const uint32_t w_pool_slots = pool->w_pool_slots;
        const uint32_t w_slot_start = pool->w_slot_start;
        for (uint32_t it = 0u; it < iters; ++it) {{
            const uint32_t slot = (w_pool_slots > 1u) ? ((w_slot_start + it) % w_pool_slots) : 0u;
            const void * w_it = (const uint8_t *)w + (size_t)slot * w_slot_bytes;
            if (r_lo < r_hi) {{
                fn(w_it, xq, y, r_lo, r_hi, k);
            }}
            __asm__ __volatile__("" : : "r"(y) : "memory");
            bm_barrier_wait(&pool->bar_step);
        }}
    }}
}}

static int bm_pool_init(bm_pool_t * pool, uint32_t n_threads) {{
    pool->n_threads = (n_threads > 0u) ? n_threads : 1u;
    pool->workers = NULL;
    pool->args = NULL;
    pool->fn = NULL;
    pool->w = NULL;
    pool->xq = NULL;
    pool->y = NULL;
    pool->m = 0u;
    pool->k = 0u;
    pool->iters = 0u;
    pool->w_slot_bytes = 0u;
    pool->w_pool_slots = 1u;
    pool->w_slot_start = 0u;
    pool->stop = 0;
    if (pool->n_threads <= 1u) {{
        return 0;
    }}
    bm_barrier_init(&pool->bar_start, pool->n_threads);
    bm_barrier_init(&pool->bar_step, pool->n_threads);
    pool->workers = (pthread_t *)calloc(pool->n_threads - 1u, sizeof(pthread_t));
    pool->args = (bm_worker_arg_t *)calloc(pool->n_threads - 1u, sizeof(bm_worker_arg_t));
    if (!pool->workers || !pool->args) {{
        free(pool->workers);
        free(pool->args);
        pool->workers = NULL;
        pool->args = NULL;
        return -1;
    }}
    for (uint32_t i = 0u; i + 1u < pool->n_threads; ++i) {{
        pool->args[i].pool = pool;
        pool->args[i].tid = i + 1u;
        if (pthread_create(&pool->workers[i], NULL, bm_worker_main, &pool->args[i]) != 0) {{
            pool->n_threads = i + 1u;
            return -1;
        }}
    }}
    return 0;
}}

static void bm_pool_destroy(bm_pool_t * pool) {{
    if (pool->n_threads <= 1u || !pool->workers) {{
        return;
    }}
    pool->stop = 1;
    bm_barrier_wait(&pool->bar_start);
    for (uint32_t i = 0u; i + 1u < pool->n_threads; ++i) {{
        pthread_join(pool->workers[i], NULL);
    }}
    free(pool->workers);
    free(pool->args);
    pool->workers = NULL;
    pool->args = NULL;
}}

static void bm_pool_exec(
    bm_pool_t * pool, matvec_pair_t kp, const void * w, const void * xq, float * y,
    uint32_t m, uint32_t k, uint32_t iters,
    size_t w_slot_bytes, uint32_t w_pool_slots, uint32_t w_slot_start
) {{
    if (pool->n_threads <= 1u) {{
        for (uint32_t it = 0u; it < iters; ++it) {{
            const uint32_t slot = (w_pool_slots > 1u) ? ((w_slot_start + it) % w_pool_slots) : 0u;
            const void * w_it = (const uint8_t *)w + (size_t)slot * w_slot_bytes;
            kp.full_fn(w_it, xq, y, m, k);
            __asm__ __volatile__("" : : "r"(y) : "memory");
        }}
        return;
    }}
    pool->fn = kp.range_fn;
    pool->w = w;
    pool->xq = xq;
    pool->y = y;
    pool->m = m;
    pool->k = k;
    pool->iters = iters;
    pool->w_slot_bytes = w_slot_bytes;
    pool->w_pool_slots = (w_pool_slots > 0u) ? w_pool_slots : 1u;
    pool->w_slot_start = w_slot_start;
    pool->stop = 0;
    bm_barrier_wait(&pool->bar_start);
    uint32_t r_lo = 0u, r_hi = 0u;
    bm_row_slice(m, pool->n_threads, 0u, &r_lo, &r_hi);
    for (uint32_t it = 0u; it < iters; ++it) {{
        const uint32_t slot = (w_pool_slots > 1u) ? ((w_slot_start + it) % w_pool_slots) : 0u;
        const void * w_it = (const uint8_t *)w + (size_t)slot * w_slot_bytes;
        if (r_lo < r_hi) {{
            kp.range_fn(w_it, xq, y, r_lo, r_hi, k);
        }}
        __asm__ __volatile__("" : : "r"(y) : "memory");
        bm_barrier_wait(&pool->bar_step);
    }}
}}

static double bench_one(
    bm_pool_t * pool, matvec_pair_t kp, const void * w, const void * xq, float * y,
    uint32_t m, uint32_t k, uint32_t iters,
    size_t w_slot_bytes, uint32_t w_pool_slots, uint32_t * slot_cursor,
    unsigned char * seen, uint32_t * seen_count
) {{
    const uint32_t start_slot = (w_pool_slots > 1u && slot_cursor) ? (*slot_cursor % w_pool_slots) : 0u;
    double t0 = now_us();
    bm_pool_exec(pool, kp, w, xq, y, m, k, iters, w_slot_bytes, w_pool_slots, start_slot);
    double t1 = now_us();
    if (w_pool_slots > 1u && slot_cursor) {{
        *slot_cursor = (*slot_cursor + iters) % w_pool_slots;
    }}
    if (seen) {{
        for (uint32_t i = 0; i < iters && i < w_pool_slots && *seen_count < w_pool_slots; ++i) {{
            uint32_t slot = (start_slot + i) % w_pool_slots;
            *seen_count += !seen[slot];
            seen[slot] = 1;
        }}
    }}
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
        fprintf(stderr, "usage: eval m k rounds iters [threads] [pool_slots]\\n");
        return 2;
    }}
    const uint32_t m = (uint32_t)strtoul(argv[1], NULL, 10);
    const uint32_t k = (uint32_t)strtoul(argv[2], NULL, 10);
    const uint32_t rounds = (uint32_t)strtoul(argv[3], NULL, 10);
    const uint32_t iters = (uint32_t)strtoul(argv[4], NULL, 10);
    uint32_t n_threads = 1u;
    if (argc >= 6) {{
        char * endp = NULL;
        if (argv[5][0] == '-' || argv[5][0] == '\\0') {{
            fprintf(stderr, "invalid thread count\\n");
            return 2;
        }}
        unsigned long parsed_t = strtoul(argv[5], &endp, 10);
        if (parsed_t == 0ul || endp == argv[5] || *endp != '\\0') {{
            fprintf(stderr, "invalid thread count\\n");
            return 2;
        }}
        n_threads = (uint32_t)parsed_t;
    }}
    uint32_t pool_slots = 1u;
    if (argc >= 7) {{
        char * endp = NULL;
        if (argv[6][0] == '-' || argv[6][0] == '\\0') {{
            fprintf(stderr, "invalid pool_slots\\n");
            return 2;
        }}
        unsigned long parsed_s = strtoul(argv[6], &endp, 10);
        if (parsed_s == 0ul || parsed_s > 4096ul || endp == argv[6] || *endp != '\\0') {{
            fprintf(stderr, "invalid pool_slots\\n");
            return 2;
        }}
        pool_slots = (uint32_t)parsed_s;
    }}
    if (m == 0u || k == 0u || (k % {blk_k}u) != 0u || rounds == 0u || iters == 0u) {{
        fprintf(stderr, "invalid dimensions\\n");
        return 2;
    }}
    if (n_threads > m) {{
        n_threads = m;
    }}
    const uint32_t nb = k / {blk_k}u;
    if (nb > 0u && (size_t)m > SIZE_MAX / (size_t)nb) {{
        return 3;
    }}
    const size_t slot_blocks = (size_t)m * (size_t)nb;
    if (slot_blocks > SIZE_MAX / sizeof({w_t}) || slot_blocks > SIZE_MAX / (size_t)pool_slots || ((size_t)pool_slots * slot_blocks) > SIZE_MAX / sizeof({w_t})) {{
        return 3;
    }}
    const size_t slot_bytes = slot_blocks * sizeof({w_t});
    {w_t} * w_buf = ({w_t} *)calloc((size_t)pool_slots * slot_blocks, sizeof({w_t}));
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
    for (uint32_t s = 1u; s < pool_slots; ++s) {{
        bm_memcpy(w_buf + (size_t)s * slot_blocks, w_buf, slot_bytes);
    }}
    /* Canonical scalar reference directly from baremetal/core/quant.c on slot 0 */
    for (uint32_t r = 0u; r < m; ++r) {{
        y_ref[r] = {ref_dot}(w_buf + (size_t)r * nb, x_q, k);
    }}

    bm_pool_t pool;
    if (bm_pool_init(&pool, n_threads) != 0) {{
        fprintf(stderr, "failed to initialize pthread worker pool\\n");
        return 4;
    }}

    const matvec_pair_t kp_a = {{ kernel_a, kernel_a_range }};
    const matvec_pair_t kp_b = {{ kernel_b, kernel_b_range }};

    bm_pool_exec(&pool, kp_a, w_buf, x_q, y_a, m, k, 1u, slot_bytes, 1u, 0u);
    bm_pool_exec(&pool, kp_b, w_buf, x_q, y_b, m, k, 1u, slot_bytes, 1u, 0u);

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
    uint32_t slot_cursor = 0u;
    for (uint32_t w = 0u; w < 3u; ++w) {{
        bm_pool_exec(&pool, kp_a, w_buf, x_q, y_a, m, k, 1u, slot_bytes, pool_slots, slot_cursor);
        slot_cursor = (pool_slots > 1u) ? ((slot_cursor + 1u) % pool_slots) : 0u;
        bm_pool_exec(&pool, kp_b, w_buf, x_q, y_b, m, k, 1u, slot_bytes, pool_slots, slot_cursor);
        slot_cursor = (pool_slots > 1u) ? ((slot_cursor + 1u) % pool_slots) : 0u;
    }}

    double * sa = (double *)calloc((size_t)rounds * 2u, sizeof(double));
    double * sb = (double *)calloc((size_t)rounds * 2u, sizeof(double));
    if (!sa || !sb) {{
        bm_pool_destroy(&pool);
        return 3;
    }}

    unsigned char * seen_b = calloc(pool_slots, 1u);
    if (!seen_b) {{
        bm_pool_destroy(&pool);
        return 3;
    }}
    uint32_t visited_b = 0;
    for (uint32_t rd = 0u; rd < rounds; ++rd) {{
        if ((rd & 1u) == 0u) {{
            /* ABBA */
            sa[rd * 2u + 0u] = bench_one(&pool, kp_a, w_buf, x_q, y_a, m, k, iters, slot_bytes, pool_slots, &slot_cursor, NULL, NULL);
            sb[rd * 2u + 0u] = bench_one(&pool, kp_b, w_buf, x_q, y_b, m, k, iters, slot_bytes, pool_slots, &slot_cursor, seen_b, &visited_b);
            sb[rd * 2u + 1u] = bench_one(&pool, kp_b, w_buf, x_q, y_b, m, k, iters, slot_bytes, pool_slots, &slot_cursor, seen_b, &visited_b);
            sa[rd * 2u + 1u] = bench_one(&pool, kp_a, w_buf, x_q, y_a, m, k, iters, slot_bytes, pool_slots, &slot_cursor, NULL, NULL);
        }} else {{
            /* BAAB */
            sb[rd * 2u + 0u] = bench_one(&pool, kp_b, w_buf, x_q, y_b, m, k, iters, slot_bytes, pool_slots, &slot_cursor, seen_b, &visited_b);
            sa[rd * 2u + 0u] = bench_one(&pool, kp_a, w_buf, x_q, y_a, m, k, iters, slot_bytes, pool_slots, &slot_cursor, NULL, NULL);
            sa[rd * 2u + 1u] = bench_one(&pool, kp_a, w_buf, x_q, y_a, m, k, iters, slot_bytes, pool_slots, &slot_cursor, NULL, NULL);
            sb[rd * 2u + 1u] = bench_one(&pool, kp_b, w_buf, x_q, y_b, m, k, iters, slot_bytes, pool_slots, &slot_cursor, seen_b, &visited_b);
        }}
    }}

    bm_pool_destroy(&pool);

    free(seen_b);
    const uint64_t timed_slot_visits = (uint64_t)rounds * 4ull * (uint64_t)iters;
    const uint32_t visited_slots = (timed_slot_visits < (uint64_t)pool_slots)
        ? (uint32_t)(timed_slot_visits > 0ull ? timed_slot_visits : 1ull)
        : pool_slots;
    const size_t effective_ws_bytes = (size_t)visited_slots * slot_bytes + (size_t)nb * sizeof({x_t}) + (size_t)m * sizeof(float);
    printf("{{\\"candidate_visited_slots\\":%u,\\"threads\\":%u,\\"cold_pool_slots\\":%u,\\"cold_pool_visited_slots\\":%u,\\"effective_working_set_bytes\\":%zu,"
           "\\"a_nmse\\":%.12e,\\"b_nmse\\":%.12e,\\"a_max_abs\\":%.12e,\\"b_max_abs\\":%.12e,"
           "\\"a_max_rel\\":%.12e,\\"b_max_rel\\":%.12e,\\"max_ab_rel\\":%.12e,"
           "\\"a_nan\\":%d,\\"b_nan\\":%d,\\"max_ab_diff\\":%.12e,\\"a_samples_us\\":[",
           visited_b, n_threads, pool_slots, visited_slots, effective_ws_bytes, a_nmse, b_nmse, a_ma, b_ma, a_mr, b_mr, max_ab_rel, a_nan, b_nan, max_ab);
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


def _emit_stream_source() -> str:
    """Emit a freestanding C17 multi-threaded DRAM STREAM (Read, Copy, Triad) probe."""
    barrier_src = _portable_barrier_c()
    return f"""#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
{barrier_src}
static double now_us(void) {{
    struct timespec ts;
#ifdef CLOCK_MONOTONIC_RAW
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

enum stream_op {{
    OP_INIT  = 0,
    OP_READ  = 1,
    OP_COPY  = 2,
    OP_TRIAD = 3
}};

typedef struct stream_pool stream_pool_t;

typedef struct {{
    stream_pool_t * pool;
    uint32_t tid;
}} stream_arg_t;

struct stream_pool {{
    uint32_t n_threads;
    pthread_t * workers;
    stream_arg_t * args;
    bm_barrier_t bar_start;
    bm_barrier_t bar_done;
    double * a;
    double * b;
    double * c;
    double * partials;
    size_t n_elems;
    double scalar;
    int op;
    int stop;
}};

static inline void stream_slice(size_t n_elems, uint32_t n_threads, uint32_t tid, size_t * out_lo, size_t * out_hi) {{
    const size_t gran = 64u;
    const size_t n_chunks = (n_elems + gran - 1u) / gran;
    const size_t base_c = n_chunks / (size_t)n_threads;
    const size_t rem_c = n_chunks % (size_t)n_threads;
    const size_t c_lo = (size_t)tid * base_c + ((size_t)tid < rem_c ? (size_t)tid : rem_c);
    const size_t c_hi = c_lo + base_c + ((size_t)tid < rem_c ? 1u : 0u);
    size_t lo = c_lo * gran;
    size_t hi = c_hi * gran;
    if (lo > n_elems) lo = n_elems;
    if (hi > n_elems) hi = n_elems;
    *out_lo = lo;
    *out_hi = hi;
}}

static void stream_run_slice(stream_pool_t * p, uint32_t tid) {{
    size_t lo = 0u, hi = 0u;
    stream_slice(p->n_elems, p->n_threads, tid, &lo, &hi);
    double * restrict a = p->a;
    double * restrict b = p->b;
    double * restrict c = p->c;
    const int op = p->op;
    if (op == OP_INIT) {{
        for (size_t i = lo; i < hi; ++i) {{
            a[i] = 1.0;
            b[i] = 2.0;
            c[i] = 0.0;
        }}
    }} else if (op == OP_READ) {{
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        size_t i = lo;
        for (; i + 4u <= hi; i += 4u) {{
            s0 += a[i + 0u];
            s1 += a[i + 1u];
            s2 += a[i + 2u];
            s3 += a[i + 3u];
        }}
        double s = (s0 + s1) + (s2 + s3);
        for (; i < hi; ++i) {{
            s += a[i];
        }}
        p->partials[tid] = s;
    }} else if (op == OP_COPY) {{
        for (size_t i = lo; i < hi; ++i) {{
            c[i] = a[i];
        }}
        __asm__ __volatile__("" : : "r"(c) : "memory");
    }} else if (op == OP_TRIAD) {{
        const double sc = p->scalar;
        for (size_t i = lo; i < hi; ++i) {{
            a[i] = b[i] + sc * c[i];
        }}
        __asm__ __volatile__("" : : "r"(a) : "memory");
    }}
}}

static void * stream_worker_main(void * arg_void) {{
    stream_arg_t * arg = (stream_arg_t *)arg_void;
    stream_pool_t * p = arg->pool;
    const uint32_t tid = arg->tid;
    for (;;) {{
        bm_barrier_wait(&p->bar_start);
        if (p->stop) {{
            return NULL;
        }}
        stream_run_slice(p, tid);
        bm_barrier_wait(&p->bar_done);
    }}
}}

static double stream_dispatch(stream_pool_t * p, int op) {{
    p->op = op;
    p->stop = 0;
    double t0 = now_us();
    if (p->n_threads <= 1u) {{
        stream_run_slice(p, 0u);
    }} else {{
        bm_barrier_wait(&p->bar_start);
        stream_run_slice(p, 0u);
        bm_barrier_wait(&p->bar_done);
    }}
    double t1 = now_us();
    return t1 - t0;
}}

int main(int argc, char ** argv) {{
    if (argc < 4) {{
        fprintf(stderr, "usage: stream size_mib rounds threads\\n");
        return 2;
    }}
    const size_t size_mib = (size_t)strtoull(argv[1], NULL, 10);
    const uint32_t rounds = (uint32_t)strtoul(argv[2], NULL, 10);
    const uint32_t n_threads = (uint32_t)strtoul(argv[3], NULL, 10);
    if (size_mib == 0u || rounds == 0u || n_threads == 0u) {{
        fprintf(stderr, "invalid stream args\\n");
        return 2;
    }}
    size_t n_elems = (size_mib * 1024u * 1024u) / sizeof(double);
    n_elems = (n_elems / 64u) * 64u;
    if (n_elems < 64u) n_elems = 64u;
    const size_t array_bytes = n_elems * sizeof(double);

    double * a = NULL;
    double * b = NULL;
    double * c = NULL;
    if (posix_memalign((void **)&a, 64u, array_bytes) != 0 ||
        posix_memalign((void **)&b, 64u, array_bytes) != 0 ||
        posix_memalign((void **)&c, 64u, array_bytes) != 0) {{
        free(a); free(b); free(c);
        return 3;
    }}
    double * partials = (double *)calloc(n_threads, sizeof(double));
    double * t_read = (double *)calloc(rounds, sizeof(double));
    double * t_copy = (double *)calloc(rounds, sizeof(double));
    double * t_triad = (double *)calloc(rounds, sizeof(double));
    if (!partials || !t_read || !t_copy || !t_triad) {{
        free(a); free(b); free(c); free(partials); free(t_read); free(t_copy); free(t_triad);
        return 3;
    }}

    stream_pool_t pool;
    pool.n_threads = n_threads;
    pool.workers = NULL;
    pool.args = NULL;
    pool.a = a;
    pool.b = b;
    pool.c = c;
    pool.partials = partials;
    pool.n_elems = n_elems;
    pool.scalar = 3.0;
    pool.op = OP_INIT;
    pool.stop = 0;

    if (n_threads > 1u) {{
        bm_barrier_init(&pool.bar_start, n_threads);
        bm_barrier_init(&pool.bar_done, n_threads);
        pool.workers = (pthread_t *)calloc(n_threads - 1u, sizeof(pthread_t));
        pool.args = (stream_arg_t *)calloc(n_threads - 1u, sizeof(stream_arg_t));
        if (!pool.workers || !pool.args) {{
            free(pool.workers); free(pool.args);
            free(a); free(b); free(c); free(partials); free(t_read); free(t_copy); free(t_triad);
            return 4;
        }}
        for (uint32_t i = 0u; i + 1u < n_threads; ++i) {{
            pool.args[i].pool = &pool;
            pool.args[i].tid = i + 1u;
            if (pthread_create(&pool.workers[i], NULL, stream_worker_main, &pool.args[i]) != 0) {{
                return 4;
            }}
        }}
    }}

    volatile double sink = 0.0;
    /* Parallel first-touch init + warmup */
    (void)stream_dispatch(&pool, OP_INIT);
    (void)stream_dispatch(&pool, OP_READ);
    (void)stream_dispatch(&pool, OP_COPY);
    (void)stream_dispatch(&pool, OP_TRIAD);

    double expected = 5.0;
    for (uint32_t rd = 0u; rd < rounds; ++rd) {{
        t_read[rd] = stream_dispatch(&pool, OP_READ);
        double rsum = 0.0;
        for (uint32_t t = 0u; t < n_threads; ++t) rsum += partials[t];
        if (rsum != expected * (double)n_elems) return 5;
        sink += rsum * 1e-12;

        t_copy[rd] = stream_dispatch(&pool, OP_COPY);
        double copy_sum = 0.0;
        for (size_t i = 0; i < n_elems; ++i) copy_sum += c[i];
        if (copy_sum != expected * (double)n_elems) return 5;
        sink += c[0] * 1e-12;

        t_triad[rd] = stream_dispatch(&pool, OP_TRIAD);
        expected = 2.0 + 3.0 * expected;
        /* Reset outside the timed region to keep exact sums for any round count. */
        double triad_sum = 0.0;
        for (size_t i = 0; i < n_elems; ++i) {{
            triad_sum += a[i];
            a[i] = 5.0;
        }}
        if (triad_sum != expected * (double)n_elems) return 5;
        expected = 5.0;
        sink += a[0] * 1e-12;
    }}

    if (n_threads > 1u) {{
        pool.stop = 1;
        bm_barrier_wait(&pool.bar_start);
        for (uint32_t i = 0u; i + 1u < n_threads; ++i) {{
            pthread_join(pool.workers[i], NULL);
        }}
        free(pool.workers);
        free(pool.args);
    }}

    printf("{{\\"threads\\":%u,\\"array_bytes\\":%zu,\\"sink\\":%.6e,\\"read_samples_us\\":[",
           n_threads, array_bytes, (double)sink);
    for (uint32_t i = 0u; i < rounds; ++i) {{
        if (i > 0u) printf(",");
        printf("%.6f", t_read[i]);
    }}
    printf("],\\"copy_samples_us\\":[");
    for (uint32_t i = 0u; i < rounds; ++i) {{
        if (i > 0u) printf(",");
        printf("%.6f", t_copy[i]);
    }}
    printf("],\\"triad_samples_us\\":[");
    for (uint32_t i = 0u; i < rounds; ++i) {{
        if (i > 0u) printf(",");
        printf("%.6f", t_triad[i]);
    }}
    printf("]}}\\n");

    free(a); free(b); free(c); free(partials); free(t_read); free(t_copy); free(t_triad);
    return 0;
}}
"""


def measure_cpu_stream_roof(
    threads: int = 0,
    size_mib: int = 64,
    rounds: int = 5,
    cc: Optional[str] = None,
) -> Dict[str, Any]:
    """Measure empirical multi-core DRAM STREAM Read, Copy, and Triad bandwidth in GB/s."""
    eff_threads = resolve_thread_count(threads)
    if type(size_mib) is not int or size_mib < 1:
        raise ValueError(f"size_mib must be a positive integer, got {size_mib!r}")
    if type(rounds) is not int or rounds < 1:
        raise ValueError(f"rounds must be a positive integer, got {rounds!r}")

    available = _host_available_ram_bytes()
    if available is not None and 3 * (size_mib << 20) > available // 4:
        raise ValueError("CPU STREAM arrays exceed the available memory guard")
    compiler = cc if cc is not None else detect_compiler()
    host_mach = platform.machine().lower()
    host_isa = detect_host_isa()
    stream_src = _emit_stream_source()

    extra_flags: List[str] = []
    if host_isa == "avx2":
        extra_flags.extend(_avx2_compile_flags(compiler))
    elif host_isa == "neon":
        extra_flags.extend(_neon_compile_flags(compiler))

    with tempfile.TemporaryDirectory(prefix="bm_cpu_stream_") as td:
        tdir = Path(td)
        src_path = tdir / "stream_probe.c"
        bin_path = tdir / "stream_bin"
        src_path.write_text(stream_src, encoding="utf-8")

        c_res = subprocess.run(
            [
                compiler, "-std=c17", "-O3", "-pthread", "-Wall", "-Wextra", "-Werror",
                *extra_flags, str(src_path), "-lm", "-o", str(bin_path),
            ],
            text=True,
            capture_output=True,
        )
        if c_res.returncode != 0:
            raise RuntimeError(f"STREAM probe compile failed ({host_mach}): {c_res.stderr.strip()}")

        r_res = subprocess.run(
            [str(bin_path), str(size_mib), str(rounds), str(eff_threads)],
            text=True,
            capture_output=True,
            timeout=120,
        )
        if r_res.returncode != 0:
            raise RuntimeError(f"STREAM probe failed (rc={r_res.returncode}): {r_res.stderr.strip()}")

    payload = json.loads(r_res.stdout.strip())
    arr_bytes = float(payload["array_bytes"])
    cache_bytes = host_cache_bytes()
    read_us = [float(v) for v in payload["read_samples_us"]]
    copy_us = [float(v) for v in payload["copy_samples_us"]]
    triad_us = [float(v) for v in payload["triad_samples_us"]]

    if (
        not (len(read_us) == len(copy_us) == len(triad_us) == rounds)
        or arr_bytes != size_mib * 2**20 or payload["threads"] != eff_threads
        or not math.isfinite(arr_bytes) or arr_bytes <= 0.0
        or any((not math.isfinite(v) or v <= 0.0) for v in (*read_us, *copy_us, *triad_us))
    ):
        raise RuntimeError("CPU STREAM probe returned non-positive or non-finite timing samples")

    def _to_gbps(n_bytes: float, us_val: float) -> float:
        return (n_bytes / (us_val * 1e-6)) / 1e9

    # Peak sustained GB/s (min time across rounds) is standard McCalpin STREAM and fail-closed as roof denominator
    read_peak = _to_gbps(arr_bytes * 1.0, min(read_us))
    copy_peak = _to_gbps(arr_bytes * 2.0, min(copy_us))
    triad_peak = _to_gbps(arr_bytes * 3.0, min(triad_us))
    read_med = _to_gbps(arr_bytes * 1.0, statistics.median(read_us))
    copy_med = _to_gbps(arr_bytes * 2.0, statistics.median(copy_us))
    triad_med = _to_gbps(arr_bytes * 3.0, statistics.median(triad_us))
    if any((not math.isfinite(v) or v <= 0.0) for v in (read_peak, copy_peak, triad_peak, read_med, copy_med, triad_med)):
        raise RuntimeError("CPU STREAM probe produced non-finite or non-positive bandwidth")

    roof_candidates = (
        ("stream_read", read_peak),
        ("stream_copy", copy_peak),
        ("stream_triad", triad_peak),
    )
    empirical_roof_source, empirical_dram_roof = max(roof_candidates, key=lambda kv: kv[1])

    return {
        "ok": True,
        "threads": int(payload["threads"]),
        "size_mib": size_mib,
        "array_bytes": int(payload["array_bytes"]),
        "generated_at": generated_at(),
        "backend": "cpu",
        "validation_ok": True,
        "checksums": {"read": 5 * int(arr_bytes) // 8, "copy": 5 * int(arr_bytes) // 8,
                      "triad": 17 * int(arr_bytes) // 8},
        "cache_bytes": cache_bytes,
        "cache_assisted": cache_bytes <= 0 or arr_bytes < COLD_DRAM_THRESHOLD_BYTES or arr_bytes <= cache_bytes,
        "rounds": rounds,
        "stream_read_gbps": round(read_peak, 4),
        "stream_copy_gbps": round(copy_peak, 4),
        "stream_triad_gbps": round(triad_peak, 4),
        "empirical_dram_roof_gbps": round(empirical_dram_roof, 4),
        "empirical_roof_source": empirical_roof_source,
        "read_median_gbps": round(read_med, 4),
        "copy_median_gbps": round(copy_med, 4),
        "triad_median_gbps": round(triad_med, 4),
        "read_samples_us": read_us,
        "copy_samples_us": copy_us,
        "triad_samples_us": triad_us,
    }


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
    threads: int = 0,
    cold_pool_mib: int = 0,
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
    eff_threads = resolve_thread_count(threads)
    traffic = compute_cpu_matvec_traffic_bytes(a.quant_type, m, k)
    pool_slots = compute_cold_pool_slots(int(traffic["weight_bytes"]), cold_pool_mib)
    expected_visited_slots = min(pool_slots, max(1, rounds * 4 * iters_per_sample))
    effective_ws_bytes = (
        int(traffic["weight_bytes"]) * expected_visited_slots
        + int(traffic["activation_bytes"])
        + int(traffic["output_bytes"])
    )
    effective_ws_mib = round(effective_ws_bytes / (1024.0 * 1024.0), 4)
    cache_assisted = bool(effective_ws_bytes < COLD_DRAM_THRESHOLD_BYTES)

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
            harness_flags.extend(_avx2_compile_flags(compiler))
            core_flags.extend(["-mavx2", "-mfma"])
        elif a.isa == "neon":
            harness_flags.extend(_neon_compile_flags(compiler))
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
            "-std=c17", "-O3", "-ffp-contract=off", "-pthread", "-Wall", "-Wextra", "-Werror",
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
                    threads=eff_threads,
                    cold_pool_mib=cold_pool_mib,
                    cold_pool_slots=pool_slots,
                    cold_pool_visited_slots=expected_visited_slots,
                    effective_working_set_bytes=effective_ws_bytes,
                    effective_working_set_mib=effective_ws_mib,
                    cache_assisted=cache_assisted,
                )
            objs.append(str(obj))

        l_res = subprocess.run(
            [compiler, *objs, "-pthread", "-lm", "-o", str(bin_path)],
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
                threads=eff_threads,
                cold_pool_mib=cold_pool_mib,
                cold_pool_slots=pool_slots,
                cold_pool_visited_slots=expected_visited_slots,
                effective_working_set_bytes=effective_ws_bytes,
                effective_working_set_mib=effective_ws_mib,
                cache_assisted=cache_assisted,
            )

        r_res = subprocess.run(
            [str(bin_path), str(m), str(k), str(rounds), str(iters_per_sample), str(eff_threads), str(pool_slots)],
            text=True,
            capture_output=True,
            timeout=120,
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
                threads=eff_threads,
                cold_pool_mib=cold_pool_mib,
                cold_pool_slots=pool_slots,
                cold_pool_visited_slots=expected_visited_slots,
                effective_working_set_bytes=effective_ws_bytes,
                effective_working_set_mib=effective_ws_mib,
                cache_assisted=cache_assisted,
            )

    payload = json.loads(r_res.stdout.strip())
    run_threads = int(payload.get("threads", eff_threads))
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
    same_float_order = (
        a.simd_width == b.simd_width
        and a.accum_chains == b.accum_chains
        and (
            a.accum_chains == 1
            or (a.rows_per_iter == b.rows_per_iter and a.k_unroll == b.k_unroll)
        )
    )
    if same_float_order:
        ab_parity = (a_parity and b_parity and math.isfinite(max_ab) and max_ab == 0.0)
    else:
        ab_parity = (a_parity and b_parity and math.isfinite(max_ab_rel) and max_ab_rel <= max_rel_limit)

    flops = 2.0 * float(m) * float(k)
    total_bytes = float(traffic["total_bytes"])
    run_pool_slots = int(payload.get("cold_pool_slots", pool_slots))
    run_visited_slots = int(payload.get("cold_pool_visited_slots", min(run_pool_slots, max(1, rounds * 4 * iters_per_sample))))
    run_ws_bytes = int(payload.get("effective_working_set_bytes", effective_ws_bytes))
    run_ws_mib = round(run_ws_bytes / (1024.0 * 1024.0), 4)
    cache_bytes = host_cache_bytes()
    run_cache_assisted = cache_bytes <= 0 or run_ws_bytes < COLD_DRAM_THRESHOLD_BYTES or run_ws_bytes <= cache_bytes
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
        threads=run_threads,
        cold_pool_mib=cold_pool_mib,
        cold_pool_slots=run_pool_slots,
        cold_pool_visited_slots=run_visited_slots,
        effective_working_set_bytes=run_ws_bytes,
        effective_working_set_mib=run_ws_mib,
        cache_assisted=run_cache_assisted,
        samples_b_us=tuple((lo + hi) / 2 for lo, hi in zip(b_samples[::2], b_samples[1::2])),
        candidate_weight_bytes=int(payload["candidate_visited_slots"]) * int(traffic["weight_bytes"]),
        generated_at=generated_at(),
    )


def measure_aa_noise_floor(
    baseline: BaremetalCpuGenome,
    *,
    m: int = 512,
    k: int = 1024,
    rounds: int = 6,
    iters_per_sample: int = 10,
    threads: int = 0,
    cold_pool_mib: int = 0,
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
        threads=threads,
        cold_pool_mib=cold_pool_mib,
        cc=cc,
    )
    if not aa.ok or not aa.ab_parity_ok:
        raise RuntimeError(f"A/A noise floor calibration failed: {aa.error or 'parity mismatch'}")
    noise_floor_pct = max(abs(aa.speedup_pct), abs(aa.ci95_low_pct), abs(aa.ci95_high_pct))
    return {
        "quant_type": baseline.quant_type,
        "isa": baseline.isa,
        "threads": aa.threads,
        "cold_pool_mib": aa.cold_pool_mib,
        "cold_pool_slots": aa.cold_pool_slots,
        "cold_pool_visited_slots": aa.cold_pool_visited_slots,
        "effective_working_set_bytes": aa.effective_working_set_bytes,
        "effective_working_set_mib": aa.effective_working_set_mib,
        "cache_assisted": aa.cache_assisted,
        "baseline_id": baseline.genome_id(),
        "aa_speedup_pct": round(aa.speedup_pct, 4),
        "aa_ci95_low_pct": round(aa.ci95_low_pct, 4),
        "aa_ci95_high_pct": round(aa.ci95_high_pct, 4),
        "noise_floor_pct": round(noise_floor_pct, 4),
        "baseline_median_us": round(aa.a_median_us, 4),
        "baseline_gbps": round(aa.a_gbps, 4),
        "max_ab_diff": aa.max_ab_diff,
        "samples_us": aa.samples_b_us,
        "candidate_weight_bytes": aa.candidate_weight_bytes,
        "generated_at": aa.generated_at,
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
    threads: int = 0,
    cold_pool_mib: int = 0,
    seed: int = 42,
    cc: Optional[str] = None,
    measure_stream_roof: bool = True,
    stream_size_mib: int = 64,
    stream_rounds: int = 7,
) -> Dict[str, Any]:
    """Adaptive evolutionary search over native bare-metal CPU matvec kernels with A/A noise gating."""
    if quant_type not in VALID_QUANTS:
        raise ValueError(f"Unsupported quant_type {quant_type!r}")
    if budget < 1:
        raise ValueError("budget must be >= 1")

    eff_threads = resolve_thread_count(threads)
    base = baseline_cpu_genome(quant_type, isa=isa)
    validate_isa_for_host(base.isa)
    traffic = compute_cpu_matvec_traffic_bytes(quant_type, m, k)
    pool_slots = compute_cold_pool_slots(int(traffic["weight_bytes"]), cold_pool_mib)
    allocated_ws_bytes = (
        int(traffic["weight_bytes"]) * pool_slots
        + int(traffic["activation_bytes"])
        + int(traffic["output_bytes"])
    )
    aa_cal = measure_aa_noise_floor(
        base,
        m=m,
        k=k,
        rounds=rounds,
        iters_per_sample=iters_per_sample,
        threads=eff_threads,
        cold_pool_mib=cold_pool_mib,
        cc=cc,
    )
    noise_floor = float(aa_cal["noise_floor_pct"])

    stream_roof: Optional[Dict[str, Any]] = None
    stream_read_gbps: Optional[float] = None
    empirical_dram_roof_gbps: Optional[float] = None
    if measure_stream_roof:
        stream_roof = measure_cpu_stream_roof(
            threads=eff_threads,
            size_mib=stream_size_mib,
            rounds=stream_rounds,
            cc=cc,
        )
        stream_read_gbps = float(stream_roof["stream_read_gbps"])
        empirical_dram_roof_gbps = float(stream_roof["empirical_dram_roof_gbps"])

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
        res = evaluate_abba_pair(
            base,
            cand,
            m=m,
            k=k,
            rounds=rounds,
            iters_per_sample=iters_per_sample,
            threads=eff_threads,
            cold_pool_mib=cold_pool_mib,
            cc=cc,
        )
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

    baseline_gbps = float(aa_cal["baseline_gbps"])
    best_gbps = float(best_eval.b_gbps) if best_eval is not None else baseline_gbps
    if best_eval is not None:
        measured_ws_bytes = int(best_eval.effective_working_set_bytes)
        measured_ws_mib = float(best_eval.effective_working_set_mib)
        measured_visited_slots = int(best_eval.cold_pool_visited_slots)
        measured_cache_assisted = bool(best_eval.cache_assisted)
    else:
        measured_ws_bytes = int(aa_cal["effective_working_set_bytes"])
        measured_ws_mib = float(aa_cal["effective_working_set_mib"])
        measured_visited_slots = int(aa_cal["cold_pool_visited_slots"])
        measured_cache_assisted = bool(aa_cal["cache_assisted"])
    dram_resident_shape = bool(
        (not measured_cache_assisted) and (measured_ws_bytes >= COLD_DRAM_THRESHOLD_BYTES)
    )
    samples = best_eval.samples_b_us if best_eval else aa_cal.get("samples_us", ())
    if samples and all(math.isfinite(t) and t > 0 for t in samples):
        best_gbps = traffic["total_bytes"] / (1000 * statistics.median(samples))
    pct_stream_roof: Optional[float] = (
        round((best_gbps / empirical_dram_roof_gbps) * 100.0, 2)
        if (empirical_dram_roof_gbps is not None and empirical_dram_roof_gbps > 0.0)
        else None
    )
    calibration_status = classify_calibration_status(pct_stream_roof, measured_ws_bytes)
    candidate_weight_bytes = best_eval.candidate_weight_bytes if best_eval else aa_cal.get("candidate_weight_bytes", 0)
    cache_bytes = host_cache_bytes()
    certified_pct = None
    if (stream_roof and stream_roof.get("validation_ok") is True and stream_roof.get("rounds", 0) >= 7
            and stream_roof.get("cache_assisted") is False and dram_resident_shape
            and cache_bytes > 0 and candidate_weight_bytes > cache_bytes
            and candidate_weight_bytes >= COLD_DRAM_THRESHOLD_BYTES
            and len(samples) >= 7 and all(math.isfinite(t) and t > 0 for t in samples)):
        from ..bench_memory_roof import validate_generated_at

        try:
            validate_generated_at(stream_roof)
            validate_generated_at({"generated_at": best_eval.generated_at if best_eval else aa_cal.get("generated_at")})
        except RuntimeError:
            calibration_status = "uncalibrated_stale_evidence"
        else:
            certified_pct = traffic["total_bytes"] / (1000 * max(samples) * empirical_dram_roof_gbps) * 100
    floor_met = (certified_pct is not None and certified_pct >= ROOF_FLOOR_PCT
                 and calibration_status == "valid_dram_bound")
    goal_met = floor_met and certified_pct >= ROOF_GOAL_PCT

    return {
        "backend": "cpu",
        "generated_at": generated_at(),
        "ceiling_proven": goal_met,
        "ceiling_ci_low_pct": certified_pct,
        "candidate_weight_bytes": candidate_weight_bytes,
        "floor_met": floor_met,
        "goal_met": goal_met,
        "roof_verdict": "goal_met" if goal_met else "floor_met" if floor_met else (
            "anomaly_over_100" if calibration_status in ("roof_under_calibrated", "cache_assisted_over_100")
            else "below_floor" if certified_pct is not None else "uncalibrated"
        ),
        "quant_type": quant_type,
        "isa": base.isa,
        "host_isa": detect_host_isa(hardware=True),
        "threads": eff_threads,
        "cold_pool_mib": cold_pool_mib,
        "cold_pool_slots": pool_slots,
        "cold_pool_visited_slots": measured_visited_slots,
        "allocated_working_set_bytes": allocated_ws_bytes,
        "effective_working_set_bytes": measured_ws_bytes,
        "effective_working_set_mib": measured_ws_mib,
        "cache_assisted": measured_cache_assisted,
        "shape": {"m": m, "k": k},
        "traffic_bytes": traffic,
        "dram_resident_shape": dram_resident_shape,
        "baseline": base.canonical_dict(),
        "aa_calibration": aa_cal,
        "noise_floor_pct": noise_floor,
        "baseline_gbps": round(baseline_gbps, 4),
        "best_gbps": round(best_gbps, 4),
        "stream_roof": stream_roof,
        "stream_read_gbps": round(stream_read_gbps, 4) if stream_read_gbps is not None else None,
        "empirical_dram_roof_gbps": round(empirical_dram_roof_gbps, 4) if empirical_dram_roof_gbps is not None else None,
        "pct_stream_roof": pct_stream_roof,
        "calibration_status": calibration_status,
        "roof_floor_pct": ROOF_FLOOR_PCT,
        "roof_goal_pct": ROOF_GOAL_PCT,
        "meets_roof_floor": floor_met,
        "meets_roof_goal": goal_met,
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


evolve_baremetal_cpu = search_baremetal_cpu_kernels


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SandRunes Bare-Metal Native CPU ISA Evolve Evaluator")
    ap.add_argument("--quant", default="q4_0", choices=list(VALID_QUANTS))
    ap.add_argument("--isa", default=None, choices=list(VALID_ISAS))
    ap.add_argument("--m", type=int, default=512)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--budget", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0, help="Worker threads (0 = auto online cores)")
    ap.add_argument("--cold-pool-mib", type=int, default=0, help="Cold weight buffer rotation pool size in MiB (0 = single buffer)")
    ap.add_argument("--stream-size-mib", type=int, default=64, help="Per-array size in MiB for empirical STREAM roof probe")
    ap.add_argument("--stream-rounds", type=int, default=7, help="Measured rounds for empirical STREAM roof probe")
    ap.add_argument("--no-stream-roof", action="store_true", help="Skip empirical CPU STREAM roof probe")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    report = evolve_baremetal_cpu(
        args.quant,
        isa=args.isa,
        m=args.m,
        k=args.k,
        budget=args.budget,
        rounds=args.rounds,
        iters_per_sample=args.iters,
        threads=args.threads,
        cold_pool_mib=args.cold_pool_mib,
        seed=args.seed,
        measure_stream_roof=(not args.no_stream_roof),
        stream_size_mib=args.stream_size_mib,
        stream_rounds=args.stream_rounds,
    )
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    roof_str = (
        f" dram_roof={report['empirical_dram_roof_gbps']:.2f}GB/s pct_roof={report['pct_stream_roof']:.1f}%"
        f" cal={report['calibration_status']}"
        if (report["empirical_dram_roof_gbps"] is not None and report["pct_stream_roof"] is not None)
        else ""
    )
    print(
        f"BAREMETAL_CPU_EVOLVE quant={report['quant_type']} isa={report['isa']} threads={report['threads']} "
        f"aa_noise={report['noise_floor_pct']:.2f}% best_id={report['best_genome_id']} "
        f"best_gbps={report['best_gbps']:.2f}GB/s speedup={report['best_speedup_pct']:+.2f}% "
        f"admitted={report['winner_admitted']}{roof_str}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
