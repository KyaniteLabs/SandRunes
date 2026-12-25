#!/usr/bin/env python3
"""Native Bare-Metal CPU ISA Evolve backend for Q4_0, Q8_0, Q4_K, and Q6_K matvec micro-kernels."""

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
_ACT_LAYOUT: Dict[str, Tuple[int, int]] = {"q4_0": (32, 34), "q8_0": (32, 34), "q4_K": (256, 292), "q6_K": (256, 292)}
QUANT_LAYOUT: Dict[str, Dict[str, Any]] = {
    q: {"block_k": bk, "block_bytes": bb, "w_struct": f"struct bm_block_{q}", "x_struct": f"struct bm_block_{xq}", "ref_dot": f"bm_dot_{q}_{xq}_scalar", "quant_x": f"bm_quantize_row_{xq}"}
    for q, bk, bb, xq in (("q4_0", 32, 18, "q8_0"), ("q8_0", 32, 34, "q8_0"), ("q4_K", 256, 144, "q8_K"), ("q6_K", 256, 210, "q8_K"))
}
DEFAULT_PARITY_NMSE_LIMIT, DEFAULT_PARITY_MAX_REL_LIMIT = 1e-10, 1e-5
MAX_AUTO_THREADS, ROOF_FLOOR_PCT, ROOF_GOAL_PCT, ROOF_ANOMALY_PCT = 64, 99.0, 99.9, 100.5
COLD_DRAM_THRESHOLD_BYTES, MAX_COLD_POOL_SLOTS, MAX_COLD_POOL_MIB = 64 * 1024 * 1024, 4096, 16384
_FLAG_PROBE_CACHE: Dict[Tuple[str, str], bool] = {}


def compute_cpu_matvec_traffic_bytes(quant_type: str, m: int, k: int) -> Dict[str, int]:
    if quant_type not in VALID_QUANTS:
        raise ValueError(f"Unsupported quant_type {quant_type!r}")
    spec = QUANT_LAYOUT[quant_type]
    w_bytes = int(m) * (int(k) // int(spec["block_k"])) * int(spec["block_bytes"])
    ak, ab = _ACT_LAYOUT[quant_type]
    b_bytes, c_bytes = ((int(k) + ak - 1) // ak) * ab, int(m) * 4
    return {"weight_bytes": w_bytes, "activation_bytes": b_bytes, "output_bytes": c_bytes, "total_bytes": w_bytes + b_bytes + c_bytes}

def _host_available_ram_bytes() -> Optional[int]:
    if (meminfo := Path("/proc/meminfo")).is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:") and len(parts := line.split()) >= 2 and int(parts[1]) > 0:
                    return int(parts[1]) * 1024
        except (OSError, ValueError):
            pass
    if platform.system().lower() == "darwin":
        try:
            res = subprocess.run(["sysctl", "-n", "hw.memsize"], text=True, capture_output=True, timeout=5)
            if res.returncode == 0 and int(res.stdout.strip()) > 0:
                return int(res.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    if hasattr(os, "sysconf"):
        try:
            pages, psz = int(os.sysconf("SC_PHYS_PAGES")), int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and psz > 0:
                return pages * psz
        except (OSError, ValueError, AttributeError):
            pass
    return None

@lru_cache(maxsize=1)
def host_cache_bytes() -> int:
    caches: Dict[Tuple[str, str], int] = {}
    for index in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cache/index*"):
        try:
            if (index / "type").read_text().strip() not in ("Data", "Unified"):
                continue
            size = (index / "size").read_text().strip()
            unit = {"K": 1 << 10, "M": 1 << 20}.get(size[-1:], 1)
            caches[((index / "level").read_text(), (index / "shared_cpu_list").read_text())] = int(size[:-1] if unit > 1 else size) * unit
        except (OSError, ValueError):
            return 0
    if caches:
        return sum(caches.values())
    try:
        return max(0, int(os.sysconf("SC_LEVEL3_CACHE_SIZE")))
    except (OSError, ValueError, AttributeError):
        return 0

def generated_at() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

def compute_cold_pool_slots(weight_bytes: int, cold_pool_mib: int = 0) -> int:
    if type(weight_bytes) is not int or weight_bytes <= 0:
        raise ValueError(f"weight_bytes must be a positive int, got {weight_bytes!r}")
    if type(cold_pool_mib) is not int or not 0 <= cold_pool_mib <= MAX_COLD_POOL_MIB:
        raise ValueError(f"cold_pool_mib must be an int in [0, {MAX_COLD_POOL_MIB}], got {cold_pool_mib!r}")
    if cold_pool_mib == 0:
        return 1
    cold_bytes = cold_pool_mib * 1024 * 1024
    if (avail := _host_available_ram_bytes()) is not None and avail > 0:
        cold_bytes = min(cold_bytes, max(weight_bytes, avail // 2))
    return max(1, min(MAX_COLD_POOL_SLOTS, (cold_bytes + weight_bytes - 1) // weight_bytes))

def classify_calibration_status(pct_empirical_roof: Optional[float], effective_working_set_bytes: int, *, cold_threshold_bytes: int = COLD_DRAM_THRESHOLD_BYTES) -> str:
    if type(effective_working_set_bytes) is not int or effective_working_set_bytes < 0:
        raise ValueError(f"effective_working_set_bytes must be a non-negative int, got {effective_working_set_bytes!r}")
    if pct_empirical_roof is None:
        return "uncalibrated"
    if type(pct_empirical_roof) not in (int, float) or not math.isfinite(float(pct_empirical_roof)):
        raise ValueError(f"pct_empirical_roof must be finite float or None, got {pct_empirical_roof!r}")
    pct = float(pct_empirical_roof)
    if effective_working_set_bytes >= cold_threshold_bytes and pct > ROOF_ANOMALY_PCT:
        return "roof_under_calibrated"
    return "cache_assisted_over_100" if (effective_working_set_bytes < cold_threshold_bytes and pct > 100.0) else "valid_dram_bound"

def resolve_thread_count(threads: int = 0) -> int:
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
    return max(1, min(int(detected or os.cpu_count() or 1), MAX_AUTO_THREADS))

def _compiler_supports_flag(compiler: str, flag: str) -> bool:
    if (key := (compiler, flag)) not in _FLAG_PROBE_CACHE:
        try:
            res = subprocess.run([compiler, flag, "-x", "c", "-fsyntax-only", "-"], input="int bm_flag_probe(void) { return 0; }\n", text=True, capture_output=True, timeout=20)
            _FLAG_PROBE_CACHE[key] = res.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _FLAG_PROBE_CACHE[key] = False
    return _FLAG_PROBE_CACHE[key]

def _host_cpu_features(*, host_system: Optional[str] = None, cpuinfo_text: Optional[str] = None) -> set[str]:
    tokens: set[str] = set()
    if cpuinfo_text is not None:
        matched = False
        for line in cpuinfo_text.splitlines():
            if (low := line.lower()).startswith(("flags", "features")) and ":" in low:
                matched = True
                tokens.update(low.split(":", 1)[1].split())
        if not matched:
            tokens.update(cpuinfo_text.lower().split())
        return tokens
    sys_name = (host_system if host_system is not None else platform.system()).lower()
    if sys_name == "linux" and Path("/proc/cpuinfo").is_file():
        return _host_cpu_features(host_system="linux", cpuinfo_text=Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore"))
    if sys_name == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"], text=True, capture_output=True, timeout=5)
            if out.returncode == 0:
                tokens.update(out.stdout.lower().split())
        except OSError:
            pass
    return tokens

def _neon_compile_flags(compiler: str, *, host_system: Optional[str] = None, host_machine: Optional[str] = None, cpuinfo_text: Optional[str] = None) -> List[str]:
    sys_name = (host_system if host_system is not None else platform.system()).lower()
    mach = (host_machine if host_machine is not None else platform.machine()).lower()
    if mach not in ("aarch64", "arm64"):
        return []
    is_mock = any(x is not None for x in (host_system, host_machine, cpuinfo_text))
    if sys_name == "darwin":
        cands = ["-mcpu=apple-m1", "-march=armv8.2-a+dotprod+fp16"]
    else:
        feats = _host_cpu_features(host_system=sys_name, cpuinfo_text=cpuinfo_text)
        dp, fp16 = "asimddp" in feats, "asimdhp" in feats
        cands = ["-march=armv8.2-a+dotprod+fp16", "-march=armv8.2-a+dotprod"] if (dp and fp16) else (["-march=armv8.2-a+dotprod"] if dp else (["-march=armv8.2-a+fp16"] if fp16 else []))
    return ([cands[0]] if is_mock else next(([f] for f in cands if _compiler_supports_flag(compiler, f)), [])) if cands else []

def _avx2_compile_flags(compiler: str, *, host_system: Optional[str] = None, host_machine: Optional[str] = None, cpuinfo_text: Optional[str] = None) -> List[str]:
    flags = ["-mavx2", "-mfma"]
    if (host_machine if host_machine is not None else platform.machine()).lower() not in ("x86_64", "amd64"):
        return flags
    is_mock = any(x is not None for x in (host_system, host_machine, cpuinfo_text))
    feats = _host_cpu_features(host_system=host_system, cpuinfo_text=cpuinfo_text)
    return flags + [fl for ft, fl in (("f16c", "-mf16c"), ("avx_vnni", "-mavxvnni")) if ft in feats and (is_mock or _compiler_supports_flag(compiler, fl))]

def _betacf(a: float, b: float, x: float) -> float:
    fpmin, qab, qap, qam = 1.0e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 / (1.0 - qab * x / qap if abs(1.0 - qab * x / qap) >= fpmin else fpmin)
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 / (v if abs(v := 1.0 + aa * d) >= fpmin else fpmin)
            c = v if abs(v := 1.0 + aa / c) >= fpmin else fpmin
            h *= (delta := d * c)
        if abs(delta - 1.0) < 3.0e-14:
            break
    return h

def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1.0) / (a + b + 2.0) else 1.0 - bt * _betacf(b, a, 1.0 - x) / b

def _student_t_975(df: int) -> float:
    if df < 1:
        raise ValueError("degrees of freedom must be >= 1")
    lo, hi, a = 1.95, 13.0, 0.5 * float(df)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _reg_inc_beta(a, 0.5, float(df) / (float(df) + mid * mid)) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def validate_isa_for_host(isa: str, *, host_machine: Optional[str] = None, host_isa: Optional[str] = None) -> None:
    if isa not in VALID_ISAS:
        raise ValueError(f"Unsupported isa {isa!r}; expected one of {VALID_ISAS}")
    if isa == "scalar":
        return
    mach = (host_machine if host_machine is not None else platform.machine()).lower()
    if isa == "neon":
        if mach not in ("aarch64", "arm64"):
            raise ValueError(f"ISA 'neon' requires an aarch64/arm64 host (current host: {mach!r})")
        return
    if mach not in ("x86_64", "amd64"):
        raise ValueError(f"ISA 'avx2' requires an x86_64 host (current host: {mach!r})")
    detected = host_isa if host_isa is not None else (detect_host_isa() if host_machine is None else "avx2")
    if detected != "avx2":
        raise ValueError(f"ISA 'avx2' requires AVX2+FMA CPU support (detected host ISA: {detected!r})")

def _scalar_no_vec_flags(compiler: str) -> List[str]:
    is_clang = "clang" in Path(compiler).name.lower()
    if not is_clang:
        try:
            ver = subprocess.run([compiler, "--version"], text=True, capture_output=True, timeout=5)
            is_clang = "clang" in (ver.stdout + ver.stderr).lower()
        except OSError:
            is_clang = False
    return ["-fno-tree-vectorize", "-fno-slp-vectorize" if is_clang else "-fno-tree-slp-vectorize"]

def _host_support_sources(isa: str, host_machine: str) -> List[Tuple[Path, List[str]]]:
    del isa
    mach = host_machine.lower()
    if mach in ("x86_64", "amd64"):
        return [(_BM_ROOT / "kernels" / "x86_64" / "avx2.c", ["-mavx2", "-mfma"])]
    return [(_BM_ROOT / "arch" / "aarch64" / "simd_neon.c", [])] if mach in ("aarch64", "arm64") else []

def detect_host_isa(*, hardware: bool = False) -> str:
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
    for cand in ("clang", "gcc", "cc"):
        if found := shutil.which(cand):
            return found
    raise RuntimeError("No C compiler (clang/gcc/cc) found on PATH for baremetal_cpu_eval")


@dataclass(frozen=True)
class BaremetalCpuGenome:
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
        for name, val, allowed in (("rows_per_iter", self.rows_per_iter, VALID_ROWS_PER_ITER), ("k_unroll", self.k_unroll, VALID_K_UNROLL), ("prefetch_dist", self.prefetch_dist, VALID_PREFETCH_DIST), ("simd_width", self.simd_width, VALID_SIMD_WIDTH), ("accum_chains", self.accum_chains, VALID_ACCUM_CHAINS)):
            if type(val) is not int or val not in allowed:
                raise ValueError(f"Invalid {name} {val!r}; expected {allowed}")
        if self.isa != "avx2" and self.simd_width != 128:
            raise ValueError(f"simd_width={self.simd_width} requires isa='avx2', got isa={self.isa!r}")

    def canonical_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def genome_id(self) -> str:
        return hashlib.sha256(json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]

    def mutate_axis(self, rng: random.Random, axis: Optional[str] = None) -> Tuple["BaremetalCpuGenome", str]:
        d = self.canonical_dict()
        choices = {"rows_per_iter": VALID_ROWS_PER_ITER, "k_unroll": VALID_K_UNROLL, "prefetch_dist": VALID_PREFETCH_DIST, "simd_width": VALID_SIMD_WIDTH if self.isa == "avx2" else (128,), "accum_chains": VALID_ACCUM_CHAINS}
        keys = [k for k, vals in choices.items() if len(vals) > 1]
        key = axis if axis in keys else rng.choice(keys)
        d[key] = rng.choice([v for v in choices[key] if v != d[key]])
        return BaremetalCpuGenome(**d), key

    def mutate(self, rng: random.Random) -> "BaremetalCpuGenome":
        return self.mutate_axis(rng)[0]


@dataclass(frozen=True)
class CpuAbbaResult:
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
    return BaremetalCpuGenome(quant_type=quant_type, isa=sel_isa, simd_width=256 if sel_isa == "avx2" else 128)

def seed_cpu_genomes(quant_type: str, isa: Optional[str] = None) -> List[BaremetalCpuGenome]:
    sel_isa = isa if isa is not None else detect_host_isa()
    w = 256 if sel_isa == "avx2" else 128
    cfgs = [(1, 1, 0, w), (2, 2, 1, w), (4, 2, 2, w), (4, 4, 2, w), (8, 2, 2, w), (2, 4, 4, w), *([(4, 2, 1, 128)] if sel_isa == "avx2" else [])]
    seen: set[str] = set()
    return [g for r, ku, pf, sw in cfgs if (g := BaremetalCpuGenome(quant_type, sel_isa, r, ku, pf, sw)).genome_id() not in seen and not seen.add(g.genome_id())]


_Q4K_PRE = (
    "    uint8_t sc[8], mn[8]; int32_t sum_min = 0;\n"
    "    for (uint32_t j = 0; j < 8u; ++j) ev_get_scale_min_k4(j, wb->scales, &sc[j], &mn[j]);\n"
    "    for (uint32_t j = 0; j < BM_QK_K / 16u; ++j) sum_min += (int32_t)xb->bsums[j] * (int32_t)mn[j / 2u];\n"
    "    const uint8_t * q4 = wb->qs; const int8_t * q8 = xb->qs;\n"
)
_Q6K_PRE = (
    "    const uint8_t * ql = wb->ql, * qh = wb->qh; const int8_t * sc = wb->scales, * q8 = xb->qs;\n"
    "    int32_t sc_bsum = 0; for (uint32_t j = 0; j < 16u; ++j) sc_bsum += (int32_t)sc[j] * (int32_t)xb->bsums[j];\n"
)

_BLOCK_DOT_BODIES: Dict[Tuple[str, str], str] = {
    ("scalar", "q4_0"): "    int32_t sumi = 0;\n    for (uint32_t j = 0; j < 16u; ++j) sumi += ((int32_t)(wb->qs[j] & 0x0Fu) - 8) * (int32_t)xb->qs[j] + ((int32_t)(wb->qs[j] >> 4) - 8) * (int32_t)xb->qs[j + 16u];\n    return ((float)sumi * ev_fp16_to_f32(wb->d)) * ev_fp16_to_f32(xb->d);",
    ("scalar", "q8_0"): "    int32_t sumi = 0; for (uint32_t j = 0; j < BM_QK_32; ++j) sumi += (int32_t)wb->qs[j] * (int32_t)xb->qs[j];\n    return (float)sumi * (ev_fp16_to_f32(wb->d) * ev_fp16_to_f32(xb->d));",
    ("scalar", "q4_K"): _Q4K_PRE + "    int32_t sum_q = 0;\n    for (uint32_t g = 0; g < 4u; ++g, q4 += 32u, q8 += 64u) {\n        int32_t sl = 0, sh = 0;\n        for (uint32_t l = 0; l < 32u; ++l) { sl += (int32_t)(q4[l] & 0x0Fu) * (int32_t)q8[l]; sh += (int32_t)(q4[l] >> 4) * (int32_t)q8[32u + l]; }\n        sum_q += (int32_t)sc[g * 2u] * sl + (int32_t)sc[g * 2u + 1u] * sh;\n    }\n    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)sum_q - (ev_fp16_to_f32(wb->dmin) * xb->d) * (float)sum_min;",
    ("scalar", "q6_K"): "    const uint8_t * ql = wb->ql, * qh = wb->qh; const int8_t * sc = wb->scales, * q8 = xb->qs; int32_t bsum = 0;\n    for (uint32_t h = 0; h < 2u; ++h, ql += 64u, qh += 32u, sc += 8u, q8 += 128u) {\n        int32_t s[8] = {0};\n        for (uint32_t l = 0; l < 32u; ++l) {\n            const uint32_t is = l / 16u;\n            s[is + 0u] += ((int32_t)((ql[l] & 0x0Fu) | ((qh[l] & 0x03u) << 4)) - 32) * (int32_t)q8[l];\n            s[is + 2u] += ((int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 0x03u) << 4)) - 32) * (int32_t)q8[l + 32u];\n            s[is + 4u] += ((int32_t)((ql[l] >> 4) | (((qh[l] >> 4) & 0x03u) << 4)) - 32) * (int32_t)q8[l + 64u];\n            s[is + 6u] += ((int32_t)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 0x03u) << 4)) - 32) * (int32_t)q8[l + 96u];\n        }\n        for (uint32_t j = 0; j < 8u; ++j) bsum += (int32_t)sc[j] * s[j];\n    }\n    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)bsum;",
    ("avx2_256", "q4_0"): "    const __m128i m4 = _mm_set1_epi8(0x0F), r = _mm_loadu_si128((const __m128i *)wb->qs);\n    const __m256i qu = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r, m4)), _mm_and_si128(_mm_srli_epi16(r, 4), m4), 1), qy = _mm256_loadu_si256((const __m256i *)xb->qs);\n    return ((float)(ev_hsum_v8i32(ev_dot32_u8_s8(qu, qy)) - ev_hsum_v8i32(ev_dot32_u8_s8(_mm256_set1_epi8(8), qy))) * ev_fp16_to_f32(wb->d)) * ev_fp16_to_f32(xb->d);",
    ("avx2_256", "q8_0"): "    return (float)ev_hsum_v8i32(ev_dot32_s8_s8(_mm256_loadu_si256((const __m256i *)wb->qs), _mm256_loadu_si256((const __m256i *)xb->qs))) * (ev_fp16_to_f32(wb->d) * ev_fp16_to_f32(xb->d));",
    ("avx2_256", "q4_K"): _Q4K_PRE + "    const __m256i m4 = _mm256_set1_epi8(0x0F); __m256i acc = _mm256_setzero_si256();\n    for (uint32_t g = 0; g < 4u; ++g, q4 += 32u, q8 += 64u) {\n        const __m256i r = _mm256_loadu_si256((const __m256i *)q4);\n        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(r, m4), _mm256_loadu_si256((const __m256i *)q8)), _mm256_set1_epi16((int16_t)sc[g * 2u])));\n        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(r, 4), m4), _mm256_loadu_si256((const __m256i *)(q8 + 32u))), _mm256_set1_epi16((int16_t)sc[g * 2u + 1u])));\n    }\n    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)ev_hsum_v8i32(acc) - (ev_fp16_to_f32(wb->dmin) * xb->d) * (float)sum_min;",
    ("avx2_256", "q6_K"): _Q6K_PRE + "    const __m256i m4 = _mm256_set1_epi8(0x0F), m2 = _mm256_set1_epi8(0x03); __m256i acc = _mm256_setzero_si256();\n    for (uint32_t h = 0; h < 2u; ++h, ql += 64u, qh += 32u, sc += 8u, q8 += 128u) {\n        const __m256i l[2] = {_mm256_loadu_si256((const __m256i *)ql), _mm256_loadu_si256((const __m256i *)(ql + 32u))}, hv = _mm256_loadu_si256((const __m256i *)qh);\n        for (uint32_t p = 0; p < 4u; ++p) {\n            const __m256i lo = p < 2u ? _mm256_and_si256(l[p], m4) : _mm256_and_si256(_mm256_srli_epi16(l[p - 2u], 4), m4);\n            const __m256i hi = _mm256_slli_epi16(_mm256_and_si256(p == 0u ? hv : (p == 1u ? _mm256_srli_epi16(hv, 2) : (p == 2u ? _mm256_srli_epi16(hv, 4) : _mm256_srli_epi16(hv, 6))), m2), 4);\n            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(lo, hi), _mm256_loadu_si256((const __m256i *)(q8 + p * 32u))), _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((int16_t)sc[p * 2u])), _mm_set1_epi16((int16_t)sc[p * 2u + 1u]), 1)));\n        }\n    }\n    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)(ev_hsum_v8i32(acc) - 32 * sc_bsum);",
    ("avx2_128", "q4_0"): "    const __m128i m4 = _mm_set1_epi8(0x0F), s8 = _mm_set1_epi8(8), r = _mm_loadu_si128((const __m128i *)wb->qs);\n    return ((float)ev_hsum_v4i32(_mm_add_epi32(ev_dot16_s8_s8(_mm_sub_epi8(_mm_and_si128(r, m4), s8), _mm_loadu_si128((const __m128i *)xb->qs)), ev_dot16_s8_s8(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(r, 4), m4), s8), _mm_loadu_si128((const __m128i *)(xb->qs + 16u))))) * ev_fp16_to_f32(wb->d)) * ev_fp16_to_f32(xb->d);",
    ("avx2_128", "q8_0"): "    return (float)ev_hsum_v4i32(_mm_add_epi32(ev_dot16_s8_s8(_mm_loadu_si128((const __m128i *)wb->qs), _mm_loadu_si128((const __m128i *)xb->qs)), ev_dot16_s8_s8(_mm_loadu_si128((const __m128i *)(wb->qs + 16u)), _mm_loadu_si128((const __m128i *)(xb->qs + 16u))))) * (ev_fp16_to_f32(wb->d) * ev_fp16_to_f32(xb->d));",
    ("avx2_128", "q4_K"): _Q4K_PRE + "    const __m128i m4 = _mm_set1_epi8(0x0F); __m128i acc = _mm_setzero_si128();\n    for (uint32_t g = 0; g < 4u; ++g, q4 += 32u, q8 += 64u) {\n        const __m128i vs0 = _mm_set1_epi16((int16_t)sc[g * 2u]), vs1 = _mm_set1_epi16((int16_t)sc[g * 2u + 1u]);\n        for (uint32_t l = 0; l < 32u; l += 16u) {\n            const __m128i r = _mm_loadu_si128((const __m128i *)(q4 + l));\n            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(r, m4), _mm_loadu_si128((const __m128i *)(q8 + l))), vs0));\n            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(r, 4), m4), _mm_loadu_si128((const __m128i *)(q8 + 32u + l))), vs1));\n        }\n    }\n    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)ev_hsum_v4i32(acc) - (ev_fp16_to_f32(wb->dmin) * xb->d) * (float)sum_min;",
    ("avx2_128", "q6_K"): _Q6K_PRE + "    const __m128i m4 = _mm_set1_epi8(0x0F), m2 = _mm_set1_epi8(0x03); __m128i acc = _mm_setzero_si128();\n    for (uint32_t h = 0; h < 2u; ++h, ql += 64u, qh += 32u, sc += 8u, q8 += 128u) {\n        for (uint32_t is = 0; is < 2u; ++is) {\n            const uint32_t off = is * 16u;\n            const __m128i l[2] = {_mm_loadu_si128((const __m128i *)(ql + off)), _mm_loadu_si128((const __m128i *)(ql + 32u + off))}, hv = _mm_loadu_si128((const __m128i *)(qh + off));\n            for (uint32_t p = 0; p < 4u; ++p) {\n                const __m128i lo = p < 2u ? _mm_and_si128(l[p], m4) : _mm_and_si128(_mm_srli_epi16(l[p - 2u], 4), m4);\n                const __m128i hi = _mm_slli_epi16(_mm_and_si128(p == 0u ? hv : (p == 1u ? _mm_srli_epi16(hv, 2) : (p == 2u ? _mm_srli_epi16(hv, 4) : _mm_srli_epi16(hv, 6))), m2), 4);\n                acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(_mm_or_si128(lo, hi), _mm_loadu_si128((const __m128i *)(q8 + p * 32u + off))), _mm_set1_epi16((int16_t)sc[is + p * 2u])));\n            }\n        }\n    }\n    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)(ev_hsum_v4i32(acc) - 32 * sc_bsum);",
    ("neon", "q4_0"): "    const uint8x16_t m4 = vdupq_n_u8(0x0Fu), r = vld1q_u8(wb->qs); const int8x16_t s8 = vdupq_n_s8(8);\n    int32x4_t dot = ev_neon_dot16_s8(ev_neon_dot16_s8(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r, m4)), s8), vld1q_s8(xb->qs)), vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r, 4)), s8), vld1q_s8(xb->qs + 16u));\n    return ((float)ev_neon_hsum_s32(dot) * ev_fp16_to_f32(wb->d)) * ev_fp16_to_f32(xb->d);",
    ("neon", "q8_0"): "    int32x4_t dot = ev_neon_dot16_s8(ev_neon_dot16_s8(vdupq_n_s32(0), vld1q_s8(wb->qs), vld1q_s8(xb->qs)), vld1q_s8(wb->qs + 16u), vld1q_s8(xb->qs + 16u));\n    return (float)ev_neon_hsum_s32(dot) * (ev_fp16_to_f32(wb->d) * ev_fp16_to_f32(xb->d));",
    ("neon", "q4_K"): _Q4K_PRE + "    const uint8x16_t m4 = vdupq_n_u8(0x0Fu); const int32x4_t z0 = vdupq_n_s32(0); int32x4_t acc = z0;\n    for (uint32_t g = 0; g < 4u; ++g, q4 += 32u, q8 += 64u) {\n        const uint8x16_t r0 = vld1q_u8(q4), r1 = vld1q_u8(q4 + 16u);\n        int32x4_t sl = ev_neon_dot16_s8(ev_neon_dot16_s8(z0, vreinterpretq_s8_u8(vandq_u8(r0, m4)), vld1q_s8(q8)), vreinterpretq_s8_u8(vandq_u8(r1, m4)), vld1q_s8(q8 + 16u));\n        int32x4_t sh = ev_neon_dot16_s8(ev_neon_dot16_s8(z0, vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), vld1q_s8(q8 + 32u)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), vld1q_s8(q8 + 48u));\n        acc = vmlaq_n_s32(vmlaq_n_s32(acc, sl, (int32_t)sc[g * 2u]), sh, (int32_t)sc[g * 2u + 1u]);\n    }\n    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)ev_neon_hsum_s32(acc) - (ev_fp16_to_f32(wb->dmin) * xb->d) * (float)sum_min;",
    ("neon", "q6_K"): "    const uint8x16_t m4 = vdupq_n_u8(0x0Fu), m2 = vdupq_n_u8(0x03u); const int8x16_t o32 = vdupq_n_s8(32); const int32x4_t z0 = vdupq_n_s32(0);\n    const uint8_t * ql = wb->ql, * qh = wb->qh; const int8_t * sc = wb->scales, * q8 = xb->qs; int32x4_t acc = z0;\n    for (uint32_t h = 0; h < 2u; ++h, ql += 64u, qh += 32u, sc += 8u, q8 += 128u) {\n        for (uint32_t is = 0; is < 2u; ++is) {\n            const uint32_t off = is * 16u;\n            const uint8x16_t l0 = vld1q_u8(ql + off), l1 = vld1q_u8(ql + 32u + off), hv = vld1q_u8(qh + off);\n            const int8x16_t qv[4] = {\n                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(hv, m2), 4))), o32),\n                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 2), m2), 4))), o32),\n                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 4), m2), 4))), o32),\n                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(hv, 6), 4))), o32),\n            };\n            for (uint32_t p = 0; p < 4u; ++p) acc = vmlaq_n_s32(acc, ev_neon_dot16_s8(z0, qv[p], vld1q_s8(q8 + p * 32u + off)), (int32_t)sc[is + p * 2u]);\n        }\n    }\n    return (ev_fp16_to_f32(wb->d) * xb->d) * (float)ev_neon_hsum_s32(acc);",
}


def _block_dot_helper_c(quant_type: str, isa: str, simd_width: int, tag: str) -> str:
    spec = QUANT_LAYOUT[quant_type]
    body = _BLOCK_DOT_BODIES[(f"avx2_{simd_width}" if isa == "avx2" else isa, quant_type)]
    return f"\nstatic inline float bm_ev_blk_{tag}(const {spec['w_struct']} * wb, const {spec['x_struct']} * xb) {{\n{body}\n}}\n"

def emit_c_kernel(genome: BaremetalCpuGenome, fn_name: str) -> str:
    spec = QUANT_LAYOUT[genome.quant_type]
    w_t, x_t, blk_k = spec["w_struct"], spec["x_struct"], spec["block_k"]
    r_tile, pf, chains = genome.rows_per_iter, genome.prefetch_dist, genome.accum_chains
    step = max(genome.k_unroll, chains)
    row_ptrs = "\n".join(f"        const {w_t} * w{ri} = w_base + (size_t)(r + {ri}u) * nb;" for ri in range(r_tile))
    acc_decls = "\n".join(f"        float acc{ri}{'' if chains == 1 else f'_{ci}'} = 0.0f;" for ri in range(r_tile) for ci in range(chains))
    pf_blk = (f"            if (ib + {pf}u < nb) {{ " + " ".join(f"__builtin_prefetch(&w{ri}[ib + {pf}u], 0, 1);" for ri in range(r_tile)) + f" __builtin_prefetch(&x_q[ib + {pf}u], 0, 3); }}\n") if pf > 0 else ""
    unroll = "\n".join(
        f"            const {x_t} * xu{u} = &x_q[ib + {u}u];\n" + "\n".join(f"            acc{ri}{'' if chains == 1 else f'_{u % chains}'} += bm_ev_blk_{fn_name}(&w{ri}[ib + {u}u], xu{u});" for ri in range(r_tile))
        for u in range(step)
    )
    rem = "\n".join(f"            acc{ri}{'' if chains == 1 else '_0'} += bm_ev_blk_{fn_name}(&w{ri}[ib], &x_q[ib]);" for ri in range(r_tile))
    stores = "\n".join(f"        y[r + {ri}u] = " + (f"acc{ri}" if chains == 1 else " + ".join(f"acc{ri}_{ci}" for ci in range(chains))) + ";" for ri in range(r_tile))
    vzero = "    _mm256_zeroupper();\n" if (genome.isa == "avx2" and genome.simd_width == 256) else ""
    return f"""{_block_dot_helper_c(genome.quant_type, genome.isa, genome.simd_width, fn_name)}
static void {fn_name}_range(const void * w_void, const void * x_void, float * y, uint32_t r_lo, uint32_t r_hi, uint32_t k) {{
    const {w_t} * w_base = (const {w_t} *)w_void; const {x_t} * x_q = (const {x_t} *)x_void; const uint32_t nb = k / {blk_k}u; uint32_t r = r_lo;
    for (; r + {r_tile}u <= r_hi; r += {r_tile}u) {{
{row_ptrs}
{acc_decls}
        uint32_t ib = 0u;
        for (; ib + {step}u <= nb; ib += {step}u) {{\n{pf_blk}{unroll}\n        }}
        for (; ib < nb; ++ib) {{\n{rem}\n        }}
{stores}
    }}
    for (; r < r_hi; ++r) {{ const {w_t} * wr = w_base + (size_t)r * nb; float acc = 0.0f; for (uint32_t ib = 0u; ib < nb; ++ib) acc += bm_ev_blk_{fn_name}(&wr[ib], &x_q[ib]); y[r] = acc; }}
{vzero}}}
static void {fn_name}(const void * w_void, const void * x_void, float * y, uint32_t m, uint32_t k) {{ {fn_name}_range(w_void, x_void, y, 0u, m, k); }}
"""

def _portable_barrier_c() -> str:
    return """
typedef struct { atomic_uint arrived, epoch; uint32_t count; } bm_barrier_t;
static inline void bm_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" : : : "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" : : : "memory");
#else
    __asm__ __volatile__("" : : : "memory");
#endif
}
static inline void bm_barrier_init(bm_barrier_t * b, uint32_t c) { atomic_init(&b->arrived, 0u); atomic_init(&b->epoch, 0u); b->count = c; }
static inline void bm_barrier_wait(bm_barrier_t * b) {
    const uint32_t ep = atomic_load_explicit(&b->epoch, memory_order_relaxed);
    if (atomic_fetch_add_explicit(&b->arrived, 1u, memory_order_acq_rel) + 1u == b->count) { atomic_store_explicit(&b->arrived, 0u, memory_order_relaxed); atomic_store_explicit(&b->epoch, ep + 1u, memory_order_release); return; }
    for (uint32_t s = 0u; atomic_load_explicit(&b->epoch, memory_order_acquire) == ep; ) { if (++s < 4096u) bm_cpu_relax(); else sched_yield(); }
}
static double now_us(void) {
    struct timespec ts;
#ifdef CLOCK_MONOTONIC_RAW
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static void print_arr(const char * key, const double * arr, uint32_t n) { printf("%s[", key); for (uint32_t i = 0u; i < n; ++i) printf("%s%.6f", i ? "," : "", arr[i]); printf("]"); }
static inline void bm_slice(size_t total, size_t gran, uint32_t nt, uint32_t tid, size_t * lo, size_t * hi) {
    const size_t nc = (total + gran - 1u) / gran, bc = nc / nt, rc = nc % nt, cl = (size_t)tid * bc + ((size_t)tid < rc ? (size_t)tid : rc), ch = cl + bc + ((size_t)tid < rc ? 1u : 0u);
    *lo = cl * gran > total ? total : cl * gran; *hi = ch * gran > total ? total : ch * gran;
}
typedef void (*bm_work_fn)(void *, uint32_t);
typedef struct bm_wpool bm_wpool_t;
typedef struct { bm_wpool_t * p; uint32_t tid; } bm_warg_t;
struct bm_wpool { uint32_t nt; pthread_t * th; bm_warg_t * args; bm_barrier_t b_start, b_done; bm_work_fn fn; void * ctx; int stop; };
static void * bm_wmain(void * av) {
    bm_warg_t * a = (bm_warg_t *)av; bm_wpool_t * p = a->p;
    for (;;) { bm_barrier_wait(&p->b_start); if (p->stop) return NULL; bm_work_fn fn = p->fn; void * ctx = p->ctx; fn(ctx, a->tid); bm_barrier_wait(&p->b_done); }
}
static int bm_wpool_init(bm_wpool_t * p, uint32_t nt) {
    *p = (bm_wpool_t){ .nt = nt > 0u ? nt : 1u };
    if (p->nt <= 1u) return 0;
    bm_barrier_init(&p->b_start, p->nt); bm_barrier_init(&p->b_done, p->nt);
    p->th = (pthread_t *)calloc(p->nt - 1u, sizeof(pthread_t)); p->args = (bm_warg_t *)calloc(p->nt - 1u, sizeof(bm_warg_t));
    if (!p->th || !p->args) { free(p->th); free(p->args); p->th = NULL; p->args = NULL; return -1; }
    for (uint32_t i = 0u; i + 1u < p->nt; ++i) { p->args[i] = (bm_warg_t){ p, i + 1u }; if (pthread_create(&p->th[i], NULL, bm_wmain, &p->args[i]) != 0) { p->nt = i + 1u; return -1; } }
    return 0;
}
static void bm_wpool_destroy(bm_wpool_t * p) {
    if (p->nt <= 1u || !p->th) return;
    p->stop = 1; bm_barrier_wait(&p->b_start);
    for (uint32_t i = 0u; i + 1u < p->nt; ++i) pthread_join(p->th[i], NULL);
    free(p->th); free(p->args); p->th = NULL; p->args = NULL;
}
static void bm_wpool_run(bm_wpool_t * p, bm_work_fn fn, void * ctx) {
    if (p->nt <= 1u) { fn(ctx, 0u); return; }
    p->fn = fn; p->ctx = ctx; p->stop = 0; bm_barrier_wait(&p->b_start); fn(ctx, 0u); bm_barrier_wait(&p->b_done);
}
"""


_WEIGHT_INIT_BODIES: Dict[str, str] = {
    "q4_0": "uint32_t h = r * 1664525u + ib * 1013904223u + 0x12345u; row[ib].d = bm_f32_to_fp16(0.05f + 0.01f * (float)(h & 7u)); fill_u8(row[ib].qs, 16u, &h);",
    "q8_0": "uint32_t h = r * 1664525u + ib * 1013904223u + 0x54321u; row[ib].d = bm_f32_to_fp16(0.03f + 0.005f * (float)(h & 7u)); for (uint32_t j = 0; j < 32u; ++j) { h = h * 1664525u + 1013904223u; row[ib].qs[j] = (int8_t)((int32_t)(h >> 24) - 128); }",
    "q4_K": "uint32_t h = r * 1664525u + ib * 1013904223u + 0x99887u; row[ib].d = bm_f32_to_fp16(0.04f + 0.005f * (float)(h & 7u)); row[ib].dmin = bm_f32_to_fp16(0.02f + 0.003f * (float)((h >> 4) & 7u)); fill_u8(row[ib].scales, BM_K_SCALE_SIZE, &h); fill_u8(row[ib].qs, 128u, &h);",
    "q6_K": "uint32_t h = r * 1664525u + ib * 1013904223u + 0x77665u; row[ib].d = bm_f32_to_fp16(0.03f + 0.004f * (float)(h & 7u)); fill_u8(row[ib].ql, 128u, &h); fill_u8(row[ib].qh, 64u, &h); for (uint32_t j = 0; j < 16u; ++j) { h = h * 1664525u + 1013904223u; row[ib].scales[j] = (int8_t)((int32_t)((h >> 24) % 61u) - 30); }",
}


def _emit_harness_source(a: BaremetalCpuGenome, b: BaremetalCpuGenome) -> str:
    spec = QUANT_LAYOUT[a.quant_type]
    w_t, x_t, blk_k = spec["w_struct"], spec["x_struct"], spec["block_k"]
    u_avx = a.isa == "avx2" or b.isa == "avx2"
    u_a256 = (a.isa == "avx2" and a.simd_width == 256) or (b.isa == "avx2" and b.simd_width == 256)
    u_a128 = (a.isa == "avx2" and a.simd_width == 128) or (b.isa == "avx2" and b.simd_width == 128)
    u_neon = a.isa == "neon" or b.isa == "neon"
    extra_inc = ("#include <immintrin.h>\n" if u_avx else "") + ("#include <arm_neon.h>\n" if u_neon else "")
    fp_pre, fp_post = (
        ("#if defined(__F16C__)\n    return _cvtsh_ss(h);\n#else\n", "\n#endif") if u_avx
        else (("#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)\n    uint16x4_t vh = vdup_n_u16(h); return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vh)), 0);\n#else\n", "\n#endif") if u_neon else ("", ""))
    )
    helpers = [f"""static inline __attribute__((unused)) float ev_fp16_to_f32(uint16_t h) {{
{fp_pre}    const uint32_t w = (uint32_t)h << 16, sign = w & 0x80000000u, tw = w + w, sb = 0x07800000u, nb = (tw >> 4) + (0xE0u << 23), db = (tw >> 17) | (126u << 23);
    float es = 0, nf = 0, df = 0, of = 0; bm_memcpy(&es, &sb, 4u); bm_memcpy(&nf, &nb, 4u); bm_memcpy(&df, &db, 4u);
    const float val = tw < (1u << 27) ? (df - 0.5f) : (nf * es); uint32_t ob = 0; bm_memcpy(&ob, &val, 4u); ob |= sign; bm_memcpy(&of, &ob, 4u); return of;{fp_post}
}}"""]
    if a.quant_type == "q4_K":
        helpers.append("static inline void ev_get_scale_min_k4(uint32_t j, const uint8_t q[BM_K_SCALE_SIZE], uint8_t * d, uint8_t * m) { if (j < 4u) { *d = (uint8_t)(q[j] & 63u); *m = (uint8_t)(q[j + 4u] & 63u); } else { *d = (uint8_t)((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4)); *m = (uint8_t)((q[j + 4u] >> 4) | ((q[j] >> 6) << 4)); } }")
    if u_avx:
        helpers.append("static inline __attribute__((unused)) int32_t ev_hsum_v4i32(__m128i s4) { __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2))); return _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(0, 1, 0, 1)))); }")
    if u_a128 and a.quant_type in ("q4_0", "q8_0"):
        helpers.append("static inline __attribute__((unused)) __m128i ev_dot16_s8_s8(__m128i qx, __m128i qy) { __m128i ax = _mm_sign_epi8(qx, qx), sy = _mm_sign_epi8(qy, qx);\n#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))\n    return _mm_dpbusd_epi32(_mm_setzero_si128(), ax, sy);\n#else\n    return _mm_madd_epi16(_mm_maddubs_epi16(ax, sy), _mm_set1_epi16(1));\n#endif\n}")
    if u_a256:
        helpers.append("static inline __attribute__((unused)) int32_t ev_hsum_v8i32(__m256i v) { return ev_hsum_v4i32(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1))); }\nstatic inline __attribute__((unused)) __m256i ev_dot32_u8_s8(__m256i qu, __m256i qy) {\n#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))\n    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), qu, qy);\n#else\n    return _mm256_madd_epi16(_mm256_maddubs_epi16(qu, qy), _mm256_set1_epi16(1));\n#endif\n}\nstatic inline __attribute__((unused)) __m256i ev_dot32_s8_s8(__m256i qx, __m256i qy) { return ev_dot32_u8_s8(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qy, qx)); }")
    if u_neon:
        helpers.append("static inline __attribute__((unused)) int32x4_t ev_neon_dot16_s8(int32x4_t acc, int8x16_t a, int8x16_t b) {\n#if defined(__ARM_FEATURE_DOTPROD)\n    return vdotq_s32(acc, a, b);\n#else\n    return vpadalq_s16(acc, vmlal_s8(vmull_s8(vget_low_s8(a), vget_low_s8(b)), vget_high_s8(a), vget_high_s8(b)));\n#endif\n}\nstatic inline __attribute__((unused)) int32_t ev_neon_hsum_s32(int32x4_t v) {\n#if defined(__ARM_FEATURE_DOTPROD)\n    return vaddvq_s32(v);\n#else\n    return (int32_t)vaddlvq_s32(v);\n#endif\n}")

    return f"""#define _POSIX_C_SOURCE 200809L
#include "model.h"
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
{extra_inc}{chr(10).join(helpers)}
{emit_c_kernel(a, "kernel_a")}
{emit_c_kernel(b, "kernel_b")}
{_portable_barrier_c()}
typedef void (*matvec_fn)(const void *, const void *, float *, uint32_t, uint32_t);
typedef void (*matvec_range_fn)(const void *, const void *, float *, uint32_t, uint32_t, uint32_t);
typedef struct {{ matvec_fn full_fn; matvec_range_fn range_fn; }} matvec_pair_t;
typedef struct {{
    matvec_range_fn fn; const void * w; const void * xq; float * y;
    uint32_t nt, m, k, iters, slots, s0; size_t sb; bm_barrier_t * b_step;
}} mv_ctx_t;
static void mv_slice_work(void * cv, uint32_t tid) {{
    mv_ctx_t * c = (mv_ctx_t *)cv;
    uint32_t g = 32u; if (c->m < g * c->nt) g = 16u; if (c->m < g * c->nt) g = 8u;
    size_t r_lo = 0, r_hi = 0; bm_slice(c->m, g, c->nt, tid, &r_lo, &r_hi);
    for (uint32_t it = 0u; it < c->iters; ++it) {{
        const uint32_t sl = c->slots > 1u ? (c->s0 + it) % c->slots : 0u;
        if (r_lo < r_hi) c->fn((const uint8_t *)c->w + (size_t)sl * c->sb, c->xq, c->y, (uint32_t)r_lo, (uint32_t)r_hi, c->k);
        __asm__ __volatile__("" : : "r"(c->y) : "memory");
        if (c->nt > 1u) bm_barrier_wait(c->b_step);
    }}
}}
static void run_mv(bm_wpool_t * pool, bm_barrier_t * b_step, matvec_pair_t kp, const void * w, const void * xq, float * y,
                   uint32_t m, uint32_t k, uint32_t iters, size_t sb, uint32_t slots, uint32_t s0) {{
    if (pool->nt <= 1u) {{
        for (uint32_t it = 0u; it < iters; ++it) {{
            const uint32_t sl = slots > 1u ? (s0 + it) % slots : 0u;
            kp.full_fn((const uint8_t *)w + (size_t)sl * sb, xq, y, m, k);
            __asm__ __volatile__("" : : "r"(y) : "memory");
        }}
        return;
    }}
    mv_ctx_t ctx = {{ kp.range_fn, w, xq, y, pool->nt, m, k, iters, slots ? slots : 1u, s0, sb, b_step }};
    bm_wpool_run(pool, mv_slice_work, &ctx);
}}
static double bench_one(bm_wpool_t * p, bm_barrier_t * bs, matvec_pair_t kp, const void * w, const void * xq, float * y,
                        uint32_t m, uint32_t k, uint32_t iters, size_t sb, uint32_t slots, uint32_t * cur, unsigned char * seen, uint32_t * sc) {{
    const uint32_t s0 = (slots > 1u && cur) ? (*cur % slots) : 0u;
    double t0 = now_us(); run_mv(p, bs, kp, w, xq, y, m, k, iters, sb, slots, s0); double t1 = now_us();
    if (slots > 1u && cur) *cur = (*cur + iters) % slots;
    if (seen) for (uint32_t i = 0; i < iters && i < slots && *sc < slots; ++i) {{ uint32_t sl = (s0 + i) % slots; *sc += !seen[sl]; seen[sl] = 1; }}
    return (t1 - t0) / (double)iters;
}}
static void compute_err(const float * got, const float * ref, uint32_t m, double * nmse, double * ma, double * mr, int * nan) {{
    double num = 0, den = 0, am = 0, rm = 0; int bad = 0;
    for (uint32_t i = 0u; i < m; ++i) {{
        if (!isfinite(got[i]) || !isfinite(ref[i])) {{ ++bad; continue; }}
        double d = (double)got[i] - (double)ref[i], ad = fabs(d), sc = fabs((double)ref[i]); if (sc < 1.0) sc = 1.0;
        num += d * d; den += (double)ref[i] * (double)ref[i]; if (ad > am) am = ad; if (ad / sc > rm) rm = ad / sc;
    }}
    *nmse = den > 0 ? num / den : num; *ma = am; *mr = rm; *nan = bad;
}}
static int parse_pos_u32(const char * s, unsigned long hi, uint32_t * out) {{
    char * ep = NULL; if (!s || s[0] == '-' || s[0] == '\\0') return -1;
    unsigned long v = strtoul(s, &ep, 10); if (!v || v > hi || ep == s || *ep != '\\0') return -1;
    *out = (uint32_t)v; return 0;
}}
static inline __attribute__((unused)) void fill_u8(uint8_t * dst, size_t n, uint32_t * h) {{
    for (size_t j = 0; j < n; ++j) {{ *h = *h * 1664525u + 1013904223u; dst[j] = (uint8_t)(*h >> 24); }}
}}
void bm_smp_parallel_for(uint32_t lo, uint32_t hi, bm_smp_fn fn, void * ctx) {{ if (fn && lo < hi) fn(ctx, lo, hi, 0u); }}
int main(int argc, char ** argv) {{
    if (argc < 5) {{ fprintf(stderr, "usage: eval m k rounds iters [threads] [pool_slots]\\n"); return 2; }}
    const uint32_t m = (uint32_t)strtoul(argv[1], NULL, 10), k = (uint32_t)strtoul(argv[2], NULL, 10);
    const uint32_t rounds = (uint32_t)strtoul(argv[3], NULL, 10), iters = (uint32_t)strtoul(argv[4], NULL, 10);
    uint32_t nt = 1u, slots = 1u;
    if (argc >= 6 && parse_pos_u32(argv[5], 0xFFFFFFFFul, &nt) != 0) {{ fprintf(stderr, "invalid thread count\\n"); return 2; }}
    if (argc >= 7 && parse_pos_u32(argv[6], 4096ul, &slots) != 0) {{ fprintf(stderr, "invalid pool_slots\\n"); return 2; }}
    if (!m || !k || (k % {blk_k}u) || !rounds || !iters) {{ fprintf(stderr, "invalid dimensions\\n"); return 2; }}
    if (nt > m) nt = m;
    const uint32_t nb = k / {blk_k}u;
    if (nb && (size_t)m > SIZE_MAX / nb) return 3;
    const size_t sblk = (size_t)m * nb;
    if (sblk > SIZE_MAX / sizeof({w_t}) || sblk > SIZE_MAX / slots || ((size_t)slots * sblk) > SIZE_MAX / sizeof({w_t})) return 3;
    const size_t sb = sblk * sizeof({w_t});
    {w_t} * w_buf = ({w_t} *)calloc((size_t)slots * sblk, sizeof({w_t}));
    float * x_f32 = (float *)calloc(k, 4u), * y_ref = (float *)calloc(m, 4u), * y_a = (float *)calloc(m, 4u), * y_b = (float *)calloc(m, 4u);
    {x_t} * x_q = ({x_t} *)calloc(nb, sizeof({x_t}));
    if (!w_buf || !x_f32 || !x_q || !y_ref || !y_a || !y_b) return 3;
    for (uint32_t i = 0u; i < k; ++i) x_f32[i] = sinf((float)i * 0.137f) * 2.3f + cosf((float)i * 0.051f);
    {spec['quant_x']}(x_f32, x_q, k);
    for (uint32_t r = 0u; r < m; ++r) {{ {w_t} * row = w_buf + (size_t)r * nb; for (uint32_t ib = 0u; ib < nb; ++ib) {{ {_WEIGHT_INIT_BODIES[a.quant_type]} }} }}
    for (uint32_t s = 1u; s < slots; ++s) bm_memcpy(w_buf + (size_t)s * sblk, w_buf, sb);
    for (uint32_t r = 0u; r < m; ++r) y_ref[r] = {spec['ref_dot']}(w_buf + (size_t)r * nb, x_q, k);
    bm_wpool_t pool; bm_barrier_t b_step; bm_barrier_init(&b_step, nt);
    if (bm_wpool_init(&pool, nt) != 0) {{ fprintf(stderr, "failed to initialize pthread worker pool\\n"); return 4; }}
    const matvec_pair_t kps[2] = {{{{ kernel_a, kernel_a_range }}, {{ kernel_b, kernel_b_range }}}};
    float * ys[2] = {{ y_a, y_b }};
    run_mv(&pool, &b_step, kps[0], w_buf, x_q, y_a, m, k, 1u, sb, 1u, 0u);
    run_mv(&pool, &b_step, kps[1], w_buf, x_q, y_b, m, k, 1u, sb, 1u, 0u);
    double an = 0, ama = 0, amr = 0, bn = 0, bma = 0, bmr = 0, mab = 0, mabr = 0; int anan = 0, bnan = 0;
    compute_err(y_a, y_ref, m, &an, &ama, &amr, &anan); compute_err(y_b, y_ref, m, &bn, &bma, &bmr, &bnan);
    for (uint32_t r = 0u; r < m; ++r) {{ double ad = fabs((double)y_a[r] - (double)y_b[r]), sc = fabs((double)y_a[r]); if (sc < 1.0) sc = 1.0; if (ad > mab) mab = ad; if (ad / sc > mabr) mabr = ad / sc; }}
    uint32_t cur = 0u, visited_b = 0u;
    for (uint32_t w = 0u; w < 6u; ++w) {{ run_mv(&pool, &b_step, kps[w & 1u], w_buf, x_q, ys[w & 1u], m, k, 1u, sb, slots, cur); if (slots > 1u) cur = (cur + 1u) % slots; }}
    double * sa = (double *)calloc((size_t)rounds * 2u, 8u), * sb_arr = (double *)calloc((size_t)rounds * 2u, 8u);
    unsigned char * seen_b = (unsigned char *)calloc(slots, 1u);
    if (!sa || !sb_arr || !seen_b) {{ bm_wpool_destroy(&pool); return 3; }}
    for (uint32_t rd = 0u; rd < rounds; ++rd) {{
        uint32_t ca = rd * 2u, cb = rd * 2u;
        const int ord[4] = {{ (int)(rd & 1u), (int)(!(rd & 1u)), (int)(!(rd & 1u)), (int)(rd & 1u) }};
        for (int j = 0; j < 4; ++j) {{
            double dt = bench_one(&pool, &b_step, kps[ord[j]], w_buf, x_q, ys[ord[j]], m, k, iters, sb, slots, &cur, ord[j] ? seen_b : NULL, ord[j] ? &visited_b : NULL);
            if (ord[j]) sb_arr[cb++] = dt; else sa[ca++] = dt;
        }}
    }}
    bm_wpool_destroy(&pool); free(seen_b);
    const uint64_t visits = (uint64_t)rounds * 4ull * iters;
    const uint32_t vs = visits < slots ? (uint32_t)(visits ? visits : 1ull) : slots;
    const size_t ews = (size_t)vs * sb + (size_t)nb * sizeof({x_t}) + (size_t)m * 4u;
    printf("{{\\"candidate_visited_slots\\":%u,\\"threads\\":%u,\\"cold_pool_slots\\":%u,\\"cold_pool_visited_slots\\":%u,"
           "\\"effective_working_set_bytes\\":%zu,\\"a_nmse\\":%.12e,\\"b_nmse\\":%.12e,\\"a_max_abs\\":%.12e,\\"b_max_abs\\":%.12e,"
           "\\"a_max_rel\\":%.12e,\\"b_max_rel\\":%.12e,\\"max_ab_rel\\":%.12e,\\"a_nan\\":%d,\\"b_nan\\":%d,\\"max_ab_diff\\":%.12e,",
           visited_b, nt, slots, vs, ews, an, bn, ama, bma, amr, bmr, mabr, anan, bnan, mab);
    print_arr("\\"a_samples_us\\":", sa, rounds * 2u); print_arr(",\\"b_samples_us\\":", sb_arr, rounds * 2u); printf("}}\\n");
    free(sa); free(sb_arr); free(w_buf); free(x_f32); free(x_q); free(y_ref); free(y_a); free(y_b);
    return 0;
}}
"""


def _emit_stream_source() -> str:
    return f"""#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
{_portable_barrier_c()}
typedef struct {{ uint32_t nt; double * a, * b, * c, * partials; size_t n; double sc; int op; }} st_ctx_t;
static void st_work(void * cv, uint32_t tid) {{
    st_ctx_t * p = (st_ctx_t *)cv; size_t lo = 0, hi = 0; bm_slice(p->n, 64u, p->nt, tid, &lo, &hi);
    double * restrict a = p->a, * restrict b = p->b, * restrict c = p->c;
    if (p->op == 0) {{ for (size_t i = lo; i < hi; ++i) {{ a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }} }}
    else if (p->op == 1) {{
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0; size_t i = lo;
        for (; i + 4u <= hi; i += 4u) {{ s0 += a[i]; s1 += a[i + 1u]; s2 += a[i + 2u]; s3 += a[i + 3u]; }}
        double s = (s0 + s1) + (s2 + s3); for (; i < hi; ++i) s += a[i]; p->partials[tid] = s;
    }} else if (p->op == 2) {{ for (size_t i = lo; i < hi; ++i) c[i] = a[i]; __asm__ __volatile__("" : : "r"(c) : "memory"); }}
    else {{ const double sc = p->sc; for (size_t i = lo; i < hi; ++i) a[i] = b[i] + sc * c[i]; __asm__ __volatile__("" : : "r"(a) : "memory"); }}
}}
static double st_run(bm_wpool_t * pool, st_ctx_t * ctx, int op) {{ ctx->op = op; double t0 = now_us(); bm_wpool_run(pool, st_work, ctx); return now_us() - t0; }}
int main(int argc, char ** argv) {{
    if (argc < 4) {{ fprintf(stderr, "usage: stream size_mib rounds threads\\n"); return 2; }}
    const size_t mib = (size_t)strtoull(argv[1], NULL, 10);
    const uint32_t rounds = (uint32_t)strtoul(argv[2], NULL, 10), nt = (uint32_t)strtoul(argv[3], NULL, 10);
    if (!mib || !rounds || !nt) {{ fprintf(stderr, "invalid stream args\\n"); return 2; }}
    size_t n = ((mib * 1024u * 1024u) / 8u / 64u) * 64u; if (n < 64u) n = 64u;
    const size_t ab = n * 8u; double * a = NULL, * b = NULL, * c = NULL;
    if (posix_memalign((void **)&a, 64u, ab) || posix_memalign((void **)&b, 64u, ab) || posix_memalign((void **)&c, 64u, ab)) {{ free(a); free(b); free(c); return 3; }}
    double * parts = (double *)calloc(nt, 8u), * tr = (double *)calloc(rounds, 8u), * tc = (double *)calloc(rounds, 8u), * tt = (double *)calloc(rounds, 8u);
    if (!parts || !tr || !tc || !tt) {{ free(a); free(b); free(c); free(parts); free(tr); free(tc); free(tt); return 3; }}
    bm_wpool_t pool; if (bm_wpool_init(&pool, nt) != 0) return 4;
    st_ctx_t ctx = {{ nt, a, b, c, parts, n, 3.0, 0 }};
    volatile double sink = 0.0;
    for (int op = 0; op < 4; ++op) (void)st_run(&pool, &ctx, op);
    for (uint32_t rd = 0u; rd < rounds; ++rd) {{
        tr[rd] = st_run(&pool, &ctx, 1); double rs = 0; for (uint32_t t = 0u; t < nt; ++t) rs += parts[t];
        if (rs != 5.0 * (double)n) return 5; sink += rs * 1e-12;
        tc[rd] = st_run(&pool, &ctx, 2); double cs = 0; for (size_t i = 0; i < n; ++i) cs += c[i];
        if (cs != 5.0 * (double)n) return 5; sink += c[0] * 1e-12;
        tt[rd] = st_run(&pool, &ctx, 3); double ts = 0; for (size_t i = 0; i < n; ++i) {{ ts += a[i]; a[i] = 5.0; }}
        if (ts != 17.0 * (double)n) return 5; sink += a[0] * 1e-12;
    }}
    bm_wpool_destroy(&pool);
    printf("{{\\"threads\\":%u,\\"array_bytes\\":%zu,\\"sink\\":%.6e,", nt, ab, (double)sink);
    print_arr("\\"read_samples_us\\":", tr, rounds); print_arr(",\\"copy_samples_us\\":", tc, rounds); print_arr(",\\"triad_samples_us\\":", tt, rounds);
    printf("}}\\n");
    free(a); free(b); free(c); free(parts); free(tr); free(tc); free(tt); return 0;
}}
"""


def measure_cpu_stream_roof(threads: int = 0, size_mib: int = 64, rounds: int = 5, cc: Optional[str] = None) -> Dict[str, Any]:
    eff_threads = resolve_thread_count(threads)
    if type(size_mib) is not int or size_mib < 1 or type(rounds) is not int or rounds < 1:
        raise ValueError(f"size_mib and rounds must be positive integers, got size_mib={size_mib!r}, rounds={rounds!r}")
    if (avail := _host_available_ram_bytes()) is not None and 3 * (size_mib << 20) > avail // 4:
        raise ValueError("CPU STREAM arrays exceed the available memory guard")
    compiler, host_isa = (cc if cc is not None else detect_compiler()), detect_host_isa()
    extra = _avx2_compile_flags(compiler) if host_isa == "avx2" else (_neon_compile_flags(compiler) if host_isa == "neon" else [])
    with tempfile.TemporaryDirectory(prefix="bm_cpu_stream_") as td:
        src_p, bin_p = Path(td) / "stream_probe.c", Path(td) / "stream_bin"
        src_p.write_text(_emit_stream_source(), encoding="utf-8")
        if (cr := subprocess.run([compiler, "-std=c17", "-O3", "-pthread", "-Wall", "-Wextra", "-Werror", *extra, str(src_p), "-lm", "-o", str(bin_p)], text=True, capture_output=True)).returncode != 0:
            raise RuntimeError(f"STREAM probe compile failed ({platform.machine().lower()}): {cr.stderr.strip()}")
        if (rr := subprocess.run([str(bin_p), str(size_mib), str(rounds), str(eff_threads)], text=True, capture_output=True, timeout=120)).returncode != 0:
            raise RuntimeError(f"STREAM probe failed (rc={rr.returncode}): {rr.stderr.strip()}")
    p = json.loads(rr.stdout.strip())
    arr_b = float(p["array_bytes"])
    ru, cu, tu = ([float(v) for v in p[k]] for k in ("read_samples_us", "copy_samples_us", "triad_samples_us"))
    if not (len(ru) == len(cu) == len(tu) == rounds) or arr_b != size_mib * 2**20 or p["threads"] != eff_threads or arr_b <= 0 or any(not math.isfinite(v) or v <= 0 for v in (*ru, *cu, *tu)):
        raise RuntimeError("CPU STREAM probe returned non-positive or non-finite timing samples")
    rp, cp, tp = arr_b / (min(ru) * 1e3), 2 * arr_b / (min(cu) * 1e3), 3 * arr_b / (min(tu) * 1e3)
    rm, cm, tm = arr_b / (statistics.median(ru) * 1e3), 2 * arr_b / (statistics.median(cu) * 1e3), 3 * arr_b / (statistics.median(tu) * 1e3)
    if any(not math.isfinite(v) or v <= 0 for v in (rp, cp, tp, rm, cm, tm)):
        raise RuntimeError("CPU STREAM probe produced non-finite or non-positive bandwidth")
    r_src, r_gbps = max((("stream_read", rp), ("stream_copy", cp), ("stream_triad", tp)), key=lambda kv: kv[1])
    cb, ne = host_cache_bytes(), int(arr_b) // 8
    return {
        "ok": True, "threads": int(p["threads"]), "size_mib": size_mib, "array_bytes": int(p["array_bytes"]),
        "generated_at": generated_at(), "backend": "cpu", "validation_ok": True,
        "checksums": {"read": 5 * ne, "copy": 5 * ne, "triad": 17 * ne}, "cache_bytes": cb,
        "cache_assisted": cb <= 0 or arr_b < COLD_DRAM_THRESHOLD_BYTES or arr_b <= cb, "rounds": rounds,
        "stream_read_gbps": round(rp, 4), "stream_copy_gbps": round(cp, 4), "stream_triad_gbps": round(tp, 4),
        "empirical_dram_roof_gbps": round(r_gbps, 4), "empirical_roof_source": r_src,
        "read_median_gbps": round(rm, 4), "copy_median_gbps": round(cm, 4), "triad_median_gbps": round(tm, 4),
        "read_samples_us": ru, "copy_samples_us": cu, "triad_samples_us": tu,
    }

def _paired_ci95_pct(a_samples: Sequence[float], b_samples: Sequence[float]) -> Tuple[float, float, float]:
    if (n := len(a_samples)) != len(b_samples) or n < 2:
        raise ValueError("Paired samples must have equal length >= 2")
    if any(av <= 0 or bv <= 0 or not math.isfinite(av) or not math.isfinite(bv) for av, bv in zip(a_samples, b_samples)):
        raise ValueError("Timing samples must be finite and strictly positive")
    lrs = [math.log(av / bv) for av, bv in zip(a_samples, b_samples)]
    md, half = statistics.fmean(lrs), _student_t_975(n - 1) * statistics.stdev(lrs) / math.sqrt(float(n))
    return (math.exp(md) - 1.0) * 100.0, (math.exp(md - half) - 1.0) * 100.0, (math.exp(md + half) - 1.0) * 100.0

def evaluate_abba_pair(
    a: BaremetalCpuGenome, b: BaremetalCpuGenome, *, m: int = 512, k: int = 1024, rounds: int = 6,
    iters_per_sample: int = 10, threads: int = 0, cold_pool_mib: int = 0, cc: Optional[str] = None,
    nmse_limit: float = DEFAULT_PARITY_NMSE_LIMIT, max_rel_limit: float = DEFAULT_PARITY_MAX_REL_LIMIT,
) -> CpuAbbaResult:
    if a.quant_type != b.quant_type or a.isa != b.isa:
        raise ValueError(f"Mismatched genome quant/ISA: {(a.quant_type, a.isa)!r} vs {(b.quant_type, b.isa)!r}")
    validate_isa_for_host(a.isa)
    blk_k = int(QUANT_LAYOUT[a.quant_type]["block_k"])
    if m < 1 or k < blk_k or (k % blk_k) != 0:
        raise ValueError(f"Invalid shape m={m}, k={k} for {a.quant_type} (block_k={blk_k})")
    if rounds < 2 or iters_per_sample < 1:
        raise ValueError("rounds must be >= 2 (for ABBA/BAAB alternation) and iters_per_sample >= 1")
    eff_t, traffic = resolve_thread_count(threads), compute_cpu_matvec_traffic_bytes(a.quant_type, m, k)
    slots = compute_cold_pool_slots(int(traffic["weight_bytes"]), cold_pool_mib)
    exp_v = min(slots, max(1, rounds * 4 * iters_per_sample))
    eff_ws = int(traffic["weight_bytes"]) * exp_v + int(traffic["activation_bytes"]) + int(traffic["output_bytes"])
    compiler, mach = (cc if cc is not None else detect_compiler()), platform.machine().lower()

    def _fail(msg: str) -> CpuAbbaResult:
        return CpuAbbaResult(False, a.quant_type, a.isa, m, k, a.genome_id(), b.genome_id(), False, False, False, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rounds, iters_per_sample, True, msg, eff_t, cold_pool_mib, slots, exp_v, eff_ws, round(eff_ws / 1048576.0, 4), eff_ws < COLD_DRAM_THRESHOLD_BYTES)

    with tempfile.TemporaryDirectory(prefix="bm_cpu_evolve_") as td:
        tdir = Path(td)
        src_p, bin_p = tdir / "harness.c", tdir / "eval_bin"
        src_p.write_text(_emit_harness_source(a, b), encoding="utf-8")
        h_flags = _avx2_compile_flags(compiler) if a.isa == "avx2" else (_neon_compile_flags(compiler) if a.isa == "neon" else [*_scalar_no_vec_flags(compiler), *(["-mno-avx"] if mach in ("x86_64", "amd64") else [])])
        c_flags = ["-mavx2", "-mfma"] if a.isa == "avx2" else (["-mno-avx"] if (a.isa == "scalar" and mach in ("x86_64", "amd64")) else [])
        plan = [(src_p, h_flags), (_BM_ROOT / "core" / "quant.c", c_flags), (_BM_ROOT / "core" / "mem.c", c_flags), *_host_support_sources(a.isa, mach)]
        base_cf = ["-std=c17", "-O3", "-ffp-contract=off", "-pthread", "-Wall", "-Wextra", "-Werror", f"-I{_BM_ROOT / 'include'}"]
        objs: List[str] = []
        for idx, (sf, sfl) in enumerate(plan):
            obj = tdir / f"o{idx}.o"
            if (cr := subprocess.run([compiler, *base_cf, *sfl, "-c", str(sf), "-o", str(obj)], text=True, capture_output=True)).returncode != 0:
                return _fail(f"compile failed ({sf.name}): {cr.stderr.strip()}")
            objs.append(str(obj))
        if (lr := subprocess.run([compiler, *objs, "-pthread", "-lm", "-o", str(bin_p)], text=True, capture_output=True)).returncode != 0:
            return _fail(f"link failed: {lr.stderr.strip()}")
        if (rr := subprocess.run([str(bin_p), str(m), str(k), str(rounds), str(iters_per_sample), str(eff_t), str(slots)], text=True, capture_output=True, timeout=120)).returncode != 0:
            return _fail(f"runner failed (rc={rr.returncode}): {rr.stderr.strip()}")

    p = json.loads(rr.stdout.strip())
    as_, bs_ = [float(v) for v in p["a_samples_us"]], [float(v) for v in p["b_samples_us"]]
    amed, bmed = statistics.median(as_), statistics.median(bs_)
    spd, clo, chi = _paired_ci95_pct(as_, bs_)
    an, bn, amr, bmr, mab, mabr = (float(p[x]) for x in ("a_nmse", "b_nmse", "a_max_rel", "b_max_rel", "max_ab_diff", "max_ab_rel"))
    ap = int(p["a_nan"]) == 0 and math.isfinite(an) and an < nmse_limit and math.isfinite(amr) and amr <= max_rel_limit
    bp = int(p["b_nan"]) == 0 and math.isfinite(bn) and bn < nmse_limit and math.isfinite(bmr) and bmr <= max_rel_limit
    same_ord = a.simd_width == b.simd_width and a.accum_chains == b.accum_chains and (a.accum_chains == 1 or (a.rows_per_iter == b.rows_per_iter and a.k_unroll == b.k_unroll))
    abp = ap and bp and ((math.isfinite(mab) and mab == 0.0) if same_ord else (math.isfinite(mabr) and mabr <= max_rel_limit))
    flops, tb = 2.0 * m * k, float(traffic["total_bytes"])
    r_slots, r_ws, cb = int(p.get("cold_pool_slots", slots)), int(p.get("effective_working_set_bytes", eff_ws)), host_cache_bytes()
    return CpuAbbaResult(
        True, a.quant_type, a.isa, m, k, a.genome_id(), b.genome_id(), ap, bp, abp, an, bn, float(p["a_max_abs"]), float(p["b_max_abs"]), mab, amed, bmed,
        flops / (amed * 1e3) if amed > 0 else 0.0, flops / (bmed * 1e3) if bmed > 0 else 0.0,
        tb / (amed * 1e3) if amed > 0 else 0.0, tb / (bmed * 1e3) if bmed > 0 else 0.0,
        spd, clo, chi, rounds, iters_per_sample, True, "", int(p.get("threads", eff_t)), cold_pool_mib, r_slots,
        int(p.get("cold_pool_visited_slots", min(r_slots, max(1, rounds * 4 * iters_per_sample)))), r_ws, round(r_ws / 1048576.0, 4),
        cb <= 0 or r_ws < COLD_DRAM_THRESHOLD_BYTES or r_ws <= cb,
        tuple((lo + hi) / 2 for lo, hi in zip(bs_[::2], bs_[1::2])), int(p["candidate_visited_slots"]) * int(traffic["weight_bytes"]), generated_at(),
    )

def measure_aa_noise_floor(baseline: BaremetalCpuGenome, *, m: int = 512, k: int = 1024, rounds: int = 6, iters_per_sample: int = 10, threads: int = 0, cold_pool_mib: int = 0, cc: Optional[str] = None) -> Dict[str, Any]:
    aa = evaluate_abba_pair(baseline, baseline, m=m, k=k, rounds=rounds, iters_per_sample=iters_per_sample, threads=threads, cold_pool_mib=cold_pool_mib, cc=cc)
    if not aa.ok or not aa.ab_parity_ok:
        raise RuntimeError(f"A/A noise floor calibration failed: {aa.error or 'parity mismatch'}")
    noise = max(abs(aa.speedup_pct), abs(aa.ci95_low_pct), abs(aa.ci95_high_pct))
    return {
        "quant_type": baseline.quant_type, "isa": baseline.isa, "threads": aa.threads, "cold_pool_mib": aa.cold_pool_mib,
        "cold_pool_slots": aa.cold_pool_slots, "cold_pool_visited_slots": aa.cold_pool_visited_slots,
        "effective_working_set_bytes": aa.effective_working_set_bytes, "effective_working_set_mib": aa.effective_working_set_mib,
        "cache_assisted": aa.cache_assisted, "baseline_id": baseline.genome_id(), "aa_speedup_pct": round(aa.speedup_pct, 4),
        "aa_ci95_low_pct": round(aa.ci95_low_pct, 4), "aa_ci95_high_pct": round(aa.ci95_high_pct, 4),
        "noise_floor_pct": round(noise, 4), "baseline_median_us": round(aa.a_median_us, 4), "baseline_gbps": round(aa.a_gbps, 4),
        "max_ab_diff": aa.max_ab_diff, "samples_us": aa.samples_b_us, "candidate_weight_bytes": aa.candidate_weight_bytes, "generated_at": aa.generated_at,
    }

def generate_candidate_pool(quant_type: str, *, isa: str, budget: int, seed: int = 42) -> List[BaremetalCpuGenome]:
    if quant_type not in VALID_QUANTS or isa not in VALID_ISAS or budget < 1:
        raise ValueError(f"Invalid candidate pool args: quant={quant_type!r}, isa={isa!r}, budget={budget!r}")
    base, w_choices = baseline_cpu_genome(quant_type, isa=isa), (VALID_SIMD_WIDTH if isa == "avx2" else (128,))
    max_space = len(VALID_ROWS_PER_ITER) * len(VALID_K_UNROLL) * len(VALID_PREFETCH_DIST) * len(w_choices) * len(VALID_ACCUM_CHAINS)
    target, rng = min(budget, max_space - 1), random.Random(seed)
    seed_pool = [g for g in seed_cpu_genomes(quant_type, isa=isa) if g.genome_id() != base.genome_id()]
    rng.shuffle(seed_pool)
    cands: List[BaremetalCpuGenome] = list(seed_pool[: min(len(seed_pool), max(1, target // 3))])
    seen: set[str] = {base.genome_id(), *(g.genome_id() for g in cands)}
    for _ in range(max(target * 32, max_space * 4)):
        if len(cands) >= target or len(seen) >= max_space:
            break
        if (child := (rng.choice(cands) if cands else base).mutate(rng)).genome_id() not in seen:
            seen.add(child.genome_id())
            cands.append(child)
    if len(cands) < target and len(seen) < max_space:
        rem = [c for r in VALID_ROWS_PER_ITER for ku in VALID_K_UNROLL for pf in VALID_PREFETCH_DIST for sw in w_choices for ac in VALID_ACCUM_CHAINS if (c := BaremetalCpuGenome(quant_type, isa, r, ku, pf, sw, ac)).genome_id() not in seen]
        rng.shuffle(rem)
        cands.extend(rem[: target - len(cands)])
    return cands[:target]

def search_baremetal_cpu_kernels(
    quant_type: str, *, isa: Optional[str] = None, m: int = 512, k: int = 1024, budget: int = 6, rounds: int = 6,
    iters_per_sample: int = 10, threads: int = 0, cold_pool_mib: int = 0, seed: int = 42, cc: Optional[str] = None,
    measure_stream_roof: bool = True, stream_size_mib: int = 64, stream_rounds: int = 7,
) -> Dict[str, Any]:
    if quant_type not in VALID_QUANTS or budget < 1:
        raise ValueError(f"Invalid search args: quant_type={quant_type!r}, budget={budget!r}")
    eff_t, base = resolve_thread_count(threads), baseline_cpu_genome(quant_type, isa=isa)
    validate_isa_for_host(base.isa)
    traffic = compute_cpu_matvec_traffic_bytes(quant_type, m, k)
    slots = compute_cold_pool_slots(int(traffic["weight_bytes"]), cold_pool_mib)
    alloc_ws = int(traffic["weight_bytes"]) * slots + int(traffic["activation_bytes"]) + int(traffic["output_bytes"])
    aa_cal = measure_aa_noise_floor(base, m=m, k=k, rounds=rounds, iters_per_sample=iters_per_sample, threads=eff_t, cold_pool_mib=cold_pool_mib, cc=cc)
    noise = float(aa_cal["noise_floor_pct"])
    stream_roof = measure_cpu_stream_roof(threads=eff_t, size_mib=stream_size_mib, rounds=stream_rounds, cc=cc) if measure_stream_roof else None
    stream_read = float(stream_roof["stream_read_gbps"]) if stream_roof else None
    emp_roof = float(stream_roof["empirical_dram_roof_gbps"]) if stream_roof else None

    rng = random.Random(seed)
    evals: List[Dict[str, Any]] = []
    seen_ids: set[str] = {base.genome_id()}
    elites: List[Tuple[float, BaremetalCpuGenome]] = []
    best_g, best_spd, best_ev, adap = base, 0.0, None, 0
    axes = ("rows_per_iter", "k_unroll", "prefetch_dist", "simd_width", "accum_chains") if base.isa == "avx2" else ("rows_per_iter", "k_unroll", "prefetch_dist", "accum_chains")
    pulls, rewards, tot_p = {ax: 0 for ax in axes}, {ax: 0.0 for ax in axes}, 0

    def _run(cand: BaremetalCpuGenome, src: str, ax: Optional[str]) -> None:
        nonlocal best_g, best_spd, best_ev, tot_p
        seen_ids.add(cand.genome_id())
        res = evaluate_abba_pair(base, cand, m=m, k=k, rounds=rounds, iters_per_sample=iters_per_sample, threads=eff_t, cold_pool_mib=cold_pool_mib, cc=cc)
        admitted = res.ok and res.ab_parity_ok and res.speedup_pct > noise and res.ci95_low_pct > 0.0
        evals.append({"genome": cand.canonical_dict(), "genome_id": cand.genome_id(), "source": src, "mutated_axis": ax, "admitted": admitted, "result": res.to_dict()})
        if res.ok and res.ab_parity_ok:
            elites.append((res.speedup_pct, cand))
            elites.sort(key=lambda p: p[0], reverse=True)
        if ax in pulls:
            pulls[ax] += 1
            tot_p += 1
            rewards[ax] += max(0.0, res.speedup_pct - noise) if (res.ok and res.ab_parity_ok) else 0.0
        if admitted and res.speedup_pct > best_spd:
            best_spd, best_g, best_ev = res.speedup_pct, cand, res

    for sc in generate_candidate_pool(quant_type, isa=base.isa, budget=min(budget, max(2, budget // 3)) if budget >= 2 else 1, seed=seed)[:budget]:
        _run(sc, "seeded", None)
    while len(evals) < budget:
        top = [g for _, g in elites[:3]] or [base]
        picked, p_ax = None, None
        for _ in range(64):
            parent = rng.choice(top) if rng.random() < 0.8 else rng.choice([g for _, g in elites] or [base])
            unp = [ax for ax in axes if pulls[ax] == 0]
            sel_ax = rng.choice(unp) if unp else max(axes, key=lambda ax: rewards[ax] / pulls[ax] + math.sqrt(2.0 * math.log(tot_p + 1.0) / pulls[ax]))
            child, actual_ax = parent.mutate_axis(rng, axis=sel_ax)
            if child.genome_id() not in seen_ids:
                picked, p_ax = child, actual_ax
                break
        if picked is None:
            fb = generate_candidate_pool(quant_type, isa=base.isa, budget=budget + len(seen_ids), seed=seed + len(evals))
            if (picked := next((g for g in fb if g.genome_id() not in seen_ids), None)) is None:
                break
        adap += 1
        _run(picked, "adaptive_mutation", p_ax)

    base_gbps = float(aa_cal["baseline_gbps"])
    best_gbps = float(best_ev.b_gbps) if best_ev else base_gbps
    m_ws = int(best_ev.effective_working_set_bytes if best_ev else aa_cal["effective_working_set_bytes"])
    m_ws_mib = float(best_ev.effective_working_set_mib if best_ev else aa_cal["effective_working_set_mib"])
    m_vis = int(best_ev.cold_pool_visited_slots if best_ev else aa_cal["cold_pool_visited_slots"])
    m_ca = bool(best_ev.cache_assisted if best_ev else aa_cal["cache_assisted"])
    dram_res = (not m_ca) and (m_ws >= COLD_DRAM_THRESHOLD_BYTES)
    samples = best_ev.samples_b_us if best_ev else aa_cal.get("samples_us", ())
    if samples and all(math.isfinite(t) and t > 0 for t in samples):
        best_gbps = traffic["total_bytes"] / (1000 * statistics.median(samples))
    pct_roof = round((best_gbps / emp_roof) * 100.0, 2) if (emp_roof and emp_roof > 0.0) else None
    cal_st = classify_calibration_status(pct_roof, m_ws)
    cw_bytes, cb, cert_pct = (best_ev.candidate_weight_bytes if best_ev else aa_cal.get("candidate_weight_bytes", 0)), host_cache_bytes(), None
    if (
        stream_roof and stream_roof.get("validation_ok") is True and stream_roof.get("rounds", 0) >= 7
        and stream_roof.get("cache_assisted") is False and dram_res and cb > 0 and cw_bytes > cb
        and cw_bytes >= COLD_DRAM_THRESHOLD_BYTES and len(samples) >= 7 and all(math.isfinite(t) and t > 0 for t in samples)
    ):
        from ..bench_memory_roof import validate_generated_at
        try:
            validate_generated_at(stream_roof)
            validate_generated_at({"generated_at": best_ev.generated_at if best_ev else aa_cal.get("generated_at")})
        except RuntimeError:
            cal_st = "uncalibrated_stale_evidence"
        else:
            cert_pct = traffic["total_bytes"] / (1000 * max(samples) * emp_roof) * 100
    floor_met = cert_pct is not None and cert_pct >= ROOF_FLOOR_PCT and cal_st == "valid_dram_bound"
    goal_met = floor_met and cert_pct >= ROOF_GOAL_PCT
    verdict = "goal_met" if goal_met else "floor_met" if floor_met else ("anomaly_over_100" if cal_st in ("roof_under_calibrated", "cache_assisted_over_100") else "below_floor" if cert_pct is not None else "uncalibrated")
    return {
        "backend": "cpu", "generated_at": generated_at(), "ceiling_proven": goal_met, "ceiling_ci_low_pct": cert_pct,
        "candidate_weight_bytes": cw_bytes, "floor_met": floor_met, "goal_met": goal_met, "roof_verdict": verdict,
        "quant_type": quant_type, "isa": base.isa, "host_isa": detect_host_isa(hardware=True), "threads": eff_t,
        "cold_pool_mib": cold_pool_mib, "cold_pool_slots": slots, "cold_pool_visited_slots": m_vis,
        "allocated_working_set_bytes": alloc_ws, "effective_working_set_bytes": m_ws, "effective_working_set_mib": m_ws_mib,
        "cache_assisted": m_ca, "shape": {"m": m, "k": k}, "traffic_bytes": traffic, "dram_resident_shape": dram_res,
        "baseline": base.canonical_dict(), "aa_calibration": aa_cal, "noise_floor_pct": noise,
        "baseline_gbps": round(base_gbps, 4), "best_gbps": round(best_gbps, 4), "stream_roof": stream_roof,
        "stream_read_gbps": round(stream_read, 4) if stream_read is not None else None,
        "empirical_dram_roof_gbps": round(emp_roof, 4) if emp_roof is not None else None,
        "pct_stream_roof": pct_roof, "calibration_status": cal_st, "roof_floor_pct": ROOF_FLOOR_PCT, "roof_goal_pct": ROOF_GOAL_PCT,
        "meets_roof_floor": floor_met, "meets_roof_goal": goal_met, "best_genome": best_g.canonical_dict(),
        "best_genome_id": best_g.genome_id(), "best_speedup_pct": round(best_spd, 4), "winner_admitted": best_ev is not None,
        "adaptive_mutations": adap, "evaluations": evals,
        "axis_credits": {ax: {"pulls": pulls[ax], "mean_reward": round(rewards[ax] / pulls[ax], 4) if pulls[ax] else 0.0} for ax in axes},
    }


evolve_baremetal_cpu = search_baremetal_cpu_kernels


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SandRunes Bare-Metal Native CPU ISA Evolve Evaluator")
    ap.add_argument("--quant", default="q4_0", choices=list(VALID_QUANTS))
    ap.add_argument("--isa", default=None, choices=list(VALID_ISAS))
    for flag, default in (("--m", 512), ("--k", 1024), ("--budget", 6), ("--rounds", 6), ("--iters", 10), ("--threads", 0), ("--cold-pool-mib", 0), ("--stream-size-mib", 64), ("--stream-rounds", 7), ("--seed", 42)):
        ap.add_argument(flag, type=int, default=default)
    ap.add_argument("--no-stream-roof", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    a = ap.parse_args(argv)
    rep = evolve_baremetal_cpu(a.quant, isa=a.isa, m=a.m, k=a.k, budget=a.budget, rounds=a.rounds, iters_per_sample=a.iters, threads=a.threads, cold_pool_mib=a.cold_pool_mib, seed=a.seed, measure_stream_roof=not a.no_stream_roof, stream_size_mib=a.stream_size_mib, stream_rounds=a.stream_rounds)
    if a.json_out is not None:
        a.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    rs = f" dram_roof={rep['empirical_dram_roof_gbps']:.2f}GB/s pct_roof={rep['pct_stream_roof']:.1f}% cal={rep['calibration_status']}" if (rep["empirical_dram_roof_gbps"] is not None and rep["pct_stream_roof"] is not None) else ""
    print(f"BAREMETAL_CPU_EVOLVE quant={rep['quant_type']} isa={rep['isa']} threads={rep['threads']} aa_noise={rep['noise_floor_pct']:.2f}% best_id={rep['best_genome_id']} best_gbps={rep['best_gbps']:.2f}GB/s speedup={rep['best_speedup_pct']:+.2f}% admitted={rep['winner_admitted']}{rs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
