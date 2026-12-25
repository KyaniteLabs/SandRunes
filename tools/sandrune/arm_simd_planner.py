#!/usr/bin/env python3
"""TP-10: ARM ISA / SME / SVE2 / i8mm / dotprod dispatch policy and bare-metal SIMD planner."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.arm_simd_planner_tp10.v1"
ARCHS = ("aarch64", "x86_64")
ARM_FEATURES = frozenset({"neon", "fp16", "dotprod", "i8mm", "sve", "sve2", "sme", "sme2"})
X86_FEATURES = frozenset({"avx2", "avx512", "avx512_vnni", "amx"})
KNOWN_FEATURES = tuple(sorted(ARM_FEATURES | X86_FEATURES))
WORKLOAD_KINDS = ("engram_lookup", "moe_cpu_offload", "draft_decode", "quant_gemv", "prefill_gemm")
QUANTS = ("q4_0", "q4_k", "q8_0", "iq4_nl", "f16", "f32")
KERNEL_TIERS = ("sme2", "sme", "sve2", "i8mm", "dotprod", "neon_fp16", "neon", "avx512_vnni", "avx512", "avx2", "scalar")

FEATURE_ALIASES: Dict[str, str] = dict(_pb.load_planner_catalog("arm_simd_planner.feature_aliases"))
TIER_SPEEDUP: Dict[str, float] = dict(_pb.load_planner_catalog("arm_simd_planner.tier_speedup"))
_SYSCTL_FEATURE_MAP: Dict[str, Tuple[str, str]] = {
    k: tuple(v) for k, v in _pb.load_planner_catalog("arm_simd_planner.sysctl_feature_map").items()
}
_EXTENDED_CPUINFO_ALIASES: Dict[str, str] = dict(_pb.load_planner_catalog("arm_simd_planner.extended_cpuinfo_aliases"))
_GGML_FEATURE_MAP: Dict[str, str] = dict(_pb.load_planner_catalog("arm_simd_planner.ggml_feature_map"))

X86_PARITY_TIER = "avx512_vnni"
X86_PARITY_SPEEDUP = TIER_SPEEDUP[X86_PARITY_TIER]
_SYSCTL_LINE_RE = re.compile(r"^\s*([A-Za-z0-9._-]+)\s*[:=]\s*(.*?)\s*$")
_GGML_KV_RE = re.compile(r"\b([A-Z][A-Z0-9_]+)\s*=\s*([0-9]+)\b")
_BYTES_PER_WEIGHT = {"q4_0": 0.5625, "q4_k": 0.5625, "q8_0": 1.0625, "iq4_nl": 0.5625, "f16": 2.0, "f32": 4.0}
_TIER_NEEDS = {
    "sme2": ("sme2",), "sme": ("sme",), "sve2": ("sve2",),
    "i8mm": ("i8mm",), "dotprod": ("dotprod",), "avx512_vnni": ("avx512_vnni",),
}


class PlanError(ValueError):
    """Fail-closed planning/validation error."""


def _check_str(value: Any, label: str) -> str:
    return _pb.require_str(value, label, error_cls=PlanError)


def _check_pos_int(value: Any, label: str) -> int:
    return _pb.require_int(value, label, min_value=1, error_cls=PlanError)


def _check_pos_float(value: Any, label: str) -> float:
    try:
        return _pb.require_finite_float(value, label, positive=True, error_cls=PlanError)
    except OverflowError as exc:
        raise PlanError("%s overflowed converting to float" % label) from exc


def _check_vl(value: Any, label: str, required: bool) -> int:
    val = _pb.require_int(value, label, min_value=0, max_value=10**6, error_cls=PlanError)
    if val == 0:
        if required:
            raise PlanError("%s must be set (non-zero)" % label)
        return 0
    if val < 128 or val > 2048 or val % 128 != 0:
        raise PlanError("%s must be a multiple of 128 within 128..2048" % label)
    return val


def _canonical_features(raw: Any, label: str) -> Tuple[str, ...]:
    if not isinstance(raw, (list, tuple, frozenset, set)):
        raise PlanError("%s must be a list/tuple/set of feature names" % label)
    out = set()
    for item in raw:
        name = _check_str(item, "%s entry" % label)
        if name not in KNOWN_FEATURES:
            raise PlanError("unknown SIMD feature %r in %s" % (name, label))
        out.add(name)
    return tuple(sorted(out))


class ArmCpuProfile:
    """Validated CPU capability profile."""

    __slots__ = ("name", "arch", "cores", "mem_bw_gbps", "features", "sve_vl_bits", "sme_svl_bits")

    def __init__(
        self, name: str, arch: str, cores: int, mem_bw_gbps: float,
        features: Any, sve_vl_bits: int = 0, sme_svl_bits: int = 0,
    ) -> None:
        self.name = _check_str(name, "profile.name")
        if arch not in ARCHS:
            raise PlanError("unknown arch %r" % (arch,))
        self.arch = arch
        self.cores = _check_pos_int(cores, "profile.cores")
        self.mem_bw_gbps = _check_pos_float(mem_bw_gbps, "profile.mem_bw_gbps")
        self.features = _canonical_features(features, "profile.features")
        allowed = ARM_FEATURES if self.arch == "aarch64" else X86_FEATURES
        disallowed = [f for f in self.features if f not in allowed]
        if disallowed:
            raise PlanError("%s profile cannot declare features: %s" % (self.arch, ", ".join(disallowed)))
        needs_sve = "sve" in self.features or "sve2" in self.features
        needs_sme = "sme" in self.features or "sme2" in self.features
        self.sve_vl_bits = _check_vl(sve_vl_bits, "profile.sve_vl_bits", needs_sve)
        self.sme_svl_bits = _check_vl(sme_svl_bits, "profile.sme_svl_bits", needs_sme)
        if not needs_sve and self.sve_vl_bits != 0:
            raise PlanError("profile.sve_vl_bits cannot be set without sve feature")
        if not needs_sme and self.sme_svl_bits != 0:
            raise PlanError("profile.sme_svl_bits cannot be set without sme feature")
        if "sve2" in self.features and "sve" not in self.features:
            raise PlanError("sve2 requires sve")
        if "sme2" in self.features and "sme" not in self.features:
            raise PlanError("sme2 requires sme")

    @classmethod
    def from_dict(cls, data: Any) -> "ArmCpuProfile":
        if not isinstance(data, dict):
            raise PlanError("profile must be an object")
        missing = [k for k in ("name", "arch", "cores", "mem_bw_gbps", "features") if k not in data]
        if missing:
            raise PlanError("profile missing keys: %s" % ", ".join(missing))
        return cls(
            name=data["name"], arch=data["arch"], cores=data["cores"], mem_bw_gbps=data["mem_bw_gbps"],
            features=data["features"], sve_vl_bits=data.get("sve_vl_bits", 0), sme_svl_bits=data.get("sme_svl_bits", 0),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "arch": self.arch, "cores": self.cores, "mem_bw_gbps": self.mem_bw_gbps,
            "features": list(self.features), "sve_vl_bits": self.sve_vl_bits, "sme_svl_bits": self.sme_svl_bits,
        }


class WorkloadSpec:
    """Validated workload descriptor."""

    __slots__ = ("kind", "quant", "m", "n", "k", "threads")

    def __init__(self, kind: str, quant: str, m: int, n: int, k: int, threads: int) -> None:
        if kind not in WORKLOAD_KINDS:
            raise PlanError("unknown workload kind %r" % (kind,))
        if quant not in QUANTS:
            raise PlanError("unknown quant %r" % (quant,))
        self.kind, self.quant = kind, quant
        self.m = _check_pos_int(m, "workload.m")
        self.n = _check_pos_int(n, "workload.n")
        self.k = _check_pos_int(k, "workload.k")
        self.threads = _check_pos_int(threads, "workload.threads")

    @classmethod
    def from_dict(cls, data: Any) -> "WorkloadSpec":
        if not isinstance(data, dict):
            raise PlanError("workload must be an object")
        missing = [k for k in ("kind", "quant", "m", "n", "k", "threads") if k not in data]
        if missing:
            raise PlanError("workload missing keys: %s" % ", ".join(missing))
        return cls(**{k: data[k] for k in ("kind", "quant", "m", "n", "k", "threads")})

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "quant": self.quant, "m": self.m, "n": self.n, "k": self.k, "threads": self.threads}


def _safe_int_token(raw: str) -> Optional[int]:
    try:
        return int(raw.strip(), 10)
    except (ValueError, OverflowError):
        return None


def detect_features_from_cpuinfo(text: str) -> Tuple[str, ...]:
    if isinstance(text, bool) or not isinstance(text, str):
        raise PlanError("cpuinfo text must be a string")
    found = set()
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        if key.strip() in ("Features", "flags"):
            found.update(FEATURE_ALIASES[t] for t in rest.split() if t in FEATURE_ALIASES)
    return tuple(sorted(found & set(KNOWN_FEATURES)))


def detect_features_from_sysctl(text: str) -> Dict[str, Any]:
    if isinstance(text, bool) or not isinstance(text, str):
        raise PlanError("sysctl text must be a string")
    found_all: set[str] = set()
    saw_arm = saw_x86 = False
    sme_svl_bits = cores = 0
    brand = ""
    for line in text.splitlines():
        m = _SYSCTL_LINE_RE.match(line)
        if not m:
            continue
        key_l, val = m.group(1).lower(), m.group(2)
        if key_l == "machdep.cpu.brand_string":
            if val.strip() and not _pb.has_control_chars(val):
                brand = val.strip()
        elif key_l in ("hw.ncpu", "hw.optional.arm.sme_max_svl_b"):
            parsed = _safe_int_token(val)
            if parsed is not None and parsed > 0:
                if key_l == "hw.ncpu":
                    cores = parsed
                else:
                    sme_svl_bits = parsed * 8
        elif key_l == "hw.optional.arm64" and _safe_int_token(val) == 1:
            saw_arm = True
        else:
            if key_l.startswith(("hw.optional.arm.", "hw.optional.neon")):
                saw_arm = True
            mapped = _SYSCTL_FEATURE_MAP.get(key_l)
            if mapped is not None:
                saw_arm = saw_arm or mapped[0] == "aarch64"
                saw_x86 = saw_x86 or mapped[0] == "x86_64"
                if _safe_int_token(val) == 1:
                    found_all.add(mapped[1])
    arch = "aarch64" if saw_arm or not saw_x86 else "x86_64"
    for src_f, dst_f in (("sme2", "sme"), ("sve2", "sve")):
        if src_f in found_all:
            found_all.add(dst_f)
    allowed = ARM_FEATURES if arch == "aarch64" else X86_FEATURES
    return {
        "schema": SCHEMA, "source": "macos_sysctl", "arch": arch,
        "features": tuple(sorted(found_all & allowed)), "extended_features": tuple(sorted(found_all)),
        "sve_vl_bits": 0, "sme_svl_bits": sme_svl_bits, "cores": cores or 1, "brand": brand,
    }


def detect_extended_features_from_cpuinfo(text: str) -> Dict[str, Any]:
    if isinstance(text, bool) or not isinstance(text, str):
        raise PlanError("cpuinfo text must be a string")
    canonical = set(detect_features_from_cpuinfo(text))
    extended = set(canonical)
    saw_arm = saw_x86 = False
    cores, brand = 0, ""
    for line in text.splitlines():
        if ":" not in line:
            continue
        k_norm, val = (p.strip() for p in line.split(":", 1))
        k_l = k_norm.lower()
        if k_l == "processor":
            cores += 1
        elif k_l in ("model name", "hardware") and not brand and val and not _pb.has_control_chars(val):
            brand = val
        elif k_norm in ("Features", "flags"):
            saw_arm = saw_arm or k_norm == "Features"
            saw_x86 = saw_x86 or k_norm == "flags"
            extended.update(_EXTENDED_CPUINFO_ALIASES[t.lower()] for t in val.split() if t.lower() in _EXTENDED_CPUINFO_ALIASES)
    if not (saw_arm or saw_x86):
        raise PlanError("cpuinfo text contains neither 'Features' nor 'flags' lines")
    arch = "x86_64" if (saw_x86 and not saw_arm) else "aarch64"
    if "avx512f" in extended:
        extended.add("avx512")
        canonical.add("avx512")
    allowed = ARM_FEATURES if arch == "aarch64" else X86_FEATURES
    return {
        "schema": SCHEMA, "source": "linux_cpuinfo", "arch": arch,
        "features": tuple(sorted(canonical & allowed)), "extended_features": tuple(sorted(extended)),
        "sve_vl_bits": 128 if "sve" in canonical else 0, "sme_svl_bits": 512 if "sme" in canonical else 0,
        "cores": cores or 1, "brand": brand,
    }


def _collect_host_info(
    sysctl_text: Optional[str], cpuinfo_text: Optional[str],
    platform_system: Optional[str], runner: Optional[Any],
) -> Dict[str, Any]:
    if sysctl_text is not None and cpuinfo_text is not None:
        raise PlanError("pass only one of sysctl_text or cpuinfo_text")
    if sysctl_text is not None:
        return detect_features_from_sysctl(sysctl_text)
    if cpuinfo_text is not None:
        return detect_extended_features_from_cpuinfo(cpuinfo_text)
    sys_name = platform.system() if platform_system is None else _check_str(platform_system, "platform_system")
    run_fn = subprocess.run if runner is None else runner
    if sys_name == "Darwin":
        proc = run_fn(["sysctl", "hw.optional", "machdep.cpu.brand_string", "hw.ncpu"], capture_output=True, text=True, timeout=10, check=False)
        combined = "%s\n%s" % (proc.stdout or "", proc.stderr or "")
        if proc.returncode != 0 and "hw.optional" not in combined:
            raise PlanError("sysctl probe failed (rc=%d)" % proc.returncode)
        return detect_features_from_sysctl(combined)
    if sys_name == "Linux":
        p = Path("/proc/cpuinfo")
        if not p.is_file():
            raise PlanError("/proc/cpuinfo is not available on this host")
        return detect_extended_features_from_cpuinfo(p.read_text(encoding="utf-8", errors="replace"))
    raise PlanError("unsupported host OS for live ISA detection: %r" % (sys_name,))


def _profile_from_info(info: Dict[str, Any], mem_bw_gbps: float) -> ArmCpuProfile:
    feats = tuple(info["features"])
    sve_vl = int(info.get("sve_vl_bits", 0))
    sme_svl = int(info.get("sme_svl_bits", 0))
    if ("sve" in feats or "sve2" in feats) and sve_vl < 128:
        sve_vl = 128
    if ("sme" in feats or "sme2" in feats) and sme_svl < 128:
        sme_svl = 512
    return ArmCpuProfile(
        name=info.get("brand") or ("host_%s" % info["arch"]),
        arch=info["arch"], cores=int(info.get("cores", 1)) or 1,
        mem_bw_gbps=mem_bw_gbps, features=feats, sve_vl_bits=sve_vl, sme_svl_bits=sme_svl,
    )


def detect_host_cpu_profile(
    *, sysctl_text: Optional[str] = None, cpuinfo_text: Optional[str] = None,
    platform_system: Optional[str] = None, mem_bw_gbps: float = 100.0, runner: Optional[Any] = None,
) -> ArmCpuProfile:
    return _profile_from_info(_collect_host_info(sysctl_text, cpuinfo_text, platform_system, runner), mem_bw_gbps)


def _parse_ggml_cpu_banner(output: str) -> Dict[str, Any]:
    raw_flags: Dict[str, int] = {}
    enabled: set[str] = set()
    banner_lines: List[str] = []
    extra = frozenset({"SSE3", "SSSE3", "AVX", "FMA", "F16C", "BMI2", "ACCELERATE", "OPENMP", "SVE_CNT"})
    for line in output.splitlines():
        matched = False
        for m in _GGML_KV_RE.finditer(line):
            name, val = m.group(1), int(m.group(2), 10)
            if name in _GGML_FEATURE_MAP or name in extra:
                matched = True
                raw_flags[name] = val
                if val > 0 and name in _GGML_FEATURE_MAP:
                    enabled.add(_GGML_FEATURE_MAP[name])
        if matched:
            banner_lines.append(line.strip())
    for src_f, dst_f in (("avx512f", "avx512"), ("sme2", "sme"), ("sve2", "sve")):
        if src_f in enabled:
            enabled.add(dst_f)
    return {"features": tuple(sorted(enabled)), "raw_flags": dict(sorted(raw_flags.items())), "banner_lines": banner_lines}


def probe_live_cpu_isa(
    bench_bin: Path | str, *, host_profile: Optional[ArmCpuProfile] = None,
    sysctl_text: Optional[str] = None, cpuinfo_text: Optional[str] = None,
    args: Optional[Sequence[str]] = None, timeout_s: float = 30.0, runner: Optional[Any] = None,
) -> Dict[str, Any]:
    bin_str = _check_str(str(bench_bin), "bench_bin")
    timeout = _check_pos_float(timeout_s, "timeout_s")
    if runner is None:
        bp = Path(bin_str)
        if not bp.is_file() or not os.access(bp, os.X_OK):
            raise PlanError("probe binary missing or not executable: %s" % bin_str)
    if host_profile is not None:
        profile, ext_feats, source = host_profile, tuple(host_profile.features), "caller"
    else:
        info = _collect_host_info(sysctl_text, cpuinfo_text, None, runner)
        ext_feats, source = tuple(info["extended_features"]), info["source"]
        profile = _profile_from_info(info, 100.0)
    probe_args: Tuple[str, ...] = (
        (() if "test-backend-ops" in Path(bin_str).name.lower() else ("--list-devices",))
        if args is None
        else tuple(_check_str(a, "args[]") for a in args)
    )
    proc = (subprocess.run if runner is None else runner)([bin_str, *probe_args], capture_output=True, text=True, timeout=timeout, check=False)
    parsed = _parse_ggml_cpu_banner("%s\n%s" % (proc.stdout or "", proc.stderr or ""))
    compiled, hw_ext, hw_canon = set(parsed["features"]), set(ext_feats), set(profile.features)
    missing_compiled, missing_extended = sorted(hw_canon - compiled), sorted(hw_ext - compiled)
    receipt: Dict[str, Any] = {
        "schema": SCHEMA, "status": "GAP" if (missing_compiled or missing_extended or proc.returncode != 0) else "PASS",
        "probe_bin": bin_str, "probe_args": list(probe_args), "returncode": int(proc.returncode),
        "host_source": source, "profile": profile.to_dict(),
        "host_features": sorted(hw_canon), "host_extended_features": sorted(hw_ext),
        "compiled_features": sorted(compiled), "missing_compiled_features": missing_compiled,
        "missing_extended_features": missing_extended,
        "cmake_flags": _cmake_flags(profile, _select_tier(profile, WorkloadSpec("quant_gemv", "q4_k", 1, 128, 4096, profile.cores))),
        "raw_ggml_flags": parsed["raw_flags"], "banner_lines": parsed["banner_lines"],
    }
    digest_src = _pb.dumps_strict_json(receipt, indent=None, sort_keys=True, ensure_ascii=True).replace(": ", ":").replace(", ", ",")
    receipt["receipt_sha256"] = hashlib.sha256(digest_src.encode("ascii")).hexdigest()
    return receipt


def _tier_supported(profile: ArmCpuProfile, tier: str) -> bool:
    if tier == "scalar":
        return True
    reqs = {
        "sme2": ("aarch64", ("sme2",), "sme"), "sme": ("aarch64", ("sme",), "sme"),
        "sve2": ("aarch64", ("sve2",), "sve"), "i8mm": ("aarch64", ("i8mm",), None),
        "dotprod": ("aarch64", ("dotprod",), None), "neon_fp16": ("aarch64", ("neon", "fp16"), None),
        "neon": ("aarch64", ("neon",), None), "avx512_vnni": ("x86_64", ("avx512_vnni",), None),
        "avx512": ("x86_64", ("avx512",), None), "avx2": ("x86_64", ("avx2",), None),
    }
    spec = reqs.get(tier)
    if spec is None or profile.arch != spec[0] or not all(f in profile.features for f in spec[1]):
        return False
    if spec[2] == "sme":
        return profile.sme_svl_bits >= 128
    if spec[2] == "sve":
        return profile.sve_vl_bits >= 128
    return True


def _tier_gating(profile: ArmCpuProfile, workload: WorkloadSpec, tier: str) -> Tuple[bool, str]:
    kind, fp_like = workload.kind, workload.quant in ("f16", "f32")
    if tier in ("sme2", "sme") and not (kind == "prefill_gemm" or (workload.n >= 4 and kind != "engram_lookup")):
        return False, "SME tiles best serve prefill_gemm or batched (n >= 4) GEMM workloads"
    if tier == "sve2" and kind == "engram_lookup":
        return False, "engram_lookup is gather-bound; SVE2 adds little over NEON"
    if tier in ("i8mm", "dotprod") and fp_like:
        return False, "%s targets int8 matvec, not %s" % (tier, workload.quant)
    if tier == "neon_fp16" and workload.quant != "f16":
        return False, "neon_fp16 requires f16 quantization"
    if tier == "avx512_vnni" and workload.quant not in ("q4_0", "q4_k", "q8_0") and kind != "prefill_gemm":
        return False, "avx512_vnni targets int8 matvec/gemm"
    return True, ""


def _select_tier(profile: ArmCpuProfile, workload: WorkloadSpec) -> str:
    return next((t for t in KERNEL_TIERS if _tier_supported(profile, t) and _tier_gating(profile, workload, t)[0]), "scalar")


def _missing_unlock_features(profile: ArmCpuProfile, workload: WorkloadSpec) -> List[str]:
    idx = KERNEL_TIERS.index(_select_tier(profile, workload))
    missing = {
        f
        for tier in KERNEL_TIERS[:idx]
        if _tier_gating(profile, workload, tier)[0] and not _tier_supported(profile, tier)
        for f in _TIER_NEEDS.get(tier, ())
        if f not in profile.features
    }
    return sorted(missing)


def _march_hint(profile: ArmCpuProfile) -> Optional[str]:
    if profile.arch != "aarch64":
        return None
    parts = ["armv8.2-a", *(f for f in ("dotprod", "fp16", "i8mm", "sve", "sve2", "sme", "sme2") if f in profile.features)]
    return "+".join(parts)


def _cmake_flags(profile: ArmCpuProfile, tier: str) -> List[str]:
    flags = ["-DGGML_NATIVE=OFF"]
    if profile.arch == "aarch64":
        flags.extend(["-DGGML_CPU_KLEIDIAI=ON", "-DCMAKE_C_FLAGS=-march=%s" % _march_hint(profile)])
    else:
        for feat, flag in (("avx512_vnni", "-DGGML_AVX512_VNNI=ON"), ("avx512", "-DGGML_AVX512=ON"), ("avx2", "-DGGML_AVX2=ON"), ("amx", "-DGGML_AMX=ON")):
            if feat in profile.features:
                flags.append(flag)
    return flags


def select_simd_kernel(profile: ArmCpuProfile, workload: WorkloadSpec) -> Dict[str, Any]:
    tier = _select_tier(profile, workload)
    baseline = "avx2" if profile.arch == "x86_64" else "neon"
    baseline_mult = TIER_SPEEDUP[baseline] if _tier_supported(profile, baseline) else 1.0
    est_mult = TIER_SPEEDUP[tier]
    speedup = est_mult / baseline_mult if baseline_mult else est_mult
    try:
        macs = float(workload.m) * float(workload.n) * float(workload.k)
        bytes_per_stream = _BYTES_PER_WEIGHT[workload.quant] * float(workload.k)
        peak_gmacs = est_mult * profile.mem_bw_gbps
        streams_per_sec = profile.mem_bw_gbps * 1e9 / bytes_per_stream
        bw_bound_gmacs = streams_per_sec * macs / 1e9
        est_gmacs = min(peak_gmacs, bw_bound_gmacs)
        parity_ratio = est_mult / X86_PARITY_SPEEDUP
    except OverflowError as exc:
        raise PlanError("overflow while estimating throughput") from exc
    if not all(math.isfinite(x) for x in (speedup, macs, bytes_per_stream, peak_gmacs, streams_per_sec, bw_bound_gmacs, est_gmacs, parity_ratio)) or bytes_per_stream <= 0.0:
        raise PlanError("non-finite throughput calculation")
    return {
        "schema": SCHEMA, "profile": profile.name, "arch": profile.arch, "workload": workload.to_dict(),
        "selected_kernel": tier, "supported_tiers": [t for t in KERNEL_TIERS if _tier_supported(profile, t)],
        "baseline_kernel": baseline, "estimated_speedup_vs_baseline": round(speedup, 4),
        "estimated_throughput_gmacs": round(est_gmacs, 4),
        "desktop_parity_ratio_vs_avx512_vnni": round(parity_ratio, 4),
        "cmake_flags": _cmake_flags(profile, tier), "march_hint": _march_hint(profile),
        "coverage_gaps": _missing_unlock_features(profile, workload),
    }


def audit_bare_metal_parity(profiles: List[ArmCpuProfile], workloads: List[WorkloadSpec]) -> Dict[str, Any]:
    if not profiles:
        raise PlanError("profiles list must be non-empty")
    if not workloads:
        raise PlanError("workloads list must be non-empty")
    matrix, tier_counts = [], {}
    worst_ratio, worst_pair = math.inf, None
    for profile in profiles:
        for workload in workloads:
            plan = select_simd_kernel(profile, workload)
            ratio = plan["desktop_parity_ratio_vs_avx512_vnni"]
            matrix.append({
                "profile": profile.name, "workload": workload.kind, "quant": workload.quant,
                "kernel": plan["selected_kernel"], "parity_ratio": ratio,
                "speedup_vs_baseline": plan["estimated_speedup_vs_baseline"], "coverage_gaps": plan["coverage_gaps"],
            })
            if ratio < worst_ratio:
                worst_ratio, worst_pair = ratio, (profile.name, workload.kind)
            tier_counts[plan["selected_kernel"]] = tier_counts.get(plan["selected_kernel"], 0) + 1
    recs = []
    for profile in profiles:
        gaps = {g for w in workloads for g in _missing_unlock_features(profile, w)}
        action = ("consider firmware/silicon with %s to unlock higher SIMD tiers" % ", ".join(sorted(gaps))) if gaps else "full tier coverage: no ISA gaps for the audited workloads"
        recs.append({"profile": profile.name, "action": action})
    return {
        "schema": SCHEMA, "profiles": [p.to_dict() for p in profiles], "workloads": [w.to_dict() for w in workloads],
        "parity_matrix": matrix, "kernel_histogram": dict(sorted(tier_counts.items())),
        "worst_parity_ratio": round(worst_ratio, 4), "worst_parity_pair": list(worst_pair) if worst_pair else None,
        "recommendations": recs,
    }


CPU_PRESETS: Dict[str, ArmCpuProfile] = {
    k: ArmCpuProfile.from_dict(v) for k, v in _pb.load_planner_catalog("arm_simd_planner.cpu_presets").items()
}


def _read_input(path: str) -> str:
    _check_str(path, "input path")
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")


def _load_json(text: str, label: str) -> Any:
    def _parse_finite_float(token: str) -> float:
        val = float(token)
        if not math.isfinite(val):
            raise PlanError("%s contains non-finite JSON float %r" % (label, token))
        return val

    try:
        return json.loads(
            text,
            object_pairs_hook=lambda pairs: _pb.reject_duplicate_json_keys(pairs),
            parse_float=_parse_finite_float,
            parse_constant=_pb.reject_json_constant,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise PlanError("%s is not valid JSON: %s" % (label, exc)) from exc


def _dump_json(data: Any) -> str:
    return _pb.dumps_strict_json(data, indent=2, sort_keys=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m tools.sandrune.arm_simd_planner", description="TP-10 ARM SIMD dispatch policy and bare-metal parity planner")
    sub = parser.add_subparsers(dest="command", required=True)
    p_sel = sub.add_parser("select", help="select kernel for one profile/workload pair")
    p_sel.add_argument("--preset", help="built-in CPU preset name")
    p_sel.add_argument("--profile-json", help="path to CPU profile JSON (use '-' for stdin)")
    p_sel.add_argument("--workload-json", help="path to workload JSON (use '-' for stdin)")
    p_sel.add_argument("--kind", choices=WORKLOAD_KINDS)
    p_sel.add_argument("--quant", choices=QUANTS)
    for flag in ("--m", "--n", "--k", "--threads"):
        p_sel.add_argument(flag, type=int)
    p_sel.add_argument("--json", action="store_true")
    p_par = sub.add_parser("parity", help="audit bare-metal parity across pairs")
    p_par.add_argument("--presets", nargs="+")
    p_par.add_argument("--kinds", nargs="+", choices=WORKLOAD_KINDS)
    p_par.add_argument("--quant", choices=QUANTS, default="q4_k")
    for flag, dflt in (("--m", 1), ("--n", 4096), ("--k", 4096), ("--threads", 4)):
        p_par.add_argument(flag, type=int, default=dflt)
    p_par.add_argument("--json", action="store_true")
    sub.add_parser("presets", help="list built-in CPU presets")
    p_prb = sub.add_parser("probe", help="probe live host ISA and optional ggml-cpu binary")
    p_prb.add_argument("--probe-bin", default=None)
    p_prb.add_argument("--sysctl-file", default=None)
    p_prb.add_argument("--cpuinfo-file", default=None)
    p_prb.add_argument("--json", action="store_true")
    return parser


def _dispatch(args: argparse.Namespace) -> Any:
    if args.command == "presets":
        print(_dump_json({"schema": SCHEMA, "presets": {k: p.to_dict() for k, p in sorted(CPU_PRESETS.items())}}))
        return 0
    if args.command == "probe":
        st = _read_input(args.sysctl_file) if args.sysctl_file else None
        ct = _read_input(args.cpuinfo_file) if args.cpuinfo_file else None
        report = probe_live_cpu_isa(args.probe_bin, sysctl_text=st, cpuinfo_text=ct) if args.probe_bin else {"schema": SCHEMA, "profile": detect_host_cpu_profile(sysctl_text=st, cpuinfo_text=ct).to_dict()}
        if args.json:
            return report
        if "status" in report:
            return "probe [%s] %s: host=%s compiled=%s missing=%s" % (
                report["status"], report["profile"]["arch"],
                ",".join(report["host_extended_features"]) or "-",
                ",".join(report["compiled_features"]) or "-",
                ",".join(report["missing_extended_features"]) or "none",
            )
        p = report["profile"]
        return "host profile: %s (%s) features=%s" % (p["name"], p["arch"], ",".join(p["features"]) or "-")
    if args.command == "select":
        if args.preset:
            if args.preset not in CPU_PRESETS:
                raise PlanError("unknown preset %r" % (args.preset,))
            profile = CPU_PRESETS[args.preset]
        elif args.profile_json:
            profile = ArmCpuProfile.from_dict(_load_json(_read_input(args.profile_json), "profile"))
        else:
            raise PlanError("select requires --preset or --profile-json")
        if args.workload_json:
            workload = WorkloadSpec.from_dict(_load_json(_read_input(args.workload_json), "workload"))
        elif args.kind and args.quant:
            workload = WorkloadSpec(
                args.kind, args.quant,
                args.m if args.m is not None else 1,
                args.n if args.n is not None else 128,
                args.k if args.k is not None else 4096,
                args.threads if args.threads is not None else 4,
            )
        else:
            raise PlanError("select requires --workload-json or --kind/--quant")
        plan = select_simd_kernel(profile, workload)
        if args.json:
            return plan
        return "\n".join([
            "profile:            %s (%s)" % (plan["profile"], plan["arch"]),
            "workload:           %s/%s m=%d n=%d k=%d" % (workload.kind, workload.quant, workload.m, workload.n, workload.k),
            "selected kernel:    %s" % plan["selected_kernel"],
            "speedup vs %s:  %.2fx" % (plan["baseline_kernel"], plan["estimated_speedup_vs_baseline"]),
            "desktop parity:     %.2f of x86_avx512_vnni" % plan["desktop_parity_ratio_vs_avx512_vnni"],
            "est. throughput:    %.2f GMAC/s" % plan["estimated_throughput_gmacs"],
            "cmake flags:        %s" % " ".join(plan["cmake_flags"]),
            "coverage gaps:      %s" % (", ".join(plan["coverage_gaps"]) if plan["coverage_gaps"] else "none"),
        ])
    if args.command == "parity":
        names = args.presets or sorted(CPU_PRESETS)
        unknown = [n for n in names if n not in CPU_PRESETS]
        if unknown:
            raise PlanError("unknown presets: %s" % ", ".join(unknown))
        profiles = [CPU_PRESETS[n] for n in names]
        workloads = [WorkloadSpec(k, args.quant, args.m, args.n, args.k, args.threads) for k in (args.kinds or list(WORKLOAD_KINDS))]
        report = audit_bare_metal_parity(profiles, workloads)
        if args.json:
            return report
        lines = ["parity audit (%s vs %s)" % (args.quant, X86_PARITY_TIER)]
        lines.extend("  %-18s %-16s %-8s %.2f parity  gaps=%s" % (r["profile"], r["workload"], r["kernel"], r["parity_ratio"], ",".join(r["coverage_gaps"]) or "-") for r in report["parity_matrix"])
        lines.append("worst parity: %.2f (%s)" % (report["worst_parity_ratio"], " / ".join(report["worst_parity_pair"])))
        lines.extend("  -> %s: %s" % (r["profile"], r["action"]) for r in report["recommendations"])
        return "\n".join(lines)
    raise PlanError("unknown command %r" % (args.command,))


def main(argv: Optional[List[str]] = None) -> int:
    return _pb.run_planner_cli(
        _build_parser, _dispatch,
        error_cls=(ValueError, OSError, UnicodeDecodeError, OverflowError),
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
