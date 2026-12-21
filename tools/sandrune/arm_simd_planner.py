#!/usr/bin/env python3
"""TP-10: ARM ISA / SME / SVE2 / i8mm / dotprod dispatch policy and
bare-metal SIMD coverage planner.

Pure Python 3 stdlib. No subprocess execution, no host filesystem reads
unless /proc/cpuinfo text is explicitly passed in.

Schema: sandrune.arm_simd_planner_tp10.v1
"""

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

SCHEMA = "sandrune.arm_simd_planner_tp10.v1"

ARCHS = ("aarch64", "x86_64")

ARM_FEATURES = frozenset({"neon", "fp16", "dotprod", "i8mm", "sve", "sve2", "sme", "sme2"})
X86_FEATURES = frozenset({"avx2", "avx512", "avx512_vnni", "amx"})

KNOWN_FEATURES = tuple(sorted(ARM_FEATURES | X86_FEATURES))

FEATURE_ALIASES = {
    "asimd": "neon",
    "asimddp": "dotprod",
    "asimdhp": "fp16",
    "asimdfhm": "fp16",
    "fphp": "fp16",
    "simdhp": "fp16",
    "sve": "sve",
    "sve2": "sve2",
    "sme": "sme",
    "sme2": "sme2",
    "i8mm": "i8mm",
    "dotprod": "dotprod",
    "bf16": "bf16",
    "neon": "neon",
    "fp16": "fp16",
    "avx2": "avx2",
    "avx512f": "avx512",
    "avx512bw": "avx512",
    "avx512vl": "avx512",
    "avx512vnni": "avx512_vnni",
    "avx512_vnni": "avx512_vnni",
    "amx": "amx",
    "amx_int8": "amx",
    "amx-bf16": "amx",
}

WORKLOAD_KINDS = (
    "engram_lookup",
    "moe_cpu_offload",
    "draft_decode",
    "quant_gemv",
    "prefill_gemm",
)

QUANTS = ("q4_0", "q4_k", "q8_0", "iq4_nl", "f16", "f32")

KERNEL_TIERS = (
    "sme2",
    "sme",
    "sve2",
    "i8mm",
    "dotprod",
    "neon_fp16",
    "neon",
    "avx512_vnni",
    "avx512",
    "avx2",
    "scalar",
)

# Deterministic estimated multipliers vs scalar for an int8 matvec-class op.
# These are policy priors, not measured numbers; the planner is a coverage
# and dispatch advisor.
TIER_SPEEDUP = {
    "sme2": 16.0,
    "sme": 14.0,
    "sve2": 8.0,
    "i8mm": 6.0,
    "dotprod": 4.0,
    "neon_fp16": 3.0,
    "neon": 2.0,
    "avx512_vnni": 8.0,
    "avx512": 6.0,
    "avx2": 3.0,
    "scalar": 1.0,
}

# x86 desktop-parity reference tier and its multiplier.
X86_PARITY_TIER = "avx512_vnni"
X86_PARITY_SPEEDUP = TIER_SPEEDUP[X86_PARITY_TIER]


class PlanError(ValueError):
    """Fail-closed planning/validation error."""


def _check_str(value: Any, label: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str):
        raise PlanError("%s must be a string, got %r" % (label, type(value).__name__))
    if not value or value.strip() == "":
        raise PlanError("%s must be non-empty" % label)
    for ch in value:
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise PlanError("%s contains control characters" % label)
    return value


def _check_pos_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise PlanError("%s must be an int, got bool" % label)
    if not isinstance(value, int):
        raise PlanError("%s must be an int, got %r" % (label, type(value).__name__))
    if value < 1:
        raise PlanError("%s must be >= 1" % label)
    return value


def _check_pos_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise PlanError("%s must be a float, got bool" % label)
    if isinstance(value, int):
        try:
            value = float(value)
        except OverflowError:
            raise PlanError("%s overflowed converting to float" % label)
    if not isinstance(value, float):
        raise PlanError("%s must be a float, got %r" % (label, type(value).__name__))
    try:
        if not math.isfinite(value):
            raise PlanError("%s must be finite" % label)
    except OverflowError:
        raise PlanError("%s overflowed while checking finiteness" % label)
    if value <= 0.0:
        raise PlanError("%s must be > 0" % label)
    return value


def _check_vl(value: Any, label: str, required: bool) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanError("%s must be an int, got %r" % (label, type(value).__name__))
    try:
        if value < 0 or value > 10**6:
            raise PlanError("%s out of range" % label)
    except OverflowError:
        raise PlanError("%s overflowed" % label)
    if value == 0:
        if required:
            raise PlanError("%s must be set (non-zero)" % label)
        return 0
    if value < 128 or value > 2048 or value % 128 != 0:
        raise PlanError("%s must be a multiple of 128 within 128..2048" % label)
    return value


def _canonical_features(raw: Any, label: str) -> Tuple[str, ...]:
    if isinstance(raw, (list, tuple, frozenset, set)):
        items = list(raw)
    else:
        raise PlanError("%s must be a list/tuple/set of feature names" % label)
    out = []
    for item in items:
        name = _check_str(item, "%s entry" % label)
        if name not in KNOWN_FEATURES:
            raise PlanError("unknown SIMD feature %r in %s" % (name, label))
        out.append(name)
    return tuple(sorted(set(out)))


def _has(profile: "ArmCpuProfile", feature: str) -> bool:
    return feature in profile.features


class ArmCpuProfile:
    """Validated CPU capability profile."""

    __slots__ = (
        "name",
        "arch",
        "cores",
        "mem_bw_gbps",
        "features",
        "sve_vl_bits",
        "sme_svl_bits",
    )

    def __init__(
        self,
        name: str,
        arch: str,
        cores: int,
        mem_bw_gbps: float,
        features: Any,
        sve_vl_bits: int = 0,
        sme_svl_bits: int = 0,
    ) -> None:
        self.name = _check_str(name, "profile.name")
        if arch not in ARCHS:
            raise PlanError("unknown arch %r" % (arch,))
        self.arch = arch
        self.cores = _check_pos_int(cores, "profile.cores")
        try:
            self.mem_bw_gbps = _check_pos_float(mem_bw_gbps, "profile.mem_bw_gbps")
        except OverflowError:
            raise PlanError("profile.mem_bw_gbps overflowed")
        self.features = _canonical_features(features, "profile.features")

        allowed_features = ARM_FEATURES if self.arch == "aarch64" else X86_FEATURES
        disallowed = [f for f in self.features if f not in allowed_features]
        if disallowed:
            raise PlanError(
                "%s profile cannot declare features: %s"
                % (self.arch, ", ".join(disallowed))
            )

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
            name=data["name"],
            arch=data["arch"],
            cores=data["cores"],
            mem_bw_gbps=data["mem_bw_gbps"],
            features=data["features"],
            sve_vl_bits=data.get("sve_vl_bits", 0),
            sme_svl_bits=data.get("sme_svl_bits", 0),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "cores": self.cores,
            "mem_bw_gbps": self.mem_bw_gbps,
            "features": list(self.features),
            "sve_vl_bits": self.sve_vl_bits,
            "sme_svl_bits": self.sme_svl_bits,
        }


class WorkloadSpec:
    """Validated workload descriptor."""

    __slots__ = ("kind", "quant", "m", "n", "k", "threads")

    def __init__(
        self,
        kind: str,
        quant: str,
        m: int,
        n: int,
        k: int,
        threads: int,
    ) -> None:
        if kind not in WORKLOAD_KINDS:
            raise PlanError("unknown workload kind %r" % (kind,))
        self.kind = kind
        if quant not in QUANTS:
            raise PlanError("unknown quant %r" % (quant,))
        self.quant = quant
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
        return cls(
            kind=data["kind"],
            quant=data["quant"],
            m=data["m"],
            n=data["n"],
            k=data["k"],
            threads=data["threads"],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "quant": self.quant,
            "m": self.m,
            "n": self.n,
            "k": self.k,
            "threads": self.threads,
        }


def detect_features_from_cpuinfo(text: str) -> Tuple[str, ...]:
    """Parse /proc/cpuinfo style text and return the canonical feature subset.

    Handles both ARM ``Features`` lines and x86 ``flags`` lines. Pure parser:
    never touches the host filesystem.
    """
    if isinstance(text, bool) or not isinstance(text, str):
        raise PlanError("cpuinfo text must be a string")
    found = set()
    for line in text.splitlines():
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        if key.strip() not in ("Features", "flags"):
            continue
        tokens = rest.split()
        for token in tokens:
            canonical = FEATURE_ALIASES.get(token)
            if canonical is not None:
                found.add(canonical)
    return tuple(sorted(found & set(KNOWN_FEATURES)))


_SYSCTL_LINE_RE = re.compile(r"^\s*([A-Za-z0-9._-]+)\s*[:=]\s*(.*?)\s*$")
_GGML_KV_RE = re.compile(r"\b([A-Z][A-Z0-9_]+)\s*=\s*([0-9]+)\b")
_SYSCTL_FEATURE_MAP: Dict[str, Tuple[str, str]] = {
    "hw.optional.arm.advsimd": ("aarch64", "neon"),
    "hw.optional.neon": ("aarch64", "neon"),
    "hw.optional.arm.feat_fp16": ("aarch64", "fp16"),
    "hw.optional.neon_fp16": ("aarch64", "fp16"),
    "hw.optional.arm.feat_bf16": ("aarch64", "bf16"),
    "hw.optional.arm.feat_dotprod": ("aarch64", "dotprod"),
    "hw.optional.arm.feat_i8mm": ("aarch64", "i8mm"),
    "hw.optional.arm.feat_sme": ("aarch64", "sme"),
    "hw.optional.arm.feat_sme2": ("aarch64", "sme2"),
    "hw.optional.avx2_0": ("x86_64", "avx2"),
    "hw.optional.avx512f": ("x86_64", "avx512"),
    "hw.optional.avx512bw": ("x86_64", "avx512"),
    "hw.optional.avx512vl": ("x86_64", "avx512"),
    "hw.optional.avx512vnni": ("x86_64", "avx512_vnni"),
    "hw.optional.avx512bf16": ("x86_64", "avx512_bf16"),
}
_EXTENDED_CPUINFO_ALIASES: Dict[str, str] = {
    "avx512f": "avx512f",
    "avx512_bf16": "avx512_bf16",
    "avx512bf16": "avx512_bf16",
    "avx_vnni": "avx_vnni",
    "avxvnni": "avx_vnni",
    "bf16": "bf16",
}
_GGML_FEATURE_MAP: Dict[str, str] = {
    "NEON": "neon",
    "FP16_VA": "fp16",
    "FP16": "fp16",
    "BF16": "bf16",
    "DOTPROD": "dotprod",
    "MATMUL_INT8": "i8mm",
    "I8MM": "i8mm",
    "SVE": "sve",
    "SVE2": "sve2",
    "SME": "sme",
    "SME2": "sme2",
    "AVX2": "avx2",
    "AVX512": "avx512",
    "AVX512F": "avx512f",
    "AVX512_VNNI": "avx512_vnni",
    "AVX512_BF16": "avx512_bf16",
    "AMX_INT8": "amx",
    "AMX_BF16": "amx",
    "AMX": "amx",
}


def _safe_int_token(raw: str) -> Optional[int]:
    try:
        return int(raw.strip(), 10)
    except (ValueError, OverflowError):
        return None


def detect_features_from_sysctl(text: str) -> Dict[str, Any]:
    """Parse macOS ``sysctl -a hw.optional`` text into structured ARM64/x86_64 ISA facts."""
    if isinstance(text, bool) or not isinstance(text, str):
        raise PlanError("sysctl text must be a string")
    found_all = set()
    saw_arm = False
    saw_x86 = False
    sme_svl_bits = 0
    cores = 0
    brand = ""

    for line in text.splitlines():
        m = _SYSCTL_LINE_RE.match(line)
        if not m:
            continue
        key_l = m.group(1).lower()
        val = m.group(2)
        if key_l == "machdep.cpu.brand_string":
            if val.strip() and not any(ord(c) < 0x20 or ord(c) == 0x7F for c in val):
                brand = val.strip()
            continue
        if key_l == "hw.ncpu":
            parsed = _safe_int_token(val)
            if parsed is not None and parsed > 0:
                cores = parsed
            continue
        if key_l == "hw.optional.arm.sme_max_svl_b":
            parsed = _safe_int_token(val)
            if parsed is not None and parsed > 0:
                sme_svl_bits = parsed * 8
            continue
        if key_l == "hw.optional.arm64":
            if _safe_int_token(val) == 1:
                saw_arm = True
            continue
        if key_l.startswith("hw.optional.arm.") or key_l.startswith("hw.optional.neon"):
            saw_arm = True
        mapped = _SYSCTL_FEATURE_MAP.get(key_l)
        if mapped is not None:
            m_arch, feat = mapped
            if m_arch == "aarch64":
                saw_arm = True
            else:
                saw_x86 = True
            if _safe_int_token(val) == 1:
                found_all.add(feat)

    arch = "aarch64" if saw_arm or not saw_x86 else "x86_64"
    if "sme2" in found_all:
        found_all.add("sme")
    if "sve2" in found_all:
        found_all.add("sve")
    allowed = ARM_FEATURES if arch == "aarch64" else X86_FEATURES
    canonical = tuple(sorted(found_all & allowed))
    return {
        "schema": SCHEMA,
        "source": "macos_sysctl",
        "arch": arch,
        "features": canonical,
        "extended_features": tuple(sorted(found_all)),
        "sve_vl_bits": 0,
        "sme_svl_bits": sme_svl_bits,
        "cores": cores or 1,
        "brand": brand,
    }


def detect_extended_features_from_cpuinfo(text: str) -> Dict[str, Any]:
    """Parse /proc/cpuinfo returning arch, canonical features, and extended flags."""
    if isinstance(text, bool) or not isinstance(text, str):
        raise PlanError("cpuinfo text must be a string")
    canonical = set(detect_features_from_cpuinfo(text))
    extended = set(canonical)
    saw_arm = False
    saw_x86 = False
    cores = 0
    brand = ""
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        k_norm = key.strip()
        k_l = k_norm.lower()
        val = rest.strip()
        if k_l == "processor":
            cores += 1
        elif k_l in ("model name", "hardware") and not brand:
            if val and not any(ord(c) < 0x20 or ord(c) == 0x7F for c in val):
                brand = val
        elif k_norm == "Features":
            saw_arm = True
            for tok in val.split():
                ext = _EXTENDED_CPUINFO_ALIASES.get(tok.lower())
                if ext is not None:
                    extended.add(ext)
        elif k_norm == "flags":
            saw_x86 = True
            for tok in val.split():
                ext = _EXTENDED_CPUINFO_ALIASES.get(tok.lower())
                if ext is not None:
                    extended.add(ext)
    if saw_x86 and not saw_arm:
        arch = "x86_64"
    elif saw_arm:
        arch = "aarch64"
    else:
        raise PlanError("cpuinfo text contains neither 'Features' nor 'flags' lines")
    if "avx512f" in extended:
        extended.add("avx512")
        canonical.add("avx512")
    allowed = ARM_FEATURES if arch == "aarch64" else X86_FEATURES
    return {
        "schema": SCHEMA,
        "source": "linux_cpuinfo",
        "arch": arch,
        "features": tuple(sorted(canonical & allowed)),
        "extended_features": tuple(sorted(extended)),
        "sve_vl_bits": 128 if "sve" in canonical else 0,
        "sme_svl_bits": 512 if "sme" in canonical else 0,
        "cores": cores or 1,
        "brand": brand,
    }


def detect_host_cpu_profile(
    *,
    sysctl_text: Optional[str] = None,
    cpuinfo_text: Optional[str] = None,
    platform_system: Optional[str] = None,
    mem_bw_gbps: float = 100.0,
    runner: Optional[Any] = None,
) -> ArmCpuProfile:
    """Build a live ArmCpuProfile from macOS sysctl or Linux /proc/cpuinfo."""
    if sysctl_text is not None and cpuinfo_text is not None:
        raise PlanError("pass only one of sysctl_text or cpuinfo_text")
    if sysctl_text is not None:
        info = detect_features_from_sysctl(sysctl_text)
    elif cpuinfo_text is not None:
        info = detect_extended_features_from_cpuinfo(cpuinfo_text)
    else:
        sys_name = platform.system() if platform_system is None else _check_str(platform_system, "platform_system")
        run_fn = subprocess.run if runner is None else runner
        if sys_name == "Darwin":
            cmd = ["sysctl", "hw.optional", "machdep.cpu.brand_string", "hw.ncpu"]
            proc = run_fn(cmd, capture_output=True, text=True, timeout=10, check=False)
            combined = "%s\n%s" % (proc.stdout or "", proc.stderr or "")
            if proc.returncode != 0 and "hw.optional" not in combined:
                raise PlanError("sysctl probe failed (rc=%d)" % proc.returncode)
            info = detect_features_from_sysctl(combined)
        elif sys_name == "Linux":
            p = Path("/proc/cpuinfo")
            if not p.is_file():
                raise PlanError("/proc/cpuinfo is not available on this host")
            info = detect_extended_features_from_cpuinfo(p.read_text(encoding="utf-8", errors="replace"))
        else:
            raise PlanError("unsupported host OS for live ISA detection: %r" % (sys_name,))

    feats = tuple(info["features"])
    sve_vl = int(info.get("sve_vl_bits", 0))
    sme_svl = int(info.get("sme_svl_bits", 0))
    if ("sve" in feats or "sve2" in feats) and sve_vl < 128:
        sve_vl = 128
    if ("sme" in feats or "sme2" in feats) and sme_svl < 128:
        sme_svl = 512
    name = info.get("brand") or ("host_%s" % info["arch"])
    return ArmCpuProfile(
        name=name,
        arch=info["arch"],
        cores=int(info.get("cores", 1)) or 1,
        mem_bw_gbps=mem_bw_gbps,
        features=feats,
        sve_vl_bits=sve_vl,
        sme_svl_bits=sme_svl,
    )


def _parse_ggml_cpu_banner(output: str) -> Dict[str, Any]:
    raw_flags: Dict[str, int] = {}
    enabled = set()
    banner_lines: List[str] = []
    for line in output.splitlines():
        matched = False
        for m in _GGML_KV_RE.finditer(line):
            name = m.group(1)
            val = int(m.group(2), 10)
            if name in _GGML_FEATURE_MAP or name in ("SSE3", "SSSE3", "AVX", "FMA", "F16C", "BMI2", "ACCELERATE", "OPENMP", "SVE_CNT"):
                matched = True
                raw_flags[name] = val
                if val > 0 and name in _GGML_FEATURE_MAP:
                    enabled.add(_GGML_FEATURE_MAP[name])
        if matched:
            banner_lines.append(line.strip())
    if "avx512f" in enabled:
        enabled.add("avx512")
    if "sme2" in enabled:
        enabled.add("sme")
    if "sve2" in enabled:
        enabled.add("sve")
    return {
        "features": tuple(sorted(enabled)),
        "raw_flags": dict(sorted(raw_flags.items())),
        "banner_lines": banner_lines,
    }


def probe_live_cpu_isa(
    bench_bin: Path | str,
    *,
    host_profile: Optional[ArmCpuProfile] = None,
    sysctl_text: Optional[str] = None,
    cpuinfo_text: Optional[str] = None,
    args: Optional[Sequence[str]] = None,
    timeout_s: float = 30.0,
    runner: Optional[Any] = None,
) -> Dict[str, Any]:
    """Probe a compiled llama-bench / test-backend-ops binary against live host ISA."""
    bin_str = _check_str(str(bench_bin), "bench_bin")
    timeout = _check_pos_float(timeout_s, "timeout_s")
    if runner is None:
        bin_path = Path(bin_str)
        if not bin_path.is_file() or not os.access(bin_path, os.X_OK):
            raise PlanError("probe binary missing or not executable: %s" % bin_str)

    if host_profile is not None:
        profile = host_profile
        ext_feats = tuple(profile.features)
        source = "caller"
    elif sysctl_text is not None:
        info = detect_features_from_sysctl(sysctl_text)
        ext_feats = tuple(info["extended_features"])
        source = info["source"]
        profile = detect_host_cpu_profile(sysctl_text=sysctl_text)
    elif cpuinfo_text is not None:
        info = detect_extended_features_from_cpuinfo(cpuinfo_text)
        ext_feats = tuple(info["extended_features"])
        source = info["source"]
        profile = detect_host_cpu_profile(cpuinfo_text=cpuinfo_text)
    else:
        sys_name = platform.system()
        run_fn = subprocess.run if runner is None else runner
        if sys_name == "Darwin":
            proc_s = run_fn(["sysctl", "hw.optional", "machdep.cpu.brand_string", "hw.ncpu"],
                            capture_output=True, text=True, timeout=10, check=False)
            stext = "%s\n%s" % (proc_s.stdout or "", proc_s.stderr or "")
            info = detect_features_from_sysctl(stext)
            ext_feats = tuple(info["extended_features"])
            source = info["source"]
            profile = detect_host_cpu_profile(sysctl_text=stext)
        elif sys_name == "Linux":
            ctext = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            info = detect_extended_features_from_cpuinfo(ctext)
            ext_feats = tuple(info["extended_features"])
            source = info["source"]
            profile = detect_host_cpu_profile(cpuinfo_text=ctext)
        else:
            raise PlanError("unsupported host OS for live ISA detection: %r" % (sys_name,))

    if args is None:
        base_name = Path(bin_str).name.lower()
        probe_args: Tuple[str, ...] = () if "test-backend-ops" in base_name else ("--list-devices",)
    else:
        probe_args = tuple(_check_str(a, "args[]") for a in args)

    run_fn = subprocess.run if runner is None else runner
    proc = run_fn([bin_str, *probe_args], capture_output=True, text=True, timeout=timeout, check=False)
    combined = "%s\n%s" % (proc.stdout or "", proc.stderr or "")
    parsed = _parse_ggml_cpu_banner(combined)

    compiled = set(parsed["features"])
    hw_ext = set(ext_feats)
    hw_canon = set(profile.features)
    missing_compiled = sorted(hw_canon - compiled)
    missing_extended = sorted(hw_ext - compiled)
    status = "GAP" if (missing_compiled or missing_extended or proc.returncode != 0) else "PASS"

    receipt: Dict[str, Any] = {
        "schema": SCHEMA,
        "status": status,
        "probe_bin": bin_str,
        "probe_args": list(probe_args),
        "returncode": int(proc.returncode),
        "host_source": source,
        "profile": profile.to_dict(),
        "host_features": list(sorted(hw_canon)),
        "host_extended_features": list(sorted(hw_ext)),
        "compiled_features": list(sorted(compiled)),
        "missing_compiled_features": missing_compiled,
        "missing_extended_features": missing_extended,
        "cmake_flags": _cmake_flags(profile, _select_tier(profile, WorkloadSpec("quant_gemv", "q4_k", 1, 128, 4096, profile.cores))),
        "raw_ggml_flags": parsed["raw_flags"],
        "banner_lines": parsed["banner_lines"],
    }
    digest_src = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    receipt["receipt_sha256"] = hashlib.sha256(digest_src.encode("ascii")).hexdigest()
    return receipt


def _tier_supported(profile: ArmCpuProfile, tier: str) -> bool:
    if tier == "sme2":
        return profile.arch == "aarch64" and "sme2" in profile.features and profile.sme_svl_bits >= 128
    if tier == "sme":
        return profile.arch == "aarch64" and "sme" in profile.features and profile.sme_svl_bits >= 128
    if tier == "sve2":
        return profile.arch == "aarch64" and "sve2" in profile.features and profile.sve_vl_bits >= 128
    if tier == "i8mm":
        return profile.arch == "aarch64" and "i8mm" in profile.features
    if tier == "dotprod":
        return profile.arch == "aarch64" and "dotprod" in profile.features
    if tier == "neon_fp16":
        return profile.arch == "aarch64" and "neon" in profile.features and "fp16" in profile.features
    if tier == "neon":
        return profile.arch == "aarch64" and "neon" in profile.features
    if tier == "avx512_vnni":
        return profile.arch == "x86_64" and "avx512_vnni" in profile.features
    if tier == "avx512":
        return profile.arch == "x86_64" and "avx512" in profile.features
    if tier == "avx2":
        return profile.arch == "x86_64" and "avx2" in profile.features
    if tier == "scalar":
        return True
    return False


def _tier_gating(profile: ArmCpuProfile, workload: WorkloadSpec, tier: str) -> Tuple[bool, str]:
    """Second-stage policy gate: does this tier suit this workload?"""
    kind = workload.kind
    batched = workload.n >= 4
    int8_mat = workload.quant in ("q4_0", "q4_k", "q8_0")
    fp_like = workload.quant in ("f16", "f32")

    if tier in ("sme2", "sme"):
        if not (kind == "prefill_gemm" or (batched and kind != "engram_lookup")):
            return False, "SME tiles best serve prefill_gemm or batched (n >= 4) GEMM workloads"
    elif tier == "sve2":
        if kind == "engram_lookup":
            return False, "engram_lookup is gather-bound; SVE2 adds little over NEON"
    elif tier == "i8mm":
        if fp_like:
            return False, "i8mm targets int8 matvec / MoE expert loads, not %s" % workload.quant
    elif tier == "dotprod":
        if fp_like:
            return False, "dotprod targets int8 dot products, not %s" % workload.quant
    elif tier == "neon_fp16":
        if workload.quant != "f16":
            return False, "neon_fp16 requires f16 quantization"
    elif tier == "avx512_vnni":
        if not int8_mat and kind != "prefill_gemm":
            return False, "avx512_vnni targets int8 matvec/gemm"
    return True, ""


def _select_tier(profile: ArmCpuProfile, workload: WorkloadSpec) -> str:
    for tier in KERNEL_TIERS:
        if _tier_supported(profile, tier) and _tier_gating(profile, workload, tier)[0]:
            return tier
    return "scalar"


def _missing_unlock_features(profile: ArmCpuProfile, workload: WorkloadSpec) -> List[str]:
    selected = _select_tier(profile, workload)
    idx = KERNEL_TIERS.index(selected)
    missing: List[str] = []
    for tier in KERNEL_TIERS[:idx]:
        if not _tier_gating(profile, workload, tier)[0]:
            continue
        if _tier_supported(profile, tier):
            continue
        needs = {
            "sme2": ("sme2",),
            "sme": ("sme",),
            "sve2": ("sve2",),
            "i8mm": ("i8mm",),
            "dotprod": ("dotprod",),
            "avx512_vnni": ("avx512_vnni",),
        }.get(tier, ())
        for feature in needs:
            if feature not in profile.features:
                missing.append(feature)
    return sorted(set(missing))


def _cmake_flags(profile: ArmCpuProfile, tier: str) -> List[str]:
    flags = ["-DGGML_NATIVE=OFF"]
    if profile.arch == "aarch64":
        flags.append("-DGGML_CPU_KLEIDIAI=ON")
        march = "armv8.2-a"
        if "dotprod" in profile.features:
            march += "+dotprod"
        if "fp16" in profile.features:
            march += "+fp16"
        if "i8mm" in profile.features:
            march += "+i8mm"
        if "sve" in profile.features:
            march += "+sve"
        if "sve2" in profile.features:
            march += "+sve2"
        if "sme" in profile.features:
            march += "+sme"
        if "sme2" in profile.features:
            march += "+sme2"
        flags.append("-DCMAKE_C_FLAGS=-march=%s" % march)
    else:
        if "avx512_vnni" in profile.features:
            flags.append("-DGGML_AVX512_VNNI=ON")
        if "avx512" in profile.features:
            flags.append("-DGGML_AVX512=ON")
        if "avx2" in profile.features:
            flags.append("-DGGML_AVX2=ON")
        if "amx" in profile.features:
            flags.append("-DGGML_AMX=ON")
    return flags


def _macs(workload: WorkloadSpec) -> float:
    try:
        return float(workload.m) * float(workload.n) * float(workload.k)
    except OverflowError:
        raise PlanError("workload dims overflow while computing MACs")


def select_simd_kernel(profile: ArmCpuProfile, workload: WorkloadSpec) -> Dict[str, Any]:
    """Select the best supported SIMD tier and derive planning metadata."""
    tier = _select_tier(profile, workload)
    baseline = "avx2" if profile.arch == "x86_64" else "neon"
    baseline_key = "avx2" if baseline == "avx2" else "neon"
    baseline_supported = _tier_supported(profile, baseline_key)
    baseline_mult = TIER_SPEEDUP[baseline_key] if baseline_supported else 1.0

    est_mult = TIER_SPEEDUP[tier]
    speedup_vs_baseline = est_mult / baseline_mult if baseline_mult else est_mult
    if not math.isfinite(speedup_vs_baseline):
        raise PlanError("non-finite speedup_vs_baseline")

    macs = _macs(workload)
    if not math.isfinite(macs):
        raise PlanError("non-finite workload MAC count")
    # Deterministic throughput model: peak = tier_mult * mem_bw as a stand-in
    # for int8 MACs/s, capped by bandwidth-feasible streams.
    try:
        peak_gmacs = est_mult * profile.mem_bw_gbps
        bytes_per_stream = _stream_bytes(workload.quant, workload.k)
        if not math.isfinite(bytes_per_stream) or bytes_per_stream <= 0.0:
            raise PlanError("non-finite or non-positive bytes_per_stream")
        bw_gbps = profile.mem_bw_gbps
        streams_per_sec = bw_gbps * 1e9 / bytes_per_stream
        bw_bound_gmacs = streams_per_sec * macs / 1e9
        if not (
            math.isfinite(peak_gmacs)
            and math.isfinite(streams_per_sec)
            and math.isfinite(bw_bound_gmacs)
        ):
            raise PlanError("non-finite throughput calculation")
        est_gmacs = min(peak_gmacs, bw_bound_gmacs)
    except OverflowError:
        raise PlanError("overflow while estimating throughput")
    if not math.isfinite(est_gmacs):
        raise PlanError("non-finite estimated throughput")

    parity_ratio = est_mult / X86_PARITY_SPEEDUP
    if not math.isfinite(parity_ratio):
        raise PlanError("non-finite parity_ratio")

    return {
        "schema": SCHEMA,
        "profile": profile.name,
        "arch": profile.arch,
        "workload": workload.to_dict(),
        "selected_kernel": tier,
        "supported_tiers": [t for t in KERNEL_TIERS if _tier_supported(profile, t)],
        "baseline_kernel": baseline,
        "estimated_speedup_vs_baseline": round(speedup_vs_baseline, 4),
        "estimated_throughput_gmacs": round(est_gmacs, 4),
        "desktop_parity_ratio_vs_avx512_vnni": round(parity_ratio, 4),
        "cmake_flags": _cmake_flags(profile, tier),
        "march_hint": _march_hint(profile),
        "coverage_gaps": _missing_unlock_features(profile, workload),
    }


def _stream_bytes(quant: str, k: int) -> float:
    bytes_per_weight = {
        "q4_0": 0.5625,  # 4.5 bits/weight incl. block scales
        "q4_k": 0.5625,
        "q8_0": 1.0625,
        "iq4_nl": 0.5625,
        "f16": 2.0,
        "f32": 4.0,
    }[quant]
    try:
        return bytes_per_weight * float(k)
    except OverflowError:
        raise PlanError("overflow while computing stream bytes")


def _march_hint(profile: ArmCpuProfile) -> Optional[str]:
    if profile.arch != "aarch64":
        return None
    parts = ["armv8.2-a"]
    if "dotprod" in profile.features:
        parts.append("dotprod")
    if "fp16" in profile.features:
        parts.append("fp16")
    if "i8mm" in profile.features:
        parts.append("i8mm")
    if "sve" in profile.features:
        parts.append("sve")
    if "sve2" in profile.features:
        parts.append("sve2")
    if "sme" in profile.features:
        parts.append("sme")
    if "sme2" in profile.features:
        parts.append("sme2")
    return "+".join(parts)


def audit_bare_metal_parity(
    profiles: List[ArmCpuProfile],
    workloads: List[WorkloadSpec],
) -> Dict[str, Any]:
    """Evaluate every (profile, workload) pair and report parity."""
    if not profiles:
        raise PlanError("profiles list must be non-empty")
    if not workloads:
        raise PlanError("workloads list must be non-empty")

    matrix = []
    worst_ratio = math.inf
    worst_pair = None
    tier_counts: Dict[str, int] = {}

    for profile in profiles:
        for workload in workloads:
            plan = select_simd_kernel(profile, workload)
            ratio = plan["desktop_parity_ratio_vs_avx512_vnni"]
            matrix.append(
                {
                    "profile": profile.name,
                    "workload": workload.kind,
                    "quant": workload.quant,
                    "kernel": plan["selected_kernel"],
                    "parity_ratio": ratio,
                    "speedup_vs_baseline": plan["estimated_speedup_vs_baseline"],
                    "coverage_gaps": plan["coverage_gaps"],
                }
            )
            try:
                if ratio < worst_ratio:
                    worst_ratio = ratio
                    worst_pair = (profile.name, workload.kind)
            except OverflowError:
                raise PlanError("overflow while comparing parity ratios")
            tier_counts[plan["selected_kernel"]] = tier_counts.get(plan["selected_kernel"], 0) + 1

    recommendations = []
    for profile in profiles:
        gaps = set()
        for workload in workloads:
            gaps.update(_missing_unlock_features(profile, workload))
        if gaps:
            recommendations.append(
                {
                    "profile": profile.name,
                    "action": "consider firmware/silicon with %s to unlock higher SIMD tiers"
                    % ", ".join(sorted(gaps)),
                }
            )
        else:
            recommendations.append(
                {
                    "profile": profile.name,
                    "action": "full tier coverage: no ISA gaps for the audited workloads",
                }
            )

    return {
        "schema": SCHEMA,
        "profiles": [p.to_dict() for p in profiles],
        "workloads": [w.to_dict() for w in workloads],
        "parity_matrix": matrix,
        "kernel_histogram": dict(sorted(tier_counts.items())),
        "worst_parity_ratio": round(worst_ratio, 4),
        "worst_parity_pair": list(worst_pair) if worst_pair else None,
        "recommendations": recommendations,
    }


CPU_PRESETS: Dict[str, ArmCpuProfile] = {
    "apple_m1": ArmCpuProfile(
        name="apple_m1",
        arch="aarch64",
        cores=8,
        mem_bw_gbps=68.25,
        features=("neon", "fp16", "dotprod"),
    ),
    "apple_m2": ArmCpuProfile(
        name="apple_m2",
        arch="aarch64",
        cores=8,
        mem_bw_gbps=100.0,
        features=("neon", "fp16", "dotprod"),
    ),
    "apple_m3": ArmCpuProfile(
        name="apple_m3",
        arch="aarch64",
        cores=8,
        mem_bw_gbps=100.0,
        features=("neon", "fp16", "dotprod"),
    ),
    "apple_m4": ArmCpuProfile(
        name="apple_m4",
        arch="aarch64",
        cores=10,
        mem_bw_gbps=120.0,
        features=("neon", "fp16", "dotprod", "i8mm", "sme", "sme2"),
        sme_svl_bits=512,
    ),
    "neoverse_v2_grace": ArmCpuProfile(
        name="neoverse_v2_grace",
        arch="aarch64",
        cores=72,
        mem_bw_gbps=480.0,
        features=("neon", "fp16", "dotprod", "i8mm", "sve", "sve2"),
        sve_vl_bits=128,
    ),
    "jetson_orin": ArmCpuProfile(
        name="jetson_orin",
        arch="aarch64",
        cores=12,
        mem_bw_gbps=204.8,
        features=("neon", "fp16", "dotprod", "i8mm"),
    ),
    "x86_avx512_vnni": ArmCpuProfile(
        name="x86_avx512_vnni",
        arch="x86_64",
        cores=16,
        mem_bw_gbps=200.0,
        features=("avx2", "avx512", "avx512_vnni"),
    ),
}


def _load_json(text: str, label: str) -> Any:
    def _reject_constant(name: str) -> float:
        raise PlanError("%s contains non-standard JSON constant %s" % (label, name))

    def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        for key, val in pairs:
            if key in obj:
                raise PlanError("%s contains duplicate JSON key %r" % (label, key))
            obj[key] = val
        return obj

    def _parse_finite_float(token: str) -> float:
        val = float(token)
        if not math.isfinite(val):
            raise PlanError("%s contains non-finite JSON float %r" % (label, token))
        return val

    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_float=_parse_finite_float,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise PlanError("%s is not valid JSON: %s" % (label, exc))


def _dump_json(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.arm_simd_planner",
        description="TP-10 ARM SIMD dispatch policy and bare-metal parity planner",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_select = sub.add_parser("select", help="select kernel for one profile/workload pair")
    p_select.add_argument("--preset", help="built-in CPU preset name")
    p_select.add_argument("--profile-json", help="path to CPU profile JSON (use '-' for stdin)")
    p_select.add_argument("--workload-json", help="path to workload JSON (use '-' for stdin)")
    p_select.add_argument(
        "--kind", choices=WORKLOAD_KINDS, help="workload kind for inline workload"
    )
    p_select.add_argument(
        "--quant", choices=QUANTS, help="quantization for inline workload"
    )
    p_select.add_argument("--m", type=int, help="m rows for inline workload")
    p_select.add_argument("--n", type=int, help="n columns for inline workload")
    p_select.add_argument("--k", type=int, help="k depth for inline workload")
    p_select.add_argument("--threads", type=int, help="thread count for inline workload")
    p_select.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    p_parity = sub.add_parser("parity", help="audit bare-metal parity across pairs")
    p_parity.add_argument("--presets", nargs="+", help="built-in preset names to audit")
    p_parity.add_argument("--kinds", nargs="+", choices=WORKLOAD_KINDS, help="workload kinds")
    p_parity.add_argument("--quant", choices=QUANTS, default="q4_k", help="audit quantization")
    p_parity.add_argument("--m", type=int, default=1)
    p_parity.add_argument("--n", type=int, default=4096)
    p_parity.add_argument("--k", type=int, default=4096)
    p_parity.add_argument("--threads", type=int, default=4)
    p_parity.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    sub.add_parser("presets", help="list built-in CPU presets")

    p_probe = sub.add_parser("probe", help="probe live host ISA and optional ggml-cpu binary")
    p_probe.add_argument("--probe-bin", default=None, help="path to llama-bench or test-backend-ops")
    p_probe.add_argument("--sysctl-file", default=None, help="fixture file with macOS sysctl hw.optional output")
    p_probe.add_argument("--cpuinfo-file", default=None, help="fixture file with Linux /proc/cpuinfo output")
    p_probe.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    args = parser.parse_args(argv)

    try:
        if args.command == "presets":
            out = {name: p.to_dict() for name, p in sorted(CPU_PRESETS.items())}
            print(_dump_json({"schema": SCHEMA, "presets": out}))
            return 0

        if args.command == "probe":
            sysctl_text = _read_input(args.sysctl_file) if args.sysctl_file else None
            cpuinfo_text = _read_input(args.cpuinfo_file) if args.cpuinfo_file else None
            if args.probe_bin:
                report = probe_live_cpu_isa(
                    args.probe_bin,
                    sysctl_text=sysctl_text,
                    cpuinfo_text=cpuinfo_text,
                )
            else:
                prof = detect_host_cpu_profile(
                    sysctl_text=sysctl_text,
                    cpuinfo_text=cpuinfo_text,
                )
                report = {"schema": SCHEMA, "profile": prof.to_dict()}
            if args.json:
                print(_dump_json(report))
            elif "status" in report:
                print(
                    "probe [%s] %s: host=%s compiled=%s missing=%s"
                    % (
                        report["status"],
                        report["profile"]["arch"],
                        ",".join(report["host_extended_features"]) or "-",
                        ",".join(report["compiled_features"]) or "-",
                        ",".join(report["missing_extended_features"]) or "none",
                    )
                )
            else:
                p = report["profile"]
                print("host profile: %s (%s) features=%s" % (p["name"], p["arch"], ",".join(p["features"]) or "-"))
            return 0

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
                    kind=args.kind,
                    quant=args.quant,
                    m=args.m if args.m is not None else 1,
                    n=args.n if args.n is not None else 128,
                    k=args.k if args.k is not None else 4096,
                    threads=args.threads if args.threads is not None else 4,
                )
            else:
                raise PlanError("select requires --workload-json or --kind/--quant")

            plan = select_simd_kernel(profile, workload)
            if args.json:
                print(_dump_json(plan))
            else:
                print("profile:            %s (%s)" % (plan["profile"], plan["arch"]))
                print("workload:           %s/%s m=%d n=%d k=%d" % (
                    workload.kind, workload.quant, workload.m, workload.n, workload.k))
                print("selected kernel:    %s" % plan["selected_kernel"])
                print("speedup vs %s:  %.2fx" % (plan["baseline_kernel"], plan["estimated_speedup_vs_baseline"]))
                print("desktop parity:     %.2f of x86_avx512_vnni" % plan["desktop_parity_ratio_vs_avx512_vnni"])
                print("est. throughput:    %.2f GMAC/s" % plan["estimated_throughput_gmacs"])
                print("cmake flags:        %s" % " ".join(plan["cmake_flags"]))
                gaps = plan["coverage_gaps"]
                print("coverage gaps:      %s" % (", ".join(gaps) if gaps else "none"))
            return 0

        if args.command == "parity":
            names = args.presets or sorted(CPU_PRESETS.keys())
            unknown = [n for n in names if n not in CPU_PRESETS]
            if unknown:
                raise PlanError("unknown presets: %s" % ", ".join(unknown))
            profiles = [CPU_PRESETS[n] for n in names]
            kinds = args.kinds or list(WORKLOAD_KINDS)
            workloads = [
                WorkloadSpec(kind=k, quant=args.quant, m=args.m, n=args.n, k=args.k, threads=args.threads)
                for k in kinds
            ]
            report = audit_bare_metal_parity(profiles, workloads)
            if args.json:
                print(_dump_json(report))
            else:
                print("parity audit (%s vs %s)" % (args.quant, X86_PARITY_TIER))
                for row in report["parity_matrix"]:
                    print(
                        "  %-18s %-16s %-8s %.2f parity  gaps=%s"
                        % (
                            row["profile"],
                            row["workload"],
                            row["kernel"],
                            row["parity_ratio"],
                            ",".join(row["coverage_gaps"]) or "-",
                        )
                    )
                print("worst parity: %.2f (%s)" % (
                    report["worst_parity_ratio"], " / ".join(report["worst_parity_pair"])))
                for rec in report["recommendations"]:
                    print("  -> %s: %s" % (rec["profile"], rec["action"]))
            return 0

        raise PlanError("unknown command %r" % (args.command,))

    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2


def _read_input(path: str) -> str:
    _check_str(path, "input path")
    if path == "-":
        return sys.stdin.read()
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


if __name__ == "__main__":
    sys.exit(main())
