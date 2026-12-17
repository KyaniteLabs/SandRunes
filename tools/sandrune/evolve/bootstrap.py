"""Zero-knowledge unseen-chip bootstrap, CPU NEON/AVX2 fallback arbitration, and sealed runtime profiles."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from .device_profiles import (
    DeviceProfile,
    compute_occupancy,
    get_device_profile,
    register_bootstrapped_profile,
    normalize_device_uuid,
)

PROBE_VERSION = "sandrunes.probe.v1"
PROFILE_VERSION = "sandrunes.device_profile.v1"

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_SLUG_RE = re.compile(r"[^a-z0-9_]+")


def _is_valid_sha256_hex(val: Any) -> bool:
    """Return True iff val is an exact 64-char lowercase hexadecimal string."""
    return type(val) is str and len(val) == 64 and _SHA256_RE.fullmatch(val) is not None

# PCI / Khronos Vulkan vendor IDs (hardware standard, not chip-name lookup)
_VENDOR_BY_ID: Dict[int, str] = {
    0: "cpu",
    0x10DE: "nvidia",
    0x1002: "amd",
    0x8086: "intel",
    0x106B: "apple",
    0x5143: "qualcomm",
    0x13B5: "arm",
    0x1010: "imgtec",
}

_ALLOWED_DEVICE_TYPES = frozenset({
    "integrated_gpu",
    "discrete_gpu",
    "virtual_gpu",
    "cpu",
    "other",
})

_ALLOWED_CPU_ISAS = frozenset({"neon", "avx2", "avx512", "sse4_2", "scalar"})


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _strict_str(val: Any, name: str, *, allow_empty: bool = False) -> str:
    if type(val) is not str:
        raise ValueError(f"{name} must be a strict str, got {type(val).__name__}")
    if not allow_empty and not val.strip():
        raise ValueError(f"{name} must be non-empty")
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{name} must be a strict bool, got {type(val).__name__}")
    return val


def _strict_int(val: Any, name: str) -> int:
    if type(val) is not int:
        raise ValueError(f"{name} must be a strict int, got {type(val).__name__}")
    return val


def _strict_float(val: Any, name: str) -> float:
    if type(val) is not float:
        raise ValueError(f"{name} must be a strict float, got {type(val).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return val


def _strict_number_as_float(val: Any, name: str) -> float:
    if type(val) not in (int, float):
        raise ValueError(f"{name} must be int or float, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _strict_dict(val: Any, name: str) -> Dict[str, Any]:
    if type(val) is not dict:
        raise ValueError(f"{name} must be a dict, got {type(val).__name__}")
    return val


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if type(k) is not str:
                raise ValueError(f"JSON key at {path} must be str, got {type(k).__name__}")
            _assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_all_finite_json(item, f"{path}[{idx}]")


def canonical_json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    """Serialize obj to ASCII JSON while strictly rejecting NaN/Inf floats."""
    _assert_all_finite_json(obj)
    if indent is None:
        return json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    return json.dumps(
        obj,
        sort_keys=True,
        indent=indent,
        ensure_ascii=True,
        allow_nan=False,
    )


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()


def _sanitize_slug(raw: str, fallback: str) -> str:
    slug = _SLUG_RE.sub("_", raw.strip().lower()).strip("_")
    return slug[:64] if slug else fallback


@dataclass(frozen=True)
class RawProbeData:
    """Zero-knowledge hardware probe measurements for an unseen GPU + host CPU."""

    device_name: str
    vulkan_vendor_id: int
    device_type: str = "integrated_gpu"
    driver_name: str = ""
    api_version: str = "1.3.0"
    max_workgroup_size: int = 256
    min_subgroup_size: int = 32
    max_subgroup_size: int = 32
    warp_size: int = 0
    max_shmem_bytes: int = 32768
    shmem_banks: int = 32
    shmem_bank_width_bytes: int = 4
    broadcast_tg_sram: bool = False
    regs_per_sm: int = 65536
    max_warps_per_sm: int = 32
    max_blocks_per_sm: int = 16
    reg_alloc_granularity: int = 256
    warp_alloc_granularity: int = 1
    max_regs_per_thread: int = 128
    sm_count: int = 8
    coopmat_support: bool = False
    coopmat_m: int = 0
    coopmat_n: int = 0
    coopmat_k: int = 0
    coopmat_int_support: bool = False
    int_dot_product: bool = False
    fp16_dot2: bool = False
    fp16_support: bool = True
    peak_bw_gbs: float = 10.0
    peak_fp16_tflops: float = 0.2
    cache_line_bytes: int = 64
    vram_guard_mib: float = 0.0
    uma: bool = True
    cpu_arch: str = "unknown"
    cpu_isa: str = "scalar"
    cpu_cores: int = 4
    cpu_peak_bw_gbs: float = 16.0
    cpu_peak_fp16_tflops: float = 0.25
    cpu_l1d_bytes: int = 32768
    probe_version: str = PROBE_VERSION
    notes: str = ""
    device_uuid: str = ""
    slc_bytes_override: int = 0

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["peak_bw_gbs"] = float(self.peak_bw_gbs)
        raw["peak_fp16_tflops"] = float(self.peak_fp16_tflops)
        raw["vram_guard_mib"] = float(self.vram_guard_mib)
        raw["cpu_peak_bw_gbs"] = float(self.cpu_peak_bw_gbs)
        raw["cpu_peak_fp16_tflops"] = float(self.cpu_peak_fp16_tflops)
        _assert_all_finite_json(raw, "RawProbeData")
        return raw

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict_floats: bool = False) -> "RawProbeData":
        obj = _strict_dict(data, "RawProbeData")
        expected_keys = {f for f in cls.__dataclass_fields__}
        missing = sorted(expected_keys - {"device_uuid", "slc_bytes_override"} - set(obj.keys()))
        extra = sorted(set(obj.keys()) - expected_keys)
        if missing:
            raise ValueError(f"RawProbeData missing fields: {missing}")
        if extra:
            raise ValueError(f"RawProbeData unexpected fields: {extra}")

        flt = _strict_float if strict_floats else _strict_number_as_float
        probe_ver = _strict_str(obj["probe_version"], "probe.probe_version")
        if probe_ver != PROBE_VERSION:
            raise ValueError(f"Unsupported probe_version {probe_ver!r}; expected {PROBE_VERSION!r}")

        dev_type = _strict_str(obj["device_type"], "probe.device_type")
        if dev_type not in _ALLOWED_DEVICE_TYPES:
            raise ValueError(f"Invalid probe.device_type {dev_type!r}")

        cpu_isa = _strict_str(obj["cpu_isa"], "probe.cpu_isa")
        if cpu_isa not in _ALLOWED_CPU_ISAS:
            raise ValueError(f"Invalid probe.cpu_isa {cpu_isa!r}")

        parsed = cls(
            device_name=_strict_str(obj["device_name"], "probe.device_name"),
            vulkan_vendor_id=_strict_int(obj["vulkan_vendor_id"], "probe.vulkan_vendor_id"),
            device_type=dev_type,
            driver_name=_strict_str(obj["driver_name"], "probe.driver_name", allow_empty=True),
            api_version=_strict_str(obj["api_version"], "probe.api_version"),
            max_workgroup_size=_strict_int(obj["max_workgroup_size"], "probe.max_workgroup_size"),
            min_subgroup_size=_strict_int(obj["min_subgroup_size"], "probe.min_subgroup_size"),
            max_subgroup_size=_strict_int(obj["max_subgroup_size"], "probe.max_subgroup_size"),
            warp_size=_strict_int(obj["warp_size"], "probe.warp_size"),
            max_shmem_bytes=_strict_int(obj["max_shmem_bytes"], "probe.max_shmem_bytes"),
            shmem_banks=_strict_int(obj["shmem_banks"], "probe.shmem_banks"),
            shmem_bank_width_bytes=_strict_int(obj["shmem_bank_width_bytes"], "probe.shmem_bank_width_bytes"),
            broadcast_tg_sram=_strict_bool(obj["broadcast_tg_sram"], "probe.broadcast_tg_sram"),
            regs_per_sm=_strict_int(obj["regs_per_sm"], "probe.regs_per_sm"),
            max_warps_per_sm=_strict_int(obj["max_warps_per_sm"], "probe.max_warps_per_sm"),
            max_blocks_per_sm=_strict_int(obj["max_blocks_per_sm"], "probe.max_blocks_per_sm"),
            reg_alloc_granularity=_strict_int(obj["reg_alloc_granularity"], "probe.reg_alloc_granularity"),
            warp_alloc_granularity=_strict_int(obj["warp_alloc_granularity"], "probe.warp_alloc_granularity"),
            max_regs_per_thread=_strict_int(obj["max_regs_per_thread"], "probe.max_regs_per_thread"),
            sm_count=_strict_int(obj["sm_count"], "probe.sm_count"),
            coopmat_support=_strict_bool(obj["coopmat_support"], "probe.coopmat_support"),
            coopmat_m=_strict_int(obj["coopmat_m"], "probe.coopmat_m"),
            coopmat_n=_strict_int(obj["coopmat_n"], "probe.coopmat_n"),
            coopmat_k=_strict_int(obj["coopmat_k"], "probe.coopmat_k"),
            coopmat_int_support=_strict_bool(obj["coopmat_int_support"], "probe.coopmat_int_support"),
            int_dot_product=_strict_bool(obj["int_dot_product"], "probe.int_dot_product"),
            fp16_dot2=_strict_bool(obj["fp16_dot2"], "probe.fp16_dot2"),
            fp16_support=_strict_bool(obj["fp16_support"], "probe.fp16_support"),
            peak_bw_gbs=flt(obj["peak_bw_gbs"], "probe.peak_bw_gbs"),
            peak_fp16_tflops=flt(obj["peak_fp16_tflops"], "probe.peak_fp16_tflops"),
            cache_line_bytes=_strict_int(obj["cache_line_bytes"], "probe.cache_line_bytes"),
            vram_guard_mib=flt(obj["vram_guard_mib"], "probe.vram_guard_mib"),
            uma=_strict_bool(obj["uma"], "probe.uma"),
            cpu_arch=_strict_str(obj["cpu_arch"], "probe.cpu_arch"),
            cpu_isa=cpu_isa,
            cpu_cores=_strict_int(obj["cpu_cores"], "probe.cpu_cores"),
            cpu_peak_bw_gbs=flt(obj["cpu_peak_bw_gbs"], "probe.cpu_peak_bw_gbs"),
            cpu_peak_fp16_tflops=flt(obj["cpu_peak_fp16_tflops"], "probe.cpu_peak_fp16_tflops"),
            cpu_l1d_bytes=_strict_int(obj["cpu_l1d_bytes"], "probe.cpu_l1d_bytes"),
            device_uuid=_strict_str(obj.get("device_uuid", ""), "probe.device_uuid", allow_empty=True),
            slc_bytes_override=_strict_int(obj.get("slc_bytes_override", 0), "probe.slc_bytes_override"),
            probe_version=probe_ver,
            notes=_strict_str(obj["notes"], "probe.notes", allow_empty=True),
        )
        validate_probe_bounds(parsed)
        return parsed


REFERENCE_PROBES: Dict[str, RawProbeData] = {
    "adreno830": RawProbeData(
        device_name="Qualcomm Adreno 830",
        vulkan_vendor_id=0x5143,
        device_type="integrated_gpu",
        driver_name="turnip",
        api_version="1.3.295",
        max_workgroup_size=1024,
        min_subgroup_size=64,
        max_subgroup_size=128,
        warp_size=64,
        max_shmem_bytes=32768,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=131072,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,
        warp_alloc_granularity=2,
        max_regs_per_thread=128,
        sm_count=12,
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=True,
        fp16_dot2=True,
        fp16_support=True,
        peak_bw_gbs=76.8,
        peak_fp16_tflops=4.8,
        cache_line_bytes=128,
        vram_guard_mib=0.0,
        uma=True,
        cpu_arch="aarch64",
        cpu_isa="neon",
        cpu_cores=8,
        cpu_peak_bw_gbs=38.0,
        cpu_peak_fp16_tflops=0.55,
        cpu_l1d_bytes=65536,
        notes="Qualcomm mobile GPU fixture: strong FP16/int_dot, 32 KiB SLM.",
    ),
    "mali_immortalis_g720": RawProbeData(
        device_name="ARM Immortalis-G720",
        vulkan_vendor_id=0x13B5,
        device_type="integrated_gpu",
        driver_name="mali_vulkan",
        api_version="1.3.280",
        max_workgroup_size=512,
        min_subgroup_size=16,
        max_subgroup_size=16,
        warp_size=16,
        max_shmem_bytes=32768,
        shmem_banks=16,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=32768,
        max_warps_per_sm=64,
        max_blocks_per_sm=16,
        reg_alloc_granularity=128,
        warp_alloc_granularity=1,
        max_regs_per_thread=128,
        sm_count=12,
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=True,
        fp16_dot2=True,
        fp16_support=True,
        peak_bw_gbs=68.0,
        peak_fp16_tflops=3.2,
        cache_line_bytes=64,
        vram_guard_mib=0.0,
        uma=True,
        cpu_arch="aarch64",
        cpu_isa="neon",
        cpu_cores=8,
        cpu_peak_bw_gbs=34.0,
        cpu_peak_fp16_tflops=0.45,
        cpu_l1d_bytes=65536,
        notes="ARM Mali Immortalis edge GPU fixture: wave16 + int_dot/fp16_dot2.",
    ),
    "rabbit_r1_pvr": RawProbeData(
        device_name="PowerVR Rogue GE8320 MT6765",
        vulkan_vendor_id=0x1010,
        device_type="integrated_gpu",
        driver_name="pvr_vulkan",
        api_version="1.1.0",
        max_workgroup_size=128,
        min_subgroup_size=32,
        max_subgroup_size=32,
        warp_size=32,
        max_shmem_bytes=16384,
        shmem_banks=16,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=16384,
        max_warps_per_sm=8,
        max_blocks_per_sm=4,
        reg_alloc_granularity=128,
        warp_alloc_granularity=1,
        max_regs_per_thread=64,
        sm_count=2,
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=False,
        fp16_dot2=False,
        fp16_support=True,
        peak_bw_gbs=7.5,
        peak_fp16_tflops=0.05,
        cache_line_bytes=64,
        vram_guard_mib=0.0,
        uma=True,
        cpu_arch="aarch64",
        cpu_isa="neon",
        cpu_cores=8,
        cpu_peak_bw_gbs=12.8,
        cpu_peak_fp16_tflops=0.18,
        cpu_l1d_bytes=32768,
        notes="Weak legacy PowerVR GE8320 edge fixture on MT6765 (~7.5 GB/s bus); CPU NEON beats GPU.",
    ),
    "apple_m4_kk": RawProbeData(
        device_name="Apple M4 KosmicKrisp",
        vulkan_vendor_id=0x106B,
        device_type="integrated_gpu",
        driver_name="kosmickrisp",
        api_version="1.4.0",
        max_workgroup_size=1024,
        min_subgroup_size=32,
        max_subgroup_size=32,
        warp_size=32,
        max_shmem_bytes=32768,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=True,
        regs_per_sm=65536,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,
        warp_alloc_granularity=1,
        max_regs_per_thread=128,
        sm_count=10,
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=True,
        fp16_dot2=False,
        fp16_support=True,
        peak_bw_gbs=102.0,
        peak_fp16_tflops=4.2,
        cache_line_bytes=128,
        vram_guard_mib=0.0,
        uma=True,
        cpu_arch="aarch64",
        cpu_isa="neon",
        cpu_cores=10,
        cpu_peak_bw_gbs=68.0,
        cpu_peak_fp16_tflops=0.90,
        cpu_l1d_bytes=65536,
        notes="Apple M4 KosmicKrisp Vulkan-on-Metal edge/laptop profile.",
    ),
}


def validate_probe_bounds(probe: RawProbeData) -> None:
    """Reject physically impossible or non-finite probe hardware parameters."""
    if probe.device_uuid and not re.fullmatch(r"[0-9a-f]{32}", normalize_device_uuid(probe.device_uuid)):
        raise ValueError("invalid probe.device_uuid")
    if probe.slc_bytes_override < 0:
        raise ValueError("probe.slc_bytes_override must be nonnegative")
    if probe.vulkan_vendor_id < 0 or probe.vulkan_vendor_id > 0xFFFFFFFF:
        raise ValueError(f"vulkan_vendor_id out of 32-bit range: {probe.vulkan_vendor_id}")
    if probe.max_workgroup_size <= 0:
        raise ValueError("max_workgroup_size must be > 0")
    if probe.min_subgroup_size <= 0 or probe.max_subgroup_size < probe.min_subgroup_size:
        raise ValueError("subgroup_size bounds invalid")
    if probe.warp_size < 0:
        raise ValueError("warp_size must be >= 0")
    if probe.warp_size > 0 and not (probe.min_subgroup_size <= probe.warp_size <= probe.max_subgroup_size):
        raise ValueError("warp_size must fall within [min_subgroup_size, max_subgroup_size]")
    if probe.max_shmem_bytes <= 0:
        raise ValueError("max_shmem_bytes must be > 0")
    if probe.shmem_banks <= 0 or probe.shmem_bank_width_bytes <= 0:
        raise ValueError("shmem_banks and shmem_bank_width_bytes must be > 0")
    if probe.regs_per_sm <= 0 or probe.max_warps_per_sm <= 0 or probe.max_blocks_per_sm <= 0:
        raise ValueError("regs_per_sm, max_warps_per_sm, max_blocks_per_sm must be > 0")
    if probe.reg_alloc_granularity <= 0 or probe.warp_alloc_granularity <= 0 or probe.max_regs_per_thread <= 0:
        raise ValueError("register/warp allocation bounds must be > 0")
    if probe.sm_count <= 0:
        raise ValueError("sm_count must be > 0")
    if probe.cache_line_bytes <= 0:
        raise ValueError("cache_line_bytes must be > 0")
    if not math.isfinite(probe.peak_bw_gbs) or probe.peak_bw_gbs <= 0.0:
        raise ValueError("peak_bw_gbs must be finite and > 0")
    if not math.isfinite(probe.peak_fp16_tflops) or probe.peak_fp16_tflops <= 0.0:
        raise ValueError("peak_fp16_tflops must be finite and > 0")
    if not math.isfinite(probe.vram_guard_mib) or probe.vram_guard_mib < 0.0:
        raise ValueError("vram_guard_mib must be finite and >= 0")
    if probe.coopmat_support:
        if probe.coopmat_m <= 0 or probe.coopmat_n <= 0 or probe.coopmat_k <= 0:
            raise ValueError("coopmat_m/n/k must be > 0 when coopmat_support is True")
    else:
        if probe.coopmat_m != 0 or probe.coopmat_n != 0 or probe.coopmat_k != 0:
            raise ValueError("coopmat_m/n/k must be 0 when coopmat_support is False")
    if probe.cpu_cores <= 0 or probe.cpu_l1d_bytes <= 0:
        raise ValueError("cpu_cores and cpu_l1d_bytes must be > 0")
    if not math.isfinite(probe.cpu_peak_bw_gbs) or probe.cpu_peak_bw_gbs <= 0.0:
        raise ValueError("cpu_peak_bw_gbs must be finite and > 0")
    if not math.isfinite(probe.cpu_peak_fp16_tflops) or probe.cpu_peak_fp16_tflops <= 0.0:
        raise ValueError("cpu_peak_fp16_tflops must be finite and > 0")


def validate_device_profile_bounds(profile: DeviceProfile) -> None:
    """Fail-closed validation of physical bounds on a DeviceProfile instance."""
    _strict_str(profile.name, "profile.name")
    _strict_str(profile.vendor, "profile.vendor")
    _strict_str(profile.arch, "profile.arch")
    _strict_int(profile.vulkan_vendor_id, "profile.vulkan_vendor_id")
    if profile.vulkan_vendor_id < 0 or profile.vulkan_vendor_id > 0xFFFFFFFF:
        raise ValueError("profile.vulkan_vendor_id out of range")

    int_positive = (
        ("warp_size", profile.warp_size),
        ("min_subgroup_size", profile.min_subgroup_size),
        ("max_subgroup_size", profile.max_subgroup_size),
        ("max_workgroup_size", profile.max_workgroup_size),
        ("shmem_banks", profile.shmem_banks),
        ("shmem_bank_width_bytes", profile.shmem_bank_width_bytes),
        ("regs_per_sm", profile.regs_per_sm),
        ("max_warps_per_sm", profile.max_warps_per_sm),
        ("max_blocks_per_sm", profile.max_blocks_per_sm),
        ("reg_alloc_granularity", profile.reg_alloc_granularity),
        ("warp_alloc_granularity", profile.warp_alloc_granularity),
        ("max_regs_per_thread", profile.max_regs_per_thread),
        ("sm_count", profile.sm_count),
        ("cache_line_bytes", profile.cache_line_bytes),
    )
    for fname, val in int_positive:
        _strict_int(val, f"profile.{fname}")
        if val <= 0:
            raise ValueError(f"profile.{fname} must be > 0, got {val}")

    _strict_int(profile.max_shmem_bytes, "profile.max_shmem_bytes")
    if profile.max_shmem_bytes <= 0:
        raise ValueError("profile.max_shmem_bytes must be > 0")

    if profile.max_subgroup_size < profile.min_subgroup_size:
        raise ValueError("profile.max_subgroup_size < profile.min_subgroup_size")
    if not (profile.min_subgroup_size <= profile.warp_size <= profile.max_subgroup_size):
        raise ValueError("profile.warp_size outside [min_subgroup_size, max_subgroup_size]")

    for fname in ("broadcast_tg_sram", "coopmat_support", "coopmat_int_support", "int_dot_product", "fp16_dot2", "fp16_support", "prefer_f16_b"):
        _strict_bool(getattr(profile, fname), f"profile.{fname}")
    if profile.prefer_f16_b and (profile.is_cpu or not profile.fp16_support):
        raise ValueError("profile.prefer_f16_b requires a GPU profile with fp16_support=True")

    _strict_int(profile.coopmat_m, "profile.coopmat_m")
    _strict_int(profile.coopmat_n, "profile.coopmat_n")
    _strict_int(profile.coopmat_k, "profile.coopmat_k")
    if profile.coopmat_support:
        if profile.coopmat_m <= 0 or profile.coopmat_n <= 0 or profile.coopmat_k <= 0:
            raise ValueError("profile.coopmat_m/n/k must be > 0 when coopmat_support=True")
    else:
        if profile.coopmat_m != 0 or profile.coopmat_n != 0 or profile.coopmat_k != 0:
            raise ValueError("profile.coopmat_m/n/k must be 0 when coopmat_support=False")

    bw = _strict_float(profile.peak_bw_gbs, "profile.peak_bw_gbs")
    tf = _strict_float(profile.peak_fp16_tflops, "profile.peak_fp16_tflops")
    vg = _strict_float(profile.vram_guard_mib, "profile.vram_guard_mib")
    if bw <= 0.0:
        raise ValueError("profile.peak_bw_gbs must be > 0")
    if tf <= 0.0:
        raise ValueError("profile.peak_fp16_tflops must be > 0")
    if vg < 0.0:
        raise ValueError("profile.vram_guard_mib must be >= 0")
    _strict_str(profile.notes, "profile.notes", allow_empty=True)


def _read_cpu_host_info(cpu_arch_override: Optional[str] = None) -> Dict[str, Any]:
    """Safely read CPU architecture, SIMD ISA (NEON/AVX2), core count, and L1D size."""
    machine = platform.machine().lower() or "unknown"
    cores = max(1, os.cpu_count() or 1)
    isa = "scalar"

    cpuinfo_text = ""
    try:
        p = Path("/proc/cpuinfo")
        if p.is_file():
            cpuinfo_text = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        cpuinfo_text = ""

    if cpu_arch_override and cpu_arch_override != "auto":
        req = cpu_arch_override.strip().lower()
        if req not in _ALLOWED_CPU_ISAS:
            raise ValueError(f"Unsupported --cpu-arch {cpu_arch_override!r}; expected auto or one of {sorted(_ALLOWED_CPU_ISAS)}")
        isa = req
    else:
        from .baremetal_cpu_eval import detect_host_isa

        isa = detect_host_isa(hardware=True)

    l1d_bytes = 32768
    try:
        cache_p = Path("/sys/devices/system/cpu/cpu0/cache/index0/size")
        if cache_p.is_file():
            raw_sz = cache_p.read_text(encoding="utf-8", errors="ignore").strip().upper()
            m = re.match(r"^(\d+)([KM])?$", raw_sz)
            if m:
                mult = 1024 if m.group(2) == "K" else (1024 * 1024 if m.group(2) == "M" else 1)
                val = int(m.group(1)) * mult
                if val >= 4096:
                    l1d_bytes = val
    except OSError:
        pass

    # Conservative analytic baseline when live memory benchmark is absent
    est_bw = min(128.0, max(12.0, float(cores) * (4.0 if isa in ("neon", "avx2", "avx512") else 2.0)))
    est_tflops = min(4.0, max(0.08, float(cores) * (0.04 if isa == "avx512" else (0.025 if isa in ("neon", "avx2") else 0.008))))
    cpu_name = re.search(r"^(?:model name|Hardware)\s*:\s*(.+)$", cpuinfo_text, re.MULTILINE)
    if platform.system() == "Darwin":
        try:
            model = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
        except (OSError, subprocess.SubprocessError):
            model = ""
    else:
        model = cpu_name.group(1).strip() if cpu_name else ""
    return {
        "device_name": model or f"CPU {machine} {isa.upper()}",
        "cpu_arch": machine,
        "cpu_isa": isa,
        "cpu_cores": cores,
        "cpu_l1d_bytes": l1d_bytes,
        "cpu_peak_bw_gbs": float(round(est_bw, 3)),
        "cpu_peak_fp16_tflops": float(round(est_tflops, 4)),
    }


def _parse_vulkaninfo_summary(txt: str, device_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Parse first non-CPU (or CPU fallback) Vulkan physical device from vulkaninfo text."""
    blocks = re.split(r"(?=^GPU\d+:)", txt, flags=re.MULTILINE)
    gpu_blocks = [b for b in blocks if re.match(r"^GPU\d+:", b)]
    if not gpu_blocks:
        return None

    def _block_priority(b: str) -> Tuple[int, int]:
        if "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" in b:
            return (0, 0)
        if "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU" in b:
            return (1, 0)
        if "PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU" in b:
            return (2, 0)
        if "PHYSICAL_DEVICE_TYPE_CPU" in b:
            return (4, 0)
        return (3, 0)

    if device_index is None:
        sel = min(gpu_blocks, key=_block_priority)
    else:
        sel = next((b for b in gpu_blocks if b.startswith(f"GPU{device_index}:")), None)
        if sel is None:
            return None
    name_m = re.search(r"deviceName\s*=\s*(.+)", sel)
    vid_m = re.search(r"vendorID\s*=\s*(0x[0-9a-fA-F]+|\d+)", sel)
    uuid_m = re.search(r"deviceUUID\s*=\s*([0-9a-fA-F-]+)", sel)
    drv_m = re.search(r"driverName\s*=\s*(.+)", sel)
    api_m = re.search(r"apiVersion\s*=\s*(?:\d+\s*\()?([0-9]+\.[0-9]+\.[0-9]+)", sel)
    wg_m = re.search(r"maxComputeWorkGroupInvocations\s*=\s*(\d+)", sel)
    sh_m = re.search(r"maxComputeSharedMemorySize\s*=\s*(\d+)", sel)
    sg_m = re.search(r"subgroupSize\s*=\s*(\d+)", sel)
    min_sg_m = re.search(r"minSubgroupSize\s*=\s*(\d+)", sel)
    max_sg_m = re.search(r"maxSubgroupSize\s*=\s*(\d+)", sel)

    vendor_id = 0
    if vid_m:
        raw_v = vid_m.group(1)
        vendor_id = int(raw_v, 16) if raw_v.lower().startswith("0x") else int(raw_v)

    dev_type = "integrated_gpu"
    if "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" in sel:
        dev_type = "discrete_gpu"
    elif "PHYSICAL_DEVICE_TYPE_CPU" in sel:
        dev_type = "cpu"
    elif "PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU" in sel:
        dev_type = "virtual_gpu"

    sg = int(sg_m.group(1)) if sg_m else 32
    min_sg = int(min_sg_m.group(1)) if min_sg_m else sg
    max_sg = int(max_sg_m.group(1)) if max_sg_m else sg
    if max_sg < min_sg:
        max_sg = min_sg

    features: Dict[str, bool] = {}
    for raw_line in sel.splitlines():
        feat_m = re.match(r"^\s*([A-Za-z0-9_]+)\s*(?:=|:)\s*(.+?)\s*$", raw_line)
        if not feat_m:
            continue
        fkey = feat_m.group(1)
        fval = feat_m.group(2).strip().lower()
        if fval in ("true", "1"):
            if fkey not in features:
                features[fkey] = True
        elif fval in ("false", "0"):
            features[fkey] = False

    if "VK_KHR_cooperative_matrix" in features:
        coopmat_support = features["VK_KHR_cooperative_matrix"]
    elif re.search(
        r"^\s*VK_KHR_cooperative_matrix\b(?:\s*:\s*extension\s+revision\b|\s*$)",
        sel,
        re.MULTILINE,
    ):
        coopmat_support = features.get("cooperativeMatrix", True)
    else:
        coopmat_support = features.get("cooperativeMatrix", False)

    uuid = normalize_device_uuid(uuid_m.group(1)) if uuid_m else ""
    return {
        "device_index": int(sel[3:sel.index(":")]),
        "device_name": name_m.group(1).strip() if name_m else "Unknown Vulkan Device",
        "vulkan_vendor_id": vendor_id,
        "device_uuid": "" if set(uuid) == {"0"} else uuid,
        "device_type": dev_type,
        "driver_name": drv_m.group(1).strip() if drv_m else "",
        "api_version": api_m.group(1).strip() if api_m else "1.3.0",
        "max_workgroup_size": max(32, int(wg_m.group(1))) if wg_m else 256,
        "min_subgroup_size": max(1, min_sg),
        "max_subgroup_size": max(1, max_sg),
        "warp_size": max(min_sg, min(sg, max_sg)),
        "max_shmem_bytes": max(0, int(sh_m.group(1))) if sh_m else 32768,
        "int_dot_product": features.get("shaderIntegerDotProduct", False),
        "fp16_support": features.get("shaderFloat16", False),
        "coopmat_support": coopmat_support,
    }


def _probe_vulkan_device(device_index: Optional[int] = None, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    if not shutil.which("vulkaninfo"):
        return None
    try:
        proc = subprocess.run(["vulkaninfo"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, timeout=timeout)
    except (subprocess.SubprocessError, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    return _parse_vulkaninfo_summary(proc.stdout, device_index)


def probe_host_device(
    *,
    enable_vulkaninfo: bool = True,
    vulkan_timeout_s: float = 2.0,
    cpu_arch: Optional[str] = None,
) -> RawProbeData:
    """Probe local Vulkan attributes and fall back to the host CPU."""
    vk = _probe_vulkan_device(timeout=vulkan_timeout_s) if enable_vulkaninfo else None
    return _host_probe_data(_read_cpu_host_info(cpu_arch_override=cpu_arch), vk)


def _host_probe_data(cpu_info: Dict[str, Any], vk_parsed: Optional[Dict[str, Any]]) -> RawProbeData:
    if vk_parsed is None or vk_parsed.get("device_type") == "cpu":
        isa = cpu_info["cpu_isa"]
        return RawProbeData(
            device_name=cpu_info["device_name"],
            vulkan_vendor_id=0,
            device_type="cpu",
            driver_name="cpu_simd",
            api_version="0.0.0",
            max_workgroup_size=max(16, cpu_info["cpu_cores"]),
            min_subgroup_size=8,
            max_subgroup_size=16,
            warp_size=8,
            max_shmem_bytes=cpu_info["cpu_l1d_bytes"],
            shmem_banks=8,
            shmem_bank_width_bytes=8,
            broadcast_tg_sram=True,
            regs_per_sm=128,
            max_warps_per_sm=4,
            max_blocks_per_sm=2,
            reg_alloc_granularity=1,
            warp_alloc_granularity=1,
            max_regs_per_thread=64,
            sm_count=cpu_info["cpu_cores"],
            coopmat_support=False,
            coopmat_m=0,
            coopmat_n=0,
            coopmat_k=0,
            coopmat_int_support=False,
            int_dot_product=(isa in ("neon", "avx2", "avx512")),
            fp16_dot2=False,
            fp16_support=True,
            peak_bw_gbs=cpu_info["cpu_peak_bw_gbs"],
            peak_fp16_tflops=cpu_info["cpu_peak_fp16_tflops"],
            cache_line_bytes=64,
            vram_guard_mib=0.0,
            uma=True,
            cpu_arch=cpu_info["cpu_arch"],
            cpu_isa=isa,
            cpu_cores=cpu_info["cpu_cores"],
            cpu_peak_bw_gbs=cpu_info["cpu_peak_bw_gbs"],
            cpu_peak_fp16_tflops=cpu_info["cpu_peak_fp16_tflops"],
            cpu_l1d_bytes=cpu_info["cpu_l1d_bytes"],
            notes="Host CPU fallback probe (no hardware Vulkan GPU active).",
        )

    is_discrete = vk_parsed["device_type"] == "discrete_gpu"
    coop = bool(vk_parsed["coopmat_support"])
    cm_dim = 8 if (vk_parsed["vulkan_vendor_id"] == 0x106B and coop) else (16 if coop else 0)
    return RawProbeData(
        device_name=vk_parsed["device_name"],
        device_uuid=vk_parsed["device_uuid"],
        vulkan_vendor_id=int(vk_parsed["vulkan_vendor_id"]),
        device_type=str(vk_parsed["device_type"]),
        driver_name=str(vk_parsed["driver_name"]),
        api_version=str(vk_parsed["api_version"]),
        max_workgroup_size=int(vk_parsed["max_workgroup_size"]),
        min_subgroup_size=int(vk_parsed["min_subgroup_size"]),
        max_subgroup_size=int(vk_parsed["max_subgroup_size"]),
        warp_size=int(vk_parsed["warp_size"]),
        max_shmem_bytes=int(vk_parsed["max_shmem_bytes"]),
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=(vk_parsed["vulkan_vendor_id"] == 0x106B),
        regs_per_sm=65536,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,
        warp_alloc_granularity=1,
        max_regs_per_thread=128,
        sm_count=8,
        coopmat_support=coop,
        coopmat_m=cm_dim,
        coopmat_n=cm_dim,
        coopmat_k=cm_dim,
        coopmat_int_support=False,
        int_dot_product=bool(vk_parsed["int_dot_product"]),
        fp16_dot2=False,
        fp16_support=bool(vk_parsed["fp16_support"]),
        peak_bw_gbs=float(cpu_info["cpu_peak_bw_gbs"] * (3.0 if is_discrete else 1.2)),
        peak_fp16_tflops=float(cpu_info["cpu_peak_fp16_tflops"] * (8.0 if is_discrete else 2.5)),
        cache_line_bytes=128 if is_discrete else 64,
        vram_guard_mib=0.0,
        uma=not is_discrete,
        cpu_arch=cpu_info["cpu_arch"],
        cpu_isa=cpu_info["cpu_isa"],
        cpu_cores=cpu_info["cpu_cores"],
        cpu_peak_bw_gbs=cpu_info["cpu_peak_bw_gbs"],
        cpu_peak_fp16_tflops=cpu_info["cpu_peak_fp16_tflops"],
        cpu_l1d_bytes=cpu_info["cpu_l1d_bytes"],
        notes="Live Vulkan + CPU host probe.",
    )


def load_probe_json(source: Union[str, Path, Mapping[str, Any]]) -> RawProbeData:
    """Deterministically load and validate a raw probe JSON file or mapping."""
    if isinstance(source, (str, Path)):
        raw_text = Path(source).read_text(encoding="utf-8")
        obj = json.loads(raw_text, parse_constant=_reject_json_constant)
    else:
        obj = source
    _assert_all_finite_json(obj, "probe")
    if isinstance(obj, dict) and obj.get("backend") == "cuda":
        return probe_cuda_device(obj)
    if isinstance(obj, dict) and obj.get("backend") == "metal":
        return probe_metal_device(obj)
    return RawProbeData.from_dict(obj, strict_floats=False)


def probe_metal_device(receipt: Mapping[str, Any]) -> RawProbeData:
    """Derive a runtime profile from a validated native Metal roof receipt."""
    from ..bench_metal_roof import validate_metal_roof_receipt

    data = validate_metal_roof_receipt(receipt)
    dev = data["device"]
    cpu = _read_cpu_host_info()
    subgroup = _strict_int(dev.get("subgroup_size"), "device.subgroup_size")
    recommended = _strict_int(dev.get("recommended_working_set_bytes"), "device.recommended_working_set_bytes")
    if recommended < 0:
        raise ValueError("recommended working set must be nonnegative")
    return RawProbeData(
        **{key: value for key, value in cpu.items() if key != "device_name"},
        device_name=dev["name"],
        device_uuid=dev["device_uuid"],
        vulkan_vendor_id=dev["vendor_id"],
        driver_name="apple_metal",
        api_version="Metal",
        max_workgroup_size=_strict_int(dev.get("max_workgroup_size"), "device.max_workgroup_size"),
        min_subgroup_size=subgroup,
        max_subgroup_size=subgroup,
        warp_size=subgroup,
        max_shmem_bytes=_strict_int(dev.get("max_shmem_bytes"), "device.max_shmem_bytes"),
        slc_bytes_override=data["slc_bytes"],
        peak_bw_gbs=float(data["stream_read_uvec4"]["gbs"]),
        peak_fp16_tflops=float(data["measured_peak_tflops"]),
        vram_guard_mib=data["config"]["alloc_limit_bytes"] / (1 << 20),
        sm_count=1,  # Metal exposes no compute-unit count.
        notes="Native Metal limits and measured STREAM/FP16 roof. Occupancy inputs are estimates.",
    )


def get_reference_probe(name: str) -> RawProbeData:
    if name not in REFERENCE_PROBES:
        valid = ", ".join(sorted(REFERENCE_PROBES))
        raise KeyError(f"Unknown reference probe {name!r}; expected one of: {valid}")
    return REFERENCE_PROBES[name]


def _normalize_driver_backend(probe: RawProbeData, vendor: str) -> str:
    """Infer explicit Vulkan/CPU driver backend without collapsing MoltenVK/KosmicKrisp/Honeykrisp."""
    if probe.device_type == "cpu" or probe.vulkan_vendor_id == 0:
        return "cpu"
    drv = (probe.driver_name or "").strip().lower()
    if drv == "cuda":
        return "cuda"
    if "kosmickrisp" in drv or "kosmic" in drv:
        return "kosmickrisp"
    if "moltenvk" in drv or "molten" in drv:
        return "moltenvk"
    if "honeykrisp" in drv or "asahi" in drv:
        return "honeykrisp"
    if "radv" in drv:
        return "radv"
    if "amdvlk" in drv:
        return "amdvlk"
    if "anv" in drv or ("intel" in drv and "mesa" in drv):
        return "anv"
    if "turnip" in drv:
        return "turnip"
    if "nvidia" in drv:
        return "nvidia_proprietary"
    if drv:
        return _sanitize_slug(drv, f"{vendor}_vulkan")
    return f"{vendor}_vulkan"


def synthesize_device_profile(probe: RawProbeData, *, prefer_f16_b: bool = False) -> DeviceProfile:
    """
    Synthesize a DeviceProfile compatible with compute_occupancy() strictly from
    raw probed numeric and capability fields (no chip-name lookup tables).
    """
    validate_probe_bounds(probe)
    _strict_bool(prefer_f16_b, "prefer_f16_b")
    if prefer_f16_b and (probe.device_type == "cpu" or probe.vulkan_vendor_id == 0 or not probe.fp16_support):
        raise ValueError("prefer_f16_b requires a GPU probe with fp16_support=True")

    if probe.device_type == "cpu" or probe.vulkan_vendor_id == 0:
        vendor = "cpu"
        driver_backend = "cpu"
        arch = "CPU_SIMD"
    else:
        vendor = _VENDOR_BY_ID.get(probe.vulkan_vendor_id, f"vk_0x{probe.vulkan_vendor_id:04x}")
        driver_backend = _normalize_driver_backend(probe, vendor)
        if driver_backend == "cuda":
            arch = probe.api_version
        elif vendor == "apple":
            if driver_backend == "apple_metal":
                arch = "APPLE_AGX_METAL"
            elif driver_backend == "moltenvk":
                arch = "APPLE_AGX_MOLTENVK"
            elif driver_backend == "kosmickrisp":
                arch = "APPLE_AGX_KOSMICKRISP"
            elif driver_backend == "honeykrisp":
                arch = "APPLE_AGX_HONEYKRISP" if probe.coopmat_support else "APPLE_AGX_HONEYKRISP_SCALAR"
            else:
                arch = "APPLE_AGX_COOPMAT" if probe.coopmat_support else "APPLE_AGX_VULKAN"
        elif probe.coopmat_support:
            arch = f"{vendor.upper()}_COOPMAT"
        elif probe.int_dot_product:
            arch = f"{vendor.upper()}_INTDOT"
        else:
            arch = f"{vendor.upper()}_SCALAR"

    warp_size = (
        probe.warp_size
        if probe.warp_size > 0
        else max(probe.min_subgroup_size, min(32, probe.max_subgroup_size))
    )

    slug = f"cuda_{probe.device_uuid}" if driver_backend == "cuda" else _sanitize_slug(probe.device_name, f"unseen_{vendor}")
    if vendor == "apple" and driver_backend:
        for stale_sfx in ("_moltenvk", "_kosmickrisp", "_honeykrisp", "_metal"):
            if slug.endswith(stale_sfx):
                slug = slug[: -len(stale_sfx)]
        slug = f"{slug}_{driver_backend}"
    profile_name = f"unseen_{slug}" if not slug.startswith("unseen_") else slug

    prof = DeviceProfile(
        name=profile_name,
        vendor=vendor,
        arch=arch,
        vulkan_vendor_id=int(probe.vulkan_vendor_id),
        warp_size=int(warp_size),
        min_subgroup_size=int(probe.min_subgroup_size),
        max_subgroup_size=int(probe.max_subgroup_size),
        max_workgroup_size=int(probe.max_workgroup_size),
        max_shmem_bytes=int(probe.max_shmem_bytes),
        shmem_banks=int(probe.shmem_banks),
        shmem_bank_width_bytes=int(probe.shmem_bank_width_bytes),
        broadcast_tg_sram=bool(probe.broadcast_tg_sram),
        regs_per_sm=int(probe.regs_per_sm),
        max_warps_per_sm=int(probe.max_warps_per_sm),
        max_blocks_per_sm=int(probe.max_blocks_per_sm),
        reg_alloc_granularity=int(probe.reg_alloc_granularity),
        warp_alloc_granularity=int(probe.warp_alloc_granularity),
        max_regs_per_thread=int(probe.max_regs_per_thread),
        sm_count=int(probe.sm_count),
        coopmat_support=bool(probe.coopmat_support),
        coopmat_m=int(probe.coopmat_m) if probe.coopmat_support else 0,
        coopmat_n=int(probe.coopmat_n) if probe.coopmat_support else 0,
        coopmat_k=int(probe.coopmat_k) if probe.coopmat_support else 0,
        coopmat_int_support=bool(probe.coopmat_int_support) if probe.coopmat_support else False,
        int_dot_product=bool(probe.int_dot_product),
        fp16_dot2=bool(probe.fp16_dot2),
        fp16_support=bool(probe.fp16_support),
        peak_bw_gbs=float(probe.peak_bw_gbs),
        peak_fp16_tflops=float(probe.peak_fp16_tflops),
        cache_line_bytes=int(probe.cache_line_bytes),
        vram_guard_mib=float(probe.vram_guard_mib),
        notes=probe.notes or f"Synthesized zero-knowledge profile for vendor={vendor}.",
        driver_backend=driver_backend,
        prefer_f16_b=bool(prefer_f16_b),
        device_name=probe.device_name,
        device_uuid=normalize_device_uuid(probe.device_uuid),
        slc_bytes_override=probe.slc_bytes_override,
    )
    validate_device_profile_bounds(prof)
    return register_bootstrapped_profile(prof)


def synthesize_cpu_fallback_profile(
    probe: RawProbeData,
    *,
    cpu_arch: Optional[str] = None,
) -> DeviceProfile:
    """Synthesize the host CPU fallback island profile (cpu_neon / cpu_avx2 / cpu_scalar)."""
    validate_probe_bounds(probe)
    isa = probe.cpu_isa
    if cpu_arch and cpu_arch != "auto":
        req = cpu_arch.strip().lower()
        if req not in _ALLOWED_CPU_ISAS:
            raise ValueError(f"Unsupported cpu_arch {cpu_arch!r}")
        isa = req

    if isa == "neon":
        island_name = "cpu_neon"
    elif isa in ("avx2", "avx512"):
        island_name = "cpu_avx2"
    else:
        island_name = "cpu_scalar"

    has_simd_dot = isa in ("neon", "avx2", "avx512")
    prof = DeviceProfile(
        name=island_name,
        vendor="cpu",
        arch="CPU_SIMD",
        vulkan_vendor_id=0,
        warp_size=8,
        min_subgroup_size=8,
        max_subgroup_size=16,
        max_workgroup_size=max(16, int(probe.cpu_cores)),
        max_shmem_bytes=int(probe.cpu_l1d_bytes),
        shmem_banks=8,
        shmem_bank_width_bytes=8,
        broadcast_tg_sram=True,
        regs_per_sm=128,
        max_warps_per_sm=4,
        max_blocks_per_sm=2,
        reg_alloc_granularity=1,
        warp_alloc_granularity=1,
        max_regs_per_thread=64,
        sm_count=int(probe.cpu_cores),
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=has_simd_dot,
        fp16_dot2=False,
        fp16_support=True,
        peak_bw_gbs=float(probe.cpu_peak_bw_gbs),
        peak_fp16_tflops=float(probe.cpu_peak_fp16_tflops),
        cache_line_bytes=64,
        vram_guard_mib=0.0,
        notes=f"CPU {isa.upper()} fallback island for Q1_0/TQ1_0 + SKVP arbitration.",
        driver_backend="cpu",
    )
    validate_device_profile_bounds(prof)
    return register_bootstrapped_profile(prof)


def _aligned_block_size(profile: DeviceProfile, desired: int) -> int:
    ws = max(1, profile.warp_size)
    cap = max(ws, profile.max_workgroup_size)
    clamped = min(desired, cap)
    aligned = (clamped // ws) * ws
    return max(ws, min(cap, aligned))


def arbitrate_cpu_fallback(
    gpu_profile: DeviceProfile,
    probe: RawProbeData,
    *,
    cpu_arch: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Arbitrate between the synthesized GPU island and CPU NEON/AVX2 fallback island
    across decode_q1 (Q1_0/TQ1_0 + SKVP), decode_kquant, and prefill regimes.
    """
    validate_device_profile_bounds(gpu_profile)
    cpu_profile = synthesize_cpu_fallback_profile(probe, cpu_arch=cpu_arch)
    cpu_island = cpu_profile.name

    bs_dec = _aligned_block_size(gpu_profile, 128)
    regs_dec = min(48, gpu_profile.max_regs_per_thread)
    shm_dec = min(4096, gpu_profile.max_shmem_bytes)
    occ_dec = compute_occupancy(gpu_profile, bs_dec, regs_dec, shm_dec, gpu_profile.warp_size)

    bs_pre = _aligned_block_size(gpu_profile, 256)
    regs_pre = min(64, gpu_profile.max_regs_per_thread)
    shm_pre = min(16384, gpu_profile.max_shmem_bytes)
    occ_pre = compute_occupancy(gpu_profile, bs_pre, regs_pre, shm_pre, gpu_profile.warp_size)

    has_simd = cpu_island in ("cpu_neon", "cpu_avx2")
    cpu_q1_eff = 0.85 if has_simd else 0.45
    cpu_kq_eff = 0.72 if has_simd else 0.40
    cpu_pre_eff = 0.62 if has_simd else 0.35

    cpu_q1_score = float(round(cpu_profile.peak_bw_gbs * cpu_q1_eff, 4))
    cpu_kq_score = float(round(cpu_profile.peak_bw_gbs * cpu_kq_eff, 4))
    cpu_pre_score = float(round(cpu_profile.peak_fp16_tflops * cpu_pre_eff, 4))

    if gpu_profile.is_cpu:
        regimes: Dict[str, Dict[str, Any]] = {
            "decode_q1": {
                "winner": cpu_island,
                "gpu_score": 0.0,
                "cpu_score": cpu_q1_score,
                "gpu_occupancy": 0.0,
                "reason": "no_vulkan_gpu_using_cpu_simd_q1_skvp",
            },
            "decode_kquant": {
                "winner": cpu_island,
                "gpu_score": 0.0,
                "cpu_score": cpu_kq_score,
                "gpu_occupancy": 0.0,
                "reason": "no_vulkan_gpu_using_cpu_simd",
            },
            "prefill": {
                "winner": cpu_island,
                "gpu_score": 0.0,
                "cpu_score": cpu_pre_score,
                "gpu_occupancy": 0.0,
                "reason": "no_vulkan_gpu_using_cpu_simd",
            },
        }
        return {
            "cpu_island": cpu_island,
            "gpu_island": gpu_profile.name,
            "overall_winner": cpu_island,
            "cpu_fallback_active": True,
            "regimes": regimes,
        }

    small_core_scale = 0.75 if gpu_profile.sm_count <= 2 else 1.0
    bw_occ_sat = 0.0 if occ_dec.occupancy <= 0.0 else min(1.0, occ_dec.occupancy / 0.25)
    comp_occ_sat = 0.0 if occ_pre.occupancy <= 0.0 else min(1.0, occ_pre.occupancy / 0.25)

    # 1. decode_q1 (Q1_0 / TQ1_0 + SKVP bit-plane popcount vs CPU SIMD vcnt/vpshufb)
    gpu_q1_eff = 0.72 if gpu_profile.int_dot_product else (0.58 if gpu_profile.fp16_support else 0.45)
    gpu_q1_score = float(
        round(gpu_profile.peak_bw_gbs * gpu_q1_eff * small_core_scale * bw_occ_sat, 4)
    )
    q1_winner = "gpu" if gpu_q1_score >= cpu_q1_score else cpu_island

    # 2. decode_kquant (Q4_K / Q8_0 decode)
    gpu_kq_eff = 0.78 if gpu_profile.int_dot_product else (0.62 if gpu_profile.fp16_support else 0.45)
    gpu_kq_score = float(
        round(gpu_profile.peak_bw_gbs * gpu_kq_eff * small_core_scale * bw_occ_sat, 4)
    )
    kq_winner = "gpu" if gpu_kq_score >= cpu_kq_score else cpu_island

    # 3. prefill (n=512 compute roofline)
    gpu_pre_eff = 0.78 if gpu_profile.coopmat_support else (
        0.55 if (gpu_profile.fp16_dot2 or gpu_profile.int_dot_product) else 0.42
    )
    gpu_pre_score = float(
        round(gpu_profile.peak_fp16_tflops * gpu_pre_eff * comp_occ_sat, 4)
    )
    pre_winner = "gpu" if gpu_pre_score >= cpu_pre_score else cpu_island

    regimes = {
        "decode_q1": {
            "winner": q1_winner,
            "gpu_score": gpu_q1_score,
            "cpu_score": cpu_q1_score,
            "gpu_occupancy": float(round(occ_dec.occupancy, 4)),
            "reason": (
                "gpu_bw_and_intdot_exceeds_cpu_skvp"
                if q1_winner == "gpu"
                else "cpu_simd_q1_skvp_beats_weak_gpu_bus"
            ),
        },
        "decode_kquant": {
            "winner": kq_winner,
            "gpu_score": gpu_kq_score,
            "cpu_score": cpu_kq_score,
            "gpu_occupancy": float(round(occ_dec.occupancy, 4)),
            "reason": (
                "gpu_bw_exceeds_cpu_simd"
                if kq_winner == "gpu"
                else "cpu_simd_beats_weak_gpu_bus"
            ),
        },
        "prefill": {
            "winner": pre_winner,
            "gpu_score": gpu_pre_score,
            "cpu_score": cpu_pre_score,
            "gpu_occupancy": float(round(occ_pre.occupancy, 4)),
            "reason": (
                "gpu_fp16_compute_exceeds_cpu"
                if pre_winner == "gpu"
                else "cpu_simd_compute_beats_weak_gpu"
            ),
        },
    }

    gpu_wins = sum(1 for r in regimes.values() if r["winner"] == "gpu")
    overall_winner = "gpu" if gpu_wins >= 2 else cpu_island
    return {
        "cpu_island": cpu_island,
        "gpu_island": gpu_profile.name,
        "overall_winner": overall_winner,
        "cpu_fallback_active": any(r["winner"] == cpu_island for r in regimes.values()),
        "regimes": regimes,
    }


def profile_to_dict(profile: DeviceProfile) -> Dict[str, Any]:
    """Serialize DeviceProfile with strict typed fields and finite floats."""
    validate_device_profile_bounds(profile)
    d = asdict(profile)
    d["peak_bw_gbs"] = float(profile.peak_bw_gbs)
    d["peak_fp16_tflops"] = float(profile.peak_fp16_tflops)
    d["vram_guard_mib"] = float(profile.vram_guard_mib)
    _assert_all_finite_json(d, "DeviceProfile")
    return d


def profile_from_dict(data: Mapping[str, Any]) -> DeviceProfile:
    """Strictly deserialize DeviceProfile rejecting coerced types, bool strings, and NaN/Inf."""
    obj = _strict_dict(data, "DeviceProfile")
    expected_keys = {f for f in DeviceProfile.__dataclass_fields__}
    optional_keys = {"driver_backend", "prefer_f16_b", "device_name", "device_uuid", "slc_bytes_override"}
    required_keys = expected_keys - optional_keys
    missing = sorted(required_keys - set(obj.keys()))
    extra = sorted(set(obj.keys()) - expected_keys)
    if missing:
        raise ValueError(f"DeviceProfile missing fields: {missing}")
    if extra:
        raise ValueError(f"DeviceProfile unexpected fields: {extra}")
    drv_backend = ""
    if "driver_backend" in obj:
        drv_backend = _strict_str(obj["driver_backend"], "profile.driver_backend", allow_empty=True)
    prefer_f16_b = False
    if "prefer_f16_b" in obj:
        prefer_f16_b = _strict_bool(obj["prefer_f16_b"], "profile.prefer_f16_b")

    prof = DeviceProfile(
        name=_strict_str(obj["name"], "profile.name"),
        vendor=_strict_str(obj["vendor"], "profile.vendor"),
        arch=_strict_str(obj["arch"], "profile.arch"),
        vulkan_vendor_id=_strict_int(obj["vulkan_vendor_id"], "profile.vulkan_vendor_id"),
        warp_size=_strict_int(obj["warp_size"], "profile.warp_size"),
        min_subgroup_size=_strict_int(obj["min_subgroup_size"], "profile.min_subgroup_size"),
        max_subgroup_size=_strict_int(obj["max_subgroup_size"], "profile.max_subgroup_size"),
        max_workgroup_size=_strict_int(obj["max_workgroup_size"], "profile.max_workgroup_size"),
        max_shmem_bytes=_strict_int(obj["max_shmem_bytes"], "profile.max_shmem_bytes"),
        shmem_banks=_strict_int(obj["shmem_banks"], "profile.shmem_banks"),
        shmem_bank_width_bytes=_strict_int(obj["shmem_bank_width_bytes"], "profile.shmem_bank_width_bytes"),
        broadcast_tg_sram=_strict_bool(obj["broadcast_tg_sram"], "profile.broadcast_tg_sram"),
        regs_per_sm=_strict_int(obj["regs_per_sm"], "profile.regs_per_sm"),
        max_warps_per_sm=_strict_int(obj["max_warps_per_sm"], "profile.max_warps_per_sm"),
        max_blocks_per_sm=_strict_int(obj["max_blocks_per_sm"], "profile.max_blocks_per_sm"),
        reg_alloc_granularity=_strict_int(obj["reg_alloc_granularity"], "profile.reg_alloc_granularity"),
        warp_alloc_granularity=_strict_int(obj["warp_alloc_granularity"], "profile.warp_alloc_granularity"),
        max_regs_per_thread=_strict_int(obj["max_regs_per_thread"], "profile.max_regs_per_thread"),
        sm_count=_strict_int(obj["sm_count"], "profile.sm_count"),
        coopmat_support=_strict_bool(obj["coopmat_support"], "profile.coopmat_support"),
        coopmat_m=_strict_int(obj["coopmat_m"], "profile.coopmat_m"),
        coopmat_n=_strict_int(obj["coopmat_n"], "profile.coopmat_n"),
        coopmat_k=_strict_int(obj["coopmat_k"], "profile.coopmat_k"),
        coopmat_int_support=_strict_bool(obj["coopmat_int_support"], "profile.coopmat_int_support"),
        int_dot_product=_strict_bool(obj["int_dot_product"], "profile.int_dot_product"),
        fp16_dot2=_strict_bool(obj["fp16_dot2"], "profile.fp16_dot2"),
        fp16_support=_strict_bool(obj["fp16_support"], "profile.fp16_support"),
        peak_bw_gbs=_strict_float(obj["peak_bw_gbs"], "profile.peak_bw_gbs"),
        peak_fp16_tflops=_strict_float(obj["peak_fp16_tflops"], "profile.peak_fp16_tflops"),
        cache_line_bytes=_strict_int(obj["cache_line_bytes"], "profile.cache_line_bytes"),
        vram_guard_mib=_strict_float(obj["vram_guard_mib"], "profile.vram_guard_mib"),
        notes=_strict_str(obj["notes"], "profile.notes", allow_empty=True),
        device_name=_strict_str(obj.get("device_name", ""), "profile.device_name", allow_empty=True),
        device_uuid=_strict_str(obj.get("device_uuid", ""), "profile.device_uuid", allow_empty=True),
        slc_bytes_override=_strict_int(obj.get("slc_bytes_override", 0), "profile.slc_bytes_override"),
        driver_backend=drv_backend,
        prefer_f16_b=prefer_f16_b,
    )
    validate_device_profile_bounds(prof)
    return register_bootstrapped_profile(prof)


def calibrate_probe_with_roof(probe: RawProbeData, roof: Mapping[str, Any]) -> RawProbeData:
    """Calibrate a RawProbeData with empirical sandrunes.silicon_roof.v1 measurements."""
    validate_probe_bounds(probe)
    obj = _strict_dict(roof, "silicon_roof")
    if obj.get("schema_version") != "sandrunes.silicon_roof.v1":
        raise ValueError(f"Expected schema_version='sandrunes.silicon_roof.v1', got {obj.get('schema_version')!r}")
    stream_bw = _strict_number_as_float(obj.get("stream_read_gbs"), "silicon_roof.stream_read_gbs")
    if "empirical_dram_roof_gbps" in obj and obj["empirical_dram_roof_gbps"] is not None:
        emp_bw = _strict_number_as_float(obj["empirical_dram_roof_gbps"], "silicon_roof.empirical_dram_roof_gbps")
        if emp_bw > stream_bw:
            stream_bw = emp_bw
    peak_gflops = _strict_number_as_float(obj.get("peak_fp32_gflops"), "silicon_roof.peak_fp32_gflops")
    if stream_bw <= 0.0 or peak_gflops <= 0.0:
        raise ValueError(f"Empirical roof measurements must be > 0, got bw={stream_bw}, gflops={peak_gflops}")
    peak_tflops = max(float(probe.peak_fp16_tflops), peak_gflops / 1000.0)
    cal = RawProbeData(
        **{
            **probe.to_dict(),
            "peak_bw_gbs": stream_bw,
            "peak_fp16_tflops": peak_tflops,
            "notes": (
                f"{probe.notes} Calibrated with sandrunes.silicon_roof.v1 "
                f"(stream_read={stream_bw:.2f} GB/s, peak_fp32={peak_gflops:.2f} GFLOPS)."
            ).strip(),
        }
    )
    validate_probe_bounds(cal)
    return cal


def seal_runtime_profile(
    probe: RawProbeData,
    *,
    cpu_arch: Optional[str] = None,
    prefer_f16_b: bool = False,
) -> Dict[str, Any]:
    """Synthesize, arbitrate CPU fallback, and seal a portable runtime DeviceProfile."""
    gpu_profile = synthesize_device_profile(probe, prefer_f16_b=prefer_f16_b)
    cpu_profile = synthesize_cpu_fallback_profile(probe, cpu_arch=cpu_arch)
    arbitration = arbitrate_cpu_fallback(gpu_profile, probe, cpu_arch=cpu_arch)
    payload: Dict[str, Any] = {
        "profile_version": PROFILE_VERSION,
        "profile": profile_to_dict(gpu_profile),
        "cpu_fallback_profile": profile_to_dict(cpu_profile),
        "probe": probe.to_dict(),
        "arbitration": arbitration,
    }
    payload["profile_sha256"] = _canonical_sha256(payload)
    return payload


def _validate_arbitration(arb: Any) -> None:
    obj = _strict_dict(arb, "arbitration")
    req_keys = {"cpu_island", "gpu_island", "overall_winner", "cpu_fallback_active", "regimes"}
    if set(obj.keys()) != req_keys:
        raise ValueError(f"arbitration keys mismatch: {sorted(obj.keys())}")
    _strict_str(obj["cpu_island"], "arbitration.cpu_island")
    _strict_str(obj["gpu_island"], "arbitration.gpu_island")
    _strict_str(obj["overall_winner"], "arbitration.overall_winner")
    _strict_bool(obj["cpu_fallback_active"], "arbitration.cpu_fallback_active")
    regimes = _strict_dict(obj["regimes"], "arbitration.regimes")
    if set(regimes.keys()) != {"decode_q1", "decode_kquant", "prefill"}:
        raise ValueError(f"arbitration.regimes keys mismatch: {sorted(regimes.keys())}")
    for rname, rdata in regimes.items():
        r = _strict_dict(rdata, f"arbitration.regimes.{rname}")
        if set(r.keys()) != {"winner", "gpu_score", "cpu_score", "gpu_occupancy", "reason"}:
            raise ValueError(f"arbitration.regimes.{rname} keys mismatch")
        _strict_str(r["winner"], f"arbitration.regimes.{rname}.winner")
        gs = _strict_float(r["gpu_score"], f"arbitration.regimes.{rname}.gpu_score")
        cs = _strict_float(r["cpu_score"], f"arbitration.regimes.{rname}.cpu_score")
        occ = _strict_float(r["gpu_occupancy"], f"arbitration.regimes.{rname}.gpu_occupancy")
        if gs < 0.0 or cs < 0.0 or not (0.0 <= occ <= 1.0):
            raise ValueError(f"arbitration.regimes.{rname} numeric bounds invalid")
        _strict_str(r["reason"], f"arbitration.regimes.{rname}.reason")


def verify_sealed_profile(payload: Any) -> Tuple[DeviceProfile, DeviceProfile, RawProbeData, Dict[str, Any]]:
    """
    Fail-closed verification of a sealed sandrunes.device_profile.v1 payload.

    Rejects tampered fields, bad SHA-256, wrong profile_version, missing fields,
    string booleans, int/float type coercions, NaN/Inf, and invalid hardware limits.
    """
    obj = _strict_dict(payload, "sealed_profile")
    _assert_all_finite_json(obj, "sealed_profile")

    req_top = {
        "profile_version",
        "profile",
        "cpu_fallback_profile",
        "probe",
        "arbitration",
        "profile_sha256",
    }
    missing = sorted(req_top - set(obj.keys()))
    extra = sorted(set(obj.keys()) - req_top)
    if missing:
        raise ValueError(f"Sealed profile missing metadata keys: {missing}")
    if extra:
        raise ValueError(f"Sealed profile unexpected keys: {extra}")

    ver = _strict_str(obj["profile_version"], "profile_version")
    if ver != PROFILE_VERSION:
        raise ValueError(f"Unsupported profile_version {ver!r}; expected {PROFILE_VERSION!r}")

    digest = _strict_str(obj["profile_sha256"], "profile_sha256")
    if not _is_valid_sha256_hex(digest):
        raise ValueError("profile_sha256 must be 64 lowercase hex characters")

    body = {k: v for k, v in obj.items() if k != "profile_sha256"}
    expected_digest = _canonical_sha256(body)
    if digest != expected_digest:
        raise ValueError(f"profile_sha256 mismatch: got {digest}, expected {expected_digest}")

    gpu_profile = profile_from_dict(obj["profile"])
    cpu_profile = profile_from_dict(obj["cpu_fallback_profile"])
    if not cpu_profile.is_cpu:
        raise ValueError("cpu_fallback_profile must have vendor='cpu'")
    probe = RawProbeData.from_dict(obj["probe"], strict_floats=True)
    _validate_arbitration(obj["arbitration"])

    cpu_arch_map = {
        "cpu_neon": "neon",
        "cpu_avx2": "avx2",
        "cpu_scalar": "scalar",
    }
    derived_cpu_arch = cpu_arch_map.get(cpu_profile.name)
    if derived_cpu_arch is None:
        raise ValueError(f"Unsupported cpu_fallback_profile name: {cpu_profile.name!r}")
    if cpu_profile.name == "cpu_avx2" and probe.cpu_isa == "avx512":
        derived_cpu_arch = "avx512"

    if gpu_profile.prefer_f16_b and (gpu_profile.is_cpu or not probe.fp16_support):
        raise ValueError("gpu profile prefer_f16_b requires a GPU probe with fp16_support=True")
    expected_gpu = synthesize_device_profile(probe, prefer_f16_b=gpu_profile.prefer_f16_b)
    if "device_name" not in obj["profile"] and "device_uuid" not in obj["probe"]:
        gpu_profile = replace(gpu_profile, device_name=probe.device_name)
    if gpu_profile != expected_gpu:
        raise ValueError("gpu profile inconsistent with sealed probe")
    expected_cpu = synthesize_cpu_fallback_profile(probe, cpu_arch=derived_cpu_arch)
    if cpu_profile != expected_cpu:
        raise ValueError("cpu_fallback_profile inconsistent with sealed probe")

    arb = obj["arbitration"]
    valid_winners = {cpu_profile.name} if gpu_profile.is_cpu else {"gpu", cpu_profile.name}
    if arb["overall_winner"] not in valid_winners:
        raise ValueError(
            f"arbitration.overall_winner {arb['overall_winner']!r} not in valid winners {sorted(valid_winners)}"
        )

    expected_arb = arbitrate_cpu_fallback(gpu_profile, probe, cpu_arch=derived_cpu_arch)
    if arb != expected_arb:
        raise ValueError("arbitration payload inconsistent with arbitrate_cpu_fallback")

    register_bootstrapped_profile(gpu_profile)
    return gpu_profile, cpu_profile, probe, dict(arb)


def save_sealed_profile(path: Union[str, Path], sealed_payload: Mapping[str, Any]) -> Path:
    """Verify then atomically write a sealed profile JSON file."""
    verify_sealed_profile(sealed_payload)
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp.{os.getpid()}")
    text = canonical_json_dumps(dict(sealed_payload), indent=2) + "\n"
    try:
        tmp_p.write_text(text, encoding="utf-8")
        os.replace(tmp_p, out_p)
    except OSError:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise
    return out_p


def load_sealed_profile(
    path: Union[str, Path],
) -> Tuple[DeviceProfile, DeviceProfile, RawProbeData, Dict[str, Any], Dict[str, Any]]:
    """Load and strictly verify a sealed profile JSON file (fail-closed)."""
    raw = Path(path).read_text(encoding="utf-8")
    obj = json.loads(raw, parse_constant=_reject_json_constant)
    gpu_prof, cpu_prof, probe, arb = verify_sealed_profile(obj)
    return gpu_prof, cpu_prof, probe, arb, obj


def run_bootstrap(
    *,
    probe_json: Optional[Union[str, Path]] = None,
    fixture: Optional[str] = None,
    out_profile: Optional[Union[str, Path]] = None,
    verify_profile: Optional[Union[str, Path]] = None,
    cpu_arch: Optional[str] = None,
    prefer_f16_b: bool = False,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Unified entrypoint for CLI `sandrune bootstrap` and `evolve bootstrap`."""
    if verify_profile is not None:
        gpu_prof, cpu_prof, probe, arb, payload = load_sealed_profile(verify_profile)
        return {
            "mode": "verify",
            "verified": True,
            "profile_path": str(verify_profile),
            "profile_version": payload["profile_version"],
            "profile_sha256": payload["profile_sha256"],
            "gpu_profile": gpu_prof.name,
            "cpu_island": cpu_prof.name,
            "overall_winner": arb["overall_winner"],
            "arbitration": arb,
            "device_name": probe.device_name,
        }

    if probe_json is not None and fixture is not None:
        raise ValueError("Specify at most one of --probe-json or --fixture")

    cuda_roof = None
    if fixture is not None:
        probe = get_reference_probe(fixture)
        source_kind = f"fixture:{fixture}"
    elif probe_json is not None:
        probe = load_probe_json(probe_json)
        source_kind = f"probe_json:{probe_json}"
    else:
        from ..bench_memory_roof import BackendUnavailable

        if backend in ("auto", "cuda"):
            from ..bench_cuda_roof import discover_device, run_probe

            try:
                device = discover_device(0)
                cuda_roof = run_probe(discovery=device)
                probe = probe_cuda_device(cuda_roof)
            except (BackendUnavailable, OSError, subprocess.SubprocessError):
                if backend == "cuda":
                    raise
            else:
                backend = "cuda"
        if backend == "metal" or (backend == "auto" and sys.platform == "darwin"):
            from ..bench_metal_roof import run_probe

            try:
                probe = probe_metal_device(run_probe())
            except (BackendUnavailable, OSError, subprocess.SubprocessError):
                if backend == "metal":
                    raise
            else:
                backend = "metal"
        if backend not in ("cuda", "metal"):
            vk = _probe_vulkan_device() if backend != "cpu" else None
            if backend == "vulkan" and (vk is None or vk["device_type"] == "cpu"):
                raise RuntimeError("No hardware Vulkan device discovered")
            probe = _host_probe_data(_read_cpu_host_info(cpu_arch_override=cpu_arch), vk)
        source_kind = "host_probe"

    sealed = seal_runtime_profile(probe, cpu_arch=cpu_arch, prefer_f16_b=prefer_f16_b)
    gpu_prof, cpu_prof, _, arb = verify_sealed_profile(sealed)

    written_path: Optional[str] = None
    if out_profile is not None:
        saved = save_sealed_profile(out_profile, sealed)
        written_path = str(saved)

    return {
        "mode": "bootstrap",
        "source": source_kind,
        "verified": True,
        "profile_version": sealed["profile_version"],
        "profile_sha256": sealed["profile_sha256"],
        "out_profile": written_path,
        "gpu_profile": profile_to_dict(gpu_prof),
        "cpu_fallback_profile": profile_to_dict(cpu_prof),
        "arbitration": arb,
        "sealed_payload": sealed,
        **({key: cuda_roof[key] for key in ("ceiling_proven", "cache_assisted", "calibration_status")}
           if backend == "cuda" and cuda_roof is not None else {}),
    }


def probe_cuda_device(receipt: Mapping[str, Any]) -> RawProbeData:
    from ..bench_cuda_roof import validate_cuda_roof_receipt

    roof = validate_cuda_roof_receipt(receipt)
    device = roof["device"]
    warp = device["warp_size"]
    cpu = _read_cpu_host_info()
    return RawProbeData(
        **{key: value for key, value in cpu.items() if key != "device_name"},
        device_name=device["name"], device_uuid=device["device_uuid"], vulkan_vendor_id=0x10DE,
        driver_name="cuda", api_version=device["arch"],
        device_type="integrated_gpu" if device["integrated"] else "discrete_gpu",
        uma=device["integrated"], warp_size=warp, min_subgroup_size=warp, max_subgroup_size=warp,
        max_workgroup_size=device["max_threads_per_block"], max_shmem_bytes=device["shared_mem_per_block"],
        shmem_banks=warp, regs_per_sm=device["regs_per_multiprocessor"],
        max_warps_per_sm=device["max_threads_per_multiprocessor"] // warp,
        max_blocks_per_sm=device["max_blocks_per_multiprocessor"],
        reg_alloc_granularity=1, max_regs_per_thread=device["regs_per_block"] // warp,
        sm_count=device["multi_processor_count"], fp16_dot2=True,
        # Positive conservative placeholders satisfy the profile schema when the roof cannot run.
        peak_bw_gbs=roof.get("measured_stream_gbps", 10.0),
        peak_fp16_tflops=roof.get("peak_fp16_tflops", 0.2),
        notes=f"CUDA calibration_status={roof['calibration_status']}; "
              f"cache_assisted={roof['cache_assisted']}; ceiling_proven=False.",
        vram_guard_mib=roof["config"]["alloc_limit_bytes"] / (1 << 20),
    )


def bootstrap_cuda_device(device, roof, max_vram_mib):
    """Register a UUID-scoped CUDA profile using runtime limits and measured rates."""
    from ..bench_cuda_roof import device_identity, validate_device

    validate_device(device)
    probe = probe_cuda_device(roof)
    if device_identity(device) != device_identity(roof["device"]):
        raise ValueError("CUDA discovery and measured roof refer to different devices")
    return synthesize_device_profile(replace(probe, vram_guard_mib=float(max_vram_mib)))


def discover_evolve_target(backend="auto", *, device_name=None, gpu_index=None):
    """Resolve a backend and its live discovery data without a chip-name default."""
    if backend == "auto" and device_name:
        explicit = get_device_profile(device_name)
        backend = ("cpu" if explicit.is_cpu else "metal"
                   if explicit.driver_backend == "apple_metal" else "vulkan")
    from ..bench_memory_roof import BackendUnavailable

    if backend == "auto":
        for kind in ("cuda", "metal", "vulkan"):
            try:
                return discover_evolve_target(kind, gpu_index=gpu_index)
            except (BackendUnavailable, OSError, subprocess.SubprocessError):
                continue
        backend = "cpu"
    if backend == "cuda":
        from ..bench_cuda_roof import discover_device

        if device_name is not None:
            raise ValueError("CUDA selects a visible device with --gpu-index")
        index = 0 if gpu_index is None else gpu_index
        dev = discover_device(index)
        return backend, dev["index"], dev
    if backend == "metal":
        if sys.platform != "darwin":
            raise BackendUnavailable("Metal requires a Darwin host")
        from ..bench_metal_roof import run_probe

        index = 0 if gpu_index is None else gpu_index
        measured = run_probe(device=index)
        profile = (get_device_profile(device_name) if device_name
                   else synthesize_device_profile(probe_metal_device(measured)))
        return backend, index, (profile, measured)
    if backend == "vulkan":
        if device_name is not None:
            # Preserve the configured remote Vulkan target for named campaigns.
            return backend, 1 if gpu_index is None else gpu_index, get_device_profile(device_name)
        vk = _probe_vulkan_device(gpu_index)
        if vk is None or vk["device_type"] == "cpu":
            raise BackendUnavailable("No hardware Vulkan device discovered")
        probe = _host_probe_data(_read_cpu_host_info(), vk)
        return backend, vk["device_index"], synthesize_device_profile(probe)
    if backend == "cpu":
        return backend, None, synthesize_cpu_fallback_profile(probe_host_device(enable_vulkaninfo=False))
    raise ValueError(f"Unsupported Evolve backend {backend!r}")
