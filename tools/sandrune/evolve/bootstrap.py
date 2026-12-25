"""Zero-knowledge unseen-chip bootstrap, CPU NEON/AVX2 fallback arbitration, and sealed runtime profiles."""

from __future__ import annotations

from dataclasses import asdict, make_dataclass, replace
import hashlib, json, math, os, platform, re, shutil, subprocess, sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from .device_profiles import (
    DeviceProfile, compute_occupancy, get_device_profile, normalize_device_uuid, register_bootstrapped_profile,
)

PROBE_VERSION = "sandrunes.probe.v1"
PROFILE_VERSION = "sandrunes.device_profile.v1"

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_SLUG_RE = re.compile(r"[^a-z0-9_]+")
_VENDOR_BY_ID: Dict[int, str] = {
    0: "cpu", 0x10DE: "nvidia", 0x1002: "amd", 0x8086: "intel",
    0x106B: "apple", 0x5143: "qualcomm", 0x13B5: "arm", 0x1010: "imgtec",
}
_ALLOWED_DEVICE_TYPES = frozenset({"integrated_gpu", "discrete_gpu", "virtual_gpu", "cpu", "other"})
_ALLOWED_CPU_ISAS = frozenset({"neon", "avx2", "avx512", "sse4_2", "scalar"})

def _is_valid_sha256_hex(val: Any) -> bool:
    return type(val) is str and len(val) == 64 and _SHA256_RE.fullmatch(val) is not None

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
    if type(val) is not float or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite strict float, got {val!r}")
    return val

def _strict_number_as_float(val: Any, name: str) -> float:
    if type(val) not in (int, float) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite int or float, got {val!r}")
    return float(val)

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
    kw: Dict[str, Any] = {"sort_keys": True, "ensure_ascii": True, "allow_nan": False}
    kw["separators" if indent is None else "indent"] = (",", ":") if indent is None else indent
    return json.dumps(obj, **kw)

def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()

def _sanitize_slug(raw: str, fallback: str) -> str:
    return (_SLUG_RE.sub("_", raw.strip().lower()).strip("_"))[:64] or fallback

def _parse_typed_fields(
    cls: Any, data: Mapping[str, Any], *, label: str, prefix: str,
    optional: Dict[str, Any], allow_empty_strs: frozenset[str],
    float_fields: frozenset[str], bool_fields: frozenset[str], int_fields: frozenset[str],
    strict_floats: bool,
) -> Dict[str, Any]:
    obj = _strict_dict(data, label)
    expected = set(cls.__dataclass_fields__)
    if missing := sorted((expected - set(optional)) - set(obj)):
        raise ValueError(f"{label} missing fields: {missing}")
    if extra := sorted(set(obj) - expected):
        raise ValueError(f"{label} unexpected fields: {extra}")
    flt = _strict_float if strict_floats else _strict_number_as_float
    return {
        k: (
            _strict_bool(v, f"{prefix}.{k}") if k in bool_fields else
            _strict_int(v, f"{prefix}.{k}") if k in int_fields else
            flt(v, f"{prefix}.{k}") if k in float_fields else
            _strict_str(v, f"{prefix}.{k}", allow_empty=(k in allow_empty_strs))
        )
        for k in expected
        for v in (obj[k] if k in obj else optional[k],)
    }

_PROBE_BOOLS = frozenset({"broadcast_tg_sram", "coopmat_support", "coopmat_int_support", "int_dot_product", "fp16_dot2", "fp16_support", "uma"})
_PROBE_FLOATS = frozenset({"peak_bw_gbs", "peak_fp16_tflops", "vram_guard_mib", "cpu_peak_bw_gbs", "cpu_peak_fp16_tflops"})
_PROBE_INTS = frozenset({
    "vulkan_vendor_id", "max_workgroup_size", "min_subgroup_size", "max_subgroup_size", "warp_size",
    "max_shmem_bytes", "shmem_banks", "shmem_bank_width_bytes", "regs_per_sm", "max_warps_per_sm",
    "max_blocks_per_sm", "reg_alloc_granularity", "warp_alloc_granularity", "max_regs_per_thread",
    "sm_count", "coopmat_m", "coopmat_n", "coopmat_k", "cache_line_bytes", "cpu_cores", "cpu_l1d_bytes", "slc_bytes_override",
})
_PROBE_EMPTY_STRS = frozenset({"driver_name", "notes", "device_uuid"})

class _RawProbeMethods:
    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)  # type: ignore[arg-type]
        for k in _PROBE_FLOATS:
            raw[k] = float(raw[k])
        _assert_all_finite_json(raw, "RawProbeData")
        return raw

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict_floats: bool = False) -> Any:
        p = _parse_typed_fields(
            cls, data, label="RawProbeData", prefix="probe", optional={"device_uuid": "", "slc_bytes_override": 0},
            allow_empty_strs=_PROBE_EMPTY_STRS, float_fields=_PROBE_FLOATS,
            bool_fields=_PROBE_BOOLS, int_fields=_PROBE_INTS, strict_floats=strict_floats,
        )
        if p["probe_version"] != PROBE_VERSION:
            raise ValueError(f"Unsupported probe_version {p['probe_version']!r}; expected {PROBE_VERSION!r}")
        if p["device_type"] not in _ALLOWED_DEVICE_TYPES or p["cpu_isa"] not in _ALLOWED_CPU_ISAS:
            raise ValueError(f"Invalid probe device_type={p['device_type']!r} or cpu_isa={p['cpu_isa']!r}")
        inst = cls(**p)
        validate_probe_bounds(inst)
        return inst

RawProbeData = make_dataclass(
    "RawProbeData",
    [
        ("device_name", str), ("vulkan_vendor_id", int), ("device_type", str, "integrated_gpu"),
        ("driver_name", str, ""), ("api_version", str, "1.3.0"), ("max_workgroup_size", int, 256),
        ("min_subgroup_size", int, 32), ("max_subgroup_size", int, 32), ("warp_size", int, 0),
        ("max_shmem_bytes", int, 32768), ("shmem_banks", int, 32), ("shmem_bank_width_bytes", int, 4),
        ("broadcast_tg_sram", bool, False), ("regs_per_sm", int, 65536), ("max_warps_per_sm", int, 32),
        ("max_blocks_per_sm", int, 16), ("reg_alloc_granularity", int, 256), ("warp_alloc_granularity", int, 1),
        ("max_regs_per_thread", int, 128), ("sm_count", int, 8), ("coopmat_support", bool, False),
        ("coopmat_m", int, 0), ("coopmat_n", int, 0), ("coopmat_k", int, 0),
        ("coopmat_int_support", bool, False), ("int_dot_product", bool, False), ("fp16_dot2", bool, False),
        ("fp16_support", bool, True), ("peak_bw_gbs", float, 10.0), ("peak_fp16_tflops", float, 0.2),
        ("cache_line_bytes", int, 64), ("vram_guard_mib", float, 0.0), ("uma", bool, True),
        ("cpu_arch", str, "unknown"), ("cpu_isa", str, "scalar"), ("cpu_cores", int, 4),
        ("cpu_peak_bw_gbs", float, 16.0), ("cpu_peak_fp16_tflops", float, 0.25), ("cpu_l1d_bytes", int, 32768),
        ("probe_version", str, PROBE_VERSION), ("notes", str, ""), ("device_uuid", str, ""), ("slc_bytes_override", int, 0),
    ],
    bases=(_RawProbeMethods,), frozen=True,
)

_REF_PROBE_ROWS: Tuple[Tuple[Any, ...], ...] = (
    ("adreno830", "Qualcomm Adreno 830", 0x5143, "turnip", "1.3.295", 1024, 64, 128, 64, 32768, 32, False,
     131072, 32, 16, 256, 2, 128, 12, True, True, 76.8, 4.8, 128, 8, 38.0, 0.55, 65536,
     "Qualcomm mobile GPU fixture: strong FP16/int_dot, 32 KiB SLM."),
    ("mali_immortalis_g720", "ARM Immortalis-G720", 0x13B5, "mali_vulkan", "1.3.280", 512, 16, 16, 16, 32768, 16, False,
     32768, 64, 16, 128, 1, 128, 12, True, True, 68.0, 3.2, 64, 8, 34.0, 0.45, 65536,
     "ARM Mali Immortalis edge GPU fixture: wave16 + int_dot/fp16_dot2."),
    ("rabbit_r1_pvr", "PowerVR Rogue GE8320 MT6765", 0x1010, "pvr_vulkan", "1.1.0", 128, 32, 32, 32, 16384, 16, False,
     16384, 8, 4, 128, 1, 64, 2, False, False, 7.5, 0.05, 64, 8, 12.8, 0.18, 32768,
     "Weak legacy PowerVR GE8320 edge fixture on MT6765 (~7.5 GB/s bus); CPU NEON beats GPU."),
    ("apple_m4_kk", "Apple M4 KosmicKrisp", 0x106B, "kosmickrisp", "1.4.0", 1024, 32, 32, 32, 32768, 32, True,
     65536, 32, 16, 256, 1, 128, 10, True, False, 102.0, 4.2, 128, 10, 68.0, 0.90, 65536,
     "Apple M4 KosmicKrisp Vulkan-on-Metal edge/laptop profile."),
)
REFERENCE_PROBES: Dict[str, Any] = {
    r[0]: RawProbeData(
        device_name=r[1], vulkan_vendor_id=r[2], driver_name=r[3], api_version=r[4],
        max_workgroup_size=r[5], min_subgroup_size=r[6], max_subgroup_size=r[7], warp_size=r[8],
        max_shmem_bytes=r[9], shmem_banks=r[10], broadcast_tg_sram=r[11], regs_per_sm=r[12],
        max_warps_per_sm=r[13], max_blocks_per_sm=r[14], reg_alloc_granularity=r[15],
        warp_alloc_granularity=r[16], max_regs_per_thread=r[17], sm_count=r[18],
        int_dot_product=r[19], fp16_dot2=r[20], peak_bw_gbs=r[21], peak_fp16_tflops=r[22],
        cache_line_bytes=r[23], cpu_arch="aarch64", cpu_isa="neon", cpu_cores=r[24],
        cpu_peak_bw_gbs=r[25], cpu_peak_fp16_tflops=r[26], cpu_l1d_bytes=r[27], notes=r[28],
    )
    for r in _REF_PROBE_ROWS
}

_COMMON_POS_INTS = (
    "min_subgroup_size", "max_workgroup_size", "max_shmem_bytes", "shmem_banks",
    "shmem_bank_width_bytes", "regs_per_sm", "max_warps_per_sm", "max_blocks_per_sm",
    "reg_alloc_granularity", "warp_alloc_granularity", "max_regs_per_thread", "sm_count", "cache_line_bytes",
)

def _check_hw_bounds(obj: Any, *, prefix: str, allow_zero_warp: bool, strict_types: bool) -> None:
    if strict_types:
        for fn in ("vulkan_vendor_id", "max_subgroup_size", "warp_size", "coopmat_m", "coopmat_n", "coopmat_k"):
            _strict_int(getattr(obj, fn), f"{prefix}{fn}")
    if not (0 <= obj.vulkan_vendor_id <= 0xFFFFFFFF):
        raise ValueError(f"{prefix}vulkan_vendor_id out of range: {obj.vulkan_vendor_id}")
    for fn in _COMMON_POS_INTS:
        v = _strict_int(getattr(obj, fn), f"{prefix}{fn}") if strict_types else getattr(obj, fn)
        if v <= 0:
            raise ValueError(f"{prefix}{fn} must be > 0, got {v}")
    if obj.max_subgroup_size < obj.min_subgroup_size:
        raise ValueError(f"{prefix}max_subgroup_size < min_subgroup_size")
    in_sg = obj.min_subgroup_size <= obj.warp_size <= obj.max_subgroup_size
    if (obj.warp_size < 0 or (obj.warp_size > 0 and not in_sg)) if allow_zero_warp else not in_sg:
        raise ValueError(f"{prefix}warp_size outside [min_subgroup_size, max_subgroup_size]")
    cm_dims = (obj.coopmat_m, obj.coopmat_n, obj.coopmat_k)
    if (any(d <= 0 for d in cm_dims)) if obj.coopmat_support else any(d != 0 for d in cm_dims):
        raise ValueError(f"{prefix}coopmat_m/n/k inconsistent with coopmat_support={obj.coopmat_support}")
    for fn, positive in (("peak_bw_gbs", True), ("peak_fp16_tflops", True), ("vram_guard_mib", False)):
        val = _strict_float(getattr(obj, fn), f"{prefix}{fn}") if strict_types else getattr(obj, fn)
        if not math.isfinite(val) or (val <= 0.0 if positive else val < 0.0):
            raise ValueError(f"{prefix}{fn} must be finite and {'> 0' if positive else '>= 0'}")

def validate_probe_bounds(probe: Any) -> None:
    if probe.device_uuid and not re.fullmatch(r"[0-9a-f]{32}", normalize_device_uuid(probe.device_uuid)):
        raise ValueError("invalid probe.device_uuid")
    if probe.slc_bytes_override < 0 or probe.cpu_cores <= 0 or probe.cpu_l1d_bytes <= 0:
        raise ValueError("probe slc_bytes_override/cpu_cores/cpu_l1d_bytes out of bounds")
    _check_hw_bounds(probe, prefix="", allow_zero_warp=True, strict_types=False)
    for fn in ("cpu_peak_bw_gbs", "cpu_peak_fp16_tflops"):
        if not math.isfinite(getattr(probe, fn)) or getattr(probe, fn) <= 0.0:
            raise ValueError(f"{fn} must be finite and > 0")

def validate_device_profile_bounds(profile: DeviceProfile) -> None:
    for fn in ("name", "vendor", "arch"):
        _strict_str(getattr(profile, fn), f"profile.{fn}")
    for fn in ("broadcast_tg_sram", "coopmat_support", "coopmat_int_support", "int_dot_product", "fp16_dot2", "fp16_support", "prefer_f16_b"):
        _strict_bool(getattr(profile, fn), f"profile.{fn}")
    if profile.prefer_f16_b and (profile.is_cpu or not profile.fp16_support):
        raise ValueError("profile.prefer_f16_b requires a GPU profile with fp16_support=True")
    _check_hw_bounds(profile, prefix="profile.", allow_zero_warp=False, strict_types=True)
    _strict_str(profile.notes, "profile.notes", allow_empty=True)

def _read_cpu_host_info(cpu_arch_override: Optional[str] = None) -> Dict[str, Any]:
    machine, cores = platform.machine().lower() or "unknown", max(1, os.cpu_count() or 1)
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore") if Path("/proc/cpuinfo").is_file() else ""
    except OSError:
        cpuinfo = ""
    if cpu_arch_override and cpu_arch_override != "auto":
        isa = cpu_arch_override.strip().lower()
        if isa not in _ALLOWED_CPU_ISAS:
            raise ValueError(f"Unsupported --cpu-arch {cpu_arch_override!r}; expected auto or one of {sorted(_ALLOWED_CPU_ISAS)}")
    else:
        from .baremetal_cpu_eval import detect_host_isa
        isa = detect_host_isa(hardware=True)
    l1d_bytes = 32768
    try:
        cp = Path("/sys/devices/system/cpu/cpu0/cache/index0/size")
        if cp.is_file() and (m := re.match(r"^(\d+)([KM])?$", cp.read_text(encoding="utf-8", errors="ignore").strip().upper())):
            val = int(m.group(1)) * {"K": 1024, "M": 1024 * 1024}.get(m.group(2) or "", 1)
            if val >= 4096:
                l1d_bytes = val
    except OSError:
        pass
    est_bw = min(128.0, max(12.0, float(cores) * (4.0 if isa in ("neon", "avx2", "avx512") else 2.0)))
    est_tf = min(4.0, max(0.08, float(cores) * (0.04 if isa == "avx512" else (0.025 if isa in ("neon", "avx2") else 0.008))))
    if platform.system() == "Darwin":
        try:
            model = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
        except (OSError, subprocess.SubprocessError):
            model = ""
    else:
        cm = re.search(r"^(?:model name|Hardware)\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        model = cm.group(1).strip() if cm else ""
    return {
        "device_name": model or f"CPU {machine} {isa.upper()}", "cpu_arch": machine, "cpu_isa": isa,
        "cpu_cores": cores, "cpu_l1d_bytes": l1d_bytes,
        "cpu_peak_bw_gbs": float(round(est_bw, 3)), "cpu_peak_fp16_tflops": float(round(est_tf, 4)),
    }

_VK_TYPE_PRIO = (
    ("PHYSICAL_DEVICE_TYPE_DISCRETE_GPU", "discrete_gpu", 0), ("PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU", "integrated_gpu", 1),
    ("PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU", "virtual_gpu", 2), ("PHYSICAL_DEVICE_TYPE_CPU", "cpu", 4),
)

def _parse_vulkaninfo_summary(txt: str, device_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
    gpu_blocks = [b for b in re.split(r"(?=^GPU\d+:)", txt, flags=re.MULTILINE) if re.match(r"^GPU\d+:", b)]
    if not gpu_blocks:
        return None
    sel = (
        min(gpu_blocks, key=lambda b: next((p for tok, _, p in _VK_TYPE_PRIO if tok in b), 3))
        if device_index is None
        else next((b for b in gpu_blocks if b.startswith(f"GPU{device_index}:")), None)
    )
    if sel is None:
        return None
    def _m(pat: str) -> Optional[str]:
        return hit.group(1).strip() if (hit := re.search(pat, sel)) else None
    raw_v = _m(r"vendorID\s*=\s*(0x[0-9a-fA-F]+|\d+)")
    vendor_id = int(raw_v, 0) if raw_v else 0
    sg = int(r) if (r := _m(r"subgroupSize\s*=\s*(\d+)")) else 32
    min_sg = int(r) if (r := _m(r"minSubgroupSize\s*=\s*(\d+)")) else sg
    max_sg = max(min_sg, int(r) if (r := _m(r"maxSubgroupSize\s*=\s*(\d+)")) else sg)
    features: Dict[str, bool] = {}
    for ln in sel.splitlines():
        if fm := re.match(r"^\s*([A-Za-z0-9_]+)\s*(?:=|:)\s*(.+?)\s*$", ln):
            fk, fv = fm.group(1), fm.group(2).strip().lower()
            if fv in ("true", "1") and fk not in features:
                features[fk] = True
            elif fv in ("false", "0"):
                features[fk] = False
    if "VK_KHR_cooperative_matrix" in features:
        coop = features["VK_KHR_cooperative_matrix"]
    elif re.search(r"^\s*VK_KHR_cooperative_matrix\b(?:\s*:\s*extension\s+revision\b|\s*$)", sel, re.MULTILINE):
        coop = features.get("cooperativeMatrix", True)
    else:
        coop = features.get("cooperativeMatrix", False)
    uuid = normalize_device_uuid(u) if (u := _m(r"deviceUUID\s*=\s*([0-9a-fA-F-]+)")) else ""
    return {
        "device_index": int(sel[3:sel.index(":")]), "device_name": _m(r"deviceName\s*=\s*(.+)") or "Unknown Vulkan Device",
        "vulkan_vendor_id": vendor_id, "device_uuid": "" if set(uuid) == {"0"} else uuid,
        "device_type": next((dt for tok, dt, _ in _VK_TYPE_PRIO if tok in sel), "integrated_gpu"),
        "driver_name": _m(r"driverName\s*=\s*(.+)") or "",
        "api_version": _m(r"apiVersion\s*=\s*(?:\d+\s*\()?([0-9]+\.[0-9]+\.[0-9]+)") or "1.3.0",
        "max_workgroup_size": max(32, int(w)) if (w := _m(r"maxComputeWorkGroupInvocations\s*=\s*(\d+)")) else 256,
        "min_subgroup_size": max(1, min_sg), "max_subgroup_size": max(1, max_sg), "warp_size": max(min_sg, min(sg, max_sg)),
        "max_shmem_bytes": max(0, int(s)) if (s := _m(r"maxComputeSharedMemorySize\s*=\s*(\d+)")) else 32768,
        "int_dot_product": features.get("shaderIntegerDotProduct", False),
        "fp16_support": features.get("shaderFloat16", False), "coopmat_support": coop,
    }

def _probe_vulkan_device(device_index: Optional[int] = None, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    if not shutil.which("vulkaninfo"):
        return None
    try:
        proc = subprocess.run(["vulkaninfo"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=timeout)
    except (subprocess.SubprocessError, OSError):
        return None
    return _parse_vulkaninfo_summary(proc.stdout, device_index) if proc.returncode == 0 and proc.stdout else None

def probe_host_device(*, enable_vulkaninfo: bool = True, vulkan_timeout_s: float = 2.0, cpu_arch: Optional[str] = None) -> Any:
    return _host_probe_data(_read_cpu_host_info(cpu_arch_override=cpu_arch), _probe_vulkan_device(timeout=vulkan_timeout_s) if enable_vulkaninfo else None)

def _host_probe_data(cpu_info: Dict[str, Any], vk_parsed: Optional[Dict[str, Any]]) -> Any:
    cpu_kw = {k: v for k, v in cpu_info.items() if k != "device_name"}
    if vk_parsed is None or vk_parsed.get("device_type") == "cpu":
        return RawProbeData(
            **cpu_kw, device_name=cpu_info["device_name"], vulkan_vendor_id=0, device_type="cpu",
            driver_name="cpu_simd", api_version="0.0.0", max_workgroup_size=max(16, cpu_info["cpu_cores"]),
            min_subgroup_size=8, max_subgroup_size=16, warp_size=8, max_shmem_bytes=cpu_info["cpu_l1d_bytes"],
            shmem_banks=8, shmem_bank_width_bytes=8, broadcast_tg_sram=True, regs_per_sm=128,
            max_warps_per_sm=4, max_blocks_per_sm=2, reg_alloc_granularity=1, max_regs_per_thread=64,
            sm_count=cpu_info["cpu_cores"], int_dot_product=(cpu_info["cpu_isa"] in ("neon", "avx2", "avx512")),
            peak_bw_gbs=cpu_info["cpu_peak_bw_gbs"], peak_fp16_tflops=cpu_info["cpu_peak_fp16_tflops"],
            notes="Host CPU fallback probe (no hardware Vulkan GPU active).",
        )
    is_disc, coop = vk_parsed["device_type"] == "discrete_gpu", bool(vk_parsed["coopmat_support"])
    cm = 8 if (vk_parsed["vulkan_vendor_id"] == 0x106B and coop) else (16 if coop else 0)
    return RawProbeData(
        **cpu_kw, **{k: vk_parsed[k] for k in ("device_name", "device_uuid", "device_type", "driver_name", "api_version")},
        **{k: int(vk_parsed[k]) for k in ("vulkan_vendor_id", "max_workgroup_size", "min_subgroup_size", "max_subgroup_size", "warp_size", "max_shmem_bytes")},
        broadcast_tg_sram=(vk_parsed["vulkan_vendor_id"] == 0x106B), coopmat_support=coop, coopmat_m=cm, coopmat_n=cm, coopmat_k=cm,
        int_dot_product=bool(vk_parsed["int_dot_product"]), fp16_support=bool(vk_parsed["fp16_support"]),
        peak_bw_gbs=float(cpu_info["cpu_peak_bw_gbs"] * (3.0 if is_disc else 1.2)),
        peak_fp16_tflops=float(cpu_info["cpu_peak_fp16_tflops"] * (8.0 if is_disc else 2.5)),
        cache_line_bytes=128 if is_disc else 64, uma=not is_disc, notes="Live Vulkan + CPU host probe.",
    )

def load_probe_json(source: Union[str, Path, Mapping[str, Any]]) -> Any:
    obj = json.loads(Path(source).read_text(encoding="utf-8"), parse_constant=_reject_json_constant) if isinstance(source, (str, Path)) else source
    _assert_all_finite_json(obj, "probe")
    if isinstance(obj, dict) and obj.get("backend") in ("cuda", "metal"):
        return probe_cuda_device(obj) if obj["backend"] == "cuda" else probe_metal_device(obj)
    return RawProbeData.from_dict(obj, strict_floats=False)

def probe_metal_device(receipt: Mapping[str, Any]) -> Any:
    from ..bench_metal_roof import validate_metal_roof_receipt
    data = validate_metal_roof_receipt(receipt)
    dev, cpu = data["device"], _read_cpu_host_info()
    sg = _strict_int(dev.get("subgroup_size"), "device.subgroup_size")
    if _strict_int(dev.get("recommended_working_set_bytes"), "device.recommended_working_set_bytes") < 0:
        raise ValueError("recommended working set must be nonnegative")
    return RawProbeData(
        **{k: v for k, v in cpu.items() if k != "device_name"},
        device_name=dev["name"], device_uuid=dev["device_uuid"], vulkan_vendor_id=dev["vendor_id"],
        driver_name="apple_metal", api_version="Metal",
        max_workgroup_size=_strict_int(dev.get("max_workgroup_size"), "device.max_workgroup_size"),
        min_subgroup_size=sg, max_subgroup_size=sg, warp_size=sg,
        max_shmem_bytes=_strict_int(dev.get("max_shmem_bytes"), "device.max_shmem_bytes"),
        slc_bytes_override=data["slc_bytes"], peak_bw_gbs=float(data["stream_read_uvec4"]["gbs"]),
        peak_fp16_tflops=float(data["measured_peak_tflops"]),
        vram_guard_mib=data["config"]["alloc_limit_bytes"] / (1 << 20), sm_count=1,
        notes="Native Metal limits and measured STREAM/FP16 roof. Occupancy inputs are estimates.",
    )

def get_reference_probe(name: str) -> Any:
    if name not in REFERENCE_PROBES:
        raise KeyError(f"Unknown reference probe {name!r}; expected one of: {', '.join(sorted(REFERENCE_PROBES))}")
    return REFERENCE_PROBES[name]

def _normalize_driver_backend(probe: Any, vendor: str) -> str:
    if probe.device_type == "cpu" or probe.vulkan_vendor_id == 0:
        return "cpu"
    drv = (probe.driver_name or "").strip().lower()
    if drv == "cuda":
        return "cuda"
    for needles, label in (
        (("kosmickrisp", "kosmic"), "kosmickrisp"), (("moltenvk", "molten"), "moltenvk"),
        (("honeykrisp", "asahi"), "honeykrisp"), (("radv",), "radv"), (("amdvlk",), "amdvlk"),
        (("turnip",), "turnip"), (("nvidia",), "nvidia_proprietary"),
    ):
        if any(tok in drv for tok in needles):
            return label
    if "anv" in drv or ("intel" in drv and "mesa" in drv):
        return "anv"
    return _sanitize_slug(drv, f"{vendor}_vulkan") if drv else f"{vendor}_vulkan"

_COPY_INT = (
    "vulkan_vendor_id", "min_subgroup_size", "max_subgroup_size", "max_workgroup_size", "max_shmem_bytes",
    "shmem_banks", "shmem_bank_width_bytes", "regs_per_sm", "max_warps_per_sm", "max_blocks_per_sm",
    "reg_alloc_granularity", "warp_alloc_granularity", "max_regs_per_thread", "sm_count", "cache_line_bytes", "slc_bytes_override",
)
_COPY_BOOL = ("broadcast_tg_sram", "coopmat_support", "int_dot_product", "fp16_dot2", "fp16_support")
_COPY_FLOAT = ("peak_bw_gbs", "peak_fp16_tflops", "vram_guard_mib")

def synthesize_device_profile(probe: Any, *, prefer_f16_b: bool = False) -> DeviceProfile:
    validate_probe_bounds(probe)
    _strict_bool(prefer_f16_b, "prefer_f16_b")
    if prefer_f16_b and (probe.device_type == "cpu" or probe.vulkan_vendor_id == 0 or not probe.fp16_support):
        raise ValueError("prefer_f16_b requires a GPU probe with fp16_support=True")
    if probe.device_type == "cpu" or probe.vulkan_vendor_id == 0:
        vendor, drv, arch = "cpu", "cpu", "CPU_SIMD"
    else:
        vendor = _VENDOR_BY_ID.get(probe.vulkan_vendor_id, f"vk_0x{probe.vulkan_vendor_id:04x}")
        drv = _normalize_driver_backend(probe, vendor)
        if drv == "cuda":
            arch = probe.api_version
        elif vendor == "apple":
            arch = {"apple_metal": "APPLE_AGX_METAL", "moltenvk": "APPLE_AGX_MOLTENVK", "kosmickrisp": "APPLE_AGX_KOSMICKRISP",
                    "honeykrisp": "APPLE_AGX_HONEYKRISP" if probe.coopmat_support else "APPLE_AGX_HONEYKRISP_SCALAR"}.get(
                drv, "APPLE_AGX_COOPMAT" if probe.coopmat_support else "APPLE_AGX_VULKAN"
            )
        else:
            arch = f"{vendor.upper()}_{'COOPMAT' if probe.coopmat_support else ('INTDOT' if probe.int_dot_product else 'SCALAR')}"
    warp_size = probe.warp_size if probe.warp_size > 0 else max(probe.min_subgroup_size, min(32, probe.max_subgroup_size))
    slug = f"cuda_{probe.device_uuid}" if drv == "cuda" else _sanitize_slug(probe.device_name, f"unseen_{vendor}")
    if vendor == "apple" and drv:
        for sfx in ("_moltenvk", "_kosmickrisp", "_honeykrisp", "_metal"):
            slug = slug.removesuffix(sfx)
        slug = f"{slug}_{drv}"
    prof = DeviceProfile(
        name=slug if slug.startswith("unseen_") else f"unseen_{slug}", vendor=vendor, arch=arch, warp_size=int(warp_size),
        **{k: int(getattr(probe, k)) for k in _COPY_INT},
        **{k: bool(getattr(probe, k)) for k in _COPY_BOOL},
        **{k: float(getattr(probe, k)) for k in _COPY_FLOAT},
        coopmat_m=int(probe.coopmat_m) if probe.coopmat_support else 0,
        coopmat_n=int(probe.coopmat_n) if probe.coopmat_support else 0,
        coopmat_k=int(probe.coopmat_k) if probe.coopmat_support else 0,
        coopmat_int_support=bool(probe.coopmat_int_support) if probe.coopmat_support else False,
        notes=probe.notes or f"Synthesized zero-knowledge profile for vendor={vendor}.",
        driver_backend=drv, prefer_f16_b=bool(prefer_f16_b),
        device_name=probe.device_name, device_uuid=normalize_device_uuid(probe.device_uuid),
    )
    validate_device_profile_bounds(prof)
    return register_bootstrapped_profile(prof)

def synthesize_cpu_fallback_profile(probe: Any, *, cpu_arch: Optional[str] = None) -> DeviceProfile:
    validate_probe_bounds(probe)
    isa = probe.cpu_isa if (not cpu_arch or cpu_arch == "auto") else cpu_arch.strip().lower()
    if isa not in _ALLOWED_CPU_ISAS:
        raise ValueError(f"Unsupported cpu_arch {cpu_arch!r}")
    prof = DeviceProfile(
        name="cpu_neon" if isa == "neon" else ("cpu_avx2" if isa in ("avx2", "avx512") else "cpu_scalar"),
        vendor="cpu", arch="CPU_SIMD", vulkan_vendor_id=0, warp_size=8, min_subgroup_size=8, max_subgroup_size=16,
        max_workgroup_size=max(16, int(probe.cpu_cores)), max_shmem_bytes=int(probe.cpu_l1d_bytes),
        shmem_banks=8, shmem_bank_width_bytes=8, broadcast_tg_sram=True, regs_per_sm=128,
        max_warps_per_sm=4, max_blocks_per_sm=2, reg_alloc_granularity=1, warp_alloc_granularity=1,
        max_regs_per_thread=64, sm_count=int(probe.cpu_cores), coopmat_support=False, coopmat_m=0,
        coopmat_n=0, coopmat_k=0, coopmat_int_support=False, int_dot_product=(isa in ("neon", "avx2", "avx512")),
        fp16_dot2=False, fp16_support=True, peak_bw_gbs=float(probe.cpu_peak_bw_gbs),
        peak_fp16_tflops=float(probe.cpu_peak_fp16_tflops), cache_line_bytes=64, vram_guard_mib=0.0,
        notes=f"CPU {isa.upper()} fallback island for Q1_0/TQ1_0 + SKVP arbitration.", driver_backend="cpu",
    )
    validate_device_profile_bounds(prof)
    return register_bootstrapped_profile(prof)

def _aligned_block_size(profile: DeviceProfile, desired: int) -> int:
    ws, cap = max(1, profile.warp_size), max(1, profile.warp_size, profile.max_workgroup_size)
    return max(ws, min(cap, (min(desired, cap) // ws) * ws))

def arbitrate_cpu_fallback(gpu_profile: DeviceProfile, probe: Any, *, cpu_arch: Optional[str] = None) -> Dict[str, Any]:
    validate_device_profile_bounds(gpu_profile)
    cpu_profile = synthesize_cpu_fallback_profile(probe, cpu_arch=cpu_arch)
    cpu_island = cpu_profile.name
    simd = cpu_island in ("cpu_neon", "cpu_avx2")
    cpu_q1 = float(round(cpu_profile.peak_bw_gbs * (0.85 if simd else 0.45), 4))
    cpu_kq = float(round(cpu_profile.peak_bw_gbs * (0.72 if simd else 0.40), 4))
    cpu_pre = float(round(cpu_profile.peak_fp16_tflops * (0.62 if simd else 0.35), 4))
    if gpu_profile.is_cpu:
        regimes = {
            name: {"winner": cpu_island, "gpu_score": 0.0, "cpu_score": cs, "gpu_occupancy": 0.0, "reason": rsn}
            for name, cs, rsn in (("decode_q1", cpu_q1, "no_vulkan_gpu_using_cpu_simd_q1_skvp"),
                                  ("decode_kquant", cpu_kq, "no_vulkan_gpu_using_cpu_simd"),
                                  ("prefill", cpu_pre, "no_vulkan_gpu_using_cpu_simd"))
        }
        return {"cpu_island": cpu_island, "gpu_island": gpu_profile.name, "overall_winner": cpu_island, "cpu_fallback_active": True, "regimes": regimes}
    occ_dec = compute_occupancy(gpu_profile, _aligned_block_size(gpu_profile, 128), min(48, gpu_profile.max_regs_per_thread), min(4096, gpu_profile.max_shmem_bytes), gpu_profile.warp_size)
    occ_pre = compute_occupancy(gpu_profile, _aligned_block_size(gpu_profile, 256), min(64, gpu_profile.max_regs_per_thread), min(16384, gpu_profile.max_shmem_bytes), gpu_profile.warp_size)
    sm_s = 0.75 if gpu_profile.sm_count <= 2 else 1.0
    bw_s = 0.0 if occ_dec.occupancy <= 0.0 else min(1.0, occ_dec.occupancy / 0.25)
    cp_s = 0.0 if occ_pre.occupancy <= 0.0 else min(1.0, occ_pre.occupancy / 0.25)
    g_q1 = float(round(gpu_profile.peak_bw_gbs * (0.72 if gpu_profile.int_dot_product else (0.58 if gpu_profile.fp16_support else 0.45)) * sm_s * bw_s, 4))
    g_kq = float(round(gpu_profile.peak_bw_gbs * (0.78 if gpu_profile.int_dot_product else (0.62 if gpu_profile.fp16_support else 0.45)) * sm_s * bw_s, 4))
    g_pre = float(round(gpu_profile.peak_fp16_tflops * (0.78 if gpu_profile.coopmat_support else (0.55 if (gpu_profile.fp16_dot2 or gpu_profile.int_dot_product) else 0.42)) * cp_s, 4))
    regimes = {
        name: {"winner": w, "gpu_score": gs, "cpu_score": cs, "gpu_occupancy": float(round(occ, 4)), "reason": rg if w == "gpu" else rc}
        for name, gs, cs, occ, rg, rc in (
            ("decode_q1", g_q1, cpu_q1, occ_dec.occupancy, "gpu_bw_and_intdot_exceeds_cpu_skvp", "cpu_simd_q1_skvp_beats_weak_gpu_bus"),
            ("decode_kquant", g_kq, cpu_kq, occ_dec.occupancy, "gpu_bw_exceeds_cpu_simd", "cpu_simd_beats_weak_gpu_bus"),
            ("prefill", g_pre, cpu_pre, occ_pre.occupancy, "gpu_fp16_compute_exceeds_cpu", "cpu_simd_compute_beats_weak_gpu"),
        )
        for w in ("gpu" if gs >= cs else cpu_island,)
    }
    return {
        "cpu_island": cpu_island, "gpu_island": gpu_profile.name,
        "overall_winner": "gpu" if sum(r["winner"] == "gpu" for r in regimes.values()) >= 2 else cpu_island,
        "cpu_fallback_active": any(r["winner"] == cpu_island for r in regimes.values()), "regimes": regimes,
    }

_DP_BOOLS = frozenset({"broadcast_tg_sram", "coopmat_support", "coopmat_int_support", "int_dot_product", "fp16_dot2", "fp16_support", "prefer_f16_b"})
_DP_FLOATS = frozenset({"peak_bw_gbs", "peak_fp16_tflops", "vram_guard_mib"})
_DP_INTS = frozenset(_COPY_INT) | frozenset({"warp_size", "coopmat_m", "coopmat_n", "coopmat_k"})
_DP_EMPTY_STRS = frozenset({"notes", "driver_backend", "device_name", "device_uuid"})
_DP_OPTIONAL: Dict[str, Any] = {"driver_backend": "", "prefer_f16_b": False, "device_name": "", "device_uuid": "", "slc_bytes_override": 0}

def profile_to_dict(profile: DeviceProfile) -> Dict[str, Any]:
    validate_device_profile_bounds(profile)
    d = asdict(profile)
    for k in _DP_FLOATS:
        d[k] = float(d[k])
    _assert_all_finite_json(d, "DeviceProfile")
    return d

def profile_from_dict(data: Mapping[str, Any]) -> DeviceProfile:
    prof = DeviceProfile(**_parse_typed_fields(
        DeviceProfile, data, label="DeviceProfile", prefix="profile", optional=_DP_OPTIONAL,
        allow_empty_strs=_DP_EMPTY_STRS, float_fields=_DP_FLOATS, bool_fields=_DP_BOOLS, int_fields=_DP_INTS, strict_floats=True,
    ))
    validate_device_profile_bounds(prof)
    return register_bootstrapped_profile(prof)

def calibrate_probe_with_roof(probe: Any, roof: Mapping[str, Any]) -> Any:
    validate_probe_bounds(probe)
    obj = _strict_dict(roof, "silicon_roof")
    if obj.get("schema_version") != "sandrunes.silicon_roof.v1":
        raise ValueError(f"Expected schema_version='sandrunes.silicon_roof.v1', got {obj.get('schema_version')!r}")
    bw = _strict_number_as_float(obj.get("stream_read_gbs"), "silicon_roof.stream_read_gbs")
    if obj.get("empirical_dram_roof_gbps") is not None:
        bw = max(bw, _strict_number_as_float(obj["empirical_dram_roof_gbps"], "silicon_roof.empirical_dram_roof_gbps"))
    gflops = _strict_number_as_float(obj.get("peak_fp32_gflops"), "silicon_roof.peak_fp32_gflops")
    if bw <= 0.0 or gflops <= 0.0:
        raise ValueError(f"Empirical roof measurements must be > 0, got bw={bw}, gflops={gflops}")
    cal = replace(
        probe, peak_bw_gbs=bw, peak_fp16_tflops=max(float(probe.peak_fp16_tflops), gflops / 1000.0),
        notes=f"{probe.notes} Calibrated with sandrunes.silicon_roof.v1 (stream_read={bw:.2f} GB/s, peak_fp32={gflops:.2f} GFLOPS).".strip(),
    )
    validate_probe_bounds(cal)
    return cal

def seal_runtime_profile(probe: Any, *, cpu_arch: Optional[str] = None, prefer_f16_b: bool = False) -> Dict[str, Any]:
    gpu_profile, cpu_profile = synthesize_device_profile(probe, prefer_f16_b=prefer_f16_b), synthesize_cpu_fallback_profile(probe, cpu_arch=cpu_arch)
    payload: Dict[str, Any] = {
        "profile_version": PROFILE_VERSION, "profile": profile_to_dict(gpu_profile),
        "cpu_fallback_profile": profile_to_dict(cpu_profile), "probe": probe.to_dict(),
        "arbitration": arbitrate_cpu_fallback(gpu_profile, probe, cpu_arch=cpu_arch),
    }
    payload["profile_sha256"] = _canonical_sha256(payload)
    return payload

def _validate_arbitration(arb: Any) -> None:
    obj = _strict_dict(arb, "arbitration")
    if set(obj) != {"cpu_island", "gpu_island", "overall_winner", "cpu_fallback_active", "regimes"}:
        raise ValueError(f"arbitration keys mismatch: {sorted(obj)}")
    for k in ("cpu_island", "gpu_island", "overall_winner"):
        _strict_str(obj[k], f"arbitration.{k}")
    _strict_bool(obj["cpu_fallback_active"], "arbitration.cpu_fallback_active")
    regimes = _strict_dict(obj["regimes"], "arbitration.regimes")
    if set(regimes) != {"decode_q1", "decode_kquant", "prefill"}:
        raise ValueError(f"arbitration.regimes keys mismatch: {sorted(regimes)}")
    for rn, rd in regimes.items():
        r = _strict_dict(rd, f"arbitration.regimes.{rn}")
        if set(r) != {"winner", "gpu_score", "cpu_score", "gpu_occupancy", "reason"}:
            raise ValueError(f"arbitration.regimes.{rn} keys mismatch")
        _strict_str(r["winner"], f"arbitration.regimes.{rn}.winner")
        _strict_str(r["reason"], f"arbitration.regimes.{rn}.reason")
        gs, cs, occ = _strict_float(r["gpu_score"], "gpu_score"), _strict_float(r["cpu_score"], "cpu_score"), _strict_float(r["gpu_occupancy"], "gpu_occupancy")
        if gs < 0.0 or cs < 0.0 or not (0.0 <= occ <= 1.0):
            raise ValueError(f"arbitration.regimes.{rn} numeric bounds invalid")

def verify_sealed_profile(payload: Any) -> Tuple[DeviceProfile, DeviceProfile, Any, Dict[str, Any]]:
    obj = _strict_dict(payload, "sealed_profile")
    _assert_all_finite_json(obj, "sealed_profile")
    req_top = {"profile_version", "profile", "cpu_fallback_profile", "probe", "arbitration", "profile_sha256"}
    if set(obj) != req_top:
        raise ValueError(f"Sealed profile keys mismatch: missing={sorted(req_top - set(obj))}, extra={sorted(set(obj) - req_top)}")
    if (ver := _strict_str(obj["profile_version"], "profile_version")) != PROFILE_VERSION:
        raise ValueError(f"Unsupported profile_version {ver!r}; expected {PROFILE_VERSION!r}")
    digest = _strict_str(obj["profile_sha256"], "profile_sha256")
    if not _is_valid_sha256_hex(digest) or digest != _canonical_sha256({k: v for k, v in obj.items() if k != "profile_sha256"}):
        raise ValueError("profile_sha256 invalid or mismatch")
    gpu_profile, cpu_profile = profile_from_dict(obj["profile"]), profile_from_dict(obj["cpu_fallback_profile"])
    if not cpu_profile.is_cpu:
        raise ValueError("cpu_fallback_profile must have vendor='cpu'")
    probe = RawProbeData.from_dict(obj["probe"], strict_floats=True)
    _validate_arbitration(obj["arbitration"])
    derived = {"cpu_neon": "neon", "cpu_avx2": "avx512" if probe.cpu_isa == "avx512" else "avx2", "cpu_scalar": "scalar"}.get(cpu_profile.name)
    if derived is None:
        raise ValueError(f"Unsupported cpu_fallback_profile name: {cpu_profile.name!r}")
    if gpu_profile.prefer_f16_b and (gpu_profile.is_cpu or not probe.fp16_support):
        raise ValueError("gpu profile prefer_f16_b requires a GPU probe with fp16_support=True")
    if "device_name" not in obj["profile"] and "device_uuid" not in obj["probe"]:
        gpu_profile = replace(gpu_profile, device_name=probe.device_name)
    if gpu_profile != synthesize_device_profile(probe, prefer_f16_b=gpu_profile.prefer_f16_b):
        raise ValueError("gpu profile inconsistent with sealed probe")
    if cpu_profile != synthesize_cpu_fallback_profile(probe, cpu_arch=derived):
        raise ValueError("cpu_fallback_profile inconsistent with sealed probe")
    arb = obj["arbitration"]
    if arb["overall_winner"] not in ({cpu_profile.name} if gpu_profile.is_cpu else {"gpu", cpu_profile.name}) or arb != arbitrate_cpu_fallback(gpu_profile, probe, cpu_arch=derived):
        raise ValueError("arbitration payload inconsistent with arbitrate_cpu_fallback")
    register_bootstrapped_profile(gpu_profile)
    return gpu_profile, cpu_profile, probe, dict(arb)

def _atomic_write_json(path: Union[str, Path], payload: Mapping[str, Any]) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp.{os.getpid()}")
    try:
        tmp_p.write_text(canonical_json_dumps(dict(payload), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)
    except OSError:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise
    return out_p

def save_sealed_profile(path: Union[str, Path], sealed_payload: Mapping[str, Any]) -> Path:
    verify_sealed_profile(sealed_payload)
    return _atomic_write_json(path, sealed_payload)

def load_sealed_profile(path: Union[str, Path]) -> Tuple[DeviceProfile, DeviceProfile, Any, Dict[str, Any], Dict[str, Any]]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    return (*verify_sealed_profile(obj), obj)

def run_bootstrap(
    *, probe_json: Optional[Union[str, Path]] = None, fixture: Optional[str] = None,
    out_profile: Optional[Union[str, Path]] = None, verify_profile: Optional[Union[str, Path]] = None,
    cpu_arch: Optional[str] = None, prefer_f16_b: bool = False, backend: str = "auto",
) -> Dict[str, Any]:
    if verify_profile is not None:
        gpu_prof, cpu_prof, probe, arb, payload = load_sealed_profile(verify_profile)
        return {
            "mode": "verify", "verified": True, "profile_path": str(verify_profile),
            "profile_version": payload["profile_version"], "profile_sha256": payload["profile_sha256"],
            "gpu_profile": gpu_prof.name, "cpu_island": cpu_prof.name,
            "overall_winner": arb["overall_winner"], "arbitration": arb, "device_name": probe.device_name,
        }
    if probe_json is not None and fixture is not None:
        raise ValueError("Specify at most one of --probe-json or --fixture")
    cuda_roof = None
    if fixture is not None:
        probe, source_kind = get_reference_probe(fixture), f"fixture:{fixture}"
    elif probe_json is not None:
        probe, source_kind = load_probe_json(probe_json), f"probe_json:{probe_json}"
    else:
        from ..bench_memory_roof import BackendUnavailable
        if backend in ("auto", "cuda"):
            from ..bench_cuda_roof import discover_device, run_probe as run_cuda_probe
            try:
                cuda_roof = run_cuda_probe(discovery=discover_device(0))
                probe, backend = probe_cuda_device(cuda_roof), "cuda"
            except (BackendUnavailable, OSError, subprocess.SubprocessError):
                if backend == "cuda":
                    raise
        if backend == "metal" or (backend == "auto" and sys.platform == "darwin"):
            from ..bench_metal_roof import run_probe as run_metal_probe
            try:
                probe, backend = probe_metal_device(run_metal_probe()), "metal"
            except (BackendUnavailable, OSError, subprocess.SubprocessError):
                if backend == "metal":
                    raise
        if backend not in ("cuda", "metal"):
            vk = _probe_vulkan_device() if backend != "cpu" else None
            if backend == "vulkan" and (vk is None or vk["device_type"] == "cpu"):
                raise RuntimeError("No hardware Vulkan device discovered")
            probe = _host_probe_data(_read_cpu_host_info(cpu_arch_override=cpu_arch), vk)
        source_kind = "host_probe"

    sealed = seal_runtime_profile(probe, cpu_arch=cpu_arch, prefer_f16_b=prefer_f16_b)
    gpu_prof, cpu_prof, _, arb = verify_sealed_profile(sealed)
    return {
        "mode": "bootstrap", "source": source_kind, "verified": True,
        "profile_version": sealed["profile_version"], "profile_sha256": sealed["profile_sha256"],
        "out_profile": str(save_sealed_profile(out_profile, sealed)) if out_profile is not None else None,
        "gpu_profile": profile_to_dict(gpu_prof), "cpu_fallback_profile": profile_to_dict(cpu_prof),
        "arbitration": arb, "sealed_payload": sealed,
        **({k: cuda_roof[k] for k in ("ceiling_proven", "cache_assisted", "calibration_status")}
           if backend == "cuda" and cuda_roof is not None else {}),
    }

def probe_cuda_device(receipt: Mapping[str, Any]) -> Any:
    from ..bench_cuda_roof import validate_cuda_roof_receipt
    roof = validate_cuda_roof_receipt(receipt)
    dev, cpu = roof["device"], _read_cpu_host_info()
    w = dev["warp_size"]
    return RawProbeData(
        **{k: v for k, v in cpu.items() if k != "device_name"},
        device_name=dev["name"], device_uuid=dev["device_uuid"], vulkan_vendor_id=0x10DE, driver_name="cuda",
        api_version=dev["arch"], device_type="integrated_gpu" if dev["integrated"] else "discrete_gpu",
        uma=dev["integrated"], warp_size=w, min_subgroup_size=w, max_subgroup_size=w,
        max_workgroup_size=dev["max_threads_per_block"], max_shmem_bytes=dev["shared_mem_per_block"],
        shmem_banks=w, regs_per_sm=dev["regs_per_multiprocessor"],
        max_warps_per_sm=dev["max_threads_per_multiprocessor"] // w,
        max_blocks_per_sm=dev["max_blocks_per_multiprocessor"], reg_alloc_granularity=1,
        max_regs_per_thread=dev["regs_per_block"] // w, sm_count=dev["multi_processor_count"], fp16_dot2=True,
        peak_bw_gbs=roof.get("measured_stream_gbps", 10.0), peak_fp16_tflops=roof.get("peak_fp16_tflops", 0.2),
        notes=f"CUDA calibration_status={roof['calibration_status']}; cache_assisted={roof['cache_assisted']}; ceiling_proven=False.",
        vram_guard_mib=roof["config"]["alloc_limit_bytes"] / (1 << 20),
    )

def bootstrap_cuda_device(device: Any, roof: Mapping[str, Any], max_vram_mib: float) -> DeviceProfile:
    from ..bench_cuda_roof import device_identity, validate_device
    validate_device(device)
    probe = probe_cuda_device(roof)
    if device_identity(device) != device_identity(roof["device"]):
        raise ValueError("CUDA discovery and measured roof refer to different devices")
    return synthesize_device_profile(replace(probe, vram_guard_mib=float(max_vram_mib)))

def discover_evolve_target(backend: str = "auto", *, device_name: Optional[str] = None, gpu_index: Optional[int] = None) -> Any:
    if backend == "auto" and device_name:
        ex = get_device_profile(device_name)
        backend = "cpu" if ex.is_cpu else ("metal" if ex.driver_backend == "apple_metal" else "vulkan")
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
        dev = discover_device(0 if gpu_index is None else gpu_index)
        return backend, dev["index"], dev
    if backend == "metal":
        if sys.platform != "darwin":
            raise BackendUnavailable("Metal requires a Darwin host")
        from ..bench_metal_roof import run_probe as run_metal_probe
        idx = 0 if gpu_index is None else gpu_index
        measured = run_metal_probe(device=idx)
        return backend, idx, (get_device_profile(device_name) if device_name else synthesize_device_profile(probe_metal_device(measured)), measured)
    if backend == "vulkan":
        if device_name is not None:
            return backend, 1 if gpu_index is None else gpu_index, get_device_profile(device_name)
        vk = _probe_vulkan_device(gpu_index)
        if vk is None or vk["device_type"] == "cpu":
            raise BackendUnavailable("No hardware Vulkan device discovered")
        return backend, vk["device_index"], synthesize_device_profile(_host_probe_data(_read_cpu_host_info(), vk))
    if backend == "cpu":
        return backend, None, synthesize_cpu_fallback_profile(probe_host_device(enable_vulkaninfo=False))
    raise ValueError(f"Unsupported Evolve backend {backend!r}")
