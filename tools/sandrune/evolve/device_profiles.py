"""Hardware profiles and SM/CU/core occupancy models for Vulkan, Metal and CPU."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, Optional



@dataclass(frozen=True)
class DeviceProfile:
    """Static architectural parameters for a target GPU or CPU SIMD profile."""

    name: str
    vendor: str
    arch: str
    vulkan_vendor_id: int
    warp_size: int
    min_subgroup_size: int
    max_subgroup_size: int
    max_workgroup_size: int
    max_shmem_bytes: int
    shmem_banks: int
    shmem_bank_width_bytes: int
    broadcast_tg_sram: bool
    regs_per_sm: int
    max_warps_per_sm: int
    max_blocks_per_sm: int
    reg_alloc_granularity: int
    warp_alloc_granularity: int
    max_regs_per_thread: int
    sm_count: int
    coopmat_support: bool
    coopmat_m: int
    coopmat_n: int
    coopmat_k: int
    coopmat_int_support: bool
    int_dot_product: bool
    fp16_dot2: bool
    fp16_support: bool
    peak_bw_gbs: float
    peak_fp16_tflops: float
    cache_line_bytes: int = 128
    vram_guard_mib: float = 0.0
    notes: str = ""
    driver_backend: str = ""
    prefer_f16_b: bool = False
    device_name: str = ""
    device_uuid: str = ""
    slc_bytes_override: int = 0

    @property
    def slc_bytes(self) -> int:
        if self.driver_backend == "apple_metal":
            ref = METAL_DEVICES.get(self.name)
            return metal_slc_floor(ref[0] if ref else self.device_name, self.slc_bytes_override)
        return 0

    def identity_tuple(self) -> tuple[str, str, str]:
        """Return explicit canonical (vendor, arch, driver_backend) identity."""
        return (self.vendor, self.arch, self.driver_backend)

    @property
    def is_cpu(self) -> bool:
        return self.vendor == "cpu"

    @property
    def is_agx(self) -> bool:
        return self.vendor == "apple"

    @property
    def is_nvidia(self) -> bool:
        return self.vendor == "nvidia"

    @property
    def is_amd(self) -> bool:
        return self.vendor == "amd"

    @property
    def is_intel(self) -> bool:
        return self.vendor == "intel"


DEVICE_PROFILES: Dict[str, DeviceProfile] = {
    "nvidia_turing": DeviceProfile(
        name="nvidia_turing",
        vendor="nvidia",
        arch="NVIDIA_TURING",
        vulkan_vendor_id=0x10DE,
        warp_size=32,
        min_subgroup_size=32,
        max_subgroup_size=32,
        max_workgroup_size=1024,
        max_shmem_bytes=49152,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=65536,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,  # per-warp reg alloc granularity (8 regs/thread * 32 lanes)
        warp_alloc_granularity=4,
        max_regs_per_thread=255,
        sm_count=30,  # RTX 2060 Max-Q: 30 SMs, 1920 CUDA cores
        coopmat_support=True,
        coopmat_m=16,
        coopmat_n=16,
        coopmat_k=16,
        coopmat_int_support=True,
        int_dot_product=True,
        fp16_dot2=False,
        fp16_support=True,
        peak_bw_gbs=264.0,
        peak_fp16_tflops=20.0,
        cache_line_bytes=128,
        vram_guard_mib=150.0,
        notes="NVIDIA Turing RTX 2060 Max-Q Vulkan1; strict < 150 MiB VRAM guard.",
        driver_backend="nvidia_proprietary",
    ),
    "amd_rdna2": DeviceProfile(
        name="amd_rdna2",
        vendor="amd",
        arch="AMD_RDNA2",
        vulkan_vendor_id=0x1002,
        warp_size=32,
        min_subgroup_size=32,
        max_subgroup_size=64,
        max_workgroup_size=1024,
        max_shmem_bytes=65536,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=131072,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,
        warp_alloc_granularity=2,
        max_regs_per_thread=256,
        sm_count=8,  # 8 CUs (static + SPIR-V validation profile)
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=True,
        fp16_dot2=True,
        fp16_support=True,
        peak_bw_gbs=88.0,
        peak_fp16_tflops=1.6,
        cache_line_bytes=128,
        vram_guard_mib=0.0,
        notes="RDNA2 fp16 dot2 profile (static + SPIR-V validation).",
        driver_backend="radv",
    ),
    "amd_rdna3": DeviceProfile(
        name="amd_rdna3",
        vendor="amd",
        arch="AMD_RDNA3",
        vulkan_vendor_id=0x1002,
        warp_size=32,
        min_subgroup_size=32,
        max_subgroup_size=64,
        max_workgroup_size=1024,
        max_shmem_bytes=65536,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=98304,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,
        warp_alloc_granularity=2,
        max_regs_per_thread=256,
        sm_count=48,
        coopmat_support=True,
        coopmat_m=16,
        coopmat_n=16,
        coopmat_k=16,
        coopmat_int_support=True,
        int_dot_product=True,
        fp16_dot2=True,
        fp16_support=True,
        peak_bw_gbs=640.0,
        peak_fp16_tflops=50.0,
        cache_line_bytes=128,
        vram_guard_mib=0.0,
        notes="RDNA3 WMMA 16x16x16 + wave32 profile.",
        driver_backend="radv",
    ),
    "intel_uhd_gen9": DeviceProfile(
        name="intel_uhd_gen9",
        vendor="intel",
        arch="OTHER",
        vulkan_vendor_id=0x8086,
        warp_size=32,
        min_subgroup_size=8,
        max_subgroup_size=32,
        max_workgroup_size=512,
        max_shmem_bytes=65536,
        shmem_banks=16,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=32768,
        max_warps_per_sm=56,
        max_blocks_per_sm=16,
        reg_alloc_granularity=128,
        warp_alloc_granularity=1,
        max_regs_per_thread=128,
        sm_count=24,
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=False,
        fp16_dot2=False,
        fp16_support=True,
        peak_bw_gbs=45.0,
        peak_fp16_tflops=0.8,
        cache_line_bytes=64,
        vram_guard_mib=512.0,
        notes="Intel UHD Graphics Gen9 (CML GT2, non-DP4A scalar, 128 GRFs).",
        driver_backend="anv",
    ),
    "intel_xe1": DeviceProfile(
        name="intel_xe1",
        vendor="intel",
        arch="INTEL_XE1",
        vulkan_vendor_id=0x8086,
        warp_size=16,
        min_subgroup_size=8,
        max_subgroup_size=32,
        max_workgroup_size=1024,
        max_shmem_bytes=65536,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=16,
        reg_alloc_granularity=128,
        warp_alloc_granularity=1,
        max_regs_per_thread=128,
        sm_count=128,
        coopmat_support=True,
        coopmat_m=8,
        coopmat_n=16,
        coopmat_k=16,
        coopmat_int_support=True,
        int_dot_product=True,
        fp16_dot2=False,
        fp16_support=True,
        peak_bw_gbs=400.0,
        peak_fp16_tflops=16.0,
        cache_line_bytes=64,
        vram_guard_mib=0.0,
        notes="Intel Arc Xe1 DPAS 8x16x16 coopmat1.",
        driver_backend="anv",
    ),
    "apple_agx_m1": DeviceProfile(
        name="apple_agx_m1",
        vendor="apple",
        arch="APPLE_AGX_HONEYKRISP",
        vulkan_vendor_id=0x106B,
        warp_size=32,
        min_subgroup_size=32,
        max_subgroup_size=32,
        max_workgroup_size=1024,
        max_shmem_bytes=32768,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=True,
        regs_per_sm=65536,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,
        warp_alloc_granularity=1,
        max_regs_per_thread=128,  # >128 GPRs drops occupancy and risks spills
        sm_count=16,  # M1 Pro 16-core
        coopmat_support=True,
        coopmat_m=8,
        coopmat_n=8,
        coopmat_k=8,
        coopmat_int_support=False,
        int_dot_product=False,
        fp16_dot2=False,
        fp16_support=True,
        peak_bw_gbs=168.6,
        peak_fp16_tflops=5.2,
        cache_line_bytes=128,
        vram_guard_mib=0.0,
        notes="Apple M1 Pro Mesa Honeykrisp 0x6f 8x8x8; broadcast TG-SRAM 32,768 B exact.",
        driver_backend="honeykrisp",
    ),
    "cpu_avx2_neon": DeviceProfile(
        name="cpu_avx2_neon",
        vendor="cpu",
        arch="CPU_SIMD",
        vulkan_vendor_id=0,
        warp_size=8,
        min_subgroup_size=8,
        max_subgroup_size=16,
        max_workgroup_size=16,
        max_shmem_bytes=32768,  # L1D cache slice
        shmem_banks=8,
        shmem_bank_width_bytes=8,
        broadcast_tg_sram=True,
        regs_per_sm=128,
        max_warps_per_sm=4,
        max_blocks_per_sm=2,
        reg_alloc_granularity=1,
        warp_alloc_granularity=1,
        max_regs_per_thread=64,
        sm_count=8,
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=True,
        fp16_dot2=False,
        fp16_support=True,
        peak_bw_gbs=68.0,
        peak_fp16_tflops=0.8,
        cache_line_bytes=64,
        vram_guard_mib=0.0,
        notes="CPU AVX2/NEON L1D-resident micro-kernel layout profile.",
        driver_backend="cpu",
    ),
}


# Estimated SLC sizes for cold working-set checks.
SLC_BYTES = {
    "Apple M1": 8 << 20,
    "Apple M4": 16 << 20,
    "Apple A17 Pro": 24 << 20,
    "Apple A18 Pro": 24 << 20,
}

# Reference configurations only. Certification uses measured rates.
METAL_DEVICES = {
    "apple_a17_pro_metal": ("Apple A17 Pro", 6, 51.2, 4.3),
    "apple_a18_pro_metal": ("Apple A18 Pro", 6, 60.0, 5.0),
    "apple_m1_metal": ("Apple M1", 8, 68.25, 5.2),
    "apple_m4_metal": ("Apple M4", 10, 120.0, 9.2),
}
for _key, (_model, _cores, _bw, _estimate) in METAL_DEVICES.items():
    DEVICE_PROFILES[_key] = DeviceProfile(
        vendor="apple", vulkan_vendor_id=0x106B, warp_size=32,
        min_subgroup_size=32, max_subgroup_size=32, max_workgroup_size=1024,
        max_shmem_bytes=32768, shmem_banks=32, shmem_bank_width_bytes=4,
        broadcast_tg_sram=True, regs_per_sm=65536, max_warps_per_sm=32,
        max_blocks_per_sm=16, reg_alloc_granularity=256, warp_alloc_granularity=1,
        max_regs_per_thread=128, coopmat_support=False, coopmat_m=0, coopmat_n=0,
        coopmat_k=0, coopmat_int_support=False, int_dot_product=False,
        fp16_dot2=False, fp16_support=True,
        name=_key, arch=_model.upper().replace(" ", "_"),
        sm_count=_cores, peak_bw_gbs=_bw, peak_fp16_tflops=_estimate,
        driver_backend="apple_metal", vram_guard_mib=512.0,
        notes=f"{_model} native Metal. FP16 peak is an estimate.",
    )


def normalize_device_name(name: str, *, metal: bool = False) -> str:
    normalized = " ".join(name.casefold().split())
    return normalized.removesuffix(" gpu") if metal else normalized


def metal_slc_floor(name: str, override: int = 0) -> int:
    normalized = normalize_device_name(name, metal=True) if isinstance(name, str) else ""
    for model, size in SLC_BYTES.items():
        if normalized == model.casefold():
            return size
    return override or (64 << 20)


def normalize_device_uuid(value: str) -> str:
    return value.replace("-", "").lower()


def matches_roof_device(profile: DeviceProfile, device: dict) -> bool:
    if type(device.get("vendor_id")) is not int or device["vendor_id"] != profile.vulkan_vendor_id:
        return False
    name = device.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    if profile.device_uuid:
        uuid = device.get("device_uuid", device.get("uuid"))
        if not isinstance(uuid, str) or normalize_device_uuid(uuid) != normalize_device_uuid(profile.device_uuid):
            return False
    if (profile.driver_backend == "cuda") != (device.get("driver_name") == "cuda"):
        return False
    metal = profile.driver_backend == "apple_metal"
    ref = METAL_DEVICES.get(profile.name) if metal else None
    expected = ref[0] if ref else profile.device_name
    if expected:
        return normalize_device_name(name, metal=metal) == normalize_device_name(expected, metal=metal)
    if metal:
        return False
    patterns = {
        "nvidia_turing": r"turing|tu10[246]|tu11[67]|rtx ?20[678]0|gtx ?16[56]0",
        "amd_rdna2": r"rdna ?2|navi ?2[1-4]|gfx103\w|rx ?6\d{3}\w*",
        "amd_rdna3": r"rdna ?3|navi ?3[1-3]|gfx11\w\w|rx ?7\d{3}\w*",
        "intel_uhd_gen9": r"gen ?9|(?:u?hd) graphics (?:5|6)\d\d|cml|kbl|skl|cfl",
        "intel_xe1": r"xe1|iris\(r\) xe|iris xe|dg[12]|tgl|adl",
        "apple_agx_m1": r"m1|g13g|g13s|g13c",
    }
    pattern = patterns.get(profile.name)
    return bool(pattern and re.search(r"\b(?:" + pattern + r")\b", name, re.I))


def get_device_profile(name: str) -> DeviceProfile:
    return resolve_device_profile(name)


_BOOTSTRAPPED_PROFILES: Dict[str, DeviceProfile] = {}


def register_bootstrapped_profile(profile: DeviceProfile) -> DeviceProfile:
    """Register a synthesized unseen-* DeviceProfile in the runtime lookup table."""
    if not isinstance(profile, DeviceProfile):
        raise TypeError(f"profile must be a DeviceProfile, got {type(profile).__name__}")
    if profile.name not in DEVICE_PROFILES:
        _BOOTSTRAPPED_PROFILES[profile.name] = profile
    return profile


def resolve_device_profile(name: str, profile: Optional[DeviceProfile] = None) -> DeviceProfile:
    """Resolve either a static DEVICE_PROFILES entry, a bootstrapped unseen-* profile, or an explicit DeviceProfile."""
    if profile is not None:
        if not isinstance(profile, DeviceProfile):
            raise TypeError(f"profile must be a DeviceProfile, got {type(profile).__name__}")
        if name and profile.name != name:
            raise ValueError(f"DeviceProfile name mismatch: expected {name!r}, got {profile.name!r}")
        return profile
    if name in DEVICE_PROFILES:
        return DEVICE_PROFILES[name]
    if name in _BOOTSTRAPPED_PROFILES:
        return _BOOTSTRAPPED_PROFILES[name]
    valid = ", ".join(sorted(DEVICE_PROFILES))
    raise KeyError(f"Unknown device profile {name!r}; expected one of: {valid} (or register bootstrapped profile)")


@dataclass(frozen=True)
class OccupancyEstimate:
    active_warps_per_sm: int
    max_warps_per_sm: int
    occupancy: float
    limiting_factor: str
    warps_by_regs: int
    warps_by_shmem: int
    warps_by_wg: int
    regs_aligned: int


def compute_occupancy(
    profile: DeviceProfile,
    block_size: int,
    regs_per_thread: int,
    shmem_bytes: int,
    warp_size: int | None = None,
) -> OccupancyEstimate:
    """Compute theoretical SM/CU active-warp occupancy including hardware reg cliffs."""
    ws = max(1, warp_size or profile.warp_size)
    gen9_eu = profile.vendor == "intel" and not profile.coopmat_support
    if gen9_eu:
        # Gen9 EU executes SIMD16 when <= 128 GRFs and falls back to SIMD8 (>128 GRFs spills);
        # software WARP (16 vs 32) inside mul_mm_scalar does not alter hardware EU thread count.
        hw_simd = 16 if (regs_per_thread <= 0 or regs_per_thread <= profile.max_regs_per_thread) else 8
        warps_per_wg = max(1, (block_size + hw_simd - 1) // hw_simd)
    else:
        warps_per_wg = max(1, (block_size + ws - 1) // ws)

    # Register allocation per warp rounded up to hardware granularity
    if regs_per_thread <= 0:
        warps_by_regs = profile.max_warps_per_sm
        regs_aligned = 0
    elif profile.is_nvidia:
        # NVIDIA Turing allocates registers in 256-register chunks per warp (8 regs/thread).
        regs_per_warp_raw = regs_per_thread * ws
        gran = profile.reg_alloc_granularity
        regs_per_warp = ((regs_per_warp_raw + gran - 1) // gran) * gran
        regs_aligned = regs_per_warp // ws
        raw_warps = profile.regs_per_sm // max(1, regs_per_warp)
        # Round down to warp allocation granularity per SM partition, aligned to WG size.
        wg_fit = min(profile.max_blocks_per_sm, raw_warps // warps_per_wg)
        warps_by_regs = wg_fit * warps_per_wg
    else:
        regs_aligned = regs_per_thread
        if profile.is_agx:
            # AGX GPR occupancy steps sharply at 104 / 128 / 192 / 256 GPRs.
            if regs_per_thread <= 104:
                max_w = profile.max_warps_per_sm
            elif regs_per_thread <= 128:
                max_w = (profile.max_warps_per_sm * 3) // 4
            elif regs_per_thread <= 192:
                max_w = profile.max_warps_per_sm // 2
            else:
                max_w = profile.max_warps_per_sm // 4
            warps_by_regs = (max_w // warps_per_wg) * warps_per_wg
        elif profile.is_cpu:
            # SIMD vector register file is shared across the vector lanes of one hardware thread.
            raw_warps = profile.regs_per_sm // max(1, regs_per_thread)
            warps_by_regs = (max(1, min(profile.max_warps_per_sm, raw_warps)) // warps_per_wg) * warps_per_wg
        elif gen9_eu:
            max_w = profile.max_warps_per_sm if regs_per_thread <= profile.max_regs_per_thread else (profile.max_warps_per_sm // 2)
            blocks_by_r = min(profile.max_blocks_per_sm, max_w // warps_per_wg)
            warps_by_regs = blocks_by_r * warps_per_wg
        else:
            raw_warps = profile.regs_per_sm // max(1, regs_per_thread * ws)
            warps_by_regs = (min(profile.max_warps_per_sm, raw_warps) // warps_per_wg) * warps_per_wg

    if shmem_bytes <= 0:
        blocks_by_shmem = profile.max_blocks_per_sm
    elif shmem_bytes > profile.max_shmem_bytes:
        blocks_by_shmem = 0
    else:
        blocks_by_shmem = min(profile.max_blocks_per_sm, profile.max_shmem_bytes // shmem_bytes)
    warps_by_shmem = blocks_by_shmem * warps_per_wg

    blocks_by_wg = min(profile.max_blocks_per_sm, profile.max_warps_per_sm // warps_per_wg)
    warps_by_wg = blocks_by_wg * warps_per_wg

    active_warps = max(0, min(warps_by_regs, warps_by_shmem, warps_by_wg, profile.max_warps_per_sm))
    occ = active_warps / float(profile.max_warps_per_sm)

    if active_warps == 0:
        limiting = "infeasible"
    elif warps_by_shmem <= warps_by_regs and warps_by_shmem <= warps_by_wg and shmem_bytes > 0:
        limiting = "shmem"
    elif warps_by_regs <= warps_by_wg:
        limiting = "registers"
    else:
        limiting = "block_limit"

    return OccupancyEstimate(
        active_warps_per_sm=active_warps,
        max_warps_per_sm=profile.max_warps_per_sm,
        occupancy=occ,
        limiting_factor=limiting,
        warps_by_regs=warps_by_regs,
        warps_by_shmem=warps_by_shmem,
        warps_by_wg=warps_by_wg,
        regs_aligned=regs_aligned,
    )
