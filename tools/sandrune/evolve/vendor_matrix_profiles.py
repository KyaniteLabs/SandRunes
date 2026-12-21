"""QT-07 vendor matrix-core device profiles and tile genome space.

Schema: ``sandrune.vendor_matrix_profiles_qt07.v1``.

Covers modern matrix-core GPU architectures matching ``device_profiles.py`` and
``kernel_space.py`` field conventions:
  - ``nvidia_ada`` (sm_89): VK_KHR_cooperative_matrix, 16x16x16 F16/BF16/FP8,
    16x16x32 INT8, warp=32, shmem=100 KiB, FP8 E4M3/E5M2.
  - ``nvidia_blackwell`` (sm_100/sm_120): VK_NV_cooperative_matrix2,
    FP8/FP4/MXFP4/F16/BF16/INT8, warp=32, shmem=228 KiB.
  - ``amd_rdna3`` (gfx11): VK_KHR_cooperative_matrix WMMA 16x16x16
    F16/BF16/INT8, wave=32, shmem=64 KiB (no native FP8/FP4).
  - ``amd_rdna4`` (gfx12): VK_KHR_cooperative_matrix WMMA 16x16x16
    F16/BF16/FP8/INT8, wave=32, shmem=64 KiB (no native FP4).
  - ``intel_xe2`` (BMG/LNL): VK_KHR_cooperative_matrix XMX
    8x16x16 / 16x16x16 F16/BF16/INT8, subgroup=16, shmem=128 KiB
    (no native FP8/FP4).

Falsified regimes (non-coopmat devices such as RDNA2, Intel UHD Gen9, CPU,
Metal, AGX violations, and unsupported FP8/FP4 dtypes) fail closed.

CLI:
    python3 -m tools.sandrune.evolve.vendor_matrix_profiles list [--json]
    python3 -m tools.sandrune.evolve.vendor_matrix_profiles generate \
        --profile nvidia_ada --quant fp8 [--max-shmem-bytes N] [--json]
    python3 -m tools.sandrune.evolve.vendor_matrix_profiles validate \
        --profile nvidia_ada --genome '<json>' [--max-shmem-bytes N] [--json]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .autotune_db import (
    ABBA_VERDICT_WIN,
    AUTOTUNE_DB_SCHEMA,
    AutotuneDBError,
    ShapeSpecializedAutotuneDB,
)
from .device_profiles import DEVICE_PROFILES, DeviceProfile, compute_occupancy
from .kernel_space import QUANT_SPECS

SCHEMA = "sandrune.vendor_matrix_profiles_qt07.v1"

_MAX_SAFE_INT = 1 << 30
_MAX_GENOME_FILE_BYTES = 1 << 20
_MAX_STAGE_DEPTH = 4
_VALID_ACC_DTYPES: Tuple[str, ...] = ("f16", "f32")
_VALID_GENOME_KEYS: frozenset[str] = frozenset({
    "profile_id",
    "quant",
    "bm",
    "bn",
    "bk",
    "wm",
    "wn",
    "mma_m",
    "mma_n",
    "mma_k",
    "n_warps",
    "num_stages",
    "stage_bytes",
    "elem_bytes",
    "acc_dtype",
})
_REQUIRED_GENOME_KEYS: Tuple[str, ...] = (
    "profile_id",
    "quant",
    "bm",
    "bn",
    "bk",
    "wm",
    "wn",
    "mma_m",
    "mma_n",
    "mma_k",
    "n_warps",
)


class VendorMatrixProfileError(ValueError):
    """Fail-closed error for invalid profiles, quants, genomes, or CLI inputs."""


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _strict_str(value: Any, name: str) -> str:
    if type(value) is not str:
        raise VendorMatrixProfileError(f"{name} must be a str, got {type(value).__name__}")
    if _has_control_chars(value):
        raise VendorMatrixProfileError(f"{name} must not contain control characters")
    if not value or value != value.strip():
        raise VendorMatrixProfileError(f"{name} must be a non-empty trimmed str")
    return value


def _strict_int(value: Any, name: str, *, min_value: int = 1, max_value: int = _MAX_SAFE_INT) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise VendorMatrixProfileError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if value < min_value:
        raise VendorMatrixProfileError(f"{name} must be >= {min_value}, got {value}")
    if value > max_value:
        raise VendorMatrixProfileError(f"{name} exceeds safe limit {max_value}")
    return value


def _strict_positive_float(value: Any, name: str, *, max_value: float = 1e6) -> float:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise VendorMatrixProfileError(
            f"{name} must be int or float (not bool), got {type(value).__name__}"
        )
    if type(value) is int and abs(value) > _MAX_SAFE_INT:
        raise VendorMatrixProfileError(f"{name} exceeds safe magnitude")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise VendorMatrixProfileError(f"{name} overflows float") from exc
    if not math.isfinite(fval):
        raise VendorMatrixProfileError(f"{name} must be finite, got {value!r}")
    if fval <= 0.0:
        raise VendorMatrixProfileError(f"{name} must be > 0, got {fval!r}")
    if fval > max_value:
        raise VendorMatrixProfileError(f"{name} exceeds safe limit {max_value}")
    return fval


def _reject_json_constant(token: str) -> Any:
    raise VendorMatrixProfileError(f"Non-finite JSON constant rejected: {token!r}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise VendorMatrixProfileError(f"Duplicate JSON object key rejected: {key!r}")
        out[key] = val
    return out


def _strict_json_loads(raw_text: str, name: str = "JSON") -> Any:
    if type(raw_text) is not str:
        raise VendorMatrixProfileError(f"{name} input must be a str")
    if "\x00" in raw_text:
        raise VendorMatrixProfileError(f"{name} must not contain NUL bytes")
    try:
        return json.loads(
            raw_text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except VendorMatrixProfileError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise VendorMatrixProfileError(f"Invalid {name}: {exc}") from exc


def _strict_json_dumps(payload: Any, *, indent: Optional[int] = None) -> str:
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            indent=indent,
            allow_nan=False,
            ensure_ascii=True,
        )
    except (TypeError, ValueError) as exc:
        raise VendorMatrixProfileError(f"Failed to serialize strict JSON: {exc}") from exc


def _parse_cli_int(raw: str, name: str, *, min_value: int = 1, max_value: int = _MAX_SAFE_INT) -> int:
    _strict_str(raw, name)
    if raw.startswith("+") or raw.startswith("-") or not raw.isascii() or not raw.isdigit():
        raise VendorMatrixProfileError(f"{name} must be a base-10 non-negative integer")
    if len(raw) > 12:
        raise VendorMatrixProfileError(f"{name} exceeds safe magnitude")
    return _strict_int(int(raw, 10), name, min_value=min_value, max_value=max_value)


def _ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def _ab_bytes_exact(bm: int, bn: int, bk: int, elem_bits: int) -> int:
    ab_bits = (bm * bk + bk * bn) * elem_bits
    return _ceil_div(ab_bits, 8)


@dataclass(frozen=True)
class MmaShape:
    """Hardware cooperative-matrix / WMMA / XMX tile shape (M x N x K)."""

    m: int
    n: int
    k: int

    def __post_init__(self) -> None:
        _strict_int(self.m, "mma.m")
        _strict_int(self.n, "mma.n")
        _strict_int(self.k, "mma.k")

    def as_tuple(self) -> Tuple[int, int, int]:
        return (self.m, self.n, self.k)

    def to_dict(self) -> Dict[str, int]:
        return {"m": self.m, "n": self.n, "k": self.k}


@dataclass(frozen=True)
class QuantMatrixSpec:
    """Matrix-core staging and capability specification for a quant/dtype."""

    name: str
    elem_bits: int
    category: str
    block_k: int
    block_bytes: int
    mma_dtype_key: str
    requires_fp8: bool = False
    requires_fp4: bool = False
    requires_mxfp4: bool = False
    requires_int: bool = False
    stages_as_f16: bool = False
    throughput_mult: float = 1.0
    scale_bytes_per_block: int = 0

    @property
    def elem_bytes(self) -> float:
        return self.elem_bits / 8.0

    @property
    def global_elem_bytes(self) -> float:
        return self.block_bytes / float(self.block_k)


_NATIVE_MATRIX_QUANTS: Dict[str, QuantMatrixSpec] = {
    "f16": QuantMatrixSpec(
        name="f16", elem_bits=16, category="fp16", block_k=1, block_bytes=2,
        mma_dtype_key="f16", throughput_mult=1.0,
    ),
    "bf16": QuantMatrixSpec(
        name="bf16", elem_bits=16, category="bf16", block_k=1, block_bytes=2,
        mma_dtype_key="bf16", throughput_mult=1.0,
    ),
    "fp8": QuantMatrixSpec(
        name="fp8", elem_bits=8, category="fp8", block_k=1, block_bytes=1,
        mma_dtype_key="fp8", requires_fp8=True, throughput_mult=2.0,
    ),
    "fp8_e4m3": QuantMatrixSpec(
        name="fp8_e4m3", elem_bits=8, category="fp8", block_k=1, block_bytes=1,
        mma_dtype_key="fp8", requires_fp8=True, throughput_mult=2.0,
    ),
    "fp8_e5m2": QuantMatrixSpec(
        name="fp8_e5m2", elem_bits=8, category="fp8", block_k=1, block_bytes=1,
        mma_dtype_key="fp8", requires_fp8=True, throughput_mult=2.0,
    ),
    "int8": QuantMatrixSpec(
        name="int8", elem_bits=8, category="int8", block_k=1, block_bytes=1,
        mma_dtype_key="int8", requires_int=True, throughput_mult=2.0,
    ),
    "fp4": QuantMatrixSpec(
        name="fp4", elem_bits=4, category="fp4", block_k=1, block_bytes=1,
        mma_dtype_key="fp4", requires_fp4=True, throughput_mult=4.0,
    ),
    "mxfp4": QuantMatrixSpec(
        name="mxfp4", elem_bits=4, category="mxfp4", block_k=32, block_bytes=17,
        mma_dtype_key="fp4", requires_fp4=True, requires_mxfp4=True,
        throughput_mult=4.0, scale_bytes_per_block=1,
    ),
    "nvfp4": QuantMatrixSpec(
        name="nvfp4", elem_bits=4, category="fp4", block_k=16, block_bytes=9,
        mma_dtype_key="fp4", requires_fp4=True, throughput_mult=4.0,
        scale_bytes_per_block=1,
    ),
}


def _build_quant_specs() -> Dict[str, QuantMatrixSpec]:
    specs: Dict[str, QuantMatrixSpec] = dict(_NATIVE_MATRIX_QUANTS)
    # Standard ggml quantized weights dequantize into FP16 shared-memory tiles
    # before cooperative-matrix MMA.
    for qname, qmeta in QUANT_SPECS.items():
        if qname in specs or qname in ("f32", "q1_0"):
            continue
        specs[qname] = QuantMatrixSpec(
            name=qname,
            elem_bits=16,
            category="dequant_f16",
            block_k=qmeta["block_k"],
            block_bytes=qmeta["block_bytes"],
            mma_dtype_key="f16",
            stages_as_f16=True,
            throughput_mult=1.0,
        )
    return specs


MATRIX_QUANT_SPECS: Dict[str, QuantMatrixSpec] = _build_quant_specs()

_QUANT_ALIASES: Dict[str, str] = {
    "F16": "f16",
    "BF16": "bf16",
    "FP8": "fp8",
    "FP8_E4M3": "fp8_e4m3",
    "FP8_E5M2": "fp8_e5m2",
    "INT8": "int8",
    "FP4": "fp4",
    "MXFP4": "mxfp4",
    "NVFP4": "nvfp4",
}

_ELEM_BITS_BY_FLOAT: Tuple[Tuple[float, int], ...] = (
    (0.5, 4),
    (1.0, 8),
    (2.0, 16),
)


def normalize_quant(quant: Any) -> str:
    """Validate and canonicalize a matrix-core quant/dtype token."""
    token = _strict_str(quant, "quant")
    canonical = _QUANT_ALIASES.get(token, token)
    if canonical not in MATRIX_QUANT_SPECS:
        valid = ", ".join(sorted(MATRIX_QUANT_SPECS))
        raise VendorMatrixProfileError(f"Unknown quant {token!r}; expected one of: {valid}")
    return canonical


def _elem_bits_from_bytes(elem_bytes: Any, expected_bits: int) -> int:
    fval = _strict_positive_float(elem_bytes, "elem_bytes", max_value=16.0)
    for known_bytes, known_bits in _ELEM_BITS_BY_FLOAT:
        if math.isclose(fval, known_bytes, rel_tol=0.0, abs_tol=1e-9):
            if known_bits != expected_bits:
                raise VendorMatrixProfileError(
                    f"elem_bytes={fval} ({known_bits} bits) mismatches quant elem_bits={expected_bits}"
                )
            return known_bits
    raise VendorMatrixProfileError(
        f"Unsupported elem_bytes={fval}; expected one of 0.5, 1.0, 2.0"
    )


def _compute_scale_scratch_bytes(spec: QuantMatrixSpec, bm: int, bn: int, bk: int, num_stages: int) -> int:
    if spec.scale_bytes_per_block <= 0:
        return 0
    k_blocks = _ceil_div(bk, spec.block_k)
    return (bm + bn) * k_blocks * spec.scale_bytes_per_block * num_stages


def _default_stage_bytes(spec: QuantMatrixSpec, bm: int, bn: int, bk: int, num_stages: int) -> int:
    ab_bytes = _ab_bytes_exact(bm, bn, bk, spec.elem_bits)
    return (num_stages - 1) * ab_bytes + _compute_scale_scratch_bytes(spec, bm, bn, bk, num_stages)


@dataclass(frozen=True)
class VendorMatrixProfile:
    """Structured vendor matrix-core profile aligned with DeviceProfile fields."""

    name: str
    vendor: str
    arch: str
    supported_arches: Tuple[str, ...]
    vulkan_vendor_id: int
    driver_backend: str
    coopmat_extension: str
    coopmat_support: bool
    coopmat_int_support: bool
    coopmat_m: int
    coopmat_n: int
    coopmat_k: int
    mma_shapes: Tuple[MmaShape, ...]
    mma_shapes_by_dtype: Tuple[Tuple[str, Tuple[MmaShape, ...]], ...]
    warp_size: int
    min_subgroup_size: int
    max_subgroup_size: int
    max_workgroup_size: int
    min_warps: int
    max_warps: int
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
    int_dot_product: bool
    fp16_dot2: bool
    fp16_support: bool
    bf16_support: bool
    supports_fp8: bool
    supports_fp8_e4m3: bool
    supports_fp8_e5m2: bool
    supports_fp4: bool
    supports_mxfp4: bool
    peak_bw_gbs: float
    peak_fp16_tflops: float
    cache_line_bytes: int = 128
    vram_guard_mib: float = 0.0
    notes: str = ""

    def identity_tuple(self) -> Tuple[str, str, str]:
        """Return canonical (vendor, arch, driver_backend) identity."""
        return (self.vendor, self.arch, self.driver_backend)

    def to_device_profile(self) -> DeviceProfile:
        """Convert to a DeviceProfile compatible with compute_occupancy()."""
        return DeviceProfile(
            name=self.name,
            vendor=self.vendor,
            arch=self.arch,
            vulkan_vendor_id=self.vulkan_vendor_id,
            warp_size=self.warp_size,
            min_subgroup_size=self.min_subgroup_size,
            max_subgroup_size=self.max_subgroup_size,
            max_workgroup_size=self.max_workgroup_size,
            max_shmem_bytes=self.max_shmem_bytes,
            shmem_banks=self.shmem_banks,
            shmem_bank_width_bytes=self.shmem_bank_width_bytes,
            broadcast_tg_sram=self.broadcast_tg_sram,
            regs_per_sm=self.regs_per_sm,
            max_warps_per_sm=self.max_warps_per_sm,
            max_blocks_per_sm=self.max_blocks_per_sm,
            reg_alloc_granularity=self.reg_alloc_granularity,
            warp_alloc_granularity=self.warp_alloc_granularity,
            max_regs_per_thread=self.max_regs_per_thread,
            sm_count=self.sm_count,
            coopmat_support=self.coopmat_support,
            coopmat_m=self.coopmat_m,
            coopmat_n=self.coopmat_n,
            coopmat_k=self.coopmat_k,
            coopmat_int_support=self.coopmat_int_support,
            int_dot_product=self.int_dot_product,
            fp16_dot2=self.fp16_dot2,
            fp16_support=self.fp16_support,
            peak_bw_gbs=self.peak_bw_gbs,
            peak_fp16_tflops=self.peak_fp16_tflops,
            cache_line_bytes=self.cache_line_bytes,
            vram_guard_mib=self.vram_guard_mib,
            notes=self.notes,
            driver_backend=self.driver_backend,
        )

    def mma_shapes_for_quant(self, quant: str) -> Tuple[MmaShape, ...]:
        q = normalize_quant(quant)
        spec = MATRIX_QUANT_SPECS[q]
        for key, shapes in self.mma_shapes_by_dtype:
            if key == spec.mma_dtype_key:
                return shapes
        return ()

    def supports_quant(self, quant: str) -> Tuple[bool, str]:
        q = normalize_quant(quant)
        spec = MATRIX_QUANT_SPECS[q]
        if not self.coopmat_support:
            return (False, f"Profile {self.name!r} lacks cooperative-matrix support")
        if spec.requires_fp8:
            if not self.supports_fp8:
                return (False, f"Profile {self.name!r} ({self.arch}) lacks native FP8 matrix support")
            if q == "fp8_e4m3" and not self.supports_fp8_e4m3:
                return (False, f"Profile {self.name!r} ({self.arch}) lacks FP8 E4M3 support")
            if q == "fp8_e5m2" and not self.supports_fp8_e5m2:
                return (False, f"Profile {self.name!r} ({self.arch}) lacks FP8 E5M2 support")
        if spec.requires_fp4 and not self.supports_fp4:
            return (False, f"Profile {self.name!r} ({self.arch}) lacks native FP4 matrix support")
        if spec.requires_mxfp4 and not self.supports_mxfp4:
            return (False, f"Profile {self.name!r} ({self.arch}) lacks native MXFP4 matrix support")
        if spec.requires_int and not self.coopmat_int_support:
            return (False, f"Profile {self.name!r} ({self.arch}) lacks INT8 cooperative-matrix support")
        if q == "bf16" and not self.bf16_support:
            return (False, f"Profile {self.name!r} ({self.arch}) lacks BF16 matrix support")
        if (q == "f16" or spec.stages_as_f16) and not self.fp16_support:
            return (False, f"Profile {self.name!r} ({self.arch}) lacks FP16 matrix support")
        if not self.mma_shapes_for_quant(q):
            return (False, f"Profile {self.name!r} ({self.arch}) defines no MMA shape for {q!r}")
        return (True, "")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "name": self.name,
            "vendor": self.vendor,
            "arch": self.arch,
            "supported_arches": list(self.supported_arches),
            "vulkan_vendor_id": self.vulkan_vendor_id,
            "driver_backend": self.driver_backend,
            "coopmat_extension": self.coopmat_extension,
            "coopmat_support": self.coopmat_support,
            "coopmat_int_support": self.coopmat_int_support,
            "coopmat_m": self.coopmat_m,
            "coopmat_n": self.coopmat_n,
            "coopmat_k": self.coopmat_k,
            "mma_shapes": [s.to_dict() for s in self.mma_shapes],
            "mma_shapes_by_dtype": {
                k: [s.to_dict() for s in shapes] for k, shapes in self.mma_shapes_by_dtype
            },
            "warp_size": self.warp_size,
            "min_subgroup_size": self.min_subgroup_size,
            "max_subgroup_size": self.max_subgroup_size,
            "max_workgroup_size": self.max_workgroup_size,
            "min_warps": self.min_warps,
            "max_warps": self.max_warps,
            "max_shmem_bytes": self.max_shmem_bytes,
            "shmem_banks": self.shmem_banks,
            "shmem_bank_width_bytes": self.shmem_bank_width_bytes,
            "broadcast_tg_sram": self.broadcast_tg_sram,
            "regs_per_sm": self.regs_per_sm,
            "max_warps_per_sm": self.max_warps_per_sm,
            "max_blocks_per_sm": self.max_blocks_per_sm,
            "reg_alloc_granularity": self.reg_alloc_granularity,
            "warp_alloc_granularity": self.warp_alloc_granularity,
            "max_regs_per_thread": self.max_regs_per_thread,
            "sm_count": self.sm_count,
            "int_dot_product": self.int_dot_product,
            "fp16_dot2": self.fp16_dot2,
            "fp16_support": self.fp16_support,
            "bf16_support": self.bf16_support,
            "supports_fp8": self.supports_fp8,
            "supports_fp8_e4m3": self.supports_fp8_e4m3,
            "supports_fp8_e5m2": self.supports_fp8_e5m2,
            "supports_fp4": self.supports_fp4,
            "supports_mxfp4": self.supports_mxfp4,
            "peak_bw_gbs": self.peak_bw_gbs,
            "peak_fp16_tflops": self.peak_fp16_tflops,
            "cache_line_bytes": self.cache_line_bytes,
            "vram_guard_mib": self.vram_guard_mib,
            "notes": self.notes,
        }


_RDNA3_BASE = DEVICE_PROFILES["amd_rdna3"]

_MMA_16X16X16 = MmaShape(16, 16, 16)
_MMA_16X16X32 = MmaShape(16, 16, 32)
_MMA_16X16X64 = MmaShape(16, 16, 64)
_MMA_8X16X16 = MmaShape(8, 16, 16)


VENDOR_MATRIX_PROFILES: Dict[str, VendorMatrixProfile] = {
    "nvidia_ada": VendorMatrixProfile(
        name="nvidia_ada",
        vendor="nvidia",
        arch="sm_89",
        supported_arches=("sm_89",),
        vulkan_vendor_id=0x10DE,
        driver_backend="nvidia_proprietary",
        coopmat_extension="VK_KHR_cooperative_matrix",
        coopmat_support=True,
        coopmat_int_support=True,
        coopmat_m=16,
        coopmat_n=16,
        coopmat_k=16,
        mma_shapes=(_MMA_16X16X16, _MMA_16X16X32),
        mma_shapes_by_dtype=(
            ("f16", (_MMA_16X16X16,)),
            ("bf16", (_MMA_16X16X16,)),
            ("fp8", (_MMA_16X16X16,)),
            ("int8", (_MMA_16X16X32,)),
        ),
        warp_size=32,
        min_subgroup_size=32,
        max_subgroup_size=32,
        max_workgroup_size=1024,
        min_warps=2,
        max_warps=16,
        max_shmem_bytes=100 * 1024,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=65536,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        reg_alloc_granularity=256,
        warp_alloc_granularity=4,
        max_regs_per_thread=255,
        sm_count=128,
        int_dot_product=True,
        fp16_dot2=False,
        fp16_support=True,
        bf16_support=True,
        supports_fp8=True,
        supports_fp8_e4m3=True,
        supports_fp8_e5m2=True,
        supports_fp4=False,
        supports_mxfp4=False,
        peak_bw_gbs=1008.0,
        peak_fp16_tflops=165.2,
        cache_line_bytes=128,
        vram_guard_mib=256.0,
        notes="NVIDIA Ada sm_89 reference; VK_KHR_cooperative_matrix, FP8 E4M3/E5M2, 100 KiB shmem/SM.",
    ),
    "nvidia_blackwell": VendorMatrixProfile(
        name="nvidia_blackwell",
        vendor="nvidia",
        arch="sm_100",
        supported_arches=("sm_100", "sm_120"),
        vulkan_vendor_id=0x10DE,
        driver_backend="nvidia_proprietary",
        coopmat_extension="VK_NV_cooperative_matrix2",
        coopmat_support=True,
        coopmat_int_support=True,
        coopmat_m=16,
        coopmat_n=16,
        coopmat_k=16,
        mma_shapes=(_MMA_16X16X16, _MMA_16X16X32, _MMA_16X16X64),
        mma_shapes_by_dtype=(
            ("f16", (_MMA_16X16X16,)),
            ("bf16", (_MMA_16X16X16,)),
            ("fp8", (_MMA_16X16X32, _MMA_16X16X16)),
            ("fp4", (_MMA_16X16X64, _MMA_16X16X32)),
            ("int8", (_MMA_16X16X32,)),
        ),
        warp_size=32,
        min_subgroup_size=32,
        max_subgroup_size=32,
        max_workgroup_size=1024,
        min_warps=2,
        max_warps=16,
        max_shmem_bytes=228 * 1024,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        reg_alloc_granularity=256,
        warp_alloc_granularity=4,
        max_regs_per_thread=255,
        sm_count=170,
        int_dot_product=True,
        fp16_dot2=False,
        fp16_support=True,
        bf16_support=True,
        supports_fp8=True,
        supports_fp8_e4m3=True,
        supports_fp8_e5m2=True,
        supports_fp4=True,
        supports_mxfp4=True,
        peak_bw_gbs=1792.0,
        peak_fp16_tflops=209.5,
        cache_line_bytes=128,
        vram_guard_mib=256.0,
        notes="NVIDIA Blackwell sm_100/sm_120 reference; VK_NV_cooperative_matrix2, FP8/FP4/MXFP4, 228 KiB shmem/SM.",
    ),
    "amd_rdna3": VendorMatrixProfile(
        name="amd_rdna3",
        vendor=_RDNA3_BASE.vendor,
        arch="gfx11",
        supported_arches=("gfx11",),
        vulkan_vendor_id=_RDNA3_BASE.vulkan_vendor_id,
        driver_backend=_RDNA3_BASE.driver_backend,
        coopmat_extension="VK_KHR_cooperative_matrix",
        coopmat_support=_RDNA3_BASE.coopmat_support,
        coopmat_int_support=_RDNA3_BASE.coopmat_int_support,
        coopmat_m=_RDNA3_BASE.coopmat_m,
        coopmat_n=_RDNA3_BASE.coopmat_n,
        coopmat_k=_RDNA3_BASE.coopmat_k,
        mma_shapes=(_MMA_16X16X16,),
        mma_shapes_by_dtype=(
            ("f16", (_MMA_16X16X16,)),
            ("bf16", (_MMA_16X16X16,)),
            ("int8", (_MMA_16X16X16,)),
        ),
        warp_size=_RDNA3_BASE.warp_size,
        min_subgroup_size=_RDNA3_BASE.min_subgroup_size,
        max_subgroup_size=_RDNA3_BASE.max_subgroup_size,
        max_workgroup_size=_RDNA3_BASE.max_workgroup_size,
        min_warps=2,
        max_warps=16,
        max_shmem_bytes=64 * 1024,
        shmem_banks=_RDNA3_BASE.shmem_banks,
        shmem_bank_width_bytes=_RDNA3_BASE.shmem_bank_width_bytes,
        broadcast_tg_sram=_RDNA3_BASE.broadcast_tg_sram,
        regs_per_sm=_RDNA3_BASE.regs_per_sm,
        max_warps_per_sm=_RDNA3_BASE.max_warps_per_sm,
        max_blocks_per_sm=_RDNA3_BASE.max_blocks_per_sm,
        reg_alloc_granularity=_RDNA3_BASE.reg_alloc_granularity,
        warp_alloc_granularity=_RDNA3_BASE.warp_alloc_granularity,
        max_regs_per_thread=_RDNA3_BASE.max_regs_per_thread,
        sm_count=_RDNA3_BASE.sm_count,
        int_dot_product=_RDNA3_BASE.int_dot_product,
        fp16_dot2=_RDNA3_BASE.fp16_dot2,
        fp16_support=_RDNA3_BASE.fp16_support,
        bf16_support=True,
        supports_fp8=False,
        supports_fp8_e4m3=False,
        supports_fp8_e5m2=False,
        supports_fp4=False,
        supports_mxfp4=False,
        peak_bw_gbs=_RDNA3_BASE.peak_bw_gbs,
        peak_fp16_tflops=_RDNA3_BASE.peak_fp16_tflops,
        cache_line_bytes=_RDNA3_BASE.cache_line_bytes,
        vram_guard_mib=_RDNA3_BASE.vram_guard_mib,
        notes="AMD RDNA3 gfx11 WMMA 16x16x16 F16/BF16/INT8 wave32, 64 KiB LDS (no native FP8/FP4).",
    ),
    "amd_rdna4": VendorMatrixProfile(
        name="amd_rdna4",
        vendor="amd",
        arch="gfx12",
        supported_arches=("gfx12",),
        vulkan_vendor_id=0x1002,
        driver_backend="radv",
        coopmat_extension="VK_KHR_cooperative_matrix",
        coopmat_support=True,
        coopmat_int_support=True,
        coopmat_m=16,
        coopmat_n=16,
        coopmat_k=16,
        mma_shapes=(_MMA_16X16X16,),
        mma_shapes_by_dtype=(
            ("f16", (_MMA_16X16X16,)),
            ("bf16", (_MMA_16X16X16,)),
            ("fp8", (_MMA_16X16X16,)),
            ("int8", (_MMA_16X16X16,)),
        ),
        warp_size=32,
        min_subgroup_size=32,
        max_subgroup_size=64,
        max_workgroup_size=1024,
        min_warps=2,
        max_warps=16,
        max_shmem_bytes=64 * 1024,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=98304,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,
        warp_alloc_granularity=2,
        max_regs_per_thread=256,
        sm_count=64,
        int_dot_product=True,
        fp16_dot2=True,
        fp16_support=True,
        bf16_support=True,
        supports_fp8=True,
        supports_fp8_e4m3=True,
        supports_fp8_e5m2=True,
        supports_fp4=False,
        supports_mxfp4=False,
        peak_bw_gbs=640.0,
        peak_fp16_tflops=97.0,
        cache_line_bytes=128,
        vram_guard_mib=0.0,
        notes="AMD RDNA4 gfx12 WMMA 16x16x16 F16/BF16/FP8/INT8 wave32, 64 KiB LDS (no native FP4).",
    ),
    "intel_xe2": VendorMatrixProfile(
        name="intel_xe2",
        vendor="intel",
        arch="BMG",
        supported_arches=("BMG", "LNL"),
        vulkan_vendor_id=0x8086,
        driver_backend="anv",
        coopmat_extension="VK_KHR_cooperative_matrix",
        coopmat_support=True,
        coopmat_int_support=True,
        coopmat_m=8,
        coopmat_n=16,
        coopmat_k=16,
        mma_shapes=(_MMA_8X16X16, _MMA_16X16X16),
        mma_shapes_by_dtype=(
            ("f16", (_MMA_8X16X16, _MMA_16X16X16)),
            ("bf16", (_MMA_8X16X16, _MMA_16X16X16)),
            ("int8", (_MMA_8X16X16, _MMA_16X16X16)),
        ),
        warp_size=16,
        min_subgroup_size=16,
        max_subgroup_size=32,
        max_workgroup_size=1024,
        min_warps=2,
        max_warps=16,
        max_shmem_bytes=128 * 1024,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=16,
        reg_alloc_granularity=128,
        warp_alloc_granularity=1,
        max_regs_per_thread=256,
        sm_count=160,
        int_dot_product=True,
        fp16_dot2=False,
        fp16_support=True,
        bf16_support=True,
        supports_fp8=False,
        supports_fp8_e4m3=False,
        supports_fp8_e5m2=False,
        supports_fp4=False,
        supports_mxfp4=False,
        peak_bw_gbs=456.0,
        peak_fp16_tflops=116.0,
        cache_line_bytes=64,
        vram_guard_mib=0.0,
        notes="Intel Xe2 BMG/LNL XMX 8x16x16 / 16x16x16 F16/BF16/INT8 subgroup16, 128 KiB SLM (no native FP8/FP4).",
    ),
}

FALSIFIED_NON_COOPMAT_PROFILES: Dict[str, str] = {
    "amd_rdna2": "AMD RDNA2 lacks VK_KHR_cooperative_matrix hardware WMMA support",
    "intel_uhd_gen9": "Intel UHD Gen9 lacks VK_KHR_cooperative_matrix XMX hardware support",
    "cpu_avx2_neon": "CPU AVX2/NEON SIMD profile is not a cooperative-matrix GPU backend",
    "apple_a17_pro_metal": "Metal backend profile does not expose Vulkan cooperative-matrix genomes",
    "apple_a18_pro_metal": "Metal backend profile does not expose Vulkan cooperative-matrix genomes",
    "apple_m1_metal": "Metal backend profile does not expose Vulkan cooperative-matrix genomes",
    "apple_m4_metal": "Metal backend profile does not expose Vulkan cooperative-matrix genomes",
}


def list_vendor_matrix_profiles() -> List[str]:
    """Return sorted canonical profile IDs."""
    return sorted(VENDOR_MATRIX_PROFILES)


def get_vendor_matrix_profile(profile_id: str) -> VendorMatrixProfile:
    """Resolve a QT-07 vendor matrix profile; fail closed on unknown or falsified IDs."""
    pid = _strict_str(profile_id, "profile_id")
    if pid in FALSIFIED_NON_COOPMAT_PROFILES:
        raise VendorMatrixProfileError(
            f"Falsified regime: {pid!r} is blocked from matrix-core profiles: "
            f"{FALSIFIED_NON_COOPMAT_PROFILES[pid]}"
        )
    if pid not in VENDOR_MATRIX_PROFILES:
        valid = ", ".join(list_vendor_matrix_profiles())
        raise VendorMatrixProfileError(
            f"Unknown vendor matrix profile {pid!r}; expected one of: {valid}"
        )
    return VENDOR_MATRIX_PROFILES[pid]


def _resolve_profile_arg(
    profile: Union[VendorMatrixProfile, DeviceProfile, str],
) -> Tuple[Optional[VendorMatrixProfile], Optional[DeviceProfile], str]:
    """Resolve profile argument; raises on invalid types or unknown string IDs."""
    if isinstance(profile, VendorMatrixProfile):
        return (profile, None, profile.name)
    if isinstance(profile, DeviceProfile):
        if not profile.coopmat_support:
            return (None, profile, profile.name)
        if profile.name in VENDOR_MATRIX_PROFILES:
            return (VENDOR_MATRIX_PROFILES[profile.name], profile, profile.name)
        return (None, profile, profile.name)
    pid = _strict_str(profile, "profile")
    if pid in FALSIFIED_NON_COOPMAT_PROFILES:
        return (None, DEVICE_PROFILES.get(pid), pid)
    if pid in VENDOR_MATRIX_PROFILES:
        return (VENDOR_MATRIX_PROFILES[pid], None, pid)
    if pid in DEVICE_PROFILES and not DEVICE_PROFILES[pid].coopmat_support:
        return (None, DEVICE_PROFILES[pid], pid)
    valid = ", ".join(list_vendor_matrix_profiles())
    raise VendorMatrixProfileError(
        f"Unknown vendor matrix profile {pid!r}; expected one of: {valid}"
    )


@dataclass(frozen=True)
class TileGenome:
    """Matrix-core tile genome parameterizing a cooperative-matrix GEMM CTA."""

    profile_id: str
    quant: str
    bm: int
    bn: int
    bk: int
    wm: int
    wn: int
    mma_m: int
    mma_n: int
    mma_k: int
    n_warps: int
    num_stages: int = 2
    stage_bytes: int = 0
    elem_bytes: float = 2.0
    acc_dtype: str = "f32"

    def __post_init__(self) -> None:
        pid = _strict_str(self.profile_id, "profile_id")
        q = normalize_quant(self.quant)
        spec = MATRIX_QUANT_SPECS[q]
        bm = _strict_int(self.bm, "bm")
        bn = _strict_int(self.bn, "bn")
        bk = _strict_int(self.bk, "bk")
        wm = _strict_int(self.wm, "wm")
        wn = _strict_int(self.wn, "wn")
        mma_m = _strict_int(self.mma_m, "mma_m")
        mma_n = _strict_int(self.mma_n, "mma_n")
        mma_k = _strict_int(self.mma_k, "mma_k")
        n_warps = _strict_int(self.n_warps, "n_warps")
        num_stages = _strict_int(self.num_stages, "num_stages", min_value=1, max_value=_MAX_STAGE_DEPTH)
        stage_bytes = _strict_int(self.stage_bytes, "stage_bytes", min_value=0)
        _elem_bits_from_bytes(self.elem_bytes, spec.elem_bits)
        acc = _strict_str(self.acc_dtype, "acc_dtype")
        if acc not in _VALID_ACC_DTYPES:
            raise VendorMatrixProfileError(
                f"acc_dtype must be one of {_VALID_ACC_DTYPES}, got {acc!r}"
            )
        object.__setattr__(self, "profile_id", pid)
        object.__setattr__(self, "quant", q)
        object.__setattr__(self, "bm", bm)
        object.__setattr__(self, "bn", bn)
        object.__setattr__(self, "bk", bk)
        object.__setattr__(self, "wm", wm)
        object.__setattr__(self, "wn", wn)
        object.__setattr__(self, "mma_m", mma_m)
        object.__setattr__(self, "mma_n", mma_n)
        object.__setattr__(self, "mma_k", mma_k)
        object.__setattr__(self, "n_warps", n_warps)
        object.__setattr__(self, "num_stages", num_stages)
        object.__setattr__(self, "stage_bytes", stage_bytes)
        object.__setattr__(self, "elem_bytes", spec.elem_bytes)
        object.__setattr__(self, "acc_dtype", acc)

    def elem_bits(self) -> int:
        return MATRIX_QUANT_SPECS[self.quant].elem_bits

    def total_shmem_bytes(self) -> int:
        return _ab_bytes_exact(self.bm, self.bn, self.bk, self.elem_bits()) + self.stage_bytes

    def canonical_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "quant": self.quant,
            "bm": self.bm,
            "bn": self.bn,
            "bk": self.bk,
            "wm": self.wm,
            "wn": self.wn,
            "mma_m": self.mma_m,
            "mma_n": self.mma_n,
            "mma_k": self.mma_k,
            "n_warps": self.n_warps,
            "num_stages": self.num_stages,
            "stage_bytes": self.stage_bytes,
            "elem_bytes": self.elem_bytes,
            "acc_dtype": self.acc_dtype,
        }

    def genome_id(self) -> str:
        raw = _strict_json_dumps(self.canonical_dict())
        return hashlib.sha256(raw.encode("ascii")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        out = self.canonical_dict()
        out["genome_id"] = self.genome_id()
        out["shmem_bytes"] = self.total_shmem_bytes()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TileGenome":
        if not isinstance(data, Mapping):
            raise VendorMatrixProfileError(f"genome must be a mapping, got {type(data).__name__}")
        for key in data.keys():
            if type(key) is not str:
                raise VendorMatrixProfileError("genome keys must be strings")
            if _has_control_chars(key):
                raise VendorMatrixProfileError("genome keys must not contain control characters")
        unknown = sorted(set(data.keys()) - _VALID_GENOME_KEYS)
        if unknown:
            raise VendorMatrixProfileError(f"Unknown genome fields: {', '.join(unknown)}")
        missing = [k for k in _REQUIRED_GENOME_KEYS if k not in data]
        if missing:
            raise VendorMatrixProfileError(f"Missing required genome fields: {', '.join(missing)}")
        q = normalize_quant(data["quant"])
        spec = MATRIX_QUANT_SPECS[q]
        return cls(
            profile_id=data["profile_id"],
            quant=q,
            bm=data["bm"],
            bn=data["bn"],
            bk=data["bk"],
            wm=data["wm"],
            wn=data["wn"],
            mma_m=data["mma_m"],
            mma_n=data["mma_n"],
            mma_k=data["mma_k"],
            n_warps=data["n_warps"],
            num_stages=data.get("num_stages", 2),
            stage_bytes=data.get("stage_bytes", 0),
            elem_bytes=data.get("elem_bytes", spec.elem_bytes),
            acc_dtype=data.get("acc_dtype", "f32"),
        )


def _coerce_genome(genome: Union[TileGenome, Mapping[str, Any]]) -> TileGenome:
    if isinstance(genome, TileGenome):
        return genome
    if isinstance(genome, Mapping):
        return TileGenome.from_dict(genome)
    raise VendorMatrixProfileError(
        f"genome must be a TileGenome or mapping, got {type(genome).__name__}"
    )


def estimate_regs_per_thread(
    genome: TileGenome,
    warp_size: int,
) -> int:
    """Conservative register-pressure estimate per thread for a matrix-core tile."""
    spec = MATRIX_QUANT_SPECS[genome.quant]
    acc_bytes = 2 if genome.acc_dtype == "f16" else 4
    acc_regs = _ceil_div(genome.wm * genome.wn * acc_bytes, 4 * warp_size)
    frag_a_bits = genome.wm * genome.mma_k * spec.elem_bits
    frag_b_bits = genome.mma_k * genome.wn * spec.elem_bits
    frag_a_regs = _ceil_div(frag_a_bits, 32 * warp_size)
    frag_b_regs = _ceil_div(frag_b_bits, 32 * warp_size)
    frag_regs = max(2, frag_a_regs + frag_b_regs)
    overhead_regs = 28 if spec.stages_as_f16 else 20
    return acc_regs + frag_regs + overhead_regs


def compute_operational_intensity(genome: TileGenome) -> float:
    """Estimated FLOPs per global memory byte loaded for the CTA tile."""
    spec = MATRIX_QUANT_SPECS[genome.quant]
    ops = 2.0 * float(genome.bm) * float(genome.bn) * float(genome.bk)
    loaded_bytes = (float(genome.bm) + float(genome.bn)) * float(genome.bk) * spec.global_elem_bytes
    return ops / max(1e-9, loaded_bytes)


def _rank_score(
    oi: float,
    occupancy: float,
    peak_fp16_tflops: float,
    peak_bw_gbs: float,
    throughput_mult: float,
) -> float:
    eff_tflops = peak_fp16_tflops * throughput_mult
    ridge_point = (eff_tflops * 1000.0) / max(1e-6, peak_bw_gbs)
    oi_norm = oi / (oi + ridge_point)
    return 0.65 * oi_norm + 0.35 * occupancy


@dataclass(frozen=True)
class TileValidationResult:
    """Result of validating a TileGenome against a device/vendor profile."""

    valid: bool
    profile_id: str
    quant: str
    reasons: Tuple[str, ...]
    shmem_bytes: int
    shmem_limit: int
    est_regs_per_thread: int
    max_regs_per_thread: int
    occupancy: float
    active_warps_per_sm: int
    max_warps_per_sm: int
    limiting_factor: str
    operational_intensity: float
    score: float
    genome_id: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "valid": self.valid,
            "profile_id": self.profile_id,
            "quant": self.quant,
            "reasons": list(self.reasons),
            "shmem_bytes": self.shmem_bytes,
            "shmem_limit": self.shmem_limit,
            "est_regs_per_thread": self.est_regs_per_thread,
            "max_regs_per_thread": self.max_regs_per_thread,
            "occupancy": round(self.occupancy, 6),
            "active_warps_per_sm": self.active_warps_per_sm,
            "max_warps_per_sm": self.max_warps_per_sm,
            "limiting_factor": self.limiting_factor,
            "operational_intensity": round(self.operational_intensity, 6),
            "score": round(self.score, 6),
            "genome_id": self.genome_id,
        }


@dataclass(frozen=True)
class RankedTileGenome:
    """A validated TileGenome paired with its deterministic ranking metrics."""

    rank: int
    genome: TileGenome
    shmem_bytes: int
    shmem_limit: int
    est_regs_per_thread: int
    occupancy: float
    active_warps_per_sm: int
    max_warps_per_sm: int
    limiting_factor: str
    operational_intensity: float
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "score": round(self.score, 6),
            "operational_intensity": round(self.operational_intensity, 6),
            "occupancy": round(self.occupancy, 6),
            "active_warps_per_sm": self.active_warps_per_sm,
            "max_warps_per_sm": self.max_warps_per_sm,
            "limiting_factor": self.limiting_factor,
            "est_regs_per_thread": self.est_regs_per_thread,
            "shmem_bytes": self.shmem_bytes,
            "shmem_limit": self.shmem_limit,
            "genome": self.genome.to_dict(),
        }


def _resolve_shmem_limit(hw_limit: int, max_shmem_bytes: Optional[int]) -> int:
    if max_shmem_bytes is None:
        return hw_limit
    cap = _strict_int(max_shmem_bytes, "max_shmem_bytes", min_value=1, max_value=_MAX_SAFE_INT)
    if cap > hw_limit:
        raise VendorMatrixProfileError(
            f"max_shmem_bytes ({cap}) exceeds hardware limit ({hw_limit})"
        )
    return cap


def validate_tile_genome(
    profile: Union[VendorMatrixProfile, DeviceProfile, str],
    genome: Union[TileGenome, Mapping[str, Any]],
    *,
    max_shmem_bytes: Optional[int] = None,
) -> TileValidationResult:
    """Validate a TileGenome against exact hardware invariants and falsified regimes.

    Malformed inputs (bool, NaN, Inf, giant ints, control chars, unknown
    profile/quant) raise ``VendorMatrixProfileError``. Hardware invariant
    violations and falsified regimes return ``TileValidationResult(valid=False, ...)``.
    """
    vp, dp, pid = _resolve_profile_arg(profile)
    g = _coerce_genome(genome)
    spec = MATRIX_QUANT_SPECS[g.quant]
    total_shmem = g.total_shmem_bytes()
    oi = compute_operational_intensity(g)
    gid = g.genome_id()

    reasons: List[str] = []

    if vp is None:
        if pid in FALSIFIED_NON_COOPMAT_PROFILES:
            reasons.append(
                f"Falsified regime: {pid!r} blocked from matrix-core genomes: "
                f"{FALSIFIED_NON_COOPMAT_PROFILES[pid]}"
            )
            shmem_limit = dp.max_shmem_bytes if dp is not None else 0
            max_regs = dp.max_regs_per_thread if dp is not None else 0
            return TileValidationResult(
                valid=False,
                profile_id=pid,
                quant=g.quant,
                reasons=tuple(reasons),
                shmem_bytes=total_shmem,
                shmem_limit=shmem_limit,
                est_regs_per_thread=0,
                max_regs_per_thread=max_regs,
                occupancy=0.0,
                active_warps_per_sm=0,
                max_warps_per_sm=dp.max_warps_per_sm if dp is not None else 0,
                limiting_factor="infeasible",
                operational_intensity=oi,
                score=0.0,
                genome_id=gid,
            )
        if dp is None:
            raise VendorMatrixProfileError("internal: device profile unresolved")
        if not dp.coopmat_support:
            reasons.append(
                f"Falsified regime: device {dp.name!r} ({dp.arch}) lacks cooperative-matrix support"
            )
            return TileValidationResult(
                valid=False,
                profile_id=dp.name,
                quant=g.quant,
                reasons=tuple(reasons),
                shmem_bytes=total_shmem,
                shmem_limit=dp.max_shmem_bytes,
                est_regs_per_thread=0,
                max_regs_per_thread=dp.max_regs_per_thread,
                occupancy=0.0,
                active_warps_per_sm=0,
                max_warps_per_sm=dp.max_warps_per_sm,
                limiting_factor="infeasible",
                operational_intensity=oi,
                score=0.0,
                genome_id=gid,
            )
        # Non-QT07 coopmat DeviceProfile (e.g. apple_agx_m1 or nvidia_turing)
        shmem_limit = _resolve_shmem_limit(dp.max_shmem_bytes, max_shmem_bytes)
        if g.profile_id != dp.name:
            reasons.append(f"genome.profile_id {g.profile_id!r} != target profile {dp.name!r}")
        if spec.requires_fp8:
            reasons.append(f"Profile {dp.name!r} ({dp.arch}) does not advertise native FP8 support")
        if spec.requires_fp4 or spec.requires_mxfp4:
            reasons.append(f"Profile {dp.name!r} ({dp.arch}) does not advertise native FP4/MXFP4 support")
        if spec.requires_int and not dp.coopmat_int_support:
            reasons.append(f"Profile {dp.name!r} ({dp.arch}) lacks INT8 cooperative-matrix support")
        if dp.is_agx:
            if g.quant == "bf16" and g.bm == 128 and g.bn == 128:
                reasons.append("AGX falsified regime: BF16 128x128 spills GPRs")
            if g.bm == 128 and g.bn == 128 and g.n_warps == 4:
                reasons.append("AGX falsified regime: 4-warp 128x128 spills GPRs")
            if g.bm == 128 and g.bn == 32 and g.n_warps == 4:
                reasons.append("AGX falsified regime: 4-warp 128x32 regressed 55%")
            if g.mma_k == 16:
                reasons.append("AGX falsified regime: 16x16x16 coopmat lost to native 8x8x8 0x6f tile")
        if (g.mma_m, g.mma_n, g.mma_k) != (dp.coopmat_m, dp.coopmat_n, dp.coopmat_k):
            reasons.append(
                f"MMA shape {(g.mma_m, g.mma_n, g.mma_k)} unsupported on {dp.name!r} "
                f"(expected {(dp.coopmat_m, dp.coopmat_n, dp.coopmat_k)})"
            )
        if g.bm % g.mma_m != 0:
            reasons.append(f"bm ({g.bm}) not divisible by mma_m ({g.mma_m})")
        if g.bn % g.mma_n != 0:
            reasons.append(f"bn ({g.bn}) not divisible by mma_n ({g.mma_n})")
        if g.bk % g.mma_k != 0:
            reasons.append(f"bk ({g.bk}) not divisible by mma_k ({g.mma_k})")
        if g.bm % g.wm != 0 or g.bn % g.wn != 0:
            reasons.append(f"tile ({g.bm}x{g.bn}) not divisible by warp tile ({g.wm}x{g.wn})")
        elif (g.bm // g.wm) * (g.bn // g.wn) != g.n_warps:
            reasons.append(
                f"warp grid {(g.bm // g.wm)}x{(g.bn // g.wn)} != n_warps ({g.n_warps})"
            )
        if g.wm % g.mma_m != 0 or g.wn % g.mma_n != 0:
            reasons.append(f"warp tile ({g.wm}x{g.wn}) not divisible by MMA ({g.mma_m}x{g.mma_n})")
        block_size = g.n_warps * dp.warp_size
        if block_size > dp.max_workgroup_size:
            reasons.append(f"block_size ({block_size}) exceeds max_workgroup_size ({dp.max_workgroup_size})")
        if total_shmem > shmem_limit:
            reasons.append(f"total shmem_bytes ({total_shmem}) exceeds shmem_limit ({shmem_limit})")
        est_regs = estimate_regs_per_thread(g, dp.warp_size)
        if est_regs > dp.max_regs_per_thread:
            reasons.append(
                f"estimated regs/thread ({est_regs}) exceeds max_regs_per_thread ({dp.max_regs_per_thread})"
            )
        occ = compute_occupancy(dp, block_size, est_regs, total_shmem, warp_size=dp.warp_size)
        if occ.active_warps_per_sm <= 0:
            reasons.append("occupancy is zero (infeasible launch configuration)")
        score = 0.0 if reasons else _rank_score(
            oi, occ.occupancy, dp.peak_fp16_tflops, dp.peak_bw_gbs, spec.throughput_mult
        )
        return TileValidationResult(
            valid=(len(reasons) == 0),
            profile_id=dp.name,
            quant=g.quant,
            reasons=tuple(reasons),
            shmem_bytes=total_shmem,
            shmem_limit=shmem_limit,
            est_regs_per_thread=est_regs,
            max_regs_per_thread=dp.max_regs_per_thread,
            occupancy=occ.occupancy,
            active_warps_per_sm=occ.active_warps_per_sm,
            max_warps_per_sm=occ.max_warps_per_sm,
            limiting_factor=occ.limiting_factor,
            operational_intensity=oi,
            score=score,
            genome_id=gid,
        )

    # Canonical QT-07 VendorMatrixProfile path
    shmem_limit = _resolve_shmem_limit(vp.max_shmem_bytes, max_shmem_bytes)
    if g.profile_id != vp.name:
        reasons.append(f"genome.profile_id {g.profile_id!r} != target profile {vp.name!r}")

    ok_quant, quant_reason = vp.supports_quant(g.quant)
    if not ok_quant:
        reasons.append(quant_reason)

    allowed_shapes = tuple(s.as_tuple() for s in vp.mma_shapes_for_quant(g.quant))
    shape = (g.mma_m, g.mma_n, g.mma_k)
    if ok_quant and shape not in allowed_shapes:
        reasons.append(
            f"MMA shape {shape} unsupported for {g.quant!r} on {vp.name!r}; allowed: {allowed_shapes}"
        )

    if g.bm % g.mma_m != 0:
        reasons.append(f"bm ({g.bm}) not divisible by mma_m ({g.mma_m})")
    if g.bn % g.mma_n != 0:
        reasons.append(f"bn ({g.bn}) not divisible by mma_n ({g.mma_n})")
    if g.bk % g.mma_k != 0:
        reasons.append(f"bk ({g.bk}) not divisible by mma_k ({g.mma_k})")

    if g.n_warps < vp.min_warps or g.n_warps > vp.max_warps:
        reasons.append(
            f"n_warps ({g.n_warps}) outside [{vp.min_warps}, {vp.max_warps}] for {vp.name!r}"
        )
    block_size = g.n_warps * vp.warp_size
    if block_size > vp.max_workgroup_size:
        reasons.append(
            f"block_size ({block_size}) exceeds max_workgroup_size ({vp.max_workgroup_size})"
        )

    if g.bm % g.wm != 0 or g.bn % g.wn != 0:
        reasons.append(f"tile ({g.bm}x{g.bn}) not divisible by warp tile ({g.wm}x{g.wn})")
    else:
        warp_grid = (g.bm // g.wm) * (g.bn // g.wn)
        if warp_grid != g.n_warps:
            reasons.append(
                f"warp grid ({g.bm // g.wm}x{g.bn // g.wn}={warp_grid}) != n_warps ({g.n_warps})"
            )
    if g.wm % g.mma_m != 0 or g.wn % g.mma_n != 0:
        reasons.append(
            f"warp tile ({g.wm}x{g.wn}) not divisible by MMA ({g.mma_m}x{g.mma_n})"
        )

    if total_shmem > shmem_limit:
        reasons.append(f"total shmem_bytes ({total_shmem}) exceeds shmem_limit ({shmem_limit})")

    est_regs = estimate_regs_per_thread(g, vp.warp_size)
    if est_regs > vp.max_regs_per_thread:
        reasons.append(
            f"estimated regs/thread ({est_regs}) exceeds max_regs_per_thread ({vp.max_regs_per_thread})"
        )

    occ = compute_occupancy(
        vp.to_device_profile(), block_size, est_regs, total_shmem, warp_size=vp.warp_size
    )
    if occ.active_warps_per_sm <= 0:
        reasons.append("occupancy is zero (infeasible launch configuration)")

    score = 0.0 if reasons else _rank_score(
        oi, occ.occupancy, vp.peak_fp16_tflops, vp.peak_bw_gbs, spec.throughput_mult
    )
    return TileValidationResult(
        valid=(len(reasons) == 0),
        profile_id=vp.name,
        quant=g.quant,
        reasons=tuple(reasons),
        shmem_bytes=total_shmem,
        shmem_limit=shmem_limit,
        est_regs_per_thread=est_regs,
        max_regs_per_thread=vp.max_regs_per_thread,
        occupancy=occ.occupancy,
        active_warps_per_sm=occ.active_warps_per_sm,
        max_warps_per_sm=vp.max_warps_per_sm,
        limiting_factor=occ.limiting_factor,
        operational_intensity=oi,
        score=score,
        genome_id=gid,
    )


def generate_valid_tile_genomes(
    profile_id: str,
    quant: str,
    *,
    max_shmem_bytes: Optional[int] = None,
    acc_dtype: str = "f32",
    limit: Optional[int] = None,
) -> List[RankedTileGenome]:
    """Generate and deterministically rank valid matrix-core tile genomes."""
    vp = get_vendor_matrix_profile(profile_id)
    q = normalize_quant(quant)
    spec = MATRIX_QUANT_SPECS[q]
    ok_quant, quant_reason = vp.supports_quant(q)
    if not ok_quant:
        raise VendorMatrixProfileError(quant_reason)
    acc = _strict_str(acc_dtype, "acc_dtype")
    if acc not in _VALID_ACC_DTYPES:
        raise VendorMatrixProfileError(
            f"acc_dtype must be one of {_VALID_ACC_DTYPES}, got {acc!r}"
        )
    shmem_limit = _resolve_shmem_limit(vp.max_shmem_bytes, max_shmem_bytes)
    cap: Optional[int] = None
    if limit is not None:
        cap = _strict_int(limit, "limit", min_value=1, max_value=10000)

    shapes = vp.mma_shapes_for_quant(q)
    bm_choices = (16, 32, 64, 128, 256)
    bn_choices = (16, 32, 64, 128, 256)
    bk_choices = (16, 32, 64, 128)
    stage_choices = (2, 1)

    ranked_rows: List[Tuple[Tuple[Any, ...], RankedTileGenome]] = []
    seen_ids: set[str] = set()

    for mma in shapes:
        for bm in bm_choices:
            if bm % mma.m != 0:
                continue
            for bn in bn_choices:
                if bn % mma.n != 0:
                    continue
                for bk in bk_choices:
                    if bk % mma.k != 0:
                        continue
                    for n_warps in range(vp.min_warps, vp.max_warps + 1):
                        if n_warps not in (2, 4, 8, 16):
                            continue
                        if n_warps * vp.warp_size > vp.max_workgroup_size:
                            continue
                        for wr in (1, 2, 4, 8, 16):
                            if n_warps % wr != 0:
                                continue
                            wc = n_warps // wr
                            if bm % wr != 0 or bn % wc != 0:
                                continue
                            wm = bm // wr
                            wn = bn // wc
                            if wm > 128 or wn > 128:
                                continue
                            if wm % mma.m != 0 or wn % mma.n != 0:
                                continue
                            for num_stages in stage_choices:
                                stage_bytes = _default_stage_bytes(spec, bm, bn, bk, num_stages)
                                ab_bytes = _ab_bytes_exact(bm, bn, bk, spec.elem_bits)
                                if ab_bytes + stage_bytes > shmem_limit:
                                    continue
                                genome = TileGenome(
                                    profile_id=vp.name,
                                    quant=q,
                                    bm=bm,
                                    bn=bn,
                                    bk=bk,
                                    wm=wm,
                                    wn=wn,
                                    mma_m=mma.m,
                                    mma_n=mma.n,
                                    mma_k=mma.k,
                                    n_warps=n_warps,
                                    num_stages=num_stages,
                                    stage_bytes=stage_bytes,
                                    elem_bytes=spec.elem_bytes,
                                    acc_dtype=acc,
                                )
                                gid = genome.genome_id()
                                if gid in seen_ids:
                                    continue
                                res = validate_tile_genome(vp, genome, max_shmem_bytes=shmem_limit)
                                if not res.valid:
                                    continue
                                seen_ids.add(gid)
                                sort_key = (
                                    -round(res.score, 12),
                                    -round(res.operational_intensity, 12),
                                    -round(res.occupancy, 12),
                                    res.shmem_bytes,
                                    res.est_regs_per_thread,
                                    -bm,
                                    -bn,
                                    -bk,
                                    -num_stages,
                                    n_warps,
                                    wm,
                                    wn,
                                    mma.m,
                                    mma.n,
                                    mma.k,
                                    gid,
                                )
                                ranked_rows.append((
                                    sort_key,
                                    RankedTileGenome(
                                        rank=0,
                                        genome=genome,
                                        shmem_bytes=res.shmem_bytes,
                                        shmem_limit=res.shmem_limit,
                                        est_regs_per_thread=res.est_regs_per_thread,
                                        occupancy=res.occupancy,
                                        active_warps_per_sm=res.active_warps_per_sm,
                                        max_warps_per_sm=res.max_warps_per_sm,
                                        limiting_factor=res.limiting_factor,
                                        operational_intensity=res.operational_intensity,
                                        score=res.score,
                                    ),
                                ))

    ranked_rows.sort(key=lambda item: item[0])
    if cap is not None:
        ranked_rows = ranked_rows[:cap]
    out: List[RankedTileGenome] = []
    for idx, (_, row) in enumerate(ranked_rows, start=1):
        out.append(
            RankedTileGenome(
                rank=idx,
                genome=row.genome,
                shmem_bytes=row.shmem_bytes,
                shmem_limit=row.shmem_limit,
                est_regs_per_thread=row.est_regs_per_thread,
                occupancy=row.occupancy,
                active_warps_per_sm=row.active_warps_per_sm,
                max_warps_per_sm=row.max_warps_per_sm,
                limiting_factor=row.limiting_factor,
                operational_intensity=row.operational_intensity,
                score=row.score,
            )
        )
    return out


# --- KE-05 Autotune DB Seeder & Live ABBA Runner (QT-07 -> KE-05) ---------------

_PROFILE_ALIASES: Dict[str, str] = {
    "agx_0x6f": "apple_agx_m1",
    "apple_agx_0x6f": "apple_agx_m1",
    "agx": "apple_agx_m1",
    "m1_0x6f": "apple_agx_m1",
    "rdna2": "amd_rdna2",
    "rdna3": "amd_rdna3",
    "rdna4": "amd_rdna4",
    "turing": "nvidia_turing",
    "ada": "nvidia_ada",
    "blackwell": "nvidia_blackwell",
    "xe2": "intel_xe2",
}

_DEFAULT_SEED_DRIVER_VERSIONS: Dict[str, str] = {
    "apple_agx_m1": "27.0.0",
    "amd_rdna2": "24.2.0",
    "amd_rdna3": "24.2.0",
    "amd_rdna4": "25.0.0",
    "nvidia_turing": "550.120",
    "nvidia_ada": "560.35",
    "nvidia_blackwell": "570.86",
    "intel_xe2": "25.0.0",
}

_DEFAULT_SEED_DEVICE_IDS: Dict[str, str] = {
    "apple_agx_m1": "0x0000006f",
    "amd_rdna2": "0x73df",
    "amd_rdna3": "0x744c",
    "amd_rdna4": "0x7550",
    "nvidia_turing": "0x1f15",
    "nvidia_ada": "0x2684",
    "nvidia_blackwell": "0x2b85",
    "intel_xe2": "0xe20b",
}

_SUPPORTED_SEED_PROFILES: frozenset[str] = frozenset({
    "apple_agx_m1",
    "amd_rdna2",
    "amd_rdna3",
    "amd_rdna4",
    "nvidia_turing",
    "nvidia_ada",
    "nvidia_blackwell",
    "intel_xe2",
})

_TEST_BACKEND_OPS_US_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*us/run")
_LLAMA_BENCH_TABLE_RE = re.compile(r"\|\s*[^|]*?(?:pp|tg)\s*[0-9]+\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\+/-|\u00b1)")


def _make_seed_candidate(
    *,
    gpu_vendor: str,
    device_id: str,
    driver_version: str,
    op: str,
    quant: str,
    kv_type: str,
    m: int,
    n: int,
    k: int,
    config: Dict[str, Any],
    notes: str,
) -> Dict[str, Any]:
    key = {
        "gpu_vendor": _strict_str(gpu_vendor, "gpu_vendor"),
        "device_id": _strict_str(device_id, "device_id"),
        "driver_version": _strict_str(driver_version, "driver_version"),
        "op": _strict_str(op, "op"),
        "quant": _strict_str(quant, "quant"),
        "kv_type": _strict_str(kv_type, "kv_type"),
        "m": _strict_int(m, "m"),
        "n": _strict_int(n, "n"),
        "k": _strict_int(k, "k"),
    }
    digest = hashlib.sha256(
        _strict_json_dumps({"key": key, "config": config}).encode("ascii")
    ).hexdigest()[:16]
    return {
        "schema": AUTOTUNE_DB_SCHEMA,
        "status": "CANDIDATE_UNVERIFIED",
        "verdict": "INCONCLUSIVE",
        "candidate_id": digest,
        "key": key,
        "config": config,
        "notes": notes,
    }


def _agx_0x6f_seed_configs(
    *,
    quant: str,
    op: str,
    include_agx_moe_id: bool,
) -> List[Tuple[str, Dict[str, Any], str]]:
    """Verified AGX 0x6f Honeykrisp tile candidates (never emits falsified tiles)."""
    specs: List[Tuple[str, Dict[str, Any], str]] = []
    # New Wave 2 8-warp 128x16 BK=32 s_warptile_mmqid (13 KiB shmem -> 2 WGs/core).
    s_mmqid_cfg = {
        "profile_id": "apple_agx_m1",
        "tile_bm": 128,
        "tile_bn": 16,
        "tile_bk": 32,
        "wm": 16,
        "wn": 16,
        "mma_m": 8,
        "mma_n": 8,
        "mma_k": 8,
        "n_warps": 8,
        "num_stages": 1,
        "split_k": 1,
        "coopmat": True,
        "pipeline_name": "mul_mat_id_s_128x16_bk32",
        "env_overrides": {"GGML_VK_AGX_ID_S_128X16": "1"},
    }
    m_mmqid_cfg = {
        "profile_id": "apple_agx_m1",
        "tile_bm": 128,
        "tile_bn": 32,
        "tile_bk": 32,
        "wm": 16,
        "wn": 32,
        "mma_m": 8,
        "mma_n": 8,
        "mma_k": 8,
        "n_warps": 8,
        "num_stages": 1,
        "split_k": 1,
        "coopmat": True,
        "pipeline_name": "mul_mat_id_m_128x32_bk32",
        "env_overrides": {"GGML_VK_AGX_ID_BK": "32"},
    }
    l_mmqid_cfg = {
        "profile_id": "apple_agx_m1",
        "tile_bm": 128,
        "tile_bn": 64,
        "tile_bk": 32,
        "wm": 16,
        "wn": 64,
        "mma_m": 8,
        "mma_n": 8,
        "mma_k": 8,
        "n_warps": 8,
        "num_stages": 1,
        "split_k": 1,
        "coopmat": True,
        "pipeline_name": "mul_mat_id_l_128x64_bk32",
        "env_overrides": {"GGML_VK_AGX_ID_BK": "32"},
    }
    m_dense_cfg = {
        "profile_id": "apple_agx_m1",
        "tile_bm": 64,
        "tile_bn": 64,
        "tile_bk": 64,
        "wm": 32,
        "wn": 32,
        "mma_m": 8,
        "mma_n": 8,
        "mma_k": 8,
        "n_warps": 4,
        "num_stages": 1,
        "split_k": 1,
        "coopmat": True,
        "pipeline_name": "mul_mm_m_64x64_bk64",
        "env_overrides": {"HK_ENABLE_COOPMAT": "1"},
    }
    l_dense_cfg = {
        "profile_id": "apple_agx_m1",
        "tile_bm": 128,
        "tile_bn": 128,
        "tile_bk": 64,
        "wm": 32,
        "wn": 32,
        "mma_m": 8,
        "mma_n": 8,
        "mma_k": 8,
        "n_warps": 16,
        "num_stages": 1,
        "split_k": 1,
        "coopmat": True,
        "pipeline_name": "mul_mm_l_128x128_bk64",
        "env_overrides": {"HK_ENABLE_COOPMAT": "1"},
    }

    is_moe_op = op in ("mul_mat_id", "mul_mm_id", "mul_mmq_id")
    if include_agx_moe_id or is_moe_op:
        moe_op = op if is_moe_op else "mul_mm_id"
        specs.append((moe_op, s_mmqid_cfg, "AGX 0x6f 8-warp 128x16 BK=32 s_warptile_mmqid (13 KiB shmem, 2 WGs/core)"))
        specs.append((moe_op, m_mmqid_cfg, "AGX 0x6f 8-warp 128x32 BK=32 m_warptile_mmqid (10.1 KiB shmem)"))
        specs.append((moe_op, l_mmqid_cfg, "AGX 0x6f 8-warp 128x64 BK=32 l_warptile_mmqid (12.25 KiB shmem)"))

    if not is_moe_op:
        specs.append((op, m_dense_cfg, "AGX 0x6f 4-warp 64x64 BK=64 m_warptile (16.0 KiB shmem)"))
        # Never emit BF16 128x128 on AGX (255 GPRs / 241 spills).
        if quant.lower() != "bf16":
            specs.append((op, l_dense_cfg, "AGX 0x6f 16-warp 128x128 BK=64 l_warptile (32.0 KiB exact f16acc)"))
    return specs


def _resolve_seed_profile_id(device_profile: Union[VendorMatrixProfile, DeviceProfile, str]) -> Tuple[str, str, Optional[VendorMatrixProfile], Optional[DeviceProfile]]:
    if isinstance(device_profile, VendorMatrixProfile):
        return (device_profile.name, device_profile.vendor, device_profile, None)
    if isinstance(device_profile, DeviceProfile):
        canon = _PROFILE_ALIASES.get(device_profile.name, device_profile.name)
        return (canon, device_profile.vendor, VENDOR_MATRIX_PROFILES.get(canon), device_profile)
    raw = _strict_str(device_profile, "device_profile")
    canon = _PROFILE_ALIASES.get(raw, raw)
    if canon in VENDOR_MATRIX_PROFILES:
        vp = VENDOR_MATRIX_PROFILES[canon]
        return (vp.name, vp.vendor, vp, None)
    if canon in DEVICE_PROFILES and canon in _SUPPORTED_SEED_PROFILES:
        dp = DEVICE_PROFILES[canon]
        return (dp.name, dp.vendor, None, dp)
    valid = ", ".join(sorted(_SUPPORTED_SEED_PROFILES))
    raise VendorMatrixProfileError(f"Unsupported autotune seed profile {raw!r}; expected one of: {valid}")


def emit_autotune_seed_entries(
    device_profile: Union[VendorMatrixProfile, DeviceProfile, str],
    *,
    op: str = "mul_mm_cm1",
    quant: str = "q4_K",
    kv_type: str = "none",
    m: int = 4096,
    n: int = 512,
    k: int = 14336,
    driver_version: Optional[str] = None,
    device_id: Optional[str] = None,
    max_candidates: int = 6,
    include_agx_moe_id: bool = True,
) -> List[Dict[str, Any]]:
    """Translate a verified device profile into unverified KE-05 candidate configs.

    Never emits ``WIN`` verdicts: every entry carries ``status="CANDIDATE_UNVERIFIED"``
    and ``verdict="INCONCLUSIVE"`` so ``autotune_db.py`` refuses unverified promotion
    until ``run_abba_seed(...)`` proves statistical dominance on real hardware.
    """
    pid, vendor, vp, dp = _resolve_seed_profile_id(device_profile)
    op_s = _strict_str(op, "op")
    q_s = normalize_quant(quant)
    kv_s = _strict_str(kv_type, "kv_type")
    m_i = _strict_int(m, "m")
    n_i = _strict_int(n, "n")
    k_i = _strict_int(k, "k")
    cap = _strict_int(max_candidates, "max_candidates", min_value=1, max_value=64)
    drv = _strict_str(driver_version, "driver_version") if driver_version is not None else _DEFAULT_SEED_DRIVER_VERSIONS.get(pid, "unknown")
    dev_id = _strict_str(device_id, "device_id") if device_id is not None else _DEFAULT_SEED_DEVICE_IDS.get(pid, pid)

    entries: List[Dict[str, Any]] = []

    if pid == "apple_agx_m1":
        for entry_op, cfg, note in _agx_0x6f_seed_configs(quant=q_s, op=op_s, include_agx_moe_id=include_agx_moe_id):
            entries.append(_make_seed_candidate(
                gpu_vendor=vendor, device_id=dev_id, driver_version=drv,
                op=entry_op, quant=q_s, kv_type=kv_s, m=m_i, n=n_i, k=k_i,
                config=cfg, notes=note,
            ))
        return entries[:cap]

    if pid == "amd_rdna2":
        rdna2_op = "mul_mat_vec" if op_s == "mul_mm_cm1" else op_s
        rdna2_cfgs = [
            (
                rdna2_op,
                {
                    "profile_id": "amd_rdna2",
                    "tile_bm": 64,
                    "tile_bn": 32,
                    "tile_bk": 32,
                    "wm": 32,
                    "wn": 16,
                    "n_warps": 4,
                    "num_stages": 1,
                    "split_k": 1,
                    "coopmat": False,
                    "pipeline_name": "mul_mat_vec_rdna2_dot2",
                    "env_overrides": {"GGML_VK_DISABLE_COOPMAT": "1"},
                },
                "AMD RDNA2 non-coopmat fp16:dot2 MMVQ candidate (scalar/wave32)",
            ),
            (
                "mul_mm",
                {
                    "profile_id": "amd_rdna2",
                    "tile_bm": 128,
                    "tile_bn": 64,
                    "tile_bk": 32,
                    "wm": 32,
                    "wn": 32,
                    "n_warps": 8,
                    "num_stages": 1,
                    "split_k": 1,
                    "coopmat": False,
                    "pipeline_name": "mul_mm_rdna2_128x64_bk32",
                    "env_overrides": {"GGML_VK_DISABLE_COOPMAT": "1"},
                },
                "AMD RDNA2 non-coopmat 8-wave 128x64 BK=32 scalar GEMM candidate",
            ),
        ]
        for entry_op, cfg, note in rdna2_cfgs:
            entries.append(_make_seed_candidate(
                gpu_vendor=vendor, device_id=dev_id, driver_version=drv,
                op=entry_op, quant=q_s, kv_type=kv_s, m=m_i, n=n_i, k=k_i,
                config=cfg, notes=note,
            ))
        return entries[:cap]

    if pid == "nvidia_turing" and vp is None:
        turing_dp = dp if dp is not None else DEVICE_PROFILES["nvidia_turing"]
        turing_tiles = (
            (128, 128, 32, 64, 32, 8, 2),
            (128, 64, 32, 64, 32, 4, 2),
            (64, 64, 32, 32, 32, 4, 2),
        )
        for bm, bn, bk, wm, wn, nw, st in turing_tiles:
            genome = TileGenome(
                profile_id=turing_dp.name, quant=q_s, bm=bm, bn=bn, bk=bk,
                wm=wm, wn=wn, mma_m=turing_dp.coopmat_m, mma_n=turing_dp.coopmat_n,
                mma_k=turing_dp.coopmat_k, n_warps=nw, num_stages=st,
                stage_bytes=_default_stage_bytes(MATRIX_QUANT_SPECS[q_s], bm, bn, bk, st),
                elem_bytes=MATRIX_QUANT_SPECS[q_s].elem_bytes, acc_dtype="f32",
            )
            vres = validate_tile_genome(turing_dp, genome)
            if not vres.valid:
                continue
            cfg = {
                "profile_id": turing_dp.name,
                "tile_bm": bm,
                "tile_bn": bn,
                "tile_bk": bk,
                "wm": wm,
                "wn": wn,
                "mma_m": genome.mma_m,
                "mma_n": genome.mma_n,
                "mma_k": genome.mma_k,
                "n_warps": nw,
                "num_stages": st,
                "split_k": 1,
                "coopmat": True,
                "pipeline_name": f"mul_mm_turing_{bm}x{bn}_bk{bk}_w{nw}",
                "env_overrides": {"GGML_VK_MOE_VEC_MAX_TPE": "2"},
            }
            entries.append(_make_seed_candidate(
                gpu_vendor=vendor, device_id=dev_id, driver_version=drv,
                op=op_s, quant=q_s, kv_type=kv_s, m=m_i, n=n_i, k=k_i,
                config=cfg, notes=f"NVIDIA Turing validated tile (occ={vres.occupancy:.3f}, shmem={vres.shmem_bytes}B)",
            ))
        return entries[:cap]

    if vp is None:
        raise ValueError("Resolved vendor matrix profile is unexpectedly None")
    ranked = generate_valid_tile_genomes(vp.name, q_s, limit=cap)
    for row in ranked:
        g = row.genome
        cfg = {
            "profile_id": vp.name,
            "tile_bm": g.bm,
            "tile_bn": g.bn,
            "tile_bk": g.bk,
            "wm": g.wm,
            "wn": g.wn,
            "mma_m": g.mma_m,
            "mma_n": g.mma_n,
            "mma_k": g.mma_k,
            "n_warps": g.n_warps,
            "num_stages": g.num_stages,
            "split_k": 1,
            "coopmat": True,
            "pipeline_name": f"mul_mm_{vp.name}_{g.bm}x{g.bn}_bk{g.bk}_w{g.n_warps}",
            "env_overrides": {},
        }
        entries.append(_make_seed_candidate(
            gpu_vendor=vp.vendor, device_id=dev_id, driver_version=drv,
            op=op_s, quant=q_s, kv_type=kv_s, m=m_i, n=n_i, k=k_i,
            config=cfg, notes=f"{vp.name} ({vp.arch}) rank={row.rank} score={row.score:.4f} occ={row.occupancy:.3f}",
        ))
    return entries[:cap]


def parse_bench_timing_us(output: str) -> Tuple[float, Optional[float]]:
    """Parse (time_us, optional_t_s) from test-backend-ops perf or llama-bench output."""
    if type(output) is not str:
        raise VendorMatrixProfileError("benchmark output must be a str")
    m_tb = _TEST_BACKEND_OPS_US_RE.search(output)
    if m_tb:
        us = float(m_tb.group(1))
        if not math.isfinite(us) or us <= 0.0:
            raise VendorMatrixProfileError(f"invalid test-backend-ops timing: {us!r}")
        return us, None

    for line in output.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s, parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, VendorMatrixProfileError):
                continue
            if isinstance(obj, dict):
                if "avg_ns" in obj and type(obj["avg_ns"]) in (int, float):
                    ns = float(obj["avg_ns"])
                    if math.isfinite(ns) and ns > 0.0:
                        ts = float(obj["avg_ts"]) if type(obj.get("avg_ts")) in (int, float) and math.isfinite(float(obj["avg_ts"])) and float(obj["avg_ts"]) > 0.0 else None
                        return ns / 1000.0, ts
                if "avg_ts" in obj and type(obj["avg_ts"]) in (int, float):
                    ts = float(obj["avg_ts"])
                    if math.isfinite(ts) and ts > 0.0:
                        return 1_000_000.0 / ts, ts

    m_lb = _LLAMA_BENCH_TABLE_RE.search(output)
    if m_lb:
        ts = float(m_lb.group(1))
        if not math.isfinite(ts) or ts <= 0.0:
            raise VendorMatrixProfileError(f"invalid llama-bench throughput: {ts!r}")
        return 1_000_000.0 / ts, ts

    raise VendorMatrixProfileError("could not parse timing from benchmark output")


def evaluate_abba_samples(
    baseline_samples: Sequence[float],
    candidate_samples: Sequence[float],
    *,
    min_speedup_pct: float = 2.0,
) -> Dict[str, Any]:
    """Evaluate symmetric ABBA timing samples (lower us = faster) fail-closed."""
    if not baseline_samples or not candidate_samples:
        raise VendorMatrixProfileError("baseline_samples and candidate_samples must be non-empty")
    b_vals = [_strict_positive_float(x, "baseline_sample", max_value=1e12) for x in baseline_samples]
    c_vals = [_strict_positive_float(x, "candidate_sample", max_value=1e12) for x in candidate_samples]
    min_pct = _strict_positive_float(min_speedup_pct, "min_speedup_pct", max_value=100.0) if min_speedup_pct != 0 else 0.0

    b_med = float(statistics.median(b_vals))
    c_med = float(statistics.median(c_vals))
    speedup_pct = (b_med - c_med) / b_med * 100.0

    b_spread = (max(b_vals) - min(b_vals)) / b_med if b_med > 0 else 0.0
    c_spread = (max(c_vals) - min(c_vals)) / c_med if c_med > 0 else 0.0

    if max(c_vals) < min(b_vals) and speedup_pct >= min_pct:
        verdict = ABBA_VERDICT_WIN
    elif min(c_vals) > max(b_vals) and (-speedup_pct) >= min_pct:
        verdict = "LOSS"
    elif max(b_spread, c_spread) > 0.10:
        verdict = "NOISE"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "verdict": verdict,
        "baseline_us": b_med,
        "candidate_us": c_med,
        "speedup_pct": round(speedup_pct, 3),
        "baseline_spread": round(b_spread, 4),
        "candidate_spread": round(c_spread, 4),
    }


def _op_to_test_backend_ops_name(op: str) -> str:
    low = op.lower()
    if "id" in low:
        return "MUL_MAT_ID"
    if "vec" in low:
        return "MUL_MAT"
    return "MUL_MAT"


def run_abba_seed(
    candidates: Sequence[Mapping[str, Any]],
    *,
    bench_bin: Union[Path, str],
    db_path: Union[Path, str],
    commit: str,
    mode: str = "auto",
    reps: int = 1,
    min_speedup_pct: float = 2.0,
    timeout_s: float = 120.0,
    runner: Optional[Any] = None,
    recorded_at: Optional[str] = None,
    base_env: Optional[Mapping[str, str]] = None,
    model_path: Optional[str] = None,
    backend: str = "Vulkan0",
) -> Dict[str, Any]:
    """Run live symmetric A-B-B-A benchmarks and write ONLY winning entries to autotune_db."""
    bin_str = _strict_str(str(bench_bin), "bench_bin")
    commit_s = _strict_str(commit, "commit")
    reps_i = _strict_int(reps, "reps", min_value=1, max_value=16)
    timeout = _strict_positive_float(timeout_s, "timeout_s", max_value=3600.0)
    if mode not in ("auto", "test-backend-ops", "llama-bench"):
        raise VendorMatrixProfileError(f"unknown mode {mode!r}")
    if runner is None:
        bp = Path(bin_str)
        if not bp.is_file() or not os.access(bp, os.X_OK):
            raise VendorMatrixProfileError(f"benchmark binary missing or not executable: {bin_str}")

    resolved_mode = mode
    if resolved_mode == "auto":
        resolved_mode = "llama-bench" if "llama-bench" in Path(bin_str).name.lower() else "test-backend-ops"
    if resolved_mode == "llama-bench" and not model_path:
        raise VendorMatrixProfileError("model_path is required when running llama-bench ABBA seeding")

    run_fn = subprocess.run if runner is None else runner
    db = ShapeSpecializedAutotuneDB(Path(db_path))
    promoted_count = 0
    rejected_count = 0
    results: List[Dict[str, Any]] = []

    for cand in candidates:
        key = cand["key"]
        cfg = cand["config"]
        cand_env_overrides = dict(cfg.get("env_overrides") or {})

        if resolved_mode == "test-backend-ops":
            tb_op = _op_to_test_backend_ops_name(key["op"])
            cmd = [
                bin_str, "perf", "-b", backend, "-o", tb_op,
                "-p", f"type_a={key['quant']},type_b=f32,m={key['m']},n={key['n']},k={key['k']}",
            ]
        else:
            cmd = [bin_str, "-m", str(model_path), "-p", str(key["n"]), "-n", "0", "-o", "jsonl"]

        base_run_env = dict(os.environ if base_env is None else base_env)
        cand_run_env = dict(base_run_env)
        cand_run_env.update({str(ek): str(ev) for ek, ev in cand_env_overrides.items()})

        # Ensure baseline does not accidentally inherit candidate toggle keys.
        for ek in cand_env_overrides:
            if ek == "GGML_VK_AGX_ID_S_128X16":
                base_run_env[ek] = "0"

        baseline_us_samples: List[float] = []
        candidate_us_samples: List[float] = []
        baseline_ts_samples: List[float] = []
        candidate_ts_samples: List[float] = []
        sample_digests: List[str] = []
        failed_reason: Optional[str] = None

        schedule = [("A", base_run_env), ("B", cand_run_env), ("B", cand_run_env), ("A", base_run_env)] * reps_i
        for phase, run_env in schedule:
            proc = run_fn(cmd, capture_output=True, text=True, timeout=timeout, env=run_env, check=False)
            out_text = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            sample_digests.append(hashlib.sha256(out_text.encode("utf-8", errors="replace")).hexdigest()[:16])
            if proc.returncode != 0:
                failed_reason = f"phase {phase} exited with rc={proc.returncode}"
                break
            try:
                us, ts = parse_bench_timing_us(out_text)
            except VendorMatrixProfileError as exc:
                failed_reason = f"phase {phase} parse error: {exc}"
                break
            if phase == "A":
                baseline_us_samples.append(us)
                if ts is not None:
                    baseline_ts_samples.append(ts)
            else:
                candidate_us_samples.append(us)
                if ts is not None:
                    candidate_ts_samples.append(ts)

        if failed_reason is not None:
            rejected_count += 1
            results.append({
                "candidate_id": cand.get("candidate_id", ""),
                "key": dict(key),
                "verdict": "INCONCLUSIVE",
                "db_action": "skipped",
                "reason": failed_reason,
            })
            continue

        ev = evaluate_abba_samples(
            baseline_us_samples, candidate_us_samples, min_speedup_pct=min_speedup_pct
        )
        receipt_obj = {
            "schema": AUTOTUNE_DB_SCHEMA,
            "key": dict(key),
            "config": dict(cfg),
            "cmd": cmd,
            "mode": resolved_mode,
            "baseline_samples_us": baseline_us_samples,
            "candidate_samples_us": candidate_us_samples,
            "sample_digests": sample_digests,
            "verdict": ev["verdict"],
            "speedup_pct": ev["speedup_pct"],
            "commit": commit_s,
        }
        receipt_sha256 = hashlib.sha256(
            _strict_json_dumps(receipt_obj).encode("ascii")
        ).hexdigest()

        if ev["verdict"] == ABBA_VERDICT_WIN:
            try:
                rec = db.record_seed_candidate(
                    cand,
                    baseline_us=ev["baseline_us"],
                    candidate_us=ev["candidate_us"],
                    verdict=ev["verdict"],
                    receipt_sha256=receipt_sha256,
                    commit=commit_s,
                    baseline_t_s=float(statistics.median(baseline_ts_samples)) if baseline_ts_samples else None,
                    candidate_t_s=float(statistics.median(candidate_ts_samples)) if candidate_ts_samples else None,
                    recorded_at=recorded_at,
                )
                promoted_count += 1
                db_action = rec["action"]
            except AutotuneDBError as exc:
                rejected_count += 1
                db_action = f"rejected:{exc}"
        else:
            rejected_count += 1
            db_action = "skipped_non_win"

        results.append({
            "candidate_id": cand.get("candidate_id", ""),
            "key": dict(key),
            "verdict": ev["verdict"],
            "baseline_us": ev["baseline_us"],
            "candidate_us": ev["candidate_us"],
            "speedup_pct": ev["speedup_pct"],
            "receipt_sha256": receipt_sha256,
            "db_action": db_action,
        })

    if promoted_count > 0:
        db.save()

    return {
        "schema": AUTOTUNE_DB_SCHEMA,
        "mode": resolved_mode,
        "db_path": str(db_path),
        "promoted_count": promoted_count,
        "rejected_count": rejected_count,
        "results": results,
    }


# --- CLI (list | generate | validate | seed | abba-seed) ------------------------


def _load_genome_from_args(args: argparse.Namespace) -> Mapping[str, Any]:
    if args.genome is not None:
        raw = _strict_json_loads(args.genome, "genome JSON")
    else:
        path = Path(args.genome_file)
        if path.is_symlink():
            raise VendorMatrixProfileError(f"Refusing symlink genome file: {path}")
        if not path.exists() or not path.is_file():
            raise VendorMatrixProfileError(f"Genome file not found or not a regular file: {path}")
        size = path.stat().st_size
        if size > _MAX_GENOME_FILE_BYTES:
            raise VendorMatrixProfileError(
                f"Genome file exceeds {_MAX_GENOME_FILE_BYTES} bytes: {size}"
            )
        text = path.read_text(encoding="utf-8")
        raw = _strict_json_loads(text, "genome JSON file")
    if not isinstance(raw, dict):
        raise VendorMatrixProfileError(f"genome JSON must be an object, got {type(raw).__name__}")
    return raw


def _cmd_list(args: argparse.Namespace) -> int:
    profiles = [VENDOR_MATRIX_PROFILES[k].to_dict() for k in list_vendor_matrix_profiles()]
    if args.json:
        payload: Dict[str, Any] = {
            "schema": SCHEMA,
            "count": len(profiles),
            "profiles": profiles,
        }
        if args.include_falsified:
            payload["falsified_non_coopmat"] = dict(sorted(FALSIFIED_NON_COOPMAT_PROFILES.items()))
        print(_strict_json_dumps(payload, indent=2))
        return 0
    for p in profiles:
        print(
            f"{p['name']:18s} arch={p['arch']:8s} ext={p['coopmat_extension']} "
            f"warp={p['warp_size']} shmem={p['max_shmem_bytes'] // 1024}KiB "
            f"fp8={p['supports_fp8']} fp4={p['supports_fp4']} mxfp4={p['supports_mxfp4']}"
        )
    if args.include_falsified:
        for fid, reason in sorted(FALSIFIED_NON_COOPMAT_PROFILES.items()):
            print(f"[BLOCKED] {fid}: {reason}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    max_shmem = (
        _parse_cli_int(args.max_shmem_bytes, "max_shmem_bytes")
        if args.max_shmem_bytes is not None
        else None
    )
    limit = (
        _parse_cli_int(args.limit, "limit", min_value=1, max_value=10000)
        if args.limit is not None
        else None
    )
    candidates = generate_valid_tile_genomes(
        args.profile,
        args.quant,
        max_shmem_bytes=max_shmem,
        acc_dtype=args.acc_dtype,
        limit=limit,
    )
    if args.json:
        payload = {
            "schema": SCHEMA,
            "profile_id": args.profile,
            "quant": normalize_quant(args.quant),
            "count": len(candidates),
            "candidates": [c.to_dict() for c in candidates],
        }
        print(_strict_json_dumps(payload, indent=2))
        return 0
    for c in candidates:
        g = c.genome
        print(
            f"#{c.rank:02d} {g.bm}x{g.bn}x{g.bk} w={g.n_warps} ({g.wm}x{g.wn}) "
            f"mma={g.mma_m}x{g.mma_n}x{g.mma_k} st={g.num_stages} "
            f"shmem={c.shmem_bytes}B regs={c.est_regs_per_thread} "
            f"occ={c.occupancy:.3f} oi={c.operational_intensity:.2f} score={c.score:.4f}"
        )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    max_shmem = (
        _parse_cli_int(args.max_shmem_bytes, "max_shmem_bytes")
        if args.max_shmem_bytes is not None
        else None
    )
    raw = _load_genome_from_args(args)
    result = validate_tile_genome(args.profile, raw, max_shmem_bytes=max_shmem)
    if args.json:
        print(_strict_json_dumps(result.to_dict(), indent=2))
    else:
        status = "VALID" if result.valid else "INVALID"
        print(
            f"{status} profile={result.profile_id} quant={result.quant} "
            f"shmem={result.shmem_bytes}/{result.shmem_limit}B "
            f"regs={result.est_regs_per_thread}/{result.max_regs_per_thread} "
            f"occ={result.occupancy:.3f} score={result.score:.4f}"
        )
        for reason in result.reasons:
            print(f"  - {reason}", file=sys.stderr)
    if not result.valid:
        if args.json:
            for reason in result.reasons:
                print(f"ERROR: {reason}", file=sys.stderr)
        return 2
    return 0


def _cmd_seed(args: argparse.Namespace) -> int:
    entries = emit_autotune_seed_entries(
        args.profile,
        op=args.op,
        quant=args.quant,
        kv_type=args.kv_type,
        m=_parse_cli_int(args.m, "m"),
        n=_parse_cli_int(args.n, "n"),
        k=_parse_cli_int(args.k, "k"),
        driver_version=args.driver_version,
        device_id=args.device_id,
        max_candidates=_parse_cli_int(args.max_candidates, "max_candidates", min_value=1, max_value=64),
    )
    if args.run_probe or args.seed_db:
        if not args.probe_bin:
            raise VendorMatrixProfileError("--probe-bin is required when --run-probe or --seed-db is set")
        if not args.db:
            raise VendorMatrixProfileError("--db is required when --run-probe or --seed-db is set")
        if not args.commit:
            raise VendorMatrixProfileError("--commit is required when --run-probe or --seed-db is set")
        summary = run_abba_seed(
            entries,
            bench_bin=args.probe_bin,
            db_path=args.db,
            commit=args.commit,
            model_path=args.model_path,
            backend=args.backend,
        )
        if args.json:
            print(_strict_json_dumps(summary, indent=2))
        else:
            print(
                f"ABBA seed complete: promoted={summary['promoted_count']} "
                f"rejected={summary['rejected_count']} db={summary['db_path']}"
            )
        return 0
    if args.json:
        print(_strict_json_dumps({"schema": AUTOTUNE_DB_SCHEMA, "count": len(entries), "candidates": entries}, indent=2))
    else:
        for e in entries:
            c = e["config"]
            print(
                f"[{e['status']}] {e['key']['op']} {e['key']['quant']} "
                f"{c['tile_bm']}x{c['tile_bn']}x{c['tile_bk']} w={c['n_warps']} "
                f"id={e['candidate_id']}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.evolve.vendor_matrix_profiles",
        description="QT-07 vendor matrix-core device profiles and tile genomes",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sp_list = sub.add_parser("list", help="List supported vendor matrix-core profiles")
    sp_list.add_argument("--json", action="store_true", help="Emit strict JSON output")
    sp_list.add_argument(
        "--include-falsified",
        action="store_true",
        help="Include blocked non-coopmat profiles",
    )
    sp_list.set_defaults(func=_cmd_list)

    sp_gen = sub.add_parser("generate", help="Generate and rank valid tile genomes")
    sp_gen.add_argument("--profile", required=True, help="Vendor matrix profile ID")
    sp_gen.add_argument("--quant", required=True, help="Matrix dtype or quant format")
    sp_gen.add_argument("--max-shmem-bytes", default=None, help="Optional shmem cap in bytes")
    sp_gen.add_argument("--acc-dtype", default="f32", help="Accumulator dtype (f16 or f32)")
    sp_gen.add_argument("--limit", default=None, help="Optional max number of ranked results")
    sp_gen.add_argument("--json", action="store_true", help="Emit strict JSON output")
    sp_gen.set_defaults(func=_cmd_generate)

    sp_val = sub.add_parser("validate", help="Validate a single tile genome JSON")
    sp_val.add_argument("--profile", required=True, help="Vendor matrix profile ID")
    src = sp_val.add_mutually_exclusive_group(required=True)
    src.add_argument("--genome", default=None, help="Inline tile genome JSON object")
    src.add_argument("--genome-file", default=None, help="Path to tile genome JSON file")
    sp_val.add_argument("--max-shmem-bytes", default=None, help="Optional shmem cap in bytes")
    sp_val.add_argument("--json", action="store_true", help="Emit strict JSON output")
    sp_val.set_defaults(func=_cmd_validate)

    sp_seed = sub.add_parser("seed", help="Emit unverified KE-05 seed candidates or run live ABBA seeding")
    sp_seed.add_argument("--profile", required=True, help="Device profile ID (e.g. apple_agx_m1, nvidia_ada)")
    sp_seed.add_argument("--op", default="mul_mm_cm1")
    sp_seed.add_argument("--quant", default="q4_K")
    sp_seed.add_argument("--kv-type", default="none")
    sp_seed.add_argument("--m", default="4096")
    sp_seed.add_argument("--n", default="512")
    sp_seed.add_argument("--k", default="14336")
    sp_seed.add_argument("--driver-version", default=None)
    sp_seed.add_argument("--device-id", default=None)
    sp_seed.add_argument("--max-candidates", default="6")
    sp_seed.add_argument("--run-probe", action="store_true", help="Execute live ABBA probe")
    sp_seed.add_argument("--seed-db", action="store_true", help="Write statistically winning WIN entries to --db")
    sp_seed.add_argument("--probe-bin", default=None, help="Path to test-backend-ops or llama-bench")
    sp_seed.add_argument("--db", default=None, help="Path to sandrune.autotune_db_ke05.v1 JSON file")
    sp_seed.add_argument("--commit", default=None, help="Git commit SHA for provenance")
    sp_seed.add_argument("--model-path", default=None, help="Model path for llama-bench mode")
    sp_seed.add_argument("--backend", default="Vulkan0", help="Backend name for test-backend-ops")
    sp_seed.add_argument("--json", action="store_true", help="Emit strict JSON output")
    sp_seed.set_defaults(func=_cmd_seed)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        return int(args.func(args))
    except (
        VendorMatrixProfileError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
