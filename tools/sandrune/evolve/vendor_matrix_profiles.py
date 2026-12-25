"""QT-07 vendor matrix-core device profiles and tile genome space (sandrune.vendor_matrix_profiles_qt07.v1)."""

from __future__ import annotations

import argparse, hashlib, itertools, json, math, os, re, statistics, subprocess, sys
from dataclasses import asdict, dataclass, fields, make_dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .autotune_db import ABBA_VERDICT_WIN, AUTOTUNE_DB_SCHEMA, AutotuneDBError, ShapeSpecializedAutotuneDB
from .device_profiles import DEVICE_PROFILES, DeviceProfile, compute_occupancy
from .kernel_space import QUANT_SPECS

SCHEMA = "sandrune.vendor_matrix_profiles_qt07.v1"
_MAX_SAFE_INT, _MAX_GENOME_FILE_BYTES, _MAX_STAGE_DEPTH = 1 << 30, 1 << 20, 4
_VALID_ACC_DTYPES: Tuple[str, ...] = ("f16", "f32")
_REQUIRED_GENOME_KEYS: Tuple[str, ...] = ("profile_id", "quant", "bm", "bn", "bk", "wm", "wn", "mma_m", "mma_n", "mma_k", "n_warps")
_VALID_GENOME_KEYS: frozenset[str] = frozenset(_REQUIRED_GENOME_KEYS + ("num_stages", "stage_bytes", "elem_bytes", "acc_dtype"))
_DP_FIELD_NAMES: Tuple[str, ...] = tuple(f.name for f in fields(DeviceProfile))

class VendorMatrixProfileError(ValueError):
    """Fail-closed error for invalid profiles, quants, genomes, or CLI inputs."""

def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)

def _strict_str(value: Any, name: str) -> str:
    if type(value) is not str:
        raise VendorMatrixProfileError(f"{name} must be a str, got {type(value).__name__}")
    if _has_control_chars(value) or not value or value != value.strip():
        raise VendorMatrixProfileError(f"{name} must be a non-empty trimmed control-char-free str")
    return value

def _strict_int(value: Any, name: str, *, min_value: int = 1, max_value: int = _MAX_SAFE_INT) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise VendorMatrixProfileError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if not (min_value <= value <= max_value):
        raise VendorMatrixProfileError(f"{name} must be in [{min_value}, {max_value}], got {value}")
    return value

def _strict_positive_float(value: Any, name: str, *, max_value: float = 1e6) -> float:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise VendorMatrixProfileError(f"{name} must be int or float (not bool), got {type(value).__name__}")
    if type(value) is int and abs(value) > _MAX_SAFE_INT:
        raise VendorMatrixProfileError(f"{name} exceeds safe magnitude")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise VendorMatrixProfileError(f"{name} overflows float") from exc
    if not math.isfinite(fval) or fval <= 0.0 or fval > max_value:
        raise VendorMatrixProfileError(f"{name} must be finite in (0, {max_value}], got {value!r}")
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
    if type(raw_text) is not str or "\x00" in raw_text:
        raise VendorMatrixProfileError(f"{name} input must be a NUL-free str")
    try:
        return json.loads(raw_text, parse_constant=_reject_json_constant, object_pairs_hook=_reject_duplicate_keys)
    except VendorMatrixProfileError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise VendorMatrixProfileError(f"Invalid {name}: {exc}") from exc

def _strict_json_dumps(payload: Any, *, indent: Optional[int] = None) -> str:
    try:
        return json.dumps(payload, sort_keys=True, indent=indent, allow_nan=False, ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise VendorMatrixProfileError(f"Failed to serialize strict JSON: {exc}") from exc

def _parse_cli_int(raw: str, name: str, *, min_value: int = 1, max_value: int = _MAX_SAFE_INT) -> int:
    _strict_str(raw, name)
    if raw.startswith(("+", "-")) or not raw.isascii() or not raw.isdigit() or len(raw) > 12:
        raise VendorMatrixProfileError(f"{name} must be a safe base-10 non-negative integer")
    return _strict_int(int(raw, 10), name, min_value=min_value, max_value=max_value)

def _ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def _ab_bytes_exact(bm: int, bn: int, bk: int, elem_bits: int) -> int:
    return _ceil_div((bm * bk + bk * bn) * elem_bits, 8)

@dataclass(frozen=True)
class MmaShape:
    m: int
    n: int
    k: int
    def __post_init__(self) -> None:
        for fn in ("m", "n", "k"):
            _strict_int(getattr(self, fn), f"mma.{fn}")
    def as_tuple(self) -> Tuple[int, int, int]:
        return (self.m, self.n, self.k)
    def to_dict(self) -> Dict[str, int]:
        return {"m": self.m, "n": self.n, "k": self.k}

QuantMatrixSpec = make_dataclass(
    "QuantMatrixSpec",
    [("name", str), ("elem_bits", int), ("category", str), ("block_k", int), ("block_bytes", int), ("mma_dtype_key", str),
     ("requires_fp8", bool, False), ("requires_fp4", bool, False), ("requires_mxfp4", bool, False),
     ("requires_int", bool, False), ("stages_as_f16", bool, False), ("throughput_mult", float, 1.0), ("scale_bytes_per_block", int, 0)],
    namespace={"elem_bytes": property(lambda s: s.elem_bits / 8.0), "global_elem_bytes": property(lambda s: s.block_bytes / float(s.block_k))},
    frozen=True,
)

_NATIVE_QUANT_ROWS: Tuple[Tuple[Any, ...], ...] = (
    ("f16", 16, "fp16", 1, 2, "f16", False, False, False, False, 1.0, 0),
    ("bf16", 16, "bf16", 1, 2, "bf16", False, False, False, False, 1.0, 0),
    ("fp8", 8, "fp8", 1, 1, "fp8", True, False, False, False, 2.0, 0),
    ("fp8_e4m3", 8, "fp8", 1, 1, "fp8", True, False, False, False, 2.0, 0),
    ("fp8_e5m2", 8, "fp8", 1, 1, "fp8", True, False, False, False, 2.0, 0),
    ("int8", 8, "int8", 1, 1, "int8", False, False, False, True, 2.0, 0),
    ("fp4", 4, "fp4", 1, 1, "fp4", False, True, False, False, 4.0, 0),
    ("mxfp4", 4, "mxfp4", 32, 17, "fp4", False, True, True, False, 4.0, 1),
    ("nvfp4", 4, "fp4", 16, 9, "fp4", False, True, False, False, 4.0, 1),
)
_NATIVE_MATRIX_QUANTS: Dict[str, Any] = {
    r[0]: QuantMatrixSpec(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], False, r[10], r[11])
    for r in _NATIVE_QUANT_ROWS
}
MATRIX_QUANT_SPECS: Dict[str, Any] = {
    **_NATIVE_MATRIX_QUANTS,
    **{qn: QuantMatrixSpec(qn, 16, "dequant_f16", qm["block_k"], qm["block_bytes"], "f16", stages_as_f16=True)
       for qn, qm in QUANT_SPECS.items() if qn not in _NATIVE_MATRIX_QUANTS and qn not in ("f32", "q1_0")},
}
_QUANT_ALIASES: Dict[str, str] = {k.upper(): k for k in _NATIVE_MATRIX_QUANTS}

def normalize_quant(quant: Any) -> str:
    token = _strict_str(quant, "quant")
    canon = _QUANT_ALIASES.get(token, token)
    if canon not in MATRIX_QUANT_SPECS:
        raise VendorMatrixProfileError(f"Unknown quant {token!r}; expected one of: {', '.join(sorted(MATRIX_QUANT_SPECS))}")
    return canon

def _elem_bits_from_bytes(elem_bytes: Any, expected_bits: int) -> int:
    fval = _strict_positive_float(elem_bytes, "elem_bytes", max_value=16.0)
    for kb, kbits in ((0.5, 4), (1.0, 8), (2.0, 16)):
        if math.isclose(fval, kb, rel_tol=0.0, abs_tol=1e-9):
            if kbits != expected_bits:
                raise VendorMatrixProfileError(f"elem_bytes={fval} ({kbits} bits) mismatches quant elem_bits={expected_bits}")
            return kbits
    raise VendorMatrixProfileError(f"Unsupported elem_bytes={fval}; expected one of 0.5, 1.0, 2.0")

def _default_stage_bytes(spec: Any, bm: int, bn: int, bk: int, num_stages: int) -> int:
    scale_b = ((bm + bn) * _ceil_div(bk, spec.block_k) * spec.scale_bytes_per_block * num_stages) if spec.scale_bytes_per_block > 0 else 0
    return (num_stages - 1) * _ab_bytes_exact(bm, bn, bk, spec.elem_bits) + scale_b

class _VMPMethods:
    def identity_tuple(self) -> Tuple[str, str, str]:
        return (self.vendor, self.arch, self.driver_backend)  # type: ignore[attr-defined]
    def to_device_profile(self) -> DeviceProfile:
        return DeviceProfile(**{k: getattr(self, k) for k in _DP_FIELD_NAMES if hasattr(self, k)})
    def mma_shapes_for_quant(self, quant: str) -> Tuple[MmaShape, ...]:
        want = MATRIX_QUANT_SPECS[normalize_quant(quant)].mma_dtype_key
        return next((s for k, s in self.mma_shapes_by_dtype if k == want), ())  # type: ignore[attr-defined]
    def supports_quant(self, quant: str) -> Tuple[bool, str]:
        q, spec = normalize_quant(quant), MATRIX_QUANT_SPECS[normalize_quant(quant)]
        if not self.coopmat_support:  # type: ignore[attr-defined]
            return (False, f"Profile {self.name!r} lacks cooperative-matrix support")  # type: ignore[attr-defined]
        for failed, msg in (
            (spec.requires_fp8 and not self.supports_fp8, "lacks native FP8 matrix support"),  # type: ignore[attr-defined]
            (q == "fp8_e4m3" and not self.supports_fp8_e4m3, "lacks FP8 E4M3 support"),  # type: ignore[attr-defined]
            (q == "fp8_e5m2" and not self.supports_fp8_e5m2, "lacks FP8 E5M2 support"),  # type: ignore[attr-defined]
            (spec.requires_fp4 and not self.supports_fp4, "lacks native FP4 matrix support"),  # type: ignore[attr-defined]
            (spec.requires_mxfp4 and not self.supports_mxfp4, "lacks native MXFP4 matrix support"),  # type: ignore[attr-defined]
            (spec.requires_int and not self.coopmat_int_support, "lacks INT8 cooperative-matrix support"),  # type: ignore[attr-defined]
            (q == "bf16" and not self.bf16_support, "lacks BF16 matrix support"),  # type: ignore[attr-defined]
            ((q == "f16" or spec.stages_as_f16) and not self.fp16_support, "lacks FP16 matrix support"),  # type: ignore[attr-defined]
        ):
            if failed:
                return (False, f"Profile {self.name!r} ({self.arch}) {msg}")  # type: ignore[attr-defined]
        return (True, "") if self.mma_shapes_for_quant(q) else (False, f"Profile {self.name!r} ({self.arch}) defines no MMA shape for {q!r}")  # type: ignore[attr-defined]
    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            **{f.name: (list(v) if f.name == "supported_arches" else ([s.to_dict() for s in v] if f.name == "mma_shapes" else ({k: [s.to_dict() for s in sh] for k, sh in v} if f.name == "mma_shapes_by_dtype" else v)))
               for f in fields(self) for v in (getattr(self, f.name),)},  # type: ignore[arg-type]
        }

VendorMatrixProfile = make_dataclass(
    "VendorMatrixProfile",
    [("name", str), ("vendor", str), ("arch", str), ("supported_arches", Tuple[str, ...]), ("vulkan_vendor_id", int),
     ("driver_backend", str), ("coopmat_extension", str), ("coopmat_support", bool), ("coopmat_int_support", bool),
     ("coopmat_m", int), ("coopmat_n", int), ("coopmat_k", int), ("mma_shapes", Tuple[MmaShape, ...]),
     ("mma_shapes_by_dtype", Tuple[Tuple[str, Tuple[MmaShape, ...]], ...]),
     ("warp_size", int), ("min_subgroup_size", int), ("max_subgroup_size", int), ("max_workgroup_size", int),
     ("min_warps", int), ("max_warps", int), ("max_shmem_bytes", int), ("shmem_banks", int),
     ("shmem_bank_width_bytes", int), ("broadcast_tg_sram", bool), ("regs_per_sm", int), ("max_warps_per_sm", int),
     ("max_blocks_per_sm", int), ("reg_alloc_granularity", int), ("warp_alloc_granularity", int),
     ("max_regs_per_thread", int), ("sm_count", int), ("int_dot_product", bool), ("fp16_dot2", bool),
     ("fp16_support", bool), ("bf16_support", bool), ("supports_fp8", bool), ("supports_fp8_e4m3", bool),
     ("supports_fp8_e5m2", bool), ("supports_fp4", bool), ("supports_mxfp4", bool),
     ("peak_bw_gbs", float), ("peak_fp16_tflops", float), ("cache_line_bytes", int, 128), ("vram_guard_mib", float, 0.0), ("notes", str, "")],
    bases=(_VMPMethods,), frozen=True,
)

_RDNA3 = DEVICE_PROFILES["amd_rdna3"]
_M16, _M32, _M64, _M8 = MmaShape(16, 16, 16), MmaShape(16, 16, 32), MmaShape(16, 16, 64), MmaShape(8, 16, 16)
_VMP_TABLE: Tuple[Tuple[Any, ...], ...] = (
    ("nvidia_ada", "nvidia", "sm_89", ("sm_89",), 0x10DE, "nvidia_proprietary", "VK_KHR_cooperative_matrix",
     (16, 16, 16), (_M16, _M32), (("f16", (_M16,)), ("bf16", (_M16,)), ("fp8", (_M16,)), ("int8", (_M32,))),
     (32, 32, 32), 100, (65536, 48, 24, 256, 4, 255, 128), (False, True, False, False), (1008.0, 165.2, 128, 256.0),
     "NVIDIA Ada sm_89 reference; VK_KHR_cooperative_matrix, FP8 E4M3/E5M2, 100 KiB shmem/SM."),
    ("nvidia_blackwell", "nvidia", "sm_100", ("sm_100", "sm_120"), 0x10DE, "nvidia_proprietary", "VK_NV_cooperative_matrix2",
     (16, 16, 16), (_M16, _M32, _M64), (("f16", (_M16,)), ("bf16", (_M16,)), ("fp8", (_M32, _M16)), ("fp4", (_M64, _M32)), ("int8", (_M32,))),
     (32, 32, 32), 228, (65536, 64, 32, 256, 4, 255, 170), (False, True, True, True), (1792.0, 209.5, 128, 256.0),
     "NVIDIA Blackwell sm_100/sm_120 reference; VK_NV_cooperative_matrix2, FP8/FP4/MXFP4, 228 KiB shmem/SM."),
    ("amd_rdna3", _RDNA3.vendor, "gfx11", ("gfx11",), _RDNA3.vulkan_vendor_id, _RDNA3.driver_backend, "VK_KHR_cooperative_matrix",
     (_RDNA3.coopmat_m, _RDNA3.coopmat_n, _RDNA3.coopmat_k), (_M16,), (("f16", (_M16,)), ("bf16", (_M16,)), ("int8", (_M16,))),
     (_RDNA3.warp_size, _RDNA3.min_subgroup_size, _RDNA3.max_subgroup_size), 64,
     (_RDNA3.regs_per_sm, _RDNA3.max_warps_per_sm, _RDNA3.max_blocks_per_sm, _RDNA3.reg_alloc_granularity, _RDNA3.warp_alloc_granularity, _RDNA3.max_regs_per_thread, _RDNA3.sm_count),
     (_RDNA3.fp16_dot2, False, False, False), (_RDNA3.peak_bw_gbs, _RDNA3.peak_fp16_tflops, _RDNA3.cache_line_bytes, _RDNA3.vram_guard_mib),
     "AMD RDNA3 gfx11 WMMA 16x16x16 F16/BF16/INT8 wave32, 64 KiB LDS (no native FP8/FP4)."),
    ("amd_rdna4", "amd", "gfx12", ("gfx12",), 0x1002, "radv", "VK_KHR_cooperative_matrix",
     (16, 16, 16), (_M16,), (("f16", (_M16,)), ("bf16", (_M16,)), ("fp8", (_M16,)), ("int8", (_M16,))),
     (32, 32, 64), 64, (98304, 32, 16, 256, 2, 256, 64), (True, True, False, False), (640.0, 97.0, 128, 0.0),
     "AMD RDNA4 gfx12 WMMA 16x16x16 F16/BF16/FP8/INT8 wave32, 64 KiB LDS (no native FP4)."),
    ("intel_xe2", "intel", "BMG", ("BMG", "LNL"), 0x8086, "anv", "VK_KHR_cooperative_matrix",
     (8, 16, 16), (_M8, _M16), (("f16", (_M8, _M16)), ("bf16", (_M8, _M16)), ("int8", (_M8, _M16))),
     (16, 16, 32), 128, (65536, 64, 16, 128, 1, 256, 160), (False, False, False, False), (456.0, 116.0, 64, 0.0),
     "Intel Xe2 BMG/LNL XMX 8x16x16 / 16x16x16 F16/BF16/INT8 subgroup16, 128 KiB SLM (no native FP8/FP4)."),
)

def _build_vmp(row: Tuple[Any, ...]) -> Any:
    (name, vendor, arch, arches, vid, drv, ext, (cm, cn, ck), shapes, by_dt, (ws, min_sg, max_sg),
     shmem_kib, (rps, mwps, mbps, rg, wg, mrpt, smc), (dot2, fp8, fp4, mxfp4), (bw, tf, cl, vg), notes) = row
    r3 = name == "amd_rdna3"
    return VendorMatrixProfile(
        name, vendor, arch, arches, vid, drv, ext, _RDNA3.coopmat_support if r3 else True,
        _RDNA3.coopmat_int_support if r3 else True, cm, cn, ck, shapes, by_dt, ws, min_sg, max_sg,
        _RDNA3.max_workgroup_size if r3 else 1024, 2, 16, shmem_kib * 1024, _RDNA3.shmem_banks if r3 else 32,
        _RDNA3.shmem_bank_width_bytes if r3 else 4, _RDNA3.broadcast_tg_sram if r3 else False,
        rps, mwps, mbps, rg, wg, mrpt, smc, _RDNA3.int_dot_product if r3 else True, dot2,
        _RDNA3.fp16_support if r3 else True, True, fp8, fp8, fp8, fp4, mxfp4, bw, tf, cl, vg, notes,
    )

VENDOR_MATRIX_PROFILES: Dict[str, Any] = {r[0]: _build_vmp(r) for r in _VMP_TABLE}
_METAL_BLOCK_MSG = "Metal backend profile does not expose Vulkan cooperative-matrix genomes"
FALSIFIED_NON_COOPMAT_PROFILES: Dict[str, str] = {
    "amd_rdna2": "AMD RDNA2 lacks VK_KHR_cooperative_matrix hardware WMMA support",
    "intel_uhd_gen9": "Intel UHD Gen9 lacks VK_KHR_cooperative_matrix XMX hardware support",
    "cpu_avx2_neon": "CPU AVX2/NEON SIMD profile is not a cooperative-matrix GPU backend",
    **{k: _METAL_BLOCK_MSG for k in ("apple_a17_pro_metal", "apple_a18_pro_metal", "apple_m1_metal", "apple_m4_metal")},
}

def list_vendor_matrix_profiles() -> List[str]:
    return sorted(VENDOR_MATRIX_PROFILES)

def get_vendor_matrix_profile(profile_id: str) -> Any:
    pid = _strict_str(profile_id, "profile_id")
    if pid in FALSIFIED_NON_COOPMAT_PROFILES:
        raise VendorMatrixProfileError(f"Falsified regime: {pid!r} is blocked from matrix-core profiles: {FALSIFIED_NON_COOPMAT_PROFILES[pid]}")
    if pid not in VENDOR_MATRIX_PROFILES:
        raise VendorMatrixProfileError(f"Unknown vendor matrix profile {pid!r}; expected one of: {', '.join(list_vendor_matrix_profiles())}")
    return VENDOR_MATRIX_PROFILES[pid]

def _resolve_profile_arg(profile: Union[Any, DeviceProfile, str]) -> Tuple[Optional[Any], Optional[DeviceProfile], str]:
    if isinstance(profile, VendorMatrixProfile):
        return (profile, None, profile.name)
    if isinstance(profile, DeviceProfile):
        return (VENDOR_MATRIX_PROFILES[profile.name], profile, profile.name) if (profile.coopmat_support and profile.name in VENDOR_MATRIX_PROFILES) else (None, profile, profile.name)
    pid = _strict_str(profile, "profile")
    if pid in FALSIFIED_NON_COOPMAT_PROFILES:
        return (None, DEVICE_PROFILES.get(pid), pid)
    if pid in VENDOR_MATRIX_PROFILES:
        return (VENDOR_MATRIX_PROFILES[pid], None, pid)
    if pid in DEVICE_PROFILES and not DEVICE_PROFILES[pid].coopmat_support:
        return (None, DEVICE_PROFILES[pid], pid)
    raise VendorMatrixProfileError(f"Unknown vendor matrix profile {pid!r}; expected one of: {', '.join(list_vendor_matrix_profiles())}")

class _TileGenomeMethods:
    def __post_init__(self) -> None:
        pid, q = _strict_str(self.profile_id, "profile_id"), normalize_quant(self.quant)  # type: ignore[attr-defined]
        spec = MATRIX_QUANT_SPECS[q]
        for fn in ("bm", "bn", "bk", "wm", "wn", "mma_m", "mma_n", "mma_k", "n_warps"):
            object.__setattr__(self, fn, _strict_int(getattr(self, fn), fn))
        object.__setattr__(self, "num_stages", _strict_int(self.num_stages, "num_stages", min_value=1, max_value=_MAX_STAGE_DEPTH))  # type: ignore[attr-defined]
        object.__setattr__(self, "stage_bytes", _strict_int(self.stage_bytes, "stage_bytes", min_value=0))  # type: ignore[attr-defined]
        _elem_bits_from_bytes(self.elem_bytes, spec.elem_bits)  # type: ignore[attr-defined]
        acc = _strict_str(self.acc_dtype, "acc_dtype")  # type: ignore[attr-defined]
        if acc not in _VALID_ACC_DTYPES:
            raise VendorMatrixProfileError(f"acc_dtype must be one of {_VALID_ACC_DTYPES}, got {acc!r}")
        for k, v in (("profile_id", pid), ("quant", q), ("elem_bytes", spec.elem_bytes), ("acc_dtype", acc)):
            object.__setattr__(self, k, v)
    def elem_bits(self) -> int:
        return MATRIX_QUANT_SPECS[self.quant].elem_bits  # type: ignore[attr-defined]
    def total_shmem_bytes(self) -> int:
        return _ab_bytes_exact(self.bm, self.bn, self.bk, self.elem_bits()) + self.stage_bytes  # type: ignore[attr-defined]
    def canonical_dict(self) -> Dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]
    def genome_id(self) -> str:
        return hashlib.sha256(_strict_json_dumps(self.canonical_dict()).encode("ascii")).hexdigest()[:16]
    def to_dict(self) -> Dict[str, Any]:
        return {**self.canonical_dict(), "genome_id": self.genome_id(), "shmem_bytes": self.total_shmem_bytes()}
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Any:
        if not isinstance(data, Mapping):
            raise VendorMatrixProfileError(f"genome must be a mapping, got {type(data).__name__}")
        if any(type(k) is not str or _has_control_chars(k) for k in data):
            raise VendorMatrixProfileError("genome keys must be control-char-free strings")
        if unknown := sorted(set(data) - _VALID_GENOME_KEYS):
            raise VendorMatrixProfileError(f"Unknown genome fields: {', '.join(unknown)}")
        if missing := [k for k in _REQUIRED_GENOME_KEYS if k not in data]:
            raise VendorMatrixProfileError(f"Missing required genome fields: {', '.join(missing)}")
        q = normalize_quant(data["quant"])
        return cls(
            quant=q, num_stages=data.get("num_stages", 2), stage_bytes=data.get("stage_bytes", 0),
            elem_bytes=data.get("elem_bytes", MATRIX_QUANT_SPECS[q].elem_bytes), acc_dtype=data.get("acc_dtype", "f32"),
            **{k: data[k] for k in _REQUIRED_GENOME_KEYS if k != "quant"},
        )

TileGenome = make_dataclass(
    "TileGenome",
    [("profile_id", str), ("quant", str), ("bm", int), ("bn", int), ("bk", int), ("wm", int), ("wn", int),
     ("mma_m", int), ("mma_n", int), ("mma_k", int), ("n_warps", int), ("num_stages", int, 2),
     ("stage_bytes", int, 0), ("elem_bytes", float, 2.0), ("acc_dtype", str, "f32")],
    bases=(_TileGenomeMethods,), frozen=True,
)

def estimate_regs_per_thread(genome: Any, warp_size: int) -> int:
    spec = MATRIX_QUANT_SPECS[genome.quant]
    acc_regs = _ceil_div(genome.wm * genome.wn * (2 if genome.acc_dtype == "f16" else 4), 4 * warp_size)
    frag_regs = max(2, _ceil_div(genome.wm * genome.mma_k * spec.elem_bits, 32 * warp_size) + _ceil_div(genome.mma_k * genome.wn * spec.elem_bits, 32 * warp_size))
    return acc_regs + frag_regs + (28 if spec.stages_as_f16 else 20)

def compute_operational_intensity(genome: Any) -> float:
    return (2.0 * genome.bm * genome.bn * genome.bk) / max(1e-9, (genome.bm + genome.bn) * genome.bk * MATRIX_QUANT_SPECS[genome.quant].global_elem_bytes)

def _rank_score(oi: float, occ: float, tf: float, bw: float, mult: float) -> float:
    ridge = (tf * mult * 1000.0) / max(1e-6, bw)
    return 0.65 * (oi / (oi + ridge)) + 0.35 * occ

def _round_metrics_dict(obj: Any, extra: Dict[str, Any]) -> Dict[str, Any]:
    out = {**asdict(obj), **extra}
    for k in ("occupancy", "operational_intensity", "score"):
        out[k] = round(out[k], 6)
    return out

TileValidationResult = make_dataclass(
    "TileValidationResult",
    [("valid", bool), ("profile_id", str), ("quant", str), ("reasons", Tuple[str, ...]), ("shmem_bytes", int),
     ("shmem_limit", int), ("est_regs_per_thread", int), ("max_regs_per_thread", int), ("occupancy", float),
     ("active_warps_per_sm", int), ("max_warps_per_sm", int), ("limiting_factor", str),
     ("operational_intensity", float), ("score", float), ("genome_id", str)],
    namespace={"to_dict": lambda self: _round_metrics_dict(self, {"schema": SCHEMA, "reasons": list(self.reasons)})},
    frozen=True,
)
RankedTileGenome = make_dataclass(
    "RankedTileGenome",
    [("rank", int), ("genome", Any), ("shmem_bytes", int), ("shmem_limit", int), ("est_regs_per_thread", int),
     ("occupancy", float), ("active_warps_per_sm", int), ("max_warps_per_sm", int), ("limiting_factor", str),
     ("operational_intensity", float), ("score", float)],
    namespace={"to_dict": lambda self: _round_metrics_dict(self, {"genome": self.genome.to_dict()})},
    frozen=True,
)

def _resolve_shmem_limit(hw_limit: int, max_shmem_bytes: Optional[int]) -> int:
    if max_shmem_bytes is None:
        return hw_limit
    cap = _strict_int(max_shmem_bytes, "max_shmem_bytes")
    if cap > hw_limit:
        raise VendorMatrixProfileError(f"max_shmem_bytes ({cap}) exceeds hardware limit ({hw_limit})")
    return cap

def _infeasible(pid: str, g: Any, reason: str, dp: Optional[DeviceProfile], shmem: int, oi: float, gid: str) -> Any:
    return TileValidationResult(False, pid, g.quant, (reason,), shmem, dp.max_shmem_bytes if dp else 0, 0, dp.max_regs_per_thread if dp else 0, 0.0, 0, dp.max_warps_per_sm if dp else 0, "infeasible", oi, 0.0, gid)

def validate_tile_genome(profile: Union[Any, DeviceProfile, str], genome: Union[Any, Mapping[str, Any]], *, max_shmem_bytes: Optional[int] = None) -> Any:
    vp, dp, pid = _resolve_profile_arg(profile)
    g = genome if isinstance(genome, TileGenome) else (TileGenome.from_dict(genome) if isinstance(genome, Mapping) else None)
    if g is None:
        raise VendorMatrixProfileError(f"genome must be a TileGenome or mapping, got {type(genome).__name__}")
    spec, total_shmem, oi, gid = MATRIX_QUANT_SPECS[g.quant], g.total_shmem_bytes(), compute_operational_intensity(g), g.genome_id()

    if vp is None:
        if pid in FALSIFIED_NON_COOPMAT_PROFILES:
            return _infeasible(pid, g, f"Falsified regime: {pid!r} blocked from matrix-core genomes: {FALSIFIED_NON_COOPMAT_PROFILES[pid]}", dp, total_shmem, oi, gid)
        if dp is None:
            raise VendorMatrixProfileError("internal: device profile unresolved")
        if not dp.coopmat_support:
            return _infeasible(dp.name, g, f"Falsified regime: device {dp.name!r} ({dp.arch}) lacks cooperative-matrix support", dp, total_shmem, oi, gid)

    target = vp if vp is not None else dp
    if target is None:
        raise VendorMatrixProfileError("internal: target profile unresolved")
    shmem_limit = _resolve_shmem_limit(target.max_shmem_bytes, max_shmem_bytes)
    shape, block_size, est_regs = (g.mma_m, g.mma_n, g.mma_k), g.n_warps * target.warp_size, estimate_regs_per_thread(g, target.warp_size)
    reasons: List[str] = []

    if vp is not None:
        ok_q, q_msg = vp.supports_quant(g.quant)
        if not ok_q:
            reasons.append(q_msg)
        allowed = tuple(s.as_tuple() for s in vp.mma_shapes_for_quant(g.quant))
        if ok_q and shape not in allowed:
            reasons.append(f"MMA shape {shape} unsupported for {g.quant!r} on {vp.name!r}; allowed: {allowed}")
    else:
        if dp is None:
            raise VendorMatrixProfileError("internal: device profile unresolved")
        reasons.extend(m for c, m in (
            (spec.requires_fp8, f"Profile {dp.name!r} ({dp.arch}) does not advertise native FP8 support"),
            (spec.requires_fp4 or spec.requires_mxfp4, f"Profile {dp.name!r} ({dp.arch}) does not advertise native FP4/MXFP4 support"),
            (spec.requires_int and not dp.coopmat_int_support, f"Profile {dp.name!r} ({dp.arch}) lacks INT8 cooperative-matrix support"),
            (shape != (dp.coopmat_m, dp.coopmat_n, dp.coopmat_k), f"MMA shape {shape} unsupported on {dp.name!r} (expected {(dp.coopmat_m, dp.coopmat_n, dp.coopmat_k)})"),
            (dp.is_agx and g.quant == "bf16" and g.bm == 128 and g.bn == 128, "AGX falsified regime: BF16 128x128 spills GPRs"),
            (dp.is_agx and g.bm == 128 and g.bn == 128 and g.n_warps == 4, "AGX falsified regime: 4-warp 128x128 spills GPRs"),
            (dp.is_agx and g.bm == 128 and g.bn == 32 and g.n_warps == 4, "AGX falsified regime: 4-warp 128x32 regressed 55%"),
            (dp.is_agx and g.mma_k == 16, "AGX falsified regime: 16x16x16 coopmat lost to native 8x8x8 0x6f tile"),
        ) if c)

    tile_div = g.bm % g.wm == 0 and g.bn % g.wn == 0
    reasons.extend(m for c, m in (
        (g.profile_id != target.name, f"genome.profile_id {g.profile_id!r} != target profile {target.name!r}"),
        (g.bm % g.mma_m != 0, f"bm ({g.bm}) not divisible by mma_m ({g.mma_m})"),
        (g.bn % g.mma_n != 0, f"bn ({g.bn}) not divisible by mma_n ({g.mma_n})"),
        (g.bk % g.mma_k != 0, f"bk ({g.bk}) not divisible by mma_k ({g.mma_k})"),
        (vp is not None and not (vp.min_warps <= g.n_warps <= vp.max_warps), f"n_warps ({g.n_warps}) outside range for {target.name!r}"),
        (block_size > target.max_workgroup_size, f"block_size ({block_size}) exceeds max_workgroup_size ({target.max_workgroup_size})"),
        (not tile_div, f"tile ({g.bm}x{g.bn}) not divisible by warp tile ({g.wm}x{g.wn})"),
        (tile_div and (g.bm // g.wm) * (g.bn // g.wn) != g.n_warps, f"warp grid != n_warps ({g.n_warps})"),
        (g.wm % g.mma_m != 0 or g.wn % g.mma_n != 0, f"warp tile ({g.wm}x{g.wn}) not divisible by MMA ({g.mma_m}x{g.mma_n})"),
        (total_shmem > shmem_limit, f"total shmem_bytes ({total_shmem}) exceeds shmem_limit ({shmem_limit})"),
        (est_regs > target.max_regs_per_thread, f"estimated regs/thread ({est_regs}) exceeds max_regs_per_thread ({target.max_regs_per_thread})"),
    ) if c)

    occ = compute_occupancy(vp.to_device_profile() if vp is not None else dp, block_size, est_regs, total_shmem, warp_size=target.warp_size)  # type: ignore[arg-type]
    if occ.active_warps_per_sm <= 0:
        reasons.append("occupancy is zero (infeasible launch configuration)")
    score = 0.0 if reasons else _rank_score(oi, occ.occupancy, target.peak_fp16_tflops, target.peak_bw_gbs, spec.throughput_mult)
    return TileValidationResult(not reasons, target.name, g.quant, tuple(reasons), total_shmem, shmem_limit, est_regs, target.max_regs_per_thread, occ.occupancy, occ.active_warps_per_sm, occ.max_warps_per_sm, occ.limiting_factor, oi, score, gid)

def generate_valid_tile_genomes(
    profile_id: str, quant: str, *, max_shmem_bytes: Optional[int] = None, acc_dtype: str = "f32", limit: Optional[int] = None,
) -> List[Any]:
    vp, q = get_vendor_matrix_profile(profile_id), normalize_quant(quant)
    spec = MATRIX_QUANT_SPECS[q]
    ok_q, q_msg = vp.supports_quant(q)
    if not ok_q:
        raise VendorMatrixProfileError(q_msg)
    if (acc := _strict_str(acc_dtype, "acc_dtype")) not in _VALID_ACC_DTYPES:
        raise VendorMatrixProfileError(f"acc_dtype must be one of {_VALID_ACC_DTYPES}, got {acc!r}")
    shmem_limit = _resolve_shmem_limit(vp.max_shmem_bytes, max_shmem_bytes)
    cap = _strict_int(limit, "limit", min_value=1, max_value=10000) if limit is not None else None
    warps_valid = [w for w in (2, 4, 8, 16) if vp.min_warps <= w <= vp.max_warps and w * vp.warp_size <= vp.max_workgroup_size]
    ranked_rows: List[Tuple[Tuple[Any, ...], Any]] = []
    seen_ids: set[str] = set()

    for mma, bm, bn, bk in itertools.product(vp.mma_shapes_for_quant(q), (16, 32, 64, 128, 256), (16, 32, 64, 128, 256), (16, 32, 64, 128)):
        if bm % mma.m or bn % mma.n or bk % mma.k:
            continue
        ab_b = _ab_bytes_exact(bm, bn, bk, spec.elem_bits)
        for nw, wr in itertools.product(warps_valid, (1, 2, 4, 8, 16)):
            if nw % wr or bm % wr or bn % (nw // wr):
                continue
            wm, wn = bm // wr, bn // (nw // wr)
            if wm > 128 or wn > 128 or wm % mma.m or wn % mma.n:
                continue
            for st in (2, 1):
                sb = _default_stage_bytes(spec, bm, bn, bk, st)
                if ab_b + sb > shmem_limit:
                    continue
                g = TileGenome(vp.name, q, bm, bn, bk, wm, wn, mma.m, mma.n, mma.k, nw, st, sb, spec.elem_bytes, acc)
                gid = g.genome_id()
                if gid in seen_ids or not (res := validate_tile_genome(vp, g, max_shmem_bytes=shmem_limit)).valid:
                    continue
                seen_ids.add(gid)
                key = (-round(res.score, 12), -round(res.operational_intensity, 12), -round(res.occupancy, 12), res.shmem_bytes, res.est_regs_per_thread, -bm, -bn, -bk, -st, nw, wm, wn, mma.m, mma.n, mma.k, gid)
                ranked_rows.append((key, RankedTileGenome(0, g, res.shmem_bytes, res.shmem_limit, res.est_regs_per_thread, res.occupancy, res.active_warps_per_sm, res.max_warps_per_sm, res.limiting_factor, res.operational_intensity, res.score)))

    ranked_rows.sort(key=lambda item: item[0])
    return [replace(row, rank=idx) for idx, (_, row) in enumerate(ranked_rows[:cap], start=1)]

# --- KE-05 Autotune DB Seeder & Live ABBA Runner (QT-07 -> KE-05) ---------------

_PROFILE_ALIASES: Dict[str, str] = {
    "agx_0x6f": "apple_agx_m1", "apple_agx_0x6f": "apple_agx_m1", "agx": "apple_agx_m1", "m1_0x6f": "apple_agx_m1",
    "rdna2": "amd_rdna2", "rdna3": "amd_rdna3", "rdna4": "amd_rdna4",
    "turing": "nvidia_turing", "ada": "nvidia_ada", "blackwell": "nvidia_blackwell", "xe2": "intel_xe2",
}
_SEED_DEFAULTS: Dict[str, Tuple[str, str]] = {
    "apple_agx_m1": ("27.0.0", "0x0000006f"), "amd_rdna2": ("24.2.0", "0x73df"),
    "amd_rdna3": ("24.2.0", "0x744c"), "amd_rdna4": ("25.0.0", "0x7550"),
    "nvidia_turing": ("550.120", "0x1f15"), "nvidia_ada": ("560.35", "0x2684"),
    "nvidia_blackwell": ("570.86", "0x2b85"), "intel_xe2": ("25.0.0", "0xe20b"),
}
_TEST_BACKEND_OPS_US_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*us/run")
_LLAMA_BENCH_TABLE_RE = re.compile(r"\|\s*[^|]*?(?:pp|tg)\s*[0-9]+\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\+/-|\u00b1)")

def _make_seed_candidate(*, gpu_vendor: str, device_id: str, driver_version: str, op: str, quant: str, kv_type: str, m: int, n: int, k: int, config: Dict[str, Any], notes: str) -> Dict[str, Any]:
    key = {
        "gpu_vendor": _strict_str(gpu_vendor, "gpu_vendor"), "device_id": _strict_str(device_id, "device_id"),
        "driver_version": _strict_str(driver_version, "driver_version"), "op": _strict_str(op, "op"),
        "quant": _strict_str(quant, "quant"), "kv_type": _strict_str(kv_type, "kv_type"),
        "m": _strict_int(m, "m"), "n": _strict_int(n, "n"), "k": _strict_int(k, "k"),
    }
    return {
        "schema": AUTOTUNE_DB_SCHEMA, "status": "CANDIDATE_UNVERIFIED", "verdict": "INCONCLUSIVE",
        "candidate_id": hashlib.sha256(_strict_json_dumps({"key": key, "config": config}).encode("ascii")).hexdigest()[:16],
        "key": key, "config": config, "notes": notes,
    }

def _seed_cfg(pid: str, bm: int, bn: int, bk: int, wm: int, wn: int, nw: int, st: int, pipe: str, env: Dict[str, str], *, coopmat: bool = True, mma: Optional[Tuple[int, int, int]] = None) -> Dict[str, Any]:
    return {
        "profile_id": pid, "tile_bm": bm, "tile_bn": bn, "tile_bk": bk, "wm": wm, "wn": wn,
        "n_warps": nw, "num_stages": st, "split_k": 1, "coopmat": coopmat, "pipeline_name": pipe, "env_overrides": env,
        **({"mma_m": mma[0], "mma_n": mma[1], "mma_k": mma[2]} if mma is not None else {}),
    }

_AGX_0X6F_ROWS: Tuple[Tuple[Any, ...], ...] = (
    ("moe", 128, 16, 32, 16, 16, 8, "mul_mat_id_s_128x16_bk32", {"GGML_VK_AGX_ID_S_128X16": "1"}, "AGX 0x6f 8-warp 128x16 BK=32 s_warptile_mmqid (13 KiB shmem, 2 WGs/core)"),
    ("moe", 128, 32, 32, 16, 32, 8, "mul_mat_id_m_128x32_bk32", {"GGML_VK_AGX_ID_BK": "32"}, "AGX 0x6f 8-warp 128x32 BK=32 m_warptile_mmqid (10.1 KiB shmem)"),
    ("moe", 128, 64, 32, 16, 64, 8, "mul_mat_id_l_128x64_bk32", {"GGML_VK_AGX_ID_BK": "32"}, "AGX 0x6f 8-warp 128x64 BK=32 l_warptile_mmqid (12.25 KiB shmem)"),
    ("dense", 64, 64, 64, 32, 32, 4, "mul_mm_m_64x64_bk64", {"HK_ENABLE_COOPMAT": "1"}, "AGX 0x6f 4-warp 64x64 BK=64 m_warptile (16.0 KiB shmem)"),
    ("dense_nobf16", 128, 128, 64, 32, 32, 16, "mul_mm_l_128x128_bk64", {"HK_ENABLE_COOPMAT": "1"}, "AGX 0x6f 16-warp 128x128 BK=64 l_warptile (32.0 KiB exact f16acc)"),
)

def _agx_0x6f_seed_configs(*, quant: str, op: str, include_agx_moe_id: bool) -> List[Tuple[str, Dict[str, Any], str]]:
    is_moe = op in ("mul_mat_id", "mul_mm_id", "mul_mmq_id")
    moe_op = op if is_moe else "mul_mm_id"
    return [
        (moe_op if kind == "moe" else op, _seed_cfg("apple_agx_m1", bm, bn, bk, wm, wn, nw, 1, pipe, dict(env), mma=(8, 8, 8)), note)
        for kind, bm, bn, bk, wm, wn, nw, pipe, env, note in _AGX_0X6F_ROWS
        if (kind == "moe" and (include_agx_moe_id or is_moe)) or (kind == "dense" and not is_moe) or (kind == "dense_nobf16" and not is_moe and quant.lower() != "bf16")
    ]

def _resolve_seed_profile_id(dp_arg: Union[Any, DeviceProfile, str]) -> Tuple[str, str, Optional[Any], Optional[DeviceProfile]]:
    if isinstance(dp_arg, VendorMatrixProfile):
        return (dp_arg.name, dp_arg.vendor, dp_arg, None)
    if isinstance(dp_arg, DeviceProfile):
        c = _PROFILE_ALIASES.get(dp_arg.name, dp_arg.name)
        return (c, dp_arg.vendor, VENDOR_MATRIX_PROFILES.get(c), dp_arg)
    raw = _strict_str(dp_arg, "device_profile")
    c = _PROFILE_ALIASES.get(raw, raw)
    if c in VENDOR_MATRIX_PROFILES:
        return (c, VENDOR_MATRIX_PROFILES[c].vendor, VENDOR_MATRIX_PROFILES[c], None)
    if c in DEVICE_PROFILES and c in _SEED_DEFAULTS:
        return (c, DEVICE_PROFILES[c].vendor, None, DEVICE_PROFILES[c])
    raise VendorMatrixProfileError(f"Unsupported autotune seed profile {raw!r}; expected one of: {', '.join(sorted(_SEED_DEFAULTS))}")

def emit_autotune_seed_entries(
    device_profile: Union[Any, DeviceProfile, str], *, op: str = "mul_mm_cm1", quant: str = "q4_K",
    kv_type: str = "none", m: int = 4096, n: int = 512, k: int = 14336, driver_version: Optional[str] = None,
    device_id: Optional[str] = None, max_candidates: int = 6, include_agx_moe_id: bool = True,
) -> List[Dict[str, Any]]:
    pid, vendor, vp, dp = _resolve_seed_profile_id(device_profile)
    op_s, q_s, kv_s = _strict_str(op, "op"), normalize_quant(quant), _strict_str(kv_type, "kv_type")
    m_i, n_i, k_i, cap = _strict_int(m, "m"), _strict_int(n, "n"), _strict_int(k, "k"), _strict_int(max_candidates, "max_candidates", min_value=1, max_value=64)
    def_drv, def_dev = _SEED_DEFAULTS.get(pid, ("unknown", pid))
    drv = _strict_str(driver_version, "driver_version") if driver_version is not None else def_drv
    dev_id = _strict_str(device_id, "device_id") if device_id is not None else def_dev
    rows: List[Tuple[str, Dict[str, Any], str]] = []
    if pid == "apple_agx_m1":
        rows = _agx_0x6f_seed_configs(quant=q_s, op=op_s, include_agx_moe_id=include_agx_moe_id)
    elif pid == "amd_rdna2":
        nc = {"GGML_VK_DISABLE_COOPMAT": "1"}
        rows = [
            ("mul_mat_vec" if op_s == "mul_mm_cm1" else op_s, _seed_cfg("amd_rdna2", 64, 32, 32, 32, 16, 4, 1, "mul_mat_vec_rdna2_dot2", dict(nc), coopmat=False), "AMD RDNA2 non-coopmat fp16:dot2 MMVQ candidate (scalar/wave32)"),
            ("mul_mm", _seed_cfg("amd_rdna2", 128, 64, 32, 32, 32, 8, 1, "mul_mm_rdna2_128x64_bk32", dict(nc), coopmat=False), "AMD RDNA2 non-coopmat 8-wave 128x64 BK=32 scalar GEMM candidate"),
        ]
    elif pid == "nvidia_turing" and vp is None:
        tdp, qspec = dp if dp is not None else DEVICE_PROFILES["nvidia_turing"], MATRIX_QUANT_SPECS[q_s]
        mma = (tdp.coopmat_m, tdp.coopmat_n, tdp.coopmat_k)
        for bm, bn, bk, wm, wn, nw, st in ((128, 128, 32, 64, 32, 8, 2), (128, 64, 32, 64, 32, 4, 2), (64, 64, 32, 32, 32, 4, 2)):
            vr = validate_tile_genome(tdp, TileGenome(tdp.name, q_s, bm, bn, bk, wm, wn, *mma, nw, st, _default_stage_bytes(qspec, bm, bn, bk, st), qspec.elem_bytes, "f32"))
            if vr.valid:
                rows.append((op_s, _seed_cfg(tdp.name, bm, bn, bk, wm, wn, nw, st, f"mul_mm_turing_{bm}x{bn}_bk{bk}_w{nw}", {"GGML_VK_MOE_VEC_MAX_TPE": "2"}, mma=mma), f"NVIDIA Turing validated tile (occ={vr.occupancy:.3f}, shmem={vr.shmem_bytes}B)"))
    else:
        if vp is None:
            raise ValueError("Resolved vendor matrix profile is unexpectedly None")
        for row in generate_valid_tile_genomes(vp.name, q_s, limit=cap):
            g = row.genome
            rows.append((op_s, _seed_cfg(vp.name, g.bm, g.bn, g.bk, g.wm, g.wn, g.n_warps, g.num_stages, f"mul_mm_{vp.name}_{g.bm}x{g.bn}_bk{g.bk}_w{g.n_warps}", {}, mma=(g.mma_m, g.mma_n, g.mma_k)), f"{vp.name} ({vp.arch}) rank={row.rank} score={row.score:.4f} occ={row.occupancy:.3f}"))
    return [_make_seed_candidate(gpu_vendor=vendor, device_id=dev_id, driver_version=drv, op=eop, quant=q_s, kv_type=kv_s, m=m_i, n=n_i, k=k_i, config=cfg, notes=note) for eop, cfg, note in rows[:cap]]

def _pos_finite(v: Any) -> Optional[float]:
    return float(v) if type(v) in (int, float) and math.isfinite(float(v)) and float(v) > 0.0 else None

def parse_bench_timing_us(output: str) -> Tuple[float, Optional[float]]:
    if type(output) is not str:
        raise VendorMatrixProfileError("benchmark output must be a str")
    if m_tb := _TEST_BACKEND_OPS_US_RE.search(output):
        if (us := _pos_finite(float(m_tb.group(1)))) is None:
            raise VendorMatrixProfileError(f"invalid test-backend-ops timing: {m_tb.group(1)!r}")
        return us, None
    for line in output.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s, parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, VendorMatrixProfileError):
                continue
            if isinstance(obj, dict):
                ts = _pos_finite(obj.get("avg_ts"))
                if (ns := _pos_finite(obj.get("avg_ns"))) is not None:
                    return ns / 1000.0, ts
                if ts is not None:
                    return 1_000_000.0 / ts, ts
    if m_lb := _LLAMA_BENCH_TABLE_RE.search(output):
        if (ts := _pos_finite(float(m_lb.group(1)))) is None:
            raise VendorMatrixProfileError(f"invalid llama-bench throughput: {m_lb.group(1)!r}")
        return 1_000_000.0 / ts, ts
    raise VendorMatrixProfileError("could not parse timing from benchmark output")

def evaluate_abba_samples(baseline_samples: Sequence[float], candidate_samples: Sequence[float], *, min_speedup_pct: float = 2.0) -> Dict[str, Any]:
    if not baseline_samples or not candidate_samples:
        raise VendorMatrixProfileError("baseline_samples and candidate_samples must be non-empty")
    b_vals = [_strict_positive_float(x, "baseline_sample", max_value=1e12) for x in baseline_samples]
    c_vals = [_strict_positive_float(x, "candidate_sample", max_value=1e12) for x in candidate_samples]
    min_pct = _strict_positive_float(min_speedup_pct, "min_speedup_pct", max_value=100.0) if min_speedup_pct != 0 else 0.0
    b_med, c_med = float(statistics.median(b_vals)), float(statistics.median(c_vals))
    spd = (b_med - c_med) / b_med * 100.0
    b_sp, c_sp = (max(b_vals) - min(b_vals)) / b_med, (max(c_vals) - min(c_vals)) / c_med
    verdict = (
        ABBA_VERDICT_WIN if max(c_vals) < min(b_vals) and spd >= min_pct else
        "LOSS" if min(c_vals) > max(b_vals) and (-spd) >= min_pct else
        "NOISE" if max(b_sp, c_sp) > 0.10 else "INCONCLUSIVE"
    )
    return {"verdict": verdict, "baseline_us": b_med, "candidate_us": c_med, "speedup_pct": round(spd, 3), "baseline_spread": round(b_sp, 4), "candidate_spread": round(c_sp, 4)}

def run_abba_seed(
    candidates: Sequence[Mapping[str, Any]], *, bench_bin: Union[Path, str], db_path: Union[Path, str], commit: str,
    mode: str = "auto", reps: int = 1, min_speedup_pct: float = 2.0, timeout_s: float = 120.0, runner: Optional[Any] = None,
    recorded_at: Optional[str] = None, base_env: Optional[Mapping[str, str]] = None, model_path: Optional[str] = None, backend: str = "Vulkan0",
) -> Dict[str, Any]:
    bin_s, commit_s = _strict_str(str(bench_bin), "bench_bin"), _strict_str(commit, "commit")
    reps_i, timeout = _strict_int(reps, "reps", min_value=1, max_value=16), _strict_positive_float(timeout_s, "timeout_s", max_value=3600.0)
    if mode not in ("auto", "test-backend-ops", "llama-bench"):
        raise VendorMatrixProfileError(f"unknown mode {mode!r}")
    if runner is None and (not Path(bin_s).is_file() or not os.access(bin_s, os.X_OK)):
        raise VendorMatrixProfileError(f"benchmark binary missing or not executable: {bin_s}")
    rmode = ("llama-bench" if "llama-bench" in Path(bin_s).name.lower() else "test-backend-ops") if mode == "auto" else mode
    if rmode == "llama-bench" and not model_path:
        raise VendorMatrixProfileError("model_path is required when running llama-bench ABBA seeding")

    run_fn, db, promoted, rejected, results = subprocess.run if runner is None else runner, ShapeSpecializedAutotuneDB(Path(db_path)), 0, 0, []
    for cand in candidates:
        key, cfg = cand["key"], cand["config"]
        overrides = dict(cfg.get("env_overrides") or {})
        cmd = (
            [bin_s, "perf", "-b", backend, "-o", "MUL_MAT_ID" if "id" in key["op"].lower() else "MUL_MAT",
             "-p", f"type_a={key['quant']},type_b=f32,m={key['m']},n={key['n']},k={key['k']}"]
            if rmode == "test-backend-ops" else [bin_s, "-m", str(model_path), "-p", str(key["n"]), "-n", "0", "-o", "jsonl"]
        )
        b_env = dict(os.environ if base_env is None else base_env)
        c_env = {**b_env, **{str(ek): str(ev) for ek, ev in overrides.items()}}
        if "GGML_VK_AGX_ID_S_128X16" in overrides:
            b_env["GGML_VK_AGX_ID_S_128X16"] = "0"

        b_us, c_us, b_ts, c_ts, digests, failed = [], [], [], [], [], None
        for phase, env in [("A", b_env), ("B", c_env), ("B", c_env), ("A", b_env)] * reps_i:
            proc = run_fn(cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False)
            out_t = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            digests.append(hashlib.sha256(out_t.encode("utf-8", errors="replace")).hexdigest()[:16])
            if proc.returncode != 0:
                failed = f"phase {phase} exited with rc={proc.returncode}"
                break
            try:
                us, ts = parse_bench_timing_us(out_t)
            except VendorMatrixProfileError as exc:
                failed = f"phase {phase} parse error: {exc}"
                break
            (b_us if phase == "A" else c_us).append(us)
            if ts is not None:
                (b_ts if phase == "A" else c_ts).append(ts)

        if failed is not None:
            rejected += 1
            results.append({"candidate_id": cand.get("candidate_id", ""), "key": dict(key), "verdict": "INCONCLUSIVE", "db_action": "skipped", "reason": failed})
            continue
        ev = evaluate_abba_samples(b_us, c_us, min_speedup_pct=min_speedup_pct)
        rsha = hashlib.sha256(_strict_json_dumps({
            "schema": AUTOTUNE_DB_SCHEMA, "key": dict(key), "config": dict(cfg), "cmd": cmd, "mode": rmode,
            "baseline_samples_us": b_us, "candidate_samples_us": c_us, "sample_digests": digests,
            "verdict": ev["verdict"], "speedup_pct": ev["speedup_pct"], "commit": commit_s,
        }).encode("ascii")).hexdigest()
        if ev["verdict"] == ABBA_VERDICT_WIN:
            try:
                rec = db.record_seed_candidate(
                    cand, baseline_us=ev["baseline_us"], candidate_us=ev["candidate_us"], verdict=ev["verdict"],
                    receipt_sha256=rsha, commit=commit_s,
                    baseline_t_s=float(statistics.median(b_ts)) if b_ts else None,
                    candidate_t_s=float(statistics.median(c_ts)) if c_ts else None, recorded_at=recorded_at,
                )
                promoted += 1
                db_action = rec["action"]
            except AutotuneDBError as exc:
                rejected += 1
                db_action = f"rejected:{exc}"
        else:
            rejected += 1
            db_action = "skipped_non_win"
        results.append({
            "candidate_id": cand.get("candidate_id", ""), "key": dict(key), "verdict": ev["verdict"],
            "baseline_us": ev["baseline_us"], "candidate_us": ev["candidate_us"],
            "speedup_pct": ev["speedup_pct"], "receipt_sha256": rsha, "db_action": db_action,
        })
    if promoted > 0:
        db.save()
    return {"schema": AUTOTUNE_DB_SCHEMA, "mode": rmode, "db_path": str(db_path), "promoted_count": promoted, "rejected_count": rejected, "results": results}

# --- CLI (list | generate | validate | seed) ------------------------------------

def _load_genome_from_args(args: argparse.Namespace) -> Mapping[str, Any]:
    if args.genome is not None:
        raw = _strict_json_loads(args.genome, "genome JSON")
    else:
        p = Path(args.genome_file)
        if p.is_symlink() or not p.exists() or not p.is_file():
            raise VendorMatrixProfileError(f"Genome file missing, symlink, or not regular: {p}")
        if (sz := p.stat().st_size) > _MAX_GENOME_FILE_BYTES:
            raise VendorMatrixProfileError(f"Genome file exceeds {_MAX_GENOME_FILE_BYTES} bytes: {sz}")
        raw = _strict_json_loads(p.read_text(encoding="utf-8"), "genome JSON file")
    if not isinstance(raw, dict):
        raise VendorMatrixProfileError(f"genome JSON must be an object, got {type(raw).__name__}")
    return raw

def _cmd_list(args: argparse.Namespace) -> int:
    profiles = [VENDOR_MATRIX_PROFILES[k].to_dict() for k in list_vendor_matrix_profiles()]
    if args.json:
        payload: Dict[str, Any] = {"schema": SCHEMA, "count": len(profiles), "profiles": profiles}
        if args.include_falsified:
            payload["falsified_non_coopmat"] = dict(sorted(FALSIFIED_NON_COOPMAT_PROFILES.items()))
        print(_strict_json_dumps(payload, indent=2))
        return 0
    for p in profiles:
        print(f"{p['name']:18s} arch={p['arch']:8s} ext={p['coopmat_extension']} warp={p['warp_size']} shmem={p['max_shmem_bytes'] // 1024}KiB fp8={p['supports_fp8']} fp4={p['supports_fp4']} mxfp4={p['supports_mxfp4']}")
    if args.include_falsified:
        for fid, rsn in sorted(FALSIFIED_NON_COOPMAT_PROFILES.items()):
            print(f"[BLOCKED] {fid}: {rsn}")
    return 0

def _cmd_generate(args: argparse.Namespace) -> int:
    ms = _parse_cli_int(args.max_shmem_bytes, "max_shmem_bytes") if args.max_shmem_bytes is not None else None
    lim = _parse_cli_int(args.limit, "limit", min_value=1, max_value=10000) if args.limit is not None else None
    cands = generate_valid_tile_genomes(args.profile, args.quant, max_shmem_bytes=ms, acc_dtype=args.acc_dtype, limit=lim)
    if args.json:
        print(_strict_json_dumps({"schema": SCHEMA, "profile_id": args.profile, "quant": normalize_quant(args.quant), "count": len(cands), "candidates": [c.to_dict() for c in cands]}, indent=2))
    else:
        for c in cands:
            g = c.genome
            print(f"#{c.rank:02d} {g.bm}x{g.bn}x{g.bk} w={g.n_warps} ({g.wm}x{g.wn}) mma={g.mma_m}x{g.mma_n}x{g.mma_k} st={g.num_stages} shmem={c.shmem_bytes}B regs={c.est_regs_per_thread} occ={c.occupancy:.3f} oi={c.operational_intensity:.2f} score={c.score:.4f}")
    return 0

def _cmd_validate(args: argparse.Namespace) -> int:
    ms = _parse_cli_int(args.max_shmem_bytes, "max_shmem_bytes") if args.max_shmem_bytes is not None else None
    res = validate_tile_genome(args.profile, _load_genome_from_args(args), max_shmem_bytes=ms)
    if args.json:
        print(_strict_json_dumps(res.to_dict(), indent=2))
        if not res.valid:
            for r in res.reasons:
                print(f"ERROR: {r}", file=sys.stderr)
    else:
        print(f"{'VALID' if res.valid else 'INVALID'} profile={res.profile_id} quant={res.quant} shmem={res.shmem_bytes}/{res.shmem_limit}B regs={res.est_regs_per_thread}/{res.max_regs_per_thread} occ={res.occupancy:.3f} score={res.score:.4f}")
        for r in res.reasons:
            print(f"  - {r}", file=sys.stderr)
    return 0 if res.valid else 2

def _cmd_seed(args: argparse.Namespace) -> int:
    entries = emit_autotune_seed_entries(
        args.profile, op=args.op, quant=args.quant, kv_type=args.kv_type,
        m=_parse_cli_int(args.m, "m"), n=_parse_cli_int(args.n, "n"), k=_parse_cli_int(args.k, "k"),
        driver_version=args.driver_version, device_id=args.device_id,
        max_candidates=_parse_cli_int(args.max_candidates, "max_candidates", min_value=1, max_value=64),
    )
    if args.run_probe or args.seed_db:
        for flag, attr in (("--probe-bin", "probe_bin"), ("--db", "db"), ("--commit", "commit")):
            if not getattr(args, attr):
                raise VendorMatrixProfileError(f"{flag} is required when --run-probe or --seed-db is set")
        s = run_abba_seed(entries, bench_bin=args.probe_bin, db_path=args.db, commit=args.commit, model_path=args.model_path, backend=args.backend)
        print(_strict_json_dumps(s, indent=2) if args.json else f"ABBA seed complete: promoted={s['promoted_count']} rejected={s['rejected_count']} db={s['db_path']}")
    elif args.json:
        print(_strict_json_dumps({"schema": AUTOTUNE_DB_SCHEMA, "count": len(entries), "candidates": entries}, indent=2))
    else:
        for e in entries:
            c = e["config"]
            print(f"[{e['status']}] {e['key']['op']} {e['key']['quant']} {c['tile_bm']}x{c['tile_bn']}x{c['tile_bk']} w={c['n_warps']} id={e['candidate_id']}")
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m tools.sandrune.evolve.vendor_matrix_profiles", description="QT-07 vendor matrix-core device profiles and tile genomes")
    sub = parser.add_subparsers(dest="subcommand", required=True)
    specs = (
        ("list", _cmd_list, (("--include-falsified", {"action": "store_true"}),)),
        ("generate", _cmd_generate, (("--profile", {"required": True}), ("--quant", {"required": True}), ("--max-shmem-bytes", {"default": None}), ("--acc-dtype", {"default": "f32"}), ("--limit", {"default": None}))),
        ("validate", _cmd_validate, (("--profile", {"required": True}), ("--max-shmem-bytes", {"default": None}))),
        ("seed", _cmd_seed, (
            ("--profile", {"required": True}), ("--op", {"default": "mul_mm_cm1"}), ("--quant", {"default": "q4_K"}),
            ("--kv-type", {"default": "none"}), ("--m", {"default": "4096"}), ("--n", {"default": "512"}), ("--k", {"default": "14336"}),
            ("--driver-version", {"default": None}), ("--device-id", {"default": None}), ("--max-candidates", {"default": "6"}),
            ("--run-probe", {"action": "store_true"}), ("--seed-db", {"action": "store_true"}), ("--probe-bin", {"default": None}),
            ("--db", {"default": None}), ("--commit", {"default": None}), ("--model-path", {"default": None}), ("--backend", {"default": "Vulkan0"}),
        )),
    )
    for name, fn, opts in specs:
        sp = sub.add_parser(name)
        for flag, kw in opts:
            sp.add_argument(flag, **kw)
        if name == "validate":
            src = sp.add_mutually_exclusive_group(required=True)
            src.add_argument("--genome", default=None)
            src.add_argument("--genome-file", default=None)
        sp.add_argument("--json", action="store_true")
        sp.set_defaults(func=fn)
    return parser

def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        return int(args.func(args))
    except (VendorMatrixProfileError, ValueError, KeyError, TypeError, OverflowError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
