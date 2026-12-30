"""KE-13 multimodal, audio, and diffusion Vulkan kernel/tiling planner."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import select
import shutil
import signal
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.multimodal_planner_ke13.v1"
MODALITIES: tuple[str, ...] = ("vision_vit", "audio_whisper", "diffusion_unet_dit")
VALID_VENDORS: tuple[str, ...] = ("apple_agx", "nvidia", "amd", "intel")
VALID_MERGE_RATIOS: tuple[int, ...] = (1, 2, 4)
VALID_DTYPE_BYTES: tuple[int, ...] = (2, 4)
VALID_DROPIN_TARGETS: tuple[str, ...] = ("whisper.cpp", "stable-diffusion.cpp", "llama-mtmd")

HONEYKRISP_SHMEM_CAP_BYTES = 32768
MIN_SHMEM_BYTES = 16384
MAX_SPLIT_K = 16
MAX_TOKEN_DROP_RATIO = 0.75
BYTES_PER_GIB = 1024 * 1024 * 1024
FP16_BYTES, FP32_BYTES = 2, 4
WELFORD_SCRATCH_BYTES_PER_SUBGROUP = 16
MAX_DEVICE_VRAM_GIB, MAX_DEVICE_FP16_TFLOPS, MAX_DEVICE_MEM_BW_GBPS = 1e6, 1e5, 1e5
MAX_STRICT_INT = 2**31 - 1

_VENDOR_SUBGROUP_SIZE = {"apple_agx": 32, "nvidia": 32, "amd": 32, "intel": 16}
_VENDOR_WG_TARGET_SCALE = {"apple_agx": (16.0, 16, 256), "nvidia": (4.0, 32, 512), "amd": (5.0, 32, 512), "intel": (8.0, 16, 256)}
_CONV_TILE_CANDIDATES_COOPMAT = ((128, 64, 32), (64, 64, 32), (64, 32, 32), (32, 32, 16))
_CONV_TILE_CANDIDATES_SCALAR = ((64, 32, 16), (32, 32, 16), (32, 16, 16))
_DROPIN_SPECS: dict[str, dict[str, Any]] = dict(_pb.load_planner_catalog("multimodal_planner.dropin_specs"))

_DEVICE_FIELDS = frozenset({"name", "vendor", "vram_gib", "fp16_tflops", "mem_bw_gbps", "shmem_bytes", "has_coopmat"})
_VISION_FIELDS = frozenset({"width", "height", "patch_size", "tile_size", "max_tiles", "merge_ratio", "hidden_dim", "n_layers", "batch_images", "token_drop_ratio"})
_CONV_FIELDS = frozenset({"batch", "in_ch", "out_ch", "spatial_h", "spatial_w", "spatial_d", "kernel_h", "kernel_w", "kernel_d", "stride", "dtype_bytes"})
_GROUPNORM_FIELDS = frozenset({"batch", "channels", "num_groups", "spatial_elements"})


def _sanitize_error_line(msg: str) -> str:
    return " ".join("".join(ch if (0x20 <= ord(ch) < 0x7F) else " " for ch in msg).split())


def _strict_nonempty_str(val: Any, name: str) -> str:
    s = _pb.require_str(val, name)
    if not s.isascii():
        raise ValueError(f"{name} must be strictly ASCII")
    return s.strip()


def _strict_enum(val: Any, name: str, allowed: tuple[str, ...]) -> str:
    s = _pb.require_str(val, name)
    if not s.isascii():
        raise ValueError(f"{name} must be strictly ASCII")
    if s not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {val!r}")
    return s


def _strict_bool(val: Any, name: str) -> bool:
    return _pb.require_bool(val, name)


def _strict_int(val: Any, name: str, *, min_value: int = 1, max_value: int = MAX_STRICT_INT, allowed: tuple[int, ...] | None = None) -> int:
    iv = _pb.require_int(val, name, min_value=min_value, max_value=max_value)
    if allowed is not None and iv not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {iv}")
    return iv


def _strict_finite_float(val: Any, name: str) -> float:
    try:
        return _pb.require_finite_float(val, name)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc


def _strict_positive_float(val: Any, name: str) -> float:
    try:
        return _pb.require_finite_float(val, name, positive=True)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc


def _strict_range_float(val: Any, name: str, lo: float, hi: float) -> float:
    try:
        return _pb.require_finite_float(val, name, min_value=lo, max_value=hi)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc


def _safe_float(val: int | float, name: str) -> float:
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} is non-finite")
    return fval


def _effective_shmem_bytes(device: DeviceVulkanProfile) -> int:
    return min(device.shmem_bytes, HONEYKRISP_SHMEM_CAP_BYTES) if device.vendor == "apple_agx" else device.shmem_bytes


def _strict_parse_float(token: str) -> float:
    fval = float(token)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite JSON float rejected: {token}")
    return fval


def strict_json_loads(raw: str) -> Any:
    if type(raw) is not str:
        raise ValueError(f"JSON input must be a str, got {type(raw).__name__}")
    _pb.reject_control_chars(raw, "JSON input", allow_newline=True)
    if not raw.isascii():
        raise ValueError("JSON input must be strictly ASCII")
    _pb.check_json_nesting_depth(raw)
    try:
        return json.loads(raw, parse_constant=_pb.reject_json_constant, parse_float=_strict_parse_float, object_pairs_hook=_pb.reject_duplicate_json_keys)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid JSON input: {exc}") from exc


def strict_json_dumps(payload: Any, *, indent: int | None = 2) -> str:
    return _pb.dumps_strict_json(payload, indent=indent, sort_keys=True, ensure_ascii=True)


def _check_mapping_keys(data: Any, expected: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    keys = set(data.keys())
    unknown, missing = sorted(str(k) for k in (keys - expected)), sorted(expected - keys)
    if unknown:
        raise ValueError(f"{label} has unexpected field(s): {', '.join(unknown)}")
    if missing:
        raise ValueError(f"{label} missing required field(s): {', '.join(missing)}")
    return data


def _validate_device(d: Any) -> DeviceVulkanProfile:
    if not isinstance(d, DeviceVulkanProfile):
        raise ValueError(f"device must be a DeviceVulkanProfile, got {type(d).__name__}")
    _strict_nonempty_str(d.name, "device.name")
    _strict_enum(d.vendor, "device.vendor", VALID_VENDORS)
    for nm, val, hi in (("device.vram_gib", d.vram_gib, MAX_DEVICE_VRAM_GIB), ("device.fp16_tflops", d.fp16_tflops, MAX_DEVICE_FP16_TFLOPS), ("device.mem_bw_gbps", d.mem_bw_gbps, MAX_DEVICE_MEM_BW_GBPS)):
        _strict_range_float(_strict_positive_float(val, nm), nm, 0.0, hi)
    _strict_int(d.shmem_bytes, "device.shmem_bytes", min_value=MIN_SHMEM_BYTES)
    _strict_bool(d.has_coopmat, "device.has_coopmat")
    return d


def _validate_vision_req(r: Any) -> VisionTilingRequest:
    if not isinstance(r, VisionTilingRequest):
        raise ValueError(f"req must be a VisionTilingRequest, got {type(r).__name__}")
    for nm in ("width", "height", "patch_size", "max_tiles", "hidden_dim", "n_layers", "batch_images"):
        _strict_int(getattr(r, nm), nm, min_value=1)
    _strict_int(r.tile_size, "tile_size", min_value=r.patch_size)
    if r.tile_size % r.patch_size != 0:
        raise ValueError(f"tile_size ({r.tile_size}) must be a multiple of patch_size ({r.patch_size})")
    _strict_int(r.merge_ratio, "merge_ratio", min_value=1, allowed=VALID_MERGE_RATIOS)
    _strict_range_float(r.token_drop_ratio, "token_drop_ratio", 0.0, MAX_TOKEN_DROP_RATIO)
    return r


def _validate_conv_req(r: Any) -> ConvSplitKRequest:
    if not isinstance(r, ConvSplitKRequest):
        raise ValueError(f"req must be a ConvSplitKRequest, got {type(r).__name__}")
    for nm in ("batch", "in_ch", "out_ch", "spatial_h", "spatial_w", "spatial_d", "kernel_h", "kernel_w", "kernel_d", "stride"):
        _strict_int(getattr(r, nm), nm, min_value=1)
    _strict_int(r.dtype_bytes, "dtype_bytes", min_value=2, allowed=VALID_DTYPE_BYTES)
    return r


def _validate_groupnorm_req(r: Any) -> GroupNormRequest:
    if not isinstance(r, GroupNormRequest):
        raise ValueError(f"req must be a GroupNormRequest, got {type(r).__name__}")
    for nm in ("batch", "channels", "num_groups", "spatial_elements"):
        _strict_int(getattr(r, nm), nm, min_value=1)
    if r.channels % r.num_groups != 0:
        raise ValueError(f"channels ({r.channels}) must be divisible by num_groups ({r.num_groups})")
    return r


@dataclass(frozen=True)
class DeviceVulkanProfile:
    name: str
    vendor: str
    vram_gib: float
    fp16_tflops: float
    mem_bw_gbps: float
    shmem_bytes: int
    has_coopmat: bool

    def __post_init__(self) -> None:
        _validate_device(self)


@dataclass(frozen=True)
class VisionTilingRequest:
    width: int
    height: int
    patch_size: int
    tile_size: int
    max_tiles: int
    merge_ratio: int
    hidden_dim: int
    n_layers: int
    batch_images: int
    token_drop_ratio: float

    def __post_init__(self) -> None:
        _validate_vision_req(self)


@dataclass(frozen=True)
class ConvSplitKRequest:
    batch: int
    in_ch: int
    out_ch: int
    spatial_h: int
    spatial_w: int
    spatial_d: int
    kernel_h: int
    kernel_w: int
    kernel_d: int
    stride: int
    dtype_bytes: int

    def __post_init__(self) -> None:
        _validate_conv_req(self)


@dataclass(frozen=True)
class GroupNormRequest:
    batch: int
    channels: int
    num_groups: int
    spatial_elements: int

    def __post_init__(self) -> None:
        _validate_groupnorm_req(self)


def _select_tile_grid(width: int, height: int, tile_size: int, max_tiles: int) -> tuple[int, int, int, int, bool]:
    raw_nx, raw_ny = (width + tile_size - 1) // tile_size, (height + tile_size - 1) // tile_size
    if raw_nx * raw_ny <= max_tiles:
        return raw_nx, raw_ny, raw_nx, raw_ny, False
    aspect = _safe_float(width, "width") / _safe_float(height, "height")
    target_nx_f = math.sqrt(_safe_float(max_tiles, "max_tiles") * aspect)
    if not math.isfinite(target_nx_f):
        raise ValueError("tile aspect calculation overflowed float range")
    candidates: list[tuple[int, int]] = []
    for is_x, raw_a, raw_b, t_f in ((True, raw_nx, raw_ny, target_nx_f), (False, raw_ny, raw_nx, math.sqrt(_safe_float(max_tiles, "max_tiles") / aspect))):
        target_a = max(1, min(raw_a, max_tiles, int(round(t_f))))
        for ca in {1, min(raw_a, max_tiles), target_a, *(target_a + d for d in (-2, -1, 1, 2) if 1 <= target_a + d <= min(raw_a, max_tiles))}:
            cb = max(1, min(raw_b, max_tiles // ca))
            if ca * cb <= max_tiles:
                candidates.append((ca, cb) if is_x else (cb, ca))
    best_nx, best_ny = max(candidates, key=lambda g: (g[0] * g[1], -abs(math.log((g[0] / g[1]) / aspect))))
    return best_nx, best_ny, raw_nx, raw_ny, True


def plan_vit_tiling(req: VisionTilingRequest, device: DeviceVulkanProfile) -> dict[str, Any]:
    _validate_vision_req(req)
    _validate_device(device)
    vram_gib = _strict_positive_float(device.vram_gib, "device.vram_gib")
    fp16_tflops = _strict_positive_float(device.fp16_tflops, "device.fp16_tflops")
    mem_bw_gbps = _strict_positive_float(device.mem_bw_gbps, "device.mem_bw_gbps")
    drop_ratio = _strict_range_float(req.token_drop_ratio, "token_drop_ratio", 0.0, MAX_TOKEN_DROP_RATIO)
    nx, ny, raw_nx, raw_ny, capped = _select_tile_grid(req.width, req.height, req.tile_size, req.max_tiles)
    tile_count, total_tiles = nx * ny, req.batch_images * nx * ny
    patches_axis = req.tile_size // req.patch_size
    patches_tile = patches_axis * patches_axis
    merged_axis = (patches_axis + req.merge_ratio - 1) // req.merge_ratio
    pre_img, post_img = tile_count * patches_tile, tile_count * merged_axis * merged_axis
    kept_img = max(1, min(post_img, int(math.floor(_safe_float(post_img, "post_merge_tokens_per_image") * (1.0 - drop_ratio) + 1e-12))))
    kept_total = kept_img * req.batch_images
    attn_red = max(1.0, _safe_float(pre_img * pre_img, "pre_attn_work") / _safe_float(kept_img * kept_img, "post_attn_work"))
    d = req.hidden_dim
    vit_flops = req.n_layers * total_tiles * (24 * patches_tile * d * d + 4 * patches_tile * patches_tile * d)
    proj_flops = 2 * kept_total * d * d
    prefill_flops = vit_flops + proj_flops
    per_img_bytes = (6 * tile_count * patches_tile * d + tile_count * max(1, d // 64) * patches_tile * patches_tile + kept_img * d) * FP16_BYTES
    act_bytes = per_img_bytes * req.batch_images
    io_bytes = (total_tiles * req.tile_size * req.tile_size * 3 + kept_total * d) * FP16_BYTES
    vram_bytes = int(math.floor(vram_gib * BYTES_PER_GIB))
    est_c = _safe_float(prefill_flops, "prefill_flops") / (fp16_tflops * 1e9)
    est_m = _safe_float(io_bytes, "io_bytes") / (mem_bw_gbps * 1e6)
    return {
        "schema": SCHEMA, "modality": "vision_vit", "status": "FEASIBLE" if act_bytes <= vram_bytes else "INFEASIBLE_VRAM",
        "feasible": act_bytes <= vram_bytes, "device": device.name, "vendor": device.vendor,
        "has_coopmat": device.has_coopmat, "shmem_cap_bytes": _effective_shmem_bytes(device),
        "tile_grid": {"nx": nx, "ny": ny, "tile_count": tile_count, "raw_nx": raw_nx, "raw_ny": raw_ny, "capped_by_max_tiles": capped, "tile_size": req.tile_size, "patch_size": req.patch_size, "patches_per_tile": patches_tile},
        "tokens": {"merge_ratio": req.merge_ratio, "merge_area_factor": req.merge_ratio ** 2, "token_drop_ratio": drop_ratio, "pre_merge_per_image": pre_img, "post_merge_per_image": post_img, "kept_per_image": kept_img, "pre_merge_total": pre_img * req.batch_images, "post_merge_total": post_img * req.batch_images, "kept_total": kept_total, "attention_cost_reduction_ratio": round(attn_red, 6)},
        "prefill": {"batch_images": req.batch_images, "total_tiles": total_tiles, "n_layers": req.n_layers, "hidden_dim": d, "vit_encoder_flops": vit_flops, "mmproj_proj_flops": proj_flops, "total_flops": prefill_flops, "activation_bytes": act_bytes, "activation_gib": round(_safe_float(act_bytes, "activation_bytes") / BYTES_PER_GIB, 6), "io_bytes": io_bytes, "vram_limit_bytes": vram_bytes, "max_images_per_chunk": vram_bytes // per_img_bytes if per_img_bytes > 0 else 0, "estimated_compute_ms": round(est_c, 6), "estimated_mem_ms": round(est_m, 6), "estimated_prefill_ms": round(max(est_c, est_m), 6)},
    }


def _choose_conv_tile(device: DeviceVulkanProfile, dtype_bytes: int, eff_shmem: int) -> tuple[int, int, int, int]:
    cands = _CONV_TILE_CANDIDATES_COOPMAT if device.has_coopmat else _CONV_TILE_CANDIDATES_SCALAR
    for bm, bn, bk in cands:
        shmem = (bm + bn) * bk * dtype_bytes
        if shmem <= eff_shmem:
            return bm, bn, bk, shmem
    return 32, 16, 16, 768 * dtype_bytes


def plan_conv_split_k(req: ConvSplitKRequest, device: DeviceVulkanProfile) -> dict[str, Any]:
    _validate_conv_req(req)
    _validate_device(device)
    vram_gib = _strict_positive_float(device.vram_gib, "device.vram_gib")
    fp16_tflops = _strict_positive_float(device.fp16_tflops, "device.fp16_tflops")
    mem_bw_gbps = _strict_positive_float(device.mem_bw_gbps, "device.mem_bw_gbps")
    out_h = (req.spatial_h + req.stride - 1) // req.stride
    out_w = (req.spatial_w + req.stride - 1) // req.stride
    out_d = (req.spatial_d + req.stride - 1) // req.stride
    conv_rank = 3 if (req.spatial_d > 1 or req.kernel_d > 1) else 2
    m, n, k = req.out_ch, req.batch * out_d * out_h * out_w, req.in_ch * req.kernel_d * req.kernel_h * req.kernel_w
    eff_shmem = _effective_shmem_bytes(device)
    bm, bn, bk, tile_shmem = _choose_conv_tile(device, req.dtype_bytes, eff_shmem)
    m_tiles, n_tiles, k_tiles = (m + bm - 1) // bm, (n + bn - 1) // bn, (k + bk - 1) // bk
    base_wgs = m_tiles * n_tiles
    scale, min_wgs, max_wgs = _VENDOR_WG_TARGET_SCALE[device.vendor]
    target_wgs = max(min_wgs, min(max_wgs, int(round(fp16_tflops * scale))))
    vram_bytes = int(math.floor(vram_gib * BYTES_PER_GIB))
    io_bytes = (m * k + n * k + m * n) * req.dtype_bytes
    ws_budget = min(max(0, vram_bytes - io_bytes), vram_bytes // 2)
    total_flops = 2 * m * n * k
    peak_ms = _safe_float(total_flops, "total_flops") / (fp16_tflops * 1e9)
    mem_ms = _safe_float(io_bytes, "io_bytes") / (mem_bw_gbps * 1e6)
    base_occ = min(1.0, _safe_float(base_wgs, "base_workgroups") / target_wgs)
    base_ms = max(peak_ms / base_occ, mem_ms)
    best_sk, best_ms, best_ws, best_occ = 1, base_ms, 0, base_occ
    feasible = io_bytes <= vram_bytes
    if feasible and base_wgs < target_wgs:
        cand = 2
        while cand <= MAX_SPLIT_K and cand <= k_tiles:
            ws = cand * m * n * FP32_BYTES
            if ws > ws_budget:
                break
            occ = min(1.0, _safe_float(base_wgs * cand, "split_workgroups") / target_wgs)
            cand_ms = max(peak_ms / occ, mem_ms) + (2.0 * _safe_float(ws, "workspace_bytes")) / (mem_bw_gbps * 1e6)
            if cand_ms < best_ms:
                best_sk, best_ms, best_ws, best_occ = cand, cand_ms, ws, occ
            if base_wgs * cand >= target_wgs:
                break
            cand *= 2
    return {
        "schema": SCHEMA, "modality": "diffusion_unet_dit" if (conv_rank == 3 or (req.spatial_h > 1 and req.spatial_w > 1)) else "audio_whisper",
        "conv_rank": conv_rank, "padding_mode": "same_ceil", "status": "FEASIBLE" if feasible else "INFEASIBLE_VRAM",
        "feasible": feasible, "device": device.name, "vendor": device.vendor, "has_coopmat": device.has_coopmat,
        "output_shape": {"batch": req.batch, "out_ch": req.out_ch, "out_d": out_d, "out_h": out_h, "out_w": out_w},
        "implicit_gemm": {"M": m, "N": n, "K": k, "dtype_bytes": req.dtype_bytes, "total_flops": total_flops, "io_bytes": io_bytes},
        "tiling": {"bm": bm, "bn": bn, "bk": bk, "m_tiles": m_tiles, "n_tiles": n_tiles, "k_tiles": k_tiles, "tile_shmem_bytes": tile_shmem, "shmem_cap_bytes": eff_shmem},
        "split_k": {"factor": best_sk, "base_workgroups": base_wgs, "split_workgroups": base_wgs * best_sk, "target_workgroups": target_wgs, "workspace_bytes": best_ws, "vram_limit_bytes": vram_bytes, "base_occupancy": round(base_occ, 6), "split_occupancy": round(best_occ, 6), "base_ms": round(base_ms, 6), "split_ms": round(best_ms, 6), "estimated_speedup": round(max(1.0, base_ms / best_ms) if best_ms > 0.0 else 1.0, 6)},
    }


def plan_group_norm_dispatch(req: GroupNormRequest, device: DeviceVulkanProfile) -> dict[str, Any]:
    _validate_groupnorm_req(req)
    _validate_device(device)
    vram_gib = _strict_positive_float(device.vram_gib, "device.vram_gib")
    eff_shmem = _effective_shmem_bytes(device)
    sg_size = _VENDOR_SUBGROUP_SIZE[device.vendor]
    wg_size = 256 if device.vendor != "intel" else 128
    num_sg = max(1, wg_size // sg_size)
    scratch = num_sg * WELFORD_SCRATCH_BYTES_PER_SUBGROUP
    cpg = req.channels // req.num_groups
    gsize = cpg * req.spatial_elements
    total_el = req.batch * req.channels * req.spatial_elements
    fused_shmem = gsize * FP32_BYTES + scratch
    mode, passes, wg_shmem = ("subgroup_fused", 1, fused_shmem) if fused_shmem <= eff_shmem else ("two_pass_welford", 2, scratch)
    if wg_shmem > eff_shmem or wg_shmem > device.shmem_bytes:
        raise ValueError(f"computed workgroup_shmem ({wg_shmem}) exceeds device shmem cap ({eff_shmem})")
    io_bytes = 2 * total_el * FP32_BYTES
    vram_bytes = int(math.floor(vram_gib * BYTES_PER_GIB))
    _safe_float(io_bytes, "io_bytes")
    return {
        "schema": SCHEMA, "modality": "diffusion_unet_dit", "status": "FEASIBLE" if io_bytes <= vram_bytes else "INFEASIBLE_VRAM",
        "feasible": io_bytes <= vram_bytes, "device": device.name, "vendor": device.vendor,
        "dispatch_mode": mode, "passes": passes, "workgroups": req.batch * req.num_groups,
        "workgroup_size": wg_size, "subgroup_size": sg_size, "num_subgroups": num_sg,
        "channels_per_group": cpg, "group_size": gsize, "total_elements": total_el,
        "workgroup_shmem": wg_shmem, "fused_shmem_required": fused_shmem,
        "reduction_scratch_bytes": scratch, "shmem_cap_bytes": eff_shmem,
        "io_bytes": io_bytes, "vram_limit_bytes": vram_bytes,
    }


def build_dropin_vulkan_profile(target: str, device: DeviceVulkanProfile) -> dict[str, Any]:
    _strict_enum(target, "target", VALID_DROPIN_TARGETS)
    _validate_device(device)
    spec, eff_shmem = _DROPIN_SPECS[target], _effective_shmem_bytes(device)
    env_overrides = {"SANDRUNE_DISABLE_PIPELINE_CACHE": "0"}
    checklist = [
        {"check": "libggml_vulkan_abi", "status": "REQUIRED", "detail": f"Verify {target} loads SandRunes libggml-vulkan.so matching host ABI."},
        {"check": "shmem_cap", "status": "PASS", "detail": f"Effective workgroup shared memory cap set to {eff_shmem} bytes."},
        {"check": "pipeline_cache_atomic", "status": "PASS", "detail": "Crash-atomic VkPipelineCache persistence remains enabled."},
        {"check": "target_build_flags", "status": "RECOMMENDED", "detail": "Build target with " + " ".join(spec["build_flags"]) + "."},
    ]
    if device.vendor == "apple_agx":
        env_overrides.update({"SANDRUNE_PUSH_DESCRIPTORS": "1", "GGML_VK_AGX_ID_BK": "32"})
        if device.has_coopmat:
            env_overrides.update({"HK_ENABLE_COOPMAT": "1", "SANDRUNE_COOPMAT": "1"})
            checklist.append({"check": "honeykrisp_coopmat_optin", "status": "REQUIRED", "detail": "Set VK_DRIVER_FILES to an isolated Mesa Honeykrisp ICD; never modify /usr Mesa."})
        else:
            env_overrides["GGML_VK_DISABLE_COOPMAT"] = "1"
            checklist.append({"check": "honeykrisp_scalar_fallback", "status": "PASS", "detail": "Coopmat disabled because device profile reports has_coopmat=False."})
        checklist.append({"check": "honeykrisp_32kib_cap", "status": "PASS", "detail": f"Honeykrisp shared memory capped at {eff_shmem} bytes (<= {HONEYKRISP_SHMEM_CAP_BYTES})."})
    elif not device.has_coopmat:
        env_overrides["GGML_VK_DISABLE_COOPMAT"] = "1"
        checklist.append({"check": "coopmat_fallback", "status": "PASS", "detail": "Coopmat disabled because device profile reports has_coopmat=False."})
    else:
        checklist.append({"check": "coopmat_available", "status": "PASS", "detail": "Vendor Vulkan cooperative matrix enabled without Honeykrisp opt-in flag."})
    return {
        "schema": SCHEMA, "target": target, "modality": spec["modality"], "library": "libggml-vulkan.so",
        "device": device.name, "vendor": device.vendor, "has_coopmat": device.has_coopmat,
        "shmem_cap_bytes": eff_shmem, "env_overrides": dict(sorted(env_overrides.items())),
        "build_flags": list(spec["build_flags"]), "recommended_ops": list(spec["recommended_ops"]),
        "notes": spec["notes"], "readiness_checklist": checklist,
    }


_MTMD_PROMPT_RE = re.compile(r"prompt eval time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)
_MTMD_EVAL_RE = re.compile(r"(?<!prompt )eval time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)
_MTMD_TOTAL_RE = re.compile(r"total time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)
MtmdRunner = Callable[[list[str], Mapping[str, str], float], tuple[int, str, str]]


def _resolve_executable(binary: str) -> str | None:
    path = Path(binary)
    return (str(path) if (path.is_file() and os.access(path, os.X_OK)) else None) if (path.is_absolute() or os.sep in binary) else shutil.which(binary)


def _spawn_capture(argv: list[str], env: Mapping[str, str], timeout_s: float) -> tuple[int, str, str]:
    """Run argv without importing subprocess or invoking a shell."""
    exe = _resolve_executable(argv[0])
    if exe is None:
        return 127, "", f"executable not found: {argv[0]}"
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    try:
        actions = [(os.POSIX_SPAWN_CLOSE, out_r), (os.POSIX_SPAWN_CLOSE, err_r), (os.POSIX_SPAWN_DUP2, out_w, 1), (os.POSIX_SPAWN_DUP2, err_w, 2), (os.POSIX_SPAWN_CLOSE, out_w), (os.POSIX_SPAWN_CLOSE, err_w)]
        pid = os.posix_spawn(exe, argv, dict(env), file_actions=actions)
        os.close(out_w)
        out_w = -1
        os.close(err_w)
        err_w = -1
        os.set_blocking(out_r, False)
        os.set_blocking(err_r, False)
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        open_fds = {out_r: out_chunks, err_r: err_chunks}
        deadline, status, timed_out = time.monotonic() + timeout_s, None, False
        while open_fds or status is None:
            if status is None and time.monotonic() >= deadline:
                timed_out = True
                for sig, grace in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 0.0)):
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        break
                    end = time.monotonic() + grace
                    while status is None and (grace == 0.0 or time.monotonic() < end):
                        wpid, wstatus = os.waitpid(pid, 0 if grace == 0.0 else os.WNOHANG)
                        if wpid == pid:
                            status = wstatus
                            break
                        time.sleep(0.02)
                    if status is not None:
                        break
                break
            if open_fds:
                ready, _, _ = select.select(list(open_fds), [], [], 0.05)
                for fd in ready:
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    if chunk:
                        open_fds[fd].append(chunk)
                    else:
                        open_fds.pop(fd, None)
            else:
                time.sleep(0.02)
            if status is None:
                wpid, wstatus = os.waitpid(pid, os.WNOHANG)
                if wpid == pid:
                    status = wstatus
        if status is None:
            _, status = os.waitpid(pid, 0)
        rc = 124 if timed_out else (os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else (status >> 8))
        stderr = b"".join(err_chunks).decode("utf-8", errors="replace")
        return rc, b"".join(out_chunks).decode("utf-8", errors="replace"), (stderr + "\nTIMEOUT").strip() if timed_out else stderr
    finally:
        for fd in (out_r, out_w, err_r, err_w):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass


def _parse_mtmd_timings(text: str) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, pat in (("prompt_ms", _MTMD_PROMPT_RE), ("eval_ms", _MTMD_EVAL_RE), ("total_ms", _MTMD_TOTAL_RE)):
        m = pat.search(text)
        try:
            val = float(m.group(1)) if m else None
        except ValueError:
            val = None
        out[key] = val if (val is not None and math.isfinite(val)) else None
    return out


def run_mtmd_ab(
    model_path: str | Path, mmproj_path: str | Path, image_path: str | Path, *,
    prompt: str = "Describe this image.", mtmd_bin: str = "llama-mtmd-cli",
    stride: int = 2, n_predict: int = 32, reps: int = 2, timeout_s: float = 120.0,
    extra_args: list[str] | None = None, base_env: Mapping[str, str] | None = None,
    runner: MtmdRunner | None = None,
) -> dict[str, Any]:
    _strict_int(stride, "stride", min_value=2, allowed=(2,))
    _strict_int(n_predict, "n_predict", min_value=1, max_value=4096)
    _strict_int(reps, "reps", min_value=1, max_value=20)
    timeout = _strict_positive_float(timeout_s, "timeout_s")
    clean_prompt, clean_bin = _strict_nonempty_str(prompt, "prompt"), _strict_nonempty_str(mtmd_bin, "mtmd_bin")
    if extra_args is not None:
        if not isinstance(extra_args, list):
            raise ValueError("extra_args must be a list of strings")
        for idx, arg in enumerate(extra_args):
            _strict_nonempty_str(arg, f"extra_args[{idx}]")
    model_p, mmproj_p, image_p = Path(model_path), Path(mmproj_path), Path(image_path)
    for status, path in (("MISSING_MODEL", model_p), ("MISSING_MMPROJ", mmproj_p), ("MISSING_IMAGE", image_p)):
        if not path.is_file():
            return {"schema": SCHEMA, "status": status, "path": str(path), "stride": stride, "reps": reps, "stock_ms": None, "merge_ms": None, "speedup": None, "runs": []}
    if runner is None and _resolve_executable(clean_bin) is None:
        return {"schema": SCHEMA, "status": "MISSING_BINARY", "binary": clean_bin, "stride": stride, "reps": reps, "stock_ms": None, "merge_ms": None, "speedup": None, "runs": []}
    exec_fn = runner if runner is not None else _spawn_capture
    argv = [clean_bin, "-m", str(model_p), "--mmproj", str(mmproj_p), "--image", str(image_p), "-p", clean_prompt, "-n", str(n_predict), "--temp", "0", *(extra_args or ())]
    parent_env = dict(os.environ if base_env is None else base_env)
    runs, stock_times, merge_times, failed = [], [], [], False
    for idx, (label, cur_stride) in enumerate([("stock", 1), ("merge", stride), ("merge", stride), ("stock", 1)] * reps):
        run_env = dict(parent_env)
        if cur_stride == 1:
            run_env.pop("SANDRUNE_VIT_TOKEN_MERGE_STRIDE", None)
        else:
            run_env["SANDRUNE_VIT_TOKEN_MERGE_STRIDE"] = str(cur_stride)
        t0 = time.perf_counter()
        rc, stdout, stderr = exec_fn(list(argv), run_env, timeout)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        timings = _parse_mtmd_timings((stdout or "") + "\n" + (stderr or ""))
        runs.append({"index": idx, "label": label, "stride": cur_stride, "rc": rc, "wall_ms": round(wall_ms, 6), "prompt_ms": timings["prompt_ms"], "eval_ms": timings["eval_ms"], "total_ms": timings["total_ms"], "stdout_tail": (stdout or "")[-300:], "stderr_tail": (stderr or "")[-300:]})
        if rc != 0:
            failed = True
            continue
        (stock_times if label == "stock" else merge_times).append(timings["total_ms"] if timings["total_ms"] is not None else wall_ms)
    stock_med = statistics.median(stock_times) if stock_times else None
    merge_med = statistics.median(merge_times) if merge_times else None
    return {
        "schema": SCHEMA, "status": "RUN_FAILED" if failed else "OK", "binary": clean_bin,
        "model": str(model_p), "mmproj": str(mmproj_p), "image": str(image_p), "stride": stride, "reps": reps,
        "stock_ms": round(stock_med, 6) if stock_med is not None else None,
        "merge_ms": round(merge_med, 6) if merge_med is not None else None,
        "speedup": round(stock_med / merge_med, 6) if (stock_med is not None and merge_med is not None and merge_med > 0.0) else None,
        "runs": runs,
    }


def _parse_cli_int(raw: str, name: str) -> int:
    text = _strict_nonempty_str(raw, name)
    if text != raw:
        raise ValueError(f"{name} must not have leading/trailing whitespace")
    try:
        return int(text, 10)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _parse_cli_float(raw: str, name: str) -> float:
    text = _strict_nonempty_str(raw, name)
    if text != raw:
        raise ValueError(f"{name} must not have leading/trailing whitespace")
    try:
        fval = float(text)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite float, got {raw!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return fval


def _parse_cli_bool(raw: str, name: str) -> bool:
    text = _strict_nonempty_str(raw, name)
    if text not in ("true", "false"):
        raise ValueError(f"{name} must be 'true' or 'false', got {raw!r}")
    return text == "true"


def _load_json_arg(inline_json: str | None, file_path: str | None, label: str) -> Mapping[str, Any]:
    if inline_json is not None and file_path is not None:
        raise ValueError(f"specify only one of --{label}-json or --{label}-file")
    if inline_json is not None:
        raw = inline_json
    elif file_path is not None:
        raw = Path(_strict_nonempty_str(file_path, f"{label}_file")).read_text(encoding="utf-8")
    else:
        raise ValueError(f"missing --{label}-json or --{label}-file")
    data = strict_json_loads(raw)
    if not isinstance(data, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return data


def _require_flag(val: str | None, name: str) -> str:
    if val is None:
        raise ValueError(f"missing required option --{name.replace('_', '-')}")
    return val


class _StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise ValueError(message)


def _add_device_args(p: argparse.ArgumentParser) -> None:
    for flag in ("--device-json", "--device-file", "--device-name", "--vendor", "--vram-gib", "--fp16-tflops", "--mem-bw-gbps", "--shmem-bytes", "--has-coopmat"):
        p.add_argument(flag, default=None)


def _resolve_device_arg(args: argparse.Namespace) -> DeviceVulkanProfile:
    if args.device_json is not None or args.device_file is not None:
        return DeviceVulkanProfile(**_check_mapping_keys(_load_json_arg(args.device_json, args.device_file, "device"), _DEVICE_FIELDS, "device"))
    return DeviceVulkanProfile(
        name=args.device_name or "apple-m1-hk",
        vendor=args.vendor or "apple_agx",
        vram_gib=_parse_cli_float(args.vram_gib, "vram_gib") if args.vram_gib is not None else 16.0,
        fp16_tflops=_parse_cli_float(args.fp16_tflops, "fp16_tflops") if args.fp16_tflops is not None else 2.6,
        mem_bw_gbps=_parse_cli_float(args.mem_bw_gbps, "mem_bw_gbps") if args.mem_bw_gbps is not None else 68.25,
        shmem_bytes=_parse_cli_int(args.shmem_bytes, "shmem_bytes") if args.shmem_bytes is not None else HONEYKRISP_SHMEM_CAP_BYTES,
        has_coopmat=_parse_cli_bool(args.has_coopmat, "has_coopmat") if args.has_coopmat is not None else True,
    )


def _format_summary(cmd: str, result: Mapping[str, Any]) -> str:
    if cmd == "vit":
        tg, tk, pf = result["tile_grid"], result["tokens"], result["prefill"]
        return f"status={result['status']} grid={tg['nx']}x{tg['ny']} tokens={tk['pre_merge_total']}->{tk['kept_total']} attn_reduction={tk['attention_cost_reduction_ratio']}x activation_gib={pf['activation_gib']}"
    if cmd == "conv":
        g, sk = result["implicit_gemm"], result["split_k"]
        return f"status={result['status']} conv{result['conv_rank']}d MNK=({g['M']},{g['N']},{g['K']}) split_k={sk['factor']} speedup={sk['estimated_speedup']}x"
    if cmd == "groupnorm":
        return f"status={result['status']} mode={result['dispatch_mode']} passes={result['passes']} shmem={result['workgroup_shmem']}/{result['shmem_cap_bytes']}"
    if cmd == "ab":
        return f"status={result['status']} stride={result['stride']} reps={result['reps']} stock_ms={result['stock_ms']} merge_ms={result['merge_ms']} speedup={result['speedup']}"
    env_pairs = " ".join(f"{k}={v}" for k, v in result["env_overrides"].items())
    return f"target={result['target']} lib={result['library']} shmem_cap={result['shmem_cap_bytes']} env=[{env_pairs}]"


def _build_parser() -> _StrictArgumentParser:
    parser = _StrictArgumentParser(prog="multimodal_planner", description="KE-13 multimodal, audio, and diffusion Vulkan kernel/tiling planner")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, req_flags, opt_flags in (
        ("vit", ("--width", "--height", "--patch-size", "--tile-size", "--max-tiles", "--merge-ratio", "--hidden-dim", "--n-layers", "--batch-images", "--token-drop-ratio"), ()),
        ("conv", ("--batch", "--in-ch", "--out-ch", "--spatial-h", "--spatial-w", "--kernel-h", "--kernel-w"), (("--spatial-d", "1"), ("--kernel-d", "1"), ("--stride", "1"), ("--dtype-bytes", "2"))),
        ("groupnorm", ("--batch", "--channels", "--num-groups", "--spatial-elements"), ()),
    ):
        sp = sub.add_parser(cmd)
        _add_device_args(sp)
        sp.add_argument("--request-json", default=None)
        sp.add_argument("--request-file", default=None)
        for fl in req_flags:
            sp.add_argument(fl, default=None)
        for fl, dflt in opt_flags:
            sp.add_argument(fl, default=dflt)
        sp.add_argument("--json", action="store_true")
    p_drop = sub.add_parser("dropin")
    _add_device_args(p_drop)
    p_drop.add_argument("--target", required=True)
    p_drop.add_argument("--json", action="store_true")
    p_ab = sub.add_parser("ab")
    for fl in ("--model", "--mmproj", "--image"):
        p_ab.add_argument(fl, required=True)
    for fl, dflt in (("--prompt", "Describe this image."), ("--mtmd-bin", "llama-mtmd-cli"), ("--stride", "2"), ("--n-predict", "32"), ("--reps", "2"), ("--timeout-s", "120.0")):
        p_ab.add_argument(fl, default=dflt)
    p_ab.add_argument("--json", action="store_true")
    return parser


def _build_req_from_args(args: argparse.Namespace, cls: Any, fields: frozenset[str], label: str, float_fields: frozenset[str] = frozenset()) -> Any:
    if args.request_json is not None or args.request_file is not None:
        return cls(**_check_mapping_keys(_load_json_arg(args.request_json, args.request_file, "request"), fields, label))
    kwargs = {
        nm: (_parse_cli_float if nm in float_fields else _parse_cli_int)(_require_flag(getattr(args, nm), nm), nm)
        for nm in fields
    }
    return cls(**kwargs)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
        cmd = args.command
        device = _resolve_device_arg(args) if cmd != "ab" else None
        if cmd == "vit":
            result = plan_vit_tiling(_build_req_from_args(args, VisionTilingRequest, _VISION_FIELDS, "vision_request", frozenset({"token_drop_ratio"})), device)
        elif cmd == "conv":
            result = plan_conv_split_k(_build_req_from_args(args, ConvSplitKRequest, _CONV_FIELDS, "conv_request"), device)
        elif cmd == "groupnorm":
            result = plan_group_norm_dispatch(_build_req_from_args(args, GroupNormRequest, _GROUPNORM_FIELDS, "groupnorm_request"), device)
        elif cmd == "dropin":
            result = build_dropin_vulkan_profile(args.target, device)
        elif cmd == "ab":
            result = run_mtmd_ab(args.model, args.mmproj, args.image, prompt=args.prompt, mtmd_bin=args.mtmd_bin, stride=_parse_cli_int(args.stride, "stride"), n_predict=_parse_cli_int(args.n_predict, "n_predict"), reps=_parse_cli_int(args.reps, "reps"), timeout_s=_parse_cli_float(args.timeout_s, "timeout_s"))
        else:
            raise ValueError(f"unknown subcommand: {cmd!r}")
        print(strict_json_dumps(result) if args.json else _format_summary(cmd, result))
        return 0
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {_sanitize_error_line(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
