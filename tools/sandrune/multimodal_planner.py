"""KE-13 multimodal, audio, and diffusion Vulkan kernel/tiling planner.

Plans:
  1. ViT tiling, spatial token merging, token dropping, and batched mmproj
     prefill sizing for vision encoders (Qwen-VL / InternVL / LLaVA / mtmd).
  2. Conv2d / Conv3d implicit-GEMM (M, N, K) sizing and split-K selection for
     small-N audio/diffusion bottlenecks (whisper.cpp, stable-diffusion.cpp).
  3. GroupNorm subgroup-fused vs two-pass Welford dispatch within workgroup
     shared-memory limits.
  4. Safe drop-in Vulkan env profiles and readiness checklists for
     whisper.cpp, stable-diffusion.cpp, and llama-mtmd using libggml-vulkan.so.

Pure Python 3 stdlib only, strictly ASCII, zero subprocess calls.

CLI:
  python3 -m tools.sandrune.multimodal_planner vit|conv|groupnorm|dropin ... [--json]
"""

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

SCHEMA = "sandrune.multimodal_planner_ke13.v1"

MODALITIES: tuple[str, ...] = (
    "vision_vit",
    "audio_whisper",
    "diffusion_unet_dit",
)

VALID_VENDORS: tuple[str, ...] = ("apple_agx", "nvidia", "amd", "intel")
VALID_MERGE_RATIOS: tuple[int, ...] = (1, 2, 4)
VALID_DTYPE_BYTES: tuple[int, ...] = (2, 4)
VALID_DROPIN_TARGETS: tuple[str, ...] = (
    "whisper.cpp",
    "stable-diffusion.cpp",
    "llama-mtmd",
)

HONEYKRISP_SHMEM_CAP_BYTES = 32768
MIN_SHMEM_BYTES = 16384
MAX_SPLIT_K = 16
MAX_TOKEN_DROP_RATIO = 0.75
BYTES_PER_GIB = 1024 * 1024 * 1024
FP16_BYTES = 2
FP32_BYTES = 4
WELFORD_SCRATCH_BYTES_PER_SUBGROUP = 16

_VENDOR_SUBGROUP_SIZE: dict[str, int] = {
    "apple_agx": 32,
    "nvidia": 32,
    "amd": 32,
    "intel": 16,
}

_VENDOR_WG_TARGET_SCALE: dict[str, tuple[float, int, int]] = {
    # (scale per FP16 TFLOPS, min_wgs, max_wgs)
    "apple_agx": (16.0, 16, 256),
    "nvidia": (4.0, 32, 512),
    "amd": (5.0, 32, 512),
    "intel": (8.0, 16, 256),
}

_CONV_TILE_CANDIDATES_COOPMAT: tuple[tuple[int, int, int], ...] = (
    (128, 64, 32),
    (64, 64, 32),
    (64, 32, 32),
    (32, 32, 16),
)

_CONV_TILE_CANDIDATES_SCALAR: tuple[tuple[int, int, int], ...] = (
    (64, 32, 16),
    (32, 32, 16),
    (32, 16, 16),
)

_DROPIN_SPECS: dict[str, dict[str, Any]] = {
    "whisper.cpp": {
        "modality": "audio_whisper",
        "build_flags": ["-DWHISPER_VULKAN=ON", "-DGGML_VULKAN=ON"],
        "recommended_ops": [
            "conv1d_split_k",
            "gelu",
            "layer_norm",
            "flash_attn_ext",
        ],
        "notes": "Drop-in libggml-vulkan.so profile for Whisper mel encoder and decoder.",
    },
    "stable-diffusion.cpp": {
        "modality": "diffusion_unet_dit",
        "build_flags": ["-DSD_VULKAN=ON", "-DGGML_VULKAN=ON"],
        "recommended_ops": [
            "conv2d_split_k",
            "conv3d_split_k",
            "group_norm",
            "flash_attn_ext",
        ],
        "notes": "Drop-in libggml-vulkan.so profile for UNet/DiT Conv2d/3d, GroupNorm, and FA.",
    },
    "llama-mtmd": {
        "modality": "vision_vit",
        "build_flags": ["-DGGML_VULKAN=ON", "-DBUILD_SHARED_LIBS=ON"],
        "recommended_ops": [
            "vit_tiling",
            "batched_mmproj_prefill",
            "mul_mm_coopmat",
            "flash_attn_ext",
        ],
        "notes": "Drop-in libggml-vulkan.so profile for batched mmproj ViT prefill.",
    },
}

_DEVICE_FIELDS = frozenset({
    "name",
    "vendor",
    "vram_gib",
    "fp16_tflops",
    "mem_bw_gbps",
    "shmem_bytes",
    "has_coopmat",
})

_VISION_FIELDS = frozenset({
    "width",
    "height",
    "patch_size",
    "tile_size",
    "max_tiles",
    "merge_ratio",
    "hidden_dim",
    "n_layers",
    "batch_images",
    "token_drop_ratio",
})

_CONV_FIELDS = frozenset({
    "batch",
    "in_ch",
    "out_ch",
    "spatial_h",
    "spatial_w",
    "spatial_d",
    "kernel_h",
    "kernel_w",
    "kernel_d",
    "stride",
    "dtype_bytes",
})

_GROUPNORM_FIELDS = frozenset({
    "batch",
    "channels",
    "num_groups",
    "spatial_elements",
})


def _has_control_chars(val: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in val)


def _sanitize_error_line(msg: str) -> str:
    cleaned = "".join(ch if (0x20 <= ord(ch) < 0x7F) else " " for ch in msg)
    return " ".join(cleaned.split())


def _strict_nonempty_str(val: Any, name: str) -> str:
    if type(val) is not str:
        raise ValueError(f"{name} must be a str, got {type(val).__name__}")
    if _has_control_chars(val):
        raise ValueError(f"{name} must not contain control characters")
    if not val.isascii():
        raise ValueError(f"{name} must be strictly ASCII")
    stripped = val.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty str")
    return stripped


def _strict_enum(val: Any, name: str, allowed: tuple[str, ...]) -> str:
    if type(val) is not str:
        raise ValueError(f"{name} must be a str, got {type(val).__name__}")
    if _has_control_chars(val):
        raise ValueError(f"{name} must not contain control characters")
    if not val.isascii():
        raise ValueError(f"{name} must be strictly ASCII")
    if not val.strip():
        raise ValueError(f"{name} must be a non-empty str")
    if val not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {val!r}")
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{name} must be a bool, got {type(val).__name__}")
    return val


MAX_DEVICE_VRAM_GIB = 1e6
MAX_DEVICE_FP16_TFLOPS = 1e5
MAX_DEVICE_MEM_BW_GBPS = 1e5
MAX_STRICT_INT = 2**31 - 1


def _strict_int(
    val: Any,
    name: str,
    *,
    min_value: int = 1,
    max_value: int = MAX_STRICT_INT,
    allowed: tuple[int, ...] | None = None,
) -> int:
    if type(val) is not int:
        raise ValueError(f"{name} must be an int (not bool), got {type(val).__name__}")
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    if val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val}")
    if allowed is not None and val not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {val}")
    return val


def _strict_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be an int or float (not bool), got {type(val).__name__}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _strict_positive_float(val: Any, name: str) -> float:
    fval = _strict_finite_float(val, name)
    if fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fval!r}")
    return fval


def _strict_range_float(val: Any, name: str, lo: float, hi: float) -> float:
    fval = _strict_finite_float(val, name)
    if fval < lo or fval > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {fval!r}")
    return fval


def _safe_float(val: int | float, name: str) -> float:
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} is non-finite")
    return fval


def _effective_shmem_bytes(device: DeviceVulkanProfile) -> int:
    if device.vendor == "apple_agx":
        return min(device.shmem_bytes, HONEYKRISP_SHMEM_CAP_BYTES)
    return device.shmem_bytes


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant rejected: {token}")


def _strict_parse_float(token: str) -> float:
    fval = float(token)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite JSON float rejected: {token}")
    return fval


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key rejected: {key!r}")
        obj[key] = value
    return obj


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly, rejecting NaN, Infinity, -Infinity, 1e400, dup keys, and control chars."""
    if type(raw) is not str:
        raise ValueError(f"JSON input must be a str, got {type(raw).__name__}")
    if _has_control_chars(raw.replace("\n", "").replace("\r", "").replace("\t", "")):
        raise ValueError("JSON input must not contain control characters")
    if not raw.isascii():
        raise ValueError("JSON input must be strictly ASCII")
    try:
        return json.loads(
            raw,
            parse_constant=_reject_json_constant,
            parse_float=_strict_parse_float,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid JSON input: {exc}") from exc


def strict_json_dumps(payload: Any, *, indent: int | None = 2) -> str:
    """Serialize JSON strictly with allow_nan=False and ASCII-only output."""
    return json.dumps(
        payload,
        indent=indent,
        sort_keys=True,
        allow_nan=False,
        ensure_ascii=True,
    )


def _check_mapping_keys(data: Any, expected: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    keys = set(data.keys())
    unknown = sorted(str(k) for k in (keys - expected))
    missing = sorted(expected - keys)
    if unknown:
        raise ValueError(f"{label} has unexpected field(s): {', '.join(unknown)}")
    if missing:
        raise ValueError(f"{label} missing required field(s): {', '.join(missing)}")
    return data


def _validate_device(device: Any) -> DeviceVulkanProfile:
    if not isinstance(device, DeviceVulkanProfile):
        raise ValueError(
            f"device must be a DeviceVulkanProfile, got {type(device).__name__}"
        )
    _strict_nonempty_str(device.name, "device.name")
    _strict_enum(device.vendor, "device.vendor", VALID_VENDORS)
    _strict_range_float(
        _strict_positive_float(device.vram_gib, "device.vram_gib"),
        "device.vram_gib",
        0.0,
        MAX_DEVICE_VRAM_GIB,
    )
    _strict_range_float(
        _strict_positive_float(device.fp16_tflops, "device.fp16_tflops"),
        "device.fp16_tflops",
        0.0,
        MAX_DEVICE_FP16_TFLOPS,
    )
    _strict_range_float(
        _strict_positive_float(device.mem_bw_gbps, "device.mem_bw_gbps"),
        "device.mem_bw_gbps",
        0.0,
        MAX_DEVICE_MEM_BW_GBPS,
    )
    _strict_int(device.shmem_bytes, "device.shmem_bytes", min_value=MIN_SHMEM_BYTES)
    _strict_bool(device.has_coopmat, "device.has_coopmat")
    return device


def _validate_vision_req(req: Any) -> VisionTilingRequest:
    if not isinstance(req, VisionTilingRequest):
        raise ValueError(
            f"req must be a VisionTilingRequest, got {type(req).__name__}"
        )
    _strict_int(req.width, "width", min_value=1)
    _strict_int(req.height, "height", min_value=1)
    _strict_int(req.patch_size, "patch_size", min_value=1)
    _strict_int(req.tile_size, "tile_size", min_value=req.patch_size)
    if req.tile_size % req.patch_size != 0:
        raise ValueError(
            f"tile_size ({req.tile_size}) must be a multiple of patch_size ({req.patch_size})"
        )
    _strict_int(req.max_tiles, "max_tiles", min_value=1)
    _strict_int(req.merge_ratio, "merge_ratio", min_value=1, allowed=VALID_MERGE_RATIOS)
    _strict_int(req.hidden_dim, "hidden_dim", min_value=1)
    _strict_int(req.n_layers, "n_layers", min_value=1)
    _strict_int(req.batch_images, "batch_images", min_value=1)
    _strict_range_float(req.token_drop_ratio, "token_drop_ratio", 0.0, MAX_TOKEN_DROP_RATIO)
    return req


def _validate_conv_req(req: Any) -> ConvSplitKRequest:
    if not isinstance(req, ConvSplitKRequest):
        raise ValueError(
            f"req must be a ConvSplitKRequest, got {type(req).__name__}"
        )
    _strict_int(req.batch, "batch", min_value=1)
    _strict_int(req.in_ch, "in_ch", min_value=1)
    _strict_int(req.out_ch, "out_ch", min_value=1)
    _strict_int(req.spatial_h, "spatial_h", min_value=1)
    _strict_int(req.spatial_w, "spatial_w", min_value=1)
    _strict_int(req.spatial_d, "spatial_d", min_value=1)
    _strict_int(req.kernel_h, "kernel_h", min_value=1)
    _strict_int(req.kernel_w, "kernel_w", min_value=1)
    _strict_int(req.kernel_d, "kernel_d", min_value=1)
    _strict_int(req.stride, "stride", min_value=1)
    _strict_int(req.dtype_bytes, "dtype_bytes", min_value=2, allowed=VALID_DTYPE_BYTES)
    return req


def _validate_groupnorm_req(req: Any) -> GroupNormRequest:
    if not isinstance(req, GroupNormRequest):
        raise ValueError(
            f"req must be a GroupNormRequest, got {type(req).__name__}"
        )
    _strict_int(req.batch, "batch", min_value=1)
    _strict_int(req.channels, "channels", min_value=1)
    _strict_int(req.num_groups, "num_groups", min_value=1)
    if req.channels % req.num_groups != 0:
        raise ValueError(
            f"channels ({req.channels}) must be divisible by num_groups ({req.num_groups})"
        )
    _strict_int(req.spatial_elements, "spatial_elements", min_value=1)
    return req


@dataclass(frozen=True)
class DeviceVulkanProfile:
    """Vulkan device capability and roofline profile."""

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
    """Input geometry and batch parameters for ViT tiling and mmproj prefill."""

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
    """Input geometry for Conv2d (spatial_d=1, kernel_d=1) or Conv3d implicit GEMM."""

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
    """Input geometry for GroupNorm dispatch planning."""

    batch: int
    channels: int
    num_groups: int
    spatial_elements: int

    def __post_init__(self) -> None:
        _validate_groupnorm_req(self)


def _select_tile_grid(
    width: int,
    height: int,
    tile_size: int,
    max_tiles: int,
) -> tuple[int, int, int, int, bool]:
    """Return (nx, ny, raw_nx, raw_ny, capped) with 1 <= nx * ny <= max_tiles."""
    raw_nx = (width + tile_size - 1) // tile_size
    raw_ny = (height + tile_size - 1) // tile_size
    raw_total = raw_nx * raw_ny
    if raw_total <= max_tiles:
        return raw_nx, raw_ny, raw_nx, raw_ny, False

    aspect = _safe_float(width, "width") / _safe_float(height, "height")
    target_nx_f = math.sqrt(_safe_float(max_tiles, "max_tiles") * aspect)
    if not math.isfinite(target_nx_f):
        raise ValueError("tile aspect calculation overflowed float range")
    target_nx = max(1, min(raw_nx, max_tiles, int(round(target_nx_f))))

    candidates: list[tuple[int, int]] = []
    seed_xs = {1, min(raw_nx, max_tiles), target_nx}
    for delta in (-2, -1, 1, 2):
        cand_x = target_nx + delta
        if 1 <= cand_x <= raw_nx and cand_x <= max_tiles:
            seed_xs.add(cand_x)
    for cx in seed_xs:
        cy = max(1, min(raw_ny, max_tiles // cx))
        if cx * cy <= max_tiles:
            candidates.append((cx, cy))

    target_ny = max(1, min(raw_ny, max_tiles, int(round(math.sqrt(_safe_float(max_tiles, "max_tiles") / aspect)))))
    seed_ys = {1, min(raw_ny, max_tiles), target_ny}
    for delta in (-2, -1, 1, 2):
        cand_y = target_ny + delta
        if 1 <= cand_y <= raw_ny and cand_y <= max_tiles:
            seed_ys.add(cand_y)
    for cy in seed_ys:
        cx = max(1, min(raw_nx, max_tiles // cy))
        if cx * cy <= max_tiles:
            candidates.append((cx, cy))

    def _score(grid: tuple[int, int]) -> tuple[int, float]:
        gx, gy = grid
        grid_aspect = gx / gy
        aspect_err = abs(math.log(grid_aspect / aspect))
        return (gx * gy, -aspect_err)

    best_nx, best_ny = max(candidates, key=_score)
    return best_nx, best_ny, raw_nx, raw_ny, True


def plan_vit_tiling(req: VisionTilingRequest, device: DeviceVulkanProfile) -> dict[str, Any]:
    """Plan ViT tiling, spatial token merge, token drop, and batched mmproj prefill."""
    _validate_vision_req(req)
    _validate_device(device)

    vram_gib = _strict_positive_float(device.vram_gib, "device.vram_gib")
    fp16_tflops = _strict_positive_float(device.fp16_tflops, "device.fp16_tflops")
    mem_bw_gbps = _strict_positive_float(device.mem_bw_gbps, "device.mem_bw_gbps")
    drop_ratio = _strict_range_float(req.token_drop_ratio, "token_drop_ratio", 0.0, MAX_TOKEN_DROP_RATIO)

    nx, ny, raw_nx, raw_ny, capped = _select_tile_grid(
        req.width, req.height, req.tile_size, req.max_tiles
    )
    tile_count = nx * ny
    total_tiles = req.batch_images * tile_count

    patches_per_axis = req.tile_size // req.patch_size
    patches_per_tile = patches_per_axis * patches_per_axis
    merged_per_axis = (patches_per_axis + req.merge_ratio - 1) // req.merge_ratio
    post_merge_tokens_per_tile = merged_per_axis * merged_per_axis

    pre_merge_per_image = tile_count * patches_per_tile
    post_merge_per_image = tile_count * post_merge_tokens_per_tile
    kept_float = _safe_float(post_merge_per_image, "post_merge_tokens_per_image") * (1.0 - drop_ratio)
    kept_per_image = max(1, min(post_merge_per_image, int(math.floor(kept_float + 1e-12))))

    pre_merge_total = pre_merge_per_image * req.batch_images
    post_merge_total = post_merge_per_image * req.batch_images
    kept_total = kept_per_image * req.batch_images

    pre_attn_work = pre_merge_per_image * pre_merge_per_image
    post_attn_work = kept_per_image * kept_per_image
    attn_reduction = max(
        1.0,
        _safe_float(pre_attn_work, "pre_attn_work") / _safe_float(post_attn_work, "post_attn_work"),
    )

    d = req.hidden_dim
    s_tile = patches_per_tile
    # Per layer: QKV+O = 8*S*d^2, attn QK^T+AV = 4*S^2*d, FFN (4d) = 16*S*d^2.
    flops_per_tile_layer = 24 * s_tile * d * d + 4 * s_tile * s_tile * d
    vit_encoder_flops = req.n_layers * total_tiles * flops_per_tile_layer
    mmproj_proj_flops = 2 * kept_total * d * d
    prefill_flops = vit_encoder_flops + mmproj_proj_flops

    # Peak FP16 working activations: 6*d workspace per patch token + attn scores + projector output.
    n_heads = max(1, d // 64)
    hidden_work_bytes_per_image = 6 * tile_count * patches_per_tile * d * FP16_BYTES
    attn_score_bytes_per_image = tile_count * n_heads * patches_per_tile * patches_per_tile * FP16_BYTES
    proj_out_bytes_per_image = kept_per_image * d * FP16_BYTES
    per_image_bytes = (
        hidden_work_bytes_per_image + attn_score_bytes_per_image + proj_out_bytes_per_image
    )
    activation_bytes = per_image_bytes * req.batch_images
    io_bytes = (
        tile_count * req.batch_images * req.tile_size * req.tile_size * 3 * FP16_BYTES
        + kept_total * d * FP16_BYTES
    )

    device_vram_bytes = int(math.floor(vram_gib * BYTES_PER_GIB))
    feasible = activation_bytes <= device_vram_bytes
    max_images_per_chunk = device_vram_bytes // per_image_bytes if per_image_bytes > 0 else 0

    activation_gib = _safe_float(activation_bytes, "activation_bytes") / BYTES_PER_GIB
    prefill_flops_f = _safe_float(prefill_flops, "prefill_flops")
    io_bytes_f = _safe_float(io_bytes, "io_bytes")
    est_compute_ms = prefill_flops_f / (fp16_tflops * 1e9)
    est_mem_ms = io_bytes_f / (mem_bw_gbps * 1e6)
    est_prefill_ms = max(est_compute_ms, est_mem_ms)

    return {
        "schema": SCHEMA,
        "modality": "vision_vit",
        "status": "FEASIBLE" if feasible else "INFEASIBLE_VRAM",
        "feasible": feasible,
        "device": device.name,
        "vendor": device.vendor,
        "has_coopmat": device.has_coopmat,
        "shmem_cap_bytes": _effective_shmem_bytes(device),
        "tile_grid": {
            "nx": nx,
            "ny": ny,
            "tile_count": tile_count,
            "raw_nx": raw_nx,
            "raw_ny": raw_ny,
            "capped_by_max_tiles": capped,
            "tile_size": req.tile_size,
            "patch_size": req.patch_size,
            "patches_per_tile": patches_per_tile,
        },
        "tokens": {
            "merge_ratio": req.merge_ratio,
            "merge_area_factor": req.merge_ratio * req.merge_ratio,
            "token_drop_ratio": drop_ratio,
            "pre_merge_per_image": pre_merge_per_image,
            "post_merge_per_image": post_merge_per_image,
            "kept_per_image": kept_per_image,
            "pre_merge_total": pre_merge_total,
            "post_merge_total": post_merge_total,
            "kept_total": kept_total,
            "attention_cost_reduction_ratio": round(attn_reduction, 6),
        },
        "prefill": {
            "batch_images": req.batch_images,
            "total_tiles": total_tiles,
            "n_layers": req.n_layers,
            "hidden_dim": req.hidden_dim,
            "vit_encoder_flops": vit_encoder_flops,
            "mmproj_proj_flops": mmproj_proj_flops,
            "total_flops": prefill_flops,
            "activation_bytes": activation_bytes,
            "activation_gib": round(activation_gib, 6),
            "io_bytes": io_bytes,
            "vram_limit_bytes": device_vram_bytes,
            "max_images_per_chunk": max_images_per_chunk,
            "estimated_compute_ms": round(est_compute_ms, 6),
            "estimated_mem_ms": round(est_mem_ms, 6),
            "estimated_prefill_ms": round(est_prefill_ms, 6),
        },
    }


def _choose_conv_tile(
    device: DeviceVulkanProfile,
    dtype_bytes: int,
    effective_shmem_bytes: int,
) -> tuple[int, int, int, int]:
    """Select (bm, bn, bk, tile_shmem_bytes) within effective_shmem_bytes."""
    candidates = (
        _CONV_TILE_CANDIDATES_COOPMAT
        if device.has_coopmat
        else _CONV_TILE_CANDIDATES_SCALAR
    )
    for bm, bn, bk in candidates:
        shmem_bytes = (bm + bn) * bk * dtype_bytes
        if shmem_bytes <= effective_shmem_bytes:
            return bm, bn, bk, shmem_bytes
    # Guaranteed <= 16 KiB because MIN_SHMEM_BYTES == 16384 and max dtype_bytes == 4.
    bm, bn, bk = (32, 16, 16)
    return bm, bn, bk, (bm + bn) * bk * dtype_bytes


def plan_conv_split_k(req: ConvSplitKRequest, device: DeviceVulkanProfile) -> dict[str, Any]:
    """Plan implicit-GEMM (M, N, K) and split-K factor for Conv2d/Conv3d."""
    _validate_conv_req(req)
    _validate_device(device)

    vram_gib = _strict_positive_float(device.vram_gib, "device.vram_gib")
    fp16_tflops = _strict_positive_float(device.fp16_tflops, "device.fp16_tflops")
    mem_bw_gbps = _strict_positive_float(device.mem_bw_gbps, "device.mem_bw_gbps")

    out_h = (req.spatial_h + req.stride - 1) // req.stride
    out_w = (req.spatial_w + req.stride - 1) // req.stride
    out_d = (req.spatial_d + req.stride - 1) // req.stride
    conv_rank = 3 if (req.spatial_d > 1 or req.kernel_d > 1) else 2

    m = req.out_ch
    n = req.batch * out_d * out_h * out_w
    k = req.in_ch * req.kernel_d * req.kernel_h * req.kernel_w

    effective_shmem_bytes = _effective_shmem_bytes(device)
    bm, bn, bk, tile_shmem_bytes = _choose_conv_tile(
        device, req.dtype_bytes, effective_shmem_bytes
    )
    m_tiles = (m + bm - 1) // bm
    n_tiles = (n + bn - 1) // bn
    k_tiles = (k + bk - 1) // bk
    base_workgroups = m_tiles * n_tiles

    scale, min_wgs, max_wgs = _VENDOR_WG_TARGET_SCALE[device.vendor]
    target_wgs = max(min_wgs, min(max_wgs, int(round(fp16_tflops * scale))))

    device_vram_bytes = int(math.floor(vram_gib * BYTES_PER_GIB))
    io_bytes = (m * k + n * k + m * n) * req.dtype_bytes
    workspace_budget = max(0, device_vram_bytes - io_bytes)
    workspace_budget = min(workspace_budget, device_vram_bytes // 2)

    total_flops = 2 * m * n * k
    total_flops_f = _safe_float(total_flops, "total_flops")
    io_bytes_f = _safe_float(io_bytes, "io_bytes")
    peak_compute_ms = total_flops_f / (fp16_tflops * 1e9)
    mem_ms = io_bytes_f / (mem_bw_gbps * 1e6)

    base_occ = min(1.0, _safe_float(base_workgroups, "base_workgroups") / target_wgs)
    base_ms = max(peak_compute_ms / base_occ, mem_ms)

    best_split_k = 1
    best_ms = base_ms
    best_workspace_bytes = 0
    best_occ = base_occ

    feasible = io_bytes <= device_vram_bytes
    if feasible and base_workgroups < target_wgs:
        cand = 2
        while cand <= MAX_SPLIT_K and cand <= k_tiles:
            ws_bytes = cand * m * n * FP32_BYTES
            if ws_bytes > workspace_budget:
                break
            occ = min(1.0, _safe_float(base_workgroups * cand, "split_workgroups") / target_wgs)
            ws_f = _safe_float(ws_bytes, "workspace_bytes")
            # Write partials once + read once during reduction.
            reduction_ms = (2.0 * ws_f) / (mem_bw_gbps * 1e6)
            cand_ms = max(peak_compute_ms / occ, mem_ms) + reduction_ms
            if cand_ms < best_ms:
                best_split_k = cand
                best_ms = cand_ms
                best_workspace_bytes = ws_bytes
                best_occ = occ
            if base_workgroups * cand >= target_wgs:
                break
            cand *= 2

    speedup = max(1.0, base_ms / best_ms) if best_ms > 0.0 else 1.0
    modality = "diffusion_unet_dit" if conv_rank == 3 or (req.spatial_h > 1 and req.spatial_w > 1) else "audio_whisper"

    return {
        "schema": SCHEMA,
        "modality": modality,
        "conv_rank": conv_rank,
        "padding_mode": "same_ceil",
        "status": "FEASIBLE" if feasible else "INFEASIBLE_VRAM",
        "feasible": feasible,
        "device": device.name,
        "vendor": device.vendor,
        "has_coopmat": device.has_coopmat,
        "output_shape": {
            "batch": req.batch,
            "out_ch": req.out_ch,
            "out_d": out_d,
            "out_h": out_h,
            "out_w": out_w,
        },
        "implicit_gemm": {
            "M": m,
            "N": n,
            "K": k,
            "dtype_bytes": req.dtype_bytes,
            "total_flops": total_flops,
            "io_bytes": io_bytes,
        },
        "tiling": {
            "bm": bm,
            "bn": bn,
            "bk": bk,
            "m_tiles": m_tiles,
            "n_tiles": n_tiles,
            "k_tiles": k_tiles,
            "tile_shmem_bytes": tile_shmem_bytes,
            "shmem_cap_bytes": effective_shmem_bytes,
        },
        "split_k": {
            "factor": best_split_k,
            "base_workgroups": base_workgroups,
            "split_workgroups": base_workgroups * best_split_k,
            "target_workgroups": target_wgs,
            "workspace_bytes": best_workspace_bytes,
            "vram_limit_bytes": device_vram_bytes,
            "base_occupancy": round(base_occ, 6),
            "split_occupancy": round(best_occ, 6),
            "base_ms": round(base_ms, 6),
            "split_ms": round(best_ms, 6),
            "estimated_speedup": round(speedup, 6),
        },
    }


def plan_group_norm_dispatch(req: GroupNormRequest, device: DeviceVulkanProfile) -> dict[str, Any]:
    """Select subgroup-fused vs two-pass Welford GroupNorm within shmem limits."""
    _validate_groupnorm_req(req)
    _validate_device(device)

    vram_gib = _strict_positive_float(device.vram_gib, "device.vram_gib")
    effective_shmem_bytes = _effective_shmem_bytes(device)
    subgroup_size = _VENDOR_SUBGROUP_SIZE[device.vendor]
    workgroup_size = 256 if device.vendor != "intel" else 128
    num_subgroups = max(1, workgroup_size // subgroup_size)
    reduction_scratch_bytes = num_subgroups * WELFORD_SCRATCH_BYTES_PER_SUBGROUP

    channels_per_group = req.channels // req.num_groups
    group_size = channels_per_group * req.spatial_elements
    total_elements = req.batch * req.channels * req.spatial_elements

    fused_shmem_bytes = group_size * FP32_BYTES + reduction_scratch_bytes
    if fused_shmem_bytes <= effective_shmem_bytes:
        mode = "subgroup_fused"
        passes = 1
        workgroup_shmem = fused_shmem_bytes
    else:
        mode = "two_pass_welford"
        passes = 2
        workgroup_shmem = reduction_scratch_bytes

    if workgroup_shmem > effective_shmem_bytes or workgroup_shmem > device.shmem_bytes:
        raise ValueError(
            f"computed workgroup_shmem ({workgroup_shmem}) exceeds device shmem cap ({effective_shmem_bytes})"
        )

    # Conservative FP32 input + output tensor footprint.
    io_bytes = 2 * total_elements * FP32_BYTES
    device_vram_bytes = int(math.floor(vram_gib * BYTES_PER_GIB))
    feasible = io_bytes <= device_vram_bytes
    _safe_float(io_bytes, "io_bytes")

    return {
        "schema": SCHEMA,
        "modality": "diffusion_unet_dit",
        "status": "FEASIBLE" if feasible else "INFEASIBLE_VRAM",
        "feasible": feasible,
        "device": device.name,
        "vendor": device.vendor,
        "dispatch_mode": mode,
        "passes": passes,
        "workgroups": req.batch * req.num_groups,
        "workgroup_size": workgroup_size,
        "subgroup_size": subgroup_size,
        "num_subgroups": num_subgroups,
        "channels_per_group": channels_per_group,
        "group_size": group_size,
        "total_elements": total_elements,
        "workgroup_shmem": workgroup_shmem,
        "fused_shmem_required": fused_shmem_bytes,
        "reduction_scratch_bytes": reduction_scratch_bytes,
        "shmem_cap_bytes": effective_shmem_bytes,
        "io_bytes": io_bytes,
        "vram_limit_bytes": device_vram_bytes,
    }


def build_dropin_vulkan_profile(target: str, device: DeviceVulkanProfile) -> dict[str, Any]:
    """Build safe Vulkan env overrides and readiness checklist for drop-in hosts."""
    _strict_enum(target, "target", VALID_DROPIN_TARGETS)
    _validate_device(device)

    spec = _DROPIN_SPECS[target]
    effective_shmem_bytes = _effective_shmem_bytes(device)
    env_overrides: dict[str, str] = {
        "SANDRUNE_DISABLE_PIPELINE_CACHE": "0",
    }

    checklist: list[dict[str, str]] = [
        {
            "check": "libggml_vulkan_abi",
            "status": "REQUIRED",
            "detail": f"Verify {target} loads SandRunes libggml-vulkan.so matching host ABI.",
        },
        {
            "check": "shmem_cap",
            "status": "PASS",
            "detail": f"Effective workgroup shared memory cap set to {effective_shmem_bytes} bytes.",
        },
        {
            "check": "pipeline_cache_atomic",
            "status": "PASS",
            "detail": "Crash-atomic VkPipelineCache persistence remains enabled.",
        },
        {
            "check": "target_build_flags",
            "status": "RECOMMENDED",
            "detail": "Build target with " + " ".join(spec["build_flags"]) + ".",
        },
    ]

    if device.vendor == "apple_agx":
        env_overrides["SANDRUNE_PUSH_DESCRIPTORS"] = "1"
        env_overrides["GGML_VK_AGX_ID_BK"] = "32"
        if device.has_coopmat:
            env_overrides["HK_ENABLE_COOPMAT"] = "1"
            env_overrides["SANDRUNE_COOPMAT"] = "1"
            checklist.append({
                "check": "honeykrisp_coopmat_optin",
                "status": "REQUIRED",
                "detail": "Set VK_DRIVER_FILES to an isolated Mesa Honeykrisp ICD; never modify /usr Mesa.",
            })
        else:
            env_overrides["GGML_VK_DISABLE_COOPMAT"] = "1"
            checklist.append({
                "check": "honeykrisp_scalar_fallback",
                "status": "PASS",
                "detail": "Coopmat disabled because device profile reports has_coopmat=False.",
            })
        checklist.append({
            "check": "honeykrisp_32kib_cap",
            "status": "PASS",
            "detail": f"Honeykrisp shared memory capped at {effective_shmem_bytes} bytes (<= {HONEYKRISP_SHMEM_CAP_BYTES}).",
        })
    else:
        if not device.has_coopmat:
            env_overrides["GGML_VK_DISABLE_COOPMAT"] = "1"
            checklist.append({
                "check": "coopmat_fallback",
                "status": "PASS",
                "detail": "Coopmat disabled because device profile reports has_coopmat=False.",
            })
        else:
            checklist.append({
                "check": "coopmat_available",
                "status": "PASS",
                "detail": "Vendor Vulkan cooperative matrix enabled without Honeykrisp opt-in flag.",
            })

    return {
        "schema": SCHEMA,
        "target": target,
        "modality": spec["modality"],
        "library": "libggml-vulkan.so",
        "device": device.name,
        "vendor": device.vendor,
        "has_coopmat": device.has_coopmat,
        "shmem_cap_bytes": effective_shmem_bytes,
        "env_overrides": dict(sorted(env_overrides.items())),
        "build_flags": list(spec["build_flags"]),
        "recommended_ops": list(spec["recommended_ops"]),
        "notes": spec["notes"],
        "readiness_checklist": checklist,
    }


_MTMD_PROMPT_RE = re.compile(r"prompt eval time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)
_MTMD_EVAL_RE = re.compile(r"(?<!prompt )eval time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)
_MTMD_TOTAL_RE = re.compile(r"total time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)

MtmdRunner = Callable[[list[str], Mapping[str, str], float], tuple[int, str, str]]


def _resolve_executable(binary: str) -> str | None:
    path = Path(binary)
    if path.is_absolute() or os.sep in binary:
        return str(path) if (path.is_file() and os.access(path, os.X_OK)) else None
    return shutil.which(binary)


def _spawn_capture(
    argv: list[str],
    env: Mapping[str, str],
    timeout_s: float,
) -> tuple[int, str, str]:
    """Run argv without importing subprocess or invoking a shell."""
    exe = _resolve_executable(argv[0])
    if exe is None:
        return 127, "", f"executable not found: {argv[0]}"

    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    pid = -1
    try:
        file_actions = [
            (os.POSIX_SPAWN_CLOSE, out_r),
            (os.POSIX_SPAWN_CLOSE, err_r),
            (os.POSIX_SPAWN_DUP2, out_w, 1),
            (os.POSIX_SPAWN_DUP2, err_w, 2),
            (os.POSIX_SPAWN_CLOSE, out_w),
            (os.POSIX_SPAWN_CLOSE, err_w),
        ]
        pid = os.posix_spawn(exe, argv, dict(env), file_actions=file_actions)
        os.close(out_w)
        out_w = -1
        os.close(err_w)
        err_w = -1

        os.set_blocking(out_r, False)
        os.set_blocking(err_r, False)
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        open_fds: dict[int, list[bytes]] = {out_r: out_chunks, err_r: err_chunks}
        deadline = time.monotonic() + timeout_s
        status: int | None = None
        timed_out = False

        while open_fds or status is None:
            if status is None and time.monotonic() >= deadline:
                timed_out = True
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                grace_end = time.monotonic() + 1.0
                while status is None and time.monotonic() < grace_end:
                    wpid, wstatus = os.waitpid(pid, os.WNOHANG)
                    if wpid == pid:
                        status = wstatus
                        break
                    time.sleep(0.02)
                if status is None:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    _, status = os.waitpid(pid, 0)
                break

            if open_fds:
                ready, _, _ = select.select(list(open_fds.keys()), [], [], 0.05)
                for fd in ready:
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        open_fds.pop(fd, None)
                    else:
                        open_fds[fd].append(chunk)
            else:
                time.sleep(0.02)

            if status is None:
                wpid, wstatus = os.waitpid(pid, os.WNOHANG)
                if wpid == pid:
                    status = wstatus

        if status is None:
            _, status = os.waitpid(pid, 0)
        rc = 124 if timed_out else (
            os.waitstatus_to_exitcode(status)
            if hasattr(os, "waitstatus_to_exitcode")
            else (status >> 8)
        )
        stdout = b"".join(out_chunks).decode("utf-8", errors="replace")
        stderr = b"".join(err_chunks).decode("utf-8", errors="replace")
        if timed_out:
            stderr = (stderr + "\nTIMEOUT").strip()
        return rc, stdout, stderr
    finally:
        for fd in (out_r, out_w, err_r, err_w):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass


def _parse_mtmd_timings(text: str) -> dict[str, float | None]:
    def _extract(pattern: re.Pattern[str]) -> float | None:
        m = pattern.search(text)
        if not m:
            return None
        try:
            val = float(m.group(1))
        except ValueError:
            return None
        return val if math.isfinite(val) else None

    return {
        "prompt_ms": _extract(_MTMD_PROMPT_RE),
        "eval_ms": _extract(_MTMD_EVAL_RE),
        "total_ms": _extract(_MTMD_TOTAL_RE),
    }


def run_mtmd_ab(
    model_path: str | Path,
    mmproj_path: str | Path,
    image_path: str | Path,
    *,
    prompt: str = "Describe this image.",
    mtmd_bin: str = "llama-mtmd-cli",
    stride: int = 2,
    n_predict: int = 32,
    reps: int = 2,
    timeout_s: float = 120.0,
    extra_args: list[str] | None = None,
    base_env: Mapping[str, str] | None = None,
    runner: MtmdRunner | None = None,
) -> dict[str, Any]:
    """Run symmetric ABBA latency benchmark for KE-13 ViT token merging.

    Does not mutate os.environ and fails closed on missing inputs or errors.
    """
    _strict_int(stride, "stride", min_value=2, allowed=(2,))
    _strict_int(n_predict, "n_predict", min_value=1, max_value=4096)
    _strict_int(reps, "reps", min_value=1, max_value=20)
    timeout = _strict_positive_float(timeout_s, "timeout_s")
    clean_prompt = _strict_nonempty_str(prompt, "prompt")
    clean_bin = _strict_nonempty_str(mtmd_bin, "mtmd_bin")
    if extra_args is not None:
        if not isinstance(extra_args, list):
            raise ValueError("extra_args must be a list of strings")
        for idx, arg in enumerate(extra_args):
            _strict_nonempty_str(arg, f"extra_args[{idx}]")

    model_p = Path(model_path)
    mmproj_p = Path(mmproj_path)
    image_p = Path(image_path)

    for status, path in (
        ("MISSING_MODEL", model_p),
        ("MISSING_MMPROJ", mmproj_p),
        ("MISSING_IMAGE", image_p),
    ):
        if not path.is_file():
            return {
                "schema": SCHEMA,
                "status": status,
                "path": str(path),
                "stride": stride,
                "reps": reps,
                "stock_ms": None,
                "merge_ms": None,
                "speedup": None,
                "runs": [],
            }

    if runner is None and _resolve_executable(clean_bin) is None:
        return {
            "schema": SCHEMA,
            "status": "MISSING_BINARY",
            "binary": clean_bin,
            "stride": stride,
            "reps": reps,
            "stock_ms": None,
            "merge_ms": None,
            "speedup": None,
            "runs": [],
        }

    exec_fn = runner if runner is not None else _spawn_capture
    argv = [
        clean_bin,
        "-m", str(model_p),
        "--mmproj", str(mmproj_p),
        "--image", str(image_p),
        "-p", clean_prompt,
        "-n", str(n_predict),
        "--temp", "0",
    ]
    if extra_args:
        argv.extend(extra_args)

    parent_env = dict(os.environ if base_env is None else base_env)
    schedule = [("stock", 1), ("merge", stride), ("merge", stride), ("stock", 1)] * reps
    runs: list[dict[str, Any]] = []
    stock_times: list[float] = []
    merge_times: list[float] = []
    failed = False

    for idx, (label, cur_stride) in enumerate(schedule):
        run_env = dict(parent_env)
        if cur_stride == 1:
            run_env.pop("SANDRUNE_VIT_TOKEN_MERGE_STRIDE", None)
        else:
            run_env["SANDRUNE_VIT_TOKEN_MERGE_STRIDE"] = str(cur_stride)

        t0 = time.perf_counter()
        rc, stdout, stderr = exec_fn(list(argv), run_env, timeout)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        timings = _parse_mtmd_timings((stdout or "") + "\n" + (stderr or ""))

        runs.append({
            "index": idx,
            "label": label,
            "stride": cur_stride,
            "rc": rc,
            "wall_ms": round(wall_ms, 6),
            "prompt_ms": timings["prompt_ms"],
            "eval_ms": timings["eval_ms"],
            "total_ms": timings["total_ms"],
            "stdout_tail": (stdout or "")[-300:],
            "stderr_tail": (stderr or "")[-300:],
        })
        if rc != 0:
            failed = True
            continue
        metric_ms = timings["total_ms"] if timings["total_ms"] is not None else wall_ms
        if label == "stock":
            stock_times.append(metric_ms)
        else:
            merge_times.append(metric_ms)

    stock_med = statistics.median(stock_times) if stock_times else None
    merge_med = statistics.median(merge_times) if merge_times else None
    speedup = (
        round(stock_med / merge_med, 6)
        if (stock_med is not None and merge_med is not None and merge_med > 0.0)
        else None
    )
    return {
        "schema": SCHEMA,
        "status": "RUN_FAILED" if failed else "OK",
        "binary": clean_bin,
        "model": str(model_p),
        "mmproj": str(mmproj_p),
        "image": str(image_p),
        "stride": stride,
        "reps": reps,
        "stock_ms": round(stock_med, 6) if stock_med is not None else None,
        "merge_ms": round(merge_med, 6) if merge_med is not None else None,
        "speedup": speedup,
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
    if text == "true":
        return True
    if text == "false":
        return False
    raise ValueError(f"{name} must be 'true' or 'false', got {raw!r}")


def _load_json_arg(inline_json: str | None, file_path: str | None, label: str) -> Mapping[str, Any]:
    if inline_json is not None and file_path is not None:
        raise ValueError(f"specify only one of --{label}-json or --{label}-file")
    if inline_json is not None:
        raw = inline_json
    elif file_path is not None:
        path_text = _strict_nonempty_str(file_path, f"{label}_file")
        raw = Path(path_text).read_text(encoding="utf-8")
    else:
        raise ValueError(f"missing --{label}-json or --{label}-file")
    data = strict_json_loads(raw)
    if not isinstance(data, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return data


def _device_from_mapping(data: Any) -> DeviceVulkanProfile:
    m = _check_mapping_keys(data, _DEVICE_FIELDS, "device")
    return DeviceVulkanProfile(
        name=m["name"],
        vendor=m["vendor"],
        vram_gib=m["vram_gib"],
        fp16_tflops=m["fp16_tflops"],
        mem_bw_gbps=m["mem_bw_gbps"],
        shmem_bytes=m["shmem_bytes"],
        has_coopmat=m["has_coopmat"],
    )


def _vision_from_mapping(data: Any) -> VisionTilingRequest:
    m = _check_mapping_keys(data, _VISION_FIELDS, "vision_request")
    return VisionTilingRequest(
        width=m["width"],
        height=m["height"],
        patch_size=m["patch_size"],
        tile_size=m["tile_size"],
        max_tiles=m["max_tiles"],
        merge_ratio=m["merge_ratio"],
        hidden_dim=m["hidden_dim"],
        n_layers=m["n_layers"],
        batch_images=m["batch_images"],
        token_drop_ratio=m["token_drop_ratio"],
    )


def _conv_from_mapping(data: Any) -> ConvSplitKRequest:
    m = _check_mapping_keys(data, _CONV_FIELDS, "conv_request")
    return ConvSplitKRequest(
        batch=m["batch"],
        in_ch=m["in_ch"],
        out_ch=m["out_ch"],
        spatial_h=m["spatial_h"],
        spatial_w=m["spatial_w"],
        spatial_d=m["spatial_d"],
        kernel_h=m["kernel_h"],
        kernel_w=m["kernel_w"],
        kernel_d=m["kernel_d"],
        stride=m["stride"],
        dtype_bytes=m["dtype_bytes"],
    )


def _groupnorm_from_mapping(data: Any) -> GroupNormRequest:
    m = _check_mapping_keys(data, _GROUPNORM_FIELDS, "groupnorm_request")
    return GroupNormRequest(
        batch=m["batch"],
        channels=m["channels"],
        num_groups=m["num_groups"],
        spatial_elements=m["spatial_elements"],
    )


class _StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise ValueError(message)


def _add_device_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device-json", default=None, help="Strict JSON object for DeviceVulkanProfile")
    parser.add_argument("--device-file", default=None, help="Path to JSON file for DeviceVulkanProfile")
    parser.add_argument("--device-name", default=None)
    parser.add_argument("--vendor", default=None)
    parser.add_argument("--vram-gib", default=None)
    parser.add_argument("--fp16-tflops", default=None)
    parser.add_argument("--mem-bw-gbps", default=None)
    parser.add_argument("--shmem-bytes", default=None)
    parser.add_argument("--has-coopmat", default=None, help="true or false")


def _resolve_device_arg(args: argparse.Namespace) -> DeviceVulkanProfile:
    if args.device_json is not None or args.device_file is not None:
        return _device_from_mapping(_load_json_arg(args.device_json, args.device_file, "device"))
    return DeviceVulkanProfile(
        name=args.device_name if args.device_name is not None else "apple-m1-hk",
        vendor=args.vendor if args.vendor is not None else "apple_agx",
        vram_gib=_parse_cli_float(args.vram_gib, "vram_gib") if args.vram_gib is not None else 16.0,
        fp16_tflops=_parse_cli_float(args.fp16_tflops, "fp16_tflops") if args.fp16_tflops is not None else 2.6,
        mem_bw_gbps=_parse_cli_float(args.mem_bw_gbps, "mem_bw_gbps") if args.mem_bw_gbps is not None else 68.25,
        shmem_bytes=_parse_cli_int(args.shmem_bytes, "shmem_bytes") if args.shmem_bytes is not None else HONEYKRISP_SHMEM_CAP_BYTES,
        has_coopmat=_parse_cli_bool(args.has_coopmat, "has_coopmat") if args.has_coopmat is not None else True,
    )


def _format_summary(cmd: str, result: Mapping[str, Any]) -> str:
    if cmd == "vit":
        tg = result["tile_grid"]
        tk = result["tokens"]
        pf = result["prefill"]
        return (
            f"status={result['status']} grid={tg['nx']}x{tg['ny']} "
            f"tokens={tk['pre_merge_total']}->{tk['kept_total']} "
            f"attn_reduction={tk['attention_cost_reduction_ratio']}x "
            f"activation_gib={pf['activation_gib']}"
        )
    if cmd == "conv":
        gemm = result["implicit_gemm"]
        sk = result["split_k"]
        return (
            f"status={result['status']} conv{result['conv_rank']}d "
            f"MNK=({gemm['M']},{gemm['N']},{gemm['K']}) "
            f"split_k={sk['factor']} speedup={sk['estimated_speedup']}x"
        )
    if cmd == "groupnorm":
        return (
            f"status={result['status']} mode={result['dispatch_mode']} "
            f"passes={result['passes']} shmem={result['workgroup_shmem']}/{result['shmem_cap_bytes']}"
        )
    if cmd == "ab":
        return (
            f"status={result['status']} stride={result['stride']} reps={result['reps']} "
            f"stock_ms={result['stock_ms']} merge_ms={result['merge_ms']} speedup={result['speedup']}"
        )
    env_pairs = " ".join(f"{k}={v}" for k, v in result["env_overrides"].items())
    return f"target={result['target']} lib={result['library']} shmem_cap={result['shmem_cap_bytes']} env=[{env_pairs}]"


def _build_parser() -> _StrictArgumentParser:
    parser = _StrictArgumentParser(
        prog="multimodal_planner",
        description="KE-13 multimodal, audio, and diffusion Vulkan kernel/tiling planner",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_vit = sub.add_parser("vit", help="Plan ViT tiling and batched mmproj prefill")
    _add_device_args(p_vit)
    p_vit.add_argument("--request-json", default=None)
    p_vit.add_argument("--request-file", default=None)
    p_vit.add_argument("--width", default=None)
    p_vit.add_argument("--height", default=None)
    p_vit.add_argument("--patch-size", default=None)
    p_vit.add_argument("--tile-size", default=None)
    p_vit.add_argument("--max-tiles", default=None)
    p_vit.add_argument("--merge-ratio", default=None)
    p_vit.add_argument("--hidden-dim", default=None)
    p_vit.add_argument("--n-layers", default=None)
    p_vit.add_argument("--batch-images", default=None)
    p_vit.add_argument("--token-drop-ratio", default=None)
    p_vit.add_argument("--json", action="store_true")

    p_conv = sub.add_parser("conv", help="Plan Conv2d/Conv3d implicit-GEMM split-K")
    _add_device_args(p_conv)
    p_conv.add_argument("--request-json", default=None)
    p_conv.add_argument("--request-file", default=None)
    p_conv.add_argument("--batch", default=None)
    p_conv.add_argument("--in-ch", default=None)
    p_conv.add_argument("--out-ch", default=None)
    p_conv.add_argument("--spatial-h", default=None)
    p_conv.add_argument("--spatial-w", default=None)
    p_conv.add_argument("--spatial-d", default="1")
    p_conv.add_argument("--kernel-h", default=None)
    p_conv.add_argument("--kernel-w", default=None)
    p_conv.add_argument("--kernel-d", default="1")
    p_conv.add_argument("--stride", default="1")
    p_conv.add_argument("--dtype-bytes", default="2")
    p_conv.add_argument("--json", action="store_true")

    p_gn = sub.add_parser("groupnorm", help="Plan GroupNorm dispatch")
    _add_device_args(p_gn)
    p_gn.add_argument("--request-json", default=None)
    p_gn.add_argument("--request-file", default=None)
    p_gn.add_argument("--batch", default=None)
    p_gn.add_argument("--channels", default=None)
    p_gn.add_argument("--num-groups", default=None)
    p_gn.add_argument("--spatial-elements", default=None)
    p_gn.add_argument("--json", action="store_true")

    p_drop = sub.add_parser("dropin", help="Build drop-in Vulkan profile")
    _add_device_args(p_drop)
    p_drop.add_argument("--target", required=True)
    p_drop.add_argument("--json", action="store_true")

    p_ab = sub.add_parser("ab", help="Run symmetric ABBA mtmd ViT token-merge benchmark")
    p_ab.add_argument("--model", required=True)
    p_ab.add_argument("--mmproj", required=True)
    p_ab.add_argument("--image", required=True)
    p_ab.add_argument("--prompt", default="Describe this image.")
    p_ab.add_argument("--mtmd-bin", default="llama-mtmd-cli")
    p_ab.add_argument("--stride", default="2")
    p_ab.add_argument("--n-predict", default="32")
    p_ab.add_argument("--reps", default="2")
    p_ab.add_argument("--timeout-s", default="120.0")
    p_ab.add_argument("--json", action="store_true")

    return parser


def _require_flag(val: str | None, name: str) -> str:
    if val is None:
        raise ValueError(f"missing required option --{name.replace('_', '-')}")
    return val


def main(argv: list[str] | None = None) -> int:
    try:
        parser = _build_parser()
        args = parser.parse_args(argv)
        cmd = args.command
        device = _resolve_device_arg(args) if cmd != "ab" else None

        if cmd == "vit":
            if args.request_json is not None or args.request_file is not None:
                req = _vision_from_mapping(_load_json_arg(args.request_json, args.request_file, "request"))
            else:
                req = VisionTilingRequest(
                    width=_parse_cli_int(_require_flag(args.width, "width"), "width"),
                    height=_parse_cli_int(_require_flag(args.height, "height"), "height"),
                    patch_size=_parse_cli_int(_require_flag(args.patch_size, "patch_size"), "patch_size"),
                    tile_size=_parse_cli_int(_require_flag(args.tile_size, "tile_size"), "tile_size"),
                    max_tiles=_parse_cli_int(_require_flag(args.max_tiles, "max_tiles"), "max_tiles"),
                    merge_ratio=_parse_cli_int(_require_flag(args.merge_ratio, "merge_ratio"), "merge_ratio"),
                    hidden_dim=_parse_cli_int(_require_flag(args.hidden_dim, "hidden_dim"), "hidden_dim"),
                    n_layers=_parse_cli_int(_require_flag(args.n_layers, "n_layers"), "n_layers"),
                    batch_images=_parse_cli_int(_require_flag(args.batch_images, "batch_images"), "batch_images"),
                    token_drop_ratio=_parse_cli_float(
                        _require_flag(args.token_drop_ratio, "token_drop_ratio"), "token_drop_ratio"
                    ),
                )
            result = plan_vit_tiling(req, device)
        elif cmd == "conv":
            if args.request_json is not None or args.request_file is not None:
                req = _conv_from_mapping(_load_json_arg(args.request_json, args.request_file, "request"))
            else:
                req = ConvSplitKRequest(
                    batch=_parse_cli_int(_require_flag(args.batch, "batch"), "batch"),
                    in_ch=_parse_cli_int(_require_flag(args.in_ch, "in_ch"), "in_ch"),
                    out_ch=_parse_cli_int(_require_flag(args.out_ch, "out_ch"), "out_ch"),
                    spatial_h=_parse_cli_int(_require_flag(args.spatial_h, "spatial_h"), "spatial_h"),
                    spatial_w=_parse_cli_int(_require_flag(args.spatial_w, "spatial_w"), "spatial_w"),
                    spatial_d=_parse_cli_int(_require_flag(args.spatial_d, "spatial_d"), "spatial_d"),
                    kernel_h=_parse_cli_int(_require_flag(args.kernel_h, "kernel_h"), "kernel_h"),
                    kernel_w=_parse_cli_int(_require_flag(args.kernel_w, "kernel_w"), "kernel_w"),
                    kernel_d=_parse_cli_int(_require_flag(args.kernel_d, "kernel_d"), "kernel_d"),
                    stride=_parse_cli_int(_require_flag(args.stride, "stride"), "stride"),
                    dtype_bytes=_parse_cli_int(_require_flag(args.dtype_bytes, "dtype_bytes"), "dtype_bytes"),
                )
            result = plan_conv_split_k(req, device)
        elif cmd == "groupnorm":
            if args.request_json is not None or args.request_file is not None:
                req = _groupnorm_from_mapping(_load_json_arg(args.request_json, args.request_file, "request"))
            else:
                req = GroupNormRequest(
                    batch=_parse_cli_int(_require_flag(args.batch, "batch"), "batch"),
                    channels=_parse_cli_int(_require_flag(args.channels, "channels"), "channels"),
                    num_groups=_parse_cli_int(_require_flag(args.num_groups, "num_groups"), "num_groups"),
                    spatial_elements=_parse_cli_int(
                        _require_flag(args.spatial_elements, "spatial_elements"), "spatial_elements"
                    ),
                )
            result = plan_group_norm_dispatch(req, device)
        elif cmd == "dropin":
            result = build_dropin_vulkan_profile(args.target, device)
        elif cmd == "ab":
            result = run_mtmd_ab(
                args.model,
                args.mmproj,
                args.image,
                prompt=args.prompt,
                mtmd_bin=args.mtmd_bin,
                stride=_parse_cli_int(args.stride, "stride"),
                n_predict=_parse_cli_int(args.n_predict, "n_predict"),
                reps=_parse_cli_int(args.reps, "reps"),
                timeout_s=_parse_cli_float(args.timeout_s, "timeout_s"),
            )
        else:
            raise ValueError(f"unknown subcommand: {cmd!r}")

        if args.json:
            print(strict_json_dumps(result))
        else:
            print(_format_summary(cmd, result))
        return 0
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {_sanitize_error_line(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
