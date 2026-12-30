#!/usr/bin/env python3
"""
SV-13 + KV-15 + QT-05 + SV-11 + QT-13 + QT-14 + KE-06:
End-to-End Serve Auto-Configuration Engine for SandRunes.

Reads a real GGUF header + tensor descriptor table via
roofline_ceiling.read_gguf_header_and_tensors() and pairs it with a host
RAM/GPU profile to emit a complete, runnable llama-server argv + env map:
  - KV-15: SWA/hybrid cache policy (--swa-full vs ring-bounded -ctxcp/-cms)
  - QT-05: per-tensor -ot CPU/GPU placement overrides protecting embeddings,
           norms, and attention layers when UMA/VRAM is tight
  - QT-14: generalized lossless vocab tail cap (SANDRUNE_TARGET_VOCAB_LIMIT /
           SANDRUNE_DRAFT_VOCAB_LIMIT)
  - SV-11: warm-start & pipeline-cache env wiring (SANDRUNE_PIPELINE_CACHE,
           --cache-ram)
  - KE-06: unseen-chip bootstrap profile emitter (roof_device_anchors.v1 format)
  - QT-13: runnable convert / pull / run pipeline argv builder
  - SV-13: orchestrator combining all policies into a single AutoConfigPlan

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any, Sequence

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import roofline_ceiling  # noqa: E402
import sandrune_common  # noqa: E402

GIB = 1024.0 ** 3
MIB = 1024.0 ** 2
DEVICE_ANCHORS_PATH = _HERE / "design_space" / "roof_device_anchors.json"
VOCAB_CAP_FLOOR = 256
_LM_HEAD_NAMES = frozenset({"output.weight", "lm_head.weight"})
_BLK_RE = re.compile(r"^blk\.(\d+)\.")
_EXPERT_RE = re.compile(r"(?:^|\.)ffn_(?:gate|up|down|gate_up)_exps\.")
_ROUTED_EXPERT_CPU_OVERRIDE = r"\.ffn_(gate|up|down|gate_up)_exps\.=CPU"
_FFN_RE = re.compile(r"(?:^|\.)ffn_(?:gate|up|down|gate_up)\.")
_HYBRID_ARCHES = frozenset({
    "lfm2", "lfm2moe", "qwen35", "qwen35moe", "qwen4", "qwen4exp", "qwen4moe",
    "nemotron", "nemotron_h", "nemotron_h_moe", "mamba", "mamba2", "muse_glimmer",
})
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?::[A-Za-z0-9._-]+)?$")


def _reject_control_chars(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} contains invalid control characters")
    return value


def _safe_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "sandrune"


@dataclass(frozen=True)
class HostProfile:
    """Host RAM/GPU profile consumed by SV-13 auto-configuration and KE-06 bootstrap."""

    device_id: str
    label: str
    total_ram_gib: float
    vram_gib: float
    is_uma: bool
    vendor: str
    bw_gbs: float
    compute_tflops: float | None = None
    bw_is_empirical: bool = False
    compute_is_measured: bool = False
    gpu_cores: int | None = None
    os_name: str = ""
    arch: str = ""
    coopmat_available: bool = False
    vk_driver: str = ""


def _detect_total_ram_gib() -> float:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        sysctl_bin = "/usr/sbin/sysctl" if Path("/usr/sbin/sysctl").is_file() else "sysctl"
        try:
            out = subprocess.check_output([sysctl_bin, "-n", "hw.memsize"], text=True, timeout=3)
            val = int(out.strip())
            if val > 0:
                return round(val / GIB, 2)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        pg_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and pg_sz > 0:
            return round((pages * pg_sz) / GIB, 2)
    except (ValueError, OSError, AttributeError):
        pass
    return 16.0


def _read_dt_text(path: str) -> str:
    try:
        raw = Path(path).read_bytes()
        return raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip().lower()
    except OSError:
        return ""


def _detect_linux_silicon(arch: str, ram_gib: float) -> tuple[str, str, str, float, bool]:
    """Detect real Linux silicon instead of blindly assuming Honeykrisp on all ARM64."""
    dt_compat = _read_dt_text("/proc/device-tree/compatible")
    dt_model = _read_dt_text("/proc/device-tree/model")
    vk_files = os.environ.get("VK_DRIVER_FILES", "").lower()

    if arch in ("arm64", "aarch64"):
        if "apple," in dt_compat or "asahi" in vk_files or "honeykrisp" in vk_files:
            bw = 166.9 if ram_gib >= 16.0 else 62.3
            return ("honeykrisp", f"hk_{arch}_{int(round(ram_gib))}g", f"Apple Silicon Linux Honeykrisp {ram_gib:.0f} GiB", bw, True)
        if "nvidia,tegra" in dt_compat or "jetson" in dt_model or "orin" in dt_model:
            bw = 102.0 if ram_gib >= 16.0 else 68.0
            return ("nvidia", f"jetson_{arch}_{int(round(ram_gib))}g", f"NVIDIA Jetson Orin {ram_gib:.0f} GiB", bw, True)
        if "rockchip,rk3588" in dt_compat or "rk3588" in dt_model:
            return ("rockchip", f"rk3588_{int(round(ram_gib))}g", f"Rockchip RK3588 SBC {ram_gib:.0f} GiB", 34.0, True)
        if "raspberrypi," in dt_compat or "raspberry pi" in dt_model:
            bw = 17.0 if "5" in dt_model else 12.0
            return ("broadcom", f"rpi_{arch}_{int(round(ram_gib))}g", f"Raspberry Pi {ram_gib:.0f} GiB", bw, True)
        if "qcom," in dt_compat or "snapdragon" in dt_model or Path("/dev/fastrpc-cdsp").exists():
            return ("qualcomm", f"qcom_{arch}_{int(round(ram_gib))}g", f"Qualcomm Snapdragon Linux {ram_gib:.0f} GiB", 100.0, True)
        return ("arm64_generic", f"linux_{arch}_{int(round(ram_gib))}g", f"Linux ARM64 {ram_gib:.0f} GiB", 40.0, True)

    if arch in ("riscv64", "riscv32"):
        return ("riscv", f"linux_{arch}_{int(round(ram_gib))}g", f"Linux RISC-V {ram_gib:.0f} GiB", 20.0, True)

    if Path("/sys/class/drm/card0/device/vendor").is_file():
        drm_vendor = _read_dt_text("/sys/class/drm/card0/device/vendor")
        drm_dev = _read_dt_text("/sys/class/drm/card0/device/device")
        dmi_prod = _read_dt_text("/sys/class/dmi/id/product_name")
        if "0x10de" in drm_vendor:
            return ("nvidia", f"nvidia_linux_{int(round(ram_gib))}g", f"NVIDIA Linux {arch} {ram_gib:.0f} GiB", 240.0, False)
        if "0x1002" in drm_vendor:
            if "0x163f" in drm_dev or "jupiter" in dmi_prod or "galileo" in dmi_prod:
                from hardware import STEAM_DECK_BW
                return ("amd", "steamdeck_rdna2", f"AMD Steam Deck RDNA2 {ram_gib:.0f} GiB (UMA)", STEAM_DECK_BW.sustained_roof_gbs, True)
            return ("amd", f"amd_linux_{int(round(ram_gib))}g", f"AMD Radeon Linux {arch} {ram_gib:.0f} GiB", 160.0, False)
        if "0x8086" in drm_vendor:
            # Intel integrated GPUs share host memory (UMA); discrete Arc carries dedicated VRAM.
            intel_is_uma = not Path("/sys/class/drm/card0/device/mem_info_vram_total").is_file()
            return ("intel", f"intel_linux_{int(round(ram_gib))}g", f"Intel Graphics Linux {arch} {ram_gib:.0f} GiB", 64.0, intel_is_uma)

    if Path("/proc/driver/nvidia/gpus").is_dir() or Path("/dev/nvidiactl").exists() or Path("/dev/nvidia0").exists():
        return ("nvidia", f"nvidia_linux_{int(round(ram_gib))}g", f"NVIDIA Linux {arch} {ram_gib:.0f} GiB", 240.0, False)

    return ("unknown", f"generic_linux_{arch}_{int(round(ram_gib))}g", f"Generic linux {arch} {ram_gib:.0f} GiB", 50.0, False)


def _detect_nvidia_vram_gib() -> float | None:
    """Best-effort total VRAM probe via nvidia-smi for headless NVIDIA containers."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
        vals = [float(ln.strip()) for ln in out.splitlines() if ln.strip()]
        vals = [v for v in vals if math.isfinite(v) and v > 0.0]
        if not vals:
            return None
        return round(max(vals) / 1024.0, 2)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _detect_darwin_apple_chip(ram_gib: float | None = None) -> tuple[str, float]:
    """Detect Apple Silicon chip marketing string and unified memory bandwidth (GB/s)."""
    sysctl_bin = "/usr/sbin/sysctl" if Path("/usr/sbin/sysctl").is_file() else "sysctl"
    try:
        brand = subprocess.check_output(
            [sysctl_bin, "-n", "machdep.cpu.brand_string"], text=True, timeout=2
        ).strip()
    except (OSError, subprocess.SubprocessError):
        brand = ""
    low = brand.lower()
    # Match longest/most-specific suffix first (Ultra > Max > Pro > base).
    from hardware import APPLE_PEAK_BW_GBS
    chip_bw_table = (
        ("apple m4 ultra", 819.0),
        *(
            (f"apple {chip.lower()}", APPLE_PEAK_BW_GBS[chip])
            for chip in (
                "M6",
                "M5 Ultra", "M5 Max", "M5 Pro", "M5",
                "M4 Max", "M4 Pro", "M4",
                "M3 Ultra", "M3 Max", "M3 Pro", "M3",
                "M2 Ultra", "M2 Max", "M2 Pro", "M2",
                "M1 Ultra", "M1 Max", "M1 Pro", "M1",
            )
        ),
    )
    for key, bw in chip_bw_table:
        if key in low:
            if key == "apple m6" and ram_gib is not None and ram_gib < 22.0:
                return (brand, 153.0)
            return (brand, bw)
    return (brand or "Apple Silicon", 100.0)


def probe_host_profile() -> HostProfile:
    """Best-effort live host probe with honest conservative defaults."""
    os_name = platform.system().lower()
    arch = platform.machine().lower()
    ram_gib = _detect_total_ram_gib()
    if os_name == "darwin" and arch in ("arm64", "aarch64"):
        vendor = "apple"
        chip_name, bw_gbs = _detect_darwin_apple_chip(ram_gib)
        label = f"{chip_name} {ram_gib:.0f} GiB (Metal)"
        chip_slug = re.sub(r"[^a-z0-9]+", "_", chip_name.lower()).strip("_") or f"apple_{arch}"
        dev_id = f"{chip_slug}_{int(round(ram_gib))}g"
        is_uma = True
    elif os_name == "linux":
        vendor, dev_id, label, bw_gbs, is_uma = _detect_linux_silicon(arch, ram_gib)
    elif os_name == "windows" and arch in ("arm64", "aarch64"):
        vendor = "qualcomm"
        label = f"Windows ARM64 {ram_gib:.0f} GiB"
        bw_gbs = 100.0
        dev_id = f"win_arm64_{int(round(ram_gib))}g"
        is_uma = True
    else:
        vendor = "unknown"
        label = f"Generic {os_name} {arch} {ram_gib:.0f} GiB"
        bw_gbs = 50.0
        dev_id = f"generic_{os_name}_{arch}_{int(round(ram_gib))}g"
        is_uma = False
    _nv_vram = _detect_nvidia_vram_gib() if (vendor == "nvidia" and not is_uma) else None
    vram_gib = (
        ram_gib if is_uma else (_nv_vram if (_nv_vram is not None and _nv_vram > 0.0) else min(ram_gib, 8.0))
    )
    return HostProfile(
        device_id=dev_id,
        label=label,
        total_ram_gib=ram_gib,
        vram_gib=vram_gib,
        is_uma=is_uma,
        vendor=vendor,
        bw_gbs=bw_gbs,
        os_name=os_name,
        arch=arch,
        coopmat_available=bool(os.environ.get("HK_ENABLE_COOPMAT", "").strip() == "1"),
        vk_driver=os.environ.get("VK_DRIVER_FILES", "").strip(),
    )


def load_known_device_ids(anchors_path: Path = DEVICE_ANCHORS_PATH) -> set[str]:
    try:
        raw = json.loads(anchors_path.read_text(encoding="utf-8"))
        devices = raw.get("devices") if isinstance(raw, dict) else []
        return {str(d["id"]) for d in devices if isinstance(d, dict) and d.get("id")}
    except (OSError, ValueError):
        return set()


def emit_bootstrap_device_profile(
    host: HostProfile,
    *,
    anchors_path: Path = DEVICE_ANCHORS_PATH,
    write_path: str | Path | None = None,
) -> dict[str, Any]:
    """KE-06: emit a roof_device_anchors.v1-compatible bootstrap profile for unseen chips."""
    if not math.isfinite(host.bw_gbs) or host.bw_gbs <= 0.0:
        raise ValueError("host.bw_gbs must be a finite positive number")
    if not math.isfinite(host.total_ram_gib) or host.total_ram_gib <= 0.0:
        raise ValueError("host.total_ram_gib must be a finite positive number")
    known_ids = load_known_device_ids(anchors_path)
    is_unseen = host.device_id not in known_ids
    tuning_flags: list[str] = []
    if host.vendor == "honeykrisp":
        tuning_flags.extend(["--flash-attn", "on"])
        if host.coopmat_available:
            tuning_flags.append("--no-mmap")
    elif host.vendor == "apple":
        tuning_flags.extend(["--flash-attn", "on"])
    profile: dict[str, Any] = {
        "schema": "sandrune.roof.device_anchors.v1",
        "id": host.device_id,
        "label": host.label,
        "bw_gbs": round(float(host.bw_gbs), 2),
        "bw_is_empirical": bool(host.bw_is_empirical),
        "compute_tflops": round(float(host.compute_tflops), 3) if host.compute_tflops is not None else None,
        "compute_is_measured": bool(host.compute_is_measured),
        "ram_gib": round(float(host.total_ram_gib), 2),
        "bw_source": "empirical probe" if host.bw_is_empirical else "KE-06 bootstrap conservative estimate",
        "compute_source": (
            "empirical probe"
            if host.compute_is_measured and host.compute_tflops is not None
            else "not measured; memory roof only"
        ),
        "bootstrap": is_unseen,
        "is_uma": bool(host.is_uma),
        "vendor": host.vendor,
        "os": host.os_name,
        "arch": host.arch,
        "tuning_flags": tuning_flags,
    }
    if write_path is not None:
        wp = Path(write_path)
        sandrune_common.atomic_write_json(wp, profile, mode=0o600, refuse_symlink=True)
    return profile


_SPLIT_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$", re.IGNORECASE)


def normalize_primary_shard_path(gguf_path: Path) -> Path:
    """Return shard 00001-of-NNNNN when a split GGUF (>1) was given, verifying shard 1 exists."""
    m = _SPLIT_SHARD_RE.match(gguf_path.name)
    if not m:
        return gguf_path
    prefix, cur_s, total_s, ext = m.groups()
    try:
        cur = int(cur_s)
        total = int(total_s)
    except ValueError:
        return gguf_path
    if total <= 1 or cur == 1:
        return gguf_path
    first = gguf_path.parent / f"{prefix}-{1:05d}-of-{total:05d}{ext}"
    if not first.is_file():
        raise ValueError(
            f"split GGUF shard {gguf_path.name} requires primary shard {first.name}, which is missing"
        )
    return first


def _sibling_shard_paths(gguf_path: Path) -> list[Path]:
    """Return all present shard paths for a split GGUF (1..total), failing closed on missing shards."""
    primary = normalize_primary_shard_path(gguf_path)
    m = _SPLIT_SHARD_RE.match(primary.name)
    if not m:
        return [primary]
    prefix, _cur, total_s, ext = m.groups()
    try:
        total = int(total_s)
    except ValueError:
        return [primary]
    if total <= 1:
        return [primary]
    if total > 256:
        raise ValueError(f"unsupported split shard total {total} (> 256) for {primary.name}")
    shards: list[Path] = []
    missing: list[str] = []
    for idx in range(1, total + 1):
        cand = primary.parent / f"{prefix}-{idx:05d}-of-{total:05d}{ext}"
        if cand.is_file():
            shards.append(cand)
        else:
            missing.append(cand.name)
    if missing:
        raise ValueError(
            f"incomplete split GGUF {primary.name}: missing {len(missing)}/{total} shard(s): {', '.join(missing[:4])}"
        )
    return shards


def _inspect_gguf_geometry(gguf_path: Path) -> dict[str, Any]:
    primary = normalize_primary_shard_path(gguf_path)
    shards = _sibling_shard_paths(primary)
    meta, tensors = roofline_ceiling.read_gguf_header_and_tensors(primary)
    if (
        meta.get("_version") not in (2, 3)
        or not meta.get("_header_complete", False)
        or not meta.get("_body_valid", True)
        or not meta.get("general.architecture")
    ):
        raise ValueError(f"invalid or unreadable GGUF metadata: {primary.name}")
    all_tensors = list(tensors)
    for shard in shards:
        if shard == primary:
            continue
        _sm, s_tensors = roofline_ceiling.read_gguf_header_and_tensors(shard)
        if (
            _sm.get("_version") not in (2, 3)
            or not _sm.get("_header_complete", False)
            or not _sm.get("_body_valid", True)
        ):
            raise ValueError(f"invalid or corrupt split GGUF shard: {shard.name}")
        all_tensors.extend(s_tensors)
    tensors = all_tensors
    arch = str(meta["general.architecture"]).strip().lower()
    n_layers = int(meta.get(f"{arch}.block_count") or 0)
    swa_window = int(meta.get(f"{arch}.attention.sliding_window") or 0)
    full_interval = int(meta.get(f"{arch}.full_attention_interval") or 0)
    expert_count = int(meta.get(f"{arch}.expert_count") or 0)
    is_swa = swa_window > 0
    is_hybrid = arch in _HYBRID_ARCHES or (is_swa and full_interval > 1)
    is_moe = expert_count > 1 or any(_EXPERT_RE.search(str(t.get("name") or "")) for t in tensors)

    total_bytes = sum(int(t.get("nbytes") or 0) for t in tensors)
    if total_bytes <= 0 and gguf_path.is_file():
        total_bytes = sum(s.stat().st_size for s in shards if s.is_file())
    expert_bytes = sum(int(t.get("nbytes") or 0) for t in tensors if _EXPERT_RE.search(str(t.get("name") or "")))
    vocab = 0
    block_ffn_bytes: dict[int, int] = {}
    for t in tensors:
        name = str(t.get("name") or "")
        nb = int(t.get("nbytes") or 0)
        if name in _LM_HEAD_NAMES or name == "token_embd.weight":
            dims = t.get("dims") or ()
            if len(dims) >= 2:
                vocab = max(vocab, int(dims[1]))
        m_blk = _BLK_RE.match(name)
        if m_blk and _FFN_RE.search(name):
            bidx = int(m_blk.group(1))
            block_ffn_bytes[bidx] = block_ffn_bytes.get(bidx, 0) + nb

    has_embedded_ple = any(
        str(t.get("name") or "") in ("per_layer_token_embd.weight", "per_layer_token_embd")
        for t in tensors
    )
    ple_bytes = sum(
        int(t.get("nbytes") or 0)
        for t in tensors
        if "per_layer_token_embd" in str(t.get("name") or "")
    )

    return {
        "meta": meta,
        "tensors": tensors,
        "arch": arch,
        "n_layers": n_layers,
        "swa_window": swa_window,
        "full_interval": full_interval,
        "expert_count": expert_count,
        "is_swa": is_swa,
        "is_hybrid": is_hybrid,
        "is_moe": is_moe,
        "has_embedded_ple": has_embedded_ple,
        "ple_gib": ple_bytes / GIB,
        "model_gib": total_bytes / GIB,
        "expert_gib": expert_bytes / GIB,
        "vocab": vocab,
        "block_ffn_bytes": block_ffn_bytes,
    }


def _safe_budget_gib(host: HostProfile) -> float:
    if host.is_uma:
        # Leave headroom for OS/compositor on unified memory systems.
        reserve = max(2.0, min(4.0, host.total_ram_gib * 0.20))
        return max(1.0, host.vram_gib - reserve)
    # Discrete GPU VRAM keeps a smaller driver reserve.
    reserve = max(0.5, host.vram_gib * 0.08)
    return max(0.5, host.vram_gib - reserve)


def plan_kv15_policy(
    geom: dict[str, Any],
    *,
    ctx: int,
    parallel: int,
    safe_budget_gib: float,
    ubatch: int = 512,
    kv_type_override: str | None = None,
) -> dict[str, Any]:
    """KV-15: pick KV dtype and SWA/hybrid cache mode (--swa-full vs -ctxcp/-cms)."""
    meta = geom["meta"]
    model_gib = float(geom["model_gib"])
    overhead_gib = roofline_ceiling.serve_overhead_gib(model_gib)
    avail_for_kv_gib = max(0.0, safe_budget_gib - model_gib - overhead_gib)

    req_kv = (kv_type_override or "").strip().lower()
    if req_kv and req_kv != "auto":
        chosen_kv = req_kv
        chosen_kv_gib = roofline_ceiling.estimate_gguf_kv_gib(meta, ctx, chosen_kv, ubatch=ubatch, n_seq=parallel)
    else:
        chosen_kv = "q4_0"
        chosen_kv_gib = roofline_ceiling.estimate_gguf_kv_gib(meta, ctx, "q4_0", ubatch=ubatch, n_seq=parallel)
        for cand in ("f16", "q8_0", "q4_0"):
            est = roofline_ceiling.estimate_gguf_kv_gib(meta, ctx, cand, ubatch=ubatch, n_seq=parallel)
            if est <= avail_for_kv_gib * 0.85 or (cand == "f16" and est <= 0.50 and est <= avail_for_kv_gib):
                chosen_kv = cand
                chosen_kv_gib = est
                break

    flags: list[str] = ["-ctk", chosen_kv, "-ctv", chosen_kv]
    swa_mode = "none"
    reason = "non-SWA model"

    if geom["is_swa"] or geom["is_hybrid"]:
        # Compare full-size SWA KV (treating every layer as full ctx) against ring-bounded SWA.
        full_meta = dict(meta)
        arch = geom["arch"]
        full_meta.pop(f"{arch}.attention.sliding_window", None)
        full_kv_gib = roofline_ceiling.estimate_gguf_kv_gib(full_meta, ctx, chosen_kv, ubatch=ubatch, n_seq=parallel)
        if geom["is_swa"] and not geom["is_hybrid"] and full_kv_gib <= avail_for_kv_gib * 0.70 and full_kv_gib <= 2.0:
            flags.append("--swa-full")
            swa_mode = "swa_full"
            reason = f"full SWA cache ({full_kv_gib:.2f} GiB) fits comfortably in {avail_for_kv_gib:.2f} GiB KV budget"
            chosen_kv_gib = full_kv_gib
        else:
            checkpoints = 16 if avail_for_kv_gib >= 2.0 else 8
            min_step = max(256, min(ctx // max(1, checkpoints), 4096))
            flags.extend(["-ctxcp", str(checkpoints), "-cms", str(min_step)])
            swa_mode = "ring_checkpoints"
            reason = f"tight/hybrid SWA budget ({avail_for_kv_gib:.2f} GiB); using ring checkpoints"

    return {
        "kv_type": chosen_kv,
        "kv_gib": round(chosen_kv_gib, 4),
        "swa_mode": swa_mode,
        "reason": reason,
        "flags": flags,
        "avail_for_kv_gib": round(avail_for_kv_gib, 4),
    }


def plan_qt05_tensor_overrides(
    geom: dict[str, Any],
    *,
    safe_budget_gib: float,
    kv_gib: float,
    is_uma: bool = False,
) -> dict[str, Any]:
    """QT-05: emit -ot CPU/GPU overrides protecting embeddings/norms/attention on discrete GPUs."""
    model_gib = float(geom["model_gib"])
    overhead_gib = roofline_ceiling.serve_overhead_gib(model_gib)
    total_need = model_gib + kv_gib + overhead_gib
    if total_need <= safe_budget_gib:
        return {
            "offload_needed": False,
            "gpu_layers": 999,
            "overrides": [],
            "flags": ["-ngl", "999"],
            "est_gpu_gib": round(model_gib + kv_gib + overhead_gib, 4),
            "est_cpu_gib": 0.0,
            "protected_tensors": ["token_embd", "output", "output_norm", "attn_*", "*_norm"],
            "fits_after_offload": True,
        }

    # On unified memory (UMA), CPU and GPU share one physical LPDDR pool: moving routed experts
    # to CPU does not free unified RAM and degrades decode to CPU straggler bandwidth.
    if is_uma:
        return {
            "offload_needed": True,
            "gpu_layers": 999,
            "overrides": [],
            "flags": ["-ngl", "999"],
            "est_gpu_gib": round(total_need, 4),
            "est_cpu_gib": 0.0,
            "protected_tensors": ["token_embd", "output", "output_norm", "attn_*", "*_norm"],
            "fits_after_offload": False,
        }

    deficit_gib = total_need - safe_budget_gib
    overrides: list[str] = []
    offloaded_gib = 0.0

    # First protect MoE shared/attention/embedding layers by offloading routed expert tensors to CPU.
    if geom["is_moe"] and geom["expert_gib"] > 0.0:
        overrides.append(_ROUTED_EXPERT_CPU_OVERRIDE)
        offloaded_gib += float(geom["expert_gib"])

    # If still over budget, offload upper transformer blocks' FFN tensors while keeping attn/norms/embd on GPU.
    if offloaded_gib < deficit_gib and geom["block_ffn_bytes"]:
        for bidx in sorted(geom["block_ffn_bytes"].keys(), reverse=True):
            if offloaded_gib >= deficit_gib:
                break
            overrides.append(f"blk\\.{bidx}\\.ffn_.*=CPU")
            offloaded_gib += geom["block_ffn_bytes"][bidx] / GIB

    est_gpu = max(0.0, total_need - offloaded_gib)
    flags: list[str] = ["-ngl", "999"]
    for ov in overrides:
        flags.extend(["-ot", ov])
    return {
        "offload_needed": True,
        "gpu_layers": 999,
        "overrides": overrides,
        "flags": flags,
        "est_gpu_gib": round(est_gpu, 4),
        "est_cpu_gib": round(offloaded_gib, 4),
        "protected_tensors": ["token_embd", "output", "output_norm", "attn_*", "*_norm"],
        "fits_after_offload": est_gpu <= safe_budget_gib,
    }


def plan_qt14_vocab_limits(
    geom: dict[str, Any],
    *,
    draft_enabled: bool = False,
    target_vocab_cap: int | None = None,
    draft_vocab_cap: int | None = None,
) -> dict[str, Any]:
    """QT-14: compute lossless target/draft vocab tail caps with floor 256 and < vocab."""
    vocab = int(geom["vocab"])
    env: dict[str, str] = {}
    if vocab <= 0:
        return {"vocab": 0, "target_limit": None, "draft_limit": None, "env": env}

    t_lim: int | None = None
    d_lim: int | None = None

    if target_vocab_cap is not None:
        if isinstance(target_vocab_cap, bool) or not isinstance(target_vocab_cap, int):
            raise ValueError("target_vocab_cap must be an integer")
        if max(1024, VOCAB_CAP_FLOOR) <= target_vocab_cap < vocab:
            t_lim = target_vocab_cap
    # Never auto-cap target LM-head vocabulary without an explicit opt-in target_vocab_cap:
    # slicing output.weight rows cuts off EOS / <think> / control token IDs >= 32768.

    if draft_vocab_cap is not None:
        if isinstance(draft_vocab_cap, bool) or not isinstance(draft_vocab_cap, int):
            raise ValueError("draft_vocab_cap must be an integer")
        if VOCAB_CAP_FLOOR <= draft_vocab_cap < vocab:
            d_lim = draft_vocab_cap
    # Never auto-cap non-frequency-sorted BPE draft LM heads: in Qwen4/Cascade/LFM3, special tokens
    # (<think>, </think>, <|im_end|>, <tool_call>) and BPE merges live at IDs >= 32768.

    if t_lim is not None:
        env["SANDRUNE_TARGET_VOCAB_LIMIT"] = str(t_lim)
    if d_lim is not None:
        env["SANDRUNE_DRAFT_VOCAB_LIMIT"] = str(d_lim)
    return {"vocab": vocab, "target_limit": t_lim, "draft_limit": d_lim, "env": env}


def plan_sv11_warm_start(
    geom: dict[str, Any],
    host: HostProfile,
    *,
    safe_budget_gib: float,
    kv_gib: float,
    draft_gib: float = 0.0,
    cache_ram_req: str | int | None = "auto",
) -> dict[str, Any]:
    """SV-11: wire SANDRUNE_PIPELINE_CACHE, push descriptors, and --cache-ram."""
    headroom_gib = roofline_ceiling.serve_headroom_gib(
        model_gib=float(geom["model_gib"]) + float(draft_gib),
        kv_gib=kv_gib,
        safe_budget_gib=safe_budget_gib,
    )
    cache_ram_mib, cache_reason = roofline_ceiling.plan_serve_cache_ram(headroom_gib, cache_ram_req)
    digest = hashlib.sha256(f"{host.device_id}:{host.vendor}:{geom['arch']}".encode("utf-8")).hexdigest()[:12]
    cache_path = _safe_cache_dir() / f"vk_pipeline_cache_{digest}.bin"
    env: dict[str, str] = {"SANDRUNE_PIPELINE_CACHE": str(cache_path)}
    if host.vendor == "honeykrisp":
        env["SANDRUNE_PUSH_DESCRIPTORS"] = "1"
        if host.coopmat_available:
            env["HK_ENABLE_COOPMAT"] = "1"
        if host.vk_driver:
            env["VK_DRIVER_FILES"] = host.vk_driver
    flags = ["--cache-ram", str(cache_ram_mib)]
    return {
        "pipeline_cache_path": str(cache_path),
        "cache_ram_mib": cache_ram_mib,
        "cache_ram_reason": cache_reason,
        "env": env,
        "flags": flags,
    }


def build_pipeline_argv(
    stage: str,
    *,
    gguf_path: str | Path | None = None,
    hf_dir: str | Path | None = None,
    hf_repo: str | None = None,
    out_type: str = "q8_0",
    quant_type: str | None = None,
    run_argv: Sequence[str] | None = None,
    llama_server_bin: str = "llama-server",
    llama_cli_bin: str = "llama-cli",
    llama_quantize_bin: str = "llama-quantize",
    convert_script: str = "convert_hf_to_gguf.py",
) -> list[list[str]]:
    """QT-13: construct validated, runnable argv commands for convert / pull / run."""
    st = str(stage or "").strip().lower()
    if st == "convert":
        if hf_dir is None or gguf_path is None:
            raise ValueError("convert stage requires hf_dir and gguf_path")
        src_s = _reject_control_chars(str(hf_dir), "hf_dir")
        dst_s = _reject_control_chars(str(gguf_path), "gguf_path")
        ot = _reject_control_chars(str(out_type), "out_type")
        cmds = [[sys.executable, convert_script, src_s, "--outfile", dst_s, "--outtype", ot]]
        if quant_type:
            qt = _reject_control_chars(str(quant_type), "quant_type")
            q_out = str(Path(dst_s).with_name(f"{Path(dst_s).stem}-{qt.lower()}.gguf"))
            cmds.append([llama_quantize_bin, dst_s, q_out, qt.upper()])
        return cmds
    if st == "pull":
        if not hf_repo:
            raise ValueError("pull stage requires hf_repo (owner/repo[:quant])")
        repo_s = _reject_control_chars(hf_repo, "hf_repo")
        if not _HF_REPO_RE.match(repo_s):
            raise ValueError(f"invalid hf_repo format: {repo_s!r}")
        return [[llama_cli_bin, "-hf", repo_s, "--no-conversation", "-n", "0"]]
    if st == "run":
        if run_argv is not None:
            return [list(run_argv)]
        if gguf_path is None:
            raise ValueError("run stage requires gguf_path or run_argv")
        gp = _reject_control_chars(str(gguf_path), "gguf_path")
        return [[llama_server_bin, "-m", gp]]
    raise ValueError(f"unknown pipeline stage: {stage!r} (expected convert, pull, or run)")


_PLE_ARCHES = frozenset({"qwen4", "qwen4exp", "qwen4moe", "gemma3n", "deepseek41"})
_PRUNE_EXPERT_COUNT_RE = re.compile(r"(?:^|[-_.])(?:e(\d{1,4})|(\d{1,4})e(?:xperts)?)(?=$|[-_.])", re.IGNORECASE)
_PRUNE_REAP_RE = re.compile(r"(?:^|[-_.])reap(?=$|[-_.])", re.IGNORECASE)


def _extract_pruning_signature(filename: str) -> tuple[set[str], bool]:
    """Extract (expert_counts, has_reap) from a GGUF filename without false-matching `32epoch` or `e2b`/`e4b`."""
    low = filename.lower().removesuffix(".gguf")
    counts: set[str] = set()
    for m in _PRUNE_EXPERT_COUNT_RE.finditer(low):
        num = m.group(1) or m.group(2)
        if num:
            counts.add(str(int(num)))
    has_reap = bool(_PRUNE_REAP_RE.search(low))
    return counts, has_reap


def _is_valid_ple_sidecar(cand: Path, target_arch: str) -> bool:
    """Verify a candidate PLE shard has a complete valid GGUF header with PLE tensors."""
    meta, tensors = roofline_ceiling.read_gguf_header_and_tensors(cand)
    if (
        meta.get("_version") not in (2, 3)
        or not meta.get("_header_complete", False)
        or not meta.get("_body_valid", True)
    ):
        return False
    c_arch = str(meta.get("general.architecture") or "").strip().lower()
    if c_arch and c_arch not in (_PLE_ARCHES | {target_arch, "ple", "engram"}):
        return False
    if int(meta.get("_n_tensors") or 0) > 0 and not tensors:
        return False
    if tensors:
        return any("per_layer_token_embd" in str(t.get("name") or "") or "engram" in str(t.get("name") or "") for t in tensors)
    return bool(c_arch in (_PLE_ARCHES | {target_arch, "ple", "engram"}))


def plan_ple_sidecar(
    geom: dict[str, Any],
    gguf_path: Path,
    *,
    safe_budget_gib: float,
    kv_gib: float,
    vendor: str = "",
    is_metal: bool = False,
) -> dict[str, Any]:
    """Detect sibling external PLE shard (--ple) and plan bounded lazy or GPU-resident PLE."""
    if geom.get("has_embedded_ple"):
        ple_gib = float(geom.get("ple_gib") or 0.0)
        flags: list[str] = []
        mode = "embedded_resident"
        resident_delta = 0.0
        if ple_gib > 4.0 or (float(geom["model_gib"]) + kv_gib > safe_budget_gib and ple_gib > 0.5):
            flags = ["--load-mode", "mmap", "--lazy-mode", "on", "--ple-memory", "64M", "-ot", "per_layer_token_embd=CPU"]
            mode = "embedded_lazy_bounded"
            resident_delta = -(ple_gib - 0.0625) if ple_gib > 0.0625 else 0.0
        elif is_metal and vendor == "apple" and ple_gib > 0.0 and (float(geom["model_gib"]) + kv_gib <= safe_budget_gib):
            # Empirically verified on Mac mini M4 Metal (Qwen4 192E Q1_0 2.7 GiB PLE): keeping compact
            # embedded PLE resident on MTL0 eliminates CPU/GPU sync (+5.0%: 32.9 -> 34.7 t/s).
            flags = ["--lazy-mode", "off", "-ot", "per_layer_token_embd=MTL0"]
            mode = "embedded_gpu_resident"
        return {
            "sidecar_path": None,
            "mode": mode,
            "ple_gib": round(ple_gib, 4),
            "resident_delta_gib": round(resident_delta, 4),
            "requires_mmap": mode == "embedded_lazy_bounded",
            "flags": flags,
        }

    arch = str(geom.get("arch") or "").lower()
    if arch not in _PLE_ARCHES:
        return {"sidecar_path": None, "mode": "none", "ple_gib": 0.0, "resident_delta_gib": 0.0, "requires_mmap": False, "flags": []}

    stem_tokens = [tok for tok in re.split(r"[^a-z0-9]+", gguf_path.stem.lower()) if tok]
    anchor_tokens = stem_tokens[:2]
    try:
        siblings = sorted(gguf_path.parent.iterdir())
    except OSError:
        siblings = []

    matches_found: list[Path] = []
    for cand in siblings:
        if cand.is_symlink() or not cand.is_file():
            continue
        if cand == gguf_path:
            continue
        low_name = cand.name.lower()
        if not (low_name.endswith(".gguf_file") or (low_name.endswith(".gguf") and ("engram" in low_name or low_name.startswith("ple-")))):
            continue
        if not ("engram" in low_name or "ple" in low_name):
            continue
        if anchor_tokens and not all(tok in low_name for tok in anchor_tokens):
            continue
        if not _is_valid_ple_sidecar(cand, arch):
            continue
        matches_found.append(cand)

    if len(matches_found) != 1:
        return {"sidecar_path": None, "mode": "none", "ple_gib": 0.0, "resident_delta_gib": 0.0, "requires_mmap": False, "flags": []}
    best = matches_found[0]

    try:
        ple_gib = best.stat().st_size / GIB
    except OSError:
        ple_gib = 0.0
    oversized = ple_gib > 4.0 or (float(geom["model_gib"]) + ple_gib + kv_gib + roofline_ceiling.serve_overhead_gib(float(geom["model_gib"])) > safe_budget_gib)
    flags = ["--ple", str(best)]
    if oversized:
        flags.extend(["--load-mode", "mmap", "--lazy-mode", "on", "--ple-memory", "64M", "-ot", "per_layer_token_embd=CPU"])
    return {
        "sidecar_path": str(best),
        "mode": "sidecar_lazy_bounded" if oversized else "sidecar_resident",
        "ple_gib": round(ple_gib, 4),
        "resident_delta_gib": round(0.0625 if oversized else ple_gib, 4),
        "requires_mmap": oversized,
        "flags": flags,
    }


def plan_sidecar_drafter(
    geom: dict[str, Any],
    gguf_path: Path,
    *,
    safe_budget_gib: float,
    kv_gib: float,
    reserved_cache_gib: float = 0.0,
    host_mem_bw_gbs: float = 0.0,
    draft_enabled: bool = False,
    draft_disabled: bool = False,
    is_cpu_only: bool = False,
) -> dict[str, Any]:
    """Detect compatible sibling drafter sidecars (e.g. dflash2-<target>-<quant>.gguf)."""
    if draft_enabled or draft_disabled or is_cpu_only:
        return {"detected": False, "path": None, "spec_type": None, "size_gib": 0.0, "resident_gib": 0.0, "flags": [], "env": {}}
    try:
        import drafter_catalog  # noqa: WPS433
        matches = drafter_catalog.detect_sidecar_drafters(gguf_path)
    except Exception:
        return {"detected": False, "path": None, "spec_type": None, "size_gib": 0.0, "resident_gib": 0.0, "flags": [], "env": {}}
    overhead_gib = roofline_ceiling.serve_overhead_gib(float(geom["model_gib"]))
    t_counts, t_reap = _extract_pruning_signature(gguf_path.name)
    target_arch = str(geom.get("arch") or "").lower()
    target_vocab = int(geom.get("vocab") or 0)
    for m in matches:
        if not m.resolved or not m.spec_type:
            continue
        if m.path.is_symlink():
            continue
        d_meta, d_tensors = roofline_ceiling.read_gguf_header_and_tensors(m.path)
        if (
            d_meta.get("_version") not in (2, 3)
            or not d_meta.get("_header_complete", False)
            or not d_meta.get("_body_valid", True)
        ):
            continue
        d_arch = str(d_meta.get("general.architecture") or "").strip().lower()
        if not d_arch:
            continue
        expected_compat = drafter_catalog.DRAFTER_ARCH_COMPATIBLE_FAMILIES.get(d_arch, frozenset())
        if m.spec_type == "draft-simple":
            if d_arch != target_arch:
                continue
        elif m.spec_type not in expected_compat:
            continue
        compat_ok, _compat_reason = drafter_catalog.is_drafter_gguf_tensor_compatible(d_meta, d_tensors, m.spec_type)
        if not compat_ok:
            continue
        d_vocab = 0
        for dt in d_tensors:
            if str(dt.get("name") or "") in (_LM_HEAD_NAMES | {"token_embd.weight"}):
                ddims = dt.get("dims") or ()
                if len(ddims) >= 2:
                    d_vocab = max(d_vocab, int(ddims[1]))
        if target_vocab > 0 and d_vocab > 0 and d_vocab != target_vocab:
            continue
        if (t_counts or t_reap) and m.spec_type in ("draft-dflash", "draft-dflash2", "draft-eagle3", "draft-mtp"):
            d_counts, d_reap = _extract_pruning_signature(m.path.name)
            if t_reap != d_reap:
                continue
            if t_counts and d_counts and d_counts != t_counts:
                continue
        # Empirical falsification (Steam Deck RDNA2 60 GB/s): looped MoE Inkling-2-Mini activates k=8 experts
        # across T=3 loop passes per verify token, making DSpark slower than standalone decode below 100 GB/s.
        if (
            m.spec_type == "draft-dspark"
            and target_arch == "inkling2_loop"
            and 0.0 < float(host_mem_bw_gbs) < 100.0
        ):
            continue
        # Size SWA drafter KV/compute headroom proportionally rather than adding a flat +2.5 GiB.
        if m.spec_type in ("draft-dflash", "draft-dflash2", "draft-dspark") and m.size_gib >= 0.05:
            draft_overhead = m.size_gib + max(0.18, min(0.60, 0.15 + 0.35 * m.size_gib))
        else:
            draft_overhead = m.size_gib * 2.0
        need_gib = float(geom["model_gib"]) + kv_gib + overhead_gib + draft_overhead + max(0.0, float(reserved_cache_gib))
        if need_gib > safe_budget_gib:
            continue
        ngld = "0" if is_cpu_only else "999"
        flags = ["--model-draft", str(m.path), "-ngld", ngld, "--spec-type", str(m.spec_type)]
        raw_bs = d_meta.get("dflash.block_size")
        bs = int(raw_bs) if isinstance(raw_bs, int) and raw_bs >= 2 else None
        if m.spec_type == "draft-dflash2":
            # FALSIFICATIONS.md: MoE targets degrade monotonically above n_max=3 due to wider expert activation.
            n_max = 3 if geom.get("is_moe") else 6
            if bs is not None:
                n_max = min(n_max, bs - 1)
            flags.extend(["--spec-draft-n-max", str(n_max)])
            if geom.get("is_moe"):
                flags.extend(["--spec-draft-p-min", "0.55"])
        elif m.spec_type == "draft-dspark":
            sample_anchor = str(d_meta.get("dflash.sample_from_anchor", "")).strip().lower() == "true"
            n_max = 3 if geom.get("is_moe") else 4
            if bs is not None:
                n_max = min(n_max, bs if sample_anchor else (bs - 1))
            flags.extend(["--spec-draft-n-max", str(n_max)])
            has_conf = d_meta.get("dflash.has_confidence_head")
            if has_conf is False or str(has_conf).strip().lower() == "false":
                flags.extend(["--spec-draft-p-min", "0"])
        env: dict[str, str] = {}
        return {
            "detected": True,
            "path": str(m.path),
            "spec_type": str(m.spec_type),
            "size_gib": round(m.size_gib, 4),
            "resident_gib": round(draft_overhead, 4),
            "flags": flags,
            "env": env,
        }
    return {"detected": False, "path": None, "spec_type": None, "size_gib": 0.0, "resident_gib": 0.0, "flags": [], "env": {}}


def _lookup_lossless_recipe_hints(gguf_path: Path, host: HostProfile) -> dict[str, Any]:
    """Return safe lossless non-ctx recipe hints (moe_cache_mib, moe_cache_cpu_share)."""
    dev_id = host.device_id
    if host.vendor == "apple" and re.fullmatch(r"apple_m4_[0-9]+g", dev_id):
        dev_id = "m4_metal"
    try:
        import serve_recipes  # noqa: WPS433
        if dev_id not in serve_recipes.RECIPE_DEVICE_IDS:
            return {}
        sel = serve_recipes.select_recipe(gguf_path.name, dev_id)
    except (ImportError, ValueError, OSError):
        return {}
    rec = sel.recipe
    if rec is None or rec.label != "lossless":
        return {}
    hints: dict[str, Any] = {}
    if rec.moe_cache_mib is not None and rec.moe_cache_mib > 0:
        hints["moe_cache_mib"] = int(rec.moe_cache_mib)
    if rec.moe_cache_cpu_share is not None and 0.0 <= float(rec.moe_cache_cpu_share) <= 1.0:
        hints["moe_cache_cpu_share"] = float(rec.moe_cache_cpu_share)
    return hints


def autoconfig_serve(
    gguf_path: str | Path,
    *,
    host_profile: HostProfile | None = None,
    safe_budget_override_gib: float | None = None,
    is_metal: bool | None = None,
    is_cpu_only: bool = False,
    ctx: int = 8192,
    parallel: int = 1,
    kv_type: str | None = None,
    host_bind: str = "127.0.0.1",
    port: int = 8080,
    ubatch: int = 512,
    draft_enabled: bool = False,
    draft_disabled: bool = False,
    target_vocab_cap: int | None = None,
    draft_vocab_cap: int | None = None,
    cache_ram: str | int | None = "auto",
    llama_server_bin: str = "llama-server",
    lookup_cache_static: str | Path | None = None,
) -> dict[str, Any]:
    """SV-13: synthesize a complete runnable llama-server argv + env map from a real GGUF."""
    gp = Path(gguf_path)
    if gp.is_symlink():
        raise ValueError(f"refusing symlink GGUF path: {gp}")
    if not gp.is_file():
        raise ValueError(f"GGUF file not found: {gp}")
    gp = normalize_primary_shard_path(gp)
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 256:
        raise ValueError("ctx must be an integer >= 256")
    if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1:
        raise ValueError("parallel must be an integer >= 1")
    bind_s = _reject_control_chars(host_bind, "host_bind")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError("port must be an integer in [1, 65535]")

    geom = _inspect_gguf_geometry(gp)
    host = host_profile if host_profile is not None else probe_host_profile()
    safe_budget = float(safe_budget_override_gib) if safe_budget_override_gib is not None else _safe_budget_gib(host)
    eff_metal = (not is_cpu_only) and (bool(is_metal) if is_metal is not None else (host.vendor == "apple" and host.os_name == "darwin"))

    ple = plan_ple_sidecar(geom, gp, safe_budget_gib=safe_budget, kv_gib=0.0, vendor=host.vendor, is_metal=eff_metal)
    eff_geom = dict(geom)
    eff_geom["model_gib"] = max(0.0625, float(geom["model_gib"]) + float(ple.get("resident_delta_gib") or 0.0))

    kv15 = plan_kv15_policy(
        eff_geom,
        ctx=ctx,
        parallel=parallel,
        safe_budget_gib=safe_budget,
        ubatch=ubatch,
        kv_type_override=kv_type,
    )
    ple = plan_ple_sidecar(geom, gp, safe_budget_gib=safe_budget, kv_gib=kv15["kv_gib"], vendor=host.vendor, is_metal=eff_metal)
    eff_geom["model_gib"] = max(0.0625, float(geom["model_gib"]) + float(ple.get("resident_delta_gib") or 0.0))

    reserved_cache_gib = 0.0
    if cache_ram not in (None, "auto"):
        try:
            c_mib = int(cache_ram)
            if c_mib > 0:
                reserved_cache_gib = c_mib / 1024.0
        except (TypeError, ValueError):
            pass

    qt05 = plan_qt05_tensor_overrides(eff_geom, safe_budget_gib=safe_budget, kv_gib=kv15["kv_gib"], is_uma=bool(host.is_uma))
    if is_cpu_only:
        qt05 = dict(qt05, gpu_layers=0, flags=["-ngl", "0"])
    sidecar_draft = plan_sidecar_drafter(
        eff_geom,
        gp,
        safe_budget_gib=safe_budget,
        kv_gib=kv15["kv_gib"],
        reserved_cache_gib=reserved_cache_gib,
        host_mem_bw_gbs=float(host.bw_gbs),
        draft_enabled=draft_enabled,
        draft_disabled=draft_disabled,
        is_cpu_only=is_cpu_only,
    )
    effective_draft = draft_enabled or bool(sidecar_draft["detected"])
    qt14 = plan_qt14_vocab_limits(
        eff_geom,
        draft_enabled=effective_draft,
        target_vocab_cap=target_vocab_cap,
        draft_vocab_cap=draft_vocab_cap,
    )
    sv11 = plan_sv11_warm_start(
        eff_geom,
        host,
        safe_budget_gib=safe_budget,
        kv_gib=kv15["kv_gib"],
        draft_gib=float(sidecar_draft.get("resident_gib") or 0.0),
        cache_ram_req=cache_ram,
    )
    ke06 = emit_bootstrap_device_profile(host)

    policy_flags: list[str] = []
    policy_flags.extend(kv15["flags"])
    policy_flags.extend(qt05["flags"])
    policy_flags.extend(ple["flags"])
    policy_flags.extend(sidecar_draft["flags"])
    policy_flags.extend(sv11["flags"])
    recipe_hints = _lookup_lossless_recipe_hints(gp, host)
    cache_mib = recipe_hints.get("moe_cache_mib", 0)
    cache_configured = (
        not is_cpu_only and not host.is_uma and cache_mib > 0
        and _ROUTED_EXPERT_CPU_OVERRIDE in qt05["overrides"]
        and qt05["est_gpu_gib"] + cache_mib / 1024 <= safe_budget
    )
    if cache_configured:
        expert_override = policy_flags.index(_ROUTED_EXPERT_CPU_OVERRIDE)
        policy_flags[expert_override - 1:expert_override + 1] = ["-cmoe"]
        policy_flags.extend(["--moe-cache-mib", str(cache_mib)])
        if "moe_cache_cpu_share" in recipe_hints and "--moe-cache-cpu-share" not in policy_flags:
            policy_flags.extend(["--moe-cache-cpu-share", repr(recipe_hints["moe_cache_cpu_share"])])
    if (
        sv11.get("cache_ram_mib", 0) > 0
        and not geom.get("is_hybrid")
        and (not geom.get("is_swa") or kv15.get("swa_mode") == "swa_full")
        and "--cache-reuse" not in policy_flags
    ):
        policy_flags.extend(["--cache-reuse", "64"])

    argv: list[str] = [
        llama_server_bin,
        "-m", str(gp),
        "--host", bind_s,
        "--port", str(port),
        "-c", str(ctx),
        "-np", str(parallel),
        "--flash-attn", "on",
    ]
    argv.extend(policy_flags)
    if lookup_cache_static is not None:
        lp = Path(_reject_control_chars(str(lookup_cache_static), "lookup_cache_static"))
        if lp.is_symlink():
            raise ValueError(f"refusing symlink lookup cache: {lp}")
        argv.extend(["--lookup-cache-static", str(lp)])

    env: dict[str, str] = {}
    env.update(sv11["env"])
    env.update(qt14["env"])
    env.update(sidecar_draft["env"])
    # Lossless Zero-Flag defaults (opt out explicitly via env var = 0 or --no-autoconfig).
    env["SANDRUNE_RADIX_PREFIX"] = "1"
    env["SANDRUNE_RESULT_CACHE"] = "1"
    # SANDRUNE_SELF_SPEC stays opt-in via --self-spec or SANDRUNE_SELF_SPEC=1:
    # default-on loop_draft slowed Dory 2.0-4B -3.4%..-15.8% decode and -30% prefill
    # on Pascal sm_61 and Intel Vulkan0 due to full prompt reset in ctx_dft.
    if cache_configured:
        env["SANDRUNE_MOE_PREFETCH"] = "1"
    # KENG v1 integrity/geometry is not a binding to the target model checkpoint.
    # Never infer the sidecar from a sibling filename. The operator may explicitly
    # select a trusted intended sidecar via --engram or KYANITE_ENGRAM_PATH; the
    # native loader still validates the format and geometry at runtime.

    return {
        "schema": "sandrune.autoconfig_serve.v1",
        "gguf_path": str(gp),
        "model": {
            "arch": geom["arch"],
            "n_layers": geom["n_layers"],
            "swa_window": geom["swa_window"],
            "full_interval": geom["full_interval"],
            "expert_count": geom["expert_count"],
            "is_swa": geom["is_swa"],
            "is_hybrid": geom["is_hybrid"],
            "is_moe": geom["is_moe"],
            "has_embedded_ple": geom["has_embedded_ple"],
            "model_gib": round(geom["model_gib"], 4),
            "vocab": geom["vocab"],
        },
        "host": asdict(host),
        "safe_budget_gib": round(safe_budget, 4),
        "policies": {
            "kv15": kv15,
            "qt05": qt05,
            "qt14": qt14,
            "sv11": sv11,
            "ke06": ke06,
            "ple": ple,
            "sidecar_draft": sidecar_draft,
            "engram_sidecar": None,
            "lossless_recipe_hints": recipe_hints,
        },
        "policy_flags": policy_flags,
        "argv": argv,
        "env": env,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SV-13 SandRunes end-to-end serve auto-configurator")
    parser.add_argument("gguf", help="Path to GGUF model file")
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--draft-enabled", action="store_true")
    parser.add_argument("--target-vocab-cap", type=int, default=None)
    parser.add_argument("--draft-vocab-cap", type=int, default=None)
    parser.add_argument("--cache-ram", default="auto")
    parser.add_argument("--lookup-cache-static", default=None)
    parser.add_argument("--emit-device-profile", default=None, help="Write KE-06 bootstrap device profile JSON")
    parser.add_argument("--pipeline", choices=("convert", "pull", "run"), default=None)
    parser.add_argument("--hf-dir", default=None)
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    plan = autoconfig_serve(
        args.gguf,
        ctx=args.ctx,
        parallel=args.parallel,
        host_bind=args.host,
        port=args.port,
        draft_enabled=args.draft_enabled,
        target_vocab_cap=args.target_vocab_cap,
        draft_vocab_cap=args.draft_vocab_cap,
        cache_ram=args.cache_ram,
        lookup_cache_static=args.lookup_cache_static,
    )
    if args.emit_device_profile:
        sandrune_common.atomic_write_json(
            Path(args.emit_device_profile),
            plan["policies"]["ke06"],
            mode=0o600,
            refuse_symlink=True,
        )
    if args.pipeline:
        plan["pipeline_argv"] = build_pipeline_argv(
            args.pipeline,
            gguf_path=args.gguf,
            hf_dir=args.hf_dir,
            hf_repo=args.hf_repo,
            run_argv=plan["argv"],
        )
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
    else:
        env_prefix = " ".join(f"{k}={v}" for k, v in sorted(plan["env"].items()))
        cmd_str = " ".join(plan["argv"])
        print(f"{env_prefix} {cmd_str}".strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
