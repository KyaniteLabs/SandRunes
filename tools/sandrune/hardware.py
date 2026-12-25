#!/usr/bin/env python3
"""Canonical hardware probing and bandwidth anchors for SandRunes (zero curses).

Separates datasheet peak DRAM bandwidth (`peak_dram_gbs`) from empirically
measured sustained kernel/STREAM bandwidth (`sustained_roof_gbs`) so roofline
percentages never conflate the two physical quantities.
"""

from __future__ import annotations

import ctypes
import glob
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
FLOOR_PCT = 99.0
GOAL_PCT = 99.9


@dataclass(frozen=True)
class DeviceBandwidth:
    """Distinguish theoretical datasheet peak from measured sustained roof."""

    peak_dram_gbs: float
    sustained_roof_gbs: float


STEAM_DECK_BW = DeviceBandwidth(peak_dram_gbs=88.0, sustained_roof_gbs=84.1)

# Theoretical LPDDR/HBM datasheet peak bandwidth (GB/s) for Apple Silicon.
APPLE_PEAK_BW_GBS: dict[str, float] = {
    "M5 Max": 546.0,
    "M5 Pro": 273.0,
    "M5": 153.6,
    "M4 Max": 546.0,
    "M4 Pro": 273.0,
    "M4": 120.0,
    "M3 Ultra": 800.0,
    "M3 Max": 400.0,
    "M3 Pro": 150.0,
    "M3": 100.0,
    "M2 Ultra": 800.0,
    "M2 Max": 400.0,
    "M2 Pro": 200.0,
    "M2": 100.0,
    "M1 Ultra": 800.0,
    "M1 Max": 400.0,
    "M1 Pro": 200.0,
    "M1": 68.25,
}

# Measured sustained memory bandwidth reference (GB/s) for Apple Silicon.
# M4 Air DRAM reference is 106.5 GB/s (fixing stale 102.0 GB/s entries).
APPLE_SUSTAINED_BW_GBS: dict[str, float] = {
    "M5 Max": 465.0,
    "M5 Pro": 235.0,
    "M5": 130.0,
    "M4 Max": 464.0,
    "M4 Pro": 232.0,
    "M4": 106.5,
    "M3 Ultra": 680.0,
    "M3 Max": 340.0,
    "M3 Pro": 127.5,
    "M3": 85.0,
    "M2 Ultra": 680.0,
    "M2 Max": 340.0,
    "M2 Pro": 170.0,
    "M2": 85.0,
    "M1 Ultra": 680.0,
    "M1 Max": 340.0,
    "M1 Pro": 168.6,
    "M1": 58.0,
}

# Combined lookup for Vulkan device-string matching (sustained GB/s).
DEVICE_SUSTAINED_BW_GBS: dict[str, float] = {
    **APPLE_SUSTAINED_BW_GBS,
    "RADV VANGOGH": STEAM_DECK_BW.sustained_roof_gbs,
    "Custom GPU 0405": STEAM_DECK_BW.sustained_roof_gbs,
    "RTX 2060": 247.12,
    "GTX 1060": 192.2,
    "Orin": 102.0,
}


REFERENCE_FLEET: tuple[dict[str, object], ...] = (
    {
        "name": "Steam Deck",
        "short": "Steam Deck",
        "device": "RDNA2",
        "kernel": "f16",
        "bw_gbs": 84.6,
        "roof_pct": 99.7,
        "roof_gbs": 84.9,
        "slc": False,
        "note": "Floor +0.7 pt on f16; CPU q8_0 at 99.4%",
    },
    {
        "name": "Apple M4 Air",
        "short": "M4 Air",
        "device": "Apple M4",
        "kernel": "q4_0",
        "bw_gbs": 110.3,
        "roof_pct": None,
        "roof_gbs": 106.5,
        "slc": True,
        "note": "DRAM ref 106.5 GB/s; q3_K 107.8 GB/s *SLC; CPU 92.6 GB/s",
    },
    {
        "name": "Omarchy M1 Pro",
        "short": "M1 Pro",
        "device": "Apple M1 Pro",
        "kernel": "f16",
        "bw_gbs": 165.4,
        "roof_pct": None,
        "roof_gbs": 162.2,
        "slc": False,
        "note": "DRAM ref 162.2 GB/s; +18.5% gain; effective throughput",
    },
    {
        "name": "Mac Mini M1",
        "short": "Mac Mini M1",
        "device": "Apple M1",
        "kernel": "f16",
        "bw_gbs": 62.4,
        "roof_pct": None,
        "roof_gbs": None,
        "slc": False,
        "note": "Measured bandwidth; DRAM roof pending",
    },
    {
        "name": "Dell XPS 17",
        "short": "XPS 17",
        "device": "RTX 2060",
        "kernel": "q6_K",
        "bw_gbs": 249.7,
        "roof_pct": None,
        "roof_gbs": None,
        "slc": False,
        "note": "6 of 8 quants at roof",
    },
    {
        "name": "Jetson Orin Nano",
        "short": "Orin Nano",
        "device": "Jetson",
        "kernel": "f16",
        "bw_gbs": 92.9,
        "roof_pct": None,
        "roof_gbs": None,
        "slc": False,
        "note": "Measured bandwidth; matching DRAM roof pending",
    },
    {
        "name": "GTX 1060 6GB",
        "short": "GTX 1060",
        "device": "GTX 1060",
        "kernel": "q4_K",
        "bw_gbs": 192.2,
        "roof_pct": None,
        "roof_gbs": None,
        "slc": False,
        "note": "Datasheet peak 192.2 GB/s GDDR5 (sustained roof unmeasured); 6 GiB VRAM; "
                "INT8 DP4A 4:1, no coopmat, no tensor cores (Pascal GP106 sm_61); "
                "2026-12-23 trial receipts: CUDA0 tg128 16.43 t/s, Vulkan0 tg128 12.84 t/s on 4B Q4_K_M",
    },
)


def load_roof_device_anchors(anchors_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load roof_device_anchors.json exposing distinct peak_dram_gbs and sustained_roof_gbs."""
    path = anchors_path or (Path(__file__).resolve().parent / "design_space" / "roof_device_anchors.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for item in data.get("devices", []):
        dev_id = str(item.get("id") or "")
        if not dev_id:
            continue
        bw = float(item["bw_gbs"])
        emp = bool(item.get("bw_is_empirical", False))
        peak = bw if not emp else (STEAM_DECK_BW.peak_dram_gbs if dev_id == "steamdeck_rdna2" else bw)
        sustained = bw if emp else (APPLE_SUSTAINED_BW_GBS["M4"] if dev_id == "m4_metal" else bw)
        out[dev_id] = {
            **item,
            "peak_dram_gbs": peak,
            "sustained_roof_gbs": sustained,
        }
    return out


@dataclass
class MemInfo:
    total_gib: float = 0.0
    available_gib: float = 0.0
    swap_total_gib: float = 0.0
    swap_free_gib: float = 0.0

    @property
    def used_gib(self) -> float:
        return max(0.0, self.total_gib - self.available_gib)

    @property
    def swap_used_gib(self) -> float:
        return max(0.0, self.swap_total_gib - self.swap_free_gib)

    @property
    def safe_budget_gib(self) -> float:
        return max(1.0, self.total_gib - 4.0) if self.total_gib > 0 else 8.0


@dataclass
class ThermalInfo:
    ac_online: bool | None = None
    system_w: float | None = None
    heatpipe_w: float | None = None
    fan_rpms: list[int] = field(default_factory=list)


@dataclass
class VulkanInfo:
    device: str = "unknown"
    driver: str = "unknown"
    api: str = "unknown"
    subgroup_size: int = 0
    coopmat_live: bool = False
    push_descriptor: bool = False
    coopmat_status: str = "OFF"  # ACTIVE | READY | OFF
    coopmat_icd: str = ""
    peak_bw_gbs: float | None = None
    sustained_bw_gbs: float | None = None
    error: str | None = None


@dataclass
class ServiceUnit:
    name: str
    load: str
    active: str
    sub: str
    description: str = ""


@dataclass
class ModelEntry:
    path: Path
    display_name: str
    size_bytes: int
    tag: str  # FITS_CLEAN | TIGHT_CGROUP | OOM_RISK | ADDON
    shards_note: str = ""

    @property
    def size_gib(self) -> float:
        return self.size_bytes / (1024.0 ** 3)


@dataclass
class FleetRecord:
    name: str
    short: str
    device: str
    kernel: str
    bw_gbs: float | None = None
    roof_pct: float | None = None
    roof_gbs: float | None = None
    slc: bool = False
    note: str = ""
    is_local: bool = False


@dataclass
class EvolveEntry:
    source: str
    regime: str
    speedup_pct: float | None = None
    roof_pct: float | None = None
    passed: int = 0
    failed: int = 0
    note: str = ""


@dataclass
class EvolveSummary:
    has_runs: bool = False
    receipt_count: int = 0
    latest_source: str = ""
    device: str = ""
    total_candidates: int = 0
    eligible_candidates: int = 0
    failing_candidates: int = 0
    replay_coverage: float | None = None
    held_out_coverage: float | None = None
    tests_passed: int = 0
    tests_failed: int = 0
    best_speedup_pct: float | None = None
    best_regime: str = ""
    best_roof_pct: float | None = None
    climb_history: list[float] = field(default_factory=list)
    entries: list[EvolveEntry] = field(default_factory=list)
    scanned_dirs: list[str] = field(default_factory=list)


def _exe_name(binary: str) -> str:
    if sys.platform == "win32" and not binary.lower().endswith(".exe"):
        return f"{binary}.exe"
    return binary


def _sanitize_text(text: str) -> str:
    """Strip ASCII/C1 control characters and Unicode bidi/format chars."""
    out: list[str] = []
    for ch in str(text):
        cp = ord(ch)
        if cp < 32 or cp == 127 or (0x80 <= cp <= 0x9F) or unicodedata.category(ch) == "Cf":
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def read_text(path: str | Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def compact_path(p: Path) -> str:
    try:
        rel = p.relative_to(Path.home())
        return f"~/{rel}" if str(rel) != "." else "~"
    except ValueError:
        return str(p)


def find_sandrune_cli() -> Path | None:
    script_dir = Path(__file__).resolve().parent
    names = ("sandrune.exe", "sandrunes.exe", "sandrune", "sandrunes") if sys.platform == "win32" else ("sandrune", "sandrunes")
    for name in names:
        sibling = script_dir / name
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return sibling
    for name in names:
        which = shutil.which(name)
        if which:
            return Path(which)
    for name in names:
        local = Path.home() / ".local/bin" / name
        if local.is_file() and os.access(local, os.X_OK):
            return local
    return None


def default_coopmat_icd_candidates() -> list[Path]:
    candidates: list[Path] = []
    env_icd = (os.environ.get("SANDRUNES_COOPMAT_ICD") or os.environ.get("SANDRUNE_COOPMAT_ICD") or "").strip()
    if env_icd:
        candidates.append(Path(env_icd).expanduser())
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    data_base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local/share")
    candidates.extend([
        Path.home() / ".local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json",
        data_base / "sandrune/asahi_icd.json",
        Path("/opt/sandrune/share/vulkan/icd.d/sandrune_asahi_icd.json"),
        Path("/usr/share/vulkan/icd.d/sandrune_asahi_icd.json"),
    ])
    return candidates


def detect_coopmat_icd() -> Path | None:
    env_icd = (os.environ.get("SANDRUNES_COOPMAT_ICD") or os.environ.get("SANDRUNE_COOPMAT_ICD") or "").strip()
    if env_icd:
        p = Path(env_icd).expanduser()
        return p if p.is_file() else None
    for cand in default_coopmat_icd_candidates():
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _win32_mem_info() -> MemInfo:
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return MemInfo()
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return MemInfo()
        gib = 1024.0 ** 3
        total = float(stat.ullTotalPhys) / gib
        avail = float(stat.ullAvailPhys) / gib
        swap_tot = max(0.0, float(stat.ullTotalPageFile) - float(stat.ullTotalPhys)) / gib
        swap_free = max(0.0, float(stat.ullAvailPageFile) - float(stat.ullAvailPhys)) / gib
        return MemInfo(
            total_gib=total,
            available_gib=avail,
            swap_total_gib=swap_tot,
            swap_free_gib=swap_free,
        )
    except (OSError, AttributeError, ValueError, TypeError):
        return MemInfo()


def get_mem_info() -> MemInfo:
    if sys.platform == "win32":
        return _win32_mem_info()
    vals: dict[str, float] = {}
    meminfo = read_text("/proc/meminfo")
    if meminfo:
        for line in meminfo.splitlines():
            m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
            if m:
                vals[m.group(1)] = int(m.group(2)) / (1024.0 * 1024.0)
        return MemInfo(
            total_gib=vals.get("MemTotal", 0.0),
            available_gib=vals.get("MemAvailable", 0.0),
            swap_total_gib=vals.get("SwapTotal", 0.0),
            swap_free_gib=vals.get("SwapFree", 0.0),
        )
    if sys.platform == "darwin":
        total = 0.0
        avail = 0.0
        try:
            raw_tot = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            total = int(raw_tot) / (1024.0 ** 3)
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
        try:
            vs = subprocess.check_output(["vm_stat"], text=True, timeout=3)
            pm = re.search(r"page size of (\d+) bytes", vs)
            psize = int(pm.group(1)) if pm else 16384
            pages = 0
            for key in ("Pages free", "Pages inactive", "Pages speculative"):
                km = re.search(rf"^{re.escape(key)}:\s+(\d+)\.", vs, re.MULTILINE)
                if km:
                    pages += int(km.group(1))
            avail = (pages * psize) / (1024.0 ** 3)
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
        return MemInfo(total_gib=total, available_gib=avail)
    return MemInfo()


def _is_ascii_uint(s: str) -> bool:
    return bool(s) and s.isascii() and s.isdigit()


def _read_amd_gtt_free_gib() -> float | None:
    lowest: float | None = None
    for card in sorted(glob.glob("/sys/class/drm/card*/device")):
        gu = read_text(f"{card}/mem_info_gtt_used")
        gt = read_text(f"{card}/mem_info_gtt_total")
        if _is_ascii_uint(gu) and _is_ascii_uint(gt):
            gtt_free = max(0, int(gt) - int(gu)) / (1024.0 ** 3)
            if lowest is None or gtt_free < lowest:
                lowest = gtt_free
    return lowest


def _is_apple_device(device_name: str, driver_name: str = "") -> bool:
    s = f"{device_name} {driver_name}"
    return ("Apple M" in s) or ("Honeykrisp" in s) or ("MTL" in s and sys.platform == "darwin")


def get_thermal_info() -> ThermalInfo:
    info = ThermalInfo()
    for ps in sorted(glob.glob("/sys/class/power_supply/*")):
        ps_type = read_text(f"{ps}/type").lower()
        name = Path(ps).name.lower()
        if ps_type == "mains" or "ac" in name:
            v = read_text(f"{ps}/online")
            if v in ("0", "1"):
                info.ac_online = (v == "1")
                break

    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        hw_name = read_text(f"{hw}/name")
        if hw_name == "macsmc_hwmon":
            for lbl_path in sorted(glob.glob(f"{hw}/*_label")):
                lbl = read_text(lbl_path)
                inp_path = lbl_path.removesuffix("_label") + "_input"
                try:
                    val = int(read_text(inp_path))
                except ValueError:
                    continue
                if lbl == "Total System Power":
                    info.system_w = val / 1e6
                elif lbl == "Heatpipe Power":
                    info.heatpipe_w = val / 1e6
                elif lbl.startswith("Fan "):
                    info.fan_rpms.append(val)
        elif hw_name in ("amdgpu", "steamdeck_hwmon", "dell_smm", "pwmfan", "ina3221"):
            for pwr in (f"{hw}/power1_average", f"{hw}/power1_input"):
                v = read_text(pwr)
                if _is_ascii_uint(v):
                    w_val = int(v) / 1e6
                    if hw_name == "amdgpu" and info.heatpipe_w is None:
                        info.heatpipe_w = w_val
                    elif info.system_w is None:
                        info.system_w = w_val
                    break
            if hw_name == "ina3221" and info.system_w is None:
                total_mw = 0.0
                for ch in (1, 2, 3):
                    mv = read_text(f"{hw}/in{ch}_input")
                    ma = read_text(f"{hw}/curr{ch}_input")
                    if _is_ascii_uint(mv) and _is_ascii_uint(ma):
                        total_mw += (int(mv) * int(ma)) / 1000.0
                if total_mw > 0:
                    info.system_w = total_mw / 1000.0
            for fp in sorted(glob.glob(f"{hw}/fan*_input")):
                fv = read_text(fp)
                if _is_ascii_uint(fv) and int(fv) > 0:
                    info.fan_rpms.append(int(fv))
    if info.system_w is None:
        for ps in sorted(glob.glob("/sys/class/power_supply/BAT*")):
            pn = read_text(f"{ps}/power_now")
            if _is_ascii_uint(pn) and int(pn) > 0:
                info.system_w = int(pn) / 1e6
                break
    nv_smi = shutil.which(_exe_name("nvidia-smi"))
    if info.heatpipe_w is None and nv_smi:
        try:
            nv = subprocess.check_output(
                [nv_smi, "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, text=True, timeout=2,
            ).strip().splitlines()
            if nv:
                info.heatpipe_w = float(nv[0].strip())
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
    return info


def _gpu_block_rank(block: str) -> int:
    if "Apple M" in block or "Honeykrisp" in block:
        return 0
    if "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" in block:
        return 1
    if "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU" in block:
        return 2
    if "PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU" in block:
        return 3
    return 4


def _select_vulkan_gpu_block(txt: str) -> str:
    blocks = re.split(r"(?=^GPU\d+:)", txt, flags=re.MULTILINE)
    gpu_blocks = [b for b in blocks if re.match(r"^GPU\d+:", b)]
    if not gpu_blocks:
        return txt
    return min(gpu_blocks, key=_gpu_block_rank)


def get_vulkan_info() -> VulkanInfo:
    vk = VulkanInfo()
    icd = detect_coopmat_icd()
    if icd is not None:
        vk.coopmat_icd = str(icd)

    amd_gtt_free = _read_amd_gtt_free_gib()
    if amd_gtt_free is not None and amd_gtt_free < 0.05:
        vk.device = "AMD GPU (GTT exhausted)"
        vk.driver = "amdgpu/radv"
        vk.api = "skipped"
        vk.error = "AMD GTT free < 50 MiB; skipped Vulkan probe to avoid amdgpu ttm_global_swapout lockup"
        vk.coopmat_status = "READY" if icd is not None else "OFF"
        return vk

    vkinfo_bin = shutil.which(_exe_name("vulkaninfo"))
    if not vkinfo_bin and sys.platform == "win32":
        vk_sdk = os.environ.get("VULKAN_SDK", "").strip()
        if vk_sdk:
            cand_vkinfo = Path(vk_sdk) / "Bin" / "vulkaninfo.exe"
            if cand_vkinfo.is_file():
                vkinfo_bin = str(cand_vkinfo)
    if vkinfo_bin:
        try:
            proc = subprocess.run(
                [vkinfo_bin],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=6,
            )
            if proc.returncode == 0:
                txt = _select_vulkan_gpu_block(proc.stdout)
                for pat, attr in (
                    (r"deviceName\s*=\s*(.+)", "device"),
                    (r"driverInfo\s*=\s*(.+)", "driver"),
                ):
                    m = re.search(pat, txt)
                    if m:
                        setattr(vk, attr, _sanitize_text(m.group(1).strip()))
                m_api = re.search(r"apiVersion\s*=\s*(?:\d+\s*\()?([0-9]+\.[0-9]+\.[0-9]+)", txt)
                if m_api:
                    vk.api = m_api.group(1).strip()
                m = re.search(r"subgroupSize\s*=\s*(\d+)", txt)
                if m:
                    vk.subgroup_size = int(m.group(1))
                vk.push_descriptor = "VK_KHR_push_descriptor" in txt
                vk.coopmat_live = "VK_KHR_cooperative_matrix" in txt
            else:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:]
                vk.error = f"vulkaninfo exit {proc.returncode}" + (f": {_sanitize_text(tail[0])}" if tail else "")
        except (subprocess.SubprocessError, OSError) as exc:
            vk.error = f"vulkaninfo error: {exc}"
    else:
        vk.error = "vulkaninfo not found in PATH"

    if vk.device == "unknown":
        cli_path = find_sandrune_cli()
        env_bin = (os.environ.get("SANDRUNES_BIN_DIR") or os.environ.get("SANDRUNE_BIN_DIR") or "").strip()
        lb_name = _exe_name("llama-bench")
        cand_bins: list[Path] = []
        if env_bin:
            cand_bins.append(Path(env_bin).expanduser() / lb_name)
        if cli_path is not None:
            resolved_cli = cli_path.resolve()
            if len(resolved_cli.parents) >= 3:
                cand_bins.append(resolved_cli.parents[2] / "build-sandrune/bin" / lb_name)
                if sys.platform == "win32":
                    cand_bins.append(resolved_cli.parents[2] / "build-sandrune/bin/Release" / lb_name)
        cand_bins.extend([Path.cwd() / "build-sandrune/bin" / lb_name, Path("/opt/sandrune/bin") / lb_name])
        if sys.platform == "win32":
            cand_bins.append(Path.cwd() / "build-sandrune/bin/Release" / lb_name)
        for lb in cand_bins:
            if lb.is_file() and os.access(lb, os.X_OK):
                try:
                    env_lb = os.environ.copy()
                    if sys.platform == "darwin":
                        env_lb.setdefault("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1")
                    if sys.platform == "win32":
                        p_parts = [str(lb.parent)]
                        if (lb.parent.parent / "lib").is_dir():
                            p_parts.append(str(lb.parent.parent / "lib"))
                        if env_lb.get("PATH"):
                            p_parts.append(env_lb["PATH"])
                        env_lb["PATH"] = ";".join(p_parts)
                    else:
                        ld_parts = [str(lb.parent)]
                        if (lb.parent.parent / "lib").is_dir():
                            ld_parts.append(str(lb.parent.parent / "lib"))
                        if env_lb.get("LD_LIBRARY_PATH"):
                            ld_parts.append(env_lb["LD_LIBRARY_PATH"])
                        env_lb["LD_LIBRARY_PATH"] = ":".join(ld_parts)
                    p = subprocess.run([str(lb), "--list-devices"], env=env_lb, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=8)
                    comb = (p.stdout or "") + "\n" + (p.stderr or "")
                    devs = re.findall(r"^\s*(Vulkan\d+|MTL\d+):\s*(.+?)\s*\((\d+)\s*MiB,", comb, flags=re.MULTILINE)
                    if devs:
                        def _drank(item: tuple[str, str, str]) -> tuple[int, int]:
                            _, nm, mb = item
                            if "Apple M" in nm or "Honeykrisp" in nm:
                                return (0, -int(mb))
                            if any(v in nm for v in ("NVIDIA", "GeForce", "RTX", "Radeon", "Arc")):
                                return (1, -int(mb))
                            return (2, -int(mb))
                        best_id, best_name, _ = min(devs, key=_drank)
                        vk.device = _sanitize_text(best_name.strip())
                        vk.driver = best_id
                        vk.coopmat_live = "KHR_coopmat" in comb or "NV_coopmat" in comb
                        vk.error = None
                except (subprocess.SubprocessError, OSError):
                    pass
                break

    if vk.device == "unknown":
        nv_smi = shutil.which(_exe_name("nvidia-smi"))
        if nv_smi:
            try:
                p_nv = subprocess.run(
                    [nv_smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=4,
                )
                if p_nv.returncode == 0 and p_nv.stdout.strip():
                    first_line = p_nv.stdout.strip().splitlines()[0]
                    parts = [x.strip() for x in first_line.split(",")]
                    if parts and parts[0]:
                        vk.device = _sanitize_text(parts[0])
                        drv = _sanitize_text(parts[1]) if len(parts) > 1 and parts[1] else "CUDA"
                        vk.driver = f"NVIDIA {drv}"
                        vk.api = "CUDA"
                        vk.error = None
            except (subprocess.SubprocessError, OSError):
                pass

    if vk.device == "unknown" and sys.platform == "darwin":
        chip_name = ""
        try:
            p_sys = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            if p_sys.returncode == 0:
                chip_name = p_sys.stdout.strip()
        except (subprocess.SubprocessError, OSError):
            chip_name = ""
        if not chip_name and platform.machine().lower() in ("arm64", "aarch64"):
            chip_name = "Apple Silicon"
        if chip_name:
            vk.device = _sanitize_text(chip_name)
            vk.driver = "MTL0"
            vk.api = "Metal"
            vk.subgroup_size = 32
            vk.error = None

    for chip, bw in DEVICE_SUSTAINED_BW_GBS.items():
        if chip in vk.device:
            vk.sustained_bw_gbs = bw
            vk.peak_bw_gbs = bw
            break
    for chip, peak in APPLE_PEAK_BW_GBS.items():
        if chip in vk.device and _is_apple_device(vk.device, vk.driver):
            vk.peak_bw_gbs = peak
            break

    if vk.coopmat_live:
        vk.coopmat_status = "ACTIVE"
    elif icd is not None:
        vk.coopmat_status = "READY"
    else:
        vk.coopmat_status = "OFF"

    return vk


def get_systemd_units() -> list[ServiceUnit]:
    if not shutil.which("systemctl"):
        units_fb: list[ServiceUnit] = []
        if sys.platform != "win32":
            try:
                cp = subprocess.run(
                    ["ps", "-axo", "pid=,command="],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=2,
                    check=False,
                )
                if cp.returncode == 0:
                    for raw in cp.stdout.splitlines():
                        parts = raw.strip().split(None, 1)
                        if len(parts) < 2:
                            continue
                        pid_s, cmd_s = parts[0], parts[1]
                        if "llama-server" in cmd_s and "grep" not in cmd_s:
                            port_m = re.search(r"--port\s+(\d+)", cmd_s)
                            label = f"llama-server:{port_m.group(1)}" if port_m else f"llama-server (pid {pid_s})"
                            desc_parts: list[str] = []
                            alias_m = re.search(r"--alias\s+(\S+)", cmd_s)
                            if alias_m:
                                desc_parts.append(f"alias={alias_m.group(1)}")
                            model_m = re.search(r"(?:--model|-m)\s+(\S+)", cmd_s)
                            if model_m:
                                desc_parts.append(Path(model_m.group(1)).name)
                            ctx_m = re.search(r"(?:--ctx-size|-c)\s+(\d+)", cmd_s)
                            if ctx_m:
                                desc_parts.append(f"ctx={ctx_m.group(1)}")
                            safe_desc = ", ".join(desc_parts) if desc_parts else "local inference server"
                            units_fb.append(ServiceUnit(
                                name=_sanitize_text(label),
                                load="process",
                                active="active",
                                sub="running",
                                description=_sanitize_text(safe_desc[:80]),
                            ))
            except (subprocess.SubprocessError, OSError):
                return []
        return units_fb
    try:
        proc = subprocess.run(
            [
                "systemctl", "--user", "list-units",
                "--type=service", "--all", "--no-legend", "--plain",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2,
        )
        if proc.returncode != 0:
            return []
    except (subprocess.SubprocessError, OSError):
        return []

    units: list[ServiceUnit] = []
    for raw in proc.stdout.splitlines():
        parts = raw.split(None, 4)
        if len(parts) < 4:
            continue
        unit_name, load, active, sub = parts[0], parts[1], parts[2], parts[3]
        desc = _sanitize_text(parts[4].strip()) if len(parts) > 4 else ""
        lower = unit_name.lower()
        if not any(k in lower for k in ("sandrune-", "llama", "minicpm", "embeddinggemma", "qwen", "ollama")):
            continue
        units.append(ServiceUnit(
            name=_sanitize_text(unit_name.removesuffix(".service")),
            load=_sanitize_text(load),
            active=_sanitize_text(active),
            sub=_sanitize_text(sub),
            description=desc,
        ))

    def sort_key(u: ServiceUnit) -> tuple[int, str]:
        rank = 0 if u.sub == "running" else (1 if u.active == "activating" else (2 if u.active == "failed" else 3))
        return (rank, u.name)

    units.sort(key=sort_key)
    return units


def resolve_model_dirs(explicit_dir: str | None) -> list[Path]:
    if explicit_dir:
        p = Path(explicit_dir).expanduser()
        return [p] if p.is_dir() else []

    candidates: list[Path] = []
    env_dirs = (os.environ.get("SANDRUNES_MODELS_DIR") or os.environ.get("SANDRUNE_MODELS_DIR") or "").strip()
    if env_dirs:
        for item in env_dirs.split(os.pathsep):
            if item.strip():
                candidates.append(Path(item.strip()).expanduser())

    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            candidates.append(Path(local_app) / "sandrune/models")
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    data_base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local/share")
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    cache_base = Path(xdg_cache).expanduser() if xdg_cache else (Path.home() / ".cache")

    candidates.extend([
        Path.home() / "models",
        data_base / "sandrune/models",
        cache_base / "sandrune/models",
    ])

    seen: set[Path] = set()
    existing: list[Path] = []
    for c in candidates:
        try:
            if c.is_dir():
                rc = c.resolve()
                if rc not in seen:
                    seen.add(rc)
                    existing.append(c)
        except OSError:
            continue
    return existing


def scan_models(model_dirs: list[Path], mem: MemInfo) -> list[ModelEntry]:
    safe_budget = mem.safe_budget_gib
    exts = {".gguf", ".kloop", ".keng"}
    seen_real: set[Path] = set()
    sharded: dict[tuple[Path, str, int], dict] = {}
    singles: list[tuple[int, Path, str, str]] = []

    for root in model_dirs:
        try:
            iterator = root.rglob("*")
        except OSError:
            continue
        for f in iterator:
            if f.suffix.lower() not in exts:
                continue
            if "ggml-vocab" in f.name.lower():
                continue
            try:
                rp = f.resolve(strict=True)
                st = rp.stat()
            except OSError:
                continue
            if not rp.is_file() or rp in seen_real:
                continue
            seen_real.add(rp)
            m = SHARD_RE.match(f.name)
            if m:
                stem, expected = m.group(1), int(m.group(3))
                key = (rp.parent, stem, expected)
                rec = sharded.setdefault(key, {"size": 0, "count": 0, "first": f, "stem": stem})
                rec["size"] += st.st_size
                rec["count"] += 1
                if f.name < rec["first"].name:
                    rec["first"] = f
            else:
                singles.append((st.st_size, f, f.name, ""))

    raw_entries = list(singles)
    for (_, _, expected), rec in sharded.items():
        inc = " INCOMPLETE" if rec["count"] != expected else ""
        note = f"[{rec['count']}/{expected} shards{inc}]"
        raw_entries.append((rec["size"], rec["first"], f"{rec['stem']}.gguf", note))

    raw_entries.sort(key=lambda x: -x[0])

    entries: list[ModelEntry] = []
    for sz, path, disp, note in raw_entries:
        gb = sz / (1024.0 ** 3)
        name_l = path.name.lower()
        parts_l = {p.lower() for p in path.parts}
        if (
            path.suffix.lower() in (".kloop", ".keng")
            or any(tok in name_l for tok in ("mmproj", "lora", "cvector"))
            or bool(parts_l & {"loras", "lora", "cvectors", "cvector"})
        ):
            tag = "ADDON"
        elif gb <= safe_budget * 0.80:
            tag = "FITS_CLEAN"
        elif gb <= safe_budget * 1.05:
            tag = "TIGHT_CGROUP"
        else:
            tag = "OOM_RISK"
        entries.append(ModelEntry(
            path=path,
            display_name=_sanitize_text(disp),
            size_bytes=sz,
            tag=tag,
            shards_note=note,
        ))
    return entries


def _safe_float(val: object) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    return None


def _safe_int(val: object) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    return None


def collect_evolve_summary(
    cache_dir: Path | None = None,
    evolve_dir: Path | None = None,
) -> EvolveSummary:
    """Read live SandRunes-Evolve receipts from cache and repo evolve directories."""
    summary = EvolveSummary()
    script_dir = Path(__file__).resolve().parent

    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    default_cache = (Path(xdg_cache).expanduser() if xdg_cache else (Path.home() / ".cache")) / "sandrune"
    cdir = cache_dir if cache_dir is not None else default_cache
    edir = evolve_dir if evolve_dir is not None else (script_dir / "evolve")

    json_candidates: list[Path] = []
    scanned: list[str] = []
    for base in (cdir, cdir / "evolve", edir / "receipts", edir):
        try:
            if base.is_dir():
                scanned.append(compact_path(base))
                for p in sorted(base.glob("*.json")):
                    if p.is_file():
                        json_candidates.append(p)
        except OSError:
            continue

    top_receipt = script_dir / "receipts" / "sandrune_evolve_receipt.json"
    if evolve_dir is None and top_receipt.is_file():
        json_candidates.append(top_receipt)

    summary.scanned_dirs = list(dict.fromkeys(scanned))

    seen_real: set[Path] = set()
    parsed_files: list[tuple[float, Path, dict]] = []
    for p in json_candidates:
        try:
            rp = p.resolve(strict=True)
            if rp in seen_real:
                continue
            seen_real.add(rp)
            st = rp.stat()
            if st.st_size <= 0 or st.st_size > 4 * 1024 * 1024:
                continue
            data = json.loads(rp.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(data, dict):
                continue
            if not any(
                k in data
                for k in (
                    "corpus_summary",
                    "coverage_comparison",
                    "test_backend_ops_perf_abba",
                    "test_backend_ops_correctness",
                    "roof_pct",
                    "memory_roof_pct",
                    "climb_history",
                    "generations",
                    "best_roof_pct",
                    "candidates",
                )
            ):
                continue
            parsed_files.append((st.st_mtime, rp, data))
        except (OSError, json.JSONDecodeError, ValueError):
            continue

    if not parsed_files:
        return summary

    parsed_files.sort(key=lambda item: item[0], reverse=True)
    summary.has_runs = True
    summary.receipt_count = len(parsed_files)
    summary.latest_source = _sanitize_text(parsed_files[0][1].name)

    climb_points: list[float] = []
    entries: list[EvolveEntry] = []

    for _, rpath, data in parsed_files:
        src_name = _sanitize_text(rpath.name)

        dev_val = data.get("device") or data.get("device_profile") or data.get("gpu")
        if isinstance(dev_val, str) and dev_val.strip() and not summary.device:
            summary.device = _sanitize_text(dev_val.strip())

        cs = data.get("corpus_summary")
        if isinstance(cs, dict):
            summary.total_candidates = max(summary.total_candidates, _safe_int(cs.get("total_candidates")) or 0)
            summary.eligible_candidates = max(summary.eligible_candidates, _safe_int(cs.get("eligible_total")) or 0)
            summary.failing_candidates = max(summary.failing_candidates, _safe_int(cs.get("failing_total")) or 0)

        cc = data.get("coverage_comparison")
        if isinstance(cc, dict):
            rep = cc.get("replay")
            ho = cc.get("held_out")
            if isinstance(rep, dict):
                v = _safe_float(rep.get("island_db_coverage"))
                if v is not None:
                    summary.replay_coverage = v
            if isinstance(ho, dict):
                v = _safe_float(ho.get("island_db_coverage"))
                if v is not None:
                    summary.held_out_coverage = v

        corr = data.get("test_backend_ops_correctness")
        if isinstance(corr, dict):
            summary.tests_passed += _safe_int(corr.get("total_passed")) or 0
            summary.tests_failed += _safe_int(corr.get("total_failed")) or 0

        abba_list = data.get("test_backend_ops_perf_abba")
        if isinstance(abba_list, list):
            for item in abba_list:
                if not isinstance(item, dict):
                    continue
                regime = _sanitize_text(str(item.get("regime") or item.get("shape") or item.get("slot") or "kernel"))
                sp = _safe_float(item.get("e2e_abba_speedup_pct"))
                if sp is None:
                    sp = _safe_float(item.get("archive_winner_vk_runner_abba_speedup_pct"))
                rpct = _safe_float(item.get("roof_pct"))
                if sp is not None and (summary.best_speedup_pct is None or sp > summary.best_speedup_pct):
                    summary.best_speedup_pct = sp
                    summary.best_regime = regime
                if rpct is not None:
                    climb_points.append(rpct)
                    if summary.best_roof_pct is None or rpct > summary.best_roof_pct:
                        summary.best_roof_pct = rpct
                entries.append(EvolveEntry(
                    source=src_name,
                    regime=regime,
                    speedup_pct=sp,
                    roof_pct=rpct,
                    passed=_safe_int(corr.get("total_passed")) or 0 if isinstance(corr, dict) else 0,
                    failed=_safe_int(corr.get("total_failed")) or 0 if isinstance(corr, dict) else 0,
                    note=_sanitize_text(str(item.get("shape") or "")),
                ))

        for rk in ("roof_pct", "memory_roof_pct", "best_roof_pct"):
            rv = _safe_float(data.get(rk))
            if rv is not None and 0.0 <= rv <= 120.0:
                climb_points.append(rv)
                if summary.best_roof_pct is None or rv > summary.best_roof_pct:
                    summary.best_roof_pct = rv

        hist = data.get("climb_history")
        if isinstance(hist, list):
            for hval in hist:
                hv = _safe_float(hval)
                if hv is not None and 0.0 <= hv <= 120.0:
                    climb_points.append(hv)
                    if summary.best_roof_pct is None or hv > summary.best_roof_pct:
                        summary.best_roof_pct = hv

        gens = data.get("generations")
        if isinstance(gens, list):
            for g in gens:
                if isinstance(g, dict):
                    gv = _safe_float(g.get("best_roof_pct") or g.get("roof_pct"))
                    if gv is not None and 0.0 <= gv <= 120.0:
                        climb_points.append(gv)
                        if summary.best_roof_pct is None or gv > summary.best_roof_pct:
                            summary.best_roof_pct = gv

        if not abba_list and (isinstance(cs, dict) or summary.best_roof_pct is not None):
            entries.append(EvolveEntry(
                source=src_name,
                regime=_sanitize_text(str(data.get("regime") or data.get("device") or "archive")),
                speedup_pct=_safe_float(data.get("best_speedup_pct")),
                roof_pct=_safe_float(data.get("best_roof_pct") or data.get("roof_pct")),
                note=f"candidates={summary.total_candidates}" if summary.total_candidates else "",
            ))

    summary.climb_history = climb_points[-32:]
    summary.entries = entries[:16]
    return summary


def build_fleet_records(vk: VulkanInfo, evolve: EvolveSummary) -> list[FleetRecord]:
    records: list[FleetRecord] = []
    local_dev = vk.device if vk.device and vk.device != "unknown" else "Local Host"
    local_short = "Local Host" if local_dev == "Local Host" else f"Local:{local_dev[:10].strip()}"
    local_bw = vk.sustained_bw_gbs if vk.sustained_bw_gbs is not None else vk.peak_bw_gbs
    local_note = (
        f"DRAM ref {local_bw:.1f} GB/s"
        if local_bw
        else ("Local device; DRAM roof pending" if not vk.error else vk.error[:48])
    )
    records.append(FleetRecord(
        name=f"Local ({local_dev})",
        short=local_short,
        device=local_dev,
        kernel="live",
        bw_gbs=local_bw,
        roof_pct=evolve.best_roof_pct,
        roof_gbs=local_bw,
        slc=False,
        note=local_note,
        is_local=True,
    ))
    for item in REFERENCE_FLEET:
        records.append(FleetRecord(
            name=str(item["name"]),
            short=str(item["short"]),
            device=str(item["device"]),
            kernel=str(item["kernel"]),
            bw_gbs=_safe_float(item.get("bw_gbs")),
            roof_pct=_safe_float(item.get("roof_pct")),
            roof_gbs=_safe_float(item.get("roof_gbs")),
            slc=bool(item.get("slc", False)),
            note=str(item.get("note", "")),
            is_local=False,
        ))
    return records
