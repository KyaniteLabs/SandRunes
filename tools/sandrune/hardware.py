#!/usr/bin/env python3
"""Canonical hardware probing and bandwidth anchors for SandRunes (zero curses).

Separates datasheet peak DRAM bandwidth (``peak_dram_gbs``) from empirically
measured sustained kernel/STREAM bandwidth (``sustained_roof_gbs``) so roofline
percentages never conflate the two physical quantities.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import functools
import glob
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any
import unicodedata

try:
    from . import planner_base as _pb
except ImportError:
    _hw_dir = str(Path(__file__).resolve().parent)
    if _hw_dir not in sys.path:
        sys.path.insert(0, _hw_dir)
    import planner_base as _pb  # type: ignore[no-redef]

SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
FLOOR_PCT = 99.0
GOAL_PCT = 99.9


@dataclass(frozen=True)
class DeviceBandwidth:
    """Distinguish theoretical datasheet peak from measured sustained roof."""

    peak_dram_gbs: float
    sustained_roof_gbs: float


STEAM_DECK_BW = DeviceBandwidth(peak_dram_gbs=88.0, sustained_roof_gbs=84.1)

APPLE_PEAK_BW_GBS: dict[str, float] = dict(_pb.load_planner_catalog("hardware.apple_peak_bw_gbs"))
APPLE_SUSTAINED_BW_GBS: dict[str, float] = dict(_pb.load_planner_catalog("hardware.apple_sustained_bw_gbs"))
DEVICE_SUSTAINED_BW_GBS: dict[str, float] = {
    **APPLE_SUSTAINED_BW_GBS,
    **_pb.load_planner_catalog("hardware.device_sustained_bw_extras"),
}
REFERENCE_FLEET: tuple[dict[str, object], ...] = tuple(
    dict(item) for item in _pb.load_planner_catalog("hardware.reference_fleet")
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
        bw, emp = float(item["bw_gbs"]), bool(item.get("bw_is_empirical", False))
        out[dev_id] = {
            **item,
            "peak_dram_gbs": bw if not emp else (STEAM_DECK_BW.peak_dram_gbs if dev_id == "steamdeck_rdna2" else bw),
            "sustained_roof_gbs": bw if emp else (APPLE_SUSTAINED_BW_GBS["M4"] if dev_id == "m4_metal" else bw),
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
    return f"{binary}.exe" if (sys.platform == "win32" and not binary.lower().endswith(".exe")) else binary


def _sanitize_text(text: str) -> str:
    """Strip ASCII/C1 control characters and Unicode bidi/format chars."""
    return "".join(
        " " if (ord(ch) < 32 or ord(ch) == 127 or 0x80 <= ord(ch) <= 0x9F or unicodedata.category(ch) == "Cf") else ch
        for ch in str(text)
    )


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
        if (cand := script_dir / name).is_file() and os.access(cand, os.X_OK):
            return cand
    for name in names:
        if which := shutil.which(name):
            return Path(which)
    for name in names:
        if (local := Path.home() / ".local/bin" / name).is_file() and os.access(local, os.X_OK):
            return local
    return None


def default_coopmat_icd_candidates() -> list[Path]:
    env_icd = (os.environ.get("SANDRUNES_COOPMAT_ICD") or os.environ.get("SANDRUNE_COOPMAT_ICD") or "").strip()
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    data_base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local/share")
    return ([Path(env_icd).expanduser()] if env_icd else []) + [
        Path.home() / ".local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json",
        data_base / "sandrune/asahi_icd.json",
        Path("/opt/sandrune/share/vulkan/icd.d/sandrune_asahi_icd.json"),
        Path("/usr/share/vulkan/icd.d/sandrune_asahi_icd.json"),
    ]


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
        ("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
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
        return MemInfo(
            total_gib=float(stat.ullTotalPhys) / gib,
            available_gib=float(stat.ullAvailPhys) / gib,
            swap_total_gib=max(0.0, float(stat.ullTotalPageFile) - float(stat.ullTotalPhys)) / gib,
            swap_free_gib=max(0.0, float(stat.ullAvailPageFile) - float(stat.ullAvailPhys)) / gib,
        )
    except (OSError, AttributeError, ValueError, TypeError):
        return MemInfo()


class _DarwinVmStats64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
        ("swapped_count", ctypes.c_uint64),
    ]


class _DarwinXswUsage(ctypes.Structure):
    _fields_ = [
        ("xsu_total", ctypes.c_uint64),
        ("xsu_avail", ctypes.c_uint64),
        ("xsu_used", ctypes.c_uint64),
        ("xsu_pagesize", ctypes.c_uint32),
        ("xsu_encrypted", ctypes.c_int),
    ]


@functools.lru_cache(maxsize=1)
def _darwin_libc() -> Any:
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libc.sysctlbyname.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
    libc.sysctlbyname.restype = ctypes.c_int
    libc.mach_host_self.argtypes = []
    libc.mach_host_self.restype = ctypes.c_uint32
    libc.host_page_size.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)]
    libc.host_page_size.restype = ctypes.c_int
    libc.host_statistics64.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    libc.host_statistics64.restype = ctypes.c_int
    return libc


@functools.lru_cache(maxsize=1)
def _darwin_static_mem_info() -> tuple[float, int, int]:
    libc = _darwin_libc()
    memsize = ctypes.c_uint64(0)
    sz = ctypes.c_size_t(ctypes.sizeof(memsize))
    if libc.sysctlbyname(b"hw.memsize", ctypes.byref(memsize), ctypes.byref(sz), None, 0) != 0 or memsize.value == 0:
        raise OSError("sysctlbyname hw.memsize failed")
    host_port = int(libc.mach_host_self())
    psize = ctypes.c_size_t(0)
    if libc.host_page_size(host_port, ctypes.byref(psize)) != 0 or psize.value == 0:
        raise OSError("host_page_size failed")
    return float(memsize.value) / (1024.0 ** 3), int(psize.value), host_port


def _darwin_vm_mem_info() -> MemInfo | None:
    try:
        libc = _darwin_libc()
        total, psize, host_port = _darwin_static_mem_info()
        stats = _DarwinVmStats64()
        count = ctypes.c_uint32(ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_uint32))
        if libc.host_statistics64(host_port, 4, ctypes.byref(stats), ctypes.byref(count)) != 0:
            return None
        gib = 1024.0 ** 3
        # speculative_count is already included in free_count by host_statistics64(HOST_VM_INFO64).
        avail = ((int(stats.free_count) + int(stats.inactive_count)) * psize) / gib
        swap_total = swap_free = 0.0
        xsw = _DarwinXswUsage()
        xsz = ctypes.c_size_t(ctypes.sizeof(xsw))
        if libc.sysctlbyname(b"vm.swapusage", ctypes.byref(xsw), ctypes.byref(xsz), None, 0) == 0:
            swap_total = float(xsw.xsu_total) / gib
            swap_free = float(xsw.xsu_avail) / gib
        return MemInfo(total_gib=total, available_gib=avail, swap_total_gib=swap_total, swap_free_gib=swap_free)
    except (OSError, AttributeError, ValueError, TypeError):
        return None


@functools.lru_cache(maxsize=1)
def _which_nvidia_smi() -> str | None:
    if sys.platform == "darwin":
        return None
    return shutil.which(_exe_name("nvidia-smi"))


def _darwin_sysctl_mem_info_fallback() -> MemInfo:
    total = avail = 0.0
    try:
        total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()) / (1024.0 ** 3)
    except (subprocess.SubprocessError, OSError, ValueError):
        pass
    try:
        vs = subprocess.check_output(["vm_stat"], text=True, timeout=3)
        pm = re.search(r"page size of (\d+) bytes", vs)
        psize = int(pm.group(1)) if pm else 16384
        pages = sum(int(km.group(1)) for key in ("Pages free", "Pages inactive", "Pages speculative")
                    if (km := re.search(rf"^{re.escape(key)}:\s+(\d+)\.", vs, re.MULTILINE)))
        avail = (pages * psize) / (1024.0 ** 3)
    except (subprocess.SubprocessError, OSError, ValueError):
        pass
    return MemInfo(total_gib=total, available_gib=avail)


def get_mem_info() -> MemInfo:
    if sys.platform == "win32":
        return _win32_mem_info()
    if meminfo := read_text("/proc/meminfo"):
        vals = {m.group(1): int(m.group(2)) / (1024.0 * 1024.0) for line in meminfo.splitlines() if (m := re.match(r"^(\w+):\s+(\d+)\s+kB", line))}
        return MemInfo(
            total_gib=vals.get("MemTotal", 0.0), available_gib=vals.get("MemAvailable", 0.0),
            swap_total_gib=vals.get("SwapTotal", 0.0), swap_free_gib=vals.get("SwapFree", 0.0),
        )
    if sys.platform == "darwin":
        return _darwin_vm_mem_info() or _darwin_sysctl_mem_info_fallback()
    return MemInfo()


def _is_ascii_uint(s: str) -> bool:
    return bool(s) and s.isascii() and s.isdigit()


def _read_amd_gtt_free_gib() -> float | None:
    frees = [
        max(0, int(gt) - int(gu)) / (1024.0 ** 3)
        for card in sorted(glob.glob("/sys/class/drm/card*/device"))
        if _is_ascii_uint(gu := read_text(f"{card}/mem_info_gtt_used")) and _is_ascii_uint(gt := read_text(f"{card}/mem_info_gtt_total"))
    ]
    return min(frees) if frees else None


def _is_apple_device(device_name: str, driver_name: str = "") -> bool:
    s = f"{device_name} {driver_name}"
    return ("Apple M" in s) or ("Honeykrisp" in s) or ("MTL" in s and sys.platform == "darwin")


def get_thermal_info() -> ThermalInfo:
    info = ThermalInfo()
    for ps in sorted(glob.glob("/sys/class/power_supply/*")):
        if read_text(f"{ps}/type").lower() == "mains" or "ac" in Path(ps).name.lower():
            if (v := read_text(f"{ps}/online")) in ("0", "1"):
                info.ac_online = (v == "1")
                break
    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        hw_name = read_text(f"{hw}/name")
        if hw_name == "macsmc_hwmon":
            for lbl_path in sorted(glob.glob(f"{hw}/*_label")):
                lbl = read_text(lbl_path)
                try:
                    val = int(read_text(lbl_path.removesuffix("_label") + "_input"))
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
                if _is_ascii_uint(v := read_text(pwr)):
                    if hw_name == "amdgpu" and info.heatpipe_w is None:
                        info.heatpipe_w = int(v) / 1e6
                    elif info.system_w is None:
                        info.system_w = int(v) / 1e6
                    break
            if hw_name == "ina3221" and info.system_w is None:
                total_mw = sum(
                    (int(mv) * int(ma)) / 1000.0 for ch in (1, 2, 3)
                    if _is_ascii_uint(mv := read_text(f"{hw}/in{ch}_input")) and _is_ascii_uint(ma := read_text(f"{hw}/curr{ch}_input"))
                )
                if total_mw > 0:
                    info.system_w = total_mw / 1000.0
            info.fan_rpms.extend(int(fv) for fp in sorted(glob.glob(f"{hw}/fan*_input")) if _is_ascii_uint(fv := read_text(fp)) and int(fv) > 0)
    if info.system_w is None:
        for ps in sorted(glob.glob("/sys/class/power_supply/BAT*")):
            if _is_ascii_uint(pn := read_text(f"{ps}/power_now")) and int(pn) > 0:
                info.system_w = int(pn) / 1e6
                break
    if info.heatpipe_w is None and (nv_smi := _which_nvidia_smi()):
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
    for rank, tok in enumerate(("DISCRETE_GPU", "INTEGRATED_GPU", "VIRTUAL_GPU"), 1):
        if f"PHYSICAL_DEVICE_TYPE_{tok}" in block:
            return rank
    return 4


def _select_vulkan_gpu_block(txt: str) -> str:
    gpu_blocks = [b for b in re.split(r"(?=^GPU\d+:)", txt, flags=re.MULTILINE) if re.match(r"^GPU\d+:", b)]
    return min(gpu_blocks, key=_gpu_block_rank) if gpu_blocks else txt


def get_vulkan_info() -> VulkanInfo:
    vk = VulkanInfo()
    icd = detect_coopmat_icd()
    if icd is not None:
        vk.coopmat_icd = str(icd)
    if (amd_gtt := _read_amd_gtt_free_gib()) is not None and amd_gtt < 0.05:
        vk.device, vk.driver, vk.api = "AMD GPU (GTT exhausted)", "amdgpu/radv", "skipped"
        vk.error = "AMD GTT free < 50 MiB; skipped Vulkan probe to avoid amdgpu ttm_global_swapout lockup"
        vk.coopmat_status = "READY" if icd is not None else "OFF"
        return vk

    vkinfo_bin = shutil.which(_exe_name("vulkaninfo"))
    if not vkinfo_bin and sys.platform == "win32" and (vk_sdk := os.environ.get("VULKAN_SDK", "").strip()):
        cand = Path(vk_sdk) / "Bin" / "vulkaninfo.exe"
        if cand.is_file():
            vkinfo_bin = str(cand)
    if vkinfo_bin:
        try:
            proc = subprocess.run([vkinfo_bin], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=6)
            if proc.returncode == 0:
                txt = _select_vulkan_gpu_block(proc.stdout)
                for pat, attr in ((r"deviceName\s*=\s*(.+)", "device"), (r"driverInfo\s*=\s*(.+)", "driver")):
                    if m := re.search(pat, txt):
                        setattr(vk, attr, _sanitize_text(m.group(1).strip()))
                if m := re.search(r"apiVersion\s*=\s*(?:\d+\s*\()?([0-9]+\.[0-9]+\.[0-9]+)", txt):
                    vk.api = m.group(1).strip()
                if m := re.search(r"subgroupSize\s*=\s*(\d+)", txt):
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
        cand_bins: list[Path] = [Path(env_bin).expanduser() / lb_name] if env_bin else []
        if cli_path is not None and len(parents := cli_path.resolve().parents) >= 3:
            cand_bins.append(parents[2] / "build-sandrune/bin" / lb_name)
            if sys.platform == "win32":
                cand_bins.append(parents[2] / "build-sandrune/bin/Release" / lb_name)
        cand_bins.extend([Path.cwd() / "build-sandrune/bin" / lb_name, Path("/opt/sandrune/bin") / lb_name])
        if sys.platform == "win32":
            cand_bins.append(Path.cwd() / "build-sandrune/bin/Release" / lb_name)
        for lb in cand_bins:
            if not (lb.is_file() and os.access(lb, os.X_OK)):
                continue
            try:
                env_lb = os.environ.copy()
                if sys.platform == "darwin":
                    env_lb.setdefault("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1")
                path_key, sep = ("PATH", ";") if sys.platform == "win32" else ("LD_LIBRARY_PATH", ":")
                parts = [str(lb.parent)] + ([str(lb.parent.parent / "lib")] if (lb.parent.parent / "lib").is_dir() else [])
                if env_lb.get(path_key):
                    parts.append(env_lb[path_key])
                env_lb[path_key] = sep.join(parts)
                p = subprocess.run([str(lb), "--list-devices"], env=env_lb, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=8)
                comb = (p.stdout or "") + "\n" + (p.stderr or "")
                devs = re.findall(r"^\s*(Vulkan\d+|MTL\d+):\s*(.+?)\s*\((\d+)\s*MiB,", comb, flags=re.MULTILINE)
                if devs:
                    best_id, best_name, _ = min(
                        devs,
                        key=lambda it: (0 if ("Apple M" in it[1] or "Honeykrisp" in it[1]) else (1 if any(v in it[1] for v in ("NVIDIA", "GeForce", "RTX", "Radeon", "Arc")) else 2), -int(it[2])),
                    )
                    vk.device, vk.driver, vk.error = _sanitize_text(best_name.strip()), best_id, None
                    vk.coopmat_live = "KHR_coopmat" in comb or "NV_coopmat" in comb
            except (subprocess.SubprocessError, OSError):
                pass
            break

    if vk.device == "unknown" and (nv_smi := shutil.which(_exe_name("nvidia-smi"))):
        try:
            p_nv = subprocess.run([nv_smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=4)
            if p_nv.returncode == 0 and p_nv.stdout.strip():
                parts = [x.strip() for x in p_nv.stdout.strip().splitlines()[0].split(",")]
                if parts and parts[0]:
                    vk.device, vk.api, vk.error = _sanitize_text(parts[0]), "CUDA", None
                    vk.driver = f"NVIDIA {_sanitize_text(parts[1]) if len(parts) > 1 and parts[1] else 'CUDA'}"
        except (subprocess.SubprocessError, OSError):
            pass

    if vk.device == "unknown" and sys.platform == "darwin":
        chip_name = ""
        try:
            p_sys = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2)
            if p_sys.returncode == 0:
                chip_name = p_sys.stdout.strip()
        except (subprocess.SubprocessError, OSError):
            pass
        if not chip_name and platform.machine().lower() in ("arm64", "aarch64"):
            chip_name = "Apple Silicon"
        if chip_name:
            vk.device, vk.driver, vk.api, vk.subgroup_size, vk.error = _sanitize_text(chip_name), "MTL0", "Metal", 32, None

    for chip, bw in DEVICE_SUSTAINED_BW_GBS.items():
        if chip in vk.device:
            vk.sustained_bw_gbs = vk.peak_bw_gbs = bw
            break
    for chip, peak in APPLE_PEAK_BW_GBS.items():
        if chip in vk.device and _is_apple_device(vk.device, vk.driver):
            vk.peak_bw_gbs = peak
            break
    vk.coopmat_status = "ACTIVE" if vk.coopmat_live else ("READY" if icd is not None else "OFF")
    return vk


def get_systemd_units() -> list[ServiceUnit]:
    if not shutil.which("systemctl"):
        units_fb: list[ServiceUnit] = []
        if sys.platform != "win32":
            try:
                cp = subprocess.run(["ps", "-axo", "pid=,command="], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    text=True, encoding="utf-8", errors="replace", timeout=2, check=False)
                if cp.returncode == 0:
                    for raw in cp.stdout.splitlines():
                        parts = raw.strip().split(None, 1)
                        if len(parts) < 2 or "llama-server" not in parts[1] or "grep" in parts[1]:
                            continue
                        pid_s, cmd_s = parts
                        port_m = re.search(r"--port\s+(\d+)", cmd_s)
                        label = f"llama-server:{port_m.group(1)}" if port_m else f"llama-server (pid {pid_s})"
                        desc_parts = (
                            ([f"alias={m.group(1)}"] if (m := re.search(r"--alias\s+(\S+)", cmd_s)) else [])
                            + ([Path(m.group(1)).name] if (m := re.search(r"(?:--model|-m)\s+(\S+)", cmd_s)) else [])
                            + ([f"ctx={m.group(1)}"] if (m := re.search(r"(?:--ctx-size|-c)\s+(\d+)", cmd_s)) else [])
                        )
                        units_fb.append(ServiceUnit(
                            name=_sanitize_text(label), load="process", active="active", sub="running",
                            description=_sanitize_text((", ".join(desc_parts) or "local inference server")[:80]),
                        ))
            except (subprocess.SubprocessError, OSError):
                return []
        return units_fb
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "list-units", "--type=service", "--all", "--no-legend", "--plain"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", timeout=2,
        )
        if proc.returncode != 0:
            return []
    except (subprocess.SubprocessError, OSError):
        return []
    units: list[ServiceUnit] = []
    for raw in proc.stdout.splitlines():
        parts = raw.split(None, 4)
        if len(parts) < 4 or not any(k in parts[0].lower() for k in ("sandrune-", "llama", "minicpm", "embeddinggemma", "qwen", "ollama")):
            continue
        units.append(ServiceUnit(
            name=_sanitize_text(parts[0].removesuffix(".service")), load=_sanitize_text(parts[1]),
            active=_sanitize_text(parts[2]), sub=_sanitize_text(parts[3]),
            description=_sanitize_text(parts[4].strip()) if len(parts) > 4 else "",
        ))
    units.sort(key=lambda u: (0 if u.sub == "running" else (1 if u.active == "activating" else (2 if u.active == "failed" else 3)), u.name))
    return units


def resolve_model_dirs(explicit_dir: str | None) -> list[Path]:
    if explicit_dir:
        p = Path(explicit_dir).expanduser()
        return [p] if p.is_dir() else []
    candidates: list[Path] = []
    env_dirs = (os.environ.get("SANDRUNES_MODELS_DIR") or os.environ.get("SANDRUNE_MODELS_DIR") or "").strip()
    if env_dirs:
        candidates.extend(Path(it.strip()).expanduser() for it in env_dirs.split(os.pathsep) if it.strip())
    if sys.platform == "win32" and (local_app := os.environ.get("LOCALAPPDATA", "").strip()):
        candidates.append(Path(local_app) / "sandrune/models")
    data_base = Path(os.environ["XDG_DATA_HOME"]).expanduser() if os.environ.get("XDG_DATA_HOME", "").strip() else Path.home() / ".local/share"
    cache_base = Path(os.environ["XDG_CACHE_HOME"]).expanduser() if os.environ.get("XDG_CACHE_HOME", "").strip() else Path.home() / ".cache"
    candidates.extend([Path.home() / "models", data_base / "sandrune/models", cache_base / "sandrune/models"])
    seen: set[Path] = set()
    existing: list[Path] = []
    for c in candidates:
        try:
            if c.is_dir() and (rc := c.resolve()) not in seen:
                seen.add(rc)
                existing.append(c)
        except OSError:
            continue
    return existing


def scan_models(model_dirs: list[Path], mem: MemInfo) -> list[ModelEntry]:
    safe_budget = mem.safe_budget_gib
    seen_real: set[Path] = set()
    sharded: dict[tuple[Path, str, int], dict[str, Any]] = {}
    singles: list[tuple[int, Path, str, str]] = []
    for root in model_dirs:
        try:
            iterator = root.rglob("*")
        except OSError:
            continue
        for f in iterator:
            if f.suffix.lower() not in {".gguf", ".kloop", ".keng"} or "ggml-vocab" in f.name.lower():
                continue
            try:
                rp, st = f.resolve(strict=True), f.resolve(strict=True).stat()
            except OSError:
                continue
            if not rp.is_file() or rp in seen_real:
                continue
            seen_real.add(rp)
            if m := SHARD_RE.match(f.name):
                rec = sharded.setdefault((rp.parent, m.group(1), int(m.group(3))), {"size": 0, "count": 0, "first": f, "stem": m.group(1)})
                rec["size"] += st.st_size
                rec["count"] += 1
                if f.name < rec["first"].name:
                    rec["first"] = f
            else:
                singles.append((st.st_size, f, f.name, ""))

    raw_entries = list(singles) + [
        (rec["size"], rec["first"], f"{rec['stem']}.gguf", f"[{rec['count']}/{exp} shards{' INCOMPLETE' if rec['count'] != exp else ''}]")
        for (_, _, exp), rec in sharded.items()
    ]
    raw_entries.sort(key=lambda x: -x[0])
    entries: list[ModelEntry] = []
    for sz, path, disp, note in raw_entries:
        gb, name_l, parts_l = sz / (1024.0 ** 3), path.name.lower(), {p.lower() for p in path.parts}
        if path.suffix.lower() in (".kloop", ".keng") or any(tok in name_l for tok in ("mmproj", "lora", "cvector")) or (parts_l & {"loras", "lora", "cvectors", "cvector"}):
            tag = "ADDON"
        else:
            tag = "FITS_CLEAN" if gb <= safe_budget * 0.80 else ("TIGHT_CGROUP" if gb <= safe_budget * 1.05 else "OOM_RISK")
        entries.append(ModelEntry(path=path, display_name=_sanitize_text(disp), size_bytes=sz, tag=tag, shards_note=note))
    return entries


def _safe_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def _safe_int(val: object) -> int | None:
    return None if (isinstance(val, bool) or not isinstance(val, int)) else val


def collect_evolve_summary(cache_dir: Path | None = None, evolve_dir: Path | None = None) -> EvolveSummary:
    """Read live SandRunes-Evolve receipts from cache and repo evolve directories."""
    summary = EvolveSummary()
    script_dir = Path(__file__).resolve().parent
    default_cache = (Path(os.environ["XDG_CACHE_HOME"]).expanduser() if os.environ.get("XDG_CACHE_HOME", "").strip() else Path.home() / ".cache") / "sandrune"
    cdir = cache_dir if cache_dir is not None else default_cache
    edir = evolve_dir if evolve_dir is not None else (script_dir / "evolve")

    json_candidates: list[Path] = []
    scanned: list[str] = []
    for base in (cdir, cdir / "evolve", edir / "receipts", edir):
        try:
            if base.is_dir():
                scanned.append(compact_path(base))
                json_candidates.extend(p for p in sorted(base.glob("*.json")) if p.is_file())
        except OSError:
            continue
    if evolve_dir is None and (top_r := script_dir / "receipts" / "sandrune_evolve_receipt.json").is_file():
        json_candidates.append(top_r)
    summary.scanned_dirs = list(dict.fromkeys(scanned))

    marker_keys = (
        "corpus_summary", "coverage_comparison", "test_backend_ops_perf_abba", "test_backend_ops_correctness",
        "roof_pct", "memory_roof_pct", "climb_history", "generations", "best_roof_pct", "candidates",
    )
    seen_real: set[Path] = set()
    parsed_files: list[tuple[float, Path, dict[str, Any]]] = []
    for p in json_candidates:
        try:
            rp = p.resolve(strict=True)
            if rp in seen_real:
                continue
            seen_real.add(rp)
            st = rp.stat()
            if not (0 < st.st_size <= 4 * 1024 * 1024):
                continue
            data = json.loads(rp.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict) and any(k in data for k in marker_keys):
                parsed_files.append((st.st_mtime, rp, data))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
    if not parsed_files:
        return summary

    parsed_files.sort(key=lambda it: it[0], reverse=True)
    summary.has_runs, summary.receipt_count, summary.latest_source = True, len(parsed_files), _sanitize_text(parsed_files[0][1].name)
    climb_points: list[float] = []
    entries: list[EvolveEntry] = []

    def _record_roof(val: object) -> None:
        if (rv := _safe_float(val)) is not None and 0.0 <= rv <= 120.0:
            climb_points.append(rv)
            if summary.best_roof_pct is None or rv > summary.best_roof_pct:
                summary.best_roof_pct = rv

    for _, rpath, data in parsed_files:
        src_name = _sanitize_text(rpath.name)
        dev_val = data.get("device") or data.get("device_profile") or data.get("gpu")
        if isinstance(dev_val, str) and dev_val.strip() and not summary.device:
            summary.device = _sanitize_text(dev_val.strip())
        if isinstance(cs := data.get("corpus_summary"), dict):
            summary.total_candidates = max(summary.total_candidates, _safe_int(cs.get("total_candidates")) or 0)
            summary.eligible_candidates = max(summary.eligible_candidates, _safe_int(cs.get("eligible_total")) or 0)
            summary.failing_candidates = max(summary.failing_candidates, _safe_int(cs.get("failing_total")) or 0)
        if isinstance(cc := data.get("coverage_comparison"), dict):
            if isinstance(cc.get("replay"), dict) and (v := _safe_float(cc["replay"].get("island_db_coverage"))) is not None:
                summary.replay_coverage = v
            if isinstance(cc.get("held_out"), dict) and (v := _safe_float(cc["held_out"].get("island_db_coverage"))) is not None:
                summary.held_out_coverage = v
        if isinstance(corr := data.get("test_backend_ops_correctness"), dict):
            summary.tests_passed += _safe_int(corr.get("total_passed")) or 0
            summary.tests_failed += _safe_int(corr.get("total_failed")) or 0
        if isinstance(abba_list := data.get("test_backend_ops_perf_abba"), list):
            for item in abba_list:
                if not isinstance(item, dict):
                    continue
                regime = _sanitize_text(str(item.get("regime") or item.get("shape") or item.get("slot") or "kernel"))
                sp = _safe_float(item.get("e2e_abba_speedup_pct"))
                if sp is None:
                    sp = _safe_float(item.get("archive_winner_vk_runner_abba_speedup_pct"))
                rpct = _safe_float(item.get("roof_pct"))
                if sp is not None and (summary.best_speedup_pct is None or sp > summary.best_speedup_pct):
                    summary.best_speedup_pct, summary.best_regime = sp, regime
                if rpct is not None:
                    climb_points.append(rpct)
                    if summary.best_roof_pct is None or rpct > summary.best_roof_pct:
                        summary.best_roof_pct = rpct
                entries.append(EvolveEntry(
                    source=src_name, regime=regime, speedup_pct=sp, roof_pct=rpct,
                    passed=_safe_int(corr.get("total_passed")) or 0 if isinstance(corr, dict) else 0,
                    failed=_safe_int(corr.get("total_failed")) or 0 if isinstance(corr, dict) else 0,
                    note=_sanitize_text(str(item.get("shape") or "")),
                ))
        for rk in ("roof_pct", "memory_roof_pct", "best_roof_pct"):
            _record_roof(data.get(rk))
        if isinstance(hist := data.get("climb_history"), list):
            for hval in hist:
                _record_roof(hval)
        if isinstance(gens := data.get("generations"), list):
            for g in gens:
                if isinstance(g, dict):
                    _record_roof(g.get("best_roof_pct") or g.get("roof_pct"))
        if not abba_list and (isinstance(cs, dict) or summary.best_roof_pct is not None):
            entries.append(EvolveEntry(
                source=src_name, regime=_sanitize_text(str(data.get("regime") or data.get("device") or "archive")),
                speedup_pct=_safe_float(data.get("best_speedup_pct")),
                roof_pct=_safe_float(data.get("best_roof_pct") or data.get("roof_pct")),
                note=f"candidates={summary.total_candidates}" if summary.total_candidates else "",
            ))
    summary.climb_history, summary.entries = climb_points[-32:], entries[:16]
    return summary


def build_fleet_records(vk: VulkanInfo, evolve: EvolveSummary) -> list[FleetRecord]:
    local_dev = vk.device if vk.device and vk.device != "unknown" else "Local Host"
    local_bw = vk.sustained_bw_gbs if vk.sustained_bw_gbs is not None else vk.peak_bw_gbs
    records = [FleetRecord(
        name=f"Local ({local_dev})",
        short="Local Host" if local_dev == "Local Host" else f"Local:{local_dev[:10].strip()}",
        device=local_dev, kernel="live", bw_gbs=local_bw, roof_pct=evolve.best_roof_pct, roof_gbs=local_bw,
        note=f"DRAM ref {local_bw:.1f} GB/s" if local_bw else ("Local device; DRAM roof pending" if not vk.error else vk.error[:48]),
        is_local=True,
    )]
    records.extend(
        FleetRecord(
            name=str(it["name"]), short=str(it["short"]), device=str(it["device"]), kernel=str(it["kernel"]),
            bw_gbs=_safe_float(it.get("bw_gbs")), roof_pct=_safe_float(it.get("roof_pct")),
            roof_gbs=_safe_float(it.get("roof_gbs")), slc=bool(it.get("slc", False)), note=str(it.get("note", "")),
        )
        for it in REFERENCE_FLEET
    )
    return records
