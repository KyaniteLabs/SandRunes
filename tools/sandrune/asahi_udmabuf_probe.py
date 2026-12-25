#!/usr/bin/env python3
"""TP-07 & TP-09 live kernel and Vulkan zero-copy / OS memory-hint probe."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import errno
import gzip
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import stat
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

TRACKED_KERNEL_FLAGS = tuple(_pb.load_planner_catalog("asahi_udmabuf_kernel_flags"))
TRACKED_VK_EXTENSIONS = tuple(_pb.load_planner_catalog("asahi_udmabuf_vk_extensions"))
VALID_CLASSIFICATIONS = tuple(_pb.load_planner_catalog("asahi_udmabuf_classifications"))
_EXT_RE = re.compile(r"\b(VK_[A-Za-z0-9_]+)\b")
_KCFG_RE = re.compile(r"^(CONFIG_[A-Z0-9_]+)=([ymn])$")
_KCFG_UNSET_RE = re.compile(r"^#\s+(CONFIG_[A-Z0-9_]+)\s+is\s+not\s+set$")


@dataclass(frozen=True)
class UdmabufStatus:
    path: str
    exists: bool
    is_char_device: bool
    openable: bool
    status: str
    errno_name: str | None
    detail: str


@dataclass(frozen=True)
class VulkanExtReport:
    source: str
    available: bool
    extensions: dict[str, bool]
    error: str | None


def check_udmabuf_device(
    dev_path: str | Path = "/dev/udmabuf", *,
    opener: Callable[[str, int], int] | None = None,
    stat_fn: Callable[[str], os.stat_result] | None = None,
) -> UdmabufStatus:
    """Probe /dev/udmabuf presence and read-only openability."""
    path_str = str(dev_path)
    try:
        st = (stat_fn or os.stat)(path_str)
    except FileNotFoundError:
        return UdmabufStatus(path_str, False, False, False, "absent", "ENOENT", "device node does not exist")
    except OSError as exc:
        return UdmabufStatus(path_str, False, False, False, "absent", errno.errorcode.get(exc.errno or 0, "OSError"), f"stat failed: {exc}")
    if not stat.S_ISCHR(st.st_mode):
        return UdmabufStatus(path_str, True, False, False, "present_not_openable", None, "path exists but is not a character device")
    try:
        fd = (opener or os.open)(path_str, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    except OSError as exc:
        return UdmabufStatus(path_str, True, True, False, "present_not_openable", errno.errorcode.get(exc.errno or 0, "OSError"), f"open(O_RDONLY) failed: {exc}")
    if opener is None:
        try:
            os.close(fd)
        except OSError:
            pass
    return UdmabufStatus(path_str, True, True, True, "openable", None, "character device opened read-only")


def parse_kernel_config_text(text: str) -> dict[str, str]:
    found = {k: "unavailable" for k in TRACKED_KERNEL_FLAGS}
    tracked = set(TRACKED_KERNEL_FLAGS)
    for raw in text.splitlines():
        line = raw.strip()
        if (m := _KCFG_RE.match(line)) and m.group(1) in tracked:
            found[m.group(1)] = m.group(2)
        elif (mu := _KCFG_UNSET_RE.match(line)) and mu.group(1) in tracked:
            found[mu.group(1)] = "n"
    return found


def check_kernel_config(*, kernel_release: str | None = None, config_gz_path: str | Path = "/proc/config.gz", boot_config_dir: str | Path = "/boot", config_text: str | None = None) -> dict[str, Any]:
    if config_text is not None:
        return {"source": "fixture", "flags": parse_kernel_config_text(config_text), "error": None}
    gz_err = None
    gz_path = Path(config_gz_path)
    if gz_path.exists():
        try:
            with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
                return {"source": str(gz_path), "flags": parse_kernel_config_text(fh.read()), "error": None}
        except OSError as exc:
            gz_err = str(exc)
    boot = Path(boot_config_dir) / f"config-{kernel_release or platform.release()}"
    if boot.exists():
        try:
            return {"source": str(boot), "flags": parse_kernel_config_text(boot.read_text(encoding="utf-8", errors="replace")), "error": None}
        except OSError as exc:
            return {"source": str(boot), "flags": {k: "unavailable" for k in TRACKED_KERNEL_FLAGS}, "error": f"failed reading {boot}: {exc}"}
    return {"source": "unavailable", "flags": {k: "unavailable" for k in TRACKED_KERNEL_FLAGS}, "error": gz_err or "neither /proc/config.gz nor /boot/config-<release> is readable"}


def detect_page_size(page_size_override: int | None = None) -> dict[str, Any]:
    if page_size_override is not None:
        ps = _pb.require_int(page_size_override, "page_size_override", min_value=1)
        src = "fixture"
    else:
        try:
            ps, src = int(os.sysconf("SC_PAGE_SIZE")), "os.sysconf(SC_PAGE_SIZE)"
        except (AttributeError, ValueError, OSError):
            ps, src = int(resource.getpagesize()), "resource.getpagesize"
    return {"bytes": ps, "kib": ps // 1024 if ps % 1024 == 0 else round(ps / 1024.0, 2), "is_16k_asahi_style": ps == 16384, "is_64k": ps == 65536, "source": src}


def parse_thp_enabled_text(text: str) -> str:
    s = text.strip()
    if (m := re.search(r"\[([a-zA-Z0-9_-]+)\]", s)):
        return m.group(1).lower()
    return s.lower() if s.lower() in ("always", "madvise", "never") else "unknown"


def check_thp_state(thp_path: str | Path = "/sys/kernel/mm/transparent_hugepage/enabled", *, thp_text: str | None = None) -> dict[str, Any]:
    if thp_text is not None:
        return {"source": "fixture", "mode": parse_thp_enabled_text(thp_text), "raw": thp_text.strip(), "error": None}
    p = Path(thp_path)
    if not p.exists():
        return {"source": str(p), "mode": "unavailable", "raw": None, "error": "sysfs THP knob not present on this OS"}
    try:
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        return {"source": str(p), "mode": "unavailable", "raw": None, "error": f"failed reading THP state: {exc}"}
    return {"source": str(p), "mode": parse_thp_enabled_text(raw), "raw": raw, "error": None}


def parse_vulkaninfo_extensions(text: str) -> dict[str, bool]:
    present = set(_EXT_RE.findall(text))
    return {ext: ext in present for ext in TRACKED_VK_EXTENSIONS}


def check_vulkan_extensions(*, vulkaninfo_text: str | None = None, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None, timeout_s: float = 10.0) -> VulkanExtReport:
    if vulkaninfo_text is not None:
        return VulkanExtReport("fixture", True, parse_vulkaninfo_extensions(vulkaninfo_text), None)
    bin_path = shutil.which("vulkaninfo")
    if not bin_path and runner is None:
        return VulkanExtReport("unavailable", False, {e: False for e in TRACKED_VK_EXTENSIONS}, "vulkaninfo binary not found in PATH")
    try:
        proc = (runner or subprocess.run)([bin_path or "vulkaninfo"], capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return VulkanExtReport("unavailable", False, {e: False for e in TRACKED_VK_EXTENSIONS}, f"vulkaninfo execution failed: {exc}")
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0 and not _EXT_RE.search(combined):
        return VulkanExtReport("vulkaninfo", False, {e: False for e in TRACKED_VK_EXTENSIONS}, f"vulkaninfo exited with code {proc.returncode}")
    return VulkanExtReport("vulkaninfo", True, parse_vulkaninfo_extensions(combined), None)


def build_tp07_plan_b_receipt(*, os_name: str, udmabuf: UdmabufStatus, kernel_config: Mapping[str, Any], vk: VulkanExtReport) -> dict[str, Any]:
    cfg_u = kernel_config.get("flags", {}).get("CONFIG_UDMABUF", "unavailable")
    ext_dma = bool(vk.extensions.get("VK_EXT_external_memory_dma_buf", False))
    ext_fd = bool(vk.extensions.get("VK_KHR_external_memory_fd", False))
    ext_host = bool(vk.extensions.get("VK_EXT_external_memory_host", False))
    missing = (
        ([f"udmabuf_device:{udmabuf.status}"] if not udmabuf.openable else [])
        + (["VK_EXT_external_memory_dma_buf"] if not ext_dma else [])
        + (["VK_KHR_external_memory_fd"] if not ext_fd else [])
    )
    ready = os_name.lower() == "linux" and udmabuf.openable and ext_dma and ext_fd
    steps: list[str] = []
    if os_name.lower() != "linux":
        steps.append("Run this probe on the target Asahi/Linux host; /dev/udmabuf is Linux-only.")
    else:
        if cfg_u == "n":
            steps.append("Enable CONFIG_UDMABUF=m (and CONFIG_DMA_SHARED_BUFFER=y) in kernel config and rebuild/install kernel modules.")
        elif cfg_u == "unavailable":
            steps.append("Verify kernel config with zgrep CONFIG_UDMABUF /proc/config.gz (expected =m or =y).")
        if not udmabuf.exists:
            steps.append("Load kernel module: sudo modprobe udmabuf")
        elif not udmabuf.openable:
            steps.append('Grant read/write access to /dev/udmabuf via udev rule (e.g. GROUP="video" or GROUP="render", MODE="0660").')
        if not (ext_dma and ext_fd):
            steps.append("Verify Mesa Honeykrisp ICD advertises VK_KHR_external_memory_fd and VK_EXT_external_memory_dma_buf via vulkaninfo.")
    return {
        "id": "TP-07", "title": "Zero-copy external memory (Plan B: CONFIG_UDMABUF + dma-buf)",
        "classification": "EXECUTABLE_TOOL" if ready else "HW_KERNEL_GATED", "enabled": bool(ready),
        "plan_a_ext_external_memory_host": ext_host,
        "plan_a_note": (
            "VK_EXT_external_memory_host is blocked in userspace Mesa on drm/asahi without DRM_IOCTL_ASAHI_GEM_USERPTR / mmu_interval_notifier."
            if not ext_host else "VK_EXT_external_memory_host advertised; verify CTS and drm/asahi userptr before enabling."
        ),
        "plan_b_config_udmabuf": cfg_u, "plan_b_udmabuf_openable": udmabuf.openable,
        "plan_b_vk_dma_buf": ext_dma, "plan_b_vk_external_fd": ext_fd,
        "missing_prerequisites": missing, "activation_steps": steps,
    }


def build_tp09_tuning_recommendations(*, os_name: str, page_info: Mapping[str, Any], thp_info: Mapping[str, Any], vk: VulkanExtReport, udmabuf: UdmabufStatus) -> dict[str, Any]:
    pb_val = int(page_info["bytes"])
    thp_mode = str(thp_info.get("mode", "unavailable"))
    ext_prio = bool(vk.extensions.get("VK_EXT_memory_priority", False))
    ext_dma = bool(vk.extensions.get("VK_EXT_external_memory_dma_buf", False))
    recs = [{
        "knob": "page_alignment", "recommendation": "align_16k" if pb_val == 16384 else f"align_{pb_val // 1024}k",
        "reason": "16 KiB Asahi/Apple Silicon pages detected; align mmap/KV/udmabuf slabs to 16384 B boundaries." if pb_val == 16384 else f"Host page size is {pb_val} B; align mmap/KV slabs to multiples of {pb_val} B.",
    }]
    if os_name.lower() == "linux":
        thp_map = {
            "always": ("switch_to_madvise", "THP=always can trigger compaction stalls; prefer echo madvise > /sys/kernel/mm/transparent_hugepage/enabled."),
            "never": ("consider_madvise", "THP=never prevents opt-in MADV_HUGEPAGE on large KV/compute arenas; consider madvise mode."),
            "madvise": ("keep_madvise", "THP=madvise allows explicit MADV_HUGEPAGE on hot KV/arena allocations without global compaction risk."),
        }
        rec, why = thp_map.get(thp_mode, ("probe_sysfs", "Could not read /sys/kernel/mm/transparent_hugepage/enabled."))
        recs.append({"knob": "transparent_hugepage", "recommendation": rec, "reason": why})
        recs.append({"knob": "uma_page_cache", "recommendation": "keep_posix_fadvise_dontneed", "reason": "Keep Zero-Bounce UMA posix_fadvise(POSIX_FADV_DONTNEED) active during GGUF load."})
    else:
        recs.append({"knob": "os_madvise_thp", "recommendation": "linux_only_thp_unavailable", "reason": f"Host OS is {os_name}; Linux THP sysfs does not apply."})
    recs.append({"knob": "vk_memory_priority", "recommendation": "enable_hint" if ext_prio else "not_advertised", "reason": "VK_EXT_memory_priority is advertised; pin hot KV/weight allocations higher." if ext_prio else "VK_EXT_memory_priority is not advertised by the active Vulkan ICD."})
    recs.append({
        "knob": "dma_buf_sharing",
        "recommendation": "eligible_for_poc" if (udmabuf.openable and ext_dma) else "blocked_use_fadvise_fallback",
        "reason": "/dev/udmabuf opened and VK_EXT_external_memory_dma_buf is advertised." if (udmabuf.openable and ext_dma) else "DMA-BUF zero-copy prerequisites are incomplete; stay on POSIX_FADV_DONTNEED / --load-mode dio.",
    })
    return {
        "id": "TP-09", "title": "OS memory and cache hints (16 KiB Asahi pages, madvise, THP, memory priority)",
        "classification": "EXECUTABLE_TOOL" if os_name.lower() == "linux" else "HW_KERNEL_GATED",
        "page_size_bytes": pb_val, "is_16k_asahi_pages": bool(page_info["is_16k_asahi_style"]),
        "thp_mode": thp_mode, "vk_memory_priority": ext_prio, "dma_buf_eligible": bool(udmabuf.openable and ext_dma),
        "recommended_mmap_alignment_bytes": pb_val, "recommendations": recs,
    }


def probe_host(*, fixture: Mapping[str, Any] | None = None, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None) -> dict[str, Any]:
    if fixture is not None:
        os_name = str(fixture.get("os_name", "Linux"))
        krel = str(fixture.get("kernel_release", "fixture"))
        page_info = detect_page_size(int(fixture["page_size_bytes"])) if "page_size_bytes" in fixture else detect_page_size()
        thp_info = check_thp_state(thp_text=str(fixture.get("thp_enabled", ""))) if "thp_enabled" in fixture else check_thp_state()
        kcfg = check_kernel_config(config_text=str(fixture.get("kernel_config_text", "")))
        vk = check_vulkan_extensions(vulkaninfo_text=str(fixture.get("vulkaninfo_text", "")))
        uc = fixture.get("udmabuf", {})
        udmabuf = UdmabufStatus(str(uc.get("path", "/dev/udmabuf")), bool(uc.get("exists", False)), bool(uc.get("is_char_device", False)), bool(uc.get("openable", False)), str(uc.get("status", "absent")), uc.get("errno_name"), str(uc.get("detail", "fixture")))
        if udmabuf.openable and (not udmabuf.exists or not udmabuf.is_char_device):
            raise ValueError("fixture inconsistency: udmabuf.openable=True requires exists=True and is_char_device=True")
        src_mode, arch = "fixture", str(fixture.get("arch", "aarch64"))
    else:
        os_name, krel, arch, src_mode = platform.system(), platform.release(), platform.machine(), "live"
        page_info, thp_info = detect_page_size(), check_thp_state()
        kcfg, vk, udmabuf = check_kernel_config(kernel_release=krel), check_vulkan_extensions(runner=runner), check_udmabuf_device()
    return {
        "schema": "sandrune.asahi_udmabuf_probe.v1", "source_mode": src_mode, "os": os_name, "arch": arch,
        "kernel_release": krel, "page_size": page_info, "thp": thp_info, "kernel_config": kcfg,
        "udmabuf": asdict(udmabuf), "vulkan": asdict(vk),
        "TP-07": build_tp07_plan_b_receipt(os_name=os_name, udmabuf=udmabuf, kernel_config=kcfg, vk=vk),
        "TP-09": build_tp09_tuning_recommendations(os_name=os_name, page_info=page_info, thp_info=thp_info, vk=vk, udmabuf=udmabuf),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SandRunes TP-07/TP-09 live udmabuf, 16 KiB Asahi page, THP, and Vulkan extension probe.")
    p.add_argument("--json", action="store_true")
    p.add_argument("--fixture-json", type=Path, default=None)
    p.add_argument("--fail-if-gated", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    fixture = None
    if args.fixture_json is not None:
        loaded = json.loads(args.fixture_json.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("--fixture-json must contain a JSON object")
        fixture = loaded
    report = probe_host(fixture=fixture)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        tp07, tp09 = report["TP-07"], report["TP-09"]
        print(f"Host: {report['os']} {report['arch']} kernel={report['kernel_release']} page={report['page_size']['bytes']} B")
        print(f"TP-07 [{tp07['classification']}]: enabled={tp07['enabled']} config={tp07['plan_b_config_udmabuf']} dev={report['udmabuf']['status']}")
        if tp07["missing_prerequisites"]:
            print(f"  missing: {', '.join(tp07['missing_prerequisites'])}")
        print(f"TP-09 [{tp09['classification']}]: thp={tp09['thp_mode']} asahi_16k={tp09['is_16k_asahi_pages']} vk_mem_prio={tp09['vk_memory_priority']}")
        for rec in tp09["recommendations"]:
            print(f"  - {rec['knob']}: {rec['recommendation']} ({rec['reason']})")
    return 3 if (args.fail_if_gated and not report["TP-07"]["enabled"]) else 0


if __name__ == "__main__":
    sys.exit(main())
