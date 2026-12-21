#!/usr/bin/env python3
"""TP-07 & TP-09 live kernel and Vulkan zero-copy / OS memory-hint probe.

Checks:
  - /dev/udmabuf presence and read-only openability (never claims enabled
    unless the device actually opens).
  - /proc/config.gz (or /boot/config-<release>) kernel flags including
    CONFIG_UDMABUF, CONFIG_DMA_SHARED_BUFFER, CONFIG_TRANSPARENT_HUGEPAGE,
    CONFIG_ARM64_16K_PAGES, and CONFIG_MMU_NOTIFIER.
  - Host kernel release (uname -r) and OS page size (detecting Asahi 16 KiB
    pages via os.sysconf("SC_PAGE_SIZE")).
  - /sys/kernel/mm/transparent_hugepage/enabled active mode.
  - vulkaninfo extension availability for VK_EXT_external_memory_dma_buf,
    VK_KHR_external_memory_fd, VK_EXT_memory_priority,
    VK_EXT_external_memory_host, VK_KHR_synchronization2,
    VK_KHR_timeline_semaphore, and VK_KHR_push_descriptor.

Stdlib-only Python. Fail-closed. Zero fabricated speedups or state claims.
"""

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

TRACKED_KERNEL_FLAGS = (
    "CONFIG_UDMABUF",
    "CONFIG_DMA_SHARED_BUFFER",
    "CONFIG_TRANSPARENT_HUGEPAGE",
    "CONFIG_ARM64_16K_PAGES",
    "CONFIG_ARM64_4K_PAGES",
    "CONFIG_MMU_NOTIFIER",
)

TRACKED_VK_EXTENSIONS = (
    "VK_EXT_external_memory_dma_buf",
    "VK_KHR_external_memory_fd",
    "VK_EXT_memory_priority",
    "VK_EXT_external_memory_host",
    "VK_KHR_synchronization2",
    "VK_KHR_timeline_semaphore",
    "VK_KHR_push_descriptor",
)

VALID_CLASSIFICATIONS = (
    "SILICON_VERIFIED",
    "RUNTIME_WIRED",
    "EXECUTABLE_TOOL",
    "HW_KERNEL_GATED",
)

_EXT_RE = re.compile(r"\b(VK_[A-Za-z0-9_]+)\b")
_KCFG_RE = re.compile(r"^(CONFIG_[A-Z0-9_]+)=([ymn])$")
_KCFG_UNSET_RE = re.compile(r"^#\s+(CONFIG_[A-Z0-9_]+)\s+is\s+not\s+set$")


@dataclass(frozen=True)
class UdmabufStatus:
    path: str
    exists: bool
    is_char_device: bool
    openable: bool
    status: str  # "openable" | "present_not_openable" | "absent"
    errno_name: str | None
    detail: str


@dataclass(frozen=True)
class VulkanExtReport:
    source: str  # "vulkaninfo" | "fixture" | "unavailable"
    available: bool
    extensions: dict[str, bool]
    error: str | None


def check_udmabuf_device(
    dev_path: str | Path = "/dev/udmabuf",
    *,
    opener: Callable[[str, int], int] | None = None,
    stat_fn: Callable[[str], os.stat_result] | None = None,
) -> UdmabufStatus:
    """Probe /dev/udmabuf presence and read-only openability.

    Never claims udmabuf is enabled unless open() succeeds.
    """
    path_str = str(dev_path)
    do_stat = stat_fn or os.stat
    do_open = opener or os.open

    try:
        st = do_stat(path_str)
    except FileNotFoundError:
        return UdmabufStatus(
            path=path_str,
            exists=False,
            is_char_device=False,
            openable=False,
            status="absent",
            errno_name="ENOENT",
            detail="device node does not exist",
        )
    except OSError as exc:
        err_name = errno.errorcode.get(exc.errno or 0, "OSError")
        return UdmabufStatus(
            path=path_str,
            exists=False,
            is_char_device=False,
            openable=False,
            status="absent",
            errno_name=err_name,
            detail=f"stat failed: {exc}",
        )

    is_char = stat.S_ISCHR(st.st_mode)
    if not is_char:
        return UdmabufStatus(
            path=path_str,
            exists=True,
            is_char_device=False,
            openable=False,
            status="present_not_openable",
            errno_name=None,
            detail="path exists but is not a character device",
        )

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = do_open(path_str, flags)
    except OSError as exc:
        err_name = errno.errorcode.get(exc.errno or 0, "OSError")
        return UdmabufStatus(
            path=path_str,
            exists=True,
            is_char_device=True,
            openable=False,
            status="present_not_openable",
            errno_name=err_name,
            detail=f"open(O_RDONLY) failed: {exc}",
        )

    if opener is None:
        try:
            os.close(fd)
        except OSError:
            pass
    return UdmabufStatus(
        path=path_str,
        exists=True,
        is_char_device=True,
        openable=True,
        status="openable",
        errno_name=None,
        detail="character device opened read-only",
    )


def parse_kernel_config_text(text: str) -> dict[str, str]:
    """Parse tracked CONFIG_* entries from kernel config text."""
    found = {k: "unavailable" for k in TRACKED_KERNEL_FLAGS}
    tracked = set(TRACKED_KERNEL_FLAGS)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_set = _KCFG_RE.match(line)
        if m_set and m_set.group(1) in tracked:
            found[m_set.group(1)] = m_set.group(2)
            continue
        m_unset = _KCFG_UNSET_RE.match(line)
        if m_unset and m_unset.group(1) in tracked:
            found[m_unset.group(1)] = "n"
    return found


def check_kernel_config(
    *,
    kernel_release: str | None = None,
    config_gz_path: str | Path = "/proc/config.gz",
    boot_config_dir: str | Path = "/boot",
    config_text: str | None = None,
) -> dict[str, Any]:
    """Read kernel config flags from fixture text, /proc/config.gz, or /boot/config-*."""
    if config_text is not None:
        return {
            "source": "fixture",
            "flags": parse_kernel_config_text(config_text),
            "error": None,
        }

    gz_path = Path(config_gz_path)
    if gz_path.exists():
        try:
            with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
                return {
                    "source": str(gz_path),
                    "flags": parse_kernel_config_text(fh.read()),
                    "error": None,
                }
        except OSError as exc:
            gz_err = str(exc)
        else:
            gz_err = None
    else:
        gz_err = None

    rel = kernel_release or platform.release()
    boot_candidate = Path(boot_config_dir) / f"config-{rel}"
    if boot_candidate.exists():
        try:
            text = boot_candidate.read_text(encoding="utf-8", errors="replace")
            return {
                "source": str(boot_candidate),
                "flags": parse_kernel_config_text(text),
                "error": None,
            }
        except OSError as exc:
            return {
                "source": str(boot_candidate),
                "flags": {k: "unavailable" for k in TRACKED_KERNEL_FLAGS},
                "error": f"failed reading {boot_candidate}: {exc}",
            }

    return {
        "source": "unavailable",
        "flags": {k: "unavailable" for k in TRACKED_KERNEL_FLAGS},
        "error": gz_err or "neither /proc/config.gz nor /boot/config-<release> is readable",
    }


def detect_page_size(page_size_override: int | None = None) -> dict[str, Any]:
    """Return host page size and flag 16 KiB Asahi/Apple Silicon pages."""
    if page_size_override is not None:
        if isinstance(page_size_override, bool) or not isinstance(page_size_override, int) or page_size_override <= 0:
            raise ValueError(f"page_size_override must be positive int, got {page_size_override!r}")
        page_size = page_size_override
        source = "fixture"
    else:
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            source = "os.sysconf(SC_PAGE_SIZE)"
        except (AttributeError, ValueError, OSError):
            page_size = int(resource.getpagesize())
            source = "resource.getpagesize"

    return {
        "bytes": page_size,
        "kib": page_size // 1024 if page_size % 1024 == 0 else round(page_size / 1024.0, 2),
        "is_16k_asahi_style": page_size == 16384,
        "is_64k": page_size == 65536,
        "source": source,
    }


def parse_thp_enabled_text(text: str) -> str:
    """Extract the active bracketed THP mode from sysfs text."""
    stripped = text.strip()
    m = re.search(r"\[([a-zA-Z0-9_-]+)\]", stripped)
    if m:
        return m.group(1).lower()
    if stripped.lower() in ("always", "madvise", "never"):
        return stripped.lower()
    return "unknown"


def check_thp_state(
    thp_path: str | Path = "/sys/kernel/mm/transparent_hugepage/enabled",
    *,
    thp_text: str | None = None,
) -> dict[str, Any]:
    """Inspect Linux transparent_hugepage enabled mode."""
    if thp_text is not None:
        mode = parse_thp_enabled_text(thp_text)
        return {"source": "fixture", "mode": mode, "raw": thp_text.strip(), "error": None}

    p = Path(thp_path)
    if not p.exists():
        return {
            "source": str(p),
            "mode": "unavailable",
            "raw": None,
            "error": "sysfs THP knob not present on this OS",
        }
    try:
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        return {
            "source": str(p),
            "mode": "unavailable",
            "raw": None,
            "error": f"failed reading THP state: {exc}",
        }
    return {"source": str(p), "mode": parse_thp_enabled_text(raw), "raw": raw, "error": None}


def parse_vulkaninfo_extensions(text: str) -> dict[str, bool]:
    """Parse tracked Vulkan extension presence from vulkaninfo output."""
    present = set(_EXT_RE.findall(text))
    return {ext: (ext in present) for ext in TRACKED_VK_EXTENSIONS}


def check_vulkan_extensions(
    *,
    vulkaninfo_text: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    timeout_s: float = 10.0,
) -> VulkanExtReport:
    """Inspect Vulkan external memory and priority extensions via vulkaninfo."""
    if vulkaninfo_text is not None:
        return VulkanExtReport(
            source="fixture",
            available=True,
            extensions=parse_vulkaninfo_extensions(vulkaninfo_text),
            error=None,
        )

    bin_path = shutil.which("vulkaninfo")
    if not bin_path and runner is None:
        return VulkanExtReport(
            source="unavailable",
            available=False,
            extensions={ext: False for ext in TRACKED_VK_EXTENSIONS},
            error="vulkaninfo binary not found in PATH",
        )

    cmd = [bin_path or "vulkaninfo"]
    run_fn = runner or subprocess.run
    try:
        proc = run_fn(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return VulkanExtReport(
            source="unavailable",
            available=False,
            extensions={ext: False for ext in TRACKED_VK_EXTENSIONS},
            error=f"vulkaninfo execution failed: {exc}",
        )

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0 and not _EXT_RE.search(combined):
        return VulkanExtReport(
            source="vulkaninfo",
            available=False,
            extensions={ext: False for ext in TRACKED_VK_EXTENSIONS},
            error=f"vulkaninfo exited with code {proc.returncode}",
        )
    return VulkanExtReport(
        source="vulkaninfo",
        available=True,
        extensions=parse_vulkaninfo_extensions(combined),
        error=None,
    )


def build_tp07_plan_b_receipt(
    *,
    os_name: str,
    udmabuf: UdmabufStatus,
    kernel_config: Mapping[str, Any],
    vk: VulkanExtReport,
) -> dict[str, Any]:
    """Emit honest TP-07 Plan B receipt (CONFIG_UDMABUF=m + dma-buf import).

    Never reports TP-07 as enabled unless /dev/udmabuf actually opens AND the
    required Vulkan dma-buf/fd extensions are advertised.
    """
    kflags = kernel_config.get("flags", {})
    cfg_udmabuf = kflags.get("CONFIG_UDMABUF", "unavailable")
    ext_dma_buf = bool(vk.extensions.get("VK_EXT_external_memory_dma_buf", False))
    ext_fd = bool(vk.extensions.get("VK_KHR_external_memory_fd", False))
    ext_host = bool(vk.extensions.get("VK_EXT_external_memory_host", False))

    missing: list[str] = []
    if not udmabuf.openable:
        missing.append(f"udmabuf_device:{udmabuf.status}")
    if not ext_dma_buf:
        missing.append("VK_EXT_external_memory_dma_buf")
    if not ext_fd:
        missing.append("VK_KHR_external_memory_fd")

    open_ready = (os_name.lower() == "linux") and udmabuf.openable and ext_dma_buf and ext_fd
    classification = "EXECUTABLE_TOOL" if open_ready else "HW_KERNEL_GATED"

    activation_steps: list[str] = []
    if os_name.lower() != "linux":
        activation_steps.append(
            "Run this probe on the target Asahi/Linux host; /dev/udmabuf is Linux-only."
        )
    else:
        if cfg_udmabuf == "n":
            activation_steps.append(
                "Enable CONFIG_UDMABUF=m (and CONFIG_DMA_SHARED_BUFFER=y) in kernel config and rebuild/install kernel modules."
            )
        elif cfg_udmabuf == "unavailable":
            activation_steps.append(
                "Verify kernel config with zgrep CONFIG_UDMABUF /proc/config.gz (expected =m or =y)."
            )
        if not udmabuf.exists:
            activation_steps.append("Load kernel module: sudo modprobe udmabuf")
        elif not udmabuf.openable:
            activation_steps.append(
                "Grant read/write access to /dev/udmabuf via udev rule (e.g. GROUP=\"video\" or GROUP=\"render\", MODE=\"0660\")."
            )
        if not (ext_dma_buf and ext_fd):
            activation_steps.append(
                "Verify Mesa Honeykrisp ICD advertises VK_KHR_external_memory_fd and VK_EXT_external_memory_dma_buf via vulkaninfo."
            )

    return {
        "id": "TP-07",
        "title": "Zero-copy external memory (Plan B: CONFIG_UDMABUF + dma-buf)",
        "classification": classification,
        "enabled": bool(open_ready),
        "plan_a_ext_external_memory_host": ext_host,
        "plan_a_note": (
            "VK_EXT_external_memory_host is blocked in userspace Mesa on drm/asahi "
            "without DRM_IOCTL_ASAHI_GEM_USERPTR / mmu_interval_notifier."
            if not ext_host
            else "VK_EXT_external_memory_host advertised; verify CTS and drm/asahi userptr before enabling."
        ),
        "plan_b_config_udmabuf": cfg_udmabuf,
        "plan_b_udmabuf_openable": udmabuf.openable,
        "plan_b_vk_dma_buf": ext_dma_buf,
        "plan_b_vk_external_fd": ext_fd,
        "missing_prerequisites": missing,
        "activation_steps": activation_steps,
    }


def build_tp09_tuning_recommendations(
    *,
    os_name: str,
    page_info: Mapping[str, Any],
    thp_info: Mapping[str, Any],
    vk: VulkanExtReport,
    udmabuf: UdmabufStatus,
) -> dict[str, Any]:
    """Emit concrete TP-09 OS memory, page-size, THP, and Vulkan priority hints."""
    page_bytes = int(page_info["bytes"])
    thp_mode = str(thp_info.get("mode", "unavailable"))
    ext_prio = bool(vk.extensions.get("VK_EXT_memory_priority", False))
    ext_dma_buf = bool(vk.extensions.get("VK_EXT_external_memory_dma_buf", False))

    recommendations: list[dict[str, str]] = []
    if page_bytes == 16384:
        recommendations.append(
            {
                "knob": "page_alignment",
                "recommendation": "align_16k",
                "reason": "16 KiB Asahi/Apple Silicon pages detected; align mmap/KV/udmabuf slabs to 16384 B boundaries to avoid partial-page TLB/copy amplification.",
            }
        )
    else:
        recommendations.append(
            {
                "knob": "page_alignment",
                "recommendation": f"align_{page_bytes // 1024}k",
                "reason": f"Host page size is {page_bytes} B; align mmap/KV slabs to multiples of {page_bytes} B.",
            }
        )

    if os_name.lower() == "linux":
        if thp_mode == "always":
            recommendations.append(
                {
                    "knob": "transparent_hugepage",
                    "recommendation": "switch_to_madvise",
                    "reason": "THP=always can trigger compaction stalls and RSS bloat on UMA inference loads; prefer echo madvise > /sys/kernel/mm/transparent_hugepage/enabled.",
                }
            )
        elif thp_mode == "never":
            recommendations.append(
                {
                    "knob": "transparent_hugepage",
                    "recommendation": "consider_madvise",
                    "reason": "THP=never prevents opt-in MADV_HUGEPAGE on large KV/compute arenas; consider madvise mode.",
                }
            )
        elif thp_mode == "madvise":
            recommendations.append(
                {
                    "knob": "transparent_hugepage",
                    "recommendation": "keep_madvise",
                    "reason": "THP=madvise allows explicit MADV_HUGEPAGE on hot KV/arena allocations without global compaction risk.",
                }
            )
        else:
            recommendations.append(
                {
                    "knob": "transparent_hugepage",
                    "recommendation": "probe_sysfs",
                    "reason": "Could not read /sys/kernel/mm/transparent_hugepage/enabled.",
                }
            )

        recommendations.append(
            {
                "knob": "uma_page_cache",
                "recommendation": "keep_posix_fadvise_dontneed",
                "reason": "Keep Zero-Bounce UMA posix_fadvise(POSIX_FADV_DONTNEED) active during GGUF load (do not set SANDRUNE_DISABLE_UMA_FADVISE=1).",
            }
        )
    else:
        recommendations.append(
            {
                "knob": "os_madvise_thp",
                "recommendation": "linux_only_thp_unavailable",
                "reason": f"Host OS is {os_name}; Linux THP sysfs does not apply. On macOS, rely on mmap alignment and Metal/Vulkan residency.",
            }
        )

    recommendations.append(
        {
            "knob": "vk_memory_priority",
            "recommendation": "enable_hint" if ext_prio else "not_advertised",
            "reason": (
                "VK_EXT_memory_priority is advertised; pin hot KV/weight allocations at higher priority than cold arenas."
                if ext_prio
                else "VK_EXT_memory_priority is not advertised by the active Vulkan ICD."
            ),
        }
    )

    if udmabuf.openable and ext_dma_buf:
        recommendations.append(
            {
                "knob": "dma_buf_sharing",
                "recommendation": "eligible_for_poc",
                "reason": "/dev/udmabuf opened and VK_EXT_external_memory_dma_buf is advertised; run parity + memory residency check before enabling.",
            }
        )
    else:
        recommendations.append(
            {
                "knob": "dma_buf_sharing",
                "recommendation": "blocked_use_fadvise_fallback",
                "reason": "DMA-BUF zero-copy prerequisites are incomplete; stay on POSIX_FADV_DONTNEED / --load-mode dio.",
            }
        )

    classification = "EXECUTABLE_TOOL" if os_name.lower() == "linux" else "HW_KERNEL_GATED"
    return {
        "id": "TP-09",
        "title": "OS memory and cache hints (16 KiB Asahi pages, madvise, THP, memory priority)",
        "classification": classification,
        "page_size_bytes": page_bytes,
        "is_16k_asahi_pages": bool(page_info["is_16k_asahi_style"]),
        "thp_mode": thp_mode,
        "vk_memory_priority": ext_prio,
        "dma_buf_eligible": bool(udmabuf.openable and ext_dma_buf),
        "recommended_mmap_alignment_bytes": page_bytes,
        "recommendations": recommendations,
    }


def probe_host(
    *,
    fixture: Mapping[str, Any] | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Run live TP-07/TP-09 probe or evaluate a supplied fixture dict."""
    if fixture is not None:
        os_name = str(fixture.get("os_name", "Linux"))
        kernel_release = str(fixture.get("kernel_release", "fixture"))
        page_info = detect_page_size(int(fixture["page_size_bytes"])) if "page_size_bytes" in fixture else detect_page_size()
        thp_info = check_thp_state(thp_text=str(fixture.get("thp_enabled", ""))) if "thp_enabled" in fixture else check_thp_state()
        kcfg = check_kernel_config(config_text=str(fixture.get("kernel_config_text", "")))
        vk = check_vulkan_extensions(vulkaninfo_text=str(fixture.get("vulkaninfo_text", "")))
        udm_cfg = fixture.get("udmabuf", {})
        udmabuf = UdmabufStatus(
            path=str(udm_cfg.get("path", "/dev/udmabuf")),
            exists=bool(udm_cfg.get("exists", False)),
            is_char_device=bool(udm_cfg.get("is_char_device", False)),
            openable=bool(udm_cfg.get("openable", False)),
            status=str(udm_cfg.get("status", "absent")),
            errno_name=udm_cfg.get("errno_name"),
            detail=str(udm_cfg.get("detail", "fixture")),
        )
        # Fail-closed sanity: openable cannot be True if device absent or not char.
        if udmabuf.openable and (not udmabuf.exists or not udmabuf.is_char_device):
            raise ValueError("fixture inconsistency: udmabuf.openable=True requires exists=True and is_char_device=True")
        source_mode = "fixture"
    else:
        os_name = platform.system()
        kernel_release = platform.release()
        page_info = detect_page_size()
        thp_info = check_thp_state()
        kcfg = check_kernel_config(kernel_release=kernel_release)
        vk = check_vulkan_extensions(runner=runner)
        udmabuf = check_udmabuf_device()
        source_mode = "live"

    tp07 = build_tp07_plan_b_receipt(
        os_name=os_name,
        udmabuf=udmabuf,
        kernel_config=kcfg,
        vk=vk,
    )
    tp09 = build_tp09_tuning_recommendations(
        os_name=os_name,
        page_info=page_info,
        thp_info=thp_info,
        vk=vk,
        udmabuf=udmabuf,
    )
    return {
        "schema": "sandrune.asahi_udmabuf_probe.v1",
        "source_mode": source_mode,
        "os": os_name,
        "arch": platform.machine() if fixture is None else str(fixture.get("arch", "aarch64")),
        "kernel_release": kernel_release,
        "page_size": page_info,
        "thp": thp_info,
        "kernel_config": kcfg,
        "udmabuf": asdict(udmabuf),
        "vulkan": asdict(vk),
        "TP-07": tp07,
        "TP-09": tp09,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SandRunes TP-07/TP-09 live udmabuf, 16 KiB Asahi page, THP, and Vulkan extension probe."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument(
        "--fixture-json",
        type=Path,
        default=None,
        help="Optional JSON fixture file for offline evaluation.",
    )
    parser.add_argument(
        "--fail-if-gated",
        action="store_true",
        help="Exit 3 when TP-07 is not open-ready (HW_KERNEL_GATED).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    fixture: Mapping[str, Any] | None = None
    if args.fixture_json is not None:
        raw = args.fixture_json.read_text(encoding="utf-8")
        loaded = json.loads(raw)
        if not isinstance(loaded, dict):
            raise ValueError("--fixture-json must contain a JSON object")
        fixture = loaded

    report = probe_host(fixture=fixture)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        tp07 = report["TP-07"]
        tp09 = report["TP-09"]
        print(f"Host: {report['os']} {report['arch']} kernel={report['kernel_release']} page={report['page_size']['bytes']} B")
        print(f"TP-07 [{tp07['classification']}]: enabled={tp07['enabled']} config={tp07['plan_b_config_udmabuf']} dev={report['udmabuf']['status']}")
        if tp07["missing_prerequisites"]:
            print(f"  missing: {', '.join(tp07['missing_prerequisites'])}")
        print(f"TP-09 [{tp09['classification']}]: thp={tp09['thp_mode']} asahi_16k={tp09['is_16k_asahi_pages']} vk_mem_prio={tp09['vk_memory_priority']}")
        for rec in tp09["recommendations"]:
            print(f"  - {rec['knob']}: {rec['recommendation']} ({rec['reason']})")

    if args.fail_if_gated and not report["TP-07"]["enabled"]:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
