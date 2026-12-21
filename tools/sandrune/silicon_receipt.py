#!/usr/bin/env python3
"""Emit a sanitized, portable SandRunes Universal Silicon Capability Receipt."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path


SCHEMA = "sandrune.silicon_receipt.v1"

_LEAK_RE = re.compile(
    r"(?:/Users/|/home/|[A-Za-z]:\\Users\\|(?:\d{1,3}\.){3}\d{1,3}|[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5})"
)


def autotune_db_path(environ: dict[str, str] | None = None, *, platform_name: str | None = None) -> str | None:
    """Resolve the default per-user KE-05 autotune DB path matching ggml-vulkan.cpp."""
    env = os.environ if environ is None else environ
    plat = sys.platform if platform_name is None else platform_name
    if plat == "win32":
        root = env.get("LOCALAPPDATA", "")
        return os.path.join(root, "sandrune", "autotune_db.json") if root else None
    cache_home = env.get("XDG_CACHE_HOME", "")
    if cache_home:
        return os.path.join(cache_home, "sandrune", "autotune_db.json")
    home = env.get("HOME", "")
    return os.path.join(home, ".cache", "sandrune", "autotune_db.json") if home else None


def _cpu_flags() -> list[str]:
    flags: set[str] = set()
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as stream:
            for line in stream:
                if line.lower().startswith(("flags", "features")) and ":" in line:
                    flags.update(line.split(":", 1)[1].lower().split())
    except OSError:
        pass

    if sys.platform == "darwin" and shutil.which("sysctl"):
        try:
            proc = subprocess.run(
                ["sysctl", "-a"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                sysctl_map = {
                    "hw.optional.arm.FEAT_DotProd": "dotprod",
                    "hw.optional.arm.FEAT_I8MM": "i8mm",
                    "hw.optional.arm.FEAT_FP16": "fp16",
                    "hw.optional.arm.FEAT_BF16": "bf16",
                    "hw.optional.arm.FEAT_SME": "sme",
                    "hw.optional.arm.FEAT_SME2": "sme2",
                    "hw.optional.neon": "neon",
                    "hw.optional.avx2_0": "avx2",
                    "hw.optional.avx512f": "avx512",
                }
                for line in proc.stdout.splitlines():
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    key = k.strip()
                    if key in sysctl_map and v.strip() == "1":
                        flags.add(sysctl_map[key])
        except (OSError, subprocess.SubprocessError):
            pass

    mapping = {
        "avx": "avx",
        "avx2": "avx2",
        "avx512f": "avx512",
        "avx512": "avx512",
        "avx512_vnni": "avx512_vnni",
        "avx512_bf16": "avx512_bf16",
        "neon": "neon",
        "asimd": "neon",
        "asimddp": "dotprod",
        "dotprod": "dotprod",
        "i8mm": "i8mm",
        "fphp": "fp16",
        "fp16": "fp16",
        "bf16": "bf16",
        "sve": "sve",
        "sve2": "sve2",
        "sme": "sme",
        "sme2": "sme2",
    }
    return sorted({mapping[k] for k in flags if k in mapping})


def sanitize_and_validate_receipt(receipt: dict, *, forbidden_literals: tuple[str, ...] = ()) -> dict:
    """Fail closed if any host path, username, hostname, IP, or MAC leaks into the receipt."""
    clean = json.dumps(receipt, sort_keys=True)
    if _LEAK_RE.search(clean):
        raise ValueError("receipt sanitizer rejected private path/network data")
    for literal in forbidden_literals:
        if literal and len(literal) >= 3 and literal in clean:
            raise ValueError("receipt sanitizer rejected host identity literal")
    return receipt


def make_receipt(*, environ: dict[str, str] | None = None) -> dict:
    mem = 0.0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        mem = round(pages * page_size / (1024 ** 3), 2)
    except (OSError, ValueError, AttributeError):
        page_size = 4096

    backends: list[str] = []
    if shutil.which("vulkaninfo"):
        backends.append("vulkan")
    if sys.platform == "darwin":
        backends.append("metal")
    if shutil.which("nvidia-smi"):
        backends.append("cuda")

    cmake_flags: list[str] = []
    if "vulkan" in backends:
        cmake_flags.append("-DGGML_VULKAN=ON")
    if "metal" in backends:
        cmake_flags.append("-DGGML_METAL=ON")
    if "cuda" in backends:
        cmake_flags.append("-DGGML_CUDA=ON")

    db_resolved = autotune_db_path(environ)
    db_present = bool(db_resolved and Path(db_resolved).is_file())

    receipt = {
        "schema": SCHEMA,
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "simd_features": _cpu_flags(),
        "gpu_backend": backends or ["cpu"],
        "ram_gib": mem,
        "page_size_bytes": page_size,
        "support_tier": "community_probe",
        "recommended_cmake_flags": cmake_flags,
        "autotune_db_path": "sandrune/autotune_db.json",
        "autotune_db_present": db_present,
    }
    return sanitize_and_validate_receipt(receipt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit compact single-line JSON")
    parser.add_argument("--out", default=None, metavar="PATH", help="Write sanitized receipt JSON to file")
    args = parser.parse_args(argv)
    receipt = make_receipt()
    text = json.dumps(receipt, sort_keys=True) if args.json else json.dumps(receipt, indent=2, sort_keys=True)
    if args.out:
        out_path = Path(args.out)
        if out_path.is_symlink():
            raise SystemExit("ERROR: refusing to write receipt through symlink")
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
