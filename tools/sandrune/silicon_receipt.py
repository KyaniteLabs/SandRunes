#!/usr/bin/env python3
"""Emit a sanitized, portable SandRunes Universal Silicon Capability Receipt."""

from __future__ import annotations

import argparse
import json
import math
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


SEEDED_AUTOTUNE_DB_PATH = Path(__file__).resolve().parent / "evolve" / "seeded_autotune_db.json"


def resolve_autotune_db_path(
    environ: dict[str, str] | None = None,
    *,
    platform_name: str | None = None,
    seeded_path: Path | None = None,
) -> tuple[str | None, str]:
    """Resolve user KE-05 autotune DB first, falling back to shipped seeded DB."""
    user_db = autotune_db_path(environ, platform_name=platform_name)
    if user_db and Path(user_db).is_file() and not Path(user_db).is_symlink():
        return (user_db, "user_cache")
    seed = SEEDED_AUTOTUNE_DB_PATH if seeded_path is None else seeded_path
    if seed.is_file() and not seed.is_symlink():
        return (str(seed), "shipped_seed")
    return (None, "none")


def _detect_npu_accelerators() -> list[str]:
    npus: list[str] = []
    if Path("/dev/rknpu").exists():
        npus.append("rockchip_rknpu")
    if Path("/dev/fastrpc-cdsp").exists() or Path("/dev/fastrpc-adsp").exists():
        npus.append("qualcomm_hexagon")
    if any(Path("/dev/accel").glob("accel*")) if Path("/dev/accel").is_dir() else False:
        npus.append("drm_accel_npu")
    if Path("/dev/hailo0").exists():
        npus.append("hailo_npu")
    return sorted(set(npus))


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
        "rvv": "rvv",
        "v": "rvv",
        "amx_tile": "amx",
        "amx_int8": "amx_int8",
        "amx_bf16": "amx_bf16",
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
    if shutil.which("rocminfo") or shutil.which("hipconfig") or Path("/opt/rocm").is_dir():
        backends.append("hip")
    if shutil.which("sycl-ls") or os.environ.get("ONEAPI_ROOT"):
        backends.append("sycl")
    if shutil.which("clinfo"):
        backends.append("opencl")
    if os.environ.get("INTEL_OPENVINO_DIR") or shutil.which("benchmark_app"):
        backends.append("openvino")
    npus = _detect_npu_accelerators()
    if "qualcomm_hexagon" in npus:
        backends.append("hexagon")

    cmake_flags: list[str] = []
    if "vulkan" in backends:
        cmake_flags.append("-DGGML_VULKAN=ON")
    if "metal" in backends:
        cmake_flags.append("-DGGML_METAL=ON")
    if "cuda" in backends:
        cmake_flags.append("-DGGML_CUDA=ON")
    if "hip" in backends:
        cmake_flags.append("-DGGML_HIP=ON")
    if "sycl" in backends:
        cmake_flags.append("-DGGML_SYCL=ON")
    if "opencl" in backends:
        cmake_flags.append("-DGGML_OPENCL=ON")
    if "openvino" in backends:
        cmake_flags.append("-DGGML_OPENVINO=ON")
    if "hexagon" in backends:
        cmake_flags.append("-DGGML_HEXAGON=ON")

    db_resolved, db_source = resolve_autotune_db_path(environ)
    db_present = bool(db_resolved and Path(db_resolved).is_file())

    receipt = {
        "schema": SCHEMA,
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "simd_features": _cpu_flags(),
        "gpu_backend": backends or ["cpu"],
        "npu_accelerators": npus,
        "ram_gib": mem,
        "page_size_bytes": page_size,
        "support_tier": "community_probe",
        "recommended_cmake_flags": cmake_flags,
        "autotune_db_path": "sandrune/autotune_db.json",
        "autotune_db_present": db_present,
        "autotune_db_source": db_source,
    }
    return sanitize_and_validate_receipt(receipt)


REQUIRED_RECEIPT_FIELDS = (
    "schema",
    "os",
    "arch",
    "simd_features",
    "gpu_backend",
    "ram_gib",
    "page_size_bytes",
    "support_tier",
    "recommended_cmake_flags",
)


def validate_community_receipt(payload: dict) -> dict:
    """Fail-closed validator for community-submitted Silicon Capability Receipts."""
    if not isinstance(payload, dict):
        raise ValueError("receipt must be a JSON object")
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"unsupported receipt schema: {payload.get('schema')!r}")
    missing = [k for k in REQUIRED_RECEIPT_FIELDS if k not in payload]
    if missing:
        raise ValueError(f"receipt missing required fields: {', '.join(missing)}")
    if not isinstance(payload["os"], str) or not payload["os"].strip():
        raise ValueError("os must be a non-empty string")
    if not isinstance(payload["arch"], str) or not payload["arch"].strip():
        raise ValueError("arch must be a non-empty string")
    ram = payload["ram_gib"]
    if isinstance(ram, bool) or not isinstance(ram, (int, float)) or not math.isfinite(float(ram)) or float(ram) < 0.0:
        raise ValueError("ram_gib must be a finite non-negative number")
    ps = payload["page_size_bytes"]
    if isinstance(ps, bool) or not isinstance(ps, int) or ps <= 0:
        raise ValueError("page_size_bytes must be a positive integer")
    if payload["support_tier"] != "community_probe":
        raise ValueError(f"self-declared support_tier {payload['support_tier']!r} rejected; must be 'community_probe'")
    backends = payload["gpu_backend"]
    if not isinstance(backends, list) or not backends or not all(isinstance(b, str) and b.strip() for b in backends):
        raise ValueError("gpu_backend must be a non-empty list of non-empty strings")
    simd = payload["simd_features"]
    if not isinstance(simd, list) or not all(isinstance(s, str) and s.strip() for s in simd):
        raise ValueError("simd_features must be a list of non-empty strings")
    cmake_flags = payload["recommended_cmake_flags"]
    if not isinstance(cmake_flags, list) or not all(isinstance(f, str) and f.strip() for f in cmake_flags):
        raise ValueError("recommended_cmake_flags must be a list of non-empty strings")
    return sanitize_and_validate_receipt(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit compact single-line JSON")
    parser.add_argument("--out", default=None, metavar="PATH", help="Write sanitized receipt JSON to file")
    parser.add_argument("--validate", default=None, metavar="PATH", help="Validate a community receipt JSON file (fail-closed)")
    args = parser.parse_args(argv)
    if args.validate:
        in_path = Path(args.validate)
        if in_path.is_symlink() or not in_path.is_file():
            raise SystemExit("ERROR: --validate path must be a regular non-symlink file")
        data = json.loads(in_path.read_text(encoding="utf-8"))
        validated = validate_community_receipt(data)
        print(json.dumps({"valid": True, "schema": validated["schema"], "os": validated["os"], "arch": validated["arch"]}, sort_keys=True))
        return 0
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
