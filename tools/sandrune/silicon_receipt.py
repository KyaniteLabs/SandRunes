#!/usr/bin/env python3
"""Emit a sanitized, portable SandRunes Universal Silicon Capability Receipt."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.silicon_receipt.v1"
_LEAK_RE = re.compile(
    r"(?:/Users/|/home/|[A-Za-z]:\\Users\\|(?:\d{1,3}\.){3}\d{1,3}|[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5})"
)
SEEDED_AUTOTUNE_DB_PATH = Path(__file__).resolve().parent / "evolve" / "seeded_autotune_db.json"
REQUIRED_RECEIPT_FIELDS = tuple(_pb.load_planner_catalog("silicon_receipt_required_fields"))
_SYSCTL_MAP: dict[str, str] = _pb.load_planner_catalog("silicon_receipt_sysctl_map")
_CPU_FLAG_MAP: dict[str, str] = _pb.load_planner_catalog("silicon_receipt_cpu_flag_map")
_BACKEND_CMAKE: dict[str, str] = _pb.load_planner_catalog("silicon_receipt_backend_cmake_flags")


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
    checks = (
        ("rockchip_rknpu", Path("/dev/rknpu").exists()),
        ("qualcomm_hexagon", Path("/dev/fastrpc-cdsp").exists() or Path("/dev/fastrpc-adsp").exists()),
        ("drm_accel_npu", Path("/dev/accel").is_dir() and any(Path("/dev/accel").glob("accel*"))),
        ("hailo_npu", Path("/dev/hailo0").exists()),
    )
    return sorted({name for name, present in checks if present})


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
            proc = subprocess.run(["sysctl", "-a"], capture_output=True, text=True, timeout=3, check=False)
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    if k.strip() in _SYSCTL_MAP and v.strip() == "1":
                        flags.add(_SYSCTL_MAP[k.strip()])
        except (OSError, subprocess.SubprocessError):
            pass
    return sorted({_CPU_FLAG_MAP[k] for k in flags if k in _CPU_FLAG_MAP})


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
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), int(os.sysconf("SC_PAGE_SIZE"))
        mem = round(pages * page_size / (1024 ** 3), 2)
    except (OSError, ValueError, AttributeError):
        page_size = 4096
    npus = _detect_npu_accelerators()
    detected = (
        ("vulkan", bool(shutil.which("vulkaninfo"))),
        ("metal", sys.platform == "darwin"),
        ("cuda", bool(shutil.which("nvidia-smi"))),
        ("hip", bool(shutil.which("rocminfo") or shutil.which("hipconfig") or Path("/opt/rocm").is_dir())),
        ("sycl", bool(shutil.which("sycl-ls") or os.environ.get("ONEAPI_ROOT"))),
        ("opencl", bool(shutil.which("clinfo"))),
        ("openvino", bool(os.environ.get("INTEL_OPENVINO_DIR") or shutil.which("benchmark_app"))),
        ("hexagon", "qualcomm_hexagon" in npus),
    )
    backends = [name for name, ok in detected if ok]
    cmake_flags = [_BACKEND_CMAKE[b] for b in backends if b in _BACKEND_CMAKE]
    db_resolved, db_source = resolve_autotune_db_path(environ)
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
        "autotune_db_present": bool(db_resolved and Path(db_resolved).is_file()),
        "autotune_db_source": db_source,
    }
    return sanitize_and_validate_receipt(receipt)


def _check_str_list(value: object, label: str, *, allow_empty: bool = True) -> None:
    if not isinstance(value, list) or (not allow_empty and not value) or not all(isinstance(x, str) and x.strip() for x in value):
        req = "a non-empty list" if not allow_empty else "a list"
        raise ValueError(f"{label} must be {req} of non-empty strings")


def validate_community_receipt(payload: dict) -> dict:
    """Fail-closed validator for community-submitted Silicon Capability Receipts."""
    if not isinstance(payload, dict):
        raise ValueError("receipt must be a JSON object")
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"unsupported receipt schema: {payload.get('schema')!r}")
    missing = [k for k in REQUIRED_RECEIPT_FIELDS if k not in payload]
    if missing:
        raise ValueError(f"receipt missing required fields: {', '.join(missing)}")
    for field in ("os", "arch"):
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise ValueError(f"{field} must be a non-empty string")
    _pb.require_finite_float(payload["ram_gib"], "ram_gib", min_value=0.0)
    _pb.require_int(payload["page_size_bytes"], "page_size_bytes", min_value=1)
    if payload["support_tier"] != "community_probe":
        raise ValueError(f"self-declared support_tier {payload['support_tier']!r} rejected; must be 'community_probe'")
    _check_str_list(payload["gpu_backend"], "gpu_backend", allow_empty=False)
    _check_str_list(payload["simd_features"], "simd_features")
    _check_str_list(payload["recommended_cmake_flags"], "recommended_cmake_flags")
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
        validated = validate_community_receipt(_pb.loads_strict_json(in_path.read_text(encoding="utf-8"), reject_duplicates=False))
        print(_pb.dumps_strict_json({"valid": True, "schema": validated["schema"], "os": validated["os"], "arch": validated["arch"]}, indent=None))
        return 0
    text = _pb.dumps_strict_json(make_receipt(), indent=None if args.json else 2)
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
