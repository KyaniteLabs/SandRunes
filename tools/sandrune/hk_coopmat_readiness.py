#!/usr/bin/env python3
"""TP-06: Honeykrisp AGX 0x6f VK_KHR_cooperative_matrix upstream readiness auditor.

Pure stdlib, strictly ASCII. Verifies AGX 0x6f register non-overlap/alignment,
Honeykrisp 32 KiB TG-SRAM tile ceiling, BF16/BK=64->32 guards, dEQP-VK CTS
and zero-spill upstream MR gates, isolated preview ICD manifests, unified-diff
RFC patch coverage, and opt-in live ICD/dEQP-VK probes (shell=False, fail-closed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import time
from typing import Any

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.hk_coopmat_readiness_tp06.v1"

AGX_NUM_REGS = 256
AGX_0X6F_TM = 8
AGX_0X6F_TN = 8

HK_TG_SRAM_LIMIT_BYTES = 32768
HK_OCCUPANCY_2WG_BYTES = 16384
MAX_SAFE_INT = 10**18

REQUIRED_CTS_BUCKETS: tuple[str, ...] = (
    "f16_f16", "f16_f32", "f32_f32", "khr_8x8x8", "khr_16x16x16", "register_pressure_zero_spill",
)
SYSTEM_PREFIXES: tuple[str, ...] = ("/usr", "/lib", "/lib32", "/lib64", "/bin", "/sbin")

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_API_VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")
_DIFF_GIT_RE = re.compile(r"^diff --git\s+(\S+)\s+(\S+)$")
_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@")
_SHELL_META_RE = re.compile(r"[;&|`$<>\\!\r\n\x00]")
_CTS_CASE_PREFIX = "dEQP-VK.compute.cooperative_matrix"
_DEQP_RE_MAP = {
    "passed": re.compile(r"Passed:\s+(\d+)/(\d+)"),
    "failed": re.compile(r"Failed:\s+(\d+)/(\d+)"),
    "not_supported": re.compile(r"Not supported:\s+(\d+)/(\d+)"),
    "warnings": re.compile(r"Warnings:\s+(\d+)/(\d+)"),
}


def _reject_control_chars(text: Any, name: str, *, allow_newlines: bool = False) -> str:
    return _pb.reject_control_chars(text, name, allow_newline=allow_newlines, error_cls=ValueError)  # type: ignore[arg-type]


def _require_bool(value: Any, name: str) -> bool:
    return _pb.require_bool(value, name, error_cls=ValueError)


def _require_int(value: Any, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, not {value!r}")
    val = _pb.require_int(value, name, error_cls=ValueError)
    try:
        if abs(val) > MAX_SAFE_INT:
            raise ValueError(f"{name} exceeds safe integer range")
    except OverflowError as exc:
        raise ValueError(f"{name} integer overflow") from exc
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val}")
    return val


def _parse_cli_int(raw: str, name: str) -> int:
    text = _reject_control_chars(raw, name).strip()
    if not text or not re.fullmatch(r"[+-]?\d+", text):
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    return _require_int(int(text, 10), name)


def _validate_json_value(value: Any, name: str = "json") -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        if abs(value) > MAX_SAFE_INT:
            raise ValueError(f"{name} integer magnitude exceeds safe limit")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return value
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _validate_json_value(item, f"{name}[{idx}]")
        return value
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{name} keys must be strings")
            _reject_control_chars(k, f"{name} key")
            _validate_json_value(v, f"{name}.{k}")
        return value
    raise ValueError(f"{name} contains unsupported type: {type(value).__name__}")


def _strict_json_loads(raw: str, name: str = "json") -> Any:
    if not isinstance(raw, str):
        raise ValueError(f"{name} must be a string")
    if "\x00" in raw:
        raise ValueError(f"{name} contains NUL byte")
    try:
        parsed = json.loads(
            raw, parse_constant=_pb.reject_json_constant, object_pairs_hook=_pb.reject_duplicate_json_keys,
        )
        return _validate_json_value(parsed, name)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc


def _dump_json(payload: dict[str, Any]) -> str:
    return _pb.dumps_strict_json(payload, indent=2, sort_keys=True, ensure_ascii=True)


def _ranges_overlap(start_a: int, count_a: int, start_b: int, count_b: int) -> bool:
    return start_a < start_b + count_b and start_b < start_a + count_a


def _is_under_system_prefix(norm_path: str) -> bool:
    return norm_path == "/" or any(norm_path == p or norm_path.startswith(p + "/") for p in SYSTEM_PREFIXES)


def _validate_manifest_path(
    path_str: Any, name: str, *,
    require_abs: bool = True, reject_system: bool = True,
    check_symlink_on_disk: bool = True, min_components: int = 0,
) -> str:
    text = _reject_control_chars(path_str, name)
    if not text or text != text.strip():
        raise ValueError(f"{name} must be a non-empty trimmed path")
    if "\\" in text:
        raise ValueError(f"{name} must use POSIX separators")
    if ".." in text.split("/"):
        raise ValueError(f"{name} contains disallowed '..' traversal")
    if require_abs and not text.startswith("/"):
        raise ValueError(f"{name} must be an absolute path")
    norm = posixpath.normpath(text)
    if require_abs and not norm.startswith("/"):
        raise ValueError(f"{name} must normalize to an absolute path")
    if reject_system and norm.startswith("/") and _is_under_system_prefix(norm):
        raise ValueError(f"{name} must not target system prefix: {norm}")
    if min_components > 0 and norm.startswith("/"):
        comps = [c for c in norm.strip("/").split("/") if c]
        if len(comps) < min_components:
            raise ValueError(f"{name} must have at least {min_components} path components below root: {norm}")
    if check_symlink_on_disk and norm.startswith("/"):
        cur = norm
        while cur and cur != "/":
            if os.path.islink(cur):
                raise ValueError(f"{name} must not traverse a symlink: {cur}")
            parent = posixpath.dirname(cur)
            if parent == cur:
                break
            cur = parent
        if reject_system:
            resolved = os.path.realpath(norm)
            if _is_under_system_prefix(resolved):
                raise ValueError(f"{name} resolves into system prefix: {resolved}")
    return norm


def _validate_safe_arg(value: str, name: str) -> str:
    text = _reject_control_chars(value, name)
    if not text or text != text.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string")
    if _SHELL_META_RE.search(text):
        raise ValueError(f"{name} contains disallowed shell metacharacter")
    return text


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strip_git_prefix(path: str) -> str:
    return path[2:] if len(path) >= 3 and path[0] in ("a", "b", "i", "w", "c", "o") and path[1] == "/" else path


def validate_agx_0x6f_regalloc(
    d_reg: int, d_count: int, a_reg: int, a_count: int,
    b_reg: int, b_count: int, c_reg: int, c_count: int,
    c_killed: bool, is_f32_acc: bool,
) -> dict[str, Any]:
    """Validate AGX 0x6f operand register ranges, overlap rules, and pair alignment."""
    d_r, d_n = _require_int(d_reg, "d_reg", min_value=0), _require_int(d_count, "d_count", min_value=1)
    a_r, a_n = _require_int(a_reg, "a_reg", min_value=0), _require_int(a_count, "a_count", min_value=1)
    b_r, b_n = _require_int(b_reg, "b_reg", min_value=0), _require_int(b_count, "b_count", min_value=1)
    c_r, c_n = _require_int(c_reg, "c_reg", min_value=0), _require_int(c_count, "c_count", min_value=1)
    c_dead, f32_acc = _require_bool(c_killed, "c_killed"), _require_bool(is_f32_acc, "is_f32_acc")

    violations: list[str] = []
    warnings: list[str] = []
    for label, reg, count in (("D", d_r, d_n), ("A", a_r, a_n), ("B", b_r, b_n), ("C", c_r, c_n)):
        if reg + count > AGX_NUM_REGS:
            violations.append(f"{label}_OUT_OF_RANGE: [{reg}, {reg + count}) exceeds AGX_NUM_REGS={AGX_NUM_REGS}")
        if f32_acc:
            if reg % 2 != 0:
                violations.append(f"{label}_UNALIGNED_F32_PAIR: reg={reg} must be even")
            if count % 2 != 0:
                violations.append(f"{label}_ODD_F32_COUNT: count={count} must be even")
        elif reg % 2 != 0:
            warnings.append(f"{label}_ODD_REG_START: reg={reg} is odd (agx_pack requires even start)")

    if _ranges_overlap(d_r, d_n, a_r, a_n):
        violations.append(f"D_OVERLAPS_A: D[{d_r}, {d_r + d_n}) overlaps A[{a_r}, {a_r + a_n})")
    if _ranges_overlap(d_r, d_n, b_r, b_n):
        violations.append(f"D_OVERLAPS_B: D[{d_r}, {d_r + d_n}) overlaps B[{b_r}, {b_r + b_n})")

    d_overlaps_c = _ranges_overlap(d_r, d_n, c_r, c_n)
    c_disjoint_ab = not _ranges_overlap(c_r, c_n, a_r, a_n) and not _ranges_overlap(c_r, c_n, b_r, b_n)
    in_place_c = d_r == c_r and d_n == c_n and c_dead and c_disjoint_ab
    if d_overlaps_c:
        if not c_dead:
            violations.append(f"D_OVERLAPS_LIVE_C: D[{d_r}, {d_r + d_n}) overlaps live C[{c_r}, {c_r + c_n})")
        elif not c_disjoint_ab:
            violations.append(f"C_NOT_DISJOINT_FROM_AB: killed C[{c_r}, {c_r + c_n}) overlaps A or B")
        elif not (d_r == c_r and d_n == c_n):
            violations.append(
                f"PARTIAL_D_C_OVERLAP: D[{d_r}, {d_r + d_n}) must equal C[{c_r}, {c_r + c_n}) for in-place reuse"
            )

    ok = not violations
    return {
        "schema": SCHEMA, "ok": ok, "verdict": "PASS" if ok else "FAIL",
        "is_f32_acc": f32_acc, "c_killed": c_dead, "in_place_c": in_place_c,
        "d_overlaps_c": d_overlaps_c, "c_disjoint_from_ab": c_disjoint_ab,
        "ranges": {"D": [d_r, d_r + d_n], "A": [a_r, a_r + a_n], "B": [b_r, b_r + b_n], "C": [c_r, c_r + c_n]},
        "violations": violations, "warnings": warnings,
    }


def audit_hk_tile_config(
    bm: int, bn: int, bk: int, wm: int, wn: int, num_warps: int,
    elem_bytes: int, is_f32_acc: bool, alias_stage: bool, has_lut: bool, is_bf16: bool,
) -> dict[str, Any]:
    """Audit Honeykrisp AGX 0x6f tile config against 32 KiB TG-SRAM and spill invariants."""
    v_bm, v_bn, v_bk = _require_int(bm, "bm", min_value=1), _require_int(bn, "bn", min_value=1), _require_int(bk, "bk", min_value=1)
    v_wm, v_wn = _require_int(wm, "wm", min_value=1), _require_int(wn, "wn", min_value=1)
    v_warps = _require_int(num_warps, "num_warps", min_value=1)
    v_elem = _require_int(elem_bytes, "elem_bytes", min_value=1)
    if v_elem not in (1, 2, 4):
        raise ValueError(f"elem_bytes must be 1, 2, or 4, got {v_elem}")
    f32_acc, want_alias = _require_bool(is_f32_acc, "is_f32_acc"), _require_bool(alias_stage, "alias_stage")
    lut, bf16 = _require_bool(has_lut, "has_lut"), _require_bool(is_bf16, "is_bf16")

    violations: list[str] = []
    warnings: list[str] = []
    if bf16 and v_bm >= 128 and v_bn >= 128:
        violations.append("BF16_MUL_MAT_L_FORBIDDEN: mul_mat_l spills AGX 0x6f GPRs on BF16")
    if bf16 and want_alias:
        violations.append("BF16_STAGE_ALIAS_FORBIDDEN: COOPMAT_STAGE_ALIAS_BUF_A requires !defined(DATA_A_BF16)")
    if v_wm >= 64 and v_wn >= 64 and v_warps <= 4:
        violations.append("SPILLING_4WARP_64X64_TILE: 4-warp WM>=64, WN>=64 spills AGX 0x6f registers")

    recommended_bk, bk_clamped_required = v_bk, False
    if (f32_acc or lut) and v_bk > 32:
        bk_clamped_required, recommended_bk = True, 32
        reason = "f32acc+LUT" if (f32_acc and lut) else ("f32acc" if f32_acc else "LUT")
        violations.append(f"BK_CLAMP_REQUIRED: {reason} requires BK=64 -> 32 clamp (got BK={v_bk})")

    if want_alias and f32_acc:
        warnings.append("alias_stage ignored for f32acc (COOPMAT_STAGE_ALIAS_BUF_A is f16acc-only)")
    if want_alias and v_elem != 2 and not bf16:
        warnings.append(f"alias_stage ignored for elem_bytes={v_elem} (requires FLOAT16)")

    effective_alias = want_alias and not f32_acc and not bf16 and v_elem == 2
    buf_a_base = v_bm * v_bk * v_elem
    buf_b_bytes = v_bk * v_bn * v_elem
    stage_raw = v_warps * AGX_0X6F_TM * AGX_0X6F_TN * (4 if f32_acc else v_elem)
    buf_a_bytes = max(buf_a_base, stage_raw) if effective_alias else buf_a_base
    stage_bytes = 0 if effective_alias else stage_raw
    total_shmem = buf_a_bytes + buf_b_bytes + stage_bytes
    if total_shmem > HK_TG_SRAM_LIMIT_BYTES:
        violations.append(f"SHMEM_EXCEEDS_32KIB: {total_shmem} B > {HK_TG_SRAM_LIMIT_BYTES} B")

    wgs_per_core = 2 if total_shmem <= HK_OCCUPANCY_2WG_BYTES else (1 if total_shmem <= HK_TG_SRAM_LIMIT_BYTES else 0)
    is_preferred = (
        v_bm == 128 and v_bn == 128 and v_bk == 64 and v_wm == 32 and v_wn == 32
        and v_warps == 16 and v_elem == 2 and not f32_acc and effective_alias and not lut and not bf16
    )
    ok = not violations
    return {
        "schema": SCHEMA, "ok": ok, "verdict": "PASS" if ok else "FAIL",
        "bm": v_bm, "bn": v_bn, "bk": v_bk, "recommended_bk": recommended_bk,
        "bk_clamped_required": bk_clamped_required, "wm": v_wm, "wn": v_wn,
        "num_warps": v_warps, "elem_bytes": v_elem, "is_f32_acc": f32_acc,
        "alias_stage_requested": want_alias, "alias_stage_effective": effective_alias,
        "has_lut": lut, "is_bf16": bf16, "is_preferred_l_tile": is_preferred,
        "buf_a_bytes": buf_a_bytes, "buf_b_bytes": buf_b_bytes,
        "stage_raw_bytes": stage_raw, "stage_bytes": stage_bytes,
        "total_shmem_bytes": total_shmem, "shmem_limit_bytes": HK_TG_SRAM_LIMIT_BYTES,
        "wgs_per_core_shmem": wgs_per_core, "violations": violations, "warnings": warnings,
    }


def evaluate_upstream_cts_gate(cts_results: dict[str, Any], patch_stats: dict[str, Any]) -> dict[str, Any]:
    """Evaluate required dEQP-VK coopmat CTS buckets and zero-spill upstream MR gates."""
    if not isinstance(cts_results, dict) or not isinstance(patch_stats, dict):
        raise ValueError("cts_results and patch_stats must be dicts")
    _validate_json_value(cts_results, "cts_results")
    _validate_json_value(patch_stats, "patch_stats")

    missing: list[str] = []
    incomplete: list[str] = []
    failed_b: list[str] = []
    bucket_summary: dict[str, dict[str, int]] = {}
    total_passed = total_failed = total_skipped = spills_detected = 0
    spills_reported = False

    for key in ("agx_register_spills", "register_spills"):
        if key in cts_results:
            spills_detected += _require_int(cts_results[key], f"cts_results.{key}", min_value=0)
            spills_reported = True
        if key in patch_stats:
            spills_detected += _require_int(patch_stats[key], f"patch_stats.{key}", min_value=0)
            spills_reported = True

    buckets_src = cts_results.get("buckets", cts_results)
    if not isinstance(buckets_src, dict):
        raise ValueError("cts_results.buckets must be a dict")
    for bucket in REQUIRED_CTS_BUCKETS:
        if bucket not in buckets_src:
            missing.append(bucket)
            continue
        entry = buckets_src[bucket]
        if not isinstance(entry, dict):
            raise ValueError(f"cts bucket '{bucket}' must be a dict")
        p = _require_int(entry.get("passed"), f"{bucket}.passed", min_value=0)
        f = _require_int(entry.get("failed"), f"{bucket}.failed", min_value=0)
        s = _require_int(entry.get("skipped", 0), f"{bucket}.skipped", min_value=0)
        has_sp = "spills" in entry
        sp = _require_int(entry["spills"], f"{bucket}.spills", min_value=0) if has_sp else 0
        if has_sp and bucket == "register_pressure_zero_spill":
            spills_reported = True
        total_passed, total_failed, total_skipped, spills_detected = (
            total_passed + p, total_failed + f, total_skipped + s, spills_detected + sp,
        )
        bucket_summary[bucket] = {"passed": p, "failed": f, "skipped": s, "spills": sp if has_sp else None}
        if f > 0:
            failed_b.append(bucket)
        elif p == 0:
            incomplete.append(bucket)

    files_touched = _require_int(patch_stats.get("files_touched", 0), "patch_stats.files_touched", min_value=0)
    additions = _require_int(patch_stats.get("additions", 0), "patch_stats.additions", min_value=0)
    deletions = _require_int(patch_stats.get("deletions", 0), "patch_stats.deletions", min_value=0)
    if spills_detected > 0:
        verdict = "HOLD_SPILLS_DETECTED"
    elif failed_b:
        verdict = "HOLD_CTS_FAILURE"
    elif not spills_reported:
        verdict = "HOLD_SPILLS_UNREPORTED"
    elif missing or incomplete or files_touched == 0:
        verdict = "HOLD_CTS_INCOMPLETE"
    else:
        verdict = "READY_FOR_UPSTREAM_MR"

    ready = verdict == "READY_FOR_UPSTREAM_MR"
    return {
        "schema": SCHEMA, "ok": ready, "verdict": verdict, "ready_for_upstream_mr": ready,
        "required_buckets": list(REQUIRED_CTS_BUCKETS), "missing_buckets": missing,
        "incomplete_buckets": incomplete, "failed_buckets": failed_b,
        "spills_detected": spills_detected, "total_passed": total_passed,
        "total_failed": total_failed, "total_skipped": total_skipped,
        "bucket_summary": bucket_summary,
        "patch_stats": {"files_touched": files_touched, "additions": additions, "deletions": deletions},
    }


def _parse_manifest_header(icd_json: dict[str, Any]) -> tuple[str, str, str]:
    ffv = _reject_control_chars(icd_json.get("file_format_version"), "file_format_version")
    if not _SEMVER_RE.fullmatch(ffv):
        raise ValueError(f"file_format_version must match X.Y.Z, got {ffv!r}")
    icd_obj = icd_json.get("ICD")
    if not isinstance(icd_obj, dict):
        raise ValueError("icd_json.ICD must be a dict")
    raw_lib = _reject_control_chars(icd_obj.get("library_path"), "ICD.library_path")
    api_version = _reject_control_chars(icd_obj.get("api_version"), "ICD.api_version")
    if not _API_VERSION_RE.fullmatch(api_version):
        raise ValueError(f"ICD.api_version must match X.Y or X.Y.Z, got {api_version!r}")
    return ffv, raw_lib, api_version


def audit_preview_icd_manifest(icd_json: dict[str, Any], prefix_path: str) -> dict[str, Any]:
    """Validate an isolated Mesa Honeykrisp preview ICD manifest and emit activation env."""
    if not isinstance(icd_json, dict):
        raise ValueError("icd_json must be a dict")
    _validate_json_value(icd_json, "icd_json")
    norm_prefix = _validate_manifest_path(prefix_path, "prefix_path", min_components=2)
    ffv, raw_lib, api_version = _parse_manifest_header(icd_json)
    if not raw_lib or raw_lib != raw_lib.strip():
        raise ValueError("ICD.library_path must be a non-empty trimmed string")
    if "\\" in raw_lib:
        raise ValueError("ICD.library_path must use POSIX separators")
    if ".." in raw_lib.split("/"):
        raise ValueError("ICD.library_path contains disallowed '..' traversal")

    if raw_lib.startswith("/"):
        norm_lib = _validate_manifest_path(raw_lib, "ICD.library_path", min_components=2)
        if not (norm_lib == norm_prefix or norm_lib.startswith(norm_prefix + "/")):
            raise ValueError(f"ICD.library_path must reside inside isolated prefix {norm_prefix}, got {norm_lib}")
    else:
        norm_lib = posixpath.normpath(raw_lib)
        if norm_lib in (".", "..") or norm_lib.startswith("../"):
            raise ValueError(f"ICD.library_path traversal rejected: {raw_lib!r}")
        _validate_manifest_path(
            posixpath.normpath(posixpath.join(norm_prefix, norm_lib)), "ICD.library_path", min_components=2,
        )

    icd_path = posixpath.normpath(posixpath.join(norm_prefix, "share/vulkan/icd.d/asahi_icd.aarch64.json"))
    return {
        "schema": SCHEMA, "ok": True, "verdict": "PASS", "prefix_path": norm_prefix,
        "file_format_version": ffv, "library_path": norm_lib, "api_version": api_version,
        "activation_env": {"VK_DRIVER_FILES": icd_path, "HK_ENABLE_COOPMAT": "1"}, "violations": [],
    }


def inspect_rfc_patch_text(patch_text: str) -> dict[str, Any]:
    """Parse unified-diff text purely in Python to inspect Honeykrisp RFC patch coverage."""
    text = _reject_control_chars(patch_text, "patch_text", allow_newlines=True)
    per_file: dict[str, dict[str, Any]] = {}
    current_file: str | None = None
    in_hunk = False
    additions = deletions = 0
    new_files: list[str] = []
    file_flags = {
        "agx_register_allocate": "agx_register_allocate.c",
        "hk_physical_device": "hk_physical_device.c",
        "hk_nir_lower_cooperative_matrix": "hk_nir_lower_cooperative_matrix.c",
        "agx_pack_0x6f": "agx_pack.c",
    }
    coverage = {k: False for k in (
        "agx_register_allocate", "hk_physical_device", "HK_ENABLE_COOPMAT",
        "cmat_muladd_agx", "hk_nir_lower_cooperative_matrix", "agx_pack_0x6f", "try_kill_early_sources_guard",
    )}
    for line in text.splitlines():
        m_diff = _DIFF_GIT_RE.match(line)
        if m_diff:
            current_file = _strip_git_prefix(m_diff.group(2))
            in_hunk = False
            per_file.setdefault(current_file, {"additions": 0, "deletions": 0, "is_new_file": False})
            for flag, suffix in file_flags.items():
                if current_file.endswith(suffix):
                    coverage[flag] = True
            continue
        if current_file is None:
            continue
        if line == "--- /dev/null" and not in_hunk:
            per_file[current_file]["is_new_file"] = True
            if current_file not in new_files:
                new_files.append(current_file)
            continue
        if _HUNK_RE.match(line):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            per_file[current_file]["additions"] += 1
            additions += 1
            if "HK_ENABLE_COOPMAT" in line:
                coverage["HK_ENABLE_COOPMAT"] = True
            if "cmat_muladd_agx" in line:
                coverage["cmat_muladd_agx"] = True
            if "BITSET_TEST_COUNT" in line and "dest_end" in line:
                coverage["try_kill_early_sources_guard"] = True
        elif line.startswith("-"):
            per_file[current_file]["deletions"] += 1
            deletions += 1

    files = sorted(per_file)
    ok = bool(files) and coverage["agx_register_allocate"] and coverage["hk_physical_device"] and coverage["HK_ENABLE_COOPMAT"]
    return {
        "schema": SCHEMA, "ok": ok, "verdict": "PASS" if ok else "INCOMPLETE",
        "files_touched": len(files), "additions": additions, "deletions": deletions,
        "new_files": sorted(new_files), "files": files, "per_file": per_file, "coverage": coverage,
    }


def check_live_icd(vk_driver_files: str | None = None, prefix_path: str | None = None) -> dict[str, Any]:
    """Inspect a live VK_DRIVER_FILES ICD manifest and its library on disk."""
    raw_icd = _reject_control_chars(
        (os.environ.get("VK_DRIVER_FILES", "") if vk_driver_files is None else vk_driver_files) or "",
        "vk_driver_files",
    )
    hk_enable = os.environ.get("HK_ENABLE_COOPMAT", "")
    vulkaninfo_ok = shutil.which("vulkaninfo") is not None

    def _fail(verdict: str, icd_path: str | None, msg: str) -> dict[str, Any]:
        return {
            "schema": SCHEMA, "ok": False, "verdict": verdict, "icd_path": icd_path,
            "library_path": None, "library_exists": False, "hk_enable_coopmat": hk_enable,
            "vulkaninfo_available": vulkaninfo_ok, "violations": [msg],
        }

    if not raw_icd.strip():
        return _fail("ICD_NOT_CONFIGURED", None, "VK_DRIVER_FILES is not set")
    safe_icd = _validate_safe_arg(raw_icd, "vk_driver_files")
    if ".." in safe_icd.split("/"):
        raise ValueError("vk_driver_files contains disallowed '..' traversal")
    icd_file = Path(safe_icd)
    if not icd_file.is_file():
        return _fail("ICD_MANIFEST_MISSING", safe_icd, f"ICD manifest does not exist: {safe_icd}")

    manifest = _read_json_object(safe_icd, "vk_driver_files")
    extra: dict[str, Any] = {}
    if prefix_path is not None:
        audit = audit_preview_icd_manifest(manifest, _validate_safe_arg(prefix_path, "prefix_path"))
        ffv, raw_lib, api_version = audit["file_format_version"], audit["library_path"], audit["api_version"]
        extra["prefix_path"] = audit["prefix_path"]
        audit_ok = bool(audit["ok"])
    else:
        ffv, raw_lib, api_version = _parse_manifest_header(manifest)
        raw_lib = _validate_safe_arg(raw_lib, "ICD.library_path")
        if ".." in raw_lib.split("/"):
            raise ValueError("ICD.library_path contains disallowed '..' traversal")
        audit_ok = True

    lib_file = Path(raw_lib) if raw_lib.startswith("/") else (icd_file.parent / raw_lib)
    lib_exists = lib_file.is_file()
    ok = audit_ok and lib_exists
    return {
        "schema": SCHEMA, "ok": ok, "verdict": "PASS" if ok else "ICD_LIBRARY_MISSING",
        "icd_path": safe_icd, **extra, "file_format_version": ffv, "api_version": api_version,
        "library_path": str(lib_file), "library_exists": lib_exists,
        "icd_sha256": _sha256_bytes(icd_file.read_bytes()),
        "hk_enable_coopmat": hk_enable, "vulkaninfo_available": vulkaninfo_ok,
        "activation_env": {"VK_DRIVER_FILES": safe_icd, "HK_ENABLE_COOPMAT": "1"},
        "violations": [] if lib_exists else [f"ICD library missing on disk: {lib_file}"],
    }


def _resolve_exec(name_or_path: str) -> str | None:
    safe = _validate_safe_arg(name_or_path, "deqp_bin")
    if "/" in safe:
        p = Path(safe)
        return str(p) if (p.is_file() and os.access(str(p), os.X_OK)) else None
    return shutil.which(safe)


def _parse_deqp_totals(output_text: str) -> dict[str, int]:
    return {k: (int(m.group(1)) if (m := rx.search(output_text)) else 0) for k, rx in _DEQP_RE_MAP.items()}


def run_live_cts_probe(
    deqp_bin: str | None = None,
    vk_driver_files: str | None = None,
    prefix_path: str | None = None,
    cts_case: str = "dEQP-VK.compute.cooperative_matrix.*",
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Run live dEQP-VK cooperative_matrix CTS probe or fail closed if absent."""
    safe_case = _validate_safe_arg(cts_case, "cts_case")
    if not safe_case.startswith(_CTS_CASE_PREFIX):
        raise ValueError(f"cts_case must start with '{_CTS_CASE_PREFIX}', got {safe_case!r}")
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
        raise ValueError("timeout_sec must be a finite positive number")
    timeout_val = float(timeout_sec)
    if not math.isfinite(timeout_val) or timeout_val <= 0.0 or timeout_val > 7200.0:
        raise ValueError(f"timeout_sec must be in (0, 7200], got {timeout_sec!r}")

    icd_status = check_live_icd(vk_driver_files=vk_driver_files, prefix_path=prefix_path)
    target_deqp = deqp_bin if deqp_bin is not None else "deqp-vk"
    resolved_deqp = _resolve_exec(target_deqp)
    argv = [resolved_deqp or target_deqp, f"--deqp-case={safe_case}"]
    zero_totals = {"passed": 0, "failed": 0, "not_supported": 0, "warnings": 0}

    def _result(
        ok: bool, verdict: str, *, exit_code: int | None = None, elapsed: float = 0.0,
        totals: dict[str, int] | None = None, sha: str | None = None, reason: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "schema": SCHEMA, "ok": ok, "verdict": verdict, "shell": False,
            "deqp_bin": target_deqp, "resolved_deqp_bin": resolved_deqp,
            "cts_case": safe_case, "argv": argv, "icd_check": icd_status,
            "exit_code": exit_code, "wall_time_sec": elapsed,
            "totals": zero_totals if totals is None else totals, "stdout_sha256": sha,
            **(extra or {}), "reason": reason,
        }

    if resolved_deqp is None:
        return _result(False, "CTS_RUNNER_ABSENT", reason=f"dEQP-VK runner not found or not executable: {target_deqp}")
    if not icd_status["ok"]:
        return _result(False, icd_status["verdict"], reason="; ".join(icd_status.get("violations", [])))

    env = {**os.environ, "VK_DRIVER_FILES": icd_status["icd_path"], "HK_ENABLE_COOPMAT": "1"}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(argv, shell=False, capture_output=True, text=True, timeout=timeout_val, env=env)
    except subprocess.TimeoutExpired:
        return _result(False, "CTS_TIMEOUT", elapsed=round(time.monotonic() - t0, 6),
                       reason=f"dEQP-VK timed out after {timeout_val}s")

    elapsed = round(time.monotonic() - t0, 6)
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    totals = _parse_deqp_totals(stdout + "\n" + stderr)
    if proc.returncode != 0 or totals["failed"] > 0:
        verdict, ok = "HOLD_CTS_FAILURE", False
    elif totals["passed"] == 0:
        verdict, ok = "HOLD_CTS_INCOMPLETE", False
    else:
        verdict, ok = "PASS", True
    return _result(
        ok, verdict, exit_code=proc.returncode, elapsed=elapsed, totals=totals,
        sha=_sha256_bytes(stdout.encode("utf-8", errors="replace")),
        reason=None if ok else f"exit_code={proc.returncode} passed={totals['passed']} failed={totals['failed']}",
        extra={"stdout_tail": stdout[-2000:], "stderr_tail": stderr[-2000:]},
    )


def _read_text_file(path_str: str, name: str) -> str:
    _reject_control_chars(path_str, name)
    p = Path(path_str)
    if p.is_symlink():
        raise ValueError(f"{name} must not be a symlink: {path_str}")
    return p.read_text(encoding="utf-8")


def _read_json_object(path_str: str, name: str) -> dict[str, Any]:
    obj = _strict_json_loads(_read_text_file(path_str, name), name)
    if not isinstance(obj, dict):
        raise ValueError(f"{name} root must be a JSON object")
    return obj


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hk_coopmat_readiness",
        description="TP-06 Honeykrisp AGX 0x6f coopmat readiness auditor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_reg = sub.add_parser("regalloc", help="Validate AGX 0x6f register non-overlap and alignment.")
    for opt in ("--d-reg", "--d-count", "--a-reg", "--a-count", "--b-reg", "--b-count", "--c-reg", "--c-count"):
        p_reg.add_argument(opt, required=True)
    for opt in ("--c-killed", "--f32-acc", "--json"):
        p_reg.add_argument(opt, action="store_true")

    p_tile = sub.add_parser("tile", help="Audit Honeykrisp tile shared memory and spill guards.")
    for opt in ("--bm", "--bn", "--bk", "--wm", "--wn", "--num-warps"):
        p_tile.add_argument(opt, required=True)
    p_tile.add_argument("--elem-bytes", default="2")
    for opt in ("--f32-acc", "--alias-stage", "--has-lut", "--bf16", "--json"):
        p_tile.add_argument(opt, action="store_true")

    p_cts = sub.add_parser("cts", help="Evaluate dEQP-VK CTS and upstream Mesa MR gates.")
    p_cts.add_argument("--cts-json", required=True)
    p_cts.add_argument("--patch-stats-json")
    p_cts.add_argument("--patch")
    p_cts.add_argument("--json", action="store_true")

    p_icd = sub.add_parser("icd", help="Audit isolated preview Vulkan ICD manifest.")
    p_icd.add_argument("--manifest", required=True)
    p_icd.add_argument("--prefix", required=True)
    p_icd.add_argument("--json", action="store_true")

    p_patch = sub.add_parser("patch", help="Inspect Honeykrisp RFC unified diff patch.")
    p_patch.add_argument("patch_file")
    p_patch.add_argument("--json", action="store_true")

    p_probe = sub.add_parser("probe", help="Run live ICD check and optional dEQP-VK CTS probe.")
    p_probe.add_argument("--check-icd", action="store_true")
    p_probe.add_argument("--run-cts", action="store_true")
    p_probe.add_argument("--vk-driver-files", default=None)
    p_probe.add_argument("--prefix", default=None)
    p_probe.add_argument("--deqp-bin", default=None)
    p_probe.add_argument("--cts-case", default="dEQP-VK.compute.cooperative_matrix.*")
    p_probe.add_argument("--timeout-sec", type=float, default=120.0)
    p_probe.add_argument("--json", action="store_true")
    return parser


def _format_summary(command: str, r: dict[str, Any]) -> str:
    v = r.get("verdict", "UNKNOWN")
    if command == "regalloc":
        return f"regalloc: {v} violations={len(r['violations'])} in_place_c={r['in_place_c']}"
    if command == "tile":
        return f"tile: {v} shmem={r['total_shmem_bytes']}/{r['shmem_limit_bytes']}B recommended_bk={r['recommended_bk']} violations={len(r['violations'])}"
    if command == "cts":
        return f"cts: {v} passed={r['total_passed']} failed={r['total_failed']} spills={r['spills_detected']} missing={len(r['missing_buckets'])}"
    if command == "icd":
        return f"icd: {v} VK_DRIVER_FILES={r['activation_env']['VK_DRIVER_FILES']} HK_ENABLE_COOPMAT={r['activation_env']['HK_ENABLE_COOPMAT']}"
    if command == "patch":
        return f"patch: {v} files={r['files_touched']} +{r['additions']}/-{r['deletions']}"
    if command == "probe":
        return f"probe: {v} ok={r.get('ok')}"
    return f"{command}: {v}"


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    known = {"regalloc", "tile", "cts", "icd", "patch", "probe", "-h", "--help"}
    if raw_argv and raw_argv[0] not in known and ("--check-icd" in raw_argv or "--run-cts" in raw_argv):
        raw_argv = ["probe", *raw_argv]
    try:
        args = _build_parser().parse_args(raw_argv)
        cmd = args.command
        if cmd == "regalloc":
            result = validate_agx_0x6f_regalloc(
                d_reg=_parse_cli_int(args.d_reg, "d_reg"), d_count=_parse_cli_int(args.d_count, "d_count"),
                a_reg=_parse_cli_int(args.a_reg, "a_reg"), a_count=_parse_cli_int(args.a_count, "a_count"),
                b_reg=_parse_cli_int(args.b_reg, "b_reg"), b_count=_parse_cli_int(args.b_count, "b_count"),
                c_reg=_parse_cli_int(args.c_reg, "c_reg"), c_count=_parse_cli_int(args.c_count, "c_count"),
                c_killed=bool(args.c_killed), is_f32_acc=bool(args.f32_acc),
            )
        elif cmd == "tile":
            result = audit_hk_tile_config(
                bm=_parse_cli_int(args.bm, "bm"), bn=_parse_cli_int(args.bn, "bn"),
                bk=_parse_cli_int(args.bk, "bk"), wm=_parse_cli_int(args.wm, "wm"),
                wn=_parse_cli_int(args.wn, "wn"), num_warps=_parse_cli_int(args.num_warps, "num_warps"),
                elem_bytes=_parse_cli_int(args.elem_bytes, "elem_bytes"),
                is_f32_acc=bool(args.f32_acc), alias_stage=bool(args.alias_stage),
                has_lut=bool(args.has_lut), is_bf16=bool(args.bf16),
            )
        elif cmd == "cts":
            cts_data = _read_json_object(args.cts_json, "cts_json")
            if args.patch_stats_json:
                patch_stats = _read_json_object(args.patch_stats_json, "patch_stats_json")
            elif args.patch:
                info = inspect_rfc_patch_text(_read_text_file(args.patch, "patch"))
                patch_stats = {k: info[k] for k in ("files_touched", "additions", "deletions")}
            else:
                raise ValueError("cts requires either --patch-stats-json or --patch")
            result = evaluate_upstream_cts_gate(cts_data, patch_stats)
        elif cmd == "icd":
            result = audit_preview_icd_manifest(_read_json_object(args.manifest, "manifest"), args.prefix)
        elif cmd == "patch":
            result = inspect_rfc_patch_text(_read_text_file(args.patch_file, "patch_file"))
        elif cmd == "probe":
            if args.run_cts:
                result = run_live_cts_probe(
                    deqp_bin=args.deqp_bin, vk_driver_files=args.vk_driver_files,
                    prefix_path=args.prefix, cts_case=args.cts_case, timeout_sec=args.timeout_sec,
                )
            elif args.check_icd:
                result = check_live_icd(vk_driver_files=args.vk_driver_files, prefix_path=args.prefix)
            else:
                raise ValueError("probe requires --check-icd and/or --run-cts")
        else:
            raise ValueError(f"unknown command: {cmd}")
        print(_dump_json(result) if args.json else _format_summary(cmd, result))
        return 0 if result.get("ok") else 1
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        msg = " ".join(str(exc).splitlines()).strip() or type(exc).__name__
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
