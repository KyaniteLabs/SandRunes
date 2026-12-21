#!/usr/bin/env python3
"""TP-06: Honeykrisp AGX 0x6f VK_KHR_cooperative_matrix upstream readiness auditor.

Pure stdlib, strictly ASCII. Models and verifies:
  1. AGX 0x6f register non-overlap and even-aligned pair rules (agx_register_allocate.c).
  2. Honeykrisp 32 KiB TG-SRAM tile ceiling, BF16 mul_mat_l rejection, BK=64 -> 32 clamp,
     and 16-warp 128x128 BK=64 vs spilling 4-warp WM=64, WN=64 checks.
  3. dEQP-VK.compute.cooperative_matrix.* CTS and zero-spill upstream Mesa MR gates.
  4. Isolated preview ICD manifest validation (rejecting /usr, /lib, traversal, symlinks).
  5. Pure unified-diff RFC patch surface inspection without invoking git or patch.
  6. Opt-in live ICD and dEQP-VK CTS runner helper (plain argv, shell=False, fail-closed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import posixpath
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA = "sandrune.hk_coopmat_readiness_tp06.v1"

AGX_NUM_REGS = 256
AGX_0X6F_TM = 8
AGX_0X6F_TN = 8

HK_TG_SRAM_LIMIT_BYTES = 32768
HK_OCCUPANCY_2WG_BYTES = 16384

MAX_SAFE_INT = 10**18

REQUIRED_CTS_BUCKETS: tuple[str, ...] = (
    "f16_f16",
    "f16_f32",
    "f32_f32",
    "khr_8x8x8",
    "khr_16x16x16",
    "register_pressure_zero_spill",
)

SYSTEM_PREFIXES: tuple[str, ...] = (
    "/usr",
    "/lib",
    "/lib32",
    "/lib64",
    "/bin",
    "/sbin",
)

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_API_VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")
_DIFF_GIT_RE = re.compile(r"^diff --git\s+(\S+)\s+(\S+)$")
_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@")
_SHELL_META_RE = re.compile(r"[;&|`$<>\\!\r\n\x00]")
_CTS_CASE_PREFIX = "dEQP-VK.compute.cooperative_matrix"
_DEQP_PASSED_RE = re.compile(r"Passed:\s+(\d+)/(\d+)")
_DEQP_FAILED_RE = re.compile(r"Failed:\s+(\d+)/(\d+)")
_DEQP_NOT_SUPP_RE = re.compile(r"Not supported:\s+(\d+)/(\d+)")
_DEQP_WARN_RE = re.compile(r"Warnings:\s+(\d+)/(\d+)")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant rejected: {token}")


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


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _strict_json_loads(raw: str, name: str = "json") -> Any:
    if not isinstance(raw, str):
        raise ValueError(f"{name} must be a string")
    if "\x00" in raw:
        raise ValueError(f"{name} contains NUL byte")
    try:
        parsed = json.loads(
            raw,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        return _validate_json_value(parsed, name)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc


def _dump_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def _reject_control_chars(text: Any, name: str, *, allow_newlines: bool = False) -> str:
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string")
    for ch in text:
        code = ord(ch)
        if allow_newlines and ch in ("\n", "\r", "\t"):
            continue
        if code < 32 or code == 127:
            raise ValueError(f"{name} contains disallowed control character (0x{code:02x})")
    return text


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an int, not bool")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, not {value!r}")
        raise ValueError(f"{name} must be an int, not float")
    if not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    try:
        if abs(value) > MAX_SAFE_INT:
            raise ValueError(f"{name} exceeds safe integer range")
    except OverflowError as exc:
        raise ValueError(f"{name} integer overflow") from exc
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _parse_cli_int(raw: str, name: str) -> int:
    _reject_control_chars(raw, name)
    text = raw.strip()
    if not text or not re.fullmatch(r"[+-]?\d+", text):
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    val = int(text, 10)
    return _require_int(val, name)


def _ranges_overlap(start_a: int, count_a: int, start_b: int, count_b: int) -> bool:
    return start_a < start_b + count_b and start_b < start_a + count_a


def _is_under_system_prefix(norm_path: str) -> bool:
    if norm_path == "/":
        return True
    for prefix in SYSTEM_PREFIXES:
        if norm_path == prefix or norm_path.startswith(prefix + "/"):
            return True
    return False


def _path_ancestors(norm_path: str) -> list[str]:
    ancestors: list[str] = []
    cur = norm_path
    while cur and cur != "/":
        ancestors.append(cur)
        parent = posixpath.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return ancestors


def _validate_manifest_path(
    path_str: Any,
    name: str,
    *,
    require_abs: bool = True,
    reject_system: bool = True,
    check_symlink_on_disk: bool = True,
    min_components: int = 0,
) -> str:
    text = _reject_control_chars(path_str, name)
    if not text or text != text.strip():
        raise ValueError(f"{name} must be a non-empty trimmed path")
    if "\\" in text:
        raise ValueError(f"{name} must use POSIX separators")
    parts = text.split("/")
    if ".." in parts:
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
            raise ValueError(
                f"{name} must have at least {min_components} path components below root: {norm}"
            )
    if check_symlink_on_disk and norm.startswith("/"):
        for ancestor in _path_ancestors(norm):
            if os.path.islink(ancestor):
                raise ValueError(f"{name} must not traverse a symlink: {ancestor}")
        if reject_system:
            resolved = os.path.realpath(norm)
            if _is_under_system_prefix(resolved):
                raise ValueError(f"{name} resolves into system prefix: {resolved}")
    return norm


def _strip_git_prefix(path: str) -> str:
    if len(path) >= 3 and path[0] in ("a", "b", "i", "w", "c", "o") and path[1] == "/":
        return path[2:]
    return path


def validate_agx_0x6f_regalloc(
    d_reg: int,
    d_count: int,
    a_reg: int,
    a_count: int,
    b_reg: int,
    b_count: int,
    c_reg: int,
    c_count: int,
    c_killed: bool,
    is_f32_acc: bool,
) -> dict[str, Any]:
    """Validate AGX 0x6f operand register ranges, overlap rules, and pair alignment."""
    d_r = _require_int(d_reg, "d_reg", min_value=0)
    d_n = _require_int(d_count, "d_count", min_value=1)
    a_r = _require_int(a_reg, "a_reg", min_value=0)
    a_n = _require_int(a_count, "a_count", min_value=1)
    b_r = _require_int(b_reg, "b_reg", min_value=0)
    b_n = _require_int(b_count, "b_count", min_value=1)
    c_r = _require_int(c_reg, "c_reg", min_value=0)
    c_n = _require_int(c_count, "c_count", min_value=1)
    c_dead = _require_bool(c_killed, "c_killed")
    f32_acc = _require_bool(is_f32_acc, "is_f32_acc")

    violations: list[str] = []
    warnings: list[str] = []

    operands = (
        ("D", d_r, d_n),
        ("A", a_r, a_n),
        ("B", b_r, b_n),
        ("C", c_r, c_n),
    )

    for label, reg, count in operands:
        if reg + count > AGX_NUM_REGS:
            violations.append(
                f"{label}_OUT_OF_RANGE: [{reg}, {reg + count}) exceeds AGX_NUM_REGS={AGX_NUM_REGS}"
            )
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
    c_disjoint_ab = (
        not _ranges_overlap(c_r, c_n, a_r, a_n)
        and not _ranges_overlap(c_r, c_n, b_r, b_n)
    )
    in_place_c = d_r == c_r and d_n == c_n and c_dead and c_disjoint_ab

    if d_overlaps_c:
        if not c_dead:
            violations.append(
                f"D_OVERLAPS_LIVE_C: D[{d_r}, {d_r + d_n}) overlaps live C[{c_r}, {c_r + c_n})"
            )
        elif not c_disjoint_ab:
            violations.append(
                f"C_NOT_DISJOINT_FROM_AB: killed C[{c_r}, {c_r + c_n}) overlaps A or B"
            )
        elif not (d_r == c_r and d_n == c_n):
            violations.append(
                f"PARTIAL_D_C_OVERLAP: D[{d_r}, {d_r + d_n}) must equal C[{c_r}, {c_r + c_n}) for in-place reuse"
            )

    ok = not violations
    return {
        "schema": SCHEMA,
        "ok": ok,
        "verdict": "PASS" if ok else "FAIL",
        "is_f32_acc": f32_acc,
        "c_killed": c_dead,
        "in_place_c": in_place_c,
        "d_overlaps_c": d_overlaps_c,
        "c_disjoint_from_ab": c_disjoint_ab,
        "ranges": {
            "D": [d_r, d_r + d_n],
            "A": [a_r, a_r + a_n],
            "B": [b_r, b_r + b_n],
            "C": [c_r, c_r + c_n],
        },
        "violations": violations,
        "warnings": warnings,
    }


def audit_hk_tile_config(
    bm: int,
    bn: int,
    bk: int,
    wm: int,
    wn: int,
    num_warps: int,
    elem_bytes: int,
    is_f32_acc: bool,
    alias_stage: bool,
    has_lut: bool,
    is_bf16: bool,
) -> dict[str, Any]:
    """Audit Honeykrisp AGX 0x6f tile config against 32 KiB TG-SRAM and spill invariants."""
    v_bm = _require_int(bm, "bm", min_value=1)
    v_bn = _require_int(bn, "bn", min_value=1)
    v_bk = _require_int(bk, "bk", min_value=1)
    v_wm = _require_int(wm, "wm", min_value=1)
    v_wn = _require_int(wn, "wn", min_value=1)
    v_warps = _require_int(num_warps, "num_warps", min_value=1)
    v_elem = _require_int(elem_bytes, "elem_bytes", min_value=1)
    if v_elem not in (1, 2, 4):
        raise ValueError(f"elem_bytes must be 1, 2, or 4, got {v_elem}")

    f32_acc = _require_bool(is_f32_acc, "is_f32_acc")
    want_alias = _require_bool(alias_stage, "alias_stage")
    lut = _require_bool(has_lut, "has_lut")
    bf16 = _require_bool(is_bf16, "is_bf16")

    violations: list[str] = []
    warnings: list[str] = []

    is_mul_mat_l = v_bm >= 128 and v_bn >= 128
    if bf16 and is_mul_mat_l:
        violations.append("BF16_MUL_MAT_L_FORBIDDEN: mul_mat_l spills AGX 0x6f GPRs on BF16")
    if bf16 and want_alias:
        violations.append(
            "BF16_STAGE_ALIAS_FORBIDDEN: COOPMAT_STAGE_ALIAS_BUF_A requires !defined(DATA_A_BF16)"
        )

    if v_wm >= 64 and v_wn >= 64 and v_warps <= 4:
        violations.append(
            "SPILLING_4WARP_64X64_TILE: 4-warp WM>=64, WN>=64 spills AGX 0x6f registers"
        )

    recommended_bk = v_bk
    bk_clamped_required = False
    if (f32_acc or lut) and v_bk > 32:
        bk_clamped_required = True
        recommended_bk = 32
        reason = "f32acc" if f32_acc else "LUT"
        if f32_acc and lut:
            reason = "f32acc+LUT"
        violations.append(f"BK_CLAMP_REQUIRED: {reason} requires BK=64 -> 32 clamp (got BK={v_bk})")

    if want_alias and f32_acc:
        warnings.append("alias_stage ignored for f32acc (COOPMAT_STAGE_ALIAS_BUF_A is f16acc-only)")
    if want_alias and v_elem != 2 and not bf16:
        warnings.append(f"alias_stage ignored for elem_bytes={v_elem} (requires FLOAT16)")

    effective_alias = want_alias and not f32_acc and not bf16 and v_elem == 2

    buf_a_base_bytes = v_bm * v_bk * v_elem
    buf_b_bytes = v_bk * v_bn * v_elem
    acc_bytes = 4 if f32_acc else v_elem
    stage_raw_bytes = v_warps * AGX_0X6F_TM * AGX_0X6F_TN * acc_bytes

    if effective_alias:
        buf_a_bytes = max(buf_a_base_bytes, stage_raw_bytes)
        stage_bytes = 0
    else:
        buf_a_bytes = buf_a_base_bytes
        stage_bytes = stage_raw_bytes

    total_shmem_bytes = buf_a_bytes + buf_b_bytes + stage_bytes
    if total_shmem_bytes > HK_TG_SRAM_LIMIT_BYTES:
        violations.append(
            f"SHMEM_EXCEEDS_32KIB: {total_shmem_bytes} B > {HK_TG_SRAM_LIMIT_BYTES} B"
        )

    if total_shmem_bytes <= HK_OCCUPANCY_2WG_BYTES:
        wgs_per_core_shmem = 2
    elif total_shmem_bytes <= HK_TG_SRAM_LIMIT_BYTES:
        wgs_per_core_shmem = 1
    else:
        wgs_per_core_shmem = 0

    is_preferred_l_tile = (
        v_bm == 128
        and v_bn == 128
        and v_bk == 64
        and v_wm == 32
        and v_wn == 32
        and v_warps == 16
        and v_elem == 2
        and not f32_acc
        and effective_alias
        and not lut
        and not bf16
    )

    ok = not violations
    return {
        "schema": SCHEMA,
        "ok": ok,
        "verdict": "PASS" if ok else "FAIL",
        "bm": v_bm,
        "bn": v_bn,
        "bk": v_bk,
        "recommended_bk": recommended_bk,
        "bk_clamped_required": bk_clamped_required,
        "wm": v_wm,
        "wn": v_wn,
        "num_warps": v_warps,
        "elem_bytes": v_elem,
        "is_f32_acc": f32_acc,
        "alias_stage_requested": want_alias,
        "alias_stage_effective": effective_alias,
        "has_lut": lut,
        "is_bf16": bf16,
        "is_preferred_l_tile": is_preferred_l_tile,
        "buf_a_bytes": buf_a_bytes,
        "buf_b_bytes": buf_b_bytes,
        "stage_raw_bytes": stage_raw_bytes,
        "stage_bytes": stage_bytes,
        "total_shmem_bytes": total_shmem_bytes,
        "shmem_limit_bytes": HK_TG_SRAM_LIMIT_BYTES,
        "wgs_per_core_shmem": wgs_per_core_shmem,
        "violations": violations,
        "warnings": warnings,
    }


def evaluate_upstream_cts_gate(
    cts_results: dict[str, Any],
    patch_stats: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate required dEQP-VK coopmat CTS buckets and zero-spill upstream MR gates."""
    if not isinstance(cts_results, dict):
        raise ValueError("cts_results must be a dict")
    if not isinstance(patch_stats, dict):
        raise ValueError("patch_stats must be a dict")

    _validate_json_value(cts_results, "cts_results")
    _validate_json_value(patch_stats, "patch_stats")

    missing_buckets: list[str] = []
    incomplete_buckets: list[str] = []
    failed_buckets: list[str] = []
    bucket_summary: dict[str, dict[str, int]] = {}

    total_passed = 0
    total_failed = 0
    total_skipped = 0
    spills_detected = 0

    for key in ("agx_register_spills", "register_spills"):
        if key in cts_results:
            spills_detected += _require_int(cts_results[key], f"cts_results.{key}", min_value=0)
        if key in patch_stats:
            spills_detected += _require_int(patch_stats[key], f"patch_stats.{key}", min_value=0)

    buckets_src = cts_results.get("buckets", cts_results)
    if not isinstance(buckets_src, dict):
        raise ValueError("cts_results.buckets must be a dict")

    for bucket in REQUIRED_CTS_BUCKETS:
        if bucket not in buckets_src:
            missing_buckets.append(bucket)
            continue
        entry = buckets_src[bucket]
        if not isinstance(entry, dict):
            raise ValueError(f"cts bucket '{bucket}' must be a dict")
        passed = _require_int(entry.get("passed"), f"{bucket}.passed", min_value=0)
        failed = _require_int(entry.get("failed"), f"{bucket}.failed", min_value=0)
        skipped = _require_int(entry.get("skipped", 0), f"{bucket}.skipped", min_value=0)
        spills = _require_int(entry.get("spills", 0), f"{bucket}.spills", min_value=0)

        total_passed += passed
        total_failed += failed
        total_skipped += skipped
        spills_detected += spills

        bucket_summary[bucket] = {
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "spills": spills,
        }
        if failed > 0:
            failed_buckets.append(bucket)
        elif passed == 0:
            incomplete_buckets.append(bucket)

    files_touched = _require_int(
        patch_stats.get("files_touched", 0), "patch_stats.files_touched", min_value=0
    )
    additions = _require_int(
        patch_stats.get("additions", 0), "patch_stats.additions", min_value=0
    )
    deletions = _require_int(
        patch_stats.get("deletions", 0), "patch_stats.deletions", min_value=0
    )

    if spills_detected > 0:
        verdict = "HOLD_SPILLS_DETECTED"
    elif failed_buckets:
        verdict = "HOLD_CTS_FAILURE"
    elif missing_buckets or incomplete_buckets or files_touched == 0:
        verdict = "HOLD_CTS_INCOMPLETE"
    else:
        verdict = "READY_FOR_UPSTREAM_MR"

    ready = verdict == "READY_FOR_UPSTREAM_MR"
    return {
        "schema": SCHEMA,
        "ok": ready,
        "verdict": verdict,
        "ready_for_upstream_mr": ready,
        "required_buckets": list(REQUIRED_CTS_BUCKETS),
        "missing_buckets": missing_buckets,
        "incomplete_buckets": incomplete_buckets,
        "failed_buckets": failed_buckets,
        "spills_detected": spills_detected,
        "total_passed": total_passed,
        "total_failed": total_failed,
        "total_skipped": total_skipped,
        "bucket_summary": bucket_summary,
        "patch_stats": {
            "files_touched": files_touched,
            "additions": additions,
            "deletions": deletions,
        },
    }


def audit_preview_icd_manifest(icd_json: dict[str, Any], prefix_path: str) -> dict[str, Any]:
    """Validate an isolated Mesa Honeykrisp preview ICD manifest and emit activation env."""
    if not isinstance(icd_json, dict):
        raise ValueError("icd_json must be a dict")
    _validate_json_value(icd_json, "icd_json")

    norm_prefix = _validate_manifest_path(
        prefix_path,
        "prefix_path",
        require_abs=True,
        reject_system=True,
        check_symlink_on_disk=True,
        min_components=2,
    )

    ffv = _reject_control_chars(icd_json.get("file_format_version"), "file_format_version")
    if not _SEMVER_RE.fullmatch(ffv):
        raise ValueError(f"file_format_version must match X.Y.Z, got {ffv!r}")

    icd_obj = icd_json.get("ICD")
    if not isinstance(icd_obj, dict):
        raise ValueError("icd_json.ICD must be a dict")

    raw_lib = _reject_control_chars(icd_obj.get("library_path"), "ICD.library_path")
    if not raw_lib or raw_lib != raw_lib.strip():
        raise ValueError("ICD.library_path must be a non-empty trimmed string")
    if "\\" in raw_lib:
        raise ValueError("ICD.library_path must use POSIX separators")
    if ".." in raw_lib.split("/"):
        raise ValueError("ICD.library_path contains disallowed '..' traversal")

    if raw_lib.startswith("/"):
        norm_lib = _validate_manifest_path(
            raw_lib,
            "ICD.library_path",
            require_abs=True,
            reject_system=True,
            check_symlink_on_disk=True,
            min_components=2,
        )
        if not (norm_lib == norm_prefix or norm_lib.startswith(norm_prefix + "/")):
            raise ValueError(
                f"ICD.library_path must reside inside isolated prefix {norm_prefix}, got {norm_lib}"
            )
    else:
        norm_lib = posixpath.normpath(raw_lib)
        if norm_lib in (".", "..") or norm_lib.startswith("../"):
            raise ValueError(f"ICD.library_path traversal rejected: {raw_lib!r}")
        joined_lib = posixpath.normpath(posixpath.join(norm_prefix, norm_lib))
        _validate_manifest_path(
            joined_lib,
            "ICD.library_path",
            require_abs=True,
            reject_system=True,
            check_symlink_on_disk=True,
            min_components=2,
        )

    api_version = _reject_control_chars(icd_obj.get("api_version"), "ICD.api_version")
    if not _API_VERSION_RE.fullmatch(api_version):
        raise ValueError(f"ICD.api_version must match X.Y or X.Y.Z, got {api_version!r}")

    icd_path = posixpath.normpath(
        posixpath.join(norm_prefix, "share/vulkan/icd.d/asahi_icd.aarch64.json")
    )
    activation_env = {
        "VK_DRIVER_FILES": icd_path,
        "HK_ENABLE_COOPMAT": "1",
    }

    return {
        "schema": SCHEMA,
        "ok": True,
        "verdict": "PASS",
        "prefix_path": norm_prefix,
        "file_format_version": ffv,
        "library_path": norm_lib,
        "api_version": api_version,
        "activation_env": activation_env,
        "violations": [],
    }


def inspect_rfc_patch_text(patch_text: str) -> dict[str, Any]:
    """Parse unified-diff text purely in Python to inspect Honeykrisp RFC patch coverage."""
    text = _reject_control_chars(patch_text, "patch_text", allow_newlines=True)

    per_file: dict[str, dict[str, Any]] = {}
    current_file: str | None = None
    in_hunk = False
    additions = 0
    deletions = 0
    new_files: list[str] = []

    saw_agx_ra = False
    saw_hk_pdev = False
    saw_hk_enable_coopmat = False
    saw_cmat_muladd_agx = False
    saw_hk_nir_lower = False
    saw_0x6f_pack = False
    saw_try_kill_guard = False

    for line in text.splitlines():
        m_diff = _DIFF_GIT_RE.match(line)
        if m_diff:
            target = _strip_git_prefix(m_diff.group(2))
            current_file = target
            in_hunk = False
            if target not in per_file:
                per_file[target] = {"additions": 0, "deletions": 0, "is_new_file": False}
            if target.endswith("agx_register_allocate.c"):
                saw_agx_ra = True
            if target.endswith("hk_physical_device.c"):
                saw_hk_pdev = True
            if target.endswith("hk_nir_lower_cooperative_matrix.c"):
                saw_hk_nir_lower = True
            if target.endswith("agx_pack.c"):
                saw_0x6f_pack = True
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
                saw_hk_enable_coopmat = True
            if "cmat_muladd_agx" in line:
                saw_cmat_muladd_agx = True
            if "BITSET_TEST_COUNT" in line and "dest_end" in line:
                saw_try_kill_guard = True
        elif line.startswith("-"):
            per_file[current_file]["deletions"] += 1
            deletions += 1

    files = sorted(per_file.keys())
    coverage = {
        "agx_register_allocate": saw_agx_ra,
        "hk_physical_device": saw_hk_pdev,
        "HK_ENABLE_COOPMAT": saw_hk_enable_coopmat,
        "cmat_muladd_agx": saw_cmat_muladd_agx,
        "hk_nir_lower_cooperative_matrix": saw_hk_nir_lower,
        "agx_pack_0x6f": saw_0x6f_pack,
        "try_kill_early_sources_guard": saw_try_kill_guard,
    }
    required_ok = bool(files) and saw_agx_ra and saw_hk_pdev and saw_hk_enable_coopmat

    return {
        "schema": SCHEMA,
        "ok": required_ok,
        "verdict": "PASS" if required_ok else "INCOMPLETE",
        "files_touched": len(files),
        "additions": additions,
        "deletions": deletions,
        "new_files": sorted(new_files),
        "files": files,
        "per_file": per_file,
        "coverage": coverage,
    }


def _validate_safe_arg(value: str, name: str) -> str:
    text = _reject_control_chars(value, name)
    if not text or text != text.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string")
    if _SHELL_META_RE.search(text):
        raise ValueError(f"{name} contains disallowed shell metacharacter")
    return text


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_live_icd(
    vk_driver_files: str | None = None,
    prefix_path: str | None = None,
) -> dict[str, Any]:
    """Inspect a live VK_DRIVER_FILES ICD manifest and its library on disk."""
    raw_icd = vk_driver_files if vk_driver_files is not None else os.environ.get("VK_DRIVER_FILES", "")
    if raw_icd is None:
        raw_icd = ""
    raw_icd = _reject_control_chars(raw_icd, "vk_driver_files")
    hk_enable = os.environ.get("HK_ENABLE_COOPMAT", "")
    vulkaninfo_bin = shutil.which("vulkaninfo")

    if not raw_icd.strip():
        return {
            "schema": SCHEMA,
            "ok": False,
            "verdict": "ICD_NOT_CONFIGURED",
            "icd_path": None,
            "library_path": None,
            "library_exists": False,
            "hk_enable_coopmat": hk_enable,
            "vulkaninfo_available": vulkaninfo_bin is not None,
            "violations": ["VK_DRIVER_FILES is not set"],
        }

    safe_icd = _validate_safe_arg(raw_icd, "vk_driver_files")
    if ".." in safe_icd.split("/"):
        raise ValueError("vk_driver_files contains disallowed '..' traversal")

    icd_file = Path(safe_icd)
    if not icd_file.is_file():
        return {
            "schema": SCHEMA,
            "ok": False,
            "verdict": "ICD_MANIFEST_MISSING",
            "icd_path": safe_icd,
            "library_path": None,
            "library_exists": False,
            "hk_enable_coopmat": hk_enable,
            "vulkaninfo_available": vulkaninfo_bin is not None,
            "violations": [f"ICD manifest does not exist: {safe_icd}"],
        }

    manifest = _read_json_object(safe_icd, "vk_driver_files")
    if prefix_path is not None:
        safe_prefix = _validate_safe_arg(prefix_path, "prefix_path")
        audit = audit_preview_icd_manifest(manifest, safe_prefix)
        lib_raw = audit["library_path"]
        lib_file = Path(lib_raw) if lib_raw.startswith("/") else (icd_file.parent / lib_raw)
        lib_exists = lib_file.is_file()
        violations = [] if lib_exists else [f"ICD library missing on disk: {lib_file}"]
        ok = bool(audit["ok"]) and lib_exists
        return {
            "schema": SCHEMA,
            "ok": ok,
            "verdict": "PASS" if ok else "ICD_LIBRARY_MISSING",
            "icd_path": safe_icd,
            "prefix_path": audit["prefix_path"],
            "file_format_version": audit["file_format_version"],
            "api_version": audit["api_version"],
            "library_path": str(lib_file),
            "library_exists": lib_exists,
            "icd_sha256": _sha256_bytes(icd_file.read_bytes()),
            "hk_enable_coopmat": hk_enable,
            "vulkaninfo_available": vulkaninfo_bin is not None,
            "activation_env": {
                "VK_DRIVER_FILES": safe_icd,
                "HK_ENABLE_COOPMAT": "1",
            },
            "violations": violations,
        }

    ffv = _reject_control_chars(manifest.get("file_format_version"), "file_format_version")
    if not _SEMVER_RE.fullmatch(ffv):
        raise ValueError(f"file_format_version must match X.Y.Z, got {ffv!r}")
    icd_obj = manifest.get("ICD")
    if not isinstance(icd_obj, dict):
        raise ValueError("icd_json.ICD must be a dict")
    raw_lib = _validate_safe_arg(icd_obj.get("library_path"), "ICD.library_path")
    if ".." in raw_lib.split("/"):
        raise ValueError("ICD.library_path contains disallowed '..' traversal")
    api_version = _reject_control_chars(icd_obj.get("api_version"), "ICD.api_version")
    if not _API_VERSION_RE.fullmatch(api_version):
        raise ValueError(f"ICD.api_version must match X.Y or X.Y.Z, got {api_version!r}")

    lib_file = Path(raw_lib) if raw_lib.startswith("/") else (icd_file.parent / raw_lib)
    lib_exists = lib_file.is_file()
    violations = [] if lib_exists else [f"ICD library missing on disk: {lib_file}"]
    return {
        "schema": SCHEMA,
        "ok": lib_exists,
        "verdict": "PASS" if lib_exists else "ICD_LIBRARY_MISSING",
        "icd_path": safe_icd,
        "file_format_version": ffv,
        "api_version": api_version,
        "library_path": str(lib_file),
        "library_exists": lib_exists,
        "icd_sha256": _sha256_bytes(icd_file.read_bytes()),
        "hk_enable_coopmat": hk_enable,
        "vulkaninfo_available": vulkaninfo_bin is not None,
        "activation_env": {
            "VK_DRIVER_FILES": safe_icd,
            "HK_ENABLE_COOPMAT": "1",
        },
        "violations": violations,
    }


def _resolve_exec(name_or_path: str) -> str | None:
    safe = _validate_safe_arg(name_or_path, "deqp_bin")
    if "/" in safe:
        p = Path(safe)
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
        return None
    return shutil.which(safe)


def _parse_deqp_totals(output_text: str) -> dict[str, int]:
    passed = 0
    failed = 0
    not_supported = 0
    warnings = 0
    m = _DEQP_PASSED_RE.search(output_text)
    if m:
        passed = int(m.group(1))
    m = _DEQP_FAILED_RE.search(output_text)
    if m:
        failed = int(m.group(1))
    m = _DEQP_NOT_SUPP_RE.search(output_text)
    if m:
        not_supported = int(m.group(1))
    m = _DEQP_WARN_RE.search(output_text)
    if m:
        warnings = int(m.group(1))
    return {
        "passed": passed,
        "failed": failed,
        "not_supported": not_supported,
        "warnings": warnings,
    }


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

    if resolved_deqp is None:
        return {
            "schema": SCHEMA,
            "ok": False,
            "verdict": "CTS_RUNNER_ABSENT",
            "shell": False,
            "deqp_bin": target_deqp,
            "resolved_deqp_bin": None,
            "cts_case": safe_case,
            "argv": argv,
            "icd_check": icd_status,
            "exit_code": None,
            "wall_time_sec": 0.0,
            "totals": {"passed": 0, "failed": 0, "not_supported": 0, "warnings": 0},
            "stdout_sha256": None,
            "reason": f"dEQP-VK runner not found or not executable: {target_deqp}",
        }

    if not icd_status["ok"]:
        return {
            "schema": SCHEMA,
            "ok": False,
            "verdict": icd_status["verdict"],
            "shell": False,
            "deqp_bin": target_deqp,
            "resolved_deqp_bin": resolved_deqp,
            "cts_case": safe_case,
            "argv": argv,
            "icd_check": icd_status,
            "exit_code": None,
            "wall_time_sec": 0.0,
            "totals": {"passed": 0, "failed": 0, "not_supported": 0, "warnings": 0},
            "stdout_sha256": None,
            "reason": "; ".join(icd_status.get("violations", [])),
        }

    env = dict(os.environ)
    env["VK_DRIVER_FILES"] = icd_status["icd_path"]
    env["HK_ENABLE_COOPMAT"] = "1"

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_val,
            env=env,
        )
    except subprocess.TimeoutExpired:
        elapsed = round(time.monotonic() - t0, 6)
        return {
            "schema": SCHEMA,
            "ok": False,
            "verdict": "CTS_TIMEOUT",
            "shell": False,
            "deqp_bin": target_deqp,
            "resolved_deqp_bin": resolved_deqp,
            "cts_case": safe_case,
            "argv": argv,
            "icd_check": icd_status,
            "exit_code": None,
            "wall_time_sec": elapsed,
            "totals": {"passed": 0, "failed": 0, "not_supported": 0, "warnings": 0},
            "stdout_sha256": None,
            "reason": f"dEQP-VK timed out after {timeout_val}s",
        }

    elapsed = round(time.monotonic() - t0, 6)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    totals = _parse_deqp_totals(combined)
    stdout_sha256 = _sha256_bytes((proc.stdout or "").encode("utf-8", errors="replace"))

    if proc.returncode != 0 or totals["failed"] > 0:
        verdict = "HOLD_CTS_FAILURE"
        ok = False
    elif totals["passed"] == 0:
        verdict = "HOLD_CTS_INCOMPLETE"
        ok = False
    else:
        verdict = "PASS"
        ok = True

    return {
        "schema": SCHEMA,
        "ok": ok,
        "verdict": verdict,
        "shell": False,
        "deqp_bin": target_deqp,
        "resolved_deqp_bin": resolved_deqp,
        "cts_case": safe_case,
        "argv": argv,
        "icd_check": icd_status,
        "exit_code": proc.returncode,
        "wall_time_sec": elapsed,
        "totals": totals,
        "stdout_sha256": stdout_sha256,
        "stdout_tail": (proc.stdout or "")[-2000:],
        "stderr_tail": (proc.stderr or "")[-2000:],
        "reason": None if ok else f"exit_code={proc.returncode} passed={totals['passed']} failed={totals['failed']}",
    }


def _read_text_file(path_str: str, name: str) -> str:
    _reject_control_chars(path_str, name)
    p = Path(path_str)
    if p.is_symlink():
        raise ValueError(f"{name} must not be a symlink: {path_str}")
    return p.read_text(encoding="utf-8")


def _read_json_object(path_str: str, name: str) -> dict[str, Any]:
    raw = _read_text_file(path_str, name)
    obj = _strict_json_loads(raw, name)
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
    for opt in (
        "--d-reg", "--d-count",
        "--a-reg", "--a-count",
        "--b-reg", "--b-count",
        "--c-reg", "--c-count",
    ):
        p_reg.add_argument(opt, required=True)
    p_reg.add_argument("--c-killed", action="store_true")
    p_reg.add_argument("--f32-acc", action="store_true")
    p_reg.add_argument("--json", action="store_true")

    p_tile = sub.add_parser("tile", help="Audit Honeykrisp tile shared memory and spill guards.")
    for opt in ("--bm", "--bn", "--bk", "--wm", "--wn", "--num-warps"):
        p_tile.add_argument(opt, required=True)
    p_tile.add_argument("--elem-bytes", default="2")
    p_tile.add_argument("--f32-acc", action="store_true")
    p_tile.add_argument("--alias-stage", action="store_true")
    p_tile.add_argument("--has-lut", action="store_true")
    p_tile.add_argument("--bf16", action="store_true")
    p_tile.add_argument("--json", action="store_true")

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
    p_probe.add_argument("--check-icd", action="store_true", help="Inspect VK_DRIVER_FILES manifest on disk.")
    p_probe.add_argument("--run-cts", action="store_true", help="Execute dEQP-VK cooperative_matrix CTS.")
    p_probe.add_argument("--vk-driver-files", default=None, help="Explicit path to Vulkan ICD JSON manifest.")
    p_probe.add_argument("--prefix", default=None, help="Optional isolated Mesa prefix for manifest validation.")
    p_probe.add_argument("--deqp-bin", default=None, help="Path or name of deqp-vk binary.")
    p_probe.add_argument("--cts-case", default="dEQP-VK.compute.cooperative_matrix.*")
    p_probe.add_argument("--timeout-sec", type=float, default=120.0)
    p_probe.add_argument("--json", action="store_true")

    return parser


def _format_summary(command: str, result: dict[str, Any]) -> str:
    verdict = result.get("verdict", "UNKNOWN")
    if command == "regalloc":
        return f"regalloc: {verdict} violations={len(result['violations'])} in_place_c={result['in_place_c']}"
    if command == "tile":
        return (
            f"tile: {verdict} shmem={result['total_shmem_bytes']}/{result['shmem_limit_bytes']}B "
            f"recommended_bk={result['recommended_bk']} violations={len(result['violations'])}"
        )
    if command == "cts":
        return (
            f"cts: {verdict} passed={result['total_passed']} failed={result['total_failed']} "
            f"spills={result['spills_detected']} missing={len(result['missing_buckets'])}"
        )
    if command == "icd":
        return (
            f"icd: {verdict} VK_DRIVER_FILES={result['activation_env']['VK_DRIVER_FILES']} "
            f"HK_ENABLE_COOPMAT={result['activation_env']['HK_ENABLE_COOPMAT']}"
        )
    if command == "patch":
        return (
            f"patch: {verdict} files={result['files_touched']} "
            f"+{result['additions']}/-{result['deletions']}"
        )
    if command == "probe":
        return f"probe: {verdict} ok={result.get('ok')}"
    return f"{command}: {verdict}"


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    known_cmds = {"regalloc", "tile", "cts", "icd", "patch", "probe", "-h", "--help"}
    if raw_argv and raw_argv[0] not in known_cmds and (
        "--check-icd" in raw_argv or "--run-cts" in raw_argv
    ):
        raw_argv = ["probe", *raw_argv]
    parser = _build_parser()
    try:
        args = parser.parse_args(raw_argv)
        cmd = args.command
        if cmd == "regalloc":
            result = validate_agx_0x6f_regalloc(
                d_reg=_parse_cli_int(args.d_reg, "d_reg"),
                d_count=_parse_cli_int(args.d_count, "d_count"),
                a_reg=_parse_cli_int(args.a_reg, "a_reg"),
                a_count=_parse_cli_int(args.a_count, "a_count"),
                b_reg=_parse_cli_int(args.b_reg, "b_reg"),
                b_count=_parse_cli_int(args.b_count, "b_count"),
                c_reg=_parse_cli_int(args.c_reg, "c_reg"),
                c_count=_parse_cli_int(args.c_count, "c_count"),
                c_killed=bool(args.c_killed),
                is_f32_acc=bool(args.f32_acc),
            )
        elif cmd == "tile":
            result = audit_hk_tile_config(
                bm=_parse_cli_int(args.bm, "bm"),
                bn=_parse_cli_int(args.bn, "bn"),
                bk=_parse_cli_int(args.bk, "bk"),
                wm=_parse_cli_int(args.wm, "wm"),
                wn=_parse_cli_int(args.wn, "wn"),
                num_warps=_parse_cli_int(args.num_warps, "num_warps"),
                elem_bytes=_parse_cli_int(args.elem_bytes, "elem_bytes"),
                is_f32_acc=bool(args.f32_acc),
                alias_stage=bool(args.alias_stage),
                has_lut=bool(args.has_lut),
                is_bf16=bool(args.bf16),
            )
        elif cmd == "cts":
            cts_data = _read_json_object(args.cts_json, "cts_json")
            if args.patch_stats_json:
                patch_stats = _read_json_object(args.patch_stats_json, "patch_stats_json")
            elif args.patch:
                info = inspect_rfc_patch_text(_read_text_file(args.patch, "patch"))
                patch_stats = {
                    "files_touched": info["files_touched"],
                    "additions": info["additions"],
                    "deletions": info["deletions"],
                }
            else:
                raise ValueError("cts requires either --patch-stats-json or --patch")
            result = evaluate_upstream_cts_gate(cts_data, patch_stats)
        elif cmd == "icd":
            manifest = _read_json_object(args.manifest, "manifest")
            result = audit_preview_icd_manifest(manifest, args.prefix)
        elif cmd == "patch":
            patch_text = _read_text_file(args.patch_file, "patch_file")
            result = inspect_rfc_patch_text(patch_text)
        elif cmd == "probe":
            if args.run_cts:
                result = run_live_cts_probe(
                    deqp_bin=args.deqp_bin,
                    vk_driver_files=args.vk_driver_files,
                    prefix_path=args.prefix,
                    cts_case=args.cts_case,
                    timeout_sec=args.timeout_sec,
                )
            elif args.check_icd:
                result = check_live_icd(
                    vk_driver_files=args.vk_driver_files,
                    prefix_path=args.prefix,
                )
            else:
                raise ValueError("probe requires --check-icd and/or --run-cts")
        else:
            raise ValueError(f"unknown command: {cmd}")

        if args.json:
            print(_dump_json(result))
        else:
            print(_format_summary(cmd, result))
        return 0 if result.get("ok") else 1
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        msg = " ".join(str(exc).splitlines()).strip() or type(exc).__name__
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
