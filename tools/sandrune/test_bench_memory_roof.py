#!/usr/bin/env python3
"""Unit and negative-mutation tests for bench_memory_roof.py and vk_roof_probe.cpp."""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import bench_memory_roof as bmr  # noqa: E402


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def check_close(a: float, b: float, tol: float, label: str) -> None:
    if abs(a - b) > tol:
        fail(f"{label}: expected {b} +/- {tol}, got {a}")


def expect_raises(fn: Callable[[], Any], label: str) -> None:
    try:
        fn()
    except Exception:
        return
    fail(f"Expected exception for negative case {label!r}, but succeeded")


def make_valid_receipt() -> dict[str, Any]:
    stream_read_gbs = 32.0
    stream_copy_gbs = 28.0
    strided_modes = {
        "sb8_144b": {
            "block_bytes": 144,
            "num_rows": 4096,
            "blocks_per_row": 113,
            "logical_bytes": 66650112,
            "median_us": 2200.0,
            "iqr_us": 18.0,
            "p95_us": 2240.0,
            "effective_gbs": 30.295505,
            "layout_efficiency_pct": 94.6735,
        },
        "aos_18b": {
            "block_bytes": 18,
            "num_rows": 4096,
            "blocks_per_row": 910,
            "logical_bytes": 67092480,
            "median_us": 3800.0,
            "iqr_us": 42.0,
            "p95_us": 3910.0,
            "effective_gbs": 17.655916,
            "layout_efficiency_pct": 55.1747,
        },
        "aos_34b": {
            "block_bytes": 34,
            "num_rows": 4096,
            "blocks_per_row": 481,
            "logical_bytes": 66985984,
            "median_us": 3500.0,
            "iqr_us": 31.0,
            "p95_us": 3580.0,
            "effective_gbs": 19.138853,
            "layout_efficiency_pct": 59.8089,
        },
        "aos_144b": {
            "block_bytes": 144,
            "num_rows": 4096,
            "blocks_per_row": 113,
            "logical_bytes": 66650112,
            "median_us": 2900.0,
            "iqr_us": 25.0,
            "p95_us": 2960.0,
            "effective_gbs": 22.982797,
            "layout_efficiency_pct": 71.8212,
        },
    }
    fma_sweep = []
    for fpb in bmr.FMA_SWEEP_POINTS:
        bytes_sz = 67108864
        flops = bytes_sz * fpb
        gflops = min(400.0, stream_read_gbs * fpb * 0.92)
        med_us = (flops / gflops) / 1000.0
        gbs = (bytes_sz / med_us) / 1000.0
        fma_sweep.append({
            "flops_per_byte": fpb,
            "bytes": bytes_sz,
            "flops": flops,
            "median_us": med_us,
            "iqr_us": 10.0,
            "p95_us": med_us * 1.03,
            "achieved_gbs": gbs,
            "achieved_gflops": gflops,
        })
    peak_gflops = max(x["achieved_gflops"] for x in fma_sweep)
    return {
        "schema_version": bmr.SCHEMA_VERSION,
        "units": "GB/s (1e9 B/s), GFLOP/s (1e9 FLOP/s), FLOP/B",
        "device": {
            "index": 0,
            "name": "Synthetic Test GPU",
            "vendor_id": 0x8086,
            "vendor": "intel",
            "device_id": 1234,
            "device_type": "integrated_gpu",
            "api_version": "1.3.275",
            "driver_version": "24.2.8",
            "driver_name": "Intel open-source Mesa driver",
            "driver_info": "Mesa 24.2.8",
            "device_uuid": "00112233445566778899aabbccddeeff",
            "timing_source": "gpu_timestamp",
            "timestamp_period_ns": 83.333333,
            "timestamp_valid_bits": 36,
            "device_local_total_bytes": 8589934592,
            "device_local_available_bytes": 6442450944,
            "memory_budget_supported": True,
        },
        "config": {
            "size_mib": 64,
            "size_bytes": 67108864,
            "reps": 11,
            "warmup": 3,
            "iters": 3,
            "alloc_limit_bytes": 5153960755,
            "requested_device_bytes": 138412032,
        },
        "checksums": {
            "fill_entropy": 111111,
            "stream_read_uvec4": 222222,
            "stream_copy_uvec4": 333333,
            "strided_qblock_read": 444444,
            "fma_intensity_sweep": 555555,
        },
        "stream_read_uvec4": {
            "bytes": 67108864,
            "median_us": 2097.152,
            "iqr_us": 15.2,
            "p95_us": 2130.0,
            "gbs": stream_read_gbs,
        },
        "stream_copy_uvec4": {
            "bytes": 134217728,
            "median_us": 4793.490,
            "iqr_us": 25.0,
            "p95_us": 4860.0,
            "gbs": stream_copy_gbs,
        },
        "stream_read_gbs": stream_read_gbs,
        "stream_copy_gbs": stream_copy_gbs,
        "strided_modes": strided_modes,
        "layout_efficiency_pct": {k: v["layout_efficiency_pct"] for k, v in strided_modes.items()},
        "sb8_vs_aos18_ratio": strided_modes["sb8_144b"]["effective_gbs"] / strided_modes["aos_18b"]["effective_gbs"],
        "sb8_vs_aos34_ratio": strided_modes["sb8_144b"]["effective_gbs"] / strided_modes["aos_34b"]["effective_gbs"],
        "fma_sweep": fma_sweep,
        "peak_fp32_gflops": peak_gflops,
        "ridge_flop_per_byte": peak_gflops / stream_read_gbs,
    }


def test_zero_bare_asserts_and_clean_paths() -> None:
    bmr_path = THIS_DIR / "bench_memory_roof.py"
    cpp_path = THIS_DIR / "vk_roof_probe.cpp"
    bmr_text = bmr_path.read_text(encoding="utf-8")
    cpp_text = cpp_path.read_text(encoding="utf-8")
    tree = ast.parse(bmr_text, filename=str(bmr_path))
    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    check(len(asserts) == 0, f"Found disallowed ast.Assert in bench_memory_roof.py: lines {[a.lineno for a in asserts]}")

    for fname, content in (("bench_memory_roof.py", bmr_text), ("vk_roof_probe.cpp", cpp_text)):
        for idx, ch in enumerate(content):
            check(ord(ch) < 128, f"Non-ASCII char {ord(ch)} in {fname} at offset {idx}")
        leak_m = re.search(r"(?:/home/|/Users/|/tmp/|\.cache/)", content)
        check(leak_m is None, f"Hardcoded host/tmp path leaked in {fname}: {leak_m.group(0) if leak_m else ''}")


def test_resolve_spirv_tool_precedence() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        override_dir = root / "override"
        path_dir = root / "pathbin"
        override_dir.mkdir()
        path_dir.mkdir()
        tool_ovr = override_dir / "dummy_spv_tool"
        tool_path = path_dir / "dummy_spv_tool"
        tool_ovr.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
        tool_path.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
        os.chmod(tool_ovr, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        os.chmod(tool_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)

        old_ovr = os.environ.get("SANDRUNE_SPIRV_BIN_DIR")
        old_path = os.environ.get("PATH", "")
        try:
            os.environ["PATH"] = f"{path_dir}:{old_path}"
            os.environ["SANDRUNE_SPIRV_BIN_DIR"] = str(override_dir)
            check(bmr.resolve_spirv_tool("dummy_spv_tool") == tool_ovr, "SANDRUNE_SPIRV_BIN_DIR should win over PATH")

            os.environ["SANDRUNE_SPIRV_BIN_DIR"] = str(root / "nonexistent")
            check(bmr.resolve_spirv_tool("dummy_spv_tool") == tool_path, "PATH should win when override absent")

            os.environ["PATH"] = str(root / "empty_path")
            expect_raises(lambda: bmr.resolve_spirv_tool("definitely_missing_spirv_tool"), "missing spirv tool")
        finally:
            if old_ovr is None:
                os.environ.pop("SANDRUNE_SPIRV_BIN_DIR", None)
            else:
                os.environ["SANDRUNE_SPIRV_BIN_DIR"] = old_ovr
            os.environ["PATH"] = old_path


def test_receipt_validation_and_negative_mutations() -> None:
    valid = make_valid_receipt()
    validated = bmr.validate_silicon_roof_receipt(valid)
    check(validated["schema_version"] == bmr.SCHEMA_VERSION, "Valid schema preserved")
    dumped = bmr.canonical_json_dumps(validated)
    check('"schema_version": "sandrunes.silicon_roof.v1"' in dumped, "canonical JSON roundtrip")

    def mutate(fn: Callable[[dict[str, Any]], None], label: str) -> None:
        m = copy.deepcopy(valid)
        fn(m)
        expect_raises(lambda: bmr.validate_silicon_roof_receipt(m), label)

    mutate(lambda m: m.__setitem__("stream_read_gbs", float("nan")), "nan stream_read_gbs")
    mutate(lambda m: m.__setitem__("stream_copy_gbs", float("inf")), "inf stream_copy_gbs")
    mutate(lambda m: m.__setitem__("schema_version", "wrong.v0"), "bad schema_version")
    mutate(lambda m: m["device"].__setitem__("device_uuid", ""), "empty device_uuid")
    mutate(lambda m: m["device"].__setitem__("index", True), "bool as device.index")
    mutate(lambda m: m.__setitem__("stream_read_gbs", True), "bool as stream_read_gbs")
    mutate(lambda m: m["strided_modes"].pop("aos_18b"), "missing strided_modes.aos_18b")
    mutate(lambda m: m["layout_efficiency_pct"].__setitem__("sb8_144b", 12.0), "mismatched layout_efficiency_pct")
    mutate(lambda m: m["fma_sweep"].pop(), "missing fma_sweep point")
    mutate(lambda m: m["fma_sweep"][0].__setitem__("flops_per_byte", 3), "invalid fma_sweep intensity")
    mutate(lambda m: m["stream_read_uvec4"].__setitem__("p95_us", 100.0), "p95_us < median_us")
    mutate(lambda m: m["stream_read_uvec4"].__setitem__("iqr_us", -0.1), "negative iqr_us")
    mutate(lambda m: m.__setitem__("stream_read_gbs", 0.0) or m["stream_read_uvec4"].__setitem__("gbs", 0.0), "zero gbs")
    mutate(lambda m: m["checksums"].__setitem__("stream_read_uvec4", 0), "zero checksum")
    mutate(lambda m: m["device"].__setitem__("timing_source", "bogus"), "invalid timing_source")


def test_physics_saturation_calibration() -> None:
    # Demonstrates spec vs empirical distinction: 30 GB/s on an empirical 32 GB/s DRAM roof
    # is 93.75% true silicon saturation even though datasheet spec is 46.9 GB/s (63.97%).
    cal = bmr.compute_physics_saturation(30.0, 32.0, 46.9)
    check_close(cal["pct_of_empirical_roof"], 93.75, 1e-6, "pct_of_empirical_roof")
    check_close(cal["pct_of_spec_bw"], 100.0 * 30.0 / 46.9, 1e-6, "pct_of_spec_bw")
    check_close(cal["roof_to_spec_ratio_pct"], 100.0 * 32.0 / 46.9, 1e-6, "roof_to_spec_ratio_pct")
    check(cal["saturation_band"] == "near_roof", f"Unexpected band: {cal['saturation_band']}")
    check(not cal["exceeds_empirical_roof"], "30 <= 32 should not exceed roof")

    check(bmr.compute_physics_saturation(31.0, 32.0)["saturation_band"] == "silicon_saturated", "96.875% saturated band")
    check(bmr.compute_physics_saturation(22.0, 32.0)["saturation_band"] == "memory_or_layout_gap", "68.75% gap band")
    check(bmr.compute_physics_saturation(12.0, 32.0)["saturation_band"] == "severe_bottleneck", "37.5% severe band")
    over = bmr.compute_physics_saturation(34.0, 32.0)
    check(over["saturation_band"] == "cache_resident_or_overcounted", "106.25% cache-resident band")
    check(over["exceeds_empirical_roof"] is True, "34 > 32 exceeds_empirical_roof")

    no_spec = bmr.compute_physics_saturation(20.0, 32.0)
    check(no_spec["spec_gbs"] is None and no_spec["pct_of_spec_bw"] is None, "None spec preserves null fields")

    self_roof = bmr.compute_physics_saturation(22.717749, 22.717749, 46.9)
    check(self_roof["exceeds_empirical_roof"] is False, "Equal measured and roof must not set exceeds_empirical_roof")
    check_close(self_roof["pct_of_empirical_roof"], 100.0, 1e-12, "Equal measured and roof pct")

    expect_raises(lambda: bmr.compute_physics_saturation(0.0, 32.0), "measured_gbs == 0")
    expect_raises(lambda: bmr.compute_physics_saturation(10.0, -1.0), "stream_read_gbs < 0")
    expect_raises(lambda: bmr.compute_physics_saturation(10.0, 32.0, float("nan")), "spec_gbs NaN")
    expect_raises(lambda: bmr.compute_physics_saturation(True, 32.0), "bool measured_gbs")


def test_fake_probe_cli_e2e() -> None:
    receipt = make_valid_receipt()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        spv_dir = root / "spv"
        spv_dir.mkdir()
        for name in bmr.SHADER_NAMES:
            (spv_dir / f"{name}.spv").write_bytes(b"\x03\x02\x23\x07")
        fake_probe = root / "fake_probe.py"
        receipt_json = json.dumps(receipt, allow_nan=False)
        fake_probe.write_text(
            f"#!/usr/bin/env python3\nimport sys\nprint({receipt_json!r})\n",
            encoding="ascii",
        )
        os.chmod(fake_probe, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)

        out_file = root / "out_receipt.json"
        res = subprocess.run(
            [
                sys.executable,
                str(THIS_DIR / "bench_memory_roof.py"),
                "run",
                "--probe-bin",
                "./fake_probe.py",
                "--spv-dir",
                "./spv",
                "--spec-gbs",
                "46.9",
                "--measured-gbs",
                "30.2",
                "--out",
                str(out_file),
            ],
            cwd=root,
            text=True,
            capture_output=True,
        )
        check(res.returncode == 0, f"bench_memory_roof.py run failed: {res.stdout}\n{res.stderr}")
        parsed = json.loads(out_file.read_text(encoding="utf-8"))
        bmr.validate_silicon_roof_receipt(parsed)
        check("calibration" in parsed, "Expected calibration block when spec_gbs provided")
        check_close(
            parsed["calibration"]["target_workload"]["pct_of_empirical_roof"],
            100.0 * 30.2 / 32.0,
            1e-5,
            "CLI target calibration",
        )

        cal_res = subprocess.run(
            [
                sys.executable,
                str(THIS_DIR / "bench_memory_roof.py"),
                "calibrate",
                "--receipt",
                str(out_file),
                "--measured-gbs",
                "30.2",
                "--spec-gbs",
                "46.9",
            ],
            text=True,
            capture_output=True,
        )
        check(cal_res.returncode == 0, f"bench_memory_roof.py calibrate failed: {cal_res.stderr}")
        cal_json = json.loads(cal_res.stdout)
        check(cal_json["saturation_band"] == "near_roof", "CLI calibrate band mismatch")

        bad_receipt = root / "bad_nan.json"
        bad_receipt.write_text(out_file.read_text(encoding="utf-8").replace("32.0", "NaN", 1), encoding="utf-8")
        bad_res = subprocess.run(
            [
                sys.executable,
                str(THIS_DIR / "bench_memory_roof.py"),
                "calibrate",
                "--receipt",
                str(bad_receipt),
                "--measured-gbs",
                "30.2",
            ],
            text=True,
            capture_output=True,
        )
        check(bad_res.returncode != 0, "Expected non-zero exit when receipt contains NaN")


def test_real_cpp_and_shader_compile() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if shutil.which("g++"):
            out_bin = bmr.compile_probe_binary(THIS_DIR / "vk_roof_probe.cpp", root / "vk_roof_probe")
            help_res = subprocess.run([str(out_bin), "--bad-flag"], text=True, capture_output=True)
            check(help_res.returncode != 0 and "Unknown argument" in help_res.stderr, "Probe CLI flag error check failed")

        try:
            _ = bmr.resolve_spirv_tool("glslc")
        except RuntimeError:
            return
        spvs = bmr.compile_shaders(root / "spv", validate_spirv=False)
        check(set(spvs.keys()) == set(bmr.SHADER_NAMES), f"Compiled shaders mismatch: {sorted(spvs.keys())}")
        for name, p in spvs.items():
            raw = p.read_bytes()
            check(len(raw) >= 16 and raw[:4] == b"\x03\x02\x23\x07", f"Invalid SPIR-V magic in {name}.spv")


def main() -> int:
    tests = [
        test_zero_bare_asserts_and_clean_paths,
        test_resolve_spirv_tool_precedence,
        test_receipt_validation_and_negative_mutations,
        test_physics_saturation_calibration,
        test_fake_probe_cli_e2e,
        test_real_cpp_and_shader_compile,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"test_bench_memory_roof: ALL {len(tests)} SUITES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
