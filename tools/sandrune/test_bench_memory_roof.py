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
import unittest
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
    from datetime import datetime, timezone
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
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cache_assisted": False,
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

    for fname, content in (
        ("bench_memory_roof.py", bmr_text),
        ("vk_roof_probe.cpp", cpp_text),
        ("test_bench_memory_roof.py", (THIS_DIR / "test_bench_memory_roof.py").read_text(encoding="utf-8")),
    ):
        for idx, ch in enumerate(content):
            check(ord(ch) < 128, f"Non-ASCII char {ord(ch)} in {fname} at offset {idx}")
        if fname != "test_bench_memory_roof.py":
            leak_m = re.search(r"(?:/home/|/Users/|(?<!/data/local)/tmp/|\.cache/)", content)
            check(leak_m is None, f"Hardcoded host/tmp path leaked in {fname}: {leak_m.group(0) if leak_m else ''}")
        else:
            # Verify test file also has no host/tmp path leaks.
            leak_m = re.search(r"(?:/home/|/Users/|(?<!/data/local)/tmp/|\.cache/)", content.split("def test_zero_bare_asserts_and_clean_paths")[0] + content.split("def test_resolve_spirv_tool_precedence")[1])
            check(leak_m is None, f"Hardcoded host/tmp path leaked in {fname}: {leak_m.group(0) if leak_m else ''}")


def test_resolve_spirv_tool_precedence() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        override_dir = root / "override"
        path_dir = root / "pathbin"
        override_dir.mkdir()
        path_dir.mkdir()
        if sys.platform == "win32":
            tool_ovr = override_dir / "dummy_spv_tool.exe"
            tool_path = path_dir / "dummy_spv_tool.exe"
            tool_ovr.write_bytes(b"MZ")
            tool_path.write_bytes(b"MZ")
        else:
            tool_ovr = override_dir / "dummy_spv_tool"
            tool_path = path_dir / "dummy_spv_tool"
            tool_ovr.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
            tool_path.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
            os.chmod(tool_ovr, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
            os.chmod(tool_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)

        old_ovr = os.environ.get("SANDRUNE_SPIRV_BIN_DIR")
        old_path = os.environ.get("PATH", "")
        try:
            os.environ["PATH"] = f"{path_dir}{os.pathsep}{old_path}" if old_path else str(path_dir)
            os.environ["SANDRUNE_SPIRV_BIN_DIR"] = str(override_dir)
            check(
                bmr.resolve_spirv_tool("dummy_spv_tool").resolve() == tool_ovr.resolve(),
                "SANDRUNE_SPIRV_BIN_DIR should win over PATH",
            )

            os.environ["SANDRUNE_SPIRV_BIN_DIR"] = str(root / "nonexistent")
            check(
                bmr.resolve_spirv_tool("dummy_spv_tool").resolve() == tool_path.resolve(),
                "PATH should win when override absent",
            )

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
    mutate(lambda m: m["device"].__setitem__("vendor_id", -1), "negative vendor_id")
    mutate(lambda m: m["device"].__setitem__("device_id", -1), "negative device_id")
    mutate(lambda m: m["device"].__setitem__("timestamp_valid_bits", -1), "negative timestamp_valid_bits")
    mutate(lambda m: m["device"].__setitem__("timestamp_valid_bits", 65), "timestamp_valid_bits > 64")
    mutate(
        lambda m: m["device"].__setitem__("timestamp_valid_bits", 0),
        "gpu_timestamp with timestamp_valid_bits == 0",
    )
    mutate(
        lambda m: m["device"].__setitem__("timestamp_period_ns", 0.0),
        "gpu_timestamp with timestamp_period_ns == 0",
    )
    mutate(lambda m: m["device"].__setitem__("device_uuid", "00112233"), "short device_uuid")
    mutate(lambda m: m["device"].__setitem__("device_uuid", "g" * 32), "non-hex device_uuid")
    mutate(
        lambda m: m["device"].__setitem__("device_uuid", "00112233445566778899aabbccddeeff\n"),
        "device_uuid with trailing newline",
    )
    mutate(lambda m: m["config"].__setitem__("alloc_limit_bytes", 0), "zero alloc_limit_bytes")
    mutate(lambda m: m["config"].__setitem__("requested_device_bytes", 0), "zero requested_device_bytes")
    mutate(
        lambda m: m["config"].__setitem__("requested_device_bytes", m["config"]["alloc_limit_bytes"] + 1),
        "requested_device_bytes > alloc_limit_bytes",
    )

    wall_valid = copy.deepcopy(valid)
    wall_valid["device"]["timing_source"] = "host_wall_clock"
    wall_valid["device"]["timestamp_valid_bits"] = 0
    wall_valid["device"]["timestamp_period_ns"] = 0.0
    check(
        bmr.validate_silicon_roof_receipt(wall_valid)["device"]["timing_source"] == "host_wall_clock",
        "host_wall_clock with zero timestamp bits/period should validate",
    )


def test_physics_saturation_calibration() -> None:
    # Demonstrates spec vs empirical distinction: 30 GB/s on an empirical 32 GB/s DRAM roof
    # is 93.75% true silicon saturation even though datasheet spec is 46.9 GB/s (63.97%).
    cal = bmr.compute_physics_saturation(30.0, 32.0, 46.9)
    check_close(cal["pct_of_empirical_roof"], 93.75, 1e-6, "pct_of_empirical_roof")
    check_close(cal["pct_of_spec_bw"], 100.0 * 30.0 / 46.9, 1e-6, "pct_of_spec_bw")
    check_close(cal["roof_to_spec_ratio_pct"], 100.0 * 32.0 / 46.9, 1e-6, "roof_to_spec_ratio_pct")
    check(cal["saturation_band"] == "below_floor", f"Unexpected band: {cal['saturation_band']}")
    check(cal["roof_verdict"] == "below_floor", f"Unexpected roof_verdict: {cal['roof_verdict']}")
    check(not cal["exceeds_empirical_roof"], "30 <= 32 should not exceed roof")

    # 98.99% fails floor; 99.0% passes floor; 99.9% passes goal; >100.5% flags anomaly_over_100
    check(bmr.compute_physics_saturation(98.99, 100.0)["roof_verdict"] == "below_floor", "98.99% must fail floor")
    check(bmr.compute_physics_saturation(99.00, 100.0, ci95_low_gbs=99.00)["roof_verdict"] == "floor_met", "99.00% must meet floor")
    check(bmr.compute_physics_saturation(99.89, 100.0, ci95_low_gbs=99.89)["roof_verdict"] == "floor_met", "99.89% is floor_met")
    check(bmr.compute_physics_saturation(99.90, 100.0, ci95_low_gbs=99.90)["roof_verdict"] == "goal_met", "99.90% must meet goal")
    check(
        bmr.compute_physics_saturation(100.50, 100.0, ci95_low_gbs=99.90, cold_pool_bytes=256 * 1024 * 1024)["roof_verdict"] == "goal_met",
        "100.50% with >=256 MiB cold pool within goal tolerance",
    )
    check(
        bmr.compute_physics_saturation(100.30, 100.0)["calibration_status"] == "cache_assisted_over_100",
        "100.30% without cold_pool_bytes must classify as cache_assisted_over_100",
    )
    check(
        bmr.compute_physics_saturation(100.30, 100.0)["roof_verdict"] == "anomaly_over_100",
        "100.30% without cold_pool_bytes must not certify as goal_met",
    )
    check(
        bmr.classify_calibration_status(None) == "uncalibrated",
        "classify_calibration_status(None) must return uncalibrated",
    )
    check(
        bmr.compute_physics_saturation(100.51, 100.0, cold_pool_bytes=256 * 1024 * 1024)["roof_verdict"] == "anomaly_over_100",
        "100.51% cold anomaly",
    )
    check(bmr.compute_physics_saturation(100.51, 100.0)["roof_verdict"] == "anomaly_over_100", "100.51% anomaly")

    # LCB certification: 99.01% point with 98.95% LCB -> unresolved; 99.0% LCB -> floor_met; 99.9% LCB -> goal_met
    check(
        bmr.compute_physics_saturation(99.01, 100.0, ci95_low_gbs=98.95)["roof_verdict"] == "unresolved",
        "99.01% point with LCB < 99.0% must remain unresolved",
    )
    check(
        bmr.compute_physics_saturation(99.50, 100.0, ci95_low_gbs=99.00)["roof_verdict"] == "floor_met",
        "LCB == 99.0% must meet floor",
    )
    check(
        bmr.compute_physics_saturation(100.0, 100.0, ci95_low_gbs=99.90)["roof_verdict"] == "goal_met",
        "LCB == 99.9% must meet goal",
    )

    check(bmr.compute_physics_saturation(31.0, 32.0)["saturation_band"] == "below_floor", "96.875% below 99% floor")
    check(bmr.compute_physics_saturation(22.0, 32.0)["saturation_band"] == "below_floor", "68.75% below floor")
    check(bmr.compute_physics_saturation(12.0, 32.0)["saturation_band"] == "below_floor", "37.5% below floor")
    over = bmr.compute_physics_saturation(34.0, 32.0)
    check(over["saturation_band"] == "anomaly_over_100", "106.25% anomaly_over_100 band")
    check(over["exceeds_empirical_roof"] is True, "34 > 32 exceeds_empirical_roof")

    # Physical calibration_status + pct_empirical_roof / pct_spec_bw reporting
    cal_cold_ok = bmr.compute_physics_saturation(160.0, 165.0, 204.8, cold_pool_bytes=256 * 1024 * 1024)
    check_close(cal_cold_ok["pct_empirical_roof"], 100.0 * 160.0 / 165.0, 1e-6, "pct_empirical_roof")
    check_close(cal_cold_ok["pct_spec_bw"], 100.0 * 160.0 / 204.8, 1e-6, "pct_spec_bw")
    check(cal_cold_ok["calibration_status"] == "valid_dram_bound", "cold <= 100% must be valid_dram_bound")
    cal_cold_under = bmr.compute_physics_saturation(168.0, 165.0, 204.8, cold_pool_bytes=256 * 1024 * 1024)
    check(cal_cold_under["calibration_status"] == "roof_under_calibrated", "cold > 100.5% must be roof_under_calibrated")
    cal_cache_over = bmr.compute_physics_saturation(170.0, 165.0, 204.8, cold_pool_bytes=16 * 1024 * 1024)
    check(cal_cache_over["calibration_status"] == "cache_assisted_over_100", "small pool > 100% must be cache_assisted_over_100")
    cal_cache_ok = bmr.compute_physics_saturation(150.0, 165.0, 204.8, cold_pool_bytes=16 * 1024 * 1024)
    check(cal_cache_ok["calibration_status"] == "valid_dram_bound", "small pool <= 100% must be valid_dram_bound")

    # empirical_dram_roof_gbps == max(stream_read_gbs, stream_read_unroll4_gbps, stream_copy_gbs)
    rec_u4 = make_valid_receipt()
    rec_u4["stream_read_unroll4"] = {
        "bytes": 67108864,
        "median_us": 1800.0,
        "iqr_us": 12.0,
        "p95_us": 1840.0,
        "gbs": 37.2827,
    }
    rec_u4["stream_read_unroll4_gbps"] = 37.2827
    rec_u4["empirical_dram_roof_gbps"] = 37.2827
    bmr.validate_silicon_roof_receipt(rec_u4)
    check_close(bmr.get_empirical_dram_roof_gbps(rec_u4), 37.2827, 1e-6, "empirical roof picks unroll4")

    rec_bad_roof = copy.deepcopy(rec_u4)
    rec_bad_roof["empirical_dram_roof_gbps"] = 32.0
    expect_raises(lambda: bmr.validate_silicon_roof_receipt(rec_bad_roof), "empirical_dram_roof_gbps < unroll4")

    no_spec = bmr.compute_physics_saturation(20.0, 32.0)
    check(no_spec["spec_gbs"] is None and no_spec["pct_of_spec_bw"] is None, "None spec preserves null fields")

    self_roof = bmr.compute_physics_saturation(22.717749, 22.717749, 46.9)
    check(self_roof["exceeds_empirical_roof"] is False, "Equal measured and roof must not set exceeds_empirical_roof")
    check_close(self_roof["pct_of_empirical_roof"], 100.0, 1e-12, "Equal measured and roof pct")

    expect_raises(lambda: bmr.compute_physics_saturation(0.0, 32.0), "measured_gbs == 0")
    expect_raises(lambda: bmr.compute_physics_saturation(10.0, -1.0), "stream_read_gbs < 0")
    expect_raises(lambda: bmr.compute_physics_saturation(10.0, 32.0, float("nan")), "spec_gbs NaN")
    expect_raises(lambda: bmr.compute_physics_saturation(True, 32.0), "bool measured_gbs")
    expect_raises(lambda: bmr.compute_physics_saturation(1e308, 1e-308), "overflow 1e308 / 1e-308 -> inf")
    expect_raises(lambda: bmr.compute_physics_saturation(10.0, 32.0, 1e-308), "overflow spec_gbs 1e-308 -> inf")

    # Early run_probe validation must reject invalid spec_gbs/measured_gbs before compiling anything.
    expect_raises(
        lambda: bmr.run_probe(
            probe_src=Path("nonexistent_probe_should_not_compile.cpp"),
            spv_dir=Path("nonexistent_spv_dir"),
            spec_gbs=float("nan"),
        ),
        "run_probe(spec_gbs=NaN) must fail before compile",
    )
    expect_raises(
        lambda: bmr.run_probe(
            probe_src=Path("nonexistent_probe_should_not_compile.cpp"),
            spv_dir=Path("nonexistent_spv_dir"),
            measured_gbs=-1.0,
        ),
        "run_probe(measured_gbs=-1) must fail before compile",
    )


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
        if sys.platform == "win32":
            fake_probe_cmd = root / "fake_probe.cmd"
            fake_probe_cmd.write_text(
                f'@echo off\r\n"{sys.executable}" "{fake_probe}" %*\r\n',
                encoding="ascii",
            )
            probe_arg = f".{os.sep}fake_probe.cmd"
        else:
            os.chmod(fake_probe, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
            probe_arg = "./fake_probe.py"

        out_file = root / "out_receipt.json"
        res = subprocess.run(
            [
                sys.executable,
                str(THIS_DIR / "bench_memory_roof.py"),
                "run",
                "--probe-bin",
                probe_arg,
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
        check(cal_json["saturation_band"] == "below_floor", "CLI calibrate band mismatch")
        check(cal_json["roof_verdict"] == "below_floor", "CLI calibrate roof_verdict mismatch")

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
        cxx_cands = ("cl.exe", "cl", "clang++.exe", "clang++", "g++.exe", "g++") if sys.platform == "win32" else ("g++",)
        if any(shutil.which(c) for c in cxx_cands):
            out_bin = bmr.compile_probe_binary(THIS_DIR / "vk_roof_probe.cpp", root / "vk_roof_probe")
            help_res = subprocess.run([str(out_bin), "--bad-flag"], text=True, capture_output=True)
            check(help_res.returncode != 0 and "Unknown argument" in help_res.stderr, "Probe CLI flag error check failed")

            spv_stub = root / "spv_stub"
            spv_stub.mkdir()
            for bad_args, label in (
                (["--device", "4294967296", "--spv-dir", str(spv_stub)], "device uint32 overflow"),
                (["--device", "99999999999999999999999", "--spv-dir", str(spv_stub)], "device stoll overflow"),
                (["--size-mib", "64garbage", "--spv-dir", str(spv_stub)], "size-mib trailing junk"),
                (["--size-mib", " 64", "--spv-dir", str(spv_stub)], "size-mib leading whitespace"),
                (["--reps", "-1", "--spv-dir", str(spv_stub)], "negative reps"),
                (["--iters", "65", "--spv-dir", str(spv_stub)], "iters > 64"),
            ):
                bad_res = subprocess.run([str(out_bin), *bad_args], text=True, capture_output=True)
                check(bad_res.returncode != 0, f"Probe CLI should reject {label}: {bad_args}")

            # Verify UTF-8 json_escape (including TM, 4-byte emoji, invalid byte -> U+FFFD) and bounded cstr_bounded.
            harness = root / "utf8_harness.cpp"
            probe_src_abs = (THIS_DIR / "vk_roof_probe.cpp").resolve().as_posix()
            harness.write_text(
                f'#define main vk_roof_probe_main\n'
                f'#include "{probe_src_abs}"\n'
                f'#undef main\n'
                f'int main() {{\n'
                f'    std::string tm("GPU\\xe2\\x84\\xa2");\n'
                f'    std::string em("A\\xf0\\x9f\\x9a\\x80" "B");\n'
                f'    std::string bad("X\\xffY");\n'
                f'    char full[256];\n'
                f'    std::memset(full, \'Z\', sizeof(full));\n'
                f'    std::string bounded = cstr_bounded(full);\n'
                f'    if (bounded.size() != 256) return 2;\n'
                f'    // Single cold host-clock spike (40 us GPU vs 200 us wall) must NOT trigger fallback.\n'
                f'    std::vector<TimestampProbeSample> cold_spike{{\n'
                f'        {{40000u, 40.0, 200.0}}, {{40100u, 40.1, 48.0}}, {{39900u, 39.9, 47.5}},\n'
                f'        {{40200u, 40.2, 48.2}}, {{40050u, 40.05, 47.9}}\n'
                f'    }};\n'
                f'    if (should_fallback_gpu_timestamps(cold_spike)) return 3;\n'
                f'    // Healthy GPU timestamps near wall clock must NOT trigger fallback.\n'
                f'    std::vector<TimestampProbeSample> healthy{{\n'
                f'        {{480000u, 480.0, 520.0}}, {{485000u, 485.0, 525.0}}, {{482000u, 482.0, 522.0}},\n'
                f'        {{479000u, 479.0, 519.0}}, {{481000u, 481.0, 521.0}}\n'
                f'    }};\n'
                f'    if (should_fallback_gpu_timestamps(healthy)) return 4;\n'
                f'    // Consistent <0.25x GPU timestamps vs warmed wall clock MUST trigger fallback.\n'
                f'    std::vector<TimestampProbeSample> unsynced{{\n'
                f'        {{35000u, 35.0, 520.0}}, {{34000u, 34.0, 515.0}}, {{36000u, 36.0, 530.0}},\n'
                f'        {{35500u, 35.5, 518.0}}, {{34500u, 34.5, 522.0}}\n'
                f'    }};\n'
                f'    if (!should_fallback_gpu_timestamps(unsynced)) return 5;\n'
                f'    // 3 of 5 zero deltas (<80%) must NOT trigger fallback; 4 of 5 (>=80%) MUST.\n'
                f'    std::vector<TimestampProbeSample> three_zeros{{\n'
                f'        {{0u, 0.0, 50.0}}, {{0u, 0.0, 49.0}}, {{0u, 0.0, 51.0}},\n'
                f'        {{50000u, 50.0, 50.5}}, {{49500u, 49.5, 49.5}}\n'
                f'    }};\n'
                f'    if (should_fallback_gpu_timestamps(three_zeros)) return 7;\n'
                f'    std::vector<TimestampProbeSample> four_zeros{{\n'
                f'        {{0u, 0.0, 50.0}}, {{0u, 0.0, 49.0}}, {{0u, 0.0, 51.0}},\n'
                f'        {{0u, 0.0, 50.5}}, {{49500u, 49.5, 49.5}}\n'
                f'    }};\n'
                f'    if (!should_fallback_gpu_timestamps(four_zeros)) return 8;\n'
                f'    // Consistent zero timestamp deltas MUST trigger fallback.\n'
                f'    std::vector<TimestampProbeSample> zero_deltas{{\n'
                f'        {{0u, 0.0, 50.0}}, {{0u, 0.0, 49.0}}, {{0u, 0.0, 51.0}},\n'
                f'        {{0u, 0.0, 50.5}}, {{0u, 0.0, 49.5}}\n'
                f'    }};\n'
                f'    if (!should_fallback_gpu_timestamps(zero_deltas)) return 6;\n'
                f'    // End-to-end zero-timestamp calibration from the very first warmup dispatch must not throw.\n'
                f'    {{\n'
                f'        VkApi mock_vk{{}};\n'
                f'        mock_vk.vkResetFences = [](VkDevice, uint32_t, const VkFence*) -> VkResult {{ return VK_SUCCESS; }};\n'
                f'        mock_vk.vkBeginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) -> VkResult {{ return VK_SUCCESS; }};\n'
                f'        mock_vk.vkCmdResetQueryPool = [](VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {{}};\n'
                f'        mock_vk.vkCmdWriteTimestamp = [](VkCommandBuffer, VkFlags, VkQueryPool, uint32_t) {{}};\n'
                f'        mock_vk.vkCmdBindPipeline = [](VkCommandBuffer, uint32_t, VkPipeline) {{}};\n'
                f'        mock_vk.vkCmdBindDescriptorSets = [](VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) {{}};\n'
                f'        mock_vk.vkCmdPushConstants = [](VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*) {{}};\n'
                f'        mock_vk.vkCmdDispatch = [](VkCommandBuffer, uint32_t, uint32_t, uint32_t) {{}};\n'
                f'        mock_vk.vkEndCommandBuffer = [](VkCommandBuffer) -> VkResult {{ return VK_SUCCESS; }};\n'
                f'        mock_vk.vkQueueSubmit = [](VkQueue, uint32_t, const VkSubmitInfo*, VkFence) -> VkResult {{ return VK_SUCCESS; }};\n'
                f'        mock_vk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {{ return VK_SUCCESS; }};\n'
                f'        mock_vk.vkGetQueryPoolResults = [](VkDevice, VkQueryPool, uint32_t, uint32_t, size_t sz, void* data, VkDeviceSize, VkFlags) -> VkResult {{\n'
                f'            std::memset(data, 0, sz);\n'
                f'            return VK_SUCCESS;\n'
                f'        }};\n'
                f'        RoofPushConstants mock_pc{{1u, 0u, 0u, 0u, 1u, 0.0f, 0.0f, 0.0f}};\n'
                f'        bool mock_use_gpu_ts = true;\n'
                f'        for (int w = 0; w < 2; ++w) {{\n'
                f'            uint64_t w_delta = 1u;\n'
                f'            (void)dispatch_timed_us(mock_vk, nullptr, nullptr, nullptr, nullptr, nullptr, true, ~0ULL, 1.0f, nullptr, nullptr, nullptr, mock_pc, 1u, 1, &w_delta, nullptr);\n'
                f'            if (w_delta != 0u) return 9;\n'
                f'        }}\n'
                f'        std::vector<TimestampProbeSample> mock_samples;\n'
                f'        for (int c = 0; c < 5; ++c) {{\n'
                f'            uint64_t d = 1u;\n'
                f'            double w_us = 0.0;\n'
                f'            double g_us = dispatch_timed_us(mock_vk, nullptr, nullptr, nullptr, nullptr, nullptr, true, ~0ULL, 1.0f, nullptr, nullptr, nullptr, mock_pc, 1u, 1, &d, &w_us);\n'
                f'            mock_samples.push_back(TimestampProbeSample{{d, g_us, w_us}});\n'
                f'        }}\n'
                f'        if (should_fallback_gpu_timestamps(mock_samples)) mock_use_gpu_ts = false;\n'
                f'        if (mock_use_gpu_ts) return 10;\n'
                f'        // Post-fallback dispatch with nullptr delta must succeed cleanly on host wall clock.\n'
                f'        (void)dispatch_timed_us(mock_vk, nullptr, nullptr, nullptr, nullptr, nullptr, mock_use_gpu_ts, ~0ULL, 1.0f, nullptr, nullptr, nullptr, mock_pc, 1u, 1, nullptr, nullptr);\n'
                f'    }}\n'
                f'    std::cout << "{{\\"tm\\":\\"" << json_escape(tm) << "\\",\\"em\\":\\"" << json_escape(em) << "\\",\\"bad\\":\\"" << json_escape(bad) << "\\"}}\\n";\n'
                f'    return 0;\n'
                f'}}\n',
                encoding="ascii",
            )
            h_cmd, harness_bin = bmr.build_probe_compile_cmd(harness, root / "utf8_harness")
            if "-O2" in h_cmd:
                h_cmd = [h_cmd[0], "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", *h_cmd[1:]]
            obj_paths = [Path(arg[4:]) for arg in h_cmd if arg.startswith("/Fo:")]
            try:
                h_compile = subprocess.run(h_cmd, text=True, capture_output=True)
                check(h_compile.returncode == 0, f"Harness compile failed: {h_compile.stdout}\n{h_compile.stderr}")
            finally:
                for obj_path in obj_paths:
                    try:
                        obj_path.unlink(missing_ok=True)
                    except OSError:
                        pass
            h_run = subprocess.run([str(harness_bin)], text=True, capture_output=True)
            check(h_run.returncode == 0, f"Harness run failed: {h_run.stderr}")
            h_json = json.loads(h_run.stdout)
            check(h_json["tm"] == "GPU\u2122", f"Expected GPU TM, got {h_json['tm']!r}")
            check(h_json["em"] == "A\U0001f680B", f"Expected 4-byte emoji roundtrip, got {h_json['em']!r}")
            check(h_json["bad"] == "X\ufffdY", f"Expected replacement char, got {h_json['bad']!r}")

        try:
            _ = bmr.resolve_spirv_tool("glslc")
        except RuntimeError:
            return
        spvs = bmr.compile_shaders(root / "spv", validate_spirv=False)
        check(set(spvs.keys()) == set(bmr.SHADER_NAMES), f"Compiled shaders mismatch: {sorted(spvs.keys())}")
        for name, p in spvs.items():
            raw = p.read_bytes()
            check(len(raw) >= 16 and raw[:4] == b"\x03\x02\x23\x07", f"Invalid SPIR-V magic in {name}.spv")
        try:
            spirv_dis = bmr.resolve_spirv_tool("spirv-dis")
        except RuntimeError:
            return
        for name in bmr.SHADER_NAMES:
            dres = subprocess.run([str(spirv_dis), str(spvs[name])], text=True, capture_output=True)
            check(dres.returncode == 0, f"spirv-dis failed for {name}")
            check("OpAtomicIAdd" in dres.stdout, f"{name}.spv missing OpAtomicIAdd after -O")
            check("OpAtomicXor" not in dres.stdout, f"{name}.spv still uses OpAtomicXor")
            check(
                "2654435761" in dres.stdout and "%int_4" in dres.stdout,
                f"{name}.spv missing iter_salt mix after -O",
            )


def test_stream_read_checksum_all_wg_coverage() -> None:
    """Prove stream_read_uvec4 reduces all lanes/workgroups and non-zero-WG mutation changes checksum."""
    src = bmr.SHADERS["stream_read_uvec4"]
    check("0xdeadbeef" not in src, "stream_read_uvec4 must not gate checksum on 0xdeadbeef")
    check("shared uint sh_xor[256];" in src, "stream_read_uvec4 must declare shared sh_xor[256] reduction")
    check("gl_WorkGroupID.x * 0x9e3779b9u" in src, "stream_read_uvec4 must mix WorkGroupID into per-WG checksum")
    probe_cpp = (THIS_DIR / "vk_roof_probe.cpp").read_text(encoding="utf-8")
    check(
        "Single-dispatch validation checksum returned 0" in probe_cpp,
        "vk_roof_probe.cpp must clear sink and run a dedicated single-dispatch validation checksum",
    )

    # Exact 32-bit simulation of fill_entropy + stream_read_uvec4 modes 0/1/2 + host checksum fold
    def u32(v: int) -> int:
        return v & 0xFFFFFFFF

    def mix32(x: int) -> int:
        x = u32(x ^ (x >> 16))
        x = u32(x * 0x7FEB352D)
        x = u32(x ^ (x >> 15))
        return x

    def make_fill_words(n_words: int, salt: int = 1) -> list[int]:
        out: list[int] = []
        for i in range(n_words):
            h = u32(i * 747796405 + 2891336453 + salt)
            h = u32(((h >> ((h >> 28) + 4)) ^ h) * 277803737)
            h = u32((h >> 22) ^ h)
            out.append(0x3F000000 | (h & 0x007FFFFF))
        return out

    def run_stream_read_checksum(words: list[int], num_wgs: int, mode: int, iter_salt: int = 1) -> int:
        count = len(words) // 4
        sink = [0] * 256
        for wg in range(num_wgs):
            sh_xor = [0] * 256
            for lid in range(256):
                gid = wg * 256 + lid
                if mode == 0:
                    per_wg = (count + num_wgs - 1) // num_wgs
                    per_wg = (per_wg + 255) & ~255
                    start = wg * per_wg
                    end = min(count, start + per_wg)
                    a0, a1, a2, a3 = 0, 0, 0, 0
                    for idx in range(start + lid, end, 256):
                        b = idx * 4
                        a0 ^= words[b]
                        a1 ^= words[b + 1]
                        a2 ^= words[b + 2]
                        a3 ^= words[b + 3]
                    h = a0 ^ a1 ^ a2 ^ a3
                elif mode == 1:
                    n_chunks = count // 1024
                    cpw = (n_chunks + num_wgs - 1) // num_wgs
                    cs = wg * cpw
                    ce = min(n_chunks, cs + cpw)
                    a = [0, 0, 0, 0]
                    for c in range(cs, ce):
                        base = c * 1024 + lid
                        for off in (0, 256, 512, 768):
                            b = (base + off) * 4
                            for k in range(4):
                                a[k] ^= words[b + k]
                    fast_end = n_chunks * 1024
                    for t in range(fast_end + gid, count, num_wgs * 256):
                        b = t * 4
                        for k in range(4):
                            a[k] ^= words[b + k]
                    h = a[0] ^ a[1] ^ a[2] ^ a[3]
                elif mode == 2:
                    cnt2 = count * 2
                    n_chunks = cnt2 // 512
                    cpw = (n_chunks + num_wgs - 1) // num_wgs
                    cs = wg * cpw
                    ce = min(n_chunks, cs + cpw)
                    a0, a1 = 0, 0
                    for c in range(cs, ce):
                        base = c * 512 + lid
                        for off in (0, 256):
                            b = (base + off) * 2
                            a0 ^= words[b]
                            a1 ^= words[b + 1]
                    fast_end = n_chunks * 512
                    for t in range(fast_end + gid, cnt2, num_wgs * 256):
                        b = t * 2
                        a0 ^= words[b]
                        a1 ^= words[b + 1]
                    h = a0 ^ a1
                else:
                    stride = num_wgs * 256
                    step4 = stride * 4
                    limit4 = (count - stride * 3) if (count > stride * 3) else 0
                    a = [0, 0, 0, 0]
                    idx = gid
                    while idx < limit4:
                        for off in (0, stride, stride * 2, stride * 3):
                            b = (idx + off) * 4
                            for k in range(4):
                                a[k] ^= words[b + k]
                        idx += step4
                    while idx < count:
                        b = idx * 4
                        for k in range(4):
                            a[k] ^= words[b + k]
                        idx += stride
                    h = a[0] ^ a[1] ^ a[2] ^ a[3]
                sh_xor[lid] = mix32(h ^ u32(gid * 2654435761))
            s = 0
            for i in range(32):
                lane = (
                    sh_xor[i]
                    ^ sh_xor[i + 32]
                    ^ sh_xor[i + 64]
                    ^ sh_xor[i + 96]
                    ^ sh_xor[i + 128]
                    ^ sh_xor[i + 160]
                    ^ sh_xor[i + 192]
                    ^ sh_xor[i + 224]
                )
                s ^= lane
            x = mix32(s ^ u32(iter_salt * 2654435761) ^ u32(wg * 0x9E3779B9))
            if wg == 0 and x == 0:
                x = 0x80000001
            sink[wg & 255] = u32(sink[wg & 255] + x)
        # Exact host FNV-1a fold across all 256 sink words (matches vk_roof_probe.cpp::read_sink_xor)
        any_nonzero = False
        ck = 2166136261
        for val in sink:
            if val != 0:
                any_nonzero = True
            ck = u32((ck ^ val) * 16777619)
        if not any_nonzero:
            return 0
        return 1 if ck == 0 else ck

    # 8 workgroups x 1024 uvec4s/WG = 8192 uvec4s = 32768 uint words (all with 0x3F000000 upper bits)
    num_wgs = 8
    base_words = make_fill_words(num_wgs * 1024 * 4)
    for mode in (0, 1, 2, 3):
        base_ck = run_stream_read_checksum(base_words, num_wgs, mode)
        check(base_ck != 0, f"mode {mode} produced zero checksum")
        # Mutate a single word inside non-zero workgroups (WG 1, WG 3, WG 7, non-zero lanes)
        for target_wg, target_lane in ((1, 17), (3, 129), (7, 255)):
            mut_words = list(base_words)
            word_idx = (target_wg * 1024 + target_lane) * 4 + 2
            mut_words[word_idx] ^= 0x00000001
            mut_ck = run_stream_read_checksum(mut_words, num_wgs, mode)
            check(
                mut_ck != base_ck,
                f"mode {mode}: mutating WG {target_wg} lane {target_lane} did not change checksum",
            )
        # Regression pair (WG 1, word 4166: 0x3f00bd03 vs 0x3f013f82): must produce distinct single-dispatch checksums
        pair_a = list(base_words)
        pair_b = list(base_words)
        pair_a[4166] = 0x3F00BD03
        pair_b[4166] = 0x3F013F82
        ck_a = run_stream_read_checksum(pair_a, num_wgs, mode)
        ck_b = run_stream_read_checksum(pair_b, num_wgs, mode)
        check(
            ck_a != ck_b,
            f"mode {mode}: single-dispatch checksum collided for 0x3f00bd03 vs 0x3f013f82 at word 4166",
        )


class TestBenchMemoryRoof(unittest.TestCase):
    def test_zero_bare_asserts_and_clean_paths(self) -> None:
        test_zero_bare_asserts_and_clean_paths()

    def test_resolve_spirv_tool_precedence(self) -> None:
        test_resolve_spirv_tool_precedence()

    def test_receipt_validation_and_negative_mutations(self) -> None:
        test_receipt_validation_and_negative_mutations()

    def test_physics_saturation_calibration(self) -> None:
        test_physics_saturation_calibration()

    def test_fake_probe_cli_e2e(self) -> None:
        test_fake_probe_cli_e2e()

    def test_real_cpp_and_shader_compile(self) -> None:
        test_real_cpp_and_shader_compile()

    def test_stream_read_checksum_all_wg_coverage(self) -> None:
        test_stream_read_checksum_all_wg_coverage()


def main() -> int:
    tests = [
        test_zero_bare_asserts_and_clean_paths,
        test_resolve_spirv_tool_precedence,
        test_receipt_validation_and_negative_mutations,
        test_physics_saturation_calibration,
        test_fake_probe_cli_e2e,
        test_real_cpp_and_shader_compile,
        test_stream_read_checksum_all_wg_coverage,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"test_bench_memory_roof: ALL {len(tests)} SUITES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
