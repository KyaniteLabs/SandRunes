#!/usr/bin/env python3
"""Unit and negative-mutation tests for bench_memory_roof.py and vk_roof_probe.cpp."""

from __future__ import annotations

import ast
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Callable
import unittest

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
    except Exception:  # noqa: silent-swallow
        return
    fail(f"Expected exception for negative case {label!r}, but succeeded")


def make_valid_receipt() -> dict[str, Any]:
    read_gbs, copy_gbs = 32.0, 28.0
    strided = {
        "sb8_144b": {"block_bytes": 144, "num_rows": 4096, "blocks_per_row": 113, "logical_bytes": 66650112, "median_us": 2200.0, "iqr_us": 18.0, "p95_us": 2240.0, "effective_gbs": 30.295505, "layout_efficiency_pct": 94.6735},
        "aos_18b": {"block_bytes": 18, "num_rows": 4096, "blocks_per_row": 910, "logical_bytes": 67092480, "median_us": 3800.0, "iqr_us": 42.0, "p95_us": 3910.0, "effective_gbs": 17.655916, "layout_efficiency_pct": 55.1747},
        "aos_34b": {"block_bytes": 34, "num_rows": 4096, "blocks_per_row": 481, "logical_bytes": 66985984, "median_us": 3500.0, "iqr_us": 31.0, "p95_us": 3580.0, "effective_gbs": 19.138853, "layout_efficiency_pct": 59.8089},
        "aos_144b": {"block_bytes": 144, "num_rows": 4096, "blocks_per_row": 113, "logical_bytes": 66650112, "median_us": 2900.0, "iqr_us": 25.0, "p95_us": 2960.0, "effective_gbs": 22.982797, "layout_efficiency_pct": 71.8212},
    }
    fma_sweep = []
    for fpb in bmr.FMA_SWEEP_POINTS:
        bsz = 67108864
        flops = bsz * fpb
        gflops = min(400.0, read_gbs * fpb * 0.92)
        med = (flops / gflops) / 1000.0
        fma_sweep.append({"flops_per_byte": fpb, "bytes": bsz, "flops": flops, "median_us": med, "iqr_us": 10.0, "p95_us": med * 1.03, "achieved_gbs": (bsz / med) / 1000.0, "achieved_gflops": gflops})
    peak_gflops = max(x["achieved_gflops"] for x in fma_sweep)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(), "cache_assisted": False, "schema_version": bmr.SCHEMA_VERSION,
        "units": "GB/s (1e9 B/s), GFLOP/s (1e9 FLOP/s), FLOP/B",
        "device": {"index": 0, "name": "Synthetic Test GPU", "vendor_id": 0x8086, "vendor": "intel", "device_id": 1234, "device_type": "integrated_gpu", "api_version": "1.3.275", "driver_version": "24.2.8", "driver_name": "Intel open-source Mesa driver", "driver_info": "Mesa 24.2.8", "device_uuid": "00112233445566778899aabbccddeeff", "timing_source": "gpu_timestamp", "timestamp_period_ns": 83.333333, "timestamp_valid_bits": 36, "device_local_total_bytes": 8589934592, "device_local_available_bytes": 6442450944, "memory_budget_supported": True},
        "config": {"size_mib": 64, "size_bytes": 67108864, "reps": 11, "warmup": 3, "iters": 3, "alloc_limit_bytes": 5153960755, "requested_device_bytes": 138412032},
        "checksums": {"fill_entropy": 111111, "stream_read_uvec4": 222222, "stream_copy_uvec4": 333333, "strided_qblock_read": 444444, "fma_intensity_sweep": 555555},
        "stream_read_uvec4": {"bytes": 67108864, "median_us": 2097.152, "iqr_us": 15.2, "p95_us": 2130.0, "gbs": read_gbs},
        "stream_copy_uvec4": {"bytes": 134217728, "median_us": 4793.490, "iqr_us": 25.0, "p95_us": 4860.0, "gbs": copy_gbs},
        "stream_read_gbs": read_gbs, "stream_copy_gbs": copy_gbs, "strided_modes": strided,
        "layout_efficiency_pct": {k: v["layout_efficiency_pct"] for k, v in strided.items()},
        "sb8_vs_aos18_ratio": strided["sb8_144b"]["effective_gbs"] / strided["aos_18b"]["effective_gbs"],
        "sb8_vs_aos34_ratio": strided["sb8_144b"]["effective_gbs"] / strided["aos_34b"]["effective_gbs"],
        "fma_sweep": fma_sweep, "peak_fp32_gflops": peak_gflops, "ridge_flop_per_byte": peak_gflops / read_gbs,
    }


def test_zero_bare_asserts_and_clean_paths() -> None:
    bmr_text = (THIS_DIR / "bench_memory_roof.py").read_text(encoding="utf-8")
    cpp_text = (THIS_DIR / "vk_roof_probe.cpp").read_text(encoding="utf-8")
    tst_text = (THIS_DIR / "test_bench_memory_roof.py").read_text(encoding="utf-8")
    check(not [n for n in ast.walk(ast.parse(bmr_text)) if isinstance(n, ast.Assert)], "ast.Assert in bench_memory_roof.py")
    pat = r"(?:/home/|/Users/|(?<!/data/local)/tmp/|\.cache/)"
    for fname, txt in (("bench_memory_roof.py", bmr_text), ("vk_roof_probe.cpp", cpp_text), ("test_bench_memory_roof.py", tst_text)):
        check(all(ord(ch) < 128 for ch in txt), f"Non-ASCII char in {fname}")
        target = txt if fname != "test_bench_memory_roof.py" else txt.split("def test_zero_bare_asserts_and_clean_paths")[0] + txt.split("def test_resolve_spirv_tool_precedence")[1]
        check(re.search(pat, target) is None, f"Hardcoded host/tmp path leaked in {fname}")


def test_resolve_spirv_tool_precedence() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ovr, pdir = root / "override", root / "pathbin"
        ovr.mkdir()
        pdir.mkdir()
        suf = ".exe" if sys.platform == "win32" else ""
        t_ovr, t_path = ovr / f"dummy_spv_tool{suf}", pdir / f"dummy_spv_tool{suf}"
        for t in (t_ovr, t_path):
            if suf:
                t.write_bytes(b"MZ")
            else:
                t.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
                os.chmod(t, 0o700)
        old_ovr, old_path = os.environ.get("SANDRUNE_SPIRV_BIN_DIR"), os.environ.get("PATH", "")
        try:
            os.environ["PATH"] = f"{pdir}{os.pathsep}{old_path}" if old_path else str(pdir)
            os.environ["SANDRUNE_SPIRV_BIN_DIR"] = str(ovr)
            check(bmr.resolve_spirv_tool("dummy_spv_tool").resolve() == t_ovr.resolve(), "override should win")
            os.environ["SANDRUNE_SPIRV_BIN_DIR"] = str(root / "nonexistent")
            check(bmr.resolve_spirv_tool("dummy_spv_tool").resolve() == t_path.resolve(), "PATH should win")
            os.environ["PATH"] = str(root / "empty_path")
            expect_raises(lambda: bmr.resolve_spirv_tool("definitely_missing_spirv_tool"), "missing spirv tool")
        finally:
            os.environ.pop("SANDRUNE_SPIRV_BIN_DIR", None) if old_ovr is None else os.environ.__setitem__("SANDRUNE_SPIRV_BIN_DIR", old_ovr)
            os.environ["PATH"] = old_path


def test_receipt_validation_and_negative_mutations() -> None:
    valid = make_valid_receipt()
    validated = bmr.validate_silicon_roof_receipt(valid)
    check(validated["schema_version"] == bmr.SCHEMA_VERSION, "Valid schema preserved")
    check('"schema_version": "sandrunes.silicon_roof.v1"' in bmr.canonical_json_dumps(validated), "canonical JSON roundtrip")
    mutations: tuple[tuple[str, Callable[[dict[str, Any]], Any]], ...] = (
        ("nan stream_read_gbs", lambda m: m.__setitem__("stream_read_gbs", float("nan"))),
        ("inf stream_copy_gbs", lambda m: m.__setitem__("stream_copy_gbs", float("inf"))),
        ("bad schema_version", lambda m: m.__setitem__("schema_version", "wrong.v0")),
        ("empty device_uuid", lambda m: m["device"].__setitem__("device_uuid", "")),
        ("bool as device.index", lambda m: m["device"].__setitem__("index", True)),
        ("bool as stream_read_gbs", lambda m: m.__setitem__("stream_read_gbs", True)),
        ("missing aos_18b", lambda m: m["strided_modes"].pop("aos_18b")),
        ("mismatched layout_efficiency_pct", lambda m: m["layout_efficiency_pct"].__setitem__("sb8_144b", 12.0)),
        ("missing fma_sweep point", lambda m: m["fma_sweep"].pop()),
        ("invalid fma_sweep intensity", lambda m: m["fma_sweep"][0].__setitem__("flops_per_byte", 3)),
        ("p95_us < median_us", lambda m: m["stream_read_uvec4"].__setitem__("p95_us", 100.0)),
        ("negative iqr_us", lambda m: m["stream_read_uvec4"].__setitem__("iqr_us", -0.1)),
        ("zero gbs", lambda m: m.__setitem__("stream_read_gbs", 0.0) or m["stream_read_uvec4"].__setitem__("gbs", 0.0)),
        ("zero checksum", lambda m: m["checksums"].__setitem__("stream_read_uvec4", 0)),
        ("invalid timing_source", lambda m: m["device"].__setitem__("timing_source", "bogus")),
        ("negative vendor_id", lambda m: m["device"].__setitem__("vendor_id", -1)),
        ("negative device_id", lambda m: m["device"].__setitem__("device_id", -1)),
        ("negative timestamp_valid_bits", lambda m: m["device"].__setitem__("timestamp_valid_bits", -1)),
        ("timestamp_valid_bits > 64", lambda m: m["device"].__setitem__("timestamp_valid_bits", 65)),
        ("gpu_timestamp zero bits", lambda m: m["device"].__setitem__("timestamp_valid_bits", 0)),
        ("gpu_timestamp zero period", lambda m: m["device"].__setitem__("timestamp_period_ns", 0.0)),
        ("short device_uuid", lambda m: m["device"].__setitem__("device_uuid", "00112233")),
        ("non-hex device_uuid", lambda m: m["device"].__setitem__("device_uuid", "g" * 32)),
        ("newline device_uuid", lambda m: m["device"].__setitem__("device_uuid", "00112233445566778899aabbccddeeff\n")),
        ("zero alloc_limit_bytes", lambda m: m["config"].__setitem__("alloc_limit_bytes", 0)),
        ("zero requested_device_bytes", lambda m: m["config"].__setitem__("requested_device_bytes", 0)),
        ("requested > alloc", lambda m: m["config"].__setitem__("requested_device_bytes", m["config"]["alloc_limit_bytes"] + 1)),
    )
    for label, fn in mutations:
        mut = copy.deepcopy(valid)
        fn(mut)
        expect_raises(lambda m=mut: bmr.validate_silicon_roof_receipt(m), label)
    wall = copy.deepcopy(valid)
    wall["device"].update(timing_source="host_wall_clock", timestamp_valid_bits=0, timestamp_period_ns=0.0)
    check(bmr.validate_silicon_roof_receipt(wall)["device"]["timing_source"] == "host_wall_clock", "host_wall_clock should validate")


def test_physics_saturation_calibration() -> None:
    cal = bmr.compute_physics_saturation(30.0, 32.0, 46.9)
    check_close(cal["pct_of_empirical_roof"], 93.75, 1e-6, "pct_of_empirical_roof")
    check_close(cal["pct_of_spec_bw"], 100.0 * 30.0 / 46.9, 1e-6, "pct_of_spec_bw")
    check_close(cal["roof_to_spec_ratio_pct"], 100.0 * 32.0 / 46.9, 1e-6, "roof_to_spec_ratio_pct")
    check(cal["saturation_band"] == "below_floor" and cal["roof_verdict"] == "below_floor" and not cal["exceeds_empirical_roof"], "30/32 mismatch")
    cold = 256 * 1024 * 1024
    for args, kw, field, exp in (
        ((98.99, 100.0), {}, "roof_verdict", "below_floor"),
        ((99.00, 100.0), {"ci95_low_gbs": 99.00}, "roof_verdict", "floor_met"),
        ((99.89, 100.0), {"ci95_low_gbs": 99.89}, "roof_verdict", "floor_met"),
        ((99.90, 100.0), {"ci95_low_gbs": 99.90}, "roof_verdict", "goal_met"),
        ((100.50, 100.0), {"ci95_low_gbs": 99.90, "cold_pool_bytes": cold}, "roof_verdict", "goal_met"),
        ((100.30, 100.0), {}, "calibration_status", "cache_assisted_over_100"),
        ((100.30, 100.0), {}, "roof_verdict", "anomaly_over_100"),
        ((100.51, 100.0), {"cold_pool_bytes": cold}, "roof_verdict", "anomaly_over_100"),
        ((100.51, 100.0), {}, "roof_verdict", "anomaly_over_100"),
        ((99.01, 100.0), {"ci95_low_gbs": 98.95}, "roof_verdict", "unresolved"),
        ((99.50, 100.0), {"ci95_low_gbs": 99.00}, "roof_verdict", "floor_met"),
        ((100.0, 100.0), {"ci95_low_gbs": 99.90}, "roof_verdict", "goal_met"),
        ((31.0, 32.0), {}, "saturation_band", "below_floor"),
        ((22.0, 32.0), {}, "saturation_band", "below_floor"),
        ((12.0, 32.0), {}, "saturation_band", "below_floor"),
        ((34.0, 32.0), {}, "saturation_band", "anomaly_over_100"),
        ((34.0, 32.0), {}, "exceeds_empirical_roof", True),
        ((160.0, 165.0, 204.8), {"cold_pool_bytes": cold}, "calibration_status", "valid_dram_bound"),
        ((168.0, 165.0, 204.8), {"cold_pool_bytes": cold}, "calibration_status", "roof_under_calibrated"),
        ((170.0, 165.0, 204.8), {"cold_pool_bytes": 16 * 1024 * 1024}, "calibration_status", "cache_assisted_over_100"),
        ((150.0, 165.0, 204.8), {"cold_pool_bytes": 16 * 1024 * 1024}, "calibration_status", "valid_dram_bound"),
    ):
        got = bmr.compute_physics_saturation(*args, **kw)[field]
        check(got == exp, f"{args} {kw} {field}: expected {exp!r}, got {got!r}")
    check(bmr.classify_calibration_status(None) == "uncalibrated", "None calibration status")
    rec_u4 = make_valid_receipt()
    rec_u4.update(stream_read_unroll4={"bytes": 67108864, "median_us": 1800.0, "iqr_us": 12.0, "p95_us": 1840.0, "gbs": 37.2827}, stream_read_unroll4_gbps=37.2827, empirical_dram_roof_gbps=37.2827)
    bmr.validate_silicon_roof_receipt(rec_u4)
    check_close(bmr.get_empirical_dram_roof_gbps(rec_u4), 37.2827, 1e-6, "empirical roof picks unroll4")
    rec_bad = copy.deepcopy(rec_u4)
    rec_bad["empirical_dram_roof_gbps"] = 32.0
    expect_raises(lambda: bmr.validate_silicon_roof_receipt(rec_bad), "empirical_dram_roof_gbps < unroll4")
    no_spec = bmr.compute_physics_saturation(20.0, 32.0)
    check(no_spec["spec_gbs"] is None and no_spec["pct_of_spec_bw"] is None, "None spec fields")
    sr = bmr.compute_physics_saturation(22.717749, 22.717749, 46.9)
    check(sr["exceeds_empirical_roof"] is False, "Equal must not exceed")
    check_close(sr["pct_of_empirical_roof"], 100.0, 1e-12, "Equal pct")
    for args in ((0.0, 32.0), (10.0, -1.0), (10.0, 32.0, float("nan")), (True, 32.0), (1e308, 1e-308), (10.0, 32.0, 1e-308)):
        expect_raises(lambda a=args: bmr.compute_physics_saturation(*a), f"bad sat {args}")
    for kw in ({"spec_gbs": float("nan")}, {"measured_gbs": -1.0}):
        expect_raises(lambda k=kw: bmr.run_probe(probe_src=Path("nonexistent_probe.cpp"), spv_dir=Path("nonexistent_spv"), **k), f"run_probe {kw}")


def test_fake_probe_cli_e2e() -> None:
    receipt = make_valid_receipt()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        spv_dir = root / "spv"
        spv_dir.mkdir()
        for name in bmr.SHADER_NAMES:
            (spv_dir / f"{name}.spv").write_bytes(b"\x03\x02\x23\x07")
        fake_probe = root / "fake_probe.py"
        fake_probe.write_text(f"#!/usr/bin/env python3\nprint({json.dumps(receipt, allow_nan=False)!r})\n", encoding="ascii")
        if sys.platform == "win32":
            (root / "fake_probe.cmd").write_text(f'@echo off\r\n"{sys.executable}" "{fake_probe}" %*\r\n', encoding="ascii")
            probe_arg = f".{os.sep}fake_probe.cmd"
        else:
            os.chmod(fake_probe, 0o700)
            probe_arg = "./fake_probe.py"
        out_file = root / "out_receipt.json"
        res = subprocess.run([sys.executable, str(THIS_DIR / "bench_memory_roof.py"), "run", "--probe-bin", probe_arg, "--spv-dir", "./spv", "--spec-gbs", "46.9", "--measured-gbs", "30.2", "--out", str(out_file)], cwd=root, text=True, capture_output=True)
        check(res.returncode == 0, f"run failed: {res.stdout}\n{res.stderr}")
        parsed = json.loads(out_file.read_text(encoding="utf-8"))
        bmr.validate_silicon_roof_receipt(parsed)
        check("calibration" in parsed, "Expected calibration block")
        check_close(parsed["calibration"]["target_workload"]["pct_of_empirical_roof"], 100.0 * 30.2 / 32.0, 1e-5, "CLI calibration")
        cal = subprocess.run([sys.executable, str(THIS_DIR / "bench_memory_roof.py"), "calibrate", "--receipt", str(out_file), "--measured-gbs", "30.2", "--spec-gbs", "46.9"], text=True, capture_output=True)
        check(cal.returncode == 0, f"calibrate failed: {cal.stderr}")
        cj = json.loads(cal.stdout)
        check(cj["saturation_band"] == "below_floor" and cj["roof_verdict"] == "below_floor", "calibrate mismatch")
        bad = root / "bad_nan.json"
        bad.write_text(out_file.read_text(encoding="utf-8").replace("32.0", "NaN", 1), encoding="utf-8")
        check(subprocess.run([sys.executable, str(THIS_DIR / "bench_memory_roof.py"), "calibrate", "--receipt", str(bad), "--measured-gbs", "30.2"], text=True, capture_output=True).returncode != 0, "NaN should fail")


def test_real_cpp_and_shader_compile() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cxx_cands = ("cl.exe", "cl", "clang++.exe", "clang++", "g++.exe", "g++") if sys.platform == "win32" else ("g++",)
        if any(shutil.which(c) for c in cxx_cands):
            out_bin = bmr.compile_probe_binary(THIS_DIR / "vk_roof_probe.cpp", root / "vk_roof_probe")
            hr = subprocess.run([str(out_bin), "--bad-flag"], text=True, capture_output=True)
            check(hr.returncode != 0 and "Unknown argument" in hr.stderr, "Probe CLI flag error check failed")
            spv_stub = root / "spv_stub"
            spv_stub.mkdir()
            for bad_args, lbl in (
                (["--device", "4294967296", "--spv-dir", str(spv_stub)], "device uint32 overflow"),
                (["--device", "99999999999999999999999", "--spv-dir", str(spv_stub)], "device stoll overflow"),
                (["--size-mib", "64garbage", "--spv-dir", str(spv_stub)], "size-mib trailing junk"),
                (["--size-mib", " 64", "--spv-dir", str(spv_stub)], "size-mib leading whitespace"),
                (["--reps", "-1", "--spv-dir", str(spv_stub)], "negative reps"),
                (["--iters", "65", "--spv-dir", str(spv_stub)], "iters > 64"),
            ):
                check(subprocess.run([str(out_bin), *bad_args], text=True, capture_output=True).returncode != 0, f"Probe CLI should reject {lbl}")
            probe_abs = (THIS_DIR / "vk_roof_probe.cpp").resolve().as_posix()
            harness = root / "utf8_harness.cpp"
            harness.write_text(
                f'#define main vk_roof_probe_main\n#include "{probe_abs}"\n#undef main\n'
                'int main() {\n'
                '    std::string tm("GPU\\xe2\\x84\\xa2"), em("A\\xf0\\x9f\\x9a\\x80" "B"), bad("X\\xffY");\n'
                '    char full[256]; std::memset(full, \'Z\', sizeof(full));\n'
                '    if (cstr_bounded(full).size() != 256) return 2;\n'
                '    std::vector<TimestampProbeSample> cold_spike{{40000u,40.0,200.0},{40100u,40.1,48.0},{39900u,39.9,47.5},{40200u,40.2,48.2},{40050u,40.05,47.9}};\n'
                '    if (should_fallback_gpu_timestamps(cold_spike)) return 3;\n'
                '    std::vector<TimestampProbeSample> healthy{{480000u,480.0,520.0},{485000u,485.0,525.0},{482000u,482.0,522.0},{479000u,479.0,519.0},{481000u,481.0,521.0}};\n'
                '    if (should_fallback_gpu_timestamps(healthy)) return 4;\n'
                '    std::vector<TimestampProbeSample> unsynced{{35000u,35.0,520.0},{34000u,34.0,515.0},{36000u,36.0,530.0},{35500u,35.5,518.0},{34500u,34.5,522.0}};\n'
                '    if (!should_fallback_gpu_timestamps(unsynced)) return 5;\n'
                '    std::vector<TimestampProbeSample> three_zeros{{0u,0.0,50.0},{0u,0.0,49.0},{0u,0.0,51.0},{50000u,50.0,50.5},{49500u,49.5,49.5}};\n'
                '    if (should_fallback_gpu_timestamps(three_zeros)) return 7;\n'
                '    std::vector<TimestampProbeSample> four_zeros{{0u,0.0,50.0},{0u,0.0,49.0},{0u,0.0,51.0},{0u,0.0,50.5},{49500u,49.5,49.5}};\n'
                '    if (!should_fallback_gpu_timestamps(four_zeros)) return 8;\n'
                '    std::vector<TimestampProbeSample> zero_deltas{{0u,0.0,50.0},{0u,0.0,49.0},{0u,0.0,51.0},{0u,0.0,50.5},{0u,0.0,49.5}};\n'
                '    if (!should_fallback_gpu_timestamps(zero_deltas)) return 6;\n'
                '    VkApi mv{};\n'
                '    mv.vkResetFences = [](VkDevice, uint32_t, const VkFence*) -> VkResult { return VK_SUCCESS; };\n'
                '    mv.vkBeginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) -> VkResult { return VK_SUCCESS; };\n'
                '    mv.vkCmdResetQueryPool = [](VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {};\n'
                '    mv.vkCmdWriteTimestamp = [](VkCommandBuffer, VkFlags, VkQueryPool, uint32_t) {};\n'
                '    mv.vkCmdBindPipeline = [](VkCommandBuffer, uint32_t, VkPipeline) {};\n'
                '    mv.vkCmdBindDescriptorSets = [](VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) {};\n'
                '    mv.vkCmdPushConstants = [](VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*) {};\n'
                '    mv.vkCmdDispatch = [](VkCommandBuffer, uint32_t, uint32_t, uint32_t) {};\n'
                '    mv.vkEndCommandBuffer = [](VkCommandBuffer) -> VkResult { return VK_SUCCESS; };\n'
                '    mv.vkQueueSubmit = [](VkQueue, uint32_t, const VkSubmitInfo*, VkFence) -> VkResult { return VK_SUCCESS; };\n'
                '    mv.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult { return VK_SUCCESS; };\n'
                '    mv.vkGetQueryPoolResults = [](VkDevice, VkQueryPool, uint32_t, uint32_t, size_t sz, void* data, VkDeviceSize, VkFlags) -> VkResult { std::memset(data, 0, sz); return VK_SUCCESS; };\n'
                '    RoofPushConstants pc{1u, 0u, 0u, 0u, 1u, 0.0f, 0.0f, 0.0f};\n'
                '    for (int w = 0; w < 2; ++w) { uint64_t wd = 1u; (void)dispatch_timed_us(mv, nullptr, nullptr, nullptr, nullptr, nullptr, true, ~0ULL, 1.0f, nullptr, nullptr, nullptr, pc, 1u, 1, &wd, nullptr); if (wd != 0u) return 9; }\n'
                '    std::vector<TimestampProbeSample> ms;\n'
                '    for (int c = 0; c < 5; ++c) { uint64_t d = 1u; double w_us = 0.0; double g_us = dispatch_timed_us(mv, nullptr, nullptr, nullptr, nullptr, nullptr, true, ~0ULL, 1.0f, nullptr, nullptr, nullptr, pc, 1u, 1, &d, &w_us); ms.push_back(TimestampProbeSample{d, g_us, w_us}); }\n'
                '    if (should_fallback_gpu_timestamps(ms)) { /* ok */ } else return 10;\n'
                '    (void)dispatch_timed_us(mv, nullptr, nullptr, nullptr, nullptr, nullptr, false, ~0ULL, 1.0f, nullptr, nullptr, nullptr, pc, 1u, 1, nullptr, nullptr);\n'
                '    std::cout << "{\\"tm\\":\\"" << json_escape(tm) << "\\",\\"em\\":\\"" << json_escape(em) << "\\",\\"bad\\":\\"" << json_escape(bad) << "\\"}\\n";\n'
                '    return 0;\n}\n', encoding="ascii",
            )
            h_cmd, harness_bin = bmr.build_probe_compile_cmd(harness, root / "utf8_harness")
            if "-O2" in h_cmd:
                h_cmd = [h_cmd[0], "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", *h_cmd[1:]]
            obj_paths = [Path(arg[4:]) for arg in h_cmd if arg.startswith("/Fo:")]
            try:
                hc = subprocess.run(h_cmd, text=True, capture_output=True)
                check(hc.returncode == 0, f"Harness compile failed: {hc.stdout}\n{hc.stderr}")
            finally:
                for op in obj_paths:
                    try:
                        op.unlink(missing_ok=True)
                    except OSError:
                        pass
            h_run = subprocess.run([str(harness_bin)], text=True, capture_output=True)
            check(h_run.returncode == 0, f"Harness run failed: {h_run.stderr}")
            hj = json.loads(h_run.stdout)
            check((hj["tm"], hj["em"], hj["bad"]) == ("GPU\u2122", "A\U0001f680B", "X\ufffdY"), f"Bad UTF-8 escape: {hj}")
        try:
            bmr.resolve_spirv_tool("glslc")
        except RuntimeError:
            return
        spvs = bmr.compile_shaders(root / "spv", validate_spirv=False)
        check(set(spvs.keys()) == set(bmr.SHADER_NAMES), "Compiled shaders mismatch")
        for name, p in spvs.items():
            raw = p.read_bytes()
            check(len(raw) >= 16 and raw[:4] == b"\x03\x02\x23\x07", f"Invalid SPIR-V magic in {name}.spv")
        try:
            spirv_dis = bmr.resolve_spirv_tool("spirv-dis")
        except RuntimeError:
            return
        for name in bmr.SHADER_NAMES:
            dres = subprocess.run([str(spirv_dis), str(spvs[name])], text=True, capture_output=True)
            check(dres.returncode == 0 and "OpAtomicIAdd" in dres.stdout and "OpAtomicXor" not in dres.stdout and "2654435761" in dres.stdout and "%int_4" in dres.stdout, f"spirv-dis check failed for {name}")


def test_stream_read_checksum_all_wg_coverage() -> None:
    src = bmr.SHADERS["stream_read_uvec4"]
    check("0xdeadbeef" not in src and "shared uint sh_xor[256];" in src and "gl_WorkGroupID.x * 0x9e3779b9u" in src, "stream_read_uvec4 contract failed")
    check("Single-dispatch validation checksum returned 0" in (THIS_DIR / "vk_roof_probe.cpp").read_text(encoding="utf-8"), "Missing single-dispatch validation checksum")

    def u32(v: int) -> int:
        return v & 0xFFFFFFFF

    def mix32(x: int) -> int:
        x = u32((x ^ (x >> 16)) * 0x7FEB352D)
        return u32(x ^ (x >> 15))

    def sim(words: list[int], num_wgs: int, mode: int, iter_salt: int = 1) -> int:
        count, sink = len(words) // 4, [0] * 256
        for wg in range(num_wgs):
            sh = [0] * 256
            for lid in range(256):
                gid = wg * 256 + lid
                if mode == 0:
                    pw = ((count + num_wgs - 1) // num_wgs + 255) & ~255
                    a = [0, 0, 0, 0]
                    for idx in range(wg * pw + lid, min(count, (wg + 1) * pw), 256):
                        for k in range(4):
                            a[k] ^= words[idx * 4 + k]
                    h = a[0] ^ a[1] ^ a[2] ^ a[3]
                elif mode == 1:
                    nc = count // 1024
                    cpw = (nc + num_wgs - 1) // num_wgs
                    a = [0, 0, 0, 0]
                    for c in range(wg * cpw, min(nc, (wg + 1) * cpw)):
                        for off in (0, 256, 512, 768):
                            for k in range(4):
                                a[k] ^= words[(c * 1024 + lid + off) * 4 + k]
                    for t in range(nc * 1024 + gid, count, num_wgs * 256):
                        for k in range(4):
                            a[k] ^= words[t * 4 + k]
                    h = a[0] ^ a[1] ^ a[2] ^ a[3]
                elif mode == 2:
                    cnt2 = count * 2
                    nc = cnt2 // 512
                    cpw = (nc + num_wgs - 1) // num_wgs
                    a0 = a1 = 0
                    for c in range(wg * cpw, min(nc, (wg + 1) * cpw)):
                        for off in (0, 256):
                            b = (c * 512 + lid + off) * 2
                            a0, a1 = a0 ^ words[b], a1 ^ words[b + 1]
                    for t in range(nc * 512 + gid, cnt2, num_wgs * 256):
                        a0, a1 = a0 ^ words[t * 2], a1 ^ words[t * 2 + 1]
                    h = a0 ^ a1
                else:
                    stride = num_wgs * 256
                    lim4 = (count - stride * 3) if count > stride * 3 else 0
                    a, idx = [0, 0, 0, 0], gid
                    while idx < lim4:
                        for off in (0, stride, stride * 2, stride * 3):
                            for k in range(4):
                                a[k] ^= words[(idx + off) * 4 + k]
                        idx += stride * 4
                    while idx < count:
                        for k in range(4):
                            a[k] ^= words[idx * 4 + k]
                        idx += stride
                    h = a[0] ^ a[1] ^ a[2] ^ a[3]
                sh[lid] = mix32(h ^ u32(gid * 2654435761))
            s = 0
            for i in range(32):
                s ^= sh[i] ^ sh[i + 32] ^ sh[i + 64] ^ sh[i + 96] ^ sh[i + 128] ^ sh[i + 160] ^ sh[i + 192] ^ sh[i + 224]
            x = mix32(s ^ u32(iter_salt * 2654435761) ^ u32(wg * 0x9E3779B9))
            sink[wg & 255] = u32(sink[wg & 255] + (0x80000001 if (wg == 0 and x == 0) else x))
        any_nz, ck = False, 2166136261
        for val in sink:
            any_nz = any_nz or val != 0
            ck = u32((ck ^ val) * 16777619)
        return 0 if not any_nz else (1 if ck == 0 else ck)

    num_wgs = 8
    base = []
    for i in range(num_wgs * 1024 * 4):
        h = u32(i * 747796405 + 2891336453 + 1)
        h = u32(((h >> ((h >> 28) + 4)) ^ h) * 277803737)
        base.append(0x3F000000 | (u32((h >> 22) ^ h) & 0x007FFFFF))
    for mode in (0, 1, 2, 3):
        bck = sim(base, num_wgs, mode)
        check(bck != 0, f"mode {mode} produced zero checksum")
        for twg, tlane in ((1, 17), (3, 129), (7, 255)):
            mut = list(base)
            mut[(twg * 1024 + tlane) * 4 + 2] ^= 1
            check(sim(mut, num_wgs, mode) != bck, f"mode {mode} WG {twg} lane {tlane} unchanged")
        pa, pb = list(base), list(base)
        pa[4166], pb[4166] = 0x3F00BD03, 0x3F013F82
        check(sim(pa, num_wgs, mode) != sim(pb, num_wgs, mode), f"mode {mode} word 4166 collided")


_ALL_SUITES = (
    test_zero_bare_asserts_and_clean_paths, test_resolve_spirv_tool_precedence,
    test_receipt_validation_and_negative_mutations, test_physics_saturation_calibration,
    test_fake_probe_cli_e2e, test_real_cpp_and_shader_compile, test_stream_read_checksum_all_wg_coverage,
)


class TestBenchMemoryRoof(unittest.TestCase):
    def test_all_suites(self) -> None:
        for fn in _ALL_SUITES:
            with self.subTest(suite=fn.__name__):
                fn()


def main() -> int:
    for fn in _ALL_SUITES:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"test_bench_memory_roof: ALL {len(_ALL_SUITES)} SUITES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
