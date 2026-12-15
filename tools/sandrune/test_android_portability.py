#!/usr/bin/env python3
"""Comprehensive mocked unit tests for Sandrune Android native support (PR #37)."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_SANDRUNE = REPO_ROOT / "tools/sandrune"
if str(TOOLS_SANDRUNE) not in sys.path:
    sys.path.insert(0, str(TOOLS_SANDRUNE))

import bench_memory_roof as bmr  # noqa: E402
import test_bench_memory_roof as tbmr  # noqa: E402
from tools.sandrune.evolve import hardware_eval as he  # noqa: E402
from tools.sandrune.evolve.device_profiles import DeviceProfile  # noqa: E402
from tools.sandrune.evolve.glsl_emitter import EmittedShader  # noqa: E402
from tools.sandrune.evolve.kernel_space import KernelGenome  # noqa: E402


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def expect_raises(fn: Callable[[], Any], label: str) -> None:
    try:
        fn()
    except Exception:
        return
    fail(f"Expected exception for negative case {label!r}, but succeeded")


def _make_adreno_profile() -> DeviceProfile:
    return DeviceProfile(
        name="unseen_adreno_750",
        vendor="qualcomm",
        arch="QUALCOMM_ADRENO",
        vulkan_vendor_id=0x5143,
        warp_size=64,
        min_subgroup_size=64,
        max_subgroup_size=64,
        max_workgroup_size=1024,
        max_shmem_bytes=32768,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=65536,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,
        warp_alloc_granularity=1,
        max_regs_per_thread=128,
        sm_count=12,
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=True,
        fp16_dot2=True,
        fp16_support=True,
        peak_bw_gbs=68.0,
        peak_fp16_tflops=3.2,
        cache_line_bytes=128,
        vram_guard_mib=256.0,
        notes="Synthetic Qualcomm Adreno 750 test profile.",
    )


def _make_stub_genome() -> KernelGenome:
    return KernelGenome(
        device_profile="unseen_adreno_750",
        op="mul_mm_scalar",
        quant_type="q4_0",
        bm=64,
        bn=64,
        bk=32,
        wm=32,
        wn=32,
        block_size=128,
        warp_size=64,
    )


def test_android_vulkan_loader_ordering_and_guards() -> None:
    for rel in ("tools/sandrune/vk_roof_probe.cpp", "tools/sandrune/evolve/vk_runner.cpp"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m_init = re.search(r"void\s+init_global\(\)\s*\{(?P<body>.*?)load\(vkCreateInstance", src, re.S)
        check(m_init is not None, f"Could not find init_global() in {rel}")
        body = m_init.group("body")
        idx_android = body.find("#ifdef __ANDROID__")
        idx_so = body.find('"libvulkan.so"')
        idx_so1 = body.find('"libvulkan.so.1"')
        check(idx_android >= 0, f"Missing #ifdef __ANDROID__ guard in {rel}")
        check(idx_so > idx_android, f"Missing libvulkan.so under #ifdef __ANDROID__ in {rel}")
        check(idx_so1 > idx_so, f"libvulkan.so must appear BEFORE libvulkan.so.1 on __ANDROID__ in {rel}")

    vk_cpp = (REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    m_cache = re.search(r"XDG_CACHE_HOME(?P<blk>.*?)vk_pipeline_cache_", vk_cpp, re.S)
    check(m_cache is not None, "Could not locate pipeline cache dir block in ggml-vulkan.cpp")
    blk = m_cache.group("blk")
    check("#ifdef __ANDROID__" in blk, "Missing #ifdef __ANDROID__ cache dir fallback in ggml-vulkan.cpp")
    check('getenv("TMPDIR")' in blk, "Missing TMPDIR fallback under __ANDROID__ in ggml-vulkan.cpp")
    check('"/data/local/tmp/sandrune"' in blk, "Missing /data/local/tmp/sandrune fallback in ggml-vulkan.cpp")

    engram_hpp = (REPO_ROOT / "src/models/kyanite_engram_v2.hpp").read_text(encoding="utf-8")
    check("defined(__ANDROID__)" in engram_hpp, "kyanite_engram_v2.hpp should explicitly guard __ANDROID__ POSIX mmap")


def test_adb_target_parsing_and_injection_rejection() -> None:
    for parse_fn, label in (
        (he.parse_adb_target, "hardware_eval"),
        (bmr.parse_adb_target, "bench_memory_roof"),
    ):
        check(parse_fn("adb:default") is None, f"{label}: adb:default must resolve to None serial")
        check(parse_fn("adb:R5CX123456") == "R5CX123456", f"{label}: USB serial parse failed")
        check(parse_fn("adb:emulator-5554") == "emulator-5554", f"{label}: emulator serial parse failed")
        check(parse_fn("adb:192.168.1.42:5555") == "192.168.1.42:5555", f"{label}: TCP serial parse failed")

        bad_targets = [
            "",
            "gpu-worker",
            "adb:",
            "adb:-s",
            "adb:--help",
            "adb:foo;rm -rf /",
            "adb:foo|id",
            "adb:foo&id",
            "adb:$(whoami)",
            "adb:`id`",
            "adb:foo bar",
            "adb:foo\nbar",
            "adb:foo\rbar",
            "adb:foo\x00bar",
            "adb:../escape",
            "adb:a/b",
            "adb:foo'bar",
            'adb:foo"bar',
        ]
        for bad in bad_targets:
            expect_raises(lambda b=bad, fn=parse_fn: fn(b), f"{label} bad target {bad!r}")

    expect_raises(lambda: he._validate_safe_filename("../evil.spv"), "traversal spv filename")
    expect_raises(lambda: he._validate_safe_filename("a;id.spv"), "shell metachar spv filename")
    expect_raises(lambda: he._validate_adb_remote_path("/etc/passwd"), "remote path outside sandbox")
    expect_raises(lambda: he._validate_adb_remote_path("/data/local/tmp/sandrune-evolve/../x"), "remote path traversal")
    expect_raises(lambda: bmr._validate_adb_remote_dir("/etc/passwd"), "bmr remote dir outside sandbox")
    expect_raises(lambda: bmr._validate_adb_remote_dir("/data/local/tmp/sandrune-evolve;id"), "bmr remote dir injection")


def test_hardware_eval_adb_transport_e2e_mocked() -> None:
    he._RUNNER_READY_HOSTS.clear()
    he._UPLOADED_SPVS.clear()

    he.assert_safe_target("adb:default", 0)
    he.assert_safe_target("adb:R5CX123456", 0)
    expect_raises(lambda: he.assert_safe_target("adb:bad;id", 0), "assert_safe_target adb injection")
    expect_raises(lambda: he.assert_safe_target("adb:default", 2), "assert_safe_target invalid gpu_index")

    # 1. check_remote_safety success + failure modes
    ok_health_out = "up 1 day\n12000,4096\nTEMP_MC=38500\n__PROCS__\n"
    seen_cmds: list[list[str]] = []

    def fake_health_ok(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=ok_health_out, stderr="")

    with mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_health_ok):
        info = he.check_remote_safety("adb:R5CX123456", gpu_index=0)
    check(info["transport"] == "adb", "Expected adb transport metadata")
    check(info["ram_avail_mib"] == 4096, f"Unexpected ram_avail_mib: {info}")
    check(abs(float(info["max_temp_c"]) - 38.5) < 1e-6, f"Unexpected max_temp_c: {info}")
    check(seen_cmds[0][:4] == ["adb", "-s", "R5CX123456", "shell"], f"Unexpected adb cmd: {seen_cmds[0]}")
    check("/proc/meminfo" in seen_cmds[0][4] and "thermal_zone*/temp" in seen_cmds[0][4], "Health probe missing meminfo/thermal")

    # Low MemAvailable guard
    low_mem_out = "up 1 day\n12000,200\nTEMP_MC=35000\n__PROCS__\n"
    with mock.patch(
        "tools.sandrune.evolve.hardware_eval.subprocess.run",
        return_value=subprocess.CompletedProcess(["adb"], 0, stdout=low_mem_out, stderr=""),
    ):
        expect_raises(lambda: he.check_remote_safety("adb:default", gpu_index=0), "adb low MemAvailable")

    # Over-temperature guard
    hot_out = "up 1 day\n12000,4096\nTEMP_MC=63000\n__PROCS__\n"
    with mock.patch(
        "tools.sandrune.evolve.hardware_eval.subprocess.run",
        return_value=subprocess.CompletedProcess(["adb"], 0, stdout=hot_out, stderr=""),
    ):
        expect_raises(lambda: he.check_remote_safety("adb:default", gpu_index=0), "adb thermal over limit")

    # Conflicting process guard
    conflict_out = "up 1 day\n12000,4096\nTEMP_MC=38000\n__PROCS__\nshell 1234 1 vk_runner\n"
    with mock.patch(
        "tools.sandrune.evolve.hardware_eval.subprocess.run",
        return_value=subprocess.CompletedProcess(["adb"], 0, stdout=conflict_out, stderr=""),
    ):
        expect_raises(lambda: he.check_remote_safety("adb:default", gpu_index=0), "adb conflicting vk_runner")

    # 2. End-to-end mocked run_remote_eval & run_remote_abba via adb push + adb shell + adb pull
    with tempfile.TemporaryDirectory(prefix="sr_android_test_") as td:
        td_path = Path(td)
        fake_bin = td_path / "vk_runner"
        fake_bin.write_bytes(b"\x7fELFandroid_stub")
        fake_spv = td_path / "cand_q4_0.spv"
        fake_spv.write_bytes(b"\x03\x02\x23\x07" * 16)

        prof = _make_adreno_profile()
        genome = _make_stub_genome()
        emitted = EmittedShader(
            genome_id="stub_adreno_q4_0",
            spv_path=fake_spv,
            glsl_path=td_path / "cand_q4_0.comp",
            spec_constants=[64, 64, 32],
            workgroup_size=(128, 1, 1),
            wg_denoms=(64, 64, 1),
            target_env="vulkan1.3",
            glslc_opt=True,
            spirv_valid=True,
            validation_msg="ok",
            stats=None,
            spv_sha256="b" * 64,
        )

        eval_payload = {
            "device_name": "Adreno (TM) 750",
            "parity_ok": True,
            "nmse": 1e-6,
            "max_abs": 1e-3,
            "max_rel": 1e-3,
            "nan_inf": 0,
            "median_us": 420.5,
            "gflops": 310.2,
            "vram_peak_mib": 12.5,
            "samples_us": [418.0, 420.5, 422.0],
        }
        abba_payload = {
            "device_name": "Adreno (TM) 750",
            "ab_parity_ok": True,
            "max_ab_diff": 0.0,
            "speedup_pct": 8.5,
            "vram_peak_mib": 12.5,
            "samples_a_us": [450.0, 452.0, 449.0],
            "samples_b_us": [415.0, 416.0, 414.0],
            "a": {"parity_ok": True, "nmse": 1e-6, "median_us": 450.0, "gflops": 290.0},
            "b": {"parity_ok": True, "nmse": 1e-6, "median_us": 415.0, "gflops": 315.0},
        }

        calls: list[list[str]] = []
        active_payload: dict[str, Any] = eval_payload

        def fake_adb_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(list(cmd))
            if "pull" in cmd:
                local_dst = Path(cmd[-1])
                local_dst.write_text(json.dumps(active_payload) + "\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="1 file pulled", stderr="")
            if "shell" in cmd and "wc -c" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="0\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.dict(os.environ, {he.ADB_LOCAL_BIN_ENV: str(fake_bin)}), mock.patch(
            "tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_adb_run
        ):
            ev = he.run_remote_eval(genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof)
            check(ev.ok and ev.parity_ok, f"Mocked adb run_remote_eval failed: {ev}")
            check(abs(ev.median_us - 420.5) < 1e-6, f"Unexpected eval median_us: {ev.median_us}")

            active_payload = abba_payload
            ab = he.run_remote_abba(
                genome, emitted, genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof
            )
            check(ab.ok and ab.a_parity_ok and ab.b_parity_ok, f"Mocked adb run_remote_abba failed: {ab}")
            check(abs(ab.speedup_pct - 8.5) < 1e-6, f"Unexpected abba speedup_pct: {ab.speedup_pct}")

        push_cmds = [c for c in calls if "push" in c]
        pull_cmds = [c for c in calls if "pull" in c]
        shell_eval_cmds = [c for c in calls if "shell" in c and "--mode eval" in c[-1]]
        check(len(push_cmds) >= 2, f"Expected adb push for runner + spv, got {push_cmds}")
        check(len(pull_cmds) == 2, f"Expected 2 adb pull calls (eval + abba), got {len(pull_cmds)}")
        check(len(shell_eval_cmds) == 1, f"Expected 1 adb shell eval call, got {shell_eval_cmds}")
        check("/proc/meminfo" in shell_eval_cmds[0][-1] and "thermal_zone*/temp" in shell_eval_cmds[0][-1], "Inline safety guard missing")

        # Thermal exit 93 handling
        def fake_adb_thermal_fail(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            if "shell" in cmd and "--mode eval" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 93, stdout="", stderr="THERMAL_HIGH:64000")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.dict(os.environ, {he.ADB_LOCAL_BIN_ENV: str(fake_bin)}), mock.patch(
            "tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_adb_thermal_fail
        ):
            expect_raises(
                lambda: he.run_remote_eval(genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof),
                "adb inline thermal guard exit 93",
            )


def test_bench_memory_roof_adb_transport_mocked() -> None:
    valid_receipt = tbmr.make_valid_receipt()
    valid_receipt["device"]["name"] = "Adreno (TM) 750"
    valid_receipt["device"]["vendor"] = "qualcomm"

    # Negative health checks
    with mock.patch(
        "bench_memory_roof.subprocess.run",
        return_value=subprocess.CompletedProcess(["adb"], 0, stdout="8192,256\nTEMP_MC=36000\n", stderr=""),
    ):
        expect_raises(lambda: bmr.check_adb_device_health("adb:default", min_avail_mib=512), "bmr low mem")

    with mock.patch(
        "bench_memory_roof.subprocess.run",
        return_value=subprocess.CompletedProcess(["adb"], 0, stdout="8192,4096\nTEMP_MC=65000\n", stderr=""),
    ):
        expect_raises(lambda: bmr.check_adb_device_health("adb:default", max_temp_c=55.0), "bmr hot thermal")

    with tempfile.TemporaryDirectory(prefix="sr_bmr_adb_") as td:
        td_path = Path(td)
        fake_probe = td_path / "vk_roof_probe"
        fake_probe.write_bytes(b"\x7fELFroof")
        spv_dir = td_path / "spv"
        spv_dir.mkdir()
        for name in bmr.SHADER_NAMES:
            (spv_dir / f"{name}.spv").write_bytes(b"\x03\x02\x23\x07" * 8)

        calls: list[list[str]] = []

        def fake_bmr_adb(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(list(cmd))
            if "shell" in cmd and "/proc/meminfo" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="12000,4096\nTEMP_MC=39000\n", stderr="")
            if "pull" in cmd:
                Path(cmd[-1]).write_text(json.dumps(valid_receipt) + "\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="1 file pulled", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch("bench_memory_roof.subprocess.run", side_effect=fake_bmr_adb):
            got = bmr.run_probe(
                adb_target="adb:R5CX123456",
                device=0,
                size_mib=64,
                reps=11,
                warmup=3,
                iters=3,
                probe_bin=fake_probe,
                spv_dir=spv_dir,
                spec_gbs=68.0,
            )
        check(got["schema_version"] == bmr.SCHEMA_VERSION, "Invalid pulled receipt schema")
        check(got["device"]["name"] == "Adreno (TM) 750", "Device name mismatch in pulled receipt")
        check("calibration" in got, "Expected calibration block in adb run_probe output")
        pushes = [c for c in calls if "push" in c]
        pulls = [c for c in calls if "pull" in c]
        check(len(pushes) == 1 + len(bmr.SHADER_NAMES), f"Expected 6 adb pushes, got {len(pushes)}")
        check(len(pulls) == 1, f"Expected 1 adb pull, got {len(pulls)}")
        check(all(c[:3] == ["adb", "-s", "R5CX123456"] for c in calls), "Expected -s serial on all adb calls")


def test_build_android_script_syntax_and_dry_run() -> None:
    script = REPO_ROOT / "mobile/android/build_android.sh"
    check(script.is_file(), f"Missing {script}")

    bn = subprocess.run(["bash", "-n", str(script)], text=True, capture_output=True)
    check(bn.returncode == 0, f"bash -n failed: {bn.stderr}")

    dr = subprocess.run([str(script), "--dry-run"], text=True, capture_output=True)
    check(dr.returncode == 0, f"build_android.sh --dry-run failed: {dr.stderr}\n{dr.stdout}")
    out = dr.stdout
    for token in (
        "-DANDROID_ABI=arm64-v8a",
        "-DANDROID_PLATFORM=android-28",
        "-DGGML_VULKAN=ON",
        "-DBUILD_SHARED_LIBS=ON",
        "sandrune_jni",
        "vk_runner",
        "vk_roof_probe",
    ):
        check(token in out, f"build_android.sh --dry-run missing {token!r}:\n{out}")

    po = subprocess.run([str(script), "--dry-run", "--probes-only"], text=True, capture_output=True)
    check(po.returncode == 0, f"--probes-only --dry-run failed: {po.stderr}")
    check("-DSANDRUNE_ANDROID_BUILD_JNI=OFF" in po.stdout, "--probes-only should disable JNI target")

    for bad_args in (
        ["--dry-run", "--abi", "mips64"],
        ["--dry-run", "--platform", "android-21"],
        ["--dry-run", "--platform", "android-28;id"],
        ["--dry-run", "--jobs", "0"],
    ):
        bad = subprocess.run([str(script), *bad_args], text=True, capture_output=True)
        check(bad.returncode != 0, f"build_android.sh should reject {bad_args}")


def test_jni_kotlin_gradle_contracts() -> None:
    jni_cpp = (REPO_ROOT / "mobile/android/jni/sandrune_jni.cpp").read_text(encoding="utf-8")
    kt = (REPO_ROOT / "mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneEngine.kt").read_text(encoding="utf-8")
    cmake = (REPO_ROOT / "mobile/android/CMakeLists.txt").read_text(encoding="utf-8")
    gradle = (REPO_ROOT / "mobile/android/build.gradle.kts").read_text(encoding="utf-8")
    settings = (REPO_ROOT / "mobile/android/settings.gradle.kts").read_text(encoding="utf-8")
    manifest = (REPO_ROOT / "mobile/android/src/main/AndroidManifest.xml").read_text(encoding="utf-8")

    for sym in (
        "Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeInit",
        "Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeGenerate",
        "Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeGetMemoryInfo",
        "Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeFree",
    ):
        check(sym in jni_cpp, f"Missing JNI symbol {sym} in sandrune_jni.cpp")

    for tok in (
        "/proc/meminfo",
        "MemAvailable:",
        "KYANITE_ENGRAM_PATH",
        "LlamaModelDeleter",
        "LlamaContextDeleter",
        "ScopedJniUtfChars",
        "llama_batch_ext_init",
        "llama_process",
        "handle <= 0",
    ):
        check(tok in jni_cpp, f"Missing required JNI safety/API construct {tok!r}")

    for tok in (
        "package tech.kyanitelabs.sandrune",
        'System.loadLibrary("sandrune_jni")',
        "external fun nativeInit",
        "external fun nativeGenerate",
        "external fun nativeGetMemoryInfo",
        "external fun nativeFree",
    ):
        check(tok in kt, f"Missing Kotlin contract token {tok!r} in SandruneEngine.kt")

    check("add_library(sandrune_jni SHARED" in cmake, "CMakeLists.txt missing sandrune_jni target")
    check("add_executable(vk_runner" in cmake, "CMakeLists.txt missing vk_runner target")
    check("add_executable(vk_roof_probe" in cmake, "CMakeLists.txt missing vk_roof_probe target")
    check('namespace = "tech.kyanitelabs.sandrune"' in gradle, "build.gradle.kts namespace mismatch")
    check("minSdk = 28" in gradle, "build.gradle.kts must set minSdk = 28")
    check('"arm64-v8a"' in gradle, "build.gradle.kts must target arm64-v8a")
    check("-DGGML_VULKAN=ON" in gradle, "build.gradle.kts missing -DGGML_VULKAN=ON")
    check('rootProject.name = "sandrune-android"' in settings, "settings.gradle.kts missing rootProject.name")
    check("android.hardware.vulkan.version" in manifest, "AndroidManifest.xml missing vulkan feature declaration")


def test_android_ci_workflow_pins_and_permissions() -> None:
    wf_path = REPO_ROOT / ".github/workflows/sandrune-android.yml"
    check(wf_path.is_file(), f"Missing workflow {wf_path}")
    wf = wf_path.read_text(encoding="utf-8")

    check("runs-on: ubuntu-24.04" in wf, "Workflow must run on ubuntu-24.04")
    check(re.search(r"(?m)^permissions:\s*\n\s+contents:\s*read\s*$", wf) is not None, "Missing top-level permissions: contents: read")
    check(": write" not in wf, "Workflow must not request write permissions")
    check("paths:" in wf, "Workflow must be path-filtered")

    uses_lines = re.findall(r"^\s*-\s*uses:\s*([^\s#]+)", wf, re.M)
    check(len(uses_lines) >= 2, f"Expected at least 2 actions in workflow, found {uses_lines}")
    for ref in uses_lines:
        check(
            re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}", ref) is not None,
            f"GitHub Action must be pinned to 40-char hex SHA: {ref!r}",
        )

    for tok in (
        "ANDROID_NDK_LATEST_HOME",
        "ANDROID_NDK_HOME",
        "aarch64-linux-android28-clang++",
        "vk_runner",
        "vk_roof_probe",
        "test-kyanite-engram-v2",
        "readelf -h",
        "AArch64",
        "python3 tools/sandrune/test_android_portability.py",
        "python3 -O tools/sandrune/test_android_portability.py",
    ):
        check(tok in wf, f"Workflow missing required token {tok!r}")


def test_ssh_non_regression_and_hygiene() -> None:
    # SSH host safety remains 100% intact
    for bad in ("localhost", "127.0.0.1", "blocked-host", "", "unconfigured-ssh-box"):
        expect_raises(lambda b=bad: he.assert_safe_target(b, 1), f"ssh bad host {bad!r}")
    he.assert_safe_target(he.REMOTE_HOST, 1)
    he.assert_safe_target(he.REMOTE_HOST, 0)

    # Zero bare ast.Assert in production Python + this test suite
    for rel in (
        "tools/sandrune/evolve/hardware_eval.py",
        "tools/sandrune/bench_memory_roof.py",
        "tools/sandrune/test_android_portability.py",
    ):
        p = REPO_ROOT / rel
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        check(len(asserts) == 0, f"Disallowed bare assert in {rel} at lines {asserts}")

    # Strict ASCII + zero Law-4 host path leaks across all PR #37 files
    pr_files = (
        "mobile/android/CMakeLists.txt",
        "mobile/android/build_android.sh",
        "mobile/android/jni/sandrune_jni.cpp",
        "mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneEngine.kt",
        "mobile/android/build.gradle.kts",
        "mobile/android/settings.gradle.kts",
        "mobile/android/src/main/AndroidManifest.xml",
        ".github/workflows/sandrune-android.yml",
        "tools/sandrune/evolve/hardware_eval.py",
        "tools/sandrune/bench_memory_roof.py",
        "tools/sandrune/test_android_portability.py",
    )
    for rel in pr_files:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for idx, ch in enumerate(txt):
            check(ord(ch) < 128, f"Non-ASCII byte {ord(ch)} in {rel} at offset {idx}")
        if rel != "tools/sandrune/test_android_portability.py":
            leak = re.search(r"(?:/home/|/Users/)", txt)
            check(leak is None, f"Host path leak in {rel}: {leak.group(0) if leak else ''}")


def main() -> int:
    tests = (
        test_android_vulkan_loader_ordering_and_guards,
        test_adb_target_parsing_and_injection_rejection,
        test_hardware_eval_adb_transport_e2e_mocked,
        test_bench_memory_roof_adb_transport_mocked,
        test_build_android_script_syntax_and_dry_run,
        test_jni_kotlin_gradle_contracts,
        test_android_ci_workflow_pins_and_permissions,
        test_ssh_non_regression_and_hygiene,
    )
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"ALL ANDROID PORTABILITY TESTS PASSED ({len(tests)}/{len(tests)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
