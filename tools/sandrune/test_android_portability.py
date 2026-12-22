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
import unittest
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
        check(parse_fn("adb:192.0.2.42:5555") == "192.0.2.42:5555", f"{label}: TCP serial parse failed")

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
    expect_raises(lambda: he._validate_adb_remote_path("/data/local/tmp/sandrune-evolve;id"), "remote path shell injection")
    expect_raises(lambda: he._validate_adb_remote_path("/data/local/tmp/sandrune-evolve/$(id)"), "remote path subshell injection")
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
            if "shell" in cmd and "__SANDRUNE_RC__" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="\n__SANDRUNE_RC__=0\n", stderr="")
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

        # Thermal exit 93 handling + try/finally remote JSON cleanup on failure
        fail_calls: list[list[str]] = []

        def fake_adb_thermal_fail(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            fail_calls.append(list(cmd))
            if "shell" in cmd and "--mode eval" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 93, stdout="\n__SANDRUNE_RC__=93\n", stderr="THERMAL_HIGH:64000")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.dict(os.environ, {he.ADB_LOCAL_BIN_ENV: str(fake_bin)}), mock.patch(
            "tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_adb_thermal_fail
        ):
            expect_raises(
                lambda: he.run_remote_eval(genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof),
                "adb inline thermal guard exit 93",
            )
        check(
            any("shell" in c and c[-1].startswith("rm -f ") for c in fail_calls),
            f"Expected remote JSON cleanup rm -f in finally block after thermal failure: {fail_calls}",
        )

        # Legacy adb (returncode == 0) carrying __SANDRUNE_RC__=92 (RAM_LOW) and 91 (CONFLICT)
        for legacy_rc, stderr_msg, label in (
            (92, "RAM_LOW:128", "legacy adb rc=0 with __SANDRUNE_RC__=92"),
            (91, "CONFLICT:vk_runner", "legacy adb rc=0 with __SANDRUNE_RC__=91"),
            (93, "THERMAL_HIGH:66000", "legacy adb rc=0 with __SANDRUNE_RC__=93"),
        ):
            legacy_calls: list[list[str]] = []

            def fake_legacy_adb(
                cmd: list[str],
                _rc: int = legacy_rc,
                _err: str = stderr_msg,
                _log: list[list[str]] = legacy_calls,
                **_kwargs: Any,
            ) -> subprocess.CompletedProcess[str]:
                _log.append(list(cmd))
                if "shell" in cmd and "--mode eval" in cmd[-1]:
                    return subprocess.CompletedProcess(cmd, 0, stdout=f"\n__SANDRUNE_RC__={_rc}\n", stderr=_err)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {he.ADB_LOCAL_BIN_ENV: str(fake_bin)}), mock.patch(
                "tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_legacy_adb
            ):
                expect_raises(
                    lambda: he.run_remote_eval(genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof),
                    label,
                )
            check(
                any("shell" in c and c[-1].startswith("rm -f ") for c in legacy_calls),
                f"Expected remote JSON cleanup rm -f after {label}: {legacy_calls}",
            )

        # Missing __SANDRUNE_RC__ sentinel with returncode == 0 must fail closed and still clean up
        missing_sentinel_calls: list[list[str]] = []

        def fake_missing_sentinel(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            missing_sentinel_calls.append(list(cmd))
            if "shell" in cmd and "--mode eval" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="truncated output without sentinel\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.dict(os.environ, {he.ADB_LOCAL_BIN_ENV: str(fake_bin)}), mock.patch(
            "tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_missing_sentinel
        ):
            ev_missing = he.run_remote_eval(genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof)
            check(not ev_missing.ok, "Missing __SANDRUNE_RC__ sentinel must fail closed")
            check("__SANDRUNE_RC__" in ev_missing.error, f"Expected missing sentinel error, got {ev_missing.error!r}")
        check(
            any("shell" in c and c[-1].startswith("rm -f ") for c in missing_sentinel_calls),
            "Expected remote JSON cleanup rm -f when sentinel is missing",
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
            if "shell" in cmd and "__SANDRUNE_RC__" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="\n__SANDRUNE_RC__=0\n", stderr="")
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

        # Legacy adb rc=0 with __SANDRUNE_RC__=1 and missing sentinel must fail closed + clean up remote JSON
        for mode_label, probe_stdout in (
            ("bmr legacy adb rc=0 with __SANDRUNE_RC__=1", "\n__SANDRUNE_RC__=1\n"),
            ("bmr missing __SANDRUNE_RC__ sentinel", "no sentinel\n"),
        ):
            fail_calls: list[list[str]] = []

            def fake_bmr_fail(
                cmd: list[str],
                _out: str = probe_stdout,
                _log: list[list[str]] = fail_calls,
                **_kwargs: Any,
            ) -> subprocess.CompletedProcess[str]:
                _log.append(list(cmd))
                if "shell" in cmd and "/proc/meminfo" in cmd[-1]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="12000,4096\nTEMP_MC=39000\n", stderr="")
                if "shell" in cmd and "__SANDRUNE_RC__" in cmd[-1]:
                    return subprocess.CompletedProcess(cmd, 0, stdout=_out, stderr="probe error")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("bench_memory_roof.subprocess.run", side_effect=fake_bmr_fail):
                expect_raises(
                    lambda: bmr.run_probe(
                        adb_target="adb:R5CX123456",
                        device=0,
                        size_mib=64,
                        reps=11,
                        warmup=3,
                        iters=3,
                        probe_bin=fake_probe,
                        spv_dir=spv_dir,
                    ),
                    mode_label,
                )
            check(
                any("shell" in c and c[-1].startswith("rm -f ") for c in fail_calls),
                f"Expected remote JSON rm -f cleanup in finally block for {mode_label}: {fail_calls}",
            )


def test_adb_shell_snippets_posix_no_awk() -> None:
    scripts = {
        "hardware_eval._adb_mem_and_thermal_probe_cmd": he._adb_mem_and_thermal_probe_cmd(),
        "hardware_eval._adb_inline_safety_prefix": he._adb_inline_safety_prefix(512, 55.0),
        "bench_memory_roof._adb_health_probe_cmd": bmr._adb_health_probe_cmd(),
    }
    for name, script in scripts.items():
        check("awk" not in script, f"Disallowed awk dependency in {name}: {script!r}")
        check("((ps" not in script, f"Disallowed mksh (( ambiguity in {name}: {script!r}")
        check("while IFS=' ' read -r k v _; do" in script, f"Missing POSIX /proc/meminfo loop in {name}")
        check("head -n 1" in script, f"Missing head -n 1 thermal read in {name}")
        check("''|'-'|*[!0-9-]*|?*-*" in script, f"Missing hardened integer thermal validation in {name}")
        sh_chk = subprocess.run(["sh", "-n"], input=script, text=True, capture_output=True)
        check(sh_chk.returncode == 0, f"POSIX sh -n syntax failure in {name}: {sh_chk.stderr}")

    check(
        "{ ps -A 2>/dev/null || ps; } | grep '[v]k_runner' || true" in scripts["hardware_eval._adb_mem_and_thermal_probe_cmd"],
        "Missing POSIX brace group ps check in _adb_mem_and_thermal_probe_cmd",
    )
    check(
        "{ ps -A 2>/dev/null || ps; } | grep '[v]k_runner' || true" in scripts["hardware_eval._adb_inline_safety_prefix"],
        "Missing POSIX brace group ps conflict check (rc 91) in _adb_inline_safety_prefix",
    )
    check("exit 91" in scripts["hardware_eval._adb_inline_safety_prefix"], "Missing exit 91 conflict guard in _adb_inline_safety_prefix")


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
        "mparams.engram_path",
        "LlamaModelDeleter",
        "LlamaContextDeleter",
        "ScopedJniUtfChars",
        "utf8_to_utf16",
        "env->NewString(",
        "0xFFFD",
        "0xD800",
        "0xDC00",
        "-static_cast<int64_t>",
        "std::isdigit(static_cast<unsigned char>(env_val[0]))",
        "llama_batch_ext_init",
        "llama_process",
        "handle <= 0",
    ):
        check(tok in jni_cpp, f"Missing required JNI safety/API construct {tok!r}")

    check("NewStringUTF" not in jni_cpp, "sandrune_jni.cpp must use UTF-16 NewString instead of NewStringUTF")
    check(jni_cpp.count("catch (const std::exception") >= 4, "All 4 JNI entrypoints must catch std::exception")
    check(jni_cpp.count("catch (...)") >= 4, "All 4 JNI entrypoints must have catch (...) guard")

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
        "sandrune_jni.cpp",
        "build_android.sh",
        "libsandrune_jni.so",
        "-fsyntax-only",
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


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int]:
    """Return substring inside balanced parens starting at open_idx and index of closing ')'."""
    depth = 0
    in_str = False
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[open_idx + 1 : i], i
        i += 1
    fail(f"Unbalanced '(' starting at offset {open_idx}")
    return "", n


def _split_top_level_args(arg_text: str) -> list[str]:
    """Split comma-separated Kotlin arguments while ignoring nested parens/brackets/strings."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str = False
    i = 0
    n = len(arg_text)
    while i < n:
        ch = arg_text[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(arg_text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                buf.append(ch)
            elif ch in "([{":
                depth += 1
                buf.append(ch)
            elif ch in ")]}":
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                part = "".join(buf).strip()
                if part:
                    parts.append(part)
                buf = []
            else:
                buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def test_silicon_kernel_record_and_ui_lifecycle_contracts() -> None:
    kt_root = REPO_ROOT / "mobile/android/kotlin"
    state_kt = (kt_root / "tech/kyanitelabs/sandrune/ui/SandruneMobileState.kt").read_text(encoding="utf-8")
    app_kt = (kt_root / "tech/kyanitelabs/sandrune/ui/SandruneMobileApp.kt").read_text(encoding="utf-8")

    # 1. Extract declared constructor parameters of data class SiliconKernelRecord
    decl_match = re.search(r"\bdata\s+class\s+SiliconKernelRecord\s*\(", state_kt)
    check(decl_match is not None, "Could not locate data class SiliconKernelRecord declaration")
    assert_open_idx = decl_match.end() - 1 if decl_match is not None else 0
    decl_body, _ = _extract_balanced_parens(state_kt, assert_open_idx)
    declared_params = set(re.findall(r"\b(?:val|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", decl_body))
    check(
        declared_params
        == {"id", "kernelName", "bandwidthGBs", "roofPercent", "dramReferenceGBs", "isSLCCacheAssisted"},
        f"Unexpected SiliconKernelRecord declared params: {sorted(declared_params)}",
    )

    # 2. Verify every SiliconKernelRecord(...) call in mobile/android/kotlin/ uses only declared named params
    call_count = 0
    for kt_file in sorted(kt_root.rglob("*.kt")):
        src = kt_file.read_text(encoding="utf-8")
        for m in re.finditer(r"\bSiliconKernelRecord\s*\(", src):
            prefix = src[max(0, m.start() - 32) : m.start()]
            if re.search(r"\bdata\s+class\s+$", prefix):
                continue
            call_count += 1
            arg_text, _ = _extract_balanced_parens(src, m.end() - 1)
            for arg in _split_top_level_args(arg_text):
                named = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", arg)
                if named is not None:
                    pname = named.group(1)
                    check(
                        pname in declared_params,
                        f"Invalid named argument {pname!r} in SiliconKernelRecord(...) call in {kt_file.relative_to(REPO_ROOT)}",
                    )
    check(call_count >= 2, f"Expected >= 2 SiliconKernelRecord(...) calls (default + fallback), found {call_count}")

    # 3. Android controller Mutex serialization (loadModel/unloadModel only; never across generate) + Closeable cleanup
    check("kotlinx.coroutines.sync.Mutex" in state_kt, "SandruneMobileState.kt must import Mutex")
    check("kotlinx.coroutines.sync.withLock" in state_kt, "SandruneMobileState.kt must import withLock")
    check("class SandruneEngineController : Closeable" in state_kt, "SandruneEngineController must implement Closeable")
    check("override fun close()" in state_kt, "SandruneEngineController must expose close()")
    m_load = re.search(r"suspend\s+fun\s+loadModel\b(?P<body>.*?)suspend\s+fun\s+generate\b", state_kt, re.S)
    m_gen = re.search(r"suspend\s+fun\s+generate\b(?P<body>.*?)suspend\s+fun\s+unloadModel\b", state_kt, re.S)
    m_unload = re.search(r"suspend\s+fun\s+unloadModel\b(?P<body>.*?)override\s+fun\s+close\b", state_kt, re.S)
    check(m_load is not None and "lifecycleMutex.withLock" in m_load.group("body"), "loadModel must hold lifecycleMutex")
    check(m_load is not None and ".close()" in m_load.group("body"), "loadModel must defensively close displaced handle")
    check(m_gen is not None and "lifecycleMutex" not in m_gen.group("body"), "generate must NOT hold lifecycleMutex")
    check(m_unload is not None and "lifecycleMutex.withLock" in m_unload.group("body"), "unloadModel must hold lifecycleMutex")

    # 4. Android UI stale loadedModelId clearing, button gating, and DisposableEffect cleanup
    m_fail = re.search(r"onFailure\s*=\s*\{\s*err\s*->(?P<body>.*?)\}", app_kt[app_kt.index("controller.loadModel(") :], re.S)
    check(m_fail is not None and "loadedModelId = null" in m_fail.group("body"), "loadModel onFailure must clear loadedModelId = null")
    check(
        "enabled = !state.isLoadingModel && !state.isGenerating" in app_kt,
        "Models Load/Unload button must be disabled while isLoadingModel || isGenerating",
    )
    check("externalController: SandruneEngineController? = null" in app_kt, "SandruneMobileApp must accept externalController")
    check("DisposableEffect(ownedController)" in app_kt, "SandruneMobileApp must dispose owned controller via DisposableEffect")
    check("ownedController?.close()" in app_kt, "DisposableEffect must close only ownedController (not externalController)")


def test_android_file_picker_and_kotlin_constructor_consistency() -> None:
    kt_root = REPO_ROOT / "mobile/android/kotlin"
    test_kt_root = REPO_ROOT / "mobile/android/src/test/kotlin"
    state_kt = (kt_root / "tech/kyanitelabs/sandrune/ui/SandruneMobileState.kt").read_text(encoding="utf-8")
    app_kt = (kt_root / "tech/kyanitelabs/sandrune/ui/SandruneMobileApp.kt").read_text(encoding="utf-8")
    gradle_kts = (REPO_ROOT / "mobile/android/build.gradle.kts").read_text(encoding="utf-8")
    gradle_props = (REPO_ROOT / "mobile/android/gradle.properties").read_text(encoding="utf-8")
    wf = (REPO_ROOT / ".github/workflows/sandrune-android.yml").read_text(encoding="utf-8")

    # 1. File picker & GGUF validation tokens
    for tok in (
        "fun validateGgufMagic(header: ByteArray): Boolean",
        "fun sanitizeImportedFilename(raw: String): String",
        "fun importModelStreamToDirectory(",
        "suspend fun importLocalModel(",
        "fun discoverImportedModels(modelsDir: File): List<ModelCatalogEntry>",
        "suspend fun loadPersistedModels(context: Context): List<ModelCatalogEntry>",
        "CancellationException",
        "openInputStream(uri)",
        "sandrune_models",
        "AtomicMoveNotSupportedException",
        "fun withImportedModel(entry: ModelCatalogEntry): SandruneUiState",
        "fun withPersistedModels(persisted: List<ModelCatalogEntry>): SandruneUiState",
    ):
        check(tok in state_kt, f"SandruneMobileState.kt missing file-import contract token: {tok!r}")

    for tok in (
        "ActivityResultContracts.OpenDocument()",
        "rememberLauncherForActivityResult(",
        'arrayOf("*/*")',
        '"Import GGUF"',
        "importLocalModel(",
    ):
        check(tok in app_kt, f"SandruneMobileApp.kt missing OpenDocument picker token: {tok!r}")

    # Sample catalog entries must remain fail-closed with filePath = null.
    m_sample = re.search(r"val\s+sampleCatalog\s*:\s*List<ModelCatalogEntry>\s*=\s*listOf\s*\(", state_kt)
    check(m_sample is not None, "Could not locate ModelCatalogEntry.sampleCatalog")
    sample_body, _ = _extract_balanced_parens(state_kt, m_sample.end() - 1 if m_sample is not None else 0)
    check("filePath" not in sample_body, "sampleCatalog entries must keep filePath = null (fail-closed)")
    for m_entry in re.finditer(r"\bModelCatalogEntry\s*\(", sample_body):
        entry_args, _ = _extract_balanced_parens(sample_body, m_entry.end() - 1)
        check(
            len(_split_top_level_args(entry_args)) == 5,
            f"sampleCatalog entry must omit 6th filePath argument: {entry_args!r}",
        )

    # 2. Gradle + CI real Kotlin compilation gate tokens
    check("androidx.activity:activity-compose:" in gradle_kts, "build.gradle.kts must declare androidx.activity:activity-compose")
    check("sandrune.skipNativeBuild" in gradle_kts, "build.gradle.kts must support sandrune.skipNativeBuild for Kotlin-only CI")
    check("android.useAndroidX=true" in gradle_props, "mobile/android/gradle.properties must enable android.useAndroidX=true")
    check(
        (test_kt_root / "tech/kyanitelabs/sandrune/ui/SandruneModelImportTest.kt").is_file(),
        "Missing JVM unit test file SandruneModelImportTest.kt",
    )
    for wf_tok in (
        "actions/setup-java@",
        "gradle/actions/setup-gradle@",
        "-Psandrune.skipNativeBuild=true",
        ":compileDebugKotlin",
        ":testDebugUnitTest",
    ):
        check(wf_tok in wf, f"sandrune-android.yml missing Kotlin CI gate token: {wf_tok!r}")

    # 3. Constructor parameter consistency across ALL data classes in mobile/android/kotlin/
    all_kt_files = sorted(kt_root.rglob("*.kt"))
    test_kt_files = sorted(test_kt_root.rglob("*.kt")) if test_kt_root.is_dir() else []
    data_classes: dict[str, set[str]] = {}
    for kt_file in all_kt_files:
        src = kt_file.read_text(encoding="utf-8")
        for m_dc in re.finditer(r"\bdata\s+class\s+([A-Z][A-Za-z0-9_]*)\s*\(", src):
            cls_name = m_dc.group(1)
            decl_body, _ = _extract_balanced_parens(src, m_dc.end() - 1)
            params = set(re.findall(r"\b(?:val|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", decl_body))
            check(len(params) > 0, f"data class {cls_name} has no parsed constructor params")
            data_classes[cls_name] = params

    check(
        len(data_classes) >= 7,
        f"Expected >= 7 Kotlin data classes in mobile/android/kotlin/, found {sorted(data_classes)}",
    )

    total_checked_calls = 0
    for kt_file in all_kt_files + test_kt_files:
        src = kt_file.read_text(encoding="utf-8")
        for cls_name, declared in data_classes.items():
            for m_call in re.finditer(rf"(?<![A-Za-z0-9_.]){re.escape(cls_name)}\s*\(", src):
                prefix = src[max(0, m_call.start() - 32) : m_call.start()]
                if re.search(r"\bdata\s+class\s+$", prefix):
                    continue
                total_checked_calls += 1
                arg_text, _ = _extract_balanced_parens(src, m_call.end() - 1)
                args = _split_top_level_args(arg_text)
                check(
                    len(args) <= len(declared),
                    f"Too many arguments ({len(args)} > {len(declared)}) in {cls_name}(...) in {kt_file.relative_to(REPO_ROOT)}",
                )
                seen_named: set[str] = set()
                for arg in args:
                    named = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", arg)
                    if named is not None:
                        pname = named.group(1)
                        check(
                            pname in declared,
                            f"Invalid named argument {pname!r} in {cls_name}(...) in {kt_file.relative_to(REPO_ROOT)} (declared: {sorted(declared)})",
                        )
                        check(
                            pname not in seen_named,
                            f"Duplicate named argument {pname!r} in {cls_name}(...) in {kt_file.relative_to(REPO_ROOT)}",
                        )
                        seen_named.add(pname)
    check(total_checked_calls >= 15, f"Expected >= 15 data class constructor calls checked, found {total_checked_calls}")


def test_android_mesh_client_portability_contracts() -> None:
    kt_src = (REPO_ROOT / "mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneMeshClient.kt").read_text(
        encoding="utf-8"
    )
    # Thermal guard: optDouble non-numeric JSON returns NaN, which must never surface as a temperature.
    check(
        'hw.optDouble("thermal_c").takeIf { it.isFinite() }' in kt_src,
        "SandruneMeshClient.kt must drop non-finite thermal_c values via takeIf { it.isFinite() }",
    )
    check("Double.NaN" in kt_src, "SandruneMeshClient.kt must document the NaN rejection")
    # Node beacon discovery browses the _sandrune-node._tcp. service and resolves manifests.
    check(
        'const val NODE_SERVICE_TYPE = "_sandrune-node._tcp."' in kt_src,
        "SandruneMeshClient.kt must browse _sandrune-node._tcp. beacons",
    )
    check("activeNodeListener" in kt_src, "SandruneMeshClient.kt must keep a distinct node-beacon discovery listener")
    check(
        "mgr.discoverServices(SandruneMeshValidator.NODE_SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, nodeListener)" in kt_src,
        "SandruneMeshClient.kt must register the node beacon discovery listener",
    )
    check(
        "probeNodeManifest(host = canonHost, port = beaconPort)" in kt_src,
        "SandruneMeshClient.kt must probe /v1/node/manifest for resolved beacons",
    )
    # streamChat fails closed on client-only nodes before opening any socket.
    check(
        "require(peer.role != NodeRole.CLIENT_ONLY) { \"Cannot send chat to client-only node: ${peer.name}\" }" in kt_src,
        "SandruneMeshClient.kt streamChat must require a non-client-only peer",
    )
    check('CLIENT_ONLY("client-only")' in kt_src, "NodeRole must wire CLIENT_ONLY to the client-only manifest role")


def main() -> int:
    tests = (
        test_android_vulkan_loader_ordering_and_guards,
        test_adb_target_parsing_and_injection_rejection,
        test_adb_shell_snippets_posix_no_awk,
        test_hardware_eval_adb_transport_e2e_mocked,
        test_bench_memory_roof_adb_transport_mocked,
        test_build_android_script_syntax_and_dry_run,
        test_jni_kotlin_gradle_contracts,
        test_android_ci_workflow_pins_and_permissions,
        test_ssh_non_regression_and_hygiene,
        test_silicon_kernel_record_and_ui_lifecycle_contracts,
        test_android_file_picker_and_kotlin_constructor_consistency,
        test_android_mesh_client_portability_contracts,
    )
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"ALL ANDROID PORTABILITY TESTS PASSED ({len(tests)}/{len(tests)})")
    return 0


class TestAndroidPortability(unittest.TestCase):
    def test_android_vulkan_loader_ordering_and_guards(self) -> None:
        test_android_vulkan_loader_ordering_and_guards()

    def test_adb_target_parsing_and_injection_rejection(self) -> None:
        test_adb_target_parsing_and_injection_rejection()

    def test_adb_shell_snippets_posix_no_awk(self) -> None:
        test_adb_shell_snippets_posix_no_awk()

    def test_hardware_eval_adb_transport_e2e_mocked(self) -> None:
        test_hardware_eval_adb_transport_e2e_mocked()

    def test_bench_memory_roof_adb_transport_mocked(self) -> None:
        test_bench_memory_roof_adb_transport_mocked()

    def test_build_android_script_syntax_and_dry_run(self) -> None:
        test_build_android_script_syntax_and_dry_run()

    def test_jni_kotlin_gradle_contracts(self) -> None:
        test_jni_kotlin_gradle_contracts()

    def test_android_ci_workflow_pins_and_permissions(self) -> None:
        test_android_ci_workflow_pins_and_permissions()

    def test_ssh_non_regression_and_hygiene(self) -> None:
        test_ssh_non_regression_and_hygiene()

    def test_silicon_kernel_record_and_ui_lifecycle_contracts(self) -> None:
        test_silicon_kernel_record_and_ui_lifecycle_contracts()

    def test_android_file_picker_and_kotlin_constructor_consistency(self) -> None:
        test_android_file_picker_and_kotlin_constructor_consistency()

    def test_android_mesh_client_portability_contracts(self) -> None:
        test_android_mesh_client_portability_contracts()

    def test_android_mesh_ssrf_and_jni_env_mutex_parity(self) -> None:
        vec_path = REPO_ROOT / "tests" / "mesh_ssrf_vectors.json"
        self.assertTrue(vec_path.is_file(), f"Missing shared vectors: {vec_path}")
        vectors = json.loads(vec_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(vectors["allowed_hosts"]), 10)
        self.assertGreaterEqual(len(vectors["rejected_hosts"]), 15)

        kt_src = (REPO_ROOT / "mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneMeshClient.kt").read_text(
            encoding="utf-8"
        )
        self.assertIn('MessageDigest.getInstance("SHA-256")', kt_src)
        self.assertIn("'%'", kt_src)
        self.assertIn("require(expectedPinnedIp in validated)", kt_src)
        self.assertIn("validated.firstOrNull { !it.contains(':') } ?: validated.first()", kt_src)

        jni_src = (REPO_ROOT / "mobile/android/jni/sandrune_jni.cpp").read_text(encoding="utf-8")
        self.assertIn("std::recursive_mutex& env_init_mutex()", jni_src)
        self.assertNotIn("setenv(", jni_src, "mobile JNI must pass engram_path via llama_model_params, never setenv()")
        self.assertNotIn("unsetenv(", jni_src, "mobile JNI must pass engram_path via llama_model_params, never unsetenv()")
        self.assertIn("mparams.engram_path = engram_path.c_str()", jni_src)
        # P2-26: Android model import non-atomic fallback keeps backup/rollback & JNI logs headroom clamping.
        state_kt = (
            REPO_ROOT / "mobile/android/kotlin/tech/kyanitelabs/sandrune/ui/SandruneMobileState.kt"
        ).read_text(encoding="utf-8")
        self.assertIn("val backupFile = File(canonicalDir,", state_kt)
        self.assertIn("backupFile.toPath(), destFile.toPath()", state_kt)
        self.assertIn("clamping SANDRUNE_ANDROID_MIN_MEM_MIB", jni_src)


if __name__ == "__main__":
    raise SystemExit(main())
