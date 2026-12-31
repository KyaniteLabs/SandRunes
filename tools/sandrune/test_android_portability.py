#!/usr/bin/env python3
"""Mocked unit tests for Sandrune Android native support (PR #37)."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SANDRUNE = REPO_ROOT / "tools/sandrune"
for _p in (str(REPO_ROOT), str(TOOLS_SANDRUNE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
    except Exception:  # noqa: silent-swallow
        return
    fail(f"Expected exception for negative case {label!r}, but succeeded")


def _make_adreno_profile() -> DeviceProfile:
    return DeviceProfile(
        name="unseen_adreno_750", vendor="qualcomm", arch="QUALCOMM_ADRENO", vulkan_vendor_id=0x5143,
        warp_size=64, min_subgroup_size=64, max_subgroup_size=64, max_workgroup_size=1024,
        max_shmem_bytes=32768, shmem_banks=32, shmem_bank_width_bytes=4, broadcast_tg_sram=False,
        regs_per_sm=65536, max_warps_per_sm=32, max_blocks_per_sm=16, reg_alloc_granularity=256,
        warp_alloc_granularity=1, max_regs_per_thread=128, sm_count=12, coopmat_support=False,
        coopmat_m=0, coopmat_n=0, coopmat_k=0, coopmat_int_support=False, int_dot_product=True,
        fp16_dot2=True, fp16_support=True, peak_bw_gbs=68.0, peak_fp16_tflops=3.2,
        cache_line_bytes=128, vram_guard_mib=256.0, notes="Synthetic Qualcomm Adreno 750 test profile.",
    )


def _make_stub_genome() -> KernelGenome:
    return KernelGenome(
        device_profile="unseen_adreno_750", op="mul_mm_scalar", quant_type="q4_0",
        bm=64, bn=64, bk=32, wm=32, wn=32, block_size=128, warp_size=64,
    )


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int]:
    depth, in_str, i, n = 0, False, open_idx, len(text)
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
    parts: list[str] = []
    buf: list[str] = []
    depth, in_str, i, n = 0, False, 0, len(arg_text)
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


def test_android_vulkan_loader_ordering_and_guards() -> None:
    for rel in ("tools/sandrune/vk_roof_probe.cpp", "tools/sandrune/evolve/vk_runner.cpp"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m_init = re.search(r"void\s+init_global\(\)\s*\{(?P<body>.*?)load\(vkCreateInstance", src, re.S)
        check(m_init is not None, f"Could not find init_global() in {rel}")
        body = m_init.group("body")
        ia, is0, is1 = body.find("#ifdef __ANDROID__"), body.find('"libvulkan.so"'), body.find('"libvulkan.so.1"')
        check(ia >= 0, f"Missing #ifdef __ANDROID__ guard in {rel}")
        check(is0 > ia, f"Missing libvulkan.so under #ifdef __ANDROID__ in {rel}")
        check(is1 > is0, f"libvulkan.so must appear BEFORE libvulkan.so.1 on __ANDROID__ in {rel}")

    vk_cpp = (REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    m_cache = re.search(r"XDG_CACHE_HOME(?P<blk>.*?)vk_pipeline_cache_", vk_cpp, re.S)
    check(m_cache is not None, "Could not locate pipeline cache dir block in ggml-vulkan.cpp")
    for tok in ("#ifdef __ANDROID__", 'getenv("TMPDIR")', '"/data/local/tmp/sandrune"'):
        check(tok in m_cache.group("blk"), f"Missing {tok} in ggml-vulkan.cpp cache dir block")
    check("defined(__ANDROID__)" in (REPO_ROOT / "src/models/kyanite_engram_v2.hpp").read_text(encoding="utf-8"),
          "kyanite_engram_v2.hpp should explicitly guard __ANDROID__ POSIX mmap")


def test_adb_target_parsing_and_injection_rejection() -> None:
    bad_targets = (
        "", "gpu-worker", "adb:", "adb:-s", "adb:--help", "adb:foo;rm -rf /", "adb:foo|id",
        "adb:foo&id", "adb:$(whoami)", "adb:`id`", "adb:foo bar", "adb:foo\nbar", "adb:foo\rbar",
        "adb:foo\x00bar", "adb:../escape", "adb:a/b", "adb:foo'bar", 'adb:foo"bar',
    )
    for parse_fn, label in ((he.parse_adb_target, "hardware_eval"), (bmr.parse_adb_target, "bench_memory_roof")):
        for tgt, exp in (("adb:default", None), ("adb:R5CX123456", "R5CX123456"),
                         ("adb:emulator-5554", "emulator-5554"), ("adb:192.0.2.42:5555", "192.0.2.42:5555")):
            check(parse_fn(tgt) == exp, f"{label}: {tgt} -> expected {exp}")
        for bad in bad_targets:
            expect_raises(lambda b=bad, fn=parse_fn: fn(b), f"{label} bad target {bad!r}")
    for fn, arg, lbl in (
        (he._validate_safe_filename, "../evil.spv", "traversal spv"),
        (he._validate_safe_filename, "a;id.spv", "shell metachar spv"),
        (he._validate_adb_remote_path, "/etc/passwd", "remote outside sandbox"),
        (he._validate_adb_remote_path, "/data/local/tmp/sandrune-evolve/../x", "remote traversal"),
        (he._validate_adb_remote_path, "/data/local/tmp/sandrune-evolve;id", "remote shell injection"),
        (he._validate_adb_remote_path, "/data/local/tmp/sandrune-evolve/$(id)", "remote subshell injection"),
        (bmr._validate_adb_remote_dir, "/etc/passwd", "bmr outside sandbox"),
        (bmr._validate_adb_remote_dir, "/data/local/tmp/sandrune-evolve;id", "bmr injection"),
    ):
        expect_raises(lambda f=fn, a=arg: f(a), lbl)


def test_hardware_eval_adb_transport_e2e_mocked() -> None:
    he._RUNNER_READY_HOSTS.clear()
    he._UPLOADED_SPVS.clear()
    he.assert_safe_target("adb:default", 0)
    he.assert_safe_target("adb:R5CX123456", 0)
    expect_raises(lambda: he.assert_safe_target("adb:bad;id", 0), "assert_safe_target adb injection")
    expect_raises(lambda: he.assert_safe_target("adb:default", 2), "assert_safe_target invalid gpu_index")

    seen_cmds: list[list[str]] = []

    def fake_health_ok(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="up 1 day\n12000,4096\nTEMP_MC=38500\n__PROCS__\n", stderr="")

    with mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_health_ok):
        info = he.check_remote_safety("adb:R5CX123456", gpu_index=0)
    check(info["transport"] == "adb" and info["ram_avail_mib"] == 4096, f"Bad health info: {info}")
    check(abs(float(info["max_temp_c"]) - 38.5) < 1e-6, f"Unexpected max_temp_c: {info}")
    check(seen_cmds[0][:4] == ["adb", "-s", "R5CX123456", "shell"], f"Unexpected adb cmd: {seen_cmds[0]}")
    check("/proc/meminfo" in seen_cmds[0][4] and "thermal_zone*/temp" in seen_cmds[0][4], "Health probe missing meminfo/thermal")

    for out, label in (
        ("up 1 day\n12000,200\nTEMP_MC=35000\n__PROCS__\n", "adb low MemAvailable"),
        ("up 1 day\n12000,4096\nTEMP_MC=63000\n__PROCS__\n", "adb thermal over limit"),
        ("up 1 day\n12000,4096\nTEMP_MC=38000\n__PROCS__\nshell 1234 1 vk_runner\n", "adb conflicting vk_runner"),
    ):
        with mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run",
                        return_value=subprocess.CompletedProcess(["adb"], 0, stdout=out, stderr="")):
            expect_raises(lambda: he.check_remote_safety("adb:default", gpu_index=0), label)

    with tempfile.TemporaryDirectory(prefix="sr_android_test_") as td:
        td_path = Path(td)
        fake_bin, fake_spv = td_path / "vk_runner", td_path / "cand_q4_0.spv"
        fake_bin.write_bytes(b"\x7fELFandroid_stub")
        fake_spv.write_bytes(b"\x03\x02\x23\x07" * 16)
        prof, genome = _make_adreno_profile(), _make_stub_genome()
        emitted = EmittedShader(
            genome_id="stub_adreno_q4_0", spv_path=fake_spv, glsl_path=td_path / "cand_q4_0.comp",
            spec_constants=[64, 64, 32], workgroup_size=(128, 1, 1), wg_denoms=(64, 64, 1),
            target_env="vulkan1.3", glslc_opt=True, spirv_valid=True, validation_msg="ok",
            stats=None, spv_sha256="b" * 64,
        )
        eval_payload = {"device_name": "Adreno (TM) 750", "parity_ok": True, "nmse": 1e-6, "max_abs": 1e-3, "max_rel": 1e-3, "nan_inf": 0, "median_us": 420.5, "gflops": 310.2, "vram_peak_mib": 12.5, "samples_us": [418.0, 420.5, 422.0]}
        abba_payload = {"device_name": "Adreno (TM) 750", "ab_parity_ok": True, "max_ab_diff": 0.0, "speedup_pct": 8.5, "vram_peak_mib": 12.5, "samples_a_us": [450.0, 452.0, 449.0], "samples_b_us": [415.0, 416.0, 414.0], "a": {"parity_ok": True, "nmse": 1e-6, "median_us": 450.0, "gflops": 290.0}, "b": {"parity_ok": True, "nmse": 1e-6, "median_us": 415.0, "gflops": 315.0}}
        calls: list[list[str]] = []
        active: dict[str, Any] = eval_payload

        def fake_adb(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
            calls.append(list(cmd))
            if "pull" in cmd:
                Path(cmd[-1]).write_text(json.dumps(active) + "\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="1 file pulled", stderr="")
            if "shell" in cmd and "wc -c" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="0\n", stderr="")
            if "shell" in cmd and "__SANDRUNE_RC__" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="\n__SANDRUNE_RC__=0\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.dict(os.environ, {he.ADB_LOCAL_BIN_ENV: str(fake_bin)}), \
             mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_adb):
            ev = he.run_remote_eval(genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof)
            check(ev.ok and ev.parity_ok and abs(ev.median_us - 420.5) < 1e-6, f"eval failed: {ev}")
            active = abba_payload
            ab = he.run_remote_abba(genome, emitted, genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof)
            check(ab.ok and ab.a_parity_ok and ab.b_parity_ok and abs(ab.speedup_pct - 8.5) < 1e-6, f"abba failed: {ab}")

        check(len([c for c in calls if "push" in c]) >= 2, "Expected adb push for runner + spv")
        check(len([c for c in calls if "pull" in c]) == 2, "Expected 2 adb pulls")
        eval_cmds = [c for c in calls if "shell" in c and "--mode eval" in c[-1]]
        check(len(eval_cmds) == 1 and "/proc/meminfo" in eval_cmds[0][-1] and "thermal_zone*/temp" in eval_cmds[0][-1], "Inline safety guard missing")

        for proc_rc, out_str, err_str, label in (
            (93, "\n__SANDRUNE_RC__=93\n", "THERMAL_HIGH:64000", "adb inline thermal exit 93"),
            (0, "\n__SANDRUNE_RC__=92\n", "RAM_LOW:128", "legacy rc=0 __SANDRUNE_RC__=92"),
            (0, "\n__SANDRUNE_RC__=91\n", "CONFLICT:vk_runner", "legacy rc=0 __SANDRUNE_RC__=91"),
            (0, "\n__SANDRUNE_RC__=93\n", "THERMAL_HIGH:66000", "legacy rc=0 __SANDRUNE_RC__=93"),
        ):
            fcalls: list[list[str]] = []

            def fake_fail(cmd: list[str], _rc=proc_rc, _out=out_str, _err=err_str, _log=fcalls, **_: Any):
                _log.append(list(cmd))
                return subprocess.CompletedProcess(cmd, _rc, stdout=_out, stderr=_err) if ("shell" in cmd and "--mode eval" in cmd[-1]) else subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {he.ADB_LOCAL_BIN_ENV: str(fake_bin)}), \
                 mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_fail):
                expect_raises(lambda: he.run_remote_eval(genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof), label)
            check(any("shell" in c and c[-1].startswith("rm -f ") for c in fcalls), f"Missing rm -f cleanup after {label}")

        mcalls: list[list[str]] = []

        def fake_missing(cmd: list[str], **_: Any):
            mcalls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="truncated\n", stderr="") if ("shell" in cmd and "--mode eval" in cmd[-1]) else subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.dict(os.environ, {he.ADB_LOCAL_BIN_ENV: str(fake_bin)}), \
             mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_missing):
            evm = he.run_remote_eval(genome, emitted, 1024, 64, 1024, host="adb:R5CX123456", gpu_index=0, profile=prof)
            check(not evm.ok and "__SANDRUNE_RC__" in evm.error, f"Missing sentinel must fail closed: {evm}")
        check(any("shell" in c and c[-1].startswith("rm -f ") for c in mcalls), "Missing rm -f when sentinel missing")


def test_bench_memory_roof_adb_transport_mocked() -> None:
    receipt = tbmr.make_valid_receipt()
    receipt["device"].update(name="Adreno (TM) 750", vendor="qualcomm")
    for out, kw, lbl in (
        ("8192,256\nTEMP_MC=36000\n", {"min_avail_mib": 512}, "bmr low mem"),
        ("8192,4096\nTEMP_MC=65000\n", {"max_temp_c": 55.0}, "bmr hot thermal"),
    ):
        with mock.patch("bench_memory_roof.subprocess.run", return_value=subprocess.CompletedProcess(["adb"], 0, stdout=out, stderr="")):
            expect_raises(lambda k=kw: bmr.check_adb_device_health("adb:default", **k), lbl)

    with tempfile.TemporaryDirectory(prefix="sr_bmr_adb_") as td:
        td_path = Path(td)
        fake_probe, spv_dir = td_path / "vk_roof_probe", td_path / "spv"
        fake_probe.write_bytes(b"\x7fELFroof")
        spv_dir.mkdir()
        for name in bmr.SHADER_NAMES:
            (spv_dir / f"{name}.spv").write_bytes(b"\x03\x02\x23\x07" * 8)
        calls: list[list[str]] = []

        def fake_bmr(cmd: list[str], **_: Any):
            calls.append(list(cmd))
            if "shell" in cmd and "/proc/meminfo" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="12000,4096\nTEMP_MC=39000\n", stderr="")
            if "shell" in cmd and "__SANDRUNE_RC__" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="\n__SANDRUNE_RC__=0\n", stderr="")
            if "pull" in cmd:
                Path(cmd[-1]).write_text(json.dumps(receipt) + "\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="1 file pulled", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch("bench_memory_roof.subprocess.run", side_effect=fake_bmr):
            got = bmr.run_probe(adb_target="adb:R5CX123456", device=0, size_mib=64, reps=11, warmup=3, iters=3, probe_bin=fake_probe, spv_dir=spv_dir, spec_gbs=68.0)
        check(got["schema_version"] == bmr.SCHEMA_VERSION and got["device"]["name"] == "Adreno (TM) 750" and "calibration" in got, "Bad bmr adb receipt")
        check(len([c for c in calls if "push" in c]) == 1 + len(bmr.SHADER_NAMES) and len([c for c in calls if "pull" in c]) == 1, "Bad push/pull counts")
        check(all(c[:3] == ["adb", "-s", "R5CX123456"] for c in calls), "Expected -s serial on all adb calls")

        for lbl, out in (("bmr legacy rc=0 __SANDRUNE_RC__=1", "\n__SANDRUNE_RC__=1\n"), ("bmr missing sentinel", "no sentinel\n")):
            fcalls: list[list[str]] = []

            def fake_fail(cmd: list[str], _out=out, _log=fcalls, **_: Any):
                _log.append(list(cmd))
                if "shell" in cmd and "/proc/meminfo" in cmd[-1]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="12000,4096\nTEMP_MC=39000\n", stderr="")
                if "shell" in cmd and "__SANDRUNE_RC__" in cmd[-1]:
                    return subprocess.CompletedProcess(cmd, 0, stdout=_out, stderr="probe error")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("bench_memory_roof.subprocess.run", side_effect=fake_fail):
                expect_raises(lambda: bmr.run_probe(adb_target="adb:R5CX123456", device=0, size_mib=64, reps=11, warmup=3, iters=3, probe_bin=fake_probe, spv_dir=spv_dir), lbl)
            check(any("shell" in c and c[-1].startswith("rm -f ") for c in fcalls), f"Missing rm -f for {lbl}")


def test_adb_shell_snippets_posix_no_awk() -> None:
    scripts = {
        "he.probe": he._adb_mem_and_thermal_probe_cmd(),
        "he.prefix": he._adb_inline_safety_prefix(512, 55.0),
        "bmr.probe": bmr._adb_health_probe_cmd(),
    }
    for name, s in scripts.items():
        check("awk" not in s and "((ps" not in s, f"Disallowed awk/((ps in {name}")
        for tok in ("while IFS=' ' read -r k v _; do", "head -n 1", "''|'-'|*[!0-9-]*|?*-*"):
            check(tok in s, f"Missing {tok} in {name}")
        check(subprocess.run(["sh", "-n"], input=s, text=True, capture_output=True).returncode == 0, f"sh -n failed in {name}")
    ps_pat = "{ ps -A 2>/dev/null || ps; } | grep '[v]k_runner' || true"
    check(ps_pat in scripts["he.probe"] and ps_pat in scripts["he.prefix"] and "exit 91" in scripts["he.prefix"], "Missing POSIX ps/exit 91 guard")


def test_build_android_script_syntax_and_dry_run() -> None:
    script = REPO_ROOT / "mobile/android/build_android.sh"
    check(script.is_file() and subprocess.run(["bash", "-n", str(script)], text=True, capture_output=True).returncode == 0, "bash -n failed")
    dr = subprocess.run([str(script), "--dry-run"], text=True, capture_output=True)
    check(dr.returncode == 0, f"dry-run failed: {dr.stderr}")
    for tok in ("-DANDROID_ABI=arm64-v8a", "-DANDROID_PLATFORM=android-28", "-DGGML_VULKAN=ON", "-DBUILD_SHARED_LIBS=ON", "-DSANDRUNE_ANDROID_ALL_CPU_VARIANTS=ON", "-DSANDRUNE_ANDROID_ARM_ARCH=", "sandrune_jni", "vk_runner", "vk_roof_probe"):
        check(tok in dr.stdout, f"Missing {tok!r} in dry-run")
    po = subprocess.run([str(script), "--dry-run", "--probes-only"], text=True, capture_output=True)
    check(po.returncode == 0 and "-DSANDRUNE_ANDROID_BUILD_JNI=OFF" in po.stdout, "--probes-only guard failed")
    dflt = subprocess.run([str(script), "--dry-run", "--arch", "default"], text=True, capture_output=True)
    check(dflt.returncode == 0 and "-DSANDRUNE_ANDROID_ALL_CPU_VARIANTS=OFF" in dflt.stdout and "-DSANDRUNE_ANDROID_ARM_ARCH=armv8.2-a+fp16+dotprod" in dflt.stdout, "--arch default guard failed")
    auto_cli = subprocess.run([str(script), "--dry-run", "--arch", "auto", "--with-cli"], text=True, capture_output=True)
    check(auto_cli.returncode == 0, f"--arch auto --with-cli failed: {auto_cli.stderr}")
    for tok in (
        "-DSANDRUNE_ANDROID_ALL_CPU_VARIANTS=ON",
        "-DSANDRUNE_ANDROID_BUILD_CLI=ON",
        "llama-completion",
        "llama-bench",
        "llama-speculative-simple",
        "test-backend-ops",
        "test-dory2-cond-hoist",
        "test-dory2-loop-draft",
    ):
        check(tok in auto_cli.stdout, f"Missing {tok!r} in auto cli dry-run")
    armv9 = subprocess.run([str(script), "--dry-run", "--arch", "armv9", "--with-cli"], text=True, capture_output=True)
    check(armv9.returncode == 0, f"--arch armv9 --with-cli failed: {armv9.stderr}")
    for tok in (
        "-DSANDRUNE_ANDROID_ALL_CPU_VARIANTS=OFF",
        "-DSANDRUNE_ANDROID_ARM_ARCH=armv8.6-a+fp16+dotprod+i8mm",
        "-DSANDRUNE_ANDROID_VULKAN=ON",
        "-DSANDRUNE_ANDROID_BUILD_CLI=ON",
        "llama-completion",
        "llama-bench",
        "llama-speculative-simple",
        "test-backend-ops",
        "test-dory2-cond-hoist",
        "test-dory2-loop-draft",
    ):
        check(tok in armv9.stdout, f"Missing {tok!r} in armv9 dry-run")
    cpu_only = subprocess.run([str(script), "--dry-run", "--arch", "armv9", "--vulkan", "off", "--with-cli"], text=True, capture_output=True)
    check(cpu_only.returncode == 0 and "-DGGML_VULKAN=OFF" in cpu_only.stdout and "-DSANDRUNE_ANDROID_VULKAN=OFF" in cpu_only.stdout, "--vulkan off guard failed")
    for bad in (
        ["--dry-run", "--abi", "mips64"],
        ["--dry-run", "--platform", "android-21"],
        ["--dry-run", "--platform", "android-28;id"],
        ["--dry-run", "--jobs", "0"],
        ["--dry-run", "--with-cli", "--probes-only"],
        ["--dry-run", "--vulkan", "maybe"],
        ["--dry-run", "--arch", "sparc"],
        ["--dry-run", "--arm-arch", "armv9;id"],
    ):
        check(subprocess.run([str(script), *bad], text=True, capture_output=True).returncode != 0, f"should reject {bad}")
    verify_script = REPO_ROOT / "mobile/android/sandrune-android-verify.sh"
    check(verify_script.is_file() and subprocess.run(["bash", "-n", str(verify_script)], text=True, capture_output=True).returncode == 0, "sandrune-android-verify.sh bash -n failed")
    edr = subprocess.run([str(verify_script), "--dry-run", "--profile", "edge", "--model", "/tmp/dummy.gguf"], text=True, capture_output=True)
    check(edr.returncode == 0 and "GATED_DELTA_NET" in edr.stdout and "RMS_NORM" in edr.stdout and "--dory2-loops" not in edr.stdout, f"sandrune-android-verify.sh edge dry-run failed: {edr.stderr}")
    ddr = subprocess.run([str(verify_script), "--dry-run", "--profile", "dory2", "--model", "/tmp/dummy.gguf"], text=True, capture_output=True)
    for tok in (
        "GATED_DELTA_NET",
        "-r 2",
        "test-dory2-cond-hoist",
        "test-dory2-loop-draft",
        "llama-speculative-simple",
        "--spec-type loop_draft",
        "SANDRUNE_LOOP_DRAFT=1",
        "-c 2048",
        "-fit off",
    ):
        check(ddr.returncode == 0 and tok in ddr.stdout, f"sandrune-android-verify.sh dory2 dry-run missing {tok!r}: {ddr.stderr}")

    def _make_mock_bin(path: Path, body: str) -> None:
        path.write_text("#!/usr/bin/env bash\n" + body + "\n", encoding="utf-8")
        path.chmod(0o755)

    with tempfile.TemporaryDirectory(prefix="sr_verify_mock_") as td:
        td_path = Path(td)
        bin_dir = td_path / "bin"
        bin_dir.mkdir()
        _make_mock_bin(bin_dir / "test-backend-ops", "echo 'ok'")
        _make_mock_bin(bin_dir / "test-dory2-cond-hoist", "echo 'test-dory2-cond-hoist: 1 passed, 0 failed'")
        _make_mock_bin(bin_dir / "test-dory2-loop-draft", "echo 'test-dory2-loop-draft: 1 passed, 0 failed'")
        _make_mock_bin(
            bin_dir / "llama-completion",
            "echo 'system_info: n_threads = 4 / 8 | CPU : DOTPROD = 1 | MATMUL_INT8 = 1 |' >&2\necho 'answer text'",
        )
        _make_mock_bin(
            bin_dir / "llama-bench",
            "printf '[{\"n_prompt\":128,\"n_gen\":0,\"avg_ts\":45.2},{\"n_prompt\":0,\"n_gen\":32,\"avg_ts\":12.5}]\\n'",
        )
        spec_script = bin_dir / "llama-speculative-simple"
        _make_mock_bin(
            spec_script,
            "echo 'n_drafted = 6' >&2\necho 'n_accept  = 5' >&2\necho 'accept    = 83.333%' >&2\necho 'drafted answer'",
        )
        receipt_ok = td_path / "ok.json"
        res_ok = subprocess.run(
            [str(verify_script), "--profile", "dory2", "--cpu-only", "--model", "m.gguf", "--bin-dir", str(bin_dir), "--out", str(receipt_ok)],
            text=True, capture_output=True,
        )
        check(res_ok.returncode == 0, f"mock verify positive rc={res_ok.returncode}: {res_ok.stdout} {res_ok.stderr}")
        doc_ok = json.loads(receipt_ok.read_text(encoding="utf-8"))
        check(doc_ok["overall_ok"] is True, f"expected overall_ok=True: {doc_ok}")
        check(doc_ok["parity"]["loop_draft_cpu_per_loop_active"] is True, "expected per_loop active True")
        check(doc_ok["parity"]["loop_draft_cpu_last_loop_active"] is True, "expected last_loop active True")
        check("MATMUL_INT8 = 1" in doc_ok["runtime"]["cpu_system_info"], f"missing cpu_system_info: {doc_ok['runtime']}")
        check("pp128=45.20 t/s" in doc_ok["runtime"]["bench_cpu_summary"], f"missing bench summary: {doc_ok['runtime']}")
        check(doc_ok["runtime"]["loop_draft"]["loop_draft_cpu_l4_per_loop"]["n_drafted"] == 6, "bad n_drafted")

        # Negative fail-closed case: n_drafted = 0 must fail closed even on rc=0.
        _make_mock_bin(
            spec_script,
            "echo 'n_drafted = 0' >&2\necho 'n_accept  = 0' >&2\necho 'accept    = 0.000%' >&2\necho 'drafted answer'",
        )
        receipt_bad = td_path / "bad.json"
        res_bad = subprocess.run(
            [str(verify_script), "--profile", "dory2", "--cpu-only", "--model", "m.gguf", "--bin-dir", str(bin_dir), "--out", str(receipt_bad)],
            text=True, capture_output=True,
        )
        check(res_bad.returncode == 1, f"mock verify zero-draft must exit 1, got {res_bad.returncode}")
        doc_bad = json.loads(receipt_bad.read_text(encoding="utf-8"))
        check(doc_bad["overall_ok"] is False, "expected overall_ok=False when n_drafted=0")
        check(doc_bad["parity"]["loop_draft_cpu_per_loop_active"] is False, "expected per_loop active False")

        # Fallback no-Python JSON writer must produce valid JSON matching the schema.
        _make_mock_bin(
            spec_script,
            "echo 'n_drafted = 6' >&2\necho 'n_accept  = 5' >&2\necho 'accept    = 83.333%' >&2\necho 'drafted answer'",
        )
        fake_py_dir = td_path / "nopy"
        fake_py_dir.mkdir()
        _make_mock_bin(fake_py_dir / "python3", "exit 1")
        receipt_fb = td_path / "fb.json"
        env_fb = dict(os.environ)
        env_fb["PATH"] = f"{fake_py_dir}:{env_fb.get('PATH', '')}"
        res_fb = subprocess.run(
            [str(verify_script), "--profile", "dory2", "--cpu-only", "--model", "m.gguf", "--bin-dir", str(bin_dir), "--out", str(receipt_fb)],
            text=True, capture_output=True, env=env_fb,
        )
        check(res_fb.returncode == 0, f"fallback json writer rc={res_fb.returncode}: {res_fb.stderr}")
        doc_fb = json.loads(receipt_fb.read_text(encoding="utf-8"))
        check(doc_fb["overall_ok"] is True and doc_fb["parity"]["loop_draft_cpu_per_loop_active"] is True, f"bad fallback doc: {doc_fb}")
        check(doc_fb["runtime"]["loop_draft"]["loop_draft_cpu_l4_last_loop"]["accept_pct"] == "83.333%", "bad fallback accept_pct")


def test_jni_kotlin_gradle_and_ci_contracts() -> None:
    jni = (REPO_ROOT / "mobile/android/jni/sandrune_jni.cpp").read_text(encoding="utf-8")
    kt = (REPO_ROOT / "mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneEngine.kt").read_text(encoding="utf-8")
    cmake = (REPO_ROOT / "mobile/android/CMakeLists.txt").read_text(encoding="utf-8")
    gradle = (REPO_ROOT / "mobile/android/build.gradle.kts").read_text(encoding="utf-8")
    settings = (REPO_ROOT / "mobile/android/settings.gradle.kts").read_text(encoding="utf-8")
    manifest = (REPO_ROOT / "mobile/android/src/main/AndroidManifest.xml").read_text(encoding="utf-8")
    for tok in (
        "Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeInit", "Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeGenerate",
        "Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeGetMemoryInfo", "Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeFree",
        "/proc/meminfo", "MemAvailable:", "mparams.engram_path", "LlamaModelDeleter", "LlamaContextDeleter",
        "ScopedJniUtfChars", "utf8_to_utf16", "env->NewString(", "0xFFFD", "0xD800", "0xDC00",
        "-static_cast<int64_t>", "std::isdigit(static_cast<unsigned char>(env_val[0]))", "llama_batch_ext_init",
        "llama_process", "handle <= 0", "dladdr", "ggml_backend_load_all_from_path", "nativeSetDory2Config",
        "nativeSetCacheDir", "libggml-cpu-android_armv8.6_1.so", "ggml_backend_vk_set_pipeline_cache_dir",
    ):
        check(tok in jni, f"Missing JNI token {tok!r}")
    check("NewStringUTF" not in jni and jni.count("catch (const std::exception") >= 4 and jni.count("catch (...)") >= 4, "JNI guard failed")
    for tok in ("package tech.kyanitelabs.sandrune", 'System.loadLibrary("sandrune_jni")', "external fun nativeInit", "external fun nativeGenerate", "external fun nativeGetMemoryInfo", "external fun nativeFree", "fun setDory2Config(", "external fun nativeSetDory2Config", "fun setCacheDir(", "external fun nativeSetCacheDir"):
        check(tok in kt, f"Missing Kotlin token {tok!r}")
    for hay, tok in ((cmake, "add_library(sandrune_jni SHARED"), (cmake, "add_executable(vk_runner"), (cmake, "add_executable(vk_roof_probe"),
                     (cmake, "SANDRUNE_ANDROID_ALL_CPU_VARIANTS"), (cmake, "GGML_CPU_ALL_VARIANTS"),
                     (cmake, "GGML_OPENMP OFF"), (cmake, "max-page-size=16384"),
                     (gradle, 'namespace = "tech.kyanitelabs.sandrune"'), (gradle, "minSdk = 28"), (gradle, '"arm64-v8a"'), (gradle, "-DGGML_VULKAN=ON"), (gradle, "-DSANDRUNE_ANDROID_ALL_CPU_VARIANTS=ON"),
                     (settings, 'rootProject.name = "sandrune-android"'), (manifest, "android.hardware.vulkan.version")):
        check(tok in hay, f"Missing build token {tok!r}")


def test_android_ci_workflow_pins_and_permissions() -> None:
    wf = (REPO_ROOT / ".github/workflows/sandrune-android.yml").read_text(encoding="utf-8")
    has_path_gate = "paths:" in wf or ("changes:" in wf and "needs.changes.outputs.run == 'true'" in wf and "mobile/android/" in wf)
    check(re.search(r"(?m)^\s*runs-on:.*ubuntu-24\.04\b", wf) is not None and re.search(r"(?m)^permissions:\s*\n\s+contents:\s*read\s*$", wf) is not None and ": write" not in wf and has_path_gate, "Workflow policy check failed")
    uses = re.findall(r"^\s*-\s*uses:\s*([^\s#]+)", wf, re.M)
    check(len(uses) >= 2 and all(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}", r) for r in uses), f"Unpinned actions: {uses}")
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
        "llama-speculative-simple",
        "test-dory2-cond-hoist",
        "test-dory2-loop-draft",
        "sandrune-android-arm64-apk",
        "-fsyntax-only",
        "readelf -h",
        "AArch64",
        "libomp",
        "python3 tools/sandrune/test_android_portability.py",
        "python3 -O tools/sandrune/test_android_portability.py",
    ):
        check(tok in wf, f"Workflow missing {tok!r}")


def test_ssh_non_regression_and_hygiene() -> None:
    for bad in ("localhost", "127.0.0.1", "blocked-host", "", "unconfigured-ssh-box"):
        expect_raises(lambda b=bad: he.assert_safe_target(b, 1), f"ssh bad host {bad!r}")
    he.assert_safe_target(he.REMOTE_HOST, 1)
    he.assert_safe_target(he.REMOTE_HOST, 0)
    for rel in ("tools/sandrune/evolve/hardware_eval.py", "tools/sandrune/bench_memory_roof.py", "tools/sandrune/test_android_portability.py"):
        p = REPO_ROOT / rel
        check(not [n.lineno for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"), filename=str(p))) if isinstance(n, ast.Assert)], f"Disallowed bare assert in {rel}")
    for rel in (
        "mobile/android/CMakeLists.txt", "mobile/android/build_android.sh", "mobile/android/sandrune-android-verify.sh", "mobile/android/jni/sandrune_jni.cpp",
        "mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneEngine.kt", "mobile/android/build.gradle.kts",
        "mobile/android/settings.gradle.kts", "mobile/android/src/main/AndroidManifest.xml",
        "mobile/common/sandrune_mobile_autotune.h", "mobile/tests/test_mobile_autotune.cpp",
        ".github/workflows/sandrune-android.yml", "tools/sandrune/evolve/hardware_eval.py",
        "tools/sandrune/bench_memory_roof.py", "tools/sandrune/test_android_portability.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        check(all(ord(ch) < 128 for ch in txt), f"Non-ASCII byte in {rel}")
        if rel != "tools/sandrune/test_android_portability.py":
            check(re.search(r"(?:/home/|/Users/)", txt) is None, f"Host path leak in {rel}")


def test_silicon_kernel_record_and_ui_lifecycle_contracts() -> None:
    kt_root = REPO_ROOT / "mobile/android/kotlin"
    state_kt = (kt_root / "tech/kyanitelabs/sandrune/ui/SandruneMobileState.kt").read_text(encoding="utf-8")
    app_kt = (kt_root / "tech/kyanitelabs/sandrune/ui/SandruneMobileApp.kt").read_text(encoding="utf-8")
    dm = re.search(r"\bdata\s+class\s+SiliconKernelRecord\s*\(", state_kt)
    check(dm is not None, "Could not locate SiliconKernelRecord")
    decl_body, _ = _extract_balanced_parens(state_kt, dm.end() - 1)
    declared = set(re.findall(r"\b(?:val|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", decl_body))
    check(declared == {"id", "kernelName", "bandwidthGBs", "roofPercent", "dramReferenceGBs", "isSLCCacheAssisted"}, f"Bad params: {sorted(declared)}")
    call_count = 0
    for kt_file in sorted(kt_root.rglob("*.kt")):
        src = kt_file.read_text(encoding="utf-8")
        for m in re.finditer(r"\bSiliconKernelRecord\s*\(", src):
            if re.search(r"\bdata\s+class\s+$", src[max(0, m.start() - 32) : m.start()]):
                continue
            call_count += 1
            for arg in _split_top_level_args(_extract_balanced_parens(src, m.end() - 1)[0]):
                nm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", arg)
                check(nm is None or nm.group(1) in declared, f"Invalid arg in {kt_file.relative_to(REPO_ROOT)}")
    check(call_count >= 2, f"Expected >= 2 SiliconKernelRecord calls, found {call_count}")
    for tok in ("kotlinx.coroutines.sync.Mutex", "kotlinx.coroutines.sync.withLock", "class SandruneEngineController : Closeable", "override fun close()"):
        check(tok in state_kt, f"Missing {tok}")
    m_load = re.search(r"suspend\s+fun\s+loadModel\b(?P<body>.*?)suspend\s+fun\s+generate\b", state_kt, re.S)
    m_gen = re.search(r"suspend\s+fun\s+generate\b(?P<body>.*?)suspend\s+fun\s+unloadModel\b", state_kt, re.S)
    m_unload = re.search(r"suspend\s+fun\s+unloadModel\b(?P<body>.*?)override\s+fun\s+close\b", state_kt, re.S)
    check(m_load is not None and "lifecycleMutex.withLock" in m_load.group("body") and ".close()" in m_load.group("body"), "loadModel mutex/close guard missing")
    check(m_gen is not None and "lifecycleMutex" not in m_gen.group("body"), "generate must NOT hold lifecycleMutex")
    check(m_unload is not None and "lifecycleMutex.withLock" in m_unload.group("body"), "unloadModel mutex guard missing")
    m_fail = re.search(r"onFailure\s*=\s*\{\s*err\s*->(?P<body>.*?)\}", app_kt[app_kt.index("controller.loadModel(") :], re.S)
    check(m_fail is not None and "loadedModelId = null" in m_fail.group("body"), "onFailure must clear loadedModelId")
    for tok in ("enabled = !state.isLoadingModel && !state.isGenerating", "externalController: SandruneEngineController? = null", "DisposableEffect(ownedController)", "ownedController?.close()"):
        check(tok in app_kt, f"Missing UI token {tok}")


def test_android_file_picker_and_kotlin_constructor_consistency() -> None:
    kt_root, test_kt_root = REPO_ROOT / "mobile/android/kotlin", REPO_ROOT / "mobile/android/src/test/kotlin"
    state_kt = (kt_root / "tech/kyanitelabs/sandrune/ui/SandruneMobileState.kt").read_text(encoding="utf-8")
    app_kt = (kt_root / "tech/kyanitelabs/sandrune/ui/SandruneMobileApp.kt").read_text(encoding="utf-8")
    gradle_kts = (REPO_ROOT / "mobile/android/build.gradle.kts").read_text(encoding="utf-8")
    gradle_props = (REPO_ROOT / "mobile/android/gradle.properties").read_text(encoding="utf-8")
    wf = (REPO_ROOT / ".github/workflows/sandrune-android.yml").read_text(encoding="utf-8")
    for tok in ("fun validateGgufMagic(header: ByteArray): Boolean", "fun sanitizeImportedFilename(raw: String): String", "fun importModelStreamToDirectory(", "suspend fun importLocalModel(", "fun discoverImportedModels(modelsDir: File): List<ModelCatalogEntry>", "suspend fun loadPersistedModels(context: Context): List<ModelCatalogEntry>", "CancellationException", "openInputStream(uri)", "sandrune_models", "AtomicMoveNotSupportedException", "fun withImportedModel(entry: ModelCatalogEntry): SandruneUiState", "fun withPersistedModels(persisted: List<ModelCatalogEntry>): SandruneUiState"):
        check(tok in state_kt, f"Missing state import token: {tok!r}")
    for tok in ("ActivityResultContracts.OpenDocument()", "rememberLauncherForActivityResult(", 'arrayOf("*/*")', '"Import GGUF"', "importLocalModel("):
        check(tok in app_kt, f"Missing OpenDocument token: {tok!r}")
    ms = re.search(r"val\s+sampleCatalog\s*:\s*List<ModelCatalogEntry>\s*=\s*listOf\s*\(", state_kt)
    check(ms is not None, "Missing sampleCatalog")
    sb = _extract_balanced_parens(state_kt, ms.end() - 1)[0]
    check("filePath" not in sb, "sampleCatalog must keep filePath = null")
    for me in re.finditer(r"\bModelCatalogEntry\s*\(", sb):
        check(len(_split_top_level_args(_extract_balanced_parens(sb, me.end() - 1)[0])) == 5, "sampleCatalog entry must omit filePath")
    check("androidx.activity:activity-compose:" in gradle_kts and "sandrune.skipNativeBuild" in gradle_kts and "android.useAndroidX=true" in gradle_props, "Gradle contract failed")
    check((test_kt_root / "tech/kyanitelabs/sandrune/ui/SandruneModelImportTest.kt").is_file(), "Missing SandruneModelImportTest.kt")
    for tok in ("actions/setup-java@", "gradle/actions/setup-gradle@", "-Psandrune.skipNativeBuild=true", ":compileDebugKotlin", ":testDebugUnitTest"):
        check(tok in wf, f"Missing Kotlin CI token: {tok!r}")
    all_kt = sorted(kt_root.rglob("*.kt"))
    test_kt = sorted(test_kt_root.rglob("*.kt")) if test_kt_root.is_dir() else []
    data_classes: dict[str, set[str]] = {}
    for f in all_kt:
        src = f.read_text(encoding="utf-8")
        for m in re.finditer(r"\bdata\s+class\s+([A-Z][A-Za-z0-9_]*)\s*\(", src):
            params = set(re.findall(r"\b(?:val|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", _extract_balanced_parens(src, m.end() - 1)[0]))
            check(len(params) > 0, f"data class {m.group(1)} has no params")
            data_classes[m.group(1)] = params
    check(len(data_classes) >= 7, f"Expected >= 7 data classes, found {sorted(data_classes)}")
    checked = 0
    for f in all_kt + test_kt:
        src = f.read_text(encoding="utf-8")
        for cls_name, declared in data_classes.items():
            for mc in re.finditer(rf"(?<![A-Za-z0-9_.]){re.escape(cls_name)}\s*\(", src):
                if re.search(r"\bdata\s+class\s+$", src[max(0, mc.start() - 32) : mc.start()]):
                    continue
                checked += 1
                args = _split_top_level_args(_extract_balanced_parens(src, mc.end() - 1)[0])
                check(len(args) <= len(declared), f"Too many args in {cls_name} in {f.relative_to(REPO_ROOT)}")
                seen: set[str] = set()
                for arg in args:
                    nm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", arg)
                    if nm is not None:
                        check(nm.group(1) in declared and nm.group(1) not in seen, f"Bad/dup arg {nm.group(1)!r} in {cls_name}")
                        seen.add(nm.group(1))
    check(checked >= 15, f"Expected >= 15 calls checked, found {checked}")


def test_android_mesh_client_portability_contracts() -> None:
    kt = (REPO_ROOT / "mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneMeshClient.kt").read_text(encoding="utf-8")
    for tok in (
        'hw.optDouble("thermal_c").takeIf { it.isFinite() }', "Double.NaN",
        'const val NODE_SERVICE_TYPE = "_sandrune-node._tcp."', "activeNodeListener",
        "mgr.discoverServices(SandruneMeshValidator.NODE_SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, nodeListener)",
        "probeNodeManifest(host = canonHost, port = beaconPort)",
        'require(peer.role != NodeRole.CLIENT_ONLY) { "Cannot send chat to client-only node: ${peer.name}" }',
        'CLIENT_ONLY("client-only")',
    ):
        check(tok in kt, f"Missing mesh client contract token: {tok}")


_ALL_TESTS = (
    test_android_vulkan_loader_ordering_and_guards, test_adb_target_parsing_and_injection_rejection,
    test_adb_shell_snippets_posix_no_awk, test_hardware_eval_adb_transport_e2e_mocked,
    test_bench_memory_roof_adb_transport_mocked, test_build_android_script_syntax_and_dry_run,
    test_jni_kotlin_gradle_and_ci_contracts, test_android_ci_workflow_pins_and_permissions,
    test_ssh_non_regression_and_hygiene, test_silicon_kernel_record_and_ui_lifecycle_contracts,
    test_android_file_picker_and_kotlin_constructor_consistency, test_android_mesh_client_portability_contracts,
)


def main() -> int:
    for fn in _ALL_TESTS:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"ALL ANDROID PORTABILITY TESTS PASSED ({len(_ALL_TESTS)}/{len(_ALL_TESTS)})")
    return 0


class TestAndroidPortability(unittest.TestCase):
    def test_android_portability_suite(self) -> None:
        for fn in _ALL_TESTS:
            with self.subTest(check=fn.__name__):
                fn()

    def test_android_mesh_ssrf_and_jni_env_mutex_parity(self) -> None:
        vec_path = REPO_ROOT / "tests/mesh_ssrf_vectors.json"
        self.assertTrue(vec_path.is_file())
        vectors = json.loads(vec_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(vectors["allowed_hosts"]), 10)
        self.assertGreaterEqual(len(vectors["rejected_hosts"]), 15)
        kt_src = (REPO_ROOT / "mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneMeshClient.kt").read_text(encoding="utf-8")
        for tok in ('MessageDigest.getInstance("SHA-256")', "'%'", "require(expectedPinnedIp in validated)", "validated.firstOrNull { !it.contains(':') } ?: validated.first()"):
            self.assertIn(tok, kt_src)
        jni_src = (REPO_ROOT / "mobile/android/jni/sandrune_jni.cpp").read_text(encoding="utf-8")
        self.assertIn("std::recursive_mutex& env_init_mutex()", jni_src)
        for bad in ("setenv(", "unsetenv("):
            self.assertNotIn(bad, jni_src)
        self.assertIn("mparams.engram_path = engram_path.c_str()", jni_src)
        state_kt = (REPO_ROOT / "mobile/android/kotlin/tech/kyanitelabs/sandrune/ui/SandruneMobileState.kt").read_text(encoding="utf-8")
        for tok in ("val backupFile = File(canonicalDir,", "backupFile.toPath(), destFile.toPath()"):
            self.assertIn(tok, state_kt)
        self.assertIn("clamping SANDRUNE_ANDROID_MIN_MEM_MIB", jni_src)


if __name__ == "__main__":
    raise SystemExit(main())
