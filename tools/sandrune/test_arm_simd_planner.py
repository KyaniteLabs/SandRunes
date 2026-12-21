#!/usr/bin/env python3
"""Tests for TP-10 ARM SIMD dispatch policy and bare-metal parity planner."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest

sys.path.insert(0, ".")

from tools.sandrune.arm_simd_planner import (  # noqa: E402
    ARM_FEATURES,
    CPU_PRESETS,
    SCHEMA,
    X86_FEATURES,
    ArmCpuProfile,
    PlanError,
    WorkloadSpec,
    _dump_json,
    _load_json,
    _tier_supported,
    audit_bare_metal_parity,
    detect_features_from_cpuinfo,
    main,
    select_simd_kernel,
)


def _m1() -> ArmCpuProfile:
    return CPU_PRESETS["apple_m1"]


def _m4() -> ArmCpuProfile:
    return CPU_PRESETS["apple_m4"]


def _grace() -> ArmCpuProfile:
    return CPU_PRESETS["neoverse_v2_grace"]


def _x86() -> ArmCpuProfile:
    return CPU_PRESETS["x86_avx512_vnni"]


def _wl(kind="quant_gemv", quant="q4_k", m=1, n=128, k=4096, threads=4) -> WorkloadSpec:
    return WorkloadSpec(kind=kind, quant=quant, m=m, n=n, k=k, threads=threads)


class PresetTests(unittest.TestCase):
    def test_presets_schema_and_counts(self):
        self.assertEqual(
            {"apple_m1", "apple_m2", "apple_m3", "apple_m4", "neoverse_v2_grace",
             "jetson_orin", "x86_avx512_vnni"},
            set(CPU_PRESETS.keys()),
        )
        for preset in CPU_PRESETS.values():
            self.assertEqual(preset.arch in ("aarch64", "x86_64"), True)
            self.assertEqual(len(preset.features), len(set(preset.features)))

    def test_m4_has_sme2_svl512(self):
        self.assertIn("sme2", _m4().features)
        self.assertEqual(_m4().sme_svl_bits, 512)

    def test_grace_sve_vl128_no_sme(self):
        self.assertEqual(_grace().sve_vl_bits, 128)
        self.assertNotIn("sme", _grace().features)

    def test_x86_baseline(self):
        x86 = _x86()
        self.assertEqual(x86.arch, "x86_64")
        self.assertIn("avx512_vnni", x86.features)


class CpuInfoParsingTests(unittest.TestCase):
    def test_arm_features_line(self):
        text = (
            "processor : 0\n"
            "Features : fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics "
            "fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop sha3 sm3 sm4 "
            "asimddp sha512 sdotcalc asimdfhm dit uscat ilrcpc flagm ssbs sb "
            "paca pacg dcpodp flagm2 frint fsqrt\n"
        )
        feats = detect_features_from_cpuinfo(text)
        self.assertEqual(set(feats), {"neon", "fp16", "dotprod"})

    def test_x86_flags_line(self):
        text = (
            "processor : 0\n"
            "flags : fpu avx2 avx512f avx512bw avx512vl avx512_vnni amx_int8\n"
        )
        feats = detect_features_from_cpuinfo(text)
        self.assertEqual(set(feats), {"avx2", "avx512", "avx512_vnni", "amx"})

    def test_empty_and_garbage(self):
        self.assertEqual(detect_features_from_cpuinfo(""), ())
        self.assertEqual(detect_features_from_cpuinfo("hello world\n"), ())

    def test_exact_key_match_only(self):
        text = (
            "Features_extra : neon asimddp\n"
            "myflags : avx2 avx512f\n"
            "Features\t: asimd\n"
        )
        self.assertEqual(detect_features_from_cpuinfo(text), ("neon",))


class KernelSelectionTests(unittest.TestCase):
    def test_sme2_selected_m4_prefill(self):
        plan = select_simd_kernel(_m4(), _wl(kind="prefill_gemm", m=512, n=4096, k=4096))
        self.assertEqual(plan["selected_kernel"], "sme2")

    def test_sme_selected_sme_only_profile_batched(self):
        p = ArmCpuProfile("sme_only", "aarch64", 8, 100.0, ("neon", "fp16", "dotprod", "sme"), sme_svl_bits=512)
        plan = select_simd_kernel(p, _wl(n=64))
        self.assertEqual(plan["selected_kernel"], "sme")

    def test_sme_not_for_gemv_single_row(self):
        plan = select_simd_kernel(_m4(), _wl(n=1))
        self.assertEqual(plan["selected_kernel"], "i8mm")

    def test_sve2_selected_grace_batched(self):
        plan = select_simd_kernel(_grace(), _wl(kind="moe_cpu_offload", n=8))
        self.assertEqual(plan["selected_kernel"], "sve2")

    def test_i8mm_for_quant_matvec_m4(self):
        plan = select_simd_kernel(_m4(), _wl(n=1))
        self.assertEqual(plan["selected_kernel"], "i8mm")

    def test_dotprod_for_m1_quant_matvec(self):
        plan = select_simd_kernel(_m1(), _wl(n=1))
        self.assertEqual(plan["selected_kernel"], "dotprod")

    def test_neon_fp16_for_f16(self):
        plan = select_simd_kernel(_m1(), _wl(quant="f16", n=1))
        self.assertEqual(plan["selected_kernel"], "neon_fp16")

    def test_neon_fallback_for_f32_no_dotprod(self):
        p = ArmCpuProfile("plain", "aarch64", 4, 50.0, ("neon",))
        plan = select_simd_kernel(p, _wl(quant="f32", n=1))
        self.assertEqual(plan["selected_kernel"], "neon")

    def test_avx512_vnni_selected_x86(self):
        plan = select_simd_kernel(_x86(), _wl(n=1))
        self.assertEqual(plan["selected_kernel"], "avx512_vnni")

    def test_scalar_when_nothing_matches(self):
        p = ArmCpuProfile("bare", "aarch64", 1, 10.0, ())
        plan = select_simd_kernel(p, _wl(quant="f16", n=1))
        self.assertEqual(plan["selected_kernel"], "scalar")

    def test_cmake_flags_kleidiai_on_arm(self):
        plan = select_simd_kernel(_m4(), _wl())
        self.assertIn("-DGGML_CPU_KLEIDIAI=ON", plan["cmake_flags"])
        self.assertIn("+i8mm", plan["march_hint"])

    def test_cmake_flags_gated_on_features(self):
        arm_bare = ArmCpuProfile("bare_arm", "aarch64", 4, 50.0, ("neon",))
        plan_arm = select_simd_kernel(arm_bare, _wl())
        march_flag = [f for f in plan_arm["cmake_flags"] if f.startswith("-DCMAKE_C_FLAGS=")][0]
        self.assertNotIn("+dotprod", march_flag)
        self.assertNotIn("+fp16", march_flag)

        x86_no_avx2 = ArmCpuProfile("x86_bare", "x86_64", 4, 50.0, ())
        plan_x86 = select_simd_kernel(x86_no_avx2, _wl())
        self.assertNotIn("-DGGML_AVX2=ON", plan_x86["cmake_flags"])

    def test_coverage_gaps_on_m1(self):
        plan = select_simd_kernel(_m1(), _wl(n=64, kind="prefill_gemm", m=512))
        self.assertIn("i8mm", plan["coverage_gaps"])
        self.assertIn("sme", plan["coverage_gaps"])

    def test_deterministic_repeat_calls(self):
        a = select_simd_kernel(_grace(), _wl())
        b = select_simd_kernel(_grace(), _wl())
        self.assertEqual(a, b)


class ParityAuditTests(unittest.TestCase):
    def test_audit_shape(self):
        report = audit_bare_metal_parity([_m1(), _m4()], [_wl(), _wl(kind="prefill_gemm", m=8)])
        self.assertEqual(report["schema"], SCHEMA)
        self.assertEqual(len(report["parity_matrix"]), 4)
        self.assertGreaterEqual(len(report["recommendations"]), 2)
        self.assertIsNotNone(report["worst_parity_pair"])

    def test_m4_better_than_m1(self):
        wl = _wl(n=64)
        r4 = select_simd_kernel(_m4(), wl)["desktop_parity_ratio_vs_avx512_vnni"]
        r1 = select_simd_kernel(_m1(), wl)["desktop_parity_ratio_vs_avx512_vnni"]
        self.assertGreater(r4, r1)

    def test_m1_below_desktop_parity(self):
        plan = select_simd_kernel(_m1(), _wl())
        self.assertLess(plan["desktop_parity_ratio_vs_avx512_vnni"], 1.0)

    def test_audit_empty_lists_rejected(self):
        with self.assertRaises(PlanError):
            audit_bare_metal_parity([], [_wl()])
        with self.assertRaises(PlanError):
            audit_bare_metal_parity([_m1()], [])


class FailClosedTests(unittest.TestCase):
    def test_reject_bool_int(self):
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", True, 1.0, ("neon",))
        with self.assertRaises(PlanError):
            WorkloadSpec("quant_gemv", "q4_k", True, 1, 1, 1)

    def test_reject_nan_bw(self):
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 4, float("nan"), ("neon",))

    def test_reject_inf_bw(self):
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 4, float("inf"), ("neon",))

    def test_reject_10_400_bw(self):
        with self.assertRaises((PlanError, OverflowError, ValueError)):
            ArmCpuProfile("bad", "aarch64", 4, 10.0 ** 400, ("neon",))

    def test_reject_nonpositive(self):
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 0, 1.0, ("neon",))
        with self.assertRaises(PlanError):
            WorkloadSpec("quant_gemv", "q4_k", 0, 1, 1, 1)
        with self.assertRaises(PlanError):
            WorkloadSpec("quant_gemv", "q4_k", 1, 1, 1, 0)

    def test_reject_unknown_feature(self):
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 4, 1.0, ("neon", "warp9"))

    def test_reject_unknown_arch_kind_quant(self):
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "riscv", 4, 1.0, ())
        with self.assertRaises(PlanError):
            WorkloadSpec("speculative", "q4_k", 1, 1, 1, 1)
        with self.assertRaises(PlanError):
            WorkloadSpec("quant_gemv", "q2_k", 1, 1, 1, 1)

    def test_reject_bad_vector_lengths(self):
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 4, 1.0, ("sve",), sve_vl_bits=100)
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 4, 1.0, ("sve",), sve_vl_bits=4096)
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 4, 1.0, ("sme",), sme_svl_bits=96)
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 4, 1.0, ("sve",))  # missing vl
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "x86_64", 4, 1.0, ("sve",), sve_vl_bits=128)
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 4, 1.0, ("neon",), sve_vl_bits=128)
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad", "aarch64", 4, 1.0, ("neon",), sme_svl_bits=256)

    def test_reject_cross_arch_features(self):
        self.assertTrue(ARM_FEATURES.isdisjoint(X86_FEATURES))
        for feat in sorted(ARM_FEATURES):
            with self.subTest(arch="x86_64", feat=feat):
                with self.assertRaises(PlanError):
                    ArmCpuProfile("bad", "x86_64", 4, 100.0, (feat,))
        for feat in sorted(X86_FEATURES):
            with self.subTest(arch="aarch64", feat=feat):
                with self.assertRaises(PlanError):
                    ArmCpuProfile("bad", "aarch64", 4, 100.0, (feat,))

    def test_tier_supported_guards_arm_tiers_by_arch(self):
        # Defense-in-depth check even if an object is mutated post-construction.
        p = ArmCpuProfile("x", "x86_64", 4, 100.0, ("avx2",))
        p.features = ("i8mm", "dotprod", "sve2", "sme", "sme2")
        p.sve_vl_bits = 256
        p.sme_svl_bits = 512
        for tier in ("i8mm", "dotprod", "sve2", "sme", "sme2"):
            with self.subTest(tier=tier):
                self.assertFalse(_tier_supported(p, tier))

    def test_reject_non_finite_throughput_overflow(self):
        p = ArmCpuProfile("huge_bw", "aarch64", 4, 1e308, ("neon", "dotprod"))
        with self.assertRaises(PlanError):
            select_simd_kernel(p, _wl())

    def test_reject_huge_int_bw_overflow(self):
        with self.assertRaises(PlanError):
            ArmCpuProfile("huge_int_bw", "aarch64", 4, 10**400, ("neon",))

    def test_reject_control_chars_and_blank(self):
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad\nname", "aarch64", 4, 1.0, ("neon",))
        with self.assertRaises(PlanError):
            ArmCpuProfile("bad\x7f", "aarch64", 4, 1.0, ("neon",))
        with self.assertRaises(PlanError):
            ArmCpuProfile("   ", "aarch64", 4, 1.0, ("neon",))
        with self.assertRaises(PlanError):
            WorkloadSpec("", "q4_k", 1, 1, 1, 1)


class CliTests(unittest.TestCase):
    def _run(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_select_json_roundtrip(self):
        code, out, err = self._run(
            ["select", "--preset", "apple_m4", "--kind", "prefill_gemm",
             "--quant", "q8_0", "--m", "512", "--n", "4096", "--k", "4096",
             "--threads", "8", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertEqual(data["schema"], SCHEMA)
        self.assertEqual(data["selected_kernel"], "sme2")

    def test_presets_json(self):
        code, out, _ = self._run(["presets"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertIn("apple_m1", data["presets"])

    def test_parity_json(self):
        code, out, _ = self._run(["parity", "--presets", "apple_m1", "apple_m4", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(len(data["parity_matrix"]), 10)  # 2 profiles x 5 kinds

    def test_error_exit2_no_traceback(self):
        code, _, err = self._run(["select", "--preset", "nonexistent"])
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("ERROR: "))
        self.assertNotIn("Traceback", err)

    def test_json_dump_rejects_nan(self):
        with self.assertRaises(ValueError):
            _dump_json({"x": float("nan")})

    def test_load_json_rejects_nan_constant(self):
        with self.assertRaises(PlanError):
            _load_json('{"mem_bw_gbps": NaN}', "profile")

    def test_load_json_rejects_duplicate_keys(self):
        with self.assertRaises(PlanError):
            _load_json('{"cores": 4, "cores": 8}', "profile")

    def test_load_json_rejects_float_overflow_1e400(self):
        with self.assertRaises(PlanError):
            _load_json('{"mem_bw_gbps": 1e400}', "profile")

    def test_cli_select_rejects_zero_dimensions_and_threads(self):
        for flag in ("--m", "--n", "--k", "--threads"):
            with self.subTest(flag=flag):
                code, _, err = self._run(
                    ["select", "--preset", "apple_m1", "--kind", "quant_gemv",
                     "--quant", "q4_k", flag, "0", "--json"]
                )
                self.assertEqual(code, 2, f"{flag} 0 should fail with exit 2")
                self.assertTrue(err.startswith("ERROR: "))


if __name__ == "__main__":
    unittest.main()
