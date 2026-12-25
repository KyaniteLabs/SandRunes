#!/usr/bin/env python3
"""Tests for TP-10 ARM SIMD dispatch policy and bare-metal parity planner."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))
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


def _wl(kind="quant_gemv", quant="q4_k", m=1, n=128, k=4096, threads=4) -> WorkloadSpec:
    return WorkloadSpec(kind=kind, quant=quant, m=m, n=n, k=k, threads=threads)


class ArmSimdPlannerTests(unittest.TestCase):
    def test_presets_and_cpuinfo_parsing(self):
        self.assertEqual(set(CPU_PRESETS.keys()), {"apple_m1", "apple_m2", "apple_m3", "apple_m4", "neoverse_v2_grace", "jetson_orin", "x86_avx512_vnni"})
        for p in CPU_PRESETS.values():
            self.assertTrue(p.arch in ("aarch64", "x86_64") and len(p.features) == len(set(p.features)))
        self.assertTrue("sme2" in CPU_PRESETS["apple_m4"].features and CPU_PRESETS["apple_m4"].sme_svl_bits == 512)
        self.assertTrue(CPU_PRESETS["neoverse_v2_grace"].sve_vl_bits == 128 and "sme" not in CPU_PRESETS["neoverse_v2_grace"].features)
        self.assertTrue(CPU_PRESETS["x86_avx512_vnni"].arch == "x86_64" and "avx512_vnni" in CPU_PRESETS["x86_avx512_vnni"].features)

        arm_txt = "processor : 0\nFeatures : fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 sdotcalc asimdfhm dit uscat ilrcpc flagm ssbs sb paca pacg dcpodp flagm2 frint fsqrt\n"
        self.assertEqual(set(detect_features_from_cpuinfo(arm_txt)), {"neon", "fp16", "dotprod"})
        x86_txt = "processor : 0\nflags : fpu avx2 avx512f avx512bw avx512vl avx512_vnni amx_int8\n"
        self.assertEqual(set(detect_features_from_cpuinfo(x86_txt)), {"avx2", "avx512", "avx512_vnni", "amx"})
        self.assertEqual((detect_features_from_cpuinfo(""), detect_features_from_cpuinfo("hello world\n")), ((), ()))
        self.assertEqual(detect_features_from_cpuinfo("Features_extra : neon asimddp\nmyflags : avx2 avx512f\nFeatures\t: asimd\n"), ("neon",))

    def test_kernel_selection_flags_and_parity(self):
        m1, m4, grace, x86 = (CPU_PRESETS[k] for k in ("apple_m1", "apple_m4", "neoverse_v2_grace", "x86_avx512_vnni"))
        sme_only = ArmCpuProfile("sme_only", "aarch64", 8, 100.0, ("neon", "fp16", "dotprod", "sme"), sme_svl_bits=512)
        cases = (
            (m4, _wl(kind="prefill_gemm", m=512, n=4096, k=4096), "sme2"),
            (sme_only, _wl(n=64), "sme"),
            (m4, _wl(n=1), "i8mm"),
            (grace, _wl(kind="moe_cpu_offload", n=8), "sve2"),
            (m1, _wl(n=1), "dotprod"),
            (m1, _wl(quant="f16", n=1), "neon_fp16"),
            (ArmCpuProfile("plain", "aarch64", 4, 50.0, ("neon",)), _wl(quant="f32", n=1), "neon"),
            (x86, _wl(n=1), "avx512_vnni"),
            (ArmCpuProfile("bare", "aarch64", 1, 10.0, ()), _wl(quant="f16", n=1), "scalar"),
        )
        for prof, wl, exp in cases:
            with self.subTest(prof=prof.name, exp=exp):
                self.assertEqual(select_simd_kernel(prof, wl)["selected_kernel"], exp)

        p_m4 = select_simd_kernel(m4, _wl())
        self.assertTrue("-DGGML_CPU_KLEIDIAI=ON" in p_m4["cmake_flags"] and "+i8mm" in p_m4["march_hint"])
        p_arm = select_simd_kernel(ArmCpuProfile("bare_arm", "aarch64", 4, 50.0, ("neon",)), _wl())
        march_flag = [f for f in p_arm["cmake_flags"] if f.startswith("-DCMAKE_C_FLAGS=")][0]
        self.assertTrue("+dotprod" not in march_flag and "+fp16" not in march_flag)
        self.assertNotIn("-DGGML_AVX2=ON", select_simd_kernel(ArmCpuProfile("x86_bare", "x86_64", 4, 50.0, ()), _wl())["cmake_flags"])
        gaps = select_simd_kernel(m1, _wl(n=64, kind="prefill_gemm", m=512))["coverage_gaps"]
        self.assertTrue("i8mm" in gaps and "sme" in gaps)
        self.assertEqual(select_simd_kernel(grace, _wl()), select_simd_kernel(grace, _wl()))

        report = audit_bare_metal_parity([m1, m4], [_wl(), _wl(kind="prefill_gemm", m=8)])
        self.assertEqual((report["schema"], len(report["parity_matrix"])), (SCHEMA, 4))
        self.assertTrue(len(report["recommendations"]) >= 2 and report["worst_parity_pair"] is not None)
        self.assertGreater(select_simd_kernel(m4, _wl(n=64))["desktop_parity_ratio_vs_avx512_vnni"],
                           select_simd_kernel(m1, _wl(n=64))["desktop_parity_ratio_vs_avx512_vnni"])
        self.assertLess(select_simd_kernel(m1, _wl())["desktop_parity_ratio_vs_avx512_vnni"], 1.0)
        for profs, wls in (([], [_wl()]), ([m1], [])):
            with self.assertRaises(PlanError):
                audit_bare_metal_parity(profs, wls)

    def test_fail_closed_validation(self):
        bad_profiles = (
            ("bad", "aarch64", True, 1.0, ("neon",)), ("bad", "aarch64", 4, float("nan"), ("neon",)),
            ("bad", "aarch64", 4, float("inf"), ("neon",)), ("bad", "aarch64", 4, 10**400, ("neon",)),
            ("bad", "aarch64", 0, 1.0, ("neon",)), ("bad", "aarch64", 4, 1.0, ("neon", "warp9")),
            ("bad", "riscv", 4, 1.0, ()), ("bad\nname", "aarch64", 4, 1.0, ("neon",)),
            ("bad\x7f", "aarch64", 4, 1.0, ("neon",)), ("   ", "aarch64", 4, 1.0, ("neon",)),
        )
        for args in bad_profiles:
            with self.subTest(profile=repr(args)[:40]), self.assertRaises(PlanError):
                ArmCpuProfile(*args)
        with self.assertRaises((PlanError, OverflowError, ValueError)):
            ArmCpuProfile("bad", "aarch64", 4, 10.0 ** 400, ("neon",))
        for kw in (
            dict(sve_vl_bits=100, features=("sve",)), dict(sve_vl_bits=4096, features=("sve",)),
            dict(sme_svl_bits=96, features=("sme",)), dict(features=("sve",)),
            dict(arch="x86_64", features=("sve",), sve_vl_bits=128),
            dict(features=("neon",), sve_vl_bits=128), dict(features=("neon",), sme_svl_bits=256),
        ):
            with self.subTest(vl=kw), self.assertRaises(PlanError):
                ArmCpuProfile("bad", kw.pop("arch", "aarch64"), 4, 1.0, **kw)
        for args in (
            ("quant_gemv", "q4_k", True, 1, 1, 1), ("quant_gemv", "q4_k", 0, 1, 1, 1),
            ("quant_gemv", "q4_k", 1, 1, 1, 0), ("speculative", "q4_k", 1, 1, 1, 1),
            ("quant_gemv", "q2_k", 1, 1, 1, 1), ("", "q4_k", 1, 1, 1, 1),
        ):
            with self.subTest(wl=args), self.assertRaises(PlanError):
                WorkloadSpec(*args)

        self.assertTrue(ARM_FEATURES.isdisjoint(X86_FEATURES))
        for arch, feats in (("x86_64", sorted(ARM_FEATURES)), ("aarch64", sorted(X86_FEATURES))):
            for feat in feats:
                with self.subTest(arch=arch, feat=feat), self.assertRaises(PlanError):
                    ArmCpuProfile("bad", arch, 4, 100.0, (feat,))
        mut = ArmCpuProfile("x", "x86_64", 4, 100.0, ("avx2",))
        mut.features = ("i8mm", "dotprod", "sve2", "sme", "sme2")
        mut.sve_vl_bits, mut.sme_svl_bits = 256, 512
        for tier in mut.features:
            with self.subTest(tier=tier):
                self.assertFalse(_tier_supported(mut, tier))
        with self.assertRaises(PlanError):
            select_simd_kernel(ArmCpuProfile("huge_bw", "aarch64", 4, 1e308, ("neon", "dotprod")), _wl())

    def test_cli_roundtrips_and_errors(self):
        def run(argv):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(argv)
            return code, out.getvalue(), err.getvalue()

        c, o, e = run(["select", "--preset", "apple_m4", "--kind", "prefill_gemm", "--quant", "q8_0", "--m", "512", "--n", "4096", "--k", "4096", "--threads", "8", "--json"])
        self.assertEqual((c, e, json.loads(o)["schema"], json.loads(o)["selected_kernel"]), (0, "", SCHEMA, "sme2"))
        c, o, _ = run(["presets"])
        self.assertTrue(c == 0 and "apple_m1" in json.loads(o)["presets"])
        c, o, _ = run(["parity", "--presets", "apple_m1", "apple_m4", "--json"])
        self.assertEqual((c, len(json.loads(o)["parity_matrix"])), (0, 10))
        c, _, e = run(["select", "--preset", "nonexistent"])
        self.assertTrue(c == 2 and e.startswith("ERROR: ") and "Traceback" not in e)
        with self.assertRaises(ValueError):
            _dump_json({"x": float("nan")})
        for raw in ('{"mem_bw_gbps": NaN}', '{"cores": 4, "cores": 8}', '{"mem_bw_gbps": 1e400}'):
            with self.subTest(raw=raw), self.assertRaises(PlanError):
                _load_json(raw, "profile")
        for flag in ("--m", "--n", "--k", "--threads"):
            with self.subTest(flag=flag):
                c, _, e = run(["select", "--preset", "apple_m1", "--kind", "quant_gemv", "--quant", "q4_k", flag, "0", "--json"])
                self.assertTrue(c == 2 and e.startswith("ERROR: "))


if __name__ == "__main__":
    unittest.main()
