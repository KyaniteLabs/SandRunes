#!/usr/bin/env python3
"""Unit and live parity/ABBA tests for tools/sandrune/evolve/baremetal_cpu_eval.py."""

from __future__ import annotations

import random
import shutil
import unittest

from tools.sandrune.evolve import baremetal_cpu_eval as bce


class TestBaremetalCpuEval(unittest.TestCase):
    def test_genome_validation_and_ids(self) -> None:
        g1 = bce.BaremetalCpuGenome("q4_0", "avx2", rows_per_iter=4, k_unroll=2, prefetch_dist=2, simd_width=256)
        g2 = bce.BaremetalCpuGenome("q4_0", "avx2", rows_per_iter=4, k_unroll=2, prefetch_dist=2, simd_width=256)
        g3 = bce.BaremetalCpuGenome("q4_0", "avx2", rows_per_iter=2, k_unroll=2, prefetch_dist=2, simd_width=256)
        self.assertEqual(g1.genome_id(), g2.genome_id())
        self.assertNotEqual(g1.genome_id(), g3.genome_id())

        # Invalid quant / ISA / width combinations rejected cleanly
        with self.assertRaises(ValueError):
            bce.BaremetalCpuGenome("q2_K", "avx2")
        with self.assertRaises(ValueError):
            bce.BaremetalCpuGenome("q4_0", "neon", simd_width=256)
        with self.assertRaises(ValueError):
            bce.BaremetalCpuGenome("q4_0", "scalar", simd_width=256)
        with self.assertRaises(ValueError):
            bce.BaremetalCpuGenome("q4_0", "avx2", rows_per_iter=3)
        with self.assertRaises(ValueError):
            bce.BaremetalCpuGenome("q4_0", "avx2", k_unroll=3)
        with self.assertRaises(ValueError):
            bce.BaremetalCpuGenome("q4_0", "avx2", prefetch_dist=3)

    def test_mutation_and_code_emission_all_quants(self) -> None:
        rng = random.Random(7)
        for q in bce.VALID_QUANTS:
            for isa, width in (("avx2", 256), ("neon", 128), ("scalar", 128)):
                g = bce.BaremetalCpuGenome(q, isa, rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=width)
                m = g.mutate(rng)
                self.assertNotEqual(g.genome_id(), m.genome_id())
                src = bce.emit_c_kernel(m, "test_fn")
                self.assertIn("static void test_fn", src)
                if m.prefetch_dist > 0:
                    self.assertIn("__builtin_prefetch", src)

    def test_host_support_sources_arm64_scalar_links_neon(self) -> None:
        arm_scalar = bce._host_support_sources("scalar", "aarch64")
        self.assertEqual([p.name for p, _ in arm_scalar], ["simd_neon.c"])
        arm_neon = bce._host_support_sources("neon", "arm64")
        self.assertEqual([p.name for p, _ in arm_neon], ["simd_neon.c"])
        x64_scalar = bce._host_support_sources("scalar", "x86_64")
        self.assertEqual([p.name for p, _ in x64_scalar], ["avx2.c"])

    def test_paired_ci95_consistent_estimator_brackets_speedup(self) -> None:
        # Skewed and small-n samples where median speedup & mean-ratio CI previously disagreed
        cases = [
            ([100.0, 101.0, 102.0, 300.0], [100.0, 100.0, 100.0, 100.0]),
            ([120.0, 118.0], [100.0, 102.0]),
            ([50.0, 52.0, 49.0, 51.0, 50.5, 49.5], [40.0, 41.0, 39.5, 40.5, 40.2, 39.8]),
            ([100.0, 100.0, 100.0, 100.0], [100.0, 100.0, 100.0, 100.0]),
        ]
        for a_s, b_s in cases:
            sp, lo, hi = bce._paired_ci95_pct(a_s, b_s)
            self.assertLessEqual(lo, sp + 1e-12)
            self.assertLessEqual(sp, hi + 1e-12)

        # Exact Student-t 95% critical values via regularized incomplete beta for all df >= 1
        self.assertLess(abs(bce._student_t_975(1) - 12.7062047364), 1e-7)
        self.assertLess(abs(bce._student_t_975(3) - 3.1824463053), 1e-7)
        self.assertLess(abs(bce._student_t_975(31) - 2.0395134464), 1e-7)
        self.assertLess(abs(bce._student_t_975(100) - 1.9839715184), 1e-7)

    def test_honest_isa_gating_and_pure_scalar_emission(self) -> None:
        # P2-New-2: Reject mismatched host/target ISA cleanly
        with self.assertRaises(ValueError):
            bce.validate_isa_for_host("neon", host_machine="x86_64")
        with self.assertRaises(ValueError):
            bce.validate_isa_for_host("avx2", host_machine="aarch64")
        with self.assertRaises(ValueError):
            bce.validate_isa_for_host("avx2", host_machine="x86_64", host_isa="scalar")
        bce.validate_isa_for_host("scalar", host_machine="x86_64")
        bce.validate_isa_for_host("scalar", host_machine="aarch64")
        bce.validate_isa_for_host("neon", host_machine="aarch64")

        # Live rejection when requesting neon on an x86_64 host
        import platform
        if platform.machine().lower() in ("x86_64", "amd64"):
            with self.assertRaises(ValueError):
                bce.search_baremetal_cpu_kernels("q4_0", isa="neon", budget=1)

        # Scalar emission must not emit SIMD vector typedefs/helpers
        for q in bce.VALID_QUANTS:
            s_a = bce.baseline_cpu_genome(q, isa="scalar")
            s_b = bce.BaremetalCpuGenome(q, "scalar", rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=128)
            hsrc = bce._emit_harness_source(s_a, s_b)
            self.assertNotIn("vector_size", hsrc)
            self.assertNotIn("ev_dot8_", hsrc)

    def test_candidate_pool_includes_simd_width_space(self) -> None:
        # AVX2 has 4 * 3 * 4 * 2 * 3 = 288 total genomes (287 non-baseline) with accum_chains
        pool60 = bce.generate_candidate_pool("q4_0", isa="avx2", budget=60, seed=42)
        self.assertEqual(len(pool60), 60)
        self.assertEqual(len({g.genome_id() for g in pool60}), 60)
        self.assertEqual({g.simd_width for g in pool60}, {128, 256})

        pool_all = bce.generate_candidate_pool("q4_0", isa="avx2", budget=300, seed=42)
        self.assertEqual(len(pool_all), 287)

        pool_scalar = bce.generate_candidate_pool("q4_0", isa="scalar", budget=200, seed=42)
        self.assertEqual(len(pool_scalar), 143)

    def test_live_parity_abba_and_aa_noise_floor(self) -> None:
        compilers = [c for c in ("clang", "gcc") if shutil.which(c)]
        if not compilers:
            cc_fallback = shutil.which("cc")
            if cc_fallback:
                compilers = [cc_fallback]
        if not compilers:
            self.skipTest("No host C compiler available")

        host_isa = bce.detect_host_isa()
        width = 256 if host_isa == "avx2" else 128

        # P1-1 & P2-13: Verify clean -Werror compilation and strict parity under EVERY installed compiler (Clang & GCC)
        for cc_name in compilers:
            cc_path = shutil.which(cc_name)
            for q in bce.VALID_QUANTS:
                base = bce.baseline_cpu_genome(q, isa=host_isa)
                cand = bce.BaremetalCpuGenome(
                    q, host_isa, rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=width
                )
                res = bce.evaluate_abba_pair(base, cand, m=64, k=512, rounds=2, iters_per_sample=2, cc=cc_path)
                self.assertTrue(res.ok, msg=f"{cc_name} {q} eval failed: {res.error}")
                self.assertTrue(res.a_parity_ok, msg=f"{cc_name} {q} A parity failed: nmse={res.a_nmse} ma={res.a_max_abs}")
                self.assertTrue(res.b_parity_ok, msg=f"{cc_name} {q} B parity failed: nmse={res.b_nmse} ma={res.b_max_abs}")
                self.assertTrue(res.ab_parity_ok, msg=f"{cc_name} {q} AB parity failed: diff={res.max_ab_diff}")
                self.assertEqual(res.max_ab_diff, 0.0, msg=f"{cc_name} {q} equal-width must be exact")
                self.assertLessEqual(res.ci95_low_pct, res.speedup_pct + 1e-12)
                self.assertLessEqual(res.speedup_pct, res.ci95_high_pct + 1e-12)
                self.assertTrue(res.baab_alternation)
                self.assertGreater(res.a_median_us, 0.0)
                self.assertGreater(res.b_median_us, 0.0)
                self.assertGreater(res.a_gflops, 0.0)
                self.assertGreater(res.b_gbps, 0.0)

            # Also verify mixed width (256 vs 128) compiles cleanly with -Werror on AVX2 hosts
            if host_isa == "avx2":
                a256 = bce.BaremetalCpuGenome("q4_K", "avx2", rows_per_iter=2, k_unroll=1, prefetch_dist=0, simd_width=256)
                b128 = bce.BaremetalCpuGenome("q4_K", "avx2", rows_per_iter=2, k_unroll=1, prefetch_dist=0, simd_width=128)
                mix = bce.evaluate_abba_pair(a256, b128, m=64, k=512, rounds=2, iters_per_sample=2, cc=cc_path)
                self.assertTrue(mix.ok, msg=f"{cc_name} mixed-width failed: {mix.error}")
                self.assertTrue(mix.ab_parity_ok, msg=f"{cc_name} mixed-width parity failed: diff={mix.max_ab_diff}")

            # Verify scalar ISA compiles cleanly under -Werror on both compilers
            s_a = bce.baseline_cpu_genome("q4_0", isa="scalar")
            s_b = bce.BaremetalCpuGenome("q4_0", "scalar", rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=128)
            s_res = bce.evaluate_abba_pair(s_a, s_b, m=64, k=512, rounds=2, iters_per_sample=2, cc=cc_path)
            self.assertTrue(s_res.ok, msg=f"{cc_name} scalar failed: {s_res.error}")
            self.assertTrue(s_res.ab_parity_ok)

        # Verify A/A noise floor calibration and bounded search end-to-end
        report = bce.search_baremetal_cpu_kernels(
            "q4_0",
            isa=host_isa,
            m=128,
            k=512,
            budget=2,
            rounds=2,
            iters_per_sample=4,
            threads=2,
            seed=123,
            stream_size_mib=8,
            stream_rounds=2,
        )
        self.assertEqual(report["quant_type"], "q4_0")
        self.assertEqual(report["isa"], host_isa)
        self.assertEqual(report["threads"], 2)
        self.assertGreaterEqual(report["noise_floor_pct"], 0.0)
        self.assertIsNotNone(report["stream_read_gbps"])
        self.assertGreater(report["stream_read_gbps"], 0.0)
        self.assertIsNotNone(report["pct_stream_roof"])
        self.assertGreater(report["pct_stream_roof"], 0.0)
        self.assertEqual(report["roof_floor_pct"], 99.0)
        self.assertEqual(report["roof_goal_pct"], 99.9)
        self.assertEqual(len(report["evaluations"]), 2)
        for ev in report["evaluations"]:
            self.assertTrue(ev["result"]["ok"])
            self.assertTrue(ev["result"]["ab_parity_ok"])

    def test_emitted_neon_sdot_avx2_zero_spill_and_portable_barrier(self) -> None:
        # 1. ARM64 NEON emission: real <arm_neon.h> + vdotq_s32 + vaddvq_s32 + ARMv8.0 fallback, no v8i8/pthread_barrier_t
        for q in bce.VALID_QUANTS:
            na = bce.baseline_cpu_genome(q, isa="neon")
            nb = bce.BaremetalCpuGenome(q, "neon", rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=128)
            hsrc = bce._emit_harness_source(na, nb)
            self.assertIn("#include <arm_neon.h>", hsrc)
            self.assertIn("vdotq_s32", hsrc)
            self.assertIn("vaddvq_s32", hsrc)
            self.assertIn("vmull_s8", hsrc)
            self.assertIn("vmlal_s8", hsrc)
            self.assertIn("vpadalq_s16", hsrc)
            self.assertIn("vaddlvq_s32", hsrc)
            self.assertIn("bm_barrier_t", hsrc)
            self.assertNotIn("pthread_barrier_t", hsrc)
            self.assertNotIn("ev_dot8_", hsrc)
            self.assertNotIn("v8i8", hsrc)

        # 2. AVX2 emission: zero-spill in-register hsum + F16C + optional AVX-VNNI, no int32_t arr[8] stack copy
        for q in bce.VALID_QUANTS:
            xa = bce.baseline_cpu_genome(q, isa="avx2")
            xb = bce.BaremetalCpuGenome(q, "avx2", rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=256)
            hsrc = bce._emit_harness_source(xa, xb)
            self.assertIn("#include <immintrin.h>", hsrc)
            self.assertIn("_mm256_extracti128_si256", hsrc)
            self.assertIn("_mm_add_epi32", hsrc)
            self.assertIn("_mm_shuffle_epi32", hsrc)
            self.assertIn("_cvtsh_ss", hsrc)
            self.assertIn("_mm256_dpbusd_epi32", hsrc)
            self.assertIn("bm_barrier_t", hsrc)
            self.assertNotIn("pthread_barrier_t", hsrc)
            self.assertNotIn("int32_t arr[8]", hsrc)

        # 3. STREAM source also uses portable bm_barrier_t (never pthread_barrier_t)
        stream_src = bce._emit_stream_source()
        self.assertIn("bm_barrier_t", stream_src)
        self.assertNotIn("pthread_barrier_t", stream_src)
        self.assertIn("CLOCK_MONOTONIC_RAW", stream_src)

        # 4. Compile flag probes for Linux aarch64, macOS arm64, older ARMv8.0, and x86_64 AVX2/F16C/VNNI
        self.assertEqual(
            bce._neon_compile_flags(
                "gcc",
                host_system="linux",
                host_machine="aarch64",
                cpuinfo_text="Features : fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimddp",
            ),
            ["-march=armv8.2-a+dotprod+fp16"],
        )
        self.assertEqual(
            bce._neon_compile_flags(
                "gcc",
                host_system="linux",
                host_machine="aarch64",
                cpuinfo_text="Features : fp asimd evtstrm crc32",
            ),
            [],
        )
        self.assertEqual(
            bce._neon_compile_flags("clang", host_system="darwin", host_machine="arm64"),
            ["-mcpu=apple-m1"],
        )
        self.assertEqual(
            bce._neon_compile_flags("gcc", host_system="linux", host_machine="x86_64"),
            [],
        )
        self.assertEqual(
            bce._avx2_compile_flags(
                "gcc",
                host_system="linux",
                host_machine="x86_64",
                cpuinfo_text="flags : avx2 fma f16c avx_vnni",
            ),
            ["-mavx2", "-mfma", "-mf16c", "-mavxvnni"],
        )
        self.assertEqual(
            bce._avx2_compile_flags(
                "gcc",
                host_system="linux",
                host_machine="x86_64",
                cpuinfo_text="flags : avx2 fma",
            ),
            ["-mavx2", "-mfma"],
        )

        # 5. Thread count resolver + CLI parser wiring
        self.assertGreaterEqual(bce.resolve_thread_count(0), 1)
        self.assertEqual(bce.resolve_thread_count(1), 1)
        self.assertEqual(bce.resolve_thread_count(4), 4)
        with self.assertRaises(ValueError):
            bce.resolve_thread_count(-1)
        with self.assertRaises(ValueError):
            bce.resolve_thread_count(True)  # type: ignore[arg-type]

        from tools.sandrune.evolve import cli as evolve_cli
        ns = evolve_cli.build_parser().parse_args(
            ["baremetal-cpu", "--quant", "q4_0", "--threads", "2", "--no-stream-roof"]
        )
        self.assertEqual(ns.subcommand, "baremetal-cpu")
        self.assertEqual(ns.threads, 2)
        self.assertTrue(ns.no_stream_roof)

    def test_multithreaded_parity_stream_roof_and_live_speedup(self) -> None:
        if not (shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")):
            self.skipTest("No host C compiler available")

        host_isa = bce.detect_host_isa()
        width = 256 if host_isa == "avx2" else 128

        # 1. Bit-exact multi-threaded parity across threads=(1, 2, 4) and all 4 quants (including non-multiple tail m=70)
        for q in bce.VALID_QUANTS:
            base = bce.baseline_cpu_genome(q, isa=host_isa)
            cand = bce.BaremetalCpuGenome(q, host_isa, rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=width)
            for t in (1, 2, 4):
                res = bce.evaluate_abba_pair(base, cand, m=70, k=512, rounds=2, iters_per_sample=2, threads=t)
                self.assertTrue(res.ok, msg=f"{q} threads={t} failed: {res.error}")
                self.assertTrue(res.a_parity_ok, msg=f"{q} threads={t} A parity failed: nmse={res.a_nmse}")
                self.assertTrue(res.b_parity_ok, msg=f"{q} threads={t} B parity failed: nmse={res.b_nmse}")
                self.assertTrue(res.ab_parity_ok, msg=f"{q} threads={t} AB parity failed: diff={res.max_ab_diff}")
                self.assertEqual(res.a_max_abs, 0.0, msg=f"{q} threads={t} A must be bit-exact vs scalar ref")
                self.assertEqual(res.b_max_abs, 0.0, msg=f"{q} threads={t} B must be bit-exact vs scalar ref")
                self.assertEqual(res.max_ab_diff, 0.0, msg=f"{q} threads={t} AB must be bit-exact")
                self.assertEqual(res.threads, t)

        # 2. Live empirical CPU STREAM roof smoke test
        st = bce.measure_cpu_stream_roof(threads=2, size_mib=8, rounds=2)
        self.assertTrue(st["ok"])
        self.assertEqual(st["threads"], 2)
        self.assertGreater(st["stream_read_gbps"], 0.0)
        self.assertGreater(st["stream_copy_gbps"], 0.0)
        self.assertGreater(st["stream_triad_gbps"], 0.0)

        # 3. Live 1T vs 2T multi-threaded correctness check when host has >= 2 cores
        if bce.resolve_thread_count(0) >= 2:
            g = bce.BaremetalCpuGenome("q8_0", host_isa, rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=width)
            r1 = bce.evaluate_abba_pair(g, g, m=1024, k=2048, rounds=2, iters_per_sample=3, threads=1)
            r2 = bce.evaluate_abba_pair(g, g, m=1024, k=2048, rounds=2, iters_per_sample=3, threads=2)
            self.assertTrue(r1.ok and r1.ab_parity_ok)
            self.assertTrue(r2.ok and r2.ab_parity_ok)
            self.assertEqual(r1.threads, 1)
            self.assertEqual(r2.threads, 2)
            self.assertEqual(r1.max_ab_diff, 0.0)
            self.assertEqual(r2.max_ab_diff, 0.0)
            self.assertGreater(r1.a_gbps, 0.0)
            self.assertGreater(r2.a_gbps, 0.0)

        # 3b. Scalar harness stays 100% SIMD-header-free (macOS arm64 / fullfp16 safety)
        g_sc = bce.BaremetalCpuGenome("q4_0", "scalar", simd_width=128)
        sc_src = bce._emit_harness_source(g_sc, g_sc)
        self.assertNotIn("uint16x4_t", sc_src)
        self.assertNotIn("vcvt_f32_f16", sc_src)
        self.assertNotIn("_cvtsh_ss", sc_src)
        self.assertNotIn("<arm_neon.h>", sc_src)
        self.assertNotIn("<immintrin.h>", sc_src)

        # 3c. NEON flag selection never enables +fp16 when host lacks asimdhp
        dp_only = bce._neon_compile_flags(
            "cc",
            host_system="linux",
            host_machine="aarch64",
            cpuinfo_text="Features : fp asimd asimddp\n",
        )
        self.assertEqual(dp_only, ["-march=armv8.2-a+dotprod"])

        # 4. Alias evolve_baremetal_cpu points to search_baremetal_cpu_kernels
        self.assertIs(bce.evolve_baremetal_cpu, bce.search_baremetal_cpu_kernels)

        # 5. Generated C17 harness CLI defaults to threads=1 when argv[5] is omitted
        import json
        import platform
        import subprocess
        import tempfile
        from pathlib import Path

        cc = bce.detect_compiler()
        g0 = bce.baseline_cpu_genome("q4_0", isa=host_isa)
        src = bce._emit_harness_source(g0, g0)
        mach = platform.machine().lower()
        h_flags = bce._avx2_compile_flags(cc) if host_isa == "avx2" else (bce._neon_compile_flags(cc) if host_isa == "neon" else bce._scalar_no_vec_flags(cc))
        c_flags = ["-mavx2", "-mfma"] if host_isa == "avx2" else ([] if host_isa == "neon" else (["-mno-avx"] if mach in ("x86_64", "amd64") else []))
        with tempfile.TemporaryDirectory(prefix="bm_argv5_") as td:
            tdir = Path(td)
            sp = tdir / "h.c"
            bp = tdir / "h_bin"
            sp.write_text(src, encoding="utf-8")
            plan = [
                (sp, h_flags),
                (bce._BM_ROOT / "core" / "quant.c", c_flags),
                (bce._BM_ROOT / "core" / "mem.c", c_flags),
                *bce._host_support_sources(host_isa, mach),
            ]
            objs = []
            for idx, (sf, sf_flags) in enumerate(plan):
                obj = tdir / f"o{idx}.o"
                cr = subprocess.run(
                    [cc, "-std=c17", "-O3", "-ffp-contract=off", "-pthread", "-Wall", "-Wextra", "-Werror", f"-I{bce._BM_ROOT / 'include'}", *sf_flags, "-c", str(sf), "-o", str(obj)],
                    text=True, capture_output=True,
                )
                self.assertEqual(cr.returncode, 0, msg=cr.stderr)
                objs.append(str(obj))
            lr = subprocess.run([cc, *objs, "-pthread", "-lm", "-o", str(bp)], text=True, capture_output=True)
            self.assertEqual(lr.returncode, 0, msg=lr.stderr)
            # Call with 4 args only (omit argv[5]) -> must default to threads=1
            rr = subprocess.run([str(bp), "64", "512", "2", "1"], text=True, capture_output=True, timeout=30)
            self.assertEqual(rr.returncode, 0, msg=rr.stderr)
            payload = json.loads(rr.stdout.strip())
            self.assertEqual(payload["threads"], 1)
            self.assertEqual(payload["max_ab_diff"], 0.0)

    def test_cold_pool_rotation_empirical_dram_roof_and_calibration_status(self) -> None:
        from unittest import mock

        # 1. Calibration status taxonomy: valid_dram_bound, cache_assisted_over_100, roof_under_calibrated, uncalibrated
        self.assertEqual(bce.classify_calibration_status(None, 128 * 1024 * 1024), "uncalibrated")
        self.assertEqual(bce.classify_calibration_status(98.5, 128 * 1024 * 1024), "valid_dram_bound")
        self.assertEqual(bce.classify_calibration_status(100.4, 64 * 1024 * 1024), "valid_dram_bound")
        self.assertEqual(bce.classify_calibration_status(100.6, 64 * 1024 * 1024), "roof_under_calibrated")
        self.assertEqual(bce.classify_calibration_status(100.1, 16 * 1024 * 1024), "cache_assisted_over_100")
        self.assertEqual(bce.classify_calibration_status(99.5, 16 * 1024 * 1024), "valid_dram_bound")

        # 2. Cold pool slot calculation + CLI flag wiring
        self.assertEqual(bce.compute_cold_pool_slots(1024 * 1024, 0), 1)
        self.assertEqual(bce.compute_cold_pool_slots(1024 * 1024, 16), 16)
        self.assertEqual(bce.compute_cold_pool_slots(3 * 1024 * 1024, 10), 4)
        with self.assertRaises(ValueError):
            bce.compute_cold_pool_slots(1024, -1)
        with self.assertRaises(ValueError):
            bce.compute_cold_pool_slots(1024, True)  # type: ignore[arg-type]

        from tools.sandrune.evolve import cli as evolve_cli
        ns = evolve_cli.build_parser().parse_args(
            ["baremetal-cpu", "--quant", "q4_0", "--threads", "2", "--cold-pool-mib", "128", "--no-stream-roof"]
        )
        self.assertEqual(ns.cold_pool_mib, 128)

        # 3. empirical_dram_roof_gbps == max(read, copy, triad) (Jetson Orin case where Triad > Read)
        fake_stream = {
            "ok": True,
            "threads": 4,
            "size_mib": 64,
            "array_bytes": 67108864,
            "rounds": 3,
            "stream_read_gbps": 12.66,
            "stream_copy_gbps": 18.50,
            "stream_triad_gbps": 23.19,
            "empirical_dram_roof_gbps": 23.19,
            "empirical_roof_source": "stream_triad",
        }
        self.assertEqual(
            fake_stream["empirical_dram_roof_gbps"],
            max(fake_stream["stream_read_gbps"], fake_stream["stream_copy_gbps"], fake_stream["stream_triad_gbps"]),
        )

        if not (shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")):
            self.skipTest("No host C compiler available")

        host_isa = bce.detect_host_isa()
        width = 256 if host_isa == "avx2" else 128
        base = bce.baseline_cpu_genome("q4_0", isa=host_isa)
        cand = bce.BaremetalCpuGenome("q4_0", host_isa, rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=width)

        # 4. Live cold_pool_mib=16 vs cold_pool_mib=0 parity (max_ab_diff == 0.0, cold_pool_slots > 1)
        r_single = bce.evaluate_abba_pair(base, cand, m=128, k=512, rounds=2, iters_per_sample=4, threads=2, cold_pool_mib=0)
        r_cold = bce.evaluate_abba_pair(base, cand, m=128, k=512, rounds=2, iters_per_sample=4, threads=2, cold_pool_mib=16)
        self.assertTrue(r_single.ok and r_single.ab_parity_ok)
        self.assertTrue(r_cold.ok and r_cold.ab_parity_ok)
        self.assertEqual(r_single.max_ab_diff, 0.0)
        self.assertEqual(r_cold.max_ab_diff, 0.0)
        self.assertEqual(r_single.cold_pool_slots, 1)
        self.assertGreater(r_cold.cold_pool_slots, 1)
        self.assertGreater(r_cold.effective_working_set_mib, r_single.effective_working_set_mib)
        self.assertLess(r_cold.effective_working_set_mib, 16.0)
        self.assertTrue(r_cold.cache_assisted)

        # 5. Live measure_cpu_stream_roof reports empirical_dram_roof_gbps == max(read, copy, triad)
        st = bce.measure_cpu_stream_roof(threads=2, size_mib=8, rounds=2)
        self.assertEqual(
            st["empirical_dram_roof_gbps"],
            max(st["stream_read_gbps"], st["stream_copy_gbps"], st["stream_triad_gbps"]),
        )
        self.assertIn(st["empirical_roof_source"], ("stream_read", "stream_copy", "stream_triad"))

        # 6. evolve_baremetal_cpu uses empirical_dram_roof_gbps as honest denominator and emits calibration_status
        with mock.patch.object(bce, "measure_cpu_stream_roof", return_value=fake_stream):
            rep = bce.evolve_baremetal_cpu(
                "q4_0",
                isa=host_isa,
                m=128,
                k=512,
                budget=1,
                rounds=2,
                iters_per_sample=2,
                threads=2,
                cold_pool_mib=16,
            )
            self.assertEqual(rep["stream_read_gbps"], 12.66)
            self.assertEqual(rep["empirical_dram_roof_gbps"], 23.19)
            self.assertAlmostEqual(
                rep["pct_stream_roof"],
                round((rep["best_gbps"] / 23.19) * 100.0, 2),
                delta=0.01,
            )
            self.assertGreater(rep["cold_pool_slots"], 1)
            self.assertEqual(rep["cold_pool_visited_slots"], 16)
            self.assertGreaterEqual(rep["allocated_working_set_bytes"], 16 * 1024 * 1024)
            self.assertLess(rep["effective_working_set_mib"], 16.0)
            self.assertTrue(rep["cache_assisted"])
            self.assertFalse(rep["dram_resident_shape"])
            self.assertIn(rep["calibration_status"], ("valid_dram_bound", "cache_assisted_over_100"))

    def test_visited_working_set_gating_q4_0_m512_k512_cold_pool_64(self) -> None:
        from unittest import mock

        if not (shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")):
            self.skipTest("No host C compiler available")

        host_isa = bce.detect_host_isa()
        # Mock an empirical STREAM roof below achieved cache-assisted GB/s so pct_stream_roof > 100%
        low_stream = {
            "ok": True,
            "threads": 2,
            "size_mib": 64,
            "array_bytes": 67108864,
            "rounds": 3,
            "stream_read_gbps": 0.001,
            "stream_copy_gbps": 0.001,
            "stream_triad_gbps": 0.001,
            "empirical_dram_roof_gbps": 0.001,
            "empirical_roof_source": "stream_read",
        }
        with mock.patch.object(bce, "measure_cpu_stream_roof", return_value=low_stream):
            rep = bce.search_baremetal_cpu_kernels(
                "q4_0",
                isa=host_isa,
                m=512,
                k=512,
                budget=1,
                rounds=6,
                iters_per_sample=10,
                threads=2,
                cold_pool_mib=64,
                seed=7,
            )

        # q4_0 m=512 k=512: weight=147,456 B; rounds=6 iters=10 visits 240 slots (~33.75 MiB < 64 MiB allocated)
        self.assertGreaterEqual(rep["allocated_working_set_bytes"], 64 * 1024 * 1024)
        self.assertEqual(rep["cold_pool_visited_slots"], 240)
        self.assertLess(rep["effective_working_set_bytes"], bce.COLD_DRAM_THRESHOLD_BYTES)
        self.assertAlmostEqual(rep["effective_working_set_mib"], 33.7525, places=2)
        self.assertFalse(rep["dram_resident_shape"])
        self.assertTrue(rep["cache_assisted"])
        self.assertGreater(rep["pct_stream_roof"], 100.0)
        self.assertEqual(rep["calibration_status"], "cache_assisted_over_100")
        self.assertFalse(rep["meets_roof_floor"])
        self.assertFalse(rep["meets_roof_goal"])

    def test_host_available_ram_fallbacks_when_proc_meminfo_missing(self) -> None:
        import os
        import subprocess
        from unittest import mock

        gib = 1024 * 1024 * 1024

        # 1. macOS fallback via sysctl -n hw.memsize when /proc/meminfo is absent
        fake_sysctl = subprocess.CompletedProcess(["sysctl", "-n", "hw.memsize"], 0, stdout=f"{16 * gib}\n", stderr="")
        with mock.patch.object(bce.Path, "is_file", return_value=False), \
             mock.patch.object(bce.platform, "system", return_value="Darwin"), \
             mock.patch.object(bce.subprocess, "run", return_value=fake_sysctl) as m_run:
            avail = bce._host_available_ram_bytes()
            self.assertEqual(avail, 16 * gib)
            m_run.assert_called_once()
            # Requesting 12 GiB cold pool on 16 GiB host must clamp to avail // 2 = 8 GiB
            slots = bce.compute_cold_pool_slots(1024 * 1024, 12 * 1024)
            self.assertEqual(slots, min(bce.MAX_COLD_POOL_SLOTS, 8 * 1024))

        # 2. POSIX os.sysconf fallback when /proc/meminfo is absent and non-Darwin (or sysctl fails)
        def fake_sysconf(name: str) -> int:
            if name == "SC_PHYS_PAGES":
                return 2 * 1024 * 1024
            if name == "SC_PAGE_SIZE":
                return 4096
            raise ValueError(name)

        with mock.patch.object(bce.Path, "is_file", return_value=False), \
             mock.patch.object(bce.platform, "system", return_value="FreeBSD"), \
             mock.patch.object(os, "sysconf", side_effect=fake_sysconf):
            avail_posix = bce._host_available_ram_bytes()
            self.assertEqual(avail_posix, 8 * gib)
            # Requesting 6 GiB cold pool on 8 GiB host must clamp to avail // 2 = 4 GiB
            slots_posix = bce.compute_cold_pool_slots(2 * 1024 * 1024, 6 * 1024)
            self.assertEqual(slots_posix, 2048)


if __name__ == "__main__":
    unittest.main()
