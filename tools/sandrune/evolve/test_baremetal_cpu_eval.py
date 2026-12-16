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
            "q4_0", isa=host_isa, m=128, k=512, budget=2, rounds=2, iters_per_sample=4, seed=123
        )
        self.assertEqual(report["quant_type"], "q4_0")
        self.assertEqual(report["isa"], host_isa)
        self.assertGreaterEqual(report["noise_floor_pct"], 0.0)
        self.assertEqual(len(report["evaluations"]), 2)
        for ev in report["evaluations"]:
            self.assertTrue(ev["result"]["ok"])
            self.assertTrue(ev["result"]["ab_parity_ok"])


if __name__ == "__main__":
    unittest.main()
