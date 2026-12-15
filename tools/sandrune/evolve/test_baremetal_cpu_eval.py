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

    def test_live_parity_abba_and_aa_noise_floor(self) -> None:
        if not any(shutil.which(c) for c in ("clang", "gcc", "cc")):
            self.skipTest("No host C compiler available")

        host_isa = bce.detect_host_isa()
        width = 256 if host_isa == "avx2" else 128

        # Verify exact parity against baremetal/core/quant.c across all 4 quant families
        for q in bce.VALID_QUANTS:
            base = bce.baseline_cpu_genome(q, isa=host_isa)
            cand = bce.BaremetalCpuGenome(
                q, host_isa, rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=width
            )
            res = bce.evaluate_abba_pair(base, cand, m=64, k=512, rounds=2, iters_per_sample=2)
            self.assertTrue(res.ok, msg=f"{q} eval failed: {res.error}")
            self.assertTrue(res.a_parity_ok, msg=f"{q} A parity failed: nmse={res.a_nmse}")
            self.assertTrue(res.b_parity_ok, msg=f"{q} B parity failed: nmse={res.b_nmse}")
            self.assertTrue(res.ab_parity_ok, msg=f"{q} AB parity failed: diff={res.max_ab_diff}")
            self.assertTrue(res.baab_alternation)
            self.assertGreater(res.a_median_us, 0.0)
            self.assertGreater(res.b_median_us, 0.0)
            self.assertGreater(res.a_gflops, 0.0)
            self.assertGreater(res.b_gbps, 0.0)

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
