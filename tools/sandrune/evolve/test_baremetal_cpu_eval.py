#!/usr/bin/env python3
"""Unit and live parity/ABBA tests for tools/sandrune/evolve/baremetal_cpu_eval.py."""
from __future__ import annotations

import json, os, platform, random, shutil, subprocess, tempfile, unittest
from pathlib import Path
from unittest import mock

from tools.sandrune.evolve import baremetal_cpu_eval as bce, cli as ev_cli
from tools.sandrune.evolve._test_helpers import assert_all_in, assert_all_raise, assert_none_in


def _compilers() -> list[str]:
    ccs = [c for c in ("clang", "gcc") if shutil.which(c)]
    return ccs or (["cc"] if shutil.which("cc") else [])


class TestBaremetalCpuEval(unittest.TestCase):
    def test_genome_validation_mutation_and_support_sources(self) -> None:
        g1 = bce.BaremetalCpuGenome("q4_0", "avx2", rows_per_iter=4, k_unroll=2, prefetch_dist=2, simd_width=256)
        g2 = bce.BaremetalCpuGenome("q4_0", "avx2", rows_per_iter=4, k_unroll=2, prefetch_dist=2, simd_width=256)
        g3 = bce.BaremetalCpuGenome("q4_0", "avx2", rows_per_iter=2, k_unroll=2, prefetch_dist=2, simd_width=256)
        self.assertEqual(g1.genome_id(), g2.genome_id())
        self.assertNotEqual(g1.genome_id(), g3.genome_id())
        assert_all_raise(self, ValueError, lambda a, kw: bce.BaremetalCpuGenome(*a, **kw), (
            (("q2_K", "avx2"), {}), (("q4_0", "neon"), {"simd_width": 256}), (("q4_0", "scalar"), {"simd_width": 256}),
            (("q4_0", "avx2"), {"rows_per_iter": 3}), (("q4_0", "avx2"), {"k_unroll": 3}), (("q4_0", "avx2"), {"prefetch_dist": 3}),
        ), unpack="*")
        rng = random.Random(7)
        for q in bce.VALID_QUANTS:
            for isa, w in (("avx2", 256), ("neon", 128), ("scalar", 128)):
                g = bce.BaremetalCpuGenome(q, isa, rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=w)
                m = g.mutate(rng)
                src = bce.emit_c_kernel(m, "test_fn")
                self.assertTrue(g.genome_id() != m.genome_id() and "static void test_fn" in src)
                if m.prefetch_dist > 0:
                    self.assertIn("__builtin_prefetch", src)
        for isa, mach, exp in (("scalar", "aarch64", "simd_neon.c"), ("neon", "arm64", "simd_neon.c"), ("scalar", "x86_64", "avx2.c")):
            self.assertEqual([p.name for p, _ in bce._host_support_sources(isa, mach)], [exp])

    def test_ci95_isa_gating_and_candidate_pool(self) -> None:
        for a_s, b_s in (([100.0, 101.0, 102.0, 300.0], [100.0] * 4), ([120.0, 118.0], [100.0, 102.0]),
                         ([50.0, 52.0, 49.0, 51.0, 50.5, 49.5], [40.0, 41.0, 39.5, 40.5, 40.2, 39.8]), ([100.0] * 4, [100.0] * 4)):
            sp, lo, hi = bce._paired_ci95_pct(a_s, b_s)
            self.assertTrue(lo <= sp + 1e-12 and sp <= hi + 1e-12)
        for df, ex in ((1, 12.7062047364), (3, 3.1824463053), (31, 2.0395134464), (100, 1.9839715184)):
            self.assertLess(abs(bce._student_t_975(df) - ex), 1e-7)

        assert_all_raise(self, ValueError, lambda i, kw: bce.validate_isa_for_host(i, **kw), (
            ("neon", {"host_machine": "x86_64"}), ("avx2", {"host_machine": "aarch64"}), ("avx2", {"host_machine": "x86_64", "host_isa": "scalar"}),
        ), unpack="*")
        for i, m in (("scalar", "x86_64"), ("scalar", "aarch64"), ("neon", "aarch64")):
            bce.validate_isa_for_host(i, host_machine=m)
        if platform.machine().lower() in ("x86_64", "amd64"):
            with self.assertRaises(ValueError):
                bce.search_baremetal_cpu_kernels("q4_0", isa="neon", budget=1)
        for q in bce.VALID_QUANTS:
            hsrc = bce._emit_harness_source(bce.baseline_cpu_genome(q, isa="scalar"),
                                            bce.BaremetalCpuGenome(q, "scalar", rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=128))
            assert_none_in(self, hsrc, ("vector_size", "ev_dot8_"))

        p60 = bce.generate_candidate_pool("q4_0", isa="avx2", budget=60, seed=42)
        self.assertEqual((len(p60), len({g.genome_id() for g in p60}), {g.simd_width for g in p60},
                          len(bce.generate_candidate_pool("q4_0", isa="avx2", budget=300, seed=42)),
                          len(bce.generate_candidate_pool("q4_0", isa="scalar", budget=200, seed=42))),
                         (60, 60, {128, 256}, 287, 143))

    def test_live_parity_abba_and_aa_noise_floor(self) -> None:
        ccs = _compilers()
        if not ccs:
            self.skipTest("No host C compiler available")
        isa = bce.detect_host_isa()
        w = 256 if isa == "avx2" else 128
        for cn in ccs:
            cp = shutil.which(cn)
            for q in bce.VALID_QUANTS:
                r = bce.evaluate_abba_pair(bce.baseline_cpu_genome(q, isa=isa),
                                           bce.BaremetalCpuGenome(q, isa, rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=w),
                                           m=64, k=512, rounds=2, iters_per_sample=2, cc=cp)
                self.assertTrue(r.ok and r.a_parity_ok and r.b_parity_ok and r.ab_parity_ok and r.baab_alternation
                                and r.max_ab_diff == 0.0 and r.ci95_low_pct <= r.speedup_pct + 1e-12
                                and r.speedup_pct <= r.ci95_high_pct + 1e-12 and r.a_median_us > 0 and r.b_median_us > 0
                                and r.a_gflops > 0 and r.b_gbps > 0, msg=f"{cn} {q}: {r.error}")
            if isa == "avx2":
                mx = bce.evaluate_abba_pair(bce.BaremetalCpuGenome("q4_K", "avx2", rows_per_iter=2, k_unroll=1, prefetch_dist=0, simd_width=256),
                                            bce.BaremetalCpuGenome("q4_K", "avx2", rows_per_iter=2, k_unroll=1, prefetch_dist=0, simd_width=128),
                                            m=64, k=512, rounds=2, iters_per_sample=2, cc=cp)
                self.assertTrue(mx.ok and mx.ab_parity_ok, mx.error)
            sr = bce.evaluate_abba_pair(bce.baseline_cpu_genome("q4_0", isa="scalar"),
                                        bce.BaremetalCpuGenome("q4_0", "scalar", rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=128),
                                        m=64, k=512, rounds=2, iters_per_sample=2, cc=cp)
            self.assertTrue(sr.ok and sr.ab_parity_ok, sr.error)

        rep = bce.search_baremetal_cpu_kernels("q4_0", isa=isa, m=128, k=512, budget=2, rounds=2, iters_per_sample=4,
                                               threads=2, seed=123, stream_size_mib=8, stream_rounds=2)
        self.assertEqual((rep["quant_type"], rep["isa"], rep["threads"], rep["roof_floor_pct"], rep["roof_goal_pct"], len(rep["evaluations"])),
                         ("q4_0", isa, 2, 99.0, 99.9, 2))
        self.assertTrue(rep["noise_floor_pct"] >= 0 and (rep["stream_read_gbps"] or 0) > 0 and (rep["pct_stream_roof"] or 0) > 0
                        and all(ev["result"]["ok"] and ev["result"]["ab_parity_ok"] for ev in rep["evaluations"]))

    def test_emitted_neon_sdot_avx2_zero_spill_and_portable_barrier(self) -> None:
        for q in bce.VALID_QUANTS:
            hn = bce._emit_harness_source(bce.baseline_cpu_genome(q, isa="neon"),
                                          bce.BaremetalCpuGenome(q, "neon", rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=128))
            assert_all_in(self, hn, ("#include <arm_neon.h>", "vdotq_s32", "vaddvq_s32", "vmull_s8", "vmlal_s8", "vpadalq_s16", "vaddlvq_s32", "bm_barrier_t"))
            assert_none_in(self, hn, ("pthread_barrier_t", "ev_dot8_", "v8i8"))
            ha = bce._emit_harness_source(bce.baseline_cpu_genome(q, isa="avx2"),
                                          bce.BaremetalCpuGenome(q, "avx2", rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=256))
            assert_all_in(self, ha, ("#include <immintrin.h>", "_mm256_extracti128_si256", "_mm_add_epi32", "_mm_shuffle_epi32", "_cvtsh_ss", "_mm256_dpbusd_epi32", "bm_barrier_t"))
            assert_none_in(self, ha, ("pthread_barrier_t", "int32_t arr[8]"))
        ss = bce._emit_stream_source()
        assert_all_in(self, ss, ("bm_barrier_t", "CLOCK_MONOTONIC_RAW"))
        self.assertNotIn("pthread_barrier_t", ss)
        for fn, a, kw, exp in (
            (bce._neon_compile_flags, ("gcc",), dict(host_system="linux", host_machine="aarch64", cpuinfo_text="Features : fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimddp"), ["-march=armv8.2-a+dotprod+fp16"]),
            (bce._neon_compile_flags, ("gcc",), dict(host_system="linux", host_machine="aarch64", cpuinfo_text="Features : fp asimd evtstrm crc32"), []),
            (bce._neon_compile_flags, ("clang",), dict(host_system="darwin", host_machine="arm64"), ["-mcpu=apple-m1"]),
            (bce._neon_compile_flags, ("gcc",), dict(host_system="linux", host_machine="x86_64"), []),
            (bce._neon_compile_flags, ("cc",), dict(host_system="linux", host_machine="aarch64", cpuinfo_text="Features : fp asimd asimddp\n"), ["-march=armv8.2-a+dotprod"]),
            (bce._avx2_compile_flags, ("gcc",), dict(host_system="linux", host_machine="x86_64", cpuinfo_text="flags : avx2 fma f16c avx_vnni"), ["-mavx2", "-mfma", "-mf16c", "-mavxvnni"]),
            (bce._avx2_compile_flags, ("gcc",), dict(host_system="linux", host_machine="x86_64", cpuinfo_text="flags : avx2 fma"), ["-mavx2", "-mfma"]),
        ):
            self.assertEqual(fn(*a, **kw), exp)
        self.assertTrue(bce.resolve_thread_count(0) >= 1 and (bce.resolve_thread_count(1), bce.resolve_thread_count(4)) == (1, 4))
        assert_all_raise(self, ValueError, bce.resolve_thread_count, (-1, True))
        ns = ev_cli.build_parser().parse_args(["baremetal-cpu", "--quant", "q4_0", "--threads", "2", "--no-stream-roof"])
        self.assertEqual((ns.subcommand, ns.threads, ns.no_stream_roof), ("baremetal-cpu", 2, True))

    def test_multithreaded_parity_stream_roof_and_live_speedup(self) -> None:
        if not _compilers():
            self.skipTest("No host C compiler available")
        isa = bce.detect_host_isa()
        w = 256 if isa == "avx2" else 128
        for q in bce.VALID_QUANTS:
            base, cand = bce.baseline_cpu_genome(q, isa=isa), bce.BaremetalCpuGenome(q, isa, rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=w)
            for t in (1, 2, 4):
                r = bce.evaluate_abba_pair(base, cand, m=70, k=512, rounds=2, iters_per_sample=2, threads=t)
                self.assertTrue(r.ok and r.a_parity_ok and r.b_parity_ok and r.ab_parity_ok and (r.a_max_abs, r.b_max_abs, r.max_ab_diff, r.threads) == (0.0, 0.0, 0.0, t))
        st = bce.measure_cpu_stream_roof(threads=2, size_mib=8, rounds=2)
        self.assertTrue(st["ok"] and st["threads"] == 2 and min(st["stream_read_gbps"], st["stream_copy_gbps"], st["stream_triad_gbps"]) > 0.0)
        if bce.resolve_thread_count(0) >= 2:
            g = bce.BaremetalCpuGenome("q8_0", isa, rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=w)
            for t in (1, 2):
                rt = bce.evaluate_abba_pair(g, g, m=1024, k=2048, rounds=2, iters_per_sample=3, threads=t)
                self.assertTrue(rt.ok and rt.ab_parity_ok and rt.a_gbps > 0 and (rt.threads, rt.max_ab_diff) == (t, 0.0))
        g_sc = bce.BaremetalCpuGenome("q4_0", "scalar", simd_width=128)
        assert_none_in(self, bce._emit_harness_source(g_sc, g_sc), ("uint16x4_t", "vcvt_f32_f16", "_cvtsh_ss", "<arm_neon.h>", "<immintrin.h>"))
        self.assertIs(bce.evolve_baremetal_cpu, bce.search_baremetal_cpu_kernels)

        cc, g0, mach = bce.detect_compiler(), bce.baseline_cpu_genome("q4_0", isa=isa), platform.machine().lower()
        hf = bce._avx2_compile_flags(cc) if isa == "avx2" else (bce._neon_compile_flags(cc) if isa == "neon" else bce._scalar_no_vec_flags(cc))
        cf = ["-mavx2", "-mfma"] if isa == "avx2" else ([] if isa == "neon" else (["-mno-avx"] if mach in ("x86_64", "amd64") else []))
        with tempfile.TemporaryDirectory(prefix="bm_argv5_") as td:
            tdir = Path(td)
            sp, bp = tdir / "h.c", tdir / "h_bin"
            sp.write_text(bce._emit_harness_source(g0, g0), encoding="utf-8")
            objs = []
            for idx, (sf, sff) in enumerate([(sp, hf), (bce._BM_ROOT / "core/quant.c", cf), (bce._BM_ROOT / "core/mem.c", cf), *bce._host_support_sources(isa, mach)]):
                obj = tdir / f"o{idx}.o"
                cr = subprocess.run([cc, "-std=c17", "-O3", "-ffp-contract=off", "-pthread", "-Wall", "-Wextra", "-Werror", f"-I{bce._BM_ROOT / 'include'}", *sff, "-c", str(sf), "-o", str(obj)], text=True, capture_output=True)
                self.assertEqual(cr.returncode, 0, cr.stderr)
                objs.append(str(obj))
            self.assertEqual(subprocess.run([cc, *objs, "-pthread", "-lm", "-o", str(bp)], text=True, capture_output=True).returncode, 0)
            rr = subprocess.run([str(bp), "64", "512", "2", "1"], text=True, capture_output=True, timeout=30)
            pl = json.loads(rr.stdout.strip())
            self.assertEqual((rr.returncode, pl["threads"], pl["max_ab_diff"]), (0, 1, 0.0))

    def test_cold_pool_calibration_visited_ws_and_ram_fallbacks(self) -> None:
        for pct, ws, exp in ((None, 128 << 20, "uncalibrated"), (98.5, 128 << 20, "valid_dram_bound"), (100.4, 64 << 20, "valid_dram_bound"),
                             (100.6, 64 << 20, "roof_under_calibrated"), (100.1, 16 << 20, "cache_assisted_over_100"), (99.5, 16 << 20, "valid_dram_bound")):
            self.assertEqual(bce.classify_calibration_status(pct, ws), exp)
        for wb, cp, exp in ((1 << 20, 0, 1), (1 << 20, 16, 16), (3 << 20, 10, 4)):
            self.assertEqual(bce.compute_cold_pool_slots(wb, cp), exp)
        assert_all_raise(self, ValueError, lambda c: bce.compute_cold_pool_slots(1024, c), (-1, True))
        self.assertEqual(ev_cli.build_parser().parse_args(["baremetal-cpu", "--quant", "q4_0", "--threads", "2", "--cold-pool-mib", "128", "--no-stream-roof"]).cold_pool_mib, 128)

        gib = 1 << 30
        fsys = subprocess.CompletedProcess(["sysctl", "-n", "hw.memsize"], 0, stdout=f"{16 * gib}\n", stderr="")
        with mock.patch.object(bce.Path, "is_file", return_value=False), mock.patch.object(bce.platform, "system", return_value="Darwin"), \
                mock.patch.object(bce.subprocess, "run", return_value=fsys) as m_run:
            self.assertEqual(bce._host_available_ram_bytes(), 16 * gib)
            m_run.assert_called_once()
            self.assertEqual(bce.compute_cold_pool_slots(1 << 20, 12 * 1024), min(bce.MAX_COLD_POOL_SLOTS, 8 * 1024))
        with mock.patch.object(bce.Path, "is_file", return_value=False), mock.patch.object(bce.platform, "system", return_value="FreeBSD"), \
                mock.patch.object(os, "sysconf", side_effect=lambda n: (2 << 20) if n == "SC_PHYS_PAGES" else 4096):
            self.assertEqual((bce._host_available_ram_bytes(), bce.compute_cold_pool_slots(2 << 20, 6 * 1024)), (8 * gib, 2048))

        if not _compilers():
            self.skipTest("No host C compiler available")
        isa = bce.detect_host_isa()
        w = 256 if isa == "avx2" else 128
        base, cand = bce.baseline_cpu_genome("q4_0", isa=isa), bce.BaremetalCpuGenome("q4_0", isa, rows_per_iter=4, k_unroll=2, prefetch_dist=1, simd_width=w)
        r0 = bce.evaluate_abba_pair(base, cand, m=128, k=512, rounds=2, iters_per_sample=4, threads=2, cold_pool_mib=0)
        rc = bce.evaluate_abba_pair(base, cand, m=128, k=512, rounds=2, iters_per_sample=4, threads=2, cold_pool_mib=16)
        self.assertTrue(r0.ok and r0.ab_parity_ok and rc.ok and rc.ab_parity_ok and r0.max_ab_diff == 0.0 and rc.max_ab_diff == 0.0
                        and r0.cold_pool_slots == 1 and rc.cold_pool_slots > 1 and r0.effective_working_set_mib < rc.effective_working_set_mib < 16.0 and rc.cache_assisted)
        st = bce.measure_cpu_stream_roof(threads=2, size_mib=8, rounds=2)
        self.assertEqual(st["empirical_dram_roof_gbps"], max(st["stream_read_gbps"], st["stream_copy_gbps"], st["stream_triad_gbps"]))
        self.assertIn(st["empirical_roof_source"], ("stream_read", "stream_copy", "stream_triad"))

        fake_st = dict(ok=True, threads=4, size_mib=64, array_bytes=67108864, rounds=3, stream_read_gbps=12.66, stream_copy_gbps=18.50,
                       stream_triad_gbps=23.19, empirical_dram_roof_gbps=23.19, empirical_roof_source="stream_triad")
        with mock.patch.object(bce, "measure_cpu_stream_roof", return_value=fake_st):
            rep = bce.evolve_baremetal_cpu("q4_0", isa=isa, m=128, k=512, budget=1, rounds=2, iters_per_sample=2, threads=2, cold_pool_mib=16)
            self.assertEqual((rep["stream_read_gbps"], rep["empirical_dram_roof_gbps"], rep["cold_pool_visited_slots"]), (12.66, 23.19, 16))
            # pct_stream_roof is rounded from the unrounded best_gbps, while the reported best_gbps is
            # itself rounded to 4 decimals, so the two can sit a full 0.01 apart.
            self.assertLessEqual(abs(rep["pct_stream_roof"] - round((rep["best_gbps"] / 23.19) * 100.0, 2)), 0.0101)
            self.assertTrue(rep["cold_pool_slots"] > 1 and rep["allocated_working_set_bytes"] >= (16 << 20)
                            and rep["effective_working_set_mib"] < 16.0 and rep["cache_assisted"] and not rep["dram_resident_shape"]
                            and rep["calibration_status"] in ("valid_dram_bound", "cache_assisted_over_100"))

        low_st = dict(ok=True, threads=2, size_mib=64, array_bytes=67108864, rounds=3, stream_read_gbps=0.001, stream_copy_gbps=0.001,
                      stream_triad_gbps=0.001, empirical_dram_roof_gbps=0.001, empirical_roof_source="stream_read")
        with mock.patch.object(bce, "measure_cpu_stream_roof", return_value=low_st):
            r64 = bce.search_baremetal_cpu_kernels("q4_0", isa=isa, m=512, k=512, budget=1, rounds=6, iters_per_sample=10, threads=2, cold_pool_mib=64, seed=7)
        self.assertTrue(r64["allocated_working_set_bytes"] >= (64 << 20) and r64["effective_working_set_bytes"] < bce.COLD_DRAM_THRESHOLD_BYTES and r64["pct_stream_roof"] > 100.0)
        self.assertEqual((r64["cold_pool_visited_slots"], r64["calibration_status"], r64["dram_resident_shape"],
                          r64["cache_assisted"], r64["meets_roof_floor"], r64["meets_roof_goal"]),
                         (240, "cache_assisted_over_100", False, True, False, False))
        self.assertAlmostEqual(r64["effective_working_set_mib"], 33.7525, places=2)


if __name__ == "__main__":
    unittest.main()
