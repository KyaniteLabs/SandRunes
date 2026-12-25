#!/usr/bin/env python3
"""Comprehensive P0 Trustworthiness & P1 Search/Expressiveness regression suite for SandRunes-Evolve v2."""
from __future__ import annotations

import copy, json, os, random, shutil, subprocess, tempfile, unittest
from dataclasses import replace
from pathlib import Path
from typing import List
from unittest import mock

from tools.sandrune import bench_memory_roof as bmr
from tools.sandrune.evolve import (
    auto_tune as at, baremetal_cpu_eval as bce, bootstrap as bs, device_profiles as dp, export_patch as ep,
    flywheel as fw, gf2_layout as gf2, glsl_emitter as ge, hardware_eval as he, kernel_space as ks,
    map_elites as me, static_prefilter as spf, unified_gate as ug,
)
from tools.sandrune.evolve._test_helpers import (
    HAS_GLSLC, REPO_ROOT, add_hw_win, assert_all_in, build_adversarial_spv, build_valid_proof_cert,
    build_valid_trace, compile_cpp, make_abba_meas, make_abba_result, make_cfg, make_emitted_stub,
    make_eval_result, make_rdna_probe, minimal_spv_bytes, resign_dict, run_py_mod, sealed_from_profile,
)
from tools.sandrune.sandrune_evolve import Candidate
from tools.sandrune.verify_spirv.cert_checker import ArtifactBindings


def _v2_meas(diag: fw.CeilingDiagnosis, *, speedup_pct: float = 5.0, ci95_low_pct: float = 4.0,
             ci95_high_pct: float = 6.0, eval_source: str = "remote_abba:unit_test") -> fw.AbbaMeasurement:
    return make_abba_meas(diag, speedup_pct=speedup_pct, reg_count=72, shmem_bytes=8192, ci95_low_pct=ci95_low_pct,
                          ci95_high_pct=ci95_high_pct, random_control_speedup_pct=0.5, random_control_evals=2,
                          random_control_budget=2, random_control_ok=True, random_control_parity_ok=True, eval_source=eval_source)


class TestEvolveV2P0Trustworthiness(unittest.TestCase):
    def test_genome_id_and_neutral_mmq_dedup(self) -> None:
        agx, tur = dp.get_device_profile("apple_agx_m1"), dp.get_device_profile("nvidia_turing")
        base = ks.baseline_genome(agx, "mul_mm_cm1", "q4_0", 4096, 512, 14336)
        gf32, gf16 = replace(base, extra={"b_type": "f32"}), replace(base, extra={"b_type": "f16"})
        rt16 = ks.KernelGenome.from_dict(gf16.to_dict())
        self.assertTrue(gf32.genome_id() != gf16.genome_id() and ge.executable_signature(gf32, agx) != ge.executable_signature(gf16, agx)
                        and (rt16.genome_id(), rt16.extra.get("b_type")) == (gf16.genome_id(), "f16"))

        g1 = ks.baseline_genome(tur, "mul_mmq", "q4_0", 4096, 512, 14336)
        g2 = replace(g1, k_unroll=2, use_hoist=0, num_rows=6)
        self.assertTrue(g1.genome_id() != g2.genome_id() and ge.executable_signature(g1, tur) == ge.executable_signature(g2, tur))
        if not HAS_GLSLC:
            self.skipTest("glslc required for flywheel dedup test")
        sigs: List[str] = []
        sealed, _ = sealed_from_profile("intel_uhd_gen9", driver_name="anv")
        sp = bs.verify_sealed_profile(sealed)[0]
        with tempfile.TemporaryDirectory() as td:
            fw.run_flywheel_loop(make_cfg(n=512, k=14336, baseline_us=180000.0, max_generations=2, candidates_per_generation=4, out_dir=Path(td)),
                                 evaluator=lambda c, _f, d: (sigs.append(ge.executable_signature(c.genome, sp)), _v2_meas(d, speedup_pct=2.0, ci95_low_pct=1.2, ci95_high_pct=2.8))[1],
                                 sealed_profile=sealed)
            self.assertTrue(len(sigs) > 0 and len(sigs) == len(set(sigs)))

    @unittest.skipUnless(HAS_GLSLC, "glslc required for GeneralShearGF2 compile test")
    def test_general_shear_gf2_full_roundtrip(self) -> None:
        intel = dp.get_device_profile("intel_uhd_gen9")
        g = replace(ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 512, 14336), swizzle_a=gf2.GeneralShearGF2(6, 4, (1, 2, 4, 8)))
        pf = spf.static_prefilter(g, intel, m=4096, n=512, k=14336, compile_spirv=False)
        grt = ks.KernelGenome.from_dict(g.to_dict())
        src = ge.emit_glsl_source(g, intel)[0]
        self.assertTrue(pf.passed and isinstance(grt.swizzle_a, gf2.GeneralShearGF2) and grt.genome_id() == g.genome_id()
                        and grt.layout_class_bin() == g.layout_class_bin() and "const uint skp =" in src and src.isascii())
        with tempfile.TemporaryDirectory() as td:
            em = ge.emit_and_compile(g, intel, out_dir=Path(td))
            self.assertTrue(em.spirv_valid, em.validation_msg)
            spv = em.spv_path.read_bytes()
            cert, bnd, _ = fw.build_candidate_proof_cert(g, intel, spv, spv)
            self.assertEqual((cert["gf2_layout"]["kind"], cert["status"], bnd.candidate_spv_bytes is not None), ("general_shear", "proved", True))
            arch, rk = me.ConstrainedMapElitesArchive(), me.regime_key(intel.name, g.op, g.quant_type, 4096, 512, 14336)
            self.assertTrue(arch.insert(rk, me.ArchiveEntry(g, True, "static", 120.0, 0.0, 0.0, 64, pf.shmem_bytes, 0, 0.0, pf.occupancy.occupancy,
                                                            (me.occupancy_bin(pf.occupancy.occupancy), g.layout_class_bin(), me.shmem_bin(pf.shmem_bytes)), 120.0)))
            p = Path(td) / "shear_arch.json"
            arch.save(p)
            best = me.ConstrainedMapElitesArchive.load(p).best_entry(rk)
            self.assertTrue(best is not None and isinstance(best.genome.swizzle_a, gf2.GeneralShearGF2) and best.genome.genome_id() == g.genome_id())

    def test_mmq_contract_unified_gate_defaults_and_roof_math(self) -> None:
        tur, agx = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("apple_agx_m1")
        gq4 = ks.baseline_genome(tur, "mul_mmq", "q4_0", 4096, 512, 14336)
        gq8_1, gq8_0 = replace(gq4, quant_type="q8_0", spec_overrides=((11, 1),)), replace(gq4, quant_type="q8_0", spec_overrides=((11, 0),))
        wb, wf = fw.estimate_workload_bytes_and_flops("mul_mmq", "q4_0", 4096, 512, 14336, tur)
        self.assertTrue(ge.mul_mm_b_type(gq4, tur) == "q8_1_x4" and dict(ge._spec_constant_map_for_genome(gq4, tur)[0]).get(13) == int(gq4.bk_step)
                        and spf.compute_exact_shmem_bytes(gq8_1, tur) - spf.compute_exact_shmem_bytes(gq8_0, tur) == gq8_1.bn * gq8_1.bk_step * 8 - 4
                        and he.estimate_vram_mib("mul_mmq", "q4_0", 4096, 512, 14336) > 0 and wb > 0 and wf == 2.0 * 4096 * 512 * 14336)
        gf32 = replace(ks.baseline_genome(tur, "mul_mm_cm1", "q4_0", 4096, 512, 4096), extra={"b_type": "f32"})
        fem = make_emitted_stub("fake", Path("/tmp/a.spv"), wg_denoms=(128, 128, 1))
        with self.assertRaisesRegex(ValueError, "ABBA activation buffer mismatch"):
            he._run_remote_paired_runner("abba", gf32, fem, replace(gf32, extra={"b_type": "f16"}), fem, 4096, 512, 4096,
                                         host=he.REMOTE_HOST, gpu_index=1, max_vram_mib=4096.0, warmup=1, iters=3, rounds=2, seed=42, auto_min_leg_ms=0.0, profile=tur, env_overrides=())

        gp = bs.verify_sealed_profile(bs.seal_runtime_profile(bs.get_reference_probe("apple_m4_kk")))[0]
        cert, bnd = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        vd = ug.admit_evolved_candidate(candidate_id="cand_omitted", island=gp.name, shape_regime="decode_q4", kernel_family="mul_mm_cm1",
                                        profile=gp, cert=cert, trace=build_valid_trace(bnd.candidate_spv_sha256 or ""),
                                        measured_us=120.0, bytes_moved=8e6, flops=1e8, baseline_us=140.0, bindings=bnd)
        self.assertFalse(vd.admitted)
        assert_all_in(self, vd.reasons, ("compiler_failed", "numerical_failed", "non_regression_flag_false"))

        xspv = minimal_spv_bytes(xor_imm=7)
        sok, srs = ge.validate_matmul_spirv_semantics(xspv, op="mul_mm_cm1")
        self.assertFalse(sok)
        assert_all_in(self, srs, ("spv_missing_storage_bindings", "spv_missing_output_store"))
        xc, xb, _ = fw.build_candidate_proof_cert(ks.baseline_genome(agx, "mul_mm_cm1", "q4_0", 4096, 512, 14336), agx, xspv, xspv)
        self.assertTrue(xc["status"] == "unresolved" and any("spv_semantic:" in r for r in xc.get("witnesses", {}).get("unresolved_items", [])))
        fc = copy.deepcopy(xc)
        fc["status"], fc["witnesses"]["unresolved_items"] = "proved", []
        vx = ug.admit_evolved_candidate(candidate_id="cand_xor", island=gp.name, shape_regime="decode_q4", kernel_family="mul_mm_cm1",
                                        profile=gp, cert=fc, trace=build_valid_trace(xb.candidate_spv_sha256 or ""),
                                        measured_us=120.0, bytes_moved=8e6, flops=1e8, baseline_us=140.0,
                                        compiler_ok=True, numerical_pass=True, non_regression_pass=True, bindings=xb)
        self.assertTrue(not vx.admitted and any(r.startswith("spv_semantic_failed:") for r in vx.reasons))
        sds, sdp, sdsw = at.build_steamdeck_rdna2_replay()
        atrc, _ = at.run_unseen_chip_autotune(sds, sdp, [replace(sdsw[0], candidate_spv_bytes=xspv)])
        self.assertTrue((atrc["admitted_candidate_ids"], atrc["rejected_candidate_ids"]) == ([], [sdsw[0].candidate_id])
                        and any("spv_semantic_failed" in r for r in atrc["evaluations"][0]["rejection_reasons"]))

        d100 = fw.diagnose_ceiling_gap(agx, "mul_mat_vecq", "q4_0", 4096, 1, 14336, 500.0, measured_stream_bw_gbs=100.0)
        d200 = fw.diagnose_ceiling_gap(agx, "mul_mat_vecq", "q4_0", 4096, 1, 14336, 500.0, measured_stream_bw_gbs=200.0)
        for a, b in ((d100.datasheet_sol_ratio, d200.datasheet_sol_ratio), (d200.measured_sol_ratio, d100.measured_sol_ratio / 2.0),
                     (d100.sol_score.sol_ratio, d100.measured_sol_ratio), (d200.sol_score.sol_ratio, d200.measured_sol_ratio)):
            self.assertAlmostEqual(a, b, places=9)

        cfg = fw.FlywheelConfig("mul_mm_cm1", "q4_0", 4096, 512, 14336, 500.0)
        self.assertEqual((cfg.max_generations, cfg.candidates_per_generation, cfg.stagnation_limit), (12, 8, 4))
        for a, b in ((cfg.floor_sol_ratio, 0.990), (cfg.target_sol_ratio, 0.999), (cfg.min_speedup_pct, 0.0),
                     (he._median_exact([10.0, 20.0, 30.0, 40.0]), 25.0), (he._median_exact([10.0, 20.0, 30.0]), 20.0),
                     *zip(he._bootstrap_ci_speedup([100.0] * 4, [80.0] * 4, seed=42), (25.0, 25.0))):
            self.assertAlmostEqual(a, b, places=6)
        for r, lo, exp in ((0.9899, None, "below_floor"), (0.9901, 0.9895, "unresolved"), (0.9900, 0.9900, "floor_met"),
                           (0.9990, 0.9990, "goal_met"), (1.0060, 1.0040, "anomaly_over_100")):
            self.assertEqual(fw.classify_roof_attainment(r, ci95_low_ratio=lo), exp)

    @unittest.skipUnless(HAS_GLSLC, "glslc required for flywheel CI95 & unified receipt tests")
    def test_ci95_climb_and_unified_archive_receipts(self) -> None:
        sealed, intel = sealed_from_profile("intel_uhd_gen9", driver_name="anv")
        n = {"i": 0}
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            res = fw.run_flywheel_loop(
                make_cfg(n=512, k=14336, baseline_us=180000.0, max_generations=1, candidates_per_generation=3, aa_noise_floor_pct=0.25, min_speedup_pct=0.0, out_dir=tdp / "ci"),
                evaluator=lambda _c, _f, d: (n.__setitem__("i", n["i"] + 1), _v2_meas(d, speedup_pct=1.83, ci95_low_pct=1.10, ci95_high_pct=2.50) if n["i"] == 1 else _v2_meas(d, speedup_pct=0.20, ci95_low_pct=0.05, ci95_high_pct=0.35))[1],
                sealed_profile=sealed,
            )
            self.assertTrue(1.0 < res.best_speedup_pct < 5.0 and res.generations[0].admitted_count == 1)

            fwr = fw.run_flywheel_loop(make_cfg(n=512, k=14336, baseline_us=180000.0, max_generations=1, candidates_per_generation=2, out_dir=tdp / "fw"),
                                       evaluator=lambda _c, _f, d: _v2_meas(d, speedup_pct=5.26, ci95_low_pct=4.5, ci95_high_pct=6.0, eval_source="remote_abba:receipt_test"), sealed_profile=sealed)
            fr = next(iter(fwr.archive.abba_receipts.values()))
            self.assertTrue((fr["eval_kind"], fr["eval_source"]) == ("replay", "remote_abba:receipt_test")
                            and "device_identity" in fr and "best_genome" in fr["random_search_control"])

            arch, cnt = me.ConstrainedMapElitesArchive(), {"n": 0}
            fab = make_abba_result(b_reg_count=64, a_shmem_bytes=8192, b_shmem_bytes=8192, a_median_us=160000.0, b_median_us=150000.0,
                                   a_gflops=400.0, b_gflops=426.7, speedup_pct=6.67, ci95_low_pct=5.5, ci95_high_pct=7.8, vram_peak_mib=100.0)
            with mock.patch.object(me, "run_remote_eval", side_effect=lambda *_a, **_k: (cnt.__setitem__("n", cnt["n"] + 1), make_eval_result(shmem_bytes=8192, binary_size=2048, median_us=160000.0 - 500.0 * cnt["n"], gflops=400.0 + 10.0 * cnt["n"], vram_peak_mib=100.0, samples_us=[160000.0 - 500.0 * cnt["n"]] * 4))[1]), \
                    mock.patch.object(me, "run_remote_abba", return_value=fab):
                me.run_evolution_campaign(arch, intel, "mul_mm_scalar", "q4_K", 4096, 512, 14336, budget=3, seed=11, compare_random=True, archive_path=tdp / "me.json")
            mr = next(iter(arch.abba_receipts.values()))
            self.assertTrue(mr["eval_kind"] == "hardware" and "eval_source" in mr and "device_identity" in mr and "best_genome" in mr["random_search_control"])

    def test_canonical_device_identity_and_intel_reexport_idempotency(self) -> None:
        sd_p = bs.synthesize_device_profile(make_rdna_probe("AMD Radeon Graphics (RADV VANGOGH)"))
        cdev = fw.canonical_export_device_name(sd_p)
        self.assertEqual((sd_p.driver_backend, cdev), ("radv", "amd_rdna2"))
        gr2 = replace(ks.baseline_genome(dp.get_device_profile("amd_rdna2"), "mul_mat_vecq", "q4_K", 4096, 1, 14336), num_rows=6, origin="evolved_steamdeck")
        arch = me.ConstrainedMapElitesArchive()
        add_hw_win(arch, cdev, "mul_mat_vecq", "q4_K", 4096, 1, 14336, gr2, 4.2, 80.0, budget=4, rnd_spd=0.5,
                   eval_source="remote_ssh:steamdeck:gpu0", reg_count=48, shmem_bytes=0,
                   extra_receipt={"random_search_control": {"completed": True, "evals_used": 4, "budget": 4, "candidates_sampled": 4, "best_genome": gr2.to_dict(),
                                  "abba_vs_baseline": {"ok": True, "speedup_pct": 0.5, "ci95_low_pct": 0.1, "ci95_high_pct": 0.9, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True}}})
        self.assertIn("mv_q4k_n1", ep.get_verified_amd_rdna2_winners(arch, min_speedup_pct=1.0, require_hardware=True))

        mvk_p = bs.synthesize_device_profile(replace(bs.get_reference_probe("apple_m4_kk"), driver_name="MoltenVK"))
        kk_p, hk_p = bs.synthesize_device_profile(bs.get_reference_probe("apple_m4_kk")), dp.get_device_profile("apple_agx_m1")
        self.assertEqual(((mvk_p.driver_backend, kk_p.driver_backend, hk_p.driver_backend),
                          (fw.cert_profile_for_device(mvk_p), fw.cert_profile_for_device(kk_p), fw.cert_profile_for_device(hk_p))),
                         (("moltenvk", "kosmickrisp", "honeykrisp"), ("vulkan_fp16_strict_ieee", "vulkan_fp16_strict_ieee", "apple_agx_0x6f_coopmat")))
        for nm, an, sm in (("rtx_3090", "ampere", "sm86"), ("orin", "orin", "sm87"), ("rtx_4090", "ada", "sm89"), ("gtx_1080", "pascal", "sm61")):
            p = bs.synthesize_device_profile(bs.RawProbeData(f"NVIDIA GeForce {an.upper()} {sm}", 0x10DE, driver_name="NVIDIA",
                                                             min_subgroup_size=32, max_subgroup_size=32, warp_size=32, max_shmem_bytes=49152, coopmat_support=True,
                                                             coopmat_m=16, coopmat_n=16, coopmat_k=16, int_dot_product=True, fp16_support=True, peak_bw_gbs=600.0, peak_fp16_tflops=50.0, sm_count=64))
            self.assertNotEqual(fw.canonical_export_device_name(p), "nvidia_turing", nm)

        cpp = (REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
        mm = (REPO_ROOT / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp").read_text(encoding="utf-8")
        opad, bq4 = mm.count("const uint SHMEM_STRIDE_PAD ="), ks.baseline_genome(dp.get_device_profile("intel_uhd_gen9"), "mul_mm_scalar", "q4_K", 4096, 512, 14336)
        scpp, smm = [], []
        for klu, pad in ((0, 1), (1, 0), (0, 2), (0, 1)):
            w = {"mm_m_q4k": (replace(bq4, k_loop_unroll=klu, shmem_pad=pad), 5.0, 4.0, "test.json")}
            cpp, mm = ep._patch_intel_ggml_vulkan_cpp(cpp, w), ep._patch_mul_mm_comp_intel(mm, w)
            scpp.append(cpp)
            smm.append(mm)
            self.assertTrue(mm.count("layout(constant_id = 14) const bool ROLL_SCALAR_K = false;") <= 1
                            and mm.count("const uint SHMEM_STRIDE_PAD =") == (opad if pad == 1 else opad + 1))
        self.assertEqual((scpp[0], smm[0]), (scpp[-1], smm[-1]))


class TestEvolveV2P1SearchAndExpressiveness(unittest.TestCase):
    def test_bandit_archive_infeasible_and_baremetal_adaptive(self) -> None:
        b, rng, seen = ks.UCB1OperatorBandit(), random.Random(42), set()
        for _ in range(len(ks.OPERATOR_CATEGORIES)):
            op = b.select(rng)
            seen.add(op)
            b.update(op, 1.0 if op == "tile" else 0.0, won=(op == "tile"))
        self.assertEqual(seen, set(ks.OPERATOR_CATEGORIES))
        for _ in range(12):
            for op in ks.OPERATOR_CATEGORIES:
                b.update(op, 1.0 if op == "tile" else 0.0, won=(op == "tile"))
        snap = b.to_dict()
        self.assertTrue(snap["operators"]["tile"]["mean_reward"] > 0.9 and (snap["operators"]["pipeline"]["mean_reward"], b.select(rng)) == (0.0, "tile"))

        tur = dp.get_device_profile("nvidia_turing")
        g = ks.baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        rk, arch = me.regime_key(tur.name, g.op, g.quant_type, 4096, 1, 14336), me.ConstrainedMapElitesArchive()
        self.assertTrue(arch.insert(rk, me.ArchiveEntry(g, True, "static", 150.0, 0.0, 0.0, 44, 0, 0, 0.0, 1.0, (3, 0, 2), 150.0)))
        self.assertFalse(arch.insert(rk, me.ArchiveEntry(g, False, "hardware", -1e6, 999.0, 10.0, 128, 8, 128, 1.0, 0.25, (3, 0, 2), 150.0)))
        self.assertTrue(arch.best_entry(rk).feasible and arch.best_entry(rk).eval_kind == "static")
        self.assertTrue(arch.insert(rk, me.ArchiveEntry(g, True, "hardware", 390.0, 290.0, 390.0, 44, 0, 0, 1e-6, 1.0, (3, 0, 2), 150.0)))
        self.assertEqual((arch.best_entry(rk).feasible, arch.best_entry(rk).eval_kind, arch.best_entry(rk).fitness), (True, "hardware", 390.0))

        self.assertNotEqual([x.genome_id() for x in bce.generate_candidate_pool("q4_0", isa="avx2", budget=6, seed=0)],
                            [x.genome_id() for x in bce.generate_candidate_pool("q4_0", isa="avx2", budget=6, seed=23)])
        t = bce.compute_cpu_matvec_traffic_bytes("q4_0", 4096, 4096)
        self.assertTrue(t["total_bytes"] == t["weight_bytes"] + t["activation_bytes"] + t["output_bytes"] and t["activation_bytes"] > 0 and t["output_bytes"] > 0)
        g1 = bce.BaremetalCpuGenome("q4_0", "scalar", rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=128, accum_chains=1)
        g4 = replace(g1, accum_chains=4)
        s1, s4 = bce.emit_c_kernel(g1, "k1"), bce.emit_c_kernel(g4, "k4")
        self.assertTrue(g1.genome_id() != g4.genome_id() and "acc0_0" in s4 and "acc0_3" in s4 and s1 != s4)
        if shutil.which("gcc") or shutil.which("clang") or shutil.which("cc"):
            isa = bce.detect_host_isa()
            ra = bce.search_baremetal_cpu_kernels("q4_0", isa=isa, m=128, k=512, budget=6, rounds=3, iters_per_sample=4, seed=7)
            rb = bce.search_baremetal_cpu_kernels("q4_0", isa=isa, m=128, k=512, budget=6, rounds=3, iters_per_sample=4, seed=19)
            self.assertTrue(ra["adaptive_mutations"] > 0 and "accum_chains" in ra["axis_credits"]
                            and ra["traffic_bytes"]["total_bytes"] > ra["traffic_bytes"]["weight_bytes"]
                            and [c["genome_id"] for c in ra["evaluations"]] != [c["genome_id"] for c in rb["evaluations"]])

    @unittest.skipUnless(HAS_GLSLC, "glslc required for flywheel surrogate+migration and spec IDs 15-19")
    def test_surrogate_migration_and_spec_ids_15_to_19(self) -> None:
        sealed, intel = sealed_from_profile("intel_uhd_gen9", driver_name="anv")
        idx = {"n": 0}
        with tempfile.TemporaryDirectory() as td:
            res = fw.run_flywheel_loop(
                make_cfg(n=512, k=14336, baseline_us=180000.0, max_generations=5, candidates_per_generation=3, stagnation_limit=2, max_island_resets=1, out_dir=Path(td)),
                evaluator=lambda _c, _f, d: (idx.__setitem__("n", idx["n"] + 1), _v2_meas(d, speedup_pct=3.5, ci95_low_pct=2.5, ci95_high_pct=4.5) if idx["n"] == 1 else _v2_meas(d, speedup_pct=0.0, ci95_low_pct=-0.3, ci95_high_pct=0.3))[1],
                sealed_profile=sealed,
            )
            self.assertTrue(len(res.island_migrations) >= 1 and len(res.generations) >= 5 and res.surrogate_observations > 0
                            and res.operator_bandit_stats is not None and "operators" in res.operator_bandit_stats)

            agx = dp.get_device_profile("apple_agx_m1")
            ba = ks.baseline_genome(agx, "mul_mm_cm1", "q4_0", 4096, 512, 14336)
            bk32 = replace(ba, bk=32)
            sids = (ks.SPEC_ID_STREAM_K, ks.SPEC_ID_MM_WIDE_P16, ks.SPEC_ID_AGX_PREFETCH_B, ks.SPEC_ID_AGX_BK32_PINGPONG)
            gs = replace(bk32, spec_overrides=tuple((s, 1) for s in sids))
            smap = dict(ge._spec_constant_map_for_genome(gs, agx)[0])
            self.assertTrue(gs.genome_id() != bk32.genome_id() and ge.executable_signature(gs, agx) != ge.executable_signature(bk32, agx)
                            and all(smap[s] == 1 for s in sids)
                            and spf.compute_exact_shmem_bytes(replace(bk32, spec_overrides=((ks.SPEC_ID_AGX_BK32_PINGPONG, 1),)), agx) > spf.compute_exact_shmem_bytes(bk32, agx))
            bi = ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 512, 14336)
            for bad_g, p in ((replace(bi, spec_overrides=((ks.SPEC_ID_AGX_PREFETCH_B, 1),)), intel),
                             (replace(ba, quant_type="bf16", spec_overrides=((ks.SPEC_ID_AGX_PREFETCH_B, 1),)), agx),
                             (replace(ba, bk=64, spec_overrides=((ks.SPEC_ID_AGX_BK32_PINGPONG, 1),)), agx)):
                self.assertFalse(spf.static_prefilter(bad_g, p, m=4096, n=512, k=14336, compile_spirv=False).passed)
            fl = he._runner_flags(gs, ge.emit_and_compile(gs, agx, out_dir=Path(td)))
            self.assertTrue("--spec-map" in fl and "15=1" in fl[fl.index("--spec-map") + 1] and "19=1" in fl[fl.index("--spec-map") + 1])


class TestGLM54AdversarialAuditRegressions(unittest.TestCase):
    def test_p0_1a_1b_2_4a_4b_audit_regressions(self) -> None:
        sealed = bs.seal_runtime_profile(bs.get_reference_probe("apple_m4_kk"))
        gp = bs.verify_sealed_profile(sealed)[0]
        cert, vb = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        tr = build_valid_trace(vb.candidate_spv_sha256 or "")
        for bb in (None, ArtifactBindings(vb.spec_id, vb.target_profile, vb.candidate_spv_sha256, candidate_spv_bytes=None),
                   ArtifactBindings(vb.spec_id, vb.target_profile, vb.candidate_spv_sha256, candidate_spv_bytes=b"")):
            v = ug.admit_evolved_candidate(candidate_id="no_spv", island=gp.name, shape_regime="decode_q4", kernel_family="mul_mm_cm1",
                                           profile=gp, cert=cert, trace=tr, measured_us=120.0, bytes_moved=8e6, flops=1e8,
                                           baseline_us=140.0, compiler_ok=True, numerical_pass=True, non_regression_pass=True, bindings=bb)
            self.assertTrue(not v.admitted and "missing_candidate_spv_bytes" in v.reasons)
        db = ug.build_bootstrap_evolution_db(sealed, measurements=[{
            "candidate_id": "db_no_spv", "island": gp.name, "shape_regime": "decode_q4", "kernel_family": "mul_mm_cm1",
            "cert": cert, "trace": tr, "measured_us": 120.0, "bytes_moved": 8e6, "flops": 1e8, "baseline_us": 140.0,
            "compiler_ok": True, "numerical_pass": True, "non_regression_pass": True, "bindings": None}])
        self.assertTrue((len(db.retained_candidates()), len(db.rejected_log)) == (0, 1) and "missing_candidate_spv_bytes" in db.rejected_log[0].reasons)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for fn, obj in (("prof.json", sealed), ("cert.json", cert), ("trace.json", tr.to_dict())):
                (tdp / fn).write_text(json.dumps(obj), encoding="utf-8")
            pc = run_py_mod("tools.sandrune.evolve", "unified-gate", "--profile", str(tdp / "prof.json"), "--island", gp.name,
                            "--cert", str(tdp / "cert.json"), "--trace", str(tdp / "trace.json"), "--measured-us", "120.0",
                            "--bytes-moved", "8000000", "--flops", "100000000", "--baseline-us", "140.0",
                            "--compiler-ok", "--numerical-pass", "--non-regression-pass", "--json", env_extra={"PYTHONDONTWRITEBYTECODE": "1"})
            pl = json.loads(pc.stdout)
            self.assertTrue(pc.returncode == 1 and not pl["admitted"] and "missing_candidate_spv_bytes" in pl["reasons"])

        sds, sdp, sdsw = at.build_steamdeck_rdna2_replay()
        for emp in (None, b""):
            rc, _ = at.run_unseen_chip_autotune(sds, sdp, [replace(sdsw[0], candidate_spv_bytes=emp)])
            self.assertTrue(rc["admitted_candidate_ids"] == [] and "missing_candidate_spv_bytes" in rc["evaluations"][0]["rejection_reasons"])

        for mode, er in (("iadd_const_store", "spv_missing_matmul_compute"), ("fmul_const_store", "output_not_derived_from_input_compute")):
            ok, rs = ge.validate_matmul_spirv_semantics(build_adversarial_spv(mode=mode), op="mul_mm_cm1")
            self.assertTrue(not ok and er in rs)
        spv_nb = build_adversarial_spv(mode="workgroup_no_barrier")
        for ov in (None, "mul_mat_vecq", "mul_mat_vec_fp", "mul_mm_cm1"):
            ok, rs = ge.validate_matmul_spirv_semantics(spv_nb, op=ov)
            self.assertTrue(not ok and "spv_missing_workgroup_barrier" in rs)
        if HAS_GLSLC:
            with tempfile.TemporaryDirectory() as td:
                for dv, op, qt, m, n, k in (("apple_agx_m1", "mul_mm_cm1", "q4_0", 4096, 512, 14336), ("nvidia_turing", "mul_mmq", "q4_0", 4096, 512, 14336),
                                            ("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 512, 14336), ("amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336)):
                    pr = dp.get_device_profile(dv)
                    em = ge.emit_and_compile(ks.baseline_genome(pr, op, qt, m, n, k), pr, out_dir=Path(td))
                    self.assertTrue(em.spirv_valid and ge.validate_matmul_spirv_semantics(em.spv_path.read_bytes(), op=op)[0])

        res = fw.run_flywheel_loop(make_cfg(op="mul_mat_vecq", quant_type="q4_0", n=1, k=14336, baseline_us=500.0,
                                            measured_stream_bw_gbs=20.0, max_generations=3, candidates_per_generation=4),
                                   sealed_profile=sealed_from_profile("apple_agx_m1", driver_name="honeykrisp")[0])
        self.assertEqual((res.diagnosis.roof_verdict, res.diagnosis.ceiling_reached, res.stopped_reason, len(res.generations)),
                         ("uncalibrated", False, "roof_calibration_anomaly_over_100", 0))

        bm4 = bs.get_reference_probe("apple_m4_kk")
        ps = [bs.synthesize_device_profile(replace(bm4, driver_name="MoltenVK")), bs.synthesize_device_profile(replace(bm4, driver_name="KosmicKrisp")),
              bs.synthesize_device_profile(replace(bm4, driver_name="Honeykrisp", coopmat_support=True, coopmat_m=8, coopmat_n=8, coopmat_k=8))]
        ks_n = [fw.canonical_export_device_name(p) for p in ps]
        self.assertTrue((len({p.name for p in ps}), len(set(ks_n))) == (3, 3) and all(t in k for k, t in zip(ks_n, ("moltenvk", "kosmickrisp", "honeykrisp"))))

        for nm in ("AMD Radeon 780M (RADV GFX1103)", "AMD Radeon RX 7900 XTX (RADV NAVI31)", "AMD Radeon 890M (RADV GFX1150)"):
            self.assertNotEqual(fw.canonical_export_device_name(bs.synthesize_device_profile(make_rdna_probe(nm, peak_bw_gbs=96.0, peak_fp16_tflops=8.0, sm_count=12))), "amd_rdna2")
        self.assertEqual(fw.canonical_export_device_name(bs.synthesize_device_profile(make_rdna_probe("AMD Radeon Graphics (RADV VANGOGH)"))), "amd_rdna2")

    @unittest.skipUnless(HAS_GLSLC, "glslc required for P1-1 donor migration & Opus Pass 2")
    def test_p1_1_donor_migration_and_opus_pass2_attacks(self) -> None:
        sealed, intel = sealed_from_profile("intel_uhd_gen9", driver_name="anv")
        cp = bs.verify_sealed_profile(sealed)[1]
        db = ug.build_bootstrap_evolution_db(sealed, seed=42)
        dg = replace(ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 512, 14336), k_loop_unroll=0, shmem_pad=0, origin="seeded_donor")
        self.assertTrue(db.add(Candidate("foreign_donor_alpha", cp.name, "mul_mm_scalar_q4_K_4096x512x14336", "mul_mm_scalar_q4_K_donor",
                                         {"island_score": 92.0, "aggregate_score": 92.0}, "proved", "proved", True, True, 0, 0, True, diagnostics={"genome": dg.to_dict()})).eligible)
        seen_p, idx = [], {"n": 0}
        with tempfile.TemporaryDirectory() as td:
            res = fw.run_flywheel_loop(
                make_cfg(n=512, k=14336, baseline_us=180000.0, max_generations=5, candidates_per_generation=3, stagnation_limit=2, max_island_resets=1, out_dir=Path(td)),
                evaluator=lambda c, _f, d: (seen_p.append(c.parent_id) if c.parent_id else None, idx.__setitem__("n", idx["n"] + 1),
                                            _v2_meas(d, speedup_pct=3.5, ci95_low_pct=2.5, ci95_high_pct=4.5) if idx["n"] == 1 else _v2_meas(d, speedup_pct=0.0, ci95_low_pct=-0.3, ci95_high_pct=0.3))[-1],
                sealed_profile=sealed, initial_db=db,
            )
            self.assertTrue(len(res.island_migrations) >= 1 and res.donor_migrations_consumed >= 1
                            and "foreign_donor_alpha" in res.island_migrations[0]["consumed_donor_ids"] and "foreign_donor_alpha" in seen_p)

            abin = ge.find_glslc() or "glslc"
            hdr = "#version 450\nlayout(local_size_x = 64) in;\nlayout(set = 0, binding = 0) readonly buffer A { float a[]; };\nlayout(set = 0, binding = 1) readonly buffer B { float b[]; };\n"
            for name, src, pred in (
                ("atk1", hdr + "layout(set = 0, binding = 2) writeonly buffer D { float d[]; };\nvoid main() { uint g = gl_GlobalInvocationID.x; d[g] = a[g] * b[g]; d[g] = 0.0; }\n", lambda r: "spv_constant_output_store" in r),
                ("atk2", hdr + "layout(push_constant) uniform PC { uint never; } pc;\nlayout(set = 0, binding = 2) writeonly buffer D { float d[]; };\nvoid main() { uint g = gl_GlobalInvocationID.x; if (pc.never == 12345u) { d[g] = a[g] * b[g]; } else { d[g] = 0.0; } }\n", lambda r: "spv_constant_output_store" in r),
                ("atk3", hdr + "layout(set = 1, binding = 2) writeonly buffer D { float d[]; };\nvoid main() { uint g = gl_GlobalInvocationID.x; d[g] = a[g] * b[g]; }\n", lambda r: any(x.startswith("spv_missing_expected_bindings:") for x in r)),
                ("atk4", "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\nlayout(local_size_x = 64) in;\nlayout(set = 0, binding = 0) readonly buffer A { float a[]; };\nlayout(set = 0, binding = 1) readonly buffer B { float b[]; };\nlayout(set = 0, binding = 2) writeonly buffer D { float d[]; };\nshared float s[64];\nvoid main() { uint g = gl_GlobalInvocationID.x; uint l = gl_LocalInvocationID.x; s[l] = a[g] * b[g]; subgroupBarrier(); d[g] = s[63u - l]; }\n", lambda r: "spv_missing_workgroup_scope_barrier" in r),
                ("atk5", hdr + "layout(push_constant) uniform PC { uint never; } pc;\nlayout(set = 0, binding = 2) writeonly buffer D { float d[]; };\nshared float s[64];\nvoid main() { uint g = gl_GlobalInvocationID.x; uint l = gl_LocalInvocationID.x; s[l] = a[g] * b[g]; if (pc.never == 12345u) { barrier(); } d[g] = s[63u - l]; }\n", lambda r: "spv_workgroup_barrier_does_not_dominate_read" in r),
            ):
                cp_f, sp_f = Path(td) / f"{name}.comp", Path(td) / f"{name}.spv"
                cp_f.write_text(src, encoding="utf-8")
                cmd = ([abin, "-S", "comp", "-V", "--target-env", "vulkan1.2", str(cp_f), "-o", str(sp_f)] if Path(abin).name.lower().startswith("glslangvalidator")
                       else [abin, "-fshader-stage=compute", "--target-env=vulkan1.2", str(cp_f), "-o", str(sp_f)])
                self.assertEqual(subprocess.run(cmd, text=True, capture_output=True, check=False).returncode, 0)
                ok, rs = ge.validate_matmul_spirv_semantics(sp_f.read_bytes(), op="mul_mm_scalar")
                self.assertTrue(not ok and pred(rs), f"{name}: {rs}")
        m4m = bs.synthesize_device_profile(replace(bs.get_reference_probe("apple_m4_kk"), driver_name="MoltenVK"))
        self.assertEqual((m4m.name, fw.canonical_export_device_name(m4m)), ("unseen_apple_m4_moltenvk", "unseen_apple_m4_moltenvk"))

    def test_p1_2_and_p2_2_vk_runner_spec_map_validation(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ required to compile vk_runner.cpp")
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "vk_runner_test"
            self.assertEqual(compile_cpp(REPO_ROOT / "tools/sandrune/evolve/vk_runner.cpp", bp, flags=("-Wall", "-Wextra", "-Werror", "-pedantic", "-O1"), cxx=gxx).returncode, 0)
            for args, nd, ni in ((["--spec-map", "15=1,15=2"], "Duplicate constant ID in --spec-map: 15", None),
                                 (["--spec-map-b", "18=0,18=1"], "Duplicate constant ID in --spec-map-b: 18", None),
                                 (["--spec-map", "abc=1"], "Invalid uint32 for --spec-map id: abc", '"stoull"'),
                                 (["--spec-map", "15=1,,16=2"], "Empty token in --spec-map", None),
                                 (["--spec-map-b", "15=1,"], "Empty token in --spec-map-b", None)):
                p = subprocess.run([str(bp), *args], text=True, capture_output=True, check=False)
                self.assertTrue(p.returncode == 2 and nd in p.stderr and (not ni or ni not in p.stderr))


class TestEvolveV21DogfoodRegressions(unittest.TestCase):
    def test_bug1_to_bug4_p2_3_exploration_and_prefer_f16_b(self) -> None:
        rp = Path(__file__).resolve().parent / "vk_runner.cpp"
        src = rp.read_text(encoding="utf-8")
        self.assertIn("f2.features.f[0] = 0;", src[src.index("vk.vkGetPhysicalDeviceFeatures2(pd, &f2);"):src.index("vk.vkCreateDevice(pd, &dci")])
        assert_all_in(self, src, ("is_implausible_gpu_timestamp", "wall_us > 150.0 && gpu_us < 0.25 * wall_us", '"host_wall_clock"'))
        if shutil.which("g++"):
            self.assertEqual(subprocess.run([shutil.which("g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsyntax-only", str(rp)], text=True, capture_output=True, check=False).returncode, 0)

        agx = dp.get_device_profile("apple_agx_m1")
        agx16 = replace(agx, prefer_f16_b=True)
        with tempfile.TemporaryDirectory() as td:
            for qt in ("q4_K", "q4_0", "q8_0", "q6_K"):
                base = ks.baseline_genome(agx, "mul_mat_vec_fp", qt, 4096, 1, 14336)
                gf16 = replace(base, extra={"b_type": "f16"})
                d32, d16 = ge.emit_glsl_source(base, agx)[1], ge.emit_glsl_source(gf16, agx)[1]
                self.assertTrue(ge.mul_mm_b_type(base, agx) == "f32" and "B_TYPE=float" in d32 and "FLOAT16=1" not in d32
                                and ge.mul_mm_b_type(gf16, agx) == "f16" and ge.mul_mm_b_type(base, agx16) == "f16"
                                and ge.emit_glsl_source(base, agx16)[1] == d16 and ge.executable_signature(base, agx) != ge.executable_signature(gf16, agx))
                assert_all_in(self, d16, ("FLOAT16=1", "B_TYPE=float16_t", "B_TYPEV2=f16vec2", "B_TYPEV4=f16vec4"))
                em = ge.emit_and_compile(gf16, profile=agx, out_dir=Path(td))
                self.assertTrue(em.spirv_valid and ge.validate_matmul_spirv_semantics(em.spv_path.read_bytes(), op="mul_mat_vec_fp")[0])

            for qt in ("iq4_xs", "iq4_nl", "mxfp4"):
                self.assertEqual((ks.baseline_genome(agx, "mul_mm_cm1", qt, 4096, 512, 14336).bk, ks.baseline_genome(agx, "mul_mm_cm1", qt, 4096, 64, 4096).bk), (32, 32))
            for qt in ("q2_K", "q3_K", "q4_K", "q8_0", "q4_0", "f16"):
                self.assertEqual(ks.baseline_genome(agx, "mul_mm_cm1", qt, 4096, 512, 14336).bk, 64)
            em_iq = ge.emit_and_compile(ks.baseline_genome(agx, "mul_mm_cm1", "iq4_xs", 4096, 512, 14336), profile=agx, out_dir=Path(td))
            self.assertTrue(em_iq.spirv_valid and ge.validate_matmul_spirv_semantics(em_iq.spv_path.read_bytes(), op="mul_mm_cm1")[0])

        bp = bs.get_reference_probe("apple_m4_kk")
        for drv in ("", "Apple", "MoltenVK", "KosmicKrisp", "Honeykrisp"):
            pr = bs.synthesize_device_profile(replace(bp, driver_name=drv))
            f1 = fw.canonical_export_device_name(pr)
            f2 = fw.canonical_export_device_name(replace(pr, name=f1))
            self.assertTrue(f1 == f2 == fw.canonical_export_device_name(replace(pr, name=f2)) and not f1.endswith("_apple_apple"))

        for qt in ("f16", "q4_K"):
            s, se, tot = set(), set(), []
            for g_i in range(4):
                cs = fw.generate_flywheel_candidates(agx, "mul_mat_vec_fp", qt, 4096, 1, 14336, generation=g_i, elites=[], seen_signatures=s, budget=6, seed=20261216, seen_exec_signatures=se)
                self.assertEqual(len(cs), 6)
                tot.extend(cs)
            self.assertTrue(len(tot) == 24 and len({(c.genome.block_size, c.genome.num_rows, c.genome.reduction, c.genome.use_hoist) for c in tot}) >= 20
                            and any("Exploratory immigrant" in c.rationale for c in tot))
        tur = dp.get_device_profile("nvidia_turing")
        for on, qt, (m, n, k) in (("mul_mm_cm1", "q4_K", (4096, 64, 4096)), ("mul_mat_vecq", "q5_K", (4096, 1, 14336))):
            ct = fw.generate_flywheel_candidates(tur, on, qt, m, n, k, generation=1, elites=[], seen_signatures=set(), budget=8, seed=20261216, seen_exec_signatures=set())
            self.assertTrue(len(ct) == 8 and sum(1 for c in ct if "Exploratory immigrant" in c.rationale) >= 2)

        sf16, sdef = bs.seal_runtime_profile(bp, prefer_f16_b=True), bs.seal_runtime_profile(bp)
        gp, cp, prt, _ = bs.verify_sealed_profile(sf16)
        self.assertEqual((sf16["profile"]["prefer_f16_b"], gp.prefer_f16_b, cp.prefer_f16_b, prt, dp.resolve_device_profile(gp.name).prefer_f16_b,
                          sdef["profile"]["prefer_f16_b"], bs.verify_sealed_profile(sdef)[0].prefer_f16_b), (True, True, False, bp, True, False, False))
        nfp16 = replace(bp, fp16_support=False)
        with self.assertRaises(ValueError):
            bs.seal_runtime_profile(nfp16, prefer_f16_b=True)
        for bad_s in ({**json.loads(json.dumps(sdef)), "profile": {**sdef["profile"], "prefer_f16_b": True}},
                      resign_dict({**json.loads(json.dumps(bs.seal_runtime_profile(nfp16))), "profile": {**bs.seal_runtime_profile(nfp16)["profile"], "prefer_f16_b": True}})):
            with self.assertRaises(ValueError):
                bs.verify_sealed_profile(bad_s)

    def test_cold_dram_roof_calibrator_vk_runner_and_roof_probe(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ required for strict C++17 compile checks")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            vkb, rfb = tdp / "vk_runner_cold_test", tdp / "vk_roof_probe_cold_test"
            for sp, op in ((REPO_ROOT / "tools/sandrune/evolve/vk_runner.cpp", vkb), (REPO_ROOT / "tools/sandrune/vk_roof_probe.cpp", rfb)):
                self.assertEqual(compile_cpp(sp, op, flags=("-O2", "-Wall", "-Wextra", "-Werror", "-pedantic"), cxx=gxx).returncode, 0)
            for bv in ("-1", "abc", "16385"):
                self.assertEqual(subprocess.run([str(vkb), "--cold-pool-mib", bv, "--spv", "dummy.spv"], text=True, capture_output=True, check=False).returncode, 2)
            lvp = Path("/usr/share/vulkan/icd.d/lvp_icd.json")
            if HAS_GLSLC and lvp.is_file():
                pr = dp.get_device_profile("cpu_avx2_neon")
                em = ge.emit_and_compile(ks.baseline_genome(pr, "mul_mat_vec_fp", "q4_0", 256, 1, 512), pr, out_dir=tdp / "spv")
                self.assertTrue(em.spirv_valid)
                ba = [str(vkb), "--op", "mul_mat_vec_fp", "--quant", "q4_0", "--b-type", "f32", "--m", "256", "--n", "1", "--k", "512",
                      "--warmup", "1", "--iters", "4", "--rounds", "2", "--spv", str(em.spv_path),
                      "--wg-denoms", ",".join(map(str, em.wg_denoms)), "--spec", ",".join(map(str, em.spec_constants))]
                rvk = lambda *ex: subprocess.run([*ba, *ex], env={**os.environ, "VK_DRIVER_FILES": str(lvp)}, text=True, capture_output=True, check=False)
                de = json.loads(rvk("--mode", "eval", "--max-vram-mib", "128", "--cold-pool-mib", "16").stdout.strip())
                evo = he.parse_eval_result_json(de, 16.0)
                self.assertTrue(de["parity_ok"] and de["cold_pool_slots"] > 1 and de["cache_assisted"] and de["cold_pool_allocated_bytes"] >= (16 << 20)
                                and (de["cold_pool_mib"], de["cold_pool_visited_slots"], de["effective_iters"] % de["cold_pool_slots"], de["cold_pool_bytes"]) == (16, de["cold_pool_slots"], 0, de["cold_pool_slots"] * 73728)
                                and (evo.cold_pool_mib, evo.cold_pool_slots, evo.cold_pool_bytes, evo.cache_assisted) == (16, de["cold_pool_slots"], de["cold_pool_bytes"], True))
                d0 = json.loads(rvk("--mode", "eval", "--max-vram-mib", "128", "--cold-pool-mib", "0").stdout.strip())
                dc = json.loads(rvk("--mode", "eval", "--max-vram-mib", "24", "--cold-pool-mib", "128").stdout.strip())
                dab = json.loads(rvk("--mode", "abba", "--max-vram-mib", "128", "--cold-pool-mib", "16", "--spv-b", str(em.spv_path),
                                     "--wg-denoms-b", ",".join(map(str, em.wg_denoms)), "--spec-b", ",".join(map(str, em.spec_constants))).stdout.strip())
                abo = he.parse_abba_result_json(dab, 16.0)
                self.assertTrue((d0["parity_ok"], d0["cold_pool_mib"], d0["cold_pool_slots"]) == (True, 0, 1)
                                and dc["parity_ok"] and dc["cold_pool_slots"] > 1 and dc["vram_peak_mib"] < 24.0
                                and dab["ab_parity_ok"] and dab["cold_pool_slots"] > 1
                                and (abo.cold_pool_mib, abo.cold_pool_slots, abo.cache_assisted, abo.cold_pool_visited_slots, abo.cold_pool_allocated_bytes) == (16, dab["cold_pool_slots"], True, dab["cold_pool_slots"], dab["cold_pool_allocated_bytes"]))

        for pct, ws, exp in ((98.5, 256 << 20, "valid_dram_bound"), (100.4, 256 << 20, "valid_dram_bound"), (100.6, 256 << 20, "roof_under_calibrated"),
                             (100.1, 16 << 20, "cache_assisted_over_100"), (99.2, 16 << 20, "valid_dram_bound")):
            self.assertEqual(bmr.classify_calibration_status(pct, ws), exp)
        agx = dp.get_device_profile("apple_agx_m1")
        for us, cp in ((100.0, 256 << 20), (100.0, 16 << 20), (500.0, 256 << 20)):
            d = fw.diagnose_ceiling_gap(agx, "mul_mat_vecq", "q4_0", 4096, 1, 14336, us, measured_stream_bw_gbs=100.0, cold_pool_bytes=cp)
            self.assertEqual(d.calibration_status, "uncalibrated_no_independent_roof")
            if us == 500.0:
                self.assertTrue("pct_empirical_roof" in d.to_dict() and "pct_spec_bw" in d.to_dict())


if __name__ == "__main__":
    unittest.main()
