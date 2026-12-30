"""Unit & property tests for Sandrune-Evolve GF(2) layout engine & Constrained MAP-Elites."""

from __future__ import annotations

import ast, hashlib, json, math, os, random, shutil, subprocess, tempfile, threading, unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest import mock

from tools.sandrune.evolve import (
    bootstrap as bs, cli as ev_cli, device_profiles as dp, export_patch as ep, flywheel as fw,
    gf2_layout as gf2, glsl_emitter as ge, hardware_eval as he, kernel_space as ks, map_elites as me,
    msl_emitter as msl, static_prefilter as spf, verify_kill_gate as vkg,
)
from tools.sandrune.evolve._test_helpers import (
    REPO_ROOT, add_hw_win, assert_all_in, assert_none_in, compile_cpp, export_and_check, git_apply_check,
    make_abba_result, make_eval_result, make_raw_m1_probe, patch_spv_opconst,
)
from tools.sandrune.test_bench_metal_roof import fixture as metal_fixture

VK_CPP_PATH, SHADERS_DIR, VK_RUNNER_CPP = REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan.cpp", ge.SHADERS_DIR, Path(__file__).resolve().parent / "vk_runner.cpp"


def _win_q4k_swz() -> ks.KernelGenome:
    return ks.KernelGenome(
        op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
        block_size=256, warp_size=32, bm=64, bn=64, bk=32, wm=16, wn=32, wmiter=1, tm=4, tn=2, tk=1,
        shmem_pad=0, b_row_major=0, stage_alias_buf_a=0, f16acc=1, aligned=1, k_loop_unroll=1, load_unroll=0,
        swizzle_a=gf2.CuTeSwizzle(3, 0, 1, 6, 4), swizzle_b=gf2.CuTeSwizzle(3, 0, 1, 6, 4), origin="gf2_seed",
    )


def _extract_bp_struct(vk_src: str) -> str:
    s = vk_src.index("struct BuiltPipeline {")
    e = vk_src.index("};", s) + 2
    txt = vk_src[s:e]
    for tok in ("VkShaderModule", "VkPipelineLayout", "VkPipeline", "VkDescriptorSetLayout"):
        txt = txt.replace(tok, "void*")
    return txt


def _run_glslc(glslc_bin: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([glslc_bin, "-fshader-stage=compute", "--target-env=vulkan1.2", *args],
                          capture_output=True, text=True, check=False)


class TestGF2Layout(unittest.TestCase):
    def test_cute_swizzle_bijection_and_involution(self) -> None:
        swz = gf2.CuTeSwizzle(3, 1, 2, 5, 5)
        mat = swz.to_matrix()
        self.assertTrue(mat.is_invertible() and mat.inverse().rows == mat.rows)
        seen = set()
        for r in range(32):
            for c in range(32):
                r1, c1 = swz.apply_rc(r, c)
                self.assertEqual(swz.apply_rc(r1, c1), (r, c))
                seen.add((r1, c1))
        self.assertEqual(len(seen), 1024)
        self.assertTrue(gf2.verify_layout_bijection_and_bounds(swz, use_z3=False).passed)

    def test_general_shear_and_bank_conflict_elimination(self) -> None:
        mat = gf2.GeneralShearGF2(5, 5, (1, 2, 4, 8, 16)).to_matrix()
        self.assertTrue(mat.is_invertible() and mat.inverse().matmul(mat).is_identity())
        tur, agx = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("apple_agx_m1")
        lin = gf2.CuTeSwizzle(0, 0, 0, 5, 5)
        rep_lin = gf2.simulate_shmem_bank_conflicts(lin, tur, 32, 32, 32, 4, vec_elems=1)
        rep_swz = gf2.simulate_shmem_bank_conflicts(gf2.CuTeSwizzle(5, 0, 0, 5, 5), tur, 32, 32, 32, 4, vec_elems=1)
        self.assertTrue(rep_lin.read_conflicts > 0 and rep_swz.read_conflicts == 0 and rep_swz.write_conflicts == 0)
        rep_agx = gf2.simulate_shmem_bank_conflicts(lin, agx, 128, 32, 32, 4)
        self.assertEqual((rep_agx.read_conflicts, rep_agx.write_conflicts), (0, 0))

    def test_warp_lane_perm_and_uvec4_coalescing(self) -> None:
        lp = gf2.WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2)
        self.assertTrue(lp.matrix.is_invertible() and len({lp.apply(i) for i in range(32)}) == 32)
        self.assertTrue(gf2.simulate_coalesced_uvec4(lp, 8, 144, 16, 32).uvec4_aligned and "^" in lp.to_glsl_expr("tid"))

    def test_frag_contiguity_and_enumeration(self) -> None:
        self.assertTrue(gf2.TileFragSwizzleGF2(gf2.CuTeSwizzle(1, 3, 4, 7, 5), 8).is_coopmat_safe())
        self.assertFalse(gf2.TileFragSwizzleGF2(gf2.CuTeSwizzle(2, 0, 2, 7, 5), 8).is_coopmat_safe())
        tur = dp.get_device_profile("nvidia_turing")
        cands = gf2.enumerate_gf2_candidates(5, 5, tur, 32, 32, 4, vec_elems=1, min_m_base=0, top_k=5)
        rep_lin = gf2.simulate_shmem_bank_conflicts(gf2.CuTeSwizzle(0, 0, 0, 5, 5), tur, 32, 32, 32, 4, vec_elems=1)
        self.assertTrue(len(cands) >= 1 and cands[0][1].read_conflicts <= rep_lin.read_conflicts)


class TestDeviceProfilesAndFalsifications(unittest.TestCase):
    def test_turing_and_agx_occupancy_cliffs(self) -> None:
        tur, agx, cpu = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("apple_agx_m1"), dp.get_device_profile("cpu_avx2_neon")
        self.assertGreater(dp.compute_occupancy(tur, 128, 64, 2112, 32).occupancy, dp.compute_occupancy(tur, 128, 66, 2112, 32).occupancy)
        self.assertGreater(dp.compute_occupancy(agx, 512, 89, 32768, 32).occupancy, dp.compute_occupancy(agx, 128, 255, 16384, 32).occupancy)
        self.assertGreater(dp.compute_occupancy(cpu, 8, 44, 3072, 8).active_warps_per_sm, 0)

    def test_known_falsifications_enforced_per_vendor(self) -> None:
        agx, tur = dp.get_device_profile("apple_agx_m1"), dp.get_device_profile("nvidia_turing")
        agx_b = ks.baseline_genome(agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertIsNone(ks.is_falsified_on_device(agx_b, agx))
        self.assertIsNotNone(ks.is_falsified_on_device(replace(agx_b, quant_type="bf16"), agx))
        self.assertIsNotNone(ks.is_falsified_on_device(replace(agx_b, swizzle_a=gf2.CuTeSwizzle(1, 3, 4, 7, 5)), agx))
        self.assertIsNone(ks.is_falsified_on_device(ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336), tur))


class TestPrefilterEmitterArchiveSafety(unittest.TestCase):
    def test_exact_shmem_and_prefilter_invariants(self) -> None:
        tur, agx = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("apple_agx_m1")
        g_tl = ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertEqual(spf.compute_exact_shmem_bytes(g_tl, tur), 18944)
        self.assertEqual(spf.compute_exact_shmem_bytes(ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336), tur), 5120)
        self.assertEqual(spf.compute_exact_shmem_bytes(ks.baseline_genome(agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336), agx), 32768)
        ver = spf.static_prefilter(replace(g_tl, swizzle_a=gf2.CuTeSwizzle(1, 0, 4, 7, 5), origin="bad_frag"), tur, compile_spirv=False)
        self.assertEqual((ver.passed, ver.stage_failed), (False, "stage1_invariants"))

    def test_glsl_emitter_ascii_and_roundtrip_mutation(self) -> None:
        cbin = ge.find_glslc()
        self.assertTrue(cbin is not None and ge.find_spirv_val(cbin) is not None and ge.find_spirv_dis(cbin) is not None)
        rng, tur = random.Random(7), dp.get_device_profile("nvidia_turing")
        g1 = ks.baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        g3 = ks.crossover(g1, ks.mutate(g1, rng, tur, n_cols=1), rng, tur)
        self.assertEqual(g3.genome_id(), ks.KernelGenome.from_dict(g3.to_dict()).genome_id())
        with tempfile.TemporaryDirectory() as td:
            em = ge.emit_and_compile(replace(g1, k_unroll=2, use_hoist=1, block_size=64, num_rows=6), tur, out_dir=Path(td))
            self.assertTrue(em.spirv_valid and em.stats is not None, em.validation_msg)
            self.assertTrue(em.glsl_path.read_text(encoding="utf-8").isascii())

    def test_archive_dominance_and_serialization(self) -> None:
        tur = dp.get_device_profile("nvidia_turing")
        g = ks.baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        rk, arch = me.regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336), me.ConstrainedMapElitesArchive()
        self.assertTrue(arch.insert(rk, me.ArchiveEntry(g, True, "static", 150.0, 0.0, 0.0, 44, 0, 0, 0.0, 1.0, (3, 0, 2), 150.0)))
        self.assertFalse(arch.insert(rk, me.ArchiveEntry(g, False, "hardware", -1e6, 500.0, 100.0, 66, 0, 0, 1.0, 0.5, (3, 0, 2), 150.0)))
        self.assertTrue(arch.insert(rk, me.ArchiveEntry(g, True, "hardware", 420.0, 280.0, 420.0, 44, 0, 0, 1e-12, 1.0, (3, 0, 2), 150.0)))
        self.assertEqual(arch.best_entry(rk).fitness, 420.0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "arch.json"
            arch.save(p)
            self.assertEqual(me.ConstrainedMapElitesArchive.load(p).best_entry(rk).genome.genome_id(), g.genome_id())

    def test_fleet_safety_vram_and_icd_isolation(self) -> None:
        for bad in ("blocked-host", "localhost", "127.0.0.1", ""):
            with self.assertRaises(RuntimeError):
                he.assert_safe_target(bad, 1)
        he.assert_safe_target(he.REMOTE_HOST, 1)
        self.assertLess(he.estimate_vram_mib("mul_mm_cm1", "q4_K", 4096, 512, 14336), 150.0)
        self.assertLess(he.estimate_vram_mib("mul_mat_vecq", "q8_0", 4096, 1, 14336), 150.0)
        self.assertGreater(he.estimate_vram_mib("mul_mm_cm1", "f16", 4096, 512, 14336), 150.0)
        env, dev_args = he._vk_env_and_device_args(1)
        self.assertTrue("nvidia_icd.json" in env and dev_args == ["--device-match", "NVIDIA"] and len(dp.DEVICE_PROFILES) == 11)

    def test_crossover_resets_mismatched_swizzle_and_bounds(self) -> None:
        tur = dp.get_device_profile("nvidia_turing")
        pa = replace(ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336),
                     bm=32, bn=32, bk=64, wm=16, wn=16, block_size=128, swizzle_a=gf2.CuTeSwizzle(1, 4, 4, 5, 5), swizzle_b=None)
        pb, rng = replace(pa, bk=32, swizzle_a=None), random.Random(1)
        for _ in range(10):
            ch = ks.crossover(pa, pb, rng, tur)
            if ch.bk == 32 and ch.swizzle_a is not None:
                self.assertLessEqual(1 << (ch.swizzle_a.m_base + ch.swizzle_a.b_bits), ch.bk // 2)
        vb = spf.static_prefilter(replace(pa, bk=32), tur, compile_spirv=False)
        self.assertEqual((vb.passed, vb.stage_failed), (False, "stage1_invariants"))

    def test_static_prefilter_agx_non_aliased_and_b_swizzle(self) -> None:
        agx, tur = dp.get_device_profile("apple_agx_m1"), dp.get_device_profile("nvidia_turing")
        g_agx = ks.baseline_genome(agx, "mul_mm_cm1", "q8_0", 4096, 512, 14336)
        g_na = replace(g_agx, stage_alias_buf_a=0)
        self.assertEqual(spf.compute_exact_shmem_bytes(g_na, agx), 34816)
        for g_bad, prof, st in (
            (g_na, agx, "stage2_shmem"),
            (replace(g_agx, swizzle_b=gf2.CuTeSwizzle(2, 3, 2, 6, 6)), agx, "stage1_invariants"),
        ):
            v = spf.static_prefilter(g_bad, prof, compile_spirv=False)
            self.assertEqual((v.passed, v.stage_failed), (False, st))
        g_huge = replace(ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336),
                         block_size=32, bm=128, bn=128, wm=128, wn=128, f16acc=0, stage_alias_buf_a=0)
        vt = spf.static_prefilter(g_huge, tur, compile_spirv=False, require_zero_spills=True)
        self.assertTrue(not vt.passed and vt.stage_failed == "stage4_spills" and vt.est_vgprs > 255 and vt.est_spills > 0)

    def test_warp_lane_perm_gf2_glsl_equivalence(self) -> None:
        perm = gf2.WarpLanePermGF2(lane_bits=2, matrix=gf2.GF2Matrix(2, (2, 1)))
        expr = perm.to_glsl_expr("tid")
        for tid in range(4):
            self.assertEqual(eval(expr.replace("u", ""), {"tid": tid}), perm.apply(tid))
        self.assertEqual([perm.apply(t) for t in range(4)], [0, 2, 1, 3])

    def test_export_patch_multisg_and_strict_gates(self) -> None:
        tur, arch = dp.get_device_profile("nvidia_turing"), me.ConstrainedMapElitesArchive()
        for qt, n, kw, spd in (
            ("q8_0", 1, dict(block_size=128, num_rows=4, reduction="hybrid", k_unroll=1, use_hoist=0), 16.0),
            ("q4_K", 1, dict(block_size=128, num_rows=4, reduction="hybrid", k_unroll=1, use_hoist=0), 6.5),
            ("q4_K", 4, dict(block_size=64, num_rows=4, reduction="subgroup_no_shmem", k_unroll=2, use_hoist=1), 31.1),
        ):
            wg = replace(ks.baseline_genome(tur, "mul_mat_vecq", qt, 4096, n, 14336), **kw)
            add_hw_win(arch, "nvidia_turing", "mul_mat_vecq", qt, 4096, n, 14336, wg, spd, 900.0, rnd_spd=1.0)
        rk_q8 = me.regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        arch.abba_receipts[rk_q8]["map_elites_abba"]["ab_parity_ok"] = False
        self.assertIsNone(ep.select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))
        arch.abba_receipts[rk_q8]["map_elites_abba"]["ab_parity_ok"] = True
        arch.abba_receipts[rk_q8]["random_search_control"]["completed"] = False
        self.assertIsNone(ep.select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))
        arch.abba_receipts[rk_q8]["random_search_control"]["completed"] = True

        ptxt = export_and_check(self, arch, ep.export_turing_patch)
        assert_all_in(self, ptxt, ("vk_device_architecture::NVIDIA_TURING", "mmvq_spec[0] = 64u", "MMVQ_K_UNROLL", "MMVQ_ALLOW_HOIST",
                                   "GGML_TYPE_Q8_0", "GGML_TYPE_Q4_K", "gl_SubgroupInvocationID",
                                   "+    if (b_type == GGML_TYPE_Q8_1 && !ctx->device->tunables.agx_tuning_disabled &&",
                                   "+        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;"))
        self.assertGreater(ptxt.index("+        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;"), ptxt.index("dmmv_wg = DMMV_WG_SIZE_LARGE;"))

    def test_export_patch_rejects_e2e_falsified_surrogate(self) -> None:
        tur, arch = dp.get_device_profile("nvidia_turing"), me.ConstrainedMapElitesArchive()
        win_q8 = replace(ks.baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336),
                         block_size=64, num_rows=2, reduction="subgroup_no_shmem", k_unroll=1, use_hoist=0)
        rk = add_hw_win(arch, "nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336, win_q8, 17.98, 475.1, rnd_spd=10.95)
        self.assertIsNotNone(ep.select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))
        self.assertEqual(ep.record_e2e_kill_gate_feedback(arch, [{
            "regime": rk, "genome_id": win_q8.genome_id(), "passed": False, "e2e_abba_speedup_pct": -3.42,
            "stock_us": 250.16, "patched_us": 259.02, "reason": "E2E test-backend-ops KHR_coopmat speedup -3.42% < 5.0% Kill Gate",
        }]), 1)
        self.assertIsNone(ep.select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))
        arch.abba_receipts[rk]["e2e_kill_gate"]["genome_id"] = "0" * 16
        # Mismatched E2E receipt genome_id MUST fail closed (never promote with another genome's receipt).
        self.assertIsNone(ep.select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))
        arch.abba_receipts[rk]["e2e_kill_gate"]["genome_id"] = win_q8.genome_id()
        arch.abba_receipts[rk]["e2e_kill_gate"]["passed"] = True
        self.assertIsNotNone(ep.select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))

    def test_exported_production_genome_identity(self) -> None:
        tur = dp.get_device_profile("nvidia_turing")
        g = replace(ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336),
                    block_size=512, bm=128, bn=32, bk=64, wm=16, wn=16, wmiter=2, shmem_pad=8, k_loop_unroll=0, load_unroll=1, origin="mutated")
        g_exp = ep.exported_production_genome(g)
        self.assertEqual((g.genome_id(), g_exp.genome_id(), g_exp.shmem_pad, g_exp.k_loop_unroll,
                          (g_exp.bm, g_exp.bn, g_exp.bk, g_exp.wm, g_exp.wn)),
                         ("67cc2224d9b56614", "876062c2f8f6e689", 4, 1, (128, 32, 64, 16, 16)))

    def test_collect_archive_gf2_specs_includes_controls(self) -> None:
        tur, arch = dp.get_device_profile("nvidia_turing"), me.ConstrainedMapElitesArchive()
        rnd_g = replace(ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336),
                        bm=64, bn=32, bk=32, wm=32, wn=16, swizzle_a=gf2.CuTeSwizzle(1, 3, 4, 6, 4), origin="random")
        arch.abba_receipts[me.regime_key("nvidia_turing", "mul_mm_cm1", "q4_K", 4096, 32, 14336)] = {
            "random_search_control": {"best_genome": rnd_g.to_dict()},
        }
        self.assertTrue(any("rnd_mul_mm_cm1_swz_a_1_3_4_64x32" in s["name"] for s in ev_cli._collect_archive_gf2_specs(arch)))

    def test_kill_gate_vram_telemetry_fail_closed(self) -> None:
        self.assertEqual(vkg._parse_vram_telemetry("414/414 tests passed", 5427), (0, 0, -1))
        self.assertEqual(vkg._parse_vram_telemetry("__VRAM_SAMPLES__=0\n__VRAM_PEAK_MIB__=5427", 5427), (0, 0, -1))
        self.assertFalse(vkg._suite_vram_ok({"vram_samples": 0, "vram_peak_mib": 5427, "vram_peak_delta_mib": 0}))
        self.assertFalse(vkg._suite_vram_ok({"vram_samples": 10, "vram_peak_mib": 0, "vram_peak_delta_mib": -1}))
        for txt, exp, ok in (("__VRAM_SAMPLES__=42\n__VRAM_PEAK_MIB__=5519", (42, 5519, 92), True),
                             ("__VRAM_SAMPLES__=42\n__VRAM_PEAK_MIB__=5577", (42, 5577, 150), False)):
            s, pk, d = vkg._parse_vram_telemetry(txt, 5427)
            self.assertEqual((s, pk, d), exp)
            self.assertIs(vkg._suite_vram_ok({"vram_samples": s, "vram_peak_mib": pk, "vram_peak_delta_mib": d}), ok)

    def test_intel_uhd_gen9_scalar_baseline_prefilter_and_safety(self) -> None:
        intel = dp.get_device_profile("intel_uhd_gen9")
        self.assertEqual((intel.warp_size, intel.max_regs_per_thread), (32, 128))
        leg_s = ks.KernelGenome("mul_mm_scalar", "q4_K", "intel_uhd_gen9", block_size=32, warp_size=32, bm=32, bn=32, bk=32,
                                wm=32, wn=32, wmiter=2, tm=2, tn=2, tk=1, shmem_pad=1, b_row_major=0, stage_alias_buf_a=0, f16acc=1, aligned=1)
        leg_m = replace(leg_s, block_size=128, bm=64, bn=64, tm=4)
        self.assertEqual((spf.compute_exact_shmem_bytes(leg_s, intel), spf.compute_exact_shmem_bytes(leg_m, intel), ge.mul_mm_b_type(leg_m, intel)),
                         (4352, 8704, "f32"))
        for g_l, n in ((leg_s, 32), (leg_m, 64)):
            v = spf.static_prefilter(g_l, intel, 4096, n, 4096, compile_spirv=False, require_zero_spills=True)
            self.assertEqual((v.passed, v.stage_failed), (False, "stage4_spills"))

        gs, gm = ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 32, 4096), ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        self.assertEqual(((gs.bm, gs.bn, gs.bk, gs.k_loop_unroll), (gm.bm, gm.bn, gm.bk, gm.k_loop_unroll)),
                         ((128, 32, 32, 0), (128, 64, 64, 0)))
        self.assertTrue(spf.static_prefilter(gs, intel, 4096, 32, 4096, compile_spirv=False, require_zero_spills=True).passed)
        self.assertTrue(spf.static_prefilter(gm, intel, 4096, 64, 4096, compile_spirv=False, require_zero_spills=True).passed)

        low_reg = replace(_win_q4k_swz(), load_unroll=1, origin="baseline")
        low_f16 = replace(low_reg, quant_type="f16")
        with tempfile.TemporaryDirectory() as td:
            v_ok = spf.static_prefilter(low_reg, intel, 4096, 64, 4096, compile_spirv=True, require_zero_spills=True, out_dir=Path(td))
            self.assertTrue(v_ok.passed and v_ok.emitted is not None and v_ok.emitted.spirv_valid and v_ok.est_vgprs <= 128, v_ok.reason)
            self.assertTrue(spf.static_prefilter(low_f16, intel, 4096, 64, 4096, compile_spirv=True, require_zero_spills=True, out_dir=Path(td)).passed)
        for bad_g in (replace(low_reg, tm=3), replace(low_f16, bk=64)):
            self.assertEqual(spf.static_prefilter(bad_g, intel, compile_spirv=False).stage_failed, "stage1_invariants")
        self.assertTrue("Vulkan1" in he._ps_conflict_filter(0) and "Vulkan0" in he._ps_conflict_filter(1))
        env0, args0 = he._vk_env_and_device_args(0)
        self.assertTrue("intel_icd.json" in env0 and args0 == ["--device-match", "Intel"])

    def test_intel_uhd_gen9_sg_slm_ai_export_and_anv_prof_parsing(self) -> None:
        intel = dp.get_device_profile("intel_uhd_gen9")
        bal = ks.KernelGenome("mul_mm_scalar", "q4_K", "intel_uhd_gen9", block_size=256, warp_size=32, bm=128, bn=64, bk=64,
                              wm=16, wn=64, wmiter=1, tm=4, tn=4, tk=1, shmem_pad=1, b_row_major=0, stage_alias_buf_a=0,
                              f16acc=1, aligned=1, k_loop_unroll=0, load_unroll=1)
        v_bal = spf.static_prefilter(bal, intel, 4096, 64, 4096, compile_spirv=False)
        v_sm = spf.static_prefilter(replace(bal, warp_size=16, wm=64, wn=8), intel, 4096, 64, 4096, compile_spirv=False)
        v_sn = spf.static_prefilter(replace(bal, warp_size=16, wm=8, wn=64), intel, 4096, 64, 4096, compile_spirv=False)
        self.assertTrue(v_bal.passed and v_sm.passed and v_sn.passed and v_bal.static_score > v_sm.static_score and v_bal.static_score > v_sn.static_score)

        proj = ep.exported_production_genome(replace(bal, shmem_pad=4, load_unroll=0, b_row_major=1, stage_alias_buf_a=1,
                                                     swizzle_a=gf2.CuTeSwizzle(3, 0, 1, 7, 5)))
        self.assertEqual((proj.shmem_pad, proj.load_unroll, proj.b_row_major, proj.stage_alias_buf_a, proj.k_loop_unroll,
                          proj.swizzle_a, proj.swizzle_b), (1, 1, 0, 0, 0, None, None))

        bal_alt = replace(bal, wm=32, wn=32, tn=2)
        small_alt = replace(bal_alt, block_size=128, warp_size=16, bn=32, bk=32, wn=16, wmiter=2, tm=2)
        self.assertTrue(spf.static_prefilter(bal_alt, intel, 4096, 64, 4096, compile_spirv=False).passed)
        self.assertTrue(spf.static_prefilter(small_alt, intel, 4096, 32, 4096, compile_spirv=False).passed)

        arch = me.ConstrainedMapElitesArchive()
        for q, n, wg, spd in (("q4_K", 64, bal_alt, 92.85), ("q4_K", 32, small_alt, 134.08),
                              ("f16", 64, replace(bal_alt, quant_type="f16", bk=32), 83.39)):
            add_hw_win(arch, "intel_uhd_gen9", "mul_mm_scalar", q, 4096, n, 4096, wg, spd, 200.0, rnd_spd=10.0,
                       extra_receipt={"baseline": {"genome": ks.baseline_genome(intel, "mul_mm_scalar", q, 4096, n, 4096).to_dict()}})
        wmap = ep.get_verified_intel_gen9_winners(arch)
        self.assertEqual(set(wmap.keys()), {"mm_m_q4k", "mm_s_q4k", "mm_m_f16"})

        base_arch = me.ConstrainedMapElitesArchive()
        add_hw_win(base_arch, "intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096,
                   ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096), 25.0, rnd_spd=10.0)
        self.assertIsNone(ep.select_intel_gen9_winner(base_arch, "mul_mm_scalar", "q4_K", 4096, 64, 4096))

        guard = "device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled"
        ptxt = export_and_check(self, arch, ep.export_intel_gen9_patch)
        self.assertTrue(guard in ptxt and "s_align          = 32;" in ptxt and "+            // Small tile (ABBA +134.08% on Intel UHD 630):" in ptxt)
        live_cpp, live_mm = VK_CPP_PATH.read_text(encoding="utf-8"), (SHADERS_DIR / "mul_mm.comp").read_text(encoding="utf-8")
        self.assertTrue(live_cpp.count(guard) == 3 and "ggml_vk_agx_bk64_safe(key.type_a)" in live_cpp
                        and "ROLL_SCALAR_K" in live_cpp and "ROLL_SCALAR_K" in live_mm)

        unpatched_cpp = (
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support) {\n        }\n"
            "    auto const &ggml_vk_mul_mm_spec = [&device, agx_pad0_sp](std::vector<uint32_t> spec, bool aligned) {\n"
            "        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n"
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n"
            "            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {\n"
            "            spec.push_back(0u);  // constantID=12: SHMEM_STRIDE_PAD = 0\n"
            "            spec.push_back(1u);  // constantID=13: APPLY_SLM_A_RESHAPE = true\n"
            "        } else if (agx_pad0_sp) {\n            spec.push_back(0u);\n            spec.push_back(0u);\n        }\n"
            "        return spec;\n    };\n\n"
            "    auto const &ggml_vk_mul_mm_spec_quant = [&device, agx_pad0_sp](std::vector<uint32_t> spec, bool aligned, uint32_t type) {\n"
            "        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n"
            "        spec.push_back(type);               // constantID=12: MmTypeA\n"
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n"
            "            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {\n"
            "            spec.push_back(0u);  // constantID=13: SHMEM_STRIDE_PAD = 0\n"
            "            spec.push_back(1u);  // constantID=14: APPLY_SLM_A_RESHAPE = true\n"
            "        } else if (agx_pad0_sp) {\n            spec.push_back(0u);\n            spec.push_back(0u);\n        }\n"
            "        return spec;\n    };\n"
            "            if (device->coopmat_support && ggml_vk_is_apple_agx_tuned(device->driver_id) &&\n"
            "                tc.warptile.size() > 3 && tc.warptile[3] == 64) {\n            }\n"
        )
        p_cpp = ep._patch_intel_ggml_vulkan_cpp(unpatched_cpp, wmap)
        self.assertTrue(p_cpp.count(guard) == 3 and "ggml_vk_agx_bk64_safe(key.type_a)" in p_cpp and "ROLL_SCALAR_K" in p_cpp)
        unpatched_mm = (
            "#else\nconst uint SHMEM_STRIDE_PAD = 1;\nconst bool APPLY_SLM_A_RESHAPE = false;\n#endif\n"
            "        [[unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {\n            // Load from shared into cache\n"
            "            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {\n                [[unroll]] for (uint j = 0; j < TM; j++) {\n"
            "                #if defined(DATA_A_F32) || defined(DATA_A_F16)\n"
            "                    cache_a[wsir * TM + j].xy = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i    ];\n"
            "                    cache_a[wsir * TM + j].zw = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i + 1];\n"
            "                #else\n"
            "                    cache_a[wsir * TM + j] = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + i];\n"
            "                #endif\n                }\n            }\n\n"
            "            [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {\n                [[unroll]] for (uint cc = 0; cc < TN; cc++) {\n"
            "                #if defined(DATA_A_F32) || defined(DATA_A_F16)\n"
            "                    cache_b.xy = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i    ];\n"
            "                    cache_b.zw = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i + 1];\n"
            "                #else\n"
            "                    cache_b = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + i];\n"
            "                #endif\n\n"
            "                    [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {\n                        [[unroll]] for (uint cr = 0; cr < TM / 2; cr++) {\n"
            "                            // [WNITER][TN][WMITER][TM / 2] -> [wsic][cc][wsir][cr]\n"
            "                            const uint sums_idx = (wsic * TN + cc) * WMITER * (TM / 2) + wsir * (TM / 2) + cr;\n"
            "                            sums[sums_idx] = dot_product_v2(cache_a[wsir * TM + 2 * cr], cache_a[wsir * TM + 2 * cr + 1], cache_b, sums[sums_idx]);\n"
            "                        }\n                    }\n                }\n            }\n\n        }\n"
        )
        p_mm = ep._patch_mul_mm_comp_intel(unpatched_mm, wmap)
        self.assertTrue("layout(constant_id = 14) const bool ROLL_SCALAR_K = false;" in p_mm and "if (ROLL_SCALAR_K) {" in p_mm)

        with tempfile.TemporaryDirectory() as td:
            fr = Path(td)
            si = fr / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl"
            to = fr / "tests/test-backend-ops.cpp"
            pf = fr / "cand.patch"
            si.parent.mkdir(parents=True)
            to.parent.mkdir(parents=True)
            si.write_text("uint a_idx(uint m) { return m; }\n", encoding="utf-8")
            to.write_text("// test-backend-ops\n", encoding="utf-8")
            pf.write_text("diff --git a/x b/x\n", encoding="utf-8")
            p0 = vkg._build_provenance_sha256(pf, repo_root=fr)
            si.write_text("uint a_idx(uint m) { return m ^ 1u; }\n", encoding="utf-8")
            p1 = vkg._build_provenance_sha256(pf, repo_root=fr)
            pf.write_text("diff --git a/x b/x\n+1\n", encoding="utf-8")
            self.assertTrue(p0 != p1 and p1 != vkg._build_provenance_sha256(pf, repo_root=fr))

        parsed = vkg._parse_perf_and_prof(
            "ggml_vulkan: pipeline stats for matmul_quant_f32_f16acc_aligned_1:\n  Shader 0:\n"
            "    Workgroup Memory Size: 25344\n    Scratch Memory Size: 2048\n    Max live registers: 179\n"
            "    Spill Count: 75\n    Fill Count: 159\n    Max dispatch width: 8\n"
            "  512073.25 us/run - 600800.00 GFLOP/run - 117.30 GFLOPS\n"
        )
        self.assertAlmostEqual(parsed["us"], 512073.25, places=2)
        self.assertAlmostEqual(parsed["gflops"], 117.30, places=2)
        self.assertEqual(len(parsed["pipelines"]), 1)
        p0d = parsed["pipelines"][0]
        self.assertEqual((p0d["pipeline"], p0d["reg_count"], p0d["shmem_bytes"], p0d["stack_bytes"],
                          p0d["spill_count"], p0d["fill_count"], p0d["dispatch_width"]),
                         ("matmul_quant_f32_f16acc_aligned_1", 179, 25344, 2048, 75, 159, 8))

    def test_mutation_observability_and_cache_provenance(self) -> None:
        tur, intel = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("intel_uhd_gen9")
        sha_of = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            out_d = Path(td)
            q8_b = ks.baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
            q8_h = replace(q8_b, use_hoist=1, origin="mutated")
            sh0, sh1 = ge.emit_glsl_source(q8_b, tur)[0], ge.emit_glsl_source(q8_h, tur)[0]
            self.assertTrue(sh0 != sh1 and "#define MMVQ_USE_HOIST 1" in sh1 and "#define MMVQ_USE_HOIST 0" not in sh1
                            and sh1.count("#define MMVQ_USE_HOIST ") == 1)
            eh0, eh1 = ge.emit_and_compile(q8_b, tur, out_dir=out_d), ge.emit_and_compile(q8_h, tur, out_dir=out_d)
            self.assertTrue(eh0.spirv_valid and eh1.spirv_valid and sha_of(eh0.spv_path) != sha_of(eh1.spv_path))

            sc_b = replace(ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096), k_loop_unroll=1, load_unroll=1, origin="mutated")
            sc_nl = replace(sc_b, load_unroll=0)
            sl1, sl0 = ge.emit_glsl_source(sc_b, intel)[0], ge.emit_glsl_source(sc_nl, intel)[0]
            self.assertTrue(sl1 != sl0 and sl0.count("[[unroll]] for (uint l = 0; l < BN; l += loadstride_b)") == 0
                            and sl0.count("[[dont_unroll]] for (uint l = 0; l < BN; l += loadstride_b)") == 4)
            el1, el0 = ge.emit_and_compile(sc_b, intel, out_dir=out_d), ge.emit_and_compile(sc_nl, intel, out_dir=out_d)
            self.assertTrue(el1.spirv_valid and el0.spirv_valid and sha_of(el1.spv_path) != sha_of(el0.spv_path))

            swz_b = replace(sc_b, bm=64, bn=64, bk=32, wm=16, wn=32, wmiter=1, tm=4, tn=2, shmem_pad=0,
                            swizzle_a=gf2.CuTeSwizzle(3, 0, 1, 6, 4), swizzle_b=gf2.CuTeSwizzle(3, 0, 1, 6, 4))
            src_swz = ge.emit_glsl_source(swz_b, intel)[0]
            assert_none_in(self, src_swz, (
                "cache_a[wsir * TM + j] = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + i];",
                "cache_b = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + i];",
                "cache_a[wsir * TM + j].xy = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i",
                "cache_b.xy = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i"))
            ens = ge.emit_and_compile(replace(swz_b, swizzle_a=None, swizzle_b=None), intel, out_dir=out_d)
            esw = ge.emit_and_compile(swz_b, intel, out_dir=out_d)
            self.assertTrue(ens.spirv_valid and esw.spirv_valid and sha_of(ens.spv_path) != sha_of(esw.spv_path))

            ret = replace(sc_b, use_uvec4_q4k_a=1)
            self.assertFalse(spf.static_prefilter(ret, intel, compile_spirv=False).passed)
            with self.assertRaises(ValueError):
                ge.emit_glsl_source(ret, intel)

            inc_d = out_d / "shaders"
            inc_d.mkdir(parents=True)
            (inc_d / "helper_a.glsl").write_text('#include "helper_b.glsl"\n', encoding="utf-8")
            (inc_d / "helper_b.glsl").write_text("const uint INC_VAL = 1u;\n", encoding="utf-8")
            main_s = ('#version 450\nlayout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n#include "helper_a.glsl"\n'
                      'layout(std430, binding = 0) buffer Out { uint out_v[]; };\nvoid main() { out_v[0] = INC_VAL; }\n')
            (inc_d / "mul_mat_vec.comp").write_text(main_s, encoding="utf-8")
            toy_g = replace(ks.baseline_genome(intel, "mul_mat_vec_fp", "f32", 128, 1, 128))
            h0 = ge.compute_transitive_includes_sha256(main_s, include_dir=inc_d)
            ei1 = ge.emit_and_compile(toy_g, intel, out_dir=out_d / "c1", include_dir=inc_d)
            (inc_d / "helper_b.glsl").write_text("const uint INC_VAL = 2u;\n", encoding="utf-8")
            h1 = ge.compute_transitive_includes_sha256(main_s, include_dir=inc_d)
            ei2 = ge.emit_and_compile(toy_g, intel, out_dir=out_d / "c1", include_dir=inc_d)
            self.assertTrue(h0 != h1 and ei1.spirv_valid and ei2.spirv_valid and ei1.spv_path != ei2.spv_path
                            and sha_of(ei1.spv_path) != sha_of(ei2.spv_path))

            ev_m = he.parse_eval_result_json({"parity_ok": True, "nmse": 0.0, "max_abs": 0.0, "max_rel": 0.0, "nan_inf": 0,
                                              "shmem_bytes": 1024, "median_us": 100.0, "gflops": 100.0, "samples_us": [100.0]}, 10.0)
            self.assertEqual((ev_m.reg_count, ev_m.spill_count, ev_m.stack_bytes, ev_m.dispatch_width), (None, None, None, None))
            ab_m = he.parse_abba_result_json({
                "ab_parity_ok": True, "max_ab_diff": 0.0, "speedup_pct": 12.0, "samples_a_us": [112.0], "samples_b_us": [100.0],
                "a": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 112.0, "gflops": 90.0},
                "b": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 100.0, "gflops": 100.0},
            }, 10.0)
            self.assertEqual((ab_m.a_reg_count, ab_m.b_reg_count, ab_m.a_spill_count, ab_m.b_spill_count, ab_m.a_stack_bytes, ab_m.b_dispatch_width),
                             (None, None, None, None, None, None))
            with self.assertRaises(ValueError):
                he.parse_eval_result_json({"parity_ok": True, "nmse": 0.0, "max_abs": 0.0, "max_rel": 0.0, "nan_inf": 0,
                                           "shmem_bytes": 1024, "median_us": 100.0, "gflops": 100.0, "samples_us": [100.0], "spill_count": False}, 10.0)

    def test_p1_p2_export_cache_include_and_counter_regressions(self) -> None:
        tur, intel = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("intel_uhd_gen9")
        vk_src = VK_RUNNER_CPP.read_text(encoding="utf-8")
        assert_all_in(self, vk_src, ("has_reg_count", "has_spill_count", "has_stack_bytes", "has_dispatch_width", "opt_u32_json"))
        if shutil.which("g++"):
            self.assertEqual(subprocess.run([shutil.which("g++"), "-std=c++17", "-fsyntax-only", str(VK_RUNNER_CPP)],
                                            capture_output=True, text=True, check=False).returncode, 0)

        g_big = ks.baseline_genome(tur, "mul_mm_cm1", "f16", 4096, 512, 14336)
        em_stub = ge.emit_and_compile(replace(ks.baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336), k_unroll=2))
        oev = he.run_remote_eval(g_big, em_stub, 4096, 512, 14336, max_vram_mib=10.0)
        oab = he.run_remote_abba(g_big, em_stub, g_big, em_stub, 4096, 512, 14336, max_vram_mib=10.0)
        self.assertEqual((oev.ok, oev.reg_count, oev.stack_bytes, oab.ok, oab.a_reg_count, oab.b_reg_count),
                         (False, None, None, False, None, None))

        for pname, sel, op, qt, ncol, kdim in (("intel_uhd_gen9", ep.select_intel_gen9_winner, "mul_mm_scalar", "q4_K", 64, 4096),
                                               ("nvidia_turing", ep.select_turing_winner, "mul_mat_vecq", "q8_0", 1, 14336)):
            prof = dp.get_device_profile(pname)
            bg = ks.baseline_genome(prof, op, qt, 4096, ncol, kdim)
            wg = (replace(bg, k_loop_unroll=1, bm=64, wm=16, wn=32, tm=4, tn=2, bk=32, origin="mutated")
                  if op == "mul_mm_scalar" else replace(bg, num_rows=4, origin="mutated"))
            for spd, lo, hi, rnd in ((float("nan"), 10.0, 12.0, 1.0), (float("inf"), 10.0, 12.0, 1.0), (True, 10.0, 12.0, 1.0),
                                     (20.0, float("nan"), 21.0, 1.0), (20.0, 19.0, float("inf"), 1.0),
                                     (20.0, 22.0, 18.0, 1.0), (20.0, 19.0, 21.0, float("nan"))):
                a = me.ConstrainedMapElitesArchive()
                rk = add_hw_win(a, pname, op, qt, 4096, ncol, kdim, wg, 20.0, 300.0, rnd_spd=rnd)
                a.abba_receipts[rk]["map_elites_abba"].update(speedup_pct=spd, ci95_low_pct=lo, ci95_high_pct=hi)
                self.assertIsNone(sel(a, op, qt, 4096, ncol, kdim))

        swz_win = _win_q4k_swz()
        arch_i = me.ConstrainedMapElitesArchive()
        rk_i = add_hw_win(arch_i, "intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096, swz_win, 25.0, 240.0, rnd_spd=5.0)
        glslc_bin = ge.find_glslc()
        sval_bin = ge.find_spirv_val(glslc_bin)
        with tempfile.TemporaryDirectory() as td:
            ptxt = export_and_check(self, arch_i, ep.export_intel_gen9_patch)
            assert_none_in(self, ptxt, ("-            s_warptile", "-            m_warptile       ="))
            assert_all_in(self, ptxt, ("m_warptile_mmq   = { 256, 64, 64, 32, 16, 32, 1, 4, 2, 1, 32 };", "mul_mm.comp", "mul_mm_funcs.glsl",
                                       "[[dont_unroll]] for (uint l = 0; l < BN; l += loadstride_b)", "const uint SHMEM_STRIDE_PAD = 0u;", "const uint skp ="))
            p_cpp = ep._patch_intel_ggml_vulkan_cpp(VK_CPP_PATH.read_text(encoding="utf-8"), {"mm_m_q4k": (swz_win, 25.0, 5.0, rk_i)})
            self.assertTrue("s_warptile       = { 128, 128, 32, 32, 16, 32, 1, 4, 2, 1, 16 };" in p_cpp
                            and "m_warptile       = { 256, 128, 64, 32, 16, 64, 1, 4, 4, 1, 32 };" in p_cpp)
            if glslc_bin and sval_bin:
                sh_d = Path(td) / "patched_intel_shaders"
                shutil.copytree(SHADERS_DIR, sh_d)
                wm = {"mm_m_q4k": (swz_win, 25.0, 5.0, rk_i)}
                (sh_d / "mul_mm.comp").write_text(ep._patch_mul_mm_comp_intel((SHADERS_DIR / "mul_mm.comp").read_text(encoding="utf-8"), wm), encoding="utf-8")
                (sh_d / "mul_mm_funcs.glsl").write_text(ep._patch_mul_mm_funcs_intel((SHADERS_DIR / "mul_mm_funcs.glsl").read_text(encoding="utf-8"), wm), encoding="utf-8")
                spv_i = Path(td) / "intel_swz.spv"
                self.assertEqual(_run_glslc(glslc_bin, [
                    "-O", "-I", str(sh_d), "-DFLOAT16=1", "-DACC_TYPE=float16_t", "-DACC_TYPEV2=f16vec2", "-DACC_TYPE_VEC4=f16vec4",
                    "-DACC_TYPE_MAX=float16_t(65504.0)", "-DACC_F16=1", "-DFLOAT_TYPE=float16_t", "-DFLOAT_TYPEV2=f16vec2",
                    "-DFLOAT_TYPEV4=f16vec4", "-DFLOAT_TYPEV8=f16mat2x4", "-DLOAD_VEC_B=8", "-DB_TYPE=mat2x4",
                    "-DB_TYPE_SCALAR=float", "-DB_TYPEV4=vec4", "-DD_TYPE=float", "-DMULMAT_QUANT=1",
                    str(sh_d / "mul_mm.comp"), "-o", str(spv_i),
                ]).returncode, 0)
                self.assertEqual(subprocess.run([sval_bin, "--target-env", "vulkan1.2", str(spv_i)], capture_output=True, text=True, check=False).returncode, 0)

        for ku in (2, 4):
            wg_h = replace(ks.baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336),
                           block_size=64, num_rows=4, reduction="subgroup_no_shmem", k_unroll=ku, use_hoist=1)
            at = me.ConstrainedMapElitesArchive()
            rk_t = add_hw_win(at, "nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336, wg_h, 18.0, 450.0, rnd_spd=5.0)
            with tempfile.TemporaryDirectory() as td:
                atp, ptp = Path(td) / "turing_hoist.json", Path(td) / "turing_hoist.patch"
                at.save(atp)
                ep.export_turing_patch(archive_path=atp, out_patch=ptp)
                ttxt = ptp.read_text(encoding="utf-8")
                self.assertTrue("MMVQ_Q8_HOIST" in ttxt and "!defined(DATA_A_Q8_0)" in ttxt and git_apply_check(ptp).returncode == 0)
                if glslc_bin:
                    mvp = Path(td) / "mul_mat_vecq.comp"
                    mvp.write_text(ep._patch_mul_mat_vecq_comp((SHADERS_DIR / "mul_mat_vecq.comp").read_text(encoding="utf-8"),
                                                               {"mv_q8": (wg_h, 18.0, 5.0, rk_t)}), encoding="utf-8")
                    base_f = ["-I", str(SHADERS_DIR), "-DDATA_A_Q8_0=1", "-DD_TYPE=float", "-DFLOAT_TYPE=float",
                              "-DFLOAT_TYPEV2=vec2", "-DACC_TYPE=float", "-DUSE_SUBGROUP_ADD_NO_SHMEM=1", str(mvp)]
                    pre = _run_glslc(glslc_bin, ["-E", *base_f])
                    self.assertTrue(pre.returncode == 0 and pre.stdout.count("a_tiles") > 0)
                    spv_t = Path(td) / "turing_q8_hoist.spv"
                    self.assertEqual(_run_glslc(glslc_bin, ["-O", *base_f, "-o", str(spv_t)]).returncode, 0)
                    if sval_bin:
                        self.assertEqual(subprocess.run([sval_bin, "--target-env", "vulkan1.2", str(spv_t)], capture_output=True, text=True, check=False).returncode, 0)

        with tempfile.TemporaryDirectory() as td:
            inc_d = Path(td) / "shaders"
            (inc_d / "sub").mkdir(parents=True)
            (inc_d / "b.glsl").write_text("const uint INC_VAL = 1u;\n", encoding="utf-8")
            (inc_d / "sub/a.glsl").write_text('#include "b.glsl"\n', encoding="utf-8")
            ms = ('#version 450\nlayout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n#include "sub/a.glsl"\n'
                  'layout(std430, binding = 0) buffer Out { uint out_v[]; };\nvoid main() { out_v[0] = INC_VAL; }\n')
            (inc_d / "mul_mat_vec.comp").write_text(ms, encoding="utf-8")
            h0, toy_g = ge.compute_transitive_includes_sha256(ms, include_dir=inc_d), ks.baseline_genome(intel, "mul_mat_vec_fp", "f32", 128, 1, 128)
            eb = ge.emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_d)
            (inc_d / "sub/b.glsl").write_text("const uint INC_VAL = 2u;\n", encoding="utf-8")
            h1 = ge.compute_transitive_includes_sha256(ms, include_dir=inc_d)
            ea = ge.emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_d)
            self.assertNotEqual(h0, h1)
            if glslc_bin:
                self.assertTrue(eb.spirv_valid and ea.spirv_valid and eb.spv_sha256 != ea.spv_sha256)
                for bad_b, clear_c in ((b"\x03\x02\x23\x07\x00\x00\x00\x00", False), (eb.spv_path.read_bytes(), False),
                                       (b"\x03\x02\x23\x07\x00\x00\x00\x00", True), (b"\x03\x02\x23\x07\x00\x00\x01\x00" + b"\x00" * 24, True)):
                    em_r = ge.emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_d)
                    self.assertTrue(em_r.spirv_valid and hashlib.sha256(em_r.spv_path.read_bytes()).hexdigest() == ea.spv_sha256)
                    if clear_c:
                        ge._SPIRV_VAL_CACHE.clear()
                    em_r.spv_path.write_bytes(bad_b)
                    ec = ge.emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_d)
                    self.assertTrue(not ec.spirv_valid and "ERR_CORRUPT_CACHED_SPIRV" in ec.validation_msg and not ec.spv_path.exists())

    def test_astra_pass2_p1_regressions(self) -> None:
        tur, intel = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("intel_uhd_gen9")
        vk_src = VK_RUNNER_CPP.read_text(encoding="utf-8")
        assert_all_in(self, vk_src, ("has_shmem_bytes", "has_local_mem_bytes", "has_binary_size",
                                     "opt_u32_json(pipe_a.has_shmem_bytes, pipe_a.shmem_bytes)",
                                     "opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes)",
                                     "opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size)",
                                     "opt_u32_json(pipe_b.has_shmem_bytes, pipe_b.shmem_bytes)"))
        gxx = shutil.which("g++")
        if gxx:
            with tempfile.TemporaryDirectory() as td:
                pc, pb = Path(td) / "probe_bp.cpp", Path(td) / "probe_bp"
                pc.write_text(
                    "#include <cstdint>\n#include <iostream>\n#include <string>\n" + _extract_bp_struct(vk_src) +
                    "\nint main() {\n  BuiltPipeline pipe_a;\n"
                    '  auto opt_u32_json = [](bool p, uint64_t v) -> std::string { return p ? std::to_string(v) : "null"; };\n'
                    '  std::cout << "{\\"shmem_bytes\\":" << opt_u32_json(pipe_a.has_shmem_bytes, pipe_a.shmem_bytes)'
                    ' << ",\\"local_mem_bytes\\":" << opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes)'
                    ' << ",\\"binary_size\\":" << opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size) << "}\\n";\n}\n',
                    encoding="utf-8",
                )
                self.assertEqual(compile_cpp(pc, pb, link_dl=False, cxx=gxx).returncode, 0)
                bpj = json.loads(subprocess.run([str(pb)], capture_output=True, text=True, check=True).stdout.strip())
                self.assertEqual((bpj["shmem_bytes"], bpj["local_mem_bytes"], bpj["binary_size"]), (None, None, None))

        ev_n = he.parse_eval_result_json({"parity_ok": True, "nmse": 0.0, "max_abs": 0.0, "max_rel": 0.0, "nan_inf": 0,
                                          "shmem_bytes": None, "local_mem_bytes": None, "binary_size": None,
                                          "median_us": 100.0, "gflops": 100.0, "samples_us": [100.0]}, 10.0)
        ab_n = he.parse_abba_result_json({"ab_parity_ok": True, "max_ab_diff": 0.0, "speedup_pct": 10.0,
                                          "samples_a_us": [110.0], "samples_b_us": [100.0],
                                          "a": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": None, "median_us": 110.0, "gflops": 90.0},
                                          "b": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": None, "median_us": 100.0, "gflops": 100.0}}, 10.0)
        self.assertEqual((ev_n.shmem_bytes, ev_n.local_mem_bytes, ev_n.binary_size, ab_n.a_shmem_bytes, ab_n.b_shmem_bytes), (None,) * 5)

        g_big = ks.baseline_genome(tur, "mul_mm_cm1", "f16", 4096, 512, 14336)
        em_st = ge.emit_and_compile(replace(ks.baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336), k_unroll=2))
        oev = he.run_remote_eval(g_big, em_st, 4096, 512, 14336, max_vram_mib=10.0)
        oab = he.run_remote_abba(g_big, em_st, g_big, em_st, 4096, 512, 14336, max_vram_mib=10.0)
        self.assertEqual((oev.shmem_bytes, oev.local_mem_bytes, oev.binary_size, oab.a_shmem_bytes, oab.b_shmem_bytes), (None,) * 5)

        win_q4k = _win_q4k_swz()
        rk_i = me.regime_key("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096)

        def _valid_hw() -> me.ConstrainedMapElitesArchive:
            a = me.ConstrainedMapElitesArchive()
            add_hw_win(a, "intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096, win_q4k, 25.0, 240.0,
                       budget=16, rnd_spd=5.0, eval_source="remote_ssh:gpu-worker:gpu0", reg_count=88, shmem_bytes=4096, stack_bytes=None)
            return a

        self.assertIsNotNone(ep.select_intel_gen9_winner(_valid_hw(), "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))
        for mutate in (
            lambda a: a.abba_receipts[rk_i].pop("eval_kind"),
            lambda a: a.abba_receipts[rk_i].__setitem__("eval_kind", "replay"),
            lambda a: a.regimes.clear(),
            lambda a: a.regimes.__setitem__(rk_i, {}),
            *[lambda a, s=s: a.abba_receipts[rk_i].pop("eval_source", None) if s is None else a.abba_receipts[rk_i].__setitem__("eval_source", s)
              for s in ("unit_test_replay", "self_test_replay", "replay", "hardware:unit_test_replay", "", None)],
            *[lambda a, r=r: a.abba_receipts[rk_i].__setitem__("random_search_control", r) for r in (
                {"completed": True}, {"completed": True, "abba_vs_baseline": {}}, {"completed": True, "abba_vs_baseline": None},
                {"completed": True, "evals_used": 16}, {"completed": True, "evals_used": 0, "abba_vs_baseline": {"speedup_pct": 5.0}},
                {"completed": True, "budget": False, "abba_vs_baseline": {"speedup_pct": 5.0}},
            )],
        ):
            a = _valid_hw()
            mutate(a)
            self.assertIsNone(ep.select_intel_gen9_winner(a, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        win_f16 = replace(ks.baseline_genome(intel, "mul_mm_scalar", "f16", 4096, 64, 4096),
                          block_size=256, warp_size=32, bm=128, bn=64, bk=32, wm=16, wn=64, wmiter=1, tm=4, tn=4,
                          k_loop_unroll=1, load_unroll=1, shmem_pad=1, origin="seeded")
        live_cpp = VK_CPP_PATH.read_text(encoding="utf-8")
        rk_f16 = me.regime_key("intel_uhd_gen9", "mul_mm_scalar", "f16", 4096, 64, 4096)
        pc_unr = ep._patch_intel_ggml_vulkan_cpp(live_cpp, {"mm_m_q4k": (win_q4k, 25.0, 5.0, rk_i), "mm_m_f16": (win_f16, 20.0, 5.0, rk_f16)})
        self.assertIn("spec[14] = 0u;  // constantID=14: ROLL_SCALAR_K = false", pc_unr)
        self.assertIn("spec.push_back(0u);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K = false", pc_unr)
        for bad_tok in ("} else if (intel_roll_scalar_k) {\n            if (spec.size() <= 14) spec.resize(15, 0u);\n            spec[14] = 1u;  // constantID=14: ROLL_SCALAR_K = true",
                        "} else if (intel_roll_scalar_k ||", "intel_roll_scalar_k ? 1u : 0u"):
            self.assertNotIn(bad_tok, pc_unr)
        pc_mix = ep._patch_intel_ggml_vulkan_cpp(live_cpp, {"mm_m_q4k": (replace(win_q4k, k_loop_unroll=0), 25.0, 5.0, rk_i), "mm_m_f16": (win_f16, 20.0, 5.0, rk_f16)})
        self.assertTrue("spec[14] = 0u;  // constantID=14: ROLL_SCALAR_K = false" in pc_mix and "spec.push_back(intel_roll_scalar_k ? 1u : 0u);" in pc_mix)

        with tempfile.TemporaryDirectory() as td:
            ap, pp = Path(td) / "hw_arch.json", Path(td) / "hw_intel.patch"
            _valid_hw().save(ap)
            ep.export_intel_gen9_patch(archive_path=ap, out_patch=pp, require_hardware=True)
            ptxt = pp.read_text(encoding="utf-8")
            self.assertTrue("spec[14] = 0u;  // constantID=14: ROLL_SCALAR_K = false" in ptxt
                            and "spec.push_back(0u);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K = false" in ptxt
                            and git_apply_check(pp).returncode == 0)
            glslc_bin = ge.find_glslc()
            sval_bin = ge.find_spirv_val(glslc_bin)
            if glslc_bin:
                sh_d = Path(td) / "sh_p1_8"
                shutil.copytree(SHADERS_DIR, sh_d)
                wm = {"mm_m_q4k": (win_q4k, 25.0, 5.0, rk_i)}
                (sh_d / "mul_mm.comp").write_text(ep._patch_mul_mm_comp_intel((SHADERS_DIR / "mul_mm.comp").read_text(encoding="utf-8"), wm), encoding="utf-8")
                (sh_d / "mul_mm_funcs.glsl").write_text(ep._patch_mul_mm_funcs_intel((SHADERS_DIR / "mul_mm_funcs.glsl").read_text(encoding="utf-8"), wm), encoding="utf-8")
                f16_f = [f"-D{d}" for d in ge._build_mul_mm_defines(win_f16, intel)[0]]
                pp_n = lambda inc: [ln for ln in _run_glslc(glslc_bin, ["-E", "-I", str(inc), *f16_f, str(inc / "mul_mm.comp")]).stdout.splitlines()
                                    if ln.strip() and not ln.lstrip().startswith("#")]
                orig_pp, pat_pp = pp_n(SHADERS_DIR), pp_n(sh_d)
                self.assertEqual(orig_pp, pat_pp)
                pat_txt = "\n".join(pat_pp)
                self.assertTrue("^" not in pat_txt and "const uint SHMEM_STRIDE_PAD = 1;" in pat_txt and pat_txt.count("[[dont_unroll]] for (uint l = 0;") == 0)
                q4k_pp = _run_glslc(glslc_bin, ["-E", "-I", str(sh_d), *[f"-D{d}" for d in ge._build_mul_mm_defines(win_q4k, intel)[0]], str(sh_d / "mul_mm.comp")])
                self.assertTrue(q4k_pp.returncode == 0 and "const uint SHMEM_STRIDE_PAD = 0u;" in q4k_pp.stdout
                                and "[[dont_unroll]] for (uint l = 0;" in q4k_pp.stdout and "^" in q4k_pp.stdout)
                if sval_bin:
                    fspv = Path(td) / "f16_unmodified.spv"
                    self.assertEqual(_run_glslc(glslc_bin, ["-O", "-I", str(sh_d), *f16_f, str(sh_d / "mul_mm.comp"), "-o", str(fspv)]).returncode, 0)
                    self.assertEqual(subprocess.run([sval_bin, "--target-env", "vulkan1.2", str(fspv)], capture_output=True, text=True, check=False).returncode, 0)

    def test_astra_pass3_p1_regressions(self) -> None:
        intel = dp.get_device_profile("intel_uhd_gen9")
        glslc_bin = ge.find_glslc()
        sval_bin = ge.find_spirv_val(glslc_bin)
        if glslc_bin and sval_bin:
            q4k_c = replace(ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096),
                            block_size=256, warp_size=32, bm=128, bn=64, bk=32, wm=16, wn=64, wmiter=1, tm=4, tn=4, k_loop_unroll=0, origin="seeded")
            with tempfile.TemporaryDirectory() as td:
                cd = Path(td) / "spv_cache"
                ge._SPIRV_VAL_CACHE.clear()
                em_ok = ge.emit_and_compile(q4k_c, intel, out_dir=cd)
                self.assertTrue(em_ok.spirv_valid and ge._spv_sidecar_path(em_ok.spv_path).is_file(), em_ok.validation_msg)
                orig = em_ok.spv_path.read_bytes()

                # (a) flip OpConstant literal (still valid SPIR-V)
                tamp = patch_spv_opconst(orig)
                self.assertNotEqual(tamp, orig)
                em_ok.spv_path.write_bytes(tamp)
                self.assertEqual(subprocess.run([sval_bin, "--target-env", em_ok.target_env, str(em_ok.spv_path)], capture_output=True, text=True, check=False).returncode, 0)
                ge._SPIRV_VAL_CACHE.clear()
                et = ge.emit_and_compile(q4k_c, intel, out_dir=cd)
                self.assertTrue(not et.spirv_valid and "ERR_CORRUPT_CACHED_SPIRV" in et.validation_msg
                                and not em_ok.spv_path.exists() and not ge._spv_sidecar_path(em_ok.spv_path).exists())

                # (b) truncate .spv + delete .comp; (c) delete sidecar
                for mode in ("trunc", "no_sidecar"):
                    er = ge.emit_and_compile(q4k_c, intel, out_dir=cd)
                    self.assertTrue(er.spirv_valid and er.spv_sha256 == em_ok.spv_sha256)
                    if mode == "trunc":
                        er.spv_path.write_bytes(orig[:-4])
                        er.glsl_path.unlink()
                    else:
                        ge._spv_sidecar_path(er.spv_path).unlink()
                    ge._SPIRV_VAL_CACHE.clear()
                    ef = ge.emit_and_compile(q4k_c, intel, out_dir=cd)
                    self.assertTrue(not ef.spirv_valid and "ERR_CORRUPT_CACHED_SPIRV" in ef.validation_msg and not er.spv_path.exists())

                # (d) simultaneous .spv + .spv.sha256 forgery (OpConstant 255 -> 254)
                def _forge_255(spv_p: Path) -> Path:
                    fb = patch_spv_opconst(spv_p.read_bytes(), match_val=255, new_val=254)
                    spv_p.write_bytes(fb)
                    scp = ge._spv_sidecar_path(spv_p)
                    sc = json.loads(scp.read_text(encoding="utf-8"))
                    sc["spv_sha256"] = hashlib.sha256(fb).hexdigest()
                    scp.write_text(json.dumps(sc, sort_keys=True) + "\n", encoding="utf-8")
                    return scp

                er3 = ge.emit_and_compile(q4k_c, intel, out_dir=cd)
                sc3 = _forge_255(er3.spv_path)
                self.assertEqual(subprocess.run([sval_bin, "--target-env", er3.target_env, str(er3.spv_path)], capture_output=True, text=True, check=False).returncode, 0)
                ge._SPIRV_VAL_CACHE.clear()
                ef3 = ge.emit_and_compile(q4k_c, intel, out_dir=cd)
                self.assertTrue(not ef3.spirv_valid and "ERR_CORRUPT_CACHED_SPIRV" in ef3.validation_msg and not er3.spv_path.exists() and not sc3.exists())

                q4k_swz = replace(q4k_c, shmem_pad=0, swizzle_a=gf2.CuTeSwizzle(3, 0, 1, 6, 4))
                er4 = ge.emit_and_compile(q4k_swz, intel, out_dir=cd)
                sc4 = _forge_255(er4.spv_path)
                ge._SPIRV_VAL_CACHE.clear()
                fg4 = fw.verify_candidate_static_and_formal(
                    fw.FlywheelCandidate("cand_forged_spv", "glsl_variant", q4k_swz, rationale="forgery check"),
                    intel, base_genome=ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096), m=4096, n=64, k=4096, out_dir=cd,
                )
                self.assertTrue(not fg4.passed and fg4.cert_status != "proved"
                                and any("ERR_CORRUPT_CACHED_SPIRV" in r for r in fg4.reasons)
                                and not er4.spv_path.exists() and not sc4.exists())

        vk_src = VK_RUNNER_CPP.read_text(encoding="utf-8")
        self.assertNotIn("Instruction Count", vk_src)
        assert_all_in(self, vk_src, ("opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes)", "opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size)",
                                     "opt_u32_json(pipe_b.has_local_mem_bytes, pipe_b.local_mem_bytes)", "opt_u32_json(pipe_b.has_binary_size, pipe_b.binary_size)"))
        gxx = shutil.which("g++")
        if gxx:
            with tempfile.TemporaryDirectory() as td:
                s0 = vk_src.index("auto stat_to_u64 =")
                s1 = vk_src.index("                }\n            }\n        }\n    }\n    return bp;", s0)
                pc, pb = Path(td) / "probe_vk_stats.cpp", Path(td) / "probe_vk_stats"
                pc.write_text(
                    "#include <cstdint>\n#include <cstring>\n#include <iostream>\n#include <string>\n#include <vector>\n"
                    "struct VkPipelineExecutableStatisticKHR { int sType; char name[256]; int format; union { uint32_t b32; int64_t i64; uint64_t u64; double f64; } value; };\n"
                    + _extract_bp_struct(vk_src) + "\nstatic BuiltPipeline parse_stats(const std::vector<VkPipelineExecutableStatisticKHR>& stats) {\n  BuiltPipeline bp;\n"
                    + vk_src[s0:s1] + "\n  return bp;\n}\nint main() {\n"
                    '  auto opt_u32_json = [](bool p, uint64_t v) -> std::string { return p ? std::to_string(v) : "null"; };\n'
                    '  VkPipelineExecutableStatisticKHR ic{}; std::strcpy(ic.name, "Instruction Count"); ic.format = 2; ic.value.u64 = 37;\n'
                    '  VkPipelineExecutableStatisticKHR bs0{}; std::strcpy(bs0.name, "Binary Size"); bs0.format = 2; bs0.value.u64 = 0;\n'
                    '  BuiltPipeline pm = parse_stats({ic}), pz = parse_stats({bs0, ic});\n'
                    '  std::cout << "{\\"missing_has\\":" << (pm.has_binary_size ? "true" : "false") << ",\\"missing_val\\":" << opt_u32_json(pm.has_binary_size, pm.binary_size)'
                    ' << ",\\"zero_has\\":" << (pz.has_binary_size ? "true" : "false") << ",\\"zero_val\\":" << opt_u32_json(pz.has_binary_size, pz.binary_size) << "}\\n";\n}\n',
                    encoding="utf-8",
                )
                self.assertEqual(compile_cpp(pc, pb, link_dl=False, cxx=gxx).returncode, 0)
                op_j = json.loads(subprocess.run([str(pb)], capture_output=True, text=True, check=True).stdout.strip())
                self.assertEqual((op_j["missing_has"], op_j["missing_val"], op_j["zero_has"], op_j["zero_val"]), (False, None, True, 0))

        win_q4k = _win_q4k_swz()
        rk_i = me.regime_key("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096)

        def _valid_p3() -> me.ConstrainedMapElitesArchive:
            a = me.ConstrainedMapElitesArchive()
            add_hw_win(a, "intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096, win_q4k, 25.0, 240.0,
                       budget=8, rnd_spd=5.0, eval_source="remote_ssh:gpu-node-01:gpu0", reg_count=88, shmem_bytes=4096, stack_bytes=None)
            return a

        self.assertIsNotNone(ep.select_intel_gen9_winner(_valid_p3(), "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))
        for bad_src in ("hardware:unittest", "remote_ssh:", "hardware:", "hardware:   ", "remote_ssh:gpu worker",
                        " remote_ssh:gpu-worker ", "replay:gpu0", "hardware:mock-gpu", "hardware:fake",
                        "hardware:synthetic_gpu", "hardware:sim", "remote_ssh:test-host", "hardware:sim0"):
            a = _valid_p3()
            a.abba_receipts[rk_i]["eval_source"] = bad_src
            self.assertIsNone(ep.select_intel_gen9_winner(a, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True), bad_src)

        for bad_rnd in (
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": False, "parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": True, "parity_ok": False, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": 1, "parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": True, "parity_ok": "true", "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": True, "a_parity_ok": True, "b_parity_ok": False, "ab_parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 1, "budget": 8, "abba_vs_baseline": {"ok": True, "parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "budget": 8, "abba_vs_baseline": {"ok": True, "parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": True, "budget": 1, "abba_vs_baseline": {"ok": True, "parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 1, "abba_vs_baseline": {"ok": True, "parity_ok": True, "speedup_pct": 5.0}},
        ):
            a = _valid_p3()
            a.abba_receipts[rk_i]["random_search_control"] = bad_rnd
            self.assertIsNone(ep.select_intel_gen9_winner(a, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True), bad_rnd)

        for mut in (
            lambda a: (a.abba_receipts[rk_i].pop("budget"), a.abba_receipts[rk_i]["random_search_control"].pop("budget")),
            lambda a: a.abba_receipts[rk_i].__setitem__("eval_budget", 16),
            lambda a: (a.abba_receipts[rk_i].__setitem__("budget", 16), a.abba_receipts[rk_i]["random_search_control"].__setitem__("evals_used", 16)),
            lambda a: a.abba_receipts[rk_i]["random_search_control"].__setitem__("evals_used", 12),
            lambda a: a.abba_receipts[rk_i].__setitem__("device", "nvidia_turing"),
            lambda a: a.abba_receipts[rk_i].__setitem__("target_device", "nvidia_turing"),
            lambda a: a.abba_receipts[rk_i].__setitem__("quant", "f16"),
        ):
            a = _valid_p3()
            mut(a)
            self.assertIsNone(ep.select_intel_gen9_winner(a, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        for ek in ("eval_budget", "evolve_evals", "evals_used", "n_evals"):
            for bv in (12, 0, -4, True, "8"):
                a = _valid_p3()
                a.abba_receipts[rk_i][ek] = bv
                self.assertIsNone(ep.select_intel_gen9_winner(a, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True), (ek, bv))

        a_eq = _valid_p3()
        a_eq.abba_receipts[rk_i].update(eval_budget=8, evolve_evals=8, evals_used=8, n_evals=8)
        a_eq.abba_receipts[rk_i]["random_search_control"].update(eval_budget=8, n_evals=8)
        self.assertIsNotNone(ep.select_intel_gen9_winner(a_eq, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        for bad_g in (replace(win_q4k, device_profile="nvidia_turing"), replace(win_q4k, quant_type="f16")):
            a = _valid_p3()
            a.regimes[rk_i] = {"2,1,2": me.ArchiveEntry(bad_g, True, "hardware", 240.0, 8000.0, 240.0, 88, 4096, None, 1e-6, 0.75, (2, 1, 2), 310.0)}
            a.abba_receipts[rk_i]["map_elites_best"]["genome"] = bad_g.to_dict()
            self.assertIsNone(ep.select_intel_gen9_winner(a, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))
            if bad_g.device_profile == "nvidia_turing":
                self.assertIsNone(ep.select_device_winner(a, "intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=False))


class TestLlmAsmHighRoiUpgrades(unittest.TestCase):
    def test_vk_runner_persistent_cb_baab_aa_and_strict_compile(self) -> None:
        vk_src = VK_RUNNER_CPP.read_text(encoding="utf-8")
        assert_all_in(self, vk_src, ("VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT", "record_persistent_batch_cmd", "run_recorded_batch_us",
                                     "--auto-min-leg-ms", '\\"baab_alternation\\":true', '\\"effective_iters\\":',
                                     '\\"aa_noise_floor_pct\\":', '\\"ci95_width_pct\\":', "(r % 2) == 0"))
        gxx = shutil.which("g++")
        if gxx:
            with tempfile.TemporaryDirectory() as td:
                ob = Path(td) / "vk_runner_strict"
                comp = compile_cpp(VK_RUNNER_CPP, ob, flags=("-O2", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow"), cxx=gxx)
                self.assertEqual((comp.returncode, comp.stderr.strip()), (0, ""))
                for args, msg in ((["--mode", "bogus", "--spv", "/nonexistent.spv"], "--mode must be eval, abba, or aa"),
                                  (["--mode", "aa"], "--spv required")):
                    p = subprocess.run([str(ob), *args], capture_output=True, text=True, check=False)
                    self.assertTrue(p.returncode == 2 and msg in p.stderr)

        base_ab = {"ab_parity_ok": True, "max_ab_diff": 0.0, "speedup_pct": 1.25, "samples_a_us": [101.0, 102.0],
                   "samples_b_us": [100.0, 100.5], "a": {"parity_ok": True, "nmse": 0.0, "median_us": 101.5, "gflops": 100.0},
                   "b": {"parity_ok": True, "nmse": 0.0, "median_us": 100.25, "gflops": 101.2}}
        ab_l = he.parse_abba_result_json(base_ab, 10.0)
        ab_n = he.parse_abba_result_json({**base_ab, "effective_iters": 160, "baab_alternation": True}, 10.0)
        self.assertEqual((ab_l.effective_iters, ab_l.baab_alternation, ab_n.effective_iters, ab_n.baab_alternation), (None, False, 160, True))

        tur = dp.get_device_profile("nvidia_turing")
        g_vec = replace(ks.baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336), k_unroll=2)
        with tempfile.TemporaryDirectory() as td:
            em = ge.emit_and_compile(g_vec, tur, out_dir=Path(td))
            self.assertTrue(em.spirv_valid, em.validation_msg)
            aa_j = json.dumps({
                "mode": "aa", "effective_iters": 128, "baab_alternation": True, "aa_noise_floor_pct": 0.15,
                "device_name": "NVIDIA GeForce RTX 2060", "vram_peak_mib": 16.0, "ab_parity_ok": True, "max_ab_diff": 0.0, "speedup_pct": -0.15,
                "a": {"parity_ok": True, "nmse": 1e-6, "median_us": 100.0, "gflops": 100.0},
                "b": {"parity_ok": True, "nmse": 1e-6, "median_us": 100.15, "gflops": 99.85},
                "samples_a_us": [100.0, 100.1, 99.9, 100.0], "samples_b_us": [100.1, 100.2, 100.1, 100.15],
            })
            cmds: list[list[str]] = []
            with mock.patch("tools.sandrune.evolve.hardware_eval.ensure_remote_vk_runner", return_value="/tmp/vk_runner"), \
                    mock.patch("tools.sandrune.evolve.hardware_eval._upload_spv", return_value="/tmp/a.spv"), \
                    mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run",
                               side_effect=lambda cmd, **kw: (cmds.append(list(cmd)), subprocess.CompletedProcess(cmd, 0, stdout=aa_j, stderr=""))[1]):
                nf, clo, chi = he.calibrate_aa_noise_floor(g_vec, em, 4096, 1, 14336, gpu_index=1, auto_min_leg_ms=10.0, profile=tur)
            self.assertAlmostEqual(nf, 0.15, places=6)
            self.assertTrue(clo <= chi and cmds and "--mode aa" in cmds[0][-1] and "--auto-min-leg-ms 10.000" in cmds[0][-1])

    def test_spirv_feature_extractor_and_online_ridge_surrogate(self) -> None:
        sur = spf.OnlineRidgeSurrogate(min_observations=10)
        for i in range(9):
            sur.add_observation([float(i), float(i * 2 + 1), 1.0], float(3 * i + 2))
        self.assertEqual((sur.fit(), sur.is_fitted, sur.predict([1.0, 3.0, 1.0])), (False, False, None))
        for bv in (float("nan"), float("inf"), float("-inf"), True, "1.0"):
            with self.assertRaises(ValueError):
                sur.add_observation([1.0, 2.0, bv], 5.0)  # type: ignore[list-item]
            with self.assertRaises(ValueError):
                sur.add_observation([1.0, 2.0, 3.0], bv)  # type: ignore[arg-type]

        rng, sur_ok = random.Random(7), spf.OnlineRidgeSurrogate(min_observations=10, n_folds=5, seed=7)
        for _ in range(30):
            x0, x1, x2 = rng.uniform(0.5, 5.0), rng.uniform(-3.0, 3.0), rng.uniform(1.0, 10.0)
            sur_ok.add_observation([x0, x1, x2], 12.0 * x0 - 4.5 * x1 + 2.0 * x2 + 7.5 + rng.gauss(0.0, 0.05))
        self.assertTrue(sur_ok.fit() and sur_ok.is_fitted and sur_ok.best_alpha in spf.OnlineRidgeSurrogate.DEFAULT_ALPHAS
                        and sur_ok.cv_mse is not None and sur_ok.cv_mse < 0.1)
        pred = sur_ok.predict([2.0, -1.0, 4.0])
        self.assertIsNotNone(pred)
        self.assertAlmostEqual(pred, 44.0, delta=0.5)  # type: ignore[arg-type]
        self.assertEqual((sur_ok.predict([2.0, float("nan"), 4.0]), sur_ok.predict([2.0, -1.0]),
                          spf.OnlineRidgeSurrogate._solve_linear_system([[1.0, 2.0], [2.0, 4.0]], [3.0, 6.0]),
                          spf.OnlineRidgeSurrogate._solve_linear_system([[float("nan"), 0.0], [0.0, 1.0]], [1.0, 1.0])), (None,) * 4)

        tur = dp.get_device_profile("nvidia_turing")
        if ge.find_glslc():
            with tempfile.TemporaryDirectory() as td:
                g_mm = ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
                em_mm = ge.emit_and_compile(g_mm, tur, out_dir=Path(td))
                self.assertTrue(em_mm.spirv_valid, em_mm.validation_msg)
                fd = spf.SpirvStaticFeatureExtractor.extract_dict(spv_path=em_mm.spv_path, genome=g_mm)
                fv = spf.SpirvStaticFeatureExtractor.extract_vector(spv_path=em_mm.spv_path, genome=g_mm)
                self.assertTrue(len(fv) == len(spf.SpirvStaticFeatureExtractor.FEATURE_NAMES) and all(math.isfinite(v) for v in fv)
                                and fd["spv_words"] > 100.0 and fd["op_load"] > 0 and fd["op_store"] > 0 and fd["op_constant"] > 0 and fd["op_barrier"] > 0)
                with self.assertRaises(ValueError):
                    spf.SpirvStaticFeatureExtractor.parse_spirv_word_counts(b"bad!")
                vb = spf.static_prefilter(g_mm, tur, compile_spirv=True, out_dir=Path(td))
                vu = spf.static_prefilter(g_mm, tur, compile_spirv=True, out_dir=Path(td), surrogate=sur)
                self.assertTrue(vb.passed and vu.passed and vu.surrogate_score is None)
                self.assertAlmostEqual(vu.static_score, vb.static_score, places=9)
                sur_s = spf.OnlineRidgeSurrogate(min_observations=10, n_folds=5, seed=11)
                raw_spv = em_mm.spv_path.read_bytes()
                for idx in range(12):
                    sur_s.add_observation(spf.SpirvStaticFeatureExtractor.extract_vector(spv_bytes=raw_spv, genome=replace(g_mm, shmem_pad=(idx % 4) * 2)), 500.0 + 10.0 * (idx % 4))
                self.assertTrue(sur_s.fit())
                vf = spf.static_prefilter(g_mm, tur, compile_spirv=True, out_dir=Path(td), surrogate=sur_s)
                self.assertTrue(vf.passed and vf.surrogate_score is not None and vf.static_score == vf.surrogate_score)

    def test_row_interleave_stride_ilp_and_ast_assert_zero(self) -> None:
        for bs_v in (0, 3, 8, -1, True, "2", None):
            with self.assertRaises(ValueError):
                ks.KernelGenome(op="mul_mat_vecq", quant_type="q4_K", device_profile="amd_rdna2", num_rows=4, row_interleave_stride=bs_v)  # type: ignore[arg-type]
        amd, tur = dp.get_device_profile("amd_rdna2"), dp.get_device_profile("nvidia_turing")
        gb = ks.baseline_genome(amd, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
        ld = gb.to_dict()
        ld.pop("row_interleave_stride", None)
        grt = ks.KernelGenome.from_dict(ld)
        self.assertEqual((gb.row_interleave_stride, grt.row_interleave_stride, grt.genome_id()), (1, 1, gb.genome_id()))

        gbr = replace(gb, num_rows=3, row_interleave_stride=2, origin="mutated")
        self.assertFalse(spf.static_prefilter(gbr, amd, compile_spirv=False).passed)
        with self.assertRaises(ValueError):
            ge.emit_glsl_source(gbr, amd)
        self.assertFalse(spf.static_prefilter(replace(ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336), row_interleave_stride=2, origin="mutated"), tur, compile_spirv=False).passed)

        g4 = replace(gb, num_rows=4, origin="mutated")
        self.assertTrue({2, 4}.issubset({ks.mutate(g4, random.Random(s), amd, n_cols=1).row_interleave_stride for s in range(128)}))

        if ge.find_glslc():
            with tempfile.TemporaryDirectory() as td:
                for prof, qt in ((amd, "q4_0"), (amd, "q4_K"), (tur, "q8_0")):
                    bo = ks.baseline_genome(prof, "mul_mat_vecq", qt, 4096, 1, 14336)
                    self.assertNotIn("ROW_INTERLEAVE_STRIDE", ge.emit_glsl_source(bo, prof)[0])
                    g1 = replace(bo, num_rows=4, row_interleave_stride=1, origin="mutated")
                    g2, g4s = replace(g1, row_interleave_stride=2), replace(g1, row_interleave_stride=4)
                    self.assertNotIn("ROW_INTERLEAVE_STRIDE", ge.emit_glsl_source(g1, prof)[0])
                    self.assertIn("#define ROW_INTERLEAVE_STRIDE 2u", ge.emit_glsl_source(g2, prof)[0])
                    self.assertIn("#define ROW_INTERLEAVE_STRIDE 4u", ge.emit_glsl_source(g4s, prof)[0])
                    ems = [ge.emit_and_compile(gx, prof, out_dir=Path(td)) for gx in (g1, g2, g4s)]
                    self.assertTrue(all(e.spirv_valid for e in ems) and len({e.spv_sha256 for e in ems}) == 3)

        for pyf in sorted(Path(__file__).resolve().parent.glob("*.py")):
            if pyf.name.startswith("test_"):
                continue
            al = [n.lineno for n in ast.walk(ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))) if isinstance(n, ast.Assert)]
            self.assertEqual(al, [], f"Bare assert in {pyf.name} at {al}")

    def test_pr33_pass1_audit_regressions(self) -> None:
        for flip_y in (False, True):
            sur = spf.OnlineRidgeSurrogate(min_observations=10, n_folds=5, seed=7)
            for i in range(12):
                big = 1e200 if i % 2 == 0 else -1e200
                sur.add_observation([float(i), float(i * 2)] if flip_y else [big, float(i)], big if flip_y else 100.0 + i)
            self.assertEqual((sur.fit(), sur.is_fitted), (False, False))

        tur, intel = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("intel_uhd_gen9")
        for g_bad, prof in ((replace(ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336), row_interleave_stride=2, origin="mutated"), tur),
                            (replace(ks.baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096), row_interleave_stride=2, origin="mutated"), intel)):
            with self.assertRaises(ValueError):
                ge.emit_glsl_source(g_bad, prof)

        if ge.find_glslc():
            sur_l, arch, ci = spf.OnlineRidgeSurrogate(min_observations=3, n_folds=3, seed=3), me.ConstrainedMapElitesArchive(), [0]
            orig_s = me._seed_structured_candidates

            def _fev(*_a, **_kw):
                ci[0] += 1
                return make_eval_result(median_us=100.0 + ci[0], gflops=500.0 + ci[0] * 5.0)

            with mock.patch("tools.sandrune.evolve.map_elites.run_remote_eval", side_effect=_fev), \
                    mock.patch("tools.sandrune.evolve.map_elites.run_remote_abba", return_value=None), \
                    mock.patch("tools.sandrune.evolve.map_elites._seed_structured_candidates", side_effect=lambda *a, **kw: orig_s(*a, **kw)[:4]):
                me.run_evolution_campaign(arch, intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096, budget=4, compare_random=False, surrogate=sur_l)
            self.assertTrue(sur_l.observation_count >= 3 and sur_l.is_fitted)

        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx:
            with tempfile.TemporaryDirectory() as td:
                rb = Path(td) / "vk_runner_test"
                self.assertEqual(compile_cpp(VK_RUNNER_CPP, rb, flags=("-O2", "-Wall", "-Wextra"), cxx=cxx).returncode, 0)
                for args in (["--mode", "eval", "--spv", "/nonexistent", "--auto-min-leg-ms", "notanumber"],
                             ["--mode", "eval", "--spv", "/nonexistent", "--iters", "10abc"],
                             ["--mode", "eval", "--spv", "/nonexistent", "--auto-min-leg-ms", "NaN"],
                             ["--mode", "aa", "--spv", "a.spv", "--spv-b", "b.spv"],
                             ["--mode", "aa", "--spv", "a.spv", "--spec-b", "1,2,3"]):
                    p = subprocess.run([str(rb), *args], capture_output=True, text=True)
                    self.assertEqual(p.returncode, 2)
                    self.assertIn("error", json.loads(p.stderr.strip()))

    def test_pr41_swizzle_b_radv_aco_feasibility_and_exporters(self) -> None:
        tur, rdna2 = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("amd_rdna2")
        base_cm1 = ks.baseline_genome(tur, "mul_mm_cm1", "q8_0", 4096, 512, 14336)
        swz_g = replace(base_cm1, block_size=256, bm=128, bn=128, bk=64, wm=32, wn=64, wmiter=2, b_row_major=1,
                        swizzle_b=gf2.CuTeSwizzle(2, 4, 4, 6, 7), origin="mutated")
        gsrc = ge.emit_glsl_source(swz_g, tur)[0]
        self.assertTrue("coopMatLoad(cache_b_col[cm_col], buf_b_rm," in gsrc and "^" in gsrc)
        if ge.find_glslc():
            em = ge.emit_and_compile(swz_g, tur)
            self.assertTrue(em.spirv_valid and em.spv_path is not None, em.validation_msg)

        assert_all_in(self, VK_RUNNER_CPP.read_text(encoding="utf-8"), ('"VGPRs"', '"Spilled VGPRs"', '"Scratch Size"'))

        mk_ev = lambda **kw: make_eval_result(**{**dict(reg_count=104, shmem_bytes=35840, median_us=5800.45, gflops=10366.4,
                                                        vram_peak_mib=64.0, samples_us=(5800.45,), spill_count=None, fill_count=None), **kw})
        for kw, exp in ((dict(stack_bytes=0, spill_count=None), True), (dict(stack_bytes=0, spill_count=0), True),
                        (dict(stack_bytes=None, spill_count=0), True), (dict(stack_bytes=16, spill_count=None), False),
                        (dict(stack_bytes=0, spill_count=4), False), (dict(stack_bytes=None, spill_count=None), False),
                        (dict(stack_bytes=-1, spill_count=0), False), (dict(reg_count=0, stack_bytes=0, spill_count=None), False)):
            self.assertIs(me._is_zero_spill_feasible(mk_ev(**kw)), exp)

        if ge.find_glslc():
            nv_arch = me.ConstrainedMapElitesArchive()
            with mock.patch("tools.sandrune.evolve.map_elites.run_remote_eval", return_value=mk_ev()), \
                    mock.patch("tools.sandrune.evolve.map_elites.run_remote_abba", return_value=None), \
                    mock.patch("tools.sandrune.evolve.map_elites._seed_structured_candidates", return_value=[]):
                me.run_evolution_campaign(nv_arch, tur, "mul_mm_cm1", "q8_0", 4096, 512, 14336, budget=1, compare_random=False)
            nb = nv_arch.best_entry(me.regime_key("nvidia_turing", "mul_mm_cm1", "q8_0", 4096, 512, 14336), feasible_only=True)
            self.assertTrue(nb is not None and nb.feasible and nb.fitness > 0.0)

        tur_arch = me.ConstrainedMapElitesArchive()
        win_q8_l = replace(base_cm1, block_size=256, bm=128, bn=128, bk=64, wm=32, wn=64, wmiter=2, stage_alias_buf_a=0, origin="crossover")
        add_hw_win(tur_arch, "nvidia_turing", "mul_mm_cm1", "q8_0", 4096, 512, 14336, win_q8_l, 14.26, 10366.4)
        self.assertIn("mm_l_q8", ep.get_verified_turing_winners(tur_arch, min_speedup_pct=5.0, require_hardware=True))

        r2_arch = me.ConstrainedMapElitesArchive()
        win_r2_q4k = replace(ks.baseline_genome(rdna2, "mul_mm_scalar", "q4_K", 4096, 64, 4096),
                             block_size=256, bm=128, bn=64, bk=64, wm=32, wn=32, wmiter=1, tm=4, tn=4, tk=1, k_loop_unroll=0, origin="seeded")
        win_r2_mv = replace(ks.baseline_genome(rdna2, "mul_mat_vecq", "q4_K", 4096, 1, 14336),
                            block_size=128, num_rows=6, k_unroll=1, reduction="hybrid", origin="seeded")
        add_hw_win(r2_arch, "amd_rdna2", "mul_mm_scalar", "q4_K", 4096, 64, 4096, win_r2_q4k, 15.37, 1382.0)
        add_hw_win(r2_arch, "amd_rdna2", "mul_mm_scalar", "q8_0", 4096, 64, 4096, replace(win_r2_q4k, quant_type="q8_0", k_loop_unroll=1), 3.44, 1439.0)
        add_hw_win(r2_arch, "amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336, win_r2_mv, 6.49, 269.12)
        r2_w = ep.get_verified_amd_rdna2_winners(r2_arch, min_speedup_pct=3.0, require_hardware=True)
        self.assertTrue({"mm_m_q4k", "mm_m_q8", "mv_q4k_n1"}.issubset(r2_w.keys()))

        ttxt = export_and_check(self, tur_arch, ep.export_turing_patch, min_speedup_pct=5.0, require_hardware=True)
        assert_all_in(self, ttxt, ("GGML_TYPE_Q8_0", "256u, 128u, 128u, 64u, 32u, 64u"))
        rtxt = export_and_check(self, r2_arch, ep.export_amd_rdna2_patch, min_speedup_pct=3.0, require_hardware=True)
        assert_all_in(self, rtxt, ("AMD_RDNA2", "ROLL_SCALAR_K", "den_rows = 6u;", "DMMV_WG_SIZE_LARGE"))
        assert_none_in(self, rtxt, ("                        rows = 6u;", "MMVQ_ALLOW_HOIST"))
        r2_u1 = me.ConstrainedMapElitesArchive()
        add_hw_win(r2_u1, "amd_rdna2", "mul_mm_scalar", "q4_K", 4096, 64, 4096, replace(win_r2_q4k, k_loop_unroll=1), 16.0, 1400.0)
        add_hw_win(r2_u1, "amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336, replace(win_r2_mv, num_rows=4, k_unroll=2), 7.5, 272.0)
        utxt = export_and_check(self, r2_u1, ep.export_amd_rdna2_patch, min_speedup_pct=3.0, require_hardware=True)
        assert_all_in(self, utxt, ("-            spec[14] = 1u;  // constantID=14: RDNA2 ROLL_SCALAR_K",
                                   "-                            den_rows = rdna2_sg64_ok ? 4u : 6u;", "+                            den_rows = 4u;"))
        assert_none_in(self, utxt, ("+            spec[14] = 1u;", "                            rows = 4u;", "MMVQ_ALLOW_HOIST"))

    def test_pr42_apple_agx_decode_seeds_and_legacy_ku_only_export(self) -> None:
        agx, tur = dp.get_device_profile("apple_agx_m1"), dp.get_device_profile("nvidia_turing")
        for qt in ("q4_K", "q8_0", "q4_0"):
            seeds = me._seed_structured_candidates(agx, "mul_mat_vecq", qt, 4096, 1, 14336)
            combos = {(g.use_hoist, g.num_rows, g.k_unroll, g.reduction) for g in seeds
                      if g.use_hoist == 0 and g.num_rows == 8 and g.k_unroll in (1, 2) and g.reduction in ("hybrid", "shmem")}
            self.assertEqual(combos, {(0, 8, 1, "hybrid"), (0, 8, 2, "hybrid"), (0, 8, 1, "shmem"), (0, 8, 2, "shmem")})
            self.assertTrue(any(g.origin == "agx_decode_seed" for g in seeds))
            fw_agx = [c.genome for c in fw.generate_flywheel_candidates(agx, "mul_mat_vecq", qt, 4096, 1, 14336,
                      elites=[], seen_signatures=set(), generation=0, budget=12, seed=7)
                      if c.genome.origin == "agx_decode_seed" and c.genome.use_hoist == 0 and c.genome.num_rows == 8
                      and c.genome.k_unroll in (1, 2) and c.genome.reduction in ("hybrid", "shmem")]
            self.assertTrue(len(fw_agx) >= 4 and {g.reduction for g in fw_agx} == {"hybrid", "shmem"} and {g.k_unroll for g in fw_agx} == {1, 2})

        tur_s = me._seed_structured_candidates(tur, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
        self.assertFalse(any(g.origin == "agx_decode_seed" or g.reduction == "shmem" for g in tur_s))

        cur_mv = (SHADERS_DIR / "mul_mat_vecq.comp").read_text(encoding="utf-8")
        leg_mv = (cur_mv.replace("layout(constant_id = 3) const uint MMVQ_K_UNROLL = 4u;\n", "", 1)
                  .replace("layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;\n", "", 1)
                  .replace("if (hoist_a && MMVQ_ALLOW_HOIST != 0u) {", "if (hoist_a) {")
                  .replace("if (MMVQ_ALLOW_HOIST != 0u && NUM_ROWS == 2u) {", "if (NUM_ROWS == 2u) {"))
        ls = leg_mv.index("    if (MMVQ_K_UNROLL == 1u) {\n")
        le = leg_mv.index("\n    reduce_result(", ls)
        leg_loop = (
            "    while (num_iters >= 4) {\n        // Manually partially unroll the loop\n"
            "        [[unroll]] for (uint k = 0; k < 4; ++k) {\n            iter(temp, first_row, num_rows, col, b_qs_idx);\n"
            "            col += col_stride;\n        }\n\n        num_iters -= 4;\n    }\n\n"
            "    if (num_iters >= 2) {\n        // Manually partially unroll the loop\n        iter(temp, first_row, num_rows, col, b_qs_idx);\n"
            "        col += col_stride;\n        iter(temp, first_row, num_rows, col, b_qs_idx);\n        col += col_stride;\n"
            "        num_iters -= 2;\n    }\n\n    if (num_iters > 0) {\n        iter(temp, first_row, num_rows, col, b_qs_idx);\n    }\n"
        )
        leg_mv = leg_mv[:ls] + leg_loop + leg_mv[le:]
        self.assertTrue("MMVQ_K_UNROLL" not in leg_mv and "MMVQ_ALLOW_HOIST" not in leg_mv)

        win_ku = replace(ks.baseline_genome(tur, "mul_mat_vecq", "q4_K", 4096, 1, 14336),
                         block_size=128, num_rows=6, reduction="hybrid", k_unroll=1, use_hoist=1, origin="seeded")
        p_ku = ep._patch_mul_mat_vecq_comp(leg_mv, {"mv_q4k_n1": (win_ku, 6.5, 0.0, 270.0)})
        self.assertTrue("layout(constant_id = 3) const uint MMVQ_K_UNROLL = 4u;" in p_ku and "if (MMVQ_K_UNROLL == 1u) {" in p_ku
                        and "MMVQ_ALLOW_HOIST" not in p_ku and "if (NUM_ROWS == 2u) {" in p_ku)
        p_h = ep._patch_mul_mat_vecq_comp(leg_mv, {"mv_q4k_n1": (replace(win_ku, use_hoist=0), 7.0, 0.0, 275.0)})
        self.assertTrue("layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;" in p_h
                        and "if (MMVQ_ALLOW_HOIST != 0u && NUM_ROWS == 2u) {" in p_h)

    def test_pr44_turing_kquant_and_round2_pipeline_fixes(self) -> None:
        tur, agx = dp.get_device_profile("nvidia_turing"), dp.get_device_profile("apple_agx_m1")
        cpp_orig = VK_CPP_PATH.read_text(encoding="utf-8")
        arch_r2 = me.ConstrainedMapElitesArchive()
        for qt, spd, gf in (("q4_K", 22.83, 11860.0), ("q8_0", 14.26, 10370.0), ("q5_K", 74.30, 11380.0)):
            wg = replace(ks.baseline_genome(tur, "mul_mm_cm1", qt, 4096, 512, 14336),
                         block_size=256, bm=128, bn=128, bk=64, wm=32, wn=64, wmiter=2, shmem_pad=4,
                         b_row_major=1, stage_alias_buf_a=1, load_unroll=1, k_loop_unroll=1, swizzle_a=None, swizzle_b=None, origin="turing_cm1_8warp_seed")
            add_hw_win(arch_r2, "nvidia_turing", "mul_mm_cm1", qt, 4096, 512, 14336, wg, spd, gf, eval_source="remote_ssh:rtx2060-box:gpu0", reg_count=104, shmem_bytes=35840)
        for n_c, kw, spd, gf in ((64, dict(block_size=256, bm=64, bn=64, bk=64, wm=16, wn=32, wmiter=2), 9.50, 9100.0),
                                 (32, dict(block_size=128, bm=64, bn=32, bk=64, wm=32, wn=16, wmiter=2), 11.20, 6200.0)):
            wg = replace(ks.baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, n_c, 14336), **kw,
                         shmem_pad=4, b_row_major=1, stage_alias_buf_a=1, load_unroll=1, k_loop_unroll=1, swizzle_a=None, swizzle_b=None, origin="seeded")
            add_hw_win(arch_r2, "nvidia_turing", "mul_mm_cm1", "q4_K", 4096, n_c, 14336, wg, spd, gf, eval_source="remote_ssh:rtx2060-box:gpu0", reg_count=104, shmem_bytes=35840)

        wins_r2 = ep.get_verified_turing_winners(arch_r2, min_speedup_pct=5.0, require_hardware=True)
        self.assertTrue({"mm_l", "mm_l_q8", "mm_l_q5_k", "mm_m", "mm_n32"}.issubset(wins_r2.keys()))

        ptxt = export_and_check(self, arch_r2, ep.export_turing_patch, min_speedup_pct=5.0, require_hardware=True)
        assert_all_in(self, ptxt, ("GGML_TYPE_Q8_0", "GGML_TYPE_Q4_K", "GGML_TYPE_Q5_K"))
        self.assertNotIn("l_warptile_mmq   =", ptxt)
        once_f = ep._patch_ggml_vulkan_cpp(cpp_orig, wins_r2)
        self.assertEqual(once_f, ep._patch_ggml_vulkan_cpp(once_f, wins_r2))
        arch_q5 = me.ConstrainedMapElitesArchive()
        add_hw_win(arch_q5, "nvidia_turing", "mul_mm_cm1", "q5_K", 4096, 512, 14336, wins_r2["mm_l_q5_k"][0], 74.30, 11380.0, eval_source="remote_ssh:rtx2060-box:gpu0")
        wq5 = ep.get_verified_turing_winners(arch_q5, min_speedup_pct=5.0, require_hardware=True)
        self.assertEqual(set(wq5.keys()), {"mm_l_q5_k"})
        once_q5 = ep._patch_ggml_vulkan_cpp(cpp_orig, wq5)
        self.assertEqual(once_q5, ep._patch_ggml_vulkan_cpp(once_q5, wq5))
        ls = once_q5.index("        for (const auto type : non_lut_quant_types) {\n            const std::vector<vk_tile_config> * tc_q = &tc_mmq;")
        lslice = once_q5[ls:once_q5.index("        if (device->fp16 && !device->ocp_fp4) {", ls)]
        assert_all_in(self, lslice, ("type == GGML_TYPE_Q8_0", "type == GGML_TYPE_Q4_K", "type == GGML_TYPE_Q5_K"))
        with tempfile.TemporaryDirectory() as td:
            arch_bk = me.ConstrainedMapElitesArchive()
            add_hw_win(arch_bk, "nvidia_turing", "mul_mm_cm1", "q4_K", 4096, 512, 14336, replace(wins_r2["mm_l"][0], k_loop_unroll=0), 25.0, 12000.0, eval_source="remote_ssh:rtx2060-box:gpu0")
            bap = Path(td) / "tur_bad_ku.json"
            arch_bk.save(bap)
            with self.assertRaises(ValueError):
                ep.export_turing_patch(bap, Path(td) / "tur_bad_ku.patch", min_speedup_pct=5.0, require_hardware=True)
            for bad_kw in ({"load_unroll": 0}, {"b_row_major": 0}, {"swizzle_a": gf2.CuTeSwizzle(2, 2, 3, 7, 5)}, {"swizzle_b": gf2.CuTeSwizzle(2, 4, 3, 6, 7)}):
                with self.assertRaises(ValueError):
                    ep._patch_ggml_vulkan_cpp(cpp_orig, {"mm_l": (replace(wins_r2["mm_l"][0], **bad_kw), 20.0, 0.0, "rk")})

        for qt in ("q4_K", "q5_K", "q8_0", "q6_K"):
            cands = fw.generate_flywheel_candidates(tur, "mul_mm_cm1", qt, 4096, 512, 14336, elites=[], seen_signatures=set(), generation=0, budget=4, seed=42)
            ew = [c.genome for c in cands if c.genome.origin == "turing_cm1_8warp_seed" and (c.genome.block_size, c.genome.bm, c.genome.bn, c.genome.wm, c.genome.wn, c.genome.wmiter) == (256, 128, 128, 32, 64, 2)]
            self.assertTrue(len(ew) == 2 and {g.bk for g in ew} == {32, 64}
                            and all(g.k_loop_unroll == 1 and g.load_unroll == 1 and g.b_row_major == 1 and g.swizzle_a is None and g.swizzle_b is None for g in ew))
            seeded = [c.genome for c in cands if c.genome.origin in ("turing_cm1_8warp_seed", "seeded")]
            self.assertEqual(len(seeded), 2)
            for sg in seeded:
                ep._validate_turing_cm1_lowerable("mm_l", sg)

        narrow = fw.generate_flywheel_candidates(tur, "mul_mm_cm1", "q4_K", 4096, 64, 14336, elites=[], seen_signatures=set(), generation=0, budget=6, seed=42)
        self.assertFalse(any(c.genome.origin == "turing_cm1_8warp_seed" for c in narrow))
        for sg in (c.genome for c in narrow if c.genome.origin in ("turing_cm1_8warp_seed", "seeded")):
            ep._validate_turing_cm1_lowerable("mm_m", sg)
        self.assertFalse(any(c.genome.origin == "turing_cm1_8warp_seed" for c in fw.generate_flywheel_candidates(
            agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336, elites=[], seen_signatures=set(), generation=0, budget=6, seed=42)))

        if ge.find_glslc():
            sealed_m1 = bs.seal_runtime_profile(make_raw_m1_probe(peak_bw_gbs=68.0, peak_fp16_tflops=2.6))
            prof_m1, _, _, _ = fw.verify_sealed_profile(sealed_m1)
            base_dec = ks.baseline_genome(prof_m1, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
            diag_dec = fw.diagnose_ceiling_gap(prof_m1, "mul_mat_vecq", "q4_K", 4096, 1, 14336, 1000.0, target_sol_ratio=0.95)
            cfg_m1 = fw.FlywheelConfig("mul_mat_vecq", "q4_K", 4096, 1, 14336, 1000.0, max_generations=1, candidates_per_generation=2,
                                       min_speedup_pct=5.0, compile_spirv=True, allow_missing_pipeline_stats=True, eval_host=he.REMOTE_HOST, eval_gpu_index=0)
            seed_c = fw.generate_flywheel_candidates(prof_m1, "mul_mat_vecq", "q4_K", 4096, 1, 14336, elites=[], seen_signatures=set(), generation=0, budget=2, seed=7)
            self.assertTrue(any(c.genome.origin == "agx_decode_seed" for c in seed_c))
            null_c = dict(a_reg_count=None, b_reg_count=None, a_shmem_bytes=None, b_shmem_bytes=None, a_spill_count=None, b_spill_count=None, a_stack_bytes=None, b_stack_bytes=None)
            bad_rb = make_abba_result(**null_c, b_parity_ok=False, ab_parity_ok=False, b_nmse=1.0, max_ab_diff=1.0, b_median_us=990.0, a_gflops=50.0, b_gflops=50.5, speedup_pct=1.0, ci95_low_pct=-0.5, ci95_high_pct=2.5)
            bad_err = make_abba_result(**null_c, ok=False, a_parity_ok=False, b_parity_ok=False, ab_parity_ok=False, a_nmse=1.0, b_nmse=1.0, max_ab_diff=1.0, b_median_us=1000.0, a_gflops=50.0, b_gflops=50.0, speedup_pct=0.0, ci95_low_pct=-1.0, ci95_high_pct=1.0, error="ssh_oom")
            ok_rnd = make_abba_result(**null_c, b_median_us=980.0, a_gflops=50.0, b_gflops=51.0, speedup_pct=2.04, ci95_low_pct=0.5, ci95_high_pct=3.5)
            win_dec = make_abba_result(**null_c, b_median_us=800.0, a_gflops=50.0, b_gflops=62.5, speedup_pct=25.0, ci95_low_pct=22.0, ci95_high_pct=28.0)

            with tempfile.TemporaryDirectory() as td_m1:
                db1, a1 = fw.build_bootstrap_evolution_db(sealed_m1, seed=7), me.ConstrainedMapElitesArchive()
                with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", side_effect=[bad_rb, ok_rnd, ok_rnd, win_dec, win_dec]):
                    rep1, best1, _, _ = fw.run_flywheel_generation(generation=0, candidates=seed_c, profile=prof_m1, db=db1, archive=a1, diagnosis=diag_dec, config=cfg_m1, base_genome=base_dec, evaluator=None, out_dir=Path(td_m1))
                self.assertTrue(rep1.admitted_count >= 1 and best1 is not None and best1.measurement.random_control_completed
                                and best1.measurement.random_control_evals == 2 and "random_control_not_completed" not in best1.reasons
                                and "non_regression_flag_false" not in best1.reasons)
                cfg_b8 = replace(cfg_m1, max_generations=2, candidates_per_generation=4)
                for se in ([ok_rnd] + [bad_err] * 7, [bad_rb] * 7 + [ok_rnd] + [bad_rb] * 24):
                    with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", side_effect=se):
                        self.assertIsNone(fw._run_remote_random_control(profile=prof_m1, base_genome=base_dec, config=cfg_b8, out_dir=Path(td_m1)))
                dbf, af = fw.build_bootstrap_evolution_db(sealed_m1, seed=7), me.ConstrainedMapElitesArchive()
                with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", side_effect=[bad_rb] * 7 + [ok_rnd] + [bad_rb] * 24 + [win_dec]):
                    repf, *_ = fw.run_flywheel_generation(generation=0, candidates=seed_c[:1], profile=prof_m1, db=dbf, archive=af, diagnosis=diag_dec, config=cfg_b8, base_genome=base_dec, evaluator=None, out_dir=Path(td_m1))
                self.assertTrue(repf.admitted_count == 0 and "random_control_not_completed" in repf.outcomes[0].reasons
                                and "non_regression_flag_false" not in repf.outcomes[0].reasons
                                and ep.select_device_winner(af, prof_m1.name, "mul_mat_vecq", "q4_K", 4096, 1, 14336, min_speedup_pct=5.0, require_hardware=True) is None)

                seen_b: list[ks.KernelGenome] = []
                with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", side_effect=lambda *a, **k: (seen_b.append(a[2]), ok_rnd)[1]):
                    rc42 = fw._run_remote_random_control(profile=prof_m1, base_genome=base_dec, config=replace(cfg_b8, seed=42), out_dir=Path(td_m1))
                self.assertTrue(rc42 is not None and (rc42.evals_used, rc42.budget, len(seen_b), len({g.genome_id() for g in seen_b})) == (8, 8, 8, 8)
                                and all(g != base_dec for g in seen_b))
                with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", side_effect=[replace(bad_rb, a_parity_ok=False), ok_rnd, ok_rnd]):
                    self.assertIsNone(fw._run_remote_random_control(profile=prof_m1, base_genome=base_dec, config=cfg_m1, out_dir=Path(td_m1)))

        rsrc = VK_RUNNER_CPP.read_text(encoding="utf-8")
        assert_all_in(self, rsrc, ("struct BlockQ6_K", "static_assert(sizeof(BlockQ6_K) == 210);", 'qtype == "q6_K"', "Invalid K <= 0 in dequant_row"))
        self.assertGreaterEqual(rsrc.count("K must be positive and divisible by 256 for q6_K"), 2)
        self.assertLess(rsrc.index("Invalid K <= 0 in dequant_row"), rsrc.index("out.resize(size_t(K));"))
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx:
            with tempfile.TemporaryDirectory() as td_c:
                comp = compile_cpp(VK_RUNNER_CPP, Path(td_c) / "vk_runner_pr44", flags=("-O2", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-Werror"), cxx=cxx)
                self.assertEqual((comp.returncode, comp.stderr.strip()), (0, ""))

    def test_turing_round3_q6_k_cm1_and_mmvq_lowering(self) -> None:
        vk_cpp = VK_CPP_PATH.read_text(encoding="utf-8")
        self.assertIn("type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K", vk_cpp)
        tg = ("if (!device->tunables.agx_tuning_disabled &&\n                        device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
              "                        device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
              "                        use_subgroups && subgroup_size_int == 32u &&\n                        w == DMMV_WG_SIZE_LARGE) {")
        self.assertIn(tg, vk_cpp)
        ts = vk_cpp.index(tg)
        tb = vk_cpp[ts:vk_cpp.index("ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32", ts)]
        for pat in (
            r"if\s*\(i\s*==\s*0\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q5_K\)\s*\{[^}]*arr_dmmv_q5_k_q8_1_f32_data\[SHADER_REDUCTION_MODE_SHMEM\][^}]*den_rows\s*=\s*8u;[^}]*mmvq_spec\s*=\s*\{\s*128u,\s*8u,\s*i\s*\+\s*1,\s*1u\s*\};",
            r"else if\s*\(i\s*==\s*3\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q4_K\)\s*\{[^}]*den_rows\s*=\s*6u;[^}]*mmvq_spec\s*=\s*\{\s*128u,\s*6u,\s*i\s*\+\s*1,\s*1u\s*\};",
            r"else if\s*\(i\s*==\s*7\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q4_K\)\s*\{[^}]*den_rows\s*=\s*4u;[^}]*mmvq_spec\s*=\s*\{\s*32u,\s*4u,\s*i\s*\+\s*1,\s*1u\s*\};",
            r"else if\s*\(i\s*==\s*7\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q5_K\)\s*\{[^}]*den_rows\s*=\s*4u;[^}]*mmvq_spec\s*=\s*\{\s*32u,\s*4u,\s*i\s*\+\s*1,\s*1u\s*\};",
            r"else if\s*\(i\s*==\s*7\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q8_0\)\s*\{[^}]*den_rows\s*=\s*4u;[^}]*mmvq_spec\s*=\s*\{\s*64u,\s*4u,\s*i\s*\+\s*1,\s*1u\s*\};",
        ):
            self.assertRegex(tb, pat)

        win_q6 = replace(ks.baseline_genome(dp.get_device_profile("nvidia_turing"), "mul_mm_cm1", "q6_K", 4096, 512, 14336),
                         block_size=256, bm=128, bn=128, bk=64, wm=32, wn=64, wmiter=2, shmem_pad=4, stage_alias_buf_a=1,
                         load_unroll=1, k_loop_unroll=1, origin="r3_test_q6_k")
        arch = me.ConstrainedMapElitesArchive()
        add_hw_win(arch, "nvidia_turing", "mul_mm_cm1", "q6_K", 4096, 512, 14336, win_q6, 64.35, 9250.0, budget=24, rnd_spd=46.35,
                   eval_source="remote_ssh:turing-gpu-node:gpu0", reg_count=120, shmem_bytes=35840)
        wins = ep.get_verified_turing_winners(arch, min_speedup_pct=5.0, require_hardware=True)
        self.assertIn("mm_l_q6_k", wins)
        cpp3 = vk_cpp.replace("type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K",
                              "type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K", 1)
        self.assertNotEqual(cpp3, vk_cpp)
        once = ep._patch_ggml_vulkan_cpp(cpp3, wins)
        self.assertTrue(once != cpp3 and once == ep._patch_ggml_vulkan_cpp(once, wins))
        ns = once.index("std::vector<vk_tile_config> tc_mmq_nv_l;")
        nblk = once[ns:once.index("const bool use_bcol =", ns)]
        self.assertTrue(all(f"type == GGML_TYPE_{q}" in nblk for q in ("Q6_K", "Q8_0", "Q4_K", "Q5_K", "Q4_0")) and "type == GGML_TYPE_TQ1_0" not in nblk)

    def test_rdna2_export_mixed_subgroup_q40_isolation_and_idempotency(self) -> None:
        vk_cpp, rdna2 = VK_CPP_PATH.read_text(encoding="utf-8"), dp.get_device_profile("amd_rdna2")
        g_q4k = replace(ks.baseline_genome(rdna2, "mul_mat_vecq", "q4_K", 4096, 1, 14336), block_size=128, warp_size=32, num_rows=4, k_unroll=2, use_hoist=1, reduction="hybrid")
        g_q8 = replace(ks.baseline_genome(rdna2, "mul_mat_vecq", "q8_0", 4096, 1, 14336), block_size=64, warp_size=32, num_rows=4, k_unroll=1, use_hoist=0, reduction="subgroup_no_shmem")
        g_q40 = replace(ks.baseline_genome(rdna2, "mul_mat_vecq", "q4_0", 4096, 1, 14336), block_size=128, warp_size=32, num_rows=4, k_unroll=2, use_hoist=1, reduction="hybrid")
        mw = {
            "mv_q4k_n1": (g_q4k, 9.5, 81.0, me.regime_key("amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336)),
            "mv_q40_n1": (g_q40, 7.2, 82.0, me.regime_key("amd_rdna2", "mul_mat_vecq", "q4_0", 4096, 1, 14336)),
            "mv_q8_n1": (g_q8, 6.4, 80.5, me.regime_key("amd_rdna2", "mul_mat_vecq", "q8_0", 4096, 1, 14336)),
        }
        once = ep._patch_amd_rdna2_ggml_vulkan_cpp(vk_cpp, mw)
        twice = ep._patch_amd_rdna2_ggml_vulkan_cpp(once, mw)
        self.assertEqual(once, twice)
        assert_all_in(self, once, ("mmvq_spec = { 128u, 4u, i + 1, 2u };", "w == DMMV_WG_SIZE_SUBGROUP && i == 0 && shader.type == GGML_TYPE_Q8_0) {",
                                   "den_rows = 8u;\n                        req_sg_int = 32u;\n                        mmvq_spec = { 64u, 4u, i + 1, 1u };",
                                   "a_type == GGML_TYPE_Q8_0 && num_cols == 1u &&\n            m <= 8192u && k >= 1024u) {\n            // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +6.40%):\n            dmmv_wg = DMMV_WG_SIZE_SUBGROUP;"))
        r2b = once[once.index("if (rdna2_mmvq_n1) {"):once.index("} else if (rdna2_mmvq_sg_n1) {")]
        self.assertNotIn("shader.type == GGML_TYPE_Q4_0 || shader.type == GGML_TYPE_IQ4_NL", r2b)
        self.assertIn("} else if (shader.type == GGML_TYPE_Q4_0) {\n                            // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +7.20%):\n"
                      "                            den_rows = 4u;\n                            req_sg_int = 32u;\n                            mmvq_spec = { 128u, 4u, i + 1, 2u };\n"
                      "                        } else if (shader.type == GGML_TYPE_IQ4_NL) {\n                            den_rows = 6u;\n"
                      "                            req_sg_int = 32u;\n                            mmvq_spec = { 256u, 6u, i + 1, 1u };\n", r2b)
        routes = ("pipeline_dequant_mul_mat_vec_q8_0_sb8_q8_1_f32[dmmv_wg][num_cols-1];",
                  "pipeline_dequant_mul_mat_vec_iq4_xs_sb2_q8_1_f32[dmmv_wg][num_cols-1];",
                  "pipeline_dequant_mul_mat_vec_q6_k_sb8_q8_1_f32[dmmv_wg][num_cols-1];",
                  "pipeline_dequant_mul_mat_vec_q4_0_sb8_q8_1_f32[dmmv_wg][num_cols-1];",
                  "pipeline_dequant_mul_mat_vec_iq4_nl_sb8_q8_1_f32[dmmv_wg][num_cols-1];",
                  "pipeline_dequant_mul_mat_vec_mxfp4_sb16_q8_1_f32[dmmv_wg][num_cols-1];",
                  "ggml_vk_is_moltenvk_apple(ctx->device)", "ggml_vk_is_kosmickrisp_apple(ctx->device)")
        hyb = ep._patch_amd_rdna2_ggml_vulkan_cpp(twice, {"mv_q4k_n1": mw["mv_q4k_n1"],
                                                          "mv_q8_n1": (replace(g_q8, block_size=256, num_rows=4, k_unroll=1, reduction="hybrid"), 8.1, 81.2, mw["mv_q8_n1"][3])})
        self.assertNotIn("w == DMMV_WG_SIZE_SUBGROUP && i == 0 && shader.type == GGML_TYPE_Q8_0", hyb)
        for route in routes:
            self.assertTrue(route in once and route in twice and route in hyb)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rdna2_mixed.patch"
            p.write_text(ep._unified_diff("ggml/src/ggml-vulkan/ggml-vulkan.cpp", vk_cpp, once), encoding="utf-8")
            self.assertEqual(git_apply_check(p).returncode, 0)

    def test_mul_mat_vecq_shader_repeated_export_idempotency(self) -> None:
        vk_cpp, mv_src, rdna2 = VK_CPP_PATH.read_text(encoding="utf-8"), (SHADERS_DIR / "mul_mat_vecq.comp").read_text(encoding="utf-8"), dp.get_device_profile("amd_rdna2")
        g_q4k = replace(ks.baseline_genome(rdna2, "mul_mat_vecq", "q4_K", 4096, 1, 14336), block_size=128, warp_size=32, num_rows=4, k_unroll=2, use_hoist=0, reduction="hybrid")
        g_q8 = replace(ks.baseline_genome(rdna2, "mul_mat_vecq", "q8_0", 4096, 1, 14336), block_size=64, warp_size=32, num_rows=4, k_unroll=1, use_hoist=0, reduction="subgroup_no_shmem")
        g_q8_h = replace(g_q8, num_rows=6, k_unroll=2, use_hoist=1)
        rk4, rk8 = me.regime_key("amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336), me.regime_key("amd_rdna2", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        w0, w1 = {"mv_q4k_n1": (g_q4k, 9.0, 80.5, rk4), "mv_q8_n1": (g_q8, 6.4, 80.2, rk8)}, {"mv_q4k_n1": (g_q4k, 9.0, 80.5, rk4), "mv_q8_n1": (g_q8_h, 7.8, 81.4, rk8)}

        mv1 = ep._patch_mul_mat_vecq_comp(mv_src, w0)
        mv2 = ep._patch_mul_mat_vecq_comp(mv1, w0)
        self.assertEqual(mv1, mv2)
        for tok in ("const uint eff_bs = gl_SubgroupSize;", "const uint col_stride = K_PER_ITER * eff_bs;", "layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;"):
            self.assertEqual(mv2.count(tok), 1)
        mvu = ep._patch_mul_mat_vecq_comp(mv1, w1)
        self.assertEqual((mvu, ep._patch_mul_mat_vecq_comp(mvu, w0)), (ep._patch_mul_mat_vecq_comp(mvu, w1), mvu))
        for tok in ("const uint eff_bs = gl_SubgroupSize;", "const uint col_stride = K_PER_ITER * eff_bs;",
                    "layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;", "layout(constant_id = 5) const uint MMVQ_Q8_HOIST = 0u;",
                    "#elif defined(DATA_A_Q8_0) && !defined(Q8_0_SB8)", "if (MMVQ_ALLOW_HOIST != 0u && NUM_ROWS == 2u) {"):
            self.assertEqual(mvu.count(tok), 1)

        def _mk_arch(qg, qspd):
            a = me.ConstrainedMapElitesArchive()
            add_hw_win(a, "amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336, g_q4k, 9.0, 81.0, budget=12, eval_source="remote_ssh:rdna2-box:gpu0", reg_count=64, shmem_bytes=4096)
            add_hw_win(a, "amd_rdna2", "mul_mat_vecq", "q8_0", 4096, 1, 14336, qg, qspd, 81.0, budget=12, eval_source="remote_ssh:rdna2-box:gpu0", reg_count=64, shmem_bytes=4096)
            return a

        with tempfile.TemporaryDirectory() as td:
            fr = Path(td) / "repo"
            cf, mf = fr / "ggml/src/ggml-vulkan/ggml-vulkan.cpp", fr / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp"
            mf.parent.mkdir(parents=True)
            cf.write_text(ep._patch_amd_rdna2_ggml_vulkan_cpp(vk_cpp, w0), encoding="utf-8")
            mf.write_text(mv1, encoding="utf-8")
            a1, a1p, p1p = _mk_arch(g_q8, 6.4), Path(td) / "arch1.json", Path(td) / "arch1.patch"
            a1.save(a1p)
            with mock.patch("tools.sandrune.evolve.export_patch.REPO_ROOT", fr):
                ep.export_amd_rdna2_patch(a1p, p1p, min_speedup_pct=3.0, require_hardware=True)
                self.assertEqual(p1p.read_text(encoding="utf-8"), "")
                fwp, fws, fwa = fw.export_verified_flywheel_patch(a1, rdna2, Path(td) / "fw_noop.patch", min_speedup_pct=3.0, repo_root=fr, require_hardware=True)
                self.assertTrue(fwp is not None and fws is not None and fwa)
                a2p, p2p = Path(td) / "arch2.json", Path(td) / "arch2.patch"
                _mk_arch(g_q8_h, 7.8).save(a2p)
                ep.export_amd_rdna2_patch(a2p, p2p, min_speedup_pct=3.0, require_hardware=True)
            p2t = p2p.read_text(encoding="utf-8")
            self.assertTrue("MMVQ_Q8_HOIST" in p2t and "mmvq_spec = { 64u, 6u, i + 1, 2u };" in p2t)


class TestMetalEvolution(unittest.TestCase):
    def test_metal_matrix_and_scalar_tail(self):
        for dtype, sc in (("f16", "half"), ("f32", "float")):
            for tile, tg in ((32, 128), (64, 256), (64, 512)):
                with self.subTest(dtype=dtype, tile=tile, tg=tg):
                    src = msl.emit_msl(ks.KernelGenome("mul_mm_scalar", dtype, "apple_m1_metal", bm=tile, bn=tile, bk=32, block_size=tg, f16acc=0))
                    self.assertTrue(src.isascii() and "#include <metal_simdgroup_matrix>" in src
                                    and "row0 + BM <= m && col0 + BN <= n && (k & (BK - 1)) == 0u" in src)
                    fast, tail = src.split("return;")
                    assert_all_in(self, fast, ("simdgroup_float8x8 acc", f"simdgroup_{sc}8x8 mb", f"threadgroup {sc} sh_a", f"threadgroup {sc} sh_b",
                                               f"device const {sc}4 *)(a + ulong(row) * ulong(k)", f"device const {sc}4 *)(b + ulong(col) * ulong(k)",
                                               "simdgroup_multiply_accumulate(acc[ci][ri], mb[ci], ma[ri]", "simdgroup_store(acc[ci][ri], out + ulong(col0"))
                    self.assertEqual(fast.count("threadgroup_barrier(mem_flags::mem_threadgroup)"), 2)
                    self.assertNotRegex(fast.split("for (uint start")[1], r"[%/]")
                    assert_all_in(self, tail, ("if(row>=m || col>=n) continue;", "j<min(start+BK,k)", "a[ulong(row)*ulong(k)+j]", "out[ulong(col)*ulong(m)+row]=float(sum);"))

    def test_metal_matrix_layout_limits(self):
        g = ks.KernelGenome("mul_mm_scalar", "f16", "apple_m1_metal", bm=64, bn=64, bk=32, block_size=256, f16acc=0)
        for ch in (dict(f16acc=1), dict(bm=8), dict(bn=8), dict(bk=4), dict(bm=24), dict(bn=48), dict(bk=24),
                   dict(block_size=96), dict(block_size=128), dict(bm=16, bn=16), dict(quant_type="f32", bk=128), dict(bk=256)):
            with self.subTest(changes=ch):
                src = msl.emit_msl(replace(g, **ch))
                self.assertTrue("metal_simdgroup_matrix" not in src and "simdgroup_multiply_accumulate" not in src
                                and "threadgroup_barrier" not in src and "out[ulong(col)*ulong(m)+row]=float(sum);" in src)
        for dt, bk in (("f16", 128), ("f32", 64)):
            self.assertIn("simdgroup_store", msl.emit_msl(replace(g, quant_type=dt, bk=bk)))
        for bm, bn in ((64, 64), (16, 128), (128, 16)):
            sgr, sgc, rm, rn = msl._simdgroup_mm_layout(g, bm, bn, 32)
            self.assertEqual((sgr * sgc, sgr * rm * 8, sgc * rn * 8), (8, bm, bn))
            self.assertLessEqual(rm * rn, 8)

    def test_native_profiles_and_msl(self):
        for key, bw in (("a17_pro", 51.2), ("a18_pro", 60.), ("m1", 68.25), ("m4", 120.)):
            prof = dp.get_device_profile("apple_" + key + "_metal")
            self.assertEqual((fw.canonical_export_device_name(prof), prof.driver_backend, prof.warp_size, prof.max_shmem_bytes, prof.peak_bw_gbs, prof.coopmat_support),
                             (prof.name, "apple_metal", 32, 32768, bw, False))
            with self.assertRaises(ValueError):
                fw.cert_profile_for_device(prof)
            for op in ("mul_mm_scalar", "mul_mat_vec_fp"):
                g = ks.KernelGenome(op, "f16", prof.name)
                src = msl.emit_msl(g)
                self.assertTrue(src.isascii() and "kernel void candidate" in src and "using Acc = half" in src
                                and "ulong(row)*ulong(k)" in src and "out[ulong(col)*ulong(m)+row]=float(sum);" in src
                                and ("simd_sum" in src) == (op == "mul_mat_vec_fp"))
                self.assertIn("using Acc = float", msl.emit_msl(replace(g, quant_type="f32", f16acc=0)))
                self.assertIn("using Acc = float", msl.emit_msl(replace(g, f16acc=0)))
                if op == "mul_mat_vec_fp":
                    assert_all_in(self, src, ("if ((k & 7u) == 0u)", "device const half4 *a4", "device const half4 *b4",
                                              "half4 acc0 = half4(0), acc1 = half4(0);", "uint idx = j << 1u;", "else if ((k & 3u) == 0u)", "else {"))
                    self.assertIn("float4 acc0 = float4(0), acc1 = float4(0);", msl.emit_msl(replace(g, f16acc=0)))
                    f32s = msl.emit_msl(replace(g, quant_type="f32", f16acc=0))
                    self.assertTrue("device const float4 *a4" in f32s and "device const float4 *b4" in f32s and "(k & 7u)" not in f32s)
                self.assertNotEqual(src, msl.emit_msl(replace(g, block_size=256)))
                for bad_kw in ({"quant_type": "f32", "f16acc": 1}, {"block_size": 33}, {"quant_type": "q4_K"}):
                    with self.assertRaises(ValueError):
                        msl.emit_msl(replace(g, **bad_kw))

    def test_independent_axes_and_thresholds(self):
        prof = dp.get_device_profile("apple_a17_pro_metal")
        diag = lambda r, comp=False, att=True, noisy=False, pool=128: fw.diagnose_ceiling_gap(
            prof, "mul_mm_scalar", "f16", 2048, 512, 4096, 1000 / r,
            bytes_moved=1e6 if comp else 32e6, flops=2e9 if comp else 1e6,
            measured_stream_bw_gbs=32., measured_peak_tflops=2.,
            roof_receipt=metal_fixture() if att else None, cold_pool_bytes=pool << 20,
            samples_us=[1000 / r] * 10 + [(1000 / r) * (1.1 if noisy else 1)],
        )
        uc = diag(1., att=False)
        self.assertEqual((uc.ceiling_proven or uc.floor_met or uc.goal_met, uc.calibration_status, uc.roof_verdict),
                         (False, "uncalibrated_no_independent_roof", "uncalibrated"))
        for comp in (True, False):
            self.assertEqual(diag(.995, comp).roof_verdict, "floor_met")
            self.assertTrue(diag(1., comp).ceiling_proven)
            self.assertEqual((diag(1., comp, noisy=True).roof_verdict, diag(1.006, comp).roof_verdict, diag(1., comp, pool=16).ceiling_proven),
                             ("unresolved", "anomaly_over_100", False))

    def test_vulkan_receipt_requires_corresponding_samples(self):
        args = (dp.get_device_profile("intel_uhd_gen9"), "mul_mat_vec_fp", "f32", 4096, 1, 4096, 1000.)
        kw = dict(roof_receipt=metal_fixture("vulkan"), cold_pool_bytes=256 << 20, bytes_moved=32e6, flops=1e6)
        self.assertFalse(fw.diagnose_ceiling_gap(*args, **kw).ceiling_proven)
        self.assertTrue(fw.diagnose_ceiling_gap(*args, **kw, samples_us=[1000.] * 11).ceiling_proven)
        with self.assertRaises(ValueError):
            fw.diagnose_ceiling_gap(*args, **kw, samples_us=[999.] * 11)

    def test_profile_and_pair_mismatches(self):
        for backend, profile in (("vulkan", "nvidia_turing"), ("metal", "apple_a17_pro_metal")):
            data = metal_fixture(backend)
            pair = dict(ok=True, a_parity_ok=True, b_parity_ok=True, ab_parity_ok=True, timing_source="gpu_timestamp",
                        device_name=data["device"]["name"], device_uuid=data["device"]["device_uuid"], generated_at=data["generated_at"])
            rcpt = dict(device=profile, backend=backend, eval_kind="hardware", map_elites_abba=pair,
                        map_elites_best=dict(feasible=True, eval_kind="hardware"))
            for f in ("a_parity_ok", "b_parity_ok", "ab_parity_ok"):
                pair[f] = False
                self.assertFalse(ev_cli._ceiling_report(rcpt, data, backend)["ceiling_proven"])
                pair[f] = True
            self.assertEqual(ev_cli._ceiling_report(dict(rcpt, backend="metal" if backend == "vulkan" else "vulkan"), data, backend)["calibration_status"],
                             "uncalibrated_backend_mismatch")
            if backend == "vulkan":
                for vid, nm in ((0x8086, "Intel UHD Graphics 630"), (0x10de, "GeForce RTX 4090")):
                    data["device"].update(vendor_id=vid, name=nm)
                    pair["device_name"] = nm
                    self.assertEqual(ev_cli._ceiling_report(rcpt, data, backend)["calibration_status"], "uncalibrated_profile_device_mismatch")
                data["device"]["name"] = pair["device_name"] = "GeForce RTX 2060"
            pair["generated_at"] = "2000-01-01T00:00:00Z"
            with self.assertRaises(RuntimeError):
                ev_cli._ceiling_report(rcpt, data, backend)

    def test_cli_calibrates_fresh_pair_and_rechecks_archive(self):
        self._check_metal_campaign(bootstrapped=False)

    def test_unseen_metal_bootstrap_and_campaign(self):
        self._check_metal_campaign(bootstrapped=True)

    def _check_metal_campaign(self, *, bootstrapped):
        data = metal_fixture()
        if bootstrapped:
            data["device"].update(name="Apple M5 Max GPU", device_uuid="123456789ABCDEF0" * 2,
                                  max_workgroup_size=512, max_shmem_bytes=32768, subgroup_size=32, recommended_working_set_bytes=8 << 30)
            data["slc_bytes"] = 64 << 20
        us = (4096 * 4096 * 2 + 4096 * 6) / 32000
        var = dict(median_us=us, gflops=2 * 4096**2 / us / 1000, nmse=0., parity_ok=True)
        pair = dict(a=var, b=var, ab_parity_ok=True, max_ab_diff=0., speedup_pct=0., samples_a_us=[us] * 11, samples_b_us=[us] * 11,
                    cold_pool_bytes=128 << 20, cache_assisted=False, device_uuid=data["device"]["device_uuid"].lower(),
                    device_name=data["device"]["name"], timing_source="gpu_timestamp")

        def runner(cmd, **kw):
            opts, pwr = dict(zip(cmd[1::2], cmd[2::2])), dict(thermal_state=0, low_power=False)
            res = dict(pair, mode="abba", generated_at=data["generated_at"], op=opts["--op"], invocation_id=opts["--invocation-id"],
                       dtype="f16", m=4096, n=1, k=4096, seed=42, device_index=0, dispatch_geometry={}, baab_alternation=True,
                       cold_pool_slots=4, cold_pool_visited_slots=4, cold_pool_mib=128, effective_iters=12,
                       working_set_bytes=(128 << 20) + 4096 * 6, slc_bytes=data["slc_bytes"],
                       power_before=pwr, power_after=pwr, throttled=False, low_power=False)
            for k, suf in (("a", ""), ("b", "-b")):
                res[f"source_{k}_sha256"] = hashlib.sha256(Path(opts["--source" + suf]).read_bytes()).hexdigest()
                res["dispatch_geometry"][k] = {nm: int(opts["--" + nm + suf]) for nm in ("tg", "bm", "bn")}
            return json.dumps(res)

        with tempfile.TemporaryDirectory() as td:
            arch_p, roof_p = Path(td) / "archive.json", Path(td) / "roof.json"
            roof_p.write_text(json.dumps(data))
            common = ["--backend", "metal", "--archive", str(arch_p)]
            attached = common + ["--roof-receipt", str(roof_p)]
            if bootstrapped:
                sealed = Path(td) / "sealed.json"
                bs.run_bootstrap(probe_json=roof_p, out_profile=sealed)
                prof = bs.load_sealed_profile(sealed)[0]
                self.assertEqual((prof.slc_bytes, prof.max_workgroup_size, prof.peak_fp16_tflops), (64 << 20, 512, 2.0))
                self.assertTrue(dp.matches_roof_device(prof, data["device"])
                                and dp.matches_roof_device(prof, dict(data["device"], name=" apple m5 max "))
                                and not dp.matches_roof_device(prof, dict(data["device"], device_uuid="f" * 32)))
                common.extend(["--profile", str(sealed)])
                attached.extend(["--profile", str(sealed)])

            cmd = ["evolve", *attached, "--op", "mul_mat_vec_fp", "--quant", "f16", "--device", "apple_a17_pro_metal",
                   "--n", "1", "--k", "4096", "--budget", "2", "--rounds", "11", "--no-random", "--metal-runner", "fixture"]
            with mock.patch("tools.sandrune.evolve.metal_campaign.subprocess.check_output", side_effect=runner), redirect_stdout(StringIO()) as out:
                ev_cli.main(cmd)
            self.assertTrue(json.loads(out.getvalue())["ceiling_proven"])
            orig = arch_p.read_bytes()
            with mock.patch("tools.sandrune.evolve.metal_campaign.subprocess.check_output", side_effect=runner), redirect_stdout(StringIO()) as out:
                self.assertEqual(ev_cli.main([f for f in cmd if f != "--no-random"]), 0)
            self.assertTrue(not json.loads(out.getvalue())["admitted"] and arch_p.read_bytes() == orig)

            calls: list = []

            def regress_final(c, **kw):
                calls.append(c)
                r = json.loads(runner(c))
                if len(calls) == 3:
                    su = us * 1.01
                    r["samples_b_us"] = [su] * len(r["samples_b_us"])
                    r["b"].update(median_us=su, gflops=var["gflops"] / 1.01)
                    r["speedup_pct"] = (us / su - 1) * 100
                return json.dumps(r)

            with mock.patch("tools.sandrune.evolve.metal_campaign.subprocess.check_output", side_effect=regress_final), redirect_stdout(StringIO()) as out:
                self.assertEqual(ev_cli.main(cmd), 0)
            self.assertTrue(not json.loads(out.getvalue())["admitted"] and arch_p.read_bytes() == orig)

            for ch in (
                lambda d: d.update(ab_parity_ok=False), lambda d: d["b"].update(parity_ok=False), lambda d: d["a"].update(parity_ok=False),
                lambda d: d["b"].update(gflops=9999.), lambda d: d.update(source_a_sha256="f" * 64), lambda d: d.update(source_b_sha256="f" * 64),
                lambda d: d.update(m=2048), lambda d: d.update(invocation_id="replay"), lambda d: d.update(baab_alternation=False),
                lambda d: d["dispatch_geometry"]["a"].update(tg=7), lambda d: d.update(throttled=True), lambda d: d["power_after"].update(low_power=True),
                lambda d: d.update(device_uuid="f" * 32), lambda d: d.update(device_name="Apple M5 Ultra GPU"),
                lambda d: d.update(timing_source="host_wall_clock"), lambda d: d.update(cache_assisted=True), lambda d: d.update(generated_at="2000-01-01T00:00:00Z"),
            ):
                calls = []
                with mock.patch("tools.sandrune.evolve.metal_campaign.subprocess.check_output",
                                side_effect=lambda c, _ch=ch, **kw: (calls.append(c), (r := json.loads(runner(c))), (_ch(r) if len(calls) == 3 else None), json.dumps(r))[-1]):
                    self.assertEqual(ev_cli.main(cmd), 2)
                self.assertEqual((len(calls), arch_p.read_bytes()), (3, orig))

            for flags, verd in ((common, "uncalibrated"), (attached, "goal_met")):
                with redirect_stdout(StringIO()) as out:
                    ev_cli.main(["archive-report", *flags])
                self.assertIn(f'"roof_verdict": "{verd}"', out.getvalue())
            data["device"]["device_uuid"] = "f" * 32
            roof_p.write_text(json.dumps(data))
            with redirect_stdout(StringIO()) as out:
                ev_cli.main(["archive-report", *attached])
            self.assertIn("uncalibrated_profile_device_mismatch" if bootstrapped else "uncalibrated_device_mismatch", out.getvalue())


class TestMapElitesAtomicSave(unittest.TestCase):
    def test_concurrent_saves_and_error_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ap, errs = Path(td) / "archive.json", []

            def writer(wid: int) -> None:
                try:
                    for i in range(15):
                        a = me.ConstrainedMapElitesArchive()
                        a.abba_receipts[f"w{wid}_{i}"] = {"ok": True, "i": i}
                        a.save(ap)
                except Exception as exc:
                    errs.append(exc)

            ths = [threading.Thread(target=writer, args=(w,)) for w in range(4)]
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            self.assertEqual((errs, bool(me.ConstrainedMapElitesArchive.load(ap).abba_receipts), list(Path(td).glob("*.tmp"))), ([], True, []))

            before = ap.read_bytes()
            other = me.ConstrainedMapElitesArchive()
            other.abba_receipts["corrupt"] = {"ok": False}
            with mock.patch("tools.sandrune.sandrune_common.os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
                other.save(ap)
            self.assertEqual((ap.read_bytes(), list(Path(td).glob("*.tmp")), os.path.exists(ap.with_suffix(".tmp"))), (before, [], False))


if __name__ == "__main__":
    unittest.main()
