"""Unit & property tests for Sandrune-Evolve GF(2) layout engine & Constrained MAP-Elites."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tools.sandrune.evolve.device_profiles import (
    DEVICE_PROFILES,
    compute_occupancy,
    get_device_profile,
)
from tools.sandrune.evolve.gf2_layout import (
    CuTeSwizzle,
    GeneralShearGF2,
    GF2Matrix,
    TileFragSwizzleGF2,
    WarpLanePermGF2,
    enumerate_gf2_candidates,
    simulate_coalesced_uvec4,
    simulate_shmem_bank_conflicts,
    verify_layout_bijection_and_bounds,
)
from tools.sandrune.evolve.glsl_emitter import emit_and_compile
from tools.sandrune.evolve.hardware_eval import (
    REMOTE_HOST,
    _vk_env_and_device_args,
    assert_safe_target,
    estimate_vram_mib,
)
from tools.sandrune.evolve.kernel_space import (
    KernelGenome,
    baseline_genome,
    crossover,
    is_falsified_on_device,
    mutate,
)
from tools.sandrune.evolve.map_elites import (
    ArchiveEntry,
    ConstrainedMapElitesArchive,
    regime_key,
)
from tools.sandrune.evolve.static_prefilter import (
    compute_exact_shmem_bytes,
    static_prefilter,
)


class TestGF2Layout(unittest.TestCase):
    def test_cute_swizzle_bijection_and_involution(self) -> None:
        swz = CuTeSwizzle(3, 1, 2, 5, 5)
        mat = swz.to_matrix()
        self.assertTrue(mat.is_invertible())
        self.assertEqual(mat.inverse().rows, mat.rows)
        seen = set()
        for r in range(32):
            for c in range(32):
                r1, c1 = swz.apply_rc(r, c)
                r2, c2 = swz.apply_rc(r1, c1)
                self.assertEqual((r2, c2), (r, c))
                seen.add((r1, c1))
        self.assertEqual(len(seen), 1024)
        self.assertTrue(verify_layout_bijection_and_bounds(swz, use_z3=False).passed)

    def test_general_shear_and_bank_conflict_elimination(self) -> None:
        shear = GeneralShearGF2(row_bits=5, col_bits=5, col_shear_masks=(1, 2, 4, 8, 16))
        mat = shear.to_matrix()
        self.assertTrue(mat.is_invertible())
        inv = mat.inverse()
        self.assertTrue(inv.matmul(mat).is_identity())

        tur = get_device_profile("nvidia_turing")
        lin = CuTeSwizzle(0, 0, 0, 5, 5)
        swz5 = CuTeSwizzle(5, 0, 0, 5, 5)
        rep_lin = simulate_shmem_bank_conflicts(lin, tur, 32, 32, 32, 4, vec_elems=1)
        rep_swz = simulate_shmem_bank_conflicts(swz5, tur, 32, 32, 32, 4, vec_elems=1)
        self.assertGreater(rep_lin.read_conflicts, 0)
        self.assertEqual(rep_swz.read_conflicts, 0)
        self.assertEqual(rep_swz.write_conflicts, 0)

        # AGX broadcast TG-SRAM reports zero conflicts even without swizzle
        agx = get_device_profile("apple_agx_m1")
        rep_agx = simulate_shmem_bank_conflicts(lin, agx, 128, 32, 32, 4)
        self.assertEqual(rep_agx.read_conflicts, 0)
        self.assertEqual(rep_agx.write_conflicts, 0)

    def test_warp_lane_perm_and_uvec4_coalescing(self) -> None:
        lp = WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2)
        self.assertTrue(lp.matrix.is_invertible())
        self.assertEqual(len({lp.apply(i) for i in range(32)}), 32)
        coal = simulate_coalesced_uvec4(lp, lanes_per_block=8, block_bytes=144, access_bytes=16, warp_size=32)
        self.assertTrue(coal.uvec4_aligned)
        self.assertIn("^", lp.to_glsl_expr("tid"))

    def test_frag_contiguity_and_enumeration(self) -> None:
        safe = TileFragSwizzleGF2(CuTeSwizzle(1, 3, 4, 7, 5), min_contiguous_elems=8)
        bad = TileFragSwizzleGF2(CuTeSwizzle(2, 0, 2, 7, 5), min_contiguous_elems=8)
        self.assertTrue(safe.is_coopmat_safe())
        self.assertFalse(bad.is_coopmat_safe())

        tur = get_device_profile("nvidia_turing")
        cands = enumerate_gf2_candidates(5, 5, tur, 32, 32, 4, vec_elems=1, min_m_base=0, top_k=5)
        self.assertTrue(len(cands) >= 1)
        self.assertLessEqual(cands[0][1].read_conflicts, rep_lin := simulate_shmem_bank_conflicts(CuTeSwizzle(0, 0, 0, 5, 5), tur, 32, 32, 32, 4, vec_elems=1).read_conflicts)
        _ = rep_lin


class TestDeviceProfilesAndFalsifications(unittest.TestCase):
    def test_turing_and_agx_occupancy_cliffs(self) -> None:
        tur = get_device_profile("nvidia_turing")
        occ_low = compute_occupancy(tur, 128, 64, 2112, 32)
        occ_cliff = compute_occupancy(tur, 128, 66, 2112, 32)
        self.assertGreater(occ_low.occupancy, occ_cliff.occupancy)

        agx = get_device_profile("apple_agx_m1")
        agx_hi = compute_occupancy(agx, 512, 89, 32768, 32)
        agx_cliff = compute_occupancy(agx, 128, 255, 16384, 32)
        self.assertGreater(agx_hi.occupancy, agx_cliff.occupancy)

        cpu = get_device_profile("cpu_avx2_neon")
        cpu_occ = compute_occupancy(cpu, 8, 44, 3072, 8)
        self.assertGreater(cpu_occ.active_warps_per_sm, 0)

    def test_known_falsifications_enforced_per_vendor(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        agx_base = baseline_genome(agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertIsNone(is_falsified_on_device(agx_base, agx))
        self.assertIsNotNone(is_falsified_on_device(replace(agx_base, quant_type="bf16"), agx))
        self.assertIsNotNone(is_falsified_on_device(replace(agx_base, swizzle_a=CuTeSwizzle(1, 3, 4, 7, 5)), agx))

        # Localization: BF16 128x128 rule on AGX must NOT falsify unrelated NVIDIA Turing f16/q4_K
        tur = get_device_profile("nvidia_turing")
        tur_base = baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertIsNone(is_falsified_on_device(tur_base, tur))


class TestPrefilterEmitterArchiveSafety(unittest.TestCase):
    def test_exact_shmem_and_prefilter_invariants(self) -> None:
        tur = get_device_profile("nvidia_turing")
        agx = get_device_profile("apple_agx_m1")

        # Exact shmem matches observed hardware executable properties on Turing & AGX
        g_t_l = baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertEqual(compute_exact_shmem_bytes(g_t_l, tur), 18944)
        g_t_n32 = baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336)
        self.assertEqual(compute_exact_shmem_bytes(g_t_n32, tur), 5120)
        g_agx = baseline_genome(agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertEqual(compute_exact_shmem_bytes(g_agx, agx), 32768)

        # Fragment contiguity violation rejected cleanly before compilation
        bad_swz = replace(g_t_l, swizzle_a=CuTeSwizzle(1, 0, 4, 7, 5), origin="bad_frag")
        ver = static_prefilter(bad_swz, tur, compile_spirv=False)
        self.assertFalse(ver.passed)
        self.assertEqual(ver.stage_failed, "stage1_invariants")

    def test_glsl_emitter_ascii_and_roundtrip_mutation(self) -> None:
        import random
        from tools.sandrune.evolve.glsl_emitter import find_glslc, find_spirv_dis, find_spirv_val

        compiler_bin = find_glslc()
        self.assertIsNotNone(compiler_bin)
        self.assertIsNotNone(find_spirv_val(compiler_bin))
        self.assertIsNotNone(find_spirv_dis(compiler_bin))

        rng = random.Random(7)
        tur = get_device_profile("nvidia_turing")
        g1 = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        g2 = mutate(g1, rng, tur, n_cols=1)
        g3 = crossover(g1, g2, rng, tur)
        d = g3.to_dict()
        g3_rt = KernelGenome.from_dict(d)
        self.assertEqual(g3.genome_id(), g3_rt.genome_id())

        with tempfile.TemporaryDirectory() as td:
            em = emit_and_compile(replace(g1, k_unroll=2, use_hoist=1, block_size=64, num_rows=6), tur, out_dir=Path(td))
            self.assertTrue(em.spirv_valid, em.validation_msg)
            self.assertIsNotNone(em.stats)
            txt = em.glsl_path.read_text(encoding="utf-8")
            self.assertTrue(all(ord(c) < 128 for c in txt))

    def test_archive_dominance_and_serialization(self) -> None:
        tur = get_device_profile("nvidia_turing")
        g = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        rk = regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        arch = ConstrainedMapElitesArchive()

        e_stat = ArchiveEntry(g, True, "static", 150.0, 0.0, 0.0, 44, 0, 0, 0.0, 1.0, (3, 0, 2), 150.0)
        e_infeas = ArchiveEntry(g, False, "hardware", -1e6, 500.0, 100.0, 66, 0, 0, 1.0, 0.5, (3, 0, 2), 150.0)
        e_hw = ArchiveEntry(g, True, "hardware", 420.0, 280.0, 420.0, 44, 0, 0, 1e-12, 1.0, (3, 0, 2), 150.0)

        self.assertTrue(arch.insert(rk, e_stat))
        self.assertFalse(arch.insert(rk, e_infeas))  # infeasible hardware never displaces feasible static
        self.assertTrue(arch.insert(rk, e_hw))      # feasible hardware dominates feasible static
        self.assertEqual(arch.best_entry(rk).fitness, 420.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "arch.json"
            arch.save(p)
            loaded = ConstrainedMapElitesArchive.load(p)
            self.assertEqual(loaded.best_entry(rk).genome.genome_id(), g.genome_id())

    def test_fleet_safety_vram_and_icd_isolation(self) -> None:
        for bad in ("blocked-host", "localhost", "127.0.0.1", ""):
            with self.assertRaises(RuntimeError):
                assert_safe_target(bad, 1)
        assert_safe_target(REMOTE_HOST, 1)
        self.assertLess(estimate_vram_mib("mul_mm_cm1", "q4_K", 4096, 512, 14336), 150.0)
        self.assertLess(estimate_vram_mib("mul_mat_vecq", "q8_0", 4096, 1, 14336), 150.0)
        self.assertGreater(estimate_vram_mib("mul_mm_cm1", "f16", 4096, 512, 14336), 150.0)
        env, dev_args = _vk_env_and_device_args(1)
        self.assertIn("nvidia_icd.json", env)
        self.assertEqual(dev_args, ["--device-match", "NVIDIA"])
        self.assertEqual(len(DEVICE_PROFILES), 11)

    def test_crossover_resets_mismatched_swizzle_and_bounds(self) -> None:
        import random

        tur = get_device_profile("nvidia_turing")
        pa = replace(
            baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336),
            bm=32,
            bn=32,
            bk=64,
            wm=16,
            wn=16,
            block_size=128,
            swizzle_a=CuTeSwizzle(1, 4, 4, 5, 5),
            swizzle_b=None,
        )
        pb = replace(
            pa,
            bk=32,
            swizzle_a=None,
        )
        rng = random.Random(1)
        for _ in range(10):
            child = crossover(pa, pb, rng, tur)
            if child.bk == 32 and child.swizzle_a is not None:
                self.assertLessEqual(1 << (child.swizzle_a.m_base + child.swizzle_a.b_bits), child.bk // 2)
        ver_bad = static_prefilter(replace(pa, bk=32), tur, compile_spirv=False)
        self.assertFalse(ver_bad.passed)
        self.assertEqual(ver_bad.stage_failed, "stage1_invariants")

    def test_static_prefilter_agx_non_aliased_and_b_swizzle(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        g_agx = baseline_genome(agx, "mul_mm_cm1", "q8_0", 4096, 512, 14336)
        g_no_alias = replace(g_agx, stage_alias_buf_a=0)
        self.assertEqual(compute_exact_shmem_bytes(g_no_alias, agx), 34816)
        ver = static_prefilter(g_no_alias, agx, compile_spirv=False)
        self.assertFalse(ver.passed)
        self.assertEqual(ver.stage_failed, "stage2_shmem")

        g_b_swz = replace(g_agx, swizzle_b=CuTeSwizzle(2, 3, 2, 6, 6))
        ver_b = static_prefilter(g_b_swz, agx, compile_spirv=False)
        self.assertFalse(ver_b.passed)
        self.assertEqual(ver_b.stage_failed, "stage1_invariants")

        # Turing >255 VGPR detection is NOT clamped to 255
        tur = get_device_profile("nvidia_turing")
        g_t_huge = replace(
            baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336),
            block_size=32, bm=128, bn=128, wm=128, wn=128, f16acc=0, stage_alias_buf_a=0,
        )
        ver_t = static_prefilter(g_t_huge, tur, compile_spirv=False, require_zero_spills=True)
        self.assertFalse(ver_t.passed)
        self.assertEqual(ver_t.stage_failed, "stage4_spills")
        self.assertGreater(ver_t.est_vgprs, 255)
        self.assertGreater(ver_t.est_spills, 0)

    def test_warp_lane_perm_gf2_glsl_equivalence(self) -> None:
        perm = WarpLanePermGF2(lane_bits=2, matrix=GF2Matrix(2, (2, 1)))
        expr = perm.to_glsl_expr("tid")
        for tid in range(4):
            expected = perm.apply(tid)
            # Evaluate GLSL bitwise expression directly in Python
            actual = eval(expr.replace("u", ""), {"tid": tid})
            self.assertEqual(actual, expected)
        self.assertEqual([perm.apply(t) for t in range(4)], [0, 2, 1, 3])

    def test_export_patch_multisg_and_strict_gates(self) -> None:
        from tools.sandrune.evolve.export_patch import (
            export_turing_patch,
            select_turing_winner,
        )

        tur = get_device_profile("nvidia_turing")
        arch = ConstrainedMapElitesArchive()

        def add_win(op: str, quant: str, m: int, n: int, k: int, win_g: KernelGenome, spd: float) -> None:
            rk = regime_key("nvidia_turing", op, quant, m, n, k)
            arch.insert(rk, ArchiveEntry(win_g, True, "hardware", 900.0, 200.0, 900.0, 48, 0, 0, 1e-9, 0.8, (1, 0, 1), 900.0))
            arch.abba_receipts[rk] = {
                "map_elites_best": {"genome": win_g.to_dict(), "gflops": 900.0},
                "map_elites_abba": {
                    "ok": True,
                    "a_parity_ok": True,
                    "b_parity_ok": True,
                    "ab_parity_ok": True,
                    "speedup_pct": spd,
                    "ci95_low_pct": spd - 1.0,
                    "ci95_high_pct": spd + 1.0,
                },
                "random_search_control": {
                    "completed": True,
                    "abba_vs_baseline": {"speedup_pct": 1.0},
                },
            }

        base_q8 = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        win_q8 = replace(base_q8, block_size=128, num_rows=4, reduction="hybrid", k_unroll=1, use_hoist=0)
        base_q4k_n1 = baseline_genome(tur, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
        win_q4k_n1 = replace(base_q4k_n1, block_size=128, num_rows=4, reduction="hybrid", k_unroll=1, use_hoist=0)
        base_q4k_n4 = baseline_genome(tur, "mul_mat_vecq", "q4_K", 4096, 4, 14336)
        win_q4k_n4 = replace(base_q4k_n4, block_size=64, num_rows=4, reduction="subgroup_no_shmem", k_unroll=2, use_hoist=1)

        add_win("mul_mat_vecq", "q8_0", 4096, 1, 14336, win_q8, 16.0)
        add_win("mul_mat_vecq", "q4_K", 4096, 1, 14336, win_q4k_n1, 6.5)
        add_win("mul_mat_vecq", "q4_K", 4096, 4, 14336, win_q4k_n4, 31.1)

        # Verify strict gates reject ab_parity_ok=False and incomplete random search
        rk_q8 = regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        arch.abba_receipts[rk_q8]["map_elites_abba"]["ab_parity_ok"] = False
        self.assertIsNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))
        arch.abba_receipts[rk_q8]["map_elites_abba"]["ab_parity_ok"] = True
        arch.abba_receipts[rk_q8]["random_search_control"]["completed"] = False
        self.assertIsNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))
        arch.abba_receipts[rk_q8]["random_search_control"]["completed"] = True

        with tempfile.TemporaryDirectory() as td:
            import subprocess
            arch_p = Path(td) / "mock_arch.json"
            patch_p = Path(td) / "mock.patch"
            arch.save(arch_p)
            out = export_turing_patch(archive_path=arch_p, out_patch=patch_p)
            ptxt = out.read_text(encoding="utf-8")
            self.assertIn("vk_device_architecture::NVIDIA_TURING", ptxt)
            self.assertIn("mmvq_spec[0] = 64u", ptxt)
            self.assertIn("MMVQ_K_UNROLL", ptxt)
            self.assertIn("MMVQ_ALLOW_HOIST", ptxt)
            self.assertIn("GGML_TYPE_Q8_0", ptxt)
            self.assertIn("GGML_TYPE_Q4_K", ptxt)
            self.assertIn("gl_SubgroupInvocationID", ptxt)
            self.assertIn("+    if (b_type == GGML_TYPE_Q8_1 && !ctx->device->tunables.agx_tuning_disabled &&", ptxt)
            self.assertIn("+        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;", ptxt)
            self.assertGreater(ptxt.index("dmmv_wg = DMMV_WG_SIZE_LARGE;"), 0)
            self.assertGreater(
                ptxt.index("+        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;"),
                ptxt.index("dmmv_wg = DMMV_WG_SIZE_LARGE;"),
            )
            repo_root = Path(__file__).resolve().parents[3]
            chk = subprocess.run(
                ["git", "apply", "--check", str(patch_p)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_export_patch_rejects_e2e_falsified_surrogate(self) -> None:
        from tools.sandrune.evolve.export_patch import (
            record_e2e_kill_gate_feedback,
            select_turing_winner,
        )

        tur = get_device_profile("nvidia_turing")
        arch = ConstrainedMapElitesArchive()
        base_q8 = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        win_q8 = replace(base_q8, block_size=64, num_rows=2, reduction="subgroup_no_shmem", k_unroll=1, use_hoist=0)
        rk = regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        arch.insert(rk, ArchiveEntry(win_q8, True, "hardware", 475.1, 200.0, 475.1, 31, 0, 0, 1e-9, 1.0, (3, 0, 2), 475.1))
        arch.abba_receipts[rk] = {
            "map_elites_best": {"genome": win_q8.to_dict(), "gflops": 475.1},
            "map_elites_abba": {
                "ok": True,
                "a_parity_ok": True,
                "b_parity_ok": True,
                "ab_parity_ok": True,
                "speedup_pct": 17.98,
                "ci95_low_pct": 17.1,
                "ci95_high_pct": 18.8,
            },
            "random_search_control": {
                "completed": True,
                "abba_vs_baseline": {"speedup_pct": 10.95},
            },
        }
        self.assertIsNotNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))

        # Recording E2E Kill-Gate failure for win_q8 blocks promotion
        updated = record_e2e_kill_gate_feedback(
            arch,
            [{
                "regime": rk,
                "genome_id": win_q8.genome_id(),
                "passed": False,
                "e2e_abba_speedup_pct": -3.42,
                "stock_us": 250.16,
                "patched_us": 259.02,
                "reason": "E2E test-backend-ops KHR_coopmat speedup -3.42% < 5.0% Kill Gate",
            }],
        )
        self.assertEqual(updated, 1)
        self.assertIsNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))

        # Older E2E rejection with a different genome_id must NOT block a newly evolved winner
        arch.abba_receipts[rk]["e2e_kill_gate"]["genome_id"] = "0000000000000000"
        self.assertIsNotNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))

    def test_exported_production_genome_identity(self) -> None:
        from tools.sandrune.evolve.export_patch import exported_production_genome

        tur = get_device_profile("nvidia_turing")
        g = replace(
            baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336),
            block_size=512, bm=128, bn=32, bk=64, wm=16, wn=16, wmiter=2,
            shmem_pad=8, k_loop_unroll=0, load_unroll=1, origin="mutated",
        )
        self.assertEqual(g.genome_id(), "67cc2224d9b56614")
        g_exp = exported_production_genome(g)
        self.assertEqual(g_exp.genome_id(), "876062c2f8f6e689")
        self.assertEqual(g_exp.shmem_pad, 4)
        self.assertEqual(g_exp.k_loop_unroll, 1)
        self.assertEqual((g_exp.bm, g_exp.bn, g_exp.bk, g_exp.wm, g_exp.wn), (128, 32, 64, 16, 16))

    def test_collect_archive_gf2_specs_includes_controls(self) -> None:
        from tools.sandrune.evolve.cli import _collect_archive_gf2_specs

        tur = get_device_profile("nvidia_turing")
        arch = ConstrainedMapElitesArchive()
        rnd_g = replace(
            baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336),
            bm=64, bn=32, bk=32, wm=32, wn=16, swizzle_a=CuTeSwizzle(1, 3, 4, 6, 4), origin="random",
        )
        rk = regime_key("nvidia_turing", "mul_mm_cm1", "q4_K", 4096, 32, 14336)
        arch.abba_receipts[rk] = {
            "random_search_control": {"best_genome": rnd_g.to_dict()},
        }
        specs = _collect_archive_gf2_specs(arch)
        names = [s["name"] for s in specs]
        self.assertTrue(any("rnd_mul_mm_cm1_swz_a_1_3_4_64x32" in nm for nm in names))

    def test_kill_gate_vram_telemetry_fail_closed(self) -> None:
        from tools.sandrune.evolve.verify_kill_gate import (
            _parse_vram_telemetry,
            _suite_vram_ok,
        )

        # Missing monitor output or 0 samples MUST fail closed
        self.assertEqual(_parse_vram_telemetry("414/414 tests passed", 5427), (0, 0, -1))
        self.assertEqual(_parse_vram_telemetry("__VRAM_SAMPLES__=0\n__VRAM_PEAK_MIB__=5427", 5427), (0, 0, -1))
        self.assertFalse(_suite_vram_ok({"vram_samples": 0, "vram_peak_mib": 5427, "vram_peak_delta_mib": 0}))
        self.assertFalse(_suite_vram_ok({"vram_samples": 10, "vram_peak_mib": 0, "vram_peak_delta_mib": -1}))

        # Valid live sample peak < 150 MiB passes
        s, pk, d = _parse_vram_telemetry("__VRAM_SAMPLES__=42\n__VRAM_PEAK_MIB__=5519", 5427)
        self.assertEqual((s, pk, d), (42, 5519, 92))
        self.assertTrue(_suite_vram_ok({"vram_samples": s, "vram_peak_mib": pk, "vram_peak_delta_mib": d}))

        # Peak delta >= 150 MiB fails closed
        s2, pk2, d2 = _parse_vram_telemetry("__VRAM_SAMPLES__=42\n__VRAM_PEAK_MIB__=5577", 5427)
        self.assertEqual((s2, pk2, d2), (42, 5577, 150))
        self.assertFalse(_suite_vram_ok({"vram_samples": s2, "vram_peak_mib": pk2, "vram_peak_delta_mib": d2}))

    def test_intel_uhd_gen9_scalar_baseline_prefilter_and_safety(self) -> None:
        from tools.sandrune.evolve.glsl_emitter import mul_mm_b_type
        from tools.sandrune.evolve.hardware_eval import _ps_conflict_filter

        intel = get_device_profile("intel_uhd_gen9")
        self.assertEqual(intel.warp_size, 32)
        self.assertEqual(intel.max_regs_per_thread, 128)

        # Legacy pre-evolve Intel Gen9 32x32 / 64x64 tiles match historical shmem (4352 B and 8704 B) and flag spill risk (>128 GRFs)
        legacy_s = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=32, warp_size=32, bm=32, bn=32, bk=32,
            wm=32, wn=32, wmiter=2, tm=2, tn=2, tk=1,
            shmem_pad=1, b_row_major=0, stage_alias_buf_a=0, f16acc=1, aligned=1,
        )
        legacy_m = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=128, warp_size=32, bm=64, bn=64, bk=32,
            wm=32, wn=32, wmiter=2, tm=4, tn=2, tk=1,
            shmem_pad=1, b_row_major=0, stage_alias_buf_a=0, f16acc=1, aligned=1,
        )
        self.assertEqual(compute_exact_shmem_bytes(legacy_s, intel), 4352)
        self.assertEqual(compute_exact_shmem_bytes(legacy_m, intel), 8704)
        self.assertEqual(mul_mm_b_type(legacy_m, intel), "f32")

        vs = static_prefilter(legacy_s, intel, 4096, 32, 4096, compile_spirv=False, require_zero_spills=True)
        vm = static_prefilter(legacy_m, intel, 4096, 64, 4096, compile_spirv=False, require_zero_spills=True)
        self.assertFalse(vs.passed)
        self.assertFalse(vm.passed)
        self.assertEqual(vs.stage_failed, "stage4_spills")
        self.assertEqual(vm.stage_failed, "stage4_spills")

        # Synced origin/main Intel Gen9 baselines use zero-spill 128x32 / 128x64 tiles with k_loop_unroll=0
        g_s = baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 32, 4096)
        g_m = baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        self.assertEqual((g_s.bm, g_s.bn, g_s.bk, g_s.k_loop_unroll), (128, 32, 32, 0))
        self.assertEqual((g_m.bm, g_m.bn, g_m.bk, g_m.k_loop_unroll), (128, 64, 64, 0))
        self.assertTrue(static_prefilter(g_s, intel, 4096, 32, 4096, compile_spirv=False, require_zero_spills=True).passed)
        self.assertTrue(static_prefilter(g_m, intel, 4096, 64, 4096, compile_spirv=False, require_zero_spills=True).passed)

        # Lowered zero-spill 8-warp 64x64 candidate passes prefilter, glslc, and spirv-val cleanly
        low_reg = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=256, warp_size=32, bm=64, bn=64, bk=32,
            wm=16, wn=32, wmiter=1, tm=4, tn=2, tk=1,
            shmem_pad=0, b_row_major=0, stage_alias_buf_a=0,
            f16acc=1, aligned=1, k_loop_unroll=1, load_unroll=1,
            swizzle_a=CuTeSwizzle(3, 0, 1, 6, 4), swizzle_b=CuTeSwizzle(3, 0, 1, 6, 4),
        )
        with tempfile.TemporaryDirectory() as td:
            spv_td = Path(td)
            v_ok = static_prefilter(low_reg, intel, 4096, 64, 4096, compile_spirv=True, require_zero_spills=True, out_dir=spv_td)
            self.assertTrue(v_ok.passed, v_ok.reason)
            self.assertIsNotNone(v_ok.emitted)
            assert v_ok.emitted is not None
            self.assertTrue(v_ok.emitted.spirv_valid, v_ok.emitted.validation_msg)
            self.assertLessEqual(v_ok.est_vgprs, 128)

            # Also validate f16 scalar swizzle emission + spirv-val
            low_f16 = replace(low_reg, quant_type="f16")
            v_f16 = static_prefilter(low_f16, intel, 4096, 64, 4096, compile_spirv=True, require_zero_spills=True, out_dir=spv_td)
            self.assertTrue(v_f16.passed, v_f16.reason)

        # Bad scalar TM (odd) or bad f16 BK=64 rejected at Stage 1
        bad_tm = replace(low_reg, tm=3)
        self.assertEqual(static_prefilter(bad_tm, intel, compile_spirv=False).stage_failed, "stage1_invariants")
        bad_bk = replace(low_f16, bk=64)
        self.assertEqual(static_prefilter(bad_bk, intel, compile_spirv=False).stage_failed, "stage1_invariants")

        # Symmetric conflict filter + isolated Vulkan0 ICD env
        self.assertIn("Vulkan1", _ps_conflict_filter(0))
        self.assertIn("Vulkan0", _ps_conflict_filter(1))
        env0, args0 = _vk_env_and_device_args(0)
        self.assertIn("intel_icd.json", env0)
        self.assertEqual(args0, ["--device-match", "Intel"])

    def test_intel_uhd_gen9_sg_slm_ai_export_and_anv_prof_parsing(self) -> None:
        import subprocess
        from tools.sandrune.evolve.export_patch import (
            _patch_intel_ggml_vulkan_cpp,
            _patch_mul_mm_comp_intel,
            export_intel_gen9_patch,
            exported_production_genome,
            get_verified_intel_gen9_winners,
        )
        from tools.sandrune.evolve.verify_kill_gate import _build_provenance_sha256, _parse_perf_and_prof

        intel = get_device_profile("intel_uhd_gen9")

        # 2D subgroup SLM AI ranks balanced 16x64 / 32x16 above skinny 64x8 and 8x64
        bal = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=256, warp_size=32, bm=128, bn=64, bk=64,
            wm=16, wn=64, wmiter=1, tm=4, tn=4, tk=1,
            shmem_pad=1, b_row_major=0, stage_alias_buf_a=0,
            f16acc=1, aligned=1, k_loop_unroll=0, load_unroll=1,
        )
        skinny_m = replace(bal, warp_size=16, wm=64, wn=8)
        skinny_n = replace(bal, warp_size=16, wm=8, wn=64)
        v_bal = static_prefilter(bal, intel, 4096, 64, 4096, compile_spirv=False)
        v_sm = static_prefilter(skinny_m, intel, 4096, 64, 4096, compile_spirv=False)
        v_sn = static_prefilter(skinny_n, intel, 4096, 64, 4096, compile_spirv=False)
        self.assertTrue(v_bal.passed and v_sm.passed and v_sn.passed)
        self.assertGreater(v_bal.static_score, v_sm.static_score)
        self.assertGreater(v_bal.static_score, v_sn.static_score)

        # exported_production_genome strips swizzles and fixes shmem_pad=1, load_unroll=1 while keeping k_loop_unroll
        swz_raw = replace(
            bal,
            shmem_pad=4,
            load_unroll=0,
            k_loop_unroll=0,
            b_row_major=1,
            stage_alias_buf_a=1,
            swizzle_a=CuTeSwizzle(3, 0, 1, 7, 5),
        )
        projected = exported_production_genome(swz_raw)
        self.assertEqual(projected.shmem_pad, 1)
        self.assertEqual(projected.load_unroll, 1)
        self.assertEqual(projected.b_row_major, 0)
        self.assertEqual(projected.stage_alias_buf_a, 0)
        self.assertEqual(projected.k_loop_unroll, 0)
        self.assertIsNone(projected.swizzle_a)
        self.assertIsNone(projected.swizzle_b)

        # Synthetic Intel Gen9 archive exports net-new distinct winners with ROLL_SCALAR_K, BK=64->32 clamp, and clean git apply
        # First confirm repeating baseline_genome is rejected as non-novel
        bal_alt = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=256, warp_size=32, bm=128, bn=64, bk=64,
            wm=32, wn=32, wmiter=1, tm=4, tn=2, tk=1,
            shmem_pad=1, b_row_major=0, stage_alias_buf_a=0,
            f16acc=1, aligned=1, k_loop_unroll=0, load_unroll=1,
        )
        small_alt = replace(
            bal_alt, block_size=128, warp_size=16, bm=128, bn=32, bk=32, wm=32, wn=16, wmiter=2, tm=2, tn=2
        )
        self.assertTrue(static_prefilter(bal_alt, intel, 4096, 64, 4096, compile_spirv=False).passed)
        self.assertTrue(static_prefilter(small_alt, intel, 4096, 32, 4096, compile_spirv=False).passed)

        arch = ConstrainedMapElitesArchive()
        for slot_q, m, n, k, w_g, spd in [
            ("q4_K", 4096, 64, 4096, bal_alt, 92.85),
            ("q4_K", 4096, 32, 4096, small_alt, 134.08),
            ("f16", 4096, 64, 4096, replace(bal_alt, quant_type="f16", bk=32), 83.39),
        ]:
            rk = regime_key("intel_uhd_gen9", "mul_mm_scalar", slot_q, m, n, k)
            base_g = baseline_genome(intel, "mul_mm_scalar", slot_q, m, n, k)
            arch.insert(rk, ArchiveEntry(
                genome=w_g, feasible=True, eval_kind="hardware",
                fitness=200.0, median_us=9000.0, gflops=200.0,
                reg_count=100, shmem_bytes=25344, stack_bytes=0, nmse=1e-4, occupancy=0.6,
                bd=(2, 2, 1), static_score=320.0,
            ))
            arch.abba_receipts[rk] = {
                "baseline": {"genome": base_g.to_dict()},
                "map_elites_best": {"genome": w_g.to_dict()},
                "map_elites_abba": {
                    "ok": True,
                    "speedup_pct": spd,
                    "ci95_low_pct": spd - 1.0,
                    "ci95_high_pct": spd + 1.0,
                    "a_parity_ok": True,
                    "b_parity_ok": True,
                    "ab_parity_ok": True,
                },
                "random_search_control": {"completed": True, "abba_vs_baseline": {"speedup_pct": 10.0}},
            }
        winners_map = get_verified_intel_gen9_winners(arch)
        self.assertEqual(set(winners_map.keys()), {"mm_m_q4k", "mm_s_q4k", "mm_m_f16"})

        from tools.sandrune.evolve.export_patch import select_intel_gen9_winner
        base_arch = ConstrainedMapElitesArchive()
        rk_same = regime_key("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        base_same = baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        base_arch.abba_receipts[rk_same] = {
            "map_elites_best": {"genome": base_same.to_dict()},
            "map_elites_abba": {"ok": True, "speedup_pct": 25.0, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True},
            "random_search_control": {"completed": True, "abba_vs_baseline": {"speedup_pct": 10.0}},
        }
        self.assertIsNone(select_intel_gen9_winner(base_arch, "mul_mm_scalar", "q4_K", 4096, 64, 4096))
        intel_guard = "device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled"
        with tempfile.TemporaryDirectory() as td:
            arch_path = Path(td) / "archive.json"
            arch.save(arch_path)
            out_patch = Path(td) / "intel_test.patch"
            res_patch = export_intel_gen9_patch(archive_path=arch_path, out_patch=out_patch)
            patch_txt = res_patch.read_text(encoding="utf-8")
            self.assertIn(intel_guard, patch_txt)
            self.assertIn("s_align          = 32;", patch_txt)
            self.assertIn("+            // Small tile (ABBA +134.08% on Intel UHD 630):", patch_txt)
            repo_root = Path(__file__).resolve().parents[3]
            live_cpp = (repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").read_text(encoding="utf-8")
            live_mm = (repo_root / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "mul_mm.comp").read_text(encoding="utf-8")
            self.assertEqual(live_cpp.count(intel_guard), 3)
            self.assertIn("ggml_vk_agx_bk64_safe(key.type_a)", live_cpp)
            self.assertIn("ROLL_SCALAR_K", live_cpp)
            self.assertIn("ROLL_SCALAR_K", live_mm)
            chk = subprocess.run(
                ["git", "apply", "--check", str(out_patch)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

        # Fresh unpatched tree test: all 3 Intel Gen9 guards + ROLL_SCALAR_K are emitted cleanly
        unpatched_cpp = (
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support) {\n"
            "        }\n"
            "    auto const &ggml_vk_mul_mm_spec = [&device, agx_pad0_sp](std::vector<uint32_t> spec, bool aligned) {\n"
            "        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n"
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n"
            "            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {\n"
            "            spec.push_back(0u);  // constantID=12: SHMEM_STRIDE_PAD = 0\n"
            "            spec.push_back(1u);  // constantID=13: APPLY_SLM_A_RESHAPE = true\n"
            "        } else if (agx_pad0_sp) {\n"
            "            spec.push_back(0u);\n"
            "            spec.push_back(0u);\n"
            "        }\n"
            "        return spec;\n"
            "    };\n"
            "\n"
            "    auto const &ggml_vk_mul_mm_spec_quant = [&device, agx_pad0_sp](std::vector<uint32_t> spec, bool aligned, uint32_t type) {\n"
            "        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n"
            "        spec.push_back(type);               // constantID=12: MmTypeA\n"
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n"
            "            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {\n"
            "            spec.push_back(0u);  // constantID=13: SHMEM_STRIDE_PAD = 0\n"
            "            spec.push_back(1u);  // constantID=14: APPLY_SLM_A_RESHAPE = true\n"
            "        } else if (agx_pad0_sp) {\n"
            "            spec.push_back(0u);\n"
            "            spec.push_back(0u);\n"
            "        }\n"
            "        return spec;\n"
            "    };\n"
            "            if (device->coopmat_support && ggml_vk_is_apple_agx_tuned(device->driver_id) &&\n"
            "                tc.warptile.size() > 3 && tc.warptile[3] == 64) {\n"
            "            }\n"
        )
        patched_cpp = _patch_intel_ggml_vulkan_cpp(unpatched_cpp, winners_map)
        self.assertEqual(patched_cpp.count(intel_guard), 3)
        self.assertIn("ggml_vk_agx_bk64_safe(key.type_a)", patched_cpp)
        self.assertIn("ROLL_SCALAR_K", patched_cpp)
        unpatched_mm = (
            "#else\n"
            "const uint SHMEM_STRIDE_PAD = 1;\n"
            "const bool APPLY_SLM_A_RESHAPE = false;\n"
            "#endif\n"
            "        [[unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {\n"
            "            // Load from shared into cache\n"
            "            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {\n"
            "                [[unroll]] for (uint j = 0; j < TM; j++) {\n"
            "                #if defined(DATA_A_F32) || defined(DATA_A_F16)\n"
            "                    cache_a[wsir * TM + j].xy = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i    ];\n"
            "                    cache_a[wsir * TM + j].zw = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i + 1];\n"
            "                #else\n"
            "                    cache_a[wsir * TM + j] = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + i];\n"
            "                #endif\n"
            "                }\n"
            "            }\n"
            "\n"
            "            [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {\n"
            "                [[unroll]] for (uint cc = 0; cc < TN; cc++) {\n"
            "                #if defined(DATA_A_F32) || defined(DATA_A_F16)\n"
            "                    cache_b.xy = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i    ];\n"
            "                    cache_b.zw = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i + 1];\n"
            "                #else\n"
            "                    cache_b = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + i];\n"
            "                #endif\n"
            "\n"
            "                    [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {\n"
            "                        [[unroll]] for (uint cr = 0; cr < TM / 2; cr++) {\n"
            "                            // [WNITER][TN][WMITER][TM / 2] -> [wsic][cc][wsir][cr]\n"
            "                            const uint sums_idx = (wsic * TN + cc) * WMITER * (TM / 2) + wsir * (TM / 2) + cr;\n"
            "                            sums[sums_idx] = dot_product_v2(cache_a[wsir * TM + 2 * cr], cache_a[wsir * TM + 2 * cr + 1], cache_b, sums[sums_idx]);\n"
            "                        }\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "\n"
            "        }\n"
        )
        patched_mm = _patch_mul_mm_comp_intel(unpatched_mm, winners_map)
        self.assertIn("layout(constant_id = 14) const bool ROLL_SCALAR_K = false;", patched_mm)
        self.assertIn("if (ROLL_SCALAR_K) {", patched_mm)

        # Build provenance hash invalidates --skip-build if either the patch OR an included Vulkan shader changes
        with tempfile.TemporaryDirectory() as td:
            fake_repo = Path(td)
            shader_inc = fake_repo / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "mul_mm_funcs.glsl"
            test_ops = fake_repo / "tests" / "test-backend-ops.cpp"
            patch_f = fake_repo / "cand.patch"
            shader_inc.parent.mkdir(parents=True, exist_ok=True)
            test_ops.parent.mkdir(parents=True, exist_ok=True)
            shader_inc.write_text("uint a_idx(uint m) { return m; }\n", encoding="utf-8")
            test_ops.write_text("// test-backend-ops\n", encoding="utf-8")
            patch_f.write_text("diff --git a/x b/x\n", encoding="utf-8")
            p0 = _build_provenance_sha256(patch_f, repo_root=fake_repo)
            shader_inc.write_text("uint a_idx(uint m) { return m ^ 1u; }\n", encoding="utf-8")
            p1 = _build_provenance_sha256(patch_f, repo_root=fake_repo)
            patch_f.write_text("diff --git a/x b/x\n+1\n", encoding="utf-8")
            p2 = _build_provenance_sha256(patch_f, repo_root=fake_repo)
            self.assertNotEqual(p0, p1)
            self.assertNotEqual(p1, p2)

        # Mesa ANV SANDRUNE_PROF parsing extracts registers, shmem, scratch, spill, fill, SIMD width
        sample_log = """
ggml_vulkan: pipeline stats for matmul_quant_f32_f16acc_aligned_1:
  Shader 0:
    Workgroup Memory Size: 25344
    Scratch Memory Size: 2048
    Max live registers: 179
    Spill Count: 75
    Fill Count: 159
    Max dispatch width: 8
  512073.25 us/run - 600800.00 GFLOP/run - 117.30 GFLOPS
"""
        parsed = _parse_perf_and_prof(sample_log)
        self.assertAlmostEqual(parsed["us"], 512073.25, places=2)
        self.assertAlmostEqual(parsed["gflops"], 117.30, places=2)
        self.assertEqual(len(parsed["pipelines"]), 1)
        p0 = parsed["pipelines"][0]
        self.assertEqual(p0["pipeline"], "matmul_quant_f32_f16acc_aligned_1")
        self.assertEqual(p0["reg_count"], 179)
        self.assertEqual(p0["shmem_bytes"], 25344)
        self.assertEqual(p0["stack_bytes"], 2048)
        self.assertEqual(p0["spill_count"], 75)
        self.assertEqual(p0["fill_count"], 159)
        self.assertEqual(p0["dispatch_width"], 8)

    def test_mutation_observability_and_cache_provenance(self) -> None:
        import hashlib
        from tools.sandrune.evolve.glsl_emitter import (
            compute_transitive_includes_sha256,
            emit_glsl_source,
        )
        from tools.sandrune.evolve.hardware_eval import (
            parse_abba_result_json,
            parse_eval_result_json,
        )

        tur = get_device_profile("nvidia_turing")
        intel = get_device_profile("intel_uhd_gen9")

        with tempfile.TemporaryDirectory() as td:
            out_d = Path(td)

            # 1. Q8_0 MMVQ use_hoist=1 vs use_hoist=0 changes both GLSL source and compiled SPIR-V
            q8_base = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
            q8_hoist = replace(q8_base, use_hoist=1, origin="mutated")
            src_h0, _, _, _ = emit_glsl_source(q8_base, tur)
            src_h1, _, _, _ = emit_glsl_source(q8_hoist, tur)
            self.assertNotEqual(src_h0, src_h1)
            self.assertIn("#define MMVQ_USE_HOIST 1", src_h1)
            self.assertNotIn("#define MMVQ_USE_HOIST 0", src_h1)
            self.assertEqual(src_h1.count("#define MMVQ_USE_HOIST "), 1)
            em_h0 = emit_and_compile(q8_base, tur, out_dir=out_d)
            em_h1 = emit_and_compile(q8_hoist, tur, out_dir=out_d)
            self.assertTrue(em_h0.spirv_valid and em_h1.spirv_valid)
            sha_h0 = hashlib.sha256(em_h0.spv_path.read_bytes()).hexdigest()
            sha_h1 = hashlib.sha256(em_h1.spv_path.read_bytes()).hexdigest()
            self.assertNotEqual(sha_h0, sha_h1)

            # 2. load_unroll=0 updates BOTH dense and ID B-load loops and changes SPIR-V
            sc_base = replace(
                baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096),
                k_loop_unroll=1,
                load_unroll=1,
                origin="mutated",
            )
            sc_no_lu = replace(sc_base, load_unroll=0)
            src_lu1, _, _, _ = emit_glsl_source(sc_base, intel)
            src_lu0, _, _, _ = emit_glsl_source(sc_no_lu, intel)
            self.assertNotEqual(src_lu1, src_lu0)
            self.assertEqual(src_lu0.count("[[unroll]] for (uint l = 0; l < BN; l += loadstride_b)"), 0)
            self.assertEqual(src_lu0.count("[[dont_unroll]] for (uint l = 0; l < BN; l += loadstride_b)"), 4)
            em_lu1 = emit_and_compile(sc_base, intel, out_dir=out_d)
            em_lu0 = emit_and_compile(sc_no_lu, intel, out_dir=out_d)
            self.assertTrue(em_lu1.spirv_valid and em_lu0.spirv_valid)
            self.assertNotEqual(
                hashlib.sha256(em_lu1.spv_path.read_bytes()).hexdigest(),
                hashlib.sha256(em_lu0.spv_path.read_bytes()).hexdigest(),
            )

            # 3. Scalar swizzles rewrite BOTH ROLL_SCALAR_K branches and change compiled SPIR-V
            swz_both = replace(
                sc_base,
                bm=64, bn=64, bk=32, wm=16, wn=32, wmiter=1, tm=4, tn=2, shmem_pad=0,
                swizzle_a=CuTeSwizzle(3, 0, 1, 6, 4),
                swizzle_b=CuTeSwizzle(3, 0, 1, 6, 4),
            )
            noswz_same = replace(swz_both, swizzle_a=None, swizzle_b=None)
            src_swz, _, _, _ = emit_glsl_source(swz_both, intel)
            self.assertNotIn(
                "cache_a[wsir * TM + j] = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + i];",
                src_swz,
            )
            self.assertNotIn(
                "cache_b = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + i];",
                src_swz,
            )
            self.assertNotIn(
                "cache_a[wsir * TM + j].xy = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i",
                src_swz,
            )
            self.assertNotIn(
                "cache_b.xy = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i",
                src_swz,
            )
            em_noswz = emit_and_compile(noswz_same, intel, out_dir=out_d)
            em_swz = emit_and_compile(swz_both, intel, out_dir=out_d)
            self.assertTrue(em_noswz.spirv_valid and em_swz.spirv_valid)
            self.assertNotEqual(
                hashlib.sha256(em_noswz.spv_path.read_bytes()).hexdigest(),
                hashlib.sha256(em_swz.spv_path.read_bytes()).hexdigest(),
            )

            # 4. Retired use_uvec4_q4k_a=1 fails closed
            retired = replace(sc_base, use_uvec4_q4k_a=1)
            self.assertFalse(static_prefilter(retired, intel, compile_spirv=False).passed)
            with self.assertRaises(ValueError):
                emit_glsl_source(retired, intel)

            # 5. Transitive #include edit invalidates SPIR-V cache key & compiled binary
            inc_dir = out_d / "shaders"
            inc_dir.mkdir(parents=True, exist_ok=True)
            (inc_dir / "helper_a.glsl").write_text('#include "helper_b.glsl"\n', encoding="utf-8")
            (inc_dir / "helper_b.glsl").write_text("const uint INC_VAL = 1u;\n", encoding="utf-8")
            (inc_dir / "mul_mat_vec.comp").write_text(
                '#version 450\n'
                'layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n'
                '#include "helper_a.glsl"\n'
                'layout(std430, binding = 0) buffer Out { uint out_v[]; };\n'
                'void main() { out_v[0] = INC_VAL; }\n',
                encoding="utf-8",
            )
            toy_g = replace(baseline_genome(intel, "mul_mat_vec_fp", "f32", 128, 1, 128))
            h_before = compute_transitive_includes_sha256(
                (inc_dir / "mul_mat_vec.comp").read_text(encoding="utf-8"),
                include_dir=inc_dir,
            )
            em_inc1 = emit_and_compile(toy_g, intel, out_dir=out_d / "c1", include_dir=inc_dir)
            (inc_dir / "helper_b.glsl").write_text("const uint INC_VAL = 2u;\n", encoding="utf-8")
            h_after = compute_transitive_includes_sha256(
                (inc_dir / "mul_mat_vec.comp").read_text(encoding="utf-8"),
                include_dir=inc_dir,
            )
            em_inc2 = emit_and_compile(toy_g, intel, out_dir=out_d / "c1", include_dir=inc_dir)
            self.assertNotEqual(h_before, h_after)
            self.assertTrue(em_inc1.spirv_valid and em_inc2.spirv_valid)
            self.assertNotEqual(em_inc1.spv_path, em_inc2.spv_path)
            self.assertNotEqual(
                hashlib.sha256(em_inc1.spv_path.read_bytes()).hexdigest(),
                hashlib.sha256(em_inc2.spv_path.read_bytes()).hexdigest(),
            )

            # 6. Absent hardware counters remain None (unknown), NEVER coerced to 0
            ev_missing = parse_eval_result_json(
                {
                    "parity_ok": True,
                    "nmse": 0.0,
                    "max_abs": 0.0,
                    "max_rel": 0.0,
                    "nan_inf": 0,
                    "shmem_bytes": 1024,
                    "median_us": 100.0,
                    "gflops": 100.0,
                    "samples_us": [100.0],
                },
                est_mib=10.0,
            )
            self.assertIsNone(ev_missing.reg_count)
            self.assertIsNone(ev_missing.spill_count)
            self.assertIsNone(ev_missing.stack_bytes)
            self.assertIsNone(ev_missing.dispatch_width)
            ab_missing = parse_abba_result_json(
                {
                    "ab_parity_ok": True,
                    "max_ab_diff": 0.0,
                    "speedup_pct": 12.0,
                    "samples_a_us": [112.0],
                    "samples_b_us": [100.0],
                    "a": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 112.0, "gflops": 90.0},
                    "b": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 100.0, "gflops": 100.0},
                },
                est_mib=10.0,
            )
            self.assertIsNone(ab_missing.a_reg_count)
            self.assertIsNone(ab_missing.b_reg_count)
            self.assertIsNone(ab_missing.a_spill_count)
            self.assertIsNone(ab_missing.b_spill_count)
            self.assertIsNone(ab_missing.a_stack_bytes)
            self.assertIsNone(ab_missing.b_dispatch_width)
            with self.assertRaises(ValueError):
                parse_eval_result_json(
                    {
                        "parity_ok": True,
                        "nmse": 0.0,
                        "max_abs": 0.0,
                        "max_rel": 0.0,
                        "nan_inf": 0,
                        "shmem_bytes": 1024,
                        "median_us": 100.0,
                        "gflops": 100.0,
                        "samples_us": [100.0],
                        "spill_count": False,
                    },
                    est_mib=10.0,
                )

    def test_p1_p2_export_cache_include_and_counter_regressions(self) -> None:
        import hashlib
        import shutil
        import subprocess
        from tools.sandrune.evolve.export_patch import (
            _patch_intel_ggml_vulkan_cpp,
            _patch_mul_mat_vecq_comp,
            _patch_mul_mm_comp_intel,
            _patch_mul_mm_funcs_intel,
            export_intel_gen9_patch,
            export_turing_patch,
            select_intel_gen9_winner,
            select_turing_winner,
        )
        from tools.sandrune.evolve.glsl_emitter import (
            SHADERS_DIR,
            compute_transitive_includes_sha256,
            find_glslc,
            find_spirv_val,
        )
        from tools.sandrune.evolve.hardware_eval import run_remote_abba, run_remote_eval

        repo_root = Path(__file__).resolve().parents[3]
        tur = get_device_profile("nvidia_turing")
        intel = get_device_profile("intel_uhd_gen9")

        # P1-5: vk_runner.cpp tracks has_* booleans and emits null; over-cap returns keep None
        vk_runner_src = (repo_root / "tools" / "sandrune" / "evolve" / "vk_runner.cpp").read_text(encoding="utf-8")
        for tok in ("has_reg_count", "has_spill_count", "has_stack_bytes", "has_dispatch_width", "opt_u32_json"):
            self.assertIn(tok, vk_runner_src)
        gxx = shutil.which("g++")
        if gxx is not None:
            syn = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", str(repo_root / "tools" / "sandrune" / "evolve" / "vk_runner.cpp")],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(syn.returncode, 0, syn.stderr)

        g_big = baseline_genome(tur, "mul_mm_cm1", "f16", 4096, 512, 14336)
        em_stub = emit_and_compile(replace(baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336), k_unroll=2))
        over_ev = run_remote_eval(g_big, em_stub, 4096, 512, 14336, max_vram_mib=10.0)
        self.assertFalse(over_ev.ok)
        self.assertIsNone(over_ev.reg_count)
        self.assertIsNone(over_ev.stack_bytes)
        over_ab = run_remote_abba(g_big, em_stub, g_big, em_stub, 4096, 512, 14336, max_vram_mib=10.0)
        self.assertFalse(over_ab.ok)
        self.assertIsNone(over_ab.a_reg_count)
        self.assertIsNone(over_ab.b_reg_count)

        # P1-10: NaN / Inf / bool receipts rejected by both Intel and Turing winner selectors
        for prof_name, selector, op, qt, n_col, k_dim in (
            ("intel_uhd_gen9", select_intel_gen9_winner, "mul_mm_scalar", "q4_K", 64, 4096),
            ("nvidia_turing", select_turing_winner, "mul_mat_vecq", "q8_0", 1, 14336),
        ):
            prof = get_device_profile(prof_name)
            base_g = baseline_genome(prof, op, qt, 4096, n_col, k_dim)
            win_g = replace(base_g, k_loop_unroll=1 if op == "mul_mm_scalar" else base_g.k_loop_unroll,
                            num_rows=4 if op == "mul_mat_vecq" else base_g.num_rows,
                            bm=64 if op == "mul_mm_scalar" else base_g.bm,
                            wm=16 if op == "mul_mm_scalar" else base_g.wm,
                            wn=32 if op == "mul_mm_scalar" else base_g.wn,
                            tm=4 if op == "mul_mm_scalar" else base_g.tm,
                            tn=2 if op == "mul_mm_scalar" else base_g.tn,
                            bk=32 if op == "mul_mm_scalar" else base_g.bk,
                            origin="mutated")
            rk = regime_key(prof_name, op, qt, 4096, n_col, k_dim)
            for bad_spd, bad_lo, bad_hi, bad_rnd in (
                (float("nan"), 10.0, 12.0, 1.0),
                (float("inf"), 10.0, 12.0, 1.0),
                (True, 10.0, 12.0, 1.0),
                (20.0, float("nan"), 21.0, 1.0),
                (20.0, 19.0, float("inf"), 1.0),
                (20.0, 22.0, 18.0, 1.0),
                (20.0, 19.0, 21.0, float("nan")),
            ):
                arch = ConstrainedMapElitesArchive()
                arch.insert(rk, ArchiveEntry(win_g, True, "hardware", 300.0, 500.0, 300.0, 64, 4096, 0, 1e-6, 0.7, (2, 1, 1), 300.0))
                arch.abba_receipts[rk] = {
                    "map_elites_best": {"genome": win_g.to_dict(), "gflops": 300.0},
                    "map_elites_abba": {
                        "ok": True,
                        "a_parity_ok": True,
                        "b_parity_ok": True,
                        "ab_parity_ok": True,
                        "speedup_pct": bad_spd,
                        "ci95_low_pct": bad_lo,
                        "ci95_high_pct": bad_hi,
                    },
                    "random_search_control": {
                        "completed": True,
                        "abba_vs_baseline": {"speedup_pct": bad_rnd},
                    },
                }
                self.assertIsNone(selector(arch, op, qt, 4096, n_col, k_dim))

        # P1-8: Intel export preserves unrelated s_* / m_warptile settings AND emits swizzle + rolled B-load
        swz_win = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=256, warp_size=32, bm=64, bn=64, bk=32,
            wm=16, wn=32, wmiter=1, tm=4, tn=2, tk=1,
            shmem_pad=0, b_row_major=0, stage_alias_buf_a=0,
            f16acc=1, aligned=1, k_loop_unroll=1, load_unroll=0,
            swizzle_a=CuTeSwizzle(3, 0, 1, 6, 4),
            swizzle_b=CuTeSwizzle(3, 0, 1, 6, 4),
            origin="gf2_seed",
        )
        arch_i = ConstrainedMapElitesArchive()
        rk_i = regime_key("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        arch_i.insert(rk_i, ArchiveEntry(swz_win, True, "hardware", 240.0, 8000.0, 240.0, 88, 4096, 0, 1e-6, 0.75, (2, 1, 2), 310.0))
        arch_i.abba_receipts[rk_i] = {
            "map_elites_best": {"genome": swz_win.to_dict(), "gflops": 240.0},
            "map_elites_abba": {
                "ok": True, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                "speedup_pct": 25.0, "ci95_low_pct": 24.0, "ci95_high_pct": 26.0,
            },
            "random_search_control": {"completed": True, "abba_vs_baseline": {"speedup_pct": 5.0}},
        }
        with tempfile.TemporaryDirectory() as td:
            arch_p = Path(td) / "intel_swz_arch.json"
            patch_p = Path(td) / "intel_swz.patch"
            arch_i.save(arch_p)
            export_intel_gen9_patch(archive_path=arch_p, out_patch=patch_p)
            ptxt = patch_p.read_text(encoding="utf-8")
            self.assertNotIn("-            s_warptile", ptxt)
            self.assertNotIn("-            m_warptile       =", ptxt)
            self.assertIn("m_warptile_mmq   = { 256, 64, 64, 32, 16, 32, 1, 4, 2, 1, 32 };", ptxt)
            self.assertIn("mul_mm.comp", ptxt)
            self.assertIn("mul_mm_funcs.glsl", ptxt)
            self.assertIn("[[dont_unroll]] for (uint l = 0; l < BN; l += loadstride_b)", ptxt)
            self.assertIn("const uint SHMEM_STRIDE_PAD = 0u;", ptxt)
            self.assertIn("const uint skp =", ptxt)
            chk = subprocess.run(
                ["git", "apply", "--check", str(patch_p)],
                cwd=str(repo_root), capture_output=True, text=True, check=False,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

            # Also verify patched cpp keeps s_warptile & m_warptile intact
            live_cpp = (repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").read_text(encoding="utf-8")
            patched_cpp_i = _patch_intel_ggml_vulkan_cpp(live_cpp, {"mm_m_q4k": (swz_win, 25.0, 5.0, rk_i)})
            self.assertIn("s_warptile       = { 128, 128, 32, 32, 16, 32, 1, 4, 2, 1, 16 };", patched_cpp_i)
            self.assertIn("m_warptile       = { 256, 128, 64, 32, 16, 64, 1, 4, 4, 1, 32 };", patched_cpp_i)

            # Verify patched Intel shaders compile cleanly with glslc + spirv-val
            glslc_bin = find_glslc()
            sval_bin = find_spirv_val(glslc_bin)
            if glslc_bin is not None and sval_bin is not None:
                sh_dir = Path(td) / "patched_intel_shaders"
                shutil.copytree(SHADERS_DIR, sh_dir)
                wmap = {"mm_m_q4k": (swz_win, 25.0, 5.0, rk_i)}
                (sh_dir / "mul_mm.comp").write_text(
                    _patch_mul_mm_comp_intel((SHADERS_DIR / "mul_mm.comp").read_text(encoding="utf-8"), wmap),
                    encoding="utf-8",
                )
                (sh_dir / "mul_mm_funcs.glsl").write_text(
                    _patch_mul_mm_funcs_intel((SHADERS_DIR / "mul_mm_funcs.glsl").read_text(encoding="utf-8"), wmap),
                    encoding="utf-8",
                )
                spv_i = Path(td) / "intel_swz.spv"
                c_res = subprocess.run(
                    [
                        glslc_bin, "-fshader-stage=compute", "--target-env=vulkan1.2", "-O",
                        "-I", str(sh_dir), "-DFLOAT16=1", "-DACC_TYPE=float16_t",
                        "-DACC_TYPEV2=f16vec2", "-DACC_TYPE_VEC4=f16vec4", "-DACC_TYPE_MAX=float16_t(65504.0)",
                        "-DACC_F16=1", "-DFLOAT_TYPE=float16_t", "-DFLOAT_TYPEV2=f16vec2",
                        "-DFLOAT_TYPEV4=f16vec4", "-DFLOAT_TYPEV8=f16mat2x4", "-DLOAD_VEC_B=8",
                        "-DB_TYPE=mat2x4", "-DB_TYPE_SCALAR=float", "-DB_TYPEV4=vec4",
                        "-DD_TYPE=float", "-DMULMAT_QUANT=1",
                        str(sh_dir / "mul_mm.comp"), "-o", str(spv_i),
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(c_res.returncode, 0, c_res.stderr)
                v_res = subprocess.run([sval_bin, "--target-env", "vulkan1.2", str(spv_i)], capture_output=True, text=True, check=False)
                self.assertEqual(v_res.returncode, 0, v_res.stderr)

        # P1-9: Turing Q8_0 use_hoist=1 export preserves a_tiles in glslc -E
        for ku in (2, 4):
            base_q8 = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
            win_q8_hoist = replace(base_q8, block_size=64, num_rows=4, reduction="subgroup_no_shmem", k_unroll=ku, use_hoist=1)
            arch_t = ConstrainedMapElitesArchive()
            rk_t = regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
            arch_t.insert(rk_t, ArchiveEntry(win_q8_hoist, True, "hardware", 450.0, 220.0, 450.0, 48, 0, 0, 1e-8, 0.9, (3, 0, 2), 450.0))
            arch_t.abba_receipts[rk_t] = {
                "map_elites_best": {"genome": win_q8_hoist.to_dict(), "gflops": 450.0},
                "map_elites_abba": {
                    "ok": True, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                    "speedup_pct": 18.0, "ci95_low_pct": 17.0, "ci95_high_pct": 19.0,
                },
                "random_search_control": {"completed": True, "abba_vs_baseline": {"speedup_pct": 5.0}},
            }
            with tempfile.TemporaryDirectory() as td:
                arch_tp = Path(td) / "turing_hoist.json"
                patch_tp = Path(td) / "turing_hoist.patch"
                arch_t.save(arch_tp)
                export_turing_patch(archive_path=arch_tp, out_patch=patch_tp)
                t_ptxt = patch_tp.read_text(encoding="utf-8")
                self.assertIn("MMVQ_Q8_HOIST", t_ptxt)
                self.assertIn("!defined(DATA_A_Q8_0)", t_ptxt)
                chk_t = subprocess.run(
                    ["git", "apply", "--check", str(patch_tp)],
                    cwd=str(repo_root), capture_output=True, text=True, check=False,
                )
                self.assertEqual(chk_t.returncode, 0, chk_t.stderr)

                patched_mv = _patch_mul_mat_vecq_comp(
                    (SHADERS_DIR / "mul_mat_vecq.comp").read_text(encoding="utf-8"),
                    {"mv_q8": (win_q8_hoist, 18.0, 5.0, rk_t)},
                )
                glslc_bin = find_glslc()
                sval_bin = find_spirv_val(glslc_bin)
                if glslc_bin is not None:
                    mv_p = Path(td) / "mul_mat_vecq.comp"
                    mv_p.write_text(patched_mv, encoding="utf-8")
                    pre_res = subprocess.run(
                        [
                            glslc_bin, "-E", "-fshader-stage=compute", "--target-env=vulkan1.2",
                            "-I", str(SHADERS_DIR), "-DDATA_A_Q8_0=1", "-DD_TYPE=float",
                            "-DFLOAT_TYPE=float", "-DFLOAT_TYPEV2=vec2", "-DACC_TYPE=float",
                            "-DUSE_SUBGROUP_ADD_NO_SHMEM=1", str(mv_p),
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(pre_res.returncode, 0, pre_res.stderr)
                    self.assertGreater(pre_res.stdout.count("a_tiles"), 0)

                    spv_t = Path(td) / "turing_q8_hoist.spv"
                    comp_t = subprocess.run(
                        [
                            glslc_bin, "-fshader-stage=compute", "--target-env=vulkan1.2", "-O",
                            "-I", str(SHADERS_DIR), "-DDATA_A_Q8_0=1", "-DD_TYPE=float",
                            "-DFLOAT_TYPE=float", "-DFLOAT_TYPEV2=vec2", "-DACC_TYPE=float",
                            "-DUSE_SUBGROUP_ADD_NO_SHMEM=1", str(mv_p), "-o", str(spv_t),
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(comp_t.returncode, 0, comp_t.stderr)
                    if sval_bin is not None:
                        val_t = subprocess.run([sval_bin, "--target-env", "vulkan1.2", str(spv_t)], capture_output=True, text=True, check=False)
                        self.assertEqual(val_t.returncode, 0, val_t.stderr)

        # P2-1 & P1-4: Nested #include directory-first resolution and compile-cache corruption rejection
        with tempfile.TemporaryDirectory() as td:
            inc_dir = Path(td) / "shaders"
            (inc_dir / "sub").mkdir(parents=True, exist_ok=True)
            (inc_dir / "b.glsl").write_text("const uint INC_VAL = 1u;\n", encoding="utf-8")
            (inc_dir / "sub" / "a.glsl").write_text('#include "b.glsl"\n', encoding="utf-8")
            main_src = (
                '#version 450\n'
                'layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n'
                '#include "sub/a.glsl"\n'
                'layout(std430, binding = 0) buffer Out { uint out_v[]; };\n'
                'void main() { out_v[0] = INC_VAL; }\n'
            )
            (inc_dir / "mul_mat_vec.comp").write_text(main_src, encoding="utf-8")
            h_before = compute_transitive_includes_sha256(main_src, include_dir=inc_dir)
            toy_g = baseline_genome(intel, "mul_mat_vec_fp", "f32", 128, 1, 128)
            em_before = emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_dir)

            # Introduce sub/b.glsl shadowing root b.glsl (must match glslc directory-first order)
            (inc_dir / "sub" / "b.glsl").write_text("const uint INC_VAL = 2u;\n", encoding="utf-8")
            h_after = compute_transitive_includes_sha256(main_src, include_dir=inc_dir)
            em_after = emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_dir)
            self.assertNotEqual(h_before, h_after)
            if find_glslc() is not None:
                self.assertTrue(em_before.spirv_valid and em_after.spirv_valid)
                self.assertNotEqual(em_before.spv_sha256, em_after.spv_sha256)

                # P1-4: Corrupt cached .spv on disk -> MUST fail closed with ERR_CORRUPT_CACHED_SPIRV
                # even when glslc is available (never silently recompile and return proved),
                # and unlink the corrupt artifact so a subsequent clean call can rebuild.
                from tools.sandrune.evolve.glsl_emitter import _SPIRV_VAL_CACHE
                em_after.spv_path.write_bytes(b"\x03\x02\x23\x07\x00\x00\x00\x00")
                em_corrupt = emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_dir)
                self.assertFalse(em_corrupt.spirv_valid)
                self.assertIn("ERR_CORRUPT_CACHED_SPIRV", em_corrupt.validation_msg)
                self.assertFalse(em_corrupt.spv_path.exists())

                em_rebuilt = emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_dir)
                self.assertTrue(em_rebuilt.spirv_valid)
                self.assertEqual(hashlib.sha256(em_rebuilt.spv_path.read_bytes()).hexdigest(), em_after.spv_sha256)

                # SHA-256 mismatch with valid SPIR-V bytes from another build also fails closed
                em_rebuilt.spv_path.write_bytes(em_before.spv_path.read_bytes())
                em_sha_bad = emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_dir)
                self.assertFalse(em_sha_bad.spirv_valid)
                self.assertIn("ERR_CORRUPT_CACHED_SPIRV", em_sha_bad.validation_msg)
                self.assertFalse(em_sha_bad.spv_path.exists())

                # Cold in-memory cache + invalid header on disk fails closed
                em_rebuilt2 = emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_dir)
                self.assertTrue(em_rebuilt2.spirv_valid)
                _SPIRV_VAL_CACHE.clear()
                em_rebuilt2.spv_path.write_bytes(b"\x03\x02\x23\x07\x00\x00\x00\x00")
                em_cold_hdr = emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_dir)
                self.assertFalse(em_cold_hdr.spirv_valid)
                self.assertIn("ERR_CORRUPT_CACHED_SPIRV", em_cold_hdr.validation_msg)

                # Cold in-memory cache + valid magic header (>=20B) but invalid SPIR-V body fails spirv-val closed
                _SPIRV_VAL_CACHE.clear()
                em_rebuilt2.spv_path.write_bytes(b"\x03\x02\x23\x07\x00\x00\x01\x00" + b"\x00" * 24)
                em_cold_val = emit_and_compile(toy_g, intel, out_dir=Path(td) / "c1", include_dir=inc_dir)
                self.assertFalse(em_cold_val.spirv_valid)
                self.assertIn("ERR_CORRUPT_CACHED_SPIRV", em_cold_val.validation_msg)

    def test_astra_pass2_p1_regressions(self) -> None:
        import json
        import shutil
        import subprocess
        from tools.sandrune.evolve.export_patch import (
            _patch_intel_ggml_vulkan_cpp,
            _patch_mul_mm_comp_intel,
            _patch_mul_mm_funcs_intel,
            export_intel_gen9_patch,
            select_intel_gen9_winner,
        )
        from tools.sandrune.evolve.glsl_emitter import (
            SHADERS_DIR,
            _build_mul_mm_defines,
            find_glslc,
            find_spirv_val,
        )
        from tools.sandrune.evolve.hardware_eval import (
            parse_abba_result_json,
            parse_eval_result_json,
            run_remote_abba,
            run_remote_eval,
        )

        repo_root = Path(__file__).resolve().parents[3]
        tur = get_device_profile("nvidia_turing")
        intel = get_device_profile("intel_uhd_gen9")

        # P1-5: vk_runner.cpp serializes shmem_bytes, local_mem_bytes, binary_size via opt_u32_json(has_*, ...),
        # and hardware_eval preserves None on missing/over-cap counters.
        vk_src = (repo_root / "tools" / "sandrune" / "evolve" / "vk_runner.cpp").read_text(encoding="utf-8")
        for tok in (
            "has_shmem_bytes",
            "has_local_mem_bytes",
            "has_binary_size",
            "opt_u32_json(pipe_a.has_shmem_bytes, pipe_a.shmem_bytes)",
            "opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes)",
            "opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size)",
            "opt_u32_json(pipe_b.has_shmem_bytes, pipe_b.shmem_bytes)",
        ):
            self.assertIn(tok, vk_src)

        gxx = shutil.which("g++")
        if gxx is not None:
            with tempfile.TemporaryDirectory() as td:
                # Extract BuiltPipeline struct and verify default-constructed JSON emits null for unavailable counters
                s_idx = vk_src.index("struct BuiltPipeline {")
                e_idx = vk_src.index("};", s_idx) + 2
                bp_struct = vk_src[s_idx:e_idx].replace("VkShaderModule", "void*").replace("VkPipelineLayout", "void*").replace("VkPipeline", "void*").replace("VkDescriptorSetLayout", "void*")
                probe_cpp = Path(td) / "probe_bp.cpp"
                probe_bin = Path(td) / "probe_bp"
                probe_cpp.write_text(
                    "#include <cstdint>\n#include <iostream>\n#include <string>\n"
                    + bp_struct
                    + "\nint main() {\n"
                    "  BuiltPipeline pipe_a;\n"
                    "  auto opt_u32_json = [](bool present, uint64_t val) -> std::string { return present ? std::to_string(val) : \"null\"; };\n"
                    "  std::cout << \"{\\\"shmem_bytes\\\":\" << opt_u32_json(pipe_a.has_shmem_bytes, pipe_a.shmem_bytes)\n"
                    "            << \",\\\"local_mem_bytes\\\":\" << opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes)\n"
                    "            << \",\\\"binary_size\\\":\" << opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size) << \"}\\n\";\n"
                    "  return 0;\n}\n",
                    encoding="utf-8",
                )
                comp = subprocess.run([gxx, "-std=c++17", str(probe_cpp), "-o", str(probe_bin)], capture_output=True, text=True, check=False)
                self.assertEqual(comp.returncode, 0, comp.stderr)
                run_p = subprocess.run([str(probe_bin)], capture_output=True, text=True, check=True)
                bp_json = json.loads(run_p.stdout.strip())
                self.assertIsNone(bp_json["shmem_bytes"])
                self.assertIsNone(bp_json["local_mem_bytes"])
                self.assertIsNone(bp_json["binary_size"])

        ev_null = parse_eval_result_json(
            {
                "parity_ok": True, "nmse": 0.0, "max_abs": 0.0, "max_rel": 0.0, "nan_inf": 0,
                "shmem_bytes": None, "local_mem_bytes": None, "binary_size": None,
                "median_us": 100.0, "gflops": 100.0, "samples_us": [100.0],
            },
            est_mib=10.0,
        )
        self.assertIsNone(ev_null.shmem_bytes)
        self.assertIsNone(ev_null.local_mem_bytes)
        self.assertIsNone(ev_null.binary_size)
        ab_null = parse_abba_result_json(
            {
                "ab_parity_ok": True, "max_ab_diff": 0.0, "speedup_pct": 10.0,
                "samples_a_us": [110.0], "samples_b_us": [100.0],
                "a": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": None, "median_us": 110.0, "gflops": 90.0},
                "b": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": None, "median_us": 100.0, "gflops": 100.0},
            },
            est_mib=10.0,
        )
        self.assertIsNone(ab_null.a_shmem_bytes)
        self.assertIsNone(ab_null.b_shmem_bytes)

        g_big = baseline_genome(tur, "mul_mm_cm1", "f16", 4096, 512, 14336)
        em_stub = emit_and_compile(replace(baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336), k_unroll=2))
        over_ev = run_remote_eval(g_big, em_stub, 4096, 512, 14336, max_vram_mib=10.0)
        self.assertIsNone(over_ev.shmem_bytes)
        self.assertIsNone(over_ev.local_mem_bytes)
        self.assertIsNone(over_ev.binary_size)
        over_ab = run_remote_abba(g_big, em_stub, g_big, em_stub, 4096, 512, 14336, max_vram_mib=10.0)
        self.assertIsNone(over_ab.a_shmem_bytes)
        self.assertIsNone(over_ab.b_shmem_bytes)

        # P1-7: require_hardware=True fails closed on missing eval_kind, empty regime, replay eval_source, or fake random_search_control
        rk_i = regime_key("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        win_q4k = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=256, warp_size=32, bm=64, bn=64, bk=32,
            wm=16, wn=32, wmiter=1, tm=4, tn=2, tk=1,
            shmem_pad=0, b_row_major=0, stage_alias_buf_a=0,
            f16acc=1, aligned=1, k_loop_unroll=1, load_unroll=0,
            swizzle_a=CuTeSwizzle(3, 0, 1, 6, 4),
            swizzle_b=CuTeSwizzle(3, 0, 1, 6, 4),
            origin="gf2_seed",
        )

        def _valid_hw_arch() -> ConstrainedMapElitesArchive:
            a = ConstrainedMapElitesArchive()
            a.insert(rk_i, ArchiveEntry(win_q4k, True, "hardware", 240.0, 8000.0, 240.0, 88, 4096, None, 1e-6, 0.75, (2, 1, 2), 310.0))
            a.abba_receipts[rk_i] = {
                "regime": rk_i,
                "device": "intel_uhd_gen9",
                "quant": "q4_K",
                "op": "mul_mm_scalar",
                "eval_kind": "hardware",
                "eval_source": "remote_ssh:gpu-worker:gpu0",
                "budget": 16,
                "map_elites_best": {"genome": win_q4k.to_dict(), "gflops": 240.0},
                "map_elites_abba": {
                    "ok": True, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                    "speedup_pct": 25.0, "ci95_low_pct": 24.0, "ci95_high_pct": 26.0,
                },
                "random_search_control": {
                    "completed": True,
                    "evals_used": 16,
                    "budget": 16,
                    "abba_vs_baseline": {
                        "ok": True, "parity_ok": True,
                        "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                        "speedup_pct": 5.0,
                    },
                },
            }
            return a

        self.assertIsNotNone(select_intel_gen9_winner(_valid_hw_arch(), "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # (a) missing or non-hardware eval_kind
        a_no_kind = _valid_hw_arch()
        del a_no_kind.abba_receipts[rk_i]["eval_kind"]
        self.assertIsNone(select_intel_gen9_winner(a_no_kind, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))
        a_rep_kind = _valid_hw_arch()
        a_rep_kind.abba_receipts[rk_i]["eval_kind"] = "replay"
        self.assertIsNone(select_intel_gen9_winner(a_rep_kind, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # (b) missing or empty archive regime entry
        a_no_reg = _valid_hw_arch()
        a_no_reg.regimes.clear()
        self.assertIsNone(select_intel_gen9_winner(a_no_reg, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))
        a_empty_reg = _valid_hw_arch()
        a_empty_reg.regimes[rk_i] = {}
        self.assertIsNone(select_intel_gen9_winner(a_empty_reg, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # (c) replay or missing eval_source
        for bad_src in ("unit_test_replay", "self_test_replay", "replay", "hardware:unit_test_replay", "", None):
            a_bad_src = _valid_hw_arch()
            if bad_src is None:
                a_bad_src.abba_receipts[rk_i].pop("eval_source", None)
            else:
                a_bad_src.abba_receipts[rk_i]["eval_source"] = bad_src
            self.assertIsNone(select_intel_gen9_winner(a_bad_src, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # (d) fake random_search_control without measured speedup or with invalid budget
        for bad_rnd in (
            {"completed": True},
            {"completed": True, "abba_vs_baseline": {}},
            {"completed": True, "abba_vs_baseline": None},
            {"completed": True, "evals_used": 16},
            {"completed": True, "evals_used": 0, "abba_vs_baseline": {"speedup_pct": 5.0}},
            {"completed": True, "budget": False, "abba_vs_baseline": {"speedup_pct": 5.0}},
        ):
            a_bad_rnd = _valid_hw_arch()
            a_bad_rnd.abba_receipts[rk_i]["random_search_control"] = bad_rnd
            self.assertIsNone(select_intel_gen9_winner(a_bad_rnd, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # P1-8: Q4_K shader mutations are strictly guarded so F16 glslc -E is 100% unchanged,
        # AND k_loop_unroll=1 is honored in Intel host C++.
        win_f16_unrolled = replace(
            baseline_genome(intel, "mul_mm_scalar", "f16", 4096, 64, 4096),
            block_size=256, warp_size=32, bm=128, bn=64, bk=32,
            wm=16, wn=64, wmiter=1, tm=4, tn=4, k_loop_unroll=1, load_unroll=1, shmem_pad=1,
            origin="seeded",
        )
        live_cpp = (repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").read_text(encoding="utf-8")
        patched_cpp_unrolled = _patch_intel_ggml_vulkan_cpp(
            live_cpp,
            {"mm_m_q4k": (win_q4k, 25.0, 5.0, rk_i), "mm_m_f16": (win_f16_unrolled, 20.0, 5.0, regime_key("intel_uhd_gen9", "mul_mm_scalar", "f16", 4096, 64, 4096))},
        )
        self.assertIn("spec[14] = 0u;  // constantID=14: ROLL_SCALAR_K = false", patched_cpp_unrolled)
        self.assertIn("spec.push_back(0u);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K = false", patched_cpp_unrolled)
        self.assertNotIn("} else if (intel_roll_scalar_k) {\n            if (spec.size() <= 14) spec.resize(15, 0u);\n            spec[14] = 1u;  // constantID=14: ROLL_SCALAR_K = true", patched_cpp_unrolled)
        self.assertNotIn("} else if (intel_roll_scalar_k ||", patched_cpp_unrolled)
        self.assertNotIn("intel_roll_scalar_k ? 1u : 0u", patched_cpp_unrolled)

        win_q4k_rolled = replace(win_q4k, k_loop_unroll=0)
        patched_cpp_mixed = _patch_intel_ggml_vulkan_cpp(
            live_cpp,
            {"mm_m_q4k": (win_q4k_rolled, 25.0, 5.0, rk_i), "mm_m_f16": (win_f16_unrolled, 20.0, 5.0, regime_key("intel_uhd_gen9", "mul_mm_scalar", "f16", 4096, 64, 4096))},
        )
        self.assertIn("spec[14] = 0u;  // constantID=14: ROLL_SCALAR_K = false", patched_cpp_mixed)
        self.assertIn("spec.push_back(intel_roll_scalar_k ? 1u : 0u);", patched_cpp_mixed)

        # Also check export_intel_gen9_patch end-to-end with require_hardware=True
        arch_hw = _valid_hw_arch()
        with tempfile.TemporaryDirectory() as td:
            ap = Path(td) / "hw_arch.json"
            pp = Path(td) / "hw_intel.patch"
            arch_hw.save(ap)
            export_intel_gen9_patch(archive_path=ap, out_patch=pp, require_hardware=True)
            ptxt = pp.read_text(encoding="utf-8")
            self.assertIn("spec[14] = 0u;  // constantID=14: ROLL_SCALAR_K = false", ptxt)
            self.assertIn("spec.push_back(0u);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K = false", ptxt)
            chk = subprocess.run(["git", "apply", "--check", str(pp)], cwd=str(repo_root), capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, chk.stderr)

            glslc_bin = find_glslc()
            sval_bin = find_spirv_val(glslc_bin)
            if glslc_bin is not None:
                sh_dir = Path(td) / "sh_p1_8"
                shutil.copytree(SHADERS_DIR, sh_dir)
                wmap = {"mm_m_q4k": (win_q4k, 25.0, 5.0, rk_i)}
                (sh_dir / "mul_mm.comp").write_text(
                    _patch_mul_mm_comp_intel((SHADERS_DIR / "mul_mm.comp").read_text(encoding="utf-8"), wmap),
                    encoding="utf-8",
                )
                (sh_dir / "mul_mm_funcs.glsl").write_text(
                    _patch_mul_mm_funcs_intel((SHADERS_DIR / "mul_mm_funcs.glsl").read_text(encoding="utf-8"), wmap),
                    encoding="utf-8",
                )
                f16_defs, _ = _build_mul_mm_defines(win_f16_unrolled, intel)
                f16_flags = [f"-D{d}" for d in f16_defs]

                def _pp_norm(inc: Path) -> list[str]:
                    res = subprocess.run(
                        [glslc_bin, "-E", "-fshader-stage=compute", "--target-env=vulkan1.2", "-I", str(inc), *f16_flags, str(inc / "mul_mm.comp")],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(res.returncode, 0, res.stderr)
                    return [ln for ln in res.stdout.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]

                orig_f16_pp = _pp_norm(SHADERS_DIR)
                patched_f16_pp = _pp_norm(sh_dir)
                self.assertEqual(orig_f16_pp, patched_f16_pp)
                patched_f16_txt = "\n".join(patched_f16_pp)
                self.assertNotIn("^", patched_f16_txt)
                self.assertIn("const uint SHMEM_STRIDE_PAD = 1;", patched_f16_txt)
                self.assertEqual(patched_f16_txt.count("[[dont_unroll]] for (uint l = 0;"), 0)

                q4k_defs, _ = _build_mul_mm_defines(win_q4k, intel)
                q4k_flags = [f"-D{d}" for d in q4k_defs]
                q4k_pp = subprocess.run(
                    [glslc_bin, "-E", "-fshader-stage=compute", "--target-env=vulkan1.2", "-I", str(sh_dir), *q4k_flags, str(sh_dir / "mul_mm.comp")],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(q4k_pp.returncode, 0, q4k_pp.stderr)
                self.assertIn("const uint SHMEM_STRIDE_PAD = 0u;", q4k_pp.stdout)
                self.assertIn("[[dont_unroll]] for (uint l = 0;", q4k_pp.stdout)
                self.assertIn("^", q4k_pp.stdout)

                if sval_bin is not None:
                    f16_spv = Path(td) / "f16_unmodified.spv"
                    c_f16 = subprocess.run(
                        [glslc_bin, "-fshader-stage=compute", "--target-env=vulkan1.2", "-O", "-I", str(sh_dir), *f16_flags, str(sh_dir / "mul_mm.comp"), "-o", str(f16_spv)],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(c_f16.returncode, 0, c_f16.stderr)
                    v_f16 = subprocess.run([sval_bin, "--target-env", "vulkan1.2", str(f16_spv)], capture_output=True, text=True, check=False)
                    self.assertEqual(v_f16.returncode, 0, v_f16.stderr)

    def test_astra_pass3_p1_regressions(self) -> None:
        import hashlib
        import json
        import shutil
        import struct
        import subprocess
        from tools.sandrune.evolve.export_patch import select_device_winner, select_intel_gen9_winner
        from tools.sandrune.evolve.glsl_emitter import (
            _SPIRV_VAL_CACHE,
            _spv_sidecar_path,
            find_glslc,
            find_spirv_val,
        )

        repo_root = Path(__file__).resolve().parents[3]
        intel = get_device_profile("intel_uhd_gen9")

        # P1-4 (Astra Pass 3): Cold-cache valid-SPIR-V OpConstant byte flip & truncated .spv + deleted .comp
        glslc_bin = find_glslc()
        sval_bin = find_spirv_val(glslc_bin)
        if glslc_bin is not None and sval_bin is not None:
            q4k_cand = replace(
                baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096),
                block_size=256, warp_size=32, bm=128, bn=64, bk=32,
                wm=16, wn=64, wmiter=1, tm=4, tn=4, k_loop_unroll=0, origin="seeded",
            )
            with tempfile.TemporaryDirectory() as td:
                cache_d = Path(td) / "spv_cache"
                _SPIRV_VAL_CACHE.clear()
                em_ok = emit_and_compile(q4k_cand, intel, out_dir=cache_d)
                self.assertTrue(em_ok.spirv_valid, em_ok.validation_msg)
                sidecar_p = _spv_sidecar_path(em_ok.spv_path)
                self.assertTrue(sidecar_p.is_file())
                orig_bytes = em_ok.spv_path.read_bytes()

                # (a) Clear _SPIRV_VAL_CACHE, flip a 32-bit OpConstant literal (valid SPIR-V so spirv-val passes!)
                words = list(struct.unpack(f"<{len(orig_bytes) // 4}I", orig_bytes))
                const_val_idx = None
                idx = 5  # Skip 5-word SPIR-V header
                while idx < len(words):
                    word0 = words[idx]
                    opcode = word0 & 0xFFFF
                    wc = word0 >> 16
                    if wc == 0:
                        break
                    # OpConstant (opcode 43) with 4 words: [header, result_type, result_id, literal_u32]
                    if opcode == 43 and wc == 4:
                        const_val_idx = idx + 3
                        break
                    idx += wc
                self.assertIsNotNone(const_val_idx, "Expected an OpConstant in Intel Q4_K SPIR-V")
                tampered_words = list(words)
                tampered_words[const_val_idx] = words[const_val_idx] ^ 1  # type: ignore[index]
                tampered_bytes = struct.pack(f"<{len(tampered_words)}I", *tampered_words)
                self.assertNotEqual(tampered_bytes, orig_bytes)
                em_ok.spv_path.write_bytes(tampered_bytes)

                # Confirm spirv-val alone accepts the tampered SPIR-V (proving sidecar SHA catches it!)
                sv_check = subprocess.run(
                    [sval_bin, "--target-env", em_ok.target_env, str(em_ok.spv_path)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(sv_check.returncode, 0, sv_check.stderr)

                _SPIRV_VAL_CACHE.clear()
                em_tampered = emit_and_compile(q4k_cand, intel, out_dir=cache_d)
                self.assertFalse(em_tampered.spirv_valid)
                self.assertIn("ERR_CORRUPT_CACHED_SPIRV", em_tampered.validation_msg)
                self.assertFalse(em_ok.spv_path.exists())
                self.assertFalse(sidecar_p.exists())

                # Rebuild cleanly, then test (b): truncate 4 bytes from .spv AND delete companion .comp
                em_rebuilt = emit_and_compile(q4k_cand, intel, out_dir=cache_d)
                self.assertTrue(em_rebuilt.spirv_valid)
                self.assertEqual(em_rebuilt.spv_sha256, em_ok.spv_sha256)
                self.assertTrue(em_rebuilt.glsl_path.is_file())

                _SPIRV_VAL_CACHE.clear()
                em_rebuilt.spv_path.write_bytes(orig_bytes[:-4])
                em_rebuilt.glsl_path.unlink()
                em_trunc_no_comp = emit_and_compile(q4k_cand, intel, out_dir=cache_d)
                self.assertFalse(em_trunc_no_comp.spirv_valid)
                self.assertIn("ERR_CORRUPT_CACHED_SPIRV", em_trunc_no_comp.validation_msg)
                self.assertFalse(em_rebuilt.spv_path.exists())
                self.assertFalse(_spv_sidecar_path(em_rebuilt.spv_path).exists())

                # Also reject missing sidecar on intact .spv with cold cache
                em_rebuilt2 = emit_and_compile(q4k_cand, intel, out_dir=cache_d)
                self.assertTrue(em_rebuilt2.spirv_valid)
                _spv_sidecar_path(em_rebuilt2.spv_path).unlink()
                _SPIRV_VAL_CACHE.clear()
                em_no_sidecar = emit_and_compile(q4k_cand, intel, out_dir=cache_d)
                self.assertFalse(em_no_sidecar.spirv_valid)
                self.assertIn("ERR_CORRUPT_CACHED_SPIRV", em_no_sidecar.validation_msg)
                self.assertFalse(em_rebuilt2.spv_path.exists())

                # Cold-cache simultaneous .spv + .spv.sha256 forgery defense (Astra Pass 4):
                # Mutate OpConstant 255 -> 254 in .spv AND rewrite .spv.sha256 with forged digest,
                # clear _SPIRV_VAL_CACHE, and confirm emit_and_compile + formal_gate fail closed.
                def _forge_opconst_255_to_254(spv_p: Path) -> Path:
                    raw_b = spv_p.read_bytes()
                    spv_words = list(struct.unpack(f"<{len(raw_b) // 4}I", raw_b))
                    c255_i = None
                    w_i = 5
                    while w_i < len(spv_words):
                        op_code = spv_words[w_i] & 0xFFFF
                        wc_len = spv_words[w_i] >> 16
                        if wc_len == 0:
                            break
                        if op_code == 43 and wc_len == 4 and spv_words[w_i + 3] == 255:
                            c255_i = w_i + 3
                            break
                        w_i += wc_len
                    self.assertIsNotNone(c255_i, f"Expected OpConstant 255 in {spv_p.name}")
                    spv_words[c255_i] = 254  # type: ignore[index]
                    forged_b = struct.pack(f"<{len(spv_words)}I", *spv_words)
                    forged_hex = hashlib.sha256(forged_b).hexdigest()
                    spv_p.write_bytes(forged_b)
                    sc_p = _spv_sidecar_path(spv_p)
                    sc_meta = json.loads(sc_p.read_text(encoding="utf-8"))
                    sc_meta["spv_sha256"] = forged_hex
                    sc_p.write_text(json.dumps(sc_meta, sort_keys=True) + "\n", encoding="utf-8")
                    return sc_p

                em_rebuilt3 = emit_and_compile(q4k_cand, intel, out_dir=cache_d)
                self.assertTrue(em_rebuilt3.spirv_valid, em_rebuilt3.validation_msg)
                sidecar3_p = _forge_opconst_255_to_254(em_rebuilt3.spv_path)

                sv_forged = subprocess.run(
                    [sval_bin, "--target-env", em_rebuilt3.target_env, str(em_rebuilt3.spv_path)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(sv_forged.returncode, 0, sv_forged.stderr)

                _SPIRV_VAL_CACHE.clear()
                em_forged = emit_and_compile(q4k_cand, intel, out_dir=cache_d)
                self.assertFalse(em_forged.spirv_valid)
                self.assertIn("ERR_CORRUPT_CACHED_SPIRV", em_forged.validation_msg)
                self.assertFalse(em_rebuilt3.spv_path.exists())
                self.assertFalse(sidecar3_p.exists())

                # Verify formal_gate (verify_candidate_static_and_formal) also fails closed on the same forgery
                # using a candidate with distinct GLSL (shmem_pad=0 + swizzle_a) so base_genome doesn't share its .spv path.
                from tools.sandrune.evolve.flywheel import FlywheelCandidate, verify_candidate_static_and_formal
                q4k_swz = replace(q4k_cand, shmem_pad=0, swizzle_a=CuTeSwizzle(3, 0, 1, 6, 4))
                em_rebuilt4 = emit_and_compile(q4k_swz, intel, out_dir=cache_d)
                self.assertTrue(em_rebuilt4.spirv_valid, em_rebuilt4.validation_msg)
                sidecar4_p = _forge_opconst_255_to_254(em_rebuilt4.spv_path)
                _SPIRV_VAL_CACHE.clear()
                fg_forged = verify_candidate_static_and_formal(
                    FlywheelCandidate(
                        candidate_id="cand_forged_spv",
                        axis="glsl_variant",
                        genome=q4k_swz,
                        rationale="forgery check",
                    ),
                    intel,
                    base_genome=baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096),
                    m=4096, n=64, k=4096, out_dir=cache_d,
                )
                self.assertFalse(fg_forged.passed)
                self.assertNotEqual(fg_forged.cert_status, "proved")
                self.assertTrue(
                    any("ERR_CORRUPT_CACHED_SPIRV" in r for r in fg_forged.reasons),
                    fg_forged.reasons,
                )
                self.assertFalse(em_rebuilt4.spv_path.exists())
                self.assertFalse(sidecar4_p.exists())

        # P1-5 (Astra Pass 3): vk_runner.cpp NEVER fabricates binary_size from Instruction Count,
        # and abba mode emits local_mem_bytes + binary_size via opt_u32_json.
        vk_src = (repo_root / "tools" / "sandrune" / "evolve" / "vk_runner.cpp").read_text(encoding="utf-8")
        self.assertNotIn("Instruction Count", vk_src)
        for tok in (
            "opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes)",
            "opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size)",
            "opt_u32_json(pipe_b.has_local_mem_bytes, pipe_b.local_mem_bytes)",
            "opt_u32_json(pipe_b.has_binary_size, pipe_b.binary_size)",
        ):
            self.assertIn(tok, vk_src)

        gxx = shutil.which("g++")
        if gxx is not None:
            with tempfile.TemporaryDirectory() as td:
                s_idx = vk_src.index("struct BuiltPipeline {")
                e_idx = vk_src.index("};", s_idx) + 2
                bp_struct = (
                    vk_src[s_idx:e_idx]
                    .replace("VkShaderModule", "void*")
                    .replace("VkPipelineLayout", "void*")
                    .replace("VkPipeline", "void*")
                    .replace("VkDescriptorSetLayout", "void*")
                )
                stat_start = vk_src.index("auto stat_to_u64 =")
                stat_end = vk_src.index("            }\n        }\n    }\n    return bp;", stat_start)
                stat_loop = vk_src[stat_start:stat_end]
                probe_cpp = Path(td) / "probe_vk_stats.cpp"
                probe_bin = Path(td) / "probe_vk_stats"
                probe_cpp.write_text(
                    "#include <cstdint>\n#include <cstring>\n#include <iostream>\n#include <string>\n#include <vector>\n"
                    "struct VkPipelineExecutableStatisticKHR {\n"
                    "  int sType;\n  char name[256];\n  int format;\n"
                    "  union { uint32_t b32; int64_t i64; uint64_t u64; double f64; } value;\n"
                    "};\n"
                    + bp_struct
                    + "\nstatic BuiltPipeline parse_stats(const std::vector<VkPipelineExecutableStatisticKHR>& stats) {\n"
                    "  BuiltPipeline bp;\n"
                    + stat_loop
                    + "\n  return bp;\n}\n"
                    "int main() {\n"
                    "  auto opt_u32_json = [](bool present, uint64_t val) -> std::string { return present ? std::to_string(val) : \"null\"; };\n"
                    "  VkPipelineExecutableStatisticKHR ic{}; std::strcpy(ic.name, \"Instruction Count\"); ic.format = 2; ic.value.u64 = 37;\n"
                    "  VkPipelineExecutableStatisticKHR bs0{}; std::strcpy(bs0.name, \"Binary Size\"); bs0.format = 2; bs0.value.u64 = 0;\n"
                    "  BuiltPipeline p_missing = parse_stats({ic});\n"
                    "  BuiltPipeline p_zero = parse_stats({bs0, ic});\n"
                    '  std::cout << "{\\"missing_has\\":" << (p_missing.has_binary_size ? "true" : "false")\n'
                    '            << ",\\"missing_val\\":" << opt_u32_json(p_missing.has_binary_size, p_missing.binary_size)\n'
                    '            << ",\\"zero_has\\":" << (p_zero.has_binary_size ? "true" : "false")\n'
                    '            << ",\\"zero_val\\":" << opt_u32_json(p_zero.has_binary_size, p_zero.binary_size) << "}\\n";\n'
                    "  return 0;\n}\n",
                    encoding="utf-8",
                )
                comp = subprocess.run([gxx, "-std=c++17", str(probe_cpp), "-o", str(probe_bin)], capture_output=True, text=True, check=False)
                self.assertEqual(comp.returncode, 0, comp.stderr)
                out_p = json.loads(subprocess.run([str(probe_bin)], capture_output=True, text=True, check=True).stdout.strip())
                self.assertFalse(out_p["missing_has"])
                self.assertIsNone(out_p["missing_val"])
                self.assertTrue(out_p["zero_has"])
                self.assertEqual(out_p["zero_val"], 0)

        # P1-7 (Astra Pass 3): Strict hardware provenance, random control, and device/quant integrity
        rk_i = regime_key("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        win_q4k = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=256, warp_size=32, bm=64, bn=64, bk=32,
            wm=16, wn=32, wmiter=1, tm=4, tn=2, tk=1,
            shmem_pad=0, b_row_major=0, stage_alias_buf_a=0,
            f16acc=1, aligned=1, k_loop_unroll=1, load_unroll=0,
            swizzle_a=CuTeSwizzle(3, 0, 1, 6, 4),
            swizzle_b=CuTeSwizzle(3, 0, 1, 6, 4),
            origin="gf2_seed",
        )

        def _valid_hw_p3() -> ConstrainedMapElitesArchive:
            a = ConstrainedMapElitesArchive()
            a.insert(rk_i, ArchiveEntry(win_q4k, True, "hardware", 240.0, 8000.0, 240.0, 88, 4096, None, 1e-6, 0.75, (2, 1, 2), 310.0))
            a.abba_receipts[rk_i] = {
                "regime": rk_i,
                "device": "intel_uhd_gen9",
                "quant": "q4_K",
                "op": "mul_mm_scalar",
                "eval_kind": "hardware",
                "eval_source": "remote_ssh:gpu-node-01:gpu0",
                "budget": 8,
                "map_elites_best": {"genome": win_q4k.to_dict(), "gflops": 240.0},
                "map_elites_abba": {
                    "ok": True, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                    "speedup_pct": 25.0, "ci95_low_pct": 24.0, "ci95_high_pct": 26.0,
                },
                "random_search_control": {
                    "completed": True,
                    "evals_used": 8,
                    "budget": 8,
                    "abba_vs_baseline": {
                        "ok": True, "parity_ok": True,
                        "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                        "speedup_pct": 5.0,
                    },
                },
            }
            return a

        self.assertIsNotNone(select_intel_gen9_winner(_valid_hw_p3(), "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # Reject invalid/test eval_source tokens & empty suffixes
        for bad_src in (
            "hardware:unittest",
            "remote_ssh:",
            "hardware:",
            "hardware:   ",
            "remote_ssh:gpu worker",
            " remote_ssh:gpu-worker ",
            "replay:gpu0",
            "hardware:mock-gpu",
            "hardware:fake",
            "hardware:synthetic_gpu",
            "hardware:sim",
            "remote_ssh:test-host",
            "hardware:sim0",
        ):
            a_src = _valid_hw_p3()
            a_src.abba_receipts[rk_i]["eval_source"] = bad_src
            self.assertIsNone(select_intel_gen9_winner(a_src, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True), bad_src)

        # Reject bad random_search_control (ok=False, parity_ok=False, non-bool flags, missing budget, evals_used < budget)
        bad_rnd_cases = [
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": False, "parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": True, "parity_ok": False, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": 1, "parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": True, "parity_ok": "true", "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": True, "a_parity_ok": True, "b_parity_ok": False, "ab_parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 8, "budget": 8, "abba_vs_baseline": {"ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": 1, "budget": 8, "abba_vs_baseline": {"ok": True, "parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "budget": 8, "abba_vs_baseline": {"ok": True, "parity_ok": True, "speedup_pct": 5.0}},
            {"completed": True, "evals_used": True, "budget": 1, "abba_vs_baseline": {"ok": True, "parity_ok": True, "speedup_pct": 5.0}},
        ]
        for bad_rnd in bad_rnd_cases:
            a_rnd = _valid_hw_p3()
            a_rnd.abba_receipts[rk_i]["random_search_control"] = bad_rnd
            self.assertIsNone(select_intel_gen9_winner(a_rnd, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True), bad_rnd)

        # Reject evals_used=1 against top-level receipt budget=8 when rnd omits budget
        a_under = _valid_hw_p3()
        a_under.abba_receipts[rk_i]["budget"] = 8
        a_under.abba_receipts[rk_i]["random_search_control"] = {
            "completed": True,
            "evals_used": 1,
            "abba_vs_baseline": {"ok": True, "parity_ok": True, "speedup_pct": 5.0},
        }
        self.assertIsNone(select_intel_gen9_winner(a_under, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # Reject missing budget in both receipt and rnd
        a_nobudget = _valid_hw_p3()
        del a_nobudget.abba_receipts[rk_i]["budget"]
        del a_nobudget.abba_receipts[rk_i]["random_search_control"]["budget"]
        self.assertIsNone(select_intel_gen9_winner(a_nobudget, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # Astra Pass 4: Reject unequal evaluation budgets across receipt & random_search_control
        a_mismatch_eb = _valid_hw_p3()
        a_mismatch_eb.abba_receipts[rk_i]["eval_budget"] = 16
        self.assertIsNone(select_intel_gen9_winner(a_mismatch_eb, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        a_mismatch_b = _valid_hw_p3()
        a_mismatch_b.abba_receipts[rk_i]["budget"] = 16
        a_mismatch_b.abba_receipts[rk_i]["random_search_control"]["evals_used"] = 16
        self.assertIsNone(select_intel_gen9_winner(a_mismatch_b, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        a_over_evals = _valid_hw_p3()
        a_over_evals.abba_receipts[rk_i]["random_search_control"]["evals_used"] = 12
        self.assertIsNone(select_intel_gen9_winner(a_over_evals, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        for extra_key in ("eval_budget", "evolve_evals", "evals_used", "n_evals"):
            a_extra_bad = _valid_hw_p3()
            a_extra_bad.abba_receipts[rk_i][extra_key] = 12
            self.assertIsNone(select_intel_gen9_winner(a_extra_bad, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True), extra_key)
            for bad_val in (0, -4, True, "8"):
                a_extra_type = _valid_hw_p3()
                a_extra_type.abba_receipts[rk_i][extra_key] = bad_val
                self.assertIsNone(select_intel_gen9_winner(a_extra_type, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True), (extra_key, bad_val))

        a_equal_all = _valid_hw_p3()
        a_equal_all.abba_receipts[rk_i]["eval_budget"] = 8
        a_equal_all.abba_receipts[rk_i]["evolve_evals"] = 8
        a_equal_all.abba_receipts[rk_i]["evals_used"] = 8
        a_equal_all.abba_receipts[rk_i]["n_evals"] = 8
        a_equal_all.abba_receipts[rk_i]["random_search_control"]["eval_budget"] = 8
        a_equal_all.abba_receipts[rk_i]["random_search_control"]["n_evals"] = 8
        self.assertIsNotNone(select_intel_gen9_winner(a_equal_all, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # Reject device/quant mismatch on receipt top-level, matched archive elite, and candidate genome
        a_bad_dev = _valid_hw_p3()
        a_bad_dev.abba_receipts[rk_i]["device"] = "nvidia_turing"
        self.assertIsNone(select_intel_gen9_winner(a_bad_dev, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        a_bad_tdev = _valid_hw_p3()
        a_bad_tdev.abba_receipts[rk_i]["target_device"] = "nvidia_turing"
        self.assertIsNone(select_intel_gen9_winner(a_bad_tdev, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        a_bad_qt = _valid_hw_p3()
        a_bad_qt.abba_receipts[rk_i]["quant"] = "f16"
        self.assertIsNone(select_intel_gen9_winner(a_bad_qt, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

        # Both candidate genome and archive elite share mismatched device or quant stored under rk_i
        wrong_dev_g = replace(win_q4k, device_profile="nvidia_turing")
        a_wrong_dev = _valid_hw_p3()
        a_wrong_dev.regimes[rk_i] = {
            "2,1,2": ArchiveEntry(wrong_dev_g, True, "hardware", 240.0, 8000.0, 240.0, 88, 4096, None, 1e-6, 0.75, (2, 1, 2), 310.0)
        }
        a_wrong_dev.abba_receipts[rk_i]["map_elites_best"]["genome"] = wrong_dev_g.to_dict()
        self.assertIsNone(select_intel_gen9_winner(a_wrong_dev, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))
        self.assertIsNone(select_device_winner(a_wrong_dev, "intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=False))

        wrong_qt_g = replace(win_q4k, quant_type="f16")
        a_wrong_qt = _valid_hw_p3()
        a_wrong_qt.regimes[rk_i] = {
            "2,1,2": ArchiveEntry(wrong_qt_g, True, "hardware", 240.0, 8000.0, 240.0, 88, 4096, None, 1e-6, 0.75, (2, 1, 2), 310.0)
        }
        a_wrong_qt.abba_receipts[rk_i]["map_elites_best"]["genome"] = wrong_qt_g.to_dict()
        self.assertIsNone(select_intel_gen9_winner(a_wrong_qt, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))


class TestLlmAsmHighRoiUpgrades(unittest.TestCase):
    def test_vk_runner_persistent_cb_baab_aa_and_strict_compile(self) -> None:
        import json
        import shutil
        import subprocess
        from unittest import mock
        from tools.sandrune.evolve.glsl_emitter import emit_and_compile
        from tools.sandrune.evolve.hardware_eval import calibrate_aa_noise_floor, parse_abba_result_json

        repo_root = Path(__file__).resolve().parents[3]
        vk_cpp = repo_root / "tools" / "sandrune" / "evolve" / "vk_runner.cpp"
        vk_src = vk_cpp.read_text(encoding="utf-8")

        for tok in (
            "VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT",
            "record_persistent_batch_cmd",
            "run_recorded_batch_us",
            "--auto-min-leg-ms",
            '\\"baab_alternation\\":true',
            '\\"effective_iters\\":',
            '\\"aa_noise_floor_pct\\":',
            '\\"ci95_width_pct\\":',
            "(r % 2) == 0",
        ):
            self.assertIn(tok, vk_src)

        gxx = shutil.which("g++")
        if gxx is not None:
            with tempfile.TemporaryDirectory() as td:
                out_bin = Path(td) / "vk_runner_strict"
                comp = subprocess.run(
                    [gxx, "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-std=c++17", str(vk_cpp), "-ldl", "-o", str(out_bin)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(comp.returncode, 0, comp.stderr)
                self.assertEqual(comp.stderr.strip(), "", f"Expected zero warnings, got:\n{comp.stderr}")

                bad_mode = subprocess.run([str(out_bin), "--mode", "bogus", "--spv", "/nonexistent.spv"], capture_output=True, text=True, check=False)
                self.assertEqual(bad_mode.returncode, 2)
                self.assertIn("--mode must be eval, abba, or aa", bad_mode.stderr)

                missing_spv = subprocess.run([str(out_bin), "--mode", "aa"], capture_output=True, text=True, check=False)
                self.assertEqual(missing_spv.returncode, 2)
                self.assertIn("--spv required", missing_spv.stderr)

        # Backwards compatibility when effective_iters/baab_alternation omitted, and populated when present
        ab_legacy = parse_abba_result_json(
            {
                "ab_parity_ok": True, "max_ab_diff": 0.0, "speedup_pct": 1.25,
                "samples_a_us": [101.0, 102.0], "samples_b_us": [100.0, 100.5],
                "a": {"parity_ok": True, "nmse": 0.0, "median_us": 101.5, "gflops": 100.0},
                "b": {"parity_ok": True, "nmse": 0.0, "median_us": 100.25, "gflops": 101.2},
            },
            est_mib=10.0,
        )
        self.assertIsNone(ab_legacy.effective_iters)
        self.assertFalse(ab_legacy.baab_alternation)

        ab_new = parse_abba_result_json(
            {
                "ab_parity_ok": True, "max_ab_diff": 0.0, "speedup_pct": 0.2,
                "effective_iters": 160, "baab_alternation": True,
                "samples_a_us": [100.2, 100.4], "samples_b_us": [100.0, 100.2],
                "a": {"parity_ok": True, "nmse": 0.0, "median_us": 100.3, "gflops": 100.0},
                "b": {"parity_ok": True, "nmse": 0.0, "median_us": 100.1, "gflops": 100.2},
            },
            est_mib=10.0,
        )
        self.assertEqual(ab_new.effective_iters, 160)
        self.assertTrue(ab_new.baab_alternation)

        tur = get_device_profile("nvidia_turing")
        g_vec = replace(baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336), k_unroll=2)
        with tempfile.TemporaryDirectory() as td:
            em = emit_and_compile(g_vec, tur, out_dir=Path(td))
            self.assertTrue(em.spirv_valid, em.validation_msg)
            aa_json = json.dumps({
                "mode": "aa",
                "effective_iters": 128,
                "baab_alternation": True,
                "aa_noise_floor_pct": 0.15,
                "device_name": "NVIDIA GeForce RTX 2060",
                "vram_peak_mib": 16.0,
                "ab_parity_ok": True,
                "max_ab_diff": 0.0,
                "speedup_pct": -0.15,
                "a": {"parity_ok": True, "nmse": 1e-6, "median_us": 100.0, "gflops": 100.0},
                "b": {"parity_ok": True, "nmse": 1e-6, "median_us": 100.15, "gflops": 99.85},
                "samples_a_us": [100.0, 100.1, 99.9, 100.0],
                "samples_b_us": [100.1, 100.2, 100.1, 100.15],
            })
            captured_cmds: list[list[str]] = []

            def fake_run(cmd, **_kwargs):
                captured_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout=aa_json, stderr="")

            with mock.patch("tools.sandrune.evolve.hardware_eval.ensure_remote_vk_runner", return_value="/tmp/vk_runner"), \
                 mock.patch("tools.sandrune.evolve.hardware_eval._upload_spv", return_value="/tmp/a.spv"), \
                 mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run", side_effect=fake_run):
                nf, ci_lo, ci_hi = calibrate_aa_noise_floor(
                    g_vec, em, 4096, 1, 14336, gpu_index=1, auto_min_leg_ms=10.0, profile=tur,
                )
            self.assertAlmostEqual(nf, 0.15, places=6)
            self.assertLessEqual(ci_lo, ci_hi)
            self.assertTrue(captured_cmds)
            self.assertIn("--mode aa", captured_cmds[0][-1])
            self.assertIn("--auto-min-leg-ms 10.000", captured_cmds[0][-1])

    def test_spirv_feature_extractor_and_online_ridge_surrogate(self) -> None:
        import math
        import random
        from tools.sandrune.evolve.glsl_emitter import emit_and_compile, find_glslc
        from tools.sandrune.evolve.static_prefilter import (
            OnlineRidgeSurrogate,
            SpirvStaticFeatureExtractor,
            static_prefilter,
        )

        # 1. Fail-closed on <10 obs and invalid inputs
        sur = OnlineRidgeSurrogate(min_observations=10)
        for i in range(9):
            sur.add_observation([float(i), float(i * 2 + 1), 1.0], float(3 * i + 2))
        self.assertFalse(sur.fit())
        self.assertFalse(sur.is_fitted)
        self.assertIsNone(sur.predict([1.0, 3.0, 1.0]))

        for bad_val in (float("nan"), float("inf"), float("-inf"), True, "1.0"):
            with self.assertRaises(ValueError):
                sur.add_observation([1.0, 2.0, bad_val], 5.0)  # type: ignore[list-item]
            with self.assertRaises(ValueError):
                sur.add_observation([1.0, 2.0, 3.0], bad_val)  # type: ignore[arg-type]

        # 2. 5-fold CV accuracy on synthetic multi-feature dataset (>=12 observations)
        rng = random.Random(7)
        sur_ok = OnlineRidgeSurrogate(min_observations=10, n_folds=5, seed=7)
        for _ in range(30):
            x0 = rng.uniform(0.5, 5.0)
            x1 = rng.uniform(-3.0, 3.0)
            x2 = rng.uniform(1.0, 10.0)
            y = 12.0 * x0 - 4.5 * x1 + 2.0 * x2 + 7.5 + rng.gauss(0.0, 0.05)
            sur_ok.add_observation([x0, x1, x2], y)
        self.assertTrue(sur_ok.fit())
        self.assertTrue(sur_ok.is_fitted)
        self.assertIn(sur_ok.best_alpha, OnlineRidgeSurrogate.DEFAULT_ALPHAS)
        self.assertIsNotNone(sur_ok.cv_mse)
        self.assertLess(sur_ok.cv_mse, 0.1)  # type: ignore[arg-type]
        pred = sur_ok.predict([2.0, -1.0, 4.0])
        self.assertIsNotNone(pred)
        self.assertAlmostEqual(pred, 12.0 * 2.0 - 4.5 * (-1.0) + 2.0 * 4.0 + 7.5, delta=0.5)  # type: ignore[arg-type]
        self.assertIsNone(sur_ok.predict([2.0, float("nan"), 4.0]))
        self.assertIsNone(sur_ok.predict([2.0, -1.0]))

        # Singular linear system fails closed cleanly (via _solve_linear_system)
        self.assertIsNone(OnlineRidgeSurrogate._solve_linear_system([[1.0, 2.0], [2.0, 4.0]], [3.0, 6.0]))
        self.assertIsNone(OnlineRidgeSurrogate._solve_linear_system([[float("nan"), 0.0], [0.0, 1.0]], [1.0, 1.0]))

        # 3. Real SPIR-V feature extraction + static_prefilter surrogate integration & fallback
        tur = get_device_profile("nvidia_turing")
        if find_glslc() is not None:
            with tempfile.TemporaryDirectory() as td:
                g_mm = baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
                em_mm = emit_and_compile(g_mm, tur, out_dir=Path(td))
                self.assertTrue(em_mm.spirv_valid, em_mm.validation_msg)
                fdict = SpirvStaticFeatureExtractor.extract_dict(spv_path=em_mm.spv_path, genome=g_mm)
                fvec = SpirvStaticFeatureExtractor.extract_vector(spv_path=em_mm.spv_path, genome=g_mm)
                self.assertEqual(len(fvec), len(SpirvStaticFeatureExtractor.FEATURE_NAMES))
                self.assertTrue(all(math.isfinite(v) for v in fvec))
                self.assertGreater(fdict["spv_words"], 100.0)
                self.assertGreater(fdict["op_load"], 0.0)
                self.assertGreater(fdict["op_store"], 0.0)
                self.assertGreater(fdict["op_constant"], 0.0)
                self.assertGreater(fdict["op_barrier"], 0.0)

                with self.assertRaises(ValueError):
                    SpirvStaticFeatureExtractor.parse_spirv_word_counts(b"bad!")

                # Unfitted surrogate falls back to exact analytical static_score
                v_base = static_prefilter(g_mm, tur, compile_spirv=True, out_dir=Path(td))
                v_unfit = static_prefilter(g_mm, tur, compile_spirv=True, out_dir=Path(td), surrogate=sur)
                self.assertTrue(v_base.passed and v_unfit.passed)
                self.assertIsNone(v_unfit.surrogate_score)
                self.assertAlmostEqual(v_unfit.static_score, v_base.static_score, places=9)

                # Fitted surrogate ranks candidates when >=10 observations present
                sur_spv = OnlineRidgeSurrogate(min_observations=10, n_folds=5, seed=11)
                for idx_obs in range(12):
                    g_obs = replace(g_mm, shmem_pad=(idx_obs % 4) * 2)
                    fv = SpirvStaticFeatureExtractor.extract_vector(spv_bytes=em_mm.spv_path.read_bytes(), genome=g_obs)
                    sur_spv.add_observation(fv, 500.0 + 10.0 * (idx_obs % 4))
                self.assertTrue(sur_spv.fit())
                v_fit = static_prefilter(g_mm, tur, compile_spirv=True, out_dir=Path(td), surrogate=sur_spv)
                self.assertTrue(v_fit.passed)
                self.assertIsNotNone(v_fit.surrogate_score)
                self.assertEqual(v_fit.static_score, v_fit.surrogate_score)

    def test_row_interleave_stride_ilp_and_ast_assert_zero(self) -> None:
        import ast
        import random
        from tools.sandrune.evolve.glsl_emitter import emit_and_compile, emit_glsl_source, find_glslc
        from tools.sandrune.evolve.kernel_space import KernelGenome, mutate
        from tools.sandrune.evolve.static_prefilter import static_prefilter

        # 1. Validation in __post_init__, backwards-compatible from_dict, and genome_id invariance for stride=1
        for bad_stride in (0, 3, 8, -1, True, "2", None):
            with self.assertRaises(ValueError):
                KernelGenome(
                    op="mul_mat_vecq", quant_type="q4_K", device_profile="amd_rdna2",
                    num_rows=4, row_interleave_stride=bad_stride,  # type: ignore[arg-type]
                )

        amd = get_device_profile("amd_rdna2")
        tur = get_device_profile("nvidia_turing")
        g_base_mmv = baseline_genome(amd, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
        self.assertEqual(g_base_mmv.row_interleave_stride, 1)
        legacy_dict = g_base_mmv.to_dict()
        legacy_dict.pop("row_interleave_stride", None)
        g_rt = KernelGenome.from_dict(legacy_dict)
        self.assertEqual(g_rt.row_interleave_stride, 1)
        self.assertEqual(g_rt.genome_id(), g_base_mmv.genome_id())

        # Incompatible num_rows / op rejected by static_prefilter and emitter
        g_bad_rows = replace(g_base_mmv, num_rows=3, row_interleave_stride=2, origin="mutated")
        self.assertFalse(static_prefilter(g_bad_rows, amd, compile_spirv=False).passed)
        with self.assertRaises(ValueError):
            emit_glsl_source(g_bad_rows, amd)
        g_bad_op = replace(baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336), row_interleave_stride=2, origin="mutated")
        self.assertFalse(static_prefilter(g_bad_op, tur, compile_spirv=False).passed)

        # 2. Mutation explores row_interleave_stride in {2, 4} when num_rows >= 2
        g_nr4 = replace(g_base_mmv, num_rows=4, origin="mutated")
        seen_strides = {mutate(g_nr4, random.Random(s), amd, n_cols=1).row_interleave_stride for s in range(128)}
        self.assertTrue({2, 4}.issubset(seen_strides), f"Expected strides {{2, 4}}, got {seen_strides}")

        # 3. GLSL baseline bit-identity for stride=1 and real SPIR-V SHA-256 diff + spirv-val for stride=2, 4
        if find_glslc() is not None:
            with tempfile.TemporaryDirectory() as td:
                for prof, qt in ((amd, "q4_0"), (amd, "q4_K"), (tur, "q8_0")):
                    base_orig = baseline_genome(prof, "mul_mat_vecq", qt, 4096, 1, 14336)
                    src_orig, _, _, _ = emit_glsl_source(base_orig, prof)
                    self.assertNotIn("ROW_INTERLEAVE_STRIDE", src_orig)

                    g1 = replace(base_orig, num_rows=4, row_interleave_stride=1, origin="mutated")
                    g2 = replace(g1, row_interleave_stride=2)
                    g4 = replace(g1, row_interleave_stride=4)
                    src1, _, _, _ = emit_glsl_source(g1, prof)
                    src2, _, _, _ = emit_glsl_source(g2, prof)
                    src4, _, _, _ = emit_glsl_source(g4, prof)
                    self.assertNotIn("ROW_INTERLEAVE_STRIDE", src1)
                    self.assertIn("#define ROW_INTERLEAVE_STRIDE 2u", src2)
                    self.assertIn("#define ROW_INTERLEAVE_STRIDE 4u", src4)

                    em1 = emit_and_compile(g1, prof, out_dir=Path(td))
                    em2 = emit_and_compile(g2, prof, out_dir=Path(td))
                    em4 = emit_and_compile(g4, prof, out_dir=Path(td))
                    self.assertTrue(em1.spirv_valid, em1.validation_msg)
                    self.assertTrue(em2.spirv_valid, em2.validation_msg)
                    self.assertTrue(em4.spirv_valid, em4.validation_msg)
                    self.assertEqual(len({em1.spv_sha256, em2.spv_sha256, em4.spv_sha256}), 3)

        # 4. Zero bare assert statements across all production modules under tools/sandrune/evolve/
        evolve_dir = Path(__file__).resolve().parent
        for py_file in sorted(evolve_dir.glob("*.py")):
            if py_file.name.startswith("test_"):
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
            self.assertEqual(assert_lines, [], f"Bare assert found in {py_file.name} at lines {assert_lines}")

    def test_pr33_pass1_audit_regressions(self) -> None:
        import json as _json
        import shutil
        import subprocess
        from unittest import mock
        from tools.sandrune.evolve.glsl_emitter import emit_glsl_source, find_glslc
        from tools.sandrune.evolve.hardware_eval import EvalResult
        from tools.sandrune.evolve.map_elites import ConstrainedMapElitesArchive, run_evolution_campaign
        from tools.sandrune.evolve.static_prefilter import OnlineRidgeSurrogate

        # P2-4: OnlineRidgeSurrogate fails closed on extreme 1e200 inputs (no OverflowError)
        sur_ovf = OnlineRidgeSurrogate(min_observations=10, n_folds=5, seed=7)
        for i in range(12):
            sur_ovf.add_observation([1e200 if i % 2 == 0 else -1e200, float(i)], 100.0 + float(i))
        self.assertFalse(sur_ovf.fit())
        self.assertFalse(sur_ovf.is_fitted)

        sur_ovf_y = OnlineRidgeSurrogate(min_observations=10, n_folds=5, seed=7)
        for i in range(12):
            sur_ovf_y.add_observation([float(i), float(i * 2)], 1e200 if i % 2 == 0 else -1e200)
        self.assertFalse(sur_ovf_y.fit())
        self.assertFalse(sur_ovf_y.is_fitted)

        # P2-6: emit_glsl_source rejects row_interleave_stride > 1 on non-mul_mat_vecq ops
        tur = get_device_profile("nvidia_turing")
        intel = get_device_profile("intel_uhd_gen9")
        g_mm_cm1 = replace(baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336), row_interleave_stride=2, origin="mutated")
        with self.assertRaises(ValueError):
            emit_glsl_source(g_mm_cm1, tur)
        g_mm_scalar = replace(baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096), row_interleave_stride=2, origin="mutated")
        with self.assertRaises(ValueError):
            emit_glsl_source(g_mm_scalar, intel)

        # P2-7: run_evolution_campaign feeds observations into OnlineRidgeSurrogate and fits it
        if find_glslc() is not None:
            sur_live = OnlineRidgeSurrogate(min_observations=3, n_folds=3, seed=3)
            arch = ConstrainedMapElitesArchive()
            call_idx = [0]

            def _fake_eval(g, em, **kwargs):
                call_idx[0] += 1
                return EvalResult(
                    ok=True,
                    parity_ok=True,
                    nmse=1e-7,
                    max_abs=1e-4,
                    max_rel=1e-4,
                    nan_inf=0,
                    reg_count=64,
                    shmem_bytes=4096,
                    stack_bytes=0,
                    local_mem_bytes=0,
                    binary_size=4096,
                    median_us=100.0 + float(call_idx[0]),
                    gflops=500.0 + float(call_idx[0]) * 5.0,
                    vram_peak_mib=32.0,
                    samples_us=(100.0,),
                    spill_count=0,
                    fill_count=0,
                    dispatch_width=32,
                )

            from tools.sandrune.evolve.map_elites import _seed_structured_candidates as _orig_seeds

            with mock.patch("tools.sandrune.evolve.map_elites.run_remote_eval", side_effect=_fake_eval), \
                 mock.patch("tools.sandrune.evolve.map_elites.run_remote_abba", return_value=None), \
                 mock.patch("tools.sandrune.evolve.map_elites._seed_structured_candidates", side_effect=lambda *a, **kw: _orig_seeds(*a, **kw)[:4]):
                run_evolution_campaign(
                    arch,
                    intel,
                    "mul_mm_scalar",
                    "q4_K",
                    4096,
                    64,
                    4096,
                    budget=4,
                    compare_random=False,
                    surrogate=sur_live,
                )
            self.assertGreaterEqual(sur_live.observation_count, 3)
            self.assertTrue(sur_live.is_fitted)

        # P1-3 & P2-5: vk_runner CLI rejects bad numeric args and mismatched --mode aa with exit 2 + JSON (never SIGABRT)
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is not None:
            runner_src = Path(__file__).resolve().parent / "vk_runner.cpp"
            with tempfile.TemporaryDirectory() as td:
                runner_bin = Path(td) / "vk_runner_test"
                comp = subprocess.run(
                    [cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", str(runner_src), "-o", str(runner_bin), "-ldl"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(comp.returncode, 0, comp.stderr)
                bad_cases = [
                    ["--mode", "eval", "--spv", "/nonexistent", "--auto-min-leg-ms", "notanumber"],
                    ["--mode", "eval", "--spv", "/nonexistent", "--iters", "10abc"],
                    ["--mode", "eval", "--spv", "/nonexistent", "--auto-min-leg-ms", "NaN"],
                    ["--mode", "aa", "--spv", "a.spv", "--spv-b", "b.spv"],
                    ["--mode", "aa", "--spv", "a.spv", "--spec-b", "1,2,3"],
                ]
                for args in bad_cases:
                    proc = subprocess.run([str(runner_bin), *args], capture_output=True, text=True)
                    self.assertEqual(proc.returncode, 2, f"args={args} rc={proc.returncode} stderr={proc.stderr!r}")
                    payload = _json.loads(proc.stderr.strip())
                    self.assertIn("error", payload)

    def test_pr41_swizzle_b_radv_aco_feasibility_and_exporters(self) -> None:
        import subprocess
        from unittest import mock
        from tools.sandrune.evolve.export_patch import (
            export_amd_rdna2_patch,
            export_turing_patch,
            get_verified_amd_rdna2_winners,
            get_verified_turing_winners,
        )
        from tools.sandrune.evolve.glsl_emitter import emit_and_compile, emit_glsl_source, find_glslc
        from tools.sandrune.evolve.hardware_eval import EvalResult
        from tools.sandrune.evolve.map_elites import _is_zero_spill_feasible, run_evolution_campaign

        repo_root = Path(__file__).resolve().parents[3]
        tur = get_device_profile("nvidia_turing")
        rdna2 = get_device_profile("amd_rdna2")

        # 1. Bug 1: mul_mm_cm1 swizzle_b emission updates all buf_b_rm sites and passes glslc + spirv-val
        base_cm1 = baseline_genome(tur, "mul_mm_cm1", "q8_0", 4096, 512, 14336)
        swz_b = CuTeSwizzle(b_bits=2, m_base=4, s_shift=4, row_bits=6, col_bits=7)
        swz_g = replace(
            base_cm1,
            block_size=256,
            bm=128,
            bn=128,
            bk=64,
            wm=32,
            wn=64,
            wmiter=2,
            b_row_major=1,
            swizzle_b=swz_b,
            origin="mutated",
        )
        glsl_src, _, _, _ = emit_glsl_source(swz_g, tur)
        self.assertIn("coopMatLoad(cache_b_col[cm_col], buf_b_rm,", glsl_src)
        self.assertIn("^", glsl_src)
        if find_glslc() is not None:
            em = emit_and_compile(swz_g, tur)
            self.assertTrue(em.spirv_valid, f"swizzle_b SPIR-V failed: {em.validation_msg}")
            self.assertIsNotNone(em.spv_path)

        # 2. Bug 2: vk_runner parses RADV ACO stat names + map_elites accepts NVIDIA stack_bytes==0, spill_count=None
        runner_src = (Path(__file__).resolve().parent / "vk_runner.cpp").read_text(encoding="utf-8")
        self.assertIn('"VGPRs"', runner_src)
        self.assertIn('"Spilled VGPRs"', runner_src)
        self.assertIn('"Scratch Size"', runner_src)

        def _mk_eval(
            *,
            reg_count: int | None = 104,
            stack_bytes: int | None = 0,
            spill_count: int | None = None,
            ok: bool = True,
            parity_ok: bool = True,
        ) -> EvalResult:
            return EvalResult(
                ok=ok,
                parity_ok=parity_ok,
                nmse=0.0,
                max_abs=0.0,
                max_rel=0.0,
                nan_inf=0,
                reg_count=reg_count,
                shmem_bytes=35840,
                stack_bytes=stack_bytes,
                local_mem_bytes=0,
                binary_size=4096,
                median_us=5800.45,
                gflops=10366.4,
                vram_peak_mib=64.0,
                samples_us=(5800.45,),
                spill_count=spill_count,
                fill_count=None,
                dispatch_width=32,
            )

        self.assertTrue(_is_zero_spill_feasible(_mk_eval(stack_bytes=0, spill_count=None)))
        self.assertTrue(_is_zero_spill_feasible(_mk_eval(stack_bytes=0, spill_count=0)))
        self.assertTrue(_is_zero_spill_feasible(_mk_eval(stack_bytes=None, spill_count=0)))
        self.assertFalse(_is_zero_spill_feasible(_mk_eval(stack_bytes=16, spill_count=None)))
        self.assertFalse(_is_zero_spill_feasible(_mk_eval(stack_bytes=0, spill_count=4)))
        self.assertFalse(_is_zero_spill_feasible(_mk_eval(stack_bytes=None, spill_count=None)))
        self.assertFalse(_is_zero_spill_feasible(_mk_eval(stack_bytes=-1, spill_count=0)))
        self.assertFalse(_is_zero_spill_feasible(_mk_eval(reg_count=0, stack_bytes=0, spill_count=None)))

        # Live campaign loop marks NVIDIA stack_bytes=0, spill_count=None as feasible
        if find_glslc() is not None:
            nv_arch = ConstrainedMapElitesArchive()
            with mock.patch("tools.sandrune.evolve.map_elites.run_remote_eval", return_value=_mk_eval(stack_bytes=0, spill_count=None)), \
                 mock.patch("tools.sandrune.evolve.map_elites.run_remote_abba", return_value=None), \
                 mock.patch("tools.sandrune.evolve.map_elites._seed_structured_candidates", return_value=[]):
                run_evolution_campaign(
                    nv_arch, tur, "mul_mm_cm1", "q8_0", 4096, 512, 14336,
                    budget=1, compare_random=False,
                )
            nv_rk = regime_key("nvidia_turing", "mul_mm_cm1", "q8_0", 4096, 512, 14336)
            nv_best = nv_arch.best_entry(nv_rk, feasible_only=True)
            self.assertIsNotNone(nv_best)
            self.assertTrue(nv_best.feasible)  # type: ignore[union-attr]
            self.assertGreater(nv_best.fitness, 0.0)  # type: ignore[union-attr]

        # 3. Bug 3: Turing mm_l_q8 winner + export_amd_rdna2_patch produce valid git-apply-checked diffs
        def _add_win(
            arch_obj: ConstrainedMapElitesArchive,
            dev_name: str,
            op: str,
            quant: str,
            m: int,
            n: int,
            k: int,
            win_g: KernelGenome,
            spd: float,
            gflops: float,
        ) -> None:
            rk = regime_key(dev_name, op, quant, m, n, k)
            arch_obj.insert(
                rk,
                ArchiveEntry(win_g, True, "hardware", gflops, 1000.0, gflops, 96, 24960, 0, 0.0, 0.75, (2, 1, 1), gflops),
            )
            arch_obj.abba_receipts[rk] = {
                "eval_kind": "hardware",
                "eval_source": f"remote_ssh:{dev_name}-box:gpu0",
                "budget": 20,
                "map_elites_best": {"genome": win_g.to_dict(), "gflops": gflops},
                "map_elites_abba": {
                    "ok": True,
                    "a_parity_ok": True,
                    "b_parity_ok": True,
                    "ab_parity_ok": True,
                    "speedup_pct": spd,
                    "ci95_low_pct": spd - 1.0,
                    "ci95_high_pct": spd + 1.0,
                },
                "random_search_control": {
                    "completed": True,
                    "evals_used": 20,
                    "budget": 20,
                    "abba_vs_baseline": {
                        "ok": True,
                        "a_parity_ok": True,
                        "b_parity_ok": True,
                        "ab_parity_ok": True,
                        "speedup_pct": 0.0,
                    },
                },
            }

        tur_arch = ConstrainedMapElitesArchive()
        win_q8_l = replace(
            base_cm1,
            block_size=256,
            bm=128,
            bn=128,
            bk=64,
            wm=32,
            wn=64,
            wmiter=2,
            stage_alias_buf_a=0,
            origin="crossover",
        )
        _add_win(tur_arch, "nvidia_turing", "mul_mm_cm1", "q8_0", 4096, 512, 14336, win_q8_l, 14.26, 10366.4)
        tur_wins = get_verified_turing_winners(tur_arch, min_speedup_pct=5.0, require_hardware=True)
        self.assertIn("mm_l_q8", tur_wins)

        rdna2_arch = ConstrainedMapElitesArchive()
        base_r2_mm_q4k = baseline_genome(rdna2, "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        win_r2_mm_q4k = replace(
            base_r2_mm_q4k,
            block_size=256,
            bm=128,
            bn=64,
            bk=64,
            wm=32,
            wn=32,
            wmiter=1,
            tm=4,
            tn=4,
            tk=1,
            k_loop_unroll=0,
            origin="seeded",
        )
        win_r2_mm_q8 = replace(win_r2_mm_q4k, quant_type="q8_0", k_loop_unroll=1)
        base_r2_mv_q4k = baseline_genome(rdna2, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
        win_r2_mv_q4k = replace(
            base_r2_mv_q4k,
            block_size=128,
            num_rows=6,
            k_unroll=1,
            reduction="hybrid",
            origin="seeded",
        )
        _add_win(rdna2_arch, "amd_rdna2", "mul_mm_scalar", "q4_K", 4096, 64, 4096, win_r2_mm_q4k, 15.37, 1382.0)
        _add_win(rdna2_arch, "amd_rdna2", "mul_mm_scalar", "q8_0", 4096, 64, 4096, win_r2_mm_q8, 3.44, 1439.0)
        _add_win(rdna2_arch, "amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336, win_r2_mv_q4k, 6.49, 269.12)
        r2_wins = get_verified_amd_rdna2_winners(rdna2_arch, min_speedup_pct=3.0, require_hardware=True)
        self.assertIn("mm_m_q4k", r2_wins)
        self.assertIn("mm_m_q8", r2_wins)
        self.assertIn("mv_q4k_n1", r2_wins)

        with tempfile.TemporaryDirectory() as td:
            tur_arch_p = Path(td) / "tur_q8.json"
            tur_patch_p = Path(td) / "tur_q8.patch"
            tur_arch.save(tur_arch_p)
            export_turing_patch(tur_arch_p, tur_patch_p, min_speedup_pct=5.0, require_hardware=True)
            tur_ptxt = tur_patch_p.read_text(encoding="utf-8")
            self.assertIn("GGML_TYPE_Q8_0", tur_ptxt)
            self.assertIn("256u, 128u, 128u, 64u, 32u, 64u", tur_ptxt)
            chk_tur = subprocess.run(
                ["git", "apply", "--check", str(tur_patch_p)],
                cwd=str(repo_root), capture_output=True, text=True, check=False,
            )
            self.assertEqual(chk_tur.returncode, 0, chk_tur.stderr)

            r2_arch_p = Path(td) / "rdna2.json"
            r2_patch_p = Path(td) / "rdna2.patch"
            rdna2_arch.save(r2_arch_p)
            export_amd_rdna2_patch(r2_arch_p, r2_patch_p, min_speedup_pct=3.0, require_hardware=True)
            r2_ptxt = r2_patch_p.read_text(encoding="utf-8")
            self.assertIn("AMD_RDNA2", r2_ptxt)
            self.assertIn("ROLL_SCALAR_K", r2_ptxt)
            self.assertIn("den_rows = 6u;", r2_ptxt)
            self.assertNotIn("                        rows = 6u;", r2_ptxt)
            self.assertNotIn("MMVQ_ALLOW_HOIST", r2_ptxt)
            self.assertIn("DMMV_WG_SIZE_LARGE", r2_ptxt)
            chk_r2 = subprocess.run(
                ["git", "apply", "--check", str(r2_patch_p)],
                cwd=str(repo_root), capture_output=True, text=True, check=False,
            )
            self.assertEqual(chk_r2.returncode, 0, chk_r2.stderr)

            # PR #41 P1-2 / P2-2: Re-exporting unrolled mm_m_q4k removes stale ROLL_SCALAR_K,
            # and re-exporting mv_q4k_n1 replaces (never duplicates) the RDNA2 q8_1 pipeline block.
            rdna2_unroll_arch = ConstrainedMapElitesArchive()
            win_r2_mm_q4k_u1 = replace(win_r2_mm_q4k, k_loop_unroll=1)
            win_r2_mv_q4k_r4 = replace(win_r2_mv_q4k, num_rows=4, k_unroll=2)
            _add_win(rdna2_unroll_arch, "amd_rdna2", "mul_mm_scalar", "q4_K", 4096, 64, 4096, win_r2_mm_q4k_u1, 16.0, 1400.0)
            _add_win(rdna2_unroll_arch, "amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336, win_r2_mv_q4k_r4, 7.5, 272.0)
            r2_u1_p = Path(td) / "rdna2_u1.json"
            r2_u1_patch_p = Path(td) / "rdna2_u1.patch"
            rdna2_unroll_arch.save(r2_u1_p)
            export_amd_rdna2_patch(r2_u1_p, r2_u1_patch_p, min_speedup_pct=3.0, require_hardware=True)
            r2_u1_txt = r2_u1_patch_p.read_text(encoding="utf-8")
            self.assertIn("-            spec[14] = 1u;  // constantID=14: RDNA2 ROLL_SCALAR_K", r2_u1_txt)
            self.assertNotIn("+            spec[14] = 1u;", r2_u1_txt)
            self.assertIn("-                            den_rows = rdna2_sg64_ok ? 4u : 6u;", r2_u1_txt)
            self.assertIn("+                            den_rows = 4u;", r2_u1_txt)
            self.assertNotIn("                            rows = 4u;", r2_u1_txt)
            self.assertNotIn("MMVQ_ALLOW_HOIST", r2_u1_txt)
            chk_r2_u1 = subprocess.run(
                ["git", "apply", "--check", str(r2_u1_patch_p)],
                cwd=str(repo_root), capture_output=True, text=True, check=False,
            )
            self.assertEqual(chk_r2_u1.returncode, 0, chk_r2_u1.stderr)

    def test_pr42_apple_agx_decode_seeds_and_legacy_ku_only_export(self) -> None:
        from tools.sandrune.evolve.export_patch import _patch_mul_mat_vecq_comp
        from tools.sandrune.evolve.flywheel import generate_flywheel_candidates
        from tools.sandrune.evolve.map_elites import _seed_structured_candidates

        repo_root = Path(__file__).resolve().parents[3]
        agx = get_device_profile("apple_agx_m1")
        tur = get_device_profile("nvidia_turing")

        # 1. Apple AGX decode seeds cover use_hoist=0, num_rows=8, k_unroll in (1, 2), hybrid & shmem
        for qt in ("q4_K", "q8_0", "q4_0"):
            seeds = _seed_structured_candidates(agx, "mul_mat_vecq", qt, 4096, 1, 14336)
            agx_combos = {
                (g.use_hoist, g.num_rows, g.k_unroll, g.reduction)
                for g in seeds
                if g.use_hoist == 0 and g.num_rows == 8 and g.k_unroll in (1, 2) and g.reduction in ("hybrid", "shmem")
            }
            self.assertEqual(
                agx_combos,
                {
                    (0, 8, 1, "hybrid"),
                    (0, 8, 2, "hybrid"),
                    (0, 8, 1, "shmem"),
                    (0, 8, 2, "shmem"),
                },
                f"Missing Apple AGX decode seeds for {qt}: {agx_combos}",
            )
            self.assertTrue(any(g.origin == "agx_decode_seed" for g in seeds))

            # Flywheel candidate generator also proposes Apple AGX decode seeds directly
            fw_cands = generate_flywheel_candidates(
                agx, "mul_mat_vecq", qt, 4096, 1, 14336,
                elites=[], seen_signatures=set(), generation=0, budget=12, seed=7,
            )
            fw_agx = [
                c.genome for c in fw_cands
                if c.genome.origin == "agx_decode_seed"
                and c.genome.use_hoist == 0
                and c.genome.num_rows == 8
                and c.genome.k_unroll in (1, 2)
                and c.genome.reduction in ("hybrid", "shmem")
            ]
            self.assertGreaterEqual(len(fw_agx), 4, f"Expected >=4 flywheel AGX decode seeds for {qt}")
            self.assertEqual({g.reduction for g in fw_agx}, {"hybrid", "shmem"})
            self.assertEqual({g.k_unroll for g in fw_agx}, {1, 2})

        # Non-AGX profiles keep their existing seed set without shmem/agx_decode_seed pollution
        tur_seeds = _seed_structured_candidates(tur, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
        self.assertFalse(any(g.origin == "agx_decode_seed" for g in tur_seeds))
        self.assertFalse(any(g.reduction == "shmem" for g in tur_seeds))

        # 2. Latent P2 fix: legacy mul_mat_vecq.comp with needs_ku_patch=True, needs_hoist_spec=False
        # must NOT emit an undeclared MMVQ_ALLOW_HOIST reference in the NUM_ROWS == 2u tail guard.
        mv_path = repo_root / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "mul_mat_vecq.comp"
        cur_mv = mv_path.read_text(encoding="utf-8")
        # Construct legacy mul_mat_vecq.comp pre-PR#40 (without MMVQ_K_UNROLL or MMVQ_ALLOW_HOIST decls/branches)
        legacy_mv = cur_mv.replace("layout(constant_id = 3) const uint MMVQ_K_UNROLL = 4u;\n", "", 1)
        legacy_mv = legacy_mv.replace("layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;\n", "", 1)
        legacy_mv = legacy_mv.replace("if (hoist_a && MMVQ_ALLOW_HOIST != 0u) {", "if (hoist_a) {")
        legacy_mv = legacy_mv.replace("if (MMVQ_ALLOW_HOIST != 0u && NUM_ROWS == 2u) {", "if (NUM_ROWS == 2u) {")
        loop_start = legacy_mv.index("    if (MMVQ_K_UNROLL == 1u) {\n")
        loop_end = legacy_mv.index("\n    reduce_result(", loop_start)
        legacy_loop = (
            "    while (num_iters >= 4) {\n"
            "        // Manually partially unroll the loop\n"
            "        [[unroll]] for (uint k = 0; k < 4; ++k) {\n"
            "            iter(temp, first_row, num_rows, col, b_qs_idx);\n"
            "            col += col_stride;\n"
            "        }\n"
            "\n"
            "        num_iters -= 4;\n"
            "    }\n"
            "\n"
            "    if (num_iters >= 2) {\n"
            "        // Manually partially unroll the loop\n"
            "        iter(temp, first_row, num_rows, col, b_qs_idx);\n"
            "        col += col_stride;\n"
            "        iter(temp, first_row, num_rows, col, b_qs_idx);\n"
            "        col += col_stride;\n"
            "        num_iters -= 2;\n"
            "    }\n"
            "\n"
            "    if (num_iters > 0) {\n"
            "        iter(temp, first_row, num_rows, col, b_qs_idx);\n"
            "    }\n"
        )
        legacy_mv = legacy_mv[:loop_start] + legacy_loop + legacy_mv[loop_end:]
        self.assertNotIn("MMVQ_K_UNROLL", legacy_mv)
        self.assertNotIn("MMVQ_ALLOW_HOIST", legacy_mv)

        # Case A: needs_ku_patch=True, needs_hoist_spec=False (q4_K, k_unroll=1, use_hoist=1)
        win_ku_only = replace(
            baseline_genome(tur, "mul_mat_vecq", "q4_K", 4096, 1, 14336),
            block_size=128, num_rows=6, reduction="hybrid", k_unroll=1, use_hoist=1, origin="seeded",
        )
        patched_ku_only = _patch_mul_mat_vecq_comp(legacy_mv, {"mv_q4k_n1": (win_ku_only, 6.5, 0.0, 270.0)})
        self.assertIn("layout(constant_id = 3) const uint MMVQ_K_UNROLL = 4u;", patched_ku_only)
        self.assertIn("if (MMVQ_K_UNROLL == 1u) {", patched_ku_only)
        self.assertNotIn("MMVQ_ALLOW_HOIST", patched_ku_only)
        self.assertIn("if (NUM_ROWS == 2u) {", patched_ku_only)

        # Case B: needs_ku_patch=True, needs_hoist_spec=True (q4_K, k_unroll=1, use_hoist=0)
        win_hoist = replace(win_ku_only, use_hoist=0)
        patched_hoist = _patch_mul_mat_vecq_comp(legacy_mv, {"mv_q4k_n1": (win_hoist, 7.0, 0.0, 275.0)})
        self.assertIn("layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;", patched_hoist)
        self.assertIn("if (MMVQ_ALLOW_HOIST != 0u && NUM_ROWS == 2u) {", patched_hoist)

    def test_pr44_turing_kquant_and_round2_pipeline_fixes(self) -> None:
        import shutil
        import subprocess
        from unittest import mock

        from tools.sandrune.evolve import flywheel, glsl_emitter, hardware_eval
        from tools.sandrune.evolve.bootstrap import RawProbeData, seal_runtime_profile
        from tools.sandrune.evolve.export_patch import (
            _patch_ggml_vulkan_cpp,
            _validate_turing_cm1_lowerable,
            export_turing_patch,
            get_verified_turing_winners,
            select_device_winner,
        )

        repo_root = Path(__file__).resolve().parents[3]
        tur = get_device_profile("nvidia_turing")
        agx = get_device_profile("apple_agx_m1")
        cpp_orig = (repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").read_text(encoding="utf-8")

        # 1. [P1-2] Non-destructive, per-quant, strictly idempotent _patch_ggml_vulkan_cpp + mm_l_q5_k
        def _add_hw_win(
            arch_obj: ConstrainedMapElitesArchive,
            quant: str,
            win_g: KernelGenome,
            spd: float,
            gflops: float,
            *,
            n_cols: int = 512,
        ) -> None:
            rk = regime_key("nvidia_turing", "mul_mm_cm1", quant, 4096, n_cols, 14336)
            arch_obj.insert(
                rk,
                ArchiveEntry(win_g, True, "hardware", gflops, 1000.0, gflops, 104, 35840, 0, 0.0, 0.75, (2, 1, 1), gflops),
            )
            arch_obj.abba_receipts[rk] = {
                "eval_kind": "hardware",
                "eval_source": "remote_ssh:rtx2060-box:gpu0",
                "budget": 20,
                "map_elites_best": {"genome": win_g.to_dict(), "gflops": gflops},
                "map_elites_abba": {
                    "ok": True,
                    "a_parity_ok": True,
                    "b_parity_ok": True,
                    "ab_parity_ok": True,
                    "speedup_pct": spd,
                    "ci95_low_pct": spd - 0.5,
                    "ci95_high_pct": spd + 0.5,
                },
                "random_search_control": {
                    "completed": True,
                    "evals_used": 20,
                    "budget": 20,
                    "abba_vs_baseline": {
                        "ok": True,
                        "a_parity_ok": True,
                        "b_parity_ok": True,
                        "ab_parity_ok": True,
                        "speedup_pct": 0.0,
                    },
                },
            }

        arch_r2 = ConstrainedMapElitesArchive()
        for qt, spd, gf in (("q4_K", 22.83, 11860.0), ("q8_0", 14.26, 10370.0), ("q5_K", 74.30, 11380.0)):
            bg = baseline_genome(tur, "mul_mm_cm1", qt, 4096, 512, 14336)
            wg = replace(
                bg,
                block_size=256, bm=128, bn=128, bk=64, wm=32, wn=64, wmiter=2,
                shmem_pad=4, b_row_major=1, stage_alias_buf_a=1,
                load_unroll=1, k_loop_unroll=1, swizzle_a=None, swizzle_b=None,
                origin="turing_cm1_8warp_seed",
            )
            _add_hw_win(arch_r2, qt, wg, spd, gf)
        # Include medium (n=64) and narrow_n32 (n=32) winners to verify AGX anchor uniqueness and idempotency
        bg_m = baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 64, 14336)
        wg_m = replace(
            bg_m,
            block_size=256, bm=64, bn=64, bk=64, wm=16, wn=32, wmiter=2,
            shmem_pad=4, b_row_major=1, stage_alias_buf_a=1,
            load_unroll=1, k_loop_unroll=1, swizzle_a=None, swizzle_b=None,
            origin="seeded",
        )
        _add_hw_win(arch_r2, "q4_K", wg_m, 9.50, 9100.0, n_cols=64)
        bg_n32 = baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336)
        wg_n32 = replace(
            bg_n32,
            block_size=128, bm=64, bn=32, bk=64, wm=32, wn=16, wmiter=2,
            shmem_pad=4, b_row_major=1, stage_alias_buf_a=1,
            load_unroll=1, k_loop_unroll=1, swizzle_a=None, swizzle_b=None,
            origin="seeded",
        )
        _add_hw_win(arch_r2, "q4_K", wg_n32, 11.20, 6200.0, n_cols=32)

        wins_r2 = get_verified_turing_winners(arch_r2, min_speedup_pct=5.0, require_hardware=True)
        self.assertIn("mm_l", wins_r2)
        self.assertIn("mm_l_q8", wins_r2)
        self.assertIn("mm_l_q5_k", wins_r2)
        self.assertIn("mm_m", wins_r2)
        self.assertIn("mm_n32", wins_r2)

        with tempfile.TemporaryDirectory() as td:
            arch_p = Path(td) / "tur_r2.json"
            patch_p = Path(td) / "tur_r2.patch"
            arch_r2.save(arch_p)
            export_turing_patch(arch_p, patch_p, min_speedup_pct=5.0, require_hardware=True)
            ptxt = patch_p.read_text(encoding="utf-8")
            self.assertIn("GGML_TYPE_Q8_0", ptxt)
            self.assertIn("GGML_TYPE_Q4_K", ptxt)
            self.assertIn("GGML_TYPE_Q5_K", ptxt)
            # [P1-2b] mm_l must NOT overwrite global l_warptile_mmq (which would leak onto Q4_0 / IQ2_S)
            self.assertNotIn("l_warptile_mmq   =", ptxt)
            chk = subprocess.run(
                ["git", "apply", "--check", str(patch_p)],
                cwd=str(repo_root), capture_output=True, text=True, check=False,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

            # [P1-2c] Strict idempotency on full archive (including mm_l, mm_l_q8, mm_l_q5_k, mm_m, mm_n32)
            once_full = _patch_ggml_vulkan_cpp(cpp_orig, wins_r2)
            twice_full = _patch_ggml_vulkan_cpp(once_full, wins_r2)
            self.assertEqual(once_full, twice_full, "Full _patch_ggml_vulkan_cpp must be strictly idempotent")

            # [P1-2a] Partial q5_K-only archive preserves already-landed GGML_TYPE_Q8_0 and GGML_TYPE_Q4_K
            arch_q5_only = ConstrainedMapElitesArchive()
            _add_hw_win(arch_q5_only, "q5_K", wins_r2["mm_l_q5_k"][0], 74.30, 11380.0)
            wins_q5 = get_verified_turing_winners(arch_q5_only, min_speedup_pct=5.0, require_hardware=True)
            self.assertEqual(set(wins_q5.keys()), {"mm_l_q5_k"})
            once_q5 = _patch_ggml_vulkan_cpp(cpp_orig, wins_q5)
            twice_q5 = _patch_ggml_vulkan_cpp(once_q5, wins_q5)
            self.assertEqual(once_q5, twice_q5, "Partial q5_K _patch_ggml_vulkan_cpp must be strictly idempotent")
            # Extract the patched non_lut_quant_types cm1 loop and verify Q8_0, Q4_K, and Q5_K are all present
            loop_start = once_q5.index("        for (const auto type : non_lut_quant_types) {\n            const std::vector<vk_tile_config> * tc_q = &tc_mmq;")
            loop_end = once_q5.index("        if (device->fp16 && !device->ocp_fp4) {", loop_start)
            loop_slice = once_q5[loop_start:loop_end]
            self.assertIn("type == GGML_TYPE_Q8_0", loop_slice)
            self.assertIn("type == GGML_TYPE_Q4_K", loop_slice)
            self.assertIn("type == GGML_TYPE_Q5_K", loop_slice)

            # [P1-1] Fail closed on unlowerable mul_mm_cm1 mutations (e.g., k_loop_unroll=0, load_unroll=0, swizzle)
            arch_bad_ku = ConstrainedMapElitesArchive()
            bad_ku_g = replace(wins_r2["mm_l"][0], k_loop_unroll=0)
            _add_hw_win(arch_bad_ku, "q4_K", bad_ku_g, 25.0, 12000.0)
            bad_arch_p = Path(td) / "tur_bad_ku.json"
            bad_patch_p = Path(td) / "tur_bad_ku.patch"
            arch_bad_ku.save(bad_arch_p)
            with self.assertRaises(ValueError):
                export_turing_patch(bad_arch_p, bad_patch_p, min_speedup_pct=5.0, require_hardware=True)
            with self.assertRaises(ValueError):
                _patch_ggml_vulkan_cpp(cpp_orig, {"mm_l": (replace(wins_r2["mm_l"][0], load_unroll=0), 20.0, 0.0, "rk")})
            with self.assertRaises(ValueError):
                _patch_ggml_vulkan_cpp(cpp_orig, {"mm_l": (replace(wins_r2["mm_l"][0], b_row_major=0), 20.0, 0.0, "rk")})
            with self.assertRaises(ValueError):
                _patch_ggml_vulkan_cpp(
                    cpp_orig,
                    {"mm_l": (replace(wins_r2["mm_l"][0], swizzle_a=CuTeSwizzle(2, 2, 3, 7, 5)), 20.0, 0.0, "rk")},
                )
            with self.assertRaises(ValueError):
                _patch_ggml_vulkan_cpp(
                    cpp_orig,
                    {"mm_l": (replace(wins_r2["mm_l"][0], swizzle_b=CuTeSwizzle(2, 4, 3, 6, 7)), 20.0, 0.0, "rk")},
                )

        # 2. [P1-1] Turing 8-warp 128x128 (WM=32, WN=64) seeds in generate_flywheel_candidates: lowerable only
        for qt in ("q4_K", "q5_K", "q8_0", "q6_K"):
            cands = flywheel.generate_flywheel_candidates(
                tur, "mul_mm_cm1", qt, 4096, 512, 14336,
                elites=[], seen_signatures=set(), generation=0, budget=4, seed=42,
            )
            eight_warp = [
                c.genome for c in cands
                if c.genome.origin == "turing_cm1_8warp_seed"
                and c.genome.block_size == 256
                and c.genome.bm == 128
                and c.genome.bn == 128
                and c.genome.wm == 32
                and c.genome.wn == 64
                and c.genome.wmiter == 2
            ]
            self.assertEqual(len(eight_warp), 2, f"Expected 2 lowerable Turing 8-warp cm1 seeds for {qt}")
            self.assertTrue(all(g.k_loop_unroll == 1 and g.load_unroll == 1 and g.b_row_major == 1 for g in eight_warp))
            self.assertTrue(all(g.swizzle_a is None and g.swizzle_b is None for g in eight_warp))
            self.assertEqual({g.bk for g in eight_warp}, {32, 64})
            # [P1-1 Pass #2] Every seeded mul_mm_cm1 candidate for nvidia_turing must pass _validate_turing_cm1_lowerable()
            seeded_tur = [c.genome for c in cands if c.genome.origin in ("turing_cm1_8warp_seed", "seeded")]
            self.assertEqual(len(seeded_tur), 2, f"Unexpected unlowerable seeded candidates for {qt}: {seeded_tur}")
            for sg in seeded_tur:
                _validate_turing_cm1_lowerable("mm_l", sg)

        # Narrow N (n <= 64) and non-NVIDIA profiles must not receive Turing 128x128 8-warp seeds,
        # and narrow N for nvidia_turing must not emit unlowerable k_loop_unroll=0 / load_unroll=0 seeds
        narrow_cands = flywheel.generate_flywheel_candidates(
            tur, "mul_mm_cm1", "q4_K", 4096, 64, 14336,
            elites=[], seen_signatures=set(), generation=0, budget=6, seed=42,
        )
        self.assertFalse(any(c.genome.origin == "turing_cm1_8warp_seed" for c in narrow_cands))
        for sg in (c.genome for c in narrow_cands if c.genome.origin in ("turing_cm1_8warp_seed", "seeded")):
            _validate_turing_cm1_lowerable("mm_m", sg)
        agx_cm1_cands = flywheel.generate_flywheel_candidates(
            agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336,
            elites=[], seen_signatures=set(), generation=0, budget=6, seed=42,
        )
        self.assertFalse(any(c.genome.origin == "turing_cm1_8warp_seed" for c in agx_cm1_cands))

        # 3. [P0-1] Equal-budget remote random-control integrity & non_regression wiring on Apple AGX decode seeds
        if glsl_emitter.find_glslc() is not None:
            raw_m1 = RawProbeData(
                device_name="Apple M1",
                vulkan_vendor_id=0x106B,
                device_type="integrated_gpu",
                driver_name="MoltenVK",
                api_version="1.4.357",
                max_workgroup_size=1024,
                min_subgroup_size=4,
                max_subgroup_size=32,
                warp_size=32,
                max_shmem_bytes=32768,
                broadcast_tg_sram=True,
                sm_count=8,
                int_dot_product=True,
                fp16_support=True,
                peak_bw_gbs=68.0,
                peak_fp16_tflops=2.6,
                uma=True,
                cpu_arch="arm64",
                cpu_isa="neon",
                cpu_cores=8,
            )
            sealed_m1 = seal_runtime_profile(raw_m1)
            prof_m1, _, _, _ = flywheel.verify_sealed_profile(sealed_m1)
            base_dec = baseline_genome(prof_m1, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
            diag_dec = flywheel.diagnose_ceiling_gap(
                prof_m1, "mul_mat_vecq", "q4_K", 4096, 1, 14336, 1000.0, target_sol_ratio=0.95,
            )
            cfg_m1 = flywheel.FlywheelConfig(
                op="mul_mat_vecq",
                quant_type="q4_K",
                m=4096,
                n=1,
                k=14336,
                baseline_us=1000.0,
                max_generations=1,
                candidates_per_generation=2,
                min_speedup_pct=5.0,
                compile_spirv=True,
                allow_missing_pipeline_stats=True,
                eval_host=hardware_eval.REMOTE_HOST,
                eval_gpu_index=0,
            )
            seed_cands = flywheel.generate_flywheel_candidates(
                prof_m1, "mul_mat_vecq", "q4_K", 4096, 1, 14336,
                elites=[], seen_signatures=set(), generation=0, budget=2, seed=7,
            )
            self.assertTrue(any(c.genome.origin == "agx_decode_seed" for c in seed_cands))

            bad_random_b = hardware_eval.AbbaResult(
                True, True, False, False, 1e-6, 1.0, 1.0, None, None, None, None,
                1000.0, 990.0, 50.0, 50.5, 1.0, -0.5, 2.5, 5.0, "",
                None, None, None, None, 32, 32,
            )
            bad_runner_err = hardware_eval.AbbaResult(
                False, False, False, False, 1.0, 1.0, 1.0, None, None, None, None,
                1000.0, 1000.0, 50.0, 50.0, 0.0, -1.0, 1.0, 5.0, "ssh_oom",
                None, None, None, None, 32, 32,
            )
            ok_random = hardware_eval.AbbaResult(
                True, True, True, True, 1e-6, 1e-6, 0.0, None, None, None, None,
                1000.0, 980.0, 50.0, 51.0, 2.04, 0.5, 3.5, 5.0, "",
                None, None, None, None, 32, 32,
            )
            win_decode = hardware_eval.AbbaResult(
                True, True, True, True, 1e-6, 1e-6, 0.0, None, None, None, None,
                1000.0, 800.0, 50.0, 62.5, 25.0, 22.0, 28.0, 5.0, "",
                None, None, None, None, 32, 32,
            )

            with tempfile.TemporaryDirectory() as td_m1:
                # 1 failed B-parity mutation draws a replacement so valid_evals == rc_budget == 2, admitting winner
                db_m1 = flywheel.build_bootstrap_evolution_db(sealed_m1, seed=7)
                arch_m1 = flywheel.ConstrainedMapElitesArchive()
                with mock.patch(
                    "tools.sandrune.evolve.flywheel.run_remote_abba",
                    side_effect=[bad_random_b, ok_random, ok_random, win_decode, win_decode],
                ):
                    rep_m1, best_m1, _, _ = flywheel.run_flywheel_generation(
                        generation=0,
                        candidates=seed_cands,
                        profile=prof_m1,
                        db=db_m1,
                        archive=arch_m1,
                        diagnosis=diag_dec,
                        config=cfg_m1,
                        base_genome=base_dec,
                        evaluator=None,
                        out_dir=Path(td_m1),
                    )
                self.assertGreaterEqual(rep_m1.admitted_count, 1, [o.reasons for o in rep_m1.outcomes])
                self.assertIsNotNone(best_m1)
                self.assertTrue(best_m1.measurement.random_control_completed)  # type: ignore[union-attr]
                self.assertEqual(best_m1.measurement.random_control_evals, 2)  # type: ignore[union-attr]
                self.assertNotIn("random_control_not_completed", best_m1.reasons)  # type: ignore[union-attr]
                self.assertNotIn("non_regression_flag_false", best_m1.reasons)  # type: ignore[union-attr]

                # [P0-1a] 7x res.ok=False + 1x ok (rc_budget=8) fails closed immediately -> None
                cfg_b8 = replace(cfg_m1, max_generations=2, candidates_per_generation=4)
                with mock.patch(
                    "tools.sandrune.evolve.flywheel.run_remote_abba",
                    side_effect=[ok_random] + [bad_runner_err] * 7,
                ):
                    rc_err = flywheel._run_remote_random_control(
                        profile=prof_m1, base_genome=base_dec, config=cfg_b8, out_dir=Path(td_m1),
                    )
                self.assertIsNone(rc_err)

                # [P0-1b] 7x b_parity_ok=False + 1x ok without enough valid replacements fails closed -> None
                # and NEVER admits / NEVER passes select_device_winner(..., require_hardware=True)
                with mock.patch(
                    "tools.sandrune.evolve.flywheel.run_remote_abba",
                    side_effect=[bad_random_b] * 7 + [ok_random] + [bad_random_b] * 24,
                ):
                    rc_short = flywheel._run_remote_random_control(
                        profile=prof_m1, base_genome=base_dec, config=cfg_b8, out_dir=Path(td_m1),
                    )
                self.assertIsNone(rc_short)

                db_fail = flywheel.build_bootstrap_evolution_db(sealed_m1, seed=7)
                arch_fail = flywheel.ConstrainedMapElitesArchive()
                with mock.patch(
                    "tools.sandrune.evolve.flywheel.run_remote_abba",
                    side_effect=[bad_random_b] * 7 + [ok_random] + [bad_random_b] * 24 + [win_decode],
                ):
                    rep_fail, _, _, _ = flywheel.run_flywheel_generation(
                        generation=0,
                        candidates=seed_cands[:1],
                        profile=prof_m1,
                        db=db_fail,
                        archive=arch_fail,
                        diagnosis=diag_dec,
                        config=cfg_b8,
                        base_genome=base_dec,
                        evaluator=None,
                        out_dir=Path(td_m1),
                    )
                self.assertEqual(rep_fail.admitted_count, 0)
                self.assertIn("random_control_not_completed", rep_fail.outcomes[0].reasons)
                self.assertNotIn("non_regression_flag_false", rep_fail.outcomes[0].reasons)
                self.assertIsNone(
                    select_device_winner(
                        arch_fail, prof_m1.name, "mul_mat_vecq", "q4_K", 4096, 1, 14336,
                        min_speedup_pct=5.0, require_hardware=True,
                    )
                )

                # [P0-1 Pass #2] Seed 42 with rc_budget=8 fills all 8 slots with genuine distinct random trials (0 A/A backfill)
                cfg_s42 = replace(cfg_b8, seed=42)
                seen_rc_b: list[KernelGenome] = []

                def _record_random_abba(*args: object, **kwargs: object) -> hardware_eval.AbbaResult:
                    _ = kwargs
                    seen_rc_b.append(args[2])  # type: ignore[arg-type]
                    return ok_random

                with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", side_effect=_record_random_abba):
                    rc_s42 = flywheel._run_remote_random_control(
                        profile=prof_m1, base_genome=base_dec, config=cfg_s42, out_dir=Path(td_m1),
                    )
                self.assertIsNotNone(rc_s42)
                self.assertEqual(rc_s42.evals_used, 8)  # type: ignore[union-attr]
                self.assertEqual(rc_s42.budget, 8)  # type: ignore[union-attr]
                self.assertEqual(len(seen_rc_b), 8)
                self.assertTrue(all(g != base_dec for g in seen_rc_b), "Expected 0 A/A backfill trials")
                self.assertEqual(len({g.genome_id() for g in seen_rc_b}), 8, "Expected 8 distinct random trials")

                # Baseline A parity failure also fails closed immediately -> None
                bad_baseline_a = replace(bad_random_b, a_parity_ok=False)
                with mock.patch(
                    "tools.sandrune.evolve.flywheel.run_remote_abba",
                    side_effect=[bad_baseline_a, ok_random, ok_random],
                ):
                    rc_base_fail = flywheel._run_remote_random_control(
                        profile=prof_m1, base_genome=base_dec, config=cfg_m1, out_dir=Path(td_m1),
                    )
                self.assertIsNone(rc_base_fail)

        # 4. [P2-1] BlockQ6_K support, direct K%256 guard, and zero-warning strict compilation of vk_runner.cpp
        runner_cpp = repo_root / "tools" / "sandrune" / "evolve" / "vk_runner.cpp"
        runner_src = runner_cpp.read_text(encoding="utf-8")
        self.assertIn("struct BlockQ6_K", runner_src)
        self.assertIn("static_assert(sizeof(BlockQ6_K) == 210);", runner_src)
        self.assertIn('qtype == "q6_K"', runner_src)
        self.assertGreaterEqual(runner_src.count("K must be positive and divisible by 256 for q6_K"), 2)
        self.assertIn('Invalid K <= 0 in dequant_row', runner_src)
        self.assertLess(
            runner_src.index('Invalid K <= 0 in dequant_row'),
            runner_src.index("out.resize(size_t(K));"),
        )
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is not None:
            with tempfile.TemporaryDirectory() as td_cxx:
                out_bin = Path(td_cxx) / "vk_runner_pr44"
                comp = subprocess.run(
                    [cxx, "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-Werror", "-std=c++17",
                     str(runner_cpp), "-ldl", "-o", str(out_bin)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(comp.returncode, 0, comp.stderr)
                self.assertEqual(comp.stderr.strip(), "", f"Expected 0 compiler warnings:\n{comp.stderr}")

    def test_turing_round3_q6_k_cm1_and_mmvq_lowering(self) -> None:
        """Verify Round 3 NVIDIA Turing Q6_K cm1 + Q5_K/Q4_K/Q8_0 MMVQ lowering & export_patch idempotence."""
        from tools.sandrune.evolve.export_patch import _patch_ggml_vulkan_cpp, get_verified_turing_winners

        repo_root = Path(__file__).resolve().parents[3]
        vk_cpp = (repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").read_text(encoding="utf-8")

        # 1. Verify Q6_K is included in Turing+ tc_mmq_nv_l and Q4_0 stays untouched
        self.assertIn(
            "type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K",
            vk_cpp,
        )

        # 2. Verify strictly-gated NVIDIA_TURING MMVQ Round 3 winners (full guarded branches)
        turing_guard = (
            "if (!device->tunables.agx_tuning_disabled &&\n"
            "                        device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
            "                        device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
            "                        use_subgroups && subgroup_size_int == 32u &&\n"
            "                        w == DMMV_WG_SIZE_LARGE) {"
        )
        self.assertIn(turing_guard, vk_cpp)
        turing_start = vk_cpp.index(turing_guard)
        turing_end = vk_cpp.index("ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32", turing_start)
        turing_block = vk_cpp[turing_start:turing_end]
        for branch_re in (
            r"if\s*\(i\s*==\s*0\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q5_K\)\s*\{[^}]*arr_dmmv_q5_k_q8_1_f32_data\[SHADER_REDUCTION_MODE_SHMEM\][^}]*den_rows\s*=\s*8u;[^}]*mmvq_spec\s*=\s*\{\s*128u,\s*8u,\s*i\s*\+\s*1,\s*1u\s*\};",
            r"else if\s*\(i\s*==\s*3\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q4_K\)\s*\{[^}]*den_rows\s*=\s*6u;[^}]*mmvq_spec\s*=\s*\{\s*128u,\s*6u,\s*i\s*\+\s*1,\s*1u\s*\};",
            r"else if\s*\(i\s*==\s*7\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q4_K\)\s*\{[^}]*den_rows\s*=\s*4u;[^}]*mmvq_spec\s*=\s*\{\s*32u,\s*4u,\s*i\s*\+\s*1,\s*1u\s*\};",
            r"else if\s*\(i\s*==\s*7\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q5_K\)\s*\{[^}]*den_rows\s*=\s*4u;[^}]*mmvq_spec\s*=\s*\{\s*32u,\s*4u,\s*i\s*\+\s*1,\s*1u\s*\};",
            r"else if\s*\(i\s*==\s*7\s*&&\s*shader\.type\s*==\s*GGML_TYPE_Q8_0\)\s*\{[^}]*den_rows\s*=\s*4u;[^}]*mmvq_spec\s*=\s*\{\s*64u,\s*4u,\s*i\s*\+\s*1,\s*1u\s*\};",
        ):
            self.assertRegex(turing_block, branch_re)

        # 3. Verify export_patch inserts mm_l_q6_k into a 3-quant fixture, preserves prior quants, and stays idempotent
        prof_nv = get_device_profile("nvidia_turing")
        base_q6 = baseline_genome(prof_nv, "mul_mm_cm1", "q6_K", 4096, 512, 14336)
        win_q6 = replace(
            base_q6, block_size=256, bm=128, bn=128, bk=64, wm=32, wn=64, wmiter=2,
            shmem_pad=4, stage_alias_buf_a=1, load_unroll=1, k_loop_unroll=1, origin="r3_test_q6_k",
        )
        arch = ConstrainedMapElitesArchive()
        rk_q6 = regime_key("nvidia_turing", "mul_mm_cm1", "q6_K", 4096, 512, 14336)
        arch.insert(
            rk_q6,
            ArchiveEntry(
                genome=win_q6, feasible=True, eval_kind="hardware",
                fitness=9250.0, median_us=6480.0, gflops=9250.0,
                reg_count=120, shmem_bytes=35840, stack_bytes=0, nmse=0.0,
                occupancy=0.5, bd=(2, 2, 0), static_score=1.0,
            ),
        )
        arch.abba_receipts[rk_q6] = {
            "eval_kind": "hardware",
            "eval_source": "remote_ssh:turing-gpu-node:gpu0",
            "budget": 24,
            "map_elites_best": arch.populated_entries(rk_q6)[0].to_dict(),
            "map_elites_abba": {
                "ok": True, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                "speedup_pct": 64.35, "ci95_low_pct": 62.51, "ci95_high_pct": 65.47,
                "max_ab_diff": 0.0, "b_stack_bytes": 0, "b_reg_count": 120,
            },
            "random_search_control": {
                "completed": True, "evals_used": 24, "budget": 24,
                "abba_vs_baseline": {
                    "ok": True, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                    "speedup_pct": 46.35,
                },
            },
        }
        winners = get_verified_turing_winners(arch, min_speedup_pct=5.0, require_hardware=True)
        self.assertIn("mm_l_q6_k", winners)
        vk_cpp_3q = vk_cpp.replace(
            "type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K",
            "type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K",
            1,
        )
        self.assertNotEqual(vk_cpp_3q, vk_cpp, "3-quant fixture must strip GGML_TYPE_Q6_K")
        once = _patch_ggml_vulkan_cpp(vk_cpp_3q, winners)
        self.assertNotEqual(once, vk_cpp_3q, "_patch_ggml_vulkan_cpp must mutate 3-quant fixture")
        twice = _patch_ggml_vulkan_cpp(once, winners)
        self.assertEqual(once, twice, "_patch_ggml_vulkan_cpp must be idempotent with mm_l_q6_k")
        nv_l_start = once.index("std::vector<vk_tile_config> tc_mmq_nv_l;")
        nv_l_block = once[nv_l_start:nv_l_start + 3500]
        self.assertIn("type == GGML_TYPE_Q6_K", nv_l_block)
        self.assertIn("type == GGML_TYPE_Q8_0", nv_l_block)
        self.assertIn("type == GGML_TYPE_Q4_K", nv_l_block)
        self.assertIn("type == GGML_TYPE_Q5_K", nv_l_block)
        self.assertNotIn("type == GGML_TYPE_Q4_0", nv_l_block)

    def test_rdna2_export_mixed_subgroup_q40_isolation_and_idempotency(self) -> None:
        """Verify RDNA2 exporter preserves mixed hybrid+subgroup overrides, isolates Q4_0 from IQ4_NL, and is idempotent without deleting packed-layout routes."""
        import subprocess
        from tools.sandrune.evolve.export_patch import (
            _patch_amd_rdna2_ggml_vulkan_cpp,
            _unified_diff,
        )

        repo_root = Path(__file__).resolve().parents[3]
        vk_cpp = (repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").read_text(encoding="utf-8")
        rdna2 = get_device_profile("amd_rdna2")

        g_q4k_hybrid = replace(
            baseline_genome(rdna2, "mul_mat_vecq", "q4_K", 4096, 1, 14336),
            block_size=128, warp_size=32, num_rows=4, k_unroll=2,
            use_hoist=1, reduction="hybrid",
        )
        g_q8_subgroup = replace(
            baseline_genome(rdna2, "mul_mat_vecq", "q8_0", 4096, 1, 14336),
            block_size=64, warp_size=32, num_rows=4, k_unroll=1,
            use_hoist=0, reduction="subgroup_no_shmem",
        )
        g_q40_hybrid = replace(
            baseline_genome(rdna2, "mul_mat_vecq", "q4_0", 4096, 1, 14336),
            block_size=128, warp_size=32, num_rows=4, k_unroll=2,
            use_hoist=1, reduction="hybrid",
        )
        mixed_winners = {
            "mv_q4k_n1": (g_q4k_hybrid, 9.5, 81.0, regime_key("amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336)),
            "mv_q40_n1": (g_q40_hybrid, 7.2, 82.0, regime_key("amd_rdna2", "mul_mat_vecq", "q4_0", 4096, 1, 14336)),
            "mv_q8_n1": (g_q8_subgroup, 6.4, 80.5, regime_key("amd_rdna2", "mul_mat_vecq", "q8_0", 4096, 1, 14336)),
        }

        once = _patch_amd_rdna2_ggml_vulkan_cpp(vk_cpp, mixed_winners)
        twice = _patch_amd_rdna2_ggml_vulkan_cpp(once, mixed_winners)

        # 1. P1: Mixed hybrid (Q4_K, Q4_0) + subgroup (Q8_0) preserves BOTH pipeline overrides.
        self.assertIn("mmvq_spec = { 128u, 4u, i + 1, 2u };", once)
        self.assertIn("w == DMMV_WG_SIZE_SUBGROUP && i == 0 && shader.type == GGML_TYPE_Q8_0) {", once)
        self.assertIn("den_rows = 8u;\n                        req_sg_int = 32u;\n                        mmvq_spec = { 64u, 4u, i + 1, 1u };", once)
        self.assertIn("a_type == GGML_TYPE_Q8_0 && num_cols == 1u &&\n            m <= 8192u && k >= 1024u) {\n            // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +6.40%):\n            dmmv_wg = DMMV_WG_SIZE_SUBGROUP;", once)

        # 2. P2: Q4_0 override splits away from IQ4_NL inside rdna2_mmvq_n1 and leaves IQ4_NL baseline untouched.
        r2_blk_start = once.index("if (rdna2_mmvq_n1) {")
        r2_blk_end = once.index("} else if (rdna2_mmvq_sg_n1) {", r2_blk_start)
        r2_blk = once[r2_blk_start:r2_blk_end]
        self.assertNotIn("shader.type == GGML_TYPE_Q4_0 || shader.type == GGML_TYPE_IQ4_NL", r2_blk)
        self.assertIn(
            "} else if (shader.type == GGML_TYPE_Q4_0) {\n"
            "                            // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +7.20%):\n"
            "                            den_rows = 4u;\n"
            "                            req_sg_int = 32u;\n"
            "                            mmvq_spec = { 128u, 4u, i + 1, 2u };\n"
            "                        } else if (shader.type == GGML_TYPE_IQ4_NL) {\n"
            "                            den_rows = 6u;\n"
            "                            req_sg_int = 32u;\n"
            "                            mmvq_spec = { 256u, 6u, i + 1, 1u };\n",
            r2_blk,
        )

        # 3. Inherited P1: Repeated export is byte-exact idempotent AND preserves all 6 packed-layout dispatch routes.
        self.assertEqual(once, twice, "_patch_amd_rdna2_ggml_vulkan_cpp must be idempotent across repeated exports")
        packed_routes = (
            "pipeline_dequant_mul_mat_vec_q8_0_sb8_q8_1_f32[dmmv_wg][num_cols-1];",
            "pipeline_dequant_mul_mat_vec_iq4_xs_sb2_q8_1_f32[dmmv_wg][num_cols-1];",
            "pipeline_dequant_mul_mat_vec_q6_k_sb8_q8_1_f32[dmmv_wg][num_cols-1];",
            "pipeline_dequant_mul_mat_vec_q4_0_sb8_q8_1_f32[dmmv_wg][num_cols-1];",
            "pipeline_dequant_mul_mat_vec_iq4_nl_sb8_q8_1_f32[dmmv_wg][num_cols-1];",
            "pipeline_dequant_mul_mat_vec_mxfp4_sb16_q8_1_f32[dmmv_wg][num_cols-1];",
            "ggml_vk_is_moltenvk_apple(ctx->device)",
            "ggml_vk_is_kosmickrisp_apple(ctx->device)",
        )
        for route in packed_routes:
            self.assertIn(route, once, f"Missing route after first export: {route}")
            self.assertIn(route, twice, f"Missing route after repeated export: {route}")

        # Switching Q8_0 back from subgroup to hybrid removes stale subgroup pipeline block cleanly while keeping packed routes.
        g_q8_hybrid = replace(g_q8_subgroup, block_size=256, num_rows=4, k_unroll=1, reduction="hybrid")
        hybrid_only = _patch_amd_rdna2_ggml_vulkan_cpp(
            twice,
            {"mv_q4k_n1": mixed_winners["mv_q4k_n1"], "mv_q8_n1": (g_q8_hybrid, 8.1, 81.2, regime_key("amd_rdna2", "mul_mat_vecq", "q8_0", 4096, 1, 14336))},
        )
        self.assertNotIn("w == DMMV_WG_SIZE_SUBGROUP && i == 0 && shader.type == GGML_TYPE_Q8_0", hybrid_only)
        for route in packed_routes:
            self.assertIn(route, hybrid_only, f"Missing route after hybrid re-export: {route}")

        # Generated unified diff applies cleanly to live repo.
        diff_txt = _unified_diff("ggml/src/ggml-vulkan/ggml-vulkan.cpp", vk_cpp, once)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rdna2_mixed.patch"
            p.write_text(diff_txt, encoding="utf-8")
            chk = subprocess.run(
                ["git", "apply", "--check", str(p)],
                cwd=str(repo_root), capture_output=True, text=True, check=False,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_mul_mat_vecq_shader_repeated_export_idempotency(self) -> None:
        """Verify _patch_mul_mat_vecq_comp and full export_amd_rdna2_patch stay idempotent across identical and changed Q8_0 winners."""
        from unittest import mock
        from tools.sandrune.evolve.export_patch import (
            _patch_amd_rdna2_ggml_vulkan_cpp,
            _patch_mul_mat_vecq_comp,
            export_amd_rdna2_patch,
        )

        repo_root = Path(__file__).resolve().parents[3]
        vk_cpp = (repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").read_text(encoding="utf-8")
        mv_src = (repo_root / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "mul_mat_vecq.comp").read_text(encoding="utf-8")
        rdna2 = get_device_profile("amd_rdna2")

        g_q4k_nohoist = replace(
            baseline_genome(rdna2, "mul_mat_vecq", "q4_K", 4096, 1, 14336),
            block_size=128, warp_size=32, num_rows=4, k_unroll=2,
            use_hoist=0, reduction="hybrid",
        )
        g_q8_sg = replace(
            baseline_genome(rdna2, "mul_mat_vecq", "q8_0", 4096, 1, 14336),
            block_size=64, warp_size=32, num_rows=4, k_unroll=1,
            use_hoist=0, reduction="subgroup_no_shmem",
        )
        g_q8_sg_hoist = replace(g_q8_sg, num_rows=6, k_unroll=2, use_hoist=1)

        rk_q4k = regime_key("amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336)
        rk_q8 = regime_key("amd_rdna2", "mul_mat_vecq", "q8_0", 4096, 1, 14336)

        w_initial = {
            "mv_q4k_n1": (g_q4k_nohoist, 9.0, 80.5, rk_q4k),
            "mv_q8_n1": (g_q8_sg, 6.4, 80.2, rk_q8),
        }
        w_changed_q8 = {
            "mv_q4k_n1": (g_q4k_nohoist, 9.0, 80.5, rk_q4k),
            "mv_q8_n1": (g_q8_sg_hoist, 7.8, 81.4, rk_q8),
        }

        # 1. Identical repeated shader export is byte-exact idempotent (no col_stride error, no nested #ifdef).
        mv_once = _patch_mul_mat_vecq_comp(mv_src, w_initial)
        mv_twice = _patch_mul_mat_vecq_comp(mv_once, w_initial)
        self.assertEqual(mv_once, mv_twice)
        self.assertEqual(mv_twice.count("const uint eff_bs = gl_SubgroupSize;"), 1)
        self.assertEqual(mv_twice.count("const uint col_stride = K_PER_ITER * eff_bs;"), 1)
        self.assertEqual(mv_twice.count("layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;"), 1)

        # 2. Changed Q8_0 winner upgrades hoist cleanly without duplicating multisg or constant_id blocks.
        mv_upgraded = _patch_mul_mat_vecq_comp(mv_once, w_changed_q8)
        mv_upgraded_twice = _patch_mul_mat_vecq_comp(mv_upgraded, w_changed_q8)
        self.assertEqual(mv_upgraded, mv_upgraded_twice)
        self.assertEqual(mv_upgraded.count("const uint eff_bs = gl_SubgroupSize;"), 1)
        self.assertEqual(mv_upgraded.count("const uint col_stride = K_PER_ITER * eff_bs;"), 1)
        self.assertEqual(mv_upgraded.count("layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;"), 1)
        self.assertEqual(mv_upgraded.count("layout(constant_id = 5) const uint MMVQ_Q8_HOIST = 0u;"), 1)
        self.assertEqual(mv_upgraded.count("#elif defined(DATA_A_Q8_0) && !defined(Q8_0_SB8)"), 1)
        self.assertEqual(mv_upgraded.count("if (MMVQ_ALLOW_HOIST != 0u && NUM_ROWS == 2u) {"), 1)

        # 3. Downgrading Q8_0 back from use_hoist=1 to use_hoist=0 also stays idempotent.
        mv_downgraded = _patch_mul_mat_vecq_comp(mv_upgraded, w_initial)
        self.assertEqual(mv_upgraded, mv_downgraded)

        # 4. Full repeated export_amd_rdna2_patch on an already-patched tree with changed Q8_0 winner succeeds.
        def _mk_arch(q8_g: KernelGenome, q8_spd: float) -> ConstrainedMapElitesArchive:
            arch_obj = ConstrainedMapElitesArchive()
            for rk_i, g_i, spd_i in ((rk_q4k, g_q4k_nohoist, 9.0), (rk_q8, q8_g, q8_spd)):
                arch_obj.insert(
                    rk_i,
                    ArchiveEntry(g_i, True, "hardware", 81.0, 200.0, 81.0, 64, 4096, 0, 0.0, 0.75, (1, 1, 1), 81.0),
                )
                arch_obj.abba_receipts[rk_i] = {
                    "eval_kind": "hardware",
                    "eval_source": "remote_ssh:rdna2-box:gpu0",
                    "budget": 12,
                    "map_elites_best": {"genome": g_i.to_dict(), "gflops": 81.0},
                    "map_elites_abba": {
                        "ok": True, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                        "speedup_pct": spd_i, "ci95_low_pct": spd_i - 0.5, "ci95_high_pct": spd_i + 0.5,
                    },
                    "random_search_control": {
                        "completed": True, "evals_used": 12, "budget": 12,
                        "abba_vs_baseline": {
                            "ok": True, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                            "speedup_pct": 0.0,
                        },
                    },
                }
            return arch_obj

        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td) / "repo"
            cpp_file = fake_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
            mv_file = fake_root / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "mul_mat_vecq.comp"
            cpp_file.parent.mkdir(parents=True, exist_ok=True)
            mv_file.parent.mkdir(parents=True, exist_ok=True)
            # Simulate repo after first full export was already applied
            cpp_file.write_text(_patch_amd_rdna2_ggml_vulkan_cpp(vk_cpp, w_initial), encoding="utf-8")
            mv_file.write_text(mv_once, encoding="utf-8")

            # 4a. Identical full export on already-patched tree succeeds as an empty no-op patch
            # and flywheel export helper treats the already-applied no-op as apply_ok=True.
            from tools.sandrune.evolve.flywheel import export_verified_flywheel_patch
            arch1 = _mk_arch(g_q8_sg, 6.4)
            arch1_p = Path(td) / "arch1.json"
            patch1_p = Path(td) / "arch1.patch"
            arch1.save(arch1_p)
            with mock.patch("tools.sandrune.evolve.export_patch.REPO_ROOT", fake_root):
                export_amd_rdna2_patch(arch1_p, patch1_p, min_speedup_pct=3.0, require_hardware=True)
                self.assertEqual(patch1_p.read_text(encoding="utf-8"), "")
                fw_patch, fw_sha, fw_apply_ok = export_verified_flywheel_patch(
                    arch1,
                    rdna2,
                    Path(td) / "fw_noop.patch",
                    min_speedup_pct=3.0,
                    repo_root=fake_root,
                    require_hardware=True,
                )
            self.assertIsNotNone(fw_patch)
            self.assertIsNotNone(fw_sha)
            self.assertTrue(fw_apply_ok)

            # 4b. Changed Q8_0 winner on already-patched tree emits clean incremental diff.
            arch2_p = Path(td) / "arch2.json"
            patch2_p = Path(td) / "arch2.patch"
            _mk_arch(g_q8_sg_hoist, 7.8).save(arch2_p)
            with mock.patch("tools.sandrune.evolve.export_patch.REPO_ROOT", fake_root):
                export_amd_rdna2_patch(arch2_p, patch2_p, min_speedup_pct=3.0, require_hardware=True)
            p2_txt = patch2_p.read_text(encoding="utf-8")
            self.assertIn("MMVQ_Q8_HOIST", p2_txt)
            self.assertIn("mmvq_spec = { 64u, 6u, i + 1, 2u };", p2_txt)


class TestMetalEvolution(unittest.TestCase):
    def test_metal_matrix_and_scalar_tail(self):
        from tools.sandrune.evolve.msl_emitter import emit_msl
        for dtype, scalar in (("f16", "half"), ("f32", "float")):
            for tile, tg in ((32, 128), (64, 256), (64, 512)):
                with self.subTest(dtype=dtype, tile=tile, tg=tg):
                    g = KernelGenome("mul_mm_scalar", dtype, "apple_m1_metal",
                                     bm=tile, bn=tile, bk=32, block_size=tg, f16acc=0)
                    source = emit_msl(g)
                    self.assertTrue(source.isascii())
                    self.assertIn("#include <metal_simdgroup_matrix>", source)
                    self.assertIn("row0 + BM <= m && col0 + BN <= n && (k & (BK - 1)) == 0u", source)
                    fast, tail = source.split("return;")
                    self.assertIn("simdgroup_float8x8 acc", fast)
                    self.assertIn(f"simdgroup_{scalar}8x8 mb", fast)
                    for name, index in (("a", "row"), ("b", "col")):
                        self.assertIn(f"threadgroup {scalar} sh_{name}", fast)
                        self.assertIn(f"device const {scalar}4 *)({name} + ulong({index}) * ulong(k)", fast)
                    self.assertEqual(fast.count("threadgroup_barrier(mem_flags::mem_threadgroup)"), 2)
                    self.assertNotRegex(fast.split("for (uint start")[1], r"[%/]")
                    self.assertIn("simdgroup_multiply_accumulate(acc[ci][ri], mb[ci], ma[ri]", fast)
                    self.assertIn("simdgroup_store(acc[ci][ri], out + ulong(col0", fast)
                    self.assertIn("if(row>=m || col>=n) continue;", tail)
                    self.assertIn("j<min(start+BK,k)", tail)
                    self.assertIn("a[ulong(row)*ulong(k)+j]", tail)
                    self.assertIn("out[ulong(col)*ulong(m)+row]=float(sum);", tail)

    def test_metal_matrix_layout_limits(self):
        from tools.sandrune.evolve.msl_emitter import _simdgroup_mm_layout, emit_msl
        g = KernelGenome("mul_mm_scalar", "f16", "apple_m1_metal",
                         bm=64, bn=64, bk=32, block_size=256, f16acc=0)
        for changes in (dict(f16acc=1), dict(bm=8), dict(bn=8), dict(bk=4),
                        dict(bm=24), dict(bn=48), dict(bk=24), dict(block_size=96),
                        dict(block_size=128), dict(bm=16, bn=16),
                        dict(quant_type="f32", bk=128), dict(bk=256)):
            with self.subTest(changes=changes):
                source = emit_msl(replace(g, **changes))
                self.assertNotIn("metal_simdgroup_matrix", source)
                self.assertNotIn("simdgroup_multiply_accumulate", source)
                self.assertNotIn("threadgroup_barrier", source)
                self.assertIn("out[ulong(col)*ulong(m)+row]=float(sum);", source)
        for dtype, bk in (("f16", 128), ("f32", 64)):
            boundary = replace(g, quant_type=dtype, bk=bk)
            self.assertIn("simdgroup_store", emit_msl(boundary))
        for bm, bn in ((64, 64), (16, 128), (128, 16)):
            sgr, sgc, rm, rn = _simdgroup_mm_layout(g, bm, bn, 32)
            self.assertEqual((sgr * sgc, sgr * rm * 8, sgc * rn * 8), (8, bm, bn))
            self.assertLessEqual(rm * rn, 8)

    def test_native_profiles_and_msl(self):
        from tools.sandrune.evolve.msl_emitter import emit_msl
        from tools.sandrune.evolve.flywheel import canonical_export_device_name
        for key, bandwidth in (("a17_pro", 51.2), ("a18_pro", 60.), ("m1", 68.25), ("m4", 120.)):
            prof = get_device_profile("apple_" + key + "_metal")
            self.assertEqual(canonical_export_device_name(prof), prof.name)
            self.assertEqual((prof.driver_backend, prof.warp_size, prof.max_shmem_bytes, prof.peak_bw_gbs),
                             ("apple_metal", 32, 32768, bandwidth))
            for op in ("mul_mm_scalar", "mul_mat_vec_fp"):
                g = KernelGenome(op, "f16", prof.name)
                source = emit_msl(g)
                self.assertTrue(source.isascii())
                self.assertIn("kernel void candidate", source)
                self.assertFalse(prof.coopmat_support)
                from tools.sandrune.evolve.flywheel import cert_profile_for_device
                with self.assertRaises(ValueError):
                    cert_profile_for_device(prof)
                with self.assertRaises(ValueError):
                    emit_msl(replace(g, quant_type="f32", f16acc=1))
                self.assertIn("using Acc = float", emit_msl(replace(g, quant_type="f32", f16acc=0)))
                self.assertIn("using Acc = half", source)
                self.assertIn("using Acc = float", emit_msl(replace(g, f16acc=0)))
                self.assertEqual("simd_sum" in source, op == "mul_mat_vec_fp")
                self.assertIn("ulong(row)*ulong(k)", source)
                self.assertIn("out[ulong(col)*ulong(m)+row]=float(sum);", source)
                if op == "mul_mat_vec_fp":
                    self.assertIn("if ((k & 7u) == 0u)", source)
                    self.assertIn("device const half4 *a4", source)
                    self.assertIn("device const half4 *b4", source)
                    self.assertIn("half4 acc0 = half4(0), acc1 = half4(0);", source)
                    self.assertIn("uint idx = j << 1u;", source)
                    self.assertIn("else if ((k & 3u) == 0u)", source)
                    self.assertIn("else {", source)
                    f16_f32acc = emit_msl(replace(g, quant_type="f16", f16acc=0))
                    self.assertIn("float4 acc0 = float4(0), acc1 = float4(0);", f16_f32acc)
                    f32_src = emit_msl(replace(g, quant_type="f32", f16acc=0))
                    self.assertIn("device const float4 *a4", f32_src)
                    self.assertIn("device const float4 *b4", f32_src)
                    self.assertNotIn("(k & 7u)", f32_src)
                self.assertNotEqual(source, emit_msl(replace(g, block_size=256)))
                with self.assertRaises(ValueError):
                    emit_msl(replace(g, block_size=33))
                with self.assertRaises(ValueError):
                    emit_msl(replace(g, quant_type="q4_K"))

    def test_independent_axes_and_thresholds(self):
        from tools.sandrune.evolve.flywheel import diagnose_ceiling_gap
        from tools.sandrune.test_bench_metal_roof import fixture
        profile = get_device_profile("apple_a17_pro_metal")
        def diagnose(ratio, compute=False, attached=True, noisy=False, pool=128):
            us = 1000 / ratio
            return diagnose_ceiling_gap(
                profile, "mul_mm_scalar", "f16", 2048, 512, 4096, us,
                bytes_moved=1e6 if compute else 32e6, flops=2e9 if compute else 1e6,
                measured_stream_bw_gbs=32., measured_peak_tflops=2.,
                roof_receipt=fixture() if attached else None, cold_pool_bytes=pool << 20,
                samples_us=[us] * 10 + [us * (1.1 if noisy else 1)])
        uncal = diagnose(1., attached=False)
        self.assertFalse(uncal.ceiling_proven or uncal.floor_met or uncal.goal_met)
        self.assertEqual(uncal.calibration_status, "uncalibrated_no_independent_roof")
        self.assertEqual(uncal.roof_verdict, "uncalibrated")
        for compute in (True, False):
            self.assertEqual(diagnose(.995, compute).roof_verdict, "floor_met")
            self.assertTrue(diagnose(1., compute).ceiling_proven)
            self.assertEqual(diagnose(1., compute, noisy=True).roof_verdict, "unresolved")
            self.assertEqual(diagnose(1.006, compute).roof_verdict, "anomaly_over_100")
            self.assertFalse(diagnose(1., compute, pool=16).ceiling_proven)

    def test_vulkan_receipt_requires_corresponding_samples(self):
        from tools.sandrune.evolve.flywheel import diagnose_ceiling_gap
        from tools.sandrune.test_bench_metal_roof import fixture
        profile = get_device_profile("intel_uhd_gen9")
        args = (profile, "mul_mat_vec_fp", "f32", 4096, 1, 4096, 1000.)
        kwargs = dict(roof_receipt=fixture("vulkan"), cold_pool_bytes=256 << 20,
                      bytes_moved=32e6, flops=1e6)
        self.assertFalse(diagnose_ceiling_gap(*args, **kwargs).ceiling_proven)
        self.assertTrue(diagnose_ceiling_gap(*args, **kwargs, samples_us=[1000.] * 11).ceiling_proven)
        with self.assertRaises(ValueError):
            diagnose_ceiling_gap(*args, **kwargs, samples_us=[999.] * 11)

    def test_profile_and_pair_mismatches(self):
        from tools.sandrune.evolve.cli import _ceiling_report
        from tools.sandrune.test_bench_metal_roof import fixture
        for backend, profile in (("vulkan", "nvidia_turing"), ("metal", "apple_a17_pro_metal")):
            data = fixture(backend)
            pair = dict(ok=True, a_parity_ok=True, b_parity_ok=True, ab_parity_ok=True,
                        timing_source="gpu_timestamp", device_name=data["device"]["name"],
                        device_uuid=data["device"]["device_uuid"], generated_at=data["generated_at"])
            receipt = dict(device=profile, backend=backend, eval_kind="hardware", map_elites_abba=pair,
                           map_elites_best=dict(feasible=True, eval_kind="hardware"))
            for field in ("a_parity_ok", "b_parity_ok", "ab_parity_ok"):
                pair[field] = False
                self.assertFalse(_ceiling_report(receipt, data, backend)["ceiling_proven"])
                pair[field] = True
            wrong = dict(receipt, backend="metal" if backend == "vulkan" else "vulkan")
            self.assertEqual(_ceiling_report(wrong, data, backend)["calibration_status"],
                             "uncalibrated_backend_mismatch")
            if backend == "vulkan":
                for vendor, name in ((0x8086, "Intel UHD Graphics 630"), (0x10de, "GeForce RTX 4090")):
                    data["device"].update(vendor_id=vendor, name=name)
                    pair.update(device_name=name)
                    self.assertEqual(_ceiling_report(receipt, data, backend)["calibration_status"],
                                     "uncalibrated_profile_device_mismatch")
                data["device"]["name"] = pair["device_name"] = "GeForce RTX 2060"
            pair["generated_at"] = "2000-01-01T00:00:00Z"
            with self.assertRaises(RuntimeError):
                _ceiling_report(receipt, data, backend)

    def test_cli_calibrates_fresh_pair_and_rechecks_archive(self):
        self._check_metal_campaign(bootstrapped=False)

    def test_unseen_metal_bootstrap_and_campaign(self):
        self._check_metal_campaign(bootstrapped=True)

    def _check_metal_campaign(self, *, bootstrapped):
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        from unittest.mock import patch
        from tools.sandrune.evolve.cli import main
        from tools.sandrune.test_bench_metal_roof import fixture
        data = fixture()
        if bootstrapped:
            data["device"].update(
                name="Apple M5 Max GPU", device_uuid="123456789ABCDEF0" * 2,
                max_workgroup_size=512, max_shmem_bytes=32768, subgroup_size=32,
                recommended_working_set_bytes=8 << 30,
            )
            data["slc_bytes"] = 64 << 20
        us = (4096 * 4096 * 2 + 4096 * 6) / 32000
        variant = dict(median_us=us, gflops=2 * 4096**2 / us / 1000, nmse=0., parity_ok=True)
        pair = dict(a=variant, b=variant, ab_parity_ok=True, max_ab_diff=0., speedup_pct=0.,
                    samples_a_us=[us] * 11, samples_b_us=[us] * 11, cold_pool_bytes=128 << 20,
                    cache_assisted=False, device_uuid=data["device"]["device_uuid"].lower(),
                    device_name=data["device"]["name"], timing_source="gpu_timestamp")
        def runner(cmd, **kwargs):
            import hashlib
            options = dict(zip(cmd[1::2], cmd[2::2]))
            power = dict(thermal_state=0, low_power=False)
            result = dict(pair, mode="abba", generated_at=data["generated_at"],
                          op=options["--op"], invocation_id=options["--invocation-id"],
                          dtype="f16", m=4096, n=1, k=4096, seed=42, device_index=0,
                          dispatch_geometry={}, baab_alternation=True, cold_pool_slots=4,
                          cold_pool_visited_slots=4, cold_pool_mib=128, effective_iters=12,
                          working_set_bytes=(128 << 20) + 4096 * 6, slc_bytes=data["slc_bytes"],
                          power_before=power, power_after=power, throttled=False, low_power=False)
            for key, suffix in (("a", ""), ("b", "-b")):
                src = Path(options["--source" + suffix]).read_bytes()
                result[f"source_{key}_sha256"] = hashlib.sha256(src).hexdigest()
                result["dispatch_geometry"][key] = {
                    name: int(options["--" + name + suffix]) for name in ("tg", "bm", "bn")}
            return json.dumps(result)

        with tempfile.TemporaryDirectory() as td:
            archive, path = Path(td) / "archive.json", Path(td) / "roof.json"
            path.write_text(json.dumps(data))
            common = ["--backend", "metal", "--archive", str(archive)]
            attached = common + ["--roof-receipt", str(path)]
            if bootstrapped:
                from tools.sandrune.evolve.bootstrap import run_bootstrap, load_sealed_profile
                from tools.sandrune.evolve.device_profiles import matches_roof_device

                sealed = Path(td) / "sealed.json"
                run_bootstrap(probe_json=path, out_profile=sealed)
                profile = load_sealed_profile(sealed)[0]
                self.assertEqual(profile.slc_bytes, 64 << 20)
                self.assertEqual(profile.max_workgroup_size, 512)
                self.assertEqual(profile.peak_fp16_tflops, 2.0)
                self.assertTrue(matches_roof_device(profile, data["device"]))
                self.assertTrue(matches_roof_device(profile, dict(data["device"], name=" apple m5 max ")))
                self.assertFalse(matches_roof_device(profile, dict(data["device"], device_uuid="f" * 32)))
                common.extend(["--profile", str(sealed)])
                attached.extend(["--profile", str(sealed)])
            with patch("tools.sandrune.evolve.metal_campaign.subprocess.check_output",
                       side_effect=runner), redirect_stdout(StringIO()) as output:
                command = ["evolve", *attached, "--op", "mul_mat_vec_fp", "--quant", "f16",
                           "--device", "apple_a17_pro_metal", "--n", "1", "--k", "4096",
                           "--budget", "2", "--rounds", "11", "--no-random", "--metal-runner", "fixture"]
                main(command)
            self.assertTrue(json.loads(output.getvalue())["ceiling_proven"])
            original = archive.read_bytes()
            with patch("tools.sandrune.evolve.metal_campaign.subprocess.check_output",
                       side_effect=runner), redirect_stdout(StringIO()) as output:
                self.assertEqual(main([flag for flag in command if flag != "--no-random"]), 0)
            self.assertFalse(json.loads(output.getvalue())["admitted"])
            self.assertEqual(archive.read_bytes(), original)

            calls = []
            def regress_final(cmd, **kwargs):
                calls.append(cmd)
                result = json.loads(runner(cmd))
                if len(calls) == 3:
                    slower_us = us * 1.01
                    result["samples_b_us"] = [slower_us] * len(result["samples_b_us"])
                    result["b"].update(median_us=slower_us, gflops=variant["gflops"] / 1.01)
                    result["speedup_pct"] = (us / slower_us - 1) * 100
                return json.dumps(result)

            with patch("tools.sandrune.evolve.metal_campaign.subprocess.check_output",
                       side_effect=regress_final), redirect_stdout(StringIO()) as output:
                self.assertEqual(main(command), 0)
            self.assertFalse(json.loads(output.getvalue())["admitted"])
            self.assertEqual(archive.read_bytes(), original)

            for change in (
                lambda d: d.update(ab_parity_ok=False),
                lambda d: d["b"].update(parity_ok=False),
                lambda d: d["a"].update(parity_ok=False),
                lambda d: d["b"].update(gflops=9999.),
                lambda d: d.update(source_a_sha256="f" * 64),
                lambda d: d.update(source_b_sha256="f" * 64),
                lambda d: d.update(m=2048),
                lambda d: d.update(invocation_id="replay"),
                lambda d: d.update(baab_alternation=False),
                lambda d: d["dispatch_geometry"]["a"].update(tg=7),
                lambda d: d.update(throttled=True),
                lambda d: d["power_after"].update(low_power=True),
                lambda d: d.update(device_uuid="f" * 32),
                lambda d: d.update(device_name="Apple M5 Ultra GPU"),
                lambda d: d.update(timing_source="host_wall_clock"),
                lambda d: d.update(cache_assisted=True),
                lambda d: d.update(generated_at="2000-01-01T00:00:00Z"),
            ):
                calls = []
                def corrupt_final(cmd, **kwargs):
                    calls.append(cmd)
                    result = json.loads(runner(cmd))
                    if len(calls) == 3:
                        change(result)
                    return json.dumps(result)
                with patch("tools.sandrune.evolve.metal_campaign.subprocess.check_output",
                           side_effect=corrupt_final):
                    self.assertEqual(main(command), 2)
                self.assertEqual(len(calls), 3)
                self.assertEqual(archive.read_bytes(), original)
            for flags, verdict in ((common, "uncalibrated"), (attached, "goal_met")):
                with redirect_stdout(StringIO()) as output:
                    main(["archive-report", *flags])
                self.assertIn(f'"roof_verdict": "{verdict}"', output.getvalue())
            data["device"]["device_uuid"] = "f" * 32
            path.write_text(json.dumps(data))
            with redirect_stdout(StringIO()) as output:
                main(["archive-report", *attached])
            expected = "uncalibrated_profile_device_mismatch" if bootstrapped else "uncalibrated_device_mismatch"
            self.assertIn(expected, output.getvalue())


class TestMapElitesAtomicSave(unittest.TestCase):
    def test_concurrent_saves_and_error_cleanup(self) -> None:
        import os
        import threading
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            arch_path = Path(td) / "archive.json"
            errors: list[Exception] = []

            def writer(worker_id: int) -> None:
                try:
                    for i in range(15):
                        arch = ConstrainedMapElitesArchive()
                        arch.abba_receipts[f"w{worker_id}_{i}"] = {"ok": True, "i": i}
                        arch.save(arch_path)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=writer, args=(w,)) for w in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

            self.assertEqual(errors, [])
            loaded = ConstrainedMapElitesArchive.load(arch_path)
            self.assertTrue(loaded.abba_receipts)
            leftover_tmps = list(Path(td).glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])

            # Inject os.replace failure: must clean up temp file and preserve existing archive.
            before_bytes = arch_path.read_bytes()
            other = ConstrainedMapElitesArchive()
            other.abba_receipts["corrupt"] = {"ok": False}
            with patch("tools.sandrune.sandrune_common.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    other.save(arch_path)
            self.assertEqual(arch_path.read_bytes(), before_bytes)
            self.assertEqual(list(Path(td).glob("*.tmp")), [])
            self.assertFalse(os.path.exists(arch_path.with_suffix(".tmp")))


if __name__ == "__main__":
    unittest.main()
