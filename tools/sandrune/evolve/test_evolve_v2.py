#!/usr/bin/env python3
"""Comprehensive P0 Trustworthiness & P1 Search/Expressiveness regression suite for SandRunes-Evolve v2."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

from tools.sandrune.evolve import auto_tune, baremetal_cpu_eval as bce, export_patch, map_elites
from tools.sandrune.evolve.bootstrap import (
    RawProbeData,
    get_reference_probe,
    seal_runtime_profile,
    synthesize_device_profile,
    verify_sealed_profile,
)
from tools.sandrune.evolve.device_profiles import (
    DeviceProfile,
    get_device_profile,
    resolve_device_profile,
)
from tools.sandrune.evolve.flywheel import (
    AbbaMeasurement,
    CeilingDiagnosis,
    FlywheelCandidate,
    FlywheelConfig,
    FormalGateResult,
    build_candidate_proof_cert,
    canonical_export_device_name,
    cert_profile_for_device,
    classify_roof_attainment,
    diagnose_ceiling_gap,
    estimate_workload_bytes_and_flops,
    generate_flywheel_candidates,
    raw_probe_from_device_profile,
    run_flywheel_loop,
)
from tools.sandrune.evolve.gf2_layout import GeneralShearGF2
from tools.sandrune.evolve.glsl_emitter import (
    EmittedShader,
    _spec_constant_map_for_genome,
    emit_and_compile,
    emit_glsl_source,
    executable_signature,
    find_glslc,
    mul_mm_b_type,
    validate_matmul_spirv_semantics,
)
from tools.sandrune.evolve.hardware_eval import (
    REMOTE_HOST,
    AbbaResult,
    EvalResult,
    _bootstrap_ci_speedup,
    _median_exact,
    _run_remote_paired_runner,
    _runner_flags,
    estimate_vram_mib,
)
from tools.sandrune.evolve.kernel_space import (
    OPERATOR_CATEGORIES,
    SPEC_ID_AGX_BK32_PINGPONG,
    SPEC_ID_AGX_PREFETCH_B,
    SPEC_ID_MM_WIDE_P16,
    SPEC_ID_STREAM_K,
    KernelGenome,
    UCB1OperatorBandit,
    baseline_genome,
)
from tools.sandrune.evolve.map_elites import (
    ArchiveEntry,
    ConstrainedMapElitesArchive,
    occupancy_bin,
    regime_key,
    run_evolution_campaign,
    shmem_bin,
)
from tools.sandrune.evolve.static_prefilter import (
    compute_exact_shmem_bytes,
    static_prefilter,
)
from tools.sandrune.evolve.test_bootstrap_evolve import (
    _build_valid_proof_cert,
    _build_valid_trace,
    _minimal_spv_bytes,
)
from tools.sandrune.evolve.unified_gate import (
    admit_evolved_candidate,
    build_bootstrap_evolution_db,
)
from tools.sandrune.verify_spirv.cert_checker import ArtifactBindings


REPO_ROOT = Path(__file__).resolve().parents[3]
HAS_GLSLC = find_glslc() is not None


def _sealed_from_profile(prof: DeviceProfile, driver_name: str = "") -> Dict[str, Any]:
    probe = raw_probe_from_device_profile(prof, driver_name=driver_name)
    return seal_runtime_profile(probe)


def _make_abba_meas(
    diag: CeilingDiagnosis,
    *,
    speedup_pct: float = 5.0,
    ci95_low_pct: float = 4.0,
    ci95_high_pct: float = 6.0,
    eval_source: str = "remote_abba:unit_test",
) -> AbbaMeasurement:
    factor = 1.0 + speedup_pct / 100.0
    cand_us = diag.baseline_us / factor if factor > 0.0 else diag.baseline_us * 1.5
    return AbbaMeasurement(
        ok=True,
        baseline_us=diag.baseline_us,
        candidate_us=cand_us,
        a_parity_ok=True,
        b_parity_ok=True,
        ab_parity_ok=True,
        spills=0,
        reg_count=72,
        shmem_bytes=8192,
        stack_bytes=0,
        nmse=1e-6,
        max_abs=1e-4,
        gflops=diag.flops / (cand_us * 1e3),
        ci95_low_pct=ci95_low_pct,
        ci95_high_pct=ci95_high_pct,
        random_control_speedup_pct=0.5,
        random_control_completed=True,
        random_control_evals=2,
        random_control_budget=2,
        random_control_ok=True,
        random_control_parity_ok=True,
        eval_source=eval_source,
    )


class TestEvolveV2P0Trustworthiness(unittest.TestCase):
    """P0 fixes: identity/dedup, GeneralShearGF2, MMQ contract, fail-closed gate, roof, canonical identity."""

    def test_genome_id_distinguishes_f32_vs_f16_activations(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        base = baseline_genome(agx, "mul_mm_cm1", "q4_0", 4096, 512, 14336)
        g_f32 = replace(base, extra={"b_type": "f32"})
        g_f16 = replace(base, extra={"b_type": "f16"})

        self.assertNotEqual(g_f32.genome_id(), g_f16.genome_id())
        self.assertNotEqual(
            executable_signature(g_f32, agx),
            executable_signature(g_f16, agx),
        )
        rt_f16 = KernelGenome.from_dict(g_f16.to_dict())
        self.assertEqual(rt_f16.genome_id(), g_f16.genome_id())
        self.assertEqual(rt_f16.extra.get("b_type"), "f16")

    def test_neutral_mmq_mutations_deduplicated_zero_hw_evals(self) -> None:
        tur = get_device_profile("nvidia_turing")
        g1 = baseline_genome(tur, "mul_mmq", "q4_0", 4096, 512, 14336)
        # k_unroll, use_hoist, num_rows are neutral for mul_mmq shader emission
        g2 = replace(g1, k_unroll=2, use_hoist=0, num_rows=6)
        self.assertNotEqual(g1.genome_id(), g2.genome_id())
        self.assertEqual(executable_signature(g1, tur), executable_signature(g2, tur))

        # Verify flywheel neutral dedup avoids duplicate hardware evals for identical executable_signature
        if not HAS_GLSLC:
            self.skipTest("glslc required for flywheel dedup test")
        eval_sigs: List[str] = []
        intel = get_device_profile("intel_uhd_gen9")
        sealed = _sealed_from_profile(intel, driver_name="anv")
        sealed_gpu_prof, _, _, _ = verify_sealed_profile(sealed)

        def eval_fn(cand: FlywheelCandidate, _fg: FormalGateResult, diag: CeilingDiagnosis) -> AbbaMeasurement:
            eval_sigs.append(executable_signature(cand.genome, sealed_gpu_prof))
            return _make_abba_meas(diag, speedup_pct=2.0, ci95_low_pct=1.2, ci95_high_pct=2.8)

        with tempfile.TemporaryDirectory() as td:
            cfg = FlywheelConfig(
                op="mul_mm_scalar",
                quant_type="q4_K",
                m=4096,
                n=512,
                k=14336,
                baseline_us=180000.0,
                max_generations=2,
                candidates_per_generation=4,
                out_dir=Path(td),
            )
            run_flywheel_loop(cfg, evaluator=eval_fn, sealed_profile=sealed)
            self.assertGreater(len(eval_sigs), 0)
            self.assertEqual(len(eval_sigs), len(set(eval_sigs)))

    @unittest.skipUnless(HAS_GLSLC, "glslc required for GeneralShearGF2 compile test")
    def test_general_shear_gf2_full_roundtrip(self) -> None:
        intel = get_device_profile("intel_uhd_gen9")
        base = baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 512, 14336)
        shear = GeneralShearGF2(6, 4, (1, 2, 4, 8))
        g = replace(base, swizzle_a=shear)

        pf = static_prefilter(g, intel, m=4096, n=512, k=14336, compile_spirv=False)
        self.assertTrue(pf.passed, f"GeneralShearGF2 failed prefilter: {pf.reason}")

        d = g.to_dict()
        g_rt = KernelGenome.from_dict(d)
        self.assertIsInstance(g_rt.swizzle_a, GeneralShearGF2)
        self.assertEqual(g_rt.genome_id(), g.genome_id())
        self.assertEqual(g_rt.layout_class_bin(), g.layout_class_bin())

        glsl_src, _defs, _env, _opt = emit_glsl_source(g, intel)
        self.assertIn("const uint skp =", glsl_src)
        self.assertTrue(all(ord(c) < 128 for c in glsl_src))

        with tempfile.TemporaryDirectory() as td:
            em = emit_and_compile(g, intel, out_dir=Path(td))
            self.assertTrue(em.spirv_valid, em.validation_msg)
            spv_bytes = em.spv_path.read_bytes()
            cert, bindings, _cprof = build_candidate_proof_cert(g, intel, spv_bytes, spv_bytes)
            self.assertEqual(cert["gf2_layout"]["kind"], "general_shear")
            self.assertEqual(cert["status"], "proved")
            self.assertIsNotNone(bindings.candidate_spv_bytes)

        arch = ConstrainedMapElitesArchive()
        rk = regime_key(intel.name, g.op, g.quant_type, 4096, 512, 14336)
        entry = ArchiveEntry(
            genome=g,
            feasible=True,
            eval_kind="static",
            fitness=120.0,
            median_us=0.0,
            gflops=0.0,
            reg_count=64,
            shmem_bytes=pf.shmem_bytes,
            stack_bytes=0,
            nmse=0.0,
            occupancy=pf.occupancy.occupancy,
            bd=(occupancy_bin(pf.occupancy.occupancy), g.layout_class_bin(), shmem_bin(pf.shmem_bytes)),
            static_score=120.0,
        )
        self.assertTrue(arch.insert(rk, entry))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "shear_arch.json"
            arch.save(p)
            loaded = ConstrainedMapElitesArchive.load(p)
            best = loaded.best_entry(rk)
            self.assertIsNotNone(best)
            if best is not None:
                self.assertIsInstance(best.genome.swizzle_a, GeneralShearGF2)
                self.assertEqual(best.genome.genome_id(), g.genome_id())

    def test_mmq_activation_contract(self) -> None:
        tur = get_device_profile("nvidia_turing")
        g_q4 = baseline_genome(tur, "mul_mmq", "q4_0", 4096, 512, 14336)

        self.assertEqual(mul_mm_b_type(g_q4, tur), "q8_1_x4")
        spec_pairs, _wg_denoms = _spec_constant_map_for_genome(g_q4, tur)
        spec_map = dict(spec_pairs)
        self.assertIn(13, spec_map)
        self.assertEqual(spec_map[13], int(g_q4.bk_step))

        # Signed Q8_0 with MMQ_SUDOT (spec ID 11 = 1) adds bn * bk_step * 8 buf_b_qsum bytes vs 4 B when off
        g_q8_on = replace(g_q4, quant_type="q8_0", spec_overrides=((11, 1),))
        g_q8_off = replace(g_q4, quant_type="q8_0", spec_overrides=((11, 0),))
        expected_delta = g_q8_on.bn * g_q8_on.bk_step * 8 - 4
        self.assertEqual(
            compute_exact_shmem_bytes(g_q8_on, tur) - compute_exact_shmem_bytes(g_q8_off, tur),
            expected_delta,
        )

        # VRAM and workload byte accounting for mul_mmq
        self.assertGreater(estimate_vram_mib("mul_mmq", "q4_0", 4096, 512, 14336), 0.0)
        wl_bytes, wl_flops = estimate_workload_bytes_and_flops("mul_mmq", "q4_0", 4096, 512, 14336, tur)
        self.assertGreater(wl_bytes, 0.0)
        self.assertEqual(wl_flops, 2.0 * 4096 * 512 * 14336)

        # Paired runner fails closed on b_type mismatch
        g_mm_f32 = replace(baseline_genome(tur, "mul_mm_cm1", "q4_0", 4096, 512, 4096), extra={"b_type": "f32"})
        g_mm_f16 = replace(g_mm_f32, extra={"b_type": "f16"})
        fake_em = EmittedShader(
            genome_id="fake",
            spv_path=Path("/tmp/a.spv"),
            glsl_path=Path("/tmp/a.comp"),
            spec_constants=[128],
            workgroup_size=(128, 1, 1),
            wg_denoms=(128, 128, 1),
            target_env="vulkan1.2",
            glslc_opt=True,
            spirv_valid=True,
            validation_msg="ok",
            stats=None,
        )
        with self.assertRaisesRegex(ValueError, "ABBA activation buffer mismatch"):
            _run_remote_paired_runner(
                "abba",
                g_mm_f32,
                fake_em,
                g_mm_f16,
                fake_em,
                4096,
                512,
                4096,
                host=REMOTE_HOST,
                gpu_index=1,
                max_vram_mib=4096.0,
                warmup=1,
                iters=3,
                rounds=2,
                seed=42,
                auto_min_leg_ms=0.0,
                profile=tur,
                env_overrides=(),
            )

    def test_unified_gate_defaults_fail_closed_and_xor_fixture_rejected(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("apple_m4_kk"))
        gpu_prof, _, _, _ = verify_sealed_profile(sealed)

        # 1. Valid matmul SPIR-V + valid cert, omitted compiler/numerical/non_regression -> FAIL CLOSED
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")
        v_default = admit_evolved_candidate(
            candidate_id="cand_omitted_flags",
            island=gpu_prof.name,
            shape_regime="decode_q4",
            kernel_family="mul_mm_cm1",
            profile=gpu_prof,
            cert=cert,
            trace=trace,
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            baseline_us=140.0,
            bindings=bindings,
        )
        self.assertFalse(v_default.admitted)
        self.assertIn("compiler_failed", v_default.reasons)
        self.assertIn("numerical_failed", v_default.reasons)
        self.assertIn("non_regression_flag_false", v_default.reasons)

        # 2. Minimal 1-instruction XOR SPIR-V fixture FAILS semantic check and admission
        xor_spv = _minimal_spv_bytes(xor_imm=7)
        sem_ok, sem_reasons = validate_matmul_spirv_semantics(xor_spv, op="mul_mm_cm1")
        self.assertFalse(sem_ok)
        self.assertIn("spv_missing_storage_bindings", sem_reasons)
        self.assertIn("spv_missing_output_store", sem_reasons)

        agx = get_device_profile("apple_agx_m1")
        g_agx = baseline_genome(agx, "mul_mm_cm1", "q4_0", 4096, 512, 14336)
        xor_cert, xor_bindings, _cprof = build_candidate_proof_cert(g_agx, agx, xor_spv, xor_spv)
        self.assertEqual(xor_cert["status"], "unresolved")
        unresolved = xor_cert.get("witnesses", {}).get("unresolved_items", [])
        self.assertTrue(any("spv_semantic:" in r for r in unresolved), unresolved)

        forged_cert = copy.deepcopy(xor_cert)
        forged_cert["status"] = "proved"
        forged_cert["witnesses"]["unresolved_items"] = []
        v_xor = admit_evolved_candidate(
            candidate_id="cand_forged_xor",
            island=gpu_prof.name,
            shape_regime="decode_q4",
            kernel_family="mul_mm_cm1",
            profile=gpu_prof,
            cert=forged_cert,
            trace=_build_valid_trace(xor_bindings.candidate_spv_sha256 or ""),
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            baseline_us=140.0,
            compiler_ok=True,
            numerical_pass=True,
            non_regression_pass=True,
            bindings=xor_bindings,
        )
        self.assertFalse(v_xor.admitted)
        self.assertTrue(any(r.startswith("spv_semantic_failed:") for r in v_xor.reasons))

        # 3. auto_tune also rejects XOR SPIR-V candidate_spv_bytes on an otherwise passing sweep
        sd_sealed, sd_prof_records, sd_sweeps = auto_tune.build_steamdeck_rdna2_replay()
        xor_sweep = replace(sd_sweeps[0], candidate_spv_bytes=xor_spv)
        at_receipt, _at_db = auto_tune.run_unseen_chip_autotune(sd_sealed, sd_prof_records, [xor_sweep])
        self.assertEqual(at_receipt["admitted_candidate_ids"], [])
        self.assertEqual(at_receipt["rejected_candidate_ids"], [xor_sweep.candidate_id])
        self.assertTrue(
            any("spv_semantic_failed" in r for r in at_receipt["evaluations"][0]["rejection_reasons"])
        )

    def test_measured_stream_bw_controls_measured_sol_independently(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        diag_100 = diagnose_ceiling_gap(
            profile=agx,
            op="mul_mat_vecq",
            quant_type="q4_0",
            m=4096,
            n=1,
            k=14336,
            baseline_us=500.0,
            measured_stream_bw_gbs=100.0,
        )
        diag_200 = diagnose_ceiling_gap(
            profile=agx,
            op="mul_mat_vecq",
            quant_type="q4_0",
            m=4096,
            n=1,
            k=14336,
            baseline_us=500.0,
            measured_stream_bw_gbs=200.0,
        )
        self.assertAlmostEqual(diag_100.datasheet_sol_ratio, diag_200.datasheet_sol_ratio, places=9)
        self.assertAlmostEqual(diag_200.measured_sol_ratio, diag_100.measured_sol_ratio / 2.0, places=9)
        self.assertAlmostEqual(diag_100.sol_score.sol_ratio, diag_100.measured_sol_ratio, places=9)
        self.assertAlmostEqual(diag_200.sol_score.sol_ratio, diag_200.measured_sol_ratio, places=9)

    def test_flywheel_defaults_roof_verdicts_and_even_median(self) -> None:
        cfg = FlywheelConfig(
            op="mul_mm_cm1",
            quant_type="q4_0",
            m=4096,
            n=512,
            k=14336,
            baseline_us=500.0,
        )
        self.assertAlmostEqual(cfg.floor_sol_ratio, 0.990, places=6)
        self.assertAlmostEqual(cfg.target_sol_ratio, 0.999, places=6)
        self.assertAlmostEqual(cfg.min_speedup_pct, 0.0, places=6)
        self.assertEqual(cfg.max_generations, 12)
        self.assertEqual(cfg.candidates_per_generation, 8)
        self.assertEqual(cfg.stagnation_limit, 4)

        self.assertEqual(classify_roof_attainment(0.9899), "below_floor")
        self.assertEqual(classify_roof_attainment(0.9901, ci95_low_ratio=0.9895), "unresolved")
        self.assertEqual(classify_roof_attainment(0.9900, ci95_low_ratio=0.9900), "floor_met")
        self.assertEqual(classify_roof_attainment(0.9990, ci95_low_ratio=0.9990), "goal_met")
        self.assertEqual(classify_roof_attainment(1.0060, ci95_low_ratio=1.0040), "anomaly_over_100")

        # Even-length median must average the two middle elements (matching vk_runner.cpp)
        self.assertAlmostEqual(_median_exact([10.0, 20.0, 30.0, 40.0]), 25.0, places=9)
        self.assertAlmostEqual(_median_exact([10.0, 20.0, 30.0]), 20.0, places=9)
        ci_lo, ci_hi = _bootstrap_ci_speedup(
            [100.0, 100.0, 100.0, 100.0],
            [80.0, 80.0, 80.0, 80.0],
            seed=42,
        )
        self.assertAlmostEqual(ci_lo, 25.0, places=6)
        self.assertAlmostEqual(ci_hi, 25.0, places=6)

    @unittest.skipUnless(HAS_GLSLC, "glslc required for flywheel CI95 noise-floor test")
    def test_aa_noise_floor_ci95_admits_sub_5pct_climb(self) -> None:
        intel = get_device_profile("intel_uhd_gen9")
        sealed = _sealed_from_profile(intel, driver_name="anv")
        call_idx = {"n": 0}

        def evaluator(_c: FlywheelCandidate, _fg: FormalGateResult, diag: CeilingDiagnosis) -> AbbaMeasurement:
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                return _make_abba_meas(diag, speedup_pct=1.83, ci95_low_pct=1.10, ci95_high_pct=2.50)
            return _make_abba_meas(diag, speedup_pct=0.20, ci95_low_pct=0.05, ci95_high_pct=0.35)

        with tempfile.TemporaryDirectory() as td:
            cfg = FlywheelConfig(
                op="mul_mm_scalar",
                quant_type="q4_K",
                m=4096,
                n=512,
                k=14336,
                baseline_us=180000.0,
                max_generations=1,
                candidates_per_generation=3,
                aa_noise_floor_pct=0.25,
                min_speedup_pct=0.0,
                out_dir=Path(td),
            )
            res = run_flywheel_loop(cfg, evaluator=evaluator, sealed_profile=sealed)
            self.assertGreater(res.best_speedup_pct, 1.0)
            self.assertLess(res.best_speedup_pct, 5.0)
            self.assertEqual(res.generations[0].admitted_count, 1)

    def test_canonical_device_identity_and_no_arch_collapse(self) -> None:
        # Steam Deck unseen bootstrap profile -> canonical amd_rdna2 -> matches exporter
        sd_probe = RawProbeData(
            device_name="AMD Radeon Graphics (RADV VANGOGH)",
            vulkan_vendor_id=0x1002,
            driver_name="radv",
            min_subgroup_size=32,
            max_subgroup_size=64,
            warp_size=64,
            max_shmem_bytes=65536,
            coopmat_support=False,
            int_dot_product=True,
            fp16_dot2=True,
            fp16_support=True,
            peak_bw_gbs=88.0,
            peak_fp16_tflops=3.2,
            sm_count=8,
        )
        sd_prof = synthesize_device_profile(sd_probe)
        self.assertEqual(sd_prof.driver_backend, "radv")
        self.assertEqual(canonical_export_device_name(sd_prof), "amd_rdna2")

        rdna2 = get_device_profile("amd_rdna2")
        g_rdna2 = replace(
            baseline_genome(rdna2, "mul_mat_vecq", "q4_K", 4096, 1, 14336),
            num_rows=6,
            origin="evolved_steamdeck",
        )
        arch = ConstrainedMapElitesArchive()
        canon_dev = canonical_export_device_name(sd_prof)
        rk = regime_key(canon_dev, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
        arch.insert(
            rk,
            ArchiveEntry(
                genome=g_rdna2,
                feasible=True,
                eval_kind="hardware",
                fitness=80.0,
                median_us=120.0,
                gflops=80.0,
                reg_count=48,
                shmem_bytes=0,
                stack_bytes=0,
                nmse=1e-4,
                occupancy=1.0,
                bd=(occupancy_bin(1.0), g_rdna2.layout_class_bin(), shmem_bin(0)),
                static_score=80.0,
            ),
        )
        arch.abba_receipts[rk] = {
            "device": canon_dev,
            "op": "mul_mat_vecq",
            "quant": "q4_K",
            "eval_kind": "hardware",
            "eval_source": "remote_ssh:steamdeck:gpu0",
            "map_elites_best": {
                "genome_id": g_rdna2.genome_id(),
                "genome": g_rdna2.to_dict(),
                "device": canon_dev,
                "op": "mul_mat_vecq",
                "quant": "q4_K",
            },
            "map_elites_abba": {
                "ok": True,
                "speedup_pct": 4.2,
                "ci95_low_pct": 3.5,
                "ci95_high_pct": 4.9,
                "a_parity_ok": True,
                "b_parity_ok": True,
                "ab_parity_ok": True,
                "spills": 0,
                "reg_count": 48,
            },
            "budget": 4,
            "random_search_control": {
                "completed": True,
                "evals_used": 4,
                "budget": 4,
                "candidates_sampled": 4,
                "best_genome": g_rdna2.to_dict(),
                "abba_vs_baseline": {
                    "ok": True,
                    "speedup_pct": 0.5,
                    "ci95_low_pct": 0.1,
                    "ci95_high_pct": 0.9,
                    "a_parity_ok": True,
                    "b_parity_ok": True,
                    "ab_parity_ok": True,
                },
            },
        }
        winners = export_patch.get_verified_amd_rdna2_winners(arch, min_speedup_pct=1.0, require_hardware=True)
        self.assertIn("mv_q4k_n1", winners)

        # Apple MoltenVK vs KosmicKrisp vs Honeykrisp remain distinct
        mvk_probe = replace(get_reference_probe("apple_m4_kk"), driver_name="MoltenVK")
        mvk_prof = synthesize_device_profile(mvk_probe)
        kk_prof = synthesize_device_profile(get_reference_probe("apple_m4_kk"))
        hk_prof = get_device_profile("apple_agx_m1")
        self.assertEqual(mvk_prof.driver_backend, "moltenvk")
        self.assertEqual(kk_prof.driver_backend, "kosmickrisp")
        self.assertEqual(hk_prof.driver_backend, "honeykrisp")
        self.assertEqual(cert_profile_for_device(mvk_prof), "vulkan_fp16_strict_ieee")
        self.assertEqual(cert_profile_for_device(kk_prof), "vulkan_fp16_strict_ieee")
        self.assertEqual(cert_profile_for_device(hk_prof), "apple_agx_0x6f_coopmat")

        # NVIDIA Ampere / Orin / Ada / Pascal NEVER collapse onto nvidia_turing
        for name, arch_name, sm in (
            ("unseen_nvidia_rtx_3090", "ampere", "sm86"),
            ("unseen_nvidia_jetson_orin", "orin", "sm87"),
            ("unseen_nvidia_rtx_4090", "ada", "sm89"),
            ("unseen_nvidia_gtx_1080", "pascal", "sm61"),
        ):
            probe = RawProbeData(
                device_name=f"NVIDIA GeForce {arch_name.upper()} {sm}",
                vulkan_vendor_id=0x10DE,
                driver_name="NVIDIA",
                min_subgroup_size=32,
                max_subgroup_size=32,
                warp_size=32,
                max_shmem_bytes=49152,
                coopmat_support=True,
                coopmat_m=16,
                coopmat_n=16,
                coopmat_k=16,
                int_dot_product=True,
                fp16_support=True,
                peak_bw_gbs=600.0,
                peak_fp16_tflops=50.0,
                sm_count=64,
            )
            prof = synthesize_device_profile(probe)
            self.assertNotEqual(
                canonical_export_device_name(prof),
                "nvidia_turing",
                f"{name} falsely collapsed onto nvidia_turing",
            )

    def test_intel_gen9_repeated_reexport_idempotency(self) -> None:
        cpp_orig = (REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
        mm_orig = (REPO_ROOT / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp").read_text(encoding="utf-8")
        orig_pad_count = mm_orig.count("const uint SHMEM_STRIDE_PAD =")
        intel = get_device_profile("intel_uhd_gen9")
        base_q4k = baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 512, 14336)

        def make_winners(k_loop_unroll: int, shmem_pad: int) -> Dict[str, Any]:
            g = replace(base_q4k, k_loop_unroll=k_loop_unroll, shmem_pad=shmem_pad)
            return {"mm_m_q4k": (g, 5.0, 4.0, "test.json")}

        cpp = cpp_orig
        mm = mm_orig
        seq = [(0, 1), (1, 0), (0, 2), (0, 1)]
        snapshots_cpp: List[str] = []
        snapshots_mm: List[str] = []
        for klu, pad in seq:
            w = make_winners(klu, pad)
            cpp = export_patch._patch_intel_ggml_vulkan_cpp(cpp, w)
            mm = export_patch._patch_mul_mm_comp_intel(mm, w)
            snapshots_cpp.append(cpp)
            snapshots_mm.append(mm)
            self.assertLessEqual(mm.count("layout(constant_id = 14) const bool ROLL_SCALAR_K = false;"), 1)
            expected_pad_count = orig_pad_count if pad == 1 else (orig_pad_count + 1)
            self.assertEqual(mm.count("const uint SHMEM_STRIDE_PAD ="), expected_pad_count)

        self.assertEqual(snapshots_cpp[0], snapshots_cpp[-1])
        self.assertEqual(snapshots_mm[0], snapshots_mm[-1])

    @unittest.skipUnless(HAS_GLSLC, "glslc required for unified receipt test")
    def test_unified_archive_receipts_flywheel_and_map_elites(self) -> None:
        intel = get_device_profile("intel_uhd_gen9")
        sealed = _sealed_from_profile(intel, driver_name="anv")

        def ok_eval(_c: FlywheelCandidate, _fg: FormalGateResult, diag: CeilingDiagnosis) -> AbbaMeasurement:
            return _make_abba_meas(
                diag,
                speedup_pct=5.26,
                ci95_low_pct=4.5,
                ci95_high_pct=6.0,
                eval_source="remote_abba:receipt_test",
            )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cfg = FlywheelConfig(
                op="mul_mm_scalar",
                quant_type="q4_K",
                m=4096,
                n=512,
                k=14336,
                baseline_us=180000.0,
                max_generations=1,
                candidates_per_generation=2,
                out_dir=td_p / "fw",
            )
            fw_res = run_flywheel_loop(cfg, evaluator=ok_eval, sealed_profile=sealed)
            self.assertGreater(len(fw_res.archive.abba_receipts), 0)
            fw_rcpt = next(iter(fw_res.archive.abba_receipts.values()))
            # Injected replay evaluator is honestly labeled 'replay' (never forged as 'hardware')
            self.assertEqual(fw_rcpt["eval_kind"], "replay")
            self.assertEqual(fw_rcpt["eval_source"], "remote_abba:receipt_test")
            self.assertIn("device_identity", fw_rcpt)
            self.assertIn("best_genome", fw_rcpt["random_search_control"])

            # Verify map_elites run_evolution_campaign writes the same unified receipt fields
            arch = ConstrainedMapElitesArchive()
            call_count = {"n": 0}

            def fake_eval_remote(genome: KernelGenome, *_args: Any, **_kwargs: Any) -> EvalResult:
                call_count["n"] += 1
                med = 160000.0 - 500.0 * call_count["n"]
                return EvalResult(
                    ok=True,
                    parity_ok=True,
                    nmse=1e-6,
                    max_abs=1e-4,
                    max_rel=1e-4,
                    nan_inf=False,
                    reg_count=64,
                    shmem_bytes=8192,
                    stack_bytes=0,
                    local_mem_bytes=0,
                    binary_size=2048,
                    median_us=med,
                    gflops=400.0 + 10.0 * call_count["n"],
                    vram_peak_mib=100.0,
                    samples_us=[med, med, med, med],
                    error="",
                )

            def fake_abba(*_args: Any, **_kwargs: Any) -> AbbaResult:
                return AbbaResult(
                    ok=True,
                    a_parity_ok=True,
                    b_parity_ok=True,
                    ab_parity_ok=True,
                    a_nmse=1e-6,
                    b_nmse=1e-6,
                    max_ab_diff=1e-4,
                    a_reg_count=64,
                    b_reg_count=64,
                    a_shmem_bytes=8192,
                    b_shmem_bytes=8192,
                    a_median_us=160000.0,
                    b_median_us=150000.0,
                    a_gflops=400.0,
                    b_gflops=426.7,
                    speedup_pct=6.67,
                    ci95_low_pct=5.5,
                    ci95_high_pct=7.8,
                    vram_peak_mib=100.0,
                    error="",
                    a_spill_count=0,
                    b_spill_count=0,
                    a_stack_bytes=0,
                    b_stack_bytes=0,
                )

            with mock.patch.object(map_elites, "run_remote_eval", side_effect=fake_eval_remote), \
                 mock.patch.object(map_elites, "run_remote_abba", side_effect=fake_abba):
                run_evolution_campaign(
                    arch,
                    intel,
                    "mul_mm_scalar",
                    "q4_K",
                    4096,
                    512,
                    14336,
                    budget=3,
                    seed=11,
                    compare_random=True,
                    archive_path=td_p / "me_arch.json",
                )
            self.assertGreater(len(arch.abba_receipts), 0)
            me_rcpt = next(iter(arch.abba_receipts.values()))
            self.assertEqual(me_rcpt["eval_kind"], "hardware")
            self.assertIn("eval_source", me_rcpt)
            self.assertIn("device_identity", me_rcpt)
            self.assertIn("best_genome", me_rcpt["random_search_control"])


class TestEvolveV2P1SearchAndExpressiveness(unittest.TestCase):
    """P1 upgrades: UCB1 bandit, active Ridge surrogate, island migration, spec IDs 15-19, adaptive CPU evolve."""

    def test_ucb1_operator_bandit_credit_tracking(self) -> None:
        bandit = UCB1OperatorBandit()
        rng = random.Random(42)
        seen = set()
        for _ in range(len(OPERATOR_CATEGORIES)):
            op = bandit.select(rng)
            seen.add(op)
            bandit.update(op, 1.0 if op == "tile" else 0.0, won=(op == "tile"))
        self.assertEqual(seen, set(OPERATOR_CATEGORIES))

        # Give equal exploration samples across all categories while only "tile" wins
        for _ in range(12):
            for op in OPERATOR_CATEGORIES:
                bandit.update(op, 1.0 if op == "tile" else 0.0, won=(op == "tile"))
        snap = bandit.to_dict()
        self.assertGreater(snap["operators"]["tile"]["mean_reward"], 0.9)
        self.assertEqual(snap["operators"]["pipeline"]["mean_reward"], 0.0)
        self.assertEqual(bandit.select(rng), "tile")

    @unittest.skipUnless(HAS_GLSLC, "glslc required for flywheel surrogate+migration test")
    def test_flywheel_surrogate_ucb1_and_island_migration_trigger(self) -> None:
        intel = get_device_profile("intel_uhd_gen9")
        sealed = _sealed_from_profile(intel, driver_name="anv")
        eval_idx = {"n": 0}

        def stepping_then_stall_eval(_c: FlywheelCandidate, _fg: FormalGateResult, diag: CeilingDiagnosis) -> AbbaMeasurement:
            eval_idx["n"] += 1
            # Admit a stepping-stone winner on eval #1 so island has a live stepping stone, then stall
            if eval_idx["n"] == 1:
                return _make_abba_meas(diag, speedup_pct=3.5, ci95_low_pct=2.5, ci95_high_pct=4.5)
            return _make_abba_meas(diag, speedup_pct=0.0, ci95_low_pct=-0.3, ci95_high_pct=0.3)

        with tempfile.TemporaryDirectory() as td:
            cfg = FlywheelConfig(
                op="mul_mm_scalar",
                quant_type="q4_K",
                m=4096,
                n=512,
                k=14336,
                baseline_us=180000.0,
                max_generations=5,
                candidates_per_generation=3,
                stagnation_limit=2,
                max_island_resets=1,
                out_dir=Path(td),
            )
            res = run_flywheel_loop(cfg, evaluator=stepping_then_stall_eval, sealed_profile=sealed)
            # Island reset + migration fires after 2 stagnant gens instead of stopping immediately
            self.assertGreaterEqual(len(res.island_migrations), 1)
            self.assertGreaterEqual(len(res.generations), 5)
            self.assertIsNotNone(res.operator_bandit_stats)
            if res.operator_bandit_stats is not None:
                self.assertIn("operators", res.operator_bandit_stats)
            self.assertGreater(res.surrogate_observations, 0)

    def test_archive_infeasible_hw_never_displaces_feasible(self) -> None:
        tur = get_device_profile("nvidia_turing")
        g = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        rk = regime_key(tur.name, g.op, g.quant_type, 4096, 1, 14336)
        arch = ConstrainedMapElitesArchive()

        e_stat = ArchiveEntry(g, True, "static", 150.0, 0.0, 0.0, 44, 0, 0, 0.0, 1.0, (3, 0, 2), 150.0)
        e_infeas_hw = ArchiveEntry(g, False, "hardware", -1e6, 999.0, 10.0, 128, 8, 128, 1.0, 0.25, (3, 0, 2), 150.0)
        e_feas_hw = ArchiveEntry(g, True, "hardware", 390.0, 290.0, 390.0, 44, 0, 0, 1e-6, 1.0, (3, 0, 2), 150.0)

        self.assertTrue(arch.insert(rk, e_stat))
        self.assertFalse(arch.insert(rk, e_infeas_hw))
        best = arch.best_entry(rk)
        self.assertIsNotNone(best)
        if best is not None:
            self.assertTrue(best.feasible)
            self.assertEqual(best.eval_kind, "static")

        self.assertTrue(arch.insert(rk, e_feas_hw))
        best2 = arch.best_entry(rk)
        self.assertIsNotNone(best2)
        if best2 is not None:
            self.assertTrue(best2.feasible)
            self.assertEqual(best2.eval_kind, "hardware")
            self.assertEqual(best2.fitness, 390.0)

    @unittest.skipUnless(HAS_GLSLC, "glslc required for spec IDs 15-19 compile test")
    def test_production_spec_ids_15_to_19_roundtrip_and_guards(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        base_agx = baseline_genome(agx, "mul_mm_cm1", "q4_0", 4096, 512, 14336)
        base_agx_bk32 = replace(base_agx, bk=32)

        g_spec = replace(
            base_agx_bk32,
            spec_overrides=(
                (SPEC_ID_STREAM_K, 1),
                (SPEC_ID_MM_WIDE_P16, 1),
                (SPEC_ID_AGX_PREFETCH_B, 1),
                (SPEC_ID_AGX_BK32_PINGPONG, 1),
            ),
        )
        self.assertNotEqual(g_spec.genome_id(), base_agx_bk32.genome_id())
        self.assertNotEqual(executable_signature(g_spec, agx), executable_signature(base_agx_bk32, agx))

        spec_pairs, _wg_denoms = _spec_constant_map_for_genome(g_spec, agx)
        smap = dict(spec_pairs)
        self.assertEqual(smap[SPEC_ID_STREAM_K], 1)
        self.assertEqual(smap[SPEC_ID_MM_WIDE_P16], 1)
        self.assertEqual(smap[SPEC_ID_AGX_PREFETCH_B], 1)
        self.assertEqual(smap[SPEC_ID_AGX_BK32_PINGPONG], 1)

        # Ping-pong (ID 19) doubles shmem bank usage on AGX BK=32
        sh_no_pp = compute_exact_shmem_bytes(base_agx_bk32, agx)
        sh_pp = compute_exact_shmem_bytes(
            replace(base_agx_bk32, spec_overrides=((SPEC_ID_AGX_BK32_PINGPONG, 1),)),
            agx,
        )
        self.assertGreater(sh_pp, sh_no_pp)

        # Prefilter rejects spec ID 18 (AGX_PREFETCH_B) on non-coopmat scalar shader or BF16
        intel = get_device_profile("intel_uhd_gen9")
        base_intel = baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 512, 14336)
        pf_bad_op = static_prefilter(
            replace(base_intel, spec_overrides=((SPEC_ID_AGX_PREFETCH_B, 1),)),
            intel,
            m=4096,
            n=512,
            k=14336,
            compile_spirv=False,
        )
        self.assertFalse(pf_bad_op.passed)

        pf_bad_bf16 = static_prefilter(
            replace(base_agx, quant_type="bf16", spec_overrides=((SPEC_ID_AGX_PREFETCH_B, 1),)),
            agx,
            m=4096,
            n=512,
            k=14336,
            compile_spirv=False,
        )
        self.assertFalse(pf_bad_bf16.passed)

        # Prefilter rejects BK32 ping-pong when bk != 32
        pf_bad_bk = static_prefilter(
            replace(base_agx, bk=64, spec_overrides=((SPEC_ID_AGX_BK32_PINGPONG, 1),)),
            agx,
            m=4096,
            n=512,
            k=14336,
            compile_spirv=False,
        )
        self.assertFalse(pf_bad_bk.passed)

        # Runner flags emit --spec-map with explicit IDs
        with tempfile.TemporaryDirectory() as td:
            em = emit_and_compile(g_spec, agx, out_dir=Path(td))
            flags = _runner_flags(g_spec, em)
            self.assertIn("--spec-map", flags)
            idx = flags.index("--spec-map")
            self.assertIn("15=1", flags[idx + 1])
            self.assertIn("19=1", flags[idx + 1])

    def test_baremetal_cpu_seed_dependent_adaptive_and_full_traffic(self) -> None:
        # 1. Seed-dependent pools (no static fixed 6-seed list)
        p0 = bce.generate_candidate_pool("q4_0", isa="avx2", budget=6, seed=0)
        p23 = bce.generate_candidate_pool("q4_0", isa="avx2", budget=6, seed=23)
        self.assertNotEqual([g.genome_id() for g in p0], [g.genome_id() for g in p23])

        # 2. Full A + B + C traffic accounting
        t = bce.compute_cpu_matvec_traffic_bytes("q4_0", 4096, 4096)
        self.assertEqual(t["total_bytes"], t["weight_bytes"] + t["activation_bytes"] + t["output_bytes"])
        self.assertGreater(t["activation_bytes"], 0)
        self.assertGreater(t["output_bytes"], 0)
        self.assertGreater(t["total_bytes"], t["weight_bytes"])

        # 3. Multi-chain accum_chains lowering
        g1 = bce.BaremetalCpuGenome("q4_0", "scalar", rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=128, accum_chains=1)
        g4 = bce.BaremetalCpuGenome("q4_0", "scalar", rows_per_iter=2, k_unroll=2, prefetch_dist=1, simd_width=128, accum_chains=4)
        self.assertNotEqual(g1.genome_id(), g4.genome_id())
        src1 = bce.emit_c_kernel(g1, "k1")
        src4 = bce.emit_c_kernel(g4, "k4")
        self.assertIn("acc0_0", src4)
        self.assertIn("acc0_3", src4)
        self.assertNotEqual(src1, src4)

        # 4. Adaptive evolutionary loop runs live if a C compiler is present
        if not (shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")):
            self.skipTest("No host C compiler available")
        host_isa = bce.detect_host_isa()
        r_a = bce.search_baremetal_cpu_kernels(
            "q4_0", isa=host_isa, m=128, k=512, budget=6, rounds=3, iters_per_sample=4, seed=7
        )
        r_b = bce.search_baremetal_cpu_kernels(
            "q4_0", isa=host_isa, m=128, k=512, budget=6, rounds=3, iters_per_sample=4, seed=19
        )
        self.assertGreater(r_a["adaptive_mutations"], 0)
        self.assertIn("accum_chains", r_a["axis_credits"])
        self.assertGreater(r_a["traffic_bytes"]["total_bytes"], r_a["traffic_bytes"]["weight_bytes"])
        ids_a = [c["genome_id"] for c in r_a["evaluations"]]
        ids_b = [c["genome_id"] for c in r_b["evaluations"]]
        self.assertNotEqual(ids_a, ids_b)


def _spv_insn(opcode: int, *operands: int) -> List[int]:
    return [((1 + len(operands)) << 16) | (opcode & 0xFFFF), *operands]


def _spv_str_words(text: str) -> List[int]:
    raw = text.encode("utf-8") + b"\x00"
    while (len(raw) % 4) != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _build_adversarial_spv(
    *,
    mode: str,
) -> bytes:
    """Construct adversarial SPIR-V 1.3 modules for P0-1b taint and barrier regression tests."""
    words: List[int] = []
    words += _spv_insn(17, 1)  # OpCapability Shader
    words += _spv_insn(11, 1, *_spv_str_words("GLSL.std.450"))
    words += _spv_insn(14, 0, 1)  # Logical GLSL450
    words += _spv_insn(15, 5, 2, *_spv_str_words("main"), 7)  # GLCompute
    words += _spv_insn(16, 2, 17, 1, 1, 1)
    words += _spv_insn(71, 7, 11, 28)  # GlobalInvocationId
    words += _spv_insn(71, 20, 2)  # Block
    words += _spv_insn(71, 23, 34, 0)
    words += _spv_insn(71, 23, 33, 0)  # Binding 0
    words += _spv_insn(71, 24, 34, 0)
    words += _spv_insn(71, 24, 33, 1)  # Binding 1
    words += _spv_insn(71, 25, 34, 0)
    words += _spv_insn(71, 25, 33, 2)  # Binding 2
    words += _spv_insn(19, 3)  # TypeVoid
    words += _spv_insn(33, 4, 3)  # TypeFunction
    words += _spv_insn(21, 5, 32, 0)  # uint
    words += _spv_insn(23, 6, 5, 3)  # uvec3
    words += _spv_insn(32, 8, 1, 6)  # ptr Input uvec3
    words += _spv_insn(22, 19, 32)  # float
    words += _spv_insn(30, 20, 19)  # struct { float }
    words += _spv_insn(32, 21, 12, 20)  # ptr SSBO struct
    words += _spv_insn(32, 22, 12, 19)  # ptr SSBO float
    words += _spv_insn(32, 35, 4, 19)  # ptr Workgroup float
    words += _spv_insn(43, 5, 9, 0)  # uint 0
    words += _spv_insn(43, 19, 36, 0)  # float 0.0
    words += _spv_insn(59, 8, 7, 1)  # Input var
    words += _spv_insn(59, 21, 23, 12)  # SSBO 0
    words += _spv_insn(59, 21, 24, 12)  # SSBO 1
    words += _spv_insn(59, 21, 25, 12)  # SSBO 2
    if mode == "workgroup_no_barrier":
        words += _spv_insn(59, 35, 37, 4)  # Workgroup var (SC=4)
    words += _spv_insn(54, 3, 2, 0, 4)  # OpFunction
    words += _spv_insn(248, 11)  # OpLabel
    words += _spv_insn(65, 22, 26, 23, 9)  # AccessChain A
    words += _spv_insn(61, 19, 27, 26)  # Load A
    words += _spv_insn(65, 22, 28, 24, 9)  # AccessChain B
    words += _spv_insn(61, 19, 29, 28)  # Load B
    words += _spv_insn(65, 22, 32, 25, 9)  # AccessChain D
    if mode == "iadd_const_store":
        # Unused loads, bare OpIAdd %zero %zero, store constant 0.0 to binding 2
        words += _spv_insn(128, 5, 30, 9, 9)  # OpIAdd 0 + 0
        words += _spv_insn(62, 32, 36)  # OpStore D <- 0.0 (not derived from inputs!)
    elif mode == "fmul_const_store":
        # Unused loads, OpFMul on constant 0.0 * 0.0, store constant result to binding 2
        words += _spv_insn(133, 19, 30, 36, 36)  # OpFMul 0.0 * 0.0
        words += _spv_insn(62, 32, 30)  # OpStore D <- const_mul (not derived from inputs!)
    elif mode == "workgroup_no_barrier":
        # Real load->mul->shmem->load->store, but MISSING OpControlBarrier!
        words += _spv_insn(133, 19, 30, 27, 29)  # OpFMul A * B
        words += _spv_insn(62, 37, 30)  # OpStore Workgroup
        words += _spv_insn(61, 19, 31, 37)  # OpLoad Workgroup (no barrier!)
        words += _spv_insn(62, 32, 31)  # OpStore D
    else:
        raise ValueError(f"Unknown mode {mode!r}")
    words += _spv_insn(253)  # OpReturn
    words += _spv_insn(56)  # OpFunctionEnd
    header = [0x07230203, 0x00010300, 0x000D0000, 40, 0]
    return struct.pack(f"<{len(header) + len(words)}I", *(header + words))


class TestGLM54AdversarialAuditRegressions(unittest.TestCase):
    """Direct reproductions of every P0/P1/P2 finding from the GLM 5.4 adversarial audit."""

    def test_p0_1a_missing_candidate_spv_rejected_at_all_four_entry_points(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("apple_m4_kk"))
        gpu_prof, _, _, _ = verify_sealed_profile(sealed)
        cert, valid_bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(valid_bindings.candidate_spv_sha256 or "")

        # 1. admit_evolved_candidate with bindings=None, candidate_spv_bytes=None, and b""
        for bad_bind in (
            None,
            ArtifactBindings(
                spec_id=valid_bindings.spec_id,
                target_profile=valid_bindings.target_profile,
                candidate_spv_sha256=valid_bindings.candidate_spv_sha256,
                candidate_spv_bytes=None,
            ),
            ArtifactBindings(
                spec_id=valid_bindings.spec_id,
                target_profile=valid_bindings.target_profile,
                candidate_spv_sha256=valid_bindings.candidate_spv_sha256,
                candidate_spv_bytes=b"",
            ),
        ):
            v = admit_evolved_candidate(
                candidate_id="cand_no_spv",
                island=gpu_prof.name,
                shape_regime="decode_q4",
                kernel_family="mul_mm_cm1",
                profile=gpu_prof,
                cert=cert,
                trace=trace,
                measured_us=120.0,
                bytes_moved=8.0e6,
                flops=1.0e8,
                baseline_us=140.0,
                compiler_ok=True,
                numerical_pass=True,
                non_regression_pass=True,
                bindings=bad_bind,
            )
            self.assertFalse(v.admitted)
            self.assertIn("missing_candidate_spv_bytes", v.reasons)

        # 2. build_bootstrap_evolution_db rejects record omitting bindings
        db = build_bootstrap_evolution_db(
            sealed,
            measurements=[
                {
                    "candidate_id": "db_no_spv",
                    "island": gpu_prof.name,
                    "shape_regime": "decode_q4",
                    "kernel_family": "mul_mm_cm1",
                    "cert": cert,
                    "trace": trace,
                    "measured_us": 120.0,
                    "bytes_moved": 8.0e6,
                    "flops": 1.0e8,
                    "baseline_us": 140.0,
                    "compiler_ok": True,
                    "numerical_pass": True,
                    "non_regression_pass": True,
                    "bindings": None,
                }
            ],
        )
        self.assertEqual(len(db.retained_candidates()), 0)
        self.assertEqual(len(db.rejected_log), 1)
        self.assertIn("missing_candidate_spv_bytes", db.rejected_log[0].reasons)

        # 3. CLI unified-gate without --candidate-spv fails closed with exit code 1
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prof_p = td_p / "prof.json"
            cert_p = td_p / "cert.json"
            trace_p = td_p / "trace.json"
            prof_p.write_text(json.dumps(sealed), encoding="utf-8")
            cert_p.write_text(json.dumps(cert), encoding="utf-8")
            trace_p.write_text(json.dumps(trace.to_dict()), encoding="utf-8")
            p_cli = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.sandrune.evolve",
                    "unified-gate",
                    "--profile",
                    str(prof_p),
                    "--island",
                    gpu_prof.name,
                    "--cert",
                    str(cert_p),
                    "--trace",
                    str(trace_p),
                    "--measured-us",
                    "120.0",
                    "--bytes-moved",
                    "8000000",
                    "--flops",
                    "100000000",
                    "--baseline-us",
                    "140.0",
                    "--compiler-ok",
                    "--numerical-pass",
                    "--non-regression-pass",
                    "--json",
                ],
                cwd=REPO_ROOT,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p_cli.returncode, 1)
            payload = json.loads(p_cli.stdout)
            self.assertFalse(payload["admitted"])
            self.assertIn("missing_candidate_spv_bytes", payload["reasons"])

        # 4. auto_tune.run_unseen_chip_autotune rejects sweep with candidate_spv_bytes=None or b""
        sd_sealed, sd_prof_records, sd_sweeps = auto_tune.build_steamdeck_rdna2_replay()
        for empty_spv in (None, b""):
            bad_sweep = replace(sd_sweeps[0], candidate_spv_bytes=empty_spv)
            at_receipt, _ = auto_tune.run_unseen_chip_autotune(sd_sealed, sd_prof_records, [bad_sweep])
            self.assertEqual(at_receipt["admitted_candidate_ids"], [])
            self.assertIn("missing_candidate_spv_bytes", at_receipt["evaluations"][0]["rejection_reasons"])

    def test_p0_1b_ssa_load_compute_store_taint_and_unconditional_barrier(self) -> None:
        # 1. Dummy shader: unused loads + OpIAdd 0+0 + constant store 0.0 -> REJECTED
        ok_iadd, r_iadd = validate_matmul_spirv_semantics(
            _build_adversarial_spv(mode="iadd_const_store"),
            op="mul_mm_cm1",
        )
        self.assertFalse(ok_iadd)
        self.assertIn("spv_missing_matmul_compute", r_iadd)

        # 2. Dummy shader: unused loads + OpFMul 0.0*0.0 + constant store -> REJECTED (taint!)
        ok_fmul, r_fmul = validate_matmul_spirv_semantics(
            _build_adversarial_spv(mode="fmul_const_store"),
            op="mul_mm_cm1",
        )
        self.assertFalse(ok_fmul)
        self.assertIn("output_not_derived_from_input_compute", r_fmul)

        # 3. Workgroup variable without OpControlBarrier -> REJECTED UNCONDITIONALLY (even op=None / mul_mat_vecq)
        spv_no_bar = _build_adversarial_spv(mode="workgroup_no_barrier")
        for op_val in (None, "mul_mat_vecq", "mul_mat_vec_fp", "mul_mm_cm1"):
            ok_bar, r_bar = validate_matmul_spirv_semantics(spv_no_bar, op=op_val)
            self.assertFalse(ok_bar, f"Expected missing-barrier rejection for op={op_val!r}")
            self.assertIn("spv_missing_workgroup_barrier", r_bar)

        # 4. Real compiled SandRunes shaders across op families PASS taint + barrier check
        if HAS_GLSLC:
            with tempfile.TemporaryDirectory() as td:
                for dev, op, qt, m, n, k in (
                    ("apple_agx_m1", "mul_mm_cm1", "q4_0", 4096, 512, 14336),
                    ("nvidia_turing", "mul_mmq", "q4_0", 4096, 512, 14336),
                    ("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 512, 14336),
                    ("amd_rdna2", "mul_mat_vecq", "q4_K", 4096, 1, 14336),
                ):
                    prof = get_device_profile(dev)
                    g = baseline_genome(prof, op, qt, m, n, k)
                    em = emit_and_compile(g, prof, out_dir=Path(td))
                    self.assertTrue(em.spirv_valid, f"{dev}/{op}/{qt}: {em.validation_msg}")
                    ok_real, r_real = validate_matmul_spirv_semantics(em.spv_path.read_bytes(), op=op)
                    self.assertTrue(ok_real, f"Real shader rejected ({dev}/{op}/{qt}): {r_real}")

    def test_p0_2_anomaly_over_100_suspends_instead_of_claiming_ceiling_reached(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        sealed = _sealed_from_profile(agx, driver_name="honeykrisp")
        # Low corrupted stream_bw=20.0 GB/s makes baseline achieve >100.5% of roof -> anomaly_over_100
        cfg = FlywheelConfig(
            op="mul_mat_vecq",
            quant_type="q4_0",
            m=4096,
            n=1,
            k=14336,
            baseline_us=500.0,
            measured_stream_bw_gbs=20.0,
            max_generations=3,
            candidates_per_generation=4,
        )
        res = run_flywheel_loop(cfg, sealed_profile=sealed)
        self.assertEqual(res.diagnosis.roof_verdict, "uncalibrated")
        self.assertFalse(res.diagnosis.ceiling_reached)
        self.assertEqual(res.stopped_reason, "roof_calibration_anomaly_over_100")
        self.assertEqual(len(res.generations), 0)

    def test_p0_4a_apple_same_chip_backends_yield_distinct_archive_keys(self) -> None:
        base_m4 = get_reference_probe("apple_m4_kk")
        p_mvk = synthesize_device_profile(replace(base_m4, driver_name="MoltenVK"))
        p_kk = synthesize_device_profile(replace(base_m4, driver_name="KosmicKrisp"))
        p_hk = synthesize_device_profile(replace(base_m4, driver_name="Honeykrisp", coopmat_support=True, coopmat_m=8, coopmat_n=8, coopmat_k=8))

        names = {p_mvk.name, p_kk.name, p_hk.name}
        keys = {
            canonical_export_device_name(p_mvk),
            canonical_export_device_name(p_kk),
            canonical_export_device_name(p_hk),
        }
        self.assertEqual(len(names), 3, f"Apple backend profile names collided: {names}")
        self.assertEqual(len(keys), 3, f"Apple backend canonical export keys collided: {keys}")
        self.assertIn("moltenvk", canonical_export_device_name(p_mvk))
        self.assertIn("kosmickrisp", canonical_export_device_name(p_kk))
        self.assertIn("honeykrisp", canonical_export_device_name(p_hk))

    def test_p0_4b_amd_rdna3_never_collapses_onto_amd_rdna2(self) -> None:
        for dev_name in (
            "AMD Radeon 780M (RADV GFX1103)",
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            "AMD Radeon 890M (RADV GFX1150)",
        ):
            probe = RawProbeData(
                device_name=dev_name,
                vulkan_vendor_id=0x1002,
                driver_name="radv",
                min_subgroup_size=32,
                max_subgroup_size=64,
                warp_size=64,
                max_shmem_bytes=65536,
                coopmat_support=False,
                int_dot_product=True,
                fp16_dot2=True,
                fp16_support=True,
                peak_bw_gbs=96.0,
                peak_fp16_tflops=8.0,
                sm_count=12,
            )
            prof = synthesize_device_profile(probe)
            self.assertNotEqual(
                canonical_export_device_name(prof),
                "amd_rdna2",
                f"RDNA3/3.5 chip {dev_name!r} mis-collapsed onto amd_rdna2!",
            )

        # Steam Deck Van Gogh (RDNA2) still maps to amd_rdna2
        sd_probe = RawProbeData(
            device_name="AMD Radeon Graphics (RADV VANGOGH)",
            vulkan_vendor_id=0x1002,
            driver_name="radv",
            min_subgroup_size=32,
            max_subgroup_size=64,
            warp_size=64,
            max_shmem_bytes=65536,
            coopmat_support=False,
            int_dot_product=True,
            fp16_dot2=True,
            fp16_support=True,
            peak_bw_gbs=88.0,
            peak_fp16_tflops=3.2,
            sm_count=8,
        )
        self.assertEqual(canonical_export_device_name(synthesize_device_profile(sd_probe)), "amd_rdna2")

    @unittest.skipUnless(HAS_GLSLC, "glslc required for P1-1 donor migration test")
    def test_p1_1_post_reset_evolution_consumes_island_donor_inspirations(self) -> None:
        from tools.sandrune.sandrune_evolve import Candidate

        intel = get_device_profile("intel_uhd_gen9")
        sealed = _sealed_from_profile(intel, driver_name="anv")
        gpu_prof, cpu_prof, _, _ = verify_sealed_profile(sealed)

        # Seed a verified donor candidate on the CPU island so reset_island() populates island_donor_inspirations
        db = build_bootstrap_evolution_db(sealed, seed=42)
        donor_g = replace(
            baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 512, 14336),
            k_loop_unroll=0,
            shmem_pad=0,
            origin="seeded_donor",
        )
        donor_cand = Candidate(
            candidate_id="foreign_donor_alpha",
            island=cpu_prof.name,
            shape_regime="mul_mm_scalar_q4_K_4096x512x14336",
            kernel_family="mul_mm_scalar_q4_K_donor",
            metrics={"island_score": 92.0, "aggregate_score": 92.0},
            cert_status="proved",
            event_status="proved",
            compiler_ok=True,
            numerical_pass=True,
            spills=0,
            max_allowed_spills=0,
            non_regression_pass=True,
            diagnostics={"genome": donor_g.to_dict()},
        )
        dec = db.add(donor_cand)
        self.assertTrue(dec.eligible, dec.reasons)

        seen_parent_ids: List[str] = []
        eval_idx = {"n": 0}

        def eval_fn(cand: FlywheelCandidate, _fg: FormalGateResult, diag: CeilingDiagnosis) -> AbbaMeasurement:
            eval_idx["n"] += 1
            if cand.parent_id:
                seen_parent_ids.append(cand.parent_id)
            if eval_idx["n"] == 1:
                return _make_abba_meas(diag, speedup_pct=3.5, ci95_low_pct=2.5, ci95_high_pct=4.5)
            return _make_abba_meas(diag, speedup_pct=0.0, ci95_low_pct=-0.3, ci95_high_pct=0.3)

        with tempfile.TemporaryDirectory() as td:
            cfg = FlywheelConfig(
                op="mul_mm_scalar",
                quant_type="q4_K",
                m=4096,
                n=512,
                k=14336,
                baseline_us=180000.0,
                max_generations=5,
                candidates_per_generation=3,
                stagnation_limit=2,
                max_island_resets=1,
                out_dir=Path(td),
            )
            res = run_flywheel_loop(cfg, evaluator=eval_fn, sealed_profile=sealed, initial_db=db)
            self.assertGreaterEqual(len(res.island_migrations), 1)
            self.assertGreaterEqual(res.donor_migrations_consumed, 1)
            self.assertIn("foreign_donor_alpha", res.island_migrations[0]["consumed_donor_ids"])
            self.assertIn("foreign_donor_alpha", seen_parent_ids)

    def test_p1_2_and_p2_2_vk_runner_rejects_duplicate_spec_map_and_bad_u32(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ required to compile vk_runner.cpp")
        vk_cpp = REPO_ROOT / "tools" / "sandrune" / "evolve" / "vk_runner.cpp"
        with tempfile.TemporaryDirectory() as td:
            bin_p = Path(td) / "vk_runner_test"
            comp = subprocess.run(
                [gxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O1", str(vk_cpp), "-ldl", "-o", str(bin_p)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)

            p_dup_a = subprocess.run([str(bin_p), "--spec-map", "15=1,15=2"], text=True, capture_output=True, check=False)
            self.assertEqual(p_dup_a.returncode, 2)
            self.assertIn("Duplicate constant ID in --spec-map: 15", p_dup_a.stderr)

            p_dup_b = subprocess.run([str(bin_p), "--spec-map-b", "18=0,18=1"], text=True, capture_output=True, check=False)
            self.assertEqual(p_dup_b.returncode, 2)
            self.assertIn("Duplicate constant ID in --spec-map-b: 18", p_dup_b.stderr)

            p_bad = subprocess.run([str(bin_p), "--spec-map", "abc=1"], text=True, capture_output=True, check=False)
            self.assertEqual(p_bad.returncode, 2)
            self.assertIn("Invalid uint32 for --spec-map id: abc", p_bad.stderr)
            self.assertNotIn("\"stoull\"", p_bad.stderr)

            p_empty_mid = subprocess.run([str(bin_p), "--spec-map", "15=1,,16=2"], text=True, capture_output=True, check=False)
            self.assertEqual(p_empty_mid.returncode, 2)
            self.assertIn("Empty token in --spec-map", p_empty_mid.stderr)

            p_empty_trail = subprocess.run([str(bin_p), "--spec-map-b", "15=1,"], text=True, capture_output=True, check=False)
            self.assertEqual(p_empty_trail.returncode, 2)
            self.assertIn("Empty token in --spec-map-b", p_empty_trail.stderr)

    @unittest.skipUnless(HAS_GLSLC, "glslc required for Opus Pass #2 real GLSL attack compilation")
    def test_opus_pass2_spirv_hardening_and_apple_slug_cleanup(self) -> None:
        glslc_bin = find_glslc()
        self.assertIsNotNone(glslc_bin)
        assert_bin = glslc_bin or "glslc"

        def compile_glsl(src: str, td_p: Path, name: str) -> bytes:
            comp_p = td_p / f"{name}.comp"
            spv_p = td_p / f"{name}.spv"
            comp_p.write_text(src, encoding="utf-8")
            cmd = (
                [assert_bin, "-S", "comp", "-V", "--target-env", "vulkan1.2", str(comp_p), "-o", str(spv_p)]
                if Path(assert_bin).name.lower().startswith("glslangvalidator")
                else [assert_bin, "-fshader-stage=compute", "--target-env=vulkan1.2", str(comp_p), "-o", str(spv_p)]
            )
            res = subprocess.run(cmd, text=True, capture_output=True, check=False)
            self.assertEqual(res.returncode, 0, f"{name} compile failed: {res.stderr}")
            return spv_p.read_bytes()

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # Attack 1: overwrite computed output with constant 0.0
            spv_overwrite = compile_glsl(
                "#version 450\n"
                "layout(local_size_x = 64) in;\n"
                "layout(set = 0, binding = 0) readonly buffer A { float a[]; };\n"
                "layout(set = 0, binding = 1) readonly buffer B { float b[]; };\n"
                "layout(set = 0, binding = 2) writeonly buffer D { float d[]; };\n"
                "void main() {\n"
                "    uint g = gl_GlobalInvocationID.x;\n"
                "    d[g] = a[g] * b[g];\n"
                "    d[g] = 0.0;\n"
                "}\n",
                td_p,
                "atk_overwrite_zero",
            )
            ok1, r1 = validate_matmul_spirv_semantics(spv_overwrite, op="mul_mm_scalar")
            self.assertFalse(ok1)
            self.assertIn("spv_constant_output_store", r1)

            # Attack 2: guarded compute in unreachable branch, else constant 0.0
            spv_guarded_else = compile_glsl(
                "#version 450\n"
                "layout(local_size_x = 64) in;\n"
                "layout(push_constant) uniform PC { uint never; } pc;\n"
                "layout(set = 0, binding = 0) readonly buffer A { float a[]; };\n"
                "layout(set = 0, binding = 1) readonly buffer B { float b[]; };\n"
                "layout(set = 0, binding = 2) writeonly buffer D { float d[]; };\n"
                "void main() {\n"
                "    uint g = gl_GlobalInvocationID.x;\n"
                "    if (pc.never == 12345u) { d[g] = a[g] * b[g]; } else { d[g] = 0.0; }\n"
                "}\n",
                td_p,
                "atk_guarded_else_zero",
            )
            ok2, r2 = validate_matmul_spirv_semantics(spv_guarded_else, op="mul_mm_scalar")
            self.assertFalse(ok2)
            self.assertIn("spv_constant_output_store", r2)

            # Attack 3: layout(set = 1, binding = 2) spoofing output SSBO
            spv_wrong_set = compile_glsl(
                "#version 450\n"
                "layout(local_size_x = 64) in;\n"
                "layout(set = 0, binding = 0) readonly buffer A { float a[]; };\n"
                "layout(set = 0, binding = 1) readonly buffer B { float b[]; };\n"
                "layout(set = 1, binding = 2) writeonly buffer D { float d[]; };\n"
                "void main() {\n"
                "    uint g = gl_GlobalInvocationID.x;\n"
                "    d[g] = a[g] * b[g];\n"
                "}\n",
                td_p,
                "atk_wrong_set",
            )
            ok3, r3 = validate_matmul_spirv_semantics(spv_wrong_set, op="mul_mm_scalar")
            self.assertFalse(ok3)
            self.assertTrue(any(r.startswith("spv_missing_expected_bindings:") for r in r3), r3)

            # Attack 4: subgroupBarrier() (scope=3) instead of Workgroup barrier() (scope=2)
            spv_sg_bar = compile_glsl(
                "#version 450\n"
                "#extension GL_KHR_shader_subgroup_basic : require\n"
                "layout(local_size_x = 64) in;\n"
                "layout(set = 0, binding = 0) readonly buffer A { float a[]; };\n"
                "layout(set = 0, binding = 1) readonly buffer B { float b[]; };\n"
                "layout(set = 0, binding = 2) writeonly buffer D { float d[]; };\n"
                "shared float s[64];\n"
                "void main() {\n"
                "    uint g = gl_GlobalInvocationID.x;\n"
                "    uint l = gl_LocalInvocationID.x;\n"
                "    s[l] = a[g] * b[g];\n"
                "    subgroupBarrier();\n"
                "    d[g] = s[63u - l];\n"
                "}\n",
                td_p,
                "atk_subgroup_barrier",
            )
            ok4, r4 = validate_matmul_spirv_semantics(spv_sg_bar, op="mul_mm_scalar")
            self.assertFalse(ok4)
            self.assertIn("spv_missing_workgroup_scope_barrier", r4)

            # Attack 5: guarded barrier inside non-dominating branch before shared-memory read
            spv_guarded_bar = compile_glsl(
                "#version 450\n"
                "layout(local_size_x = 64) in;\n"
                "layout(push_constant) uniform PC { uint never; } pc;\n"
                "layout(set = 0, binding = 0) readonly buffer A { float a[]; };\n"
                "layout(set = 0, binding = 1) readonly buffer B { float b[]; };\n"
                "layout(set = 0, binding = 2) writeonly buffer D { float d[]; };\n"
                "shared float s[64];\n"
                "void main() {\n"
                "    uint g = gl_GlobalInvocationID.x;\n"
                "    uint l = gl_LocalInvocationID.x;\n"
                "    s[l] = a[g] * b[g];\n"
                "    if (pc.never == 12345u) { barrier(); }\n"
                "    d[g] = s[63u - l];\n"
                "}\n",
                td_p,
                "atk_guarded_barrier",
            )
            ok5, r5 = validate_matmul_spirv_semantics(spv_guarded_bar, op="mul_mm_scalar")
            self.assertFalse(ok5)
            self.assertIn("spv_workgroup_barrier_does_not_dominate_read", r5)

        # Cleanup check: Apple M4 (KosmicKrisp) probe overridden to MoltenVK yields clean slug (no stacked suffixes)
        m4_mvk = synthesize_device_profile(replace(get_reference_probe("apple_m4_kk"), driver_name="MoltenVK"))
        self.assertEqual(m4_mvk.name, "unseen_apple_m4_moltenvk")
        self.assertEqual(canonical_export_device_name(m4_mvk), "unseen_apple_m4_moltenvk")


class TestEvolveV21DogfoodRegressions(unittest.TestCase):
    """Regressions for SandRunes-Evolve v2.1 live 6-machine dogfooding fixes (BUG-1..5 & P2-3)."""

    def test_bug1_bug2_vk_runner_robust_buffer_and_hk_timestamp_fallback(self) -> None:
        runner_path = Path(__file__).resolve().parent / "vk_runner.cpp"
        src = runner_path.read_text(encoding="utf-8")
        # BUG-2: explicitly clear robustBufferAccess (f2.features.f[0] = 0) before vkCreateDevice
        idx_get = src.index("vk.vkGetPhysicalDeviceFeatures2(pd, &f2);")
        idx_create = src.index("vk.vkCreateDevice(pd, &dci")
        between = src[idx_get:idx_create]
        self.assertIn("f2.features.f[0] = 0;", between)
        # BUG-1: Honeykrisp bogus-timestamp fallback matching vk_roof_probe.cpp
        self.assertIn("is_implausible_gpu_timestamp", src)
        self.assertIn("wall_us > 150.0 && gpu_us < 0.25 * wall_us", src)
        self.assertIn('"host_wall_clock"', src)
        # Syntax-verify with strict C++17 warnings-as-errors
        gxx = shutil.which("g++")
        if gxx:
            res = subprocess.run(
                [gxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsyntax-only", str(runner_path)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"vk_runner.cpp compile check failed: {res.stderr}")

    def test_bug3_glsl_emitter_mmv_fp_f16_b_compile_and_semantics(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        agx_f16b = replace(agx, prefer_f16_b=True)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for qt in ("q4_K", "q4_0", "q8_0", "q6_K"):
                base = baseline_genome(agx, "mul_mat_vec_fp", qt, 4096, 1, 14336)
                # Default remains f32 when neither genome.extra["b_type"] nor profile.prefer_f16_b is set
                self.assertEqual(mul_mm_b_type(base, agx), "f32")
                _, defs_f32, _, _ = emit_glsl_source(base, agx)
                self.assertIn("B_TYPE=float", defs_f32)
                self.assertNotIn("FLOAT16=1", defs_f32)

                # Explicit genome.extra["b_type"] == "f16"
                g_f16 = replace(base, extra={"b_type": "f16"})
                self.assertEqual(mul_mm_b_type(g_f16, agx), "f16")
                _, defs_f16, _, _ = emit_glsl_source(g_f16, agx)
                self.assertIn("FLOAT16=1", defs_f16)
                self.assertIn("B_TYPE=float16_t", defs_f16)
                self.assertIn("B_TYPEV2=f16vec2", defs_f16)
                self.assertIn("B_TYPEV4=f16vec4", defs_f16)

                # profile.prefer_f16_b == True also selects f16 cleanly
                self.assertEqual(mul_mm_b_type(base, agx_f16b), "f16")
                _, defs_prof_f16, _, _ = emit_glsl_source(base, agx_f16b)
                self.assertEqual(defs_prof_f16, defs_f16)

                # Distinct executable signatures between f32-B and f16-B
                self.assertNotEqual(
                    executable_signature(base, agx),
                    executable_signature(g_f16, agx),
                )

                # Compile via glslc + spirv-val + validate_matmul_spirv_semantics
                em = emit_and_compile(g_f16, profile=agx, out_dir=td_p)
                self.assertTrue(em.spirv_valid, f"F16-B {qt} compile/val failed: {em.validation_msg}")
                sem_ok, sem_reasons = validate_matmul_spirv_semantics(
                    em.spv_path.read_bytes(), op="mul_mat_vec_fp"
                )
                self.assertTrue(sem_ok, f"F16-B {qt} SPIR-V semantics failed: {sem_reasons}")

    def test_bug4_agx_cm1_lut_quants_clamped_bk32(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        lut_quants = ("iq4_xs", "iq4_nl", "mxfp4")
        for qt in lut_quants:
            g_big = baseline_genome(agx, "mul_mm_cm1", qt, 4096, 512, 14336)
            g_med = baseline_genome(agx, "mul_mm_cm1", qt, 4096, 64, 4096)
            self.assertEqual(g_big.bk, 32, f"Expected bk=32 for AGX {qt} large tile")
            self.assertEqual(g_med.bk, 32, f"Expected bk=32 for AGX {qt} medium tile")
        # Non-LUT K-quants and dense quants retain BK=64 on AGX (matching ggml_vk_agx_bk64_safe)
        for qt in ("q2_K", "q3_K", "q4_K", "q8_0", "q4_0", "f16"):
            self.assertEqual(baseline_genome(agx, "mul_mm_cm1", qt, 4096, 512, 14336).bk, 64)
        # Verify AGX iq4_xs baseline compiles & passes SPIR-V semantics
        with tempfile.TemporaryDirectory() as td:
            g_iq4xs = baseline_genome(agx, "mul_mm_cm1", "iq4_xs", 4096, 512, 14336)
            em = emit_and_compile(g_iq4xs, profile=agx, out_dir=Path(td))
            self.assertTrue(em.spirv_valid, f"AGX iq4_xs baseline failed: {em.validation_msg}")
            sem_ok, sem_reasons = validate_matmul_spirv_semantics(em.spv_path.read_bytes(), op="mul_mm_cm1")
            self.assertTrue(sem_ok, f"AGX iq4_xs semantics failed: {sem_reasons}")

    def test_p2_3_apple_canonical_export_name_idempotent_across_drivers(self) -> None:
        base_probe = get_reference_probe("apple_m4_kk")
        for drv in ("", "Apple", "MoltenVK", "KosmicKrisp", "Honeykrisp"):
            prof = synthesize_device_profile(replace(base_probe, driver_name=drv))
            first = canonical_export_device_name(prof)
            second = canonical_export_device_name(replace(prof, name=first))
            third = canonical_export_device_name(replace(prof, name=second))
            self.assertEqual(first, second, f"Double suffix for driver={drv!r}: {first!r} -> {second!r}")
            self.assertEqual(second, third)
            self.assertFalse(first.endswith("_apple_apple"), f"Doubled _apple suffix: {first!r}")

    def test_flywheel_exploration_quota_and_no_early_exhaustion_mmv_fp(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        for qt in ("f16", "q4_K"):
            seen: set[str] = set()
            seen_exec: set[str] = set()
            total_cands = []
            for gen in range(4):
                cands = generate_flywheel_candidates(
                    agx, "mul_mat_vec_fp", qt, 4096, 1, 14336,
                    generation=gen, elites=[], seen_signatures=seen,
                    budget=6, seed=20261216, seen_exec_signatures=seen_exec,
                )
                self.assertEqual(len(cands), 6, f"mul_mat_vec_fp {qt} exhausted early at gen {gen}: got {len(cands)}")
                total_cands.extend(cands)
            self.assertEqual(len(total_cands), 24)
            # Must explore diverse (block_size, num_rows, reduction) triples rather than getting stuck in 1-hop neighborhood
            combos = {(c.genome.block_size, c.genome.num_rows, c.genome.reduction, c.genome.use_hoist) for c in total_cands}
            self.assertGreaterEqual(len(combos), 20, f"Low diversity for mul_mat_vec_fp {qt}: {len(combos)}")
            self.assertTrue(any("Exploratory immigrant" in c.rationale for c in total_cands))

        # NVIDIA Turing mul_mm_cm1 & mul_mat_vecq include >=25% exploratory immigrants alongside structured mutations
        tur = get_device_profile("nvidia_turing")
        for op_name, qt, shape in (
            ("mul_mm_cm1", "q4_K", (4096, 64, 4096)),
            ("mul_mat_vecq", "q5_K", (4096, 1, 14336)),
        ):
            seen_t: set[str] = set()
            seen_exec_t: set[str] = set()
            cands_t = generate_flywheel_candidates(
                tur, op_name, qt, shape[0], shape[1], shape[2],
                generation=1, elites=[], seen_signatures=seen_t,
                budget=8, seed=20261216, seen_exec_signatures=seen_exec_t,
            )
            self.assertEqual(len(cands_t), 8)
            n_imm = sum(1 for c in cands_t if "Exploratory immigrant" in c.rationale)
            self.assertGreaterEqual(n_imm, 2, f"Expected >=25% exploratory immigrants for {op_name}/{qt}, got {n_imm}/8")

    def test_bootstrap_verify_sealed_profile_preserves_prefer_f16_b(self) -> None:
        probe = get_reference_probe("apple_m4_kk")
        sealed_f16 = seal_runtime_profile(probe, prefer_f16_b=True)
        self.assertTrue(sealed_f16["profile"]["prefer_f16_b"])
        gpu_prof, cpu_prof, probe_rt, _ = verify_sealed_profile(sealed_f16)
        self.assertTrue(gpu_prof.prefer_f16_b)
        self.assertFalse(cpu_prof.prefer_f16_b)
        self.assertEqual(probe_rt, probe)
        self.assertTrue(resolve_device_profile(gpu_prof.name).prefer_f16_b)

        # Default seal remains prefer_f16_b=False
        sealed_default = seal_runtime_profile(probe)
        self.assertFalse(sealed_default["profile"]["prefer_f16_b"])
        gpu_def, _, _, _ = verify_sealed_profile(sealed_default)
        self.assertFalse(gpu_def.prefer_f16_b)

        # Fail closed when prefer_f16_b=True is requested without fp16_support
        no_fp16_probe = replace(probe, fp16_support=False)
        with self.assertRaises(ValueError):
            seal_runtime_profile(no_fp16_probe, prefer_f16_b=True)

        # Tampering prefer_f16_b without re-signing fails SHA-256 verification
        tampered = json.loads(json.dumps(sealed_default))
        tampered["profile"]["prefer_f16_b"] = True
        with self.assertRaises(ValueError):
            verify_sealed_profile(tampered)

        # Even if re-signed, prefer_f16_b=True on an fp16_support=False probe must fail closed
        sealed_nofp16 = seal_runtime_profile(no_fp16_probe)
        bad_resigned = json.loads(json.dumps(sealed_nofp16))
        bad_resigned["profile"]["prefer_f16_b"] = True
        body = {k: v for k, v in bad_resigned.items() if k != "profile_sha256"}
        bad_resigned["profile_sha256"] = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        ).hexdigest()
        with self.assertRaises(ValueError):
            verify_sealed_profile(bad_resigned)


    def test_cold_dram_roof_calibrator_vk_runner_and_roof_probe(self) -> None:
        from tools.sandrune import bench_memory_roof as bmr
        from tools.sandrune.evolve.hardware_eval import (
            parse_abba_result_json,
            parse_eval_result_json,
        )

        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ required for strict C++17 compile checks")

        vk_cpp = REPO_ROOT / "tools" / "sandrune" / "evolve" / "vk_runner.cpp"
        roof_cpp = REPO_ROOT / "tools" / "sandrune" / "vk_roof_probe.cpp"

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vk_bin = td_p / "vk_runner_cold_test"
            roof_bin = td_p / "vk_roof_probe_cold_test"

            # 1. Both C++17 probes compile cleanly under -std=c++17 -O2 -Wall -Wextra -Werror -pedantic
            for src_p, out_p in ((vk_cpp, vk_bin), (roof_cpp, roof_bin)):
                comp = subprocess.run(
                    [gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic", str(src_p), "-ldl", "-o", str(out_p)],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(comp.returncode, 0, f"{src_p.name} compile failed: {comp.stderr}")

            # 2. vk_runner --cold-pool-mib argument parsing (reject negative/invalid/huge values)
            for bad_val in ("-1", "abc", "16385"):
                p_bad = subprocess.run(
                    [str(vk_bin), "--cold-pool-mib", bad_val, "--spv", "dummy.spv"],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(p_bad.returncode, 2, f"Expected exit 2 for --cold-pool-mib {bad_val}: {p_bad.stderr}")

            # 3. Live Lavapipe execution of vk_runner --cold-pool-mib 16 (eval + abba + VRAM cap)
            lvp_icd = Path("/usr/share/vulkan/icd.d/lvp_icd.json")
            if HAS_GLSLC and lvp_icd.is_file():
                prof = get_device_profile("cpu_avx2_neon")
                g = baseline_genome(prof, "mul_mat_vec_fp", "q4_0", 256, 1, 512)
                em = emit_and_compile(g, prof, out_dir=td_p / "spv")
                self.assertTrue(em.spirv_valid, em.validation_msg)
                env = {**os.environ, "VK_DRIVER_FILES": str(lvp_icd)}

                base_args = [
                    str(vk_bin),
                    "--op", "mul_mat_vec_fp",
                    "--quant", "q4_0",
                    "--b-type", "f32",
                    "--m", "256", "--n", "1", "--k", "512",
                    "--warmup", "1", "--iters", "4", "--rounds", "2",
                    "--spv", str(em.spv_path),
                    "--wg-denoms", ",".join(str(x) for x in em.wg_denoms),
                    "--spec", ",".join(str(x) for x in em.spec_constants),
                ]

                # 3a. Cold pool 16 MiB in eval mode: cold_pool_slots > 1, parity_ok=True
                r_eval = subprocess.run(
                    [*base_args, "--mode", "eval", "--max-vram-mib", "128", "--cold-pool-mib", "16"],
                    env=env, text=True, capture_output=True, check=False,
                )
                self.assertEqual(r_eval.returncode, 0, r_eval.stderr)
                d_eval = json.loads(r_eval.stdout.strip())
                self.assertTrue(d_eval["parity_ok"])
                self.assertEqual(d_eval["cold_pool_mib"], 16)
                self.assertGreater(d_eval["cold_pool_slots"], 1)
                self.assertEqual(d_eval["cold_pool_visited_slots"], d_eval["cold_pool_slots"])
                self.assertEqual(d_eval["effective_iters"] % d_eval["cold_pool_slots"], 0)
                self.assertGreaterEqual(d_eval["cold_pool_allocated_bytes"], 16 * 1024 * 1024)
                self.assertEqual(d_eval["cold_pool_bytes"], d_eval["cold_pool_slots"] * 73728)
                self.assertTrue(d_eval["cache_assisted"])
                ev_obj = parse_eval_result_json(d_eval, 16.0)
                self.assertEqual(ev_obj.cold_pool_mib, 16)
                self.assertEqual(ev_obj.cold_pool_slots, d_eval["cold_pool_slots"])
                self.assertEqual(ev_obj.cold_pool_bytes, d_eval["cold_pool_bytes"])
                self.assertTrue(ev_obj.cache_assisted)

                # 3b. Legacy single-buffer mode (--cold-pool-mib 0)
                r_zero = subprocess.run(
                    [*base_args, "--mode", "eval", "--max-vram-mib", "128", "--cold-pool-mib", "0"],
                    env=env, text=True, capture_output=True, check=False,
                )
                self.assertEqual(r_zero.returncode, 0, r_zero.stderr)
                d_zero = json.loads(r_zero.stdout.strip())
                self.assertTrue(d_zero["parity_ok"])
                self.assertEqual(d_zero["cold_pool_mib"], 0)
                self.assertEqual(d_zero["cold_pool_slots"], 1)

                # 3c. VRAM safety cap: requesting --cold-pool-mib 128 under --max-vram-mib 24 must cap slots and never OOM
                r_cap = subprocess.run(
                    [*base_args, "--mode", "eval", "--max-vram-mib", "24", "--cold-pool-mib", "128"],
                    env=env, text=True, capture_output=True, check=False,
                )
                self.assertEqual(r_cap.returncode, 0, r_cap.stderr)
                d_cap = json.loads(r_cap.stdout.strip())
                self.assertTrue(d_cap["parity_ok"])
                self.assertGreater(d_cap["cold_pool_slots"], 1)
                self.assertLess(d_cap["vram_peak_mib"], 24.0)

                # 3d. ABBA mode with --cold-pool-mib 16 preserves ab_parity_ok=True and JSON roundtrip
                r_abba = subprocess.run(
                    [
                        *base_args,
                        "--mode", "abba",
                        "--max-vram-mib", "128",
                        "--cold-pool-mib", "16",
                        "--spv-b", str(em.spv_path),
                        "--wg-denoms-b", ",".join(str(x) for x in em.wg_denoms),
                        "--spec-b", ",".join(str(x) for x in em.spec_constants),
                    ],
                    env=env, text=True, capture_output=True, check=False,
                )
                self.assertEqual(r_abba.returncode, 0, r_abba.stderr)
                d_abba = json.loads(r_abba.stdout.strip())
                self.assertTrue(d_abba["ab_parity_ok"])
                self.assertGreater(d_abba["cold_pool_slots"], 1)
                ab_obj = parse_abba_result_json(d_abba, 16.0)
                self.assertEqual(ab_obj.cold_pool_mib, 16)
                self.assertEqual(ab_obj.cold_pool_slots, d_abba["cold_pool_slots"])
                self.assertTrue(ab_obj.cache_assisted)
                self.assertEqual(ab_obj.cold_pool_visited_slots, d_abba["cold_pool_slots"])
                self.assertEqual(ab_obj.cold_pool_allocated_bytes, d_abba["cold_pool_allocated_bytes"])

        # 4. Physical calibration_status classification across bench_memory_roof + flywheel
        self.assertEqual(bmr.classify_calibration_status(98.5, 256 * 1024 * 1024), "valid_dram_bound")
        self.assertEqual(bmr.classify_calibration_status(100.4, 256 * 1024 * 1024), "valid_dram_bound")
        self.assertEqual(bmr.classify_calibration_status(100.6, 256 * 1024 * 1024), "roof_under_calibrated")
        self.assertEqual(bmr.classify_calibration_status(100.1, 16 * 1024 * 1024), "cache_assisted_over_100")
        self.assertEqual(bmr.classify_calibration_status(99.2, 16 * 1024 * 1024), "valid_dram_bound")

        agx = get_device_profile("apple_agx_m1")
        diag_under = diagnose_ceiling_gap(
            agx, "mul_mat_vecq", "q4_0", 4096, 1, 14336, 100.0,
            measured_stream_bw_gbs=100.0, cold_pool_bytes=256 * 1024 * 1024,
        )
        self.assertEqual(diag_under.calibration_status, "uncalibrated_no_independent_roof")
        diag_cache = diagnose_ceiling_gap(
            agx, "mul_mat_vecq", "q4_0", 4096, 1, 14336, 100.0,
            measured_stream_bw_gbs=100.0, cold_pool_bytes=16 * 1024 * 1024,
        )
        self.assertEqual(diag_cache.calibration_status, "uncalibrated_no_independent_roof")
        diag_valid = diagnose_ceiling_gap(
            agx, "mul_mat_vecq", "q4_0", 4096, 1, 14336, 500.0,
            measured_stream_bw_gbs=100.0, cold_pool_bytes=256 * 1024 * 1024,
        )
        self.assertEqual(diag_valid.calibration_status, "uncalibrated_no_independent_roof")
        self.assertIn("pct_empirical_roof", diag_valid.to_dict())
        self.assertIn("pct_spec_bw", diag_valid.to_dict())


if __name__ == "__main__":
    unittest.main()
