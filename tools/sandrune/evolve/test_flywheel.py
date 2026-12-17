"""End-to-end and fail-closed unit tests for the SandRunes-Evolve flywheel."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

from tools.sandrune.verify_spirv import event_verifier
from tools.sandrune.evolve import flywheel, glsl_emitter
from tools.sandrune.evolve.bootstrap import seal_runtime_profile
from tools.sandrune.evolve.device_profiles import DeviceProfile, get_device_profile
from tools.sandrune.evolve.export_patch import select_intel_gen9_winner, select_turing_winner
from tools.sandrune.evolve.kernel_space import KernelGenome, baseline_genome
from tools.sandrune.evolve.map_elites import regime_key
from tools.sandrune.evolve.unified_gate import BootstrapIslandEvolutionDB

REPO_ROOT = Path(__file__).resolve().parents[3]
HAS_GLSLC = glsl_emitter.find_glslc() is not None


def _intel_sealed() -> Tuple[Dict[str, Any], DeviceProfile]:
    prof = get_device_profile("intel_uhd_gen9")
    probe = flywheel.raw_probe_from_device_profile(prof, driver_name="anv")
    return seal_runtime_profile(probe), prof


def _turing_sealed() -> Tuple[Dict[str, Any], DeviceProfile]:
    prof = get_device_profile("nvidia_turing")
    probe = flywheel.raw_probe_from_device_profile(prof, driver_name="nvidia")
    return seal_runtime_profile(probe), prof


def _make_meas(
    diag: flywheel.CeilingDiagnosis,
    *,
    speedup_pct: float = 20.0,
    ok: bool = True,
    a_parity_ok: bool = True,
    b_parity_ok: bool = True,
    ab_parity_ok: bool = True,
    spills: int | None = 0,
    reg_count: int | None = 76,
    shmem_bytes: int = 4096,
    stack_bytes: int | None = 0,
    random_control_speedup_pct: float = 2.0,
    random_control_completed: bool = True,
    random_control_evals: int | None = None,
    random_control_budget: int | None = None,
    random_control_ok: bool | None = None,
    random_control_parity_ok: bool | None = None,
    ci95_low_pct: float | None = None,
    ci95_high_pct: float | None = None,
    omit_ci: bool = False,
    eval_source: str = "unit_test_replay",
) -> flywheel.AbbaMeasurement:
    factor = 1.0 + speedup_pct / 100.0
    cand_us = diag.baseline_us / factor if factor > 0.0 else diag.baseline_us * 1.5
    eff_lo = None if omit_ci else (round(speedup_pct - 0.8, 2) if ci95_low_pct is None else ci95_low_pct)
    eff_hi = None if omit_ci else (round(speedup_pct + 0.8, 2) if ci95_high_pct is None else ci95_high_pct)
    return flywheel.AbbaMeasurement(
        ok=ok,
        baseline_us=diag.baseline_us,
        candidate_us=cand_us,
        a_parity_ok=a_parity_ok,
        b_parity_ok=b_parity_ok,
        ab_parity_ok=ab_parity_ok,
        spills=spills,
        reg_count=reg_count,
        shmem_bytes=shmem_bytes,
        stack_bytes=stack_bytes,
        nmse=1e-6,
        max_abs=1e-4,
        gflops=diag.flops / (cand_us * 1e3),
        ci95_low_pct=eff_lo,
        ci95_high_pct=eff_hi,
        random_control_speedup_pct=random_control_speedup_pct,
        random_control_completed=random_control_completed,
        random_control_evals=random_control_evals,
        random_control_budget=random_control_budget,
        random_control_ok=random_control_ok,
        random_control_parity_ok=random_control_parity_ok,
        eval_source=eval_source,
    )


def _reject_json_constant(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON token: {tok!r}")


class TestFlywheelController(unittest.TestCase):
    @unittest.skipUnless(HAS_GLSLC, "glslc/glslangValidator required for SPIR-V compilation")
    def test_intel_gen9_closed_loop_and_patch_export(self) -> None:
        sealed, _ = _intel_sealed()
        eval_calls: List[str] = []

        def evaluator(
            cand: flywheel.FlywheelCandidate,
            fg: flywheel.FormalGateResult,
            diag: flywheel.CeilingDiagnosis,
        ) -> flywheel.AbbaMeasurement:
            eval_calls.append(cand.candidate_id)
            self.assertTrue(fg.passed)
            self.assertIsNotNone(fg.emitted)
            self.assertTrue(fg.emitted.spirv_valid)  # type: ignore[union-attr]
            self.assertEqual(fg.cert_status, "proved")
            self.assertEqual(fg.event_status, "proved")
            spd = 22.0 if (cand.axis == "glsl_variant" and cand.genome.k_loop_unroll == 0) else 14.0
            shmem_b = fg.prefilter.shmem_bytes if fg.prefilter is not None else 4096
            return _make_meas(diag, speedup_pct=spd, reg_count=84, shmem_bytes=shmem_b)

        with tempfile.TemporaryDirectory() as td:
            spv_dir = Path(td) / "spv"
            patch_p = Path(td) / "intel_gen9_flywheel.patch"
            cfg = flywheel.FlywheelConfig(
                op="mul_mm_scalar",
                quant_type="q4_K",
                m=4096,
                n=64,
                k=4096,
                baseline_us=18000.0,
                max_generations=2,
                candidates_per_generation=4,
                stagnation_limit=2,
                target_sol_ratio=0.95,
                min_speedup_pct=5.0,
                out_dir=spv_dir,
                export_patch_path=patch_p,
                measured_stream_bw_gbs=38.0,
                native_roof_bw_gbs=41.0,
            )
            res = flywheel.run_flywheel_loop(cfg, evaluator=evaluator, sealed_profile=sealed)

            self.assertGreaterEqual(len(eval_calls), 1)
            self.assertGreaterEqual(res.db_admitted_count, 1)
            self.assertGreaterEqual(len(res.archive.regimes), 1)
            self.assertIsNotNone(res.best_outcome)
            self.assertGreaterEqual(res.best_speedup_pct, 20.0)
            self.assertTrue(res.git_apply_check_ok)
            self.assertTrue(patch_p.is_file())
            self.assertIsNotNone(res.exported_patch_sha256)
            self.assertEqual(len(res.exported_patch_sha256 or ""), 64)

            chk = subprocess.run(
                ["git", "apply", "--check", str(patch_p)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(chk.returncode, 0, msg=chk.stderr)

            # Verify DB and JSON round-trip integrity
            db_dict = res.db.to_dict()
            db_rt = BootstrapIslandEvolutionDB.from_dict(db_dict)
            self.assertEqual(len(db_rt.retained_candidates()), res.db_admitted_count)
            self.assertEqual(len(db_rt.rejected_log), len(res.db.rejected_log))

            json_text = res.to_json()
            self.assertTrue(json_text.isascii())
            parsed = json.loads(json_text, parse_constant=_reject_json_constant)
            self.assertEqual(parsed["db_admitted_count"], res.db_admitted_count)

    @unittest.skipUnless(HAS_GLSLC, "glslc/glslangValidator required for SPIR-V compilation")
    def test_nvidia_turing_closed_loop_and_patch_export(self) -> None:
        sealed, _ = _turing_sealed()

        def evaluator(
            cand: flywheel.FlywheelCandidate,
            fg: flywheel.FormalGateResult,
            diag: flywheel.CeilingDiagnosis,
        ) -> flywheel.AbbaMeasurement:
            self.assertTrue(fg.passed)
            self.assertEqual(fg.cert_status, "proved")
            self.assertEqual(fg.event_status, "proved")
            spd = 19.0 if (cand.axis == "glsl_variant" and cand.genome.k_unroll == 1) else 12.0
            regs = 64 if cand.genome.k_unroll == 1 else 72
            return _make_meas(diag, speedup_pct=spd, reg_count=regs, shmem_bytes=512)

        with tempfile.TemporaryDirectory() as td:
            spv_dir = Path(td) / "spv"
            patch_p = Path(td) / "turing_flywheel.patch"
            cfg = flywheel.FlywheelConfig(
                op="mul_mat_vecq",
                quant_type="q8_0",
                m=4096,
                n=1,
                k=14336,
                baseline_us=1500.0,
                max_generations=2,
                candidates_per_generation=4,
                stagnation_limit=2,
                target_sol_ratio=0.95,
                min_speedup_pct=5.0,
                out_dir=spv_dir,
                export_patch_path=patch_p,
                measured_stream_bw_gbs=230.0,
                native_roof_bw_gbs=240.0,
            )
            res = flywheel.run_flywheel_loop(cfg, evaluator=evaluator, sealed_profile=sealed)

            self.assertGreaterEqual(res.db_admitted_count, 1)
            winner = select_turing_winner(res.archive, "mul_mat_vecq", "q8_0", 4096, 1, 14336, min_speedup_pct=5.0, require_hardware=False)
            self.assertIsNotNone(winner)
            self.assertIsNone(select_turing_winner(res.archive, "mul_mat_vecq", "q8_0", 4096, 1, 14336, min_speedup_pct=5.0, require_hardware=True))
            self.assertTrue(res.git_apply_check_ok)
            self.assertTrue(patch_p.is_file())
            self.assertEqual(len(res.exported_patch_sha256 or ""), 64)

            chk = subprocess.run(
                ["git", "apply", "--check", str(patch_p)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(chk.returncode, 0, msg=chk.stderr)

    def test_separate_ceiling_denominators_non_conflated(self) -> None:
        prof = get_device_profile("intel_uhd_gen9")

        diag_unmeas = flywheel.diagnose_ceiling_gap(
            prof, "mul_mm_scalar", "q4_K", 4096, 64, 4096, 18000.0
        )
        self.assertIsNone(diag_unmeas.measured_stream_bw_gbs)
        self.assertIsNone(diag_unmeas.achieved_vs_measured_stream_bw_pct)
        self.assertIsNone(diag_unmeas.native_roof_bw_gbs)
        self.assertIsNone(diag_unmeas.achieved_vs_native_roof_bw_pct)
        self.assertEqual(diag_unmeas.sol_denominator_basis, "device_spec_roofline")
        self.assertEqual(diag_unmeas.spec_bw_gbs, prof.peak_bw_gbs)

        diag_all = flywheel.diagnose_ceiling_gap(
            prof,
            "mul_mm_scalar",
            "q4_K",
            4096,
            64,
            4096,
            18000.0,
            measured_stream_bw_gbs=38.0,
            native_roof_bw_gbs=41.0,
        )
        self.assertEqual(diag_all.spec_bw_gbs, 45.0)
        self.assertEqual(diag_all.measured_stream_bw_gbs, 38.0)
        self.assertEqual(diag_all.native_roof_bw_gbs, 41.0)
        self.assertAlmostEqual(
            diag_all.achieved_vs_spec_bw_pct,
            (diag_all.achieved_bw_gbs / 45.0) * 100.0,
            places=6,
        )
        self.assertAlmostEqual(
            diag_all.achieved_vs_measured_stream_bw_pct or 0.0,
            (diag_all.achieved_bw_gbs / 38.0) * 100.0,
            places=6,
        )
        self.assertAlmostEqual(
            diag_all.achieved_vs_native_roof_bw_pct or 0.0,
            (diag_all.achieved_bw_gbs / 41.0) * 100.0,
            places=6,
        )
        self.assertNotAlmostEqual(
            diag_all.achieved_vs_spec_bw_pct,
            diag_all.achieved_vs_measured_stream_bw_pct or 0.0,
            places=3,
        )
        self.assertNotAlmostEqual(
            diag_all.achieved_vs_measured_stream_bw_pct or 0.0,
            diag_all.achieved_vs_native_roof_bw_pct or 0.0,
            places=3,
        )

    @unittest.skipUnless(HAS_GLSLC, "glslc/glslangValidator required for SPIR-V compilation")
    def test_pre_eval_formal_gate_rejections_block_evaluator(self) -> None:
        sealed, prof = _intel_sealed()
        cfg = flywheel.FlywheelConfig(
            op="mul_mm_scalar",
            quant_type="q4_K",
            m=4096,
            n=64,
            k=4096,
            baseline_us=18000.0,
            max_generations=1,
            candidates_per_generation=1,
        )
        diag = flywheel.diagnose_ceiling_gap(prof, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k, cfg.baseline_us)
        base_g = baseline_genome(prof, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k)
        valid_cand = flywheel.FlywheelCandidate(
            candidate_id="valid_gen9_32x32",
            axis="glsl_variant",
            genome=replace(
                base_g,
                block_size=256,
                warp_size=32,
                bm=128,
                bn=64,
                bk=64,
                wm=32,
                wn=32,
                wmiter=1,
                tm=4,
                tn=2,
                k_loop_unroll=0,
                origin="seeded",
            ),
        )

        eval_calls = 0

        def never_called(*_args: Any, **_kwargs: Any) -> flywheel.AbbaMeasurement:
            nonlocal eval_calls
            eval_calls += 1
            raise AssertionError("Evaluator must not run when formal gate rejects")

        def run_single(
            cand: flywheel.FlywheelCandidate,
            *,
            out_dir: Path,
            cert_builder: Any = None,
            trace_builder: Any = None,
        ) -> flywheel.CandidateOutcome:
            db = flywheel.build_bootstrap_evolution_db(sealed, seed=cfg.seed)
            arch = flywheel.ConstrainedMapElitesArchive()
            rep, _, _, _ = flywheel.run_flywheel_generation(
                generation=0,
                candidates=[cand],
                profile=prof,
                db=db,
                archive=arch,
                diagnosis=diag,
                config=cfg,
                base_genome=base_g,
                evaluator=never_called,
                cert_builder=cert_builder,
                trace_builder=trace_builder,
                out_dir=out_dir,
            )
            self.assertEqual(rep.evaluated_count, 0)
            self.assertEqual(rep.formal_rejected_count, 1)
            self.assertEqual(rep.admitted_count, 0)
            self.assertEqual(len(db.retained_candidates()), 0)
            self.assertGreaterEqual(len(db.rejected_log), 1)
            return rep.outcomes[0]

        with tempfile.TemporaryDirectory() as td:
            spv_dir = Path(td) / "spv"

            # 1. Unobservable mutation (identical to baseline genome with empty env)
            noop_cand = flywheel.FlywheelCandidate(
                candidate_id="noop_identical",
                axis="glsl_variant",
                genome=replace(base_g, origin="mutated_copy"),
            )
            out_noop = run_single(noop_cand, out_dir=spv_dir)
            self.assertIn("unobservable_mutation:identical_to_baseline", out_noop.reasons)

            # 2. Invalid Stage 1 / Stage 2 genomes
            uvec4_cand = flywheel.FlywheelCandidate(
                candidate_id="retired_uvec4",
                axis="glsl_variant",
                genome=replace(base_g, use_uvec4_q4k_a=1),
            )
            out_uvec4 = run_single(uvec4_cand, out_dir=spv_dir)
            self.assertTrue(any(r.startswith("static_prefilter_failed:stage1_invariants") for r in out_uvec4.reasons))

            shmem_cand = flywheel.FlywheelCandidate(
                candidate_id="shmem_overflow",
                axis="glsl_variant",
                genome=replace(base_g, bm=256, bn=256, bk=64, wm=64, wn=128, wmiter=2, tm=2, tn=2),
            )
            out_shmem = run_single(shmem_cand, out_dir=spv_dir)
            self.assertTrue(any(r.startswith("static_prefilter_failed:stage2_shmem") for r in out_shmem.reasons))

            # 3. host_guarded certificate must fail closed
            def host_guarded_cert_builder(g: KernelGenome, p: DeviceProfile, cb: bytes, bb: bytes):
                c, b, ep = flywheel.build_candidate_proof_cert(g, p, cb, bb)
                c["status"] = "host_guarded"
                c["witnesses"]["host_guards"] = ["needs_runtime_guard"]
                return c, b, ep

            out_hg = run_single(valid_cand, out_dir=spv_dir, cert_builder=host_guarded_cert_builder)
            self.assertIsNotNone(out_hg.formal_gate.prefilter)
            self.assertTrue(out_hg.formal_gate.prefilter.passed)  # type: ignore[union-attr]
            self.assertTrue(any("cert_status_not_proved" in r or "cert_rejected" in r for r in out_hg.reasons))

            # 4. Tampered candidate_spv_sha256 in certificate
            def tampered_sha_cert_builder(g: KernelGenome, p: DeviceProfile, cb: bytes, bb: bytes):
                c, b, ep = flywheel.build_candidate_proof_cert(g, p, cb, bb)
                old_sha = b.candidate_spv_sha256
                bad_sha = ("0" if old_sha[0] != "0" else "1") + old_sha[1:]
                c["artifacts"]["candidate_spv_sha256"] = bad_sha
                return c, b, ep

            out_tamper = run_single(valid_cand, out_dir=spv_dir, cert_builder=tampered_sha_cert_builder)
            self.assertIsNotNone(out_tamper.formal_gate.prefilter)
            self.assertTrue(out_tamper.formal_gate.prefilter.passed)  # type: ignore[union-attr]
            self.assertTrue(any("cert_rejected" in r for r in out_tamper.reasons))

            # 5. Racy KernelTrace (unsynchronized shared-memory WAR/RAW without barrier)
            def racy_trace_builder(g: KernelGenome, p: DeviceProfile, sha: str, shmem_b: int):
                tr = flywheel.build_candidate_event_trace(
                    g, p, sha, shmem_bytes=shmem_b, m=cfg.m, n=cfg.n, k=cfg.k
                )
                tr.events = [
                    replace(
                        ev,
                        barrier_phase=0,
                        lane_id=1 if (ev.space == "shared" and ev.op == "load") else ev.lane_id,
                    )
                    for ev in tr.events
                    if isinstance(ev, event_verifier.MemoryEvent)
                ]
                return tr

            out_racy = run_single(valid_cand, out_dir=spv_dir, trace_builder=racy_trace_builder)
            self.assertIsNotNone(out_racy.formal_gate.prefilter)
            self.assertTrue(out_racy.formal_gate.prefilter.passed)  # type: ignore[union-attr]
            self.assertTrue(any("event_not_proved" in r for r in out_racy.reasons))

            # 6. Missing compiler fails closed without falling back or calling evaluator
            fresh_dir = Path(td) / "no_compiler_spv"
            with mock.patch("tools.sandrune.evolve.glsl_emitter.find_glslc", return_value=None):
                out_nocc = run_single(valid_cand, out_dir=fresh_dir)
            self.assertIsNotNone(out_nocc.formal_gate.prefilter)
            self.assertTrue(out_nocc.formal_gate.prefilter.passed)  # type: ignore[union-attr]
            self.assertFalse(out_nocc.formal_gate.passed)
            self.assertTrue(
                any(
                    r.startswith(("spirv_compile_exception", "baseline_spirv_failed", "candidate_spirv_failed"))
                    for r in out_nocc.reasons
                )
            )

        self.assertEqual(eval_calls, 0)

    @unittest.skipUnless(HAS_GLSLC, "glslc/glslangValidator required for SPIR-V compilation")
    def test_post_eval_and_e2e_kill_gate_rejections(self) -> None:
        sealed, prof = _intel_sealed()
        cfg = flywheel.FlywheelConfig(
            op="mul_mm_scalar",
            quant_type="q4_K",
            m=4096,
            n=64,
            k=4096,
            baseline_us=18000.0,
            max_generations=1,
            candidates_per_generation=1,
            min_speedup_pct=5.0,
        )
        diag = flywheel.diagnose_ceiling_gap(prof, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k, cfg.baseline_us)
        base_g = baseline_genome(prof, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k)
        valid_cand = flywheel.FlywheelCandidate(
            candidate_id="valid_gen9_32x32",
            axis="glsl_variant",
            genome=replace(
                base_g,
                block_size=256,
                warp_size=32,
                bm=128,
                bn=64,
                bk=64,
                wm=32,
                wn=32,
                wmiter=1,
                tm=4,
                tn=2,
                k_loop_unroll=0,
                origin="seeded",
            ),
        )

        bad_cases = [
            ("unknown_spill_counter", _make_meas(diag, spills=None, reg_count=80)),
            ("unknown_reg_counter", _make_meas(diag, spills=0, reg_count=None)),
            ("spill", _make_meas(diag, spills=1, reg_count=140)),
            ("parity_failed", _make_meas(diag, ab_parity_ok=False)),
            ("non_regression", _make_meas(diag, speedup_pct=-12.0)),
            ("speedup_below_threshold", _make_meas(diag, speedup_pct=2.0, random_control_speedup_pct=0.0)),
            ("did_not_beat_random_control", _make_meas(diag, speedup_pct=10.0, random_control_speedup_pct=15.0)),
        ]

        with tempfile.TemporaryDirectory() as td:
            spv_dir = Path(td) / "spv"
            for expected_substr, bad_meas in bad_cases:
                with self.subTest(case=expected_substr):
                    db = flywheel.build_bootstrap_evolution_db(sealed, seed=cfg.seed)
                    arch = flywheel.ConstrainedMapElitesArchive()
                    rep, _, _, _ = flywheel.run_flywheel_generation(
                        generation=0,
                        candidates=[valid_cand],
                        profile=prof,
                        db=db,
                        archive=arch,
                        diagnosis=diag,
                        config=cfg,
                        base_genome=base_g,
                        evaluator=lambda *_a, m=bad_meas: m,
                        out_dir=spv_dir,
                    )
                    self.assertEqual(rep.evaluated_count, 1)
                    self.assertEqual(rep.admitted_count, 0)
                    self.assertEqual(len(db.retained_candidates()), 0)
                    self.assertGreaterEqual(len(db.rejected_log), 1)
                    self.assertTrue(
                        any(expected_substr in r for r in rep.outcomes[0].reasons),
                        msg=f"Expected {expected_substr!r} in {rep.outcomes[0].reasons}",
                    )

            # E2E kill-gate feedback marks winner failed -> patch export blocked cleanly
            patch_p = Path(td) / "blocked.patch"

            def kill_eval(archive: flywheel.ConstrainedMapElitesArchive) -> List[Dict[str, Any]]:
                rkey = regime_key("intel_uhd_gen9", cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k)
                winner = archive.best_entry(rkey, feasible_only=True)
                self.assertIsNotNone(winner)
                return [
                    {
                        "regime": rkey,
                        "genome_id": winner.genome.genome_id(),  # type: ignore[union-attr]
                        "passed": False,
                        "e2e_abba_speedup_pct": -4.2,
                        "stock_us": 18000.0,
                        "patched_us": 18756.0,
                        "reason": "E2E regression on full model",
                    }
                ]

            cfg_kg = replace(cfg, max_generations=1, candidates_per_generation=4, export_patch_path=patch_p)
            res_kg = flywheel.run_flywheel_loop(
                cfg_kg,
                evaluator=flywheel._deterministic_self_test_evaluator,
                sealed_profile=sealed,
                e2e_kill_gate_evaluator=kill_eval,
            )
            self.assertGreaterEqual(res_kg.db_admitted_count, 1)
            self.assertEqual(res_kg.e2e_kill_gate_updated, 1)
            self.assertIsNone(res_kg.exported_patch_path)
            self.assertIsNone(res_kg.exported_patch_sha256)
            self.assertIsNone(res_kg.git_apply_check_ok)
            self.assertFalse(patch_p.exists())
            self.assertIsNone(select_intel_gen9_winner(res_kg.archive, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k))

            # Also verify E2E kill-gate blocks NVIDIA Turing export
            t_sealed, _ = _turing_sealed()
            patch_nv = Path(td) / "blocked_nv.patch"

            def kill_eval_nv(archive: flywheel.ConstrainedMapElitesArchive) -> List[Dict[str, Any]]:
                rkey = regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
                winner = archive.best_entry(rkey, feasible_only=True)
                self.assertIsNotNone(winner)
                return [
                    {
                        "regime": rkey,
                        "genome_id": winner.genome.genome_id(),  # type: ignore[union-attr]
                        "passed": False,
                        "e2e_abba_speedup_pct": -1.5,
                    }
                ]

            cfg_nv = flywheel.FlywheelConfig(
                op="mul_mat_vecq",
                quant_type="q8_0",
                m=4096,
                n=1,
                k=14336,
                baseline_us=1500.0,
                max_generations=1,
                candidates_per_generation=4,
                export_patch_path=patch_nv,
                out_dir=spv_dir,
            )
            res_nv = flywheel.run_flywheel_loop(
                cfg_nv,
                evaluator=lambda c, f, d: _make_meas(d, speedup_pct=18.0, reg_count=64, shmem_bytes=512),
                sealed_profile=t_sealed,
                e2e_kill_gate_evaluator=kill_eval_nv,
            )
            self.assertEqual(res_nv.e2e_kill_gate_updated, 1)
            self.assertIsNone(res_nv.exported_patch_path)
            self.assertIsNone(select_turing_winner(res_nv.archive, "mul_mat_vecq", "q8_0", 4096, 1, 14336))

    @unittest.skipUnless(HAS_GLSLC, "glslc/glslangValidator required for SPIR-V compilation")
    def test_stop_criteria(self) -> None:
        sealed, _ = _intel_sealed()

        # 1. Meeting the search target needs no further evaluations.
        calls = 0

        def counting_eval(c: flywheel.FlywheelCandidate, f: flywheel.FormalGateResult, d: flywheel.CeilingDiagnosis):
            nonlocal calls
            calls += 1
            return _make_meas(d, speedup_pct=20.0)

        cfg_fast = flywheel.FlywheelConfig(
            op="mul_mm_scalar",
            quant_type="q4_K",
            m=4096,
            n=64,
            k=4096,
            baseline_us=2800.0,
            target_sol_ratio=0.90,
            max_generations=3,
            candidates_per_generation=4,
        )
        res_fast = flywheel.run_flywheel_loop(cfg_fast, evaluator=counting_eval, sealed_profile=sealed)
        self.assertEqual(res_fast.stopped_reason, "baseline_search_target_reached")
        self.assertFalse(res_fast.diagnosis.ceiling_proven)
        self.assertEqual(res_fast.diagnosis.roof_verdict, "uncalibrated")
        self.assertEqual(len(res_fast.generations), 0)
        self.assertEqual(calls, 0)

        # 1b. anomaly_over_100 (>100.5% roof ratio) suspends cleanly, NEVER claims ceiling_already_reached
        cfg_anom = flywheel.FlywheelConfig(
            op="mul_mm_scalar",
            quant_type="q4_K",
            m=4096,
            n=64,
            k=4096,
            baseline_us=10.0,
            target_sol_ratio=0.90,
            max_generations=3,
            candidates_per_generation=4,
        )
        res_anom = flywheel.run_flywheel_loop(cfg_anom, evaluator=counting_eval, sealed_profile=sealed)
        self.assertEqual(res_anom.stopped_reason, "roof_calibration_anomaly_over_100")
        self.assertFalse(res_anom.diagnosis.ceiling_reached)
        self.assertEqual(len(res_anom.generations), 0)
        self.assertEqual(calls, 0)

        # 2. A search target alone cannot certify hardware saturation.
        with tempfile.TemporaryDirectory() as td:
            spv_dir = Path(td) / "spv"
            cfg_ceil = flywheel.FlywheelConfig(
                op="mul_mm_scalar",
                quant_type="q4_K",
                m=4096,
                n=64,
                k=4096,
                baseline_us=18000.0,
                target_sol_ratio=0.16,
                max_generations=4,
                candidates_per_generation=2,
                out_dir=spv_dir,
            )
            res_ceil = flywheel.run_flywheel_loop(
                cfg_ceil,
                evaluator=flywheel._deterministic_self_test_evaluator,
                sealed_profile=sealed,
            )
            self.assertEqual(res_ceil.stopped_reason, "search_target_reached")
            self.assertEqual(len(res_ceil.generations), 1)
            self.assertGreaterEqual(res_ceil.best_sol_ratio, 0.16)

            # 3. stagnation_early_abort -> stops cleanly at stagnation_limit
            cfg_stag = flywheel.FlywheelConfig(
                op="mul_mm_scalar",
                quant_type="q4_K",
                m=4096,
                n=64,
                k=4096,
                baseline_us=18000.0,
                target_sol_ratio=0.95,
                min_speedup_pct=5.0,
                max_generations=5,
                candidates_per_generation=2,
                stagnation_limit=2,
                out_dir=spv_dir,
            )
            res_stag = flywheel.run_flywheel_loop(
                cfg_stag,
                evaluator=lambda c, f, d: _make_meas(d, speedup_pct=1.0, reg_count=84),
                sealed_profile=sealed,
            )
            self.assertEqual(res_stag.stopped_reason, "stagnation_early_abort")
            self.assertEqual(len(res_stag.generations), 2)
            self.assertEqual(res_stag.db_admitted_count, 0)

    def test_strict_numeric_bool_validation_and_cli_subprocess(self) -> None:
        prof = get_device_profile("intel_uhd_gen9")

        # FlywheelConfig strict checks
        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                flywheel.FlywheelConfig(op="mul_mm_scalar", quant_type="q4_K", m=4096, n=64, k=4096, baseline_us=bad_num)
            with self.assertRaises(ValueError):
                flywheel.diagnose_ceiling_gap(prof, "mul_mm_scalar", "q4_K", 4096, 64, 4096, 18000.0, measured_stream_bw_gbs=bad_num)

        with self.assertRaises(ValueError):
            flywheel.FlywheelConfig(op="mul_mm_scalar", quant_type="q4_K", m=True, n=64, k=4096, baseline_us=18000.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            flywheel.FlywheelConfig(op="mul_mm_scalar", quant_type="q4_K", m=4096, n=64, k=4096, baseline_us=False)  # type: ignore[arg-type]

        bad_meas = flywheel.AbbaMeasurement(
            ok=True,
            baseline_us=18000.0,
            candidate_us=15000.0,
            a_parity_ok=True,
            b_parity_ok=True,
            ab_parity_ok=True,
            spills=True,  # type: ignore[arg-type]
            reg_count=80,
            shmem_bytes=4096,
        )
        with self.assertRaises(ValueError):
            flywheel.validate_abba_measurement(bad_meas)

        bad_nan_meas = replace(bad_meas, spills=0, nmse=float("nan"))
        with self.assertRaises(ValueError):
            flywheel.validate_abba_measurement(bad_nan_meas)

        if HAS_GLSLC:
            proc = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.evolve.flywheel", "--self-test", "--json"],
                cwd=str(REPO_ROOT),
                env=dict(os.environ),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(proc.stdout.isascii())
            payload = json.loads(proc.stdout, parse_constant=_reject_json_constant)
            self.assertGreaterEqual(payload["db_admitted_count"], 1)
            self.assertTrue(payload["git_apply_check_ok"])
            self.assertEqual(len(payload["exported_patch_sha256"]), 64)

    def test_p1_p2_astra_flywheel_regressions(self) -> None:
        from tools.sandrune.evolve import hardware_eval
        from tools.sandrune.evolve.bootstrap import get_reference_probe
        from tools.sandrune.evolve.device_profiles import resolve_device_profile
        from tools.sandrune.verify_spirv import cert_checker

        sealed_i, _ = _intel_sealed()
        _, prof_i, _, _ = flywheel.bootstrap_target_profile(sealed_profile=sealed_i)

        # P2-2: Strict FlywheelConfig validation for max_vram_mib and use_glslc_opt
        for bad_vram in (float("nan"), float("inf"), float("-inf"), True, False, 0.0, -10.0):
            with self.assertRaises(ValueError):
                flywheel.FlywheelConfig(
                    op="mul_mm_scalar", quant_type="q4_K", m=4096, n=64, k=4096,
                    baseline_us=18000.0, max_vram_mib=bad_vram,  # type: ignore[arg-type]
                )
        for bad_opt in ("false", "true", 1, 0):
            with self.assertRaises(ValueError):
                flywheel.FlywheelConfig(
                    op="mul_mm_scalar", quant_type="q4_K", m=4096, n=64, k=4096,
                    baseline_us=18000.0, use_glslc_opt=bad_opt,  # type: ignore[arg-type]
                )
        cfg_ok = flywheel.FlywheelConfig(
            op="mul_mm_scalar", quant_type="q4_K", m=4096, n=64, k=4096,
            baseline_us=18000.0, max_vram_mib=140.0, use_glslc_opt=True,
        )
        self.assertEqual(cfg_ok.max_vram_mib, 140.0)
        self.assertIs(cfg_ok.use_glslc_opt, True)

        # P1-1: Remote evaluation resolves bootstrapped unseen_* profiles without KeyError
        adreno_sealed = seal_runtime_profile(get_reference_probe("adreno830"))
        _, adreno_prof, _, _ = flywheel.bootstrap_target_profile(sealed_profile=adreno_sealed)
        self.assertTrue(adreno_prof.name.startswith("unseen_"))
        self.assertEqual(resolve_device_profile(adreno_prof.name).name, adreno_prof.name)
        adreno_base = baseline_genome(adreno_prof, "mul_mm_scalar", "q4_K", 1024, 32, 1024)
        adreno_cand = replace(adreno_base, k_loop_unroll=0, origin="seeded")
        fake_em = glsl_emitter.EmittedShader(
            genome_id=adreno_cand.genome_id(),
            spv_path=Path("/tmp/fake_unseen.spv"),
            glsl_path=Path("/tmp/fake_unseen.comp"),
            spec_constants=[128, 32, 32, 32, 16, 16, 1, 2, 2, 1, 64, 1, 12],
            workgroup_size=(128, 1, 1),
            wg_denoms=(32, 32, 1),
            target_env="vulkan1.2",
            glslc_opt=True,
            spirv_valid=True,
            validation_msg="ok",
            stats=None,
            spv_sha256="a" * 64,
        )
        mock_abba_json = json.dumps({
            "mode": "abba",
            "device_name": adreno_prof.device_name,
            "vendor_id": adreno_prof.vulkan_vendor_id,
            "vram_peak_mib": 32.0,
            "ab_parity_ok": True,
            "max_ab_diff": 0.001,
            "speedup_pct": 15.0,
            "a": {"parity_ok": True, "nmse": 1e-6, "reg_count": 64, "shmem_bytes": 4096, "stack_bytes": 0, "spill_count": 0, "dispatch_width": 32, "median_us": 1150.0, "gflops": 100.0},
            "b": {"parity_ok": True, "nmse": 1e-6, "reg_count": 56, "shmem_bytes": 4096, "stack_bytes": 0, "spill_count": 0, "dispatch_width": 32, "median_us": 1000.0, "gflops": 115.0},
            "samples_a_us": [1150.0, 1152.0],
            "samples_b_us": [1000.0, 1001.0],
        })
        with mock.patch("tools.sandrune.evolve.hardware_eval.ensure_remote_vk_runner", return_value="/tmp/vk_runner"), \
             mock.patch("tools.sandrune.evolve.hardware_eval._upload_spv", return_value="/tmp/fake.spv"), \
             mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=mock_abba_json, stderr="")) as runner:
            ab_unseen = hardware_eval.run_remote_abba(
                adreno_base, fake_em, adreno_cand, fake_em, 1024, 32, 1024, profile=adreno_prof
            )
            self.assertTrue(ab_unseen.ok)
            self.assertAlmostEqual(ab_unseen.speedup_pct, 15.0)
            # Also resolves without explicit profile= via bootstrap registration
            ab_unseen2 = hardware_eval.run_remote_abba(adreno_base, fake_em, adreno_cand, fake_em, 1024, 32, 1024)
            self.assertTrue(ab_unseen2.ok)
            wrong_device = dict(json.loads(mock_abba_json), device_name="NVIDIA GeForce RTX 2060", vendor_id=0x10DE)
            runner.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(wrong_device), stderr="")
            with self.assertRaisesRegex(RuntimeError, "does not match the probed profile"):
                hardware_eval.run_remote_abba(adreno_base, fake_em, adreno_cand, fake_em, 1024, 32, 1024)

        # P1-6: Malformed JSON measurements and <=0/NaN medians reject fail-closed (never substitute baseline)
        with self.assertRaises(ValueError):
            hardware_eval.parse_abba_result_json(
                {
                    "ab_parity_ok": "false",
                    "max_ab_diff": 0.0,
                    "speedup_pct": 20.0,
                    "samples_a_us": [1000.0],
                    "samples_b_us": [800.0],
                    "a": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 1000.0, "gflops": 10.0},
                    "b": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 800.0, "gflops": 12.0},
                },
                est_mib=10.0,
            )
        with self.assertRaises(ValueError):
            hardware_eval.parse_abba_result_json(
                {
                    "ab_parity_ok": True,
                    "max_ab_diff": 0.0,
                    "speedup_pct": 20.0,
                    "samples_a_us": [1000.0],
                    "samples_b_us": [800.0],
                    "a": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": True, "median_us": 1000.0, "gflops": 10.0},
                    "b": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 800.0, "gflops": 12.0},
                },
                est_mib=10.0,
            )
        with self.assertRaises(ValueError):
            hardware_eval.parse_abba_result_json(
                {
                    "ab_parity_ok": True,
                    "max_ab_diff": 0.0,
                    "speedup_pct": 20.0,
                    "samples_a_us": [0.0],
                    "samples_b_us": [800.0],
                    "a": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 0.0, "gflops": 10.0},
                    "b": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 800.0, "gflops": 12.0},
                },
                est_mib=10.0,
            )

        diag_i = flywheel.diagnose_ceiling_gap(prof_i, "mul_mm_scalar", "q4_K", 4096, 64, 4096, 18000.0)
        base_i = baseline_genome(prof_i, "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        cand_i = flywheel.FlywheelCandidate(
            candidate_id="cand_valid",
            axis="glsl_variant",
            genome=replace(base_i, block_size=256, warp_size=32, bm=128, bn=64, bk=64, wm=32, wn=32, wmiter=1, tm=4, tn=2, k_loop_unroll=0, origin="seeded"),
        )
        fg_stub = flywheel.FormalGateResult(
            candidate_id="cand_valid", passed=True, reasons=(), prefilter=None,
            emitted=fake_em, baseline_emitted=fake_em, cert=None, bindings=None,
            trace=None, event_cert=None, cert_status="proved", event_status="proved",
            candidate_spv_sha256="a" * 64, baseline_spv_sha256="a" * 64,
        )
        for bad_med_a, bad_med_b in ((0.0, 900.0), (1000.0, -5.0), (float("nan"), 900.0)):
            bad_abba = hardware_eval.AbbaResult(
                True, True, True, True, 1e-6, 1e-6, 0.0, 64, 56, 4096, 4096,
                bad_med_a, bad_med_b, 100.0, 120.0, 10.0, 9.0, 11.0, 32.0, "", 0, 0, 0, 0, 32, 32,
            )
            with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=bad_abba):
                with self.assertRaises(ValueError):
                    flywheel._eval_candidate_remote_abba(cand_i, fg_stub, diag_i, cfg_ok, base_i, profile=prof_i)

        # P1-2: Unapplicable / unforwarded env overrides fail closed before evaluation
        with self.assertRaises(ValueError):
            hardware_eval.run_remote_abba(
                base_i, fake_em, cand_i.genome, fake_em, 4096, 64, 4096,
                profile=prof_i, env_overrides=(("GGML_VK_MM_WIDE_P16", "0"),),
            )

        if not HAS_GLSLC:
            return

        with tempfile.TemporaryDirectory() as td:
            spv_dir = Path(td) / "spv"
            eval_calls = 0

            def fail_if_called(*_a: Any, **_k: Any) -> flywheel.AbbaMeasurement:
                nonlocal eval_calls
                eval_calls += 1
                raise AssertionError("Formal gate must block evaluator")

            def run_one(
                c: flywheel.FlywheelCandidate,
                *,
                qtype: str = "q4_K",
                cert_builder: Any = None,
                forwarded: Any = None,
            ) -> flywheel.CandidateOutcome:
                bg = baseline_genome(prof_i, "mul_mm_scalar", qtype, 4096, 64, 4096)
                c_cfg = flywheel.FlywheelConfig(
                    op="mul_mm_scalar", quant_type=qtype, m=4096, n=64, k=4096,
                    baseline_us=18000.0, max_generations=1, candidates_per_generation=1,
                )
                d = flywheel.diagnose_ceiling_gap(prof_i, "mul_mm_scalar", qtype, 4096, 64, 4096, 18000.0)
                db = flywheel.build_bootstrap_evolution_db(sealed_i, seed=c_cfg.seed)
                arch = flywheel.ConstrainedMapElitesArchive()
                rep, _, _, _ = flywheel.run_flywheel_generation(
                    generation=0, candidates=[c], profile=prof_i, db=db, archive=arch,
                    diagnosis=d, config=c_cfg, base_genome=bg, evaluator=fail_if_called,
                    cert_builder=cert_builder, out_dir=spv_dir, forwarded_env_keys=forwarded,
                )
                self.assertEqual(rep.evaluated_count, 0)
                self.assertEqual(rep.formal_rejected_count, 1)
                return rep.outcomes[0]

            # P1-2: GGML_VK_AGX_ID_BK on Intel rejected; MM_WIDE_P16 on q4_K rejected; MM_WIDE_P16 unforwarded on q8_0 rejected
            out_agx_env = run_one(flywheel.FlywheelCandidate(
                candidate_id="bad_agx_env", axis="dispatch_env", genome=base_i,
                env_overrides=(("GGML_VK_AGX_ID_BK", "64"),),
            ))
            self.assertTrue(any("unapplicable_env_override" in r for r in out_agx_env.reasons))

            out_q4k_wide = run_one(flywheel.FlywheelCandidate(
                candidate_id="bad_q4k_wide", axis="dispatch_env", genome=base_i,
                env_overrides=(("GGML_VK_MM_WIDE_P16", "0"),),
            ), forwarded={"GGML_VK_MM_WIDE_P16"})
            self.assertTrue(any("unapplicable_env_override" in r for r in out_q4k_wide.reasons))

            base_q8 = baseline_genome(prof_i, "mul_mm_scalar", "q8_0", 4096, 64, 4096)
            out_unfwd = run_one(flywheel.FlywheelCandidate(
                candidate_id="bad_unfwd_wide", axis="dispatch_env", genome=base_q8,
                env_overrides=(("GGML_VK_MM_WIDE_P16", "0"),),
            ), qtype="q8_0", forwarded=frozenset())
            self.assertTrue(any("unforwarded_env_override" in r for r in out_unfwd.reasons))

            # P1-3: Swapped cert_builder returning consistent cert+bindings for WRONG SPIR-V bytes fails BEFORE eval
            def swapped_cert_builder(g: KernelGenome, p: DeviceProfile, _cb: bytes, _bb: bytes):
                fake_c = b"\x03\x02\x23\x07\x00\x00\x01\x00" + b"\x11" * 32
                fake_b = b"\x03\x02\x23\x07\x00\x00\x01\x00" + b"\x22" * 32
                return flywheel.build_candidate_proof_cert(g, p, fake_c, fake_b)

            out_swap = run_one(cand_i, cert_builder=swapped_cert_builder)
            self.assertTrue(any("cert_rejected" in r for r in out_swap.reasons))

            # P1-4: Corrupt cached SPIR-V bytes cannot pass formal gate
            fake_corrupt = spv_dir / "corrupt_stub.spv"
            fake_corrupt.parent.mkdir(parents=True, exist_ok=True)
            fake_corrupt.write_bytes(b"\x03\x02\x23\x07\x00\x00\x00\x00")
            corrupt_em = glsl_emitter.EmittedShader(
                genome_id=cand_i.genome.genome_id(), spv_path=fake_corrupt,
                glsl_path=spv_dir / "corrupt_stub.comp", spec_constants=[1],
                workgroup_size=(256, 1, 1), wg_denoms=(128, 64, 1),
                target_env="vulkan1.2", glslc_opt=True, spirv_valid=True,
                validation_msg="ok", stats=None, spv_sha256="b" * 64,
            )
            with mock.patch("tools.sandrune.evolve.flywheel.emit_and_compile", return_value=corrupt_em):
                out_corrupt = run_one(cand_i)
            self.assertTrue(any("corrupt_or_mismatched_spv" in r for r in out_corrupt.reasons))

            self.assertEqual(eval_calls, 0)

            # P1-5 & P1-7: reg_count==0, missing CI bounds, and random_control_completed=False are all rejected;
            # replay provenance is NEVER stamped as eval_kind="hardware"
            for bad_tag, bad_m in (
                ("invalid_zero_reg_counter", _make_meas(diag_i, reg_count=0)),
                ("missing_ci95_bounds", _make_meas(diag_i, omit_ci=True)),
                ("random_control_not_completed", _make_meas(diag_i, random_control_completed=False)),
            ):
                db = flywheel.build_bootstrap_evolution_db(sealed_i, seed=cfg_ok.seed)
                arch = flywheel.ConstrainedMapElitesArchive()
                rep, _, _, _ = flywheel.run_flywheel_generation(
                    generation=0, candidates=[cand_i], profile=prof_i, db=db, archive=arch,
                    diagnosis=diag_i, config=cfg_ok, base_genome=base_i,
                    evaluator=lambda *_a, m=bad_m: m, out_dir=spv_dir,
                )
                self.assertEqual(rep.admitted_count, 0)
                self.assertTrue(any(bad_tag in r for r in rep.outcomes[0].reasons), rep.outcomes[0].reasons)

            # Valid replay evaluator records eval_kind="replay" (not "hardware")
            db_rep = flywheel.build_bootstrap_evolution_db(sealed_i, seed=cfg_ok.seed)
            arch_rep = flywheel.ConstrainedMapElitesArchive()
            rep_ok, _, _, _ = flywheel.run_flywheel_generation(
                generation=0, candidates=[cand_i], profile=prof_i, db=db_rep, archive=arch_rep,
                diagnosis=diag_i, config=cfg_ok, base_genome=base_i,
                evaluator=lambda *_a: _make_meas(diag_i, reg_count=84), out_dir=spv_dir,
            )
            self.assertEqual(rep_ok.admitted_count, 1)
            rk_i = regime_key("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096)
            best_rep = arch_rep.best_entry(rk_i)
            self.assertIsNotNone(best_rep)
            self.assertEqual(best_rep.eval_kind, "replay")  # type: ignore[union-attr]
            self.assertEqual(arch_rep.abba_receipts[rk_i]["eval_kind"], "replay")
            self.assertIsNone(select_intel_gen9_winner(arch_rep, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))
            self.assertIsNotNone(select_intel_gen9_winner(arch_rep, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=False))

            # Astra Pass 2 P1-5: stack_bytes=None and shmem_bytes=None are preserved in ArchiveEntry (never coerced to 0)
            db_null = flywheel.build_bootstrap_evolution_db(sealed_i, seed=cfg_ok.seed)
            arch_null = flywheel.ConstrainedMapElitesArchive()
            rep_null, _, _, _ = flywheel.run_flywheel_generation(
                generation=0, candidates=[cand_i], profile=prof_i, db=db_null, archive=arch_null,
                diagnosis=diag_i, config=cfg_ok, base_genome=base_i,
                evaluator=lambda *_a: _make_meas(diag_i, reg_count=84, stack_bytes=None, shmem_bytes=None),  # type: ignore[arg-type]
                out_dir=spv_dir,
            )
            self.assertEqual(rep_null.admitted_count, 1)
            best_null = arch_null.best_entry(rk_i)
            self.assertIsNotNone(best_null)
            self.assertIsNone(best_null.stack_bytes)  # type: ignore[union-attr]
            self.assertIsNone(best_null.shmem_bytes)  # type: ignore[union-attr]
            null_arch_path = Path(td) / "null_counters_arch.json"
            arch_null.save(null_arch_path)
            arch_null_rt = flywheel.ConstrainedMapElitesArchive.load(null_arch_path)
            best_null_rt = arch_null_rt.best_entry(rk_i)
            self.assertIsNotNone(best_null_rt)
            self.assertIsNone(best_null_rt.stack_bytes)  # type: ignore[union-attr]
            self.assertIsNone(best_null_rt.shmem_bytes)  # type: ignore[union-attr]

            # Astra Pass 2 P1-4: Corrupt cached .spv on disk fails closed in run_flywheel_generation with ERR_CORRUPT_CACHED_SPIRV
            em_live = glsl_emitter.emit_and_compile(cand_i.genome, profile=prof_i, out_dir=spv_dir)
            self.assertTrue(em_live.spirv_valid)
            em_live.spv_path.write_bytes(b"\x03\x02\x23\x07\x00\x00\x00\x00")
            db_cor = flywheel.build_bootstrap_evolution_db(sealed_i, seed=cfg_ok.seed)
            arch_cor = flywheel.ConstrainedMapElitesArchive()
            rep_cor, _, _, _ = flywheel.run_flywheel_generation(
                generation=0, candidates=[cand_i], profile=prof_i, db=db_cor, archive=arch_cor,
                diagnosis=diag_i, config=cfg_ok, base_genome=base_i,
                evaluator=fail_if_called, out_dir=spv_dir,
            )
            self.assertEqual(rep_cor.evaluated_count, 0)
            self.assertEqual(rep_cor.formal_rejected_count, 1)
            self.assertTrue(any("ERR_CORRUPT_CACHED_SPIRV" in r for r in rep_cor.outcomes[0].reasons), rep_cor.outcomes[0].reasons)

            # Astra Pass 2 & 3 P1-7: require_hardware=True rejects incomplete/forged receipts on flywheel archive
            hw_incomplete = _make_meas(diag_i, reg_count=84, stack_bytes=None, eval_source="remote_ssh:gpu-worker:gpu0")
            db_hw_inc = flywheel.build_bootstrap_evolution_db(sealed_i, seed=cfg_ok.seed)
            arch_hw_inc = flywheel.ConstrainedMapElitesArchive()
            rep_hw_inc, _, _, _ = flywheel.run_flywheel_generation(
                generation=0, candidates=[cand_i], profile=prof_i, db=db_hw_inc, archive=arch_hw_inc,
                diagnosis=diag_i, config=cfg_ok, base_genome=base_i,
                evaluator=lambda *_a: hw_incomplete, out_dir=spv_dir,
            )
            self.assertEqual(rep_hw_inc.admitted_count, 1)
            self.assertIsNone(select_intel_gen9_winner(arch_hw_inc, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

            hw_meas = _make_meas(
                diag_i,
                reg_count=84,
                stack_bytes=None,
                eval_source="remote_ssh:gpu-worker:gpu0",
                random_control_evals=8,
                random_control_budget=8,
                random_control_ok=True,
                random_control_parity_ok=True,
            )
            db_hw = flywheel.build_bootstrap_evolution_db(sealed_i, seed=cfg_ok.seed)
            arch_hw = flywheel.ConstrainedMapElitesArchive()
            rep_hw, _, _, _ = flywheel.run_flywheel_generation(
                generation=0, candidates=[cand_i], profile=prof_i, db=db_hw, archive=arch_hw,
                diagnosis=diag_i, config=cfg_ok, base_genome=base_i,
                evaluator=lambda *_a: hw_meas, out_dir=spv_dir,
            )
            self.assertEqual(rep_hw.admitted_count, 1)
            self.assertIsNotNone(select_intel_gen9_winner(arch_hw, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))
            arch_hw.abba_receipts[rk_i]["random_search_control"] = {"completed": True}
            self.assertIsNone(select_intel_gen9_winner(arch_hw, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

            # Astra Pass 3 P1-4: Cold-cache valid-SPIR-V OpConstant flip and truncated .spv + deleted .comp
            # both fail verify_candidate_static_and_formal closed (never cert_status=="proved").
            import struct
            em_fw = glsl_emitter.emit_and_compile(cand_i.genome, profile=prof_i, out_dir=spv_dir)
            self.assertTrue(em_fw.spirv_valid)
            orig_fw = em_fw.spv_path.read_bytes()
            fw_words = list(struct.unpack(f"<{len(orig_fw) // 4}I", orig_fw))
            w_idx = 5
            flipped_idx = None
            while w_idx < len(fw_words):
                op_w = fw_words[w_idx] & 0xFFFF
                wc = fw_words[w_idx] >> 16
                if wc == 0:
                    break
                if op_w == 43 and wc == 4:
                    flipped_idx = w_idx + 3
                    break
                w_idx += wc
            self.assertIsNotNone(flipped_idx)
            fw_words[flipped_idx] = fw_words[flipped_idx] ^ 1  # type: ignore[index]
            em_fw.spv_path.write_bytes(struct.pack(f"<{len(fw_words)}I", *fw_words))
            glsl_emitter._SPIRV_VAL_CACHE.clear()
            fg_flip = flywheel.verify_candidate_static_and_formal(
                cand_i, prof_i, base_genome=base_i, m=4096, n=64, k=4096, out_dir=spv_dir,
            )
            self.assertFalse(fg_flip.passed)
            self.assertNotEqual(fg_flip.cert_status, "proved")
            self.assertTrue(any("ERR_CORRUPT_CACHED_SPIRV" in r for r in fg_flip.reasons), fg_flip.reasons)

            em_fw2 = glsl_emitter.emit_and_compile(cand_i.genome, profile=prof_i, out_dir=spv_dir)
            self.assertTrue(em_fw2.spirv_valid)
            em_fw2.spv_path.write_bytes(orig_fw[:-4])
            em_fw2.glsl_path.unlink()
            glsl_emitter._SPIRV_VAL_CACHE.clear()
            fg_trunc = flywheel.verify_candidate_static_and_formal(
                cand_i, prof_i, base_genome=base_i, m=4096, n=64, k=4096, out_dir=spv_dir,
            )
            self.assertFalse(fg_trunc.passed)
            self.assertNotEqual(fg_trunc.cert_status, "proved")
            self.assertTrue(any("ERR_CORRUPT_CACHED_SPIRV" in r for r in fg_trunc.reasons), fg_trunc.reasons)
            _ = cert_checker

    def test_macos_portability_roof_calibration_and_missing_pipeline_stats(self) -> None:
        from tools.sandrune.evolve import hardware_eval
        from tools.sandrune.evolve.bootstrap import (
            RawProbeData,
            calibrate_probe_with_roof,
            seal_runtime_profile,
        )

        # 1. Empirical roof calibration replaces analytic TFLOPS/BW guesses and rejects malformed schemas
        raw_apple = RawProbeData(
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
            peak_bw_gbs=38.4,
            peak_fp16_tflops=0.5,
            uma=True,
            cpu_arch="arm64",
            cpu_isa="neon",
            cpu_cores=8,
        )
        roof_payload = {
            "schema_version": "sandrunes.silicon_roof.v1",
            "stream_read_gbs": 35.29,
            "peak_fp32_gflops": 1809.84,
        }
        cal_apple = calibrate_probe_with_roof(raw_apple, roof_payload)
        self.assertAlmostEqual(cal_apple.peak_bw_gbs, 35.29, places=2)
        self.assertAlmostEqual(cal_apple.peak_fp16_tflops, 1.80984, places=4)
        with self.assertRaises(ValueError):
            calibrate_probe_with_roof(raw_apple, {"schema_version": "bad", "stream_read_gbs": 35.0, "peak_fp32_gflops": 1800.0})
        with self.assertRaises(ValueError):
            calibrate_probe_with_roof(raw_apple, {"schema_version": "sandrunes.silicon_roof.v1", "stream_read_gbs": 0.0, "peak_fp32_gflops": 1800.0})

        # 2. Uncalibrated analytic TFLOPS (>100.5%) triggers anomaly_over_100 (NOT false ceiling_reached),
        #    and measured_peak_tflops restores honest below_floor SOL calibration
        sealed_uncal = seal_runtime_profile(raw_apple)
        prof_uncal, _, _, _ = flywheel.verify_sealed_profile(sealed_uncal)
        diag_uncal = flywheel.diagnose_ceiling_gap(prof_uncal, "mul_mm_scalar", "q4_K", 2048, 64, 2048, 611.33, target_sol_ratio=0.95)
        self.assertEqual(diag_uncal.roof_verdict, "uncalibrated")
        self.assertFalse(diag_uncal.ceiling_reached)
        diag_cal = flywheel.diagnose_ceiling_gap(
            prof_uncal, "mul_mm_scalar", "q4_K", 2048, 64, 2048, 611.33, target_sol_ratio=0.95, measured_peak_tflops=1.81
        )
        self.assertEqual(diag_cal.roof_verdict, "uncalibrated")
        self.assertFalse(diag_cal.ceiling_reached)
        self.assertLess(diag_cal.sol_score.sol_ratio, 0.55)

        # 3. Portable hardware_eval dispatch for non-Intel/non-NVIDIA UMA devices (Apple M1)
        vk_env, dev_args = hardware_eval._vk_env_and_device_args(0, profile=prof_uncal)
        self.assertEqual(vk_env, "")
        self.assertEqual(dev_args, ["--device-index", "0"])
        self.assertEqual(hardware_eval._expected_vendor_token(0, prof_uncal), "Apple")
        self.assertIn("sysctl -n hw.memsize", hardware_eval._uma_mem_probe_cmd())
        self.assertIn(r"sub(/^.*\//", hardware_eval._ps_conflict_filter(0))

        # 4. allow_missing_pipeline_stats=True admits verified CI95>0 winners while keeping reg_count=None honest
        sealed_cal = seal_runtime_profile(cal_apple)
        prof_cal, _, _, _ = flywheel.verify_sealed_profile(sealed_cal)
        base_m1 = baseline_genome(prof_cal, "mul_mm_scalar", "q4_K", 2048, 64, 2048)
        cand_m1 = flywheel.FlywheelCandidate(
            candidate_id="m1_missing_stats_win",
            axis="glsl_variant",
            genome=replace(base_m1, block_size=512, bm=128, bn=64, bk=64, wm=64, wn=8, wmiter=2, tm=2, tn=2, f16acc=1, load_unroll=1),
            generation=0,
            rationale="Apple MoltenVK test candidate without VK_KHR_pipeline_executable_properties",
        )
        diag_m1 = flywheel.diagnose_ceiling_gap(prof_cal, "mul_mm_scalar", "q4_K", 2048, 64, 2048, 611.33, target_sol_ratio=0.95)
        meas_missing_stats = flywheel.AbbaMeasurement(
            ok=True,
            baseline_us=611.33,
            candidate_us=503.20,
            a_parity_ok=True,
            b_parity_ok=True,
            ab_parity_ok=True,
            spills=None,
            reg_count=None,
            shmem_bytes=None,
            stack_bytes=None,
            nmse=4e-5,
            max_abs=0.002,
            gflops=1067.0,
            ci95_low_pct=8.73,
            ci95_high_pct=21.32,
            random_control_speedup_pct=0.0,
            random_control_completed=True,
            random_control_budget=18,
            eval_source="remote_ssh:gpu-node-01:gpu0",
        )
        with tempfile.TemporaryDirectory() as td:
            spv_dir = Path(td)
            # Default allow_missing_pipeline_stats=False remains strictly fail-closed
            cfg_strict = flywheel.FlywheelConfig(
                op="mul_mm_scalar", quant_type="q4_K", m=2048, n=64, k=2048,
                baseline_us=611.33, min_speedup_pct=2.0, compile_spirv=True,
            )
            db_s = flywheel.build_bootstrap_evolution_db(sealed_cal, seed=11)
            arch_s = flywheel.ConstrainedMapElitesArchive()
            rep_s, _, _, _ = flywheel.run_flywheel_generation(
                generation=0, candidates=[cand_m1], profile=prof_cal, db=db_s, archive=arch_s,
                diagnosis=diag_m1, config=cfg_strict, base_genome=base_m1,
                evaluator=lambda *_a: meas_missing_stats, out_dir=spv_dir,
            )
            self.assertEqual(rep_s.admitted_count, 0)
            self.assertIn("unknown_spill_counter", rep_s.outcomes[0].reasons)

            # Explicit allow_missing_pipeline_stats=True admits CI95>0 + 0-est-spill winner with honest reg_count=None
            cfg_molten = flywheel.FlywheelConfig(
                op="mul_mm_scalar", quant_type="q4_K", m=2048, n=64, k=2048,
                baseline_us=611.33, min_speedup_pct=2.0, compile_spirv=True,
                allow_missing_pipeline_stats=True,
            )
            db_m = flywheel.build_bootstrap_evolution_db(sealed_cal, seed=11)
            arch_m = flywheel.ConstrainedMapElitesArchive()
            rep_m, _, _, _ = flywheel.run_flywheel_generation(
                generation=0, candidates=[cand_m1], profile=prof_cal, db=db_m, archive=arch_m,
                diagnosis=diag_m1, config=cfg_molten, base_genome=base_m1,
                evaluator=lambda *_a: meas_missing_stats, out_dir=spv_dir,
            )
            self.assertEqual(rep_m.admitted_count, 1)
            arch_p = spv_dir / "arch_m1.json"
            arch_m.save(arch_p)
            reloaded = flywheel.ConstrainedMapElitesArchive.load(arch_p)
            rk = flywheel.regime_key(prof_cal.name, "mul_mm_scalar", "q4_K", 2048, 64, 2048)
            best_e = reloaded.best_entry(rk)
            self.assertIsNotNone(best_e)
            self.assertIsNone(best_e.reg_count)  # type: ignore[union-attr]
            self.assertIsNone(best_e.stack_bytes)  # type: ignore[union-attr]

            # Negative: even with allow_missing_pipeline_stats=True, ci95_low_pct <= 0 is rejected
            meas_noisy = replace(meas_missing_stats, ci95_low_pct=-0.5)
            db_n = flywheel.build_bootstrap_evolution_db(sealed_cal, seed=11)
            arch_n = flywheel.ConstrainedMapElitesArchive()
            rep_n, _, _, _ = flywheel.run_flywheel_generation(
                generation=0, candidates=[cand_m1], profile=prof_cal, db=db_n, archive=arch_n,
                diagnosis=diag_m1, config=cfg_molten, base_genome=base_m1,
                evaluator=lambda *_a: meas_noisy, out_dir=spv_dir,
            )
            self.assertEqual(rep_n.admitted_count, 0)

            # P2-8: non-zero stack_bytes blocks allow_missing_pipeline_stats admission
            meas_stack = replace(meas_missing_stats, stack_bytes=16)
            db_st = flywheel.build_bootstrap_evolution_db(sealed_cal, seed=11)
            arch_st = flywheel.ConstrainedMapElitesArchive()
            rep_st, _, _, _ = flywheel.run_flywheel_generation(
                generation=0, candidates=[cand_m1], profile=prof_cal, db=db_st, archive=arch_st,
                diagnosis=diag_m1, config=cfg_molten, base_genome=base_m1,
                evaluator=lambda *_a: meas_stack, out_dir=spv_dir,
            )
            self.assertEqual(rep_st.admitted_count, 0)

        # P1-3: measured_peak_tflops preserves distinct spec vs measured denominators and does NOT trigger premature ceiling stop
        self.assertAlmostEqual(diag_cal.spec_fp16_tflops, 0.5, places=4)
        self.assertAlmostEqual(diag_cal.measured_peak_tflops, 1.81, places=4)  # type: ignore[arg-type]
        self.assertEqual(diag_cal.sol_denominator_basis, "measured_peak_tflops_roofline")
        self.assertGreater(diag_cal.achieved_vs_spec_compute_pct, 170.0)
        self.assertLess(diag_cal.achieved_vs_measured_compute_pct, 55.0)  # type: ignore[operator]
        cfg_cal_loop = flywheel.FlywheelConfig(
            op="mul_mm_scalar", quant_type="q4_K", m=2048, n=64, k=2048,
            baseline_us=611.33, target_sol_ratio=0.95, min_speedup_pct=2.0,
            max_generations=3, candidates_per_generation=1, stagnation_limit=3,
            compile_spirv=True, measured_peak_tflops=1.81, allow_missing_pipeline_stats=True,
        )
        res_cal_loop = flywheel.run_flywheel_loop(
            cfg_cal_loop,
            sealed_profile=sealed_uncal,
            evaluator=lambda *_a: meas_missing_stats,
        )
        self.assertNotEqual(res_cal_loop.stopped_reason, "search_target_reached")
        self.assertLess(res_cal_loop.best_sol_ratio, 0.95)

        # P0-1 & P0-2: _run_remote_random_control fails closed on ABBA failure, runs equal-budget trials, and populates export_patch receipt fields
        cfg_rc = flywheel.FlywheelConfig(
            op="mul_mm_scalar", quant_type="q4_K", m=2048, n=64, k=2048,
            baseline_us=611.33, min_speedup_pct=2.0, max_generations=1,
            candidates_per_generation=2, compile_spirv=True,
            eval_host=hardware_eval.REMOTE_HOST, eval_gpu_index=0,
        )
        fail_abba = hardware_eval.AbbaResult(
            False, False, False, False, 1.0, 1.0, 1.0, None, None, None, None,
            600.0, 600.0, 100.0, 100.0, 0.0, -1.0, 1.0, 10.0, "forced_fail",
        )
        with tempfile.TemporaryDirectory() as td_rc:
            with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=fail_abba):
                rc_fail = flywheel._run_remote_random_control(
                    profile=prof_cal, base_genome=base_m1, config=cfg_rc, out_dir=Path(td_rc),
                )
            self.assertIsNone(rc_fail)
            ok_abba = hardware_eval.AbbaResult(
                True, True, True, True, 1e-5, 1e-5, 1e-4, 64, 60, 4096, 4096,
                600.0, 590.0, 100.0, 101.7, 1.7, 0.5, 2.5, 10.0, "", 0, 0, 0, 0, 32, 32,
            )
            with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=ok_abba) as m_abba:
                rc_ok = flywheel._run_remote_random_control(
                    profile=prof_cal, base_genome=base_m1, config=cfg_rc, out_dir=Path(td_rc),
                )
            self.assertIsNotNone(rc_ok)
            self.assertEqual(m_abba.call_count, 2)  # exact equal-budget rc_budget = 1 * 2
            self.assertTrue(rc_ok.completed and rc_ok.ok and rc_ok.parity_ok)  # type: ignore[union-attr]
            self.assertEqual(rc_ok.evals_used, 2)  # type: ignore[union-attr]
            self.assertEqual(rc_ok.budget, 2)  # type: ignore[union-attr]

        # P1-5: hardware_eval shlex quoting, vendor/index routing, and --device-index flag
        orig_icd = hardware_eval.REMOTE_VK_ICD
        try:
            hardware_eval.REMOTE_VK_ICD = "/Library/Application Support/icd.json; id"
            env_q, args_q = hardware_eval._vk_env_and_device_args(0, profile=prof_cal)
            self.assertIn("'/Library/Application Support/icd.json; id'", env_q)
            self.assertEqual(args_q, ["--device-index", "0"])
            hardware_eval.REMOTE_VK_ICD = ""
            nv_prof = flywheel.get_device_profile("nvidia_turing")
            env_nv0, args_nv0 = hardware_eval._vk_env_and_device_args(0, profile=nv_prof)
            self.assertIn("nvidia_icd.json", env_nv0)
            self.assertEqual(args_nv0, ["--device-match", "NVIDIA"])
            self.assertEqual(hardware_eval._expected_vendor_token(0, nv_prof), "NVIDIA")
            env_ap1, args_ap1 = hardware_eval._vk_env_and_device_args(1, profile=prof_cal)
            self.assertEqual(env_ap1, "")
            self.assertEqual(args_ap1, ["--device-index", "1"])
            self.assertEqual(hardware_eval._expected_vendor_token(1, prof_cal), "Apple")
        finally:
            hardware_eval.REMOTE_VK_ICD = orig_icd
        self.assertNotIn("Pages purgeable", hardware_eval._uma_mem_probe_cmd())

        # P2-6: 5th load_b prefetch tail loop is also unrolled -> dont_unroll under load_unroll=0
        src_lu0, _, _, _ = glsl_emitter.emit_glsl_source(replace(base_m1, load_unroll=0), prof_cal)
        self.assertEqual(src_lu0.count("[[unroll]] for (uint l = loadstride_b; l < BN; l += loadstride_b)"), 0)
        self.assertEqual(src_lu0.count("[[dont_unroll]] for (uint l = loadstride_b; l < BN; l += loadstride_b)"), 1)

        # PR #41 P1-1: _eval_candidate_remote_abba normalizes NVIDIA (stack_bytes==0, spill_count=None) to spills=0
        # while keeping (None, None) -> None (fail closed) and stack_bytes > 0 -> positive spills.
        nv_prof_eval = flywheel.get_device_profile("nvidia_turing")
        base_nv_q8 = baseline_genome(nv_prof_eval, "mul_mm_cm1", "q8_0", 4096, 512, 14336)
        cfg_nv_eval = flywheel.FlywheelConfig(
            op="mul_mm_cm1", quant_type="q8_0", m=4096, n=512, k=14336,
            baseline_us=1000.0, eval_host=hardware_eval.REMOTE_HOST, eval_gpu_index=0,
        )
        cand_nv_eval = flywheel.FlywheelCandidate(
            candidate_id="cand_nv_spills", axis="glsl_variant", genome=base_nv_q8, rationale="test",
        )
        dummy_emitted = mock.MagicMock()
        fg_nv = flywheel.FormalGateResult(
            candidate_id="cand_nv_spills",
            passed=True,
            reasons=(),
            prefilter=None,
            emitted=dummy_emitted,
            baseline_emitted=dummy_emitted,
            cert=None,
            bindings=None,
            trace=None,
            event_cert=None,
            cert_status="proved",
            event_status="proved",
            candidate_spv_sha256="a" * 64,
            baseline_spv_sha256="b" * 64,
        )
        diag_nv = mock.MagicMock()

        def _nv_abba(stack_b: Optional[int], spill_c: Optional[int]) -> hardware_eval.AbbaResult:
            return hardware_eval.AbbaResult(
                True, True, True, True, 1e-6, 1e-6, 0.0, 162, 104, 32768, 35840,
                1000.0, 875.0, 9000.0, 10285.0, 14.28, 12.0, 16.0, 5.0, "",
                0, spill_c, 0, stack_b, 32, 32,
            )

        with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=_nv_abba(0, None)):
            m_zero = flywheel._eval_candidate_remote_abba(
                cand_nv_eval, fg_nv, diag_nv, cfg_nv_eval, base_nv_q8, profile=nv_prof_eval,
            )
        self.assertEqual(m_zero.spills, 0)
        self.assertEqual(m_zero.stack_bytes, 0)

        with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=_nv_abba(None, None)):
            m_unk = flywheel._eval_candidate_remote_abba(
                cand_nv_eval, fg_nv, diag_nv, cfg_nv_eval, base_nv_q8, profile=nv_prof_eval,
            )
        self.assertIsNone(m_unk.spills)

        with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=_nv_abba(16, None)):
            m_pos = flywheel._eval_candidate_remote_abba(
                cand_nv_eval, fg_nv, diag_nv, cfg_nv_eval, base_nv_q8, profile=nv_prof_eval,
            )
        self.assertEqual(m_pos.spills, 4)

    def test_remote_abba_failed_result_surfaces_error_and_runner_op_name(self) -> None:
        from tools.sandrune.evolve import hardware_eval

        prof = flywheel.get_device_profile("amd_rdna2")
        base_fp = baseline_genome(prof, "mul_mat_vec_fp", "q3_K", 4096, 1, 14336)
        cand_fp = flywheel.FlywheelCandidate(
            candidate_id="rdna2_q3k_fail_test",
            axis="glsl_variant",
            genome=replace(base_fp, num_rows=4),
            generation=1,
            rationale="failed remote abba regression test",
        )
        cfg = flywheel.FlywheelConfig(
            op="mul_mat_vec_fp",
            quant_type="q3_K",
            m=4096,
            n=1,
            k=14336,
            baseline_us=620.0,
            eval_host="gpu-worker",
            eval_gpu_index=0,
            compile_spirv=False,
        )
        diag = flywheel.diagnose_ceiling_gap(prof, "mul_mat_vec_fp", "q3_K", 4096, 1, 14336, 620.0)
        fake_em = glsl_emitter.EmittedShader(
            genome_id="stub_fp",
            spv_path=Path("/tmp/stub_fp.spv"),
            glsl_path=Path("/tmp/stub_fp.comp"),
            spec_constants=[128, 4, 1],
            workgroup_size=(128, 1, 1),
            wg_denoms=(4, 1, 1),
            target_env="vulkan1.2",
            glslc_opt=True,
            spirv_valid=True,
            validation_msg="ok",
            stats=None,
            spv_sha256="a" * 64,
        )
        fg_stub = flywheel.FormalGateResult(
            candidate_id=cand_fp.candidate_id,
            passed=True,
            reasons=(),
            prefilter=None,
            emitted=fake_em,
            baseline_emitted=fake_em,
            cert=None,
            bindings=None,
            trace=None,
            event_cert=None,
            cert_status="proved",
            event_status="proved",
            candidate_spv_sha256="a" * 64,
            baseline_spv_sha256="b" * 64,
        )

        # Failed remote ABBA with 0.0 medians must NOT raise ValueError; it must return ok=False and preserve res.error.
        failed_abba = hardware_eval.AbbaResult(
            False, False, False, False, 1.0, 1.0, 0.0, None, None, None, None,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 64.0, "vk_runner failed: unsupported quant or OOM",
        )
        with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=failed_abba):
            meas = flywheel._eval_candidate_remote_abba(
                cand_fp, fg_stub, diag, cfg, base_fp, profile=prof,
            )
        self.assertFalse(meas.ok)
        self.assertEqual(meas.error, "vk_runner failed: unsupported quant or OOM")
        self.assertEqual(meas.baseline_us, diag.baseline_us)
        self.assertEqual(meas.candidate_us, diag.baseline_us)
        self.assertEqual(meas.speedup_pct(), 0.0)
        flywheel.validate_abba_measurement(meas)
        self.assertEqual(meas.to_dict()["error"], "vk_runner failed: unsupported quant or OOM")

        # Verify _runner_op_name routes mul_mat_vec_fp cleanly (never as mul_mm).
        self.assertEqual(hardware_eval._runner_op_name(base_fp), "mul_mat_vec_fp")
        self.assertEqual(
            hardware_eval._runner_op_name(baseline_genome(prof, "mul_mat_vecq", "q4_K", 4096, 1, 14336)),
            "mul_mat_vecq",
        )
        self.assertEqual(
            hardware_eval._runner_op_name(baseline_genome(prof, "mul_mm_scalar", "q4_K", 4096, 512, 14336)),
            "mul_mm",
        )

        # Verify mul_mat_vec_fp GLSL emission for q3_K, q2_K, iq4_xs, and f16 (with F16_VEC8 toggle).
        for qtype in ("q3_K", "q2_K", "iq4_xs", "f16"):
            g_q = baseline_genome(prof, "mul_mat_vec_fp", qtype, 4096, 1, 14336)
            src_q, defs_q, target_q, _ = glsl_emitter.emit_glsl_source(g_q, prof)
            self.assertIn(f"DATA_A_{qtype.upper()}=1", defs_q)
            self.assertEqual(target_q, "vulkan1.2")
            self.assertTrue(len(src_q) > 100)
            if qtype == "f16":
                self.assertIn("F16_VEC8=1", defs_q)
                _, defs_no_v8, _, _ = glsl_emitter.emit_glsl_source(replace(g_q, use_hoist=0), prof)
                self.assertNotIn("F16_VEC8=1", defs_no_v8)

    def test_flywheel_cold_pool_vram_cap_none_and_float(self) -> None:
        sealed, _ = _turing_sealed()
        for max_vram, expected_cold_bytes in (
            (None, 128 * 1024 * 1024),
            (64.0, 56 * 1024 * 1024),
            (4.0, 9458176),
        ):
            cfg = flywheel.FlywheelConfig(
                op="mul_mat_vecq",
                quant_type="q4_K",
                m=4096,
                n=1,
                k=4096,
                baseline_us=10.0,
                measured_stream_bw_gbs=200.0,
                cold_pool_mib=128,
                max_vram_mib=max_vram,
                max_generations=1,
            )
            res = flywheel.run_flywheel_loop(cfg, sealed_profile=sealed)
            self.assertEqual(res.stopped_reason, "roof_calibration_anomaly_over_100")
            self.assertEqual(res.diagnosis.cold_pool_bytes, expected_cold_bytes)
            if expected_cold_bytes is not None:
                self.assertIs(type(res.diagnosis.cold_pool_bytes), int)

    def test_post_generation_anomaly_stop_is_residency_aware_at_100_3_pct(self) -> None:
        sealed, _ = _turing_sealed()

        def _run_case(
            *,
            cold_pool_mib: int,
            meas_cold_pool_bytes: int | None,
            sol_ratio: float = 1.003,
        ) -> flywheel.FlywheelResult:
            cfg = flywheel.FlywheelConfig(
                op="mul_mat_vecq",
                quant_type="q4_K",
                m=4096,
                n=1,
                k=4096,
                baseline_us=100.0,
                measured_stream_bw_gbs=200.0,
                cold_pool_mib=cold_pool_mib,
                target_sol_ratio=0.999,
                max_generations=2,
                candidates_per_generation=1,
            )

            def fake_run_gen(**kwargs: Any) -> Tuple[flywheel.GenerationReport, flywheel.CandidateOutcome, float, float]:
                cand = kwargs["candidates"][0]
                diag = kwargs["diagnosis"]
                fg = flywheel.FormalGateResult(
                    candidate_id=cand.genome.genome_id(),
                    passed=True,
                    reasons=(),
                    prefilter=None,
                    emitted=None,
                    baseline_emitted=None,
                    cert=None,
                    bindings=None,
                    trace=None,
                    event_cert=None,
                    cert_status="PASS",
                    event_status="PASS",
                    candidate_spv_sha256="a" * 64,
                    baseline_spv_sha256="b" * 64,
                )
                meas = replace(_make_meas(diag, speedup_pct=10.0), cold_pool_bytes=meas_cold_pool_bytes)
                outcome = flywheel.CandidateOutcome(
                    candidate=cand,
                    formal_gate=fg,
                    measurement=meas,
                    admission=None,
                    admitted=True,
                    archive_inserted=True,
                    reasons=(),
                )
                rep = flywheel.GenerationReport(
                    generation=int(kwargs["generation"]),
                    evaluated_count=1,
                    formal_rejected_count=0,
                    admitted_count=1,
                    best_candidate_id=cand.genome.genome_id(),
                    best_speedup_pct=10.0,
                    best_sol_ratio=sol_ratio,
                    stagnation_streak=0,
                    outcomes=(outcome,),
                )
                return rep, outcome, 10.0, sol_ratio

            with mock.patch.object(flywheel, "run_flywheel_generation", side_effect=fake_run_gen):
                return flywheel.run_flywheel_loop(cfg, sealed_profile=sealed)

        # Missing measured residency (even when cold_pool_mib=128 requested): MUST fail closed at > 1.000
        res_unknown = _run_case(cold_pool_mib=128, meas_cold_pool_bytes=None, sol_ratio=1.003)
        self.assertEqual(res_unknown.stopped_reason, "roof_calibration_anomaly_over_100")

        # < 64 MiB (via diagnosis default ~9 MiB): 1.003 > 1.000 MUST fail closed
        res_small = _run_case(cold_pool_mib=0, meas_cold_pool_bytes=None, sol_ratio=1.003)
        self.assertEqual(res_small.stopped_reason, "roof_calibration_anomaly_over_100")

        # < 64 MiB reported by vk_runner (even when cold_pool_mib=128 requested): 1.003 > 1.000 MUST fail closed
        # and MUST NOT export an anomalous candidate patch
        with tempfile.TemporaryDirectory() as td:
            exp_path = Path(td) / "anomalous.patch"
            cfg_exp = flywheel.FlywheelConfig(
                op="mul_mat_vecq",
                quant_type="q4_K",
                m=4096,
                n=1,
                k=4096,
                baseline_us=100.0,
                measured_stream_bw_gbs=200.0,
                cold_pool_mib=128,
                target_sol_ratio=0.999,
                max_generations=2,
                candidates_per_generation=1,
                export_patch_path=exp_path,
            )
            with mock.patch.object(
                flywheel,
                "export_verified_flywheel_patch",
                side_effect=AssertionError("export must not run after roof_calibration_anomaly_over_100"),
            ):
                def _fake_anom(**kwargs: Any) -> Tuple[flywheel.GenerationReport, flywheel.CandidateOutcome, float, float]:
                    cand = kwargs["candidates"][0]
                    diag = kwargs["diagnosis"]
                    meas = replace(_make_meas(diag, speedup_pct=10.0), cold_pool_bytes=32 * 1024 * 1024)
                    fg = flywheel.FormalGateResult(
                        candidate_id=cand.genome.genome_id(),
                        passed=True,
                        reasons=(),
                        prefilter=None,
                        emitted=None,
                        baseline_emitted=None,
                        cert=None,
                        bindings=None,
                        trace=None,
                        event_cert=None,
                        cert_status="PASS",
                        event_status="PASS",
                        candidate_spv_sha256="a" * 64,
                        baseline_spv_sha256="b" * 64,
                    )
                    outcome = flywheel.CandidateOutcome(
                        candidate=cand,
                        formal_gate=fg,
                        measurement=meas,
                        admission=None,
                        admitted=True,
                        archive_inserted=True,
                        reasons=(),
                    )
                    rep = flywheel.GenerationReport(
                        generation=int(kwargs["generation"]),
                        evaluated_count=1,
                        formal_rejected_count=0,
                        admitted_count=1,
                        best_candidate_id=cand.genome.genome_id(),
                        best_speedup_pct=10.0,
                        best_sol_ratio=1.003,
                        stagnation_streak=0,
                        outcomes=(outcome,),
                    )
                    return rep, outcome, 10.0, 1.003

                with mock.patch.object(flywheel, "run_flywheel_generation", side_effect=_fake_anom):
                    res_meas_small = flywheel.run_flywheel_loop(cfg_exp, sealed_profile=sealed)
            self.assertEqual(res_meas_small.stopped_reason, "roof_calibration_anomaly_over_100")
            self.assertIsNone(res_meas_small.exported_patch_path)
            self.assertFalse(exp_path.exists())

        # >= 256 MiB cold-DRAM run: 1.003 <= 1.005 jitter tolerance reaches the search target
        res_cold = _run_case(cold_pool_mib=256, meas_cold_pool_bytes=256 * 1024 * 1024, sol_ratio=1.003)
        self.assertEqual(res_cold.stopped_reason, "search_target_reached")

        # >= 256 MiB cold-DRAM run above 1.005 still fails closed
        res_cold_over = _run_case(cold_pool_mib=256, meas_cold_pool_bytes=256 * 1024 * 1024, sol_ratio=1.006)
        self.assertEqual(res_cold_over.stopped_reason, "roof_calibration_anomaly_over_100")

        # Order-independence: a 100.3% SOL candidate at 32 MiB residency MUST fail closed and
        # MUST NOT be admitted/exported even when paired in either order with a faster 99.8% candidate.
        for order in (("anom_first", "normal_second"), ("normal_first", "anom_second")):
            with tempfile.TemporaryDirectory() as td:
                exp_path = Path(td) / f"order_{order[0]}.patch"
                cfg_ord = flywheel.FlywheelConfig(
                    op="mul_mat_vecq",
                    quant_type="q4_K",
                    m=4096,
                    n=1,
                    k=4096,
                    baseline_us=100.0,
                    measured_stream_bw_gbs=200.0,
                    cold_pool_mib=128,
                    target_sol_ratio=0.999,
                    max_generations=1,
                    candidates_per_generation=2,
                    export_patch_path=exp_path,
                )

                def _make_ord_outcomes(cands: Sequence[flywheel.FlywheelCandidate], diag: flywheel.CeilingDiagnosis) -> Tuple[flywheel.GenerationReport, flywheel.CandidateOutcome, float, float]:
                    from types import SimpleNamespace
                    c0 = cands[0]
                    c1 = cands[1] if len(cands) > 1 else cands[0]
                    adm_anom = SimpleNamespace(
                        admitted=False,
                        candidate=None,
                        sol_score=SimpleNamespace(sol_ratio=1.003),
                        reasons=("roof_calibration_anomaly_over_100",),
                    )
                    adm_norm = SimpleNamespace(
                        admitted=True,
                        candidate=None,
                        sol_score=SimpleNamespace(sol_ratio=0.998),
                        reasons=(),
                    )
                    meas_anom = replace(_make_meas(diag, speedup_pct=5.0), cold_pool_bytes=32 * 1024 * 1024)
                    meas_norm = replace(_make_meas(diag, speedup_pct=15.0), cold_pool_bytes=128 * 1024 * 1024)
                    fg0 = flywheel.FormalGateResult(
                        candidate_id=c0.genome.genome_id(),
                        passed=True,
                        reasons=(),
                        prefilter=None,
                        emitted=None,
                        baseline_emitted=None,
                        cert=None,
                        bindings=None,
                        trace=None,
                        event_cert=None,
                        cert_status="PASS",
                        event_status="PASS",
                        candidate_spv_sha256="a" * 64,
                        baseline_spv_sha256="b" * 64,
                    )
                    out_anom = flywheel.CandidateOutcome(
                        candidate=c0,
                        formal_gate=fg0,
                        measurement=meas_anom,
                        admission=adm_anom,
                        admitted=False,
                        archive_inserted=False,
                        reasons=(),
                    )
                    out_norm = flywheel.CandidateOutcome(
                        candidate=c1,
                        formal_gate=fg0,
                        measurement=meas_norm,
                        admission=adm_norm,
                        admitted=True,
                        archive_inserted=True,
                        reasons=(),
                    )
                    pair = (out_anom, out_norm) if order[0] == "anom_first" else (out_norm, out_anom)
                    rep = flywheel.GenerationReport(
                        generation=1,
                        evaluated_count=2,
                        formal_rejected_count=0,
                        admitted_count=1,
                        best_candidate_id=c1.genome.genome_id(),
                        best_speedup_pct=15.0,
                        best_sol_ratio=0.998,
                        stagnation_streak=0,
                        outcomes=pair,
                    )
                    return rep, out_norm, 15.0, 0.998

                with mock.patch.object(
                    flywheel,
                    "run_flywheel_generation",
                    side_effect=lambda **kw: _make_ord_outcomes(kw["candidates"], kw["diagnosis"]),
                ):
                    res_ord = flywheel.run_flywheel_loop(cfg_ord, sealed_profile=sealed)
                self.assertEqual(res_ord.stopped_reason, "roof_calibration_anomaly_over_100", order)
                self.assertIsNone(res_ord.exported_patch_path, order)
                self.assertFalse(exp_path.exists(), order)


if __name__ == "__main__":
    unittest.main()
