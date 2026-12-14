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
from typing import Any, Dict, List, Tuple
from unittest import mock

from ..verify_spirv import event_verifier
from . import flywheel, glsl_emitter
from .bootstrap import seal_runtime_profile
from .device_profiles import DeviceProfile, get_device_profile
from .export_patch import select_intel_gen9_winner, select_turing_winner
from .kernel_space import KernelGenome, baseline_genome
from .map_elites import regime_key
from .unified_gate import BootstrapIslandEvolutionDB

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
) -> flywheel.AbbaMeasurement:
    factor = 1.0 + speedup_pct / 100.0
    cand_us = diag.baseline_us / factor if factor > 0.0 else diag.baseline_us * 1.5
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
        random_control_speedup_pct=random_control_speedup_pct,
        eval_source="unit_test_replay",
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
            winner = select_turing_winner(res.archive, "mul_mat_vecq", "q8_0", 4096, 1, 14336, min_speedup_pct=5.0)
            self.assertIsNotNone(winner)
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

        # 1. baseline_ceiling_already_reached -> 0 generations, 0 evaluator calls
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
            baseline_us=10.0,
            target_sol_ratio=0.90,
            max_generations=3,
            candidates_per_generation=4,
        )
        res_fast = flywheel.run_flywheel_loop(cfg_fast, evaluator=counting_eval, sealed_profile=sealed)
        self.assertEqual(res_fast.stopped_reason, "baseline_ceiling_already_reached")
        self.assertEqual(len(res_fast.generations), 0)
        self.assertEqual(calls, 0)

        # 2. ceiling_reached -> stops after generation hits target_sol_ratio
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
            self.assertEqual(res_ceil.stopped_reason, "ceiling_reached")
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


if __name__ == "__main__":
    unittest.main()
