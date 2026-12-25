"""End-to-end and fail-closed unit tests for the SandRunes-Evolve flywheel."""
from __future__ import annotations

import json, subprocess, tempfile, unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest import mock

from tools.sandrune.evolve import bootstrap as bs, device_profiles as dp, export_patch as ep, flywheel as fw
from tools.sandrune.evolve import glsl_emitter as ge, hardware_eval as he, kernel_space as ks, map_elites as me, unified_gate as ug
from tools.sandrune.evolve._test_helpers import (
    HAS_GLSLC, assert_all_raise, git_apply_check, make_abba_meas, make_abba_result, make_cfg, make_emitted_stub,
    make_fg_stub, make_raw_m1_probe, patch_spv_opconst, reject_json_constant, run_py_mod, sealed_from_profile,
)
from tools.sandrune.verify_spirv import cert_checker, event_verifier

_intel_sealed = lambda: sealed_from_profile("intel_uhd_gen9", driver_name="anv")
_turing_sealed = lambda: sealed_from_profile("nvidia_turing", driver_name="nvidia")
_gen9_cand = lambda base_g, cid="valid_gen9_32x32": fw.FlywheelCandidate(
    cid, "glsl_variant", replace(base_g, block_size=256, warp_size=32, bm=128, bn=64, bk=64, wm=32, wn=32, wmiter=1, tm=4, tn=2, k_loop_unroll=0, origin="seeded"))


class TestFlywheelController(unittest.TestCase):
    def _run_gen(self, sealed, prof, cfg, diag, base_g, cand, evaluator, spv_dir, **kw):
        db, arch = fw.build_bootstrap_evolution_db(sealed, seed=cfg.seed), fw.ConstrainedMapElitesArchive()
        rep, best, b_spd, b_sol = fw.run_flywheel_generation(
            generation=0, candidates=[cand], profile=prof, db=db, archive=arch, diagnosis=diag,
            config=cfg, base_genome=base_g, evaluator=evaluator, out_dir=spv_dir, **kw)
        return rep, db, arch, best, b_spd, b_sol

    @unittest.skipUnless(HAS_GLSLC, "glslc/glslangValidator required for SPIR-V compilation")
    def test_intel_gen9_and_nvidia_turing_closed_loops(self) -> None:
        sealed_i, _ = _intel_sealed()
        eval_calls: List[str] = []

        def ev_i(cand, fg, diag):
            eval_calls.append(cand.candidate_id)
            self.assertTrue(fg.passed and fg.emitted is not None and fg.emitted.spirv_valid and (fg.cert_status, fg.event_status) == ("proved", "proved"))
            spd = 22.0 if (cand.axis == "glsl_variant" and cand.genome.k_loop_unroll == 0) else 14.0
            return make_abba_meas(diag, speedup_pct=spd, reg_count=84, shmem_bytes=fg.prefilter.shmem_bytes if fg.prefilter else 4096)

        with tempfile.TemporaryDirectory() as td:
            pp = Path(td) / "intel_gen9_flywheel.patch"
            res = fw.run_flywheel_loop(make_cfg(max_generations=2, candidates_per_generation=4, stagnation_limit=2, target_sol_ratio=0.95,
                                                min_speedup_pct=5.0, out_dir=Path(td) / "spv", export_patch_path=pp,
                                                measured_stream_bw_gbs=38.0, native_roof_bw_gbs=41.0), evaluator=ev_i, sealed_profile=sealed_i)
            self.assertTrue(len(eval_calls) >= 1 and res.db_admitted_count >= 1 and len(res.archive.regimes) >= 1
                            and res.best_outcome is not None and res.best_speedup_pct >= 20.0
                            and res.git_apply_check_ok and pp.is_file() and len(res.exported_patch_sha256 or "") == 64
                            and git_apply_check(pp).returncode == 0)
            db_rt = ug.BootstrapIslandEvolutionDB.from_dict(res.db.to_dict())
            jt = res.to_json()
            self.assertTrue(jt.isascii() and len(db_rt.retained_candidates()) == res.db_admitted_count
                            and len(db_rt.rejected_log) == len(res.db.rejected_log)
                            and json.loads(jt, parse_constant=reject_json_constant)["db_admitted_count"] == res.db_admitted_count)

            sealed_t, _ = _turing_sealed()
            pt = Path(td) / "turing_flywheel.patch"

            def ev_t(cand, fg, diag):
                self.assertTrue(fg.passed and (fg.cert_status, fg.event_status) == ("proved", "proved"))
                return make_abba_meas(diag, speedup_pct=19.0 if (cand.axis == "glsl_variant" and cand.genome.k_unroll == 1) else 12.0,
                                      reg_count=64 if cand.genome.k_unroll == 1 else 72, shmem_bytes=512)

            rt = fw.run_flywheel_loop(make_cfg(op="mul_mat_vecq", quant_type="q8_0", n=1, k=14336, baseline_us=1500.0,
                                               max_generations=2, candidates_per_generation=4, stagnation_limit=2, target_sol_ratio=0.95,
                                               min_speedup_pct=5.0, out_dir=Path(td) / "spv_t", export_patch_path=pt,
                                               measured_stream_bw_gbs=230.0, native_roof_bw_gbs=240.0), evaluator=ev_t, sealed_profile=sealed_t)
            self.assertTrue(rt.db_admitted_count >= 1 and rt.git_apply_check_ok and pt.is_file()
                            and len(rt.exported_patch_sha256 or "") == 64 and git_apply_check(pt).returncode == 0
                            and ep.select_turing_winner(rt.archive, "mul_mat_vecq", "q8_0", 4096, 1, 14336, min_speedup_pct=5.0, require_hardware=False) is not None
                            and ep.select_turing_winner(rt.archive, "mul_mat_vecq", "q8_0", 4096, 1, 14336, min_speedup_pct=5.0, require_hardware=True) is None)

    def test_separate_ceiling_denominators_non_conflated(self) -> None:
        prof = dp.get_device_profile("intel_uhd_gen9")
        d0 = fw.diagnose_ceiling_gap(prof, "mul_mm_scalar", "q4_K", 4096, 64, 4096, 18000.0)
        da = fw.diagnose_ceiling_gap(prof, "mul_mm_scalar", "q4_K", 4096, 64, 4096, 18000.0, measured_stream_bw_gbs=38.0, native_roof_bw_gbs=41.0)
        self.assertEqual((d0.measured_stream_bw_gbs, d0.achieved_vs_measured_stream_bw_pct, d0.native_roof_bw_gbs,
                          d0.achieved_vs_native_roof_bw_pct, d0.sol_denominator_basis, d0.spec_bw_gbs,
                          da.spec_bw_gbs, da.measured_stream_bw_gbs, da.native_roof_bw_gbs),
                         (None, None, None, None, "device_spec_roofline", prof.peak_bw_gbs, 45.0, 38.0, 41.0))
        for got, denom in ((da.achieved_vs_spec_bw_pct, 45.0), (da.achieved_vs_measured_stream_bw_pct or 0.0, 38.0), (da.achieved_vs_native_roof_bw_pct or 0.0, 41.0)):
            self.assertAlmostEqual(got, (da.achieved_bw_gbs / denom) * 100.0, places=6)
        self.assertNotAlmostEqual(da.achieved_vs_spec_bw_pct, da.achieved_vs_measured_stream_bw_pct or 0.0, places=3)
        self.assertNotAlmostEqual(da.achieved_vs_measured_stream_bw_pct or 0.0, da.achieved_vs_native_roof_bw_pct or 0.0, places=3)

    @unittest.skipUnless(HAS_GLSLC, "glslc/glslangValidator required for SPIR-V compilation")
    def test_pre_eval_formal_gate_rejections_block_evaluator(self) -> None:
        sealed, prof = _intel_sealed()
        cfg = make_cfg(max_generations=1, candidates_per_generation=1)
        diag = fw.diagnose_ceiling_gap(prof, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k, cfg.baseline_us)
        base_g, valid_cand, eval_calls = ks.baseline_genome(prof, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k), None, 0
        valid_cand = _gen9_cand(base_g)

        def never(*_a, **_k):
            nonlocal eval_calls
            eval_calls += 1
            raise AssertionError("Evaluator must not run when formal gate rejects")

        def run_one(cand, out_dir, **kw):
            rep, db, *_ = self._run_gen(sealed, prof, cfg, diag, base_g, cand, never, out_dir, **kw)
            self.assertEqual((rep.evaluated_count, rep.formal_rejected_count, rep.admitted_count, len(db.retained_candidates())), (0, 1, 0, 0))
            self.assertGreaterEqual(len(db.rejected_log), 1)
            return rep.outcomes[0]

        def hg_cb(g, p, cb, bb):
            c, b, ep_n = fw.build_candidate_proof_cert(g, p, cb, bb)
            c["status"], c["witnesses"]["host_guards"] = "host_guarded", ["needs_runtime_guard"]
            return c, b, ep_n

        def tamp_cb(g, p, cb, bb):
            c, b, ep_n = fw.build_candidate_proof_cert(g, p, cb, bb)
            c["artifacts"]["candidate_spv_sha256"] = ("0" if b.candidate_spv_sha256[0] != "0" else "1") + b.candidate_spv_sha256[1:]
            return c, b, ep_n

        def racy_tb(g, p, sha, shb):
            tr = fw.build_candidate_event_trace(g, p, sha, shmem_bytes=shb, m=cfg.m, n=cfg.n, k=cfg.k)
            tr.events = [replace(ev, barrier_phase=0, lane_id=1 if (ev.space == "shared" and ev.op == "load") else ev.lane_id)
                         for ev in tr.events if isinstance(ev, event_verifier.MemoryEvent)]
            return tr

        with tempfile.TemporaryDirectory() as td:
            spv_d = Path(td) / "spv"
            self.assertIn("unobservable_mutation:identical_to_baseline", run_one(fw.FlywheelCandidate("noop", "glsl_variant", replace(base_g, origin="mutated_copy")), spv_d).reasons)
            self.assertTrue(any(r.startswith("static_prefilter_failed:stage1_invariants") for r in run_one(fw.FlywheelCandidate("uvec4", "glsl_variant", replace(base_g, use_uvec4_q4k_a=1)), spv_d).reasons))
            self.assertTrue(any(r.startswith("static_prefilter_failed:stage2_shmem") for r in run_one(fw.FlywheelCandidate("shm", "glsl_variant", replace(base_g, bm=256, bn=256, bk=64, wm=64, wn=128, wmiter=2, tm=2, tn=2)), spv_d).reasons))
            for kw, pred in (({"cert_builder": hg_cb}, lambda r: "cert_status_not_proved" in r or "cert_rejected" in r),
                             ({"cert_builder": tamp_cb}, lambda r: "cert_rejected" in r),
                             ({"trace_builder": racy_tb}, lambda r: "event_not_proved" in r)):
                out = run_one(valid_cand, spv_d, **kw)
                self.assertTrue(out.formal_gate.prefilter is not None and out.formal_gate.prefilter.passed and any(pred(r) for r in out.reasons))
            with mock.patch("tools.sandrune.evolve.glsl_emitter.find_glslc", return_value=None):
                onc = run_one(valid_cand, Path(td) / "no_cc")
            self.assertTrue(onc.formal_gate.prefilter is not None and onc.formal_gate.prefilter.passed and not onc.formal_gate.passed
                            and any(r.startswith(("spirv_compile_exception", "baseline_spirv_failed", "candidate_spirv_failed")) for r in onc.reasons))
        self.assertEqual(eval_calls, 0)

    @unittest.skipUnless(HAS_GLSLC, "glslc/glslangValidator required for SPIR-V compilation")
    def test_post_eval_e2e_kill_gate_and_stop_criteria(self) -> None:
        sealed, prof = _intel_sealed()
        cfg = make_cfg(max_generations=1, candidates_per_generation=1, min_speedup_pct=5.0)
        diag = fw.diagnose_ceiling_gap(prof, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k, cfg.baseline_us)
        base_g = ks.baseline_genome(prof, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k)
        vc = _gen9_cand(base_g)

        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "spv"
            for sub, bm in (("unknown_spill_counter", make_abba_meas(diag, spills=None, reg_count=80)),
                            ("unknown_reg_counter", make_abba_meas(diag, spills=0, reg_count=None)),
                            ("spill", make_abba_meas(diag, spills=1, reg_count=140)),
                            ("parity_failed", make_abba_meas(diag, ab_parity_ok=False)),
                            ("non_regression", make_abba_meas(diag, speedup_pct=-12.0)),
                            ("speedup_below_threshold", make_abba_meas(diag, speedup_pct=2.0, random_control_speedup_pct=0.0)),
                            ("did_not_beat_random_control", make_abba_meas(diag, speedup_pct=10.0, random_control_speedup_pct=15.0))):
                rep, db, *_ = self._run_gen(sealed, prof, cfg, diag, base_g, vc, lambda *_a, m=bm: m, sd)
                self.assertTrue((rep.evaluated_count, rep.admitted_count, len(db.retained_candidates())) == (1, 0, 0)
                                and len(db.rejected_log) >= 1 and any(sub in r for r in rep.outcomes[0].reasons))

            def _kill(dev, op, qt, m, n, k, spd, extra=None):
                def _cb(arch):
                    rk = me.regime_key(dev, op, qt, m, n, k)
                    w = arch.best_entry(rk, feasible_only=True)
                    self.assertIsNotNone(w)
                    return [{"regime": rk, "genome_id": w.genome.genome_id(), "passed": False, "e2e_abba_speedup_pct": spd, **(extra or {})}]
                return _cb

            pp = Path(td) / "blocked.patch"
            rkg = fw.run_flywheel_loop(replace(cfg, candidates_per_generation=4, export_patch_path=pp),
                                       evaluator=fw._deterministic_self_test_evaluator, sealed_profile=sealed,
                                       e2e_kill_gate_evaluator=_kill("intel_uhd_gen9", cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k, -4.2,
                                                                     {"stock_us": 18000.0, "patched_us": 18756.0, "reason": "E2E regression on full model"}))
            self.assertTrue(rkg.db_admitted_count >= 1 and (rkg.e2e_kill_gate_updated, rkg.exported_patch_path, rkg.exported_patch_sha256, rkg.git_apply_check_ok, pp.exists()) == (1, None, None, None, False)
                            and ep.select_intel_gen9_winner(rkg.archive, cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k) is None)

            ts, _ = _turing_sealed()
            rnv = fw.run_flywheel_loop(make_cfg(op="mul_mat_vecq", quant_type="q8_0", n=1, k=14336, baseline_us=1500.0, max_generations=1,
                                                candidates_per_generation=4, export_patch_path=Path(td) / "bnv.patch", out_dir=sd),
                                       evaluator=lambda c, f, d: make_abba_meas(d, speedup_pct=18.0, reg_count=64, shmem_bytes=512),
                                       sealed_profile=ts, e2e_kill_gate_evaluator=_kill("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336, -1.5))
            self.assertTrue((rnv.e2e_kill_gate_updated, rnv.exported_patch_path) == (1, None)
                            and ep.select_turing_winner(rnv.archive, "mul_mat_vecq", "q8_0", 4096, 1, 14336) is None)

            calls = 0

            def cnt_ev(c, f, d):
                nonlocal calls
                calls += 1
                return make_abba_meas(d, speedup_pct=20.0)

            rf = fw.run_flywheel_loop(make_cfg(baseline_us=2800.0, target_sol_ratio=0.90, max_generations=3, candidates_per_generation=4), evaluator=cnt_ev, sealed_profile=sealed)
            ra = fw.run_flywheel_loop(make_cfg(baseline_us=10.0, target_sol_ratio=0.90, max_generations=3, candidates_per_generation=4), evaluator=cnt_ev, sealed_profile=sealed)
            self.assertEqual((rf.stopped_reason, rf.diagnosis.ceiling_proven, rf.diagnosis.roof_verdict, len(rf.generations),
                              ra.stopped_reason, ra.diagnosis.ceiling_reached, len(ra.generations), calls),
                             ("baseline_search_target_reached", False, "uncalibrated", 0, "roof_calibration_anomaly_over_100", False, 0, 0))
            rc = fw.run_flywheel_loop(make_cfg(target_sol_ratio=0.16, max_generations=4, candidates_per_generation=2, out_dir=sd),
                                      evaluator=fw._deterministic_self_test_evaluator, sealed_profile=sealed)
            rst = fw.run_flywheel_loop(make_cfg(target_sol_ratio=0.95, min_speedup_pct=5.0, max_generations=5, candidates_per_generation=2, stagnation_limit=2, out_dir=sd),
                                       evaluator=lambda c, f, d: make_abba_meas(d, speedup_pct=1.0, reg_count=84), sealed_profile=sealed)
            self.assertTrue((rc.stopped_reason, len(rc.generations)) == ("search_target_reached", 1) and rc.best_sol_ratio >= 0.16
                            and (rst.stopped_reason, len(rst.generations), rst.db_admitted_count) == ("stagnation_early_abort", 2, 0))

    def test_strict_validation_cli_and_p1_p2_astra_regressions(self) -> None:
        prof = dp.get_device_profile("intel_uhd_gen9")
        assert_all_raise(self, ValueError, lambda x: make_cfg(baseline_us=x), (float("nan"), float("inf"), float("-inf"), False))
        assert_all_raise(self, ValueError, lambda x: fw.diagnose_ceiling_gap(prof, "mul_mm_scalar", "q4_K", 4096, 64, 4096, 18000.0, measured_stream_bw_gbs=x), (float("nan"), float("inf"), float("-inf")))
        assert_all_raise(self, ValueError, lambda **kw: make_cfg(**kw), (
            {"m": True}, *[{"max_vram_mib": v} for v in (float("nan"), float("inf"), float("-inf"), True, False, 0.0, -10.0)],
            *[{"use_glslc_opt": v} for v in ("false", "true", 1, 0)],
        ), unpack="**")
        bm = fw.AbbaMeasurement(True, 18000.0, 15000.0, True, True, True, spills=True, reg_count=80, shmem_bytes=4096)  # type: ignore[arg-type]
        assert_all_raise(self, ValueError, fw.validate_abba_measurement, (bm, replace(bm, spills=0, nmse=float("nan"))))
        if HAS_GLSLC:
            p = run_py_mod("tools.sandrune.evolve.flywheel", "--self-test", "--json")
            pl = json.loads(p.stdout, parse_constant=reject_json_constant)
            self.assertTrue(p.returncode == 0 and p.stdout.isascii() and pl["db_admitted_count"] >= 1 and pl["git_apply_check_ok"] and len(pl["exported_patch_sha256"]) == 64)

        sealed_i, _ = _intel_sealed()
        prof_i = fw.bootstrap_target_profile(sealed_profile=sealed_i)[1]
        cfg_ok = make_cfg(max_vram_mib=140.0, use_glslc_opt=True)
        self.assertEqual((cfg_ok.max_vram_mib, cfg_ok.use_glslc_opt), (140.0, True))

        ap = fw.bootstrap_target_profile(sealed_profile=bs.seal_runtime_profile(bs.get_reference_probe("adreno830")))[1]
        self.assertTrue(ap.name.startswith("unseen_") and dp.resolve_device_profile(ap.name).name == ap.name)
        ab_b = ks.baseline_genome(ap, "mul_mm_scalar", "q4_K", 1024, 32, 1024)
        ab_c = replace(ab_b, k_loop_unroll=0, origin="seeded")
        fem = make_emitted_stub(ab_c.genome_id(), Path("/tmp/fake_unseen.spv"), spec_constants=[128, 32, 32, 32, 16, 16, 1, 2, 2, 1, 64, 1, 12])
        mj = {"mode": "abba", "device_name": ap.device_name, "vendor_id": ap.vulkan_vendor_id, "vram_peak_mib": 32.0,
              "ab_parity_ok": True, "max_ab_diff": 0.001, "speedup_pct": 15.0, "samples_a_us": [1150.0, 1152.0], "samples_b_us": [1000.0, 1001.0],
              "a": {"parity_ok": True, "nmse": 1e-6, "reg_count": 64, "shmem_bytes": 4096, "stack_bytes": 0, "spill_count": 0, "dispatch_width": 32, "median_us": 1150.0, "gflops": 100.0},
              "b": {"parity_ok": True, "nmse": 1e-6, "reg_count": 56, "shmem_bytes": 4096, "stack_bytes": 0, "spill_count": 0, "dispatch_width": 32, "median_us": 1000.0, "gflops": 115.0}}
        with mock.patch("tools.sandrune.evolve.hardware_eval.ensure_remote_vk_runner", return_value="/tmp/vk_runner"), \
                mock.patch("tools.sandrune.evolve.hardware_eval._upload_spv", return_value="/tmp/fake.spv"), \
                mock.patch("tools.sandrune.evolve.hardware_eval.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(mj), stderr="")) as rn:
            r1 = he.run_remote_abba(ab_b, fem, ab_c, fem, 1024, 32, 1024, profile=ap)
            self.assertTrue(r1.ok and abs(r1.speedup_pct - 15.0) < 1e-6 and he.run_remote_abba(ab_b, fem, ab_c, fem, 1024, 32, 1024).ok)
            rn.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(dict(mj, device_name="NVIDIA GeForce RTX 2060", vendor_id=0x10DE)), stderr="")
            with self.assertRaisesRegex(RuntimeError, "does not match the probed profile"):
                he.run_remote_abba(ab_b, fem, ab_c, fem, 1024, 32, 1024)

        bj = {"ab_parity_ok": True, "max_ab_diff": 0.0, "speedup_pct": 20.0, "samples_a_us": [1000.0], "samples_b_us": [800.0],
              "a": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 1000.0, "gflops": 10.0},
              "b": {"parity_ok": True, "nmse": 0.0, "shmem_bytes": 1024, "median_us": 800.0, "gflops": 12.0}}
        assert_all_raise(self, ValueError, lambda d: he.parse_abba_result_json(d, 10.0), (
            {**bj, "ab_parity_ok": "false"}, {**bj, "a": {**bj["a"], "shmem_bytes": True}}, {**bj, "samples_a_us": [0.0], "a": {**bj["a"], "median_us": 0.0}}))

        diag_i = fw.diagnose_ceiling_gap(prof_i, "mul_mm_scalar", "q4_K", 4096, 64, 4096, 18000.0)
        base_i = ks.baseline_genome(prof_i, "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        cand_i = _gen9_cand(base_i, "cand_valid")
        fgs = make_fg_stub("cand_valid", emitted=fem, baseline_spv_sha256="a" * 64)
        for ma, mb in ((0.0, 900.0), (1000.0, -5.0), (float("nan"), 900.0)):
            with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=make_abba_result(a_median_us=ma, b_median_us=mb, b_reg_count=56, vram_peak_mib=32.0)), self.assertRaises(ValueError):
                fw._eval_candidate_remote_abba(cand_i, fgs, diag_i, cfg_ok, base_i, profile=prof_i)
        with self.assertRaises(ValueError):
            he.run_remote_abba(base_i, fem, cand_i.genome, fem, 4096, 64, 4096, profile=prof_i, env_overrides=(("GGML_VK_MM_WIDE_P16", "0"),))
        if not HAS_GLSLC:
            return

        with tempfile.TemporaryDirectory() as td:
            sd, ec = Path(td) / "spv", 0

            def no_eval(*_a, **_k):
                nonlocal ec
                ec += 1
                raise AssertionError("Formal gate must block evaluator")

            def run1(c, *, qt="q4_K", cb=None, fwd=None):
                bg = ks.baseline_genome(prof_i, "mul_mm_scalar", qt, 4096, 64, 4096)
                rep, *_ = self._run_gen(sealed_i, prof_i, make_cfg(quant_type=qt, max_generations=1, candidates_per_generation=1),
                                        fw.diagnose_ceiling_gap(prof_i, "mul_mm_scalar", qt, 4096, 64, 4096, 18000.0), bg, c, no_eval, sd, cert_builder=cb, forwarded_env_keys=fwd)
                self.assertEqual((rep.evaluated_count, rep.formal_rejected_count), (0, 1))
                return rep.outcomes[0]

            bq8 = ks.baseline_genome(prof_i, "mul_mm_scalar", "q8_0", 4096, 64, 4096)
            for ce, kw, nd in ((fw.FlywheelCandidate("e1", "dispatch_env", base_i, env_overrides=(("GGML_VK_AGX_ID_BK", "64"),)), {}, "unapplicable_env_override"),
                               (fw.FlywheelCandidate("e2", "dispatch_env", base_i, env_overrides=(("GGML_VK_MM_WIDE_P16", "0"),)), {"fwd": {"GGML_VK_MM_WIDE_P16"}}, "unapplicable_env_override"),
                               (fw.FlywheelCandidate("e3", "dispatch_env", bq8, env_overrides=(("GGML_VK_MM_WIDE_P16", "0"),)), {"qt": "q8_0", "fwd": frozenset()}, "unforwarded_env_override")):
                self.assertTrue(any(nd in r for r in run1(ce, **kw).reasons))
            self.assertTrue(any("cert_rejected" in r for r in run1(cand_i, cb=lambda g, p, _c, _b: fw.build_candidate_proof_cert(g, p, b"\x03\x02\x23\x07\x00\x00\x01\x00" + b"\x11" * 32, b"\x03\x02\x23\x07\x00\x00\x01\x00" + b"\x22" * 32)).reasons))
            fcor = sd / "corrupt_stub.spv"
            fcor.parent.mkdir(parents=True, exist_ok=True)
            fcor.write_bytes(b"\x03\x02\x23\x07\x00\x00\x00\x00")
            with mock.patch("tools.sandrune.evolve.flywheel.emit_and_compile", return_value=make_emitted_stub(cand_i.genome.genome_id(), fcor, workgroup_size=(256, 1, 1), wg_denoms=(128, 64, 1), spv_sha256="b" * 64)):
                self.assertTrue(any("corrupt_or_mismatched_spv" in r for r in run1(cand_i).reasons))
            self.assertEqual(ec, 0)

            for tag, m_bad in (("invalid_zero_reg_counter", make_abba_meas(diag_i, reg_count=0)),
                               ("missing_ci95_bounds", make_abba_meas(diag_i, omit_ci=True)),
                               ("random_control_not_completed", make_abba_meas(diag_i, random_control_completed=False))):
                r, *_ = self._run_gen(sealed_i, prof_i, cfg_ok, diag_i, base_i, cand_i, lambda *_a, m=m_bad: m, sd)
                self.assertTrue(r.admitted_count == 0 and any(tag in x for x in r.outcomes[0].reasons))

            rk_i = me.regime_key("intel_uhd_gen9", "mul_mm_scalar", "q4_K", 4096, 64, 4096)
            rr, _, ar, *_ = self._run_gen(sealed_i, prof_i, cfg_ok, diag_i, base_i, cand_i, lambda *_a: make_abba_meas(diag_i, reg_count=84), sd)
            self.assertTrue(rr.admitted_count == 1 and (ar.best_entry(rk_i).eval_kind, ar.abba_receipts[rk_i]["eval_kind"]) == ("replay", "replay")
                            and ep.select_intel_gen9_winner(ar, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True) is None
                            and ep.select_intel_gen9_winner(ar, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=False) is not None)

            rn, _, an, *_ = self._run_gen(sealed_i, prof_i, cfg_ok, diag_i, base_i, cand_i, lambda *_a: make_abba_meas(diag_i, reg_count=84, stack_bytes=None, shmem_bytes=None), sd)
            self.assertEqual(rn.admitted_count, 1)
            np_f = Path(td) / "null_counters_arch.json"
            an.save(np_f)
            for a_c in (an, fw.ConstrainedMapElitesArchive.load(np_f)):
                be = a_c.best_entry(rk_i)
                self.assertTrue(be is not None and be.stack_bytes is None and be.shmem_bytes is None)

            el = ge.emit_and_compile(cand_i.genome, profile=prof_i, out_dir=sd)
            self.assertTrue(el.spirv_valid)
            el.spv_path.write_bytes(b"\x03\x02\x23\x07\x00\x00\x00\x00")
            rco, *_ = self._run_gen(sealed_i, prof_i, cfg_ok, diag_i, base_i, cand_i, no_eval, sd)
            self.assertTrue((rco.evaluated_count, rco.formal_rejected_count) == (0, 1) and any("ERR_CORRUPT_CACHED_SPIRV" in r for r in rco.outcomes[0].reasons))

            rhi, _, ahi, *_ = self._run_gen(sealed_i, prof_i, cfg_ok, diag_i, base_i, cand_i, lambda *_a: make_abba_meas(diag_i, reg_count=84, stack_bytes=None, eval_source="remote_ssh:gpu-worker:gpu0"), sd)
            self.assertTrue(rhi.admitted_count == 1 and ep.select_intel_gen9_winner(ahi, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True) is None)
            rhw, _, ahw, *_ = self._run_gen(sealed_i, prof_i, cfg_ok, diag_i, base_i, cand_i,
                                            lambda *_a: make_abba_meas(diag_i, reg_count=84, stack_bytes=None, eval_source="remote_ssh:gpu-worker:gpu0",
                                                                       random_control_evals=8, random_control_budget=8, random_control_ok=True, random_control_parity_ok=True), sd)
            self.assertTrue(rhw.admitted_count == 1 and ep.select_intel_gen9_winner(ahw, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True) is not None)
            ahw.abba_receipts[rk_i]["random_search_control"] = {"completed": True}
            self.assertIsNone(ep.select_intel_gen9_winner(ahw, "mul_mm_scalar", "q4_K", 4096, 64, 4096, require_hardware=True))

            for mode in ("flip", "trunc"):
                efw = ge.emit_and_compile(cand_i.genome, profile=prof_i, out_dir=sd)
                self.assertTrue(efw.spirv_valid)
                ob = efw.spv_path.read_bytes()
                if mode == "flip":
                    efw.spv_path.write_bytes(patch_spv_opconst(ob))
                else:
                    efw.spv_path.write_bytes(ob[:-4])
                    efw.glsl_path.unlink()
                ge._SPIRV_VAL_CACHE.clear()
                fgr = fw.verify_candidate_static_and_formal(cand_i, prof_i, base_genome=base_i, m=4096, n=64, k=4096, out_dir=sd)
                self.assertTrue(not fgr.passed and fgr.cert_status != "proved" and any("ERR_CORRUPT_CACHED_SPIRV" in r for r in fgr.reasons))
            _ = cert_checker

    def test_macos_portability_roof_calibration_and_missing_pipeline_stats(self) -> None:
        raw_a = make_raw_m1_probe()
        cal_a = bs.calibrate_probe_with_roof(raw_a, {"schema_version": "sandrunes.silicon_roof.v1", "stream_read_gbs": 35.29, "peak_fp32_gflops": 1809.84})
        self.assertAlmostEqual(cal_a.peak_bw_gbs, 35.29, places=2)
        self.assertAlmostEqual(cal_a.peak_fp16_tflops, 1.80984, places=4)
        assert_all_raise(self, ValueError, lambda r: bs.calibrate_probe_with_roof(raw_a, r), (
            {"schema_version": "bad", "stream_read_gbs": 35.0, "peak_fp32_gflops": 1800.0},
            {"schema_version": "sandrunes.silicon_roof.v1", "stream_read_gbs": 0.0, "peak_fp32_gflops": 1800.0},
        ))
        su = bs.seal_runtime_profile(raw_a)
        pu = fw.verify_sealed_profile(su)[0]
        du = fw.diagnose_ceiling_gap(pu, "mul_mm_scalar", "q4_K", 2048, 64, 2048, 611.33, target_sol_ratio=0.95)
        dc = fw.diagnose_ceiling_gap(pu, "mul_mm_scalar", "q4_K", 2048, 64, 2048, 611.33, target_sol_ratio=0.95, measured_peak_tflops=1.81)
        self.assertTrue((du.roof_verdict, du.ceiling_reached, dc.roof_verdict, dc.ceiling_reached) == ("uncalibrated", False, "uncalibrated", False)
                        and dc.sol_score.sol_ratio < 0.55 and he._vk_env_and_device_args(0, profile=pu) == ("", ["--device-index", "0"])
                        and he._expected_vendor_token(0, pu) == "Apple" and "sysctl -n hw.memsize" in he._uma_mem_probe_cmd()
                        and "Pages purgeable" not in he._uma_mem_probe_cmd() and r"sub(/^.*\//" in he._ps_conflict_filter(0))

        sc = bs.seal_runtime_profile(cal_a)
        pc = fw.verify_sealed_profile(sc)[0]
        bm1 = ks.baseline_genome(pc, "mul_mm_scalar", "q4_K", 2048, 64, 2048)
        cm1 = fw.FlywheelCandidate("m1_ms", "glsl_variant", replace(bm1, block_size=512, bm=128, bn=64, bk=64, wm=64, wn=8, wmiter=2, tm=2, tn=2, f16acc=1, load_unroll=1))
        dm1 = fw.diagnose_ceiling_gap(pc, "mul_mm_scalar", "q4_K", 2048, 64, 2048, 611.33, target_sol_ratio=0.95)
        mms = fw.AbbaMeasurement(ok=True, baseline_us=611.33, candidate_us=503.20, a_parity_ok=True, b_parity_ok=True, ab_parity_ok=True,
                                 spills=None, reg_count=None, shmem_bytes=None, stack_bytes=None, nmse=4e-5, max_abs=0.002, gflops=1067.0,
                                 ci95_low_pct=8.73, ci95_high_pct=21.32, random_control_speedup_pct=0.0, random_control_completed=True,
                                 random_control_budget=18, eval_source="remote_ssh:gpu-node-01:gpu0")
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            cfgs = make_cfg(m=2048, k=2048, baseline_us=611.33, min_speedup_pct=2.0, compile_spirv=True)
            rs, *_ = self._run_gen(sc, pc, cfgs, dm1, bm1, cm1, lambda *_a: mms, sd)
            self.assertTrue(rs.admitted_count == 0 and "unknown_spill_counter" in rs.outcomes[0].reasons)
            cfgm = replace(cfgs, allow_missing_pipeline_stats=True)
            rm, _, am, *_ = self._run_gen(sc, pc, cfgm, dm1, bm1, cm1, lambda *_a: mms, sd)
            self.assertEqual(rm.admitted_count, 1)
            ap = sd / "arch_m1.json"
            am.save(ap)
            be = fw.ConstrainedMapElitesArchive.load(ap).best_entry(fw.regime_key(pc.name, "mul_mm_scalar", "q4_K", 2048, 64, 2048))
            self.assertTrue(be is not None and be.reg_count is None and be.stack_bytes is None)
            for mr in (replace(mms, ci95_low_pct=-0.5), replace(mms, stack_bytes=16)):
                self.assertEqual(self._run_gen(sc, pc, cfgm, dm1, bm1, cm1, lambda *_a, m=mr: m, sd)[0].admitted_count, 0)

        self.assertTrue(abs(dc.spec_fp16_tflops - 0.5) < 1e-4 and abs((dc.measured_peak_tflops or 0.0) - 1.81) < 1e-4
                        and dc.sol_denominator_basis == "measured_peak_tflops_roofline" and dc.achieved_vs_spec_compute_pct > 170.0
                        and (dc.achieved_vs_measured_compute_pct or 999.0) < 55.0)
        rcl = fw.run_flywheel_loop(make_cfg(m=2048, k=2048, baseline_us=611.33, target_sol_ratio=0.95, min_speedup_pct=2.0,
                                            max_generations=3, candidates_per_generation=1, stagnation_limit=3, compile_spirv=True,
                                            measured_peak_tflops=1.81, allow_missing_pipeline_stats=True),
                                   sealed_profile=su, evaluator=lambda *_a: mms)
        self.assertTrue(rcl.stopped_reason != "search_target_reached" and rcl.best_sol_ratio < 0.95)

        cfgrc = make_cfg(m=2048, k=2048, baseline_us=611.33, min_speedup_pct=2.0, max_generations=1, candidates_per_generation=2,
                         compile_spirv=True, eval_host=he.REMOTE_HOST, eval_gpu_index=0)
        fab = make_abba_result(ok=False, a_parity_ok=False, b_parity_ok=False, ab_parity_ok=False, a_nmse=1.0, b_nmse=1.0, max_ab_diff=1.0,
                               a_reg_count=None, b_reg_count=None, a_shmem_bytes=None, b_shmem_bytes=None, a_median_us=600.0, b_median_us=600.0,
                               a_gflops=100.0, b_gflops=100.0, speedup_pct=0.0, ci95_low_pct=-1.0, ci95_high_pct=1.0, error="forced_fail")
        oab = make_abba_result(a_median_us=600.0, b_median_us=590.0, a_gflops=100.0, b_gflops=101.7, speedup_pct=1.7, ci95_low_pct=0.5, ci95_high_pct=2.5)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=fab):
                self.assertIsNone(fw._run_remote_random_control(profile=pc, base_genome=bm1, config=cfgrc, out_dir=Path(td)))
            with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=oab) as mab:
                rco = fw._run_remote_random_control(profile=pc, base_genome=bm1, config=cfgrc, out_dir=Path(td))
            self.assertTrue(rco is not None and (mab.call_count, rco.completed, rco.ok, rco.parity_ok, rco.evals_used, rco.budget) == (2, True, True, True, 2, 2))

        with mock.patch.object(he, "get_remote_vk_icd", return_value="/Library/Application Support/icd.json; id"):
            eq, aq = he._vk_env_and_device_args(0, profile=pc)
            self.assertTrue("'/Library/Application Support/icd.json; id'" in eq and aq == ["--device-index", "0"])
        with mock.patch.object(he, "get_remote_vk_icd", return_value=""):
            nvp = fw.get_device_profile("nvidia_turing")
            en0, an0 = he._vk_env_and_device_args(0, profile=nvp)
            self.assertTrue("nvidia_icd.json" in en0 and an0 == ["--device-match", "NVIDIA"] and he._expected_vendor_token(0, nvp) == "NVIDIA"
                            and he._vk_env_and_device_args(1, profile=pc) == ("", ["--device-index", "1"]) and he._expected_vendor_token(1, pc) == "Apple")

        slu0 = ge.emit_glsl_source(replace(bm1, load_unroll=0), pc)[0]
        self.assertEqual((slu0.count("[[unroll]] for (uint l = loadstride_b; l < BN; l += loadstride_b)"),
                          slu0.count("[[dont_unroll]] for (uint l = loadstride_b; l < BN; l += loadstride_b)")), (0, 1))

        nvp = fw.get_device_profile("nvidia_turing")
        bnv = ks.baseline_genome(nvp, "mul_mm_cm1", "q8_0", 4096, 512, 14336)
        cnv = fw.FlywheelCandidate("cand_nv_spills", "glsl_variant", bnv, rationale="test")
        fgnv = make_fg_stub("cand_nv_spills", emitted=mock.MagicMock())
        cfgnv = make_cfg(op="mul_mm_cm1", quant_type="q8_0", n=512, k=14336, baseline_us=1000.0, eval_host=he.REMOTE_HOST, eval_gpu_index=0)
        for sb, es in ((0, 0), (None, None), (16, 4)):
            ab = make_abba_result(a_reg_count=162, b_reg_count=104, a_shmem_bytes=32768, b_shmem_bytes=35840, b_median_us=875.0,
                                  a_gflops=9000.0, b_gflops=10285.0, speedup_pct=14.28, b_spill_count=None, b_stack_bytes=sb)
            with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=ab):
                mo = fw._eval_candidate_remote_abba(cnv, fgnv, mock.MagicMock(), cfgnv, bnv, profile=nvp)
            self.assertEqual(mo.spills, es)
            if sb == 0:
                self.assertEqual(mo.stack_bytes, 0)

    def test_remote_abba_failure_cold_pool_and_residency_anomaly(self) -> None:
        prof = fw.get_device_profile("amd_rdna2")
        bfp = ks.baseline_genome(prof, "mul_mat_vec_fp", "q3_K", 4096, 1, 14336)
        cfp = fw.FlywheelCandidate("rdna2_q3k_fail_test", "glsl_variant", replace(bfp, num_rows=4), generation=1)
        cfg = make_cfg(op="mul_mat_vec_fp", quant_type="q3_K", n=1, k=14336, baseline_us=620.0, eval_host="gpu-worker", eval_gpu_index=0, compile_spirv=False)
        diag = fw.diagnose_ceiling_gap(prof, "mul_mat_vec_fp", "q3_K", 4096, 1, 14336, 620.0)
        fg = make_fg_stub(cfp.candidate_id, emitted=make_emitted_stub("stub_fp", Path("/tmp/stub_fp.spv"), spec_constants=[128, 4, 1], wg_denoms=(4, 1, 1)))
        fab = make_abba_result(ok=False, a_parity_ok=False, b_parity_ok=False, ab_parity_ok=False, a_nmse=1.0, b_nmse=1.0,
                               a_reg_count=None, b_reg_count=None, a_shmem_bytes=None, b_shmem_bytes=None, a_median_us=0.0,
                               b_median_us=0.0, a_gflops=0.0, b_gflops=0.0, speedup_pct=0.0, ci95_low_pct=0.0, ci95_high_pct=0.0,
                               vram_peak_mib=64.0, error="vk_runner failed: unsupported quant or OOM")
        with mock.patch("tools.sandrune.evolve.flywheel.run_remote_abba", return_value=fab):
            meas = fw._eval_candidate_remote_abba(cfp, fg, diag, cfg, bfp, profile=prof)
        fw.validate_abba_measurement(meas)
        self.assertEqual((meas.ok, meas.error, meas.baseline_us, meas.candidate_us, meas.speedup_pct(), meas.to_dict()["error"]),
                         (False, "vk_runner failed: unsupported quant or OOM", diag.baseline_us, diag.baseline_us, 0.0, "vk_runner failed: unsupported quant or OOM"))
        self.assertEqual((he._runner_op_name(bfp), he._runner_op_name(ks.baseline_genome(prof, "mul_mat_vecq", "q4_K", 4096, 1, 14336)),
                          he._runner_op_name(ks.baseline_genome(prof, "mul_mm_scalar", "q4_K", 4096, 512, 14336))),
                         ("mul_mat_vec_fp", "mul_mat_vecq", "mul_mm"))
        for qt in ("q3_K", "q2_K", "iq4_xs", "f16"):
            gq = ks.baseline_genome(prof, "mul_mat_vec_fp", qt, 4096, 1, 14336)
            sq, dq, tq, _ = ge.emit_glsl_source(gq, prof)
            self.assertTrue(f"DATA_A_{qt.upper()}=1" in dq and tq == "vulkan1.2" and len(sq) > 100)
            if qt == "f16":
                self.assertTrue("F16_VEC8=1" in dq and "F16_VEC8=1" not in ge.emit_glsl_source(replace(gq, use_hoist=0), prof)[1])

        ts, _ = _turing_sealed()
        for mv, eb in ((None, 128 << 20), (64.0, 56 << 20), (4.0, 9458176)):
            r = fw.run_flywheel_loop(make_cfg(op="mul_mat_vecq", n=1, baseline_us=10.0, measured_stream_bw_gbs=200.0, cold_pool_mib=128, max_vram_mib=mv, max_generations=1), sealed_profile=ts)
            self.assertEqual((r.stopped_reason, r.diagnosis.cold_pool_bytes, type(r.diagnosis.cold_pool_bytes)), ("roof_calibration_anomaly_over_100", eb, int))

        def _fgen(cb: Optional[int], sol: float):
            def _fn(**kw: Any):
                c, d = kw["candidates"][0], kw["diagnosis"]
                o = fw.CandidateOutcome(c, make_fg_stub(c.genome.genome_id(), cert_status="PASS", event_status="PASS"),
                                        make_abba_meas(d, speedup_pct=10.0, cold_pool_bytes=cb), None, True, True, ())
                return fw.GenerationReport(int(kw["generation"]), 1, 0, 1, c.genome.genome_id(), 10.0, sol, 0, (o,)), o, 10.0, sol
            return _fn

        for cpm, mb, sol, exp in ((128, None, 1.003, "roof_calibration_anomaly_over_100"), (0, None, 1.003, "roof_calibration_anomaly_over_100"),
                                  (256, 256 << 20, 1.003, "search_target_reached"), (256, 256 << 20, 1.006, "roof_calibration_anomaly_over_100")):
            with mock.patch.object(fw, "run_flywheel_generation", side_effect=_fgen(mb, sol)):
                self.assertEqual(fw.run_flywheel_loop(make_cfg(op="mul_mat_vecq", n=1, baseline_us=100.0, measured_stream_bw_gbs=200.0,
                                                               cold_pool_mib=cpm, target_sol_ratio=0.999, max_generations=2, candidates_per_generation=1), sealed_profile=ts).stopped_reason, exp)

        with tempfile.TemporaryDirectory() as td:
            ep_p = Path(td) / "anomalous.patch"
            cfge = make_cfg(op="mul_mat_vecq", n=1, baseline_us=100.0, measured_stream_bw_gbs=200.0, cold_pool_mib=128,
                            target_sol_ratio=0.999, max_generations=2, candidates_per_generation=1, export_patch_path=ep_p)
            with mock.patch.object(fw, "export_verified_flywheel_patch", side_effect=AssertionError("export must not run")), \
                    mock.patch.object(fw, "run_flywheel_generation", side_effect=_fgen(32 << 20, 1.003)):
                rms = fw.run_flywheel_loop(cfge, sealed_profile=ts)
            self.assertEqual((rms.stopped_reason, rms.exported_patch_path, ep_p.exists()), ("roof_calibration_anomaly_over_100", None, False))

            for order in (("anom_first", "normal_second"), ("normal_first", "anom_second")):
                po = Path(td) / f"order_{order[0]}.patch"
                cfgo = replace(cfge, max_generations=1, candidates_per_generation=2, export_patch_path=po)

                def _mord(cs, d, _o=order):
                    c0, c1 = cs[0], cs[1] if len(cs) > 1 else cs[0]
                    fg0 = make_fg_stub(c0.genome.genome_id(), cert_status="PASS", event_status="PASS")
                    oa = fw.CandidateOutcome(c0, fg0, make_abba_meas(d, speedup_pct=5.0, cold_pool_bytes=32 << 20),
                                             SimpleNamespace(admitted=False, candidate=None, sol_score=SimpleNamespace(sol_ratio=1.003), reasons=("roof_calibration_anomaly_over_100",)), False, False, ())
                    on = fw.CandidateOutcome(c1, fg0, make_abba_meas(d, speedup_pct=15.0, cold_pool_bytes=128 << 20),
                                             SimpleNamespace(admitted=True, candidate=None, sol_score=SimpleNamespace(sol_ratio=0.998), reasons=()), True, True, ())
                    return fw.GenerationReport(1, 2, 0, 1, c1.genome.genome_id(), 15.0, 0.998, 0, (oa, on) if _o[0] == "anom_first" else (on, oa)), on, 15.0, 0.998

                with mock.patch.object(fw, "run_flywheel_generation", side_effect=lambda **kw: _mord(kw["candidates"], kw["diagnosis"])):
                    ro = fw.run_flywheel_loop(cfgo, sealed_profile=ts)
                self.assertEqual((ro.stopped_reason, ro.exported_patch_path, po.exists()), ("roof_calibration_anomaly_over_100", None, False), order)


if __name__ == "__main__":
    unittest.main()
