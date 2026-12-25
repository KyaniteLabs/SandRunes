"""Comprehensive unittest suite for zero-knowledge unseen-chip bootstrap & unified gate."""
from __future__ import annotations

import copy, importlib.machinery, importlib.util, json, shutil, subprocess, sys, tempfile, unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

from tools.sandrune.evolve import bootstrap as bs, device_profiles as dp, unified_gate as ug
from tools.sandrune.evolve._test_helpers import REPO_ROOT, assert_all_raise, build_valid_proof_cert, build_valid_trace, resign_dict, run_py_mod
from tools.sandrune.sandrune_evolve import Candidate
from tools.sandrune.verify_spirv import cert_checker as cc, event_verifier as ev


def _admit(cid: str, island: str, profile: Any, cert: Dict[str, Any], trace: Any, **kw: Any):
    return ug.admit_evolved_candidate(**{**dict(
        candidate_id=cid, island=island, shape_regime="q1_0_decode_n1", kernel_family="q1_0_sb8_popcnt",
        profile=profile, cert=cert, trace=trace, measured_us=120.0, bytes_moved=8.0e6, flops=1.0e8), **kw})


def _meas(cid: str, island: str, regime: str, us: float, cert: Dict[str, Any], trace: Any,
          bindings: cc.ArtifactBindings, kf: str = "q1_0_sb8_popcnt", **kw: Any) -> Dict[str, Any]:
    return {"candidate_id": cid, "island": island, "shape_regime": regime, "kernel_family": kf, "cert": cert,
            "trace": trace, "measured_us": float(us), "bytes_moved": 7.68e6, "flops": 1.0e8,
            "compiler_ok": True, "numerical_pass": True, "non_regression_pass": True, "bindings": bindings, **kw}


def _std_cand(cid: str, island: str, regime: str, score: float, kf: str = "q4_0_sg2", **kw: Any) -> Candidate:
    return Candidate(**{**dict(
        candidate_id=cid, island=island, shape_regime=regime, kernel_family=kf,
        metrics={"island_score": float(score), "aggregate_score": float(score)},
        cert_status="proved", event_status="proved", compiler_ok=True, numerical_pass=True,
        spills=0, max_allowed_spills=0, non_regression_pass=True), **kw})


def _run_ucli(subcmd: str, prof_p: Path, island: str, cert_p: Path, trace_p: Path, *extra: str):
    return run_py_mod("tools.sandrune.evolve", subcmd, "--profile", str(prof_p), "--island", island,
                      "--cert", str(cert_p), "--trace", str(trace_p), "--measured-us", "120.0",
                      "--bytes-moved", "8000000", "--flops", "100000000", *extra, "--json",
                      env_extra={"PYTHONDONTWRITEBYTECODE": "1"})


class TestZeroKnowledgeBootstrap(unittest.TestCase):
    def test_unseen_chip_synthesis_occupancy_and_cpu_arbitration(self) -> None:
        for name, exp_w in (("adreno830", "gpu"), ("mali_immortalis_g720", "gpu"), ("rabbit_r1_pvr", "cpu_neon"), ("apple_m4_kk", "gpu")):
            with self.subTest(fixture=name):
                self.assertIn(name, bs.REFERENCE_PROBES)
                probe = bs.get_reference_probe(name)
                prof = bs.synthesize_device_profile(probe)
                occ = dp.compute_occupancy(prof, min(128, prof.max_workgroup_size), min(48, prof.max_regs_per_thread), min(4096, prof.max_shmem_bytes))
                arb = bs.arbitrate_cpu_fallback(prof, probe)
                self.assertTrue(probe.probe_version == bs.PROBE_VERSION and occ.active_warps_per_sm > 0 and occ.occupancy > 0
                                and arb["overall_winner"] == exp_w and all(arb["regimes"][r]["winner"] == exp_w for r in ("decode_q1", "decode_kquant", "prefill")))
                if name == "rabbit_r1_pvr":
                    self.assertTrue(arb["cpu_fallback_active"])

        base_p = bs.get_reference_probe("rabbit_r1_pvr")
        ren = replace(base_p, device_name="Completely Unknown Mystery Silicon XYZ999", vulkan_vendor_id=0x9999)
        p0, p1 = bs.synthesize_device_profile(base_p), bs.synthesize_device_profile(ren)
        self.assertEqual((p0.peak_bw_gbs, p0.peak_fp16_tflops, p0.max_shmem_bytes, p1.vendor, bs.arbitrate_cpu_fallback(p1, ren)["overall_winner"]),
                         (p1.peak_bw_gbs, p1.peak_fp16_tflops, p1.max_shmem_bytes, "vk_0x9999", "cpu_neon"))

        hp = bs.probe_host_device(enable_vulkaninfo=False, cpu_arch="avx2")
        hprof = bs.synthesize_device_profile(hp)
        harb = bs.arbitrate_cpu_fallback(hprof, hp, cpu_arch="avx2")
        self.assertEqual((hp.device_type, hp.cpu_isa, hprof.is_cpu, harb["cpu_island"], harb["overall_winner"], harb["cpu_fallback_active"]),
                         ("cpu", "avx2", True, "cpu_avx2", "cpu_avx2", True))

    def test_sealed_profile_tamper_and_fail_closed_validation(self) -> None:
        probe = bs.get_reference_probe("adreno830")
        sealed = bs.seal_runtime_profile(probe)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "adreno830.profile.json"
            bs.save_sealed_profile(p, sealed)
            gp, cp, lp, arb, raw = bs.load_sealed_profile(p)
            self.assertEqual((gp.name, cp.name, lp.device_name, arb["overall_winner"], raw["profile_version"]),
                             (sealed["profile"]["name"], "cpu_neon", probe.device_name, "gpu", bs.PROFILE_VERSION))
            for lbl, mut, res in (
                ("mut_bw", lambda d: d["profile"].__setitem__("peak_bw_gbs", 999.0), False),
                ("bad_sha", lambda d: d.__setitem__("profile_sha256", "0" * 64), False),
                ("missing_arb", lambda d: d.pop("arbitration"), False),
                ("bad_ver", lambda d: d.__setitem__("profile_version", "sandrunes.device_profile.v99"), True),
                ("str_bool", lambda d: d["profile"].__setitem__("int_dot_product", "false"), True),
                ("f2i", lambda d: d["profile"].__setitem__("peak_bw_gbs", 77), True),
                ("i2f", lambda d: d["profile"].__setitem__("sm_count", 12.0), True),
                ("zero_sm", lambda d: d["profile"].__setitem__("sm_count", 0), True),
                ("neg_shm", lambda d: d["profile"].__setitem__("max_shmem_bytes", -1), True),
            ):
                with self.subTest(tamper=lbl), self.assertRaises(ValueError):
                    m = copy.deepcopy(sealed)
                    mut(m)
                    bs.verify_sealed_profile(resign_dict(m) if res else m)
            nan_p, inf_p = Path(td) / "nan.json", Path(td) / "probe_inf.json"
            nan_p.write_text(p.read_text(encoding="utf-8").replace("76.8", "NaN", 1), encoding="utf-8")
            inf_p.write_text(json.dumps(probe.to_dict(), allow_nan=False).replace("76.8", "Infinity", 1), encoding="utf-8")
            with self.assertRaises(ValueError):
                bs.load_sealed_profile(nan_p)
            with self.assertRaises(ValueError):
                bs.load_probe_json(inf_p)


class TestSOLAndUnifiedGate(unittest.TestCase):
    def test_compute_sol_score_memory_compute_and_rejections(self) -> None:
        prof = bs.synthesize_device_profile(bs.get_reference_probe("adreno830"))
        sm, sc = ug.compute_sol_score(1250.0, 76.8e6, 4.8e8, prof), ug.compute_sol_score(2000.0, 76.8e4, 4.8e9, prof)
        self.assertEqual((sm.bound_regime, sc.bound_regime), ("memory_bound", "compute_bound"))
        for g, e in ((sm.mem_bound_us, 1000.0), (sm.roofline_us, 1000.0), (sm.sol_ratio, 0.8), (sm.sol_pct, 80.0),
                     (sm.headroom_pct, 20.0), (sc.sol_pct, 50.0), (sc.headroom_pct, 50.0)):
            self.assertAlmostEqual(g, e, places=6)
        assert_all_raise(self, ValueError, lambda m, b, f: ug.compute_sol_score(m, b, f, prof), (
            (0.0, 100.0, 100.0), (-1.0, 100.0, 100.0), (float("nan"), 100.0, 100.0), (float("inf"), 100.0, 100.0),
            (10.0, -5.0, 100.0), (10.0, 100.0, -1.0), (10.0, 0.0, 0.0), (10.0, float("nan"), 100.0), (True, 100.0, 100.0),
        ), unpack="*")
        with self.assertRaises(ValueError):
            ug.compute_sol_score(10.0, 100.0, 100.0, replace(prof, peak_bw_gbs=0.0))

    def test_unified_gate_admits_proved_and_rejects_all_failure_modes(self) -> None:
        gp, cpu_p, _, _ = bs.verify_sealed_profile(bs.seal_runtime_profile(bs.get_reference_probe("apple_m4_kk")))
        cert, bindings = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = build_valid_trace(bindings.candidate_spv_sha256 or "")
        ok_v = _admit("cand_proved_ok", gp.name, gp, cert, trace, baseline_us=140.0, spills=0, max_allowed_spills=0,
                      compiler_ok=True, numerical_pass=True, non_regression_pass=True, bindings=bindings,
                      expected_cert_profile="apple_agx_0x6f_coopmat", event_cert=ev.build_certificate(trace))
        self.assertTrue(ok_v.admitted and (ok_v.cert_status, ok_v.event_status) == ("proved", "proved")
                        and ok_v.candidate is not None and ok_v.sol_score is not None, ok_v.reasons)

        bad_c, bad_b = build_valid_proof_cert(status="failed")
        hg_c, hg_b = build_valid_proof_cert(status="host_guarded")
        self.assertFalse(_admit("cand_fail_cert", gp.name, gp, bad_c, build_valid_trace(bad_b.candidate_spv_sha256 or ""), bindings=bad_b).admitted)
        v_hg = _admit("cand_host_guarded", gp.name, gp, hg_c, build_valid_trace(hg_b.candidate_spv_sha256 or ""), bindings=hg_b)
        self.assertTrue(not v_hg.admitted and "cert_status_not_proved:host_guarded" in v_hg.reasons)

        utr = copy.deepcopy(trace)
        utr.events.append(ev.UnknownOpEvent("unmodeled_subgroup_op", "shared", (0, 0, 0), 0, 0, ev.SourceLocation("mul_mat_vec_q1_0_pc.comp", 99, 4, 999)))
        self.assertEqual((_admit("cand_unsup", gp.name, gp, cert, utr, bindings=bindings).admitted,
                          _admit("cand_unsup", gp.name, gp, cert, utr, bindings=bindings).event_status), (False, "unsupported"))

        mb_tr = ev.KernelTrace(ev.KernelLaunchConfig("mul_mm_tail_missing", "mul_mm_tail", (1, 1, 1), (64, 1, 1), 32),
                               [ev.BufferBinding(0, "data_a", "float16_t", 2, 2, 4096)], [], params={"BM": 64, "BN": 64, "BK": 32},
                               events=[ev.MemoryEvent("load", "storage", (0, 0, 0), 0, 4, 7, "data_missing", None, 0, 4, 4, 0, True, ev.SourceLocation("mul_mm.comp", 120, 4, 201))],
                               spv_sha256=bindings.candidate_spv_sha256)
        v_mb = _admit("cand_mb", gp.name, gp, cert, mb_tr, shape_regime="mul_mm_tail_f16", kernel_family="mul_mm_f16", bindings=bindings)
        self.assertEqual((v_mb.admitted, v_mb.event_status), (False, "unsupported"))

        tc = copy.deepcopy(cert)
        tc["artifacts"]["candidate_spv_sha256"] = "f" * 64
        self.assertFalse(_admit("cand_tamp", gp.name, gp, tc, trace, bindings=bindings).admitted)

        htr = copy.deepcopy(trace)
        htr.events[2] = replace(htr.events[2], byte_offset=0)  # type: ignore[arg-type]
        v_haz = _admit("cand_haz", gp.name, gp, cert, htr, bindings=bindings)
        self.assertEqual((v_haz.admitted, v_haz.event_status), (False, "failed"))

        v_sp = _admit("cand_spill", gp.name, gp, cert, trace, spills=4, max_allowed_spills=0, bindings=bindings)
        self.assertTrue(not v_sp.admitted and "spills_exceeded:4>0" in v_sp.reasons)
        v_rg = _admit("cand_reg", gp.name, gp, cert, trace, measured_us=155.0, baseline_us=140.0, bindings=bindings)
        self.assertTrue(not v_rg.admitted and any(r.startswith("regression_vs_baseline:") for r in v_rg.reasons))

        r1_s = bs.seal_runtime_profile(bs.get_reference_probe("rabbit_r1_pvr"))
        r1_g, r1_c, _, _ = bs.verify_sealed_profile(r1_s)
        db = ug.build_bootstrap_evolution_db(r1_s, measurements=[
            _meas("cpu_neon_q1_winner", r1_c.name, "decode_q1", 800.0, cert, trace, bindings, "q1_0_neon_skvp", bytes_moved=8e6, baseline_us=1000.0),
            {**_meas("bad_unproved", r1_g.name, "decode_q1", 100.0, bad_c, build_valid_trace(bad_b.candidate_spv_sha256 or ""), bad_b, "q1_0_bad", bytes_moved=8e6),
             "compiler_ok": False, "numerical_pass": False, "non_regression_pass": False},
        ])
        win = db.get_slice_winner("cpu_neon", "decode_q1")
        self.assertEqual((db.cpu_island, db.arbitration_routing["overall_winner"], len(db.rejected_log), win.candidate_id if win else None, db.get_slice_winner(r1_g.name, "decode_q1")),
                         ("cpu_neon", "cpu_neon", 1, "cpu_neon_q1_winner", None))
        _ = (ev.BarrierEvent, cpu_p)


class TestBootstrapCLIs(unittest.TestCase):
    def test_sandrune_and_sandrunes_bootstrap_and_unified_gate_cli(self) -> None:
        sr, srs = REPO_ROOT / "tools/sandrune/sandrune", REPO_ROOT / "tools/sandrune/sandrunes"
        self.assertTrue(sr.is_file() and srs.exists())
        rsr = lambda b, *a: subprocess.run([sys.executable, str(b), *a], cwd=REPO_ROOT, text=True, capture_output=True, check=False)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            op, pp = tdp / "rabbit_r1.profile.json", tdp / "adreno.probe.json"
            pp.write_text(json.dumps(bs.get_reference_probe("adreno830").to_dict(), allow_nan=False), encoding="utf-8")
            p1 = rsr(sr, "bootstrap", "--fixture", "rabbit_r1_pvr", "--out-profile", str(op), "--json")
            p2 = rsr(srs, "bootstrap", "--verify-profile", str(op), "--json")
            p3 = rsr(sr, "bootstrap", "--probe-json", str(pp), "--json")
            self.assertEqual((p1.returncode, json.loads(p1.stdout)["verified"], json.loads(p1.stdout)["arbitration"]["overall_winner"], op.is_file(),
                              p2.returncode, json.loads(p2.stdout)["verified"], json.loads(p2.stdout)["overall_winner"],
                              p3.returncode, json.loads(p3.stdout)["arbitration"]["overall_winner"]),
                             (0, True, "cpu_neon", True, 0, True, "cpu_neon", 0, "gpu"))
            tp = tdp / "tampered.profile.json"
            to = json.loads(op.read_text(encoding="utf-8"))
            to["profile"]["peak_bw_gbs"] = 999.0
            tp.write_text(json.dumps(to, allow_nan=False), encoding="utf-8")
            self.assertNotEqual(rsr(srs, "bootstrap", "--verify-profile", str(tp), "--json").returncode, 0)

            cert, bindings = build_valid_proof_cert()
            cp, trp, sp = tdp / "cert.json", tdp / "trace.json", tdp / "cand.spv"
            cp.write_text(json.dumps(cert, allow_nan=False), encoding="utf-8")
            trp.write_text(json.dumps(build_valid_trace(bindings.candidate_spv_sha256 or "").to_dict(), allow_nan=False), encoding="utf-8")
            sp.write_bytes(bindings.candidate_spv_bytes or b"")
            pug = run_py_mod("tools.sandrune.evolve", "unified-gate", "--profile", str(op), "--island", "cpu_neon",
                             "--cert", str(cp), "--trace", str(trp), "--candidate-spv", str(sp), "--measured-us", "900.0",
                             "--bytes-moved", "8000000", "--flops", "100000000", "--baseline-us", "1000.0",
                             "--compiler-ok", "--numerical-pass", "--non-regression-pass", "--json", env_extra={"PYTHONDONTWRITEBYTECODE": "1"})
            ug_r = json.loads(pug.stdout)
            self.assertEqual((pug.returncode, ug_r["admitted"], ug_r["cert_status"], ug_r["event_status"]), (0, True, "proved", "proved"))


class TestRemediationPass1Regressions(unittest.TestCase):
    def test_p1_01_missing_malformed_or_mismatched_trace_spv_sha256_rejected(self) -> None:
        gp = bs.verify_sealed_profile(bs.seal_runtime_profile(bs.get_reference_probe("apple_m4_kk")))[0]
        cert, bindings = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        vsha = bindings.candidate_spv_sha256 or ""
        for bsha, code in ((None, "ERR_MISSING_TRACE_SPV_SHA256"), ("", "ERR_MISSING_TRACE_SPV_SHA256"), ("   ", "ERR_MISSING_TRACE_SPV_SHA256"),
                           ("not-a-sha256", "ERR_TRACE_SPV_SHA256_MALFORMED"), (vsha.upper(), "ERR_TRACE_SPV_SHA256_MALFORMED"), ("a" * 64, "ERR_TRACE_SPV_SHA256_MISMATCH")):
            v = _admit("cand_p1_01", gp.name, gp, cert, replace(build_valid_trace(vsha), spv_sha256=bsha), bindings=bindings, expected_cert_profile="apple_agx_0x6f_coopmat")
            self.assertTrue(not v.admitted and code in v.reasons)
        self.assertFalse(_admit("cand_p1_01_bind", gp.name, gp, cert, build_valid_trace(vsha),
                                bindings=replace(bindings, candidate_spv_sha256="b" * 64), expected_cert_profile="apple_agx_0x6f_coopmat").admitted)

    def test_p1_02_archive_roundtrip_and_strict_validation(self) -> None:
        sealed = bs.seal_runtime_profile(bs.get_reference_probe("adreno830"))
        gp, cp, _, _ = bs.verify_sealed_profile(sealed)
        cert, bindings = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        tr = build_valid_trace(bindings.candidate_spv_sha256 or "")
        snap = ug.build_bootstrap_evolution_db(sealed, measurements=[
            _meas("gpu_win_1", gp.name, "decode_q1", 100.0, cert, tr, bindings),
            _meas("cpu_win_1", cp.name, "decode_q1", 250.0, cert, tr, bindings, "q1_0_neon_skvp"),
        ]).to_dict()
        rt = ug.BootstrapIslandEvolutionDB.from_dict(snap)
        self.assertEqual((rt.to_dict(), rt.gpu_island, rt.cpu_island, len(rt.islands[gp.name]), len(rt.islands[cp.name])), (snap, gp.name, cp.name, 1, 1))
        self.assertTrue(rt.get_slice_winner(gp.name, "decode_q1") is not None and rt.get_slice_winner(cp.name, "decode_q1") is not None)
        for lbl, mut in (
            ("str_bool", lambda d: d["islands"][gp.name][0].__setitem__("compiler_ok", "false")),
            ("frac_sp", lambda d: d["islands"][gp.name][0].__setitem__("spills", 1.5)),
            ("nan_m", lambda d: d["islands"][gp.name][0]["metrics"].__setitem__("island_score", float("nan"))),
            ("unk_isl", lambda d: d["islands"].__setitem__("rogue_island", [])),
            ("miss_key", lambda d: d.pop("slice_winners")),
            ("inelig", lambda d: d["islands"][gp.name][0].__setitem__("numerical_pass", False)),
            ("bad_bkt", lambda d: d["islands"][gp.name][0].__setitem__("island", cp.name)),
            ("bad_sha", lambda d: d.__setitem__("sealed_profile_sha256", "0" * 64)),
        ):
            with self.subTest(mutation=lbl), self.assertRaises(ValueError):
                m = copy.deepcopy(snap)
                mut(m)
                ug.BootstrapIslandEvolutionDB.from_dict(m)

    def test_p1_03_strict_island_to_profile_binding(self) -> None:
        sealed = bs.seal_runtime_profile(bs.get_reference_probe("adreno830"))
        gp = bs.verify_sealed_profile(sealed)[0]
        cert, bindings = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        tr = build_valid_trace(bindings.candidate_spv_sha256 or "")
        for bad_isl in ("rtx_turing", "wrong"):
            v = _admit("cand_bad_isl", bad_isl, gp, cert, tr, shape_regime="decode_q1", measured_us=100.0, bindings=bindings)
            self.assertTrue(not v.admitted and v.sol_score is None and any(r.startswith("island_profile_mismatch:") for r in v.reasons))
            with self.assertRaises(ValueError):
                ug.build_bootstrap_evolution_db(sealed, measurements=[{**_meas("cand_bad_db", bad_isl, "decode_q1", 100.0, cert, tr, bindings), "bytes_moved": 8e6}])
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pp, cp, trp = tdp / "adreno.profile.json", tdp / "cert.json", tdp / "trace.json"
            bs.save_sealed_profile(pp, sealed)
            cp.write_text(json.dumps(cert, allow_nan=False), encoding="utf-8")
            trp.write_text(json.dumps(tr.to_dict(), allow_nan=False), encoding="utf-8")
            for sub in ("unified-gate", "unified-evolve"):
                for bi in ("rtx_turing", "wrong"):
                    p = _run_ucli(sub, pp, bi, cp, trp)
                    out = json.loads(p.stdout)
                    self.assertTrue(p.returncode != 0 and not out["admitted"] and out["sol_score"] is None and f"unauthorized_island:{bi}" in out["reasons"])

    def test_p1_04_p1_05_p2_checks(self) -> None:
        p1 = bs._parse_vulkaninfo_summary("GPU0:\n deviceName = Mock Unseen GPU\n vendorID = 0x13b5\n deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU\n driverName = mockdrv\n apiVersion = 1.3.280\n maxComputeWorkGroupInvocations = 512\n maxComputeSharedMemorySize = 32768\n subgroupSize = 16\n shaderFloat16 = false\n shaderIntegerDotProduct = false\n other = true\n")
        p2 = bs._parse_vulkaninfo_summary("GPU0:\n deviceName = Mock Coopmat GPU\n vendorID = 0x10de\n deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n shaderFloat16 : 1\n shaderIntegerDotProduct : true\n VK_KHR_cooperative_matrix : extension revision 1\n cooperativeMatrix = false\n")
        self.assertEqual(((p1["fp16_support"], p1["int_dot_product"], p1["coopmat_support"]),
                          (p2["fp16_support"], p2["int_dot_product"], p2["coopmat_support"])),
                         ((False, False, False), (True, True, False)))

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ubin, pyroot = tdp / "usr/bin", tdp / "usr/share/sandrune/python/tools/sandrune"
            for sub in ("evolve", "verify_spirv"):
                (pyroot / sub).mkdir(parents=True)
                for f in (REPO_ROOT / "tools/sandrune" / sub).glob("*.py"):
                    if not f.name.startswith("test_"):
                        shutil.copy2(f, pyroot / sub / f.name)
            ubin.mkdir(parents=True)
            scli = ubin / "sandrune"
            shutil.copy2(REPO_ROOT / "tools/sandrune/sandrune", scli)
            for fn in ("sandrune_evolve.py", "planner_base.py", "planner_catalogs.json", "sandrune_common.py"):
                shutil.copy2(REPO_ROOT / "tools/sandrune" / fn, pyroot / fn)
            piso = subprocess.run([sys.executable, "-IB", str(scli), "bootstrap", "--fixture", "rabbit_r1_pvr", "--json"], cwd=tempfile.gettempdir(), text=True, capture_output=True, check=False)
            self.assertEqual((piso.returncode, json.loads(piso.stdout)["verified"], json.loads(piso.stdout)["arbitration"]["overall_winner"]), (0, True, "cpu_neon"))
            eb = tdp / "empty_pkg/usr/bin"
            eb.mkdir(parents=True)
            shutil.copy2(REPO_ROOT / "tools/sandrune/sandrune", eb / "sandrune")
            pm = subprocess.run([sys.executable, "-IB", str(eb / "sandrune"), "bootstrap", "--fixture", "rabbit_r1_pvr", "--json"], cwd=tempfile.gettempdir(), text=True, capture_output=True, check=False)
            self.assertTrue(pm.returncode == 1 and "Traceback (most recent call last)" not in pm.stderr and not json.loads(pm.stdout)["verified"])

        # P2-01 dynamic island reset
        sealed = bs.seal_runtime_profile(bs.get_reference_probe("adreno830"))
        gp, cp, _, _ = bs.verify_sealed_profile(sealed)
        cert, bindings = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        tr = build_valid_trace(bindings.candidate_spv_sha256 or "")
        db = ug.build_bootstrap_evolution_db(sealed, measurements=[
            _meas("dyn_gpu", gp.name, "decode_q1", 100.0, cert, tr, bindings),
            _meas("dyn_cpu", cp.name, "decode_q1", 500.0, cert, tr, bindings, "q1_0_neon_skvp"),
        ])
        e1 = db.reset_stagnant_or_worst_island()
        self.assertTrue(e1 is not None and e1["island"] in (gp.name, cp.name) and e1["reason"] == "worst_island_mean_score"
                        and db.get_slice_winner(gp.name, "decode_q1") is not None and db.get_slice_winner(cp.name, "decode_q1") is not None)
        db.stagnation_counters[gp.name] = db.stagnation_threshold + 1
        e2 = db.reset_stagnant_or_worst_island()
        self.assertTrue(e2 is not None and (e2["island"], e2["reason"]) == (gp.name, "stagnation_threshold_exceeded"))

        # P2-02 semantic arbitration consistency + P2-03 zero shmem + P2-04 overflow + P2-06 bench parser
        sr1 = bs.seal_runtime_profile(bs.get_reference_probe("rabbit_r1_pvr"))
        for mut in (lambda d: d["arbitration"].__setitem__("overall_winner", "not_registered"),
                    lambda d: d["arbitration"].__setitem__("overall_winner", "gpu"),
                    lambda d: d["arbitration"].__setitem__("cpu_fallback_active", False),
                    lambda d: d["arbitration"]["regimes"]["decode_q1"].__setitem__("winner", "gpu")):
            m = copy.deepcopy(sr1)
            mut(m)
            with self.assertRaises(ValueError):
                bs.verify_sealed_profile(resign_dict(m))

        probe = bs.get_reference_probe("adreno830")
        with self.assertRaises(ValueError):
            bs.RawProbeData.from_dict({**probe.to_dict(), "max_shmem_bytes": 0})
        with self.assertRaises(ValueError):
            bs.synthesize_device_profile(replace(probe, max_shmem_bytes=0))
        for k in ("profile", "cpu_fallback_profile"):
            m = copy.deepcopy(sealed)
            m[k]["max_shmem_bytes"] = 0
            with self.assertRaises(ValueError):
                bs.verify_sealed_profile(resign_dict(m))
        self.assertGreater(bs.synthesize_device_profile(replace(probe, warp_size=0, coopmat_support=False, coopmat_m=0, coopmat_n=0, coopmat_k=0, vram_guard_mib=0.0)).max_shmem_bytes, 0)
        with self.assertRaises(ValueError):
            ug.compute_sol_score(1.0, 1e307, 1.0, replace(bs.synthesize_device_profile(probe), peak_bw_gbs=1e-3, peak_fp16_tflops=1e-6))

        spec = importlib.util.spec_from_loader("sandrune_cli_mod", importlib.machinery.SourceFileLoader("sandrune_cli_mod", str(REPO_ROOT / "tools/sandrune/sandrune")))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        samp = "| model | size | params | backend | test | t/s |\n| qwen3 | 2.5 GiB | 4B | Vulkan0 | pp512 | 294.4 \u00b1 1.2 |\n| qwen3 | 2.5 GiB | 4B | Vulkan0 | tg64 | 40.3 \u00b1 0.1 |\n"
        self.assertEqual((mod._parse_bench_metrics(samp), mod._parse_tg_tps(samp)), ({"pp512": 294.4, "tg64": 40.3}, 40.3))


class TestRemediationPass2Regressions(unittest.TestCase):
    def test_p1_01_trailing_newline_sha256_rejected_without_bindings_and_via_cli(self) -> None:
        sealed = bs.seal_runtime_profile(bs.get_reference_probe("apple_m4_kk"))
        gp = bs.verify_sealed_profile(sealed)[0]
        cert, bindings = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        vsha, bsha = bindings.candidate_spv_sha256 or "", (bindings.candidate_spv_sha256 or "") + "\n"
        with self.assertRaises(ValueError):
            bs.verify_sealed_profile({**copy.deepcopy(sealed), "profile_sha256": str(sealed["profile_sha256"]) + "\n"})

        bc = copy.deepcopy(cert)
        bc["artifacts"]["candidate_spv_sha256"] = bsha
        bt = replace(build_valid_trace(vsha), spv_sha256=bsha)
        vb = _admit("lf_both", gp.name, gp, bc, bt, bindings=None, expected_cert_profile="apple_agx_0x6f_coopmat")
        vc = _admit("lf_cert", gp.name, gp, bc, build_valid_trace(vsha), bindings=None, expected_cert_profile="apple_agx_0x6f_coopmat")
        self.assertTrue(not vb.admitted and "ERR_TRACE_SPV_SHA256_MALFORMED" in vb.reasons
                        and not vc.admitted and "ERR_MISSING_CERT_SPV_SHA256" in vc.reasons)
        for ef in ("baseline_spv_sha256", "canonical_spec_sha256"):
            bce = copy.deepcopy(cert)
            bce["artifacts"][ef] = str(cert["artifacts"][ef]) + "\n"
            self.assertFalse(_admit(f"lf_{ef}", gp.name, gp, bce, build_valid_trace(vsha), bindings=None, expected_cert_profile="apple_agx_0x6f_coopmat").admitted)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pp, cp, trp = tdp / "m4.profile.json", tdp / "cert_lf.json", tdp / "trace_lf.json"
            bs.save_sealed_profile(pp, sealed)
            cp.write_text(json.dumps(bc, allow_nan=False), encoding="utf-8")
            trp.write_text(json.dumps(bt.to_dict(), allow_nan=False), encoding="utf-8")
            for sub in ("unified-gate", "unified-evolve"):
                p = _run_ucli(sub, pp, gp.name, cp, trp, "--expected-cert-profile", "apple_agx_0x6f_coopmat")
                out = json.loads(p.stdout)
                self.assertTrue(p.returncode == 1 and not out["admitted"] and "ERR_TRACE_SPV_SHA256_MALFORMED" in out["reasons"])

    def test_p1_02_sealed_and_standalone_archive_restoration_invariants(self) -> None:
        sealed = bs.seal_runtime_profile(bs.get_reference_probe("adreno830"))
        gp, cp, _, _ = bs.verify_sealed_profile(sealed)
        cert, bindings = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        tr = build_valid_trace(bindings.candidate_spv_sha256 or "")
        snap = ug.build_bootstrap_evolution_db(sealed, measurements=[
            _meas("gpu_win_p2", gp.name, "decode_q1", 100.0, cert, tr, bindings),
            _meas("cpu_win_p2", cp.name, "decode_q1", 250.0, cert, tr, bindings, "q1_0_neon_skvp"),
        ]).to_dict()

        def _inj_wrong(d):
            del d["extra_islands"]
            d["island_names"].append("wrong")
            d["islands"]["wrong"], d["island_donor_inspirations"]["wrong"] = [], []
            d["stagnation_counters"]["wrong"], d["last_reset_step"]["wrong"] = 0, -1

        for lbl, mut in (
            ("del_s", lambda d: d.pop("sealed_profile")),
            ("del_s_arb", lambda d: (d.pop("sealed_profile"), d["arbitration_routing"].__setitem__("overall_winner", "not_registered"))),
            ("none_sha", lambda d: d.__setitem__("sealed_profile_sha256", None)),
            ("none_gpu", lambda d: d.__setitem__("gpu_island", None)),
            ("none_cpu", lambda d: d.__setitem__("cpu_island", None)),
            ("bad_bk", lambda d: d["extra_islands"][gp.name].__setitem__("target_backend", "wrong")),
            ("clr_w", lambda d: d.__setitem__("slice_winners", [])),
            ("stale_w", lambda d: d["slice_winners"][0]["candidate"].__setitem__("candidate_id", "stale_fake_winner")),
            ("inj_w", _inj_wrong),
        ):
            with self.subTest(mutation=lbl), self.assertRaises(ValueError):
                m = copy.deepcopy(snap)
                mut(m)
                ug.BootstrapIslandEvolutionDB.from_dict(m)

        st = ug.BootstrapIslandEvolutionDB()
        cl, ch = _std_cand("static_low", "agx_decode", "q4_0_decode", 50.0), _std_cand("static_high", "agx_decode", "q4_0_decode", 85.0)
        st.add(cl)
        st.add(ch)
        ssnap = st.to_dict()
        rts = ug.BootstrapIslandEvolutionDB.from_dict(ssnap)
        win = rts.get_slice_winner("agx_decode", "q4_0_decode")
        self.assertEqual((rts.to_dict(), win.candidate_id if win else None), (ssnap, "static_high"))
        self.assertEqual(ug.BootstrapIslandEvolutionDB.from_dict({k: v for k, v in copy.deepcopy(ssnap).items() if k not in ("extra_islands", "sealed_profile")}).to_dict(), ssnap)
        for mut in (lambda d: d.__setitem__("slice_winners", []), lambda d: d["slice_winners"][0].__setitem__("candidate", cl.to_dict())):
            m = copy.deepcopy(ssnap)
            mut(m)
            with self.assertRaises(ValueError):
                ug.BootstrapIslandEvolutionDB.from_dict(m)


class TestRemediationPass3Regressions(unittest.TestCase):
    def _assert_synced(self, db: ug.BootstrapIslandEvolutionDB, isl: str, exp_ids: list[str], exp_regs: set[str]):
        self.assertEqual((sorted(c.candidate_id for c in db.islands[isl]), {k for k in db.slice_winners if k[0] == isl}, set(db.slice_winners.keys())),
                         (sorted(exp_ids), {(isl, r) for r in exp_regs}, db.recovered_slice_keys()))
        if db.islands[isl]:
            self.assertAlmostEqual(db.island_mean_score(isl), sum(c.island_score for c in db.islands[isl]) / len(db.islands[isl]), places=9)
        snap = db.to_dict()
        rt = ug.BootstrapIslandEvolutionDB.from_dict(snap)
        self.assertEqual(rt.to_dict(), snap)
        return rt

    def _ctx(self):
        sealed = bs.seal_runtime_profile(bs.get_reference_probe("adreno830"))
        gp, cp, _, _ = bs.verify_sealed_profile(sealed)
        cert, bindings = build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        return sealed, gp, cp, cert, bindings, build_valid_trace(bindings.candidate_spv_sha256 or "")

    def test_p3_01_02_03_capacity_eviction_and_repeated_ids(self) -> None:
        sealed, gp, _, cert, bindings, tr = self._ctx()
        for pair, eid, ereg, mreg in (([("s_low", "decode0", 200.0), ("s_high", "decode1", 100.0)], "s_high", "decode1", "decode0"),
                                      ([("s_high", "decode0", 100.0), ("s_low", "decode1", 250.0)], "s_high", "decode0", "decode1")):
            db = ug.build_bootstrap_evolution_db(sealed, capacity_per_island=1, measurements=[_meas(c, gp.name, r, u, cert, tr, bindings) for c, r, u in pair])
            rt = self._assert_synced(db, gp.name, [eid], {ereg})
            self.assertTrue(rt.get_slice_winner(gp.name, mreg) is None and rt.get_slice_winner(gp.name, ereg) is not None)
        for pair, eid, ereg in (([("c_low", "decode0", 40.0), ("c_high", "decode1", 90.0)], "c_high", "decode1"),
                                ([("c_high", "decode0", 90.0), ("c_low", "decode1", 40.0)], "c_high", "decode0")):
            dbs = ug.BootstrapIslandEvolutionDB(capacity_per_island=1)
            for c, r, sc in pair:
                dbs.add(_std_cand(c, "agx_decode", r, sc))
            self._assert_synced(dbs, "agx_decode", [eid], {ereg})

        db5 = ug.build_bootstrap_evolution_db(sealed, capacity_per_island=5,
                                              measurements=[_meas(f"s_r{i}", gp.name, f"decode{i}", u, cert, tr, bindings) for i, u in enumerate([100.0, 120.0, 300.0, 140.0, 160.0, 180.0])])
        self._assert_synced(db5, gp.name, ["s_r0", "s_r1", "s_r3", "s_r4", "s_r5"], {"decode0", "decode1", "decode3", "decode4", "decode5"})
        self.assertIsNone(db5.get_slice_winner(gp.name, "decode2"))
        dbs5 = ug.BootstrapIslandEvolutionDB(capacity_per_island=5)
        for i, sc in enumerate([95.0, 88.0, 20.0, 80.0, 72.0, 65.0]):
            dbs5.add(_std_cand(f"c_r{i}", "agx_decode", f"decode{i}", sc))
        self._assert_synced(dbs5, "agx_decode", ["c_r0", "c_r1", "c_r3", "c_r4", "c_r5"], {"decode0", "decode1", "decode3", "decode4", "decode5"})
        self.assertIsNone(dbs5.get_slice_winner("agx_decode", "decode2"))

        db_sc = ug.build_bootstrap_evolution_db(sealed, capacity_per_island=5, measurements=[
            _meas("dup_cand", gp.name, "decode0", 120.0, cert, tr, bindings), _meas("dup_cand", gp.name, "decode1", 200.0, cert, tr, bindings)])
        self.assertIsNone(self._assert_synced(db_sc, gp.name, ["dup_cand"], {"decode1"}).get_slice_winner(gp.name, "decode0"))
        db_ss = ug.build_bootstrap_evolution_db(sealed, capacity_per_island=5, measurements=[
            _meas("dup_cand", gp.name, "decode0", 100.0, cert, tr, bindings), _meas("dup_cand", gp.name, "decode0", 250.0, cert, tr, bindings)])
        self.assertAlmostEqual(self._assert_synced(db_ss, gp.name, ["dup_cand"], {"decode0"}).get_slice_winner(gp.name, "decode0").metrics["measured_us"], 250.0, places=6)

        db_dc, db_ds = ug.BootstrapIslandEvolutionDB(capacity_per_island=5), ug.BootstrapIslandEvolutionDB(capacity_per_island=5)
        for dbx, regs, scs in ((db_dc, ("decode0", "decode1"), (85.0, 60.0)), (db_ds, ("decode0", "decode0"), (85.0, 55.0))):
            for r, s in zip(regs, scs):
                dbx.add(_std_cand("dup_cand", "agx_decode", r, s))
        self.assertIsNone(self._assert_synced(db_dc, "agx_decode", ["dup_cand"], {"decode1"}).get_slice_winner("agx_decode", "decode0"))
        self.assertAlmostEqual(self._assert_synced(db_ds, "agx_decode", ["dup_cand"], {"decode0"}).get_slice_winner("agx_decode", "decode0").island_score, 55.0, places=6)

    def test_p3_04_p4_01_reset_overflow_validation_and_avx512(self) -> None:
        sealed, gp, cp, cert, bindings, tr = self._ctx()
        db_s = ug.build_bootstrap_evolution_db(sealed, capacity_per_island=2, measurements=[
            _meas("s_top", gp.name, "decode0", 100.0, cert, tr, bindings), _meas("s_mid", gp.name, "decode1", 150.0, cert, tr, bindings),
            _meas("cpu_cand", cp.name, "decode0", 400.0, cert, tr, bindings, "q1_0_neon_skvp")])
        ov = _admit("s_overflow_low", gp.name, gp, cert, tr, shape_regime="decode2", measured_us=300.0, bytes_moved=7.68e6,
                    compiler_ok=True, numerical_pass=True, non_regression_pass=True, bindings=bindings, gate=db_s.gate)
        self.assertTrue(ov.admitted and ov.candidate is not None)
        db_s.slice_winners[(gp.name, "decode2")] = ov.candidate
        ev_s = db_s.reset_island(gp.name, reason="overflow_reset")
        self.assertEqual((len(ev_s["preserved_slice_winner_ids"]), ev_s["reseeded_ids"]), (3, ["s_top", "s_mid"]))
        self._assert_synced(db_s, gp.name, ["s_top", "s_mid"], {"decode0", "decode1"})
        self.assertEqual(db_s.reset_stagnant_or_worst_island()["island"], cp.name)
        self.assertEqual(ug.BootstrapIslandEvolutionDB.from_dict(db_s.to_dict()).to_dict(), db_s.to_dict())

        db_d = ug.BootstrapIslandEvolutionDB(capacity_per_island=2)
        for c, i, r, s in (("c_top", "agx_decode", "decode0", 95.0), ("c_mid", "agx_decode", "decode1", 75.0), ("c_other", "agx_prefill", "prefill0", 50.0)):
            db_d.add(_std_cand(c, i, r, s))
        db_d.slice_winners[("agx_decode", "decode2")] = _std_cand("c_overflow_low", "agx_decode", "decode2", 30.0)
        ev_d = db_d.reset_island("agx_decode", reason="overflow_reset")
        self.assertEqual((len(ev_d["preserved_slice_winner_ids"]), ev_d["reseeded_ids"]), (3, ["c_top", "c_mid"]))
        self._assert_synced(db_d, "agx_decode", ["c_top", "c_mid"], {"decode0", "decode1"})
        self.assertEqual((db_d.reset_stagnant_or_worst_island()["island"], ug.BootstrapIslandEvolutionDB.from_dict(db_d.to_dict()).to_dict()), ("agx_prefill", db_d.to_dict()))

        s_m4 = bs.seal_runtime_profile(bs.get_reference_probe("apple_m4_kk"))
        gm4 = bs.verify_sealed_profile(s_m4)[0]
        c4, b4 = build_valid_proof_cert()
        db4 = ug.build_bootstrap_evolution_db(s_m4, [_meas("m4_good", gm4.name, "decode_q1", 100.0, c4, build_valid_trace(b4.candidate_spv_sha256), b4, "q1_0", bytes_moved=8e6)])
        db4.reset_island(gm4.name, reason="manual_reset")
        db4.add(_std_cand("m4_rej", gm4.name, "decode_q1", 10.0, "q1_0", cert_status="failed"))
        vs = json.loads(json.dumps(db4.to_dict(), allow_nan=False))
        dbs4 = ug.BootstrapIslandEvolutionDB(capacity_per_island=2)
        dbs4.add(_std_cand("std_good", "agx_decode", "decode0", 80.0))
        dbs4.reset_island("agx_decode", reason="manual_std_reset")
        dbs4.add(_std_cand("std_rej", "agx_decode", "decode0", 10.0, "q1_0", cert_status="failed"))
        vd = json.loads(json.dumps(dbs4.to_dict(), allow_nan=False))
        for snap in (vs, vd):
            self.assertEqual(ug.BootstrapIslandEvolutionDB.from_dict(snap).to_dict(), snap)
            h0, r0 = snap["reset_history"][0], snap["rejected_log"][0]
            assert_all_raise(self, ValueError, lambda bh, s=snap: ug.BootstrapIslandEvolutionDB.from_dict({**copy.deepcopy(s), "reset_history": bh}), (
                [{}], [{**h0, "step": "oops"}], [{**h0, "step": True}], [{**h0, "step": -1}], [{**h0, "step": snap["step"] + 1}],
                [{**h0, "reseeded_ids": False}], [{**h0, "reseeded_ids": [123]}], [{**h0, "before_ids": "not_a_list"}],
                [{**h0, "preserved_slice_winner_ids": [False]}], [{**h0, "donor_inspiration_ids": [None]}], [{**h0, "island": []}],
                [{**h0, "island": "unknown_island"}], [{**h0, "reason": ""}], [{k: v for k, v in h0.items() if k != "reason"}], [{**h0, "extra_key": 1}],
            ))
            assert_all_raise(self, ValueError, lambda br, s=snap: ug.BootstrapIslandEvolutionDB.from_dict({**copy.deepcopy(s), "rejected_log": br}), (
                [{**r0, "eligible": True}], [{**r0, "reasons": "not_a_list"}], [{**r0, "reasons": []}],
                [{**r0, "reasons": [123]}], [{k: v for k, v in r0.items() if k != "reasons"}],
            ))
            mlrs = copy.deepcopy(snap)
            mlrs["last_reset_step"][next(iter(mlrs["last_reset_step"]))] = mlrs["step"] + 1
            with self.assertRaises(ValueError):
                ug.BootstrapIslandEvolutionDB.from_dict(mlrs)

        avx_s = bs.seal_runtime_profile(replace(bs.get_reference_probe("adreno830"), device_name="Intel Xeon AVX-512 Test Host", cpu_arch="x86_64", cpu_isa="avx512", cpu_cores=16))
        agp, acp, aprt, aarb = bs.verify_sealed_profile(avx_s)
        self.assertEqual((aprt.cpu_isa, acp.name, aarb["cpu_island"], agp.vendor, "CPU AVX512" in acp.notes), ("avx512", "cpu_avx2", "cpu_avx2", "qualcomm", True))
        tamp = copy.deepcopy(avx_s)
        tamp["cpu_fallback_profile"]["notes"] = tamp["cpu_fallback_profile"]["notes"].replace("AVX512", "AVX2")
        with self.assertRaises(ValueError):
            bs.verify_sealed_profile(resign_dict(tamp))


if __name__ == "__main__":
    unittest.main()
