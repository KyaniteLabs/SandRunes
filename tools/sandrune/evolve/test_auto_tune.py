#!/usr/bin/env python3
"""Unit, adversarial, tamper-resistance, and replay tests for tools/sandrune/evolve/auto_tune.py."""
from __future__ import annotations

import copy, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

from tools.sandrune import evolve
from tools.sandrune.evolve import auto_tune as at, bootstrap as bs, unified_gate as ug
from tools.sandrune.evolve._test_helpers import assert_all_in, assert_all_raise, resign_dict


def _make_smp(**ov) -> at.ABBARegimeSample:
    return at.ABBARegimeSample(**{**dict(
        regime="decode_n1", op="MUL_MAT", n_cols=1, quant="q4_0", a1_us=(817.0, 818.0), b1_us=(600.0, 601.0),
        b2_us=(600.5, 600.5), a2_us=(817.5, 817.5), bytes_moved=33_103_872.0, flops=117_440_512.0, weight=1.0), **ov})


def _make_sweep(cid: str, smp: at.ABBARegimeSample, **ov) -> at.ABBACandidateSweep:
    return at.ABBACandidateSweep(**{**dict(
        candidate_id=cid, hypothesis_id="GGML_VK_DISABLE_Q4_0_SB8=1", env_vars={"GGML_VK_DISABLE_Q4_0_SB8": "1"},
        quant="q4_0", correctness_passed=10, correctness_total=10, samples=(smp,)), **ov})


class TestAutoTuneClosedLoop(unittest.TestCase):
    def test_steamdeck_rdna2_closed_loop_replay_and_seal(self) -> None:
        sealed, profs, sweeps = at.build_steamdeck_rdna2_replay()
        diag = at.diagnose_unseen_chip(sealed, profs)
        self.assertEqual((diag.device_name, diag.cpu_island, diag.overall_arbitration_winner, len(diag.findings),
                          diag.findings[0].quant, diag.hypotheses[0].hypothesis_id),
                         ("AMD Radeon Graphics (RADV VANGOGH)", "cpu_avx2", "gpu", 4, "q4_0", "GGML_VK_DISABLE_Q4_0_SB8=1"))
        assert_all_in(self, diag.findings[0].bottlenecks, ("occupancy_capped", "bw_underperforming"))
        self.assertIn("GGML_VK_DISABLE_Q4_0_SB8=1", diag.findings[0].proposed_hypotheses)

        rcpt, db = at.run_unseen_chip_autotune(sealed, profs, sweeps)
        at.verify_autotune_receipt(rcpt, sealed_profile=sealed, evolution_db=db)
        self.assertEqual((rcpt["receipt_version"], rcpt["admitted_candidate_ids"], rcpt["rejected_candidate_ids"], len(db.rejected_log)),
                         (at.AUTOTUNE_RECEIPT_VERSION, ["radv_vangogh_disable_q4_0_sb8"],
                          ["radv_vangogh_disable_mmvq_regressive", "radv_vangogh_disable_f16_b_bad_correctness"], 2))
        win = rcpt["evaluations"][0]
        self.assertTrue(win["passed"])
        self.assertAlmostEqual(win["weighted_geomean_speedup"], 1.17587, places=3)
        by_reg = {r["regime"]: r for r in win["regime_results"]}
        self.assertAlmostEqual(by_reg["decode_n1"]["baseline_mean_us"], 817.62, places=2)
        self.assertAlmostEqual(by_reg["decode_n1"]["candidate_mean_us"], 589.77, places=2)
        for reg, delta in (("decode_n1", 38.6337), ("decode_n4", -7.6042), ("decode_n8", -7.6231), ("prefill_n512", 16.8899)):
            self.assertAlmostEqual(by_reg[reg]["delta_pct"], delta, places=2)

        self.assertEqual(len(rcpt["recommendations"]), 1)
        rec = rcpt["recommendations"][0]
        self.assertEqual((rec["target_file"], rec["opt_in_override_env"], rec["vgpr_delta"],
                          rec["capability_predicate"]["vulkan_vendor_id"], rec["capability_predicate"]["fp16_dot2"],
                          rec["capability_predicate"]["coopmat_support"]),
                         ("ggml/src/ggml-vulkan/ggml-vulkan.cpp", "GGML_VK_FORCE_Q4_0_SB8=1", -24, "0x1002", True, False))
        self.assertAlmostEqual(rec["wave_delta"], 14.0, places=4)

        rdb = ug.BootstrapIslandEvolutionDB.from_dict(db.to_dict())
        self.assertEqual(rdb.slice_winners[(rcpt["gpu_island"], "autotune_q4_0")].candidate_id, "radv_vangogh_disable_q4_0_sb8")
        with tempfile.TemporaryDirectory() as td:
            op = Path(td) / "steamdeck_receipt.json"
            at.save_autotune_receipt(op, rcpt)
            self.assertEqual(at.load_autotune_receipt(op, sealed_profile=sealed, evolution_db=rdb)["receipt_sha256"], rcpt["receipt_sha256"])

    def test_rabbit_r1_cpu_fallback_and_adreno830_mobile_replays(self) -> None:
        r1_p, r1_r, r1_s = at.build_rabbit_r1_mobile_replay()
        r1_d = at.diagnose_unseen_chip(r1_p, r1_r)
        self.assertEqual((r1_d.cpu_island, r1_d.overall_arbitration_winner, r1_d.hypotheses[0].hypothesis_id), ("cpu_neon", "cpu_neon", "cpu_fallback"))
        self.assertIn("cpu_fallback_preferred", r1_d.findings[0].bottlenecks)
        r1_rc, r1_db = at.run_unseen_chip_autotune(r1_p, r1_r, r1_s)
        at.verify_autotune_receipt(r1_rc, sealed_profile=r1_p, evolution_db=r1_db)
        rec = r1_rc["recommendations"][0]
        self.assertEqual((r1_rc["admitted_candidate_ids"], r1_rc["rejected_candidate_ids"], rec["target_island"],
                          rec["target_file"], rec["opt_in_override_env"], len(r1_db.islands["cpu_neon"]),
                          len(r1_db.islands[r1_rc["gpu_island"]])),
                         (["rabbit_r1_cpu_neon_q1_0_skvp"], ["rabbit_r1_gpu_spill_reject"], "cpu_neon",
                          "tools/sandrune/sandrune", "SANDRUNE_FORCE_GPU=1", 1, 0))

        ap, ar, asw = at.build_adreno830_mobile_replay()
        assert_all_in(self, at.diagnose_unseen_chip(ap, ar).findings[0].bottlenecks, ("spill_bound", "occupancy_capped", "bw_underperforming"))
        arc, adb = at.run_unseen_chip_autotune(ap, ar, asw)
        at.verify_autotune_receipt(arc, sealed_profile=ap, evolution_db=adb)
        self.assertEqual((arc["admitted_candidate_ids"], arc["recommendations"][0]["target_island"],
                          arc["recommendations"][0]["opt_in_override_env"]),
                         (["adreno830_disable_mmvq_q4_k"], "unseen_qualcomm_adreno_830", "GGML_VK_FORCE_MMVQ=1"))


class TestAutoTuneFailClosedAndTamperResistance(unittest.TestCase):
    def test_tampered_sealed_profile_and_tampered_receipt_rejected(self) -> None:
        sealed, profs, sweeps = at.build_steamdeck_rdna2_replay()
        rcpt, db = at.run_unseen_chip_autotune(sealed, profs, sweeps)
        bad_h = {**copy.deepcopy(sealed), "profile_sha256": "0" * 64}
        bad_bw = copy.deepcopy(sealed)
        bad_bw["profile"]["peak_bw_gbs"] = 999.0
        for fn, args in ((at.diagnose_unseen_chip, (bad_h, profs)), (at.run_unseen_chip_autotune, (bad_h, profs, sweeps)),
                         (at.diagnose_unseen_chip, (bad_bw, profs))):
            with self.assertRaises(ValueError):
                fn(*args)

        def _mut_promote(r):
            r["admitted_candidate_ids"].append("radv_vangogh_disable_mmvq_regressive")
            r["rejected_candidate_ids"].remove("radv_vangogh_disable_mmvq_regressive")

        def _mut_forge(r):
            r["evaluations"][2].update(passed=True, rejection_reasons=[])
            r["admitted_candidate_ids"].append("radv_vangogh_disable_f16_b_bad_correctness")
            r["rejected_candidate_ids"].remove("radv_vangogh_disable_f16_b_bad_correctness")

        for lbl, mut, resign in (
            ("unsigned", lambda r: r.__setitem__("target_device_name", "Tampered GPU"), False),
            ("promote", _mut_promote, True), ("forge", _mut_forge, True),
            ("override", lambda r: r["recommendations"][0].__setitem__("opt_in_override_env", "FAKE_OVERRIDE=0"), True),
        ):
            with self.subTest(tamper=lbl), self.assertRaises(ValueError):
                m = copy.deepcopy(rcpt)
                mut(m)
                at.verify_autotune_receipt(resign_dict(m, "receipt_sha256") if resign else m)

        with self.assertRaises(ValueError):
            at.verify_autotune_receipt(rcpt, sealed_profile=at.build_rabbit_r1_mobile_replay()[0], evolution_db=db)
        with tempfile.TemporaryDirectory() as td:
            bj = Path(td) / "bad_nan.json"
            bj.write_text('{"receipt_version": "sandrunes.autotune_receipt.v1", "x": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                at.load_autotune_receipt(bj)

    def test_sweep_gate_rejects_every_failure_mode(self) -> None:
        sealed, profs, _ = at.build_steamdeck_rdna2_replay()
        base = _make_smp()
        failing = (
            _make_sweep("fail_compiler", base, compiler_ok=False),
            _make_sweep("fail_zero_correctness", base, correctness_passed=0, correctness_total=0),
            _make_sweep("fail_spills", _make_smp(baseline_spills=0, candidate_spills=2), max_allowed_spills=0),
            _make_sweep("fail_thermal_drift", _make_smp(a1_us=(700.0, 700.0), b1_us=(600.0, 600.0), b2_us=(600.0, 600.0), a2_us=(1000.0, 1000.0))),
            _make_sweep("fail_uplift_threshold", _make_smp(a1_us=(800.0, 800.0), b1_us=(796.0, 796.0), b2_us=(796.0, 796.0), a2_us=(800.0, 800.0))),
        )
        rcpt, db = at.run_unseen_chip_autotune(sealed, profs, failing)
        at.verify_autotune_receipt(rcpt, sealed_profile=sealed, evolution_db=db)
        self.assertEqual((rcpt["admitted_candidate_ids"], len(rcpt["rejected_candidate_ids"]), rcpt["recommendations"], len(db.rejected_log)),
                         ([], 5, [], 5))
        with self.assertRaises(ValueError):
            at.run_unseen_chip_autotune(sealed, profs, (_make_sweep("unauthorized_island_cand", base, target_island="apple_m1"),))

    def test_adversarial_input_validation(self) -> None:
        vp = dict(pipeline="mul_mat_q4_0", vgprs=32, sgprs=32, spills_s=0, spills_v=0, lds_bytes=4096,
                  waves_per_simd=16.0, us_per_run=500.0, bytes_moved=1000.0, flops=1000.0, regime="decode_n1", quant="q4_0")
        assert_all_raise(self, ValueError, lambda **ov: at.ProfRecord(**{**vp, **ov}), (
            {"pipeline": ""}, {"vgprs": True}, {"vgprs": -1}, {"spills_v": True}, {"us_per_run": 0.0},
            {"us_per_run": float("nan")}, {"us_per_run": float("inf")}, {"waves_per_simd": float("-inf")},
            {"waves_per_simd": True}, {"bytes_moved": 0.0, "flops": 0.0}, {"op": "FLASH_ATTN"}, {"n_cols": 0}, {"n_cols": True},
        ), unpack="**")
        vs = dict(regime="decode_n1", op="MUL_MAT", n_cols=1, quant="q4_0", a1_us=(10.0, 11.0), b1_us=(8.0, 9.0),
                  b2_us=(8.5, 8.5), a2_us=(10.5, 10.5), bytes_moved=1000.0, flops=1000.0)
        assert_all_raise(self, ValueError, lambda **ov: at.ABBARegimeSample(**{**vs, **ov}), (
            {"a1_us": ()}, {"a1_us": (10.0,)}, {"a1_us": (10.0, float("nan"))}, {"b1_us": (8.0, 0.0)},
            {"b2_us": (8.0, True)}, {"weight": 0.0}, {"weight": float("inf")}, {"baseline_vgprs": True}, {"candidate_spills": -1},
        ), unpack="**")
        good = at.ABBARegimeSample(**vs)
        with self.assertRaises(ValueError):
            _make_sweep("dup_regimes", good, samples=(good, good))
        sealed, profs, sweeps = at.build_steamdeck_rdna2_replay()
        assert_all_raise(self, ValueError, lambda sw: at.run_unseen_chip_autotune(sealed, profs, sw), ((), (sweeps[0], sweeps[0])))

    def test_parse_prof_records_cli_and_package_exports(self) -> None:
        kv = ("# comment line\nSANDRUNE_PROF pipeline=mul_mat_vec_q4_0 quant=q4_0 op=MUL_MAT n_cols=1 regime=decode_n1 "
              "vgprs=56 sgprs=48 spills_s=0 spills_v=0 lds_bytes=4096 waves_per_simd=18.0 us_per_run=817.62 bytes_moved=33103872 flops=117440512\n")
        pkv = at.parse_prof_records(kv)
        self.assertEqual((len(pkv), pkv[0].vgprs, at.parse_prof_records(bs.canonical_json_dumps(pkv[0].to_dict()) + "\n")[0]), (1, 56, pkv[0]))
        assert_all_raise(self, ValueError, at.parse_prof_records, ("   \n# empty\n", "SANDRUNE_PROF pipeline=x vgprs=true"))

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            op = Path(td) / "cli_receipt.json"
            with patch("sys.stdout", buf):
                rc = at.main(["--replay-steamdeck", "--replay-mobile", "--self-test", "--out-receipt", str(op), "--json"])
            pl = json.loads(buf.getvalue())
            self.assertEqual((rc, pl["self_test"]["self_test"]), (0, "PASS"))
            for k in ("steamdeck_rdna2", "rabbit_r1_pvr", "adreno830"):
                at.verify_autotune_receipt(pl[k])
            self.assertEqual(at.load_autotune_receipt(op)["receipt_sha256"], pl["steamdeck_rdna2"]["receipt_sha256"])

        for sym in ("AUTOTUNE_RECEIPT_VERSION", "ProfRecord", "ABBARegimeSample", "ABBACandidateSweep",
                    "diagnose_unseen_chip", "evaluate_abba_sweep", "run_unseen_chip_autotune", "verify_autotune_receipt"):
            self.assertTrue(hasattr(evolve, sym) and sym in evolve.__all__, sym)


if __name__ == "__main__":
    unittest.main(verbosity=2)
