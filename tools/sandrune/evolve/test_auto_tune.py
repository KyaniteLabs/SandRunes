#!/usr/bin/env python3
"""
Unit, adversarial, tamper-resistance, and replay tests for tools/sandrune/evolve/auto_tune.py.

Runs cleanly under both `python3` and `python3 -O` using pure Python stdlib
(zero bare assert statements).
"""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.sandrune import evolve
from tools.sandrune.evolve import auto_tune
from tools.sandrune.evolve.bootstrap import _canonical_sha256, canonical_json_dumps
from tools.sandrune.evolve.unified_gate import BootstrapIslandEvolutionDB


class TestAutoTuneClosedLoop(unittest.TestCase):
    def test_steamdeck_rdna2_closed_loop_replay_and_seal(self) -> None:
        sealed, prof_records, sweeps = auto_tune.build_steamdeck_rdna2_replay()
        diag = auto_tune.diagnose_unseen_chip(sealed, prof_records)

        self.assertEqual(diag.device_name, "AMD Radeon Graphics (RADV VANGOGH)")
        self.assertEqual(diag.cpu_island, "cpu_avx2")
        self.assertEqual(diag.overall_arbitration_winner, "gpu")
        self.assertEqual(len(diag.findings), 4)

        n1_finding = diag.findings[0]
        self.assertEqual(n1_finding.quant, "q4_0")
        self.assertIn("occupancy_capped", n1_finding.bottlenecks)
        self.assertIn("bw_underperforming", n1_finding.bottlenecks)
        self.assertIn("GGML_VK_DISABLE_Q4_0_SB8=1", n1_finding.proposed_hypotheses)
        self.assertGreater(len(diag.hypotheses), 0)
        self.assertEqual(diag.hypotheses[0].hypothesis_id, "GGML_VK_DISABLE_Q4_0_SB8=1")

        receipt, db = auto_tune.run_unseen_chip_autotune(sealed, prof_records, sweeps)
        auto_tune.verify_autotune_receipt(receipt, sealed_profile=sealed, evolution_db=db)

        self.assertEqual(receipt["receipt_version"], auto_tune.AUTOTUNE_RECEIPT_VERSION)
        self.assertEqual(receipt["admitted_candidate_ids"], ["radv_vangogh_disable_q4_0_sb8"])
        self.assertEqual(
            receipt["rejected_candidate_ids"],
            [
                "radv_vangogh_disable_mmvq_regressive",
                "radv_vangogh_disable_f16_b_bad_correctness",
            ],
        )
        self.assertEqual(len(db.rejected_log), 2)

        win_eval = receipt["evaluations"][0]
        self.assertTrue(win_eval["passed"])
        self.assertAlmostEqual(win_eval["weighted_geomean_speedup"], 1.17587, places=3)
        by_reg = {r["regime"]: r for r in win_eval["regime_results"]}
        self.assertAlmostEqual(by_reg["decode_n1"]["baseline_mean_us"], 817.62, places=2)
        self.assertAlmostEqual(by_reg["decode_n1"]["candidate_mean_us"], 589.77, places=2)
        self.assertAlmostEqual(by_reg["decode_n1"]["delta_pct"], 38.6337, places=2)
        self.assertAlmostEqual(by_reg["decode_n4"]["delta_pct"], -7.6042, places=2)
        self.assertAlmostEqual(by_reg["decode_n8"]["delta_pct"], -7.6231, places=2)
        self.assertAlmostEqual(by_reg["prefill_n512"]["delta_pct"], 16.8899, places=2)

        self.assertEqual(len(receipt["recommendations"]), 1)
        rec = receipt["recommendations"][0]
        self.assertEqual(rec["target_file"], "ggml/src/ggml-vulkan/ggml-vulkan.cpp")
        self.assertEqual(rec["opt_in_override_env"], "GGML_VK_FORCE_Q4_0_SB8=1")
        self.assertEqual(rec["vgpr_delta"], -24)
        self.assertAlmostEqual(rec["wave_delta"], 14.0, places=4)
        self.assertEqual(rec["capability_predicate"]["vulkan_vendor_id"], "0x1002")
        self.assertTrue(rec["capability_predicate"]["fp16_dot2"])
        self.assertFalse(rec["capability_predicate"]["coopmat_support"])

        # Round-trip isolated EvolutionDB and atomic receipt disk persistence.
        reloaded_db = BootstrapIslandEvolutionDB.from_dict(db.to_dict())
        self.assertEqual(
            reloaded_db.slice_winners[(receipt["gpu_island"], "autotune_q4_0")].candidate_id,
            "radv_vangogh_disable_q4_0_sb8",
        )
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "steamdeck_receipt.json"
            auto_tune.save_autotune_receipt(out_path, receipt)
            loaded = auto_tune.load_autotune_receipt(
                out_path, sealed_profile=sealed, evolution_db=reloaded_db
            )
            self.assertEqual(loaded["receipt_sha256"], receipt["receipt_sha256"])

    def test_rabbit_r1_cpu_fallback_and_adreno830_mobile_replays(self) -> None:
        r1_prof, r1_recs, r1_sweeps = auto_tune.build_rabbit_r1_mobile_replay()
        r1_diag = auto_tune.diagnose_unseen_chip(r1_prof, r1_recs)
        self.assertEqual(r1_diag.cpu_island, "cpu_neon")
        self.assertEqual(r1_diag.overall_arbitration_winner, "cpu_neon")
        self.assertIn("cpu_fallback_preferred", r1_diag.findings[0].bottlenecks)
        self.assertEqual(r1_diag.hypotheses[0].hypothesis_id, "cpu_fallback")

        r1_receipt, r1_db = auto_tune.run_unseen_chip_autotune(r1_prof, r1_recs, r1_sweeps)
        auto_tune.verify_autotune_receipt(r1_receipt, sealed_profile=r1_prof, evolution_db=r1_db)
        self.assertEqual(r1_receipt["admitted_candidate_ids"], ["rabbit_r1_cpu_neon_q1_0_skvp"])
        self.assertEqual(r1_receipt["rejected_candidate_ids"], ["rabbit_r1_gpu_spill_reject"])
        r1_rec = r1_receipt["recommendations"][0]
        self.assertEqual(r1_rec["target_island"], "cpu_neon")
        self.assertEqual(r1_rec["target_file"], "tools/sandrune/sandrune")
        self.assertEqual(r1_rec["opt_in_override_env"], "SANDRUNE_FORCE_GPU=1")
        self.assertEqual(len(r1_db.islands["cpu_neon"]), 1)
        self.assertEqual(len(r1_db.islands[r1_receipt["gpu_island"]]), 0)

        a_prof, a_recs, a_sweeps = auto_tune.build_adreno830_mobile_replay()
        a_diag = auto_tune.diagnose_unseen_chip(a_prof, a_recs)
        self.assertIn("spill_bound", a_diag.findings[0].bottlenecks)
        self.assertIn("occupancy_capped", a_diag.findings[0].bottlenecks)
        self.assertIn("bw_underperforming", a_diag.findings[0].bottlenecks)
        a_receipt, a_db = auto_tune.run_unseen_chip_autotune(a_prof, a_recs, a_sweeps)
        auto_tune.verify_autotune_receipt(a_receipt, sealed_profile=a_prof, evolution_db=a_db)
        self.assertEqual(a_receipt["admitted_candidate_ids"], ["adreno830_disable_mmvq_q4_k"])
        self.assertEqual(a_receipt["recommendations"][0]["target_island"], "unseen_qualcomm_adreno_830")
        self.assertEqual(a_receipt["recommendations"][0]["opt_in_override_env"], "GGML_VK_FORCE_MMVQ=1")


class TestAutoTuneFailClosedAndTamperResistance(unittest.TestCase):
    def test_tampered_sealed_profile_and_tampered_receipt_rejected(self) -> None:
        sealed, prof_records, sweeps = auto_tune.build_steamdeck_rdna2_replay()
        receipt, db = auto_tune.run_unseen_chip_autotune(sealed, prof_records, sweeps)

        bad_prof_hash = copy.deepcopy(sealed)
        bad_prof_hash["profile_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            auto_tune.diagnose_unseen_chip(bad_prof_hash, prof_records)
        with self.assertRaises(ValueError):
            auto_tune.run_unseen_chip_autotune(bad_prof_hash, prof_records, sweeps)

        bad_prof_bw = copy.deepcopy(sealed)
        bad_prof_bw["profile"]["peak_bw_gbs"] = 999.0
        with self.assertRaises(ValueError):
            auto_tune.diagnose_unseen_chip(bad_prof_bw, prof_records)

        # Mutated field without re-signing fails digest check
        bad_sha = copy.deepcopy(receipt)
        bad_sha["target_device_name"] = "Tampered GPU"
        with self.assertRaises(ValueError):
            auto_tune.verify_autotune_receipt(bad_sha)

        # Even if re-signed, promoting a failing candidate into admitted_candidate_ids fails closed
        promoted_fail = copy.deepcopy(receipt)
        promoted_fail["admitted_candidate_ids"].append("radv_vangogh_disable_mmvq_regressive")
        promoted_fail["rejected_candidate_ids"].remove("radv_vangogh_disable_mmvq_regressive")
        promoted_body = {k: v for k, v in promoted_fail.items() if k != "receipt_sha256"}
        promoted_fail["receipt_sha256"] = _canonical_sha256(promoted_body)
        with self.assertRaises(ValueError):
            auto_tune.verify_autotune_receipt(promoted_fail)

        # Forging passed=True on a correctness-failing evaluation fails closed even when re-signed
        forged_pass = copy.deepcopy(receipt)
        forged_pass["evaluations"][2]["passed"] = True
        forged_pass["evaluations"][2]["rejection_reasons"] = []
        forged_pass["admitted_candidate_ids"].append("radv_vangogh_disable_f16_b_bad_correctness")
        forged_pass["rejected_candidate_ids"].remove("radv_vangogh_disable_f16_b_bad_correctness")
        forged_body = {k: v for k, v in forged_pass.items() if k != "receipt_sha256"}
        forged_pass["receipt_sha256"] = _canonical_sha256(forged_body)
        with self.assertRaises(ValueError):
            auto_tune.verify_autotune_receipt(forged_pass)

        # Mutated override env (even if re-signed) fails closed
        bad_override = copy.deepcopy(receipt)
        bad_override["recommendations"][0]["opt_in_override_env"] = "FAKE_OVERRIDE=0"
        bad_override_body = {k: v for k, v in bad_override.items() if k != "receipt_sha256"}
        bad_override["receipt_sha256"] = _canonical_sha256(bad_override_body)
        with self.assertRaises(ValueError):
            auto_tune.verify_autotune_receipt(bad_override)

        # Cross-checking against another sealed profile fails closed
        other_prof, _, _ = auto_tune.build_rabbit_r1_mobile_replay()
        with self.assertRaises(ValueError):
            auto_tune.verify_autotune_receipt(receipt, sealed_profile=other_prof, evolution_db=db)

        # Loading NaN JSON from disk fails closed
        with tempfile.TemporaryDirectory() as td:
            bad_json = Path(td) / "bad_nan.json"
            bad_json.write_text('{"receipt_version": "sandrunes.autotune_receipt.v1", "x": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                auto_tune.load_autotune_receipt(bad_json)

    def test_sweep_gate_rejects_every_failure_mode(self) -> None:
        sealed, prof_records, _ = auto_tune.build_steamdeck_rdna2_replay()
        base_smp = auto_tune.ABBARegimeSample(
            regime="decode_n1",
            op="MUL_MAT",
            n_cols=1,
            quant="q4_0",
            a1_us=(817.0, 818.0),
            b1_us=(600.0, 601.0),
            b2_us=(600.5, 600.5),
            a2_us=(817.5, 817.5),
            bytes_moved=33_103_872.0,
            flops=117_440_512.0,
            weight=1.0,
        )
        drift_smp = auto_tune.ABBARegimeSample(
            regime="decode_n1",
            op="MUL_MAT",
            n_cols=1,
            quant="q4_0",
            a1_us=(700.0, 700.0),
            b1_us=(600.0, 600.0),
            b2_us=(600.0, 600.0),
            a2_us=(1000.0, 1000.0),
            bytes_moved=33_103_872.0,
            flops=117_440_512.0,
            weight=1.0,
        )
        flat_smp = auto_tune.ABBARegimeSample(
            regime="decode_n1",
            op="MUL_MAT",
            n_cols=1,
            quant="q4_0",
            a1_us=(800.0, 800.0),
            b1_us=(796.0, 796.0),
            b2_us=(796.0, 796.0),
            a2_us=(800.0, 800.0),
            bytes_moved=33_103_872.0,
            flops=117_440_512.0,
            weight=1.0,
        )
        spill_smp = auto_tune.ABBARegimeSample(
            regime="decode_n1",
            op="MUL_MAT",
            n_cols=1,
            quant="q4_0",
            a1_us=(817.0, 818.0),
            b1_us=(600.0, 601.0),
            b2_us=(600.5, 600.5),
            a2_us=(817.5, 817.5),
            bytes_moved=33_103_872.0,
            flops=117_440_512.0,
            weight=1.0,
            baseline_spills=0,
            candidate_spills=2,
        )

        failing_sweeps = (
            auto_tune.ABBACandidateSweep(
                candidate_id="fail_compiler",
                hypothesis_id="GGML_VK_DISABLE_Q4_0_SB8=1",
                env_vars={"GGML_VK_DISABLE_Q4_0_SB8": "1"},
                quant="q4_0",
                correctness_passed=10,
                correctness_total=10,
                compiler_ok=False,
                samples=(base_smp,),
            ),
            auto_tune.ABBACandidateSweep(
                candidate_id="fail_zero_correctness",
                hypothesis_id="GGML_VK_DISABLE_Q4_0_SB8=1",
                env_vars={"GGML_VK_DISABLE_Q4_0_SB8": "1"},
                quant="q4_0",
                correctness_passed=0,
                correctness_total=0,
                samples=(base_smp,),
            ),
            auto_tune.ABBACandidateSweep(
                candidate_id="fail_spills",
                hypothesis_id="GGML_VK_DISABLE_Q4_0_SB8=1",
                env_vars={"GGML_VK_DISABLE_Q4_0_SB8": "1"},
                quant="q4_0",
                correctness_passed=10,
                correctness_total=10,
                max_allowed_spills=0,
                samples=(spill_smp,),
            ),
            auto_tune.ABBACandidateSweep(
                candidate_id="fail_thermal_drift",
                hypothesis_id="GGML_VK_DISABLE_Q4_0_SB8=1",
                env_vars={"GGML_VK_DISABLE_Q4_0_SB8": "1"},
                quant="q4_0",
                correctness_passed=10,
                correctness_total=10,
                samples=(drift_smp,),
            ),
            auto_tune.ABBACandidateSweep(
                candidate_id="fail_uplift_threshold",
                hypothesis_id="GGML_VK_DISABLE_Q4_0_SB8=1",
                env_vars={"GGML_VK_DISABLE_Q4_0_SB8": "1"},
                quant="q4_0",
                correctness_passed=10,
                correctness_total=10,
                samples=(flat_smp,),
            ),
        )
        receipt, db = auto_tune.run_unseen_chip_autotune(sealed, prof_records, failing_sweeps)
        auto_tune.verify_autotune_receipt(receipt, sealed_profile=sealed, evolution_db=db)
        self.assertEqual(receipt["admitted_candidate_ids"], [])
        self.assertEqual(len(receipt["rejected_candidate_ids"]), 5)
        self.assertEqual(receipt["recommendations"], [])
        self.assertEqual(len(db.rejected_log), 5)

        unauth_sweep = auto_tune.ABBACandidateSweep(
            candidate_id="unauthorized_island_cand",
            hypothesis_id="GGML_VK_DISABLE_Q4_0_SB8=1",
            env_vars={"GGML_VK_DISABLE_Q4_0_SB8": "1"},
            quant="q4_0",
            correctness_passed=10,
            correctness_total=10,
            target_island="apple_m1",
            samples=(base_smp,),
        )
        with self.assertRaises(ValueError):
            auto_tune.run_unseen_chip_autotune(sealed, prof_records, (unauth_sweep,))

    def test_adversarial_input_validation(self) -> None:
        valid_prof_kwargs = dict(
            pipeline="mul_mat_q4_0",
            vgprs=32,
            sgprs=32,
            spills_s=0,
            spills_v=0,
            lds_bytes=4096,
            waves_per_simd=16.0,
            us_per_run=500.0,
            bytes_moved=1000.0,
            flops=1000.0,
            regime="decode_n1",
            quant="q4_0",
        )
        bad_prof_overrides = [
            {"pipeline": ""},
            {"vgprs": True},
            {"vgprs": -1},
            {"spills_v": True},
            {"us_per_run": 0.0},
            {"us_per_run": float("nan")},
            {"us_per_run": float("inf")},
            {"waves_per_simd": float("-inf")},
            {"waves_per_simd": True},
            {"bytes_moved": 0.0, "flops": 0.0},
            {"op": "FLASH_ATTN"},
            {"n_cols": 0},
            {"n_cols": True},
        ]
        for ov in bad_prof_overrides:
            kw = {**valid_prof_kwargs, **ov}
            with self.assertRaises(ValueError, msg=f"ProfRecord should reject {ov!r}"):
                auto_tune.ProfRecord(**kw)

        valid_smp_kwargs = dict(
            regime="decode_n1",
            op="MUL_MAT",
            n_cols=1,
            quant="q4_0",
            a1_us=(10.0, 11.0),
            b1_us=(8.0, 9.0),
            b2_us=(8.5, 8.5),
            a2_us=(10.5, 10.5),
            bytes_moved=1000.0,
            flops=1000.0,
        )
        bad_smp_overrides = [
            {"a1_us": ()},
            {"a1_us": (10.0,)},
            {"a1_us": (10.0, float("nan"))},
            {"b1_us": (8.0, 0.0)},
            {"b2_us": (8.0, True)},
            {"weight": 0.0},
            {"weight": float("inf")},
            {"baseline_vgprs": True},
            {"candidate_spills": -1},
        ]
        for ov in bad_smp_overrides:
            kw = {**valid_smp_kwargs, **ov}
            with self.assertRaises(ValueError, msg=f"ABBARegimeSample should reject {ov!r}"):
                auto_tune.ABBARegimeSample(**kw)

        good_smp = auto_tune.ABBARegimeSample(**valid_smp_kwargs)
        with self.assertRaises(ValueError):
            auto_tune.ABBACandidateSweep(
                candidate_id="dup_regimes",
                hypothesis_id="GGML_VK_DISABLE_Q4_0_SB8=1",
                env_vars={"GGML_VK_DISABLE_Q4_0_SB8": "1"},
                quant="q4_0",
                samples=(good_smp, good_smp),
                correctness_passed=10,
                correctness_total=10,
            )

        sealed, prof_records, sweeps = auto_tune.build_steamdeck_rdna2_replay()
        with self.assertRaises(ValueError):
            auto_tune.run_unseen_chip_autotune(sealed, prof_records, ())
        with self.assertRaises(ValueError):
            auto_tune.run_unseen_chip_autotune(sealed, prof_records, (sweeps[0], sweeps[0]))

    def test_parse_prof_records_cli_and_package_exports(self) -> None:
        kv_text = (
            "# comment line\n"
            "SANDRUNE_PROF pipeline=mul_mat_vec_q4_0 quant=q4_0 op=MUL_MAT n_cols=1 "
            "regime=decode_n1 vgprs=56 sgprs=48 spills_s=0 spills_v=0 lds_bytes=4096 "
            "waves_per_simd=18.0 us_per_run=817.62 bytes_moved=33103872 flops=117440512\n"
        )
        parsed_kv = auto_tune.parse_prof_records(kv_text)
        self.assertEqual(len(parsed_kv), 1)
        self.assertEqual(parsed_kv[0].vgprs, 56)

        jsonl_text = canonical_json_dumps(parsed_kv[0].to_dict()) + "\n"
        parsed_jsonl = auto_tune.parse_prof_records(jsonl_text)
        self.assertEqual(parsed_jsonl[0], parsed_kv[0])

        with self.assertRaises(ValueError):
            auto_tune.parse_prof_records("   \n# empty\n")
        with self.assertRaises(ValueError):
            auto_tune.parse_prof_records("SANDRUNE_PROF pipeline=x vgprs=true")

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "cli_receipt.json"
            with patch("sys.stdout", buf):
                rc = auto_tune.main(
                    [
                        "--replay-steamdeck",
                        "--replay-mobile",
                        "--self-test",
                        "--out-receipt",
                        str(out_p),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["self_test"]["self_test"], "PASS")
            auto_tune.verify_autotune_receipt(payload["steamdeck_rdna2"])
            auto_tune.verify_autotune_receipt(payload["rabbit_r1_pvr"])
            auto_tune.verify_autotune_receipt(payload["adreno830"])
            loaded_cli = auto_tune.load_autotune_receipt(out_p)
            self.assertEqual(
                loaded_cli["receipt_sha256"], payload["steamdeck_rdna2"]["receipt_sha256"]
            )

        for sym in (
            "AUTOTUNE_RECEIPT_VERSION",
            "ProfRecord",
            "ABBARegimeSample",
            "ABBACandidateSweep",
            "diagnose_unseen_chip",
            "evaluate_abba_sweep",
            "run_unseen_chip_autotune",
            "verify_autotune_receipt",
        ):
            self.assertTrue(hasattr(evolve, sym), msg=f"missing export {sym} in tools.sandrune.evolve")
            self.assertIn(sym, evolve.__all__)


if __name__ == "__main__":
    unittest.main(verbosity=2)
