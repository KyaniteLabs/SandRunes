#!/usr/bin/env python3
"""Unit tests for tools/sandrune/lab/quant_pareto_runner.py (Row 11)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SANDRUNE_DIR = _REPO_ROOT / "tools" / "sandrune"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SANDRUNE_DIR) not in sys.path:
    sys.path.insert(0, str(_SANDRUNE_DIR))

from tools.sandrune.lab import quant_pareto_runner as qpr  # noqa: E402
import model_recommender as mr  # noqa: E402
import planner_base as pb  # noqa: E402
import quant_planner as qp  # noqa: E402
import roofline_ceiling as rc  # noqa: E402


class TestQuantParetoRunner(unittest.TestCase):
    def test_row11_matrix_completeness(self) -> None:
        expected = (
            "Q8_0",
            "Q6_K",
            "Q5_K_M",
            "Q4_K_M",
            "UD-Q4_K_XL",
            "IQ4_NL",
            "IQ4_XS",
            "IQ3_XXS",
            "IQ2_XXS",
            "FITQ2-fq4",
            "FITQ2-fq2",
            "NVFP4",
            "MXFP4",
            "Q1_0",
        )
        self.assertEqual(qpr.ROW11_CANONICAL_QUANTS, expected)
        self.assertEqual(len(qpr.ROW11_CANONICAL_QUANTS), 14)
        self.assertEqual(set(qpr.QUANT_SPECS.keys()), set(expected))
        self.assertEqual(qpr.QUANT_SPECS["Q1_0"].ggml_type_id, 41)
        self.assertEqual(qpr.QUANT_SPECS["MXFP4"].ggml_type_id, 39)
        self.assertEqual(qpr.QUANT_SPECS["NVFP4"].ggml_type_id, 40)
        self.assertAlmostEqual(qpr.QUANT_SPECS["Q1_0"].bpw, 1.125, places=9)
        self.assertAlmostEqual(qpr.QUANT_SPECS["MXFP4"].bpw, 4.25, places=9)
        self.assertAlmostEqual(qpr.QUANT_SPECS["NVFP4"].bpw, 4.5, places=9)
        self.assertAlmostEqual(qpr.QUANT_SPECS["FITQ2-fq4"].bpw, 4.0, places=9)
        self.assertAlmostEqual(qpr.QUANT_SPECS["FITQ2-fq2"].bpw, 2.0, places=9)

        # Missing one quant must fail closed.
        fixture = qpr.build_synthetic_dry_run_fixture()
        run_missing = copy.deepcopy(fixture["runs"][0])
        run_missing["rows"] = [r for r in run_missing["rows"] if r["quant_id"] != "NVFP4"]
        with self.assertRaises(qpr.ParetoRunnerError) as ctx:
            qpr.evaluate_silicon_model_run(run_missing, n_resamples=200)
        self.assertEqual(ctx.exception.code, "INCOMPLETE_ROW11_MATRIX")

        # Duplicate quant must fail closed.
        run_dup = copy.deepcopy(fixture["runs"][0])
        run_dup["rows"].append(copy.deepcopy(run_dup["rows"][0]))
        with self.assertRaises(qpr.ParetoRunnerError) as ctx_dup:
            qpr.evaluate_silicon_model_run(run_dup, n_resamples=200)
        self.assertEqual(ctx_dup.exception.code, "DUPLICATE_QUANT")

    def test_provenance_mismatch_fails_closed(self) -> None:
        fixture = qpr.build_synthetic_dry_run_fixture()
        for field in qpr.PROVENANCE_KEYS:
            with self.subTest(field=field):
                run_bad = copy.deepcopy(fixture["runs"][0])
                run_bad["rows"][3]["provenance"][field] = "f" * 64
                with self.assertRaises(qpr.ParetoRunnerError) as ctx:
                    qpr.evaluate_silicon_model_run(run_bad, n_resamples=200)
                self.assertEqual(ctx.exception.code, "PROVENANCE_MISMATCH")

        # Malformed non-hex64 SHA fails closed.
        run_mal = copy.deepcopy(fixture["runs"][0])
        run_mal["provenance"]["base_weights_sha256"] = "not-a-sha"
        with self.assertRaises(qpr.ParetoRunnerError) as ctx_mal:
            qpr.evaluate_silicon_model_run(run_mal, n_resamples=200)
        self.assertEqual(ctx_mal.exception.code, "INVALID_PROVENANCE")

    def test_kld_tiers_and_nan_rejection(self) -> None:
        self.assertEqual(qpr.classify_kld_tier(0.0)["tier"], "TIER_A")
        self.assertEqual(qpr.classify_kld_tier(0.05)["tier"], "TIER_A")
        self.assertEqual(qpr.classify_kld_tier(0.0501)["tier"], "TIER_B")
        self.assertEqual(qpr.classify_kld_tier(0.15)["tier"], "TIER_B")
        self.assertEqual(qpr.classify_kld_tier(0.1501)["tier"], "REJECT")

        # Existing stricter tracks (muse_glimmer=0.03, qwen3_4b=0.04) stay strictly enforced.
        mg = qpr.classify_kld_tier(0.035, track="muse_glimmer")
        self.assertEqual(mg["tier_a_max"], 0.03)
        self.assertEqual(mg["tier"], "TIER_B")
        q3 = qpr.classify_kld_tier(0.045, track="qwen3_4b")
        self.assertEqual(q3["tier_a_max"], 0.04)
        self.assertEqual(q3["tier"], "TIER_B")

        for bad in (float("nan"), float("inf"), float("-inf"), -0.001, True, None, "0.01"):
            with self.subTest(bad=bad):
                with self.assertRaises(qpr.ParetoRunnerError) as ctx:
                    qpr.classify_kld_tier(bad)
                self.assertEqual(ctx.exception.code, "INVALID_KLD")

    def test_topp_agreement_and_wilson_ci(self) -> None:
        res_mid = qpr.evaluate_topp_agreement(180, 200)
        self.assertAlmostEqual(res_mid["agreement"], 0.90, places=12)
        self.assertLess(res_mid["ci95_low"], 0.90)
        self.assertGreater(res_mid["ci95_high"], 0.90)
        # Closed-form check against Wilson score formula for k=180, n=200, z=1.959963984540054.
        z = qpr.WILSON_Z_95
        p, n = 0.90, 200.0
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
        self.assertAlmostEqual(res_mid["ci95_low"], center - half, places=12)
        self.assertAlmostEqual(res_mid["ci95_high"], center + half, places=12)

        res_zero = qpr.evaluate_topp_agreement(0, 200)
        self.assertEqual(res_zero["ci95_low"], 0.0)
        self.assertGreater(res_zero["ci95_high"], 0.0)
        res_full = qpr.evaluate_topp_agreement(200, 200)
        self.assertEqual(res_full["ci95_high"], 1.0)
        self.assertLess(res_full["ci95_low"], 1.0)

        for bad_n in (199, 201, 0, -5):
            with self.subTest(bad_n=bad_n):
                with self.assertRaises(qpr.ParetoRunnerError) as ctx:
                    qpr.evaluate_topp_agreement(min(bad_n, 100) if bad_n > 0 else 0, bad_n)
                self.assertEqual(ctx.exception.code, "INVALID_TOPP_ITEM_COUNT")

        with self.assertRaises(qpr.ParetoRunnerError):
            qpr.evaluate_topp_agreement(201, 200)

    def test_unsupported_config_excluded_from_holm_and_pareto(self) -> None:
        fixture = qpr.build_synthetic_dry_run_fixture()
        vk_run = copy.deepcopy(fixture["runs"][0])  # apple_agx_m1 / vulkan
        res = qpr.evaluate_silicon_model_run(vk_run, n_resamples=400)
        # 14 canonical - 1 baseline - 2 FITQ2 unsupported = 11 candidates * 3 metrics = 33.
        self.assertEqual(res["measured_quants"], 12)
        self.assertEqual(res["unsupported_quants"], 2)
        self.assertEqual(res["holm_m"], 33)
        self.assertEqual(res["pareto"]["excluded_unsupported"], ["FITQ2-fq2", "FITQ2-fq4"])
        self.assertNotIn("FITQ2-fq4", res["pareto"]["frontier_ids"])
        self.assertNotIn("FITQ2-fq2", res["pareto"]["frontier_ids"])

        # Non-allowlisted reason must fail closed.
        bad_reason = copy.deepcopy(vk_run)
        for r in bad_reason["rows"]:
            if r["quant_id"] == "FITQ2-fq4":
                r["reason"] = "BOGUS_REASON"
        with self.assertRaises(qpr.ParetoRunnerError) as ctx_reason:
            qpr.evaluate_silicon_model_run(bad_reason, n_resamples=200)
        self.assertEqual(ctx_reason.exception.code, "UNKNOWN_UNSUPPORTED_REASON")

        # Claiming MEASURED for FITQ2 on Vulkan must fail closed.
        bad_meas = copy.deepcopy(fixture["runs"][1])  # cpu has measured FITQ2 rows
        bad_meas["silicon_id"] = "apple_agx_m1"
        bad_meas["backend"] = "vulkan"
        with self.assertRaises(qpr.ParetoRunnerError) as ctx_meas:
            qpr.evaluate_silicon_model_run(bad_meas, n_resamples=200)
        self.assertEqual(ctx_meas.exception.code, "UNSUPPORTED_BACKEND_MEASURED")

    def test_n12_abba_exact_holm_per_silicon_model(self) -> None:
        fixture = qpr.build_synthetic_dry_run_fixture()
        cpu_run = copy.deepcopy(fixture["runs"][1])  # all 14 measured
        res = qpr.evaluate_silicon_model_run(cpu_run, n_resamples=400, seed=12345)
        self.assertEqual(res["family_key"], "cpu::qwen4-35b-a3b")
        self.assertEqual(res["abba_n_blocks"], 12)
        self.assertEqual(res["abba_warmup"], 2)
        self.assertEqual(res["measured_passes_per_candidate_metric"], 48)
        self.assertEqual(res["holm_m"], 39)
        self.assertAlmostEqual(res["holm_min_achievable_p_adj"], 39 * (2.0 / 4096.0), places=12)
        self.assertLess(res["holm_min_achievable_p_adj"], 0.05)

        # Every non-baseline metric hypothesis reaches exact Wilcoxon min p = 2/4096 and passes Holm < 0.05.
        for row in res["rows"]:
            if row["quant_id"] == "Q8_0":
                continue
            for m_name, _ in qpr.PRIMARY_METRICS:
                m_res = row["metrics"][m_name]
                self.assertAlmostEqual(m_res["p_wilcoxon"], 2.0 / 4096.0, places=12)
                self.assertAlmostEqual(m_res["p_holm"], 39 * (2.0 / 4096.0), places=12)
                self.assertEqual(m_res["verdict"], "SIGNIFICANT_WIN")

        # Short ABBA sample count (!= 24 per arm) must fail closed.
        short_run = copy.deepcopy(cpu_run)
        short_run["rows"][1]["abba"]["tg64_tps"]["raw_b"] = short_run["rows"][1]["abba"]["tg64_tps"]["raw_b"][:-2]
        with self.assertRaises(qpr.ParetoRunnerError) as ctx_short:
            qpr.evaluate_silicon_model_run(short_run, n_resamples=200)
        self.assertEqual(ctx_short.exception.code, "INVALID_ABBA")

    def test_pareto_dominance_and_determinism(self) -> None:
        cands = [
            {"quant_id": "A", "kld": 0.02, "pp512_tps": 100.0, "tg64_tps": 20.0, "peak_vram_mib": 1000.0, "status": "MEASURED", "kld_tier": "TIER_A"},
            {"quant_id": "B", "kld": 0.03, "pp512_tps": 95.0, "tg64_tps": 18.0, "peak_vram_mib": 1100.0, "status": "MEASURED", "kld_tier": "TIER_A"},
            {"quant_id": "C", "kld": 0.01, "pp512_tps": 90.0, "tg64_tps": 16.0, "peak_vram_mib": 1200.0, "status": "MEASURED", "kld_tier": "TIER_A"},
            {"quant_id": "D", "kld": 0.20, "pp512_tps": 900.0, "tg64_tps": 900.0, "peak_vram_mib": 100.0, "status": "MEASURED", "kld_tier": "REJECT"},
            {"quant_id": "E", "kld": 0.00, "pp512_tps": 999.0, "tg64_tps": 999.0, "peak_vram_mib": 1.0, "status": "UNSUPPORTED_CONFIG", "kld_tier": "TIER_A"},
        ]
        p1 = qpr.compute_pareto_frontier(cands)
        p2 = qpr.compute_pareto_frontier(list(reversed(cands)))
        self.assertEqual(p1, p2)
        self.assertEqual(p1["frontier_ids"], ["C", "A"])
        self.assertEqual(p1["dominated_by"], {"B": ["A"]})
        self.assertEqual(p1["excluded_kld_reject"], ["D"])
        self.assertEqual(p1["excluded_unsupported"], ["E"])

    def test_emitter_schema_matches_all_four_consumers(self) -> None:
        fixture = qpr.build_synthetic_dry_run_fixture()
        # Attempt to loosen existing stricter muse_glimmer gate (0.03 -> 0.09); must stay clamped <= 0.03.
        proposed = {
            "muse_glimmer": {"kld_max": 0.09, "ppl_delta_pct_max": 5.0, "niah_min": 0.50},
            "qwen3_4b": {"kld_max": 0.025, "ppl_delta_pct_max": 0.8, "niah_min": 0.95},
        }
        receipt = qpr.run_suite(fixture, n_resamples=300, proposed_gates=proposed, as_of="2026-12-28")
        patches = receipt["emitted_patches"]
        self.assertEqual(
            set(patches.keys()),
            {"planner_catalogs", "model_recommender", "model_catalog", "quality_gate_registry"},
        )

        # 1. planner_catalogs.json compatibility.
        pc = patches["planner_catalogs"]
        dmap = pc["quant_planner.dtype_ggml_type"]
        self.assertEqual(dmap["q1_0"], 41)
        self.assertEqual(dmap["mxfp4"], 39)
        self.assertEqual(dmap["nvfp4"], 40)
        for key, tid in dmap.items():
            self.assertIn(tid, pb.GGML_TYPE_SPEC, key)
        for old_key in qp.DTYPE_GGML_TYPE:
            self.assertIn(old_key, dmap)
        self.assertEqual(set(pc["quant_planner.row11_quant_specs"].keys()), set(qpr.ROW11_CANONICAL_QUANTS))

        # 2. model_recommender.py compatibility (MXFP4/NVFP4/UD-Q4_K_XL/FITQ2 distinct).
        rec_p = patches["model_recommender"]
        self.assertEqual(rec_p["accelerator_classes"], list(mr.ACCELERATOR_CLASSES))
        compiled = [(re.compile(entry["pattern"]), entry["quant"]) for entry in rec_p["quant_tag_patterns"]]
        for sample_name, expected_tag in (
            ("model-MXFP4.gguf", "MXFP4"),
            ("model-NVFP4.gguf", "NVFP4"),
            ("model-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
            ("model-FITQ2-fq4.fitq", "FITQ2-fq4"),
            ("model-FITQ2-fq2.fitq", "FITQ2-fq2"),
            ("model-Q1_0.gguf", "Q1_0"),
        ):
            matched = next((tag for pat, tag in compiled if pat.search(sample_name.upper())), None)
            self.assertEqual(matched, expected_tag, sample_name)
        for sid in rec_p["quant_overrides_by_silicon"]:
            self.assertIn(sid, mr.ACCELERATOR_CLASSES)

        # 3. model_catalog.json schema_version=1 compatibility.
        mc = patches["model_catalog"]
        self.assertEqual(mc["schema_version"], 1)
        self.assertEqual(mc["accelerator_classes"], list(mr.ACCELERATOR_CLASSES))
        with tempfile.TemporaryDirectory() as td:
            cat_path = Path(td) / "model_catalog.json"
            pb.atomic_write_json(cat_path, mc)
            loaded = mr.load_catalog_json(cat_path)
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded["models"]), 1)
            mdl = loaded["models"][0]
            self.assertEqual(set(mdl["expected_decode_tps"].keys()), set(mr.ACCELERATOR_CLASSES))
            self.assertEqual(set(mdl["min_free_mem_gib"].keys()), {q["quant"] for q in mdl["quants"]})

        # 4. QUALITY_GATE_REGISTRY compatibility and monotonic non-loosening invariant.
        qgr = patches["quality_gate_registry"]
        built = {k: rc.QualityThresholds(**v) for k, v in qgr.items()}
        self.assertLessEqual(built["muse_glimmer"].kld_max, rc.QUALITY_GATE_REGISTRY["muse_glimmer"].kld_max)
        self.assertLessEqual(built["muse_glimmer"].ppl_delta_pct_max, rc.QUALITY_GATE_REGISTRY["muse_glimmer"].ppl_delta_pct_max)
        self.assertGreaterEqual(built["muse_glimmer"].niah_min, rc.QUALITY_GATE_REGISTRY["muse_glimmer"].niah_min)
        self.assertAlmostEqual(built["qwen3_4b"].kld_max, 0.025, places=12)
        gate_res = rc.evaluate_quality_gate("qwen3_4b", kld=0.02, ppl_delta_pct=0.5, niah=0.96, registry=built)
        self.assertEqual(gate_res["verdict"], "PASS")

    def test_2026_frontier_quality_tracks_with_legacy_qwen3_4b_fixture(self) -> None:
        # First-class 2026 frontier tracks (kld_max, niah_min, ppl_delta_pct_max) are registered alongside the retired 2025 fixture.
        expected_tracks = {
            "qwen35_4b": (0.04, 0.92, 1.0), "dory2_4b": (0.04, 0.92, 1.0), "qwen4": (0.04, 0.92, 1.0),
            "gemma4_12b": (0.035, 0.92, 1.0), "selfforge_12b": (0.03, 0.92, 1.0), "selfforge_35b": (0.03, 0.92, 1.0),
            "minicpm_o_5_5": (0.045, 0.9, 1.2), "lfm3": (0.045, 0.9, 1.2),
            "qwen3_4b": (0.04, 0.92, 1.0),
        }
        for track, (kld_max, niah_min, ppl_max) in expected_tracks.items():
            with self.subTest(track=track):
                th = rc.QUALITY_GATE_REGISTRY[track]
                self.assertEqual((th.kld_max, th.niah_min, th.ppl_delta_pct_max), (kld_max, niah_min, ppl_max))
                # classify_kld_tier: Tier A is capped by the track (never the global 0.05) and the boundary is inclusive.
                at_max = qpr.classify_kld_tier(kld_max, track=track)
                self.assertEqual((at_max["tier"], at_max["tier_a_max"], at_max["track_kld_max"]), ("TIER_A", kld_max, kld_max))
                self.assertEqual(qpr.classify_kld_tier(kld_max + 1e-4, track=track)["tier"], "TIER_B")
                # evaluate_quality_gate: PASS exactly at the thresholds, FAIL on each first exceeded metric.
                self.assertEqual(rc.evaluate_quality_gate(track, kld=kld_max, ppl_delta_pct=ppl_max, niah=niah_min)["verdict"], "PASS")
                self.assertEqual(rc.evaluate_quality_gate(track, kld=kld_max + 1e-4, ppl_delta_pct=ppl_max, niah=niah_min)["failures"], ["kld"])
                self.assertEqual(rc.evaluate_quality_gate(track, kld=kld_max, ppl_delta_pct=ppl_max + 1e-4, niah=niah_min)["failures"], ["ppl"])
                self.assertEqual(rc.evaluate_quality_gate(track, kld=kld_max, ppl_delta_pct=ppl_max, niah=niah_min - 1e-4)["failures"], ["niah"])
        with self.assertRaises(qpr.ParetoRunnerError) as ctx:
            qpr.classify_kld_tier(0.01, track="qwen3_4b_retired")
        self.assertEqual(ctx.exception.code, "UNKNOWN_QUALITY_TRACK")
        with self.assertRaises(rc.RoofModelError):
            rc.evaluate_quality_gate("qwen3_4b_retired", kld=0.01, ppl_delta_pct=0.1, niah=0.99)

        # End-to-end: a run spec may target a 2026 track. MXFP4 (kld 0.031) is TIER_A under `default` but TIER_B
        # under the stricter `selfforge_12b` track, so the track is threaded through every row.
        fixture = qpr.build_synthetic_dry_run_fixture()
        run = copy.deepcopy(fixture["runs"][0])
        run["quality_track"] = "selfforge_12b"
        res = qpr.evaluate_silicon_model_run(run, n_resamples=200)
        self.assertEqual(res["quality_track"], "selfforge_12b")
        by_id = {r["quant_id"]: r for r in res["rows"]}
        self.assertEqual(by_id["MXFP4"]["kld_tier"], "TIER_B")
        self.assertEqual(by_id["IQ4_NL"]["kld_tier"], "TIER_A")
        for row in res["rows"]:
            if row["status"] == qpr.STATUS_MEASURED:
                self.assertEqual((row["kld_info"]["track"], row["kld_info"]["tier_a_max"]), ("selfforge_12b", 0.03))

        # Emitted patches carry the full base registry (2026 tracks + legacy fixture) without loosening any gate.
        receipt = qpr.run_suite(fixture, n_resamples=200, proposed_gates={"dory2_4b": {"kld_max": 0.09, "ppl_delta_pct_max": 5.0, "niah_min": 0.5}})
        qgr = receipt["emitted_patches"]["quality_gate_registry"]
        self.assertTrue(set(expected_tracks) <= set(qgr), sorted(qgr))
        self.assertEqual(qgr["dory2_4b"], {"kld_max": 0.04, "ppl_delta_pct_max": 1.0, "niah_min": 0.92})
        self.assertEqual(qgr["qwen3_4b"], {"kld_max": 0.04, "ppl_delta_pct_max": 1.0, "niah_min": 0.92})

    def test_cli_dry_run_and_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "receipt.json"
            emit_dir = Path(td) / "patches"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.sandrune.lab.quant_pareto_runner",
                    "--dry-run",
                    "--resamples",
                    "200",
                    "--out",
                    str(out_path),
                    "--emit-dir",
                    str(emit_dir),
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertTrue(summary["synthetic_dry_run"])
            self.assertEqual(summary["n_canonical_quants"], 14)
            by_key = {r["family_key"]: r for r in summary["runs"]}
            self.assertEqual(by_key["apple_agx_m1::qwen4-35b-a3b"]["holm_m"], 33)
            self.assertEqual(by_key["cpu::qwen4-35b-a3b"]["holm_m"], 39)
            self.assertTrue(out_path.is_file())
            for name in (
                "planner_catalogs_patch.json",
                "model_recommender_patch.json",
                "model_catalog_patch.json",
                "quality_gate_registry_patch.json",
            ):
                self.assertTrue((emit_dir / name).is_file(), name)

        # Direct script invocation also works.
        proc_direct = subprocess.run(
            [sys.executable, str(_SANDRUNE_DIR / "lab" / "quant_pareto_runner.py"), "--dry-run", "--resamples", "200"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc_direct.returncode, 0, proc_direct.stderr)

        # Package layout + trailing whitespace + naming hygiene.
        runner_path = _SANDRUNE_DIR / "lab" / "quant_pareto_runner.py"
        test_path = _SANDRUNE_DIR / "tests" / "test_quant_pareto_runner.py"
        for p in (runner_path, test_path):
            self.assertTrue(p.is_file())
            self.assertRegex(p.stem, r"^[a-z0-9_]+$")
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                self.assertEqual(line, line.rstrip(), f"trailing whitespace at {p.name}:{lineno}")


    def test_core_basis_taxonomy_and_prune_separation(self) -> None:
        self.assertEqual(
            qpr.CORE_KERNEL_BASIS_QUANTS,
            ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XXS"),
        )
        # Disjointness: basis, scoped specials, and pruned whole-model skip list never overlap.
        self.assertFalse(set(qpr.CORE_KERNEL_BASIS_QUANTS) & qpr.PRUNED_WHOLE_MODEL_QUANTS)
        self.assertFalse(set(qpr.CORE_KERNEL_BASIS_QUANTS) & set(qpr.SCOPED_SPECIAL_QUANTS.keys()))
        for req_pruned in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "BF16_AGX_VK", "FITQ2-fq2"):
            self.assertIn(req_pruned, qpr.PRUNED_WHOLE_MODEL_QUANTS)
        # Per-tensor QT-01 dtypes stay intact (no over-pruning of internal planner dtypes).
        for keep_internal in ("q4_k", "q5_k", "q6_k", "q8_0", "iq4_nl", "iq4_xs", "iq3_xxs"):
            self.assertIn(keep_internal, qp.DTYPE_GGML_TYPE)
        # End-to-end --core-basis CLI dry-run (6 candidates * 3 metrics = holm_m 18).
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.sandrune.lab.quant_pareto_runner",
                "--dry-run",
                "--core-basis",
                "--resamples",
                "200",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["n_canonical_quants"], 7)
        self.assertEqual(summary["runs"][0]["holm_m"], 18)


if __name__ == "__main__":
    unittest.main()
