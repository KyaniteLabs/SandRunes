#!/usr/bin/env python3
"""Negative-mutation regression tests for Phase 0 fail-closed ratchet gates.

Encodes every Astra 6.3 and comorbidity-check exploit (including round-2 final
audit counterexamples) as a permanent test so no gate can silently pass on
asymmetric regressions, policy tampering, missing evidence, NaN/bool inputs,
absent/overwritten driver telemetry, unit mismatches, or fail-open exits.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts  # type: ignore[no-redef]

if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))

from tools.sandrune import fleet_ops  # noqa: E402
from tools.sandrune import hk_coopmat_readiness as hk  # noqa: E402
from tools.sandrune import prove  # noqa: E402
from tools.sandrune import ratchet_evidence as re_comp  # noqa: E402
from tools.sandrune import roofline_ceiling as rc  # noqa: E402
from tools.sandrune import self_optimize  # noqa: E402
from tools.sandrune import stat_bench  # noqa: E402
from tools.sandrune.evolve import export_patch  # noqa: E402
from tools.sandrune.evolve import map_elites  # noqa: E402
from tools.sandrune.evolve import verify_kill_gate as vkg  # noqa: E402
from tools.sandrune.verify_spirv import cli as spv_cli  # noqa: E402


def _make_manifest(*, extra_cells=None) -> dict:
    cells = [
        {
            "cell_id": "m1pro|vulkan|qwen3.5-4b|q8_0|tg128",
            "device_id": "m1pro_hk_0x6f",
            "backend": "vulkan",
            "model_id": "qwen3.5-4b",
            "model_sha256": "a" * 64,
            "quant": "q8_0",
            "metric": "tg128",
            "higher_is_better": True,
            "quality_track": "default",
            "min_executables": 4,
            "require_eos_parity": True,
            "expected_eos_tokens": 64,
        },
    ]
    if extra_cells:
        cells.extend(extra_cells)
    return {
        "schema": re_comp.MANIFEST_SCHEMA,
        "expected_candidate_commit": "1" * 40,
        "expected_parent_commit": "2" * 40,
        "expected_hwm_commit": "3" * 40,
        "required_cells": cells,
    }


def _make_cell(*, cell_id="m1pro|vulkan|qwen3.5-4b|q8_0|tg128", parent=None, hwm=None, cand=None) -> dict:
    return {
        "cell_id": cell_id,
        "device_id": "m1pro_hk_0x6f",
        "backend": "vulkan",
        "model_id": "qwen3.5-4b",
        "model_sha256": "a" * 64,
        "quant": "q8_0",
        "metric": "tg128",
        "higher_is_better": True,
        "raw_arms": {
            "parent": parent or [25.0, 25.1, 24.9, 25.2, 25.0, 25.1],
            "hwm": hwm or [25.0, 25.0, 25.0, 25.0, 25.0, 25.0],
            "candidate": cand or [26.2, 26.3, 26.1, 26.4, 26.2, 26.3],
        },
        "telemetry": {
            "measurement_status": "OBSERVED",
            "executables_expected": 4,
            "executables_observed": 4,
            "spill_count": 0,
            "stack_bytes": 0,
            "reg_count": 64,
            "uma_dup_pages": 0,
        },
        "quality": {
            "track": "default",
            "kld": 0.001,
            "ppl_delta_pct": 0.05,
            "niah": 0.99,
            "eos_tokens_expected": 64,
            "eos_tokens_observed": 64,
        },
    }


def _make_passing_bundle(*, parent=None, hwm=None, cand=None, extra_cells=None) -> dict:
    cells = [_make_cell(parent=parent, hwm=hwm, cand=cand)]
    if extra_cells:
        cells.extend(extra_cells)
    return {
        "schema": re_comp.SCHEMA,
        "epoch_id": "epoch-2026-12-28-m1pro",
        "candidate_commit": "1" * 40,
        "parent_commit": "2" * 40,
        "hwm_commit": "3" * 40,
        "driver_fingerprint": "mesa-hk-27.0-0x6f",
        "toolchain_fingerprint": "clang-19-release",
        "cells": cells,
    }


class TestStatBenchFailClosed(unittest.TestCase):
    def test_20pct_slowdown_at_n3_n4_never_passes_non_inferiority(self) -> None:
        for n in (3, 4):
            res = stat_bench.evaluate_non_inferiority_log_ratio([100.0] * n, [80.0] * n, higher_is_better=True)
            self.assertFalse(res["non_inferior"])
            self.assertEqual(res["verdict"], "INCONCLUSIVE")

    def test_20pct_slowdown_at_n6_is_regression(self) -> None:
        res = stat_bench.evaluate_non_inferiority_log_ratio([100.0] * 6, [80.0] * 6, higher_is_better=True)
        self.assertFalse(res["non_inferior"])
        self.assertEqual(res["verdict"], "REGRESSION")

    def test_asymmetric_regressing_candidate_never_promotes(self) -> None:
        # Astra Blocker #1 counterexample: median=0.98, geomean=0.938 must never pass or promote.
        base = [100.0] * 31
        cand = [98.0] * 16 + [110.0] * 14 + [5.0]
        res = stat_bench.evaluate_non_inferiority_log_ratio(base, cand, higher_is_better=True, n_resamples=400)
        self.assertFalse(res["non_inferior"])
        self.assertNotIn(res["verdict"], ("PROMOTION_ELIGIBLE", "NON_INFERIOR"))

    def test_all_equal_magnitude_n61_uses_exact_binomial_tail(self) -> None:
        # Astra Major #6 counterexample: [1]*37 + [-1]*24 exact binomial tail = 0.0618657 > 0.05.
        _, p = stat_bench.wilcoxon_signed_rank_one_sided_gt([1.0] * 37 + [-1.0] * 24)
        self.assertAlmostEqual(p, 0.0618657, places=5)
        self.assertGreater(p, 0.05)

    def test_nan_inf_bool_rejected_in_both_modern_and_legacy_apis(self) -> None:
        self.assertEqual(
            stat_bench.classify_verdict(higher_is_better=True, ci95_low=float("nan"), ci95_high=1.1, p_holm=0.01),
            "INVALID_INPUT",
        )
        with self.assertRaises(ValueError):
            stat_bench.wilcoxon_signed_rank_exact([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            stat_bench.paired_bootstrap_ci([1.0, True, 3.0], [1.0, 2.0, 3.0])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            stat_bench.analyze_paired_blocks([True] * 8, [2.0] * 8)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            stat_bench.holm_bonferroni([0.01, float("nan")])


class TestTrustedEvidenceCompiler(unittest.TestCase):
    def test_clean_win_promotes(self) -> None:
        res = re_comp.compile_and_verify_evidence(_make_passing_bundle(), _make_manifest(), n_resamples=400)
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["decision"], "PROMOTE")

    def test_reproduces_and_blocks_all_three_astra_b3_exploits(self) -> None:
        manifest = _make_manifest()
        b_empty = _make_passing_bundle()
        b_empty["cells"] = []
        self.assertEqual(re_comp.compile_and_verify_evidence(b_empty, manifest, n_resamples=200)["decision"], "BLOCK_INVALID_EVIDENCE")

        b_fake = _make_passing_bundle(parent=[100.0] * 6, hwm=[100.0] * 6, cand=[99.0] * 6)
        b_fake["cells"][0]["claimed_geomean_speedup"] = 1.05
        b_fake["cells"][0]["claimed_verdict"] = "PROMOTE"
        self.assertEqual(re_comp.compile_and_verify_evidence(b_fake, manifest, n_resamples=200)["decision"], "BLOCK_INVALID_EVIDENCE")

        b_spill = _make_passing_bundle()
        b_spill["cells"][0]["telemetry"]["spill_count"] = 4
        b_spill["cells"][0]["telemetry"]["stack_bytes"] = 4096
        self.assertEqual(re_comp.compile_and_verify_evidence(b_spill, manifest, n_resamples=200)["decision"], "BLOCK_TELEMETRY")

    def test_blocks_policy_tampering_quality_domains_and_contradictory_verdicts(self) -> None:
        manifest = _make_manifest()
        # Swap backend/quant/direction while keeping cell_id
        b_swap = _make_passing_bundle()
        b_swap["cells"][0]["backend"] = "cpu"
        self.assertEqual(re_comp.compile_and_verify_evidence(b_swap, manifest, n_resamples=200)["decision"], "BLOCK_INVALID_EVIDENCE")

        # Tamper candidate SHA
        b_sha = _make_passing_bundle()
        b_sha["candidate_commit"] = "9" * 40
        self.assertEqual(re_comp.compile_and_verify_evidence(b_sha, manifest, n_resamples=200)["decision"], "BLOCK_INVALID_EVIDENCE")

        # Downgrade quality track
        b_trk = _make_passing_bundle()
        b_trk["cells"][0]["quality"]["track"] = "minicpm5"
        self.assertEqual(re_comp.compile_and_verify_evidence(b_trk, manifest, n_resamples=200)["decision"], "BLOCK_QUALITY")

        # Shrink executables_expected below manifest.min_executables
        b_ex = _make_passing_bundle()
        b_ex["cells"][0]["telemetry"]["executables_expected"] = 1
        b_ex["cells"][0]["telemetry"]["executables_observed"] = 1
        self.assertEqual(re_comp.compile_and_verify_evidence(b_ex, manifest, n_resamples=200)["decision"], "BLOCK_TELEMETRY")

        # Drop both EOS keys when manifest requires EOS parity
        b_noeos = _make_passing_bundle()
        b_noeos["cells"][0]["quality"].pop("eos_tokens_expected")
        b_noeos["cells"][0]["quality"].pop("eos_tokens_observed")
        self.assertEqual(re_comp.compile_and_verify_evidence(b_noeos, manifest, n_resamples=200)["decision"], "BLOCK_QUALITY")

        # Impossible quality domains (kld=-1, niah=2)
        b_dom = _make_passing_bundle()
        b_dom["cells"][0]["quality"]["kld"] = -1.0
        b_dom["cells"][0]["quality"]["niah"] = 2.0
        self.assertEqual(re_comp.compile_and_verify_evidence(b_dom, manifest, n_resamples=200)["decision"], "BLOCK_QUALITY")

        # Contradictory claimed_verdict on passing bundle
        b_contra = _make_passing_bundle()
        b_contra["cells"][0]["claimed_verdict"] = "REGRESSION"
        self.assertEqual(re_comp.compile_and_verify_evidence(b_contra, manifest, n_resamples=200)["decision"], "BLOCK_INVALID_EVIDENCE")

    def test_holm_regression_family_not_bypassed_by_unadjusted_p(self) -> None:
        # 2 cells with 5 pairs each: cell 1 regresses with raw p=0.03125, Holm p=0.125 across 4 tests -> INCONCLUSIVE, not BLOCK_REGRESSION.
        c2_m = dict(_make_manifest()["required_cells"][0], cell_id="m1pro|vulkan|qwen3.5-4b|q8_0|pp512", metric="pp512")
        manifest = _make_manifest(extra_cells=[c2_m])
        c1 = _make_cell(parent=[100.0] * 5, hwm=[100.0] * 5, cand=[95.0] * 5)
        c2 = _make_cell(cell_id="m1pro|vulkan|qwen3.5-4b|q8_0|pp512", parent=[100.0] * 5, hwm=[100.0] * 5, cand=[100.5] * 5)
        c2["metric"] = "pp512"
        bundle = _make_passing_bundle(extra_cells=[c2])
        bundle["cells"][0] = c1
        res = re_comp.compile_and_verify_evidence(bundle, manifest, min_pairs=5, n_resamples=200)
        self.assertFalse(res["ok"])
        self.assertEqual(res["decision"], "BLOCK_INCONCLUSIVE")


class TestSiblingFailClosedFixes(unittest.TestCase):
    def test_roofline_unit_mismatch_contradiction_and_promotion_verdict(self) -> None:
        rec = rc.build_abba_receipt(
            receipt_id="r1", baseline_commit="abc1234", device="m1pro", driver="hk",
            model="m", quant="Q4_K", context=4096, kv_policy="f16",
            delta_tps=-2.9, delta_spills=0, stacking_interaction="independent", receipt_path="r.md",
        )
        self.assertEqual(rc.abba_receipt_verdict(rec, max_regression_pct=3.0, baseline_tps=10.0), "FAIL_REGRESSION")
        # Claimed delta_tps_pct=0 contradicting -2.9/10.0=-29% must fail invalid.
        self.assertEqual(rc.abba_receipt_verdict(dict(rec, delta_tps_pct=0.0), baseline_tps=10.0), "FAIL_INVALID_METRIC")
        # Strict promotion helper requires quality_gate PASS.
        self.assertEqual(rc.abba_promotion_verdict(dict(rec, delta_tps=2.0), baseline_tps=10.0), "BLOCKED_QUALITY")
        self.assertEqual(rc.abba_receipt_verdict(dict(rec, quality_gate={"verdict": None})), "BLOCKED_QUALITY")
        self.assertEqual(rc.abba_receipt_verdict(dict(rec, delta_tps=float("nan"))), "FAIL_INVALID_METRIC")
        self.assertEqual(rc.abba_receipt_verdict(dict(rec, delta_spills=2)), "FAIL_SPILLS")
        self.assertTrue(rc.validate_abba_receipt(dict(rec, delta_tps=True)))

    def test_verify_kill_gate_spills_never_overwritten_by_zero_stack(self) -> None:
        # Astra Blocker #4: Spills: 4 followed by Stack Size: 0 must NOT return zero spills.
        parsed = vkg._parse_perf_and_prof("ggml_vulkan: pipeline stats for matmul_q4_k:\n  Spills: 4\n  Stack Size: 0\n")
        self.assertEqual(parsed["pipelines"][0]["spill_count"], 4)
        self.assertEqual(parsed["pipelines"][0]["stack_bytes"], 0)
        self.assertFalse(vkg._prof_zero_spills_observed(parsed["pipelines"]))

        # Missing stats also fail closed.
        missing = vkg._parse_perf_and_prof("ggml_vulkan: pipeline stats for matmul_q4_k:\n  Register Count: 48\n")
        self.assertFalse(vkg._prof_zero_spills_observed(missing["pipelines"]))

    def test_export_patch_rejects_string_false_and_empty_e2e_dict(self) -> None:
        arc = map_elites.ConstrainedMapElitesArchive()
        arc.abba_receipts["rk1"] = {}
        with self.assertRaises(ValueError):
            export_patch.record_e2e_kill_gate_feedback(arc, [{"regime": "rk1", "genome_id": "g1", "passed": "false"}])

    def test_verify_spirv_cli_empty_and_host_guarded_fail_closed(self) -> None:
        self.assertFalse(spv_cli._summarize_checks([], {}, 0, 0.0)["ok"])
        self.assertFalse(spv_cli._summarize_checks([{"status": "HOST-GUARDED"}], {}, 1, 0.0)["ok"])
        self.assertFalse(spv_cli._summarize_checks([{"status": "PASS"}, {"status": "BOGUS"}], {}, 1, 0.0)["ok"])
        self.assertTrue(spv_cli._summarize_checks([{"status": "PASS"}], {}, 1, 0.0)["ok"])

    def test_hk_coopmat_readiness_requires_designated_spill_bucket(self) -> None:
        cts = {b: {"passed": 10, "failed": 0, "skipped": 0} for b in hk.REQUIRED_CTS_BUCKETS}
        cts["f16_f16"]["spills"] = 0  # Wrong bucket; register_pressure_zero_spill has none.
        res = hk.evaluate_upstream_cts_gate(cts, {"files_touched": 13, "additions": 10, "deletions": 1})
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], "HOLD_SPILLS_UNREPORTED")

    def test_fleet_ops_exact_ip_match_bulk_unknown_and_err_modes(self) -> None:
        args = type("A", (), {"topology": None, "json": True})()
        fake_topo = {"expected_git_sha": "", "required_client_configs": ["config.json"], "hosts": [{"name": "box1"}]}
        fake_row = {"name": "box1", "ok": True, "sha": "abc", "cfg": "config.json:ERR"}
        with mock.patch.object(fleet_ops, "probe_host", return_value=fake_row):
            with mock.patch.object(fleet_ops, "load_topology", return_value=fake_topo):
                self.assertEqual(fleet_ops.cmd_parity(args), 1)

        # .2 must not substring-match .20; unknown route for 4 GiB bulk transfer must fail closed.
        status_txt = "100.64.0.20 host20 linux active; direct 192.168.1.20:41641\n"
        out = fleet_ops.evaluate_overlay_route(status_txt, "100.64.0.2", size_bytes=4 * 1024**3)
        self.assertFalse(out["ok"])
        self.assertEqual(out["route"], "unknown")

    def test_prove_rejects_deltas_without_baseline_and_redacts_secrets(self) -> None:
        rec = prove.build_prove_receipt(model_name="m.gguf", model_size_bytes=4 * 1024**3, sandrunes_pp_tps=200.0, sandrunes_tg_tps=50.0)
        tampered = copy.deepcopy(rec)
        tampered["results"]["delta_tg_pct"] = 999.0
        tampered["receipt_sha256"] = prove._canonical_receipt_digest(tampered)
        with self.assertRaises(ValueError):
            prove.validate_prove_receipt(tampered)

        secret = "github_pat_" + "A" * 24
        leaked = copy.deepcopy(rec)
        leaked["replay_command"] = secret
        with self.assertRaises(ValueError) as cm:
            prove._assert_no_leaks(leaked)
        self.assertNotIn(secret, str(cm.exception))

    def test_self_optimize_propagates_backup_error_and_aborts_cleanly_on_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "profiles.json"
            p.write_text("{corrupt json", encoding="utf-8")
            with mock.patch.object(Path, "write_bytes", side_effect=PermissionError("denied")):
                with self.assertRaises(PermissionError):
                    self_optimize._load_store(p)

            # First candidate wins, second hits thermal drift -> must abort without persisting winner.
            calls = iter([
                (10.0, True), (12.0, True), (12.1, True), (10.1, True),  # cand 1 wins
                (10.0, True), (10.0, True), (10.0, True), (12.0, True),  # cand 2 thermal drift (20%)
            ])
            res = self_optimize.run_self_optimize("m.gguf", backend="vulkan", evaluator=lambda _: next(calls), profiles_path=Path(td) / "store.json")
            self.assertEqual(res["state"], "aborted_thermal_drift")
            self.assertIsNone(res["winner"])
            self.assertFalse((Path(td) / "store.json").exists())

    def test_fencing_lease_store_build_lock_and_monotonic_expiry(self) -> None:
        from tools.sandrune.ratchet.broker import FencingLeaseStore

        with tempfile.TemporaryDirectory() as td:
            store = FencingLeaseStore(Path(td) / "leases.json")
            lk1 = store.acquire_build_lock(build_key="abc123", worker_id="w1", ttl_seconds=60.0)
            self.assertTrue(lk1["ok"])
            lk2 = store.acquire_build_lock(build_key="abc123", worker_id="w2", ttl_seconds=60.0)
            self.assertFalse(lk2["ok"])
            self.assertIn("BUILDING", lk2["reason"])
            bad_rel = store.release_build_lock(build_key="abc123", fencing_gen=int(lk1["lock"]["fencing_gen"]) + 99)
            self.assertFalse(bad_rel["ok"])
            ok_rel = store.release_build_lock(build_key="abc123", fencing_gen=int(lk1["lock"]["fencing_gen"]))
            self.assertTrue(ok_rel["ok"])
            lk3 = store.acquire_build_lock(build_key="abc123", worker_id="w2", ttl_seconds=60.0)
            self.assertTrue(lk3["ok"])

            # Verify monotonic expiry triggers RECOVERY_PENDING even if wall clock did not jump.
            lease = store.acquire(gpu_slot="g0", worker_id="w1", job_id="j1", ttl_seconds=60.0)
            self.assertTrue(lease["ok"])
            gen = int(lease["lease"]["fencing_gen"])
            store._mono_deadlines[("g0", gen)] = 0.0
            q = store.reconcile_expired()
            self.assertTrue(any(item["gpu_slot"] == "g0" and item["fencing_gen"] == gen for item in q))


if __name__ == "__main__":
    unittest.main()
