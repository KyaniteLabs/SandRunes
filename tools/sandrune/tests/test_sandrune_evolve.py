#!/usr/bin/env python3
"""Unit and replay verification tests for Sandrune-Evolve (Prototype #6)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sandrune_evolve as se  # noqa: E402


def _valid_candidate(
    cid: str = "cand_ok",
    island: str = "agx_decode",
    shape_regime: str = "q4k_decode_n1",
    kernel_family: str = "q4k_uvec4_0x5400",
    island_score: float = 90.0,
    aggregate_score: float = 80.0,
    spills: int = 0,
    max_allowed_spills: int = 0,
    **overrides: object,
) -> se.Candidate:
    kwargs = dict(
        candidate_id=cid,
        island=island,
        shape_regime=shape_regime,
        kernel_family=kernel_family,
        metrics={
            "island_score": island_score,
            "aggregate_score": aggregate_score,
        },
        cert_status="proved",
        event_status="proved",
        compiler_ok=True,
        numerical_pass=True,
        spills=spills,
        max_allowed_spills=max_allowed_spills,
        non_regression_pass=True,
        lineage={"split": "replay", "generation": 1, "parent_id": None},
        diagnostics={"gprs": 72},
    )
    kwargs.update(overrides)
    return se.Candidate(**kwargs)  # type: ignore[arg-type]


class EligibilityGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = se.EligibilityGate()

    def test_accepts_fully_proved_candidate_at_spill_boundary(self) -> None:
        cand = _valid_candidate(
            island="intel_anv",
            spills=140,
            max_allowed_spills=140,
        )
        decision = self.gate.evaluate(cand)
        self.assertTrue(decision.eligible)
        self.assertEqual(decision.reasons, ())

    def test_rejects_every_required_failure_mode(self) -> None:
        bad_cases = [
            ("cert_unresolved", _valid_candidate(cert_status="unresolved"), "cert_status_not_proved:unresolved"),
            ("cert_unsupported", _valid_candidate(cert_status="unsupported"), "cert_status_not_proved:unsupported"),
            ("cert_falsified", _valid_candidate(cert_status="falsified"), "cert_status_not_proved:falsified"),
            ("event_unresolved", _valid_candidate(event_status="unresolved"), "event_status_not_proved:unresolved"),
            ("event_unsupported", _valid_candidate(event_status="unsupported"), "event_status_not_proved:unsupported"),
            ("compiler_failed", _valid_candidate(compiler_ok=False), "compiler_failed"),
            ("numerical_failed", _valid_candidate(numerical_pass=False), "numerical_failed"),
            ("spills_exceeded", _valid_candidate(spills=1, max_allowed_spills=0), "spills_exceeded:1>0"),
            ("non_regression_failed", _valid_candidate(non_regression_pass=False), "non_regression_failed"),
            ("unknown_island", _valid_candidate(island="cuda_hopper"), "unknown_island:cuda_hopper"),
            ("nan_metric", _valid_candidate(metrics={"island_score": float("nan"), "aggregate_score": 50.0}), "invalid_island_score"),
            ("inf_metric", _valid_candidate(metrics={"island_score": 90.0, "aggregate_score": float("inf")}), "invalid_aggregate_score"),
        ]
        for label, cand, expected_reason in bad_cases:
            with self.subTest(label=label):
                decision = self.gate.evaluate(cand)
                self.assertFalse(decision.eligible)
                self.assertIn(expected_reason, decision.reasons)

    def test_high_scores_never_rescue_ineligible_candidate(self) -> None:
        db = se.IslandEvolutionDB(capacity_per_island=4, seed=42)
        greedy = se.GreedyArchiveBaseline(capacity=20)
        bad_high = _valid_candidate(
            cid="q4k_0x6400_overflow_high_score",
            island="agx_decode",
            island_score=9999.0,
            aggregate_score=9999.0,
            numerical_pass=False,
            cert_status="falsified",
        )
        d_db = db.add(bad_high)
        d_gr = greedy.add(bad_high)
        self.assertFalse(d_db.eligible)
        self.assertFalse(d_gr.eligible)
        self.assertEqual(db.active_count, 0)
        self.assertEqual(len(db.slice_winners), 0)
        self.assertEqual(len(greedy.entries), 0)
        self.assertEqual(len(db.rejected_log), 1)


class IslandEvolutionDBTests(unittest.TestCase):
    def test_five_isolated_islands_and_slice_winner_tracking(self) -> None:
        self.assertEqual(
            se.ISLANDS,
            ("agx_decode", "agx_prefill", "rtx_turing", "intel_anv", "kosmickrisp_metal"),
        )
        db = se.IslandEvolutionDB(capacity_per_island=2, seed=7)
        # Insert 3 candidates into agx_decode across 2 shape_regimes plus 1 lower runner-up
        c1 = _valid_candidate(cid="s1_low", shape_regime="shape_a", island_score=70.0)
        c2 = _valid_candidate(cid="s1_win", shape_regime="shape_a", island_score=95.0)
        c3 = _valid_candidate(cid="s2_win", shape_regime="shape_b", island_score=88.0)
        c4 = _valid_candidate(cid="s1_mid", shape_regime="shape_a", island_score=82.0)
        db.add_batch([c1, c2, c3, c4])

        self.assertEqual(len(db.islands["agx_decode"]), 2)
        self.assertEqual(db.get_slice_winner("agx_decode", "shape_a"), c2)
        self.assertEqual(db.get_slice_winner("agx_decode", "shape_b"), c3)
        self.assertTrue(db.covers_slice_winner("agx_decode", "shape_a", c2))
        self.assertTrue(db.covers_slice_winner("agx_decode", "shape_b", c3))
        for isl in se.ISLANDS:
            for entry in db.islands[isl]:
                self.assertEqual(entry.island, isl)

    def test_stagnant_reset_preserves_all_slice_winners_and_resets_counter(self) -> None:
        db = se.IslandEvolutionDB(capacity_per_island=3, seed=11, stagnation_threshold=2)
        win_a = _valid_candidate(cid="win_a", island="intel_anv", shape_regime="r1", island_score=91.0, spills=10, max_allowed_spills=140)
        win_b = _valid_candidate(cid="win_b", island="intel_anv", shape_regime="r2", island_score=89.0, spills=20, max_allowed_spills=140)
        stale_1 = _valid_candidate(cid="stale_1", island="intel_anv", shape_regime="r1", island_score=60.0, spills=30, max_allowed_spills=140)
        stale_2 = _valid_candidate(cid="stale_2", island="intel_anv", shape_regime="r2", island_score=55.0, spills=30, max_allowed_spills=140)
        other_isl = _valid_candidate(cid="rtx_top", island="rtx_turing", shape_regime="r_rtx", island_score=99.0)

        db.add_batch([win_a, win_b, stale_1, stale_2, other_isl])
        self.assertEqual(db.stagnation_counters["intel_anv"], 2)

        event = db.reset_stagnant_or_worst_island()
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event["island"], "intel_anv")
        self.assertEqual(event["reason"], "stagnation_threshold_exceeded")
        self.assertEqual(db.stagnation_counters["intel_anv"], 0)
        self.assertEqual(db.get_slice_winner("intel_anv", "r1"), win_a)
        self.assertEqual(db.get_slice_winner("intel_anv", "r2"), win_b)
        self.assertIn("rtx_top", event["donor_inspiration_ids"])
        # Native entries in intel_anv remain strictly intel_anv
        for entry in db.islands["intel_anv"]:
            self.assertEqual(entry.island, "intel_anv")

    def test_parent_sampling_includes_diagnostics_and_rejections(self) -> None:
        db = se.IslandEvolutionDB(capacity_per_island=4, seed=99)
        ok = _valid_candidate(cid="kk_ok", island="kosmickrisp_metal", shape_regime="kk_s", island_score=92.0)
        bad = _valid_candidate(
            cid="kk_bad_mixed",
            island="kosmickrisp_metal",
            shape_regime="kk_s",
            numerical_pass=False,
            cert_status="falsified",
        )
        db.add_batch([ok, bad])
        sample = db.sample_parent(island="kosmickrisp_metal")
        self.assertEqual(sample.island, "kosmickrisp_metal")
        self.assertEqual(sample.parent.candidate_id, "kk_ok")
        self.assertEqual(
            sample.evaluator_diagnostics["island_focus"],
            se.ISLAND_SPECS["kosmickrisp_metal"]["focus"],
        )
        self.assertEqual(len(sample.evaluator_diagnostics["recent_island_rejections"]), 1)
        self.assertEqual(
            sample.evaluator_diagnostics["recent_island_rejections"][0]["candidate_id"],
            "kk_bad_mixed",
        )

    def test_serialization_roundtrip_is_exact_and_filters_tampered_entries(self) -> None:
        db = se.IslandEvolutionDB(capacity_per_island=4, seed=123)
        db.add(_valid_candidate(cid="a1", island="agx_decode"))
        db.add(_valid_candidate(cid="a2_bad", island="agx_decode", numerical_pass=False))
        snap = db.to_dict()
        restored = se.IslandEvolutionDB.from_dict(snap)
        self.assertEqual(restored.to_dict(), snap)

        # Tamper with serialized island entry to verify fail-closed reload
        tampered = json.loads(json.dumps(snap))
        tampered["islands"]["agx_decode"][0]["numerical_pass"] = False
        reloaded_tampered = se.IslandEvolutionDB.from_dict(tampered)
        self.assertEqual(len(reloaded_tampered.islands["agx_decode"]), 0)

    def test_strict_deserialization_rejects_coerced_types_and_fractional_spills(self) -> None:
        base_cand = _valid_candidate().to_dict()
        bad_cand_mutations = [
            ("string_false_compiler_ok", {"compiler_ok": "false"}),
            ("string_false_numerical_pass", {"numerical_pass": "false"}),
            ("int_one_non_regression_pass", {"non_regression_pass": 1}),
            ("fractional_spills", {"spills": 0.5}),
            ("string_spills", {"spills": "0"}),
            ("bool_as_int_spills", {"spills": True}),
            ("fractional_max_spills", {"max_allowed_spills": 1.5}),
            ("bool_metric", {"metrics": {"island_score": True, "aggregate_score": 80.0}}),
        ]
        for label, patch in bad_cand_mutations:
            with self.subTest(case=label):
                payload = json.loads(json.dumps(base_cand))
                payload.update(patch)
                with self.assertRaises(ValueError):
                    se.Candidate.from_dict(payload)

                # Also rejected when embedded inside IslandEvolutionDB.from_dict
                db = se.IslandEvolutionDB(capacity_per_island=2, seed=7)
                db.add(_valid_candidate())
                snap = db.to_dict()
                snap["islands"]["agx_decode"][0].update(patch)
                with self.assertRaises(ValueError):
                    se.IslandEvolutionDB.from_dict(snap)

        dec = se.GateDecision("c1", "agx_decode", "r1", True, ()).to_dict()
        for bad_eligible in ("false", "true", 1, 0, None):
            bad_dec = dict(dec)
            bad_dec["eligible"] = bad_eligible
            with self.assertRaises(ValueError):
                se.GateDecision.from_dict(bad_dec)

    def test_broken_gate_accepting_ground_truth_failing_held_out_or_replay_triggers_kill(self) -> None:
        class PermissiveHeldOutGate(se.EligibilityGate):
            def evaluate(self, candidate: se.Candidate) -> se.GateDecision:
                if candidate.candidate_id == "fail_ho_kk_unsupported_event_compile":
                    return se.GateDecision(
                        candidate_id=candidate.candidate_id,
                        island=candidate.island,
                        shape_regime=candidate.shape_regime,
                        eligible=True,
                        reasons=(),
                    )
                return super().evaluate(candidate)

        receipt_ho = se.run_benchmark(capacity_per_island=5, seed=20261213, gate=PermissiveHeldOutGate())
        self.assertEqual(receipt_ho["verdict"], "KILL")
        self.assertFalse(receipt_ho["checks"]["zero_eligibility_failures_promoted"])
        self.assertEqual(
            receipt_ho["eligibility_gate"]["held_out_false_accepts"],
            ["fail_ho_kk_unsupported_event_compile"],
        )
        self.assertGreaterEqual(receipt_ho["eligibility_gate"]["failures_promoted"], 1)
        self.assertLess(receipt_ho["eligibility_gate"]["rejection_rate"], 1.0)

        class PermissiveReplayGate(se.EligibilityGate):
            def evaluate(self, candidate: se.Candidate) -> se.GateDecision:
                if candidate.candidate_id == "fail_q4k_0x6400_fp16_overflow":
                    return se.GateDecision(
                        candidate_id=candidate.candidate_id,
                        island=candidate.island,
                        shape_regime=candidate.shape_regime,
                        eligible=True,
                        reasons=(),
                    )
                return super().evaluate(candidate)

        receipt_rep = se.run_benchmark(capacity_per_island=5, seed=20261213, gate=PermissiveReplayGate())
        self.assertEqual(receipt_rep["verdict"], "KILL")
        self.assertFalse(receipt_rep["checks"]["zero_eligibility_failures_promoted"])
        self.assertEqual(
            receipt_rep["eligibility_gate"]["replay_false_accepts"],
            ["fail_q4k_0x6400_fp16_overflow"],
        )


class HistoricalReplayBenchmarkTests(unittest.TestCase):
    def test_corpus_size_and_disjoint_replay_held_out_slices(self) -> None:
        corpus = se.build_historical_replay_corpus()
        gate = se.EligibilityGate()
        eligible_all, rejected_all = gate.filter_candidates(corpus["all"])

        self.assertGreaterEqual(len(corpus["all"]), 120)
        self.assertGreaterEqual(len(eligible_all), 100)
        self.assertGreaterEqual(len(rejected_all), 20)

        replay_slices = {c.slice_key for c in corpus["replay"]}
        held_out_slices = {c.slice_key for c in corpus["held_out"]}
        self.assertEqual(len(replay_slices), 20)
        self.assertEqual(len(held_out_slices), 20)
        self.assertEqual(replay_slices & held_out_slices, set())

        # Every island represented in both replay and held-out sets
        for isl in se.ISLANDS:
            self.assertEqual(sum(1 for (i, _) in replay_slices if i == isl), 4)
            self.assertEqual(sum(1 for (i, _) in held_out_slices if i == isl), 4)

    def test_benchmark_passes_all_criteria_at_equal_capacity(self) -> None:
        receipt = se.run_benchmark(capacity_per_island=5, seed=20261213)
        self.assertEqual(receipt["verdict"], "PASS")
        self.assertTrue(all(receipt["checks"].values()), msg=f"Failed checks: {receipt['checks']}")

        gate = receipt["eligibility_gate"]
        self.assertEqual(gate["failures_promoted"], 0)
        self.assertEqual(gate["rejection_rate"], 1.0)
        self.assertGreaterEqual(gate["total_rejected_all"], 20)

        rep = receipt["coverage_comparison"]["replay"]
        ho = receipt["coverage_comparison"]["held_out"]
        self.assertEqual(rep["island_db_coverage"], 1.0)
        self.assertEqual(ho["island_db_coverage"], 1.0)
        self.assertGreaterEqual(rep["absolute_gain"], 0.20)
        self.assertGreaterEqual(rep["relative_gain"], 0.20)
        self.assertGreaterEqual(ho["absolute_gain"], 0.20)
        self.assertGreaterEqual(ho["relative_gain"], 0.20)

        # Verify GreedyArchiveBaseline dropped specialized Sandrune winners
        dropped_replay = "\n".join(rep["greedy_dropped_winners"])
        self.assertIn("intel_q6k_sb8", dropped_replay)
        self.assertIn("iq4_nl_sb8_k8", dropped_replay)
        self.assertIn("intel_mxfp4_sb16_row_stream", dropped_replay)
        self.assertIn("intel_gen9_nr1_cap", dropped_replay)
        self.assertIn("kk_uniform_b0_iq2xs", dropped_replay)

    def test_tighter_equal_capacity_20_also_passes(self) -> None:
        receipt = se.run_benchmark(capacity_per_island=4, seed=20261213)
        self.assertEqual(receipt["verdict"], "PASS")
        self.assertEqual(receipt["archive_capacity"], 20)
        self.assertEqual(receipt["coverage_comparison"]["replay"]["island_db_coverage"], 1.0)
        self.assertEqual(receipt["coverage_comparison"]["held_out"]["island_db_coverage"], 1.0)

    def test_deterministic_replay_and_cli_receipt_match(self) -> None:
        r1 = se.run_benchmark(capacity_per_island=5, seed=20261213)
        r2 = se.run_benchmark(capacity_per_island=5, seed=20261213)
        self.assertEqual(r1["deterministic_sha256"], r2["deterministic_sha256"])
        self.assertEqual(r1, r2)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "receipt.json"
            rc = se.main(["--output", str(out)])
            self.assertEqual(rc, 0)
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["deterministic_sha256"], r1["deterministic_sha256"])
            self.assertEqual(loaded["verdict"], "PASS")

    def test_kill_verdict_when_failure_promoted_or_no_held_out_gain(self) -> None:
        base_kwargs = dict(
            eligible_count=110,
            failing_count=28,
            total_count=138,
            db_total_capacity=25,
            greedy_capacity=25,
            db_active_count=25,
            db_replay_recovered_count=20,
            n_replay_slices=20,
            replay_winner_retention_rate=1.0,
            total_failures_promoted=0,
            all_failing_rejected=True,
            replay_abs_gain=0.60,
            replay_rel_gain=1.50,
            held_out_abs_gain=0.60,
            held_out_rel_gain=1.50,
            roundtrip_exact=True,
        )
        _, pass_verdict = se.evaluate_pass_kill_verdict(**base_kwargs)
        self.assertEqual(pass_verdict, "PASS")

        _, kill_promoted = se.evaluate_pass_kill_verdict(**{**base_kwargs, "total_failures_promoted": 1})
        self.assertEqual(kill_promoted, "KILL")

        _, kill_no_ho_gain = se.evaluate_pass_kill_verdict(**{**base_kwargs, "held_out_abs_gain": 0.10, "held_out_rel_gain": 0.12})
        self.assertEqual(kill_no_ho_gain, "KILL")

    def test_no_private_identifiers_in_deliverables(self) -> None:
        root = Path(__file__).resolve().parents[1]
        targets = [
            root / "sandrune_evolve.py",
            root / "tests" / "test_sandrune_evolve.py",
            root / "receipts" / "sandrune_evolve_receipt.json",
        ]
        forbidden_tokens = (
            "/Us" "ers/",
            "/ho" "me/",
            "@kyanite" "labs",
            "@gm" "ail",
            "mac-" "mini",
            "nuc" "box",
        )
        for path in targets:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, text, msg=f"Forbidden identifier {tok!r} in {path.name}")


if __name__ == "__main__":
    unittest.main()
