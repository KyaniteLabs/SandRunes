#!/usr/bin/env python3
"""Unit and replay verification tests for Sandrune-Evolve (Prototype #6)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

sys.path.insert(0, str(_ts.SANDRUNE_DIR))
import sandrune_evolve as se  # noqa: E402


def _cand(cid: str = "cand_ok", island: str = "agx_decode", shape: str = "q4k_decode_n1", family: str = "q4k_uvec4_0x5400", iscore: float = 90.0, ascore: float = 80.0, spills: int = 0, max_spills: int = 0, **ov: object) -> se.Candidate:
    kw: dict[str, object] = dict(
        candidate_id=cid, island=island, shape_regime=shape, kernel_family=family,
        metrics={"island_score": iscore, "aggregate_score": ascore},
        cert_status="proved", event_status="proved", compiler_ok=True, numerical_pass=True,
        spills=spills, max_allowed_spills=max_spills, non_regression_pass=True,
        lineage={"split": "replay", "generation": 1, "parent_id": None}, diagnostics={"gprs": 72},
    )
    kw.update(ov)
    return se.Candidate(**kw)  # type: ignore[arg-type]


class EligibilityGateTests(unittest.TestCase):
    def test_gate_accepts_and_rejects_all_modes(self) -> None:
        gate = se.EligibilityGate()
        ok = gate.evaluate(_cand(island="intel_anv", spills=140, max_spills=140))
        self.assertEqual((ok.eligible, ok.reasons), (True, ()))
        for label, c, reason in (
            ("cert_unresolved", _cand(cert_status="unresolved"), "cert_status_not_proved:unresolved"),
            ("cert_unsupported", _cand(cert_status="unsupported"), "cert_status_not_proved:unsupported"),
            ("cert_falsified", _cand(cert_status="falsified"), "cert_status_not_proved:falsified"),
            ("event_unresolved", _cand(event_status="unresolved"), "event_status_not_proved:unresolved"),
            ("event_unsupported", _cand(event_status="unsupported"), "event_status_not_proved:unsupported"),
            ("compiler_failed", _cand(compiler_ok=False), "compiler_failed"),
            ("numerical_failed", _cand(numerical_pass=False), "numerical_failed"),
            ("spills_exceeded", _cand(spills=1, max_spills=0), "spills_exceeded:1>0"),
            ("non_regression_failed", _cand(non_regression_pass=False), "non_regression_failed"),
            ("unknown_island", _cand(island="cuda_hopper"), "unknown_island:cuda_hopper"),
            ("nan_metric", _cand(metrics={"island_score": float("nan"), "aggregate_score": 50.0}), "invalid_island_score"),
            ("inf_metric", _cand(metrics={"island_score": 90.0, "aggregate_score": float("inf")}), "invalid_aggregate_score"),
        ):
            with self.subTest(label=label):
                d = gate.evaluate(c)
                self.assertFalse(d.eligible)
                self.assertIn(reason, d.reasons)

        db = se.IslandEvolutionDB(capacity_per_island=4, seed=42)
        gr = se.GreedyArchiveBaseline(capacity=20)
        bad = _cand(cid="q4k_0x6400_overflow_high_score", iscore=9999.0, ascore=9999.0, numerical_pass=False, cert_status="falsified")
        self.assertEqual((db.add(bad).eligible, gr.add(bad).eligible, db.active_count, len(db.slice_winners), len(gr.entries), len(db.rejected_log)), (False, False, 0, 0, 0, 1))


class IslandEvolutionDBTests(unittest.TestCase):
    def test_islands_reset_sampling_and_serialization(self) -> None:
        self.assertEqual(se.ISLANDS, ("agx_decode", "agx_prefill", "rtx_turing", "intel_anv", "kosmickrisp_metal"))
        db = se.IslandEvolutionDB(capacity_per_island=2, seed=7)
        c1, c2, c3, c4 = _cand("s1_low", shape="shape_a", iscore=70.0), _cand("s1_win", shape="shape_a", iscore=95.0), _cand("s2_win", shape="shape_b", iscore=88.0), _cand("s1_mid", shape="shape_a", iscore=82.0)
        db.add_batch([c1, c2, c3, c4])
        self.assertEqual((len(db.islands["agx_decode"]), db.get_slice_winner("agx_decode", "shape_a"), db.get_slice_winner("agx_decode", "shape_b")), (2, c2, c3))
        self.assertTrue(db.covers_slice_winner("agx_decode", "shape_a", c2) and db.covers_slice_winner("agx_decode", "shape_b", c3))
        for isl in se.ISLANDS:
            self.assertTrue(all(e.island == isl for e in db.islands[isl]))

        db2 = se.IslandEvolutionDB(capacity_per_island=3, seed=11, stagnation_threshold=2)
        wa = _cand("win_a", "intel_anv", "r1", iscore=91.0, spills=10, max_spills=140)
        wb = _cand("win_b", "intel_anv", "r2", iscore=89.0, spills=20, max_spills=140)
        db2.add_batch([wa, wb, _cand("stale_1", "intel_anv", "r1", iscore=60.0, spills=30, max_spills=140), _cand("stale_2", "intel_anv", "r2", iscore=55.0, spills=30, max_spills=140), _cand("rtx_top", "rtx_turing", "r_rtx", iscore=99.0)])
        self.assertEqual(db2.stagnation_counters["intel_anv"], 2)
        ev = db2.reset_stagnant_or_worst_island()
        self.assertIsNotNone(ev)
        self.assertEqual((ev["island"], ev["reason"], db2.stagnation_counters["intel_anv"], db2.get_slice_winner("intel_anv", "r1"), db2.get_slice_winner("intel_anv", "r2")), ("intel_anv", "stagnation_threshold_exceeded", 0, wa, wb))
        self.assertIn("rtx_top", ev["donor_inspiration_ids"])
        self.assertTrue(all(e.island == "intel_anv" for e in db2.islands["intel_anv"]))

        db3 = se.IslandEvolutionDB(capacity_per_island=4, seed=99)
        db3.add_batch([_cand("kk_ok", "kosmickrisp_metal", "kk_s", iscore=92.0), _cand("kk_bad_mixed", "kosmickrisp_metal", "kk_s", numerical_pass=False, cert_status="falsified")])
        sp = db3.sample_parent(island="kosmickrisp_metal")
        self.assertEqual((sp.island, sp.parent.candidate_id, sp.evaluator_diagnostics["island_focus"], len(sp.evaluator_diagnostics["recent_island_rejections"]), sp.evaluator_diagnostics["recent_island_rejections"][0]["candidate_id"]), ("kosmickrisp_metal", "kk_ok", se.ISLAND_SPECS["kosmickrisp_metal"]["focus"], 1, "kk_bad_mixed"))

        db4 = se.IslandEvolutionDB(capacity_per_island=4, seed=123)
        db4.add(_cand("a1"))
        db4.add(_cand("a2_bad", numerical_pass=False))
        snap = db4.to_dict()
        self.assertEqual(se.IslandEvolutionDB.from_dict(snap).to_dict(), snap)
        tampered = json.loads(json.dumps(snap))
        tampered["islands"]["agx_decode"][0]["numerical_pass"] = False
        self.assertEqual(len(se.IslandEvolutionDB.from_dict(tampered).islands["agx_decode"]), 0)

    def test_strict_deserialization_and_permissive_gate_kills(self) -> None:
        base = _cand().to_dict()
        for label, patch in (
            ("str_compiler", {"compiler_ok": "false"}), ("str_num", {"numerical_pass": "false"}),
            ("int_nonreg", {"non_regression_pass": 1}), ("frac_spills", {"spills": 0.5}),
            ("str_spills", {"spills": "0"}), ("bool_spills", {"spills": True}),
            ("frac_max", {"max_allowed_spills": 1.5}), ("bool_metric", {"metrics": {"island_score": True, "aggregate_score": 80.0}}),
        ):
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    se.Candidate.from_dict({**json.loads(json.dumps(base)), **patch})
                db = se.IslandEvolutionDB(capacity_per_island=2, seed=7)
                db.add(_cand())
                snap = db.to_dict()
                snap["islands"]["agx_decode"][0].update(patch)
                with self.assertRaises(ValueError):
                    se.IslandEvolutionDB.from_dict(snap)
        dec = se.GateDecision("c1", "agx_decode", "r1", True, ()).to_dict()
        for bad in ("false", "true", 1, 0, None):
            with self.assertRaises(ValueError):
                se.GateDecision.from_dict({**dec, "eligible": bad})

        for bad_id, field in (("fail_ho_kk_unsupported_event_compile", "held_out_false_accepts"), ("fail_q4k_0x6400_fp16_overflow", "replay_false_accepts")):
            class _Permissive(se.EligibilityGate):
                def evaluate(self, candidate: se.Candidate, _bid: str = bad_id) -> se.GateDecision:
                    if candidate.candidate_id == _bid:
                        return se.GateDecision(candidate.candidate_id, candidate.island, candidate.shape_regime, True, ())
                    return super().evaluate(candidate)

            rec = se.run_benchmark(capacity_per_island=5, seed=20261213, gate=_Permissive())
            self.assertEqual((rec["verdict"], rec["checks"]["zero_eligibility_failures_promoted"], rec["eligibility_gate"][field]), ("KILL", False, [bad_id]))
            self.assertTrue(rec["eligibility_gate"]["failures_promoted"] >= 1 and rec["eligibility_gate"]["rejection_rate"] < 1.0)


class HistoricalReplayBenchmarkTests(unittest.TestCase):
    def test_corpus_benchmark_cli_and_hygiene(self) -> None:
        corpus = se.build_historical_replay_corpus()
        elig, rej = se.EligibilityGate().filter_candidates(corpus["all"])
        self.assertTrue(len(corpus["all"]) >= 120 and len(elig) >= 100 and len(rej) >= 20)
        rs, hs = {c.slice_key for c in corpus["replay"]}, {c.slice_key for c in corpus["held_out"]}
        self.assertEqual((len(rs), len(hs), rs & hs), (20, 20, set()))
        for isl in se.ISLANDS:
            self.assertEqual((sum(1 for i, _ in rs if i == isl), sum(1 for i, _ in hs if i == isl)), (4, 4))

        r1, r2 = se.run_benchmark(capacity_per_island=5, seed=20261213), se.run_benchmark(capacity_per_island=5, seed=20261213)
        self.assertEqual((r1["verdict"], r1["deterministic_sha256"], r1), ("PASS", r2["deterministic_sha256"], r2))
        self.assertTrue(all(r1["checks"].values()), msg=f"Failed checks: {r1['checks']}")
        g, rep, ho = r1["eligibility_gate"], r1["coverage_comparison"]["replay"], r1["coverage_comparison"]["held_out"]
        self.assertEqual((g["failures_promoted"], g["rejection_rate"], rep["island_db_coverage"], ho["island_db_coverage"]), (0, 1.0, 1.0, 1.0))
        self.assertTrue(g["total_rejected_all"] >= 20 and min(rep["absolute_gain"], rep["relative_gain"], ho["absolute_gain"], ho["relative_gain"]) >= 0.20)
        dropped = "\n".join(rep["greedy_dropped_winners"])
        for tok in ("intel_q6k_sb8", "iq4_nl_sb8_k8", "intel_mxfp4_sb16_row_stream", "intel_gen9_nr1_cap", "kk_uniform_b0_iq2xs"):
            self.assertIn(tok, dropped)

        r20 = se.run_benchmark(capacity_per_island=4, seed=20261213)
        self.assertEqual((r20["verdict"], r20["archive_capacity"], r20["coverage_comparison"]["replay"]["island_db_coverage"], r20["coverage_comparison"]["held_out"]["island_db_coverage"]), ("PASS", 20, 1.0, 1.0))

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "receipt.json"
            self.assertEqual(se.main(["--output", str(out)]), 0)
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual((loaded["deterministic_sha256"], loaded["verdict"]), (r1["deterministic_sha256"], "PASS"))

        base = dict(eligible_count=110, failing_count=28, total_count=138, db_total_capacity=25, greedy_capacity=25, db_active_count=25, db_replay_recovered_count=20, n_replay_slices=20, replay_winner_retention_rate=1.0, total_failures_promoted=0, all_failing_rejected=True, replay_abs_gain=0.60, replay_rel_gain=1.50, held_out_abs_gain=0.60, held_out_rel_gain=1.50, roundtrip_exact=True)
        self.assertEqual(se.evaluate_pass_kill_verdict(**base)[1], "PASS")
        self.assertEqual(se.evaluate_pass_kill_verdict(**{**base, "total_failures_promoted": 1})[1], "KILL")
        self.assertEqual(se.evaluate_pass_kill_verdict(**{**base, "held_out_abs_gain": 0.10, "held_out_rel_gain": 0.12})[1], "KILL")

        forbidden = ("/Us" "ers/", "/ho" "me/", "@kyanite" "labs", "@gm" "ail", "mac-" "mini", "nuc" "box")
        for p in (_ts.SANDRUNE_DIR / "sandrune_evolve.py", _ts.SANDRUNE_DIR / "tests" / "test_sandrune_evolve.py", _ts.SANDRUNE_DIR / "receipts" / "sandrune_evolve_receipt.json"):
            if p.is_file():
                text = p.read_text(encoding="utf-8")
                for tok in forbidden:
                    self.assertNotIn(tok, text, msg=f"Forbidden identifier {tok!r} in {p.name}")


if __name__ == "__main__":
    unittest.main()
