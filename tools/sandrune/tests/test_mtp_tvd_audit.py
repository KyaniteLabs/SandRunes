#!/usr/bin/env python3
"""Pure-Python unittest suite for tools/sandrune/mtp_tvd_audit.py."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import random
import unittest
from collections import Counter
from types import SimpleNamespace

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune.lab import mtp_tvd_audit as mta  # noqa: E402


def _rand_prob(rng: random.Random, vocab_size: int, spread: float = 2.0) -> list[float]:
    return mta.softmax_1d([rng.gauss(0.0, spread) for _ in range(vocab_size)], temperature=1.0)


def _arm(ce: float, tvd: float) -> dict:
    return {"CE_only": {"combined": {"accept_prob": ce, "expected_accepted_tokens": ce}},
            "Gemma4_TVD": {"combined": {"accept_prob": tvd, "expected_accepted_tokens": tvd}}}


class TestMtpTvdMathAndBounds(unittest.TestCase):
    def test_tvd_axioms_rejection_identity_and_impossibility_bound(self) -> None:
        rng = random.Random(1234)
        for _ in range(25):
            p, q, r = _rand_prob(rng, 16), _rand_prob(rng, 16), _rand_prob(rng, 16)
            tvd_pq = mta.exact_tvd(p, q)
            self.assertAlmostEqual(mta.exact_tvd(p, p), 0.0, places=12)
            self.assertAlmostEqual(tvd_pq, mta.exact_tvd(q, p), places=12)
            self.assertTrue(0.0 <= tvd_pq <= 1.0 + 1e-12 and mta.exact_tvd(p, r) <= tvd_pq + mta.exact_tvd(q, r) + 1e-12)
        self.assertAlmostEqual(mta.exact_tvd([0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.25, 0.75]), 1.0, places=12)
        rng2 = random.Random(5678)
        for v in (2, 8, 64, 256):
            for _ in range(20):
                p, q = _rand_prob(rng2, v, 3.0), _rand_prob(rng2, v, 3.0)
                self.assertAlmostEqual(mta.speculative_accept_prob(p, q), 1.0 - mta.exact_tvd(p, q), places=11)
        rng3, subset = random.Random(999), set(range(15))
        for _ in range(30):
            p = _rand_prob(rng3, 40, 2.5)
            p_s = mta.vocab_subset_metrics(p, subset)["subset_mass"]
            qr = _rand_prob(rng3, len(subset), 2.5)
            q = [qr[i] if i in subset else 0.0 for i in range(40)]
            self.assertTrue(mta.speculative_accept_prob(p, q) <= p_s + 1e-12 and mta.exact_tvd(p, q) >= (1.0 - p_s) - 1e-12)
            if p_s > 1e-9:
                q_opt = [(p[i] / p_s) if i in subset else 0.0 for i in range(40)]
                self.assertAlmostEqual(mta.speculative_accept_prob(p, q_opt), p_s, places=11)
                self.assertAlmostEqual(mta.exact_tvd(p, q_opt), 1.0 - p_s, places=11)

    def test_qwen4_vocab_limit_and_convergence(self) -> None:
        logits, m = [1.2, -0.5, 3.1, 0.4, 5.0, 2.7, -1.0, 4.2], 4
        shifted = mta.apply_qwen4_vocab_limit_logits(logits, vocab_limit=m, bias=1000.0)
        self.assertEqual(shifted[m:], [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(shifted[0], logits[0] + 1000.0, places=12)
        qs, qt = mta.softmax_1d(shifted, 1.0), mta.softmax_1d(logits[:m], 1.0)
        for i in range(m):
            self.assertAlmostEqual(qs[i], qt[i], places=12)
        self.assertEqual(qs[m:], [0.0] * 4)
        p_tail = [0.02, 0.03, 0.02, 0.03, 0.40, 0.25, 0.15, 0.10]
        counts = Counter({4: 400, 5: 250, 6: 150, 7: 100, 1: 30, 3: 30, 0: 20, 2: 20})
        sp, sf = mta.build_prefix_subset(m, 8), mta.build_freq_subset(counts, m, 8)
        self.assertEqual((sp, sf), ([0, 1, 2, 3], [4, 5, 6, 7]))
        pm, fm = mta.vocab_subset_metrics(p_tail, sp), mta.vocab_subset_metrics(p_tail, sf)
        self.assertAlmostEqual(pm["max_accept_prob"], 0.10, places=12)
        self.assertAlmostEqual(pm["excluded_tail_mass"], 0.90, places=12)
        self.assertAlmostEqual(fm["max_accept_prob"], 0.90, places=12)
        self.assertAlmostEqual(fm["excluded_tail_mass"], 0.10, places=12)
        self.assertEqual((pm["greedy_top1_in_subset"], fm["greedy_top1_in_subset"]), (0.0, 1.0))

        tr, ev = mta._make_synthetic_dataset(320, 6, 16, seed=11), mta._make_synthetic_dataset(120, 6, 16, seed=22)
        base_acc = mta.train_linear_drafter_pure_python(*tr[:3], *ev, objective="CE_only", vocab_limit=0, steps=0, lr=0.08, batch_size=32, seed=5)["combined"]["accept_prob"]
        res = {o: mta.train_linear_drafter_pure_python(*tr[:3], *ev, objective=o, vocab_limit=0, steps=90, lr=0.08, batch_size=32, seed=5) for o in ("CE_only", "KL_only", "Gemma4_TVD")}
        for r in res.values():
            self.assertAlmostEqual(r["combined"]["accept_prob"], 1.0 - r["combined"]["tvd"], places=9)
            self.assertGreater(r["combined"]["accept_prob"], base_acc + 0.10)
        self.assertTrue(res["Gemma4_TVD"]["combined"]["accept_prob"] > base_acc + 0.15 and res["Gemma4_TVD"]["combined"]["accept_prob"] >= res["CE_only"]["combined"]["accept_prob"])
        mo = mta.run_offline_mock()
        self.assertTrue(mo["mode"] == "offline_mock" and mo["verdict"]["overall_verdict"] in ("PASS", "KILL"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mta.main(["--offline-mock"]), 0)

    def test_verdict_validation_json_and_dedup(self) -> None:
        for arms, expected in (
            ({"full": _arm(0.20, 0.22)}, "PASS"), ({"full": _arm(0.20, 0.219999)}, "KILL"),
            ({"full": _arm(0.60, 0.65)}, "KILL"), ({"full": _arm(0.20, 0.23), "prefix_16384": _arm(0.20, 0.21)}, "KILL"),
            ({"full": _arm(0.24, 0.27), "prefix_32768": _arm(0.20, 0.22)}, "PASS"), ({}, "KILL"), ({"full": _arm(0.0, 0.1)}, "KILL"),
        ):
            self.assertEqual(mta.decide_astra_verdict(arms)["overall_verdict"], expected)
        with self.assertRaises(ValueError):
            mta.decide_astra_verdict({"full": _arm(float("nan"), 0.3)})
        for fn in (
            lambda: mta.exact_tvd([], []), lambda: mta.speculative_accept_prob([], []), lambda: mta.kl_divergence([], []),
            lambda: mta.cross_entropy_target([], 0), lambda: mta.vocab_subset_metrics([], {0}),
            lambda: mta.exact_tvd([0.5, 0.5], [1.0]), lambda: mta.exact_tvd([0.5, -0.1], [0.5, 0.5]),
            lambda: mta.speculative_accept_prob([float("nan"), 0.5], [0.5, 0.5]), lambda: mta.kl_divergence([0.5, float("inf")], [0.5, 0.5]),
            lambda: mta.cross_entropy_target([float("nan"), 1.0], 0), lambda: mta.vocab_subset_metrics([-0.1, 1.0], {1}),
            lambda: mta.vocab_subset_metrics([0.5, float("nan")], {0}), lambda: mta.softmax_1d([1.0, float("inf")]),
            lambda: mta.validate_tvd_accept_identity(0.899136, 0.100915, tol=1e-6),
        ):
            with self.assertRaises(ValueError):
                fn()
        for bad in (float("nan"), float("inf"), float("-inf"), -0.1):
            with self.assertRaises(ValueError):
                mta.cross_entropy_target([1.0, bad], 0)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                mta.serialize_json_strict({"metric": bad})
        self.assertEqual(json.loads(mta.serialize_json_strict({"ok": 1.25})), {"ok": 1.25})
        rows = [
            {"_id": "id_even_1", "context": "  def alpha():\n    return 1\n"}, {"_id": "id_odd_dup", "context": "def alpha():\n    return 1"},
            {"_id": "id_other_1", "context": "class Beta:\n    pass"}, {"_id": "id_empty", "context": "   \n\t "},
            {"_id": "id_other_2", "context": "fn gamma() -> i32 { 7 }"}, {"_id": "id_other_3", "context": "struct Delta { int x; };"},
        ]
        tr_c, ev_c, stats = mta.partition_code_contexts_disjoint(rows)
        self.assertEqual((stats["raw_rows"], stats["empty_skipped"], stats["duplicates_skipped"], stats["unique_contexts"], stats["train_contexts"], stats["eval_contexts"]), (6, 1, 1, 4, len(tr_c), len(ev_c)))
        self.assertTrue({t.strip() for t in tr_c}.isdisjoint({t.strip() for t in ev_c}))

    def test_biased_logit_cache_provenance_receipt_and_tail_validation(self) -> None:
        shifted = mta.apply_qwen4_vocab_limit_logits([-1200.0, -1100.0, 0.0, 0.0], vocab_limit=2, bias=1000.0)
        probs = mta.softmax_1d(shifted, 1.0)
        self.assertTrue(shifted == [-200.0, -100.0, 0.0, 0.0] and probs[2] + probs[3] > 0.999999 and max(range(4), key=lambda i: shifted[i]) in (2, 3))
        corpora = {"train_windows": {"english": [[1, 2, 3, 4, 5, 6]], "code": [[7, 8, 9, 10, 11, 12]]},
                   "eval_windows": {"english": [[13, 14, 15, 16, 17, 18]], "code": [[19, 20, 21, 22, 23, 24]]}}
        cfg = {"architectures": ["Lfm3ForCausalLM"], "hidden_size": 16, "vocab_size": 64, "_name_or_path": "/secret/path"}
        prov = mta.build_cache_provenance(cfg, corpora, vocab_size=64, hidden_size=16, seq_len=6, warmup=1, train_windows_per_domain=1, eval_windows_per_domain=1)
        self.assertEqual(prov, mta.build_cache_provenance(dict(cfg, _name_or_path="/other"), corpora, vocab_size=64, hidden_size=16, seq_len=6, warmup=1, train_windows_per_domain=1, eval_windows_per_domain=1))

        def _dom(n: int):
            return {"h_t": SimpleNamespace(shape=(n, 16)), "h_next": SimpleNamespace(shape=(n, 16)), "y_next1": SimpleNamespace(shape=(n,)), "y_next2": SimpleNamespace(shape=(n,))}

        vc = {"provenance": copy.deepcopy(prov), "train_data": {"english": _dom(3), "code": _dom(3)}, "eval_data": {"english": _dom(3), "code": _dom(3)}}
        mta.validate_cache_payload(vc, prov)
        for bad_c in ({"train_data": vc["train_data"], "eval_data": vc["eval_data"]}, {**vc, "provenance": {**prov, "model_config_sha256": "deadbeef"}}, {**vc, "provenance": {**prov, "eval_windows_sha256": "0000"}}, {**vc, "provenance": {**prov, "warmup": 2}}, {**vc, "eval_data": {"english": _dom(99), "code": _dom(3)}}):
            with self.assertRaises(ValueError):
                mta.validate_cache_payload(bad_c, prov)
        rp = _ts.SANDRUNE_DIR / "receipts" / "mtp_tvd_receipt.json"
        if rp.is_file():
            rec = json.loads(rp.read_text(encoding="utf-8"))
            mta.validate_receipt_consistency(rec)
            self.assertEqual(rec["verdict"]["overall_verdict"], "PASS" if rec["verdict"]["all_arms_pass"] else "KILL")
            self.assertGreaterEqual(rec["design"]["code_dedup_stats"]["duplicates_skipped"], 1)
            for arm in rec["part_b_mtp_distillation"].values():
                self.assertTrue(arm["Gemma4_TVD"]["combined"]["accept_prob"] > arm["KL_only"]["combined"]["accept_prob"] > arm["CE_only"]["combined"]["accept_prob"])
            t1 = rec["verdict"]["qwen4_prefix_tail_analysis"]["T=1.0"]
            self.assertTrue(t1["code_M16384"]["prefix_tail_limited"] and t1["code_M32768"]["prefix_tail_limited"])
            br = copy.deepcopy(rec)
            br["part_b_mtp_distillation"]["full"]["CE_only"]["combined"]["tvd"] = 0.8992
            sv = copy.deepcopy(rec)
            sv["verdict"]["overall_verdict"] = "KILL" if rec["verdict"]["overall_verdict"] == "PASS" else "PASS"
            for bad_r in (br, sv):
                with self.assertRaises(ValueError):
                    mta.validate_receipt_consistency(bad_r)
        for strat in ("prefix", "freq"):
            for bt in (float("nan"), float("inf"), float("-inf"), -0.01, 1.05):
                pa = {"T=1.0": {"english": {"16384": {"prefix": {"excluded_tail_mass": bt if strat == "prefix" else 0.05}, "freq": {"excluded_tail_mass": bt if strat == "freq" else 0.10}}}}}
                with self.assertRaises(ValueError):
                    mta.decide_astra_verdict({"full": _arm(0.20, 0.22)}, pa)
        for x, exp in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (-1e-12, 0.0), (1.0 + 1e-12, 1.0)):
            self.assertEqual(mta._clamp_unit_metric(x, "ok"), exp)
        for bad_v in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01):
            with self.assertRaises(ValueError):
                mta._clamp_unit_metric(bad_v, "bad")
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            return
        act = torch.tensor([[-1200.0, -1100.0], [1.2, 3.1]], dtype=torch.float32)
        tf = mta.apply_qwen4_vocab_limit_logits_torch(act, vocab_size=4, bias=1000.0)
        tp = F.softmax(tf, dim=-1)
        tp = tp / tp.sum(dim=-1, keepdim=True)
        for i, row in enumerate(act.tolist()):
            ps = mta.apply_qwen4_vocab_limit_logits(row + [0.0, 0.0], vocab_limit=2, bias=1000.0)
            pp = mta.softmax_1d(ps, 1.0)
            for c in range(4):
                self.assertAlmostEqual(float(tp[i, c].item()), pp[c], places=12)
        with self.assertRaises(ValueError):
            mta._run_part_a_audit(torch.randn((8, 4)), {"english": {"h_t": torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.1, float("nan"), 0.3, 0.4]])}, "code": {"h_t": torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3]])}}, Counter({0: 5, 1: 4, 2: 3, 3: 2}), vocab_limits=(4,), temperatures=(1.0,))


if __name__ == "__main__":
    unittest.main()
