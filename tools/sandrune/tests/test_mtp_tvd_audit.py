#!/usr/bin/env python3
"""
Pure-Python unittest suite for tools/sandrune/mtp_tvd_audit.py.

Verifies:
  1. Exact D_TV(p, q) = 0.5 * sum |p_i - q_i| properties (identity, symmetry, triangle inequality)
  2. Speculative rejection-sampling identity: sum min(p_i, q_i) == 1 - D_TV(p, q)
  3. Vocabulary impossibility bound: D_TV(p, q) >= 1 - p(S) => P(accept) <= p(S), plus tightness
  4. QWEN4_MTP_VOCAB_LIMIT (+1000.0f bias + zero-pad) vs frequency-sorted subset S_freq masking
  5. Synthetic CE_only vs KL_only vs Gemma4_TVD convergence and Astra PASS/KILL verdict logic

Run:
  python3 -m unittest tools/sandrune/test_mtp_tvd_audit.py -v
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import random
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

_THIS_DIR = Path(__file__).resolve().parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tools.sandrune.lab import mtp_tvd_audit as mta  # noqa: E402


def _rand_prob(rng: random.Random, vocab_size: int, spread: float = 2.0) -> list[float]:
    logits = [rng.gauss(0.0, spread) for _ in range(vocab_size)]
    return mta.softmax_1d(logits, temperature=1.0)


class TestMtpTvdMathAndBounds(unittest.TestCase):
    def test_exact_tvd_axioms(self) -> None:
        rng = random.Random(1234)
        for _ in range(25):
            p = _rand_prob(rng, 16)
            q = _rand_prob(rng, 16)
            r = _rand_prob(rng, 16)

            self.assertAlmostEqual(mta.exact_tvd(p, p), 0.0, places=12)
            self.assertAlmostEqual(mta.exact_tvd(p, q), mta.exact_tvd(q, p), places=12)
            tvd_pq = mta.exact_tvd(p, q)
            self.assertGreaterEqual(tvd_pq, 0.0)
            self.assertLessEqual(tvd_pq, 1.0 + 1e-12)
            # Triangle inequality
            self.assertLessEqual(mta.exact_tvd(p, r), tvd_pq + mta.exact_tvd(q, r) + 1e-12)

        # Disjoint supports => D_TV == 1.0
        p_disj = [0.5, 0.5, 0.0, 0.0]
        q_disj = [0.0, 0.0, 0.25, 0.75]
        self.assertAlmostEqual(mta.exact_tvd(p_disj, q_disj), 1.0, places=12)

    def test_speculative_rejection_sampling_identity(self) -> None:
        """Verify sum_i min(p_i, q_i) == 1 - D_TV(p, q) across random distributions."""
        rng = random.Random(5678)
        for v in (2, 8, 64, 256):
            for _ in range(20):
                p = _rand_prob(rng, v, spread=3.0)
                q = _rand_prob(rng, v, spread=3.0)
                tvd = mta.exact_tvd(p, q)
                accept = mta.speculative_accept_prob(p, q)
                self.assertAlmostEqual(accept, 1.0 - tvd, places=11)

    def test_vocabulary_impossibility_bound_and_tightness(self) -> None:
        """
        For any q supported solely on S (q[i] = 0 for i not in S):
          P(accept) = sum_{i in S} min(p_i, q_i) <= p(S)
          D_TV(p, q) >= 1 - p(S)
        And q_i = p_i / p(S) on S achieves equality P(accept) == p(S).
        """
        rng = random.Random(999)
        vocab_size = 40
        subset = set(range(15))
        for _ in range(30):
            p = _rand_prob(rng, vocab_size, spread=2.5)
            sub_stats = mta.vocab_subset_metrics(p, subset)
            p_s = sub_stats["subset_mass"]

            # Arbitrary q supported on subset S
            q_raw = _rand_prob(rng, len(subset), spread=2.5)
            q = [q_raw[i] if i in subset else 0.0 for i in range(vocab_size)]
            accept = mta.speculative_accept_prob(p, q)
            tvd = mta.exact_tvd(p, q)

            self.assertLessEqual(accept, p_s + 1e-12)
            self.assertGreaterEqual(tvd, (1.0 - p_s) - 1e-12)

            # Optimal proportional drafter q* = p|_S / p(S) achieves exact equality
            if p_s > 1e-9:
                q_opt = [(p[i] / p_s) if i in subset else 0.0 for i in range(vocab_size)]
                self.assertAlmostEqual(mta.speculative_accept_prob(p, q_opt), p_s, places=11)
                self.assertAlmostEqual(mta.exact_tvd(p, q_opt), 1.0 - p_s, places=11)

    def test_qwen4_vocab_limit_and_prefix_vs_freq_masking(self) -> None:
        """
        Confirm QWEN4_MTP_VOCAB_LIMIT (+1000.0f bias on 0..M-1, zero pad M..V-1)
        zeros tail probabilities and matches truncated softmax, and verify
        frequency-sorted S_freq captures tail-heavy high-ID tokens missed by S_prefix.
        """
        logits = [1.2, -0.5, 3.1, 0.4, 5.0, 2.7, -1.0, 4.2]
        m = 4
        shifted = mta.apply_qwen4_vocab_limit_logits(logits, vocab_limit=m, bias=1000.0)
        self.assertEqual(shifted[m:], [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(shifted[0], logits[0] + 1000.0, places=12)

        q_shifted = mta.softmax_1d(shifted, temperature=1.0)
        q_trunc = mta.softmax_1d(logits[:m], temperature=1.0)
        for i in range(m):
            self.assertAlmostEqual(q_shifted[i], q_trunc[i], places=12)
        for i in range(m, len(logits)):
            self.assertEqual(q_shifted[i], 0.0)

        # Prefix [0..3] vs Frequency top-4 when high-freq tokens live at IDs 4..7
        p_tail_heavy = [0.02, 0.03, 0.02, 0.03, 0.40, 0.25, 0.15, 0.10]
        counts = Counter({4: 400, 5: 250, 6: 150, 7: 100, 1: 30, 3: 30, 0: 20, 2: 20})
        s_pref = mta.build_prefix_subset(m, len(p_tail_heavy))
        s_freq = mta.build_freq_subset(counts, m, len(p_tail_heavy))

        self.assertEqual(s_pref, [0, 1, 2, 3])
        self.assertEqual(s_freq, [4, 5, 6, 7])

        pref_metrics = mta.vocab_subset_metrics(p_tail_heavy, s_pref)
        freq_metrics = mta.vocab_subset_metrics(p_tail_heavy, s_freq)
        self.assertAlmostEqual(pref_metrics["max_accept_prob"], 0.10, places=12)
        self.assertAlmostEqual(pref_metrics["excluded_tail_mass"], 0.90, places=12)
        self.assertEqual(pref_metrics["greedy_top1_in_subset"], 0.0)

        self.assertAlmostEqual(freq_metrics["max_accept_prob"], 0.90, places=12)
        self.assertAlmostEqual(freq_metrics["excluded_tail_mass"], 0.10, places=12)
        self.assertEqual(freq_metrics["greedy_top1_in_subset"], 1.0)

    def test_synthetic_ce_kl_tvd_convergence_and_offline_mock(self) -> None:
        """
        Verify synthetic CE_only, KL_only, and Gemma4_TVD training all converge
        (accept_prob beats random 1/V baseline) and --offline-mock runs cleanly.
        """
        hs_tr, ps_tr, ys_tr, _ = mta._make_synthetic_dataset(n_samples=320, dim=6, vocab_size=16, seed=11)
        hs_ev, ps_ev, ys_ev, doms_ev = mta._make_synthetic_dataset(n_samples=120, dim=6, vocab_size=16, seed=22)

        baseline = mta.train_linear_drafter_pure_python(
            hs_tr, ps_tr, ys_tr, hs_ev, ps_ev, ys_ev, doms_ev,
            objective="CE_only", vocab_limit=0, steps=0, lr=0.08, batch_size=32, seed=5,
        )
        base_acc = baseline["combined"]["accept_prob"]

        results = {}
        for obj in ("CE_only", "KL_only", "Gemma4_TVD"):
            res = mta.train_linear_drafter_pure_python(
                hs_tr, ps_tr, ys_tr, hs_ev, ps_ev, ys_ev, doms_ev,
                objective=obj, vocab_limit=0, steps=90, lr=0.08, batch_size=32, seed=5,
            )
            results[obj] = res
            acc = res["combined"]["accept_prob"]
            tvd = res["combined"]["tvd"]
            self.assertAlmostEqual(acc, 1.0 - tvd, places=9)
            self.assertGreater(acc, base_acc + 0.10)

        # Verify Gemma4_TVD achieves strong acceptance vs untrained baseline and CE_only
        self.assertGreater(results["Gemma4_TVD"]["combined"]["accept_prob"], base_acc + 0.15)
        self.assertGreaterEqual(
            results["Gemma4_TVD"]["combined"]["accept_prob"],
            results["CE_only"]["combined"]["accept_prob"],
        )

        mock_out = mta.run_offline_mock()
        self.assertEqual(mock_out["mode"], "offline_mock")
        self.assertIn(mock_out["verdict"]["overall_verdict"], ("PASS", "KILL"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mta.main(["--offline-mock"]), 0)

    def test_astra_verdict_threshold_logic(self) -> None:
        """Verify strict >= +10% relative expected tokens across ALL arms (no overrides or bypasses)."""
        # Exact 0.20 -> 0.22 (+10.0% relative in IEEE-754) => PASS
        exact_boundary = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.20, "expected_accepted_tokens": 0.20}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.22, "expected_accepted_tokens": 0.22}},
            }
        }
        v_bound = mta.decide_astra_verdict(exact_boundary)
        self.assertEqual(v_bound["overall_verdict"], "PASS")
        self.assertTrue(v_bound["all_arms_pass"])
        self.assertEqual(v_bound["arm_verdicts"]["full"]["verdict"], "PASS")

        # Just below +10% relative (0.20 -> 0.219999) => KILL
        just_below = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.20, "expected_accepted_tokens": 0.20}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.219999, "expected_accepted_tokens": 0.219999}},
            }
        }
        v_below = mta.decide_astra_verdict(just_below)
        self.assertEqual(v_below["overall_verdict"], "KILL")

        # +5.0 pp absolute improvement (0.60 -> 0.65 = +8.333% relative < +10%) => KILL
        pp_bypass_attempt = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.60, "expected_accepted_tokens": 0.60}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.65, "expected_accepted_tokens": 0.65}},
            }
        }
        v_bypass = mta.decide_astra_verdict(pp_bypass_attempt)
        self.assertEqual(v_bypass["overall_verdict"], "KILL")
        self.assertEqual(v_bypass["arm_verdicts"]["full"]["verdict"], "KILL")

        # Full PASS cannot override a failing restricted arm
        mixed_arms = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.20, "expected_accepted_tokens": 0.20}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.23, "expected_accepted_tokens": 0.23}},
            },
            "prefix_16384": {
                "CE_only": {"combined": {"accept_prob": 0.20, "expected_accepted_tokens": 0.20}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.21, "expected_accepted_tokens": 0.21}},
            },
        }
        v_mixed = mta.decide_astra_verdict(mixed_arms)
        self.assertEqual(v_mixed["arm_verdicts"]["full"]["verdict"], "PASS")
        self.assertEqual(v_mixed["arm_verdicts"]["prefix_16384"]["verdict"], "KILL")
        self.assertEqual(v_mixed["overall_verdict"], "KILL")
        self.assertFalse(v_mixed["all_arms_pass"])

        # Multi-arm all >= +10% => PASS
        all_pass_arms = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.24, "expected_accepted_tokens": 0.24}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.27, "expected_accepted_tokens": 0.27}},
            },
            "prefix_32768": {
                "CE_only": {"combined": {"accept_prob": 0.20, "expected_accepted_tokens": 0.20}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.22, "expected_accepted_tokens": 0.22}},
            },
        }
        v_all = mta.decide_astra_verdict(all_pass_arms)
        self.assertEqual(v_all["overall_verdict"], "PASS")
        self.assertTrue(v_all["all_arms_pass"])

        # Empty arms or non-positive baseline => KILL; non-finite => ValueError
        self.assertEqual(mta.decide_astra_verdict({})["overall_verdict"], "KILL")
        zero_base = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.0, "expected_accepted_tokens": 0.0}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.1, "expected_accepted_tokens": 0.1}},
            }
        }
        self.assertEqual(mta.decide_astra_verdict(zero_base)["overall_verdict"], "KILL")
        nan_base = {
            "full": {
                "CE_only": {"combined": {"accept_prob": float("nan"), "expected_accepted_tokens": 0.2}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.3, "expected_accepted_tokens": 0.3}},
            }
        }
        with self.assertRaises(ValueError):
            mta.decide_astra_verdict(nan_base)

    def test_empty_and_invalid_distributions_rejected(self) -> None:
        """Empty, mismatched, negative, or non-finite distributions raise ValueError."""
        with self.assertRaises(ValueError):
            mta.exact_tvd([], [])
        with self.assertRaises(ValueError):
            mta.speculative_accept_prob([], [])
        with self.assertRaises(ValueError):
            mta.kl_divergence([], [])
        with self.assertRaises(ValueError):
            mta.cross_entropy_target([], 0)
        with self.assertRaises(ValueError):
            mta.vocab_subset_metrics([], {0})

        with self.assertRaises(ValueError):
            mta.exact_tvd([0.5, 0.5], [1.0])
        with self.assertRaises(ValueError):
            mta.exact_tvd([0.5, -0.1], [0.5, 0.5])
        with self.assertRaises(ValueError):
            mta.speculative_accept_prob([float("nan"), 0.5], [0.5, 0.5])
        with self.assertRaises(ValueError):
            mta.kl_divergence([0.5, float("inf")], [0.5, 0.5])
        with self.assertRaises(ValueError):
            mta.cross_entropy_target([float("nan"), 1.0], 0)
        for bad_non_target in (float("nan"), float("inf"), float("-inf"), -0.1):
            with self.assertRaises(ValueError):
                mta.cross_entropy_target([1.0, bad_non_target], 0)
        with self.assertRaises(ValueError):
            mta.vocab_subset_metrics([-0.1, 1.0], {1})
        with self.assertRaises(ValueError):
            mta.vocab_subset_metrics([0.5, float("nan")], {0})
        with self.assertRaises(ValueError):
            mta.softmax_1d([1.0, float("inf")])

    def test_strict_json_rejects_nan_and_inf(self) -> None:
        """Strict JSON serializer rejects NaN and +/-Inf instead of emitting non-RFC JSON."""
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                mta.serialize_json_strict({"metric": bad})
        encoded = mta.serialize_json_strict({"ok": 1.25})
        self.assertEqual(json.loads(encoded), {"ok": 1.25})

    def test_biased_logit_extreme_negative_edge_case(self) -> None:
        """
        Verify QWEN4_MTP_VOCAB_LIMIT (+1000.0 bias on 0..M-1, 0.0 on M..V-1) diverges from
        zero-probability padding when active logits < -1000.0, and check torch float64 parity.
        """
        logits = [-1200.0, -1100.0, 0.0, 0.0]
        shifted = mta.apply_qwen4_vocab_limit_logits(logits, vocab_limit=2, bias=1000.0)
        self.assertEqual(shifted, [-200.0, -100.0, 0.0, 0.0])
        probs = mta.softmax_1d(shifted, temperature=1.0)
        tail_mass = probs[2] + probs[3]
        self.assertGreater(tail_mass, 0.999999)
        argmax_id = max(range(len(shifted)), key=lambda i: shifted[i])
        self.assertIn(argmax_id, (2, 3))

        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            return

        act_neg = torch.tensor([[-1200.0, -1100.0], [1.2, 3.1]], dtype=torch.float32)
        t_full = mta.apply_qwen4_vocab_limit_logits_torch(act_neg, vocab_size=4, bias=1000.0)
        self.assertEqual(t_full.dtype, torch.float64)
        self.assertEqual(tuple(t_full.shape), (2, 4))
        t_probs = F.softmax(t_full, dim=-1)
        t_probs = t_probs / t_probs.sum(dim=-1, keepdim=True)
        for row_idx, act_row in enumerate(act_neg.tolist()):
            py_shifted = mta.apply_qwen4_vocab_limit_logits(act_row + [0.0, 0.0], vocab_limit=2, bias=1000.0)
            py_probs = mta.softmax_1d(py_shifted, temperature=1.0)
            for col in range(4):
                self.assertAlmostEqual(float(t_probs[row_idx, col].item()), py_probs[col], places=12)
            self.assertEqual(int(t_full[row_idx].argmax().item()), max(range(4), key=lambda i: py_shifted[i]))

        # Large-vocab float64 normalization identity at V = 128000
        g = torch.Generator().manual_seed(2026)
        p_big = torch.randn((4, 128000), generator=g, dtype=torch.float32).to(torch.float64)
        q_act_big = torch.randn((4, 16384), generator=g, dtype=torch.float32)
        q_big_logits = mta.apply_qwen4_vocab_limit_logits_torch(q_act_big, vocab_size=128000, bias=1000.0)
        p_dist = F.softmax(p_big, dim=-1)
        p_dist = p_dist / p_dist.sum(dim=-1, keepdim=True)
        q_dist = F.softmax(q_big_logits, dim=-1)
        q_dist = q_dist / q_dist.sum(dim=-1, keepdim=True)
        tvd_vec = 0.5 * (p_dist - q_dist).abs().sum(dim=-1)
        acc_vec = torch.minimum(p_dist, q_dist).sum(dim=-1)
        for r in range(4):
            mta.validate_tvd_accept_identity(float(tvd_vec[r].item()), float(acc_vec[r].item()), tol=1e-12)

    def test_partition_code_contexts_dedup_disjoint(self) -> None:
        """Duplicate contexts under different _ids are deduplicated and kept strictly disjoint."""
        rows = [
            {"_id": "id_even_1", "context": "  def alpha():\n    return 1\n"},
            {"_id": "id_odd_dup", "context": "def alpha():\n    return 1"},
            {"_id": "id_other_1", "context": "class Beta:\n    pass"},
            {"_id": "id_empty", "context": "   \n\t "},
            {"_id": "id_other_2", "context": "fn gamma() -> i32 { 7 }"},
            {"_id": "id_other_3", "context": "struct Delta { int x; };"},
        ]
        train_ctx, eval_ctx, stats = mta.partition_code_contexts_disjoint(rows)
        self.assertEqual(stats["raw_rows"], 6)
        self.assertEqual(stats["empty_skipped"], 1)
        self.assertEqual(stats["duplicates_skipped"], 1)
        self.assertEqual(stats["unique_contexts"], 4)
        self.assertEqual(stats["train_contexts"], len(train_ctx))
        self.assertEqual(stats["eval_contexts"], len(eval_ctx))
        train_norm = {t.strip() for t in train_ctx}
        eval_norm = {t.strip() for t in eval_ctx}
        self.assertTrue(train_norm.isdisjoint(eval_norm))
        self.assertEqual(len(train_norm) + len(eval_norm), 4)

    def test_cache_provenance_validation(self) -> None:
        """Cache loader validates exact model config, split windows, hyperparams, and shapes."""
        corpora = {
            "train_windows": {"english": [[1, 2, 3, 4, 5, 6]], "code": [[7, 8, 9, 10, 11, 12]]},
            "eval_windows": {"english": [[13, 14, 15, 16, 17, 18]], "code": [[19, 20, 21, 22, 23, 24]]},
        }
        cfg = {"architectures": ["Lfm3ForCausalLM"], "hidden_size": 16, "vocab_size": 64, "_name_or_path": "/secret/path"}
        prov = mta.build_cache_provenance(
            cfg,
            corpora,
            vocab_size=64,
            hidden_size=16,
            seq_len=6,
            warmup=1,
            train_windows_per_domain=1,
            eval_windows_per_domain=1,
        )
        # Ensure local filesystem path is stripped and never alters fingerprint
        cfg_other_path = dict(cfg, _name_or_path="/other/local/path")
        prov_other_path = mta.build_cache_provenance(
            cfg_other_path,
            corpora,
            vocab_size=64,
            hidden_size=16,
            seq_len=6,
            warmup=1,
            train_windows_per_domain=1,
            eval_windows_per_domain=1,
        )
        self.assertEqual(prov, prov_other_path)

        # seq_len=6, warmup=1 => positions_per_window = 6 - 1 - 2 = 3
        def _dom_tensors(rows: int) -> dict[str, SimpleNamespace]:
            return {
                "h_t": SimpleNamespace(shape=(rows, 16)),
                "h_next": SimpleNamespace(shape=(rows, 16)),
                "y_next1": SimpleNamespace(shape=(rows,)),
                "y_next2": SimpleNamespace(shape=(rows,)),
            }

        valid_cache = {
            "provenance": copy.deepcopy(prov),
            "train_data": {"english": _dom_tensors(3), "code": _dom_tensors(3)},
            "eval_data": {"english": _dom_tensors(3), "code": _dom_tensors(3)},
        }
        mta.validate_cache_payload(valid_cache, prov)

        for bad_cache in (
            {"train_data": valid_cache["train_data"], "eval_data": valid_cache["eval_data"]},
            {**valid_cache, "provenance": {**prov, "model_config_sha256": "deadbeef"}},
            {**valid_cache, "provenance": {**prov, "eval_windows_sha256": "0000"}},
            {**valid_cache, "provenance": {**prov, "warmup": 2}},
            {**valid_cache, "eval_data": {"english": _dom_tensors(99), "code": _dom_tensors(3)}},
        ):
            with self.assertRaises(ValueError):
                mta.validate_cache_payload(bad_cache, prov)

    def test_validate_receipt_consistency_and_committed_receipt(self) -> None:
        """Committed receipt passes strict consistency gate and perturbed rows fail closed."""
        with self.assertRaises(ValueError):
            mta.validate_tvd_accept_identity(0.899136, 0.100915, tol=1e-6)

        receipt_path = _THIS_DIR / "receipts" / "mtp_tvd_receipt.json"
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            mta.validate_receipt_consistency(receipt)
            self.assertIn(receipt["verdict"]["overall_verdict"], ("PASS", "KILL"))
            self.assertEqual(
                receipt["verdict"]["overall_verdict"],
                "PASS" if receipt["verdict"]["all_arms_pass"] else "KILL",
            )
            self.assertGreaterEqual(receipt["design"]["code_dedup_stats"]["duplicates_skipped"], 1)
            for arm in receipt["part_b_mtp_distillation"].values():
                self.assertGreater(
                    arm["Gemma4_TVD"]["combined"]["accept_prob"],
                    arm["KL_only"]["combined"]["accept_prob"],
                )
                self.assertGreater(
                    arm["KL_only"]["combined"]["accept_prob"],
                    arm["CE_only"]["combined"]["accept_prob"],
                )
            tail_t1 = receipt["verdict"]["qwen4_prefix_tail_analysis"]["T=1.0"]
            self.assertTrue(tail_t1["code_M16384"]["prefix_tail_limited"])
            self.assertTrue(tail_t1["code_M32768"]["prefix_tail_limited"])

            bad_row = copy.deepcopy(receipt)
            bad_row["part_b_mtp_distillation"]["full"]["CE_only"]["combined"]["tvd"] = 0.8992
            with self.assertRaises(ValueError):
                mta.validate_receipt_consistency(bad_row)

            spoof_verdict = copy.deepcopy(receipt)
            spoof_verdict["verdict"]["overall_verdict"] = (
                "KILL" if receipt["verdict"]["overall_verdict"] == "PASS" else "PASS"
            )
            with self.assertRaises(ValueError):
                mta.validate_receipt_consistency(spoof_verdict)

    def test_part_a_tail_validation_and_nan_clamping_rejection(self) -> None:
        """Reject non-finite/out-of-range Part A tail inputs in verdict and NaN hidden states."""
        valid_part_b = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.20, "expected_accepted_tokens": 0.20}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.22, "expected_accepted_tokens": 0.22}},
            }
        }
        for strat in ("prefix", "freq"):
            for bad_tail in (float("nan"), float("inf"), float("-inf"), -0.01, 1.05):
                other = 0.05 if strat == "prefix" else 0.10
                bad_part_a = {
                    "T=1.0": {
                        "english": {
                            "16384": {
                                "prefix": {"excluded_tail_mass": bad_tail if strat == "prefix" else other},
                                "freq": {"excluded_tail_mass": bad_tail if strat == "freq" else other},
                            }
                        }
                    }
                }
                with self.assertRaises(ValueError):
                    mta.decide_astra_verdict(valid_part_b, bad_part_a)

        self.assertEqual(mta._clamp_unit_metric(0.0, "ok"), 0.0)
        self.assertEqual(mta._clamp_unit_metric(0.5, "ok"), 0.5)
        self.assertEqual(mta._clamp_unit_metric(1.0, "ok"), 1.0)
        self.assertEqual(mta._clamp_unit_metric(-1e-12, "ok"), 0.0)
        self.assertEqual(mta._clamp_unit_metric(1.0 + 1e-12, "ok"), 1.0)
        for bad_val in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01):
            with self.assertRaises(ValueError):
                mta._clamp_unit_metric(bad_val, "bad")

        try:
            import torch
        except ImportError:
            return

        w = torch.randn((8, 4), dtype=torch.float32)
        nan_h = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.1, float("nan"), 0.3, 0.4]], dtype=torch.float32)
        ok_h = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3]], dtype=torch.float32)
        eval_data = {"english": {"h_t": nan_h}, "code": {"h_t": ok_h}}
        with self.assertRaises(ValueError):
            mta._run_part_a_audit(
                w,
                eval_data,
                Counter({0: 5, 1: 4, 2: 3, 3: 2}),
                vocab_limits=(4,),
                temperatures=(1.0,),
            )


if __name__ == "__main__":
    unittest.main()
