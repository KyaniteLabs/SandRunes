#!/usr/bin/env python3
"""Unit and integration tests for tools/sandrune/build_mtp_vocab_map.py.

Covers:
  1. Frequency-sorted S_freq construction & deterministic ascending-ID tie-breaking.
  2. QMTPVOC1 binary and SHA-256-tagged text map encoding/decoding round-trips.
  3. Fail-closed rejection of empty, malformed, NUL-injected, out-of-range,
     duplicate, size-mismatched, and SHA-256-tampered maps.
  4. S_freq vs raw S_prefix acceptance-ceiling check (Gemma4 TVD vocab-tail bound)
     and negative-logit -inf masking invariant.
  5. DeepInfer variable-length scheduler integration (schedule_sfreq_varlen_batch
     and MtpBatchState via schedule_sfreq_varlen_state).

Run under both normal and -O modes:
  python3 -m unittest tools/sandrune/test_mtp_vocab_map.py -v
  python3 -O -m unittest tools/sandrune/test_mtp_vocab_map.py -v
"""

from __future__ import annotations

from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tools.sandrune.lab import build_mtp_vocab_map as bmv  # noqa: E402
from tools.sandrune.lab.mtp_tvd_audit import (  # noqa: E402
    apply_qwen4_vocab_limit_logits,
    build_prefix_subset,
    exact_tvd,
    softmax_1d,
    speculative_accept_prob,
    vocab_subset_metrics,
)
from tools.sandrune.lab.mtp_varlen_scheduler import MtpBatchState  # noqa: E402


class TestFreqSortAndValidation(unittest.TestCase):
    """Verify deterministic S_freq ordering and strict input validation."""

    def test_deterministic_tie_breaking_and_padding(self) -> None:
        counts = {12: 500, 14: 250, 9: 250, 15: 100, 1: 10}
        ids = bmv.build_freq_sorted_ids(counts, limit=4, vocab_size=16)
        self.assertEqual(ids, [12, 9, 14, 15])

        # Sparse counts padded with lowest unused IDs in ascending order
        padded = bmv.build_freq_sorted_ids({15: 50, 12: 10}, limit=5, vocab_size=16, pad_low_ids=True)
        self.assertEqual(padded, [15, 12, 0, 1, 2])

        unpadded = bmv.build_freq_sorted_ids({15: 50, 12: 10}, limit=5, vocab_size=16, pad_low_ids=False)
        self.assertEqual(unpadded, [15, 12])

        # Dense sequence input
        seq_counts = [0, 5, 0, 20, 20, 1]
        self.assertEqual(bmv.build_freq_sorted_ids(seq_counts, limit=3, vocab_size=6), [3, 4, 1])

    def test_reject_invalid_counts_and_ids(self) -> None:
        with self.assertRaises(bmv.VocabMapError):
            bmv.validate_vocab_ids([], vocab_size=16)
        with self.assertRaises(bmv.VocabMapError):
            bmv.validate_vocab_ids([0, 1, 0], vocab_size=16)
        with self.assertRaises(bmv.VocabMapError):
            bmv.validate_vocab_ids([-1, 2], vocab_size=16)
        with self.assertRaises(bmv.VocabMapError):
            bmv.validate_vocab_ids([16], vocab_size=16)
        with self.assertRaises(bmv.VocabMapError):
            bmv.validate_vocab_ids([True], vocab_size=16)  # type: ignore[list-item]
        with self.assertRaises(bmv.VocabMapError):
            bmv.build_freq_sorted_ids({0: -1}, limit=2, vocab_size=8)
        with self.assertRaises(bmv.VocabMapError):
            bmv.build_freq_sorted_ids({8: 10}, limit=2, vocab_size=8)


class TestBinaryAndTextRoundTripAndFailClosed(unittest.TestCase):
    """Verify QMTPVOC1 binary & text maps and all fail-closed corruption checks."""

    def test_binary_and_text_roundtrip(self) -> None:
        ids = [42, 7, 1024, 3, 999]
        vocab_size = 2048
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bin_path = tmp / "vocab.kvoc"
            txt_path = tmp / "vocab.txt"

            meta_b = bmv.write_vocab_map_binary(bin_path, ids, vocab_size=vocab_size)
            meta_t = bmv.write_vocab_map_text(txt_path, ids, vocab_size=vocab_size)

            self.assertEqual(meta_b["payload_sha256"], meta_t["payload_sha256"])
            self.assertEqual(bin_path.stat().st_size, bmv.HEADER_SIZE + len(ids) * 4)

            got_b, info_b = bmv.read_and_verify_vocab_map(bin_path, expected_vocab_size=vocab_size)
            got_t, info_t = bmv.read_and_verify_vocab_map(
                txt_path, expected_vocab_size=vocab_size, require_hash=True
            )
            self.assertEqual(got_b, ids)
            self.assertEqual(got_t, ids)
            self.assertTrue(info_b["hash_verified"])
            self.assertTrue(info_t["hash_verified"])

            # Plain text (without metadata header) parses cleanly when require_hash=False
            plain_path = tmp / "plain.txt"
            plain_path.write_text("42\n7\n# comment\n1024 3 999\n", encoding="ascii")
            got_p, info_p = bmv.read_and_verify_vocab_map(plain_path, expected_vocab_size=vocab_size)
            self.assertEqual(got_p, ids)
            self.assertFalse(info_p["hash_verified"])
            with self.assertRaises(bmv.VocabMapError):
                bmv.read_and_verify_vocab_map(plain_path, expected_vocab_size=vocab_size, require_hash=True)

    def test_binary_fail_closed_cases(self) -> None:
        ids = [5, 2, 9]
        valid = bmv.encode_vocab_map_binary(ids, vocab_size=16)

        # Empty & truncated header
        with self.assertRaises(bmv.VocabMapError):
            bmv.parse_vocab_map_bytes(b"")
        with self.assertRaises(bmv.VocabMapError):
            bmv.parse_vocab_map_bytes(bmv.BINARY_MAGIC + b"\x01\x00")

        # Bad version, flags, count=0, size mismatch, vocab_size mismatch
        bad_ver = bmv.HEADER_STRUCT.pack(bmv.BINARY_MAGIC, 2, 3, 16, 0, b"\x00" * 32) + valid[56:]
        with self.assertRaises(bmv.VocabMapError):
            bmv.parse_vocab_map_bytes(bad_ver, expected_vocab_size=16)

        bad_flags = bmv.HEADER_STRUCT.pack(bmv.BINARY_MAGIC, 1, 3, 16, 1, valid[24:56]) + valid[56:]
        with self.assertRaises(bmv.VocabMapError):
            bmv.parse_vocab_map_bytes(bad_flags, expected_vocab_size=16)

        empty_cnt = bmv.HEADER_STRUCT.pack(bmv.BINARY_MAGIC, 1, 0, 16, 0, hashlib.sha256(b"").digest())
        with self.assertRaises(bmv.VocabMapError):
            bmv.parse_vocab_map_bytes(empty_cnt, expected_vocab_size=16)

        with self.assertRaises(bmv.VocabMapError):
            bmv.parse_vocab_map_bytes(valid + b"\x00\x00\x00\x00", expected_vocab_size=16)

        with self.assertRaises(bmv.VocabMapError):
            bmv.parse_vocab_map_bytes(valid, expected_vocab_size=32)

        # Flipped payload byte => SHA-256 mismatch
        tampered = bytearray(valid)
        tampered[-1] ^= 0x01
        with self.assertRaises(bmv.VocabMapError):
            bmv.parse_vocab_map_bytes(bytes(tampered), expected_vocab_size=16)

        # Duplicate / out-of-range / negative IDs even with valid SHA-256
        for bad_ids in ([1, 2, 1], [1, 16], [-1, 2]):
            payload = struct.pack(f"<{len(bad_ids)}i", *bad_ids)
            blob = bmv.HEADER_STRUCT.pack(
                bmv.BINARY_MAGIC, 1, len(bad_ids), 16, 0, hashlib.sha256(payload).digest()
            ) + payload
            with self.assertRaises(bmv.VocabMapError):
                bmv.parse_vocab_map_bytes(blob, expected_vocab_size=16)

    def test_text_fail_closed_cases(self) -> None:
        valid_txt = bmv.encode_vocab_map_text([4, 8, 12], vocab_size=16).encode("ascii")
        bad_cases = [
            b"",
            b"# comments only\n   \n",
            b"4\n8\n\x0012\n",
            b"4\n-1\n",
            b"4\n3.14\n",
            b"4\n12abc\n",
            b"4\n16\n",
            b"4\n8\n4\n",
            b"4\n2147483648\n",
            valid_txt.replace(b"count=3", b"count=4"),
            valid_txt.replace(b"vocab_size=16", b"vocab_size=32"),
            valid_txt.replace(b"\n12\n", b"\n13\n"),  # SHA-256 mismatch
        ]
        for raw in bad_cases:
            with self.assertRaises(bmv.VocabMapError):
                bmv.parse_vocab_map_bytes(raw, expected_vocab_size=16)

        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "does_not_exist.kvoc"
            with self.assertRaises(bmv.VocabMapError):
                bmv.read_and_verify_vocab_map(missing, expected_vocab_size=16)

    def test_cli_build_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            counts_file = tmp / "counts.json"
            counts_file.write_text(json.dumps({"10": 100, "14": 200, "3": 50, "1": 10}), encoding="utf-8")
            out_bin = tmp / "sfreq.kvoc"
            out_txt = tmp / "sfreq.txt"

            with contextlib.redirect_stdout(io.StringIO()):
                rc1 = bmv.main([
                    "build", "--counts", str(counts_file),
                    "--vocab-size", "16", "--limit", "3",
                    "--out", str(out_bin), "--verify",
                ])
                rc2 = bmv.main([
                    "build", "--counts", str(counts_file),
                    "--vocab-size", "16", "--limit", "3",
                    "--out", str(out_txt), "--verify",
                ])
                rc3 = bmv.main([
                    "verify", "--map", str(out_txt),
                    "--vocab-size", "16", "--strict-hash",
                ])
                rc4 = bmv.main(["--self-check"])
            self.assertEqual((rc1, rc2, rc3, rc4), (0, 0, 0, 0))
            got, _ = bmv.read_and_verify_vocab_map(out_bin, expected_vocab_size=16)
            self.assertEqual(got, [14, 10, 3])


class TestTvdCeilingAndDeepInferIntegration(unittest.TestCase):
    """Verify S_freq TVD ceiling superiority, -inf masking, and DeepInfer scheduling."""

    def test_sfreq_vs_prefix_acceptance_ceiling_and_neg_inf_mask(self) -> None:
        # High-frequency code/multilingual tokens reside in upper IDs [16..31].
        vocab_size = 32
        limit = 8
        rng = random.Random(202612)
        counts: Counter[int] = Counter()
        teacher_probs: list[list[float]] = []

        for _ in range(40):
            logits = [-4.0 + rng.gauss(0.0, 0.4) for _ in range(vocab_size)]
            for hi in range(20, 28):
                logits[hi] = 2.0 + rng.gauss(0.0, 0.5)
            p = softmax_1d(logits, temperature=1.0)
            teacher_probs.append(p)
            top_tok = max(range(vocab_size), key=lambda i: p[i])
            counts[top_tok] += 100
            for hi in range(20, 28):
                counts[hi] += 10

        cmp_res = bmv.compare_sfreq_vs_prefix(teacher_probs, counts, limit=limit, vocab_size=vocab_size)
        self.assertGreater(cmp_res["s_freq"]["max_accept_prob"], 0.90)
        self.assertLess(cmp_res["s_prefix"]["max_accept_prob"], 0.15)
        self.assertGreater(cmp_res["accept_ceiling_gain"], 0.75)
        self.assertEqual(cmp_res["s_freq"]["greedy_top1_in_subset"], 1.0)
        self.assertEqual(cmp_res["s_prefix"]["greedy_top1_in_subset"], 0.0)

        # Verify -inf masking vs raw ggml_pad(..., 0) when active logits are strongly negative (< -1000).
        raw_logits = [-1200.0] * vocab_size
        raw_logits[22] = -1050.0
        raw_logits[24] = -1040.0

        # Raw prefix path (+1000 bias + 0-pad) gets hijacked by the 0.0 padded tail when logits < -1000
        prefix_shifted = apply_qwen4_vocab_limit_logits(raw_logits, vocab_limit=limit)
        self.assertEqual(max(range(vocab_size), key=lambda i: prefix_shifted[i]), limit)

        # -inf scatter on S_freq keeps active logits exact and assigns 0.0 probability to excluded tokens
        s_freq = bmv.build_freq_sorted_ids(counts, limit=limit, vocab_size=vocab_size)
        s_freq_set = set(s_freq)
        masked_logits = [raw_logits[i] if i in s_freq_set else float("-inf") for i in range(vocab_size)]
        # Softmax over finite subset only (excluded tokens have exact 0.0 probability)
        active_probs = softmax_1d([raw_logits[i] for i in s_freq], temperature=1.0)
        q_dist = [0.0] * vocab_size
        for tok, prob in zip(s_freq, active_probs):
            q_dist[tok] = prob
        self.assertEqual(max(range(vocab_size), key=lambda i: masked_logits[i]), 24)
        self.assertAlmostEqual(sum(q_dist), 1.0, places=12)
        for tok in range(vocab_size):
            if tok not in s_freq_set:
                self.assertEqual(q_dist[tok], 0.0)

        # Verify exact D_TV(p, q) >= 1 - p(S_freq) on teacher distribution
        p0 = teacher_probs[0]
        p_mass = vocab_subset_metrics(p0, s_freq_set)["subset_mass"]
        self.assertGreaterEqual(exact_tvd(p0, q_dist), (1.0 - p_mass) - 1e-12)
        self.assertLessEqual(speculative_accept_prob(p0, q_dist), p_mass + 1e-12)

    def test_deepinfer_varlen_bridge_and_stateful_scheduling(self) -> None:
        vocab_size = 16
        limit = 4
        # Dominant tokens are [10, 11, 12, 13]
        counts = {10: 400, 11: 300, 12: 200, 13: 100}
        s_freq = bmv.build_freq_sorted_ids(counts, limit=limit, vocab_size=vocab_size)
        s_pref = build_prefix_subset(limit, vocab_size)

        # Request 0: concentrated on [10..13] (S_freq mass ~0.96, S_prefix mass ~0.02)
        # Request 1: mixed (S_freq mass ~0.60)
        # Request 2: concentrated on [0..3] (S_freq mass ~0.04, S_prefix mass ~0.96)
        p_req0 = [0.005] * 10 + [0.30, 0.25, 0.25, 0.14] + [0.005] * 2
        p_req1 = [0.04] * 10 + [0.15, 0.15, 0.15, 0.11] + [0.02] * 2
        p_req2 = [0.24, 0.24, 0.24, 0.20] + [0.006] * 10 + [0.01, 0.01]
        for p in (p_req0, p_req1, p_req2):
            self.assertAlmostEqual(sum(p), 1.0, places=9)

        raw_confs = [
            [0.92, 0.90, 0.88, 0.85],
            [0.88, 0.82, 0.76, 0.70],
            [0.92, 0.90, 0.88, 0.85],
        ]

        res_freq = bmv.schedule_sfreq_varlen_batch(
            s_freq,
            request_confidences=raw_confs,
            total_draft_budget=6,
            request_teacher_probs=[p_req0, p_req1, p_req2],
            vocab_size=vocab_size,
            bound_mode="tvd_cap",
        )
        self.assertTrue(res_freq.schedule.prefix_contiguous)
        self.assertEqual(res_freq.schedule.total_allocated, 6)
        # Req 0 (high p_i(S_freq)) receives deepest draft budget; Req 2 (tail-limited) gets 0
        self.assertEqual(res_freq.schedule.allocated_depths, (4, 2, 0))

        # Now drop Req 2 and verify S_freq yields higher expected accepted tokens than S_prefix
        # on two code-heavy requests whose mass sits in [10..13].
        code_probs = [p_req0, p_req1]
        code_confs = [raw_confs[0], raw_confs[1]]
        sched_freq = bmv.schedule_sfreq_varlen_batch(
            s_freq,
            request_confidences=code_confs,
            total_draft_budget=5,
            request_teacher_probs=code_probs,
            vocab_size=vocab_size,
        )
        sched_pref = bmv.schedule_sfreq_varlen_batch(
            s_pref,
            request_confidences=code_confs,
            total_draft_budget=5,
            request_teacher_probs=code_probs,
            vocab_size=vocab_size,
        )
        self.assertGreater(
            sched_freq.expected_accepted_upper_bound,
            sched_pref.expected_accepted_upper_bound * 2.0,
        )

        # Stateful MtpBatchState integration across batch reordering and verification
        state = MtpBatchState(max_depth=4, ema_alpha=0.35)
        batch_ids = ["req-a", "req-b", "req-c"]
        st_sched = bmv.schedule_sfreq_varlen_state(
            state,
            active_request_ids=batch_ids,
            vocab_subset_ids=s_freq,
            total_draft_budget=6,
            request_vocab_mass=[0.98, 0.70, 0.15],
            vocab_size=vocab_size,
            bound_mode="scale",
        )
        self.assertTrue(st_sched.schedule.prefix_contiguous)
        self.assertEqual(st_sched.schedule.total_allocated, 6)
        self.assertGreater(st_sched.schedule.allocated_depths[0], st_sched.schedule.allocated_depths[2])

        # Record verification & reorder batch slots
        state.record_batch_verification(
            batch_ids,
            st_sched.schedule.allocated_depths,
            [min(d, 2) for d in st_sched.schedule.allocated_depths],
        )
        reordered = ["req-c", "req-a"]
        st_sched2 = bmv.schedule_sfreq_varlen_state(
            state,
            active_request_ids=reordered,
            vocab_subset_ids=s_freq,
            total_draft_budget=4,
            request_vocab_mass=[0.15, 0.98],
            vocab_size=vocab_size,
        )
        self.assertTrue(st_sched2.schedule.prefix_contiguous)
        self.assertEqual(st_sched2.schedule.total_allocated, 4)
        self.assertFalse(state.has_request("req-b"))


if __name__ == "__main__":
    unittest.main()
