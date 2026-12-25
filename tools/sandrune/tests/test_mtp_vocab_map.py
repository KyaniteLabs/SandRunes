#!/usr/bin/env python3
"""Unit and integration tests for tools/sandrune/lab/build_mtp_vocab_map.py."""

from __future__ import annotations

from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import struct
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune.lab import build_mtp_vocab_map as bmv  # noqa: E402
from tools.sandrune.lab.mtp_tvd_audit import apply_qwen4_vocab_limit_logits, build_prefix_subset, exact_tvd, softmax_1d, speculative_accept_prob, vocab_subset_metrics  # noqa: E402
from tools.sandrune.lab.mtp_varlen_scheduler import MtpBatchState  # noqa: E402


class TestMtpVocabMap(unittest.TestCase):
    def test_freq_sort_and_validation(self) -> None:
        self.assertEqual(bmv.build_freq_sorted_ids({12: 500, 14: 250, 9: 250, 15: 100, 1: 10}, limit=4, vocab_size=16), [12, 9, 14, 15])
        self.assertEqual(bmv.build_freq_sorted_ids({15: 50, 12: 10}, limit=5, vocab_size=16, pad_low_ids=True), [15, 12, 0, 1, 2])
        self.assertEqual(bmv.build_freq_sorted_ids({15: 50, 12: 10}, limit=5, vocab_size=16, pad_low_ids=False), [15, 12])
        self.assertEqual(bmv.build_freq_sorted_ids([0, 5, 0, 20, 20, 1], limit=3, vocab_size=6), [3, 4, 1])
        for fn in (
            lambda: bmv.validate_vocab_ids([], vocab_size=16),
            lambda: bmv.validate_vocab_ids([0, 1, 0], vocab_size=16),
            lambda: bmv.validate_vocab_ids([-1, 2], vocab_size=16),
            lambda: bmv.validate_vocab_ids([16], vocab_size=16),
            lambda: bmv.validate_vocab_ids([True], vocab_size=16),  # type: ignore[list-item]
            lambda: bmv.build_freq_sorted_ids({0: -1}, limit=2, vocab_size=8),
            lambda: bmv.build_freq_sorted_ids({8: 10}, limit=2, vocab_size=8),
        ):
            with self.assertRaises(bmv.VocabMapError):
                fn()

    def test_roundtrip_cli_and_fail_closed(self) -> None:
        ids = [42, 7, 1024, 3, 999]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bp, tp, pp = tmp / "vocab.kvoc", tmp / "vocab.txt", tmp / "plain.txt"
            mb, mt = bmv.write_vocab_map_binary(bp, ids, vocab_size=2048), bmv.write_vocab_map_text(tp, ids, vocab_size=2048)
            self.assertEqual((mb["payload_sha256"], bp.stat().st_size), (mt["payload_sha256"], bmv.HEADER_SIZE + len(ids) * 4))
            gb, ib = bmv.read_and_verify_vocab_map(bp, expected_vocab_size=2048)
            gt, it = bmv.read_and_verify_vocab_map(tp, expected_vocab_size=2048, require_hash=True)
            self.assertEqual((gb, gt, ib["hash_verified"], it["hash_verified"]), (ids, ids, True, True))
            pp.write_text("42\n7\n# comment\n1024 3 999\n", encoding="ascii")
            gp, ip = bmv.read_and_verify_vocab_map(pp, expected_vocab_size=2048)
            self.assertEqual((gp, ip["hash_verified"]), (ids, False))
            with self.assertRaises(bmv.VocabMapError):
                bmv.read_and_verify_vocab_map(pp, expected_vocab_size=2048, require_hash=True)
            with self.assertRaises(bmv.VocabMapError):
                bmv.read_and_verify_vocab_map(tmp / "does_not_exist.kvoc", expected_vocab_size=16)

            cf, ob, ot = tmp / "counts.json", tmp / "sfreq.kvoc", tmp / "sfreq.txt"
            cf.write_text(json.dumps({"10": 100, "14": 200, "3": 50, "1": 10}), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rcs = (
                    bmv.main(["build", "--counts", str(cf), "--vocab-size", "16", "--limit", "3", "--out", str(ob), "--verify"]),
                    bmv.main(["build", "--counts", str(cf), "--vocab-size", "16", "--limit", "3", "--out", str(ot), "--verify"]),
                    bmv.main(["verify", "--map", str(ot), "--vocab-size", "16", "--strict-hash"]),
                    bmv.main(["--self-check"]),
                )
            self.assertEqual((rcs, bmv.read_and_verify_vocab_map(ob, expected_vocab_size=16)[0]), ((0, 0, 0, 0), [14, 10, 3]))

        valid = bmv.encode_vocab_map_binary([5, 2, 9], vocab_size=16)
        tampered = bytearray(valid)
        tampered[-1] ^= 0x01
        bad_blobs = [
            (b"", None), (bmv.BINARY_MAGIC + b"\x01\x00", None),
            (bmv.HEADER_STRUCT.pack(bmv.BINARY_MAGIC, 2, 3, 16, 0, b"\x00" * 32) + valid[56:], 16),
            (bmv.HEADER_STRUCT.pack(bmv.BINARY_MAGIC, 1, 3, 16, 1, valid[24:56]) + valid[56:], 16),
            (bmv.HEADER_STRUCT.pack(bmv.BINARY_MAGIC, 1, 0, 16, 0, hashlib.sha256(b"").digest()), 16),
            (valid + b"\x00\x00\x00\x00", 16), (valid, 32), (bytes(tampered), 16),
        ]
        for bad_ids in ([1, 2, 1], [1, 16], [-1, 2]):
            pl = struct.pack(f"<{len(bad_ids)}i", *bad_ids)
            bad_blobs.append((bmv.HEADER_STRUCT.pack(bmv.BINARY_MAGIC, 1, len(bad_ids), 16, 0, hashlib.sha256(pl).digest()) + pl, 16))
        for raw, vs in bad_blobs:
            with self.assertRaises(bmv.VocabMapError):
                bmv.parse_vocab_map_bytes(raw, expected_vocab_size=vs)

        vt = bmv.encode_vocab_map_text([4, 8, 12], vocab_size=16).encode("ascii")
        for raw in (b"", b"# comments only\n   \n", b"4\n8\n\x0012\n", b"4\n-1\n", b"4\n3.14\n", b"4\n12abc\n", b"4\n16\n", b"4\n8\n4\n", b"4\n2147483648\n", vt.replace(b"count=3", b"count=4"), vt.replace(b"vocab_size=16", b"vocab_size=32"), vt.replace(b"\n12\n", b"\n13\n")):
            with self.assertRaises(bmv.VocabMapError):
                bmv.parse_vocab_map_bytes(raw, expected_vocab_size=16)

    def test_tvd_ceiling_mask_and_varlen_bridge(self) -> None:
        vocab_size, limit, rng = 32, 8, random.Random(202612)
        counts: Counter[int] = Counter()
        teacher_probs: list[list[float]] = []
        for _ in range(40):
            logits = [2.0 + rng.gauss(0.0, 0.5) if 20 <= i < 28 else -4.0 + rng.gauss(0.0, 0.4) for i in range(vocab_size)]
            p = softmax_1d(logits, temperature=1.0)
            teacher_probs.append(p)
            counts[max(range(vocab_size), key=lambda i: p[i])] += 100
            for hi in range(20, 28):
                counts[hi] += 10
        cmp_res = bmv.compare_sfreq_vs_prefix(teacher_probs, counts, limit=limit, vocab_size=vocab_size)
        self.assertTrue(cmp_res["s_freq"]["max_accept_prob"] > 0.90 and cmp_res["s_prefix"]["max_accept_prob"] < 0.15 and cmp_res["accept_ceiling_gain"] > 0.75)
        self.assertEqual((cmp_res["s_freq"]["greedy_top1_in_subset"], cmp_res["s_prefix"]["greedy_top1_in_subset"]), (1.0, 0.0))

        raw_logits = [-1200.0] * vocab_size
        raw_logits[22], raw_logits[24] = -1050.0, -1040.0
        self.assertEqual(max(range(vocab_size), key=lambda i: apply_qwen4_vocab_limit_logits(raw_logits, vocab_limit=limit)[i]), limit)
        s_freq = bmv.build_freq_sorted_ids(counts, limit=limit, vocab_size=vocab_size)
        s_set = set(s_freq)
        masked = [raw_logits[i] if i in s_set else float("-inf") for i in range(vocab_size)]
        q_dist = [0.0] * vocab_size
        for tok, prob in zip(s_freq, softmax_1d([raw_logits[i] for i in s_freq], temperature=1.0)):
            q_dist[tok] = prob
        self.assertEqual(max(range(vocab_size), key=lambda i: masked[i]), 24)
        self.assertAlmostEqual(sum(q_dist), 1.0, places=12)
        self.assertTrue(all(q_dist[t] == 0.0 for t in range(vocab_size) if t not in s_set))
        p0 = teacher_probs[0]
        pm = vocab_subset_metrics(p0, s_set)["subset_mass"]
        self.assertTrue(exact_tvd(p0, q_dist) >= (1.0 - pm) - 1e-12 and speculative_accept_prob(p0, q_dist) <= pm + 1e-12)

        sf = bmv.build_freq_sorted_ids({10: 400, 11: 300, 12: 200, 13: 100}, limit=4, vocab_size=16)
        sp = build_prefix_subset(4, 16)
        p0r = [0.005] * 10 + [0.30, 0.25, 0.25, 0.14] + [0.005] * 2
        p1r = [0.04] * 10 + [0.15, 0.15, 0.15, 0.11] + [0.02] * 2
        p2r = [0.24, 0.24, 0.24, 0.20] + [0.006] * 10 + [0.01, 0.01]
        for p in (p0r, p1r, p2r):
            self.assertAlmostEqual(sum(p), 1.0, places=9)
        confs = [[0.92, 0.90, 0.88, 0.85], [0.88, 0.82, 0.76, 0.70], [0.92, 0.90, 0.88, 0.85]]
        rf = bmv.schedule_sfreq_varlen_batch(sf, request_confidences=confs, total_draft_budget=6, request_teacher_probs=[p0r, p1r, p2r], vocab_size=16, bound_mode="tvd_cap")
        self.assertEqual((rf.schedule.prefix_contiguous, rf.schedule.total_allocated, rf.schedule.allocated_depths), (True, 6, (4, 2, 0)))
        sc_f = bmv.schedule_sfreq_varlen_batch(sf, request_confidences=confs[:2], total_draft_budget=5, request_teacher_probs=[p0r, p1r], vocab_size=16)
        sc_p = bmv.schedule_sfreq_varlen_batch(sp, request_confidences=confs[:2], total_draft_budget=5, request_teacher_probs=[p0r, p1r], vocab_size=16)
        self.assertGreater(sc_f.expected_accepted_upper_bound, sc_p.expected_accepted_upper_bound * 2.0)

        state = MtpBatchState(max_depth=4, ema_alpha=0.35)
        bids = ["req-a", "req-b", "req-c"]
        st1 = bmv.schedule_sfreq_varlen_state(state, active_request_ids=bids, vocab_subset_ids=sf, total_draft_budget=6, request_vocab_mass=[0.98, 0.70, 0.15], vocab_size=16, bound_mode="scale")
        self.assertTrue(st1.schedule.prefix_contiguous and st1.schedule.total_allocated == 6 and st1.schedule.allocated_depths[0] > st1.schedule.allocated_depths[2])
        state.record_batch_verification(bids, st1.schedule.allocated_depths, [min(d, 2) for d in st1.schedule.allocated_depths])
        st2 = bmv.schedule_sfreq_varlen_state(state, active_request_ids=["req-c", "req-a"], vocab_subset_ids=sf, total_draft_budget=4, request_vocab_mass=[0.15, 0.98], vocab_size=16)
        self.assertEqual((st2.schedule.prefix_contiguous, st2.schedule.total_allocated, state.has_request("req-b")), (True, 4, False))


if __name__ == "__main__":
    unittest.main()
