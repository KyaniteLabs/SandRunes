#!/usr/bin/env python3
"""Unit tests for SV-03 disaggregated prefill/decode planner (tools/sandrune/disagg_pd.py)."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from tools.sandrune import disagg_pd


def _heterogeneous_pool(
    *,
    net_bw_gbps: float = 100.0,
    rtt_ms: float = 5.0,
    prefill_vram: int = 16 * 1024**3,
    decode_vram: int = 64 * 1024**3,
    kv_dtypes_supported: tuple[str, ...] = disagg_pd.DEFAULT_KV_DTYPES,
) -> list[disagg_pd.ComputeNode]:
    return [
        disagg_pd.ComputeNode(
            node_id="fast-prefill",
            prefill_tps=10_000.0,
            decode_tps=40.0,
            free_vram_bytes=prefill_vram,
            net_bw_gbps=net_bw_gbps,
            rtt_ms=rtt_ms,
            kv_dtypes_supported=kv_dtypes_supported,
        ),
        disagg_pd.ComputeNode(
            node_id="fast-decode",
            prefill_tps=2_000.0,
            decode_tps=120.0,
            free_vram_bytes=decode_vram,
            net_bw_gbps=net_bw_gbps,
            rtt_ms=rtt_ms,
            kv_dtypes_supported=kv_dtypes_supported,
        ),
    ]


class TestDisaggPD(unittest.TestCase):
    def test_schema_and_exact_compression_ratios(self) -> None:
        self.assertEqual(disagg_pd.SCHEMA, "sandrune.disagg_pd_sv03.v1")
        self.assertEqual(
            disagg_pd.KV_COMPRESSION_RATIOS,
            {
                "f16": 1.0,
                "q8_0": 0.53125,
                "q4_0": 0.28125,
                "iq4_nl": 0.28125,
                "sph3": 0.1953125,
            },
        )

    def test_short_prompt_stays_colocated(self) -> None:
        # With 50 ms RTT, short prompts (10 tokens) are dominated by RTT overhead.
        nodes = _heterogeneous_pool(net_bw_gbps=100.0, rtt_ms=50.0)
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=10,
            expected_gen_tokens=128,
            kv_bytes_per_token_f16=65_536.0,
            preferred_kv_dtype="f16",
        )
        receipt = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="q8_0")
        self.assertEqual(receipt["mode"], "colocated")
        self.assertEqual(receipt["prefill_node"], "fast-decode")
        self.assertEqual(receipt["decode_node"], "fast-decode")
        self.assertEqual(receipt["kv_transfer_bytes"], 0)
        self.assertEqual(receipt["kv_transfer_ms"], 0.0)
        self.assertIsNone(receipt["effective_bw_gbps"])
        self.assertEqual(receipt["effective_rtt_ms"], 0.0)
        self.assertEqual(receipt["reason"], "colocated_faster_or_equal")
        self.assertIsNotNone(receipt["crossover_prompt_tokens"])
        self.assertGreater(receipt["crossover_prompt_tokens"], 10)

    def test_long_prompt_disaggregates_with_exact_latency_math(self) -> None:
        nodes = _heterogeneous_pool(net_bw_gbps=100.0, rtt_ms=5.0)
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=16_384,
            expected_gen_tokens=256,
            kv_bytes_per_token_f16=65_536.0,
            preferred_kv_dtype="f16",
        )
        receipt = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="q8_0")
        self.assertEqual(receipt["mode"], "disaggregated")
        self.assertEqual(receipt["prefill_node"], "fast-prefill")
        self.assertEqual(receipt["decode_node"], "fast-decode")
        self.assertEqual(receipt["reason"], "disaggregated_lower_total_ms")

        expected_bytes = math.ceil(16_384 * 65_536.0 * 0.53125)
        expected_xfer_ms = 5.0 + expected_bytes / (100.0 * 125_000.0)
        expected_ttft_ms = (16_384 / 10_000.0) * 1000.0 + expected_xfer_ms
        expected_decode_ms = (256 / 120.0) * 1000.0
        expected_total_ms = expected_ttft_ms + expected_decode_ms

        self.assertEqual(receipt["kv_transfer_bytes"], expected_bytes)
        self.assertAlmostEqual(receipt["kv_transfer_ms"], expected_xfer_ms, places=9)
        self.assertAlmostEqual(receipt["ttft_ms"], expected_ttft_ms, places=9)
        self.assertAlmostEqual(receipt["decode_ms"], expected_decode_ms, places=9)
        self.assertAlmostEqual(receipt["total_ms"], expected_total_ms, places=9)
        self.assertLess(receipt["total_ms"], receipt["best_colocated"]["total_ms"])
        self.assertGreater(receipt["speedup_vs_colocated"], 1.0)
        self.assertEqual(receipt["effective_bw_gbps"], 100.0)
        self.assertEqual(receipt["effective_rtt_ms"], 5.0)

    def test_asymmetric_link_uses_min_bw_and_max_rtt(self) -> None:
        nodes = [
            disagg_pd.ComputeNode(
                node_id="p",
                prefill_tps=10_000.0,
                decode_tps=30.0,
                free_vram_bytes=32 * 1024**3,
                net_bw_gbps=100.0,
                rtt_ms=0.5,
            ),
            disagg_pd.ComputeNode(
                node_id="d",
                prefill_tps=1_000.0,
                decode_tps=100.0,
                free_vram_bytes=64 * 1024**3,
                net_bw_gbps=10.0,
                rtt_ms=3.5,
            ),
        ]
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=8_192,
            expected_gen_tokens=128,
            kv_bytes_per_token_f16=32_768.0,
        )
        receipt = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="q4_0")
        self.assertEqual(receipt["mode"], "disaggregated")
        self.assertEqual(receipt["effective_bw_gbps"], 10.0)
        self.assertEqual(receipt["effective_rtt_ms"], 3.5)
        expected_bytes = math.ceil(8_192 * 32_768.0 * 0.28125)
        expected_xfer_ms = 3.5 + expected_bytes / (10.0 * 125_000.0)
        self.assertAlmostEqual(receipt["kv_transfer_ms"], expected_xfer_ms, places=9)

    def test_slow_link_falls_back_to_colocated_with_no_crossover(self) -> None:
        # 0.1 Gbps -> 12_500 B/ms. 65536*0.53125/12500 = 2.785 ms/tok > 0.4 ms/tok prefill gain.
        nodes = _heterogeneous_pool(net_bw_gbps=0.1, rtt_ms=10.0)
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=32_768,
            expected_gen_tokens=256,
            kv_bytes_per_token_f16=65_536.0,
        )
        receipt = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="q8_0")
        self.assertEqual(receipt["mode"], "colocated")
        self.assertEqual(receipt["prefill_node"], "fast-prefill")
        self.assertEqual(receipt["decode_node"], "fast-prefill")
        self.assertEqual(receipt["kv_transfer_bytes"], 0)
        self.assertIsNone(receipt["crossover_prompt_tokens"])

    def test_compressed_kv_unlocks_disaggregation_over_f16(self) -> None:
        # Tune link bandwidth so f16 transfer (1.0x) is slower than prefill speedup
        # while q8_0 (0.53125x) and iq4_nl (0.28125x) make disaggregation win strictly!
        # Prefill gain vs fast-decode: (1000/2000 - 1000/10000) = 0.4 ms/tok.
        # At kv_bpt=65536, bw=1.0 Gbps (125_000 B/ms):
        #   f16 transfer:    65536 * 1.0     / 125_000 = 0.5243 ms/tok (> 0.4 -> loses)
        #   q8_0 transfer:   65536 * 0.53125 / 125_000 = 0.2785 ms/tok (< 0.4 -> wins)
        #   iq4_nl transfer: 65536 * 0.28125 / 125_000 = 0.1475 ms/tok (< 0.4 -> wins faster)
        nodes = _heterogeneous_pool(net_bw_gbps=1.0, rtt_ms=20.0)
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=8_192,
            expected_gen_tokens=256,
            kv_bytes_per_token_f16=65_536.0,
            preferred_kv_dtype="f16",
        )
        r_f16 = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="f16")
        r_q8 = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="q8_0")
        r_iq4 = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="iq4_nl")
        r_sph3 = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="sph3")

        self.assertEqual(r_f16["mode"], "colocated")
        self.assertEqual(r_q8["mode"], "disaggregated")
        self.assertEqual(r_iq4["mode"], "disaggregated")
        self.assertEqual(r_sph3["mode"], "disaggregated")
        self.assertLess(r_sph3["total_ms"], r_iq4["total_ms"])
        self.assertLess(r_iq4["total_ms"], r_q8["total_ms"])
        self.assertIsNone(r_f16["crossover_prompt_tokens"])
        self.assertLess(r_sph3["crossover_prompt_tokens"], r_iq4["crossover_prompt_tokens"])
        self.assertLess(r_iq4["crossover_prompt_tokens"], r_q8["crossover_prompt_tokens"])

    def test_crossover_boundary_is_exact(self) -> None:
        nodes = _heterogeneous_pool(net_bw_gbps=100.0, rtt_ms=50.0)
        base = disagg_pd.plan_prefill_decode_split(
            nodes,
            disagg_pd.PrefillDecodeRequest(
                prompt_tokens=16,
                expected_gen_tokens=128,
                kv_bytes_per_token_f16=65_536.0,
            ),
            transfer_kv_dtype="q8_0",
        )
        cross = base["crossover_prompt_tokens"]
        self.assertIsNotNone(cross)
        self.assertGreater(cross, 1)

        below = disagg_pd.plan_prefill_decode_split(
            nodes,
            disagg_pd.PrefillDecodeRequest(
                prompt_tokens=cross - 1,
                expected_gen_tokens=128,
                kv_bytes_per_token_f16=65_536.0,
            ),
            transfer_kv_dtype="q8_0",
        )
        at = disagg_pd.plan_prefill_decode_split(
            nodes,
            disagg_pd.PrefillDecodeRequest(
                prompt_tokens=cross,
                expected_gen_tokens=128,
                kv_bytes_per_token_f16=65_536.0,
            ),
            transfer_kv_dtype="q8_0",
        )
        self.assertEqual(below["mode"], "colocated")
        self.assertEqual(at["mode"], "disaggregated")

    def test_single_node_stays_colocated(self) -> None:
        node = disagg_pd.ComputeNode(
            node_id="solo",
            prefill_tps=4_000.0,
            decode_tps=60.0,
            free_vram_bytes=32 * 1024**3,
            net_bw_gbps=100.0,
            rtt_ms=0.0,
        )
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=4_096,
            expected_gen_tokens=128,
            kv_bytes_per_token_f16=32_768.0,
        )
        receipt = disagg_pd.plan_prefill_decode_split([node], req, transfer_kv_dtype="q8_0")
        self.assertEqual(receipt["mode"], "colocated")
        self.assertEqual(receipt["prefill_node"], "solo")
        self.assertEqual(receipt["decode_node"], "solo")
        self.assertIsNone(receipt["best_disaggregated"])
        self.assertIsNone(receipt["crossover_prompt_tokens"])
        self.assertEqual(receipt["reason"], "colocated_no_feasible_disagg_pair")

    def test_dtype_mismatch_blocks_disaggregation(self) -> None:
        nodes = [
            disagg_pd.ComputeNode(
                node_id="p",
                prefill_tps=10_000.0,
                decode_tps=40.0,
                free_vram_bytes=32 * 1024**3,
                net_bw_gbps=100.0,
                rtt_ms=0.1,
                kv_dtypes_supported=("f16", "q8_0"),
            ),
            disagg_pd.ComputeNode(
                node_id="d",
                prefill_tps=2_000.0,
                decode_tps=120.0,
                free_vram_bytes=64 * 1024**3,
                net_bw_gbps=100.0,
                rtt_ms=0.1,
                kv_dtypes_supported=("f16",),
            ),
        ]
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=8_192,
            expected_gen_tokens=128,
            kv_bytes_per_token_f16=65_536.0,
            preferred_kv_dtype="f16",
        )
        receipt = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="q8_0")
        self.assertEqual(receipt["mode"], "colocated")
        self.assertIsNone(receipt["best_disaggregated"])
        self.assertEqual(receipt["reason"], "colocated_no_feasible_disagg_pair")

    def test_disagg_only_feasible_when_colocated_exceeds_vram(self) -> None:
        # Prompt KV in q8_0 = 1000 * 1000 * 0.53125 = 531250 B (fits on P with 600000 B).
        # Full KV in q8_0   = 1500 * 1000 * 0.53125 = 796875 B (fits on D with 1000000 B).
        # Full KV in f16    = 1500 * 1000 * 1.0     = 1500000 B (exceeds both P and D!).
        nodes = [
            disagg_pd.ComputeNode(
                node_id="p",
                prefill_tps=10_000.0,
                decode_tps=40.0,
                free_vram_bytes=600_000,
                net_bw_gbps=100.0,
                rtt_ms=1.0,
            ),
            disagg_pd.ComputeNode(
                node_id="d",
                prefill_tps=2_000.0,
                decode_tps=120.0,
                free_vram_bytes=1_000_000,
                net_bw_gbps=100.0,
                rtt_ms=1.0,
            ),
        ]
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=1_000,
            expected_gen_tokens=500,
            kv_bytes_per_token_f16=1_000.0,
            preferred_kv_dtype="f16",
        )
        receipt = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="q8_0")
        self.assertEqual(receipt["mode"], "disaggregated")
        self.assertIsNone(receipt["best_colocated"])
        self.assertIsNone(receipt["speedup_vs_colocated"])
        self.assertEqual(receipt["reason"], "disaggregated_only_feasible")

    def test_vram_infeasibility_fails_closed(self) -> None:
        nodes = _heterogeneous_pool(prefill_vram=1024, decode_vram=1024)
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=4_096,
            expected_gen_tokens=256,
            kv_bytes_per_token_f16=65_536.0,
        )
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="sph3")

    def test_exact_tie_stays_colocated(self) -> None:
        # rtt=0, infinite-ish bw is hard, so construct nodes where disagg equals colocated strictly.
        # Compute exact prefill_tps on p so prefill_ms(p) + kv_transfer_ms == prefill_ms(d).
        prompt_tokens = 1000
        kv_bpt = 1000.0
        ratio = disagg_pd.KV_COMPRESSION_RATIOS["q8_0"]
        xfer_bytes = math.ceil(prompt_tokens * kv_bpt * ratio)  # 531250 B
        bw_gbps = 1.0  # 125_000 B/ms -> 4.25 ms exact!
        xfer_ms = xfer_bytes / (bw_gbps * 125_000.0)
        self.assertEqual(xfer_ms, 4.25)
        # colocated prefill_ms(d) = 1000/100000 * 1000 = 10.0 ms.
        # disagg prefill_ms(p) = 10.0 - 4.25 = 5.75 ms -> p.prefill_tps = 1000 / 0.00575
        nodes = [
            disagg_pd.ComputeNode(
                node_id="p",
                prefill_tps=1000.0 / 0.00575,
                decode_tps=10.0,
                free_vram_bytes=10**9,
                net_bw_gbps=bw_gbps,
                rtt_ms=0.0,
            ),
            disagg_pd.ComputeNode(
                node_id="d",
                prefill_tps=100_000.0,
                decode_tps=100.0,
                free_vram_bytes=10**9,
                net_bw_gbps=bw_gbps,
                rtt_ms=0.0,
            ),
        ]
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=prompt_tokens,
            expected_gen_tokens=100,
            kv_bytes_per_token_f16=kv_bpt,
        )
        receipt = disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype="q8_0")
        self.assertEqual(receipt["best_disaggregated"]["total_ms"], receipt["best_colocated"]["total_ms"])
        self.assertEqual(receipt["mode"], "colocated")

    def test_rejects_bool_in_numeric_fields(self) -> None:
        req = disagg_pd.PrefillDecodeRequest(
            prompt_tokens=512,
            expected_gen_tokens=64,
            kv_bytes_per_token_f16=1024.0,
        )
        bad_nodes = [
            disagg_pd.ComputeNode("n", True, 50.0, 10**9, 10.0, 1.0),  # type: ignore[arg-type]
            disagg_pd.ComputeNode("n", 100.0, False, 10**9, 10.0, 1.0),  # type: ignore[arg-type]
            disagg_pd.ComputeNode("n", 100.0, 50.0, True, 10.0, 1.0),  # type: ignore[arg-type]
            disagg_pd.ComputeNode("n", 100.0, 50.0, 10**9, True, 1.0),  # type: ignore[arg-type]
            disagg_pd.ComputeNode("n", 100.0, 50.0, 10**9, 10.0, False),  # type: ignore[arg-type]
        ]
        for node in bad_nodes:
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split([node], req)

        good_node = _heterogeneous_pool()[0]
        bad_reqs = [
            disagg_pd.PrefillDecodeRequest(True, 64, 1024.0),  # type: ignore[arg-type]
            disagg_pd.PrefillDecodeRequest(512, False, 1024.0),  # type: ignore[arg-type]
            disagg_pd.PrefillDecodeRequest(512, 64, True),  # type: ignore[arg-type]
        ]
        for bad_req in bad_reqs:
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split([good_node], bad_req)

    def test_rejects_nan_inf_and_overflow_10_400(self) -> None:
        good_node = _heterogeneous_pool()[0]
        good_req = disagg_pd.PrefillDecodeRequest(512, 64, 1024.0)
        for bad_val in (float("nan"), float("inf"), float("-inf"), 10**400):
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split(
                    [disagg_pd.ComputeNode("n", bad_val, 50.0, 10**9, 10.0, 1.0)],
                    good_req,
                )
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split(
                    [disagg_pd.ComputeNode("n", 100.0, 50.0, 10**9, bad_val, 1.0)],
                    good_req,
                )
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split(
                    [disagg_pd.ComputeNode("n", 100.0, 50.0, 10**9, 10.0, bad_val)],
                    good_req,
                )
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split(
                    [good_node],
                    disagg_pd.PrefillDecodeRequest(512, 64, bad_val),
                )
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split(
                [disagg_pd.ComputeNode("n", 100.0, 50.0, 10**400, 10.0, 1.0)],
                good_req,
            )
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split(
                [good_node],
                disagg_pd.PrefillDecodeRequest(10**400, 64, 1024.0),
            )

    def test_rejects_non_positive_rates_and_budgets(self) -> None:
        good_req = disagg_pd.PrefillDecodeRequest(512, 64, 1024.0)
        bad_nodes = [
            disagg_pd.ComputeNode("n", 0.0, 50.0, 10**9, 10.0, 0.0),
            disagg_pd.ComputeNode("n", -1.0, 50.0, 10**9, 10.0, 0.0),
            disagg_pd.ComputeNode("n", 100.0, 0.0, 10**9, 10.0, 0.0),
            disagg_pd.ComputeNode("n", 100.0, 50.0, 0, 10.0, 0.0),
            disagg_pd.ComputeNode("n", 100.0, 50.0, -100, 10.0, 0.0),
            disagg_pd.ComputeNode("n", 100.0, 50.0, 10**9, 0.0, 0.0),
            disagg_pd.ComputeNode("n", 100.0, 50.0, 10**9, -5.0, 0.0),
            disagg_pd.ComputeNode("n", 100.0, 50.0, 10**9, 10.0, -0.1),
        ]
        for node in bad_nodes:
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split([node], good_req)

        good_node = _heterogeneous_pool()[0]
        for bad_req in (
            disagg_pd.PrefillDecodeRequest(0, 64, 1024.0),
            disagg_pd.PrefillDecodeRequest(-10, 64, 1024.0),
            disagg_pd.PrefillDecodeRequest(512, 0, 1024.0),
            disagg_pd.PrefillDecodeRequest(512, -1, 1024.0),
            disagg_pd.PrefillDecodeRequest(512, 64, 0.0),
            disagg_pd.PrefillDecodeRequest(512, 64, -1.0),
        ):
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split([good_node], bad_req)

    def test_rejects_empty_duplicate_and_control_char_node_ids(self) -> None:
        req = disagg_pd.PrefillDecodeRequest(512, 64, 1024.0)
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split([], req)

        for bad_id in ("", "   ", "node\n1", "node\x00x", "node\t1", "node\x7f", " lead", "trail "):
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split(
                    [disagg_pd.ComputeNode(bad_id, 100.0, 50.0, 10**9, 10.0, 1.0)],
                    req,
                )

        dup = [
            disagg_pd.ComputeNode("same", 100.0, 50.0, 10**9, 10.0, 1.0),
            disagg_pd.ComputeNode("same", 200.0, 80.0, 10**9, 10.0, 1.0),
        ]
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split(dup, req)

    def test_rejects_unknown_kv_dtypes(self) -> None:
        req = disagg_pd.PrefillDecodeRequest(512, 64, 1024.0)
        good_node = _heterogeneous_pool()[0]
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split([good_node], req, transfer_kv_dtype="fp8")
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split(
                [good_node],
                disagg_pd.PrefillDecodeRequest(512, 64, 1024.0, preferred_kv_dtype="q2_k"),
            )
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split(
                [
                    disagg_pd.ComputeNode(
                        "bad",
                        100.0,
                        50.0,
                        10**9,
                        10.0,
                        1.0,
                        kv_dtypes_supported=("f16", "bogus"),
                    )
                ],
                req,
            )
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split(
                [
                    disagg_pd.ComputeNode(
                        "bad-str",
                        100.0,
                        50.0,
                        10**9,
                        10.0,
                        1.0,
                        kv_dtypes_supported="f16",  # type: ignore[arg-type]
                    )
                ],
                req,
            )

    def test_parse_spec_rejects_nan_infinity_and_duplicate_keys(self) -> None:
        base_node = (
            '{"node_id":"p","prefill_tps":1000,"decode_tps":50,'
            '"free_vram_bytes":1000000000,"net_bw_gbps":10,"rtt_ms":1}'
        )
        for bad_num in ("NaN", "Infinity", "-Infinity", "1e400", str(10**400)):
            payload = (
                f'{{"nodes":[{base_node}],'
                f'"request":{{"prompt_tokens":128,"expected_gen_tokens":32,'
                f'"kv_bytes_per_token_f16":{bad_num}}}}}'
            )
            with self.assertRaises(ValueError):
                nodes, req, xfer = disagg_pd.parse_spec_json_text(payload)
                disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype=xfer)

        dup_key = (
            f'{{"nodes":[{base_node}],'
            '"request":{"prompt_tokens":128,"prompt_tokens":256,'
            '"expected_gen_tokens":32,"kv_bytes_per_token_f16":1024}}'
        )
        with self.assertRaises(ValueError):
            disagg_pd.parse_spec_json_text(dup_key)

    def test_cli_json_roundtrip_and_text_mode(self) -> None:
        spec = {
            "nodes": [
                {
                    "node_id": "prefill-gpu",
                    "prefill_tps": 10000.0,
                    "decode_tps": 40.0,
                    "free_vram_bytes": 16 * 1024**3,
                    "net_bw_gbps": 100.0,
                    "rtt_ms": 5.0,
                    "kv_dtypes_supported": ["f16", "q8_0", "iq4_nl"],
                },
                {
                    "node_id": "decode-node",
                    "prefill_tps": 2000.0,
                    "decode_tps": 120.0,
                    "free_vram_bytes": 64 * 1024**3,
                    "net_bw_gbps": 100.0,
                    "rtt_ms": 5.0,
                    "kv_dtypes_supported": ["f16", "q8_0", "iq4_nl"],
                },
            ],
            "request": {
                "prompt_tokens": 16384,
                "expected_gen_tokens": 256,
                "kv_bytes_per_token_f16": 65536.0,
                "preferred_kv_dtype": "f16",
            },
            "transfer_kv_dtype": "q8_0",
        }
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")

            stdout_json = io.StringIO()
            stderr_json = io.StringIO()
            with contextlib.redirect_stdout(stdout_json), contextlib.redirect_stderr(stderr_json):
                rc = disagg_pd.main(["--spec", str(spec_path), "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(stderr_json.getvalue(), "")
            parsed = json.loads(
                stdout_json.getvalue(),
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"bad constant {c}")),
            )
            self.assertEqual(parsed["schema"], disagg_pd.SCHEMA)
            self.assertEqual(parsed["mode"], "disaggregated")
            self.assertEqual(parsed["prefill_node"], "prefill-gpu")
            self.assertEqual(parsed["decode_node"], "decode-node")

            stdout_txt = io.StringIO()
            with contextlib.redirect_stdout(stdout_txt):
                rc_txt = disagg_pd.main(["--spec", str(spec_path)])
            self.assertEqual(rc_txt, 0)
            self.assertIn("mode=disaggregated", stdout_txt.getvalue())

    def test_cli_exit_2_on_error_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing = tmp_dir / "does-not-exist.json"
            bad_utf8 = tmp_dir / "bad-utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe\x00")
            nan_json = tmp_dir / "nan.json"
            nan_json.write_text(
                '{"nodes":[{"node_id":"a","prefill_tps":NaN,"decode_tps":10,'
                '"free_vram_bytes":1000,"net_bw_gbps":1,"rtt_ms":0}],'
                '"request":{"prompt_tokens":1,"expected_gen_tokens":1,"kv_bytes_per_token_f16":1}}',
                encoding="utf-8",
            )
            huge_json = tmp_dir / "huge.json"
            huge_json.write_text(
                '{"nodes":[{"node_id":"a","prefill_tps":' + str(10**400) + ',"decode_tps":10,'
                '"free_vram_bytes":1000,"net_bw_gbps":1,"rtt_ms":0}],'
                '"request":{"prompt_tokens":1,"expected_gen_tokens":1,"kv_bytes_per_token_f16":1}}',
                encoding="utf-8",
            )
            for path in (missing, bad_utf8, nan_json, huge_json):
                stdout = io.StringIO()
                stderr = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    rc = disagg_pd.main(["--spec", str(path), "--json"])
                self.assertEqual(rc, 2, msg=f"expected exit 2 for {path.name}")
                self.assertTrue(stderr.getvalue().startswith("ERROR:"), msg=stderr.getvalue())
                self.assertEqual(stdout.getvalue(), "")

    def test_all_source_files_strictly_ascii(self) -> None:
        for rel in ("disagg_pd.py", "tests/test_disagg_pd.py"):
            data = (Path(__file__).resolve().parents[1] / rel).read_bytes()
            self.assertTrue(all(b < 128 for b in data), msg=f"non-ASCII byte in {rel}")


if __name__ == "__main__":
    unittest.main()
