#!/usr/bin/env python3
"""Unit + live loopback E2E tests for SandRunes Constrained-Hardware Proof Suite (Bet #4)."""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import constrained_proof as cp  # noqa: E402


def _make_mock_openai_server(answers_by_keyword: dict[str, str]):
    """Spin up a real loopback OpenAI chat server returning deterministic responses."""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            prompt = str(((body.get("messages") or [{}])[0]).get("content") or "")
            reply = "I do not know."
            for kw, ans in answers_by_keyword.items():
                if kw in prompt:
                    reply = ans
                    break
            payload = json.dumps({
                "id": "cmpl-test",
                "object": "chat.completion",
                "model": body.get("model", "mock"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 32, "completion_tokens": max(4, len(reply.split()))},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


PERFECT_ANSWERS = {
    "count_in_range": (
        "```python\ndef count_in_range(values, lo, hi):\n"
        "    if lo > hi:\n        raise ValueError('bad range')\n"
        "    return sum(1 for x in values if lo <= x <= hi)\n```"
    ),
    "select_evict_key": (
        "```python\ndef select_evict_key(last_used_map):\n"
        "    if not last_used_map:\n        raise ValueError('empty')\n"
        "    return min(last_used_map.keys(), key=lambda k: (last_used_map[k], k))\n```"
    ),
    "vk-scheduler": '{"service": "vk-scheduler", "error_code": "E_OOM_42", "retryable": false, "peak_mb": 14820}',
    "superblock size": "The maximum swap delta is 64 MiB and each Q1_0_SB8 superblock is 144 bytes.",
    "9.2 GiB weights": '{"total_gib": 11.2, "safe_budget_gib": 13.0, "fits": true}',
}

WEAK_ANSWERS = {
    "count_in_range": "def count_in_range(values, lo, hi): return 0",
    "select_evict_key": "not python (((",
    "vk-scheduler": '{"service": "wrong"}',
    "superblock size": "I think it is 128 MiB.",
    "9.2 GiB weights": '{"total_gib": 99.0, "safe_budget_gib": 13.0, "fits": false}',
}


class TestConstrainedProof(unittest.TestCase):
    def test_universal_tiers_and_quants(self) -> None:
        # 27B Q1_0_SB8 on 16 GiB laptop/Steam Deck fits in VRAM zero-swap.
        p16 = cp.estimate_constrained_plan(
            model_name="Bonsai-27B-Q1_0_SB8.gguf",
            params_b=27.0,
            quant="Q1_0_SB8",
            ram_gib=16.0,
            vram_gib=16.0,
            is_uma=True,
            n_ctx=8192,
            kv_type="q8_0",
            hardware_label="16 GiB Everyday Laptop",
        )
        self.assertEqual(p16.verdict, "FITS_IN_VRAM_ZERO_SWAP")
        self.assertTrue(p16.fits_zero_swap)
        self.assertEqual(p16.gpu_layers, p16.n_layers)
        self.assertEqual(p16.cpu_layers, 0)
        self.assertLess(p16.total_footprint_gib, p16.safe_memory_budget_gib)

        # 27B Q4_K_M on 16 GiB laptop MUST be rejected (OOM unsafe).
        p16_q4 = cp.estimate_constrained_plan(
            model_name="Dense-27B-Q4_K_M.gguf",
            params_b=27.0,
            quant="Q4_K_M",
            ram_gib=16.0,
            vram_gib=16.0,
            is_uma=True,
        )
        self.assertFalse(p16_q4.fits_zero_swap)
        self.assertEqual(p16_q4.verdict, "REJECTED_OOM_UNSAFE")

        # 15B-A2.5B MoE on 16 GiB RAM + 8 GiB dGPU uses MoE CPU expert offload.
        p_moe = cp.estimate_constrained_plan(
            model_name="MiniCPM5-15B-Q4_K_M.gguf",
            params_b=15.0,
            active_params_b=2.5,
            quant="Q4_K_M",
            ram_gib=16.0,
            vram_gib=8.0,
            is_uma=False,
        )
        self.assertEqual(p_moe.verdict, "FITS_HYBRID_OFFLOAD_ZERO_SWAP")
        self.assertTrue(p_moe.moe_cpu_expert_offload)
        self.assertIn("-ot", p_moe.recommended_flags)

        # 3B Q4_K_M on Raspberry Pi 5 (4 GiB CPU-only) fits zero-swap on CPU.
        p_rpi = cp.estimate_constrained_plan(
            model_name="Qwen-3B-Q4_K_M.gguf",
            params_b=3.0,
            quant="Q4_K_M",
            ram_gib=4.0,
            vram_gib=0.0,
            is_uma=True,
            n_ctx=2048,
            kv_type="q4_0",
            hardware_label="Raspberry Pi 5 (4 GiB)",
        )
        self.assertEqual(p_rpi.verdict, "FITS_HYBRID_OFFLOAD_ZERO_SWAP")
        self.assertEqual(p_rpi.gpu_layers, 0)
        self.assertEqual(p_rpi.cpu_layers, p_rpi.n_layers)

    def test_zero_swap_gate_fails_closed(self) -> None:
        plan = cp.estimate_constrained_plan(
            model_name="Bonsai-27B",
            params_b=27.0,
            quant="Q1_0_SB8",
            ram_gib=16.0,
            is_uma=True,
        )
        # Missing swap telemetry must fail closed.
        g_missing = cp.evaluate_zero_swap_gate(plan=plan, peak_rss_gib=6.0, swap_delta_mib=None)
        self.assertFalse(g_missing["zero_swap_verified"])
        self.assertIn("missing_swap_delta_mib", g_missing["violations"])

        # Swap thrash (> 64 MiB) must fail closed.
        g_thrash = cp.evaluate_zero_swap_gate(plan=plan, peak_rss_gib=6.0, swap_delta_mib=128.0)
        self.assertFalse(g_thrash["zero_swap_verified"])
        self.assertTrue(any(v.startswith("swap_thrash_detected:") for v in g_thrash["violations"]))

        # Clean run passes.
        g_ok = cp.evaluate_zero_swap_gate(plan=plan, peak_rss_gib=6.1, swap_delta_mib=4.0)
        self.assertTrue(g_ok["zero_swap_verified"])
        self.assertEqual(g_ok["violations"], [])

    def test_live_loopback_win_and_honest_regression(self) -> None:
        srv_good, url_good = _make_mock_openai_server(PERFECT_ANSWERS)
        srv_weak, url_weak = _make_mock_openai_server(WEAK_ANSWERS)
        try:
            plan = cp.estimate_constrained_plan(
                model_name="Bonsai-27B-Q1_0_SB8",
                params_b=27.0,
                quant="Q1_0_SB8",
                ram_gib=16.0,
                is_uma=True,
                hardware_label="16 GiB Everyday Laptop",
            )
            # Case 1: Candidate beats weak baseline with verified zero-swap -> WIN or TRADEOFF (never hidden).
            rec_win = cp.run_live_constrained_proof(
                plan=plan,
                candidate_server_url=url_good,
                candidate_model_id="Bonsai-27B-Q1_0_SB8",
                baseline_server_url=url_weak,
                baseline_model_id="Small-7B-Q4_K_M",
                baseline_params_b=7.0,
                peak_rss_gib_override=6.2,
                swap_delta_mib_override=0.0,
            )
            validated = cp.validate_constrained_receipt(rec_win)
            self.assertEqual(validated["candidate_tasks"]["passed"], 5)
            self.assertEqual(validated["baseline"]["tasks"]["passed"], 0)
            self.assertEqual(validated["comparison"]["quality_delta_pp"], 100.0)
            self.assertIn(validated["honest_verdict"], ("WIN", "TRADEOFF"))

            # Render Pale Silica PNG card and verify valid PNG signature + dimensions.
            with tempfile.TemporaryDirectory() as td:
                card_path = Path(td) / "constrained_card.png"
                cp.render_constrained_card_png(validated, card_path)
                raw_png = card_path.read_bytes()
                self.assertTrue(raw_png.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(raw_png), 2000)

            # Case 2: Candidate loses quality vs baseline -> MUST report honest REGRESSION!
            rec_reg = cp.run_live_constrained_proof(
                plan=plan,
                candidate_server_url=url_weak,
                candidate_model_id="Weak-UltraLowBit",
                baseline_server_url=url_good,
                baseline_model_id="Strong-7B-Q4_K_M",
                baseline_params_b=7.0,
                peak_rss_gib_override=6.2,
                swap_delta_mib_override=0.0,
            )
            val_reg = cp.validate_constrained_receipt(rec_reg)
            self.assertEqual(val_reg["honest_verdict"], "REGRESSION")
            self.assertEqual(val_reg["comparison"]["quality_delta_pp"], -100.0)

            # Tampering SHA-256 or verdict must fail closed.
            tampered = dict(val_reg)
            tampered["honest_verdict"] = "WIN"
            with self.assertRaises(ValueError):
                cp.validate_constrained_receipt(tampered)
        finally:
            srv_good.shutdown()
            srv_good.server_close()
            srv_weak.shutdown()
            srv_weak.server_close()

    def test_recommend_matrix_universal(self) -> None:
        mat = cp.recommend_constrained_matrix(ram_gib=16.0, is_uma=True, hardware_label="Steam Deck 16G")
        self.assertEqual(mat["schema"], "sandrune.constrained_matrix.v1")
        self.assertGreaterEqual(mat["fitting_count"], 5)
        self.assertLess(mat["fitting_count"], mat["total_count"])  # 70B Q4_K_M must be rejected on 16G
        by_name = {e["model"]["name"]: e for e in mat["entries"]}
        self.assertTrue(by_name["Bonsai/Gemma 27B"]["fits_zero_swap"])
        self.assertFalse(by_name["Llama 70B Q4_K_M"]["fits_zero_swap"])


if __name__ == "__main__":
    unittest.main()
