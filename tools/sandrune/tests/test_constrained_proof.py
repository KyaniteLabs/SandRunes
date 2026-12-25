#!/usr/bin/env python3
"""Unit + live loopback E2E tests for SandRunes Constrained-Hardware Proof Suite (Bet #4)."""

from __future__ import annotations

import http.server
import json
import tempfile
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import constrained_proof as cp  # noqa: E402


def _make_mock_handler(answers_by_keyword: dict[str, str]):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            prompt = str(((body.get("messages") or [{}])[0]).get("content") or "")
            reply = next((ans for kw, ans in answers_by_keyword.items() if kw in prompt), "I do not know.")
            payload = json.dumps({
                "id": "cmpl-test", "object": "chat.completion", "model": body.get("model", "mock"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 32, "completion_tokens": max(4, len(reply.split()))},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return _Handler


PERFECT_ANSWERS = {
    "count_in_range": "```python\ndef count_in_range(values, lo, hi):\n    if lo > hi:\n        raise ValueError('bad range')\n    return sum(1 for x in values if lo <= x <= hi)\n```",
    "select_evict_key": "```python\ndef select_evict_key(last_used_map):\n    if not last_used_map:\n        raise ValueError('empty')\n    return min(last_used_map.keys(), key=lambda k: (last_used_map[k], k))\n```",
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
    def test_universal_tiers_zero_swap_gate_and_matrix(self) -> None:
        p16 = cp.estimate_constrained_plan(model_name="Bonsai-27B-Q1_0_SB8.gguf", params_b=27.0, quant="Q1_0_SB8", ram_gib=16.0, vram_gib=16.0, is_uma=True, n_ctx=8192, kv_type="q8_0", hardware_label="16 GiB Everyday Laptop")
        self.assertTrue(p16.verdict == "FITS_IN_VRAM_ZERO_SWAP" and p16.fits_zero_swap and p16.gpu_layers == p16.n_layers and p16.cpu_layers == 0 and p16.total_footprint_gib < p16.safe_memory_budget_gib)
        p16_q4 = cp.estimate_constrained_plan(model_name="Dense-27B-Q4_K_M.gguf", params_b=27.0, quant="Q4_K_M", ram_gib=16.0, vram_gib=16.0, is_uma=True)
        self.assertEqual((p16_q4.fits_zero_swap, p16_q4.verdict), (False, "REJECTED_OOM_UNSAFE"))
        p_moe = cp.estimate_constrained_plan(model_name="MiniCPM5-15B-Q4_K_M.gguf", params_b=15.0, active_params_b=2.5, quant="Q4_K_M", ram_gib=16.0, vram_gib=8.0, is_uma=False)
        self.assertTrue(p_moe.verdict == "FITS_HYBRID_OFFLOAD_ZERO_SWAP" and p_moe.moe_cpu_expert_offload and "-ot" in p_moe.recommended_flags)
        p_rpi = cp.estimate_constrained_plan(model_name="Qwen-3B-Q4_K_M.gguf", params_b=3.0, quant="Q4_K_M", ram_gib=4.0, vram_gib=0.0, is_uma=True, n_ctx=2048, kv_type="q4_0", hardware_label="Raspberry Pi 5 (4 GiB)")
        self.assertEqual((p_rpi.verdict, p_rpi.gpu_layers, p_rpi.cpu_layers), ("FITS_HYBRID_OFFLOAD_ZERO_SWAP", 0, p_rpi.n_layers))

        plan = cp.estimate_constrained_plan(model_name="Bonsai-27B", params_b=27.0, quant="Q1_0_SB8", ram_gib=16.0, is_uma=True)
        g_m = cp.evaluate_zero_swap_gate(plan=plan, peak_rss_gib=6.0, swap_delta_mib=None)
        self.assertTrue(not g_m["zero_swap_verified"] and "missing_swap_delta_mib" in g_m["violations"])
        g_t = cp.evaluate_zero_swap_gate(plan=plan, peak_rss_gib=6.0, swap_delta_mib=128.0)
        self.assertTrue(not g_t["zero_swap_verified"] and any(v.startswith("swap_thrash_detected:") for v in g_t["violations"]))
        g_ok = cp.evaluate_zero_swap_gate(plan=plan, peak_rss_gib=6.1, swap_delta_mib=4.0)
        self.assertEqual((g_ok["zero_swap_verified"], g_ok["violations"]), (True, []))

        mat = cp.recommend_constrained_matrix(ram_gib=16.0, is_uma=True, hardware_label="Steam Deck 16G")
        by_name = {e["model"]["name"]: e for e in mat["entries"]}
        self.assertTrue(mat["schema"] == "sandrune.constrained_matrix.v1" and 5 <= mat["fitting_count"] < mat["total_count"])
        self.assertTrue(by_name["Bonsai/Gemma 27B"]["fits_zero_swap"] and not by_name["Llama 70B Q4_K_M"]["fits_zero_swap"])

    def test_live_loopback_win_and_honest_regression(self) -> None:
        with _ts.EphemeralHTTPTestServer(_make_mock_handler(PERFECT_ANSWERS)) as srv_g, _ts.EphemeralHTTPTestServer(_make_mock_handler(WEAK_ANSWERS)) as srv_w:
            plan = cp.estimate_constrained_plan(model_name="Bonsai-27B-Q1_0_SB8", params_b=27.0, quant="Q1_0_SB8", ram_gib=16.0, is_uma=True, hardware_label="16 GiB Everyday Laptop")
            vw = cp.validate_constrained_receipt(cp.run_live_constrained_proof(plan=plan, candidate_server_url=srv_g.base_url, candidate_model_id="Bonsai-27B-Q1_0_SB8", baseline_server_url=srv_w.base_url, baseline_model_id="Small-7B-Q4_K_M", baseline_params_b=7.0, peak_rss_gib_override=6.2, swap_delta_mib_override=0.0))
            self.assertEqual((vw["candidate_tasks"]["passed"], vw["baseline"]["tasks"]["passed"], vw["comparison"]["quality_delta_pp"]), (5, 0, 100.0))
            self.assertIn(vw["honest_verdict"], ("WIN", "TRADEOFF"))
            with tempfile.TemporaryDirectory() as td:
                card = Path(td) / "constrained_card.png"
                cp.render_constrained_card_png(vw, card)
                raw = card.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) > 2000)

            vr = cp.validate_constrained_receipt(cp.run_live_constrained_proof(plan=plan, candidate_server_url=srv_w.base_url, candidate_model_id="Weak-UltraLowBit", baseline_server_url=srv_g.base_url, baseline_model_id="Strong-7B-Q4_K_M", baseline_params_b=7.0, peak_rss_gib_override=6.2, swap_delta_mib_override=0.0))
            self.assertEqual((vr["honest_verdict"], vr["comparison"]["quality_delta_pp"]), ("REGRESSION", -100.0))
            with self.assertRaises(ValueError):
                cp.validate_constrained_receipt({**vr, "honest_verdict": "WIN"})


if __name__ == "__main__":
    unittest.main()
