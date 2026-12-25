#!/usr/bin/env python3
"""Unit and live-mock tests for Structured Workflows (X-Sandrune-Priority + d1_distiller)."""
from __future__ import annotations

import json
import threading
import time
import unittest

from tools.sandrune import mesh_router
from tools.sandrune.lab import d1_distiller


class TestStructuredWorkflows(unittest.TestCase):
    def test_normalize_priority_aliases(self) -> None:
        self.assertEqual(mesh_router.normalize_priority("interactive"), "P0")
        self.assertEqual(mesh_router.normalize_priority("DESK"), "P0")
        self.assertEqual(mesh_router.normalize_priority("P0"), "P0")
        self.assertEqual(mesh_router.normalize_priority("normal"), "P1")
        self.assertEqual(mesh_router.normalize_priority("batch"), "P2")
        self.assertEqual(mesh_router.normalize_priority("AGENT_BATCH"), "P2")
        self.assertEqual(mesh_router.normalize_priority("automation"), "P2")
        self.assertEqual(mesh_router.normalize_priority("HERMES"), "P1")
        self.assertEqual(mesh_router.normalize_priority("background"), "P2")
        self.assertEqual(mesh_router.normalize_priority("unknown_val"), "P1")
        self.assertEqual(mesh_router.normalize_priority(None), "P1")

    def test_priority_gate_interactive_preempts_batch(self) -> None:
        gate = mesh_router.PriorityGate(max_concurrent=1)
        self.assertTrue(gate.acquire("P0", timeout_s=1.0))
        order: list[str] = []
        ready_batch = threading.Event()
        ready_inter = threading.Event()

        def worker(label: str, prio: str, ev: threading.Event) -> None:
            ev.set()
            if gate.acquire(prio, timeout_s=2.0):
                order.append(label)
                gate.release()

        t_batch = threading.Thread(target=worker, args=("batch", "batch", ready_batch))
        t_batch.start()
        ready_batch.wait(timeout=1.0)
        time.sleep(0.03)

        t_inter = threading.Thread(target=worker, args=("interactive", "interactive", ready_inter))
        t_inter.start()
        ready_inter.wait(timeout=1.0)
        time.sleep(0.03)

        gate.release()
        t_inter.join(timeout=2.0)
        t_batch.join(timeout=2.0)
        self.assertEqual(order, ["interactive", "batch"])

    def test_d1_distiller_ssrf_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            d1_distiller._parse_base_url("http://8.8.8.8:46492")
        with self.assertRaises(ValueError):
            d1_distiller._parse_base_url("http://169.254.169.254:80")
        with self.assertRaises(ValueError):
            d1_distiller._parse_base_url("http://user:pass@127.0.0.1:46492")
        with self.assertRaises(ValueError):
            d1_distiller._parse_base_url("http://127.0.0.1:46492\r\nX-Inject: 1")

    def test_d1_distiller_systemone_auto_detect(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        def fake_http(base_url, method, path, payload=None, **kwargs):
            calls.append((method, path, payload))
            if path == "/v1/models":
                return 200, {
                    "data": [
                        {
                            "id": "d1-2b",
                            "architecture": {"output_modalities": ["decisions"]},
                        }
                    ]
                }
            if path == "/v1/systemone":
                self.assertIn("state", payload)
                self.assertIn("questions", payload)
                q = payload["questions"]["outcome"]
                self.assertEqual(q["type"], "choice")
                self.assertIsInstance(q["criteria"], dict)
                self.assertIn("fail_test", q["criteria"])
                return 200, {
                    "model": "d1-2b",
                    "answers": {
                        "outcome": {
                            "type": "choice",
                            "choice": "fail_test",
                            "confidence": 0.94,
                        }
                    },
                    "usage": {"input_tokens": 42, "output_tokens": 0},
                }
            return 404, {}

        out = d1_distiller.distill_text(
            "FAIL test_foo.py:12 AssertionError",
            base_url="http://127.0.0.1:46492",
            task="ci_triage",
            http_fn=fake_http,
        )
        self.assertEqual(out["schema"], d1_distiller.SCHEMA)
        self.assertEqual(out["mode"], "systemone")
        self.assertEqual(out["structured"]["answers"]["outcome"]["choice"], "fail_test")
        self.assertEqual([c[1] for c in calls], ["/v1/models", "/v1/systemone"])

    def test_d1_distiller_json_schema_chat_mode(self) -> None:
        def fake_http(base_url, method, path, payload=None, **kwargs):
            if path == "/v1/models":
                return 200, {"data": [{"id": "qwen4-35b-a3b"}]}
            if path == "/v1/chat/completions":
                self.assertEqual(payload["response_format"]["type"], "json_schema")
                self.assertEqual(kwargs["headers"]["X-Sandrune-Priority"], "batch")
                body = {
                    "status": "fail",
                    "summary": "1 failing test",
                    "issues": [
                        {"file": "a.py", "line": 10, "severity": "P0", "message": "boom"}
                    ],
                    "next_action": "fix a.py:10",
                }
                return 200, {"choices": [{"message": {"content": json.dumps(body)}}]}
            return 404, {}

        big = "HEAD\n" + ("x" * 30000) + "\nTAIL_ERROR"
        out = d1_distiller.distill_text(
            big,
            base_url="http://127.0.0.1:46795",
            max_input_chars=1024,
            http_fn=fake_http,
        )
        self.assertEqual(out["mode"], "json_schema_chat")
        self.assertTrue(out["truncated"])
        self.assertEqual(out["structured"]["status"], "fail")
        self.assertEqual(out["structured"]["issues"][0]["file"], "a.py")


if __name__ == "__main__":
    unittest.main()
