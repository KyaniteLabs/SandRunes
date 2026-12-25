#!/usr/bin/env python3
"""Unit and live-mock tests for Structured Workflows (X-Sandrune-Priority + d1_distiller)."""
from __future__ import annotations

import json
import threading
import time
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune import mesh_router
from tools.sandrune.lab import d1_distiller


class TestStructuredWorkflows(unittest.TestCase):
    def test_priority_aliases_and_preemption(self) -> None:
        for raw, exp in (("interactive", "P0"), ("DESK", "P0"), ("P0", "P0"), ("normal", "P1"), ("batch", "P2"), ("AGENT_BATCH", "P2"), ("automation", "P2"), ("HERMES", "P1"), ("background", "P2"), ("unknown_val", "P1"), (None, "P1")):
            self.assertEqual(mesh_router.normalize_priority(raw), exp)
        gate = mesh_router.PriorityGate(max_concurrent=1)
        self.assertTrue(gate.acquire("P0", timeout_s=1.0))
        order: list[str] = []
        ev_b, ev_i = threading.Event(), threading.Event()

        def worker(label: str, prio: str, ev: threading.Event) -> None:
            ev.set()
            if gate.acquire(prio, timeout_s=2.0):
                order.append(label)
                gate.release()

        tb = threading.Thread(target=worker, args=("batch", "batch", ev_b))
        tb.start()
        ev_b.wait(timeout=1.0)
        time.sleep(0.03)
        ti = threading.Thread(target=worker, args=("interactive", "interactive", ev_i))
        ti.start()
        ev_i.wait(timeout=1.0)
        time.sleep(0.03)
        gate.release()
        ti.join(timeout=2.0)
        tb.join(timeout=2.0)
        self.assertEqual(order, ["interactive", "batch"])

    def test_d1_distiller_ssrf_systemone_and_chat(self) -> None:
        for bad in ("http://8.8.8.8:46492", "http://169.254.169.254:80", "http://user:pass@127.0.0.1:46492", "http://127.0.0.1:46492\r\nX-Inject: 1"):
            with self.assertRaises(ValueError):
                d1_distiller._parse_base_url(bad)

        calls: list[str] = []

        def fake_s1(base_url, method, path, payload=None, **kw):
            calls.append(path)
            if path == "/v1/models":
                return 200, {"data": [{"id": "d1-2b", "architecture": {"output_modalities": ["decisions"]}}]}
            if path == "/v1/systemone":
                self.assertTrue("state" in payload and "questions" in payload)
                q = payload["questions"]["outcome"]
                self.assertTrue(q["type"] == "choice" and isinstance(q["criteria"], dict) and "fail_test" in q["criteria"])
                return 200, {"model": "d1-2b", "answers": {"outcome": {"type": "choice", "choice": "fail_test", "confidence": 0.94}}, "usage": {"input_tokens": 42, "output_tokens": 0}}
            return 404, {}

        out = d1_distiller.distill_text("FAIL test_foo.py:12 AssertionError", base_url="http://127.0.0.1:46492", task="ci_triage", http_fn=fake_s1)
        self.assertEqual((out["schema"], out["mode"], out["structured"]["answers"]["outcome"]["choice"], calls), (d1_distiller.SCHEMA, "systemone", "fail_test", ["/v1/models", "/v1/systemone"]))

        def fake_chat(base_url, method, path, payload=None, **kw):
            if path == "/v1/models":
                return 200, {"data": [{"id": "qwen4-35b-a3b"}]}
            if path == "/v1/chat/completions":
                self.assertEqual((payload["response_format"]["type"], kw["headers"]["X-Sandrune-Priority"]), ("json_schema", "batch"))
                return 200, {"choices": [{"message": {"content": json.dumps({"status": "fail", "summary": "1 failing test", "issues": [{"file": "a.py", "line": 10, "severity": "P0", "message": "boom"}], "next_action": "fix a.py:10"})}}]}
            return 404, {}

        out2 = d1_distiller.distill_text("HEAD\n" + ("x" * 30000) + "\nTAIL_ERROR", base_url="http://127.0.0.1:46795", max_input_chars=1024, http_fn=fake_chat)
        self.assertEqual((out2["mode"], out2["truncated"], out2["structured"]["status"], out2["structured"]["issues"][0]["file"]), ("json_schema_chat", True, "fail", "a.py"))


if __name__ == "__main__":
    unittest.main()
