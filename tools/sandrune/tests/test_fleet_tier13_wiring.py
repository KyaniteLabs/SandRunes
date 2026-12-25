#!/usr/bin/env python3
"""End-to-end wiring tests for the Tier 1-2 fleet router and Code Mode multipliers.

Coverage:
  - code_mode: real seccomp-BPF execute_code calling the new read-only planners
    sr.compact_context / sr.cascade_route / sr.disagg_plan / sr.mesh_parallel_plan /
    sr.drafter_catalog / sr.kloop_plan, their fail-closed validation, secret redaction,
    and SDK manifest <-> host handler parity.
  - code_mode: SV-08 auto-compaction in run_unified_chat_turn (mocked loopback
    llama-server) and run_agent_loop (completion_fn): pinned system prefix, budget
    honoured on the wire, local history untouched, SANDRUNE_CONTEXT_BUDGET_TOKENS
    fail-closed.
  - mesh_router: live loopback POST /v1/cascade/plan (strict RFC-8259 JSON),
    DNS-rebinding/Origin/CSRF rejection before the endpoint, fail-closed cascade
    config loading, cheap-first cascade routing with escalation + telemetry, and
    SV-02 cache-aware peer scoring with hot-prefix eviction protection.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import http.client
import http.server
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import code_mode as cm  # noqa: E402
import mesh_router  # noqa: E402

NEW_CAPABILITIES = (
    "compact_context", "cascade_route", "disagg_plan", "mesh_parallel_plan", "drafter_catalog", "kloop_plan",
)
TIERS = [
    {"name": "small", "model": "small-q4", "cost_per_tok": 1.0, "max_ctx": 4096},
    {"name": "large", "model": "large-q4", "cost_per_tok": 6.0, "max_ctx": 32768},
]
PEERS = [
    {"peer_id": "peer-aaaaaaaaaaaa", "free_vram_bytes": 16 << 30, "mem_bw_gbps": 200.0,
     "link_bw_gbps": 50.0, "link_rtt_ms": 1.0},
    {"peer_id": "peer-bbbbbbbbbbbb", "free_vram_bytes": 16 << 30, "mem_bw_gbps": 200.0,
     "link_bw_gbps": 50.0, "link_rtt_ms": 1.0},
]
MODEL = {"n_layers": 32, "layer_bytes": 400 << 20, "non_layer_bytes": 200 << 20,
         "kv_bytes_per_layer": 8 << 20, "hidden_bytes_per_token": 8192}
COMPUTE_NODES = [
    {"node_id": "node-a", "prefill_tps": 2000.0, "decode_tps": 80.0, "free_vram_bytes": 32 << 30,
     "net_bw_gbps": 10.0, "rtt_ms": 1.0},
    {"node_id": "node-b", "prefill_tps": 500.0, "decode_tps": 150.0, "free_vram_bytes": 32 << 30,
     "net_bw_gbps": 10.0, "rtt_ms": 1.0},
]
REQUEST = {"prompt_tokens": 4096, "expected_gen_tokens": 512, "kv_bytes_per_token_f16": 65536.0}


def _reject_constant(token):
    raise ValueError(f"non-finite JSON constant {token}")


def _loads_strict(raw: bytes):
    return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)


def _total_chars(messages):
    return sum(len(str(m.get("content") or "")) for m in messages)


class _UpstreamHandler(BaseHTTPRequestHandler):
    """Loopback llama-server stand-in: records the requested model, streams one canned answer."""

    protocol_version = "HTTP/1.1"
    reply = "ok"
    finish_reason = "stop"
    seen = None  # bound per subclass

    def log_message(self, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        self.seen.append(body.get("model"))
        events = [
            {"choices": [{"delta": {"content": self.reply}, "finish_reason": None}],
             "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
            {"choices": [{"delta": {}, "finish_reason": self.finish_reason}], "usage": {}},
        ]
        sse = b"".join(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n" for ev in events)
        sse += b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(sse)))
        self.end_headers()
        self.wfile.write(sse)


def _start_upstream(reply, finish_reason="stop"):
    seen = []
    cls = type("_WiringUpstream", (_UpstreamHandler,),
               {"reply": reply, "finish_reason": finish_reason, "seen": seen})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def _serving_node(name, nid, port, model):
    return {
        "id": nid, "node_id": nid, "name": name, "host": "127.0.0.1", "port": port, "scheme": "http",
        "role": "serving", "status": "online", "online": True, "is_local": True, "transport": "loopback",
        "source": "saved", "link_mode": "self", "models": [model], "active_model": model,
        "slots_total": 1, "slots_busy": 0,
    }


class _RecordingChatHandler(BaseHTTPRequestHandler):
    """Mocked loopback llama-server for run_unified_chat_turn: records bodies, answers plainly."""

    bodies = None  # bound per subclass

    def log_message(self, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.bodies.append(json.loads(self.rfile.read(length)))
        payload = json.dumps({"choices": [{"message": {"content": "plain answer"}, "finish_reason": "stop"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class TestCodeModePlannerSdk(unittest.TestCase):
    """The six new sr.* planners run inside the real seccomp-BPF worker and fail closed."""

    def execute(self, code, **kwargs):
        report = cm.execute_code(code, timeout_s=kwargs.pop("timeout_s", 25), **kwargs)
        json.dumps(report, allow_nan=False)
        return report

    @unittest.skipUnless(sys.platform == "linux", "seccomp-BPF worker sandbox is Linux only")
    def test_real_seccomp_worker_calls_all_six_planners(self):
        import drafter_catalog  # host-side probe only: the worker itself only sees sr.*
        target = drafter_catalog.CATALOG_ENTRIES[0].target_model
        code = (
            "tiers = %s\n"
            "peers = %s\n"
            "model = %s\n"
            "nodes = %s\n"
            "request = %s\n"
            "msgs = [{'role': 'system', 'content': 'STABLE PREFIX'}, "
            "{'role': 'user', 'content': 'x' * 5000}, {'role': 'tool', 'content': 'T' * 3000}, "
            "{'role': 'tool', 'content': 'T' * 3000}, {'role': 'assistant', 'content': 'ok'}, "
            "{'role': 'user', 'content': 'hello'}]\n"
            "compacted = sr.compact_context(msgs, budget_tokens=512, keep_recent=2)\n"
            "route = sr.cascade_route('fix the failing unit test', tiers, confidence=0.9, task_class='code')\n"
            "stay = sr.cascade_route('fix the failing unit test', tiers)\n"
            "low = sr.cascade_route('fix the failing unit test', tiers, confidence=0.1, thresholds={'code': 0.95})\n"
            "disagg = sr.disagg_plan(nodes, request)\n"
            "coloc = sr.disagg_plan(nodes[:1], request, transfer_kv_dtype='f16')\n"
            "parallel = sr.mesh_parallel_plan(peers, model, strategy='auto')\n"
            "tensor = sr.mesh_parallel_plan(peers, model, strategy='tensor')\n"
            "catalog = sr.drafter_catalog('draft-mtp')\n"
            "fit = sr.drafter_catalog(None, target_model=%s, task_class='code')\n"
            "kloop = sr.kloop_plan(task_class='code', prompt_tokens=2048, has_code_or_math=True)\n"
            "easy = sr.kloop_plan(task_class='chat', prompt_tokens=64, has_code_or_math=False)\n"
            "print(compacted['compaction']['dedup_count'], route['tier'], stay['escalated'], low['tier'], "
            "disagg['mode'], coloc['mode'], parallel['mode'], tensor['mode'], catalog['count'], "
            "bool(fit['best_fit']), kloop['plan_name'], easy['plan_name'])\n"
            "import json\n"
            "json.dumps([compacted, route, disagg, parallel, catalog, kloop], allow_nan=False)\n"
        ) % (json.dumps(TIERS), json.dumps(PEERS), json.dumps(MODEL), json.dumps(COMPUTE_NODES),
             json.dumps(REQUEST), json.dumps(target))
        report = self.execute(code)
        self.assertTrue(report["seccomp"], "worker must run under the real seccomp-BPF sandbox")
        self.assertIsNone(report["error"], report)
        out = report["stdout"].split()
        self.assertEqual(out[:4], ["1", "small", "False", "large"])
        self.assertEqual(out[4:8], ["disaggregated", "colocated", "local", "tensor"])
        self.assertGreaterEqual(int(out[8]), 1)
        self.assertEqual(out[9], "True")
        self.assertEqual(out[10], "hard")
        self.assertEqual(out[11], "easy")

    def test_manifest_lists_planners_and_default_handlers_expose_them(self):
        manifest = cm.get_sdk_manifest()
        for cap in NEW_CAPABILITIES:
            self.assertIn(cap, manifest["capabilities"])
            self.assertIn(f"sr.{cap}(", manifest["sdk_spec"])
        handlers = cm.build_default_host_handlers(allow_mcp=True)
        self.assertEqual(set(manifest["capabilities"]), set(handlers) | {"chat", "systemone"})
        self.assertEqual(set(manifest["capabilities"]), set(cm.build_default_host_handlers(allow_mcp=True, allow_chat=True)))
        self.assertTrue(any(r["id"] == "fleet" for r in manifest["recipes"]))

    def test_planner_inputs_fail_closed_inside_worker(self):
        bad_calls = [
            "sr.compact_context([], 4096)",
            "sr.compact_context([{'role': 'user', 'content': 'x'}], 0)",
            "sr.compact_context([{'role': 'user', 'content': 'x'}], 4096, keep_recent=-1)",
            "sr.compact_context([{'role': 'user', 'content': 'x', 'bogus': 1}], 4096)",
            "sr.compact_context([{'role': 'user', 'content': {'nested': 'dict'}}], 4096)",
            "sr.cascade_route('hi', [])",
            "sr.cascade_route('', %s)" % json.dumps(TIERS),
            "sr.cascade_route('hi', %s, confidence=1.5)" % json.dumps(TIERS),
            "sr.cascade_route('hi', %s, confidence=10**400)" % json.dumps(TIERS),
            "sr.cascade_route('hi', %s, confidence=True)" % json.dumps(TIERS),
            "sr.cascade_route('hi', [{'name': 'a', 'model': 'm'}])",
            "sr.cascade_route('hi', %s, thresholds=[])" % json.dumps(TIERS),
            "sr.disagg_plan([], %s)" % json.dumps(REQUEST),
            "sr.disagg_plan([{'node_id': 'a'}], %s)" % json.dumps(REQUEST),
            "sr.disagg_plan(%s, {'prompt_tokens': 1})" % json.dumps(COMPUTE_NODES),
            "sr.disagg_plan(%s, %s, transfer_kv_dtype='zzz')" % (json.dumps(COMPUTE_NODES), json.dumps(REQUEST)),
            "sr.mesh_parallel_plan([], %s)" % json.dumps(MODEL),
            "sr.mesh_parallel_plan(%s, {'n_layers': 1})" % json.dumps(PEERS),
            "sr.mesh_parallel_plan(%s, %s, strategy='bogus')" % (json.dumps(PEERS), json.dumps(MODEL)),
            "sr.drafter_catalog('nope')",
            "sr.kloop_plan(task_class='nope')",
            "sr.kloop_plan(prompt_tokens=-1)",
            "sr.kloop_plan(has_code_or_math=1)",
        ]
        for call in bad_calls:
            report = self.execute(call)
            self.assertFalse(report["ok"], call)
            self.assertIsNotNone(report["error"], call)
            self.assertTrue(report["error"].startswith("RuntimeError: "), report["error"])
            self.assertNotIn("429", report["error"])

    def test_compact_context_pins_prefix_redacts_secrets_and_keeps_newlines(self):
        msgs = [
            {"role": "system", "content": "STABLE PREFIX\nline two"},
            {"role": "user", "content": "x" * 5000},
            {"role": "user", "content": [{"type": "text", "text": "part", "token": "sk-secret", "control_token": "ct"}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "tail"},
        ]
        report = self.execute("import json\n"
                              "r = sr.compact_context(%s, budget_tokens=300, keep_recent=2)\n"
                              "dumped = json.dumps(r)\n"
                              "print(r['messages'][0]['content'] == %r, r['compaction']['prefix_preserved'], "
                              "r['compaction']['within_budget'], 'sk-secret' in dumped, "
                              "'\"token\":' in dumped or '\"control_token\":' in dumped, r['messages'][-1]['content'])\n"
                              % (json.dumps(msgs), "STABLE PREFIX\nline two"))
        self.assertIsNone(report["error"], report)
        self.assertEqual(report["stdout"].strip(), "True True True False False tail")

    def test_strip_secrets_redacts_api_keys_and_bearer_tokens(self):
        msgs = [
            {"role": "system", "content": "STABLE PREFIX"},
            {"role": "user", "content": "key=sk-1234567890abcdef auth=Bearer eyJhbGciOi.payload.sig disk-1234567890"},
            {"role": "assistant", "content": "ok"},
        ]
        tiers_with_secret = [
            {"name": "tier-sk-1234567890abcdef", "model": "model-Bearer tok_abc.def", "cost_per_tok": 1.0, "max_ctx": 4096},
        ]
        report = self.execute(
            "import json\n"
            "c = sr.compact_context(%s, budget_tokens=512, keep_recent=2)\n"
            "r = sr.cascade_route('hi', %s)\n"
            "dc = json.dumps(c)\n"
            "dr = json.dumps(r)\n"
            "print('sk-1234567890abcdef' in dc, 'eyJhbGciOi' in dc, 'disk-1234567890' in dc, "
            "'sk-1234567890abcdef' in dr, 'tok_abc.def' in dr, '[REDACTED]' in dc, '[REDACTED]' in dr)\n"
            % (json.dumps(msgs), json.dumps(tiers_with_secret))
        )
        self.assertIsNone(report["error"], report)
        self.assertEqual(report["stdout"].strip(), "False False True False False True True")
        # Direct helper check: case-insensitive Bearer prefix and non-secret hyphenated words preserved.
        redacted = cm._strip_secrets({"msg": "use bearer abc.def_123 and sk-ABCDEFGH1234, task-1234567890"})
        self.assertNotIn("abc.def_123", redacted["msg"])
        self.assertNotIn("sk-ABCDEFGH1234", redacted["msg"])
        self.assertIn("task-1234567890", redacted["msg"])

    def test_worker_cannot_escape_to_filesystem_or_network_via_planners(self):
        for snippet in (
            "open('/etc/passwd').read()",
            "sr.compact_context([{'role': 'user', 'content': open('/etc/passwd').read()}], 4096)",
            "import drafter_catalog",
            "getattr(sr, 'help')",
        ):
            report = self.execute(snippet)
            self.assertFalse(report["ok"], snippet)
            self.assertIn("restricted", report["error"])


class TestUnifiedChatAutoCompaction(unittest.TestCase):
    """SV-08: run_unified_chat_turn / run_agent_loop compact the wire view, never the local history."""

    def _server(self):
        bodies = []
        cls = type("_RecordingChat", (_RecordingChatHandler,), {"bodies": bodies})
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), cls)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return f"http://127.0.0.1:{srv.server_port}", bodies

    def test_unified_turn_compacts_wire_view_and_pins_system_prefix(self):
        url, bodies = self._server()
        # Three oversized older turns sit outside the keep_recent window and get folded;
        # the three small recent messages and the pinned system prefix are untouched.
        history = [
            {"role": "user", "content": "u" * 3000},
            {"role": "assistant", "content": "a" * 3000},
            {"role": "user", "content": "u" * 3000},
            {"role": "assistant", "content": "recent a"},
            {"role": "user", "content": "recent b"},
            {"role": "assistant", "content": "recent c"},
        ]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(cm._CONTEXT_BUDGET_ENV, None)
            result = cm.run_unified_chat_turn(
                "final question", history=history, system="STABLE SYSTEM PREFIX", server_url=url,
                auto_code=False, context_budget_tokens=256,
            )
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(result["answer"], "plain answer")
        self.assertEqual(len(bodies), 1)
        sent = bodies[0]["messages"]
        self.assertEqual(sent[0], {"role": "system", "content": "STABLE SYSTEM PREFIX"})
        self.assertEqual(sent[-4:], [
            {"role": "assistant", "content": "recent a"},
            {"role": "user", "content": "recent b"},
            {"role": "assistant", "content": "recent c"},
            {"role": "user", "content": "final question"},
        ])
        self.assertEqual(len(sent), 6)
        self.assertIn("compacted 3 turns", sent[1]["content"])
        self.assertLessEqual(_total_chars(sent), 256 * cm._CHARS_PER_TOKEN)
        meta = result["compaction"]
        self.assertEqual(meta["budget_tokens"], 256)
        self.assertEqual(meta["max_chars"], 256 * cm._CHARS_PER_TOKEN)
        self.assertTrue(meta["prefix_preserved"])
        self.assertTrue(meta["within_budget"])
        self.assertEqual(meta["folded_turns"], 3)
        self.assertGreater(meta["before_chars"], meta["after_chars"])
        self.assertEqual(_total_chars(sent), meta["after_chars"])
        self.assertEqual(result["steps"], [])
        json.dumps(result, allow_nan=False)

    def test_unified_turn_env_budget_and_fail_closed_values(self):
        url, bodies = self._server()
        history = [{"role": "user", "content": "u" * 6000}, {"role": "assistant", "content": "a" * 6000}]
        with mock.patch.dict(os.environ, {cm._CONTEXT_BUDGET_ENV: "256"}):
            result = cm.run_unified_chat_turn("q", history=history, server_url=url, auto_code=False)
        self.assertTrue(result["ok"], result["error"])
        self.assertIsNotNone(result["compaction"])
        self.assertEqual(result["compaction"]["budget_tokens"], 256)
        with mock.patch.dict(os.environ, {cm._CONTEXT_BUDGET_ENV: "not-a-number"}):
            with self.assertRaises(ValueError):
                cm.run_unified_chat_turn("q", history=history, server_url=url, auto_code=False)
        with mock.patch.dict(os.environ, {cm._CONTEXT_BUDGET_ENV: "255"}):
            with self.assertRaises(ValueError):
                cm.run_unified_chat_turn("q", history=history, server_url=url, auto_code=False)
        for bad in (255, 0, -1, 1_000_001, 10**400, 1.5, True, "4096"):
            with self.assertRaises(ValueError):
                cm.run_unified_chat_turn("q", history=history, server_url=url, auto_code=False,
                                         context_budget_tokens=bad)
        with mock.patch.dict(os.environ, {cm._CONTEXT_BUDGET_ENV: str(10**400)}):
            with self.assertRaises(ValueError):
                cm.run_unified_chat_turn("q", history=history, server_url=url, auto_code=False)
        self.assertEqual(len(bodies), 1, "invalid budgets must fail before any model call")

    def test_unified_turn_without_budget_sends_history_verbatim(self):
        url, bodies = self._server()
        history = [{"role": "user", "content": "u" * 6000}, {"role": "assistant", "content": "a" * 6000}]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(cm._CONTEXT_BUDGET_ENV, None)
            result = cm.run_unified_chat_turn("q", history=history, server_url=url, auto_code=False)
        self.assertTrue(result["ok"], result["error"])
        self.assertIsNone(result["compaction"])
        self.assertEqual(_total_chars(bodies[0]["messages"]), 12000 + 1)

    def test_agent_loop_compaction_keeps_local_history_growing(self):
        completion = mock.Mock(side_effect=[
            "```python\nprint('x' * 5000)\n```",
            "```python\nprint('y' * 5000)\n```",
            "```python\nprint('z' * 5000)\n```",
            "The answer is 42.",
        ])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(cm._CONTEXT_BUDGET_ENV, None)
            result = cm.run_agent_loop(
                "compute", server_url="mock", completion_fn=completion, max_turns=4,
                context_budget_tokens=256,
            )
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(result["answer"], "The answer is 42.")
        self.assertEqual(len(result["turns"]), 4)
        self.assertEqual(len(completion.call_args_list), 4)
        system_prefix = completion.call_args_list[0].args[0][0]["content"]
        self.assertIn(cm.CODE_MODE_SDK_SPEC, system_prefix)
        for idx, call in enumerate(completion.call_args_list):
            sent = call.args[0]
            turn = result["turns"][idx]
            # The pinned system prefix is byte-identical on every call; the wire view is the
            # compacted history (after_chars), never larger than the local history (before_chars).
            self.assertEqual(sent[0]["content"], system_prefix)
            self.assertEqual(_total_chars(sent), turn["compaction"]["after_chars"])
            self.assertLessEqual(turn["compaction"]["after_chars"], turn["compaction"]["before_chars"])
            self.assertTrue(turn["compaction"]["prefix_preserved"])
        # Early turns fit without folding; by the last turn the oversized older observations fold.
        self.assertEqual(result["turns"][0]["compaction"]["folded_turns"], 0)
        self.assertGreater(result["turns"][-1]["compaction"]["folded_turns"], 0)
        self.assertGreater(result["turns"][-1]["compaction"]["saved_chars"], 0)
        # Local history is never mutated: the uncompacted history grows every turn.
        before = [t["compaction"]["before_chars"] for t in result["turns"]]
        self.assertEqual(before, sorted(before))
        self.assertLess(before[0], before[-1])
        self.assertEqual(result["compaction"], result["turns"][-1]["compaction"])
        json.dumps(result, allow_nan=False)


class TestRouterCascadeLive(unittest.TestCase):
    """Live loopback MeshRouter: /v1/cascade/plan, request guards, cascade routing, SV-02 scoring."""

    def _tiers_file(self, td, tiers=None):
        path = Path(td) / "tiers.json"
        path.write_text(json.dumps(TIERS if tiers is None else tiers), encoding="utf-8")
        return path

    def _start_router(self, cascade_config_path=None):
        router = mesh_router.MeshRouter(cascade_config_path=cascade_config_path)
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=None)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def _post(self, srv, path, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        hdrs = {"Content-Type": "application/json"}
        hdrs.update(headers or {})
        conn.request("POST", path, body=json.dumps(body) if not isinstance(body, (str, bytes)) else body,
                     headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        status, resp_headers = resp.status, dict(resp.getheaders())
        conn.close()
        return status, resp_headers, raw

    def test_cascade_plan_endpoint_returns_strict_json_decision(self):
        with tempfile.TemporaryDirectory() as td:
            srv = self._start_router(self._tiers_file(td))
            status, headers, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "explain the mesh", "confidence": 0.9})
            self.assertEqual(status, 200)
            self.assertIn("application/json", headers.get("Content-Type", ""))
            plan = _loads_strict(raw)
            for key in ("tier", "model", "escalated", "cost_saved_ratio"):
                self.assertIn(key, plan)
            self.assertEqual((plan["tier"], plan["model"], plan["escalated"]), ("small", "small-q4", False))
            self.assertAlmostEqual(plan["cost_saved_ratio"], 1.0 - 1.0 / 6.0)
            self.assertEqual(plan["tiers_source"], "config")
            self.assertEqual(plan["schema"], "sandrune.cascade_router_sv09.v1")
            self.assertEqual(plan["prompt_tokens"], mesh_router.estimate_prompt_tokens("explain the mesh"))

            # Low confidence escalates to the next tier and forfeits the saving.
            status, _, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "explain", "confidence": 0.1})
            self.assertEqual(status, 200)
            plan = _loads_strict(raw)
            self.assertEqual((plan["tier"], plan["escalated"], plan["cost_saved_ratio"]), ("large", True, 0.0))

            # Request-supplied tiers override the configured file; explicit prompt_tokens win over the estimate.
            status, _, raw = self._post(srv, "/v1/cascade/plan", {
                "prompt": "explain", "prompt_tokens": 8192,
                "tiers": TIERS[:1] + [{"name": "xl", "model": "xl-q8", "cost_per_tok": 12.0, "max_ctx": 65536}],
            })
            self.assertEqual(status, 200)
            plan = _loads_strict(raw)
            self.assertEqual((plan["tiers_source"], plan["tier"], plan["prompt_tokens"]), ("request", "xl", 8192))

            # Custom thresholds steer the escalation check.
            status, _, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "x", "confidence": 0.5, "thresholds": {"default": 0.9}})
            self.assertEqual(status, 200)
            self.assertTrue(_loads_strict(raw)["escalated"])

    def test_cascade_plan_rejects_invalid_bodies_with_400_never_429(self):
        with tempfile.TemporaryDirectory() as td:
            srv = self._start_router(self._tiers_file(td))
            bad_bodies = [
                {}, {"prompt": ""}, {"prompt": "x", "bogus": 1}, {"prompt": "x", "prompt_tokens": -1},
                {"prompt": "x", "prompt_tokens": True}, {"prompt": "x", "confidence": 1.5},
                {"prompt": "x", "confidence": float("nan")}, {"prompt": "x", "confidence": "0.5"},
                {"prompt": "x", "tiers": []}, {"prompt": "x", "tiers": [{"name": "a"}]},
                {"prompt": "x", "tiers": [{"name": "a", "model": "m", "cost_per_tok": -1, "max_ctx": 10}]},
                {"prompt": "x", "tiers": [{"name": "a", "model": "m", "cost_per_tok": 1, "max_ctx": 0}]},
                {"prompt": "x", "task_class": ""}, {"prompt": "x", "thresholds": []},
                {"prompt": "x", "prompt_tokens": 10**9 + 1},
                {"prompt": "x", "prompt_tokens": 99999},  # no configured tier fits
            ]
            for body in bad_bodies:
                status, _, raw = self._post(srv, "/v1/cascade/plan", body)
                self.assertEqual(status, 400, body)
                self.assertIn("error", _loads_strict(raw))
                self.assertNotEqual(status, 429)
            status, _, raw = self._post(srv, "/v1/cascade/plan", b'{"prompt": "x", "confidence": NaN}')
            self.assertEqual(status, 400)
            status, _, raw = self._post(srv, "/v1/cascade/plan", b'{"prompt": "x", "confidence": ' + str(10**400).encode("ascii") + b"}")
            self.assertEqual(status, 400)
            self.assertIn("error", _loads_strict(raw))
            status, _, raw = self._post(srv, "/v1/cascade/plan", b'{"prompt": "a", "prompt": "b"}')
            self.assertEqual(status, 400)
            self.assertEqual(_loads_strict(raw)["error"], "invalid_json")
            # Extra unknown keys and unbounded max_ctx > 10_000_000 must fail closed.
            status, _, raw = self._post(srv, "/v1/cascade/plan", {
                "prompt": "x",
                "tiers": [{"name": "a", "model": "m", "cost_per_tok": 1, "max_ctx": 100, "extra": 1}],
            })
            self.assertEqual(status, 400)
            status, _, raw = self._post(srv, "/v1/cascade/plan", {
                "prompt": "x",
                "tiers": [{"name": "a", "model": "m", "cost_per_tok": 1, "max_ctx": 10_000_001}],
            })
            self.assertEqual(status, 400)
            status, _, raw = self._post(srv, "/v1/cascade/plan", b"[1, 2]")
            self.assertEqual(status, 400)
            # _cascade_begin also rejects 10**400 confidence with ValueError (never OverflowError).
            with self.assertRaises(ValueError):
                srv.router._cascade_begin("cascade", [{"role": "user", "content": "x"}], confidence=10**400)
            # The endpoint is POST-only and unknown paths stay 404.
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            conn.request("GET", "/v1/cascade/plan")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 404)
            resp.read()
            conn.close()

    def test_cascade_plan_unconfigured_router_fails_closed_with_400(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SANDRUNE_CASCADE_CONFIG", None)
            srv = self._start_router()
        self.assertIsNone(srv.router.cascade_tiers)
        self.assertFalse(srv.router.control_state()["cascade"]["configured"])
        status, _, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "x"})
        self.assertEqual(status, 400)
        self.assertIn("cascade_not_configured", _loads_strict(raw)["error"])
        # Supplying tiers in the request still works without a configured file.
        status, _, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "x", "tiers": TIERS})
        self.assertEqual(status, 200)
        self.assertEqual(_loads_strict(raw)["tiers_source"], "request")
        # Asking /v1/chat/completions for "cascade" without tiers is an honest 503 (never 429).
        status, _, raw = self._post(srv, "/v1/chat/completions", {"model": "cascade", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 503)
        self.assertIn("cascade", _loads_strict(raw)["error"])

    def test_cascade_plan_is_guarded_by_host_origin_and_csrf_checks(self):
        with tempfile.TemporaryDirectory() as td:
            srv = self._start_router(self._tiers_file(td))
            body = {"prompt": "x"}
            port = srv.server_port
            cases = [
                ({"Host": f"rebind.example:{port}"}, 403, "forbidden_host"),
                ({"Host": f"127.0.0.1:{port + 1}"}, 403, "forbidden_host"),
                ({"Origin": "http://evil.example"}, 403, "forbidden_origin"),
                ({"Origin": "null"}, 403, "forbidden_origin"),
                ({"Sec-Fetch-Site": "cross-site"}, 403, "forbidden_cross_site"),
                ({"Content-Type": "text/plain"}, 415, "unsupported_media_type"),
            ]
            for headers, expected_status, expected_error in cases:
                status, _, raw = self._post(srv, "/v1/cascade/plan", body, headers)
                self.assertEqual(status, expected_status, headers)
                self.assertEqual(_loads_strict(raw)["error"], expected_error)
                self.assertNotEqual(status, 429)
            # A same-origin browser request is accepted.
            status, _, _ = self._post(srv, "/v1/cascade/plan", body, {
                "Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin",
            })
            self.assertEqual(status, 200)

    def test_cascade_config_loads_from_path_or_env_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            good = self._tiers_file(td)
            router = mesh_router.MeshRouter(cascade_config_path=good)
            self.addCleanup(router.close)
            self.assertEqual([t.name for t in router.cascade_tiers], ["small", "large"])
            self.assertEqual(router.cascade_config_path, good)
            state = router.control_state()["cascade"]
            self.assertEqual((state["configured"], state["tiers"]), (True, ["small", "large"]))
            with mock.patch.dict(os.environ, {"SANDRUNE_CASCADE_CONFIG": str(good)}):
                env_router = mesh_router.MeshRouter()
                self.addCleanup(env_router.close)
                self.assertEqual([t.name for t in env_router.cascade_tiers], ["small", "large"])
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SANDRUNE_CASCADE_CONFIG", None)
                self.assertIsNone(mesh_router.MeshRouter().cascade_tiers)

            real_dir = td / "real_cfg"
            real_dir.mkdir()
            nested_good = self._tiers_file(real_dir)
            sym_dir = td / "sym_cfg"
            sym_dir.symlink_to(real_dir)
            oversized = td / "huge.json"
            oversized.write_text(" " * (mesh_router._CASCADE_CONFIG_MAX_BYTES + 1), encoding="utf-8")
            dup_key = td / "dup_key.json"
            dup_key.write_text('[{"name": "s", "name": "t", "model": "m", "cost_per_tok": 1, "max_ctx": 8}]', encoding="utf-8")
            extra_key = td / "extra_key.json"
            extra_key.write_text(json.dumps([dict(TIERS[0], extra=1)]), encoding="utf-8")
            huge_ctx = td / "huge_ctx.json"
            huge_ctx.write_text(json.dumps([dict(TIERS[0], max_ctx=10_000_001)]), encoding="utf-8")
            link = td / "link.json"
            link.symlink_to(good)
            corrupt = td / "corrupt.json"
            corrupt.write_text("{not json", encoding="utf-8")
            wrong_shape = td / "shape.json"
            wrong_shape.write_text(json.dumps({"name": "small"}), encoding="utf-8")
            nan_file = td / "nan.json"
            nan_file.write_text('[{"name": "s", "model": "m", "cost_per_tok": NaN, "max_ctx": 8}]', encoding="utf-8")
            dup = td / "dup.json"
            dup.write_text(json.dumps([TIERS[0], TIERS[0]]), encoding="utf-8")
            for label, path in (("missing", td / "nope.json"), ("symlink", link),
                                ("symlink_ancestor", sym_dir / nested_good.name),
                                ("directory", real_dir), ("oversized", oversized),
                                ("dup_key", dup_key), ("extra_key", extra_key),
                                ("huge_ctx", huge_ctx), ("corrupt", corrupt),
                                ("shape", wrong_shape), ("nan", nan_file), ("dup", dup)):
                with self.assertRaises(ValueError, msg=label):
                    mesh_router.MeshRouter(cascade_config_path=path)
            if hasattr(os, "mkfifo"):
                fifo = td / "tiers.fifo"
                os.mkfifo(fifo)
                with self.assertRaises(ValueError, msg="fifo"):
                    mesh_router.MeshRouter(cascade_config_path=fifo)
            with self.assertRaises(ValueError):
                mesh_router.MeshRouter(cascade_config_path=42)
            with mock.patch.dict(os.environ, {"SANDRUNE_CASCADE_CONFIG": str(corrupt)}):
                with self.assertRaises(ValueError):
                    mesh_router.MeshRouter()

    def test_chat_completions_routes_cheap_first_and_escalates_with_telemetry(self):
        with tempfile.TemporaryDirectory() as td:
            srv = self._start_router(self._tiers_file(td))
            small_bad, seen_bad = _start_upstream("I'm sorry, I cannot help with that.")
            small_ok, seen_ok = _start_upstream("cheap but complete answer")
            small_empty, seen_empty = _start_upstream("", finish_reason="length")
            large, seen_large = _start_upstream("full answer from the large tier")
            for up in (small_bad, small_ok, small_empty, large):
                self.addCleanup(up.server_close)
                self.addCleanup(up.shutdown)

            def topology(small_port):
                return {"nodes": [
                    _serving_node("Small", "peer-aaaaaaaaaaaa", small_port, "small-q4"),
                    _serving_node("Large", "peer-bbbbbbbbbbbb", large.server_port, "large-q4"),
                ], "counts": {}, "tailscale": {"available": False}}

            body = {"model": "cascade", "messages": [{"role": "user", "content": "explain the mesh"}]}
            with mock.patch.object(srv, "get_topology", return_value=topology(small_bad.server_port)):
                status, headers, raw = self._post(srv, "/v1/chat/completions", body)
                self.assertEqual(status, 200)
                payload = _loads_strict(raw)
                self.assertEqual(payload["model"], "large-q4")
                self.assertEqual(payload["choices"][0]["message"]["content"], "full answer from the large tier")
                self.assertEqual(headers["X-Sandrune-Cascade"], "large")
                self.assertEqual(headers["X-Sandrune-Escalated"], "true")
                self.assertEqual(headers["X-Sandrune-Node"], "Large")
                self.assertEqual(seen_bad + seen_large, ["small-q4", "large-q4"])

            # A good cheap answer stays cheap and records the saved cost ratio.
            with mock.patch.object(srv, "get_topology", return_value=topology(small_ok.server_port)):
                status, headers, raw = self._post(srv, "/v1/chat/completions", body)
                self.assertEqual(status, 200)
                self.assertEqual(_loads_strict(raw)["model"], "small-q4")
                self.assertEqual(headers["X-Sandrune-Cascade"], "small")
                self.assertEqual(headers["X-Sandrune-Escalated"], "false")

            # Empty + length-capped cheap output escalates too.
            with mock.patch.object(srv, "get_topology", return_value=topology(small_empty.server_port)):
                status, headers, _ = self._post(srv, "/v1/chat/completions", body)
                self.assertEqual(status, 200)
                self.assertEqual(headers["X-Sandrune-Escalated"], "true")
                self.assertEqual(seen_empty, ["small-q4"])

            # Explicit escalation header jumps straight to the heaviest tier; confidence header is honoured.
            with mock.patch.object(srv, "get_topology", return_value=topology(small_ok.server_port)):
                seen_large.clear()
                status, headers, _ = self._post(srv, "/v1/chat/completions", body, {"X-Mesh-Escalate": "1"})
                self.assertEqual(status, 200)
                self.assertEqual(headers["X-Sandrune-Cascade"], "large")
                self.assertEqual(seen_large, ["large-q4"])
                status, headers, _ = self._post(srv, "/v1/chat/completions", body, {"X-Mesh-Confidence": "0.2"})
                self.assertEqual(status, 200)
                self.assertEqual(headers["X-Sandrune-Escalated"], "true")
                status, _, raw = self._post(srv, "/v1/chat/completions", body, {"X-Mesh-Confidence": "abc"})
                self.assertEqual(status, 400)
                status, _, raw = self._post(srv, "/v1/chat/completions", body, {"X-Mesh-Escalate": "maybe"})
                self.assertEqual(status, 400)

            # Streaming never leaks the discarded cheap answer before the escalation.
            with mock.patch.object(srv, "get_topology", return_value=topology(small_bad.server_port)):
                conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
                conn.request("POST", "/v1/chat/completions", body=json.dumps({**body, "stream": True}),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                sse = resp.read().decode("utf-8")
                conn.close()
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))
                self.assertNotIn("I'm sorry", sse)
                self.assertIn("full answer from the large tier", sse)
                self.assertIn("data: [DONE]", sse)

            # "auto" cascades when configured; an explicit model bypasses the cascade entirely.
            with mock.patch.object(srv, "get_topology", return_value=topology(small_ok.server_port)):
                status, headers, _ = self._post(srv, "/v1/chat/completions", {"model": "auto", "messages": body["messages"]})
                self.assertEqual(status, 200)
                self.assertEqual(headers["X-Sandrune-Cascade"], "small")
                seen_large.clear()
                status, headers, _ = self._post(srv, "/v1/chat/completions", {"model": "large-q4", "messages": body["messages"]})
                self.assertEqual(status, 200)
                self.assertNotIn("X-Sandrune-Cascade", headers)
                self.assertEqual(seen_large, ["large-q4"])

            summary = srv.router.hub.cascade_summary()
            self.assertGreaterEqual(summary["calls"], 5)
            self.assertGreaterEqual(summary["escalations"], 3)
            self.assertGreater(summary["avg_cost_saved_ratio"], 0.0)
            cascades = [c["cascade"] for c in srv.router.hub.recent_calls if "cascade" in c]
            self.assertTrue(cascades)
            for rec in cascades:
                self.assertEqual(set(rec) <= {"tier", "model", "escalated", "cost_saved_ratio", "reason", "attempts"}, True)
                json.dumps(rec, allow_nan=False)
            published = srv.router.hub.subscribe()
            with mock.patch.object(srv, "get_topology", return_value=topology(small_ok.server_port)):
                self._post(srv, "/v1/chat/completions", body)
            events = []
            while not published.empty():
                events.append(published.get_nowait()[0])
            srv.router.hub.unsubscribe(published)
            self.assertIn("cascade", events)
            self.assertIn("call_done", events)

    def test_cascade_escalation_resets_candidate_queue_skipping_sibling_small_node(self):
        with tempfile.TemporaryDirectory() as td:
            srv = self._start_router(self._tiers_file(td))
            small1, seen1 = _start_upstream("I'm sorry, I cannot help with that.")
            small2, seen2 = _start_upstream("sibling small should never be called")
            large, seen_large = _start_upstream("answer from large")
            for up in (small1, small2, large):
                self.addCleanup(up.server_close)
                self.addCleanup(up.shutdown)
            # Small1 has a free slot + higher score? Give Small1 slots_total=2, Small2 slots_total=1
            # so Small1 is deterministically picked before Small2.
            n1 = _serving_node("Small1", "peer-111111111111", small1.server_port, "small-q4")
            n1["slots_total"] = 2
            n2 = _serving_node("Small2", "peer-222222222222", small2.server_port, "small-q4")
            n2["slots_total"] = 1
            n3 = _serving_node("Large", "peer-333333333333", large.server_port, "large-q4")
            topo = {"nodes": [n1, n2, n3], "counts": {}, "tailscale": {"available": False}}
            body = {"model": "cascade", "messages": [{"role": "user", "content": "explain the mesh"}]}
            with mock.patch.object(srv, "get_topology", return_value=topo):
                status, headers, raw = self._post(srv, "/v1/chat/completions", body)
            self.assertEqual(status, 200)
            payload = _loads_strict(raw)
            self.assertEqual(payload["model"], "large-q4")
            self.assertEqual(payload["choices"][0]["message"]["content"], "answer from large")
            self.assertEqual(headers["X-Sandrune-Node"], "Large")
            self.assertEqual(headers["X-Sandrune-Cascade"], "large")
            self.assertEqual(headers["X-Sandrune-Escalated"], "true")
            self.assertNotIn("X-Sandrune-Failover", headers)
            self.assertEqual(seen1, ["small-q4"])
            self.assertEqual(seen2, [], "escalation must reset queue and never hit sibling Small2")
            self.assertEqual(seen_large, ["large-q4"])

    def test_cascade_without_reachable_heavier_tier_stays_cheap(self):
        with tempfile.TemporaryDirectory() as td:
            srv = self._start_router(self._tiers_file(td))
            small_bad, seen = _start_upstream("I'm sorry, I cannot help with that.")
            self.addCleanup(small_bad.server_close)
            self.addCleanup(small_bad.shutdown)
            topo = {"nodes": [_serving_node("Small", "peer-aaaaaaaaaaaa", small_bad.server_port, "small-q4")],
                    "counts": {}, "tailscale": {"available": False}}
            with mock.patch.object(srv, "get_topology", return_value=topo):
                status, headers, raw = self._post(srv, "/v1/chat/completions", {
                    "model": "cascade", "messages": [{"role": "user", "content": "explain"}],
                })
            self.assertEqual(status, 200)
            self.assertEqual(headers["X-Sandrune-Escalated"], "false")
            self.assertEqual(seen, ["small-q4"])
            rec = srv.router.hub.recent_calls[0]["cascade"]
            self.assertEqual(rec["reason"], "escalation_unavailable")
            self.assertEqual(rec["attempts"][0]["escalated"], False)

    def test_cache_aware_scoring_and_hot_prefix_eviction_protection(self):
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        node = {"id": "peer-aaaaaaaaaaaa", "name": "A", "host": "127.0.0.1", "port": 1, "role": "serving",
                "status": "online", "online": True, "is_local": True}
        baseline = mesh_router.MeshRouter()
        self.addCleanup(baseline.close)
        base_score = baseline.score_candidate(node)

        # Repeated prefix-affinity hits raise the reuse weight once enough samples exist.
        for _ in range(mesh_router.PREFIX_REUSE_MIN_SAMPLES - 1):
            router.record_success("peer-aaaaaaaaaaaa", prefix_hash="p", model="m", prefix_hit=True)
        self.assertEqual(router.score_candidate(node), base_score)
        router.record_success("peer-aaaaaaaaaaaa", prefix_hash="p", model="m", prefix_hit=True)
        boosted = router.score_candidate(node)
        self.assertGreater(boosted, base_score)
        self.assertEqual(router.prefix_cache_state()["per_node"]["peer-aaaaaaaaaaaa"], {"hits": 3, "routes": 3})
        # Failover/circuit semantics are untouched: the node still ranks first and exclusion rules still apply.
        router.record_failure("peer-aaaaaaaaaaaa", "boom")
        self.assertIsNone(router.score_candidate(node))
        router.record_success("peer-aaaaaaaaaaaa", prefix_hash="p", model="m", prefix_hit=True)
        self.assertIsNotNone(router.score_candidate(node))
        with self.assertRaises(ValueError):
            router.record_success("peer-aaaaaaaaaaaa", prefix_hash="p", model="m", prefix_hit="yes")

        # Hot prefixes survive cache pressure; cold ones are evicted first; the cap holds.
        pressured = mesh_router.MeshRouter()
        self.addCleanup(pressured.close)
        for _ in range(mesh_router.HOT_PREFIX_MIN_HITS):
            pressured.record_success("peer-aaaaaaaaaaaa", prefix_hash="hot", model="x")
        for i in range(mesh_router.PREFIX_CACHE_MAX + 20):
            pressured.record_success("peer-bbbbbbbbbbbb", prefix_hash=f"cold{i}", model="x")
        state = pressured.prefix_cache_state()
        self.assertEqual(state["entries"], mesh_router.PREFIX_CACHE_MAX)
        self.assertEqual(state["max_entries"], mesh_router.PREFIX_CACHE_MAX)
        self.assertGreaterEqual(state["hot_entries"], 1)
        self.assertEqual(pressured.lookup_prefix_node("hot", "x"), "peer-aaaaaaaaaaaa")
        self.assertIsNone(pressured.lookup_prefix_node("cold0", "x"))
        self.assertEqual(pressured.control_state()["prefix_cache"]["entries"], mesh_router.PREFIX_CACHE_MAX)

        # TTL expiry of a hot key drops its reuse count as well.
        with mock.patch.object(mesh_router.time, "monotonic", return_value=mesh_router.time.monotonic() + mesh_router.PREFIX_CACHE_TTL_S + 1):
            self.assertIsNone(pressured.lookup_prefix_node("hot", "x"))
        self.assertNotIn(("hot", "x"), pressured._prefix_key_hits)


if __name__ == "__main__":
    unittest.main()
