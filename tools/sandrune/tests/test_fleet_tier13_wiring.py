#!/usr/bin/env python3
"""End-to-end wiring tests for Tier 1-2 fleet router and Code Mode multipliers."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import code_mode as cm  # noqa: E402
import mesh_router  # noqa: E402

NEW_CAPABILITIES = ("compact_context", "cascade_route", "disagg_plan", "mesh_parallel_plan", "drafter_catalog", "kloop_plan")
TIERS = [{"name": "small", "model": "small-q4", "cost_per_tok": 1.0, "max_ctx": 4096}, {"name": "large", "model": "large-q4", "cost_per_tok": 6.0, "max_ctx": 32768}]
PEERS = [{"peer_id": "peer-aaaaaaaaaaaa", "free_vram_bytes": 16 << 30, "mem_bw_gbps": 200.0, "link_bw_gbps": 50.0, "link_rtt_ms": 1.0}, {"peer_id": "peer-bbbbbbbbbbbb", "free_vram_bytes": 16 << 30, "mem_bw_gbps": 200.0, "link_bw_gbps": 50.0, "link_rtt_ms": 1.0}]
MODEL = {"n_layers": 32, "layer_bytes": 400 << 20, "non_layer_bytes": 200 << 20, "kv_bytes_per_layer": 8 << 20, "hidden_bytes_per_token": 8192}
COMPUTE_NODES = [{"node_id": "node-a", "prefill_tps": 2000.0, "decode_tps": 80.0, "free_vram_bytes": 32 << 30, "net_bw_gbps": 10.0, "rtt_ms": 1.0}, {"node_id": "node-b", "prefill_tps": 500.0, "decode_tps": 150.0, "free_vram_bytes": 32 << 30, "net_bw_gbps": 10.0, "rtt_ms": 1.0}]
REQUEST = {"prompt_tokens": 4096, "expected_gen_tokens": 512, "kv_bytes_per_token_f16": 65536.0}


def _loads_strict(raw: bytes):
    return json.loads(raw.decode("utf-8"), parse_constant=lambda t: (_ for _ in ()).throw(ValueError(f"non-finite JSON constant {t}")))


def _total_chars(messages) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages)


class _UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version, reply, finish_reason, seen = "HTTP/1.1", "ok", "stop", None

    def log_message(self, *_: object) -> None:
        return

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        self.seen.append(body.get("model"))
        events = [{"choices": [{"delta": {"content": self.reply}, "finish_reason": None}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}, {"choices": [{"delta": {}, "finish_reason": self.finish_reason}], "usage": {}}]
        sse = b"".join(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n" for ev in events) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(sse)))
        self.end_headers()
        self.wfile.write(sse)


class _RecordingChatHandler(BaseHTTPRequestHandler):
    bodies = None

    def log_message(self, *_: object) -> None:
        return

    def do_POST(self) -> None:
        self.bodies.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0")))))
        payload = json.dumps({"choices": [{"message": {"content": "plain answer"}, "finish_reason": "stop"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _serving_node(name, nid, port, model, slots_total=1):
    return {"id": nid, "node_id": nid, "name": name, "host": "127.0.0.1", "port": port, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": True, "transport": "loopback", "source": "saved", "link_mode": "self", "models": [model], "active_model": model, "slots_total": slots_total, "slots_busy": 0}


class TestCodeModePlannerSdk(unittest.TestCase):
    _ENV_CODE_MODE = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}

    def execute(self, code, **kwargs):
        with mock.patch.dict(os.environ, self._ENV_CODE_MODE, clear=False):
            report = cm.execute_code(code, timeout_s=kwargs.pop("timeout_s", 25), **kwargs)
        json.dumps(report, allow_nan=False)
        return report

    @unittest.skipUnless(sys.platform == "linux", "seccomp-BPF worker sandbox is Linux only")
    def test_real_seccomp_worker_calls_all_six_planners(self):
        import drafter_catalog
        target = drafter_catalog.CATALOG_ENTRIES[0].target_model
        code = (
            f"tiers={json.dumps(TIERS)}\npeers={json.dumps(PEERS)}\nmodel={json.dumps(MODEL)}\n"
            f"nodes={json.dumps(COMPUTE_NODES)}\nrequest={json.dumps(REQUEST)}\n"
            "msgs=[{'role':'system','content':'STABLE PREFIX'},{'role':'user','content':'x'*5000},"
            "{'role':'tool','content':'T'*3000},{'role':'tool','content':'T'*3000},{'role':'assistant','content':'ok'},{'role':'user','content':'hello'}]\n"
            "c=sr.compact_context(msgs,budget_tokens=512,keep_recent=2)\n"
            "r=sr.cascade_route('fix the failing unit test',tiers,confidence=0.9,task_class='code')\n"
            "s=sr.cascade_route('fix the failing unit test',tiers)\n"
            "l=sr.cascade_route('fix the failing unit test',tiers,confidence=0.1,thresholds={'code':0.95})\n"
            "d=sr.disagg_plan(nodes,request)\nco=sr.disagg_plan(nodes[:1],request,transfer_kv_dtype='f16')\n"
            "p=sr.mesh_parallel_plan(peers,model,strategy='auto')\nt=sr.mesh_parallel_plan(peers,model,strategy='tensor')\n"
            f"cat=sr.drafter_catalog('draft-mtp')\nfit=sr.drafter_catalog(None,target_model={json.dumps(target)},task_class='code')\n"
            "k=sr.kloop_plan(task_class='code',prompt_tokens=2048,has_code_or_math=True)\n"
            "e=sr.kloop_plan(task_class='chat',prompt_tokens=64,has_code_or_math=False)\n"
            "print(c['compaction']['dedup_count'],r['tier'],s['escalated'],l['tier'],d['mode'],co['mode'],p['mode'],t['mode'],cat['count'],bool(fit['best_fit']),k['plan_name'],e['plan_name'])\n"
            "import json\njson.dumps([c,r,d,p,cat,k],allow_nan=False)\n"
        )
        rep = self.execute(code)
        self.assertTrue(rep["seccomp"] and rep["error"] is None, rep)
        out = rep["stdout"].split()
        self.assertEqual((out[:8], int(out[8]) >= 1, out[9:]), (["1", "small", "False", "large", "disaggregated", "colocated", "local", "tensor"], True, ["True", "hard", "easy"]))

    def test_manifest_validation_redaction_and_isolation(self):
        m = cm.get_sdk_manifest()
        for cap in NEW_CAPABILITIES:
            self.assertTrue(cap in m["capabilities"] and f"sr.{cap}(" in m["sdk_spec"])
        self.assertEqual(set(m["capabilities"]), set(cm.build_default_host_handlers(allow_mcp=True)) | {"chat", "systemone"})
        self.assertEqual(set(m["capabilities"]), set(cm.build_default_host_handlers(allow_mcp=True, allow_chat=True)))
        self.assertTrue(any(r["id"] == "fleet" for r in m["recipes"]))

        bad_calls = [
            "sr.compact_context([], 4096)", "sr.compact_context([{'role': 'user', 'content': 'x'}], 0)",
            "sr.compact_context([{'role': 'user', 'content': 'x'}], 4096, keep_recent=-1)",
            "sr.compact_context([{'role': 'user', 'content': 'x', 'bogus': 1}], 4096)",
            "sr.compact_context([{'role': 'user', 'content': {'nested': 'dict'}}], 4096)",
            "sr.cascade_route('hi', [])", f"sr.cascade_route('', {json.dumps(TIERS)})",
            f"sr.cascade_route('hi', {json.dumps(TIERS)}, confidence=1.5)",
            f"sr.cascade_route('hi', {json.dumps(TIERS)}, confidence=10**400)",
            f"sr.cascade_route('hi', {json.dumps(TIERS)}, confidence=True)",
            "sr.cascade_route('hi', [{'name': 'a', 'model': 'm'}])",
            f"sr.cascade_route('hi', {json.dumps(TIERS)}, thresholds=[])",
            f"sr.disagg_plan([], {json.dumps(REQUEST)})", f"sr.disagg_plan([{{'node_id': 'a'}}], {json.dumps(REQUEST)})",
            f"sr.disagg_plan({json.dumps(COMPUTE_NODES)}, {{'prompt_tokens': 1}})",
            f"sr.disagg_plan({json.dumps(COMPUTE_NODES)}, {json.dumps(REQUEST)}, transfer_kv_dtype='zzz')",
            f"sr.mesh_parallel_plan([], {json.dumps(MODEL)})", f"sr.mesh_parallel_plan({json.dumps(PEERS)}, {{'n_layers': 1}})",
            f"sr.mesh_parallel_plan({json.dumps(PEERS)}, {json.dumps(MODEL)}, strategy='bogus')",
            "sr.drafter_catalog('nope')", "sr.kloop_plan(task_class='nope')", "sr.kloop_plan(prompt_tokens=-1)", "sr.kloop_plan(has_code_or_math=1)",
        ]
        for call in bad_calls:
            rep = self.execute(call)
            self.assertTrue(not rep["ok"] and rep["error"] and rep["error"].startswith("RuntimeError: ") and "429" not in rep["error"], (call, rep))

        msgs = [{"role": "system", "content": "STABLE PREFIX\nline two"}, {"role": "user", "content": "x" * 5000}, {"role": "user", "content": [{"type": "text", "text": "part", "token": "sk-secret", "control_token": "ct"}]}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "tail"}]
        rc = self.execute(f"import json\nr=sr.compact_context({json.dumps(msgs)},budget_tokens=300,keep_recent=2)\nd=json.dumps(r)\nprint(r['messages'][0]['content']=={'STABLE PREFIX' + chr(10) + 'line two'!r},r['compaction']['prefix_preserved'],r['compaction']['within_budget'],'sk-secret' in d,'\"token\":' in d or '\"control_token\":' in d,r['messages'][-1]['content'])\n")
        self.assertTrue(rc["error"] is None and rc["stdout"].strip() == "True True True False False tail", rc)

        smsgs = [{"role": "system", "content": "STABLE PREFIX"}, {"role": "user", "content": "key=sk-1234567890abcdef auth=Bearer eyJhbGciOi.payload.sig disk-1234567890"}, {"role": "assistant", "content": "ok"}]
        stiers = [{"name": "tier-sk-1234567890abcdef", "model": "model-Bearer tok_abc.def", "cost_per_tok": 1.0, "max_ctx": 4096}]
        rr = self.execute(f"import json\nc=sr.compact_context({json.dumps(smsgs)},budget_tokens=512,keep_recent=2)\nr=sr.cascade_route('hi',{json.dumps(stiers)})\ndc,dr=json.dumps(c),json.dumps(r)\nprint('sk-1234567890abcdef' in dc,'eyJhbGciOi' in dc,'disk-1234567890' in dc,'sk-1234567890abcdef' in dr,'tok_abc.def' in dr,'[REDACTED]' in dc,'[REDACTED]' in dr)\n")
        self.assertTrue(rr["error"] is None and rr["stdout"].strip() == "False False True False False True True", rr)
        red = cm._strip_secrets({"msg": "use bearer abc.def_123 and sk-ABCDEFGH1234, task-1234567890"})
        self.assertTrue("abc.def_123" not in red["msg"] and "sk-ABCDEFGH1234" not in red["msg"] and "task-1234567890" in red["msg"])

        for snip in ("open('/etc/passwd').read()", "sr.compact_context([{'role': 'user', 'content': open('/etc/passwd').read()}], 4096)", "import drafter_catalog", "getattr(sr, 'help')"):
            rep = self.execute(snip)
            self.assertTrue(not rep["ok"] and "restricted" in rep["error"], (snip, rep))


class TestUnifiedChatAutoCompaction(unittest.TestCase):
    def _server(self):
        bodies = []
        srv = _ts.EphemeralHTTPTestServer(type("_RecordingChat", (_RecordingChatHandler,), {"bodies": bodies}))
        srv.__enter__()
        self.addCleanup(srv.__exit__, None, None, None)
        return srv.base_url, bodies

    def test_unified_turn_and_env_budgets(self):
        url, bodies = self._server()
        hist = [{"role": "user", "content": "u" * 3000}, {"role": "assistant", "content": "a" * 3000}, {"role": "user", "content": "u" * 3000}, {"role": "assistant", "content": "recent a"}, {"role": "user", "content": "recent b"}, {"role": "assistant", "content": "recent c"}]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(cm._CONTEXT_BUDGET_ENV, None)
            res = cm.run_unified_chat_turn("final question", history=hist, system="STABLE SYSTEM PREFIX", server_url=url, auto_code=False, context_budget_tokens=256)
        sent = bodies[0]["messages"]
        self.assertTrue(res["ok"] and res["answer"] == "plain answer" and len(bodies) == 1 and sent[0] == {"role": "system", "content": "STABLE SYSTEM PREFIX"} and len(sent) == 6 and "compacted 3 turns" in sent[1]["content"] and _total_chars(sent) <= 256 * cm._CHARS_PER_TOKEN and res["steps"] == [])
        self.assertEqual(sent[-4:], [{"role": "assistant", "content": "recent a"}, {"role": "user", "content": "recent b"}, {"role": "assistant", "content": "recent c"}, {"role": "user", "content": "final question"}])
        meta = res["compaction"]
        self.assertTrue(meta["budget_tokens"] == 256 and meta["max_chars"] == 256 * cm._CHARS_PER_TOKEN and meta["prefix_preserved"] and meta["within_budget"] and meta["folded_turns"] == 3 and meta["before_chars"] > meta["after_chars"] and _total_chars(sent) == meta["after_chars"])
        json.dumps(res, allow_nan=False)

        h2 = [{"role": "user", "content": "u" * 6000}, {"role": "assistant", "content": "a" * 6000}]
        with mock.patch.dict(os.environ, {cm._CONTEXT_BUDGET_ENV: "256"}):
            re_ = cm.run_unified_chat_turn("q", history=h2, server_url=url, auto_code=False)
        self.assertTrue(re_["ok"] and re_["compaction"] and re_["compaction"]["budget_tokens"] == 256)
        for bad_env in ("not-a-number", "255", str(10**400)):
            with mock.patch.dict(os.environ, {cm._CONTEXT_BUDGET_ENV: bad_env}), self.assertRaises(ValueError):
                cm.run_unified_chat_turn("q", history=h2, server_url=url, auto_code=False)
        for bad in (255, 0, -1, 1_000_001, 10**400, 1.5, True, "4096"):
            with self.assertRaises(ValueError):
                cm.run_unified_chat_turn("q", history=h2, server_url=url, auto_code=False, context_budget_tokens=bad)
        self.assertEqual(len(bodies), 2)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(cm._CONTEXT_BUDGET_ENV, None)
            rv = cm.run_unified_chat_turn("q", history=h2, server_url=url, auto_code=False)
        self.assertTrue(rv["ok"] and rv["compaction"] is None and _total_chars(bodies[2]["messages"]) == 12001)

    def test_agent_loop_compaction_keeps_local_history_growing(self):
        completion = mock.Mock(side_effect=["```python\nprint('x' * 5000)\n```", "```python\nprint('y' * 5000)\n```", "```python\nprint('z' * 5000)\n```", "The answer is 42."])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(cm._CONTEXT_BUDGET_ENV, None)
            res = cm.run_agent_loop("compute", server_url="mock", completion_fn=completion, max_turns=4, context_budget_tokens=256)
        self.assertTrue(res["ok"] and res["answer"] == "The answer is 42." and len(res["turns"]) == 4 and len(completion.call_args_list) == 4)
        sys_p = completion.call_args_list[0].args[0][0]["content"]
        self.assertIn(cm.CODE_MODE_SDK_SPEC, sys_p)
        for idx, call in enumerate(completion.call_args_list):
            sent, tc = call.args[0], res["turns"][idx]["compaction"]
            self.assertTrue(sent[0]["content"] == sys_p and _total_chars(sent) == tc["after_chars"] and tc["after_chars"] <= tc["before_chars"] and tc["prefix_preserved"])
        before = [t["compaction"]["before_chars"] for t in res["turns"]]
        self.assertTrue(res["turns"][0]["compaction"]["folded_turns"] == 0 and res["turns"][-1]["compaction"]["folded_turns"] > 0 and res["turns"][-1]["compaction"]["saved_chars"] > 0 and before == sorted(before) and before[0] < before[-1] and res["compaction"] == res["turns"][-1]["compaction"])
        json.dumps(res, allow_nan=False)


class TestRouterCascadeLive(unittest.TestCase):
    def _tiers_file(self, td, tiers=None):
        p = Path(td).resolve() / "tiers.json"
        p.write_text(json.dumps(TIERS if tiers is None else tiers), encoding="utf-8")
        return p

    def _start_router(self, cascade_config_path=None):
        import threading
        router = mesh_router.MeshRouter(cascade_config_path=cascade_config_path)
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=None)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def _start_up(self, reply, finish_reason="stop"):
        seen = []
        srv = _ts.EphemeralHTTPTestServer(type("_WiringUpstream", (_UpstreamHandler,), {"reply": reply, "finish_reason": finish_reason, "seen": seen}))
        srv.__enter__()
        self.addCleanup(srv.__exit__, None, None, None)
        return srv, seen

    def _post(self, srv, path, body, headers=None):
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        payload = body if isinstance(body, (str, bytes)) else json.dumps(body)
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        conn.request("POST", path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw, rh = resp.read(), dict(resp.getheaders())
        conn.close()
        return resp.status, rh, raw

    def test_cascade_plan_endpoint_guards_and_unconfigured(self):
        with tempfile.TemporaryDirectory() as td:
            srv = self._start_router(self._tiers_file(td))
            st, hdrs, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "explain the mesh", "confidence": 0.9})
            pl = _loads_strict(raw)
            self.assertTrue(st == 200 and "application/json" in hdrs.get("Content-Type", "") and (pl["tier"], pl["model"], pl["escalated"], pl["tiers_source"], pl["schema"]) == ("small", "small-q4", False, "config", "sandrune.cascade_router_sv09.v1"))
            self.assertAlmostEqual(pl["cost_saved_ratio"], 1.0 - 1.0 / 6.0)
            self.assertEqual(pl["prompt_tokens"], mesh_router.estimate_prompt_tokens("explain the mesh"))
            st, _, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "explain", "confidence": 0.1})
            self.assertEqual((st, (_loads_strict(raw)["tier"], _loads_strict(raw)["escalated"], _loads_strict(raw)["cost_saved_ratio"])), (200, ("large", True, 0.0)))
            st, _, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "explain", "prompt_tokens": 8192, "tiers": TIERS[:1] + [{"name": "xl", "model": "xl-q8", "cost_per_tok": 12.0, "max_ctx": 65536}]})
            self.assertEqual((st, (_loads_strict(raw)["tiers_source"], _loads_strict(raw)["tier"], _loads_strict(raw)["prompt_tokens"])), (200, ("request", "xl", 8192)))
            st, _, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "x", "confidence": 0.5, "thresholds": {"default": 0.9}})
            self.assertTrue(st == 200 and _loads_strict(raw)["escalated"])

            bad_bodies = [{}, {"prompt": ""}, {"prompt": "x", "bogus": 1}, {"prompt": "x", "prompt_tokens": -1}, {"prompt": "x", "prompt_tokens": True}, {"prompt": "x", "confidence": 1.5}, {"prompt": "x", "confidence": float("nan")}, {"prompt": "x", "confidence": "0.5"}, {"prompt": "x", "tiers": []}, {"prompt": "x", "tiers": [{"name": "a"}]}, {"prompt": "x", "tiers": [{"name": "a", "model": "m", "cost_per_tok": -1, "max_ctx": 10}]}, {"prompt": "x", "tiers": [{"name": "a", "model": "m", "cost_per_tok": 1, "max_ctx": 0}]}, {"prompt": "x", "task_class": ""}, {"prompt": "x", "thresholds": []}, {"prompt": "x", "prompt_tokens": 10**9 + 1}, {"prompt": "x", "prompt_tokens": 99999}, {"prompt": "x", "tiers": [{"name": "a", "model": "m", "cost_per_tok": 1, "max_ctx": 100, "extra": 1}]}, {"prompt": "x", "tiers": [{"name": "a", "model": "m", "cost_per_tok": 1, "max_ctx": 10_000_001}]}, b'{"prompt": "x", "confidence": NaN}', b'{"prompt": "x", "confidence": ' + str(10**400).encode("ascii") + b"}", b'{"prompt": "a", "prompt": "b"}', b"[1, 2]"]
            for body in bad_bodies:
                st, _, raw = self._post(srv, "/v1/cascade/plan", body)
                self.assertTrue(st == 400 and "error" in _loads_strict(raw) and st != 429, body)
            with self.assertRaises(ValueError):
                srv.router._cascade_begin("cascade", [{"role": "user", "content": "x"}], confidence=10**400)
            self.assertEqual(_ts.http_json(srv.server_port, "/v1/cascade/plan")[0], 404)
            port = srv.server_port
            for hdrs, es, ee in (({"Host": f"rebind.example:{port}"}, 403, "forbidden_host"), ({"Host": f"127.0.0.1:{port + 1}"}, 403, "forbidden_host"), ({"Origin": "http://evil.example"}, 403, "forbidden_origin"), ({"Origin": "null"}, 403, "forbidden_origin"), ({"Sec-Fetch-Site": "cross-site"}, 403, "forbidden_cross_site"), ({"Content-Type": "text/plain"}, 415, "unsupported_media_type")):
                st, _, raw = self._post(srv, "/v1/cascade/plan", {"prompt": "x"}, hdrs)
                self.assertEqual((st, _loads_strict(raw)["error"]), (es, ee), hdrs)
            self.assertEqual(self._post(srv, "/v1/cascade/plan", {"prompt": "x"}, {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"})[0], 200)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SANDRUNE_CASCADE_CONFIG", None)
            su = self._start_router()
        self.assertTrue(su.router.cascade_tiers is None and not su.router.control_state()["cascade"]["configured"])
        self.assertTrue(self._post(su, "/v1/cascade/plan", {"prompt": "x"})[0] == 400)
        self.assertEqual(_loads_strict(self._post(su, "/v1/cascade/plan", {"prompt": "x", "tiers": TIERS})[2])["tiers_source"], "request")
        st503, _, raw503 = self._post(su, "/v1/chat/completions", {"model": "cascade", "messages": [{"role": "user", "content": "hi"}]})
        self.assertTrue(st503 == 503 and "cascade" in _loads_strict(raw503)["error"])

    def test_cascade_config_loading_and_rejections(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td).resolve()
            good = self._tiers_file(td)
            r = mesh_router.MeshRouter(cascade_config_path=good)
            self.addCleanup(r.close)
            self.assertEqual(([t.name for t in r.cascade_tiers], r.cascade_config_path, r.control_state()["cascade"]["configured"], r.control_state()["cascade"]["tiers"]), (["small", "large"], good, True, ["small", "large"]))
            with mock.patch.dict(os.environ, {"SANDRUNE_CASCADE_CONFIG": str(good)}):
                er = mesh_router.MeshRouter()
                self.addCleanup(er.close)
                self.assertEqual([t.name for t in er.cascade_tiers], ["small", "large"])
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SANDRUNE_CASCADE_CONFIG", None)
                self.assertIsNone(mesh_router.MeshRouter().cascade_tiers)
            rd = td / "real_cfg"
            rd.mkdir()
            ng = self._tiers_file(rd)
            sd = td / "sym_cfg"
            sd.symlink_to(rd)
            files = {"oversized": (" " * (mesh_router._CASCADE_CONFIG_MAX_BYTES + 1)), "dup_key": '[{"name": "s", "name": "t", "model": "m", "cost_per_tok": 1, "max_ctx": 8}]', "extra_key": json.dumps([dict(TIERS[0], extra=1)]), "huge_ctx": json.dumps([dict(TIERS[0], max_ctx=10_000_001)]), "corrupt": "{not json", "shape": json.dumps({"name": "small"}), "nan": '[{"name": "s", "model": "m", "cost_per_tok": NaN, "max_ctx": 8}]', "dup": json.dumps([TIERS[0], TIERS[0]])}
            paths = [("missing", td / "nope.json"), ("directory", rd), ("symlink_ancestor", sd / ng.name)]
            for k, txt in files.items():
                p = td / f"{k}.json"
                p.write_text(txt, encoding="utf-8")
                paths.append((k, p))
            lnk = td / "link.json"
            lnk.symlink_to(good)
            paths.append(("symlink", lnk))
            if hasattr(os, "mkfifo"):
                fifo = td / "tiers.fifo"
                os.mkfifo(fifo)
                paths.append(("fifo", fifo))
            for lbl, path in paths:
                with self.subTest(case=lbl), self.assertRaises(ValueError):
                    mesh_router.MeshRouter(cascade_config_path=path)
            with self.assertRaises(ValueError):
                mesh_router.MeshRouter(cascade_config_path=42)
            with mock.patch.dict(os.environ, {"SANDRUNE_CASCADE_CONFIG": str(td / "corrupt.json")}), self.assertRaises(ValueError):
                mesh_router.MeshRouter()

    def test_chat_cascade_routing_escalation_and_cache_scoring(self):
        with tempfile.TemporaryDirectory() as td:
            srv = self._start_router(self._tiers_file(td))
            s_bad, seen_bad = self._start_up("I'm sorry, I cannot help with that.")
            s_ok, seen_ok = self._start_up("cheap but complete answer")
            s_emp, seen_emp = self._start_up("", finish_reason="length")
            s_sib, seen_sib = self._start_up("sibling small should never be called")
            large, seen_l = self._start_up("full answer from the large tier")
            def topo(sp, extra=()):
                return {"nodes": [_serving_node("Small", "peer-aaaaaaaaaaaa", sp, "small-q4", 2), *extra, _serving_node("Large", "peer-bbbbbbbbbbbb", large.port, "large-q4")], "counts": {}, "tailscale": {"available": False}}
            body = {"model": "cascade", "messages": [{"role": "user", "content": "explain the mesh"}]}
            with mock.patch.object(srv, "get_topology", return_value=topo(s_bad.port)):
                st, h, raw = self._post(srv, "/v1/chat/completions", body)
                pl = _loads_strict(raw)
                self.assertEqual((st, pl["model"], pl["choices"][0]["message"]["content"], h["X-Sandrune-Cascade"], h["X-Sandrune-Escalated"], h["X-Sandrune-Node"], seen_bad + seen_l), (200, "large-q4", "full answer from the large tier", "large", "true", "Large", ["small-q4", "large-q4"]))
                conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
                conn.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}), {"Content-Type": "application/json"})
                resp = conn.getresponse()
                sse = resp.read().decode("utf-8")
                conn.close()
                self.assertTrue(resp.status == 200 and "text/event-stream" in resp.getheader("Content-Type", "") and "I'm sorry" not in sse and "full answer from the large tier" in sse and "data: [DONE]" in sse)
            with mock.patch.object(srv, "get_topology", return_value=topo(s_ok.port)):
                st, h, raw = self._post(srv, "/v1/chat/completions", body)
                self.assertEqual((st, _loads_strict(raw)["model"], h["X-Sandrune-Cascade"], h["X-Sandrune-Escalated"]), (200, "small-q4", "small", "false"))
                seen_l.clear()
                self.assertEqual(self._post(srv, "/v1/chat/completions", body, {"X-Mesh-Escalate": "1"})[1]["X-Sandrune-Cascade"], "large")
                self.assertEqual(seen_l, ["large-q4"])
                self.assertEqual(self._post(srv, "/v1/chat/completions", body, {"X-Mesh-Confidence": "0.2"})[1]["X-Sandrune-Escalated"], "true")
                self.assertEqual(self._post(srv, "/v1/chat/completions", body, {"X-Mesh-Confidence": "abc"})[0], 400)
                self.assertEqual(self._post(srv, "/v1/chat/completions", body, {"X-Mesh-Escalate": "maybe"})[0], 400)
                self.assertEqual(self._post(srv, "/v1/chat/completions", {"model": "auto", "messages": body["messages"]})[1]["X-Sandrune-Cascade"], "small")
                seen_l.clear()
                st, h, _ = self._post(srv, "/v1/chat/completions", {"model": "large-q4", "messages": body["messages"]})
                self.assertTrue(st == 200 and "X-Sandrune-Cascade" not in h and seen_l == ["large-q4"])
            with mock.patch.object(srv, "get_topology", return_value=topo(s_emp.port)):
                st, h, _ = self._post(srv, "/v1/chat/completions", body)
                self.assertTrue(st == 200 and h["X-Sandrune-Escalated"] == "true" and seen_emp == ["small-q4"])
            with mock.patch.object(srv, "get_topology", return_value=topo(s_bad.port, [_serving_node("Small2", "peer-222222222222", s_sib.port, "small-q4", 1)])):
                st, h, _ = self._post(srv, "/v1/chat/completions", body)
                self.assertTrue(st == 200 and h["X-Sandrune-Node"] == "Large" and "X-Sandrune-Failover" not in h and seen_sib == [])
            summary = srv.router.hub.cascade_summary()
            self.assertTrue(summary["calls"] >= 5 and summary["escalations"] >= 3 and summary["avg_cost_saved_ratio"] > 0.0)
            cascades = [c["cascade"] for c in srv.router.hub.recent_calls if "cascade" in c]
            self.assertTrue(cascades and all(set(rec) <= {"tier", "model", "escalated", "cost_saved_ratio", "reason", "attempts"} for rec in cascades))
            pub = srv.router.hub.subscribe()
            with mock.patch.object(srv, "get_topology", return_value=topo(s_ok.port)):
                self._post(srv, "/v1/chat/completions", body)
            evs = [pub.get_nowait()[0] for _ in range(pub.qsize())]
            srv.router.hub.unsubscribe(pub)
            self.assertTrue("cascade" in evs and "call_done" in evs)

            solo = self._start_router(self._tiers_file(td))
            with mock.patch.object(solo, "get_topology", return_value={"nodes": [_serving_node("Small", "peer-aaaaaaaaaaaa", s_bad.port, "small-q4")], "counts": {}, "tailscale": {"available": False}}):
                st, h, _ = self._post(solo, "/v1/chat/completions", body)
                self.assertTrue(st == 200 and h["X-Sandrune-Escalated"] == "false" and solo.router.hub.recent_calls[0]["cascade"]["reason"] == "escalation_unavailable")

        router, base = mesh_router.MeshRouter(), mesh_router.MeshRouter()
        self.addCleanup(router.close)
        self.addCleanup(base.close)
        node = {"id": "peer-aaaaaaaaaaaa", "name": "A", "host": "127.0.0.1", "port": 1, "role": "serving", "status": "online", "online": True, "is_local": True}
        bs = base.score_candidate(node)
        for _ in range(mesh_router.PREFIX_REUSE_MIN_SAMPLES - 1):
            router.record_success("peer-aaaaaaaaaaaa", prefix_hash="p", model="m", prefix_hit=True)
        self.assertEqual(router.score_candidate(node), bs)
        router.record_success("peer-aaaaaaaaaaaa", prefix_hash="p", model="m", prefix_hit=True)
        self.assertTrue(router.score_candidate(node) > bs and router.prefix_cache_state()["per_node"]["peer-aaaaaaaaaaaa"] == {"hits": 3, "routes": 3})
        router.record_failure("peer-aaaaaaaaaaaa", "boom")
        self.assertIsNone(router.score_candidate(node))
        router.record_success("peer-aaaaaaaaaaaa", prefix_hash="p", model="m", prefix_hit=True)
        self.assertIsNotNone(router.score_candidate(node))
        with self.assertRaises(ValueError):
            router.record_success("peer-aaaaaaaaaaaa", prefix_hash="p", model="m", prefix_hit="yes")
        pr = mesh_router.MeshRouter()
        self.addCleanup(pr.close)
        for _ in range(mesh_router.HOT_PREFIX_MIN_HITS):
            pr.record_success("peer-aaaaaaaaaaaa", prefix_hash="hot", model="x")
        for i in range(mesh_router.PREFIX_CACHE_MAX + 20):
            pr.record_success("peer-bbbbbbbbbbbb", prefix_hash=f"cold{i}", model="x")
        st_c = pr.prefix_cache_state()
        self.assertTrue(st_c["entries"] == st_c["max_entries"] == pr.control_state()["prefix_cache"]["entries"] == mesh_router.PREFIX_CACHE_MAX and st_c["hot_entries"] >= 1 and pr.lookup_prefix_node("hot", "x") == "peer-aaaaaaaaaaaa" and pr.lookup_prefix_node("cold0", "x") is None)
        with mock.patch.object(mesh_router.time, "monotonic", return_value=mesh_router.time.monotonic() + mesh_router.PREFIX_CACHE_TTL_S + 1):
            self.assertIsNone(pr.lookup_prefix_node("hot", "x"))
        self.assertNotIn(("hot", "x"), pr._prefix_key_hits)


if __name__ == "__main__":
    unittest.main()
