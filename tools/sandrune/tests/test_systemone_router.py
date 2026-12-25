#!/usr/bin/env python3
"""Unit and loopback HTTP E2E tests for zero-token POST /v1/systemone routing and sr.systemone."""
from __future__ import annotations

import http.client
import http.server
import json
import os
import threading
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune import code_mode, mesh_router


class _MockHandler(http.server.BaseHTTPRequestHandler):
    status_code = 200
    response_obj: dict = {}
    calls: list[tuple[str, dict]] = []

    def log_message(self, _fmt: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
        type(self).calls.append((self.path, json.loads(raw.decode("utf-8")) if raw else {}))
        payload = json.dumps(type(self).response_obj).encode("utf-8")
        self.send_response(type(self).status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _node(nid: str, port: int, model: str = "lfm3-d1-2b", *, decisions: bool = True, local: bool = True, host: str = "127.0.0.1", latency: float = 1.0, slots: int = 4) -> dict:
    n: dict = {"id": nid, "node_id": nid, "name": nid, "host": host, "port": port, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": local, "transport": "loopback" if local else "tailnet", "source": "local" if local else "saved", "link_mode": "self" if local else "direct", "active_model": model, "models": [model], "slots_total": slots, "slots_busy": 0, "latency_ms": latency}
    if decisions:
        n["output_modalities"] = ["decisions"]
    return n


def _peer(tc: unittest.TestCase, status: int, obj: dict):
    cls = type("_Bound", (_MockHandler,), {"status_code": status, "response_obj": obj, "calls": []})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    tc.addCleanup(srv.server_close)
    tc.addCleanup(srv.shutdown)
    return srv, cls


class TestSystemOneRouter(unittest.TestCase):
    def test_helpers_cache_key_and_validation(self) -> None:
        self.assertTrue(mesh_router.is_result_cacheable("/v1/systemone", {"state": "ok", "questions": {}}))
        self.assertFalse(mesh_router.is_result_cacheable("/v1/systemone", {"state": "ok", "stream": True}))
        base = {"model": "lfm3-d1-2b", "state": {"text": "alpha"}, "questions": {"q": {"type": "noul"}}, "files": [{"id": "f1"}], "images": [{"url": "data:image/png;base64,AA=="}], "audio": [{"data": "AAAA"}]}
        k0 = mesh_router.compute_result_cache_key("/v1/systemone", base)
        for field, alt in (("state", {"text": "beta"}), ("questions", {"q": {"type": "score"}}), ("files", [{"id": "f2"}]), ("images", [{"url": "data:image/png;base64,BB=="}]), ("audio", [{"data": "BBBB"}])):
            self.assertNotEqual(k0, mesh_router.compute_result_cache_key("/v1/systemone", {**base, field: alt}), f"field={field}")
        cb = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0}
        self.assertEqual(mesh_router.compute_result_cache_key("/v1/chat/completions", cb), mesh_router.compute_result_cache_key("/v1/chat/completions", {**cb, "state": "ignored", "images": ["x"]}))
        self.assertTrue(mesh_router._validate_systemone_body({"state": None, "questions": {"a": {"type": "choice", "criteria": {"x": None, "y": None}}, "b": {"type": "noul"}, "c": {"type": "score"}}})[0])
        for bad in ("nope", {"questions": {"a": {"type": "noul"}}}, {"state": "s", "questions": {}}, {"state": "s", "questions": {"a": {"type": "text"}}}, {"state": "s", "questions": {f"q{i}": {"type": "noul"} for i in range(65)}}):
            self.assertFalse(mesh_router._validate_systemone_body(bad)[0])

    def test_failover_token_guard_http_and_code_mode(self) -> None:
        s404, h404 = _peer(self, 404, {"error": "not_found"})
        sok, hok = _peer(self, 200, {"model": "lfm3-d1-2b", "answers": {"ok": {"type": "noul", "noul": 0.99}}, "usage": {"input_tokens": 11, "output_tokens": 0}})
        sbad, _ = _peer(self, 200, {"model": "lfm3-d1-2b", "answers": {"ok": {"type": "noul", "noul": 0.5}}, "usage": {"input_tokens": 5, "output_tokens": 3}})
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        text_n = _node("peer-text", s404.server_port, "qwen4-35b-a3b", decisions=False, latency=1.0)
        d1_old = _node("peer-d1-old", s404.server_port, "lfm3-d1-2b", latency=2.0)
        d1_ok = _node("peer-d1-ok", sok.server_port, "lfm3-d1-omni-600m", latency=50.0)
        body = {"state": "hello", "questions": {"ok": {"type": "noul"}}}
        res = router.systemone_routed(nodes=[text_n, d1_old, d1_ok], body=body)
        self.assertEqual((res["ok"], res["node_id"], res["failover"], len(h404.calls), len(hok.calls)), (True, "peer-d1-ok", "peer-d1-old->peer-d1-ok", 1, 1))
        with self.assertRaises(RuntimeError):
            router.systemone_routed(nodes=[text_n], body=body)
        with self.assertRaises(RuntimeError):
            router.systemone_routed(nodes=[_node("peer-d1-bad", sbad.server_port, slots=2)], body={"state": "s", "questions": {"ok": {"type": "noul"}}})

        sd1, hd1 = _peer(self, 200, {"model": "lfm3-d1-2b", "answers": {"t": {"type": "choice", "choice": "pass", "confidence": 0.99, "probabilities": {"pass": 0.99, "fail": 0.01}}}, "usage": {"input_tokens": 18, "output_tokens": 0}})
        s400, _ = _peer(self, 400, {"error": {"message": "instructions required"}})
        holder = {"nodes": [_node("peer-text", 46810, "cascade-3-30b-a3b", decisions=False, local=False, host="100.64.0.12", slots=1)]}
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_RESULT_CACHE": "1", "SANDRUNE_ROUTER_RESULT_CACHE_MAX": "16"}):
            hsrv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=None)
            threading.Thread(target=hsrv.serve_forever, daemon=True).start()
            self.addCleanup(hsrv.server_close)
            self.addCleanup(hsrv.shutdown)
            with mock.patch.object(hsrv, "get_topology", side_effect=lambda *a, **kw: {"nodes": list(holder["nodes"])}):
                def _post(obj: dict):
                    conn = http.client.HTTPConnection("127.0.0.1", hsrv.server_port, timeout=5)
                    conn.request("POST", "/v1/systemone", body=json.dumps(obj).encode("utf-8"), headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    out = (resp.status, dict(resp.getheaders()), json.loads(resp.read().decode("utf-8")))
                    conn.close()
                    return out

                st0, _, e0 = _post({"state": "x", "questions": {}})
                self.assertTrue(st0 == 400 and "error" in e0)
                good = {"state": "log ok", "questions": {"t": {"type": "choice", "criteria": {"pass": None, "fail": None}}}}
                self.assertEqual(_post(good)[0], 503)
                holder["nodes"].append(_node("peer-d1", sd1.server_port, slots=2))
                s1, h1, d1 = _post(good)
                s2, h2, d2 = _post(good)
                self.assertEqual((s1, h1.get("X-Sandrune-Result-Cache"), h1.get("X-Sandrune-Node"), d1["usage"]["output_tokens"], s2, h2.get("X-Sandrune-Result-Cache"), d1, len(hd1.calls)), (200, "MISS", "peer-d1", 0, 200, "HIT", d2, 1))
                holder["nodes"] = [_node("peer-d1-400", s400.server_port, slots=2)]
                su, hu, du = _post({"state": "different state", "questions": {"t": {"type": "noul"}}})
                self.assertTrue(su == 400 and hu.get("X-Sandrune-Node") == "peer-d1-400" and "error" in du)

        sm, hm = _peer(self, 200, {"model": "lfm3-d1-2b", "answers": {"safe": {"type": "noul", "noul": 0.91}}, "usage": {"input_tokens": 9, "output_tokens": 0}})
        sl, hl = _peer(self, 200, {"model": "lfm3-d1-2b", "answers": {"safe": {"type": "noul", "noul": 0.95}}, "usage": {"input_tokens": 9, "output_tokens": 0}})
        self.assertNotIn("systemone", code_mode.build_default_host_handlers(allow_chat=False))
        h_on = code_mode.build_default_host_handlers(server_url=f"http://127.0.0.1:{sl.server_port}", allow_chat=True)
        self.assertIn("systemone", h_on)
        env_p = {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"} if os.uname().sysname != "Linux" else {}
        mm = code_mode._mesh_module()
        self.assertIsNotNone(mm)
        with mock.patch.dict(os.environ, env_p):
            with mock.patch.object(mm, "discover_mesh_topology", return_value={"nodes": [_node("peer-d1-mesh", sm.server_port, slots=2)]}):
                rm = code_mode.execute_code('out = sr.systemone("clean screen", {"safe": {"type": "noul"}})\nprint(out["answers"]["safe"]["noul"])', host_handlers=h_on, allow_chat=True)
            self.assertTrue(rm["ok"] and rm["stdout"].strip() == "0.91" and len(hm.calls) == 1 and len(hl.calls) == 0, rm)
            with mock.patch.object(mm, "discover_mesh_topology", return_value={"nodes": []}):
                rf = code_mode.execute_code('out = sr.systemone("clean screen", {"safe": {"type": "noul"}})\nprint(out["answers"]["safe"]["noul"])', host_handlers=h_on, allow_chat=True)
            self.assertTrue(rf["ok"] and rf["stdout"].strip() == "0.95" and len(hl.calls) == 1, rf)


if __name__ == "__main__":
    unittest.main()
