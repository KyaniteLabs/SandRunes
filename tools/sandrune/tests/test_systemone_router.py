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

from tools.sandrune import code_mode, mesh_router


class _MockSystemOneHandler(http.server.BaseHTTPRequestHandler):
    status_code = 200
    response_obj: dict = {
        "model": "lfm3-d1-2b",
        "answers": {"route": {"type": "choice", "choice": "fast", "confidence": 0.92, "probabilities": {"fast": 0.92, "deep": 0.08}}},
        "usage": {"input_tokens": 24, "output_tokens": 0},
    }
    calls: list[tuple[str, dict]] = []

    def log_message(self, _format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length)
        body = json.loads(raw.decode("utf-8")) if raw else {}
        type(self).calls.append((self.path, body))
        payload = json.dumps(type(self).response_obj).encode("utf-8")
        self.send_response(type(self).status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _start_mock_peer(status_code: int, response_obj: dict):
    handler_cls = type(
        "_BoundMockSystemOneHandler",
        (_MockSystemOneHandler,),
        {"status_code": status_code, "response_obj": response_obj, "calls": []},
    )
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, handler_cls


class TestSystemOneHelpersAndCache(unittest.TestCase):
    def test_is_result_cacheable(self) -> None:
        self.assertTrue(mesh_router.is_result_cacheable("/v1/systemone", {"state": "ok", "questions": {}}))
        self.assertFalse(mesh_router.is_result_cacheable("/v1/systemone", {"state": "ok", "stream": True}))

    def test_cache_key_sensitive_to_systemone_fields(self) -> None:
        base = {
            "model": "lfm3-d1-2b",
            "state": {"text": "alpha"},
            "questions": {"q": {"type": "noul"}},
            "files": [{"id": "f1"}],
            "images": [{"url": "data:image/png;base64,AA=="}],
            "audio": [{"data": "AAAA"}],
        }
        k0 = mesh_router.compute_result_cache_key("/v1/systemone", base)
        for field, alt in (
            ("state", {"text": "beta"}),
            ("questions", {"q": {"type": "score"}}),
            ("files", [{"id": "f2"}]),
            ("images", [{"url": "data:image/png;base64,BB=="}]),
            ("audio", [{"data": "BBBB"}]),
        ):
            mut = dict(base)
            mut[field] = alt
            self.assertNotEqual(k0, mesh_router.compute_result_cache_key("/v1/systemone", mut), f"field={field}")

        # Chat completion key must stay independent of systemone-only keys.
        c_base = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0}
        c_extra = dict(c_base, state="ignored", images=["x"])
        self.assertEqual(
            mesh_router.compute_result_cache_key("/v1/chat/completions", c_base),
            mesh_router.compute_result_cache_key("/v1/chat/completions", c_extra),
        )

    def test_validate_systemone_body(self) -> None:
        ok, _ = mesh_router._validate_systemone_body({
            "state": None,
            "questions": {
                "a": {"type": "choice", "criteria": {"x": None, "y": None}},
                "b": {"type": "noul"},
                "c": {"type": "score"},
            },
        })
        self.assertTrue(ok)
        self.assertFalse(mesh_router._validate_systemone_body("nope")[0])
        self.assertFalse(mesh_router._validate_systemone_body({"questions": {"a": {"type": "noul"}}})[0])
        self.assertFalse(mesh_router._validate_systemone_body({"state": "s", "questions": {}})[0])
        self.assertFalse(mesh_router._validate_systemone_body({"state": "s", "questions": {"a": {"type": "text"}}})[0])
        too_many = {f"q{i}": {"type": "noul"} for i in range(65)}
        self.assertFalse(mesh_router._validate_systemone_body({"state": "s", "questions": too_many})[0])


class TestSystemOneRoutingAndHTTP(unittest.TestCase):
    def test_failover_skips_404_501_and_prioritizes_d1(self) -> None:
        srv_404, h_404 = _start_mock_peer(404, {"error": "not_found"})
        srv_ok, h_ok = _start_mock_peer(200, {
            "model": "lfm3-d1-2b",
            "answers": {"ok": {"type": "noul", "noul": 0.99}},
            "usage": {"input_tokens": 11, "output_tokens": 0},
        })
        self.addCleanup(srv_404.shutdown)
        self.addCleanup(srv_404.server_close)
        self.addCleanup(srv_ok.shutdown)
        self.addCleanup(srv_ok.server_close)

        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        nodes = [
            {
                "id": "peer-text", "node_id": "peer-text", "name": "peer-text",
                "host": "127.0.0.1", "port": srv_404.server_port, "scheme": "http",
                "role": "serving", "status": "online", "online": True, "is_local": True,
                "active_model": "qwen4-35b-a3b", "models": ["qwen4-35b-a3b"],
                "slots_total": 4, "slots_busy": 0, "latency_ms": 1.0,
            },
            {
                "id": "peer-d1-old", "node_id": "peer-d1-old", "name": "peer-d1-old",
                "host": "127.0.0.1", "port": srv_404.server_port, "scheme": "http",
                "role": "serving", "status": "online", "online": True, "is_local": True,
                "active_model": "lfm3-d1-2b", "models": ["lfm3-d1-2b"],
                "output_modalities": ["decisions"],
                "slots_total": 4, "slots_busy": 0, "latency_ms": 2.0,
            },
            {
                "id": "peer-d1-ok", "node_id": "peer-d1-ok", "name": "peer-d1-ok",
                "host": "127.0.0.1", "port": srv_ok.server_port, "scheme": "http",
                "role": "serving", "status": "online", "online": True, "is_local": True,
                "active_model": "lfm3-d1-omni-600m", "models": ["lfm3-d1-omni-600m"],
                "output_modalities": ["decisions"],
                "slots_total": 4, "slots_busy": 0, "latency_ms": 50.0,
            },
        ]
        body = {"state": "hello", "questions": {"ok": {"type": "noul"}}}
        res = router.systemone_routed(nodes=nodes, body=body)
        self.assertTrue(res["ok"])
        self.assertEqual(res["node_id"], "peer-d1-ok")
        self.assertEqual(res["failover"], "peer-d1-old->peer-d1-ok")
        self.assertEqual(len(h_404.calls), 1)
        self.assertEqual(len(h_ok.calls), 1)

        # Text-only nodes alone must fail closed for auto /v1/systemone.
        with self.assertRaises(RuntimeError):
            router.systemone_routed(nodes=[nodes[0]], body=body)

    def test_rejects_nonzero_output_tokens(self) -> None:
        srv_bad, _ = _start_mock_peer(200, {
            "model": "lfm3-d1-2b",
            "answers": {"ok": {"type": "noul", "noul": 0.5}},
            "usage": {"input_tokens": 5, "output_tokens": 3},
        })
        self.addCleanup(srv_bad.shutdown)
        self.addCleanup(srv_bad.server_close)
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        node = {
            "id": "peer-d1-bad", "node_id": "peer-d1-bad", "name": "peer-d1-bad",
            "host": "127.0.0.1", "port": srv_bad.server_port, "scheme": "http",
            "role": "serving", "status": "online", "online": True, "is_local": True,
            "active_model": "lfm3-d1-2b", "models": ["lfm3-d1-2b"],
            "output_modalities": ["decisions"],
            "slots_total": 2, "slots_busy": 0,
        }
        with self.assertRaises(RuntimeError):
            router.systemone_routed(
                nodes=[node],
                body={"state": "s", "questions": {"ok": {"type": "noul"}}},
            )

    def test_http_endpoint_400_503_and_cache_hit(self) -> None:
        srv_d1, h_d1 = _start_mock_peer(200, {
            "model": "lfm3-d1-2b",
            "answers": {"t": {"type": "choice", "choice": "pass", "confidence": 0.99, "probabilities": {"pass": 0.99, "fail": 0.01}}},
            "usage": {"input_tokens": 18, "output_tokens": 0},
        })
        self.addCleanup(srv_d1.shutdown)
        self.addCleanup(srv_d1.server_close)

        nodes_holder = {
            "nodes": [
                {
                    "id": "peer-text", "node_id": "peer-text", "name": "peer-text",
                    "host": "100.64.0.12", "port": 46810, "scheme": "http",
                    "role": "serving", "status": "online", "online": True, "is_local": False,
                    "transport": "tailnet", "source": "saved", "link_mode": "direct",
                    "active_model": "cascade-3-30b-a3b", "models": ["cascade-3-30b-a3b"],
                    "slots_total": 1, "slots_busy": 0,
                }
            ]
        }
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_RESULT_CACHE": "1", "SANDRUNE_ROUTER_RESULT_CACHE_MAX": "16"}):
            http_srv = mesh_router.SandruneRouterHTTPServer(
                ("127.0.0.1", 0),
                router,
                auth_token=None,
            )
            t = threading.Thread(target=http_srv.serve_forever, daemon=True)
            t.start()
            self.addCleanup(http_srv.shutdown)
            self.addCleanup(http_srv.server_close)

            with mock.patch.object(
                http_srv,
                "get_topology",
                side_effect=lambda *a, **kw: {"nodes": list(nodes_holder["nodes"])},
            ):
                def _post(obj: dict):
                    raw = json.dumps(obj).encode("utf-8")
                    conn = http.client.HTTPConnection("127.0.0.1", http_srv.server_port, timeout=5)
                    conn.request("POST", "/v1/systemone", body=raw, headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode("utf-8"))
                    hdrs = dict(resp.getheaders())
                    conn.close()
                    return resp.status, hdrs, data

                # 1. Invalid payload -> 400
                st, _, err = _post({"state": "x", "questions": {}})
                self.assertEqual(st, 400)
                self.assertIn("error", err)

                # 2. Only text node online -> 503 fail-closed
                good = {"state": "log ok", "questions": {"t": {"type": "choice", "criteria": {"pass": None, "fail": None}}}}
                st, _, _ = _post(good)
                self.assertEqual(st, 503)

                # 3. Add d1 peer -> 200 MISS, repeat -> 200 HIT (upstream called once)
                nodes_holder["nodes"].append({
                    "id": "peer-d1", "node_id": "peer-d1", "name": "peer-d1",
                    "host": "127.0.0.1", "port": srv_d1.server_port, "scheme": "http",
                    "role": "serving", "status": "online", "online": True, "is_local": True,
                    "transport": "loopback", "source": "local", "link_mode": "self",
                    "active_model": "lfm3-d1-2b", "models": ["lfm3-d1-2b"],
                    "output_modalities": ["decisions"],
                    "slots_total": 2, "slots_busy": 0,
                })
                st1, hdr1, d1 = _post(good)
                self.assertEqual(st1, 200)
                self.assertEqual(hdr1.get("X-Sandrune-Result-Cache"), "MISS")
                self.assertEqual(hdr1.get("X-Sandrune-Node"), "peer-d1")
                self.assertEqual(d1["usage"]["output_tokens"], 0)
                st2, hdr2, d2 = _post(good)
                self.assertEqual(st2, 200)
                self.assertEqual(hdr2.get("X-Sandrune-Result-Cache"), "HIT")
                self.assertEqual(d1, d2)
                self.assertEqual(len(h_d1.calls), 1)

                # 4. Upstream 400 passthrough must preserve HTTP 400 (no AttributeError).
                srv_400, _ = _start_mock_peer(400, {"error": {"message": "instructions required"}})
                self.addCleanup(srv_400.shutdown)
                self.addCleanup(srv_400.server_close)
                nodes_holder["nodes"] = [{
                    "id": "peer-d1-400", "node_id": "peer-d1-400", "name": "peer-d1-400",
                    "host": "127.0.0.1", "port": srv_400.server_port, "scheme": "http",
                    "role": "serving", "status": "online", "online": True, "is_local": True,
                    "transport": "loopback", "source": "local", "link_mode": "self",
                    "active_model": "lfm3-d1-2b", "models": ["lfm3-d1-2b"],
                    "output_modalities": ["decisions"],
                    "slots_total": 2, "slots_busy": 0,
                }]
                st_u400, hdr_u400, d_u400 = _post({
                    "state": "different state",
                    "questions": {"t": {"type": "noul"}},
                })
                self.assertEqual(st_u400, 400)
                self.assertEqual(hdr_u400.get("X-Sandrune-Node"), "peer-d1-400")
                self.assertIn("error", d_u400)

    def test_code_mode_sr_systemone(self) -> None:
        srv_mesh, h_mesh = _start_mock_peer(200, {
            "model": "lfm3-d1-2b",
            "answers": {"safe": {"type": "noul", "noul": 0.91}},
            "usage": {"input_tokens": 9, "output_tokens": 0},
        })
        srv_local, h_local = _start_mock_peer(200, {
            "model": "lfm3-d1-2b",
            "answers": {"safe": {"type": "noul", "noul": 0.95}},
            "usage": {"input_tokens": 9, "output_tokens": 0},
        })
        self.addCleanup(srv_mesh.shutdown)
        self.addCleanup(srv_mesh.server_close)
        self.addCleanup(srv_local.shutdown)
        self.addCleanup(srv_local.server_close)

        handlers_off = code_mode.build_default_host_handlers(allow_chat=False)
        self.assertNotIn("systemone", handlers_off)

        handlers_on = code_mode.build_default_host_handlers(
            server_url=f"http://127.0.0.1:{srv_local.server_port}",
            allow_chat=True,
        )
        self.assertIn("systemone", handlers_on)
        env_patch = {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"} if os.uname().sysname != "Linux" else {}
        mesh_mod = code_mode._mesh_module()
        self.assertIsNotNone(mesh_mod)
        mesh_topo = {
            "nodes": [{
                "id": "peer-d1-mesh", "node_id": "peer-d1-mesh", "name": "peer-d1-mesh",
                "host": "127.0.0.1", "port": srv_mesh.server_port, "scheme": "http",
                "role": "serving", "status": "online", "online": True, "is_local": True,
                "transport": "loopback", "source": "local", "link_mode": "self",
                "active_model": "lfm3-d1-2b", "models": ["lfm3-d1-2b"],
                "output_modalities": ["decisions"],
                "slots_total": 2, "slots_busy": 0,
            }]
        }
        with mock.patch.dict(os.environ, env_patch):
            # (a) Mesh-routed sr.systemone hits discovered d1 peer.
            with mock.patch.object(mesh_mod, "discover_mesh_topology", return_value=mesh_topo):
                res_mesh = code_mode.execute_code(
                    'out = sr.systemone("clean screen", {"safe": {"type": "noul"}})\nprint(out["answers"]["safe"]["noul"])',
                    host_handlers=handlers_on,
                    allow_chat=True,
                )
            self.assertTrue(res_mesh["ok"], res_mesh)
            self.assertEqual(res_mesh["stdout"].strip(), "0.91")
            self.assertEqual(len(h_mesh.calls), 1)
            self.assertEqual(len(h_local.calls), 0)

            # (b) No discovered d1 peer falls back to explicit loopback server_url.
            with mock.patch.object(mesh_mod, "discover_mesh_topology", return_value={"nodes": []}):
                res_fb = code_mode.execute_code(
                    'out = sr.systemone("clean screen", {"safe": {"type": "noul"}})\nprint(out["answers"]["safe"]["noul"])',
                    host_handlers=handlers_on,
                    allow_chat=True,
                )
            self.assertTrue(res_fb["ok"], res_fb)
            self.assertEqual(res_fb["stdout"].strip(), "0.95")
            self.assertEqual(len(h_local.calls), 1)


if __name__ == "__main__":
    unittest.main()
