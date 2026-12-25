#!/usr/bin/env python3
"""Unit + live 3-server hard-kill E2E failover tests for Heterogeneous Fleet Orchestrator (Bet #5)."""

from __future__ import annotations

import http.server
import json
import subprocess
import sys
import threading
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import fleet_orchestrator as fo  # noqa: E402


def _make_node_handler(node_tag: str, call_log: list[str]):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            msgs = body.get("messages") or []
            last_user = str(msgs[-1].get("content") or "") if msgs else ""
            call_log.append(f"{node_tag}:{last_user}")
            payload = json.dumps({
                "id": f"chat-{node_tag}", "object": "chat.completion", "model": body.get("model", "demo"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"reply-from-{node_tag}:{last_user}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return _Handler


def _lan_nodes(n: int = 3) -> list[dict]:
    base = [
        {"peer_id": "laptop-16g", "safe_budget_gib": 12.0, "mem_bw_gbps": 150.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.5},
        {"peer_id": "steam-deck-16g", "safe_budget_gib": 11.5, "mem_bw_gbps": 85.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.9},
        {"peer_id": "mini-pc-16g", "safe_budget_gib": 11.5, "mem_bw_gbps": 90.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.7},
    ]
    return base[:n]


class TestFleetOrchestrator(unittest.TestCase):
    def test_modes_and_unplug_drill(self) -> None:
        lan2 = _lan_nodes(2)
        p_route = fo.plan_fleet_execution(lan2, {"weights_gib": 5.0, "n_layers": 32}, requested_mode="auto")
        self.assertEqual((p_route["execution_mode"], p_route["any_single_device_fits"], p_route["exceeds_best_single_device"], len(p_route["placements"])), ("route", True, False, 1))

        p_split = fo.plan_fleet_execution(lan2, {"weights_gib": 18.0, "n_layers": 64}, requested_mode="auto")
        self.assertEqual((p_split["execution_mode"], p_split["any_single_device_fits"], p_split["exceeds_best_single_device"], len(p_split["placements"]), sum(st["layer_count"] for st in p_split["placements"]), p_split["tensor_parallel_gate"]["admitted"]),
                         ("split", False, True, 2, 64, False))
        self.assertGreater(p_split["telemetry"]["activation_transfer_ms_per_tok"], 0.0)
        with self.assertRaisesRegex(ValueError, "TENSOR_MODE_REQUIRES_40GBPS"):
            fo.plan_fleet_execution(lan2, {"weights_gib": 18.0, "n_layers": 64}, requested_mode="tensor_parallel")

        tb = [{"peer_id": f"mac-studio-{i}", "safe_budget_gib": 24.0, "mem_bw_gbps": 400.0, "link_bw_gbps": 40.0, "link_rtt_ms": 0.12} for i in (1, 2)]
        p_tp = fo.plan_fleet_execution(tb, {"weights_gib": 30.0, "n_layers": 64}, requested_mode="tensor_parallel")
        self.assertTrue(p_tp["execution_mode"] == "tensor_parallel" and p_tp["tensor_parallel_gate"]["admitted"] and p_tp["exceeds_best_single_device"])

        ok = fo.validate_failover_receipt(fo.run_deterministic_failover_drill(_lan_nodes(3), {"weights_gib": 18.0, "n_layers": 64}, drop_peer_id="laptop-16g"))
        self.assertTrue(ok["outcome"] == "RECOVERED" and ok["duplicate_replies"] == 0 and ok["dropped_nodes"] == ["laptop-16g"] and "laptop-16g" not in ok["survivor_nodes"] and ok["execution_mode_after"] == "split")
        loss = fo.validate_failover_receipt(fo.run_deterministic_failover_drill(lan2, {"weights_gib": 18.0, "n_layers": 64}, drop_peer_id="laptop-16g"))
        self.assertTrue(loss["outcome"] == "UNRECOVERABLE_CAPACITY_LOSS" and loss["capacity_deficit_gib"] > 5.0 and loss["execution_mode_after"] is None)

    def test_live_hard_kill_failover_and_fsm(self) -> None:
        calls: list[str] = []
        with _ts.EphemeralHTTPTestServer(_make_node_handler("laptop-a", calls)) as srv_a, _ts.EphemeralHTTPTestServer(_make_node_handler("handheld-b", calls)) as srv_b:
            nodes = [
                {"peer_id": "laptop-a", "safe_budget_gib": 12.0, "mem_bw_gbps": 200.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.4},
                {"peer_id": "handheld-b", "safe_budget_gib": 11.5, "mem_bw_gbps": 85.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.9},
            ]
            model = {"weights_gib": 5.0, "n_layers": 32}
            endpoints = {"laptop-a": srv_a.base_url, "handheld-b": srv_b.base_url}
            t1 = fo.execute_live_turn_with_failover(nodes, model, model_id="demo-q4", messages=[{"role": "user", "content": "turn-1"}], endpoint_by_peer=endpoints)
            self.assertEqual((t1["served_by"], t1["reply"], t1["receipt"]["replayed_turns"], t1["receipt"]["dropped_nodes"]), ("laptop-a", "reply-from-laptop-a:turn-1", 0, []))
            srv_a.__exit__(None, None, None)
            srv_a.server = srv_a.thread = None
            t2 = fo.execute_live_turn_with_failover(nodes, model, model_id="demo-q4", messages=[{"role": "user", "content": "turn-1"}, {"role": "assistant", "content": t1["reply"]}, {"role": "user", "content": "turn-2-after-unplug"}], endpoint_by_peer=endpoints)
            val = fo.validate_failover_receipt(t2["receipt"])
            self.assertEqual((val["outcome"], t2["served_by"], t2["reply"], val["dropped_nodes"], val["survivor_nodes"], val["replayed_turns"], val["duplicate_replies"], calls),
                             ("RECOVERED", "handheld-b", "reply-from-handheld-b:turn-2-after-unplug", ["laptop-a"], ["handheld-b"], 1, 0, ["laptop-a:turn-1", "handheld-b:turn-2-after-unplug"]))

        fsm = fo.FleetFailoverFSM()
        with self.assertRaises(RuntimeError):
            fsm.begin_replay("node-a")
        fsm.start_execution("node-a")
        fsm.report_node_fault("node-a", error="unplugged")
        fsm.begin_replan()
        with self.assertRaises(RuntimeError):
            fsm.begin_replay("node-a")

    def test_live_router_http_endpoints_sdk_and_cli_e2e(self) -> None:
        import mesh_router
        sdk_dir = str(_ts.REPO_ROOT / "sdk" / "python")
        if sdk_dir not in sys.path:
            sys.path.insert(0, sdk_dir)
        from sandrunes_sdk import SandRunesClient, SandRunesError  # noqa: E402

        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router=mesh_router.MeshRouter(), auth_token="", tailnet_only=False)
        srv._topology_cache, srv._topology_cache_at = {"nodes": []}, 1e18
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            client = SandRunesClient(base_url=f"http://127.0.0.1:{srv.server_address[1]}")
            mat = client.constrained_plan()
            self.assertTrue(mat["schema"] == "sandrune.constrained_matrix.v1" and mat["total_count"] >= 8)
            plan_ok = client.constrained_plan({"model_name": "Bonsai-27B-Q1_0_SB8", "params_b": 27.0, "quant": "Q1_0_SB8", "ram_gib": 16.0, "is_uma": True, "n_ctx": 8192, "kv_type": "q8_0"})
            self.assertEqual((plan_ok["fits_zero_swap"], plan_ok["verdict"]), (True, "FITS_IN_VRAM_ZERO_SWAP"))

            nodes_lan = _lan_nodes(3)
            fp = client.fleet_plan({"nodes": nodes_lan, "model": {"weights_gib": 18.0, "n_layers": 64}, "mode": "auto"})
            self.assertEqual((fp["execution_mode"], fp["exceeds_best_single_device"]), ("split", True))
            with self.assertRaises(SandRunesError) as ctx_err:
                client.fleet_plan({"nodes": nodes_lan, "model": {"weights_gib": 18.0, "n_layers": 64}, "mode": "tensor_parallel"})
            self.assertEqual(ctx_err.exception.status, 400)
            val = fo.validate_failover_receipt(client.fleet_failover_drill("laptop-16g", nodes=nodes_lan, model={"weights_gib": 18.0, "n_layers": 64}))
            self.assertEqual((val["outcome"], val["duplicate_replies"]), ("RECOVERED", 0))

            cli = str(_ts.SANDRUNE_DIR / "sandrune")
            c_obj = json.loads(subprocess.run([sys.executable, cli, "prove", "--constrained", "--tier", "laptop-16g", "--json"], capture_output=True, text=True, check=True).stdout)
            self.assertTrue(c_obj["schema"] == "sandrune.constrained_proof.v1" and c_obj["plan"]["fits_zero_swap"])
            f_obj = json.loads(subprocess.run([sys.executable, cli, "fleet", "drill", "--drop", "laptop-16g", "--json"], capture_output=True, text=True, check=True).stdout)
            self.assertEqual((f_obj["schema"], f_obj["outcome"]), ("sandrune.fleet_failover_receipt.v1", "UNRECOVERABLE_CAPACITY_LOSS"))
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
