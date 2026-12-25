#!/usr/bin/env python3
"""Unit + live 3-server hard-kill E2E failover tests for Heterogeneous Fleet Orchestrator (Bet #5)."""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import sys
import threading
import unittest

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fleet_orchestrator as fo  # noqa: E402


def _start_mock_node_server(node_tag: str, call_log: list[str]):
    """Start a real loopback OpenAI chat server tagging replies with its node_tag."""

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
                "id": f"chat-{node_tag}",
                "object": "chat.completion",
                "model": body.get("model", "demo"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": f"reply-from-{node_tag}:{last_user}"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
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


class TestFleetOrchestrator(unittest.TestCase):
    def test_three_explicit_execution_modes(self) -> None:
        # Mode A (route): 6 GiB model fits cleanly on laptop-16g alone -> auto picks `route`.
        nodes_lan = [
            {"peer_id": "laptop-16g", "safe_budget_gib": 12.0, "mem_bw_gbps": 150.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.5},
            {"peer_id": "steam-deck-16g", "safe_budget_gib": 11.5, "mem_bw_gbps": 85.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.9},
        ]
        p_route = fo.plan_fleet_execution(nodes_lan, {"weights_gib": 5.0, "n_layers": 32}, requested_mode="auto")
        self.assertEqual(p_route["execution_mode"], "route")
        self.assertTrue(p_route["any_single_device_fits"])
        self.assertFalse(p_route["exceeds_best_single_device"])
        self.assertEqual(len(p_route["placements"]), 1)

        # Mode B (split): 18 GiB model fits NEITHER laptop-16g (12G) NOR steam-deck (11.5G) alone -> auto picks `split`!
        p_split = fo.plan_fleet_execution(nodes_lan, {"weights_gib": 18.0, "n_layers": 64}, requested_mode="auto")
        self.assertEqual(p_split["execution_mode"], "split")
        self.assertFalse(p_split["any_single_device_fits"])
        self.assertTrue(p_split["exceeds_best_single_device"])
        self.assertEqual(len(p_split["placements"]), 2)
        total_layers = sum(st["layer_count"] for st in p_split["placements"])
        self.assertEqual(total_layers, 64)
        self.assertGreater(p_split["telemetry"]["activation_transfer_ms_per_tok"], 0.0)
        self.assertFalse(p_split["tensor_parallel_gate"]["admitted"])

        # Mode C (tensor_parallel): rejected on 2.5 Gbps LAN/Wi-Fi, admitted on 40 Gbps Thunderbolt!
        with self.assertRaisesRegex(ValueError, "TENSOR_MODE_REQUIRES_40GBPS"):
            fo.plan_fleet_execution(nodes_lan, {"weights_gib": 18.0, "n_layers": 64}, requested_mode="tensor_parallel")

        nodes_tb = [
            {"peer_id": "mac-studio-1", "safe_budget_gib": 24.0, "mem_bw_gbps": 400.0, "link_bw_gbps": 40.0, "link_rtt_ms": 0.12},
            {"peer_id": "mac-studio-2", "safe_budget_gib": 24.0, "mem_bw_gbps": 400.0, "link_bw_gbps": 40.0, "link_rtt_ms": 0.12},
        ]
        p_tp = fo.plan_fleet_execution(nodes_tb, {"weights_gib": 30.0, "n_layers": 64}, requested_mode="tensor_parallel")
        self.assertEqual(p_tp["execution_mode"], "tensor_parallel")
        self.assertTrue(p_tp["tensor_parallel_gate"]["admitted"])
        self.assertTrue(p_tp["exceeds_best_single_device"])

    def test_unplug_drill_recovered_vs_unrecoverable(self) -> None:
        # 3 devices (12G + 11.5G + 11.5G) running 18G split: dropping 1 leaves 23G -> RECOVERED!
        nodes_3 = [
            {"peer_id": "laptop-16g", "safe_budget_gib": 12.0, "mem_bw_gbps": 150.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.5},
            {"peer_id": "steam-deck-16g", "safe_budget_gib": 11.5, "mem_bw_gbps": 85.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.9},
            {"peer_id": "mini-pc-16g", "safe_budget_gib": 11.5, "mem_bw_gbps": 90.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.7},
        ]
        rec_ok = fo.run_deterministic_failover_drill(nodes_3, {"weights_gib": 18.0, "n_layers": 64}, drop_peer_id="laptop-16g")
        val_ok = fo.validate_failover_receipt(rec_ok)
        self.assertEqual(val_ok["outcome"], "RECOVERED")
        self.assertEqual(val_ok["duplicate_replies"], 0)
        self.assertEqual(val_ok["dropped_nodes"], ["laptop-16g"])
        self.assertNotIn("laptop-16g", val_ok["survivor_nodes"])
        self.assertEqual(val_ok["execution_mode_after"], "split")

        # 2 devices (12G + 11.5G) running 18G split: dropping laptop-16g leaves only 11.5G -> UNRECOVERABLE_CAPACITY_LOSS!
        nodes_2 = nodes_3[:2]
        rec_loss = fo.run_deterministic_failover_drill(nodes_2, {"weights_gib": 18.0, "n_layers": 64}, drop_peer_id="laptop-16g")
        val_loss = fo.validate_failover_receipt(rec_loss)
        self.assertEqual(val_loss["outcome"], "UNRECOVERABLE_CAPACITY_LOSS")
        self.assertGreater(val_loss["capacity_deficit_gib"], 5.0)
        self.assertIsNone(val_loss["execution_mode_after"])

    def test_live_hard_kill_unplug_failover_e2e(self) -> None:
        """
        Live E2E proof:
          1. Start real Node A (faster primary) and Node B (survivor).
          2. Execute Turn 1 -> served cleanly by Node A.
          3. Hard-kill Node A (shutdown + close socket, simulating physical unplug).
          4. Execute Turn 2 -> FleetFailoverFSM detects TCP failure on Node A, quarantines
             Node A, replans onto Node B, deterministically replays Turn 2, returns valid
             reply from Node B with duplicate_replies=0 and verified SHA-256 receipt!
        """
        calls: list[str] = []
        srv_a, url_a = _start_mock_node_server("laptop-a", calls)
        srv_b, url_b = _start_mock_node_server("handheld-b", calls)
        try:
            nodes = [
                {"peer_id": "laptop-a", "safe_budget_gib": 12.0, "mem_bw_gbps": 200.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.4},
                {"peer_id": "handheld-b", "safe_budget_gib": 11.5, "mem_bw_gbps": 85.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.9},
            ]
            model = {"weights_gib": 5.0, "n_layers": 32}
            endpoints = {"laptop-a": url_a, "handheld-b": url_b}

            # Turn 1: primary Node A handles cleanly with zero failover.
            t1 = fo.execute_live_turn_with_failover(
                nodes, model, model_id="demo-q4",
                messages=[{"role": "user", "content": "turn-1"}],
                endpoint_by_peer=endpoints,
            )
            self.assertEqual(t1["served_by"], "laptop-a")
            self.assertEqual(t1["reply"], "reply-from-laptop-a:turn-1")
            self.assertEqual(t1["receipt"]["replayed_turns"], 0)
            self.assertEqual(t1["receipt"]["dropped_nodes"], [])

            # Physically unplug Node A!
            srv_a.shutdown()
            srv_a.server_close()

            # Turn 2: Node A connection refused -> automatic quarantine -> replan -> replay on Node B!
            t2 = fo.execute_live_turn_with_failover(
                nodes, model, model_id="demo-q4",
                messages=[
                    {"role": "user", "content": "turn-1"},
                    {"role": "assistant", "content": t1["reply"]},
                    {"role": "user", "content": "turn-2-after-unplug"},
                ],
                endpoint_by_peer=endpoints,
            )
            val = fo.validate_failover_receipt(t2["receipt"])
            self.assertEqual(val["outcome"], "RECOVERED")
            self.assertEqual(t2["served_by"], "handheld-b")
            self.assertEqual(t2["reply"], "reply-from-handheld-b:turn-2-after-unplug")
            self.assertEqual(val["dropped_nodes"], ["laptop-a"])
            self.assertEqual(val["survivor_nodes"], ["handheld-b"])
            self.assertEqual(val["replayed_turns"], 1)
            self.assertEqual(val["duplicate_replies"], 0)
            self.assertEqual(calls, ["laptop-a:turn-1", "handheld-b:turn-2-after-unplug"])
        finally:
            try:
                srv_a.shutdown()
                srv_a.server_close()
            except OSError:
                pass
            srv_b.shutdown()
            srv_b.server_close()

    def test_fsm_rejects_illegal_transitions_and_split_brain(self) -> None:
        fsm = fo.FleetFailoverFSM()
        with self.assertRaises(RuntimeError):
            fsm.begin_replay("node-a")  # Illegal from IDLE
        fsm.start_execution("node-a")
        fsm.report_node_fault("node-a", error="unplugged")
        fsm.begin_replan()
        with self.assertRaises(RuntimeError):
            fsm.begin_replay("node-a")  # Split-brain guard: cannot replay on quarantined node!

    def test_live_router_http_endpoints_sdk_and_cli_e2e(self) -> None:
        """Real loopback SandruneRouterHTTPServer + Python SDK + CLI E2E for Bets #4 & #5."""
        import subprocess
        import mesh_router

        sys.path.insert(0, str(_HERE.parent.parent / "sdk" / "python"))
        from sandrunes_sdk import SandRunesClient, SandRunesError  # noqa: E402

        router = mesh_router.MeshRouter()
        srv = mesh_router.SandruneRouterHTTPServer(
            ("127.0.0.1", 0),
            router=router,
            auth_token="",
            tailnet_only=False,
        )
        srv._topology_cache = {"nodes": []}
        srv._topology_cache_at = 1e18
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            client = SandRunesClient(base_url=base_url)

            # 1. GET & POST /v1/sandrune/constrained-plan
            mat = client.constrained_plan()
            self.assertEqual(mat["schema"], "sandrune.constrained_matrix.v1")
            self.assertGreaterEqual(mat["total_count"], 8)

            plan_ok = client.constrained_plan({
                "model_name": "Bonsai-27B-Q1_0_SB8",
                "params_b": 27.0,
                "quant": "Q1_0_SB8",
                "ram_gib": 16.0,
                "is_uma": True,
                "n_ctx": 8192,
                "kv_type": "q8_0",
            })
            self.assertTrue(plan_ok["fits_zero_swap"])
            self.assertEqual(plan_ok["verdict"], "FITS_IN_VRAM_ZERO_SWAP")

            # 2. POST /v1/sandrune/fleet/plan (split + fail-closed TP rejection over Wi-Fi)
            nodes_lan = [
                {"peer_id": "laptop-16g", "safe_budget_gib": 12.0, "mem_bw_gbps": 150.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.5},
                {"peer_id": "steam-deck-16g", "safe_budget_gib": 11.5, "mem_bw_gbps": 85.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.9},
                {"peer_id": "mini-pc-16g", "safe_budget_gib": 11.5, "mem_bw_gbps": 90.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.7},
            ]
            fp = client.fleet_plan({"nodes": nodes_lan, "model": {"weights_gib": 18.0, "n_layers": 64}, "mode": "auto"})
            self.assertEqual(fp["execution_mode"], "split")
            self.assertTrue(fp["exceeds_best_single_device"])

            with self.assertRaises(SandRunesError) as ctx_err:
                client.fleet_plan({"nodes": nodes_lan, "model": {"weights_gib": 18.0, "n_layers": 64}, "mode": "tensor_parallel"})
            self.assertEqual(ctx_err.exception.status, 400)

            # 3. POST /v1/sandrune/fleet/failover-drill
            drill = client.fleet_failover_drill("laptop-16g", nodes=nodes_lan, model={"weights_gib": 18.0, "n_layers": 64})
            validated = fo.validate_failover_receipt(drill)
            self.assertEqual(validated["outcome"], "RECOVERED")
            self.assertEqual(validated["duplicate_replies"], 0)

            # 4. Live CLI execution for Bets #4 & #5
            cli = str(_HERE / "sandrune")
            r_c = subprocess.run(
                [sys.executable, cli, "prove", "--constrained", "--tier", "laptop-16g", "--json"],
                capture_output=True, text=True, check=True,
            )
            c_obj = json.loads(r_c.stdout)
            self.assertEqual(c_obj["schema"], "sandrune.constrained_proof.v1")
            self.assertTrue(c_obj["plan"]["fits_zero_swap"])

            r_f = subprocess.run(
                [sys.executable, cli, "fleet", "drill", "--drop", "laptop-16g", "--json"],
                capture_output=True, text=True, check=True,
            )
            f_obj = json.loads(r_f.stdout)
            self.assertEqual(f_obj["schema"], "sandrune.fleet_failover_receipt.v1")
            self.assertEqual(f_obj["outcome"], "UNRECOVERABLE_CAPACITY_LOSS")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
