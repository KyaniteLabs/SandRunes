#!/usr/bin/env python3
"""Regression tests for NemoChonk 95B metadata mapping and heterogeneous RPC planning."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import mesh_split  # noqa: E402
import neuralsplice  # noqa: E402


class TestNemoChonkSplit(unittest.TestCase):
    def test_neuralsplice_maps_nemochonk_hybrid_gdn(self) -> None:
        self.assertEqual(neuralsplice._ARCH_TOPOLOGY.get("nemochonk"), "hybrid_gdn")

    def test_nemochonk_95b_single_node_refusal_and_straggler_pruning(self) -> None:
        req = mesh_split.estimate_model_requirements(
            "NemoChonk-Nano-95B-A7B-Preview-IQ1_S.gguf",
            weights_gib=20.05,
            n_ctx=2048,
            kv_type="f16",
            allow_fs_probe=False,
        )
        self.assertGreater(req["total_gib"], 20.05)

        nodes = [
            {
                "id": "node-a",
                "name": "node-a",
                "host": "10.10.0.10",
                "role": "worker",
                "source": "saved",
                "is_local": True,
                "status": "online",
                "backend": "metal",
                "gpu": "Apple M4",
                "safe_budget_gib": 14.0,
                "peak_bw_gbs": 120.0,
                "rpc": {"port": 50052, "free_gib": 14.0},
            },
            {
                "id": "node-b",
                "name": "node-b",
                "host": "10.10.0.11",
                "role": "worker",
                "source": "saved",
                "status": "online",
                "backend": "vulkan",
                "gpu": "Apple M1 Pro",
                "safe_budget_gib": 13.5,
                "peak_bw_gbs": 168.0,
                "lan_ip": "10.10.0.11",
                "lan_rtt_ms": 0.6,
                "rpc": {"port": 50052, "free_gib": 13.5},
            },
            {
                "id": "node-c",
                "name": "node-c",
                "host": "10.10.0.12",
                "role": "worker",
                "source": "saved",
                "status": "online",
                "backend": "vulkan",
                "gpu": "AMD RDNA2",
                "safe_budget_gib": 13.0,
                "peak_bw_gbs": 85.0,
                "lan_ip": "10.10.0.12",
                "lan_rtt_ms": 0.5,
                "rpc": {"port": 50052, "free_gib": 13.0},
            },
            {
                "id": "node-slow",
                "name": "node-slow",
                "host": "10.10.0.13",
                "role": "worker",
                "source": "saved",
                "status": "online",
                "backend": "cpu",
                "gpu": "Legacy Low-BW",
                "safe_budget_gib": 5.0,
                "peak_bw_gbs": 18.0,
                "lan_ip": "10.10.0.13",
                "lan_rtt_ms": 4.0,
                "rpc": {"port": 50052, "free_gib": 5.0},
            },
        ]
        # Verify the pure planner assigns layers across fast nodes and leaves slow straggler at 0.
        plan = mesh_split.build_parallel_exec_plan(
            nodes,
            req,
            strategy="min-latency",
        )
        self.assertTrue(plan["is_split"], f"Expected 95B IQ1_S to split across fast cluster: {plan}")
        self.assertTrue(plan["tensor_split_arg"])
        by_id = {row["peer_id"]: row for row in plan["allocations"]}
        self.assertGreater(by_id.get("node-a", {}).get("layer_count", 0), 0)
        self.assertGreater(by_id.get("node-b", {}).get("layer_count", 0), 0)
        self.assertEqual(by_id.get("node-slow", {}).get("layer_count", 0), 0)


if __name__ == "__main__":
    unittest.main()
