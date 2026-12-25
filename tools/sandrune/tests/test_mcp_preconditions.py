#!/usr/bin/env python3
"""Tests for MCP expected_state_hash preconditions (fail-closed before RPC)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import mcp_bridge  # noqa: E402


class TestMCPPreconditions(unittest.TestCase):
    def _write_cfg(self, tmp: str, *, read_only: bool = False) -> Path:
        cfg = Path(tmp) / "mcp_servers.json"
        cfg.write_text(
            '{"servers":{"demo":{"transport":"stdio","command":["echo"],"enabled":true,"read_only":'
            + ("true" if read_only else "false")
            + "}}}\n",
            encoding="utf-8",
        )
        os.chmod(cfg, 0o600)
        return cfg

    def test_canonical_state_hash_is_order_independent(self) -> None:
        h1 = mcp_bridge.compute_state_hash({"b": 2, "a": [1, {"y": True, "x": False}]})
        h2 = mcp_bridge.compute_state_hash({"a": [1, {"x": False, "y": True}], "b": 2})
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)

    def test_mismatch_fails_closed_before_rpc_exchange(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._write_cfg(tmp)
            stale_hash = mcp_bridge.compute_state_hash({"v": 1})
            with mock.patch.object(mcp_bridge, "_stdio_rpc_exchange") as rpc:
                with self.assertRaises(mcp_bridge.PreconditionFailedError) as ctx:
                    mcp_bridge.call_mcp_tool(
                        "demo",
                        "mutate",
                        {"x": 1},
                        config_path=cfg,
                        expected_state_hash=stale_hash,
                        state_provider=lambda: {"v": 2},
                    )
                rpc.assert_not_called()
            self.assertEqual(ctx.exception.expected_state_hash, stale_hash)
            self.assertEqual(ctx.exception.actual_state_hash, mcp_bridge.compute_state_hash({"v": 2}))

    def test_missing_state_provider_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._write_cfg(tmp)
            h = mcp_bridge.compute_state_hash({"v": 1})
            with mock.patch.object(mcp_bridge, "_stdio_rpc_exchange") as rpc:
                with self.assertRaises(mcp_bridge.PreconditionFailedError):
                    mcp_bridge.call_mcp_tool(
                        "demo",
                        "mutate",
                        {},
                        config_path=cfg,
                        expected_state_hash=h,
                    )
                rpc.assert_not_called()

    def test_malformed_hash_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._write_cfg(tmp)
            with mock.patch.object(mcp_bridge, "_stdio_rpc_exchange") as rpc:
                with self.assertRaises(ValueError):
                    mcp_bridge.call_mcp_tool(
                        "demo",
                        "mutate",
                        {},
                        config_path=cfg,
                        expected_state_hash="not-a-sha256",
                        current_state={"v": 1},
                    )
                rpc.assert_not_called()

    def test_matching_state_hash_proceeds_and_echoes_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._write_cfg(tmp)
            state = {"port": 46810, "drained": False}
            expected = mcp_bridge.compute_state_hash(state)
            with mock.patch.object(
                mcp_bridge,
                "_stdio_rpc_exchange",
                return_value={"content": [{"type": "text", "text": "applied"}]},
            ) as rpc:
                res = mcp_bridge.call_mcp_tool(
                    "demo",
                    "drain",
                    {"port": 46810},
                    config_path=cfg,
                    expected_state_hash=expected,
                    current_state=state,
                )
            rpc.assert_called_once()
            self.assertEqual(res["text"], "applied")
            self.assertEqual(res["state_hash"], expected)


if __name__ == "__main__":
    unittest.main()
