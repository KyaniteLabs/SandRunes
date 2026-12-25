#!/usr/bin/env python3
"""Tests for MCP expected_state_hash preconditions (fail-closed before RPC)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import mcp_bridge  # noqa: E402


class TestMCPPreconditions(unittest.TestCase):
    def _write_cfg(self, tmp: str) -> Path:
        cfg = Path(tmp) / "mcp_servers.json"
        cfg.write_text('{"servers":{"demo":{"transport":"stdio","command":["echo"],"enabled":true,"read_only":false}}}\n', encoding="utf-8")
        os.chmod(cfg, 0o600)
        return cfg

    def test_state_hash_and_fail_closed_preconditions(self) -> None:
        h1 = mcp_bridge.compute_state_hash({"b": 2, "a": [1, {"y": True, "x": False}]})
        self.assertEqual((h1, len(h1)), (mcp_bridge.compute_state_hash({"a": [1, {"x": False, "y": True}], "b": 2}), 64))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._write_cfg(tmp)
            stale = mcp_bridge.compute_state_hash({"v": 1})
            with mock.patch.object(mcp_bridge, "_stdio_rpc_exchange") as rpc:
                with self.assertRaises(mcp_bridge.PreconditionFailedError) as ctx:
                    mcp_bridge.call_mcp_tool("demo", "mutate", {"x": 1}, config_path=cfg, expected_state_hash=stale, state_provider=lambda: {"v": 2})
                with self.assertRaises(mcp_bridge.PreconditionFailedError):
                    mcp_bridge.call_mcp_tool("demo", "mutate", {}, config_path=cfg, expected_state_hash=stale)
                with self.assertRaises(ValueError):
                    mcp_bridge.call_mcp_tool("demo", "mutate", {}, config_path=cfg, expected_state_hash="not-a-sha256", current_state={"v": 1})
                rpc.assert_not_called()
            self.assertEqual((ctx.exception.expected_state_hash, ctx.exception.actual_state_hash), (stale, mcp_bridge.compute_state_hash({"v": 2})))

            state = {"port": 46810, "drained": False}
            exp = mcp_bridge.compute_state_hash(state)
            with mock.patch.object(mcp_bridge, "_stdio_rpc_exchange", return_value={"content": [{"type": "text", "text": "applied"}]}) as rpc:
                res = mcp_bridge.call_mcp_tool("demo", "drain", {"port": 46810}, config_path=cfg, expected_state_hash=exp, current_state=state)
            rpc.assert_called_once()
            self.assertEqual((res["text"], res["state_hash"]), ("applied", exp))


if __name__ == "__main__":
    unittest.main()
