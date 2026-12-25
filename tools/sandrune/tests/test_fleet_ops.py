#!/usr/bin/env python3
"""Unit tests for fleet_ops.py route hairpin, ssh -n, and safe-rm guards."""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import fleet_ops  # noqa: E402


class TestFleetOps(unittest.TestCase):
    def test_ssh_n_rejected_when_stdin_piped(self) -> None:
        self.assertTrue(fleet_ops.validate_ssh_args(["ssh", "-n", "host", "bash -s"], has_stdin=True))
        cmd = fleet_ops.build_ssh_cmd("user@192.0.2.10", "bash -s", use_stdin=True)
        self.assertNotIn("-n", cmd)
        cmd_no_stdin = fleet_ops.build_ssh_cmd("user@192.0.2.10", "uptime", use_stdin=False)
        self.assertIn("-n", cmd_no_stdin)

    def test_overlay_wan_hairpin_and_lan_detection(self) -> None:
        sample = (
            "198.51.100.10 node-a linux active; direct 93.184.216.34:3912, tx 10 rx 10\n"
            "198.51.100.11 node-b linux active; direct 10.0.0.44:41641, tx 10 rx 10\n"
            "198.51.100.12 node-c linux active; relay \"lax\", tx 10 rx 10\n"
        )
        bulk = 2 * 1024**3
        r_wan = fleet_ops.evaluate_overlay_route(sample, "198.51.100.10", size_bytes=bulk)
        self.assertFalse(r_wan["ok"])
        self.assertEqual(r_wan["route"], "wan_hairpin")

        r_lan = fleet_ops.evaluate_overlay_route(sample, "198.51.100.11", size_bytes=bulk)
        self.assertTrue(r_lan["ok"])
        self.assertEqual(r_lan["route"], "direct_lan")

        r_rel = fleet_ops.evaluate_overlay_route(sample, "198.51.100.12", size_bytes=bulk)
        self.assertFalse(r_rel["ok"])
        self.assertEqual(r_rel["route"], "relay")

    def test_safe_rm_blocks_symlinks_and_manifest_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            dst.mkdir()
            (src / "a.bin").write_bytes(b"hello")
            (dst / "a.bin").write_bytes(b"hello")
            m_src = fleet_ops.sha256_tree(src)
            m_dst = fleet_ops.sha256_tree(dst)
            ok, reasons = fleet_ops.verify_safe_to_remove(m_src, m_dst, [])
            self.assertTrue(ok, reasons)

            ok_sym, r_sym = fleet_ops.verify_safe_to_remove(m_src, m_dst, ["/other/link -> src/a.bin"])
            self.assertFalse(ok_sym)
            self.assertTrue(any("symlink" in x for x in r_sym))

            (dst / "a.bin").write_bytes(b"DIFF!")
            ok_diff, r_diff = fleet_ops.verify_safe_to_remove(m_src, fleet_ops.sha256_tree(dst), [])
            self.assertFalse(ok_diff)
            self.assertTrue(any("manifest mismatch" in x for x in r_diff))

            ok_empty, _ = fleet_ops.verify_safe_to_remove([], [], [])
            self.assertFalse(ok_empty)

    def test_parity_dereferences_symlinked_config_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            cfg_dir = root / "cfg"
            cfg_dir.mkdir()

            target_ok = cfg_dir / "target_routing_policy.json"
            target_ok.write_text("{}", encoding="utf-8")
            os.chmod(target_ok, 0o600)
            link_ok = cfg_dir / "routing_policy.json"
            link_ok.symlink_to(target_ok.name)

            target_wide = cfg_dir / "target_open_policy.json"
            target_wide.write_text("{}", encoding="utf-8")
            os.chmod(target_wide, 0o644)
            link_wide = cfg_dir / "open_policy.json"
            link_wide.symlink_to(target_wide.name)

            broken = cfg_dir / "broken_policy.json"
            broken.symlink_to("does_not_exist.json")

            row = fleet_ops.probe_host(
                {"name": "local-test", "ssh_target": "local", "config_dir": str(cfg_dir)},
                ["routing_policy.json", "open_policy.json", "broken_policy.json"],
            )
            self.assertTrue(row["ok"], row)
            tokens = dict(tok.split(":", 1) for tok in row["cfg"].split() if ":" in tok)
            self.assertEqual(tokens["routing_policy.json"], "600")
            self.assertEqual(tokens["open_policy.json"], "644")
            self.assertEqual(tokens["broken_policy.json"], "MISSING")

            topo_ok = root / "topo_ok.json"
            topo_ok.write_text(
                json.dumps(
                    {
                        "expected_git_sha": "",
                        "required_client_configs": ["routing_policy.json"],
                        "hosts": [{"name": "local-test", "ssh_target": "local", "config_dir": str(cfg_dir)}],
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = fleet_ops.cmd_parity(argparse.Namespace(topology=str(topo_ok), json=True))
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertTrue(json.loads(buf.getvalue())["ok"])

            topo_bad = root / "topo_bad.json"
            topo_bad.write_text(
                json.dumps(
                    {
                        "expected_git_sha": "",
                        "required_client_configs": ["open_policy.json"],
                        "hosts": [{"name": "local-test", "ssh_target": "local", "config_dir": str(cfg_dir)}],
                    }
                ),
                encoding="utf-8",
            )
            buf_bad = io.StringIO()
            with redirect_stdout(buf_bad):
                rc_bad = fleet_ops.cmd_parity(argparse.Namespace(topology=str(topo_bad), json=True))
            self.assertEqual(rc_bad, 1, buf_bad.getvalue())
            payload_bad = json.loads(buf_bad.getvalue())
            self.assertFalse(payload_bad["ok"])
            self.assertTrue(any("open_policy.json mode 644" in f for f in payload_bad["failures"]))


if __name__ == "__main__":
    unittest.main()
