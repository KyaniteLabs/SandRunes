#!/usr/bin/env python3
"""Unit tests for fleet_ops.py route hairpin, ssh -n, and safe-rm guards."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
