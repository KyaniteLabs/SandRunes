#!/usr/bin/env python3
"""Unit tests for fleet_ops.py route hairpin, ssh -n, and safe-rm guards."""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

import fleet_ops  # noqa: E402


class TestFleetOps(unittest.TestCase):
    def test_ssh_route_and_safe_rm_guards(self) -> None:
        self.assertTrue(fleet_ops.validate_ssh_args(["ssh", "-n", "host", "bash -s"], has_stdin=True))
        self.assertNotIn("-n", fleet_ops.build_ssh_cmd("user@192.0.2.10", "bash -s", use_stdin=True))
        self.assertIn("-n", fleet_ops.build_ssh_cmd("user@192.0.2.10", "uptime", use_stdin=False))

        sample = ("198.51.100.10 node-a linux active; direct 93.184.216.34:3912, tx 10 rx 10\n"
                  "198.51.100.11 node-b linux active; direct 10.0.0.44:41641, tx 10 rx 10\n"
                  "198.51.100.12 node-c linux active; relay \"lax\", tx 10 rx 10\n")
        for ip, ok, route in (("198.51.100.10", False, "wan_hairpin"), ("198.51.100.11", True, "direct_lan"), ("198.51.100.12", False, "relay")):
            r = fleet_ops.evaluate_overlay_route(sample, ip, size_bytes=2 * 1024**3)
            self.assertEqual((r["ok"], r["route"]), (ok, route))

        with tempfile.TemporaryDirectory() as td:
            src, dst = pathlib.Path(td) / "src", pathlib.Path(td) / "dst"
            src.mkdir()
            dst.mkdir()
            (src / "a.bin").write_bytes(b"hello")
            (dst / "a.bin").write_bytes(b"hello")
            m_src, m_dst = fleet_ops.sha256_tree(src), fleet_ops.sha256_tree(dst)
            ok, reasons = fleet_ops.verify_safe_to_remove(m_src, m_dst, [])
            self.assertTrue(ok, reasons)
            ok_s, r_s = fleet_ops.verify_safe_to_remove(m_src, m_dst, ["/other/link -> src/a.bin"])
            self.assertTrue(not ok_s and any("symlink" in x for x in r_s))
            (dst / "a.bin").write_bytes(b"DIFF!")
            ok_d, r_d = fleet_ops.verify_safe_to_remove(m_src, fleet_ops.sha256_tree(dst), [])
            self.assertTrue(not ok_d and any("manifest mismatch" in x for x in r_d))
            self.assertFalse(fleet_ops.verify_safe_to_remove([], [], [])[0])

    def test_parity_dereferences_symlinked_config_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            cfg_dir = root / "cfg"
            cfg_dir.mkdir()
            target_ok = cfg_dir / "target_routing_policy.json"
            target_ok.write_text("{}", encoding="utf-8")
            os.chmod(target_ok, 0o600)
            (cfg_dir / "routing_policy.json").symlink_to(target_ok.name)
            target_wide = cfg_dir / "target_open_policy.json"
            target_wide.write_text("{}", encoding="utf-8")
            os.chmod(target_wide, 0o644)
            (cfg_dir / "open_policy.json").symlink_to(target_wide.name)
            (cfg_dir / "broken_policy.json").symlink_to("does_not_exist.json")

            row = fleet_ops.probe_host({"name": "local-test", "ssh_target": "local", "config_dir": str(cfg_dir)}, ["routing_policy.json", "open_policy.json", "broken_policy.json"])
            self.assertTrue(row["ok"], row)
            tokens = dict(tok.split(":", 1) for tok in row["cfg"].split() if ":" in tok)
            self.assertEqual((tokens["routing_policy.json"], tokens["open_policy.json"], tokens["broken_policy.json"]), ("600", "644", "MISSING"))

            for fname, req, exp_rc, exp_ok in (("topo_ok.json", "routing_policy.json", 0, True), ("topo_bad.json", "open_policy.json", 1, False)):
                topo = root / fname
                topo.write_text(json.dumps({"expected_git_sha": "", "required_client_configs": [req], "hosts": [{"name": "local-test", "ssh_target": "local", "config_dir": str(cfg_dir)}]}), encoding="utf-8")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = fleet_ops.cmd_parity(argparse.Namespace(topology=str(topo), json=True))
                pl = json.loads(buf.getvalue())
                self.assertEqual((rc, pl["ok"]), (exp_rc, exp_ok), buf.getvalue())
                if not exp_ok:
                    self.assertTrue(any("open_policy.json mode 644" in f for f in pl["failures"]))


    def test_bounded_remote_cmd_guards(self) -> None:
        script = fleet_ops.build_bounded_remote_script("find /tmp -name foo", timeout_s=60)
        self.assertIn("REMOTE_PID=$$", script)
        self.assertIn("timeout 60 bash -lc", script)
        for bad_t in (0, -5, 3601):
            with self.assertRaises(ValueError):
                fleet_ops.build_bounded_remote_script("uptime", timeout_s=bad_t)
        with self.assertRaises(ValueError):
            fleet_ops.build_bounded_remote_script("   ", timeout_s=30)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = fleet_ops.cmd_bounded_cmd(
                argparse.Namespace(target="user@192.0.2.10", timeout_s=45, remote_cmd="uptime", dry_run=True)
            )
        pl = json.loads(buf.getvalue())
        self.assertEqual(rc, 0)
        self.assertIn("-n", pl["argv"])
        self.assertIn("REMOTE_PID=$$", pl["argv"][-1])
        self.assertIn("timeout 45", pl["argv"][-1])

    def test_load_topology_missing_and_invalid_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = pathlib.Path(td) / "absent_topology.json"
            with self.assertRaises(SystemExit) as ctx_m:
                fleet_ops.load_topology(missing)
            self.assertIn("fleet topology file not found", str(ctx_m.exception))

            bad_json = pathlib.Path(td) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx_j:
                fleet_ops.load_topology(bad_json)
            self.assertIn("invalid fleet topology JSON", str(ctx_j.exception))

            non_obj = pathlib.Path(td) / "list.json"
            non_obj.write_text("[]", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx_l:
                fleet_ops.load_topology(non_obj)
            self.assertIn("must be a JSON object", str(ctx_l.exception))


if __name__ == "__main__":
    unittest.main()
