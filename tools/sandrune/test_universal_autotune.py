#!/usr/bin/env python3
"""Tests for universal autotune discovery, CLI autoconfig/autotune/receipt, and Vulkan DB hooks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO / "tools" / "sandrune"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import silicon_receipt  # noqa: E402


class TestUniversalAutotuneAndReceipts(unittest.TestCase):
    def test_autotune_db_path_resolution(self) -> None:
        self.assertEqual(
            silicon_receipt.autotune_db_path({"XDG_CACHE_HOME": "/tmp/xc", "HOME": "/tmp/h"}, platform_name="linux"),
            "/tmp/xc/sandrune/autotune_db.json",
        )
        self.assertEqual(
            silicon_receipt.autotune_db_path({"HOME": "/tmp/h"}, platform_name="darwin"),
            "/tmp/h/.cache/sandrune/autotune_db.json",
        )
        self.assertEqual(
            silicon_receipt.autotune_db_path({"LOCALAPPDATA": "C:/AppData"}, platform_name="win32"),
            os.path.join("C:/AppData", "sandrune", "autotune_db.json"),
        )
        self.assertIsNone(silicon_receipt.autotune_db_path({}, platform_name="linux"))

    def test_receipt_sanitizer_blocks_leaks(self) -> None:
        for bad in (
            {"x": "/Users/alice/models"},
            {"x": "/home/bob/cache"},
            {"x": "192.168.1.50"},
            {"x": "aa:bb:cc:dd:ee:ff"},
        ):
            with self.assertRaises(ValueError):
                silicon_receipt.sanitize_and_validate_receipt(bad)

    def test_live_silicon_receipt_is_sanitized(self) -> None:
        receipt = silicon_receipt.make_receipt()
        self.assertEqual(receipt["schema"], "sandrune.silicon_receipt.v1")
        self.assertIn("os", receipt)
        self.assertIn("arch", receipt)
        self.assertIsInstance(receipt["simd_features"], list)
        self.assertIsInstance(receipt["gpu_backend"], list)
        self.assertEqual(receipt["autotune_db_path"], "sandrune/autotune_db.json")
        # Must never contain current username or home path.
        blob = json.dumps(receipt, sort_keys=True)
        self.assertNotIn("/Users/", blob)
        self.assertNotIn("/home/", blob)

    def test_cli_receipt_and_autotune_dry_run(self) -> None:
        cli = str(TOOLS_DIR / "sandrune")
        r1 = subprocess.run([sys.executable, cli, "receipt", "--json"], capture_output=True, text=True, check=True)
        data1 = json.loads(r1.stdout)
        self.assertEqual(data1["schema"], "sandrune.silicon_receipt.v1")

        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "receipt.json"
            subprocess.run([sys.executable, cli, "silicon-receipt", "--json", "--out", str(out_file)], check=True)
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8"))["schema"], "sandrune.silicon_receipt.v1")

        r2 = subprocess.run(
            [sys.executable, cli, "autotune", "--profile", "apple_agx_m1", "--dry-run", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data2 = json.loads(r2.stdout)
        self.assertEqual(data2["schema"], "sandrune.autotune_preview.v1")
        self.assertTrue(data2["dry_run"])
        self.assertGreater(data2["candidate_count"], 0)
        for cand in data2["candidates"]:
            self.assertEqual(cand["status"], "CANDIDATE_UNVERIFIED")
            self.assertEqual(cand["verdict"], "INCONCLUSIVE")

    def test_vulkan_default_autotune_db_discovery_and_optout_markers(self) -> None:
        vk_src = (REPO / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").read_text(encoding="utf-8")
        self.assertIn("SANDRUNE_DISABLE_AUTOTUNE_DB", vk_src)
        self.assertIn("XDG_CACHE_HOME", vk_src)
        self.assertIn("/sandrune/autotune_db.json", vk_src)
        self.assertIn("is_regular_file", vk_src)

    def test_cli_serve_wires_autoconfig_and_default_autotune_db(self) -> None:
        cli_src = (TOOLS_DIR / "sandrune").read_text(encoding="utf-8")
        self.assertIn("--autoconfig", cli_src)
        self.assertIn("autoconfig_serve", cli_src)
        self.assertIn("SANDRUNE_DISABLE_AUTOTUNE_DB", cli_src)
        self.assertIn("silicon_receipt", cli_src)


if __name__ == "__main__":
    unittest.main()
