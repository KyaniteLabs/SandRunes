#!/usr/bin/env python3
"""Unit tests for deterministic SandRunes v1 benchmark SVG generator."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = REPO / "tools" / "sandrune" / "generate_benchmark_svgs.py"
CHARTS_DIR = REPO / "docs" / "sandrune" / "charts"

sys.path.insert(0, str(REPO / "tools" / "sandrune"))
import generate_benchmark_svgs as gbs  # noqa: E402


EXPECTED_FILES = (
    "v1-cross-silicon-speedup.svg",
    "v1-qwen35-7quant-pareto.svg",
    "v1-big-dense-and-vram.svg",
    "v1-dram-roofline-saturation.svg",
)


class TestGenerateBenchmarkSvgs(unittest.TestCase):
    def test_all_four_svgs_render_valid_xml_with_dark_mode_and_a11y(self) -> None:
        rendered = gbs.render_all()
        self.assertEqual(tuple(rendered.keys()), EXPECTED_FILES)
        leak_re = re.compile(
            "|".join((
                "/" + "Users/",
                "/" + "home/",
                ":" + "46810\\b",
                ":" + "46850\\b",
                r"\b" + "Wave" + r"\s+[0-9]+[A-Z]?\b",
                "t3[_-]" + "thread",
            )),
            re.IGNORECASE,
        )
        for name, svg in rendered.items():
            with self.subTest(svg=name):
                root = ET.fromstring(svg)
                self.assertTrue(root.tag.endswith("svg"))
                self.assertIn("viewBox", root.attrib)
                self.assertEqual(root.attrib.get("role"), "img")
                self.assertIn("prefers-color-scheme: dark", svg)
                self.assertIn("<title", svg)
                self.assertIn("<desc", svg)
                self.assertIsNone(leak_re.search(svg), f"Leak token found in {name}")

    def test_generator_is_deterministic_and_check_flag_detects_drift(self) -> None:
        first = gbs.render_all()
        second = gbs.render_all()
        self.assertEqual(first, second)

        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            res_w = subprocess.run(
                [sys.executable, str(SCRIPT), "--out-dir", str(td_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_w.returncode, 0, res_w.stderr)

            res_ok = subprocess.run(
                [sys.executable, str(SCRIPT), "--check", "--out-dir", str(td_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)

            target = td_path / EXPECTED_FILES[0]
            target.write_text(target.read_text(encoding="utf-8") + "<!-- drift -->\n", encoding="utf-8")
            res_bad = subprocess.run(
                [sys.executable, str(SCRIPT), "--check", "--out-dir", str(td_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("DRIFT", res_bad.stderr)

    def test_committed_charts_match_generator_and_key_numbers(self) -> None:
        for name in EXPECTED_FILES:
            self.assertTrue((CHARTS_DIR / name).is_file(), f"Missing committed chart: {name}")
        res = subprocess.run(
            [sys.executable, str(SCRIPT), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

        c1 = (CHARTS_DIR / "v1-cross-silicon-speedup.svg").read_text(encoding="utf-8")
        for token in ("3.24x", "2.54x", "2.38x", "2.29x", "2.00x", "1.64x", "1.37x", "1.19x", "1.10x"):
            self.assertIn(token, c1)

        c3 = (CHARTS_DIR / "v1-big-dense-and-vram.svg").read_text(encoding="utf-8")
        for token in ("-372 MiB", "-276 MiB", "-252 MiB", "23.4 GiB", "44.5 GiB", "1.845x", "2.148x"):
            self.assertIn(token, c3)

        c4 = (CHARTS_DIR / "v1-dram-roofline-saturation.svg").read_text(encoding="utf-8")
        for token in ("98.7%", "247.12", "95.4-98.5%", "84.11", "93.7%", "81.6%", "103.6%", "106.5"):
            self.assertIn(token, c4)


if __name__ == "__main__":
    unittest.main()
