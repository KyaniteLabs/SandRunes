#!/usr/bin/env python3
"""Unit tests for operator_journey_gate.py static and runtime guardrails."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import operator_journey_gate as gate  # noqa: E402


class TestOperatorJourneyGate(unittest.TestCase):
    def test_utility_model_detection(self) -> None:
        self.assertTrue(gate.is_utility_model_name("router-d1-2b"))
        self.assertTrue(gate.is_utility_model_name("bge-reranker-v2-m3"))
        self.assertTrue(gate.is_utility_model_name("compaction gemma-4-E4B"))
        self.assertFalse(gate.is_utility_model_name("qwen4-35b-a3b"))
        self.assertFalse(gate.is_utility_model_name("minicpm5-15b-a2.5b"))

    def test_ui_static_contract_flags_defects_and_passes_fixed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            bad_html = d / "bad.html"
            bad_srv = d / "bad_srv.py"
            bad_html.write_text("S.selectedPeerId = ''; const x = peers.filter(p => !p.is_local);", encoding="utf-8")
            bad_srv.write_text("def stream(): pass", encoding="utf-8")
            bad_issues = gate.check_ui_static_contracts(bad_html, bad_srv)
            self.assertGreaterEqual(len(bad_issues), 5)

            good_html = d / "good.html"
            good_srv = d / "good_srv.py"
            good_html.write_text(
                "const _loopHost=true; S.selectedPeerId = '__auto__'; // #token= history.replaceState; route_meta badge; referrerPolicy:'same-origin'; state.autoCode&&state.loopbackClient; if(S.loading)return; S.runnerUrl==='http://127.0.0.1:8080'",
                encoding="utf-8",
            )
            good_srv.write_text(
                "ROLE_EXCLUDE = ('reranker', 'compaction'); # X-Sandrune-Routed-Model route_meta",
                encoding="utf-8",
            )
            self.assertEqual(gate.check_ui_static_contracts(good_html, good_srv), [])

    def test_cli_static_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            bad_cli = d / "sandrune"
            bad_mesh = d / "mesh.py"
            bad_cli.write_text("def cmd_chat(): pass", encoding="utf-8")
            bad_mesh.write_text("def is_valid_peer_id(): pass", encoding="utf-8")
            self.assertEqual(len(gate.check_cli_static_contracts(bad_cli, bad_mesh)), 2)

            good_cli = d / "sandrune_ok"
            good_mesh = d / "mesh_ok.py"
            good_cli.write_text("hdr = 'X-Sandrune-Routed-Model'", encoding="utf-8")
            good_mesh.write_text("def resolve_peer_for_chat(name): return name", encoding="utf-8")
            self.assertEqual(gate.check_cli_static_contracts(good_cli, good_mesh), [])


if __name__ == "__main__":
    unittest.main()
