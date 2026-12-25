#!/usr/bin/env python3
"""Unit tests for the SV-08 prefix-preserving context compactor."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import context_compactor as cc  # noqa: E402


def _msgs(*pairs):
    return [{"role": role, "content": content} for role, content in pairs]


class TestCompactMessages(unittest.TestCase):
    def test_schema_is_set(self):
        msgs = _msgs(("system", "sys"), ("user", "hello"))
        _, report = cc.compact_messages(msgs, max_chars=1000)
        self.assertEqual(report["schema"], "sandrune.context_compactor_sv08.v1")

    def test_system_prefix_byte_identical_under_tight_budget(self):
        prefix = [
            {"role": "system", "content": "You are SandRunes. " * 20},
            {"role": "system", "content": "Extra policy block."},
        ]
        middle = _msgs(*[("assistant", "step " + "x" * 200) for _ in range(6)])
        recent = _msgs(("user", "done?"), ("assistant", "yes"))
        msgs = prefix + middle + recent
        compacted, report = cc.compact_messages(msgs, max_chars=50, keep_recent_turns=2)
        self.assertTrue(report["prefix_preserved"])
        self.assertEqual(compacted[:2], prefix)
        self.assertEqual(compacted[0]["content"], prefix[0]["content"])

    def test_recent_turns_preserved(self):
        msgs = _msgs(
            ("system", "sys"),
            ("user", "a"),
            ("assistant", "b"),
            ("user", "c"),
            ("assistant", "d"),
            ("user", "e"),
            ("assistant", "f"),
        )
        compacted, report = cc.compact_messages(msgs, max_chars=30, keep_recent_turns=3)
        # The last keep_recent_turns messages must match the original tail verbatim.
        self.assertEqual(compacted[-3:], msgs[-3:])
        self.assertTrue(report["prefix_preserved"])

    def test_dedup_identical_older_tool_results(self):
        payload = "tool output " * 40
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": payload, "tool_call_id": "t1"},
            {"role": "assistant", "content": "calling"},
            {"role": "tool", "content": payload, "tool_call_id": "t2"},
            {"role": "assistant", "content": "more"},
            {"role": "user", "content": "next"},
        ]
        compacted, report = cc.compact_messages(msgs, max_chars=100000, keep_recent_turns=2)
        self.assertEqual(report["dedup_count"], 1)
        self.assertEqual(compacted[1]["content"], payload)
        dup = compacted[3]["content"]
        self.assertTrue(dup.startswith("[dedup sha256:"))
        self.assertIn("earlier_msg=1", dup)
        self.assertIn(f"chars={len(payload)}", dup)

    def test_dedup_does_not_touch_recent_tool(self):
        payload = "recent tool output"
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {"role": "tool", "content": payload, "tool_call_id": "t1"},
            {"role": "tool", "content": payload, "tool_call_id": "t2"},
        ]
        # Last two are recent (keep_recent_turns=2): duplicate must survive.
        compacted, report = cc.compact_messages(msgs, max_chars=100000, keep_recent_turns=2)
        self.assertEqual(report["dedup_count"], 0)
        self.assertEqual(compacted[-1]["content"], payload)

    def test_truncation_of_oversized_older_tool(self):
        content = "HEAD" + "." * 1992 + "TAIL"
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": content, "tool_call_id": "t1"},
            {"role": "user", "content": "hi"},
        ]
        compacted, report = cc.compact_messages(
            msgs, max_chars=200, max_tool_chars=100, keep_recent_turns=1
        )
        self.assertEqual(report["truncated_count"], 1)
        out = compacted[1]["content"]
        self.assertIn("[truncated 1900 chars]", out)
        self.assertTrue(out.startswith("HEAD"))
        self.assertTrue(out.endswith("TAIL"))

    def test_truncation_skipped_when_under_budget(self):
        content = "x" * 5000
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": content, "tool_call_id": "t1"},
            {"role": "user", "content": "hi"},
        ]
        compacted, report = cc.compact_messages(msgs, max_chars=100000, max_tool_chars=100)
        self.assertEqual(report["truncated_count"], 0)
        self.assertEqual(compacted[1]["content"], content)

    def test_folding_under_tight_budget(self):
        msgs = [
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "question one " * 2},
            {"role": "assistant", "content": "answer one " * 2},
            {"role": "user", "content": "question two " * 2},
            {"role": "tool", "content": "result two " * 2},
            {"role": "assistant", "content": "answer two " * 2},
            {"role": "user", "content": "question three"},
            {"role": "assistant", "content": "final answer"},
        ]
        compacted, report = cc.compact_messages(msgs, max_chars=10, keep_recent_turns=1)
        self.assertEqual(report["folded_turns"], 6)
        self.assertGreater(report["saved_chars"], 0)
        self.assertFalse(report["within_budget"])
        summary = compacted[1]
        self.assertIn("[compacted 6 turns: roles=", summary["content"])
        self.assertIn("assistant", summary["content"])
        self.assertIn("tool", summary["content"])
        self.assertEqual(compacted[0], msgs[0])
        self.assertEqual(compacted[-1], msgs[-1])
        self.assertTrue(report["prefix_preserved"])

    def test_noop_when_under_budget(self):
        msgs = _msgs(
            ("system", "sys"),
            ("user", "hello"),
            ("assistant", "hi there"),
            ("user", "bye"),
        )
        compacted, report = cc.compact_messages(msgs, max_chars=10000)
        self.assertEqual(compacted, msgs)
        self.assertEqual(report["saved_chars"], 0)
        self.assertEqual(report["dedup_count"], 0)
        self.assertEqual(report["truncated_count"], 0)
        self.assertEqual(report["folded_turns"], 0)
        self.assertTrue(report["prefix_preserved"])

    def test_original_list_not_mutated(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": "same", "tool_call_id": "t1"},
            {"role": "tool", "content": "same", "tool_call_id": "t2"},
            {"role": "user", "content": "go"},
        ]
        snapshot = json.dumps(msgs)
        cc.compact_messages(msgs, max_chars=10000)
        self.assertEqual(json.dumps(msgs), snapshot)

    def test_invalid_messages_type_raises(self):
        with self.assertRaises(ValueError):
            cc.compact_messages("not a list", max_chars=100)
        with self.assertRaises(ValueError):
            cc.compact_messages(None, max_chars=100)

    def test_invalid_max_chars_raises(self):
        msgs = _msgs(("user", "hi"))
        for bad in (0, -1, 3.5, "100", True):
            with self.assertRaises(ValueError):
                cc.compact_messages(msgs, max_chars=bad)

    def test_pin_system_false_allows_folding_system(self):
        msgs = [
            {"role": "system", "content": "policy " * 10},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ]
        compacted, report = cc.compact_messages(
            msgs, max_chars=5, keep_recent_turns=1, pin_system=False
        )
        self.assertEqual(report["folded_turns"], 2)
        self.assertIn("[compacted", compacted[0]["content"])
        self.assertFalse(report["prefix_preserved"])

    def test_unpaired_surrogate_does_not_crash(self):
        payload = "bad\ud800surrogate " * 5
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": payload, "tool_call_id": "t1"},
            {"role": "tool", "content": payload, "tool_call_id": "t2"},
            {"role": "user", "content": "done"},
        ]
        compacted, report = cc.compact_messages(msgs, max_chars=10000, keep_recent_turns=1)
        self.assertEqual(report["dedup_count"], 1)
        self.assertLess(report["after_chars"], report["before_chars"])
        self.assertTrue(report["within_budget"])
        self.assertTrue(compacted[2]["content"].startswith("[dedup sha256:"))

    def test_short_messages_never_inflated(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": "ok", "tool_call_id": "t1"},
            {"role": "tool", "content": "ok", "tool_call_id": "t2"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
        ]
        compacted, report = cc.compact_messages(
            msgs, max_chars=1, keep_recent_turns=1, max_tool_chars=1
        )
        self.assertEqual(compacted, msgs)
        self.assertEqual(report["after_chars"], report["before_chars"])
        self.assertEqual(report["saved_chars"], 0)
        self.assertEqual(report["dedup_count"], 0)
        self.assertEqual(report["truncated_count"], 0)
        self.assertEqual(report["folded_turns"], 0)
        self.assertFalse(report["within_budget"])

    def test_deepcopy_avoids_nested_aliasing(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ]
        compacted, _ = cc.compact_messages(msgs, max_chars=1000)
        compacted[1]["content"][0]["text"] = "mutated"
        self.assertEqual(msgs[1]["content"][0]["text"], "hello")


class TestCLI(unittest.TestCase):
    def _run_bytes(self, raw: bytes, max_chars: int, extra=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "msgs.json"
            path.write_bytes(raw)
            cmd = [
                sys.executable, "-m", "tools.sandrune.context_compactor",
                "--in", str(path), "--max-chars", str(max_chars),
            ] + (extra or [])
            return subprocess.run(
                cmd, cwd=str(REPO), capture_output=True, text=True, timeout=30
            )

    def _run(self, payload, max_chars, extra=None):
        return self._run_bytes(json.dumps(payload).encode("utf-8"), max_chars, extra=extra)

    def test_cli_json_output(self):
        payload = "duplicate tool payload " * 4
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": payload, "tool_call_id": "t1"},
            {"role": "tool", "content": payload, "tool_call_id": "t2"},
            {"role": "user", "content": "go"},
        ]
        proc = self._run(msgs, 100000, extra=["--json", "--keep-recent-turns", "1"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        report = data["report"]
        self.assertEqual(report["schema"], cc.SCHEMA)
        self.assertEqual(report["dedup_count"], 1)
        self.assertTrue(report["prefix_preserved"])
        self.assertTrue(report["within_budget"])
        self.assertGreater(report["saved_chars"], 0)
        self.assertEqual(len(data["messages"]), len(msgs))

    def test_cli_text_output_and_bad_input(self):
        msgs = _msgs(("user", "hi"))
        proc = self._run(msgs, 100)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("schema=sandrune.context_compactor_sv08.v1", proc.stdout)

        proc = self._run(msgs, 0)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("error:", proc.stderr)

    def test_cli_invalid_utf8_exits_2(self):
        proc = self._run_bytes(b"\xff\xfe\x00\x80", 100)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("error:", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    unittest.main()