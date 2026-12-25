#!/usr/bin/env python3
"""Tests for durable JSONL sessions, trajectory sources, and 2-role pairing URIs."""

from __future__ import annotations

from pathlib import Path
import stat
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import session_store  # noqa: E402


class TestDurableSessionsAndPairing(unittest.TestCase):
    def test_append_resume_cursor_and_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sessions"
            e1 = session_store.append_session_event("sess-1", "user", {"text": "Hello fleet"}, sessions_dir=sdir)
            e2 = session_store.append_session_event("sess-1", "router", {"node": "local"}, event_type="route", sessions_dir=sdir)
            e3 = session_store.append_session_event("sess-1", "systemone", {"choice": "fast", "output_tokens": 0}, event_type="decision", sessions_dir=sdir)
            e4 = session_store.append_session_event("sess-1", "assistant", {"text": "Hi there"}, sessions_dir=sdir)

            self.assertEqual([e1["seq"], e2["seq"], e3["seq"], e4["seq"]], [1, 2, 3, 4])
            self.assertEqual(stat.S_IMODE((sdir / "sess-1.jsonl").stat().st_mode), 0o600)

            resumed = session_store.read_session_events("sess-1", after_seq=2, sessions_dir=sdir)
            self.assertEqual([ev["seq"] for ev in resumed["events"]], [3, 4])
            self.assertEqual(resumed["next_seq"], 4)
            self.assertEqual(resumed["latest_seq"], 4)

            listed = session_store.list_sessions(sessions_dir=sdir)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["session_id"], "sess-1")
            self.assertEqual(listed[0]["title"], "Hello fleet")
            self.assertIn("systemone", listed[0]["sources"])

    def test_rejects_traversal_and_invalid_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sessions"
            with self.assertRaises(ValueError):
                session_store.append_session_event("../escape", "user", {"text": "x"}, sessions_dir=sdir)
            with self.assertRaises(ValueError):
                session_store.append_session_event("ok-id", "unknown-src", {"text": "x"}, sessions_dir=sdir)

    def test_pairing_uri_roundtrip_and_role_validation(self) -> None:
        for role in ("chat", "admin"):
            uri = session_store.build_pairing_uri(
                host="100.64.1.25",
                port=8090,
                role=role,
                token="sr_tok_test_1234567890",
                name="Studio Node",
                scheme="http",
            )
            self.assertTrue(uri.startswith("sandrunes://pair?"))
            parsed = session_store.parse_pairing_uri(uri)
            self.assertEqual(parsed["host"], "100.64.1.25")
            self.assertEqual(parsed["port"], 8090)
            self.assertEqual(parsed["role"], role)
            self.assertEqual(parsed["token"], "sr_tok_test_1234567890")
            self.assertEqual(parsed["name"], "Studio Node")
            self.assertEqual(parsed["address"], "http://100.64.1.25:8090")

        with self.assertRaises(ValueError):
            session_store.build_pairing_uri(host="100.64.1.25", port=8090, role="owner")
        with self.assertRaises(ValueError):
            session_store.parse_pairing_uri("http://100.64.1.25:8090/?role=chat")


if __name__ == "__main__":
    unittest.main()
