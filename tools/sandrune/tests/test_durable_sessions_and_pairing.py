#!/usr/bin/env python3
"""Tests for durable JSONL sessions, trajectory sources, and 2-role pairing URIs."""

from __future__ import annotations

import stat
import tempfile
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts  # noqa: F401
except ImportError:
    import _test_support as _ts  # noqa: F401
import session_store  # noqa: E402


class TestDurableSessionsAndPairing(unittest.TestCase):
    def test_append_resume_permissions_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sessions"
            evs = [
                session_store.append_session_event("sess-1", "user", {"text": "Hello fleet"}, sessions_dir=sdir),
                session_store.append_session_event("sess-1", "router", {"node": "local"}, event_type="route", sessions_dir=sdir),
                session_store.append_session_event("sess-1", "systemone", {"choice": "fast", "output_tokens": 0}, event_type="decision", sessions_dir=sdir),
                session_store.append_session_event("sess-1", "assistant", {"text": "Hi there"}, sessions_dir=sdir),
            ]
            self.assertEqual(([e["seq"] for e in evs], stat.S_IMODE((sdir / "sess-1.jsonl").stat().st_mode)), ([1, 2, 3, 4], 0o600))
            res = session_store.read_session_events("sess-1", after_seq=2, sessions_dir=sdir)
            self.assertEqual(([ev["seq"] for ev in res["events"]], res["next_seq"], res["latest_seq"]), ([3, 4], 4, 4))
            listed = session_store.list_sessions(sessions_dir=sdir)
            self.assertTrue(len(listed) == 1 and (listed[0]["session_id"], listed[0]["title"]) == ("sess-1", "Hello fleet") and "systemone" in listed[0]["sources"])
            for sid, src in (("../escape", "user"), ("ok-id", "unknown-src")):
                with self.assertRaises(ValueError):
                    session_store.append_session_event(sid, src, {"text": "x"}, sessions_dir=sdir)

    def test_pairing_uri_roundtrip_and_role_validation(self) -> None:
        for role in ("chat", "admin"):
            uri = session_store.build_pairing_uri(host="100.64.1.25", port=8090, role=role, token="sr_tok_test_1234567890", name="Studio Node", scheme="http")
            self.assertTrue(uri.startswith("sandrunes://pair?"))
            p = session_store.parse_pairing_uri(uri)
            self.assertEqual((p["host"], p["port"], p["role"], p["token"], p["name"], p["address"]), ("100.64.1.25", 8090, role, "sr_tok_test_1234567890", "Studio Node", "http://100.64.1.25:8090"))
        with self.assertRaises(ValueError):
            session_store.build_pairing_uri(host="100.64.1.25", port=8090, role="owner")
        with self.assertRaises(ValueError):
            session_store.parse_pairing_uri("http://100.64.1.25:8090/?role=chat")


if __name__ == "__main__":
    unittest.main()
