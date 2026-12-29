#!/usr/bin/env python3
"""Unit tests for check_public_text.py (rules, redaction, disclosure)."""

from __future__ import annotations

import sys
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

sys.path.insert(0, str(_ts.SANDRUNE_DIR))
import check_public_text as cpt  # noqa: E402


class PublicTextRules(unittest.TestCase):
    def rules(self, text: str) -> list[str]:
        return sorted({f.rule for f in cpt.scan(text, "x")})

    def test_clean_text_has_no_finding(self):
        self.assertEqual(cpt.scan("docs: fix a typo in the README", "x"), [])

    def test_tracker_and_session_ids_block(self):
        f = cpt.scan("site/benchmarks.json (td-123abc) and sess_0123abcd", "x")
        self.assertEqual([x.rule for x in f], ["tracker id", "session id"])
        self.assertTrue(all(x.blocking for x in f))

    def test_world_label_and_handoff_document_block(self):
        self.assertIn("internal world label", self.rules("landed for World A today"))
        self.assertIn("handoff named as a document", self.rules("pieces tracked in the handoff:"))
        self.assertNotIn("handoff named as a document", self.rules("GOP framebuffer handoff"))

    def test_shared_range_literal_is_allowed_but_a_host_is_not(self):
        self.assertEqual(cpt.scan("Tailnet (100.64.0.0/10) peer discovery", "x"), [])
        self.assertEqual([x.rule for x in cpt.scan("bad 100.64.0.0/100", "x")], ["address inside the shared range"])
        f = cpt.scan("node at 100.64.0.2 is down", "x")
        self.assertEqual([x.rule for x in f], ["address inside the shared range"])
        self.assertNotIn("100.64.0.2", f[0].match)

    def test_tailnet_hostname_and_home_paths_block_and_redact(self):
        f_ts = cpt.scan("dial box.example.ts.net now", "x")
        self.assertEqual([x.rule for x in f_ts], ["tailnet hostname"])
        self.assertNotIn("example.ts.net", f_ts[0].match)
        self.assertIn("tailnet hostname", self.rules("dial BOX.EXAMPLE.TS.NET now"))
        f_hp = cpt.scan("copied from /Users/alice/x and /home/alice/y", "x")
        self.assertEqual([x.rule for x in f_hp], ["home path", "home path"])
        self.assertTrue(all("alice" not in x.match for x in f_hp))
        f_vol = cpt.scan("stored on /Volumes/Example/disk", "x")
        self.assertEqual([x.rule for x in f_vol], ["external volume path"])
        self.assertNotIn("Example", f_vol[0].match)

    def test_mail_outside_the_allowlist_blocks_and_is_redacted(self):
        f = cpt.scan("Co-authored-by: A Person <person@example.com>", "x")
        self.assertEqual([x.rule for x in f], ["mail address outside the allowlist"])
        self.assertEqual(f[0].match, "***@example.com")
        self.assertEqual(cpt.scan("<230916010+user@users.noreply.github.com> <a@kyanitelabs.tech>", "x"), [])

    def test_secret_shapes_block_and_are_redacted(self):
        f = cpt.scan("use ghp_" + "a" * 36 + " please", "x")
        self.assertEqual([x.rule for x in f], ["token-shaped string"])
        self.assertTrue(f[0].match.startswith("ghp_..."))
        self.assertNotIn("a" * 36, f[0].match)
        self.assertIn("private key material", self.rules("-----BEGIN RSA PRIVATE KEY-----"))

    def test_warnings_never_block(self):
        f = cpt.scan("mesh orchestration, item 4, an 8-seat plan, Tracking: 18341", "x")
        self.assertTrue(f)
        self.assertFalse(any(x.blocking for x in f))
        self.assertIn("tool advertisement footer", self.rules("<!-- codesmith:footer -->"))

    def test_empty_text_is_clean(self):
        self.assertEqual(cpt.scan("", "x"), [])

    def test_disclosure_line_is_required(self):
        self.assertTrue(cpt.missing_disclosure(""))
        self.assertTrue(cpt.missing_disclosure("## Summary\nno mention here"))
        self.assertFalse(cpt.missing_disclosure("- AI usage disclosure: YES - assistant wrote it"))
        self.assertFalse(cpt.missing_disclosure("AI Usage Disclosure - none"))


class FindingShape(unittest.TestCase):
    def test_finding_keeps_where_rule_and_severity(self):
        f = cpt.Finding("commit abc", "tracker id", "td-123456", True)
        self.assertEqual((f.where, f.rule, f.match, f.blocking), ("commit abc", "tracker id", "td-123456", True))


class LocalPreflightMode(unittest.TestCase):
    def test_local_text_requires_disclosure_and_blocks_leaks(self):
        missing = cpt.check_local_text(title="fix: clean docs", body="Updated docs.")
        self.assertIn("no AI usage disclosure line", {f.rule for f in missing if f.blocking})

        ok = cpt.check_local_text(
            title="fix: clean docs",
            body="Updated docs.\n\nAI usage disclosure: Drafted with AI assistance.",
            commits=["fix: clean docs"],
        )
        self.assertEqual([f for f in ok if f.blocking], [])

        leaked = cpt.check_local_text(
            title="fix: clean docs",
            body="See /Users/alice/work\nAI usage disclosure: yes",
        )
        self.assertIn("home path", {f.rule for f in leaked if f.blocking})

    def test_cli_body_file_exit_codes(self):
        import pathlib
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "pr.md"
            p.write_text("Clean body without disclosure.\n", encoding="utf-8")
            self.assertEqual(cpt.main(["--body-file", str(p), "--title", "fix: test"]), 1)
            p.write_text("Clean body.\n\nAI usage disclosure: Reviewed locally.\n", encoding="utf-8")
            self.assertEqual(cpt.main(["--body-file", str(p), "--title", "fix: test"]), 0)


if __name__ == "__main__":
    unittest.main()
