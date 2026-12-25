#!/usr/bin/env python3
"""Unit tests for the read-only Pi session trace harvester (synthetic fixtures)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import trace_harvester as th  # noqa: E402


def _usage(inp: int, out: int, cache_read: int, cache_write: int = 0) -> dict:
    return {"input": inp, "output": out, "cacheRead": cache_read, "cacheWrite": cache_write, "totalTokens": inp + out}


def _session(sid: str, model: str = "synthetic-model-1", provider: str = "synthetic") -> str:
    return json.dumps({"type": "session", "id": sid, "timestamp": "2026-01-01T00:00:00Z", "provider": provider, "model": model, "api": "messages"})


def _msg(role: str, content: list, usage: dict | None = None, stop: str | None = None) -> str:
    m: dict = {"role": role, "content": content}
    if usage is not None:
        m["usage"] = usage
    if stop is not None:
        m["stopReason"] = stop
    return json.dumps({"type": "message", "message": m})


def _write(tmpdir: str, name: str, lines: list[str]) -> Path:
    p = Path(tmpdir) / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _clean(sid: str = "sess-clean") -> list[str]:
    return [
        _session(sid),
        _msg("user", [{"type": "text", "text": "hello there"}]),
        _msg("assistant", [{"type": "toolCall", "name": "read_file", "text": "path"}], _usage(500, 20, 0, 400), "toolUse"),
        _msg("toolResult", [{"type": "text", "text": "file contents ok"}]),
        _msg("assistant", [{"type": "thinking", "thinking": "plan step"}, {"type": "toolCall", "name": "write_file", "text": "path"}], _usage(100, 30, 9000, 0), "toolUse"),
        _msg("toolResult", [{"type": "text", "text": "written ok"}]),
        _msg("assistant", [{"type": "thinking", "thinking": "wrap up reasoning"}, {"type": "text", "text": "All done, the task is complete."}], _usage(120, 40, 9500, 0), "stop"),
    ]


def _empty_stop(sid: str = "sess-empty-stop") -> list[str]:
    return [
        _session(sid),
        _msg("user", [{"type": "text", "text": "do a big thing"}]),
        _msg("assistant", [{"type": "text", "text": "working on it"}], _usage(400, 8, 0), "stop"),
        _msg("assistant", [{"type": "thinking", "thinking": "budget cut me off before any answer"}], _usage(5000, 0, 100), "stop"),
    ]


class TraceHarvesterTests(unittest.TestCase):
    def test_session_outcomes_and_tags(self) -> None:
        clean = th.summarize_text("\n".join(_clean()))
        self.assertEqual((clean.outcome, clean.failure_tags, clean.turns, clean.tool_calls, clean.tool_errors, clean.kv_drops, clean.empty_stops, clean.compaction_count, clean.session_id), ("pass", [], 3, 2, 0, 0, 0, 0, "sess-clean"))
        self.assertTrue(clean.cache_hit_ratio > 0.9 and clean.thinking_chars > 0 and clean.text_chars > 0)

        comp = th.summarize_text("\n".join([
            _session("sess-compaction"),
            json.dumps({"type": "compaction", "reason": "context_limit"}),
            json.dumps({"type": "compaction", "reason": "context_limit"}),
            _msg("user", [{"type": "text", "text": "long task"}]),
            _msg("assistant", [{"type": "text", "text": "starting"}], _usage(100, 10, 0), "stop"),
            _msg("assistant", [{"type": "text", "text": "middle"}], _usage(8192, 12, 0), "stop"),
            _msg("assistant", [{"type": "text", "text": "finishing the work now."}], _usage(8192, 14, 0), "stop"),
        ]))
        self.assertEqual((comp.compaction_count, comp.kv_drops), (2, 2))
        self.assertIn("compaction_kv_drop", comp.failure_tags)
        self.assertNotIn("kv_drop", comp.failure_tags)

        empty = th.summarize_text("\n".join(_empty_stop()))
        self.assertEqual((empty.empty_stops, empty.outcome), (1, "empty_stop"))
        self.assertIn("budget_empty_stop", empty.failure_tags)

        aborted = th.summarize_text("\n".join([
            _session("sess-aborted"),
            _msg("user", [{"type": "text", "text": "run a tool"}]),
            _msg("assistant", [{"type": "toolCall", "name": "exec", "text": "cmd"}], _usage(300, 15, 0), "toolUse"),
            _msg("assistant", [{"type": "thinking", "thinking": "user cancelled"}], _usage(320, 5, 800), "aborted"),
        ]))
        self.assertEqual((aborted.outcome, aborted.aborted_turns), ("aborted", 1))
        self.assertIn("aborted", aborted.failure_tags)

        terr = th.summarize_text("\n".join([
            _session("sess-tool-error"),
            _msg("assistant", [{"type": "toolCall", "name": "exec", "text": "cmd"}], _usage(200, 10, 0), "toolUse"),
            _msg("toolResult", [{"type": "toolResult", "isError": True, "text": "error: command failed"}]),
            _msg("assistant", [{"type": "text", "text": "recovered and finished"}], _usage(220, 12, 0), "stop"),
        ]))
        self.assertEqual(terr.tool_errors, 1)
        self.assertIn("tool_error", terr.failure_tags)

    def test_sanitization(self) -> None:
        out = th.sanitize_text("load /home/alice/project/file.py and /Users/bob/models/x.gguf")
        self.assertTrue("/home/alice" not in out and "/Users/bob" not in out and th.HOME_PLACEHOLDER in out)
        self.assertIn(th.TAILNET_IP_PLACEHOLDER, th.sanitize_text("peer 100.64.0.42 online"))
        for ip in ("10.0.0.5", "192.168.1.10", "172.16.9.9"):
            self.assertIn(th.PRIVATE_IP_PLACEHOLDER, th.sanitize_text(f"host {ip} up"))
        fake_sk = "sk-" + "test1234567890abcdef"
        self.assertNotIn(fake_sk, th.sanitize_text(f"key {fake_sk} end"))
        self.assertIn(th.TOKEN_PLACEHOLDER, th.sanitize_text("Authorization: Bearer abcDEf12345"))
        self.assertIn(th.TOKEN_PLACEHOLDER, th.sanitize_text("export TOKEN=ghp_abcdef0123456789"))
        ts = th.sanitize_text("connect to node.example.ts.net now")
        self.assertTrue("node.example.ts.net" not in ts and th.TAILNET_HOST_PLACEHOLDER in ts)
        safe = "src/models/foo.cpp and /usr/local/bin/tool and README.md and version 1.2.3.4"
        self.assertEqual(th.sanitize_text(safe), safe)
        dash = th.sanitize_text("session dir --home-alice-.t3-worktrees-proj--/s.jsonl and --Users-bob-src--/models/x.gguf")
        self.assertTrue("alice" not in dash and "bob" not in dash and "--" + th.HOME_PLACEHOLDER + "-" in dash)

    def test_export_resilience_and_non_finite(self) -> None:
        self.assertEqual(th.summarize_text("\n".join(["not json at all", "{}", "[]", "", _session("sess-mixed")])).session_id, "sess-mixed")
        for val, exp in (("1e999", 0), ("inf", 0), ("nan", 0), ("-inf", 0), ("not-a-number", 0), (" 42 ", 42), ("", 0), (True, 0), (None, 0)):
            self.assertEqual(th._as_int(val), exp)
        with tempfile.TemporaryDirectory() as td:
            lines = _clean("sess-truncated") + ['{"type": "message", "message": {"role": "assist']
            s, _ = th.summarize_file(_write(td, "s.jsonl", lines))
            self.assertEqual((s.session_id, s.outcome), ("sess-truncated", "pass"))
            first, second = _write(td, "a.jsonl", _clean("sess-a")), _write(td, "b.jsonl", _empty_stop("sess-b"))
            out_path = Path(td) / "nested" / "export.jsonl"
            self.assertEqual(th.main([str(first), str(second), "--out", str(out_path), "--include-traces"]), 0)
            records = [json.loads(line) for line in out_path.read_text(encoding="utf-8").strip().splitlines()]
            self.assertEqual((len(records), {r["session_id"] for r in records if "outcome" in r}), (4, {"sess-a", "sess-b"}))
            flat = Path(td) / "export.jsonl"
            th.main([str(first), "--out", str(flat)])
            self.assertEqual(list(Path(td).glob("*.tmp.*")), [])
            self.assertEqual(th.main([str(first), "--fail-on-regressions"]), 0)
            self.assertEqual(th.main([str(second), "--fail-on-regressions"]), 1)

            leak = _write(td, "leak.jsonl", [_session("sess-leak"), _msg("assistant", [{"type": "text", "text": "read /home/alice/secret.py via 100.64.0.42"}], _usage(100, 10, 0), "stop")])
            traces = Path(td) / "traces.jsonl"
            th.main([str(leak), "--out", str(traces), "--include-traces"])
            blob = traces.read_text(encoding="utf-8")
            self.assertTrue("/home/alice" not in blob and "100.64.0.42" not in blob and th.HOME_PLACEHOLDER in blob)

            sdir = Path(td) / "--home-alice-.t3-worktrees-proj--"
            sdir.mkdir()
            dsrc = _write(str(sdir), "dash.jsonl", [_session("sess-dash"), _msg("assistant", [{"type": "text", "text": "resume --home-alice-.t3-worktrees-proj-- then load --Users-bob-src--"}], _usage(100, 10, 0), "stop")])
            dtraces = Path(td) / "dtraces.jsonl"
            th.main([str(dsrc), "--out", str(dtraces), "--include-traces"])
            dblob = dtraces.read_text(encoding="utf-8")
            self.assertTrue("alice" not in dblob and "bob" not in dblob and th.HOME_PLACEHOLDER in dblob)

            nf = _write(td, "nf.jsonl", [_session("sess-nonfinite"), _msg("assistant", [{"type": "text", "text": "partial answer"}], {"input": "1e999", "output": "inf", "cacheRead": "nan", "cacheWrite": "0", "totalTokens": "0"}, "stop")])
            ns, nt = th.summarize_file(nf)
            self.assertEqual((ns.session_id, len(nt), nt[0].input_tokens, nt[0].output_tokens, nt[0].cache_read, nt[0].cache_write, nt[0].total_tokens), ("sess-nonfinite", 1, 0, 0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
