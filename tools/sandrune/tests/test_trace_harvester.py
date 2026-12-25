#!/usr/bin/env python3
"""
Unit tests for the read-only Pi session trace harvester.

Fixtures are entirely synthetic: no real usernames, hostnames, Tailnet / private
addresses, tokens or internal labels appear anywhere in this file or in its
generated data.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import trace_harvester as th  # noqa: E402


def _usage(inp: int, out: int, cache_read: int, cache_write: int = 0) -> dict:
    return {
        "input": inp,
        "output": out,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "totalTokens": inp + out,
    }


def _line(obj: dict) -> str:
    return json.dumps(obj)


def _session_line(session_id: str, model: str = "synthetic-model-1", provider: str = "synthetic") -> str:
    return _line(
        {
            "type": "session",
            "id": session_id,
            "timestamp": "2026-01-01T00:00:00Z",
            "provider": provider,
            "model": model,
            "api": "messages",
        }
    )


def _message(role: str, content: list, usage: dict | None = None, stop: str | None = None) -> str:
    message: dict = {"role": role, "content": content}
    if usage is not None:
        message["usage"] = usage
    if stop is not None:
        message["stopReason"] = stop
    return _line({"type": "message", "message": message})


def _write(tmpdir: str, name: str, lines: list[str]) -> Path:
    path = Path(tmpdir) / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _clean_session_lines(session_id: str = "sess-clean") -> list[str]:
    return [
        _session_line(session_id),
        _message("user", [{"type": "text", "text": "hello there"}]),
        _message(
            "assistant",
            [{"type": "toolCall", "name": "read_file", "text": "path"}],
            usage=_usage(500, 20, 0, 400),
            stop="toolUse",
        ),
        _message("toolResult", [{"type": "text", "text": "file contents ok"}]),
        _message(
            "assistant",
            [
                {"type": "thinking", "thinking": "plan step"},
                {"type": "toolCall", "name": "write_file", "text": "path"},
            ],
            usage=_usage(100, 30, 9000, 0),
            stop="toolUse",
        ),
        _message("toolResult", [{"type": "text", "text": "written ok"}]),
        _message(
            "assistant",
            [
                {"type": "thinking", "thinking": "wrap up reasoning"},
                {"type": "text", "text": "All done, the task is complete."},
            ],
            usage=_usage(120, 40, 9500, 0),
            stop="stop",
        ),
    ]


def _compaction_kv_drop_lines(session_id: str = "sess-compaction") -> list[str]:
    return [
        _session_line(session_id),
        _line({"type": "compaction", "reason": "context_limit"}),
        _line({"type": "compaction", "reason": "context_limit"}),
        _message("user", [{"type": "text", "text": "long task"}]),
        _message("assistant", [{"type": "text", "text": "starting"}], usage=_usage(100, 10, 0), stop="stop"),
        _message("assistant", [{"type": "text", "text": "middle"}], usage=_usage(8192, 12, 0), stop="stop"),
        _message(
            "assistant",
            [{"type": "text", "text": "finishing the work now."}],
            usage=_usage(8192, 14, 0),
            stop="stop",
        ),
    ]


def _budget_empty_stop_lines(session_id: str = "sess-empty-stop") -> list[str]:
    return [
        _session_line(session_id),
        _message("user", [{"type": "text", "text": "do a big thing"}]),
        _message("assistant", [{"type": "text", "text": "working on it"}], usage=_usage(400, 8, 0), stop="stop"),
        _message(
            "assistant",
            [{"type": "thinking", "thinking": "budget cut me off before any answer"}],
            usage=_usage(5000, 0, 100),
            stop="stop",
        ),
    ]


def _aborted_lines(session_id: str = "sess-aborted") -> list[str]:
    return [
        _session_line(session_id),
        _message("user", [{"type": "text", "text": "run a tool"}]),
        _message(
            "assistant",
            [{"type": "toolCall", "name": "exec", "text": "cmd"}],
            usage=_usage(300, 15, 0),
            stop="toolUse",
        ),
        _message(
            "assistant",
            [{"type": "thinking", "thinking": "user cancelled"}],
            usage=_usage(320, 5, 800),
            stop="aborted",
        ),
    ]


class CleanSessionTests(unittest.TestCase):
    def test_clean_multiturn_passes(self) -> None:
        summary = th.summarize_text("\n".join(_clean_session_lines()))
        self.assertEqual(summary.outcome, "pass")
        self.assertEqual(summary.failure_tags, [])
        self.assertGreater(summary.cache_hit_ratio, 0.9)
        self.assertEqual(summary.turns, 3)
        self.assertEqual(summary.tool_calls, 2)
        self.assertEqual(summary.tool_errors, 0)
        self.assertEqual(summary.kv_drops, 0)
        self.assertEqual(summary.empty_stops, 0)
        self.assertEqual(summary.compaction_count, 0)
        self.assertEqual(summary.session_id, "sess-clean")
        self.assertGreater(summary.thinking_chars, 0)
        self.assertGreater(summary.text_chars, 0)


class CompactionKvDropTests(unittest.TestCase):
    def test_compaction_and_kv_drops(self) -> None:
        summary = th.summarize_text("\n".join(_compaction_kv_drop_lines()))
        self.assertEqual(summary.compaction_count, 2)
        self.assertEqual(summary.kv_drops, 2)
        self.assertIn("compaction_kv_drop", summary.failure_tags)
        self.assertNotIn("kv_drop", summary.failure_tags)


class BudgetEmptyStopTests(unittest.TestCase):
    def test_budget_cutoff_empty_stop(self) -> None:
        summary = th.summarize_text("\n".join(_budget_empty_stop_lines()))
        self.assertEqual(summary.empty_stops, 1)
        self.assertEqual(summary.outcome, "empty_stop")
        self.assertIn("budget_empty_stop", summary.failure_tags)


class AbortedTests(unittest.TestCase):
    def test_aborted_final_turn(self) -> None:
        summary = th.summarize_text("\n".join(_aborted_lines()))
        self.assertEqual(summary.outcome, "aborted")
        self.assertEqual(summary.aborted_turns, 1)
        self.assertIn("aborted", summary.failure_tags)


class ToolErrorTests(unittest.TestCase):
    def test_tool_error_tagged(self) -> None:
        lines = [
            _session_line("sess-tool-error"),
            _message(
                "assistant",
                [{"type": "toolCall", "name": "exec", "text": "cmd"}],
                usage=_usage(200, 10, 0),
                stop="toolUse",
            ),
            _message(
                "toolResult",
                [{"type": "toolResult", "isError": True, "text": "error: command failed"}],
            ),
            _message("assistant", [{"type": "text", "text": "recovered and finished"}], usage=_usage(220, 12, 0), stop="stop"),
        ]
        summary = th.summarize_text("\n".join(lines))
        self.assertEqual(summary.tool_errors, 1)
        self.assertIn("tool_error", summary.failure_tags)


class SanitizerTests(unittest.TestCase):
    def test_home_paths_scrubbed(self) -> None:
        out = th.sanitize_text("load /home/alice/project/file.py and /Users/bob/models/x.gguf")
        self.assertNotIn("/home/alice", out)
        self.assertNotIn("/Users/bob", out)
        self.assertIn(th.HOME_PLACEHOLDER, out)

    def test_tailnet_and_private_ips_scrubbed(self) -> None:
        self.assertIn(th.TAILNET_IP_PLACEHOLDER, th.sanitize_text("peer 100.64.0.42 online"))
        self.assertIn(th.PRIVATE_IP_PLACEHOLDER, th.sanitize_text("host 10.0.0.5 up"))
        self.assertIn(th.PRIVATE_IP_PLACEHOLDER, th.sanitize_text("host 192.168.1.10 up"))
        self.assertIn(th.PRIVATE_IP_PLACEHOLDER, th.sanitize_text("host 172.16.9.9 up"))

    def test_tokens_scrubbed(self) -> None:
        fake_sk = "sk-" + "test1234567890abcdef"
        self.assertNotIn(fake_sk, th.sanitize_text(f"key {fake_sk} end"))
        self.assertIn(th.TOKEN_PLACEHOLDER, th.sanitize_text("Authorization: Bearer abcDEf12345"))
        self.assertIn(th.TOKEN_PLACEHOLDER, th.sanitize_text("export TOKEN=ghp_abcdef0123456789"))

    def test_tsnet_hosts_scrubbed(self) -> None:
        out = th.sanitize_text("connect to node.example.ts.net now")
        self.assertNotIn("node.example.ts.net", out)
        self.assertIn(th.TAILNET_HOST_PLACEHOLDER, out)

    def test_safe_content_preserved(self) -> None:
        safe = "src/models/foo.cpp and /usr/local/bin/tool and README.md and version 1.2.3.4"
        self.assertEqual(th.sanitize_text(safe), safe)

    def test_dash_encoded_pi_home_paths_scrubbed(self) -> None:
        out = th.sanitize_text(
            "session dir --home-alice-.t3-worktrees-proj--/s.jsonl "
            "and --Users-bob-src--/models/x.gguf"
        )
        self.assertNotIn("alice", out)
        self.assertNotIn("bob", out)
        self.assertIn("--" + th.HOME_PLACEHOLDER + "-", out)


class ExportAndResilienceTests(unittest.TestCase):
    def test_malformed_and_truncated_lines_never_crash(self) -> None:
        lines = _clean_session_lines("sess-truncated")
        lines.append('{"type": "message", "message": {"role": "assist')
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(tmpdir, "s.jsonl", lines)
            summary, _ = th.summarize_file(path)
            self.assertEqual(summary.session_id, "sess-truncated")
            self.assertEqual(summary.outcome, "pass")

    def test_garbage_lines_skipped(self) -> None:
        lines = ["not json at all", "{}", "[]", "", _session_line("sess-mixed")]
        summary = th.summarize_text("\n".join(lines))
        self.assertEqual(summary.session_id, "sess-mixed")

    def test_atomic_out_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            first = _write(tmpdir, "a.jsonl", _clean_session_lines("sess-a"))
            second = _write(tmpdir, "b.jsonl", _budget_empty_stop_lines("sess-b"))
            out_path = Path(tmpdir) / "nested" / "export.jsonl"
            code = th.main(
                [
                    str(first),
                    str(second),
                    "--out",
                    str(out_path),
                    "--include-traces",
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_path.is_file())
            raw = out_path.read_text(encoding="utf-8").strip().splitlines()
            records = [json.loads(line) for line in raw]
            self.assertEqual(len(records), 4)  # 2 summaries + 2 trace records
            summaries = [r for r in records if "outcome" in r]
            self.assertEqual({r["session_id"] for r in summaries}, {"sess-a", "sess-b"})

    def test_no_tmp_file_left_behind(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(tmpdir, "a.jsonl", _clean_session_lines())
            out_path = Path(tmpdir) / "export.jsonl"
            th.main([str(path), "--out", str(out_path)])
            leftovers = list(Path(tmpdir).glob("*.tmp.*"))
            self.assertEqual(leftovers, [])

    def test_fail_on_regressions_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            clean = _write(tmpdir, "clean.jsonl", _clean_session_lines("sess-ok"))
            self.assertEqual(th.main([str(clean), "--fail-on-regressions"]), 0)
            bad = _write(tmpdir, "bad.jsonl", _budget_empty_stop_lines("sess-bad"))
            self.assertEqual(th.main([str(bad), "--fail-on-regressions"]), 1)

    def test_trace_export_is_sanitized(self) -> None:
        lines = [
            _session_line("sess-leak"),
            _message(
                "assistant",
                [{"type": "text", "text": "read /home/alice/secret.py via 100.64.0.42"}],
                usage=_usage(100, 10, 0),
                stop="stop",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            src = _write(tmpdir, "leak.jsonl", lines)
            out_path = Path(tmpdir) / "traces.jsonl"
            th.main([str(src), "--out", str(out_path), "--include-traces"])
            blob = out_path.read_text(encoding="utf-8")
            self.assertNotIn("/home/alice", blob)
            self.assertNotIn("100.64.0.42", blob)
            self.assertIn(th.HOME_PLACEHOLDER, blob)

    def test_dash_encoded_pi_paths_scrubbed_in_export(self) -> None:
        lines = [
            _session_line("sess-dash"),
            _message(
                "assistant",
                [
                    {
                        "type": "text",
                        "text": "resume --home-alice-.t3-worktrees-proj-- then load --Users-bob-src--",
                    }
                ],
                usage=_usage(100, 10, 0),
                stop="stop",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            # Directory name mirrors Pi's dash-encoded session dir so the
            # exported source_path carries it too.
            session_dir = Path(tmpdir) / "--home-alice-.t3-worktrees-proj--"
            session_dir.mkdir()
            src = _write(str(session_dir), "dash.jsonl", lines)
            out_path = Path(tmpdir) / "traces.jsonl"
            th.main([str(src), "--out", str(out_path), "--include-traces"])
            blob = out_path.read_text(encoding="utf-8")
            self.assertNotIn("alice", blob)
            self.assertNotIn("bob", blob)
            self.assertIn(th.HOME_PLACEHOLDER, blob)


class NonFiniteUsageTests(unittest.TestCase):
    def test_as_int_safely_returns_zero_for_non_finite_values(self) -> None:
        self.assertEqual(th._as_int("1e999"), 0)
        self.assertEqual(th._as_int("inf"), 0)
        self.assertEqual(th._as_int("nan"), 0)
        self.assertEqual(th._as_int("-inf"), 0)
        self.assertEqual(th._as_int("not-a-number"), 0)
        self.assertEqual(th._as_int(" 42 "), 42)
        self.assertEqual(th._as_int(""), 0)
        self.assertEqual(th._as_int(True), 0)
        self.assertEqual(th._as_int(None), 0)

    def test_parse_lines_survives_non_finite_usage(self) -> None:
        lines = [
            _session_line("sess-nonfinite"),
            _message(
                "assistant",
                [{ "type": "text", "text": "partial answer"}],
                usage={
                    "input": "1e999",
                    "output": "inf",
                    "cacheRead": "nan",
                    "cacheWrite": "0",
                    "totalTokens": "0",
                },
                stop="stop",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(tmpdir, "s.jsonl", lines)
            summary, turns = th.summarize_file(path)
            self.assertEqual(summary.session_id, "sess-nonfinite")
            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0].input_tokens, 0)
            self.assertEqual(turns[0].output_tokens, 0)
            self.assertEqual(turns[0].cache_read, 0)
            self.assertEqual(turns[0].cache_write, 0)
            self.assertEqual(turns[0].total_tokens, 0)


if __name__ == "__main__":
    unittest.main()
