#!/usr/bin/env python3
"""Unit tests for the SV-08 prefix-preserving context compactor."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import context_compactor as cc  # noqa: E402


def _msgs(*pairs):
    return [{"role": role, "content": content} for role, content in pairs]


class TestCompactMessages(unittest.TestCase):
    def test_prefix_recent_dedup_truncation_and_folding(self):
        prefix = [{"role": "system", "content": "You are SandRunes. " * 20}, {"role": "system", "content": "Extra policy block."}]
        msgs = prefix + _msgs(*[("assistant", "step " + "x" * 200) for _ in range(6)]) + _msgs(("user", "done?"), ("assistant", "yes"))
        c_p, r_p = cc.compact_messages(msgs, max_chars=50, keep_recent_turns=2)
        self.assertTrue(r_p["schema"] == "sandrune.context_compactor_sv08.v1" and r_p["prefix_preserved"] and c_p[:2] == prefix and c_p[0]["content"] == prefix[0]["content"])

        rec_msgs = _msgs(("system", "sys"), ("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d"), ("user", "e"), ("assistant", "f"))
        c_r, r_r = cc.compact_messages(rec_msgs, max_chars=30, keep_recent_turns=3)
        self.assertTrue(c_r[-3:] == rec_msgs[-3:] and r_r["prefix_preserved"])

        payload = "tool output " * 40
        d_msgs = [{"role": "system", "content": "sys"}, {"role": "tool", "content": payload, "tool_call_id": "t1"},
                  {"role": "assistant", "content": "calling"}, {"role": "tool", "content": payload, "tool_call_id": "t2"},
                  {"role": "assistant", "content": "more"}, {"role": "user", "content": "next"}]
        c_d, r_d = cc.compact_messages(d_msgs, max_chars=100000, keep_recent_turns=2)
        dup = c_d[3]["content"]
        self.assertTrue(r_d["dedup_count"] == 1 and c_d[1]["content"] == payload and dup.startswith("[dedup sha256:") and "earlier_msg=1" in dup and f"chars={len(payload)}" in dup)

        rt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"},
              {"role": "tool", "content": "recent tool output", "tool_call_id": "t1"},
              {"role": "tool", "content": "recent tool output", "tool_call_id": "t2"}]
        c_rt, r_rt = cc.compact_messages(rt, max_chars=100000, keep_recent_turns=2)
        self.assertTrue(r_rt["dedup_count"] == 0 and c_rt[-1]["content"] == "recent tool output")

        big = "HEAD" + "." * 1992 + "TAIL"
        t_msgs = [{"role": "system", "content": "sys"}, {"role": "tool", "content": big, "tool_call_id": "t1"}, {"role": "user", "content": "hi"}]
        c_t, r_t = cc.compact_messages(t_msgs, max_chars=200, max_tool_chars=100, keep_recent_turns=1)
        out = c_t[1]["content"]
        self.assertTrue(r_t["truncated_count"] == 1 and "[truncated 1900 chars]" in out and out.startswith("HEAD") and out.endswith("TAIL"))
        c_tu, r_tu = cc.compact_messages([{"role": "system", "content": "sys"}, {"role": "tool", "content": "x" * 5000, "tool_call_id": "t1"}, {"role": "user", "content": "hi"}], max_chars=100000, max_tool_chars=100)
        self.assertTrue(r_tu["truncated_count"] == 0 and c_tu[1]["content"] == "x" * 5000)

        f_msgs = [{"role": "system", "content": "policy"}, {"role": "user", "content": "question one " * 2},
                  {"role": "assistant", "content": "answer one " * 2}, {"role": "user", "content": "question two " * 2},
                  {"role": "tool", "content": "result two " * 2}, {"role": "assistant", "content": "answer two " * 2},
                  {"role": "user", "content": "question three"}, {"role": "assistant", "content": "final answer"}]
        c_f, r_f = cc.compact_messages(f_msgs, max_chars=10, keep_recent_turns=1)
        self.assertTrue(r_f["folded_turns"] == 6 and r_f["saved_chars"] > 0 and not r_f["within_budget"] and r_f["prefix_preserved"])
        self.assertTrue("[compacted 6 turns: roles=" in c_f[1]["content"] and "assistant" in c_f[1]["content"] and "tool" in c_f[1]["content"])
        self.assertTrue(c_f[0] == f_msgs[0] and c_f[-1] == f_msgs[-1])

    def test_noop_immutability_edge_cases_and_validation(self):
        noop = _msgs(("system", "sys"), ("user", "hello"), ("assistant", "hi there"), ("user", "bye"))
        c_n, r_n = cc.compact_messages(noop, max_chars=10000)
        self.assertEqual((c_n, r_n["saved_chars"], r_n["dedup_count"], r_n["truncated_count"], r_n["folded_turns"], r_n["prefix_preserved"]), (noop, 0, 0, 0, 0, True))

        orig = [{"role": "system", "content": "sys"}, {"role": "tool", "content": "same", "tool_call_id": "t1"}, {"role": "tool", "content": "same", "tool_call_id": "t2"}, {"role": "user", "content": "go"}]
        snap = json.dumps(orig)
        cc.compact_messages(orig, max_chars=10000)
        self.assertEqual(json.dumps(orig), snap)

        for bad_msgs in ("not a list", None):
            with self.assertRaises(ValueError):
                cc.compact_messages(bad_msgs, max_chars=100)
        for bad in (0, -1, 3.5, "100", True):
            with self.subTest(max_chars=bad), self.assertRaises(ValueError):
                cc.compact_messages(_msgs(("user", "hi")), max_chars=bad)

        c_np, r_np = cc.compact_messages([{"role": "system", "content": "policy " * 10}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], max_chars=5, keep_recent_turns=1, pin_system=False)
        self.assertTrue(r_np["folded_turns"] == 2 and "[compacted" in c_np[0]["content"] and not r_np["prefix_preserved"])

        sur = "bad\ud800surrogate " * 5
        c_s, r_s = cc.compact_messages([{"role": "system", "content": "sys"}, {"role": "tool", "content": sur, "tool_call_id": "t1"}, {"role": "tool", "content": sur, "tool_call_id": "t2"}, {"role": "user", "content": "done"}], max_chars=10000, keep_recent_turns=1)
        self.assertTrue(r_s["dedup_count"] == 1 and r_s["after_chars"] < r_s["before_chars"] and r_s["within_budget"] and c_s[2]["content"].startswith("[dedup sha256:"))

        short = [{"role": "system", "content": "sys"}, {"role": "tool", "content": "ok", "tool_call_id": "t1"}, {"role": "tool", "content": "ok", "tool_call_id": "t2"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
        c_sh, r_sh = cc.compact_messages(short, max_chars=1, keep_recent_turns=1, max_tool_chars=1)
        self.assertEqual((c_sh, r_sh["after_chars"], r_sh["saved_chars"], r_sh["dedup_count"], r_sh["truncated_count"], r_sh["folded_turns"], r_sh["within_budget"]), (short, r_sh["before_chars"], 0, 0, 0, 0, False))

        nested = [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "hello"}]}]
        c_dc, _ = cc.compact_messages(nested, max_chars=1000)
        c_dc[1]["content"][0]["text"] = "mutated"
        self.assertEqual(nested[1]["content"][0]["text"], "hello")


class TestCLI(unittest.TestCase):
    def _run_bytes(self, raw: bytes, max_chars: int, extra=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "msgs.json"
            path.write_bytes(raw)
            return subprocess.run([sys.executable, "-m", "tools.sandrune.context_compactor", "--in", str(path), "--max-chars", str(max_chars), *(extra or [])], cwd=str(_ts.REPO_ROOT), capture_output=True, text=True, timeout=30)

    def test_cli_outputs_and_errors(self):
        payload = "duplicate tool payload " * 4
        msgs = [{"role": "system", "content": "sys"}, {"role": "tool", "content": payload, "tool_call_id": "t1"}, {"role": "tool", "content": payload, "tool_call_id": "t2"}, {"role": "user", "content": "go"}]
        pj = self._run_bytes(json.dumps(msgs).encode("utf-8"), 100000, extra=["--json", "--keep-recent-turns", "1"])
        data = json.loads(pj.stdout)
        rep = data["report"]
        self.assertEqual((pj.returncode, rep["schema"], rep["dedup_count"], rep["prefix_preserved"], rep["within_budget"], len(data["messages"])), (0, cc.SCHEMA, 1, True, True, len(msgs)), pj.stderr)
        self.assertGreater(rep["saved_chars"], 0)

        hi = json.dumps(_msgs(("user", "hi"))).encode("utf-8")
        pt = self._run_bytes(hi, 100)
        self.assertTrue(pt.returncode == 0 and "schema=sandrune.context_compactor_sv08.v1" in pt.stdout, pt.stderr)
        p1 = self._run_bytes(hi, 0)
        self.assertTrue(p1.returncode == 1 and "error:" in p1.stderr)
        p2 = self._run_bytes(b"\xff\xfe\x00\x80", 100)
        self.assertTrue(p2.returncode == 2 and "error:" in p2.stderr and "Traceback" not in p2.stderr)


if __name__ == "__main__":
    unittest.main()
