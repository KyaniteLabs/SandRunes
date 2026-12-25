#!/usr/bin/env python3
"""Tests for @swm_skill MDL compression, counterfactual gate, and auto-quarantine."""

from __future__ import annotations

from pathlib import Path
import stat
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import code_mode  # noqa: E402


class TestSWMSkills(unittest.TestCase):
    def test_mdl_counterfactual_and_auto_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = code_mode.SWMSkillRegistry(registry_dir=Path(tmp) / "skills")

            @code_mode.swm_skill(
                "clamp_ctx",
                precondition=lambda st: isinstance(st, dict) and st.get("free_gib", 0) >= 4.0 and st.get("ctx", 0) > 0,
                postcondition=lambda before, after: isinstance(after, dict) and after.get("ctx", 0) <= before.get("max_ctx", 16384),
                description="Clamp ctx into safe budget",
            )
            def clamp_ctx(st: dict, *, force_bad: bool = False) -> dict:
                return {**st, "ctx": st.get("max_ctx", 16384) * 2 if force_bad else min(st["ctx"], st.get("max_ctx", 16384))}

            pos = [{"free_gib": 8.0, "ctx": 32768, "max_ctx": 16384}, {"free_gib": 6.0, "ctx": 8192, "max_ctx": 16384}]
            neg = [{"free_gib": 1.0, "ctx": 8192, "max_ctx": 16384}, {"free_gib": 8.0, "ctx": 0, "max_ctx": 16384}]
            rec = reg.register(clamp_ctx, positive_traces=[{"step": i, "action": "clamp", "payload": "x" * 160} for i in range(4)], positive_states=pos, counterfactual_states=neg)
            self.assertTrue(rec["status"] == "admitted" and rec["mdl_ratio"] < 1.0 and stat.S_IMODE((Path(tmp) / "skills" / "clamp_ctx.json").stat().st_mode) == 0o600)
            self.assertEqual((reg.execute_skill("clamp_ctx", pos[0])["ctx"], reg.get_record("clamp_ctx")["runs"]), (16384, 1))
            with self.assertRaises(code_mode.SWMPostconditionError):
                reg.execute_skill("clamp_ctx", pos[0], force_bad=True)
            self.assertEqual(reg.get_record("clamp_ctx")["status"], "quarantined")
            with self.assertRaises(code_mode.SWMPostconditionError):
                reg.execute_skill("clamp_ctx", pos[1])

            @code_mode.swm_skill("noop_big", precondition=lambda st: bool(st.get("ok")), postcondition=lambda before, after: True)
            def noop_big(st: dict) -> dict:
                return st

            with self.assertRaises(code_mode.SWMSkillError):
                reg.register(noop_big, positive_traces=[{"a": 1}, {"a": 2}], positive_states=[{"ok": True}, {"ok": True}], counterfactual_states=[{"ok": False}])

            @code_mode.swm_skill("too_broad", precondition=lambda st: True, postcondition=lambda before, after: True)
            def too_broad(st: dict) -> dict:
                return st

            with self.assertRaises(code_mode.SWMSkillError):
                reg.register(too_broad, positive_traces=[{"pad": "a" * 512}, {"pad": "b" * 512}], positive_states=[{"safe": True}, {"safe": True}], counterfactual_states=[{"safe": False}])


if __name__ == "__main__":
    unittest.main()
