#!/usr/bin/env python3
"""Tests for @swm_skill MDL compression, counterfactual gate, and auto-quarantine."""

from __future__ import annotations

from pathlib import Path
import stat
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import code_mode  # noqa: E402


class TestSWMSkills(unittest.TestCase):
    def test_mdl_counterfactual_and_auto_quarantine_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = code_mode.SWMSkillRegistry(registry_dir=Path(tmp) / "skills")

            @code_mode.swm_skill(
                "clamp_ctx",
                precondition=lambda st: isinstance(st, dict) and st.get("free_gib", 0) >= 4.0 and st.get("ctx", 0) > 0,
                postcondition=lambda before, after: isinstance(after, dict) and after.get("ctx", 0) <= before.get("max_ctx", 16384),
                description="Clamp ctx into safe budget",
            )
            def clamp_ctx(st: dict, *, force_bad: bool = False) -> dict:
                if force_bad:
                    return {**st, "ctx": st.get("max_ctx", 16384) * 2}
                return {**st, "ctx": min(st["ctx"], st.get("max_ctx", 16384))}

            traces = [
                {"step": i, "action": "clamp", "payload": "x" * 160}
                for i in range(4)
            ]
            pos_states = [
                {"free_gib": 8.0, "ctx": 32768, "max_ctx": 16384},
                {"free_gib": 6.0, "ctx": 8192, "max_ctx": 16384},
            ]
            neg_states = [
                {"free_gib": 1.0, "ctx": 8192, "max_ctx": 16384},
                {"free_gib": 8.0, "ctx": 0, "max_ctx": 16384},
            ]

            rec = reg.register(
                clamp_ctx,
                positive_traces=traces,
                positive_states=pos_states,
                counterfactual_states=neg_states,
            )
            self.assertEqual(rec["status"], "admitted")
            self.assertLess(rec["mdl_ratio"], 1.0)
            p = Path(tmp) / "skills" / "clamp_ctx.json"
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)

            out_ok = reg.execute_skill("clamp_ctx", pos_states[0])
            self.assertEqual(out_ok["ctx"], 16384)
            self.assertEqual(reg.get_record("clamp_ctx")["runs"], 1)

            with self.assertRaises(code_mode.SWMPostconditionError):
                reg.execute_skill("clamp_ctx", pos_states[0], force_bad=True)
            self.assertEqual(reg.get_record("clamp_ctx")["status"], "quarantined")

            # Subsequent execution refuses quarantined skill even with valid input.
            with self.assertRaises(code_mode.SWMPostconditionError):
                reg.execute_skill("clamp_ctx", pos_states[1])

    def test_mdl_gate_rejects_uncompressed_skill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = code_mode.SWMSkillRegistry(registry_dir=Path(tmp) / "skills")

            @code_mode.swm_skill(
                "noop_big",
                precondition=lambda st: bool(st.get("ok")),
                postcondition=lambda before, after: True,
            )
            def noop_big(st: dict) -> dict:
                return st

            with self.assertRaises(code_mode.SWMSkillError):
                reg.register(
                    noop_big,
                    positive_traces=[{"a": 1}, {"a": 2}],
                    positive_states=[{"ok": True}, {"ok": True}],
                    counterfactual_states=[{"ok": False}],
                )

    def test_counterfactual_gate_rejects_overbroad_precondition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = code_mode.SWMSkillRegistry(registry_dir=Path(tmp) / "skills")

            @code_mode.swm_skill(
                "too_broad",
                precondition=lambda st: True,
                postcondition=lambda before, after: True,
            )
            def too_broad(st: dict) -> dict:
                return st

            with self.assertRaises(code_mode.SWMSkillError):
                reg.register(
                    too_broad,
                    positive_traces=[{"pad": "a" * 512}, {"pad": "b" * 512}],
                    positive_states=[{"safe": True}, {"safe": True}],
                    counterfactual_states=[{"safe": False}],
                )


if __name__ == "__main__":
    unittest.main()
