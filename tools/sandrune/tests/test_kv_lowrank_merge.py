#!/usr/bin/env python3
"""Unit tests for KV-14 low-rank KV projection and cold token-merging planner."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))
from tools.sandrune import kv_lowrank_merge as mod  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = mod.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestLowRankPlanning(unittest.TestCase):
    def test_byte_math_gates_and_vram(self) -> None:
        p = mod.plan_lowrank_kv_projection(n_layers=32, n_kv_heads=8, head_dim=128, seq_len=4096, rank_k=32, rank_v=32, dtype_bytes=2)
        slots = 32 * 8
        eb, elr, ep = 2 * slots * 4096 * 128 * 2, slots * 4096 * 64 * 2, slots * 2 * 128 * 64 * 2
        self.assertEqual((p["schema"], p["baseline_bytes"], p["lowrank_kv_bytes"], p["projection_overhead_bytes"], p["net_bytes"], p["saved_bytes"]),
                         (mod.SCHEMA, eb, elr, ep, elr + ep, eb - elr - ep))
        self.assertAlmostEqual(p["kv_compression_ratio"], eb / (elr + ep), places=12)
        self.assertAlmostEqual(p["raw_kv_compression_ratio"], eb / elr, places=12)
        self.assertTrue(1 < p["break_even_seq_len"] < 4096)

        pa = mod.plan_lowrank_kv_projection(n_layers=16, n_kv_heads=4, head_dim=64, seq_len=2048, rank_k=24, rank_v=16, dtype_bytes=2, proj_dtype_bytes=4, batch_size=2)
        s2 = 16 * 4
        self.assertEqual((pa["lowrank_k_bytes"], pa["lowrank_v_bytes"], pa["proj_k_bytes"], pa["proj_v_bytes"], pa["net_bytes"]),
                         (s2 * 2 * 2048 * 24 * 2, s2 * 2 * 2048 * 16 * 2, s2 * 2 * 64 * 24 * 4, s2 * 2 * 64 * 16 * 4, pa["lowrank_kv_bytes"] + pa["projection_overhead_bytes"]))
        self.assertGreater(pa["kv_compression_ratio"], 1.0)

        for kw, exp_st, exp_prom, exp_rsn in (
            ({}, mod.STATUS_HOLD_UNVERIFIED, False, None),
            ({"kld_measured": 0.02, "niah_measured": 0.98}, mod.STATUS_PASS, True, None),
            ({"kld_measured": 0.02, "niah_measured": None}, mod.STATUS_HOLD_UNVERIFIED, False, None),
            ({"kld_measured": 0.09, "niah_measured": 0.99}, mod.STATUS_FAIL_QUALITY_GATE, False, "kld_exceeded"),
            ({"kld_measured": 0.01, "niah_measured": 0.80}, mod.STATUS_FAIL_QUALITY_GATE, False, "niah_below_min"),
            ({"kld_measured": 0.01, "niah_measured": 0.99, "vram_budget_mib": 1024.0}, mod.STATUS_PASS, True, None),
            ({"kld_measured": 0.01, "niah_measured": 0.99, "vram_budget_mib": 0.1}, mod.STATUS_FAIL_VRAM_BUDGET, False, None),
        ):
            r = mod.plan_lowrank_kv_projection(n_layers=8, n_kv_heads=4, head_dim=64, seq_len=1024, rank_k=16, rank_v=16, **kw)
            self.assertEqual((r["status"], r["promoted"]), (exp_st, exp_prom))
            if exp_rsn:
                self.assertEqual(r["quality_gate"]["reason"], exp_rsn)
        self.assertEqual(mod.plan_lowrank_kv_projection(n_layers=4, n_kv_heads=4, head_dim=128, seq_len=86, rank_k=32, rank_v=32, dtype_bytes=2)["break_even_seq_len"], 86)

    def test_rejections(self) -> None:
        base = dict(n_layers=4, n_kv_heads=4, head_dim=64, seq_len=1024, rank_k=16, rank_v=16, dtype_bytes=2)
        bad = (
            *((dict(rank_k=rk, rank_v=rv)) for rk, rv in ((64, 16), (80, 16), (16, 64), (16, 65))),
            {"head_dim": 128, "seq_len": 32, "rank_k": 32, "rank_v": 32},
            {"head_dim": 128, "seq_len": 85, "rank_k": 32, "rank_v": 32},
            {"vram_budget_mib": 1.1e6}, {"n_layers": 0}, {"n_layers": -1}, {"n_layers": True},
            {"n_layers": 10**400}, {"n_layers": mod.MAX_INT32 + 1}, {"n_kv_heads": False},
            {"head_dim": 1}, {"seq_len": 0}, {"rank_k": 0}, {"rank_v": -2}, {"dtype_bytes": 0},
            {"dtype_bytes": 17}, {"proj_dtype_bytes": 0}, {"batch_size": 0},
            {"kld_measured": math.nan}, {"niah_measured": 1.2},
        )
        for ov in bad:
            with self.subTest(ov=ov), self.assertRaises(ValueError):
                mod.plan_lowrank_kv_projection(**{**base, **ov})


class TestLowRankReconstruction(unittest.TestCase):
    def test_recon_passes_failures_and_edge_cases(self) -> None:
        down2, up2 = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        r = mod.verify_lowrank_reconstruction([[1.0, 2.0, 0.0, 0.0], [-3.0, 0.5, 0.0, 0.0], [0.25, -1.5, 0.0, 0.0]], down2, up2, max_rel_l2=0.01)
        self.assertEqual((r["status"], r["passed"], r["finite"]), (mod.STATUS_PASS, True, True))
        self.assertAlmostEqual(r["rel_l2"], 0.0, places=12)
        self.assertAlmostEqual(r["max_abs_err"], 0.0, places=12)
        eye = [[1.0, 0.0], [0.0, 1.0]]
        self.assertEqual(mod.verify_lowrank_reconstruction([[3.0, -4.0], [1.0, 2.0]], eye, eye, max_rel_l2=1e-9)["rel_l2"], 0.0)
        re_ = mod.verify_lowrank_reconstruction([[1.0, 2.0]], [[1.0], [0.0]], [[1.0, 0.0]], max_rel_l2=0.10)
        self.assertEqual((re_["status"], re_["passed"], re_["finite"], re_["reason"]), (mod.STATUS_FAIL_RECON_ERR, False, True, "rel_l2_exceeded"))
        self.assertAlmostEqual(re_["rel_l2"], math.sqrt(4.0 / 5.0), places=12)
        self.assertEqual(mod.verify_lowrank_reconstruction([[0.0, 0.0], [0.0, 0.0]], [[1.0], [0.0]], [[1.0, 0.0]])["status"], mod.STATUS_PASS)
        rm = mod.verify_lowrank_reconstruction([[0.0, 0.0], [1.0, 0.0]], [[0.0], [1.0]], [[1.0, 0.0]])
        self.assertEqual(rm["status"], mod.STATUS_FAIL_RECON_ERR)
        self.assertAlmostEqual(rm["rel_l2"], 1.0, places=12)
        ru = mod.verify_lowrank_reconstruction([[1e-200, 0.0]], [[1e12], [0.0]], [[1e12, 0.0]])
        self.assertTrue(ru["status"] == mod.STATUS_FAIL_RECON_ERR and ru["finite"] and ru["rel_l2"] > 1e20 and isinstance(mod.dumps_strict_json(ru), str))
        rb = mod.verify_lowrank_reconstruction([[1e12, 1e12]], [[1.0], [0.0]], [[1.0, 0.0]], max_rel_l2=0.10)
        self.assertTrue(rb["status"] == mod.STATUS_FAIL_RECON_ERR and isinstance(mod.dumps_strict_json(rb), str))

    def test_recon_rejections(self) -> None:
        eye = [[1.0, 0.0], [0.0, 1.0]]
        bad_calls = (
            ([[1.0, 2.0]], [[1.0]], [[1.0, 0.0]]), ([[1.0, 2.0]], [[1.0], [0.0]], [[1.0, 0.0], [0.0, 1.0]]),
            ([[1.0, 2.0]], [[1.0], [0.0]], [[1.0]]), ([[1.0, 2.0], [3.0]], [[1.0], [0.0]], [[1.0, 0.0]]),
            ([], [[1.0]], [[1.0]]), ([[1.0, 2.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
            *(([[b, 0.0]], eye, eye) for b in (True, False, math.nan, math.inf, -math.inf, 10**400, 1e13, "1")),
        )
        for args in bad_calls:
            with self.subTest(args=repr(args)[:32]), self.assertRaises(ValueError):
                mod.verify_lowrank_reconstruction(*args)
        for tol in (0.0, -0.1):
            with self.assertRaises(ValueError):
                mod.verify_lowrank_reconstruction([[1.0, 0.0]], eye, eye, max_rel_l2=tol)


class TestColdTokenMerging(unittest.TestCase):
    def test_merge_behavior_strategies_and_gates(self) -> None:
        keys = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.1], [1.0, 0.11], [0.2, 1.0], [-1.0, 0.0]]
        vals = [[10.0, 0.0], [0.0, 20.0], [1.0, 2.0], [3.0, 6.0], [5.0, 5.0], [99.0, 99.0]]
        sc = [0.5, 0.4, 0.1, 0.3, 0.2, 0.8]
        r = mod.merge_cold_kv_tokens(keys, vals, sc, n_sink=1, n_recent=1, target_tokens=4)
        self.assertEqual((r["schema"], r["original_tokens"], r["merged_tokens"], r["n_merges"], r["sink_preserved"], r["recent_preserved"], r["status"], r["promoted"]),
                         (mod.SCHEMA, 6, 4, 2, True, True, mod.STATUS_HOLD_UNVERIFIED, False))
        self.assertEqual((r["merged_keys"][0], r["merged_values"][0], r["merged_scores"][0], r["merged_keys"][-1], r["merged_values"][-1], r["merged_scores"][-1]),
                         (keys[0], vals[0], sc[0], keys[-1], vals[-1], sc[-1]))
        self.assertAlmostEqual(r["total_mass_after"], r["total_mass_before"], places=12)
        self.assertLessEqual(r["mass_abs_diff"], 1e-12)

        ra = mod.merge_cold_kv_tokens([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, -1.0]], [[9.0, 9.0], [2.0, 4.0], [6.0, 12.0], [8.0, 8.0]], [1.0, 0.25, 0.75, 1.0], n_sink=1, n_recent=1, target_tokens=3)
        self.assertEqual(ra["merge_groups"], [[1, 2]])
        for got, exp in ((ra["merged_values"][1][0], 5.0), (ra["merged_values"][1][1], 10.0), (ra["merged_scores"][1], 1.0)):
            self.assertAlmostEqual(got, exp, places=12)

        kc, vc, scc = [[9.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 9.0]], [[float(i), 0.0] for i in range(5)], [1.0, 0.2, 0.2, 0.2, 1.0]
        gr = mod.merge_cold_kv_tokens(kc, vc, scc, n_sink=1, n_recent=1, target_tokens=4, strategy="cosine_global")
        ar = mod.merge_cold_kv_tokens(kc, vc, scc, n_sink=1, n_recent=1, target_tokens=4, strategy="cosine_adjacent")
        self.assertEqual((gr["merge_events"][0]["orig_indices"], ar["merge_events"][0]["orig_indices"]), ([1, 3], [1, 2]))
        self.assertAlmostEqual(gr["merge_events"][0]["cosine_similarity"], 1.0, places=12)
        self.assertAlmostEqual(ar["merge_events"][0]["cosine_similarity"], 0.0, places=12)

        t1 = mod.merge_cold_kv_tokens([[1.0, 0.0]] * 4, [[1.0], [2.0], [3.0], [4.0]], [0.5, 0.5, 0.1, 0.1], n_sink=0, n_recent=0, target_tokens=3)
        self.assertTrue(t1 == mod.merge_cold_kv_tokens([[1.0, 0.0]] * 4, [[1.0], [2.0], [3.0], [4.0]], [0.5, 0.5, 0.1, 0.1], n_sink=0, n_recent=0, target_tokens=3) and t1["merge_events"][0]["orig_indices"] == [2, 3])
        rz = mod.merge_cold_kv_tokens([[1.0, 0.0]] * 3, [[10.0], [2.0], [6.0]], [0.0, 0.0, 0.0], n_sink=1, n_recent=0, target_tokens=2)
        self.assertAlmostEqual(rz["merged_values"][1][0], 4.0, places=12)
        self.assertEqual((rz["total_mass_before"], rz["total_mass_after"]), (0.0, 0.0))
        rn = mod.merge_cold_kv_tokens([[1.0, 0.0], [0.0, 1.0]], [[2.0], [3.0]], [0.4, 0.6], n_sink=0, n_recent=0, target_tokens=2)
        self.assertEqual((rn["n_merges"], rn["merged_keys"], rn["sink_preserved"], rn["recent_preserved"]), (0, [[1.0, 0.0], [0.0, 1.0]], True, True))

        for kld, niah, exp_st, exp_p in (
            (None, None, mod.STATUS_HOLD_UNVERIFIED, False), (0.01, None, mod.STATUS_HOLD_UNVERIFIED, False),
            (None, 0.99, mod.STATUS_HOLD_UNVERIFIED, False), (0.01, 0.99, mod.STATUS_PASS, True),
            (0.05, 0.95, mod.STATUS_PASS, True), (0.06, 0.99, mod.STATUS_FAIL_QUALITY_GATE, False),
            (0.01, 0.94, mod.STATUS_FAIL_QUALITY_GATE, False), (0.08, 0.80, mod.STATUS_FAIL_QUALITY_GATE, False),
        ):
            r = mod.merge_cold_kv_tokens([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0]], [[1.0], [2.0], [3.0]], [0.5, 0.2, 0.3], n_sink=1, n_recent=0, target_tokens=2, kld_measured=kld, kld_max=0.05, niah_measured=niah, niah_min=0.95)
            self.assertEqual((r["status"], r["promoted"]), (exp_st, exp_p))

    def test_merge_rejects_invalid_bounds(self) -> None:
        k, v, s = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [[1.0], [2.0], [3.0]], [0.1, 0.2, 0.3]
        for args, kw in (
            ((k, v, s), dict(n_sink=2, n_recent=2, target_tokens=3)), ((k, v, s), dict(n_sink=1, n_recent=1, target_tokens=1)),
            ((k, v, s), dict(n_sink=1, n_recent=1, target_tokens=4)), ((k, v, [-0.1, 0.2, 0.3]), dict(n_sink=0, n_recent=0, target_tokens=2)),
            ((k, v[:2], s), dict(n_sink=0, n_recent=0, target_tokens=2)), ((k, v, s[:2]), dict(n_sink=0, n_recent=0, target_tokens=2)),
            ((k, v, s), dict(n_sink=0, n_recent=0, target_tokens=2, strategy="bad")),
        ):
            with self.assertRaises(ValueError):
                mod.merge_cold_kv_tokens(*args, **kw)


class TestHardeningJsonAndCLI(unittest.TestCase):
    def test_strict_json_rejections(self) -> None:
        for raw in ('{"a": 1, "a": 2}', '{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e400}', '{"x": -1e400}', '{"x": 1e13}',
                    '{"x": ' + "1" + "0" * 400 + '}', '{"x": ' + "1" + "0" * 5000 + '}', b"\xef\xbb\xbf{}", "\ufeff{}", b"\xff\xfe",
                    '{"a\\u0000b": 1}', '{"a": "hi\\u0007"}', '{"a": "hi\\n"}', "[" * 70 + "1" + "]" * 70, "[" * 1500 + "1" + "]" * 1500):
            with self.subTest(raw=repr(raw)[:24]), self.assertRaises(ValueError):
                mod.loads_strict_json(raw)
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                mod.dumps_strict_json({"bad": bad})
        out = mod.dumps_strict_json({"ok": "sandrune"})
        self.assertTrue(out.isascii() and json.loads(out) == {"ok": "sandrune"})

    def test_cli_roundtrips_and_errors(self) -> None:
        rc, out, err = _run_cli(["lowrank", "--n-layers", "16", "--n-kv-heads", "8", "--head-dim", "128", "--seq-len", "4096", "--rank-k", "32", "--rank-v", "32", "--kld-measured", "0.02", "--niah-measured", "0.98", "--json"])
        doc = json.loads(out)
        self.assertTrue(rc == 0 and err == "" and out.isascii() and doc["schema"] == mod.SCHEMA and doc["status"] == mod.STATUS_PASS and doc["promoted"])
        rc2, out2, _ = _run_cli(["lowrank", "--n-layers", "16", "--n-kv-heads", "8", "--head-dim", "128", "--seq-len", "4096", "--rank-k", "32", "--rank-v", "32"])
        self.assertTrue(rc2 == 0 and "HOLD_UNVERIFIED" in out2 and "kv_compression_ratio" in out2)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            for fname, keys, exp_st, exp_p in (("pass.json", [[1.0, 2.0, 0.0, 0.0]], mod.STATUS_PASS, True), ("fail.json", [[1.0, 2.0, 3.0, 4.0]], mod.STATUS_FAIL_RECON_ERR, False)):
                p = td / fname
                p.write_text(json.dumps({"n_layers": 4, "n_kv_heads": 4, "head_dim": 4, "seq_len": 1024, "rank_k": 2, "rank_v": 2, "kld_measured": 0.01, "niah_measured": 0.99, "keys": keys, "proj_down": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], "proj_up": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]}), encoding="utf-8")
                rc, out, _ = _run_cli(["lowrank", "--input", str(p), "--json"])
                d = json.loads(out)
                self.assertEqual((rc, d["status"], d["reconstruction"]["passed"]), (0, exp_st, exp_p))
            pm = td / "merge.json"
            pm.write_text(json.dumps({"keys": [[1.0, 0.0], [1.0, 0.1], [1.0, 0.12], [0.0, 1.0]], "values": [[9.0], [1.0], [3.0], [8.0]], "scores": [0.5, 0.2, 0.2, 0.5], "n_sink": 1, "n_recent": 1, "target_tokens": 3, "kld_measured": 0.02, "niah_measured": 0.97}), encoding="utf-8")
            rc, out, _ = _run_cli(["merge", "--input", str(pm), "--json"])
            dm = json.loads(out)
            self.assertEqual((rc, dm["schema"], dm["status"], dm["sink_preserved"], dm["recent_preserved"]), (0, mod.SCHEMA, mod.STATUS_PASS, True, True))
            self.assertAlmostEqual(dm["mass_abs_diff"], 0.0, places=12)
            self.assertIn("tokens: 4 -> 3", _run_cli(["merge", "--input", str(pm)])[1])
            (td / "dup.json").write_text('{"n_layers": 4, "n_layers": 8}', encoding="utf-8")
            (td / "bom.json").write_bytes(b"\xef\xbb\xbf{}")
            for argv in (
                ["lowrank"], ["lowrank", "--n-layers", "4", "--n-kv-heads", "4", "--head-dim", "128", "--seq-len", "16", "--rank-k", "32", "--rank-v", "32"],
                ["lowrank", "--n-layers", "4", "--n-kv-heads", "4", "--head-dim", "128", "--seq-len", "4096", "--rank-k", "32", "--rank-v", "32", "--kld-measured", "nan"],
                ["lowrank", "--n-layers", "4", "--n-kv-heads", "4", "--head-dim", "128", "--seq-len", "4096", "--rank-k", "32", "--rank-v", "32", "--kld-measured", "1e400"],
                ["lowrank", "--n-layers", "1" + "0" * 400, "--n-kv-heads", "4", "--head-dim", "128", "--seq-len", "4096", "--rank-k", "32", "--rank-v", "32"],
                ["lowrank", "--input", str(td / "dup.json")], ["lowrank", "--input", str(td / "bom.json")],
                ["lowrank", "--input", "/tmp/bad\x00path.json"], ["merge", "--input", str(td / "missing.json")], ["bogus"],
            ):
                with self.subTest(argv=argv):
                    rc, _, err = _run_cli(argv)
                    self.assertTrue(rc == 2 and err.startswith("ERROR: ") and len(err.strip().splitlines()) == 1, err)


if __name__ == "__main__":
    unittest.main()
