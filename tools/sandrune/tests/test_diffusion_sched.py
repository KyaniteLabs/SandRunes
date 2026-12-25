#!/usr/bin/env python3
"""Unit tests for tools/sandrune/diffusion_sched.py (MO-13)."""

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
if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))
from tools.sandrune import diffusion_sched as ds  # noqa: E402


def run_cli(payload_text: str, *, extra_args: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.json"
        in_path.write_text(payload_text, encoding="utf-8")
        return subprocess.run([sys.executable, "-m", "tools.sandrune.diffusion_sched", "--in", str(in_path), *extra_args], cwd=_ts.REPO_ROOT, capture_output=True, text=True)


class TestDiffusionSched(unittest.TestCase):
    def test_parallel_unmask_and_kv_reuse(self):
        cases = [
            (([True] * 8, [0.99, 0.2, 0.97, 0.1, 0.9, 0.5, 0.8, 0.3], dict(confidence_threshold=0.85)), [0, 2, 4], 5, False),
            (([True] * 4, [0.9, 0.95, 0.9, 0.99], dict(confidence_threshold=0.85)), [0, 1, 2, 3], 0, True),
            (([True] * 6, [0.9, 0.95, 0.88, 0.99, 0.5, 0.4], dict(confidence_threshold=0.85, max_unmask=2)), [1, 3], 4, False),
            (([True, False, True, True, True], [0.95, 0.99, 0.95, 0.95, 0.95], dict(confidence_threshold=0.85, max_unmask=2)), [0, 2], 2, False),
            (([False, True, True, True, True], [0.99, 0.4, 0.4, 0.4, 0.4], dict(confidence_threshold=0.85, min_unmask=2)), [1, 2], 2, False),
            (([True] * 5, [0.1, 0.7, 0.2, 0.6, 0.3], dict(confidence_threshold=0.85, min_unmask=2)), [1, 3], 3, False),
            (([True, True, False], [0.0, 0.0, 0.0], dict(confidence_threshold=0.85, min_unmask=1)), [0], 1, False),
            (([False, False], [0.5, 0.5], {}), [], 0, True),
        ]
        for (mask, conf, kw), exp_idx, exp_rem, exp_exit in cases:
            with self.subTest(exp_idx=exp_idx, kw=kw):
                p = ds.plan_denoise_step(mask, conf, **kw)
                self.assertEqual((p["unmask_indices"], p["remaining_masked"], p["early_exit"]), (exp_idx, exp_rem, exp_exit))

        kv_cases = [
            (([False] * 4 + [True, True, False] + [True] * 5, [0.1] * 4 + [0.9] * 8, dict(confidence_threshold=0.85, kv_block_size=4)), 3, 1, 1.0 / 3.0),
            (([False, True, False, False], [0.5, 0.9, 0.5, 0.5], dict(kv_block_size=4)), 1, 0, 0.0),
            (([False] * 4 + [True], [0.1] * 4 + [0.9], dict(kv_block_size=2)), 3, 2, 2.0 / 3.0),
            (([False, True], [0.5, 0.9], dict(kv_block_size=64)), 1, 0, 0.0),
        ]
        for (mask, conf, kw), tb, rb, ratio in kv_cases:
            with self.subTest(kv=kw):
                p = ds.plan_denoise_step(mask, conf, **kw)
                self.assertEqual((p["total_blocks"], p["reusable_kv_blocks"]), (tb, rb))
                self.assertAlmostEqual(p["kv_reuse_ratio"], ratio)

    def test_fail_closed_validation(self):
        bad_steps = [
            ([], [], {}), ([True], [], {}), ([True, True], [0.5], {}),
            ([1, True], [0.5, 0.5], {}), ([0, False], [0.5, 0.5], {}),
            ([True], [True], {}), ([True], [False], {}),
            ([True], [float("nan")], {}), ([True], [float("inf")], {}), ([True], [10**400], {}),
            ([True], [1.5], {}), ([True], [-0.1], {}),
            ([True], [0.5], {"confidence_threshold": 2.0}), ([True], [0.5], {"confidence_threshold": -0.5}),
            ([True] * 4, [0.9] * 4, {"min_unmask": 3, "max_unmask": 2}),
        ]
        for mask, conf, kw in bad_steps:
            with self.subTest(mask=mask, conf=conf, kw=kw), self.assertRaises(ValueError):
                ds.plan_denoise_step(mask, conf, **kw)

        for bad in (0, -1, True, False, 1.5, float("nan"), float("inf"), "2", ds.MAX_INT64 + 1):
            for field in ("min_unmask", "kv_block_size", "max_unmask"):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    ds.plan_denoise_step([True], [0.5], **{field: bad})
            with self.subTest(field="sim_kv_block_size", bad=bad), self.assertRaises(ValueError):
                ds.simulate_diffusion_decode(1, [[0.5]], max_steps=1, kv_block_size=bad)

        for args in (
            (ds.MAX_INT64 + 1, [[0.5]], {"max_steps": 1}), (1, [[0.5]], {"max_steps": ds.MAX_INT64 + 1}),
            (0, [[0.5]], {"max_steps": 1}), (2, [[0.5]], {"max_steps": 1}), (2, [], {"max_steps": 1}),
            (2, [[0.5]] * 2, {"max_steps": 0}), (2, [[float("nan")]] * 2, {"max_steps": 2}),
        ):
            with self.subTest(sim=args), self.assertRaises(ValueError):
                ds.simulate_diffusion_decode(args[0], args[1], **args[2])

    def test_simulate_and_cli(self):
        r1 = ds.simulate_diffusion_decode(4, [[0.9, 0.9, 0.9, 0.1], [0.0, 0.0, 0.0, 0.95]], max_steps=8)
        self.assertEqual((r1["steps_run"], r1["max_steps"], r1["all_unmasked"], r1["schema"]), (2, 8, True, ds.SCHEMA))
        self.assertAlmostEqual(r1["step_speedup"], 4.0)
        self.assertGreater(r1["step_speedup"], 1.0)
        for trace, mx, exp_s in (
            ([[0.2] * 4] * 3, 3, 3), ([[0.1] * 5] * 6, 2, 2), ([[0.1] * 5] * 2, 5, 2),
        ):
            r = ds.simulate_diffusion_decode(len(trace[0]), trace, max_steps=mx)
            self.assertEqual((r["steps_run"], r["max_steps"], r["step_speedup"], r["all_unmasked"]), (exp_s, mx, 1.0, False))
        rk = ds.simulate_diffusion_decode(4, [[0.9, 0.9, 0.1, 0.1], [0.0, 0.0, 0.95, 0.95]], max_steps=4, kv_block_size=2)
        self.assertEqual(rk["steps_run"], 2)
        self.assertAlmostEqual(rk["mean_kv_reuse_ratio"], 0.25)

        pj = run_cli(json.dumps({"mask_state": [True] * 4, "confidences": [0.9, 0.95, 0.88, 0.99], "max_unmask": 2}), extra_args=("--json",))
        self.assertEqual((pj.returncode, json.loads(pj.stdout)["unmask_indices"], json.loads(pj.stdout)["remaining_masked"], json.loads(pj.stdout)["early_exit"]), (0, [1, 3], 2, False), pj.stderr)
        ph = run_cli(json.dumps({"mask_state": [True, True, True], "confidences": [0.9, 0.9, 0.1]}))
        self.assertTrue(ph.returncode == 0 and "unmask_indices: [0, 1]" in ph.stdout and "remaining_masked: 1" in ph.stdout and "early_exit: False" in ph.stdout, ph.stderr)

        for payload, needle in (
            ('{"mask_state": [true], "confidences": [NaN]}', "ERROR:"),
            ('{"mask_state": [true], "confidences": [Infinity]}', "ERROR:"),
            ('{"mask_state": [true], "confidences": [1.5]}', "ERROR:"),
            ("{not json", "ERROR:"),
            ('{"mask_state": [true], "confidences": [0.9], "confidences": [0.1]}', "duplicate JSON key"),
            ('{"mask_state": [true], "confidences": [1e400]}', "non-finite JSON float"),
            ('{"mask_state": [true], "confidences": [0.5], "kv_block_size": 1e400}', "non-finite JSON float"),
        ):
            with self.subTest(payload=payload[:40]):
                p = run_cli(payload)
                self.assertTrue(p.returncode == 2 and needle in p.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            pm = subprocess.run([sys.executable, "-m", "tools.sandrune.diffusion_sched", "--in", str(Path(tmp) / "nope.json")], cwd=_ts.REPO_ROOT, capture_output=True, text=True)
            self.assertTrue(pm.returncode == 2 and "ERROR:" in pm.stderr)


if __name__ == "__main__":
    unittest.main()
