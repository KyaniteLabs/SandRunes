#!/usr/bin/env python3
"""Unit tests for tools/sandrune/stat_bench.py exact statistical primitives."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.sandrune import stat_bench as sb


class StatBenchTest(unittest.TestCase):
    def test_wilcoxon_exact_extremes_and_ties(self) -> None:
        # For n=8 all-positive differences: minimum two-sided exact p = 2 / 256 = 0.0078125.
        a = [10.0] * 8
        b = [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]
        w_plus, p = sb.wilcoxon_signed_rank_exact(a, b)
        self.assertAlmostEqual(w_plus, 36.0, places=9)
        self.assertAlmostEqual(p, 2.0 / 256.0, places=12)

        # For n=7 all-positive differences: minimum two-sided exact p = 2 / 128 = 0.015625.
        _, p7 = sb.wilcoxon_signed_rank_exact(a[:7], b[:7])
        self.assertAlmostEqual(p7, 2.0 / 128.0, places=12)

        # Identical samples -> p = 1.0.
        w0, p0 = sb.wilcoxon_signed_rank_exact(a, a)
        self.assertEqual(w0, 0.0)
        self.assertEqual(p0, 1.0)

        # Ties in |d|: four equal +1 diffs -> 2 / 16 = 0.125.
        _, pt = sb.wilcoxon_signed_rank_exact([1, 2, 3, 4], [2, 3, 4, 5])
        self.assertAlmostEqual(pt, 0.125, places=12)

        # Balanced opposite diffs -> p = 1.0.
        _, pb = sb.wilcoxon_signed_rank_exact([10, 10, 10, 10], [11, 9, 12, 8])
        self.assertAlmostEqual(pb, 1.0, places=12)

    def test_paired_ttest_known_critical_values(self) -> None:
        # Construct samples whose paired t-stat equals known two-sided 0.05 critical values.
        # df=7 (n=8): t_crit(0.05) = 2.36462425.
        # diffs = [1, -1, 1, -1, 1, -1, 1, -1] shifted by delta so mean/se = t_crit.
        unit = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
        sd = math.sqrt(sum(x * x for x in unit) / 7.0)
        se = sd / math.sqrt(8.0)
        for df, t_crit in ((7, 2.36462425),):
            shift = t_crit * se
            a = [0.0] * (df + 1)
            b = [u + shift for u in unit]
            t_stat, p = sb.paired_ttest_pvalue(a, b)
            self.assertAlmostEqual(t_stat, t_crit, places=6)
            self.assertAlmostEqual(p, 0.05, places=5)

        # df=9 (n=10): t_crit(0.01) = 3.24983554.
        unit10 = [1.0, -1.0] * 5
        se10 = math.sqrt(sum(x * x for x in unit10) / 9.0) / math.sqrt(10.0)
        t10, p10 = sb.paired_ttest_pvalue([0.0] * 10, [u + 3.24983554 * se10 for u in unit10])
        self.assertAlmostEqual(t10, 3.24983554, places=6)
        self.assertAlmostEqual(p10, 0.01, places=5)

    def test_holm_bonferroni_monotonic_and_order_preserving(self) -> None:
        raw = [0.04, 0.005, 0.02, 0.25]
        adj = sb.holm_bonferroni(raw)
        # Sorted: 0.005*4=0.02, 0.02*3=0.06, 0.04*2=0.08, 0.25*1=0.25.
        self.assertAlmostEqual(adj[1], 0.02, places=12)
        self.assertAlmostEqual(adj[2], 0.06, places=12)
        self.assertAlmostEqual(adj[0], 0.08, places=12)
        self.assertAlmostEqual(adj[3], 0.25, places=12)

        # Enforce step-down monotonicity: [0.01, 0.011] -> [0.02, 0.02].
        adj2 = sb.holm_bonferroni([0.01, 0.011])
        self.assertAlmostEqual(adj2[0], 0.02, places=12)
        self.assertAlmostEqual(adj2[1], 0.02, places=12)

    def test_run_abba_cancels_linear_drift(self) -> None:
        # Identical arms under linear thermal drift must yield ratio ~1.000 and NS.
        step = 0
        def drift_run() -> float:
            nonlocal step
            val = 100.0 - 1.5 * step
            step += 1
            return val
        res = sb.run_abba(drift_run, drift_run, n_blocks=8, warmup=2, higher_is_better=True)
        self.assertEqual(step, 2 * 2 + 8 * 4)
        self.assertAlmostEqual(res["geomean_ratio_b_over_a"], 1.0, places=9)
        self.assertEqual(res["p_wilcoxon"], 1.0)
        self.assertEqual(res["verdict_unadjusted"], "NO_SIGNIFICANT_DIFF")

    def test_bootstrap_determinism_and_verdicts(self) -> None:
        a = [10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.0, 10.1]
        b = [12.0, 12.2, 11.8, 12.1, 12.3, 11.7, 11.9, 12.2]
        r1 = sb.analyze_paired_blocks(a, b, higher_is_better=True, seed=42)
        r2 = sb.analyze_paired_blocks(a, b, higher_is_better=True, seed=42)
        self.assertEqual(r1["ci95_low"], r2["ci95_low"])
        self.assertEqual(r1["ci95_high"], r2["ci95_high"])
        self.assertGreater(r1["ci95_low"], 1.15)
        self.assertEqual(r1["verdict_unadjusted"], "SIGNIFICANT_WIN")

        # Lower-is-better latency win (B faster than A).
        lat_res = sb.analyze_paired_blocks(b, a, higher_is_better=False, seed=42)
        self.assertLess(lat_res["ci95_high"], 0.87)
        self.assertEqual(lat_res["verdict_unadjusted"], "SIGNIFICANT_WIN")
        self.assertGreater(lat_res["speedup_factor"], 1.15)

    def test_edge_cases_and_family_holm(self) -> None:
        # apply_family_holm adjusts p_holm and reclassifies verdicts in place.
        recs = [
            {"higher_is_better": True, "ci95_low": 1.10, "ci95_high": 1.30, "p_wilcoxon": 0.02},
            {"higher_is_better": True, "ci95_low": 1.05, "ci95_high": 1.25, "p_wilcoxon": 0.03},
        ]
        sb.apply_family_holm(recs)
        self.assertAlmostEqual(recs[0]["p_holm"], 0.04, places=12)
        self.assertEqual(recs[0]["verdict"], "SIGNIFICANT_WIN")
        self.assertAlmostEqual(recs[1]["p_holm"], 0.04, places=12)
        self.assertEqual(recs[1]["verdict"], "SIGNIFICANT_WIN")

        # NaN CI must fail closed as INVALID_INPUT; p_holm == 0.05 boundary and CI spanning 1.0 return NO_SIGNIFICANT_DIFF.
        self.assertEqual(
            sb.classify_verdict(higher_is_better=True, ci95_low=float("nan"), ci95_high=1.2, p_holm=0.001),
            "INVALID_INPUT",
        )
        self.assertEqual(
            sb.classify_verdict(higher_is_better=True, ci95_low=1.1, ci95_high=1.2, p_holm=0.05),
            "NO_SIGNIFICANT_DIFF",
        )
        self.assertEqual(
            sb.classify_verdict(higher_is_better=True, ci95_low=0.95, ci95_high=1.15, p_holm=0.01),
            "NO_SIGNIFICANT_DIFF",
        )

        # Odd-length ABBA sample collapse must raise ValueError.
        with self.assertRaises(ValueError):
            sb.abba_blocks_from_samples([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])

        # m > 60 Wilcoxon normal approximation branch.
        a64 = [10.0] * 64
        b64 = [10.0 + float(i + 1) for i in range(64)]
        _, p64 = sb.wilcoxon_signed_rank_exact(a64, b64)
        self.assertLess(p64, 1e-6)

        # Zero-variance paired t-test returns finite boundary p-value.
        _, p_zero = sb.paired_ttest_pvalue([5.0] * 6, [5.0] * 6)
        self.assertEqual(p_zero, 1.0)
        _, p_const = sb.paired_ttest_pvalue([5.0] * 6, [6.0] * 6)
        self.assertEqual(p_const, 0.0)

    def test_mann_whitney_welch_and_unpaired(self) -> None:
        a = [16.75, 16.53, 16.56, 16.47, 16.38, 16.37, 16.36]
        b = [14.21, 13.47, 12.88, 12.31, 13.95, 12.62, 12.87]
        u_b, p_mw = sb.mann_whitney_u_exact(a, b)
        self.assertAlmostEqual(u_b, 0.0, places=9)
        self.assertAlmostEqual(p_mw, 2.0 / 3432.0, places=12)

        # Identical samples -> p = 1.0.
        _, p_same = sb.mann_whitney_u_exact([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(p_same, 1.0)

        # Ties handled cleanly (exact).
        _, p_tie = sb.mann_whitney_u_exact([1.0, 1.0, 2.0], [1.0, 2.0, 2.0])
        self.assertTrue(0.0 < p_tie <= 1.0)

        # Large sample fallback (n_a + n_b > 30).
        la = [float(i) for i in range(18)]
        lb = [float(i + 25) for i in range(18)]
        _, p_large = sb.mann_whitney_u_exact(la, lb)
        self.assertLess(p_large, 1e-5)

        t_w, p_w = sb.welch_ttest_pvalue(a, b)
        self.assertLess(t_w, 0.0)
        self.assertLess(p_w, 1e-4)

        res = sb.analyze_unpaired_samples(a, b, higher_is_better=True)
        self.assertLess(res["ratio_of_means"], 0.85)
        self.assertLess(res["ci95_high"], 1.0)
        self.assertEqual(res["verdict_unadjusted"], "SIGNIFICANT_REGRESSION")


if __name__ == "__main__":
    unittest.main()
