#!/usr/bin/env python3
"""Unit tests for release packaging, Hermes local router plan, calibration harvester, and PRQ eval."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from tools.sandrune import harvest_calib_corpus, hermes_local_router
from tools.sandrune.lab import prq_moonshot_eval


class TestRadarAndPlatformTools(unittest.TestCase):
    def test_hermes_local_router_8_seats_batch_priority(self) -> None:
        plan = hermes_local_router.build_hermes_routing_plan()
        self.assertEqual(plan["schema"], hermes_local_router.SCHEMA)
        self.assertEqual(plan["seat_count"], 8)
        self.assertEqual(plan["batch_header"]["X-Sandrune-Priority"], "batch")
        self.assertEqual(plan["desk_preemption_header"]["X-Sandrune-Priority"], "interactive")
        prov = plan["provider_snippet"]["sandrune-fleet-batch"]
        self.assertEqual(prov["extra_headers"]["X-Sandrune-Priority"], "batch")

    def test_harvest_calib_corpus_scrubs_secrets_and_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_dir = pathlib.Path(td) / "in"
            out_dir = pathlib.Path(td) / "out"
            in_dir.mkdir()
            sample = in_dir / "session.jsonl"
            lines = [
                json.dumps({
                    "role": "assistant",
                    "content": "FAIL: /Users/alice/repo/a.py token=sk-secret123456789012 on 100.64.0.42 email alice@corp.io",
                }),
                json.dumps({
                    "role": "user",
                    "content": "All checks passed cleanly in 4.2s across 22 tests on Vulkan0.",
                }),
            ]
            sample.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res = harvest_calib_corpus.harvest_corpus([in_dir], out_dir)
            self.assertEqual(res["unique_chunks"], 2)
            self.assertEqual(res["d1_samples"], 2)
            txt = (out_dir / "imatrix_corpus.txt").read_text(encoding="utf-8")
            self.assertNotIn("sk-secret123456789012", txt)
            self.assertNotIn("100.64.0.42", txt)
            self.assertNotIn("alice@corp.io", txt)
            self.assertNotIn("/Users/alice", txt)

    def test_prq_moonshot_eval_deterministic(self) -> None:
        r1 = prq_moonshot_eval.evaluate_prq_vs_baselines(n_weights=512, seed=7)
        r2 = prq_moonshot_eval.evaluate_prq_vs_baselines(n_weights=512, seed=7)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["schema"], prq_moonshot_eval.SCHEMA)
        self.assertEqual(r1["methods"]["prq_3p0_implicit"]["lut_bytes"], 0)
        self.assertGreater(r1["methods"]["prq_3p0_implicit"]["cosine"], 0.85)


if __name__ == "__main__":
    unittest.main()
