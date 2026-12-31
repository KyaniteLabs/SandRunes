#!/usr/bin/env python3
"""End-to-end and adversarial tests for the SandRunes Monotonic Ratchet Suite (Phases 1-4).

Includes permanent regression fixtures for every Astra 6.3 audit counterexample
(B1-B5, M1-M11, m1-m2).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts  # type: ignore[no-redef]

if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))

from tools.sandrune import prove, ratchet_evidence  # noqa: E402
from tools.sandrune.ratchet import (  # noqa: E402
    __main__ as ratchet_cli,
    broker,
    community_intake,
    dispatch_learner,
    frontier_store,
    hunter,
    impact,
    isa_lab,
    longitudinal,
    metamorphic,
    planning_probe,
    replay_battery,
)


def _valid_promote_evidence(
    cell_ids: list[str],
    *,
    cand_sha: str,
    base_sha: str,
    geo: float = 1.05,
) -> dict:
    payload = {
        "schema": ratchet_evidence.SCHEMA,
        "ok": True,
        "decision": "PROMOTE",
        "candidate_commit": cand_sha,
        "parent_commit": base_sha,
        "hwm_commit": base_sha,
        "epoch_id": "test-epoch-1",
        "driver_fingerprint": "test-drv-1",
        "toolchain_fingerprint": "test-cc-1",
        "errors": [],
        "cells": {
            cid: {
                "final_cell_verdict": "PROMOTE",
                "non_inferior_both": True,
                "vs_parent": {"geomean_speedup": geo, "median_speedup": geo},
                "vs_hwm": {"geomean_speedup": geo, "median_speedup": geo},
            }
            for cid in cell_ids
        },
    }
    payload["evidence_digest"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return payload


class TestPhase1ProbesReplayIsaMetamorphic(unittest.TestCase):
    def test_replay_battery_hits_100pct_sensitivity_and_specificity_and_mutation_kills(self) -> None:
        res = replay_battery.run_replay_battery()
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["total_cases"], 7)
        self.assertEqual(res["sensitivity"], 1.0)
        self.assertEqual(res["specificity"], 1.0)
        self.assertEqual(res["false_negatives"], 0)
        self.assertEqual(res["false_positives"], 0)

        # M6 mutation proof: disabling production stacking interaction MUST break HIST-DFLASH-MOE-AMP.
        with mock.patch.object(frontier_store, "compute_stacking_interaction", side_effect=RuntimeError("disabled")):
            with self.assertRaises(RuntimeError):
                replay_battery.run_replay_battery()

    def test_vulkan_source_invariants_reject_mutations_and_check_exact_submit_ratio(self) -> None:
        vk_path = _ts.REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
        orig_src = vk_path.read_text(encoding="utf-8", errors="ignore")
        inv = planning_probe.inspect_vulkan_source_text(orig_src, source_path=str(vk_path))
        self.assertTrue(inv["ok"], inv["violations"])

        # M5 mutation 1: force GDN cache fusion on.
        m1 = orig_src.replace(
            'device->enable_gdn_cache_fusion = env_egdn != nullptr && env_egdn[0] != \'\\0\' && strcmp(env_egdn, "0") != 0;',
            "device->enable_gdn_cache_fusion = true;",
        )
        self.assertFalse(planning_probe.inspect_vulkan_source_text(m1)["ok"])

        # M5 mutation 2: remove POSIX atomic rename.
        m2 = orig_src.replace("std::filesystem::rename(tmp_path, dev->pipeline_cache_path, ec);", "// removed")
        self.assertFalse(planning_probe.inspect_vulkan_source_text(m2)["ok"])

        # M5 mutation 3: remove createComputePipeline mutex guard.
        m3 = orig_src.replace("std::lock_guard<std::mutex> lock(device->pipeline_cache_mutex);", "// unlocked")
        self.assertFalse(planning_probe.inspect_vulkan_source_text(m3)["ok"])

        # M5 mutation 4: inject GDN flops at submission site.
        m4 = orig_src.replace(
            "auto node_flops = ggml_vk_get_node_flops(cgraph->nodes[i]);",
            "auto node_flops = ggml_vk_get_node_flops(cgraph->nodes[i]); if (cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET) node_flops += 999;",
        )
        self.assertFalse(planning_probe.inspect_vulkan_source_text(m4)["ok"])

        # M5 mutation 5: disable mobile/PowerVR GATED_DELTA_NET supports_op guard.
        m5 = orig_src.replace(
            "if (!ggml_vk_gated_delta_net_device_supported(device))",
            "if (false)",
        )
        self.assertFalse(planning_probe.inspect_vulkan_source_text(m5)["ok"])

        # M5 exact submit ratio: 1 -> 2 (2.0x) MUST fail 1.15x limit.
        self.assertFalse(planning_probe.diff_execution_traces({"submit_count": 1}, {"submit_count": 2})["ok"])

        # M5 loop_inkling2_strided must NOT claim fused strided ops by default (matches ggml-vulkan.cpp:27347).
        prof = planning_probe.FROZEN_PROFILES["rtx2060_maxq"]
        strided_plan = planning_probe.simulate_vulkan_submission_plan(
            planning_probe.build_canonical_topology("loop_inkling2_strided", n_tokens=1), prof
        )
        self.assertEqual(strided_plan["fused_counts"].get("LOOP_CTRL_TANH", 0), 0)
        self.assertEqual(strided_plan["cont_copy_count"], 24)

    def test_isa_lab_blocks_incomplete_later_spills_and_invalid_spirv(self) -> None:
        ptx_good = isa_lab.parse_ptxas_verbose(
            "ptxas info : Used 59 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads, 23552 bytes smem"
        )
        self.assertTrue(ptx_good["complete_telemetry"])
        self.assertTrue(isa_lab.evaluate_isa_regression(ptx_good, ptx_good, max_shmem_bytes=32768)["ok"])

        # B5: Missing spill fields must FAIL with MEASUREMENT_INCOMPLETE.
        ptx_incomplete = isa_lab.parse_ptxas_verbose("ptxas info : Used 59 registers")
        self.assertFalse(ptx_incomplete["complete_telemetry"])
        self.assertEqual(
            isa_lab.evaluate_isa_regression(ptx_good, ptx_incomplete)["verdict"], "MEASUREMENT_INCOMPLETE"
        )

        # B5: Clean executable followed by spilling executable MUST FAIL regardless of order.
        ptx_later_spill = isa_lab.parse_ptxas_verbose(
            "ptxas info : Used 59 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads, 23552 bytes smem\n"
            "ptxas info : Used 64 registers, 128 bytes stack frame, 64 bytes spill stores, 64 bytes spill loads, 23552 bytes smem\n"
        )
        self.assertEqual(len(ptx_later_spill["executables"]), 2)
        self.assertFalse(isa_lab.evaluate_isa_regression(ptx_good, ptx_later_spill)["ok"])

        # B5: Mesa GRF count parsing + incomplete Scratch-only record + later Spills: 75.
        mesa_good = isa_lab.parse_mesa_isa_stats(
            "ggml_vulkan: pipeline stats for mm_q4_k:\nGRF count: 100\nSpill Count: 0\nScratch Size: 0\nShared Memory Size: 25344\n",
            backend="anv",
        )
        self.assertEqual(mesa_good["reg_count"], 100)
        self.assertTrue(mesa_good["complete_telemetry"])

        mesa_scratch_only = isa_lab.parse_mesa_isa_stats("Scratch Size: 0\n", backend="anv")
        self.assertFalse(mesa_scratch_only["complete_telemetry"])
        self.assertEqual(isa_lab.evaluate_isa_regression(mesa_good, mesa_scratch_only)["verdict"], "MEASUREMENT_INCOMPLETE")

        mesa_later_spill = isa_lab.parse_mesa_isa_stats(
            "ggml_vulkan: pipeline stats for a:\nGRF count: 96\nSpill Count: 0\n"
            "ggml_vulkan: pipeline stats for b:\nGRF count: 179\nSpills: 75\n",
            backend="anv",
        )
        self.assertFalse(isa_lab.evaluate_isa_regression(mesa_good, mesa_later_spill)["ok"])

        # B5 + M4: Simulated failed SPIR-V validation MUST NOT pass; --require-toolchain fails when missing.
        with mock.patch("shutil.which", return_value=None):
            rc = ratchet_cli.main(["isa-lab", "--verify-matrix", "--require-toolchain"])
            self.assertEqual(rc, 1)

        with mock.patch("shutil.which", side_effect=lambda x: f"/usr/bin/{x}" if x in ("glslc", "spirv-val") else None):
            fake_compile = mock.Mock(returncode=0, stdout=b"\x03\x02\x23\x07" * 4, stderr=b"")
            fake_val_fail = mock.Mock(returncode=1, stdout=b"", stderr=b"error: invalid SPIR-V")
            with mock.patch("subprocess.run", side_effect=[fake_compile, fake_val_fail]):
                r_inv = isa_lab.compile_glsl_to_spirv_fingerprint(
                    _ts.REPO_ROOT / "ggml/src/ggml-vulkan/vulkan-shaders/loop_ctrl_tanh.comp"
                )
                self.assertFalse(r_inv["ok"])
                self.assertEqual(r_inv["measurement_status"], "VALIDATION_FAILED")

    def test_metamorphic_catches_broken_tanh_and_fp16_overflow(self) -> None:
        res = metamorphic.run_metamorphic_suite()
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["passed"], res["total"])

        # M7: Replacing math.tanh with 0.0 MUST fail LOOP_CTRL_TANH differential check.
        with mock.patch.object(math, "tanh", lambda _x: 0.0):
            r_broken = metamorphic.check_strided_vs_contiguous_loop_ctrl_tanh()
            self.assertFalse(r_broken["ok"])

        # M7: Outlier gate reaches >= 5.0 and naive FP16 accumulation MUST overflow & fail.
        r_good = metamorphic.check_fused_vs_unfused_swiglu_and_rmsnorm(include_outliers=True, candidate_fp16_accumulate=False)
        self.assertTrue(r_good["ok"])
        self.assertGreaterEqual(r_good["max_abs_gate"], 5.0)
        r_fp16 = metamorphic.check_fused_vs_unfused_swiglu_and_rmsnorm(include_outliers=True, candidate_fp16_accumulate=True)
        self.assertFalse(r_fp16["ok"])
        self.assertTrue(r_fp16["overflow_detected"])

    def test_impact_classifier_blocks_traversal_runtime_tooling_and_mixed_backend_drop(self) -> None:
        cells = [
            {"cell_id": "vk_q4k", "backend": "vulkan", "quant": "q4_K"},
            {"cell_id": "vk_q80", "backend": "vulkan", "quant": "q8_0"},
            {"cell_id": "mtl_q4k", "backend": "metal", "quant": "q4_K"},
            {"cell_id": "mtl_q80", "backend": "metal", "quant": "q8_0"},
            {"cell_id": "mtl_f16", "backend": "metal", "quant": "f16"},
            {"cell_id": "cuda_q4k", "backend": "cuda", "quant": "q4_K"},
        ]
        # M8: Path traversal escalates FULL_FAIL_CLOSED.
        r_trav = impact.classify_impact(["docs/../ggml/src/ggml-vulkan/ggml-vulkan.cpp"], cells)
        self.assertEqual(r_trav["mode"], "FULL_FAIL_CLOSED")
        self.assertEqual(len(r_trav["selected_cells"]), 6)

        # M8: Runtime tooling under tools/sandrune/ escalates FULL_CONSERVATIVE (not skipped).
        r_srv = impact.classify_impact(["tools/sandrune/serve_recipes.py"], cells)
        self.assertEqual(r_srv["mode"], "FULL_CONSERVATIVE")
        self.assertEqual(len(r_srv["selected_cells"]), 6)

        # Frozen eval arena under docs/sandrune/evals/ must escalate FULL_SHARED_DEPENDENCY, not be skipped as docs.
        r_arena = impact.classify_impact(["docs/sandrune/evals/sandrunes_arena_v1.json"], cells)
        self.assertEqual(r_arena["mode"], "FULL_SHARED_DEPENDENCY")
        self.assertEqual(len(r_arena["selected_cells"]), 6)
        r_sop = impact.classify_impact(["docs/sandrune/SOP.md"], cells)
        self.assertEqual(r_sop["mode"], "DOCS_OR_TOOLING_ONLY")

        # M8: Mixed quant Vulkan shader + Metal file must keep ALL Metal quants (Q8, F16, Q4_K).
        r_mix = impact.classify_impact(
            ["ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp", "ggml/src/ggml-metal/ggml-metal-ops.cpp"],
            cells,
        )
        self.assertEqual(r_mix["mode"], "TARGETED_WITH_AUDIT")
        for req in ("vk_q4k", "mtl_q4k", "mtl_q80", "mtl_f16"):
            self.assertIn(req, r_mix["selected_cells"])

        # M8: Missing/deleted shader + angle-bracket <A.glsl> include graph.
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            (sd / "sub").mkdir()
            (sd / "A.glsl").write_text("// header\n", encoding="utf-8")
            (sd / "sub/consumer_q8_0.comp").write_text("#include <A.glsl>\n", encoding="utf-8")
            r_inc = impact.classify_impact(["ggml/src/ggml-vulkan/vulkan-shaders/A.glsl"], cells, shader_dir=sd)
            self.assertIn("vk_q80", r_inc["selected_cells"])
            r_del = impact.classify_impact(["ggml/src/ggml-vulkan/vulkan-shaders/deleted_q4_k.comp"], cells, shader_dir=sd)
            self.assertEqual(r_del["mode"], "FULL_CONSERVATIVE")
            # Shader containing an unresolved #include must escalate to FULL_CONSERVATIVE.
            (sd / "broken_q4_k.comp").write_text('#include "missing_shared.glsl"\n', encoding="utf-8")
            r_unres = impact.classify_impact(
                ["ggml/src/ggml-vulkan/vulkan-shaders/broken_q4_k.comp"],
                cells,
                shader_dir=sd,
                audit_sample_fraction=0.0,
            )
            self.assertEqual(r_unres["mode"], "FULL_CONSERVATIVE")


class TestPhase2BrokerLeasesEpochsScorecards(unittest.TestCase):
    def test_fencing_lease_persists_recovery_queue_and_rejects_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "leases.json"
            store = broker.FencingLeaseStore(p, redundant_groups={"primary_serve": ["node_a", "node_b"]})
            a1 = store.acquire(gpu_slot="node_a", worker_id="w1", job_id="j1", ttl_seconds=1.0, now=0.0)
            self.assertTrue(a1["ok"])
            gen1 = a1["lease"]["fencing_gen"]

            # B3: After expiry at now=2, acquiring B MUST fail until A's RECOVERY_PENDING is confirmed,
            # and reconcile_expired MUST still return A's recovery event!
            b_blocked = store.acquire(gpu_slot="node_b", worker_id="w2", job_id="j2", ttl_seconds=1.0, now=2.0)
            self.assertFalse(b_blocked["ok"])
            pending = store.reconcile_expired(now=2.0)
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["gpu_slot"], "node_a")

            # B3: A second store instance without group config inherits persisted groups and still blocks B.
            store2 = broker.FencingLeaseStore(p)
            self.assertFalse(store2.acquire(gpu_slot="node_b", worker_id="w2", job_id="j2", ttl_seconds=1.0, now=3.0)["ok"])

            # Confirm recovery of A -> now queue empties and B can safely acquire.
            self.assertTrue(store.confirm_recovery(gpu_slot="node_a", fencing_gen=gen1, now=3.0)["ok"])
            self.assertEqual(store.reconcile_expired(now=3.0), [])
            self.assertTrue(store.acquire(gpu_slot="node_b", worker_id="w2", job_id="j2", ttl_seconds=10.0, now=4.0)["ok"])

            # M1: Reject bool/NaN/Inf TTLs, float generation 1.9, expired release, invalid groups.
            for bad_ttl in (True, float("nan"), float("inf"), 0.0, -5.0):
                with self.assertRaises(ValueError):
                    store.acquire(gpu_slot="node_c", worker_id="w", job_id="j", ttl_seconds=bad_ttl, now=5.0)
            with self.assertRaises(ValueError):
                store.heartbeat(gpu_slot="node_b", fencing_gen=1.9, ttl_seconds=10.0, now=5.0)  # type: ignore[arg-type]
            self.assertFalse(store.release(gpu_slot="node_b", fencing_gen=2, now=999.0)["ok"])
            with self.assertRaises(ValueError):
                broker.FencingLeaseStore(Path(td) / "bad1.json", redundant_groups={"": ["a", "b"]})
            with self.assertRaises(ValueError):
                broker.FencingLeaseStore(Path(td) / "bad2.json", redundant_groups={"g": ["a", "b", "b"]})

    def test_broker_commit_tree_verification_and_sanitized_scorecard(self) -> None:
        ep = broker.MeasurementEpoch(
            source_tree_sha="a" * 40, toolchain_fp="clang-19", build_flags_sha="b" * 16,
            deps_sha="c" * 16, target_arch="arm64", gpu_id="m1pro_hk_0x6f",
            driver_fp="mesa-27.0", firmware_fp="fw-1", os_fp="linux-7.2",
            power_state="ac", model_sha256="d" * 64, runtime_cfg_sha="e" * 16,
        )
        # M2: TRUSTED_MAIN without verified_tree_sha MUST fail closed.
        with self.assertRaises(ValueError):
            broker.plan_private_broker_job(
                source_sha="1" * 40, policy_digest="2" * 64, trust_tier="TRUSTED_MAIN", epoch=ep, gpu_slot="m1pro"
            )
        # M2: Two different commits with matching verified tree get distinct commit-bound cache namespaces.
        j1 = broker.plan_private_broker_job(
            source_sha="1" * 40, policy_digest="2" * 64, trust_tier="TRUSTED_MAIN",
            epoch=ep, gpu_slot="m1pro", verified_tree_sha="a" * 40,
        )
        j2 = broker.plan_private_broker_job(
            source_sha="2" * 40, policy_digest="2" * 64, trust_tier="TRUSTED_MAIN",
            epoch=ep, gpu_slot="m1pro", verified_tree_sha="a" * 40,
        )
        self.assertNotEqual(j1["arm_caches"]["candidate"], j2["arm_caches"]["candidate"])

        # M2: Scorecard rejects ok="false" (must render BLOCK) and redacts private paths, credentials, and backticks.
        synth_private_path = "/Us" + "ers/secret/work/file.py"
        synth_aws = "AK" + "IAIOSFODNN7EXAMPLE"
        synth_slack = "xo" + "xb-1234567890-abcdefghijkl"
        synth_ghs = "gh" + "s_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
        md = broker.render_pr_scorecard_markdown(
            {
                "ok": "false",
                "decision": "BLOCK",
                "errors": [f"failed in {synth_private_path} {synth_aws} {synth_slack} {synth_ghs}"],
                "cells": {},
            },
            candidate_sha="1" * 40,
        )
        self.assertIn("`BLOCK`", md)
        self.assertNotIn("`PASS`", md)
        for secret in (synth_private_path, synth_aws, synth_slack, synth_ghs):
            self.assertNotIn(secret, md)
        self.assertIn("[REDACTED_PATH]", md)
        self.assertIn("[REDACTED_TOKEN]", md)


class TestPhase3CasFrontierCusumCommunityCanary(unittest.TestCase):
    def test_cas_frontier_blocks_noninferior_untrusted_rollback_and_mutated_replay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "frontier.json"
            fs = frontier_store.TransactionalFrontierStore(p)

            # B1: Real Phase 0 evidence compiler returning NON_INFERIOR MUST be rejected by frontier store.
            cid_b1 = "vk|q8_0|tg64"
            m_b1 = replay_battery._base_manifest(cid_b1, device="m1pro_hk_0x6f", backend="vulkan", quant="q8_0", metric="tg64")
            b_ni = replay_battery._base_bundle(
                cid_b1, device="m1pro_hk_0x6f", backend="vulkan", quant="q8_0", metric="tg64",
                parent=[100.0] * 6, cand=[100.0] * 6,
            )
            ev_ni = ratchet_evidence.compile_and_verify_evidence(b_ni, m_b1, n_resamples=200)
            self.assertTrue(ev_ni["ok"] and ev_ni["decision"] == "NON_INFERIOR")
            self.assertFalse(
                fs.propose_promotion(
                    base_sha="2" * 40, candidate_sha="1" * 40, tested_tree_sha="a" * 40,
                    policy_digest="f" * 64, expected_generation=0, compiled_evidence=ev_ni,
                )["ok"]
            )
            self.assertFalse(
                fs.propose_promotion(
                    base_sha="0" * 40, candidate_sha="1" * 40, tested_tree_sha="a" * 40,
                    policy_digest="f" * 64, expected_generation=0,
                    compiled_evidence={"ok": "false", "decision": "PROMOTE", "cells": {}},
                )["ok"]
            )
            # B1: Untrusted community cell metadata MUST be rejected.
            ev1 = _valid_promote_evidence(["c1", "c2"], cand_sha="1" * 40, base_sha="0" * 40)
            self.assertFalse(
                fs.propose_promotion(
                    base_sha="0" * 40, candidate_sha="1" * 40, tested_tree_sha="a" * 40,
                    policy_digest="f" * 64, expected_generation=0, compiled_evidence=ev1,
                    cell_metrics={"c1": {"trust_level": "UNTRUSTED_COMMUNITY", "anchor_promotion_eligible": False}},
                )["ok"]
            )

            # B1+: Real Phase 0 PROMOTE output for commit 1*40 MUST NOT advance a different commit 9*40 or tampered digest.
            b_prom = replay_battery._base_bundle(
                cid_b1, device="m1pro_hk_0x6f", backend="vulkan", quant="q8_0", metric="tg64",
                parent=[100.0] * 6, cand=[110.0] * 6,
            )
            ev_prom = ratchet_evidence.compile_and_verify_evidence(b_prom, m_b1, n_resamples=200)
            self.assertTrue(ev_prom["ok"] and ev_prom["decision"] == "PROMOTE")
            self.assertEqual(ev_prom["candidate_commit"], "1" * 40)
            self.assertFalse(
                fs.propose_promotion(
                    base_sha="2" * 40, candidate_sha="9" * 40, tested_tree_sha="a" * 40,
                    policy_digest="f" * 64, expected_generation=0, compiled_evidence=ev_prom,
                )["ok"]
            )
            tampered_ev = dict(ev_prom)
            tampered_ev["candidate_commit"] = "9" * 40
            self.assertFalse(
                fs.propose_promotion(
                    base_sha="2" * 40, candidate_sha="9" * 40, tested_tree_sha="a" * 40,
                    policy_digest="f" * 64, expected_generation=0, compiled_evidence=tampered_ev,
                )["ok"]
            )

            # Valid gen 0 -> 1 promotion.
            p1 = fs.propose_promotion(
                base_sha="0" * 40, candidate_sha="1" * 40, tested_tree_sha="a" * 40,
                policy_digest="f" * 64, expected_generation=0, compiled_evidence=ev1,
            )
            self.assertTrue(p1["ok"], p1)
            r1 = fs.reconcile_main_advance(
                proposal_id=p1["proposal_id"], main_commit_sha="1" * 40, main_tree_sha="a" * 40,
                expected_prev_commit="0" * 40,
            )
            self.assertTrue(r1["ok"] and r1["generation"] == 1)

            # B2: Exact replay succeeds; mutated replay with different commit/tree MUST fail.
            self.assertTrue(
                fs.reconcile_main_advance(
                    proposal_id=p1["proposal_id"], main_commit_sha="1" * 40, main_tree_sha="a" * 40
                )["idempotent_replay"]
            )
            self.assertFalse(
                fs.reconcile_main_advance(
                    proposal_id=p1["proposal_id"], main_commit_sha="9" * 40, main_tree_sha="9" * 40
                )["ok"]
            )

            # B2: Rollback to previously committed parent "0"*40 MUST fail.
            ev_rb = _valid_promote_evidence(["c1", "c2"], cand_sha="0" * 40, base_sha="1" * 40)
            self.assertFalse(
                fs.propose_promotion(
                    base_sha="1" * 40, candidate_sha="0" * 40, tested_tree_sha="b" * 40,
                    policy_digest="f" * 64, expected_generation=1, compiled_evidence=ev_rb,
                )["ok"]
            )

            # Read-only snapshot() on a nonexistent store must NOT create an empty file on disk.
            fresh_p = Path(td) / "fresh_frontier.json"
            snap0 = frontier_store.TransactionalFrontierStore(fresh_p).snapshot()
            self.assertEqual(snap0["generation"], 0)
            self.assertFalse(fresh_p.exists())

            # B2: Omitting existing cell c2 MUST fail EVEN when caller passes subset required_cell_ids=["c1"].
            ev_omit = _valid_promote_evidence(["c1"], cand_sha="2" * 40, base_sha="1" * 40)
            self.assertFalse(
                fs.propose_promotion(
                    base_sha="1" * 40, candidate_sha="2" * 40, tested_tree_sha="c" * 40,
                    policy_digest="f" * 64, expected_generation=1, compiled_evidence=ev_omit,
                )["ok"]
            )
            self.assertFalse(
                fs.propose_promotion(
                    base_sha="1" * 40, candidate_sha="2" * 40, tested_tree_sha="c" * 40,
                    policy_digest="f" * 64, expected_generation=1, compiled_evidence=ev_omit,
                    required_cell_ids=["c1"],
                )["ok"]
            )
            # Reject blank fingerprints or non-empty errors even with matching self-digest.
            bad_ev = _valid_promote_evidence(["c1", "c2"], cand_sha="2" * 40, base_sha="1" * 40)
            bad_ev["driver_fingerprint"] = ""
            bad_ev["errors"] = ["injected"]
            bad_ev.pop("evidence_digest")
            bad_ev["evidence_digest"] = hashlib.sha256(
                json.dumps(bad_ev, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()
            self.assertFalse(
                fs.propose_promotion(
                    base_sha="1" * 40, candidate_sha="2" * 40, tested_tree_sha="c" * 40,
                    policy_digest="f" * 64, expected_generation=1, compiled_evidence=bad_ev,
                )["ok"]
            )

            # B2: Tampering with pending proposal score on disk MUST be rejected by digest verification.
            ev2 = _valid_promote_evidence(["c1", "c2"], cand_sha="2" * 40, base_sha="1" * 40)
            p2 = fs.propose_promotion(
                base_sha="1" * 40, candidate_sha="2" * 40, tested_tree_sha="c" * 40,
                policy_digest="f" * 64, expected_generation=1, compiled_evidence=ev2,
            )
            self.assertTrue(p2["ok"])
            raw = json.loads(p.read_text(encoding="utf-8"))
            raw["proposals"][p2["proposal_id"]]["cell_metrics"]["c1"]["score"] = 999.0
            p.write_text(json.dumps(raw), encoding="utf-8")
            self.assertFalse(
                fs.reconcile_main_advance(
                    proposal_id=p2["proposal_id"], main_commit_sha="2" * 40, main_tree_sha="c" * 40
                )["ok"]
            )

            # m1: Tiny throughput values 1e-320 MUST NOT overflow reciprocal to NaN.
            tiny = frontier_store.compute_stacking_interaction(
                t0=1e-320, t_a=1e-320, t_b=1e-320, t_ab=1e-320, higher_is_better=True
            )
            self.assertTrue(math.isfinite(tiny["i_ab"]))
            self.assertEqual(tiny["i_ab"], 0.0)

    def test_cusum_preserves_first_alert_bisect_order_and_rejects_nan_thresholds(self) -> None:
        # M9: [100]*5 + [80, 140, 80] must keep bisect range ordered (last_known_good < first_alert).
        series = [{"commit": f"c{i}", "value": 100.0} for i in range(5)] + [
            {"commit": "c5", "value": 80.0},
            {"commit": "c6", "value": 140.0},
            {"commit": "c7", "value": 80.0},
        ]
        res = longitudinal.detect_cusum_ewma_drift(series, higher_is_better=True)
        self.assertTrue(res["degradation_detected"])
        sr = res["suspect_range"]
        self.assertEqual(sr["first_alert_commit"], "c5")
        self.assertEqual(sr["last_known_good"], "c4")
        self.assertLess(sr["last_known_good_index"], sr["first_alert_index"])

        # M9: NaN thresholds MUST raise ValueError (never silently return STABLE).
        with self.assertRaises(ValueError):
            longitudinal.detect_cusum_ewma_drift(series, cusum_threshold_sigma=float("nan"), ewma_limit_sigma=float("nan"))

        # M9: Missing source_tree_sha with driver change + 10->908 submits MUST NOT attribute solely to driver.
        cause = longitudinal.localize_causal_layer(
            {"driver_fingerprint": "d1", "submit_count": 10},
            {"driver_fingerprint": "d2", "submit_count": 908},
        )
        self.assertEqual(cause["cause"], "DISPATCH_OR_FUSION")

    def test_community_intake_rejects_empty_observations_and_canary_blocks_strings_and_nan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rec = prove.build_prove_receipt(
                model_name="m.gguf", model_size_bytes=4 * 1024**3, sandrunes_pp_tps=200.0, sandrunes_tg_tps=50.0
            )
            ing = community_intake.ingest_community_prove_receipt(
                Path(td) / "obs.json", rec, submitter_handle="contributor1", issue_number=999
            )
            self.assertTrue(ing["ok"])
            self.assertEqual(ing["entry"]["trust_level"], "UNTRUSTED_COMMUNITY")
            self.assertFalse(ing["entry"]["anchor_promotion_eligible"])

            # M3: Empty hardware/model/results receipt with recomputed digest MUST be rejected.
            empty_rec = dict(rec)
            empty_rec["hardware"] = {}
            empty_rec["model"] = {}
            empty_rec["results"] = {"sandrunes": {}}
            empty_rec["receipt_sha256"] = prove._canonical_receipt_digest(empty_rec)
            with self.assertRaises(ValueError):
                community_intake.ingest_community_prove_receipt(
                    Path(td) / "obs.json", empty_rec, submitter_handle="contributor1", issue_number=1000
                )

        # B4: String "false" booleans, NaN thresholds, and duplicate rollout nodes MUST fail closed.
        r_str = community_intake.evaluate_canary_step(
            node_id="node_a", healthy="false", baseline_p99_ms=100.0, canary_p99_ms=100.0,  # type: ignore[arg-type]
            error_rate=0.0, token_parity_ok="false",  # type: ignore[arg-type]
        )
        self.assertEqual(r_str["action"], "AUTO_ROLLBACK")

        r_nan = community_intake.evaluate_canary_step(
            node_id="node_a", healthy=True, baseline_p99_ms=100.0, canary_p99_ms=1000.0,
            error_rate=1.0, token_parity_ok=True,
            max_p99_regression_ratio=float("nan"), max_error_rate=float("nan"),
        )
        self.assertEqual(r_nan["action"], "AUTO_ROLLBACK")

        self.assertFalse(community_intake.plan_sequential_canary_rollout(["a", "a"])["ok"])
        self.assertFalse(community_intake.plan_sequential_canary_rollout(["a", "b"], min_redundant_live=0)["ok"])


class TestPhase4HunterSynergiesDispatchLearnerPgo(unittest.TestCase):
    def test_hunter_prunes_hardware_falsifications_preserves_mandatory_and_rejects_nan(self) -> None:
        # M10: NaN counterfactual duration MUST raise ValueError.
        with self.assertRaises(ValueError):
            hunter.rank_counterfactual_critical_path(
                [{"name": "s1", "observed_ms": 100.0, "counterfactual_ms": float("nan")}]
            )

        # M10: Honeykrisp iq2_xs MMID_BATCH=True and case-variant DSpark MUST be pruned.
        d_hk = hunter.generate_constrained_interaction_design(
            {"quant": ["iq2_xs", "q4_k"], "mmid_batch": [True, False]},
            device_arch="honeykrisp",
        )
        self.assertTrue(all(not (c["quant"] == "iq2_xs" and c["mmid_batch"]) for c in d_hk["admitted"]))

        d_ds = hunter.generate_constrained_interaction_design(
            {"drafter": ["DSpark", "none"]}, bw_gbs=60.0, is_moe=True
        )
        self.assertEqual(len(d_ds["admitted"]), 1)
        self.assertEqual(d_ds["admitted"][0]["drafter"], "none")

        # M10: Invalid repeat in factorial grid MUST fail explicitly.
        trials = [
            {"a": 0, "b": 0, "step_ms": 100.0},
            {"a": 1, "b": 0, "step_ms": 85.0},
            {"a": 0, "b": 1, "step_ms": 90.0},
            {"a": 1, "b": 1, "step_ms": 70.0},
            {"a": 1, "b": 1, "step_ms": float("nan")},
        ]
        self.assertFalse(hunter.estimate_pairwise_interactions(trials, "a", "b", low_a=0, high_a=1, low_b=0, high_b=1)["ok"])

        # M10: Mandatory hunter check MUST NOT be dropped and MUST outrank ultra-fast optional check.
        sched = hunter.schedule_verification_plan(
            [
                {"check_id": "fast_opt", "is_hunter": False, "mandatory": False, "expected_seconds": 0.0001, "historical_catch_rate": 1.0},
                {"check_id": "mand_h", "is_hunter": True, "mandatory": True, "expected_seconds": 60.0, "historical_catch_rate": 0.5},
            ],
            pr_queue_nonempty=True,
        )
        self.assertEqual([c["check_id"] for c in sched["ordered_checks"]], ["mand_h", "fast_opt"])
        for bad_cost in (-1.0, 0.0, float("nan")):
            with self.assertRaises(ValueError):
                hunter.schedule_verification_plan([{"check_id": "c", "expected_seconds": bad_cost}])

    def test_dispatch_learner_rejects_nan_injection_and_preserves_threshold_precision(self) -> None:
        # M11: NaN training sample MUST raise ValueError.
        with self.assertRaises(ValueError):
            dispatch_learner.fit_dispatch_tree(
                [{"x": 1.0, "best_kernel": "A"}, {"x": 1.0, "best_kernel": "A"},
                 {"x": 2.0, "best_kernel": "B"}, {"x": 2.0, "best_kernel": "B"},
                 {"x": float("nan"), "best_kernel": "B"}],
                ["x"],
            )

        # M11: Non-identifier feature name and quote-injecting label MUST raise ValueError.
        with self.assertRaises(ValueError):
            dispatch_learner.fit_dispatch_tree([{"n + 1": 1.0, "best_kernel": "A"}], ["n + 1"])
        with self.assertRaises(ValueError):
            dispatch_learner.fit_dispatch_tree([{"n": 1.0, "best_kernel": 'A"B'}], ["n"])

        # M11: Close thresholds 1.00001 vs 1.00003 MUST emit exact round-trip threshold (not 1.0000).
        rows = [
            {"x": 1.00001, "best_kernel": "K_LO"},
            {"x": 1.00001, "best_kernel": "K_LO"},
            {"x": 1.00003, "best_kernel": "K_HI"},
            {"x": 1.00003, "best_kernel": "K_HI"},
        ]
        tree = dispatch_learner.fit_dispatch_tree(rows, ["x"], max_depth=2, min_samples_leaf=2)
        cpp = dispatch_learner.emit_cpp_dispatch_predicate(tree)
        self.assertIn("std::isfinite", cpp)
        self.assertNotIn("<= 1.0000)", cpp)
        parity = dispatch_learner.verify_emitted_threshold_parity(tree, rows)
        self.assertTrue(parity["ok"], parity)

        # M11: NaN prediction MUST raise ValueError.
        with self.assertRaises(ValueError):
            dispatch_learner.predict_dispatch_tree(tree, {"x": float("nan")})

        # m2: Empty workload ID or overlapping fixtures MUST raise; enable_thinlto=False emits pgo_bolt.
        with self.assertRaises(ValueError):
            dispatch_learner.build_host_pgo_bolt_plan(profile_workload_id="")
        with self.assertRaises(ValueError):
            dispatch_learner.build_host_pgo_bolt_plan(profile_fixtures=("f1",), validation_fixtures=("f1", "f2"))
        pgo_no_lto = dispatch_learner.build_host_pgo_bolt_plan(enable_thinlto=False, enable_bolt=True)
        self.assertIn("pgo_bolt", [v["id"] for v in pgo_no_lto["variants"]])
        self.assertNotIn("pgo_thinlto_bolt", [v["id"] for v in pgo_no_lto["variants"]])


if __name__ == "__main__":
    unittest.main()
