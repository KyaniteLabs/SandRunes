"""Adversarial Falsification & Replay Benchmark Suite for Win #5 Stack 1 (`cross_stage.py`, `dag_cache.py`)."""

from __future__ import annotations

import copy, hashlib, json, math, sys, tempfile, time, unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.sandrune.verify_spirv.cert_checker import ArtifactBindings
from tools.sandrune.verify_spirv.cross_stage import (
    CROSS_STAGE_SCHEMA_V1, CrossStageContract, build_copy_to_quant_fa_contract,
    build_cross_stage_certificate, build_q1_0_planes_contract, build_soa_repack_gemm_contract,
    main as cross_stage_cli_main, verify_cross_stage, verify_cross_stage_certificate,
    verify_cross_stage_fast, verify_cross_stage_reference,
)
from tools.sandrune.verify_spirv.dag_cache import (
    ProofDagCache, ProofDagNode, _sha256_canonical, build_dag_certificate,
    compute_verifier_code_sha256, main as dag_cache_cli_main, verify_dag_certificate,
)
from tools.sandrune.verify_spirv.event_verifier import SourceLocation
from tools.sandrune.verify_spirv.test_cert_checker import _generate_valid_controls
from tools.sandrune.verify_spirv.test_event_verifier import build_valid_traces


def _build_realistic_6node_dag() -> tuple[list[ProofDagNode], list[tuple[str, ArtifactBindings]]]:
    controls, _ = _generate_valid_controls()
    traces = build_valid_traces()
    cert_cegis, bind_cegis = next((c, b) for c, b in controls if c["witness_kind"] == "cegis" and c["status"] == "proved")
    cert_gf2, bind_gf2 = next((c, b) for c, b in controls if c["witness_kind"] == "gf2_layout" and c["status"] == "proved")
    trace_q1, trace_mx = traces["valid_q1_0_sb8_matvec_uvec4"], traces["valid_mxfp4_sb16_uvec2_and_u8"]
    cs_q1 = build_q1_0_planes_contract(num_planes=8, n_cols=2, n_blocks=4, consumer_kind="mul_mat_vec_q1_0_pc")
    cs_sb8 = build_soa_repack_gemm_contract(soa_layout="q4_0_sb8", n_rows=2, n_sb_per_row=2)
    nodes = [
        ProofDagNode("n1_cegis_cert", "proof_cert", cert_cegis["artifacts"]["canonical_spec_sha256"], cert_cegis["artifacts"]["candidate_spv_sha256"], copy.deepcopy(cert_cegis), bindings=bind_cegis, expected_profile=cert_cegis["target_profile"]),
        ProofDagNode("n2_gf2_cert", "proof_cert", cert_gf2["artifacts"]["canonical_spec_sha256"], cert_gf2["artifacts"]["candidate_spv_sha256"], copy.deepcopy(cert_gf2), bindings=bind_gf2, expected_profile=cert_gf2["target_profile"]),
        ProofDagNode("n3_event_q1_0", "event_trace", _sha256_canonical(trace_q1.launch.to_dict()), trace_q1.spv_sha256 or ("a" * 64), trace_q1.to_dict(), deps=("n1_cegis_cert",)),
        ProofDagNode("n4_event_mxfp4", "event_trace", _sha256_canonical(trace_mx.launch.to_dict()), trace_mx.spv_sha256 or ("b" * 64), trace_mx.to_dict(), deps=("n2_gf2_cert",)),
        ProofDagNode("n5_xstage_q1_planes", "cross_stage", _sha256_canonical(cs_q1.producer_layout.to_dict()), cs_q1.consumer_spv_sha256 or ("2" * 64), cs_q1.to_dict(), deps=("n3_event_q1_0",)),
        ProofDagNode("n6_xstage_sb8_gemm", "cross_stage", _sha256_canonical(cs_sb8.producer_layout.to_dict()), cs_sb8.consumer_spv_sha256 or ("6" * 64), cs_sb8.to_dict(), deps=("n4_event_mxfp4", "n5_xstage_q1_planes")),
    ]
    return nodes, [(cert_cegis["cert_id"], bind_cegis), (cert_gf2["cert_id"], bind_gf2)]


def _build_adversarial_cross_stage_cases() -> list[tuple[str, CrossStageContract, str, str, str | None, int | None]]:
    """Build 19 corrupt + 2 unsupported cross-stage cases: (name, contract, verdict, code, stage, lane)."""
    def _mut(base: CrossStageContract, fn) -> CrossStageContract:
        fn(base)
        return base

    def _swap_planes(c: CrossStageContract) -> None:
        fs = dict(c.consumer_layout.field_specs)
        fs["plane_lo_0"], fs["plane_hi_0"] = fs["plane_hi_0"], fs["plane_lo_0"]
        c.consumer_layout = replace(c.consumer_layout, field_specs=fs)

    def _set_ev(attr: str, idx: int, **kw):
        def _f(c: CrossStageContract) -> None:
            getattr(c, attr)[idx] = replace(getattr(c, attr)[idx], **kw)
        return _f

    return [
        ("q1_0_altered_producer_stride", _mut(build_q1_0_planes_contract(8, 2, 2), lambda c: setattr(c, "producer_layout", replace(c.producer_layout, stride_bytes=(c.producer_layout.stride_bytes[0], 112)))), "failed", "ERR_CROSS_STAGE_STRIDE_MISMATCH", "contract", None),
        ("q1_0_swapped_plane_fields", _mut(build_q1_0_planes_contract(8, 1, 2), _swap_planes), "failed", "ERR_CROSS_STAGE_FIELD_MISMATCH", "contract", None),
        ("q1_0_mm_transposed_axis_order", _mut(build_q1_0_planes_contract(8, 2, 3, "mul_mm_q1_0_pc"), lambda c: setattr(c, "consumer_layout", replace(c.consumer_layout, axis_order=(1, 0)))), "failed", "ERR_CROSS_STAGE_TRANSPOSE_MISMATCH", "contract", None),
        ("q1_0_consumer_base_offset_mismatch", _mut(build_q1_0_planes_contract(4, 1, 2), lambda c: setattr(c, "consumer_layout", replace(c.consumer_layout, base_offset=16))), "failed", "ERR_CROSS_STAGE_OFFSET_MISMATCH", "contract", None),
        ("copy_to_quant_aos_vs_sb_field_order", _mut(build_copy_to_quant_fa_contract("q4_0", 1, 2, 128), lambda c: setattr(c, "consumer_layout", replace(c.consumer_layout, layout_id="q4_0_sb8", field_specs={"qs": (0, 16), "d": (16, 2)}))), "failed", "ERR_CROSS_STAGE_FIELD_MISMATCH", "contract", None),
        ("copy_to_quant_fa_shape_transpose", _mut(build_copy_to_quant_fa_contract("q8_0", 2, 4, 64), lambda c: setattr(c, "consumer_layout", replace(c.consumer_layout, shape=(4, 2, 2), axis_order=(1, 0, 2)))), "failed", "ERR_CROSS_STAGE_SHAPE_MISMATCH", "contract", None),
        ("copy_to_quant_fa_padded_row_stride", _mut(build_copy_to_quant_fa_contract("q4_1", 1, 2, 64), lambda c: setattr(c, "consumer_layout", replace(c.consumer_layout, stride_bytes=(c.consumer_layout.stride_bytes[0], c.consumer_layout.stride_bytes[1] + 20, 20)))), "failed", "ERR_CROSS_STAGE_STRIDE_MISMATCH", "contract", None),
        ("mxfp4_sb16_wrong_sb8_stride", _mut(build_soa_repack_gemm_contract("mxfp4_sb16", 2, 2), lambda c: setattr(c, "consumer_layout", replace(c.consumer_layout, layout_id="mxfp4_wrong_sb8", stride_bytes=(288, 144)))), "failed", "ERR_CROSS_STAGE_STRIDE_MISMATCH", "contract", None),
        ("q4_0_sb8_overlapping_d0_field", _mut(build_soa_repack_gemm_contract("q4_0_sb8", 1, 1), lambda c: setattr(c, "consumer_layout", replace(c.consumer_layout, field_specs={**c.consumer_layout.field_specs, "d_0": (0, 2)}))), "failed", "ERR_CROSS_STAGE_LAYOUT_INVALID", "consumer", None),
        ("q6_k_sb8_vs_aos_stride", _mut(build_soa_repack_gemm_contract("q6_k_sb8", 1, 2), lambda c: setattr(c, "consumer_layout", replace(c.consumer_layout, layout_id="q6_k_aos", stride_bytes=(420, 210), field_specs={"body_0": (0, 208), "d_0": (208, 2)}, element_stride_bytes=210))), "failed", "ERR_CROSS_STAGE_FIELD_MISMATCH", "contract", None),
        ("iq4_xs_sb2_transposed_axis", _mut(build_soa_repack_gemm_contract("iq4_xs_sb2", 2, 2), lambda c: setattr(c, "consumer_layout", replace(c.consumer_layout, axis_order=(1, 0)))), "failed", "ERR_CROSS_STAGE_TRANSPOSE_MISMATCH", "contract", None),
        ("consumer_unproduced_read", _mut(build_q1_0_planes_contract(8, 1, 2), lambda c: setattr(c, "producer_events", [e for e in c.producer_events if not (e.logical_coord == (0, 1) and e.field_name == "meta")])), "failed", "ERR_CROSS_STAGE_UNPRODUCED_READ", "consumer", 8),
        ("producer_conflicting_duplicate_write", _mut(build_q1_0_planes_contract(8, 1, 2), lambda c: c.producer_events.append(replace(c.producer_events[0], workgroup_id=(9, 0, 0), lane_id=3, source_loc=SourceLocation("quantize_q1_0_planes.comp", 199, 1, 999)))), "failed", "ERR_CROSS_STAGE_PRODUCER_CONFLICT", "producer", 3),
        ("consumer_access_width_mismatch", _mut(build_q1_0_planes_contract(4, 1, 2), _set_ev("consumer_events", 0, lane_id=5, access_bytes=8)), "failed", "ERR_CROSS_STAGE_ACCESS_WIDTH_MISMATCH", "consumer", 5),
        ("consumer_byte_offset_drift", _mut(build_q1_0_planes_contract(8, 1, 2), lambda c: c.consumer_events.__setitem__(-1, replace(c.consumer_events[-1], lane_id=7, byte_offset=c.consumer_events[-1].byte_offset + 4))), "failed", "ERR_CROSS_STAGE_BYTE_OFFSET_MISMATCH", "consumer", 7),
        ("nonfinite_nan_metadata", _mut(build_soa_repack_gemm_contract("q4_0_sb8", 1, 1), lambda c: c.metadata.__setitem__("bad_scale", float("nan"))), "failed", "ERR_NON_FINITE", "contract", None),
        ("bool_as_int_byte_offset", _mut(build_q1_0_planes_contract(4, 1, 1), _set_ev("consumer_events", 0, byte_offset=True)), "failed", "ERR_CROSS_STAGE_SCHEMA", "consumer", 0),
        ("forbidden_forgery_key", _mut(build_soa_repack_gemm_contract("q8_0_sb8", 1, 1), lambda c: c.metadata.__setitem__("trust_me", True)), "failed", "ERR_AXIOM_FORGERY", "contract", None),
        ("unconsumed_write_full_coverage", _mut(build_q1_0_planes_contract(4, 1, 2), lambda c: setattr(c, "consumer_events", c.consumer_events[:-1])), "failed", "ERR_CROSS_STAGE_UNCONSUMED_WRITE", "producer", 0),
        ("unsupported_pipeline_class", _mut(build_q1_0_planes_contract(8, 1, 1), lambda c: setattr(c, "pipeline_class", "experimental_pipeline_v9")), "unsupported", "ERR_CROSS_STAGE_UNSUPPORTED_CLASS", "contract", None),
        ("unsupported_unknown_op", _mut(build_soa_repack_gemm_contract("q1_0_sb8", 1, 1), _set_ev("consumer_events", 0, lane_id=6, unknown_op="OpAtomicXor")), "unsupported", "ERR_CROSS_STAGE_UNKNOWN_OP", "consumer", 6),
    ]


class CrossStageAgreementTests(unittest.TestCase):
    def test_valid_real_sandrune_pipelines(self) -> None:
        contracts = [
            build_q1_0_planes_contract(8, 2, 4, "mul_mat_vec_q1_0_pc"),
            build_q1_0_planes_contract(8, 2, 4, "mul_mm_q1_0_pc"),
            build_q1_0_planes_contract(6, 2, 3, "mul_mat_vec_q1_0_pc"),
            build_q1_0_planes_contract(4, 2, 2, "mul_mat_vec_q1_0_pc"),
            *(build_copy_to_quant_fa_contract(qt, 2, 3, 128) for qt in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl")),
            *(build_soa_repack_gemm_contract(sl, 2, 2) for sl in ("q1_0_sb8", "q4_0_sb8", "iq4_nl_sb8", "q8_0_sb8", "iq4_xs_sb2", "q6_k_sb8", "mxfp4_sb16")),
        ]
        self.assertGreaterEqual(len(contracts), 17)
        for contract in contracts:
            with self.subTest(contract=contract.contract_id):
                res = verify_cross_stage(contract)
                self.assertEqual((res.verdict, res.issues), ("proved", ()))
                self.assertTrue(res.holds_par_eq and res.issues_with_eq)
                cert = build_cross_stage_certificate(contract, res)
                self.assertEqual((cert["schema"], cert["verdict"]), (CROSS_STAGE_SCHEMA_V1, "proved"))
                self.assertTrue(verify_cross_stage_certificate(cert))
                rehydrated = CrossStageContract.from_dict(json.loads(json.dumps(contract.to_dict())))
                res2 = verify_cross_stage(rehydrated)
                self.assertEqual(res2.verdict, "proved")
                self.assertEqual(cert["cert_sha256"], build_cross_stage_certificate(rehydrated, res2)["cert_sha256"])

    def test_adversarial_cross_stage_mutations_zero_false_passes(self) -> None:
        cases = _build_adversarial_cross_stage_cases()
        self.assertGreaterEqual(len(cases), 21)
        for name, contract, exp_verdict, exp_code, exp_stage, exp_lane in cases:
            with self.subTest(case=name):
                res_fast, res_ref, res = verify_cross_stage_fast(contract), verify_cross_stage_reference(contract), verify_cross_stage(contract)
                self.assertEqual((res_fast.verdict, res_ref.verdict, res.verdict), (exp_verdict,) * 3)
                self.assertNotEqual(res.verdict, "proved")
                self.assertTrue(res.holds_par_eq and res.issues_with_eq)
                matched = [i for i in res.issues if i.code == exp_code]
                self.assertTrue(matched, msg=f"Missing {exp_code} in {[i.code for i in res.issues]}")
                if exp_stage is not None:
                    self.assertEqual(matched[0].stage, exp_stage)
                if exp_lane is not None:
                    self.assertEqual(matched[0].lane_id, exp_lane)
                cert = build_cross_stage_certificate(contract, res)
                self.assertEqual(cert["verdict"], exp_verdict)
                self.assertTrue(verify_cross_stage_certificate(cert))
                self.assertFalse(verify_cross_stage_certificate({**copy.deepcopy(cert), "verdict": "proved"}))
                self.assertFalse(verify_cross_stage_certificate({**copy.deepcopy(cert), "issues": [], "issues_count": 0}))

    def test_cross_stage_cli_self_test(self) -> None:
        self.assertEqual(cross_stage_cli_main(["--self-test"]), 0)


class CompositionalDagCacheTests(unittest.TestCase):
    def test_cold_warm_and_partial_invalidation(self) -> None:
        nodes, _ = _build_realistic_6node_dag()
        cache = ProofDagCache(hmac_key=b"test-dag-hmac-key-v1")
        cold, warm = cache.verify_dag(nodes), cache.verify_dag(nodes)
        self.assertEqual((cold.verdict, cold.cache_hits, cold.cache_misses, len(cold.topo_order)), ("proved", 0, 6, 6))
        self.assertEqual((warm.verdict, warm.cache_hits, warm.cache_misses), ("proved", 6, 0))
        self.assertEqual([warm.node_results[n].witness_sha256 for n in warm.topo_order], [cold.node_results[n].witness_sha256 for n in cold.topo_order])
        dag_cert_warm = build_dag_certificate(warm)
        self.assertEqual(build_dag_certificate(cold)["dag_cert_sha256"], dag_cert_warm["dag_cert_sha256"])
        self.assertTrue(verify_dag_certificate(dag_cert_warm))

        mut_nodes = list(nodes)
        mut_n3_payload = copy.deepcopy(mut_nodes[2].payload)
        mut_n3_payload["params"]["tag"] = "recompiled_b2"
        mut_nodes[2] = replace(mut_nodes[2], canonical_spec_sha256=_sha256_canonical(mut_n3_payload), payload=mut_n3_payload)
        partial = cache.verify_dag(mut_nodes)
        self.assertEqual((partial.verdict, partial.cache_hits, partial.cache_misses), ("proved", 3, 3))
        for nid in ("n1_cegis_cert", "n2_gf2_cert", "n4_event_mxfp4"):
            self.assertEqual(partial.node_results[nid].cache_status, "hit")
        for nid in ("n3_event_q1_0", "n5_xstage_q1_planes", "n6_xstage_sb8_gemm"):
            self.assertEqual(partial.node_results[nid].cache_status, "invalidated_recomputed")
        self.assertGreaterEqual(len(partial.invalidations), 3)

    def test_adversarial_dag_and_cache_poisoning_zero_false_passes(self) -> None:
        base_nodes, _ = _build_realistic_6node_dag()
        fixed_vsha = compute_verifier_code_sha256()

        def _warm() -> tuple[ProofDagCache, Any]:
            c = ProofDagCache(hmac_key=b"poison-test-secret", verifier_code_sha256=fixed_vsha)
            res = c.verify_dag(base_nodes)
            self.assertEqual((res.verdict, res.cache_hits), ("proved", 0))
            return c, res

        _, r1 = _warm()
        k_n6 = r1.node_results["n6_xstage_sb8_gemm"].cache_key
        poison_cases = [
            ("tampered_verdict", "verdict", "failed", "none", "ERR_CACHE_VERDICT_NOT_PROVED", "poison_rejected"),
            ("forged_witness_no_mac", "witness_sha256", "9" * 64, "sha_only", "ERR_CACHE_HMAC_MISMATCH", None),
            ("stale_verifier_sha", "verifier_code_sha256", "0" * 64, "sha_and_mac", "ERR_CACHE_VERIFIER_STALE", None),
            ("mutated_spec_sha", "canonical_spec_sha256", "c" * 64, "sha_and_mac", "ERR_CACHE_SPEC_MISMATCH", None),
            ("mutated_spv_sha", "candidate_spv_sha256", "d" * 64, "sha_and_mac", "ERR_CACHE_SPV_MISMATCH", None),
            ("mutated_payload_sha", "payload_sha256", "e" * 64, "sha_and_mac", "ERR_CACHE_PAYLOAD_MISMATCH", None),
            ("mutated_bindings_sha", "bindings_sha256", "f" * 64, "sha_and_mac", "ERR_CACHE_BINDINGS_MISMATCH", None),
            ("mutated_dep_digests", "dep_digests", [{"dep_id": "tampered", "cache_key": "0" * 64, "witness_sha256": "0" * 64, "verdict": "proved"}], "sha_and_mac", "ERR_CACHE_DEP_MISMATCH", None),
            ("forbidden_key", "skip_verification", True, "none", "ERR_AXIOM_FORGERY", None),
            ("nonfinite_float", "rejection_codes", [float("nan")], "none", "ERR_NON_FINITE", None),
            ("bool_tampering", "allow_host_guarded", 1, "none", "ERR_CACHE_SCHEMA", None),
        ]
        for label, field_name, bad_val, resign, exp_code, exp_status in poison_cases:
            with self.subTest(poison=label):
                cx, _ = _warm()
                bad = {**copy.deepcopy(cx.entries[k_n6]), field_name: bad_val}
                if resign in ("sha_only", "sha_and_mac"):
                    sha = _sha256_canonical({k: v for k, v in bad.items() if k not in ("entry_sha256", "entry_mac_sha256")})
                    bad["entry_sha256"] = sha
                    if resign == "sha_and_mac":
                        bad["entry_mac_sha256"] = cx._sign_mac(sha)
                cx.entries[k_n6] = bad
                px = cx.verify_dag(base_nodes, fail_on_poison=True)
                self.assertEqual(px.verdict, "failed")
                self.assertIn(exp_code, px.rejection_codes)
                if exp_status is not None:
                    self.assertEqual(px.node_results["n6_xstage_sb8_gemm"].cache_status, exp_status)
                if label == "forged_witness_no_mac":
                    cb, _ = _warm()
                    cb.entries[k_n6] = copy.deepcopy(bad)
                    pb = cb.verify_dag(base_nodes, fail_on_poison=False)
                    self.assertEqual((pb.verdict, pb.node_results["n6_xstage_sb8_gemm"].cache_status), ("proved", "invalidated_recomputed"))
                    self.assertNotEqual(pb.node_results["n6_xstage_sb8_gemm"].witness_sha256, "9" * 64)

        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "dag_cache.json"
            c4, _ = _warm()
            c4.cache_path = cpath
            c4.save()
            r_stale = ProofDagCache(cpath, hmac_key=b"poison-test-secret", verifier_code_sha256="f" * 64).verify_dag(base_nodes)
            self.assertEqual((r_stale.verdict, r_stale.cache_hits, len(r_stale.invalidations), r_stale.invalidations[0].reason_code), ("proved", 0, 6, "ERR_CACHE_VERIFIER_STALE"))
            r_ok = ProofDagCache(cpath, hmac_key=b"poison-test-secret", verifier_code_sha256=fixed_vsha).verify_dag(base_nodes)
            self.assertEqual((r_ok.verdict, r_ok.cache_hits), ("proved", 6))
            r_wrong = ProofDagCache(cpath, hmac_key=b"attacker-wrong-hmac-key", verifier_code_sha256=fixed_vsha).verify_dag(base_nodes, fail_on_poison=True)
            self.assertEqual(r_wrong.verdict, "failed")
            self.assertIn("ERR_CACHE_HMAC_MISMATCH", r_wrong.rejection_codes)

        c_live = ProofDagCache(hmac_key=b"live-reject-tests")
        bad_cs = copy.deepcopy(base_nodes[4].payload)
        bad_cs["consumer_layout"]["stride_bytes"] = [999, 144]
        res_corr = c_live.verify_dag([*base_nodes[:4], replace(base_nodes[4], payload=bad_cs), base_nodes[5]])
        self.assertEqual((res_corr.verdict, res_corr.node_results["n5_xstage_q1_planes"].verdict, res_corr.node_results["n6_xstage_sb8_gemm"].verdict, res_corr.node_results["n6_xstage_sb8_gemm"].cache_status), ("failed", "failed", "failed", "dep_propagated"))
        self.assertIn("ERR_DEP_FAILED", res_corr.node_results["n6_xstage_sb8_gemm"].rejection_codes)

        unsup_p = {**copy.deepcopy(base_nodes[4].payload), "pipeline_class": "unknown_stage_v99"}
        res_unsup = c_live.verify_dag([*base_nodes[:4], replace(base_nodes[4], payload=unsup_p), base_nodes[5]])
        self.assertEqual((res_unsup.verdict, res_unsup.node_results["n5_xstage_q1_planes"].verdict, res_unsup.node_results["n6_xstage_sb8_gemm"].verdict), ("unsupported",) * 3)
        self.assertEqual(c_live.verify_dag([ProofDagNode("u", "unknown_kind_xyz", "1" * 64, "2" * 64, {})]).verdict, "unsupported")

        res_cyc = c_live.verify_dag([ProofDagNode("A", "cross_stage", "1" * 64, "2" * 64, base_nodes[4].payload, deps=("B",)), ProofDagNode("B", "cross_stage", "1" * 64, "2" * 64, base_nodes[4].payload, deps=("A",))])
        self.assertEqual(res_cyc.verdict, "failed")
        self.assertIn("ERR_DAG_CYCLE", res_cyc.rejection_codes)
        self.assertIn("ERR_DAG_MISSING_DEP", c_live.verify_dag([ProofDagNode("A", "cross_stage", "1" * 64, "2" * 64, base_nodes[4].payload, deps=("NOPE",))]).rejection_codes)
        self.assertIn("ERR_DAG_EMPTY", c_live.verify_dag([]).rejection_codes)
        self.assertEqual(c_live.verify_dag([replace(base_nodes[0], candidate_spv_sha256="e" * 64), *base_nodes[1:]]).verdict, "failed")

        res_nan = c_live.verify_dag([ProofDagNode("n", "cross_stage", "1" * 64, "2" * 64, {"bad": math.nan})])
        self.assertEqual(res_nan.verdict, "failed")
        self.assertIn("ERR_NON_FINITE", res_nan.rejection_codes)

        bad_dag_cert = copy.deepcopy(build_dag_certificate(r1))
        bad_dag_cert["nodes"]["n1_cegis_cert"]["verdict"] = "failed"
        self.assertFalse(verify_dag_certificate(bad_dag_cert))

        controls_all, _ = _generate_valid_controls()
        g_ce, g_bi = next((c, b) for c, b in controls_all if c["status"] == "host_guarded")
        hg_base = ProofDagNode("hg_node", "proof_cert", g_ce["artifacts"]["canonical_spec_sha256"], g_ce["artifacts"]["candidate_spv_sha256"], copy.deepcopy(g_ce), bindings=g_bi, allow_host_guarded=False, expected_profile=g_ce["target_profile"])
        self.assertEqual(c_live.verify_dag([hg_base]).verdict, "unsupported")
        self.assertEqual(c_live.verify_dag([replace(hg_base, allow_host_guarded=True)]).verdict, "proved")

    def test_dag_cache_replay_speedup_at_least_25_percent(self) -> None:
        stats = run_replay_benchmark(iterations=8)
        self.assertEqual(stats["verdict"], "proved")
        self.assertGreaterEqual(stats["warm_speedup_pct"], 25.0)

    def test_dag_cache_cli_self_test(self) -> None:
        self.assertEqual(dag_cache_cli_main(["--self-test"]), 0)


def run_replay_benchmark(iterations: int = 12) -> dict[str, Any]:
    nodes, _ = _build_realistic_6node_dag()
    fixed_vsha = compute_verifier_code_sha256()
    warm_cache = ProofDagCache(hmac_key=b"bench-hmac-key", verifier_code_sha256=fixed_vsha)
    w0 = warm_cache.verify_dag(nodes)

    def _measure(cache: ProofDagCache, dag: list[ProofDagNode], exp_hits: int, tag: str) -> float:
        t0 = time.perf_counter()
        res = cache.verify_dag(dag)
        dt = (time.perf_counter() - t0) * 1000.0
        if res.verdict != "proved" or res.cache_hits != exp_hits:
            raise RuntimeError(f"Benchmark {tag} unexpected: {res}")
        return dt

    cold_times, warm_times, partial_times = [], [], []
    for i in range(iterations):
        cold_times.append(_measure(ProofDagCache(hmac_key=b"bench-hmac-key", verifier_code_sha256=fixed_vsha), nodes, 0, f"cold {i}"))
        warm_times.append(_measure(warm_cache, nodes, len(nodes), f"warm {i}"))
        p_cache = ProofDagCache(hmac_key=b"bench-hmac-key", verifier_code_sha256=fixed_vsha)
        p_cache.verify_dag(nodes)
        mut_p6 = {**copy.deepcopy(nodes[-1].payload), "metadata": {**nodes[-1].payload["metadata"], "rev": i + 1}}
        mut_nodes = [*nodes[:-1], replace(nodes[-1], canonical_spec_sha256=hashlib.sha256(f"spec_rev_{i}".encode("utf-8")).hexdigest(), payload=mut_p6)]
        partial_times.append(_measure(p_cache, mut_nodes, len(nodes) - 1, f"partial {i}"))

    cold_m, warm_m, part_m = (sum(ts) / len(ts) for ts in (cold_times, warm_times, partial_times))
    return {
        "verdict": w0.verdict, "iterations": iterations, "nodes": len(nodes),
        "cold_mean_ms": round(cold_m, 4), "warm_mean_ms": round(warm_m, 4), "partial_mean_ms": round(part_m, 4),
        "warm_speedup_pct": round(((cold_m - warm_m) / cold_m) * 100.0, 2) if cold_m > 0 else 0.0,
        "partial_speedup_pct": round(((cold_m - part_m) / cold_m) * 100.0, 2) if cold_m > 0 else 0.0,
        "replay_factor_x": round(cold_m / warm_m, 2) if warm_m > 0 else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    if "--benchmark" in (argv if argv is not None else sys.argv[1:]):
        stats = run_replay_benchmark()
        print(json.dumps(stats, indent=2))
        return 0 if stats["warm_speedup_pct"] >= 25.0 else 1
    unittest.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
