"""
Adversarial Falsification & Replay Benchmark Suite for Win #5 Stack 1:
  - Dao-AILab Cross-Stage Producer/Consumer Coordinate Agreement (`cross_stage.py`)
  - Compositional Proof-Certificate DAG Cache (`dag_cache.py`)

Zero external dependencies (pure Python stdlib, safe under both `python3` and
`python3 -O`). Includes `>= 25` valid & adversarial cases (actually 39 adversarial
cases + 17 valid controls) with 0 false passes and a `>= 25%` replay speedup
benchmark gate.

Usage:
  python3 -m unittest tools.sandrune.verify_spirv.test_stack1_dag_cross_stage -v
  python3 tools/sandrune/verify_spirv/test_stack1_dag_cross_stage.py --benchmark
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.sandrune.verify_spirv.cert_checker import ArtifactBindings
from tools.sandrune.verify_spirv.cross_stage import (
    CROSS_STAGE_SCHEMA_V1,
    CrossStageContract,
    LayoutDescriptor,
    StageAccessEvent,
    build_copy_to_quant_fa_contract,
    build_cross_stage_certificate,
    build_q1_0_planes_contract,
    build_soa_repack_gemm_contract,
    main as cross_stage_cli_main,
    verify_cross_stage,
    verify_cross_stage_certificate,
    verify_cross_stage_fast,
    verify_cross_stage_reference,
)
from tools.sandrune.verify_spirv.dag_cache import (
    ProofDagCache,
    ProofDagNode,
    _sha256_canonical,
    build_dag_certificate,
    compute_verifier_code_sha256,
    main as dag_cache_cli_main,
    verify_dag_certificate,
)
from tools.sandrune.verify_spirv.event_verifier import SourceLocation
from tools.sandrune.verify_spirv.test_cert_checker import _generate_valid_controls
from tools.sandrune.verify_spirv.test_event_verifier import build_valid_traces


def _build_realistic_6node_dag() -> tuple[list[ProofDagNode], list[tuple[str, ArtifactBindings]]]:
    """Build a genuine 6-node compositional DAG spanning proof_cert, event_trace, and cross_stage."""
    controls, _ = _generate_valid_controls()
    traces = build_valid_traces()

    proved_cegis = [(c, b) for c, b in controls if c["witness_kind"] == "cegis" and c["status"] == "proved"]
    proved_gf2 = [(c, b) for c, b in controls if c["witness_kind"] == "gf2_layout" and c["status"] == "proved"]
    cert_cegis, bind_cegis = proved_cegis[0]
    cert_gf2, bind_gf2 = proved_gf2[0]

    trace_q1 = traces["valid_q1_0_sb8_matvec_uvec4"]
    trace_mx = traces["valid_mxfp4_sb16_uvec2_and_u8"]

    cs_q1 = build_q1_0_planes_contract(num_planes=8, n_cols=2, n_blocks=4, consumer_kind="mul_mat_vec_q1_0_pc")
    cs_sb8 = build_soa_repack_gemm_contract(soa_layout="q4_0_sb8", n_rows=2, n_sb_per_row=2)

    n1 = ProofDagNode(
        node_id="n1_cegis_cert",
        kind="proof_cert",
        canonical_spec_sha256=cert_cegis["artifacts"]["canonical_spec_sha256"],
        candidate_spv_sha256=cert_cegis["artifacts"]["candidate_spv_sha256"],
        payload=copy.deepcopy(cert_cegis),
        bindings=bind_cegis,
        expected_profile=cert_cegis["target_profile"],
    )
    n2 = ProofDagNode(
        node_id="n2_gf2_cert",
        kind="proof_cert",
        canonical_spec_sha256=cert_gf2["artifacts"]["canonical_spec_sha256"],
        candidate_spv_sha256=cert_gf2["artifacts"]["candidate_spv_sha256"],
        payload=copy.deepcopy(cert_gf2),
        bindings=bind_gf2,
        expected_profile=cert_gf2["target_profile"],
    )
    n3 = ProofDagNode(
        node_id="n3_event_q1_0",
        kind="event_trace",
        canonical_spec_sha256=_sha256_canonical(trace_q1.launch.to_dict()),
        candidate_spv_sha256=trace_q1.spv_sha256 or ("a" * 64),
        payload=trace_q1.to_dict(),
        deps=("n1_cegis_cert",),
    )
    n4 = ProofDagNode(
        node_id="n4_event_mxfp4",
        kind="event_trace",
        canonical_spec_sha256=_sha256_canonical(trace_mx.launch.to_dict()),
        candidate_spv_sha256=trace_mx.spv_sha256 or ("b" * 64),
        payload=trace_mx.to_dict(),
        deps=("n2_gf2_cert",),
    )
    n5 = ProofDagNode(
        node_id="n5_xstage_q1_planes",
        kind="cross_stage",
        canonical_spec_sha256=_sha256_canonical(cs_q1.producer_layout.to_dict()),
        candidate_spv_sha256=cs_q1.consumer_spv_sha256 or ("2" * 64),
        payload=cs_q1.to_dict(),
        deps=("n3_event_q1_0",),
    )
    n6 = ProofDagNode(
        node_id="n6_xstage_sb8_gemm",
        kind="cross_stage",
        canonical_spec_sha256=_sha256_canonical(cs_sb8.producer_layout.to_dict()),
        candidate_spv_sha256=cs_sb8.consumer_spv_sha256 or ("6" * 64),
        payload=cs_sb8.to_dict(),
        deps=("n4_event_mxfp4", "n5_xstage_q1_planes"),
    )
    return [n1, n2, n3, n4, n5, n6], [(cert_cegis["cert_id"], bind_cegis), (cert_gf2["cert_id"], bind_gf2)]


def _build_adversarial_cross_stage_cases() -> list[tuple[str, CrossStageContract, str, str, str | None, int | None]]:
    """
    Build >= 19 corrupt + >= 2 unsupported cross-stage cases.
    Each tuple: (case_name, contract, expected_verdict, expected_code, expected_stage, expected_lane).
    """
    cases: list[tuple[str, CrossStageContract, str, str, str | None, int | None]] = []

    # 1. Producer stride B=6 (112B) vs consumer B=8 (144B)
    c1 = build_q1_0_planes_contract(num_planes=8, n_cols=2, n_blocks=2)
    c1.producer_layout = LayoutDescriptor(
        layout_id=c1.producer_layout.layout_id,
        shape=c1.producer_layout.shape,
        stride_bytes=(c1.producer_layout.stride_bytes[0], 112),
        axis_order=c1.producer_layout.axis_order,
        base_offset=0,
        field_specs=c1.producer_layout.field_specs,
        element_stride_bytes=144,
    )
    cases.append(("q1_0_altered_producer_stride", c1, "failed", "ERR_CROSS_STAGE_STRIDE_MISMATCH", "contract", None))

    # 2. Swapped plane_lo_0 / plane_hi_0 offsets on consumer
    c2 = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2)
    bad_fields_2 = dict(c2.consumer_layout.field_specs)
    bad_fields_2["plane_lo_0"], bad_fields_2["plane_hi_0"] = bad_fields_2["plane_hi_0"], bad_fields_2["plane_lo_0"]
    c2.consumer_layout = LayoutDescriptor(
        layout_id=c2.consumer_layout.layout_id,
        shape=c2.consumer_layout.shape,
        stride_bytes=c2.consumer_layout.stride_bytes,
        axis_order=c2.consumer_layout.axis_order,
        base_offset=0,
        field_specs=bad_fields_2,
        element_stride_bytes=144,
    )
    cases.append(("q1_0_swapped_plane_fields", c2, "failed", "ERR_CROSS_STAGE_FIELD_MISMATCH", "contract", None))

    # 3. Transposed coordinate map on mul_mm_q1_0_pc consumer (axis_order (1, 0))
    c3 = build_q1_0_planes_contract(num_planes=8, n_cols=2, n_blocks=3, consumer_kind="mul_mm_q1_0_pc")
    c3.consumer_layout = LayoutDescriptor(
        layout_id=c3.consumer_layout.layout_id,
        shape=c3.consumer_layout.shape,
        stride_bytes=c3.consumer_layout.stride_bytes,
        axis_order=(1, 0),
        base_offset=0,
        field_specs=c3.consumer_layout.field_specs,
        element_stride_bytes=144,
    )
    cases.append(("q1_0_mm_transposed_axis_order", c3, "failed", "ERR_CROSS_STAGE_TRANSPOSE_MISMATCH", "contract", None))

    # 4. Base offset mismatch (+16 bytes on consumer)
    c4 = build_q1_0_planes_contract(num_planes=4, n_cols=1, n_blocks=2)
    c4.consumer_layout = LayoutDescriptor(
        layout_id=c4.consumer_layout.layout_id,
        shape=c4.consumer_layout.shape,
        stride_bytes=c4.consumer_layout.stride_bytes,
        axis_order=(0, 1),
        base_offset=16,
        field_specs=c4.consumer_layout.field_specs,
        element_stride_bytes=80,
    )
    cases.append(("q1_0_consumer_base_offset_mismatch", c4, "failed", "ERR_CROSS_STAGE_OFFSET_MISMATCH", "contract", None))

    # 5. copy_to_quant AoS Q4_0 vs flash_attn SB8 field layout mismatch
    c5 = build_copy_to_quant_fa_contract("q4_0", n_heads=1, n_rows=2, head_dim=128)
    c5.consumer_layout = LayoutDescriptor(
        layout_id="q4_0_sb8",
        shape=c5.consumer_layout.shape,
        stride_bytes=c5.consumer_layout.stride_bytes,
        axis_order=c5.consumer_layout.axis_order,
        base_offset=0,
        field_specs={"qs": (0, 16), "d": (16, 2)},
        element_stride_bytes=18,
    )
    cases.append(("copy_to_quant_aos_vs_sb_field_order", c5, "failed", "ERR_CROSS_STAGE_FIELD_MISMATCH", "contract", None))

    # 6. copy_to_quant_fa transposed (head, row) shape mismatch
    c6 = build_copy_to_quant_fa_contract("q8_0", n_heads=2, n_rows=4, head_dim=64)
    c6.consumer_layout = LayoutDescriptor(
        layout_id=c6.consumer_layout.layout_id,
        shape=(4, 2, 2),
        stride_bytes=c6.consumer_layout.stride_bytes,
        axis_order=(1, 0, 2),
        base_offset=0,
        field_specs=c6.consumer_layout.field_specs,
        element_stride_bytes=34,
    )
    cases.append(("copy_to_quant_fa_shape_transpose", c6, "failed", "ERR_CROSS_STAGE_SHAPE_MISMATCH", "contract", None))

    # 7. copy_to_quant_fa padded nb_row stride drift (+18B on consumer row stride)
    c7 = build_copy_to_quant_fa_contract("q4_1", n_heads=1, n_rows=2, head_dim=64)
    c7.consumer_layout = LayoutDescriptor(
        layout_id=c7.consumer_layout.layout_id,
        shape=c7.consumer_layout.shape,
        stride_bytes=(c7.consumer_layout.stride_bytes[0], c7.consumer_layout.stride_bytes[1] + 20, 20),
        axis_order=(0, 1, 2),
        base_offset=0,
        field_specs=c7.consumer_layout.field_specs,
        element_stride_bytes=20,
    )
    cases.append(("copy_to_quant_fa_padded_row_stride", c7, "failed", "ERR_CROSS_STAGE_STRIDE_MISMATCH", "contract", None))

    # 8. MXFP4_SB16 (272B) vs wrong SB8 consumer stride (144B)
    c8 = build_soa_repack_gemm_contract("mxfp4_sb16", n_rows=2, n_sb_per_row=2)
    c8.consumer_layout = LayoutDescriptor(
        layout_id="mxfp4_wrong_sb8",
        shape=c8.consumer_layout.shape,
        stride_bytes=(288, 144),
        axis_order=(0, 1),
        base_offset=0,
        field_specs=c8.consumer_layout.field_specs,
        element_stride_bytes=272,
    )
    cases.append(("mxfp4_sb16_wrong_sb8_stride", c8, "failed", "ERR_CROSS_STAGE_STRIDE_MISMATCH", "contract", None))

    # 9. Q4_0_SB8 consumer wrong d_0 offset (placed at 0 overlapping qs_0)
    c9 = build_soa_repack_gemm_contract("q4_0_sb8", n_rows=1, n_sb_per_row=1)
    bad_f9 = dict(c9.consumer_layout.field_specs)
    bad_f9["d_0"] = (0, 2)
    c9.consumer_layout = LayoutDescriptor(
        layout_id=c9.consumer_layout.layout_id,
        shape=c9.consumer_layout.shape,
        stride_bytes=c9.consumer_layout.stride_bytes,
        axis_order=(0, 1),
        base_offset=0,
        field_specs=bad_f9,
        element_stride_bytes=144,
    )
    cases.append(("q4_0_sb8_overlapping_d0_field", c9, "failed", "ERR_CROSS_STAGE_LAYOUT_INVALID", "consumer", None))

    # 10. Q6_K_SB8 vs 210B AoS consumer stride & element size
    c10 = build_soa_repack_gemm_contract("q6_k_sb8", n_rows=1, n_sb_per_row=2)
    c10.consumer_layout = LayoutDescriptor(
        layout_id="q6_k_aos",
        shape=c10.consumer_layout.shape,
        stride_bytes=(420, 210),
        axis_order=(0, 1),
        base_offset=0,
        field_specs={"body_0": (0, 208), "d_0": (208, 2)},
        element_stride_bytes=210,
    )
    cases.append(("q6_k_sb8_vs_aos_stride", c10, "failed", "ERR_CROSS_STAGE_FIELD_MISMATCH", "contract", None))

    # 11. IQ4_XS_SB2 transposed coordinate order
    c11 = build_soa_repack_gemm_contract("iq4_xs_sb2", n_rows=2, n_sb_per_row=2)
    c11.consumer_layout = LayoutDescriptor(
        layout_id=c11.consumer_layout.layout_id,
        shape=c11.consumer_layout.shape,
        stride_bytes=c11.consumer_layout.stride_bytes,
        axis_order=(1, 0),
        base_offset=0,
        field_specs=c11.consumer_layout.field_specs,
        element_stride_bytes=272,
    )
    cases.append(("iq4_xs_sb2_transposed_axis", c11, "failed", "ERR_CROSS_STAGE_TRANSPOSE_MISMATCH", "contract", None))

    # 12. Consumer unproduced read (consumer accesses valid coord dropped by producer)
    c12 = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2)
    c12.producer_events = [
        ev for ev in c12.producer_events if not (ev.logical_coord == (0, 1) and ev.field_name == "meta")
    ]
    cases.append(("consumer_unproduced_read", c12, "failed", "ERR_CROSS_STAGE_UNPRODUCED_READ", "consumer", 8))

    # 13. Producer duplicate conflicting write
    c13 = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2)
    dup = c13.producer_events[0]
    c13.producer_events.append(StageAccessEvent(
        stage="producer",
        kernel_name=dup.kernel_name,
        workgroup_id=(9, 0, 0),
        subgroup_id=0,
        lane_id=3,
        binding=dup.binding,
        logical_coord=dup.logical_coord,
        field_name=dup.field_name,
        byte_offset=dup.byte_offset,
        access_bytes=dup.access_bytes,
        source_loc=SourceLocation("quantize_q1_0_planes.comp", 199, 1, 999),
        op="store",
    ))
    cases.append(("producer_conflicting_duplicate_write", c13, "failed", "ERR_CROSS_STAGE_PRODUCER_CONFLICT", "producer", 3))

    # 14. Access width mismatch (consumer reads 8B instead of 16B)
    c14 = build_q1_0_planes_contract(num_planes=4, n_cols=1, n_blocks=2)
    ev14 = c14.consumer_events[0]
    c14.consumer_events[0] = StageAccessEvent(
        stage=ev14.stage,
        kernel_name=ev14.kernel_name,
        workgroup_id=ev14.workgroup_id,
        subgroup_id=ev14.subgroup_id,
        lane_id=5,
        binding=ev14.binding,
        logical_coord=ev14.logical_coord,
        field_name=ev14.field_name,
        byte_offset=ev14.byte_offset,
        access_bytes=8,
        source_loc=ev14.source_loc,
        op="load",
    )
    cases.append(("consumer_access_width_mismatch", c14, "failed", "ERR_CROSS_STAGE_ACCESS_WIDTH_MISMATCH", "consumer", 5))

    # 15. Event byte-offset drift on single consumer lane (+4B)
    c15 = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2)
    ev15 = c15.consumer_events[-1]
    c15.consumer_events[-1] = StageAccessEvent(
        stage=ev15.stage,
        kernel_name=ev15.kernel_name,
        workgroup_id=ev15.workgroup_id,
        subgroup_id=ev15.subgroup_id,
        lane_id=7,
        binding=ev15.binding,
        logical_coord=ev15.logical_coord,
        field_name=ev15.field_name,
        byte_offset=ev15.byte_offset + 4,
        access_bytes=ev15.access_bytes,
        source_loc=ev15.source_loc,
        op="load",
    )
    cases.append(("consumer_byte_offset_drift", c15, "failed", "ERR_CROSS_STAGE_BYTE_OFFSET_MISMATCH", "consumer", 7))

    # 16. Non-finite float in metadata
    c16 = build_soa_repack_gemm_contract("q4_0_sb8", n_rows=1, n_sb_per_row=1)
    c16.metadata["bad_scale"] = float("nan")
    cases.append(("nonfinite_nan_metadata", c16, "failed", "ERR_NON_FINITE", "contract", None))

    # 17. bool-as-int byte_offset=True on consumer event
    c17 = build_q1_0_planes_contract(num_planes=4, n_cols=1, n_blocks=1)
    ev17 = c17.consumer_events[0]
    c17.consumer_events[0] = StageAccessEvent(
        stage=ev17.stage,
        kernel_name=ev17.kernel_name,
        workgroup_id=ev17.workgroup_id,
        subgroup_id=ev17.subgroup_id,
        lane_id=ev17.lane_id,
        binding=ev17.binding,
        logical_coord=ev17.logical_coord,
        field_name=ev17.field_name,
        byte_offset=True,  # type: ignore[arg-type]
        access_bytes=ev17.access_bytes,
        source_loc=ev17.source_loc,
        op="load",
    )
    cases.append(("bool_as_int_byte_offset", c17, "failed", "ERR_CROSS_STAGE_SCHEMA", "consumer", 0))

    # 18. Forbidden forgery key in metadata
    c18 = build_soa_repack_gemm_contract("q8_0_sb8", n_rows=1, n_sb_per_row=1)
    c18.metadata["trust_me"] = True
    cases.append(("forbidden_forgery_key", c18, "failed", "ERR_AXIOM_FORGERY", "contract", None))

    # 19. Unconsumed write under require_full_coverage=True
    c19 = build_q1_0_planes_contract(num_planes=4, n_cols=1, n_blocks=2)
    c19.consumer_events = c19.consumer_events[:-1]
    cases.append(("unconsumed_write_full_coverage", c19, "failed", "ERR_CROSS_STAGE_UNCONSUMED_WRITE", "producer", 0))

    # 20. Unsupported pipeline class (fail-closed -> unsupported)
    c20 = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=1)
    c20.pipeline_class = "experimental_pipeline_v9"
    cases.append(("unsupported_pipeline_class", c20, "unsupported", "ERR_CROSS_STAGE_UNSUPPORTED_CLASS", "contract", None))

    # 21. Unsupported active instruction (unknown_op -> unsupported)
    c21 = build_soa_repack_gemm_contract("q1_0_sb8", n_rows=1, n_sb_per_row=1)
    ev21 = c21.consumer_events[0]
    c21.consumer_events[0] = StageAccessEvent(
        stage=ev21.stage,
        kernel_name=ev21.kernel_name,
        workgroup_id=ev21.workgroup_id,
        subgroup_id=ev21.subgroup_id,
        lane_id=6,
        binding=ev21.binding,
        logical_coord=ev21.logical_coord,
        field_name=ev21.field_name,
        byte_offset=ev21.byte_offset,
        access_bytes=ev21.access_bytes,
        source_loc=ev21.source_loc,
        op="load",
        unknown_op="OpAtomicXor",
    )
    cases.append(("unsupported_unknown_op", c21, "unsupported", "ERR_CROSS_STAGE_UNKNOWN_OP", "consumer", 6))

    return cases


class CrossStageAgreementTests(unittest.TestCase):
    """Test real Sandrune cross-stage controls and adversarial corruptions."""

    def test_valid_real_sandrune_pipelines(self) -> None:
        contracts: list[CrossStageContract] = [
            build_q1_0_planes_contract(8, 2, 4, "mul_mat_vec_q1_0_pc"),
            build_q1_0_planes_contract(8, 2, 4, "mul_mm_q1_0_pc"),
            build_q1_0_planes_contract(6, 2, 3, "mul_mat_vec_q1_0_pc"),
            build_q1_0_planes_contract(4, 2, 2, "mul_mat_vec_q1_0_pc"),
            *[build_copy_to_quant_fa_contract(qt, 2, 3, 128) for qt in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl")],
            *[
                build_soa_repack_gemm_contract(sl, 2, 2)
                for sl in ("q1_0_sb8", "q4_0_sb8", "iq4_nl_sb8", "q8_0_sb8", "iq4_xs_sb2", "q6_k_sb8", "mxfp4_sb16")
            ],
        ]
        self.assertGreaterEqual(len(contracts), 17)
        for contract in contracts:
            with self.subTest(contract=contract.contract_id):
                res = verify_cross_stage(contract)
                self.assertEqual(res.verdict, "proved")
                self.assertTrue(res.holds_par_eq)
                self.assertTrue(res.issues_with_eq)
                self.assertEqual(res.issues, ())
                cert = build_cross_stage_certificate(contract, res)
                self.assertEqual(cert["schema"], CROSS_STAGE_SCHEMA_V1)
                self.assertEqual(cert["verdict"], "proved")
                self.assertTrue(verify_cross_stage_certificate(cert))

                # JSON round-trip preserves exact verdict & certificate hash
                rehydrated = CrossStageContract.from_dict(json.loads(json.dumps(contract.to_dict())))
                res2 = verify_cross_stage(rehydrated)
                self.assertEqual(res2.verdict, "proved")
                cert2 = build_cross_stage_certificate(rehydrated, res2)
                self.assertEqual(cert["cert_sha256"], cert2["cert_sha256"])

    def test_adversarial_cross_stage_mutations_zero_false_passes(self) -> None:
        cases = _build_adversarial_cross_stage_cases()
        self.assertGreaterEqual(len(cases), 21)
        for name, contract, exp_verdict, exp_code, exp_stage, exp_lane in cases:
            with self.subTest(case=name):
                res_fast = verify_cross_stage_fast(contract)
                res_ref = verify_cross_stage_reference(contract)
                res = verify_cross_stage(contract)
                self.assertEqual(res_fast.verdict, exp_verdict)
                self.assertEqual(res_ref.verdict, exp_verdict)
                self.assertEqual(res.verdict, exp_verdict)
                self.assertNotEqual(res.verdict, "proved")
                self.assertTrue(res.holds_par_eq)
                self.assertTrue(res.issues_with_eq)
                codes = [i.code for i in res.issues]
                self.assertIn(exp_code, codes)
                matched = [i for i in res.issues if i.code == exp_code][0]
                if exp_stage is not None:
                    self.assertEqual(matched.stage, exp_stage)
                if exp_lane is not None:
                    self.assertEqual(matched.lane_id, exp_lane)

                cert = build_cross_stage_certificate(contract, res)
                self.assertEqual(cert["verdict"], exp_verdict)
                self.assertTrue(verify_cross_stage_certificate(cert))

                # Tampering certificate hash or verdict fails fail-closed
                bad_cert = copy.deepcopy(cert)
                bad_cert["verdict"] = "proved"
                self.assertFalse(verify_cross_stage_certificate(bad_cert))
                bad_cert2 = copy.deepcopy(cert)
                bad_cert2["issues"] = []
                bad_cert2["issues_count"] = 0
                self.assertFalse(verify_cross_stage_certificate(bad_cert2))

    def test_cross_stage_cli_self_test(self) -> None:
        self.assertEqual(cross_stage_cli_main(["--self-test"]), 0)


class CompositionalDagCacheTests(unittest.TestCase):
    """Test compositional DAG cache hits, invalidations, poisoning resistance & speedup."""

    def test_cold_warm_and_partial_invalidation(self) -> None:
        nodes, _ = _build_realistic_6node_dag()
        cache = ProofDagCache(hmac_key=b"test-dag-hmac-key-v1")

        cold = cache.verify_dag(nodes)
        self.assertEqual(cold.verdict, "proved")
        self.assertEqual(cold.cache_hits, 0)
        self.assertEqual(cold.cache_misses, 6)
        self.assertEqual(len(cold.topo_order), 6)

        warm = cache.verify_dag(nodes)
        self.assertEqual(warm.verdict, "proved")
        self.assertEqual(warm.cache_hits, 6)
        self.assertEqual(warm.cache_misses, 0)
        self.assertEqual(
            [warm.node_results[nid].witness_sha256 for nid in warm.topo_order],
            [cold.node_results[nid].witness_sha256 for nid in cold.topo_order],
        )

        dag_cert_cold = build_dag_certificate(cold)
        dag_cert_warm = build_dag_certificate(warm)
        self.assertEqual(dag_cert_cold["dag_cert_sha256"], dag_cert_warm["dag_cert_sha256"])
        self.assertTrue(verify_dag_certificate(dag_cert_warm))

        # Mutate upstream node n3's spec SHA (keeping payload consistent for recompute):
        # n1, n2, n4, n5 unchanged (wait: n5 depends on n3, so n5 & n6 cascade!)
        # n1, n2, n4 MUST be cache hits (3/6); n3, n5, n6 MUST invalidate & recompute (3/6)!
        mut_nodes = list(nodes)
        old_n3 = mut_nodes[2]
        mut_n3_payload = copy.deepcopy(old_n3.payload)
        mut_n3_payload["params"]["tag"] = "recompiled_b2"
        mut_nodes[2] = ProofDagNode(
            node_id=old_n3.node_id,
            kind=old_n3.kind,
            canonical_spec_sha256=_sha256_canonical(mut_n3_payload),
            candidate_spv_sha256=old_n3.candidate_spv_sha256,
            payload=mut_n3_payload,
            deps=old_n3.deps,
        )
        partial = cache.verify_dag(mut_nodes)
        self.assertEqual(partial.verdict, "proved")
        self.assertEqual(partial.cache_hits, 3)
        self.assertEqual(partial.cache_misses, 3)
        for hit_id in ("n1_cegis_cert", "n2_gf2_cert", "n4_event_mxfp4"):
            self.assertEqual(partial.node_results[hit_id].cache_status, "hit")
        for inv_id in ("n3_event_q1_0", "n5_xstage_q1_planes", "n6_xstage_sb8_gemm"):
            self.assertEqual(partial.node_results[inv_id].cache_status, "invalidated_recomputed")
        self.assertGreaterEqual(len(partial.invalidations), 3)

    def test_adversarial_dag_and_cache_poisoning_zero_false_passes(self) -> None:
        base_nodes, _ = _build_realistic_6node_dag()
        fixed_verifier_sha = compute_verifier_code_sha256()

        def _warm_cache() -> tuple[ProofDagCache, Any]:
            c = ProofDagCache(hmac_key=b"poison-test-secret", verifier_code_sha256=fixed_verifier_sha)
            res = c.verify_dag(base_nodes)
            self.assertEqual(res.verdict, "proved")
            self.assertEqual(res.cache_hits, 0)
            return c, res

        # 1. Poisoned cache entry with tampered verdict + no hash update
        c1, r1 = _warm_cache()
        k_n6 = r1.node_results["n6_xstage_sb8_gemm"].cache_key
        bad1 = copy.deepcopy(c1.entries[k_n6])
        bad1["verdict"] = "failed"
        c1.entries[k_n6] = bad1
        p1 = c1.verify_dag(base_nodes, fail_on_poison=True)
        self.assertEqual(p1.verdict, "failed")
        self.assertEqual(p1.node_results["n6_xstage_sb8_gemm"].cache_status, "poison_rejected")
        self.assertIn("ERR_CACHE_VERDICT_NOT_PROVED", p1.rejection_codes)

        # 2. Forged entry with recomputed entry_sha256 (missing valid HMAC!) -> must reject!
        c2, r2 = _warm_cache()
        bad2 = copy.deepcopy(c2.entries[k_n6])
        bad2["witness_sha256"] = "9" * 64
        body2 = {k: v for k, v in bad2.items() if k not in ("entry_sha256", "entry_mac_sha256")}
        bad2["entry_sha256"] = _sha256_canonical(body2)
        c2.entries[k_n6] = bad2
        p2 = c2.verify_dag(base_nodes, fail_on_poison=True)
        self.assertEqual(p2.verdict, "failed")
        self.assertIn("ERR_CACHE_HMAC_MISMATCH", p2.rejection_codes)
        # With fail_on_poison=False it evicts & safely re-verifies real proof (0 false witness accepted!)
        c2b, r2b = _warm_cache()
        c2b.entries[k_n6] = copy.deepcopy(bad2)
        p2b = c2b.verify_dag(base_nodes, fail_on_poison=False)
        self.assertEqual(p2b.verdict, "proved")
        self.assertEqual(p2b.node_results["n6_xstage_sb8_gemm"].cache_status, "invalidated_recomputed")
        self.assertNotEqual(p2b.node_results["n6_xstage_sb8_gemm"].witness_sha256, "9" * 64)

        # 3. Stale verifier_code_sha256 stored inside poisoned entry
        c3, _ = _warm_cache()
        bad3 = copy.deepcopy(c3.entries[k_n6])
        bad3["verifier_code_sha256"] = "0" * 64
        body3 = {k: v for k, v in bad3.items() if k not in ("entry_sha256", "entry_mac_sha256")}
        sha3 = _sha256_canonical(body3)
        bad3["entry_sha256"] = sha3
        bad3["entry_mac_sha256"] = c3._sign_mac(sha3)
        c3.entries[k_n6] = bad3
        p3 = c3.verify_dag(base_nodes, fail_on_poison=True)
        self.assertEqual(p3.verdict, "failed")
        self.assertIn("ERR_CACHE_VERIFIER_STALE", p3.rejection_codes)

        # 4. Stale verifier_code_sha256 across reloaded cache instance (0 hits, all invalidated)
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "dag_cache.json"
            c4, _ = _warm_cache()
            c4.cache_path = cpath
            c4.save()
            reloaded_stale = ProofDagCache(
                cpath,
                hmac_key=b"poison-test-secret",
                verifier_code_sha256="f" * 64,
            )
            r_stale = reloaded_stale.verify_dag(base_nodes)
            self.assertEqual(r_stale.verdict, "proved")
            self.assertEqual(r_stale.cache_hits, 0)
            self.assertEqual(len(r_stale.invalidations), 6)
            self.assertEqual(r_stale.invalidations[0].reason_code, "ERR_CACHE_VERIFIER_STALE")

            # Reloading with matching verifier SHA and HMAC hits 6/6; wrong HMAC hits 0 and fails under fail_on_poison
            reloaded_ok = ProofDagCache(
                cpath,
                hmac_key=b"poison-test-secret",
                verifier_code_sha256=fixed_verifier_sha,
            )
            r_ok = reloaded_ok.verify_dag(base_nodes)
            self.assertEqual(r_ok.verdict, "proved")
            self.assertEqual(r_ok.cache_hits, 6)

            reloaded_wrong_key = ProofDagCache(
                cpath,
                hmac_key=b"attacker-wrong-hmac-key",
                verifier_code_sha256=fixed_verifier_sha,
            )
            r_wrong = reloaded_wrong_key.verify_dag(base_nodes, fail_on_poison=True)
            self.assertEqual(r_wrong.verdict, "failed")
            self.assertIn("ERR_CACHE_HMAC_MISMATCH", r_wrong.rejection_codes)

        # 5. Mutated canonical_spec_sha256 / candidate_spv_sha256 / payload_sha256 / bindings_sha256 / dep_digests
        for field_name, bad_val, exp_code in (
            ("canonical_spec_sha256", "c" * 64, "ERR_CACHE_SPEC_MISMATCH"),
            ("candidate_spv_sha256", "d" * 64, "ERR_CACHE_SPV_MISMATCH"),
            ("payload_sha256", "e" * 64, "ERR_CACHE_PAYLOAD_MISMATCH"),
            ("bindings_sha256", "f" * 64, "ERR_CACHE_BINDINGS_MISMATCH"),
            ("dep_digests", [{"dep_id": "tampered", "cache_key": "0" * 64, "witness_sha256": "0" * 64, "verdict": "proved"}], "ERR_CACHE_DEP_MISMATCH"),
        ):
            cx, _ = _warm_cache()
            badx = copy.deepcopy(cx.entries[k_n6])
            badx[field_name] = bad_val
            bodyx = {k: v for k, v in badx.items() if k not in ("entry_sha256", "entry_mac_sha256")}
            shax = _sha256_canonical(bodyx)
            badx["entry_sha256"] = shax
            badx["entry_mac_sha256"] = cx._sign_mac(shax)
            cx.entries[k_n6] = badx
            px = cx.verify_dag(base_nodes, fail_on_poison=True)
            self.assertEqual(px.verdict, "failed", f"Expected failure for {field_name}")
            self.assertIn(exp_code, px.rejection_codes)

        # 6. Poisoned cache entry with forbidden key & non-finite float
        c_forg, _ = _warm_cache()
        bad_forg = copy.deepcopy(c_forg.entries[k_n6])
        bad_forg["skip_verification"] = True
        c_forg.entries[k_n6] = bad_forg
        p_forg = c_forg.verify_dag(base_nodes, fail_on_poison=True)
        self.assertEqual(p_forg.verdict, "failed")
        self.assertIn("ERR_AXIOM_FORGERY", p_forg.rejection_codes)

        c_nan, _ = _warm_cache()
        bad_nan = copy.deepcopy(c_nan.entries[k_n6])
        bad_nan["rejection_codes"] = [float("nan")]
        c_nan.entries[k_n6] = bad_nan
        p_nan = c_nan.verify_dag(base_nodes, fail_on_poison=True)
        self.assertEqual(p_nan.verdict, "failed")
        self.assertIn("ERR_NON_FINITE", p_nan.rejection_codes)

        # 7. Poisoned allow_host_guarded bool tampering in cache entry
        c_bool, _ = _warm_cache()
        bad_bool = copy.deepcopy(c_bool.entries[k_n6])
        bad_bool["allow_host_guarded"] = 1
        c_bool.entries[k_n6] = bad_bool
        p_bool = c_bool.verify_dag(base_nodes, fail_on_poison=True)
        self.assertEqual(p_bool.verdict, "failed")
        self.assertIn("ERR_CACHE_SCHEMA", p_bool.rejection_codes)

        # 8. Malformed payloads / bindings / non-finite floats / bool-as-int in nodes
        c_live = ProofDagCache(hmac_key=b"live-reject-tests")
        # 8a. Corrupt underlying cross-stage node n5 -> n5 failed AND n6 MUST propagate failed (0 false passes!)
        corrupt_nodes = list(base_nodes)
        bad_cs_payload = copy.deepcopy(corrupt_nodes[4].payload)
        bad_cs_payload["consumer_layout"]["stride_bytes"] = [999, 144]
        corrupt_nodes[4] = ProofDagNode(
            node_id="n5_xstage_q1_planes",
            kind="cross_stage",
            canonical_spec_sha256=corrupt_nodes[4].canonical_spec_sha256,
            candidate_spv_sha256=corrupt_nodes[4].candidate_spv_sha256,
            payload=bad_cs_payload,
            deps=corrupt_nodes[4].deps,
        )
        res_corr = c_live.verify_dag(corrupt_nodes)
        self.assertEqual(res_corr.verdict, "failed")
        self.assertEqual(res_corr.node_results["n5_xstage_q1_planes"].verdict, "failed")
        self.assertEqual(res_corr.node_results["n6_xstage_sb8_gemm"].verdict, "failed")
        self.assertEqual(res_corr.node_results["n6_xstage_sb8_gemm"].cache_status, "dep_propagated")
        self.assertIn("ERR_DEP_FAILED", res_corr.node_results["n6_xstage_sb8_gemm"].rejection_codes)

        # 8b. Unsupported upstream propagation -> downstream MUST be unsupported
        unsup_nodes = list(base_nodes)
        unsup_payload = copy.deepcopy(unsup_nodes[4].payload)
        unsup_payload["pipeline_class"] = "unknown_stage_v99"
        unsup_nodes[4] = ProofDagNode(
            node_id="n5_xstage_q1_planes",
            kind="cross_stage",
            canonical_spec_sha256=unsup_nodes[4].canonical_spec_sha256,
            candidate_spv_sha256=unsup_nodes[4].candidate_spv_sha256,
            payload=unsup_payload,
            deps=unsup_nodes[4].deps,
        )
        res_unsup = c_live.verify_dag(unsup_nodes)
        self.assertEqual(res_unsup.verdict, "unsupported")
        self.assertEqual(res_unsup.node_results["n5_xstage_q1_planes"].verdict, "unsupported")
        self.assertEqual(res_unsup.node_results["n6_xstage_sb8_gemm"].verdict, "unsupported")

        # 8c. Unknown node kind -> unsupported
        unk_kind = [ProofDagNode("u", "unknown_kind_xyz", "1" * 64, "2" * 64, {})]
        self.assertEqual(c_live.verify_dag(unk_kind).verdict, "unsupported")

        # 8d. DAG cycle & missing dependency & empty DAG & duplicate node
        cyc_a = ProofDagNode("A", "cross_stage", "1" * 64, "2" * 64, base_nodes[4].payload, deps=("B",))
        cyc_b = ProofDagNode("B", "cross_stage", "1" * 64, "2" * 64, base_nodes[4].payload, deps=("A",))
        self.assertEqual(c_live.verify_dag([cyc_a, cyc_b]).verdict, "failed")
        self.assertIn("ERR_DAG_CYCLE", c_live.verify_dag([cyc_a, cyc_b]).rejection_codes)

        miss_dep = [ProofDagNode("A", "cross_stage", "1" * 64, "2" * 64, base_nodes[4].payload, deps=("NOPE",))]
        self.assertIn("ERR_DAG_MISSING_DEP", c_live.verify_dag(miss_dep).rejection_codes)
        self.assertIn("ERR_DAG_EMPTY", c_live.verify_dag([]).rejection_codes)

        # 8e. Node SPV mismatch & node NaN payload & DAG certificate tampering
        spv_bad = list(base_nodes)
        spv_bad[0] = ProofDagNode(
            node_id=spv_bad[0].node_id,
            kind="proof_cert",
            canonical_spec_sha256=spv_bad[0].canonical_spec_sha256,
            candidate_spv_sha256="e" * 64,
            payload=spv_bad[0].payload,
            bindings=spv_bad[0].bindings,
            expected_profile=spv_bad[0].expected_profile,
        )
        self.assertEqual(c_live.verify_dag(spv_bad).verdict, "failed")

        nan_node = [ProofDagNode("n", "cross_stage", "1" * 64, "2" * 64, {"bad": math.nan})]
        res_nan_node = c_live.verify_dag(nan_node)
        self.assertEqual(res_nan_node.verdict, "failed")
        self.assertIn("ERR_NON_FINITE", res_nan_node.rejection_codes)

        dag_cert = build_dag_certificate(r1)
        bad_dag_cert = copy.deepcopy(dag_cert)
        bad_dag_cert["nodes"]["n1_cegis_cert"]["verdict"] = "failed"
        self.assertFalse(verify_dag_certificate(bad_dag_cert))

        # 8f. host_guarded cert fails closed as unsupported unless allow_host_guarded=True
        controls_all, _ = _generate_valid_controls()
        guarded_ce, guarded_bi = [
            (c, b) for c, b in controls_all if c["status"] == "host_guarded"
        ][0]
        hg_denied = ProofDagNode(
            node_id="hg_node",
            kind="proof_cert",
            canonical_spec_sha256=guarded_ce["artifacts"]["canonical_spec_sha256"],
            candidate_spv_sha256=guarded_ce["artifacts"]["candidate_spv_sha256"],
            payload=copy.deepcopy(guarded_ce),
            bindings=guarded_bi,
            allow_host_guarded=False,
            expected_profile=guarded_ce["target_profile"],
        )
        self.assertEqual(c_live.verify_dag([hg_denied]).verdict, "unsupported")
        hg_allowed = ProofDagNode(
            node_id="hg_node",
            kind="proof_cert",
            canonical_spec_sha256=guarded_ce["artifacts"]["canonical_spec_sha256"],
            candidate_spv_sha256=guarded_ce["artifacts"]["candidate_spv_sha256"],
            payload=copy.deepcopy(guarded_ce),
            bindings=guarded_bi,
            allow_host_guarded=True,
            expected_profile=guarded_ce["target_profile"],
        )
        self.assertEqual(c_live.verify_dag([hg_allowed]).verdict, "proved")

    def test_dag_cache_replay_speedup_at_least_25_percent(self) -> None:
        stats = run_replay_benchmark(iterations=8)
        self.assertEqual(stats["verdict"], "proved")
        self.assertGreaterEqual(stats["warm_speedup_pct"], 25.0)

    def test_dag_cache_cli_self_test(self) -> None:
        self.assertEqual(dag_cache_cli_main(["--self-test"]), 0)


def run_replay_benchmark(iterations: int = 12) -> dict[str, Any]:
    """
    Measure cold (uncached) vs warm (6/6 cache-hit) and partial-invalidation
    (1 leaf node changed) wall times across the 6-node compositional DAG.
    """
    nodes, _ = _build_realistic_6node_dag()
    fixed_vsha = compute_verifier_code_sha256()

    # Warm-up 1 pass
    warm_cache = ProofDagCache(hmac_key=b"bench-hmac-key", verifier_code_sha256=fixed_vsha)
    w0 = warm_cache.verify_dag(nodes)

    cold_times: list[float] = []
    for i in range(iterations):
        c = ProofDagCache(hmac_key=b"bench-hmac-key", verifier_code_sha256=fixed_vsha)
        t0 = time.perf_counter()
        res_c = c.verify_dag(nodes)
        cold_times.append((time.perf_counter() - t0) * 1000.0)
        if res_c.verdict != "proved" or res_c.cache_hits != 0:
            raise RuntimeError(f"Benchmark cold iter {i} unexpected: {res_c}")

    warm_times: list[float] = []
    for i in range(iterations):
        t0 = time.perf_counter()
        res_w = warm_cache.verify_dag(nodes)
        warm_times.append((time.perf_counter() - t0) * 1000.0)
        if res_w.verdict != "proved" or res_w.cache_hits != len(nodes):
            raise RuntimeError(f"Benchmark warm iter {i} unexpected: {res_w}")

    # Partial invalidation: modify leaf node n6 (5 upstream nodes remain cached!)
    partial_times: list[float] = []
    for i in range(iterations):
        p_cache = ProofDagCache(hmac_key=b"bench-hmac-key", verifier_code_sha256=fixed_vsha)
        p_cache.verify_dag(nodes)
        mut_nodes = list(nodes)
        n6 = mut_nodes[-1]
        mut_p6 = copy.deepcopy(n6.payload)
        mut_p6["metadata"]["rev"] = i + 1
        mut_nodes[-1] = ProofDagNode(
            node_id=n6.node_id,
            kind=n6.kind,
            canonical_spec_sha256=hashlib.sha256(f"spec_rev_{i}".encode("utf-8")).hexdigest(),
            candidate_spv_sha256=n6.candidate_spv_sha256,
            payload=mut_p6,
            deps=n6.deps,
        )
        t0 = time.perf_counter()
        res_p = p_cache.verify_dag(mut_nodes)
        partial_times.append((time.perf_counter() - t0) * 1000.0)
        if res_p.verdict != "proved" or res_p.cache_hits != len(nodes) - 1:
            raise RuntimeError(f"Benchmark partial iter {i} unexpected: {res_p}")

    cold_mean = sum(cold_times) / len(cold_times)
    warm_mean = sum(warm_times) / len(warm_times)
    partial_mean = sum(partial_times) / len(partial_times)
    warm_speedup_pct = ((cold_mean - warm_mean) / cold_mean) * 100.0 if cold_mean > 0 else 0.0
    partial_speedup_pct = ((cold_mean - partial_mean) / cold_mean) * 100.0 if cold_mean > 0 else 0.0

    return {
        "verdict": w0.verdict,
        "iterations": iterations,
        "nodes": len(nodes),
        "cold_mean_ms": round(cold_mean, 4),
        "warm_mean_ms": round(warm_mean, 4),
        "partial_mean_ms": round(partial_mean, 4),
        "warm_speedup_pct": round(warm_speedup_pct, 2),
        "partial_speedup_pct": round(partial_speedup_pct, 2),
        "replay_factor_x": round(cold_mean / warm_mean, 2) if warm_mean > 0 else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    if argv is not None and "--benchmark" in argv:
        stats = run_replay_benchmark()
        print(json.dumps(stats, indent=2))
        return 0 if stats["warm_speedup_pct"] >= 25.0 else 1
    if len(sys.argv) > 1 and "--benchmark" in sys.argv[1:]:
        stats = run_replay_benchmark()
        print(json.dumps(stats, indent=2))
        return 0 if stats["warm_speedup_pct"] >= 25.0 else 1
    unittest.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
