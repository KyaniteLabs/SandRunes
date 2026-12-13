"""Comprehensive unittest suite for zero-knowledge unseen-chip bootstrap & unified gate."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Tuple

from tools.sandrune.evolve.bootstrap import (
    PROBE_VERSION,
    PROFILE_VERSION,
    REFERENCE_PROBES,
    arbitrate_cpu_fallback,
    get_reference_probe,
    load_probe_json,
    load_sealed_profile,
    probe_host_device,
    save_sealed_profile,
    seal_runtime_profile,
    synthesize_device_profile,
    verify_sealed_profile,
)
from tools.sandrune.evolve.device_profiles import compute_occupancy
from tools.sandrune.evolve.gf2_layout import WarpLanePermGF2
from tools.sandrune.evolve.unified_gate import (
    admit_evolved_candidate,
    build_bootstrap_evolution_db,
    compute_sol_score,
)
from tools.sandrune.verify_spirv.cert_checker import ArtifactBindings, SCHEMA_VERSION
from tools.sandrune.verify_spirv.event_verifier import (
    BarrierEvent,
    BufferBinding,
    KernelLaunchConfig,
    KernelTrace,
    MemoryEvent,
    SourceLocation,
    UnknownOpEvent,
    build_certificate as build_event_certificate,
)
from tools.sandrune.verify_spirv.spv_constants import BuiltIn, Decoration, Op, SPIRV_MAGIC, StorageClass

REPO_ROOT = Path(__file__).resolve().parents[3]


def _spv_insn(opcode: int, *operands: int) -> list[int]:
    wc = 1 + len(operands)
    return [(wc << 16) | (opcode & 0xFFFF), *operands]


def _spv_str_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    while (len(raw) % 4) != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _minimal_spv_bytes(xor_imm: int = 1, name: str = "main") -> bytes:
    """Build minimal valid SPIR-V 1.2 binary bytes for ArtifactBindings checks."""
    words: list[int] = []
    words += _spv_insn(Op.Capability, 1)
    words += _spv_insn(Op.ExtInstImport, 1, *_spv_str_words("GLSL.std.450"))
    words += _spv_insn(Op.MemoryModel, 0, 1)
    words += _spv_insn(Op.EntryPoint, 5, 2, *_spv_str_words(name), 7)
    words += _spv_insn(Op.ExecutionMode, 2, 17, 1, 1, 1)
    words += _spv_insn(Op.Decorate, 7, Decoration.BuiltIn, BuiltIn.GlobalInvocationId)
    words += _spv_insn(Op.TypeVoid, 3)
    words += _spv_insn(Op.TypeFunction, 4, 3)
    words += _spv_insn(Op.TypeInt, 5, 32, 0)
    words += _spv_insn(Op.TypeVector, 6, 5, 3)
    words += _spv_insn(Op.TypePointer, 8, StorageClass.Input, 6)
    words += _spv_insn(Op.Constant, 5, 9, 0)
    words += _spv_insn(Op.Constant, 5, 10, xor_imm & 0xFFFFFFFF)
    words += _spv_insn(Op.Variable, 8, 7, StorageClass.Input)
    words += _spv_insn(Op.Function, 3, 2, 0, 4)
    words += _spv_insn(Op.Label, 11)
    words += _spv_insn(Op.BitwiseXor, 5, 12, 9, 10)
    words += _spv_insn(Op.Return)
    words += _spv_insn(Op.FunctionEnd)
    header = [SPIRV_MAGIC, 0x00010200, 0x000D0000, 13, 0]
    return struct.pack(f"<{len(header) + len(words)}I", *(header + words))


def _build_valid_proof_cert(
    *,
    target_profile: str = "apple_agx_0x6f_coopmat",
    status: str = "proved",
) -> Tuple[Dict[str, Any], ArtifactBindings]:
    lp = WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2)
    mat = lp.matrix
    inv = mat.inverse()
    n = mat.n_bits
    demanded_mask = (1 << n) - 1

    cand_spv = _minimal_spv_bytes(xor_imm=mat.rows[0] ^ 1 or 1)
    base_spv = _minimal_spv_bytes(xor_imm=0)
    params = {"lane_bits": lp.lane_bits, "warp_size": 32}
    spec_bytes = json.dumps({"name": "lane_perm_test", "kind": "warp_lane_perm", "params": params}, sort_keys=True).encode("utf-8")

    cand_sha = hashlib.sha256(cand_spv).hexdigest()
    base_sha = hashlib.sha256(base_spv).hexdigest()
    spec_sha = hashlib.sha256(spec_bytes).hexdigest()

    host_guards = ["runtime_guard_required"] if status == "host_guarded" else []
    failure_reasons = ["intentional_test_failure"] if status == "failed" else []
    part_status = "host_guarded" if status == "host_guarded" else ("failed" if status == "failed" else "verified")

    cert: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "cert_id": "gf2::lane_perm_test",
        "target_profile": target_profile,
        "witness_kind": "gf2_layout",
        "status": status,
        "artifacts": {
            "spec_id": "lane_perm_test",
            "candidate_spv_sha256": cand_sha,
            "baseline_spv_sha256": base_sha,
            "canonical_spec_sha256": spec_sha,
            "candidate_spv_size_bytes": len(cand_spv),
            "baseline_spv_size_bytes": len(base_spv),
        },
        "gf2_layout": {
            "kind": "warp_lane_perm",
            "n_bits": n,
            "rows": list(mat.rows),
            "inv_rows": list(inv.rows),
            "claimed_rank": n,
            "rank_witness": {
                "pivot_cols": list(range(n)),
                "row_transform_u": list(inv.rows),
                "row_transform_u_inv": list(mat.rows),
                "rref_rows": [1 << i for i in range(n)],
            },
            "xor_gate_cost": mat.xor_gate_cost(),
            "params": params,
        },
        "bit_domain": {
            "domain_lo": 0,
            "domain_hi": n - 1,
            "declared_demanded_mask": f"0x{demanded_mask:x}",
            "partitions": [
                {
                    "id": "warp_lanes",
                    "lo": 0,
                    "hi": n - 1,
                    "bitmask": f"0x{demanded_mask:x}",
                    "demanded": True,
                    "role": "demanded_payload",
                    "status": part_status,
                    "witness_ref": "gf2:lane_perm_test:lanes",
                }
            ],
        },
        "arithmetic_contract": {
            "fp16_overflow": "inf_nan",
            "subnormals": "preserved",
            "signed_zero": "preserved",
            "fma_contraction": "allowed",
            "rounding_mode": "rte",
            "input_bounds": {
                "exponent_min": -24,
                "exponent_max": 15,
                "max_abs_fp16": 65504.0,
                "min_positive_subnormal_exp": -24,
                "input_mask": f"0x{demanded_mask:08x}",
                "disallow_nan_inf": True,
            },
        },
        "witnesses": {
            "unresolved_items": [],
            "host_guards": host_guards,
            "failure_reasons": failure_reasons,
            "gf2_witness_ref": "gf2_layout:exact_enumeration",
        },
        "metadata": {"source": "test_bootstrap_evolve"},
    }
    bindings = ArtifactBindings(
        spec_id="lane_perm_test",
        target_profile=target_profile,
        candidate_spv_sha256=cand_sha,
        baseline_spv_sha256=base_sha,
        canonical_spec_sha256=spec_sha,
        candidate_spv_bytes=cand_spv,
        baseline_spv_bytes=base_spv,
        canonical_spec_bytes=spec_bytes,
    )
    return cert, bindings


def _build_valid_trace(spv_sha256: str) -> KernelTrace:
    loc = SourceLocation(file="mul_mat_vec_q1_0_pc.comp", line=42, col=4, spv_id=120)
    return KernelTrace(
        launch=KernelLaunchConfig(
            kernel_name="mul_mat_vec_q1_0_pc",
            kernel_class="q1_0_sb8",
            workgroups=(2, 1, 1),
            workgroup_size=(32, 1, 1),
            subgroup_size=32,
        ),
        bindings=[
            BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 144 * 4),
            BufferBinding(2, "data_d", "float", 4, 4, 256),
        ],
        shared_regions=[],
        events=[
            MemoryEvent(
                op="load",
                space="storage",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                binding=0,
                view_name="data_a_sb8",
                region_name=None,
                byte_offset=0,
                access_bytes=16,
                align_bytes=16,
                barrier_phase=0,
                predicate=True,
                source_loc=loc,
                logical_coords={"sb": 0},
            ),
            MemoryEvent(
                op="store",
                space="storage",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                binding=2,
                view_name="data_d",
                region_name=None,
                byte_offset=0,
                access_bytes=4,
                align_bytes=4,
                barrier_phase=0,
                predicate=True,
                source_loc=loc,
                owner_lane_id=0,
            ),
            MemoryEvent(
                op="store",
                space="storage",
                workgroup_id=(1, 0, 0),
                subgroup_id=0,
                lane_id=0,
                binding=2,
                view_name="data_d",
                region_name=None,
                byte_offset=4,
                access_bytes=4,
                align_bytes=4,
                barrier_phase=0,
                predicate=True,
                source_loc=loc,
                owner_lane_id=0,
            ),
        ],
        spv_sha256=spv_sha256,
    )


def _resign_sealed(payload: Dict[str, Any]) -> Dict[str, Any]:
    body = {k: v for k, v in payload.items() if k != "profile_sha256"}
    out = dict(body)
    out["profile_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return out


class TestZeroKnowledgeBootstrap(unittest.TestCase):
    def test_unseen_chip_synthesis_occupancy_and_cpu_arbitration(self) -> None:
        expected_overall = {
            "adreno830": "gpu",
            "mali_immortalis_g720": "gpu",
            "rabbit_r1_pvr": "cpu_neon",
            "apple_m4_kk": "gpu",
        }
        for name, exp_winner in expected_overall.items():
            with self.subTest(fixture=name):
                self.assertIn(name, REFERENCE_PROBES)
                probe = get_reference_probe(name)
                self.assertEqual(probe.probe_version, PROBE_VERSION)
                prof = synthesize_device_profile(probe)
                occ = compute_occupancy(
                    prof,
                    block_size=min(128, prof.max_workgroup_size),
                    regs_per_thread=min(48, prof.max_regs_per_thread),
                    shmem_bytes=min(4096, prof.max_shmem_bytes),
                )
                self.assertGreater(occ.active_warps_per_sm, 0)
                self.assertGreater(occ.occupancy, 0.0)

                arb = arbitrate_cpu_fallback(prof, probe)
                self.assertEqual(arb["overall_winner"], exp_winner)
                if name == "rabbit_r1_pvr":
                    self.assertTrue(arb["cpu_fallback_active"])
                    for r in ("decode_q1", "decode_kquant", "prefill"):
                        self.assertEqual(arb["regimes"][r]["winner"], "cpu_neon")
                else:
                    for r in ("decode_q1", "decode_kquant", "prefill"):
                        self.assertEqual(arb["regimes"][r]["winner"], "gpu")

    def test_no_chip_name_lookup_table_in_synthesis(self) -> None:
        base_probe = get_reference_probe("rabbit_r1_pvr")
        renamed = replace(base_probe, device_name="Completely Unknown Mystery Silicon XYZ999", vulkan_vendor_id=0x9999)
        prof_orig = synthesize_device_profile(base_probe)
        prof_renamed = synthesize_device_profile(renamed)
        self.assertEqual(prof_orig.peak_bw_gbs, prof_renamed.peak_bw_gbs)
        self.assertEqual(prof_orig.peak_fp16_tflops, prof_renamed.peak_fp16_tflops)
        self.assertEqual(prof_orig.max_shmem_bytes, prof_renamed.max_shmem_bytes)
        self.assertEqual(prof_renamed.vendor, "vk_0x9999")
        arb = arbitrate_cpu_fallback(prof_renamed, renamed)
        self.assertEqual(arb["overall_winner"], "cpu_neon")

    def test_host_cpu_probe_and_avx2_arbitration(self) -> None:
        probe = probe_host_device(enable_vulkaninfo=False, cpu_arch="avx2")
        self.assertEqual(probe.device_type, "cpu")
        self.assertEqual(probe.cpu_isa, "avx2")
        prof = synthesize_device_profile(probe)
        self.assertTrue(prof.is_cpu)
        arb = arbitrate_cpu_fallback(prof, probe, cpu_arch="avx2")
        self.assertEqual(arb["cpu_island"], "cpu_avx2")
        self.assertEqual(arb["overall_winner"], "cpu_avx2")
        self.assertTrue(arb["cpu_fallback_active"])

    def test_sealed_profile_tamper_and_fail_closed_validation(self) -> None:
        probe = get_reference_probe("adreno830")
        sealed = seal_runtime_profile(probe)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "adreno830.profile.json"
            save_sealed_profile(p, sealed)
            gpu_p, cpu_p, ld_probe, arb, raw_obj = load_sealed_profile(p)
            self.assertEqual(gpu_p.name, sealed["profile"]["name"])
            self.assertEqual(cpu_p.name, "cpu_neon")
            self.assertEqual(ld_probe.device_name, probe.device_name)
            self.assertEqual(arb["overall_winner"], "gpu")
            self.assertEqual(raw_obj["profile_version"], PROFILE_VERSION)

            # 1. Field mutation without re-signing
            bad_mut = copy.deepcopy(sealed)
            bad_mut["profile"]["peak_bw_gbs"] = 999.0
            with self.assertRaises(ValueError):
                verify_sealed_profile(bad_mut)

            # 2. Wrong profile_sha256
            bad_sha = copy.deepcopy(sealed)
            bad_sha["profile_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                verify_sealed_profile(bad_sha)

            # 3. Missing metadata
            bad_missing = copy.deepcopy(sealed)
            del bad_missing["arbitration"]
            with self.assertRaises(ValueError):
                verify_sealed_profile(bad_missing)

            # 4. Wrong profile_version (even if re-signed)
            bad_ver = _resign_sealed({**copy.deepcopy(sealed), "profile_version": "sandrunes.device_profile.v99"})
            with self.assertRaises(ValueError):
                verify_sealed_profile(bad_ver)

            # 5. Booleans disguised as strings ("false" / "true"), even if re-signed
            bad_bool = copy.deepcopy(sealed)
            bad_bool["profile"]["int_dot_product"] = "false"
            with self.assertRaises(ValueError):
                verify_sealed_profile(_resign_sealed(bad_bool))

            # 6. Float field disguised as int AND int field disguised as float (even if re-signed)
            bad_f2i = copy.deepcopy(sealed)
            bad_f2i["profile"]["peak_bw_gbs"] = 77
            with self.assertRaises(ValueError):
                verify_sealed_profile(_resign_sealed(bad_f2i))

            bad_i2f = copy.deepcopy(sealed)
            bad_i2f["profile"]["sm_count"] = 12.0
            with self.assertRaises(ValueError):
                verify_sealed_profile(_resign_sealed(bad_i2f))

            # 7. Negative / zero impossible hardware limits (even if re-signed)
            bad_zero = copy.deepcopy(sealed)
            bad_zero["profile"]["sm_count"] = 0
            with self.assertRaises(ValueError):
                verify_sealed_profile(_resign_sealed(bad_zero))

            bad_neg = copy.deepcopy(sealed)
            bad_neg["profile"]["max_shmem_bytes"] = -1
            with self.assertRaises(ValueError):
                verify_sealed_profile(_resign_sealed(bad_neg))

            # 8. NaN / Inf rejected on JSON load and raw check
            nan_path = Path(td) / "nan.json"
            nan_text = p.read_text(encoding="utf-8").replace("76.8", "NaN", 1)
            nan_path.write_text(nan_text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_sealed_profile(nan_path)

            probe_nan_path = Path(td) / "probe_inf.json"
            probe_dict = probe.to_dict()
            probe_txt = json.dumps(probe_dict).replace("76.8", "Infinity", 1)
            probe_nan_path.write_text(probe_txt, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_probe_json(probe_nan_path)


class TestSOLAndUnifiedGate(unittest.TestCase):
    def test_compute_sol_score_memory_compute_and_rejections(self) -> None:
        prof = synthesize_device_profile(get_reference_probe("adreno830"))
        # Memory-bound: 76.8e6 bytes @ 76.8 GB/s => mem_bound_us = 1000.0 us; flops => 100 us
        sol_mem = compute_sol_score(
            measured_us=1250.0,
            bytes_moved=76.8e6,
            flops=4.8e8,
            profile=prof,
        )
        self.assertEqual(sol_mem.bound_regime, "memory_bound")
        self.assertAlmostEqual(sol_mem.mem_bound_us, 1000.0, places=6)
        self.assertAlmostEqual(sol_mem.roofline_us, 1000.0, places=6)
        self.assertAlmostEqual(sol_mem.sol_ratio, 0.8, places=6)
        self.assertAlmostEqual(sol_mem.sol_pct, 80.0, places=6)
        self.assertAlmostEqual(sol_mem.headroom_pct, 20.0, places=6)

        # Compute-bound: 4.8e9 flops @ 4.8 TFLOPS => compute_bound_us = 1000.0 us; bytes => 10 us
        sol_comp = compute_sol_score(
            measured_us=2000.0,
            bytes_moved=76.8e4,
            flops=4.8e9,
            profile=prof,
        )
        self.assertEqual(sol_comp.bound_regime, "compute_bound")
        self.assertAlmostEqual(sol_comp.sol_pct, 50.0, places=6)
        self.assertAlmostEqual(sol_comp.headroom_pct, 50.0, places=6)

        bad_inputs = [
            (0.0, 100.0, 100.0),
            (-1.0, 100.0, 100.0),
            (float("nan"), 100.0, 100.0),
            (float("inf"), 100.0, 100.0),
            (10.0, -5.0, 100.0),
            (10.0, 100.0, -1.0),
            (10.0, 0.0, 0.0),
            (10.0, float("nan"), 100.0),
            (True, 100.0, 100.0),
        ]
        for m_us, b_mov, fl in bad_inputs:
            with self.assertRaises(ValueError):
                compute_sol_score(m_us, b_mov, fl, prof)

        bad_prof = replace(prof, peak_bw_gbs=0.0)
        with self.assertRaises(ValueError):
            compute_sol_score(10.0, 100.0, 100.0, bad_prof)

    def test_unified_gate_admits_proved_and_rejects_all_failure_modes(self) -> None:
        probe = get_reference_probe("apple_m4_kk")
        sealed = seal_runtime_profile(probe)
        gpu_prof, cpu_prof, _, _ = verify_sealed_profile(sealed)

        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")
        ev_cert = build_event_certificate(trace)

        ok_verdict = admit_evolved_candidate(
            candidate_id="cand_proved_ok",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=cert,
            trace=trace,
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            baseline_us=140.0,
            spills=0,
            max_allowed_spills=0,
            bindings=bindings,
            expected_cert_profile="apple_agx_0x6f_coopmat",
            event_cert=ev_cert,
        )
        self.assertTrue(ok_verdict.admitted, msg=f"Unexpected rejection: {ok_verdict.reasons}")
        self.assertEqual(ok_verdict.cert_status, "proved")
        self.assertEqual(ok_verdict.event_status, "proved")
        self.assertIsNotNone(ok_verdict.candidate)
        self.assertIsNotNone(ok_verdict.sol_score)

        # 1. Failed cert rejected
        bad_cert_fail, bad_bind_fail = _build_valid_proof_cert(status="failed")
        v_fail = admit_evolved_candidate(
            candidate_id="cand_fail_cert",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=bad_cert_fail,
            trace=_build_valid_trace(bad_bind_fail.candidate_spv_sha256 or ""),
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            bindings=bad_bind_fail,
        )
        self.assertFalse(v_fail.admitted)

        # 2. host_guarded cert rejected (must be strictly "proved")
        hg_cert, hg_bind = _build_valid_proof_cert(status="host_guarded")
        v_hg = admit_evolved_candidate(
            candidate_id="cand_host_guarded",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=hg_cert,
            trace=_build_valid_trace(hg_bind.candidate_spv_sha256 or ""),
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            bindings=hg_bind,
        )
        self.assertFalse(v_hg.admitted)
        self.assertIn("cert_status_not_proved:host_guarded", v_hg.reasons)

        # 3. Unsupported trace (unknown op + iq_packed_view missing proof-critical owner_lane_id -> verdict="unsupported")
        unsup_trace = copy.deepcopy(trace)
        unsup_trace.events.append(
            UnknownOpEvent(
                op_name="unmodeled_subgroup_op",
                space="shared",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                source_loc=SourceLocation(file="mul_mat_vec_q1_0_pc.comp", line=99, col=4, spv_id=999),
            )
        )
        v_unsup = admit_evolved_candidate(
            candidate_id="cand_unsup_trace",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=cert,
            trace=unsup_trace,
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            bindings=bindings,
        )
        self.assertFalse(v_unsup.admitted)
        self.assertEqual(v_unsup.event_status, "unsupported")

        missing_bind_trace = KernelTrace(
            launch=KernelLaunchConfig("mul_mm_tail_missing", "mul_mm_tail", (1, 1, 1), (64, 1, 1), 32),
            bindings=[BufferBinding(0, "data_a", "float16_t", 2, 2, 4096)],
            shared_regions=[],
            params={"BM": 64, "BN": 64, "BK": 32},
            events=[
                MemoryEvent(
                    op="load",
                    space="storage",
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=4,
                    binding=7,
                    view_name="data_missing",
                    region_name=None,
                    byte_offset=0,
                    access_bytes=4,
                    align_bytes=4,
                    barrier_phase=0,
                    predicate=True,
                    source_loc=SourceLocation(file="mul_mm.comp", line=120, col=4, spv_id=201),
                )
            ],
            spv_sha256=bindings.candidate_spv_sha256,
        )
        v_missing_bind = admit_evolved_candidate(
            candidate_id="cand_missing_bind_unsup",
            island=gpu_prof.name,
            shape_regime="mul_mm_tail_f16",
            kernel_family="mul_mm_f16",
            profile=gpu_prof,
            cert=cert,
            trace=missing_bind_trace,
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            bindings=bindings,
        )
        self.assertFalse(v_missing_bind.admitted)
        self.assertEqual(v_missing_bind.event_status, "unsupported")

        # 4. Tampered cert binding (SPV SHA-256 mismatch)
        tampered_cert = copy.deepcopy(cert)
        tampered_cert["artifacts"]["candidate_spv_sha256"] = "f" * 64
        v_tamper = admit_evolved_candidate(
            candidate_id="cand_tampered_bind",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=tampered_cert,
            trace=trace,
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            bindings=bindings,
        )
        self.assertFalse(v_tamper.admitted)

        # 5. Cross-workgroup storage hazard (two WGs write same byte_offset=0 in phase=0 without storage barrier)
        hazard_trace = copy.deepcopy(trace)
        hazard_trace.events[2] = replace(hazard_trace.events[2], byte_offset=0)  # type: ignore[arg-type]
        v_hazard = admit_evolved_candidate(
            candidate_id="cand_xwg_hazard",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=cert,
            trace=hazard_trace,
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            bindings=bindings,
        )
        self.assertFalse(v_hazard.admitted)
        self.assertEqual(v_hazard.event_status, "failed")

        # 6. Spill overflow
        v_spill = admit_evolved_candidate(
            candidate_id="cand_spill",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=cert,
            trace=trace,
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            spills=4,
            max_allowed_spills=0,
            bindings=bindings,
        )
        self.assertFalse(v_spill.admitted)
        self.assertIn("spills_exceeded:4>0", v_spill.reasons)

        # 7. Speed regression vs baseline
        v_reg = admit_evolved_candidate(
            candidate_id="cand_regressed",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=cert,
            trace=trace,
            measured_us=155.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            baseline_us=140.0,
            bindings=bindings,
        )
        self.assertFalse(v_reg.admitted)
        self.assertTrue(any(r.startswith("regression_vs_baseline:") for r in v_reg.reasons))

        # 8. Multi-island registration helper builds deterministic DB and rejects unproved items
        r1_sealed = seal_runtime_profile(get_reference_probe("rabbit_r1_pvr"))
        r1_gpu, r1_cpu, _, _ = verify_sealed_profile(r1_sealed)
        db = build_bootstrap_evolution_db(
            r1_sealed,
            measurements=[
                {
                    "candidate_id": "cpu_neon_q1_winner",
                    "island": r1_cpu.name,
                    "shape_regime": "decode_q1",
                    "kernel_family": "q1_0_neon_skvp",
                    "cert": cert,
                    "trace": trace,
                    "measured_us": 800.0,
                    "bytes_moved": 8.0e6,
                    "flops": 1.0e8,
                    "baseline_us": 1000.0,
                    "bindings": bindings,
                },
                {
                    "candidate_id": "bad_unproved",
                    "island": r1_gpu.name,
                    "shape_regime": "decode_q1",
                    "kernel_family": "q1_0_bad",
                    "cert": bad_cert_fail,
                    "trace": _build_valid_trace(bad_bind_fail.candidate_spv_sha256 or ""),
                    "measured_us": 100.0,
                    "bytes_moved": 8.0e6,
                    "flops": 1.0e8,
                    "bindings": bad_bind_fail,
                },
            ],
        )
        self.assertEqual(db.cpu_island, "cpu_neon")
        self.assertEqual(db.arbitration_routing["overall_winner"], "cpu_neon")
        win = db.get_slice_winner("cpu_neon", "decode_q1")
        self.assertIsNotNone(win)
        if win is not None:
            self.assertEqual(win.candidate_id, "cpu_neon_q1_winner")
        self.assertIsNone(db.get_slice_winner(r1_gpu.name, "decode_q1"))
        self.assertEqual(len(db.rejected_log), 1)
        _ = BarrierEvent  # imported for trace schema completeness check
        _ = cpu_prof


class TestBootstrapCLIs(unittest.TestCase):
    def test_sandrune_and_sandrunes_bootstrap_and_unified_gate_cli(self) -> None:
        sandrune_bin = REPO_ROOT / "tools" / "sandrune" / "sandrune"
        sandrunes_bin = REPO_ROOT / "tools" / "sandrune" / "sandrunes"
        self.assertTrue(sandrune_bin.is_file())
        self.assertTrue(sandrunes_bin.exists())

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_prof = td_p / "rabbit_r1.profile.json"
            probe_json = td_p / "adreno.probe.json"
            probe_json.write_text(json.dumps(get_reference_probe("adreno830").to_dict(), allow_nan=False), encoding="utf-8")

            # 1. sandrune bootstrap --fixture rabbit_r1_pvr --out-profile ... --json
            p1 = subprocess.run(
                [
                    sys.executable,
                    str(sandrune_bin),
                    "bootstrap",
                    "--fixture",
                    "rabbit_r1_pvr",
                    "--out-profile",
                    str(out_prof),
                    "--json",
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, msg=f"stderr={p1.stderr}\nstdout={p1.stdout}")
            res1 = json.loads(p1.stdout)
            self.assertTrue(res1["verified"])
            self.assertEqual(res1["arbitration"]["overall_winner"], "cpu_neon")
            self.assertTrue(out_prof.is_file())

            # 2. sandrunes symlink bootstrap --verify-profile ... --json
            p2 = subprocess.run(
                [
                    sys.executable,
                    str(sandrunes_bin),
                    "bootstrap",
                    "--verify-profile",
                    str(out_prof),
                    "--json",
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, msg=f"stderr={p2.stderr}\nstdout={p2.stdout}")
            res2 = json.loads(p2.stdout)
            self.assertTrue(res2["verified"])
            self.assertEqual(res2["overall_winner"], "cpu_neon")

            # 3. sandrune bootstrap --probe-json ... --json
            p3 = subprocess.run(
                [
                    sys.executable,
                    str(sandrune_bin),
                    "bootstrap",
                    "--probe-json",
                    str(probe_json),
                    "--json",
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p3.returncode, 0, msg=f"stderr={p3.stderr}\nstdout={p3.stdout}")
            res3 = json.loads(p3.stdout)
            self.assertEqual(res3["arbitration"]["overall_winner"], "gpu")

            # 4. Tampered profile fails --verify-profile
            tampered_p = td_p / "tampered.profile.json"
            tampered_obj = json.loads(out_prof.read_text(encoding="utf-8"))
            tampered_obj["profile"]["peak_bw_gbs"] = 999.0
            tampered_p.write_text(json.dumps(tampered_obj, allow_nan=False), encoding="utf-8")
            p_bad = subprocess.run(
                [
                    sys.executable,
                    str(sandrunes_bin),
                    "bootstrap",
                    "--verify-profile",
                    str(tampered_p),
                    "--json",
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(p_bad.returncode, 0)

            # 5. python3 -m tools.sandrune.evolve unified-gate
            cert, bindings = _build_valid_proof_cert()
            trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")
            cert_p = td_p / "cert.json"
            trace_p = td_p / "trace.json"
            spv_p = td_p / "cand.spv"
            cert_p.write_text(json.dumps(cert, allow_nan=False), encoding="utf-8")
            trace_p.write_text(json.dumps(trace.to_dict(), allow_nan=False), encoding="utf-8")
            spv_p.write_bytes(bindings.candidate_spv_bytes or b"")

            p_ug = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.sandrune.evolve",
                    "unified-gate",
                    "--profile",
                    str(out_prof),
                    "--island",
                    "cpu_neon",
                    "--cert",
                    str(cert_p),
                    "--trace",
                    str(trace_p),
                    "--candidate-spv",
                    str(spv_p),
                    "--measured-us",
                    "900.0",
                    "--bytes-moved",
                    "8000000",
                    "--flops",
                    "100000000",
                    "--baseline-us",
                    "1000.0",
                    "--json",
                ],
                cwd=REPO_ROOT,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p_ug.returncode, 0, msg=f"stderr={p_ug.stderr}\nstdout={p_ug.stdout}")
            ug_res = json.loads(p_ug.stdout)
            self.assertTrue(ug_res["admitted"])
            self.assertEqual(ug_res["cert_status"], "proved")
            self.assertEqual(ug_res["event_status"], "proved")


if __name__ == "__main__":
    unittest.main()
