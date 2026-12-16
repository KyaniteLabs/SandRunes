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
    RawProbeData,
    _parse_vulkaninfo_summary,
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
    BootstrapIslandEvolutionDB,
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


def _minimal_matmul_spv_bytes(xor_imm: int = 1, name: str = "main") -> bytes:
    """Build minimal valid SPIR-V 1.3 compute matmul module with SSBO bindings 0, 1, 2, loads, FMul/FAdd, and store."""
    OP_TYPE_FLOAT = 22
    OP_TYPE_STRUCT = 30
    OP_ACCESS_CHAIN = 65
    OP_LOAD = 61
    OP_STORE = 62
    OP_FADD = 129
    OP_FMUL = 133
    DEC_BLOCK = 2
    DEC_DESCRIPTOR_SET = 34
    DEC_BINDING = 33
    SC_STORAGE_BUFFER = 12

    words: list[int] = []
    words += _spv_insn(Op.Capability, 1)
    words += _spv_insn(Op.ExtInstImport, 1, *_spv_str_words("GLSL.std.450"))
    words += _spv_insn(Op.MemoryModel, 0, 1)
    words += _spv_insn(Op.EntryPoint, 5, 2, *_spv_str_words(name), 7)
    words += _spv_insn(Op.ExecutionMode, 2, 17, 1, 1, 1)
    words += _spv_insn(Op.Decorate, 7, Decoration.BuiltIn, BuiltIn.GlobalInvocationId)
    words += _spv_insn(Op.Decorate, 20, DEC_BLOCK)
    words += _spv_insn(Op.Decorate, 23, DEC_DESCRIPTOR_SET, 0)
    words += _spv_insn(Op.Decorate, 23, DEC_BINDING, 0)
    words += _spv_insn(Op.Decorate, 24, DEC_DESCRIPTOR_SET, 0)
    words += _spv_insn(Op.Decorate, 24, DEC_BINDING, 1)
    words += _spv_insn(Op.Decorate, 25, DEC_DESCRIPTOR_SET, 0)
    words += _spv_insn(Op.Decorate, 25, DEC_BINDING, 2)
    words += _spv_insn(Op.TypeVoid, 3)
    words += _spv_insn(Op.TypeFunction, 4, 3)
    words += _spv_insn(Op.TypeInt, 5, 32, 0)
    words += _spv_insn(Op.TypeVector, 6, 5, 3)
    words += _spv_insn(Op.TypePointer, 8, StorageClass.Input, 6)
    words += _spv_insn(OP_TYPE_FLOAT, 19, 32)
    words += _spv_insn(OP_TYPE_STRUCT, 20, 19)
    words += _spv_insn(Op.TypePointer, 21, SC_STORAGE_BUFFER, 20)
    words += _spv_insn(Op.TypePointer, 22, SC_STORAGE_BUFFER, 19)
    words += _spv_insn(Op.Constant, 5, 9, 0)
    words += _spv_insn(Op.Constant, 5, 10, xor_imm & 0xFFFFFFFF)
    words += _spv_insn(Op.Variable, 8, 7, StorageClass.Input)
    words += _spv_insn(Op.Variable, 21, 23, SC_STORAGE_BUFFER)
    words += _spv_insn(Op.Variable, 21, 24, SC_STORAGE_BUFFER)
    words += _spv_insn(Op.Variable, 21, 25, SC_STORAGE_BUFFER)
    words += _spv_insn(Op.Function, 3, 2, 0, 4)
    words += _spv_insn(Op.Label, 11)
    words += _spv_insn(Op.BitwiseXor, 5, 12, 9, 10)
    words += _spv_insn(OP_ACCESS_CHAIN, 22, 26, 23, 9)
    words += _spv_insn(OP_LOAD, 19, 27, 26)
    words += _spv_insn(OP_ACCESS_CHAIN, 22, 28, 24, 9)
    words += _spv_insn(OP_LOAD, 19, 29, 28)
    words += _spv_insn(OP_FMUL, 19, 30, 27, 29)
    words += _spv_insn(OP_FADD, 19, 31, 30, 27)
    words += _spv_insn(OP_ACCESS_CHAIN, 22, 32, 25, 9)
    words += _spv_insn(OP_STORE, 32, 31)
    words += _spv_insn(Op.Return)
    words += _spv_insn(Op.FunctionEnd)
    header = [SPIRV_MAGIC, 0x00010300, 0x000D0000, 33, 0]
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

    cand_spv = _minimal_matmul_spv_bytes(xor_imm=mat.rows[0] ^ 1 or 1)
    base_spv = _minimal_matmul_spv_bytes(xor_imm=0)
    params = {"lane_bits": lp.lane_bits, "warp_size": 32}
    spec_bytes = json.dumps(
        {"name": "lane_perm_test", "kind": "warp_lane_perm", "params": params},
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")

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
            probe_txt = json.dumps(probe_dict, allow_nan=False).replace("76.8", "Infinity", 1)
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
            compiler_ok=True,
            numerical_pass=True,
            non_regression_pass=True,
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
                    "compiler_ok": True,
                    "numerical_pass": True,
                    "non_regression_pass": True,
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
                    "--compiler-ok",
                    "--numerical-pass",
                    "--non-regression-pass",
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


class TestRemediationPass1Regressions(unittest.TestCase):
    def test_p1_01_missing_malformed_or_mismatched_trace_spv_sha256_rejected(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("apple_m4_kk"))
        gpu_prof, _, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        valid_sha = bindings.candidate_spv_sha256 or ""

        for bad_sha, expected_code in (
            (None, "ERR_MISSING_TRACE_SPV_SHA256"),
            ("", "ERR_MISSING_TRACE_SPV_SHA256"),
            ("   ", "ERR_MISSING_TRACE_SPV_SHA256"),
            ("not-a-sha256", "ERR_TRACE_SPV_SHA256_MALFORMED"),
            (valid_sha.upper(), "ERR_TRACE_SPV_SHA256_MALFORMED"),
            ("a" * 64, "ERR_TRACE_SPV_SHA256_MISMATCH"),
        ):
            with self.subTest(bad_sha=bad_sha):
                bad_trace = replace(_build_valid_trace(valid_sha), spv_sha256=bad_sha)
                verdict = admit_evolved_candidate(
                    candidate_id="cand_p1_01",
                    island=gpu_prof.name,
                    shape_regime="q1_0_decode_n1",
                    kernel_family="q1_0_sb8_popcnt",
                    profile=gpu_prof,
                    cert=cert,
                    trace=bad_trace,
                    measured_us=120.0,
                    bytes_moved=8.0e6,
                    flops=1.0e8,
                    bindings=bindings,
                    expected_cert_profile="apple_agx_0x6f_coopmat",
                )
                self.assertFalse(verdict.admitted)
                self.assertIn(expected_code, verdict.reasons)

        # Also reject if trace matches cert but bindings specifies a different candidate_spv_sha256
        mismatch_bindings = replace(bindings, candidate_spv_sha256="b" * 64)
        v_bind = admit_evolved_candidate(
            candidate_id="cand_p1_01_bind",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=cert,
            trace=_build_valid_trace(valid_sha),
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            bindings=mismatch_bindings,
            expected_cert_profile="apple_agx_0x6f_coopmat",
        )
        self.assertFalse(v_bind.admitted)

    def test_p1_02_archive_roundtrip_and_strict_validation(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("adreno830"))
        gpu_prof, cpu_prof, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")

        db = build_bootstrap_evolution_db(
            sealed,
            measurements=[
                {
                    "candidate_id": "gpu_win_1",
                    "island": gpu_prof.name,
                    "shape_regime": "decode_q1",
                    "kernel_family": "q1_0_sb8_popcnt",
                    "cert": cert,
                    "trace": trace,
                    "measured_us": 100.0,
                    "bytes_moved": 7.68e6,
                    "flops": 1.0e8,
                    "compiler_ok": True,
                    "numerical_pass": True,
                    "non_regression_pass": True,
                    "bindings": bindings,
                },
                {
                    "candidate_id": "cpu_win_1",
                    "island": cpu_prof.name,
                    "shape_regime": "decode_q1",
                    "kernel_family": "q1_0_neon_skvp",
                    "cert": cert,
                    "trace": trace,
                    "measured_us": 250.0,
                    "bytes_moved": 7.68e6,
                    "flops": 1.0e8,
                    "compiler_ok": True,
                    "numerical_pass": True,
                    "non_regression_pass": True,
                    "bindings": bindings,
                },
            ],
        )

        snap = db.to_dict()
        restored = BootstrapIslandEvolutionDB.from_dict(snap)
        self.assertEqual(restored.to_dict(), snap)
        self.assertEqual(restored.gpu_island, gpu_prof.name)
        self.assertEqual(restored.cpu_island, cpu_prof.name)
        self.assertEqual(len(restored.islands[gpu_prof.name]), 1)
        self.assertEqual(len(restored.islands[cpu_prof.name]), 1)
        self.assertIsNotNone(restored.get_slice_winner(gpu_prof.name, "decode_q1"))
        self.assertIsNotNone(restored.get_slice_winner(cpu_prof.name, "decode_q1"))

        bad_mutations = []
        m_str_bool = copy.deepcopy(snap)
        m_str_bool["islands"][gpu_prof.name][0]["compiler_ok"] = "false"
        bad_mutations.append(("string_bool", m_str_bool))

        m_frac_spills = copy.deepcopy(snap)
        m_frac_spills["islands"][gpu_prof.name][0]["spills"] = 1.5
        bad_mutations.append(("fractional_spills", m_frac_spills))

        m_nan = copy.deepcopy(snap)
        m_nan["islands"][gpu_prof.name][0]["metrics"]["island_score"] = float("nan")
        bad_mutations.append(("nan_metric", m_nan))

        m_unk_isl = copy.deepcopy(snap)
        m_unk_isl["islands"]["rogue_island"] = []
        bad_mutations.append(("unknown_island_key", m_unk_isl))

        m_missing = copy.deepcopy(snap)
        del m_missing["slice_winners"]
        bad_mutations.append(("missing_top_key", m_missing))

        m_inelig = copy.deepcopy(snap)
        m_inelig["islands"][gpu_prof.name][0]["numerical_pass"] = False
        bad_mutations.append(("ineligible_candidate", m_inelig))

        m_bad_bucket = copy.deepcopy(snap)
        m_bad_bucket["islands"][gpu_prof.name][0]["island"] = cpu_prof.name
        bad_mutations.append(("wrong_bucket_island", m_bad_bucket))

        m_bad_sha = copy.deepcopy(snap)
        m_bad_sha["sealed_profile_sha256"] = "0" * 64
        bad_mutations.append(("sealed_sha_mismatch", m_bad_sha))

        for label, bad_snap in bad_mutations:
            with self.subTest(mutation=label):
                with self.assertRaises(ValueError):
                    BootstrapIslandEvolutionDB.from_dict(bad_snap)

    def test_p1_03_strict_island_to_profile_binding(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("adreno830"))
        gpu_prof, _, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")

        for bad_island in ("rtx_turing", "wrong"):
            v = admit_evolved_candidate(
                candidate_id="cand_bad_isl",
                island=bad_island,
                shape_regime="decode_q1",
                kernel_family="q1_0_sb8_popcnt",
                profile=gpu_prof,
                cert=cert,
                trace=trace,
                measured_us=100.0,
                bytes_moved=8.0e6,
                flops=1.0e8,
                bindings=bindings,
            )
            self.assertFalse(v.admitted)
            self.assertIsNone(v.sol_score)
            self.assertTrue(any(r.startswith("island_profile_mismatch:") for r in v.reasons))

            with self.assertRaises(ValueError):
                build_bootstrap_evolution_db(
                    sealed,
                    measurements=[
                        {
                            "candidate_id": "cand_bad_db",
                            "island": bad_island,
                            "shape_regime": "decode_q1",
                            "kernel_family": "q1_0_sb8_popcnt",
                            "cert": cert,
                            "trace": trace,
                            "measured_us": 100.0,
                            "bytes_moved": 8.0e6,
                            "flops": 1.0e8,
                            "bindings": bindings,
                        }
                    ],
                )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prof_p = td_p / "adreno.profile.json"
            cert_p = td_p / "cert.json"
            trace_p = td_p / "trace.json"
            save_sealed_profile(prof_p, sealed)
            cert_p.write_text(json.dumps(cert, allow_nan=False), encoding="utf-8")
            trace_p.write_text(json.dumps(trace.to_dict(), allow_nan=False), encoding="utf-8")

            for subcmd in ("unified-gate", "unified-evolve"):
                for bad_island in ("rtx_turing", "wrong"):
                    p_cli = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "tools.sandrune.evolve",
                            subcmd,
                            "--profile",
                            str(prof_p),
                            "--island",
                            bad_island,
                            "--cert",
                            str(cert_p),
                            "--trace",
                            str(trace_p),
                            "--measured-us",
                            "100.0",
                            "--bytes-moved",
                            "8000000",
                            "--flops",
                            "100000000",
                            "--json",
                        ],
                        cwd=REPO_ROOT,
                        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    self.assertNotEqual(p_cli.returncode, 0)
                    out = json.loads(p_cli.stdout)
                    self.assertFalse(out["admitted"])
                    self.assertIsNone(out["sol_score"])
                    self.assertIn(f"unauthorized_island:{bad_island}", out["reasons"])

    def test_p1_04_vulkaninfo_per_line_feature_parsing(self) -> None:
        vk_txt = """
GPU0:
VkPhysicalDeviceProperties:
    deviceName = Mock Unseen GPU
    vendorID = 0x13b5
    deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
    driverName = mockdrv
    apiVersion = 1.3.280
VkPhysicalDeviceLimits:
    maxComputeWorkGroupInvocations = 512
    maxComputeSharedMemorySize = 32768
VkPhysicalDeviceSubgroupProperties:
    subgroupSize = 16
VkPhysicalDeviceFeatures:
    shaderFloat16 = false
    shaderIntegerDotProduct = false
    other = true
"""
        parsed = _parse_vulkaninfo_summary(vk_txt)
        self.assertIsNotNone(parsed)
        if parsed is not None:
            self.assertFalse(parsed["fp16_support"])
            self.assertFalse(parsed["int_dot_product"])
            self.assertFalse(parsed["coopmat_support"])

        vk_txt_enabled = """
GPU0:
    deviceName = Mock Coopmat GPU
    vendorID = 0x10de
    deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    shaderFloat16 : 1
    shaderIntegerDotProduct : true
    VK_KHR_cooperative_matrix : extension revision 1
    cooperativeMatrix = false
"""
        parsed_en = _parse_vulkaninfo_summary(vk_txt_enabled)
        self.assertIsNotNone(parsed_en)
        if parsed_en is not None:
            self.assertTrue(parsed_en["fp16_support"])
            self.assertTrue(parsed_en["int_dot_product"])
            self.assertFalse(parsed_en["coopmat_support"])

    def test_p1_05_packaged_cli_isolated_execution_and_missing_modules(self) -> None:
        import shutil

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            usr_bin = td_p / "usr" / "bin"
            py_root = td_p / "usr" / "share" / "sandrune" / "python" / "tools" / "sandrune"
            (py_root / "evolve").mkdir(parents=True, exist_ok=True)
            (py_root / "verify_spirv").mkdir(parents=True, exist_ok=True)
            usr_bin.mkdir(parents=True, exist_ok=True)

            staged_cli = usr_bin / "sandrune"
            shutil.copy2(REPO_ROOT / "tools" / "sandrune" / "sandrune", staged_cli)
            shutil.copy2(
                REPO_ROOT / "tools" / "sandrune" / "sandrune_evolve.py",
                py_root / "sandrune_evolve.py",
            )
            for sub in ("evolve", "verify_spirv"):
                for pyf in (REPO_ROOT / "tools" / "sandrune" / sub).glob("*.py"):
                    if pyf.name.startswith("test_"):
                        continue
                    shutil.copy2(pyf, py_root / sub / pyf.name)

            # Isolated -IB execution from /tmp (cwd != repo root)
            p_iso = subprocess.run(
                [sys.executable, "-IB", str(staged_cli), "bootstrap", "--fixture", "rabbit_r1_pvr", "--json"],
                cwd=tempfile.gettempdir(),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p_iso.returncode, 0, msg=f"stderr={p_iso.stderr}\nstdout={p_iso.stdout}")
            iso_res = json.loads(p_iso.stdout)
            self.assertTrue(iso_res["verified"])
            self.assertEqual(iso_res["arbitration"]["overall_winner"], "cpu_neon")

            # Missing python modules fail cleanly with exit 1 and zero raw traceback
            empty_usr_bin = td_p / "empty_pkg" / "usr" / "bin"
            empty_usr_bin.mkdir(parents=True, exist_ok=True)
            isolated_missing_cli = empty_usr_bin / "sandrune"
            shutil.copy2(REPO_ROOT / "tools" / "sandrune" / "sandrune", isolated_missing_cli)
            p_miss = subprocess.run(
                [sys.executable, "-IB", str(isolated_missing_cli), "bootstrap", "--fixture", "rabbit_r1_pvr", "--json"],
                cwd=tempfile.gettempdir(),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p_miss.returncode, 1)
            self.assertNotIn("Traceback (most recent call last)", p_miss.stderr)
            miss_res = json.loads(p_miss.stdout)
            self.assertFalse(miss_res["verified"])

    def test_p2_01_reset_stagnant_or_worst_island_covers_dynamic_islands(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("adreno830"))
        gpu_prof, cpu_prof, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")

        db = build_bootstrap_evolution_db(
            sealed,
            measurements=[
                {
                    "candidate_id": "dyn_gpu_cand",
                    "island": gpu_prof.name,
                    "shape_regime": "decode_q1",
                    "kernel_family": "q1_0_sb8_popcnt",
                    "cert": cert,
                    "trace": trace,
                    "measured_us": 100.0,
                    "bytes_moved": 7.68e6,
                    "flops": 1.0e8,
                    "compiler_ok": True,
                    "numerical_pass": True,
                    "non_regression_pass": True,
                    "bindings": bindings,
                },
                {
                    "candidate_id": "dyn_cpu_cand",
                    "island": cpu_prof.name,
                    "shape_regime": "decode_q1",
                    "kernel_family": "q1_0_neon_skvp",
                    "cert": cert,
                    "trace": trace,
                    "measured_us": 500.0,
                    "bytes_moved": 7.68e6,
                    "flops": 1.0e8,
                    "compiler_ok": True,
                    "numerical_pass": True,
                    "non_regression_pass": True,
                    "bindings": bindings,
                },
            ],
        )
        evt = db.reset_stagnant_or_worst_island()
        self.assertIsNotNone(evt)
        if evt is not None:
            self.assertIn(evt["island"], (gpu_prof.name, cpu_prof.name))
            self.assertEqual(evt["reason"], "worst_island_mean_score")
        self.assertIsNotNone(db.get_slice_winner(gpu_prof.name, "decode_q1"))
        self.assertIsNotNone(db.get_slice_winner(cpu_prof.name, "decode_q1"))

        db.stagnation_counters[gpu_prof.name] = db.stagnation_threshold + 1
        evt_stag = db.reset_stagnant_or_worst_island()
        self.assertIsNotNone(evt_stag)
        if evt_stag is not None:
            self.assertEqual(evt_stag["island"], gpu_prof.name)
            self.assertEqual(evt_stag["reason"], "stagnation_threshold_exceeded")

    def test_p2_02_verify_sealed_profile_semantic_arbitration_consistency(self) -> None:
        sealed_r1 = seal_runtime_profile(get_reference_probe("rabbit_r1_pvr"))

        bad_winner = copy.deepcopy(sealed_r1)
        bad_winner["arbitration"]["overall_winner"] = "not_registered"
        with self.assertRaises(ValueError):
            verify_sealed_profile(_resign_sealed(bad_winner))

        bad_flip = copy.deepcopy(sealed_r1)
        bad_flip["arbitration"]["overall_winner"] = "gpu"
        with self.assertRaises(ValueError):
            verify_sealed_profile(_resign_sealed(bad_flip))

        bad_flag = copy.deepcopy(sealed_r1)
        bad_flag["arbitration"]["cpu_fallback_active"] = False
        with self.assertRaises(ValueError):
            verify_sealed_profile(_resign_sealed(bad_flag))

        bad_regime = copy.deepcopy(sealed_r1)
        bad_regime["arbitration"]["regimes"]["decode_q1"]["winner"] = "gpu"
        with self.assertRaises(ValueError):
            verify_sealed_profile(_resign_sealed(bad_regime))

    def test_p2_03_reject_zero_shared_memory_capacity(self) -> None:
        probe = get_reference_probe("adreno830")
        bad_probe_dict = probe.to_dict()
        bad_probe_dict["max_shmem_bytes"] = 0
        with self.assertRaises(ValueError):
            RawProbeData.from_dict(bad_probe_dict)

        with self.assertRaises(ValueError):
            synthesize_device_profile(replace(probe, max_shmem_bytes=0))

        sealed = seal_runtime_profile(probe)
        bad_gpu_shm = copy.deepcopy(sealed)
        bad_gpu_shm["profile"]["max_shmem_bytes"] = 0
        with self.assertRaises(ValueError):
            verify_sealed_profile(_resign_sealed(bad_gpu_shm))

        bad_cpu_shm = copy.deepcopy(sealed)
        bad_cpu_shm["cpu_fallback_profile"]["max_shmem_bytes"] = 0
        with self.assertRaises(ValueError):
            verify_sealed_profile(_resign_sealed(bad_cpu_shm))

        # Documented zero sentinels remain valid
        sentinel_probe = replace(
            probe,
            warp_size=0,
            coopmat_support=False,
            coopmat_m=0,
            coopmat_n=0,
            coopmat_k=0,
            vram_guard_mib=0.0,
        )
        sentinel_prof = synthesize_device_profile(sentinel_probe)
        self.assertGreater(sentinel_prof.max_shmem_bytes, 0)

    def test_p2_04_compute_sol_score_overflow_inf_guard(self) -> None:
        prof = synthesize_device_profile(get_reference_probe("adreno830"))
        tiny_prof = replace(prof, peak_bw_gbs=1e-3, peak_fp16_tflops=1e-6)
        with self.assertRaises(ValueError):
            compute_sol_score(
                measured_us=1.0,
                bytes_moved=1e307,
                flops=1.0,
                profile=tiny_prof,
            )

    def test_p2_06_sandrune_cli_bench_parser_and_ascii_runtime(self) -> None:
        import importlib.machinery
        import importlib.util

        cli_path = REPO_ROOT / "tools" / "sandrune" / "sandrune"
        loader = importlib.machinery.SourceFileLoader("sandrune_cli_mod", str(cli_path))
        spec = importlib.util.spec_from_loader("sandrune_cli_mod", loader)
        self.assertIsNotNone(spec)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sample = (
                "| model | size | params | backend | test | t/s |\n"
                "| qwen3 | 2.5 GiB | 4B | Vulkan0 | pp512 | 294.4 \u00b1 1.2 |\n"
                "| qwen3 | 2.5 GiB | 4B | Vulkan0 | tg64 | 40.3 \u00b1 0.1 |\n"
            )
            parsed = mod._parse_bench_metrics(sample)
            self.assertEqual(parsed, {"pp512": 294.4, "tg64": 40.3})
            self.assertEqual(mod._parse_tg_tps(sample), 40.3)


class TestRemediationPass2Regressions(unittest.TestCase):
    def test_p1_01_trailing_newline_sha256_rejected_without_bindings_and_via_cli(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("apple_m4_kk"))
        gpu_prof, _, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        valid_sha = bindings.candidate_spv_sha256 or ""
        bad_sha = valid_sha + "\n"

        # 1. Trailing LF in sealed_profile.profile_sha256 rejected
        bad_sealed = copy.deepcopy(sealed)
        bad_sealed["profile_sha256"] = str(sealed["profile_sha256"]) + "\n"
        with self.assertRaises(ValueError):
            verify_sealed_profile(bad_sealed)

        # 2. Trailing LF in BOTH cert.artifacts.candidate_spv_sha256 and trace.spv_sha256 WITHOUT bindings
        bad_cert_both = copy.deepcopy(cert)
        bad_cert_both["artifacts"]["candidate_spv_sha256"] = bad_sha
        bad_trace_both = replace(_build_valid_trace(valid_sha), spv_sha256=bad_sha)
        v_both = admit_evolved_candidate(
            candidate_id="cand_lf_both_nobind",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=bad_cert_both,
            trace=bad_trace_both,
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            bindings=None,
            expected_cert_profile="apple_agx_0x6f_coopmat",
        )
        self.assertFalse(v_both.admitted)
        self.assertIn("ERR_TRACE_SPV_SHA256_MALFORMED", v_both.reasons)

        # 3. Trailing LF in cert.artifacts.candidate_spv_sha256 only (valid trace) WITHOUT bindings
        v_cert_only = admit_evolved_candidate(
            candidate_id="cand_lf_cert_nobind",
            island=gpu_prof.name,
            shape_regime="q1_0_decode_n1",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=bad_cert_both,
            trace=_build_valid_trace(valid_sha),
            measured_us=120.0,
            bytes_moved=8.0e6,
            flops=1.0e8,
            bindings=None,
            expected_cert_profile="apple_agx_0x6f_coopmat",
        )
        self.assertFalse(v_cert_only.admitted)
        self.assertIn("ERR_MISSING_CERT_SPV_SHA256", v_cert_only.reasons)

        # 4. Trailing LF in baseline_spv_sha256 / canonical_spec_sha256 WITHOUT bindings
        for extra_field in ("baseline_spv_sha256", "canonical_spec_sha256"):
            bad_cert_extra = copy.deepcopy(cert)
            bad_cert_extra["artifacts"][extra_field] = str(cert["artifacts"][extra_field]) + "\n"
            v_extra = admit_evolved_candidate(
                candidate_id=f"cand_lf_{extra_field}",
                island=gpu_prof.name,
                shape_regime="q1_0_decode_n1",
                kernel_family="q1_0_sb8_popcnt",
                profile=gpu_prof,
                cert=bad_cert_extra,
                trace=_build_valid_trace(valid_sha),
                measured_us=120.0,
                bytes_moved=8.0e6,
                flops=1.0e8,
                bindings=None,
                expected_cert_profile="apple_agx_0x6f_coopmat",
            )
            self.assertFalse(v_extra.admitted)

        # 5. CLI unified-gate and unified-evolve WITHOUT --candidate-spv reject trailing LF SHA-256
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prof_p = td_p / "m4.profile.json"
            cert_p = td_p / "cert_lf.json"
            trace_p = td_p / "trace_lf.json"
            save_sealed_profile(prof_p, sealed)
            cert_p.write_text(json.dumps(bad_cert_both, allow_nan=False), encoding="utf-8")
            trace_p.write_text(json.dumps(bad_trace_both.to_dict(), allow_nan=False), encoding="utf-8")

            for subcmd in ("unified-gate", "unified-evolve"):
                p_cli = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "tools.sandrune.evolve",
                        subcmd,
                        "--profile",
                        str(prof_p),
                        "--island",
                        gpu_prof.name,
                        "--cert",
                        str(cert_p),
                        "--trace",
                        str(trace_p),
                        "--measured-us",
                        "120.0",
                        "--bytes-moved",
                        "8000000",
                        "--flops",
                        "100000000",
                        "--expected-cert-profile",
                        "apple_agx_0x6f_coopmat",
                        "--json",
                    ],
                    cwd=REPO_ROOT,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(p_cli.returncode, 1, msg=f"subcmd={subcmd} stdout={p_cli.stdout}")
                out = json.loads(p_cli.stdout)
                self.assertFalse(out["admitted"])
                self.assertIn("ERR_TRACE_SPV_SHA256_MALFORMED", out["reasons"])

    def test_p1_02_sealed_and_standalone_archive_restoration_invariants(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("adreno830"))
        gpu_prof, cpu_prof, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")

        db = build_bootstrap_evolution_db(
            sealed,
            measurements=[
                {
                    "candidate_id": "gpu_win_p2",
                    "island": gpu_prof.name,
                    "shape_regime": "decode_q1",
                    "kernel_family": "q1_0_sb8_popcnt",
                    "cert": cert,
                    "trace": trace,
                    "measured_us": 100.0,
                    "bytes_moved": 7.68e6,
                    "flops": 1.0e8,
                    "compiler_ok": True,
                    "numerical_pass": True,
                    "non_regression_pass": True,
                    "bindings": bindings,
                },
                {
                    "candidate_id": "cpu_win_p2",
                    "island": cpu_prof.name,
                    "shape_regime": "decode_q1",
                    "kernel_family": "q1_0_neon_skvp",
                    "cert": cert,
                    "trace": trace,
                    "measured_us": 250.0,
                    "bytes_moved": 7.68e6,
                    "flops": 1.0e8,
                    "compiler_ok": True,
                    "numerical_pass": True,
                    "non_regression_pass": True,
                    "bindings": bindings,
                },
            ],
        )
        snap = db.to_dict()

        mutations = []

        # 1a. Deleted sealed_profile
        m1a = copy.deepcopy(snap)
        del m1a["sealed_profile"]
        mutations.append(("deleted_sealed_profile", m1a))

        # 1b. Deleted sealed_profile + tampered arbitration_routing
        m1b = copy.deepcopy(snap)
        del m1b["sealed_profile"]
        m1b["arbitration_routing"]["overall_winner"] = "not_registered"
        mutations.append(("deleted_sealed_profile_tampered_arb", m1b))

        # 2. None sealed_profile_sha256
        m2 = copy.deepcopy(snap)
        m2["sealed_profile_sha256"] = None
        mutations.append(("none_sealed_profile_sha256", m2))

        # 3. None gpu_island
        m3 = copy.deepcopy(snap)
        m3["gpu_island"] = None
        mutations.append(("none_gpu_island", m3))

        # 4. None cpu_island
        m4 = copy.deepcopy(snap)
        m4["cpu_island"] = None
        mutations.append(("none_cpu_island", m4))

        # 5. Modified dynamic island target_backend = "wrong"
        m5 = copy.deepcopy(snap)
        m5["extra_islands"][gpu_prof.name]["target_backend"] = "wrong"
        mutations.append(("wrong_extra_island_target_backend", m5))

        # 6a. Cleared slice_winners while retained candidates exist
        m6a = copy.deepcopy(snap)
        m6a["slice_winners"] = []
        mutations.append(("cleared_slice_winners", m6a))

        # 6b. Injected stale/mismatching slice_winner
        m6b = copy.deepcopy(snap)
        m6b["slice_winners"][0]["candidate"]["candidate_id"] = "stale_fake_winner"
        mutations.append(("stale_slice_winner", m6b))

        # 7. Removed extra_islands + injected "wrong" island in island_names/islands/donors/counters
        m7 = copy.deepcopy(snap)
        del m7["extra_islands"]
        m7["island_names"].append("wrong")
        m7["islands"]["wrong"] = []
        m7["island_donor_inspirations"]["wrong"] = []
        m7["stagnation_counters"]["wrong"] = 0
        m7["last_reset_step"]["wrong"] = -1
        mutations.append(("removed_extra_islands_injected_wrong_island", m7))

        for label, bad_snap in mutations:
            with self.subTest(mutation=label):
                with self.assertRaises(ValueError):
                    BootstrapIslandEvolutionDB.from_dict(bad_snap)

        # Standalone unsealed DB round-trip still works cleanly and validates slice_winners
        from tools.sandrune.sandrune_evolve import Candidate

        standalone = BootstrapIslandEvolutionDB()
        c_low = Candidate(
            candidate_id="static_low",
            island="agx_decode",
            shape_regime="q4_0_decode",
            kernel_family="q4_0_sg2",
            metrics={"island_score": 50.0, "aggregate_score": 50.0},
            cert_status="proved",
            event_status="proved",
            compiler_ok=True,
            numerical_pass=True,
            spills=0,
            max_allowed_spills=0,
            non_regression_pass=True,
        )
        c_high = Candidate(
            candidate_id="static_high",
            island="agx_decode",
            shape_regime="q4_0_decode",
            kernel_family="q4_0_sg2",
            metrics={"island_score": 85.0, "aggregate_score": 85.0},
            cert_status="proved",
            event_status="proved",
            compiler_ok=True,
            numerical_pass=True,
            spills=0,
            max_allowed_spills=0,
            non_regression_pass=True,
        )
        standalone.add(c_low)
        standalone.add(c_high)
        standalone_snap = standalone.to_dict()
        restored_standalone = BootstrapIslandEvolutionDB.from_dict(standalone_snap)
        self.assertEqual(restored_standalone.to_dict(), standalone_snap)
        win = restored_standalone.get_slice_winner("agx_decode", "q4_0_decode")
        self.assertIsNotNone(win)
        if win is not None:
            self.assertEqual(win.candidate_id, "static_high")

        # Standalone without optional keys (extra_islands / sealed_profile) still restores cleanly
        standalone_min = copy.deepcopy(standalone_snap)
        del standalone_min["extra_islands"]
        del standalone_min["sealed_profile"]
        self.assertEqual(BootstrapIslandEvolutionDB.from_dict(standalone_min).to_dict(), standalone_snap)

        # Standalone with cleared or downgraded slice_winners fails closed
        bad_standalone_clear = copy.deepcopy(standalone_snap)
        bad_standalone_clear["slice_winners"] = []
        with self.assertRaises(ValueError):
            BootstrapIslandEvolutionDB.from_dict(bad_standalone_clear)

        bad_standalone_stale = copy.deepcopy(standalone_snap)
        bad_standalone_stale["slice_winners"][0]["candidate"] = c_low.to_dict()
        with self.assertRaises(ValueError):
            BootstrapIslandEvolutionDB.from_dict(bad_standalone_stale)


class TestRemediationPass3Regressions(unittest.TestCase):
    """Pass #3 regressions: slice_winners synchronization on eviction, replacement, and reset."""

    @staticmethod
    def _make_standalone_candidate(
        candidate_id: str,
        island: str,
        shape_regime: str,
        score: float,
        kernel_family: str = "q4_0_sg2",
    ) -> Any:
        from tools.sandrune.sandrune_evolve import Candidate

        return Candidate(
            candidate_id=candidate_id,
            island=island,
            shape_regime=shape_regime,
            kernel_family=kernel_family,
            metrics={"island_score": float(score), "aggregate_score": float(score)},
            cert_status="proved",
            event_status="proved",
            compiler_ok=True,
            numerical_pass=True,
            spills=0,
            max_allowed_spills=0,
            non_regression_pass=True,
        )

    @staticmethod
    def _make_sealed_measurement(
        candidate_id: str,
        island: str,
        shape_regime: str,
        measured_us: float,
        cert: Dict[str, Any],
        trace: Any,
        bindings: ArtifactBindings,
        kernel_family: str = "q1_0_sb8_popcnt",
    ) -> Dict[str, Any]:
        return {
            "candidate_id": candidate_id,
            "island": island,
            "shape_regime": shape_regime,
            "kernel_family": kernel_family,
            "cert": cert,
            "trace": trace,
            "measured_us": float(measured_us),
            "bytes_moved": 7.68e6,
            "flops": 1.0e8,
            "compiler_ok": True,
            "numerical_pass": True,
            "non_regression_pass": True,
            "bindings": bindings,
        }

    def _assert_db_synchronized_and_roundtrips(
        self,
        db: BootstrapIslandEvolutionDB,
        island: str,
        expected_ids: list[str],
        expected_regimes: set[str],
    ) -> BootstrapIslandEvolutionDB:
        retained_ids = [c.candidate_id for c in db.islands[island]]
        self.assertEqual(sorted(retained_ids), sorted(expected_ids))
        island_winner_keys = {k for k in db.slice_winners if k[0] == island}
        self.assertEqual(island_winner_keys, {(island, r) for r in expected_regimes})
        self.assertEqual(set(db.slice_winners.keys()), db.recovered_slice_keys())
        if db.islands[island]:
            expected_mean = sum(c.island_score for c in db.islands[island]) / float(len(db.islands[island]))
            self.assertAlmostEqual(db.island_mean_score(island), expected_mean, places=9)
        snap = db.to_dict()
        restored = BootstrapIslandEvolutionDB.from_dict(snap)
        self.assertEqual(restored.to_dict(), snap)
        return restored

    def test_p3_01_capacity_one_eviction_higher_and_lower_score(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("adreno830"))
        gpu_prof, _, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")

        # 1a. Sealed: second candidate has higher score (lower measured_us) -> evicts first
        db_sealed_hi = build_bootstrap_evolution_db(
            sealed,
            capacity_per_island=1,
            measurements=[
                self._make_sealed_measurement("s_low", gpu_prof.name, "decode0", 200.0, cert, trace, bindings),
                self._make_sealed_measurement("s_high", gpu_prof.name, "decode1", 100.0, cert, trace, bindings),
            ],
        )
        restored_hi = self._assert_db_synchronized_and_roundtrips(
            db_sealed_hi, gpu_prof.name, ["s_high"], {"decode1"}
        )
        self.assertIsNone(restored_hi.get_slice_winner(gpu_prof.name, "decode0"))
        self.assertIsNotNone(restored_hi.get_slice_winner(gpu_prof.name, "decode1"))

        # 1b. Sealed: second candidate has lower score (higher measured_us) -> second is evicted
        db_sealed_lo = build_bootstrap_evolution_db(
            sealed,
            capacity_per_island=1,
            measurements=[
                self._make_sealed_measurement("s_high", gpu_prof.name, "decode0", 100.0, cert, trace, bindings),
                self._make_sealed_measurement("s_low", gpu_prof.name, "decode1", 250.0, cert, trace, bindings),
            ],
        )
        restored_lo = self._assert_db_synchronized_and_roundtrips(
            db_sealed_lo, gpu_prof.name, ["s_high"], {"decode0"}
        )
        self.assertIsNotNone(restored_lo.get_slice_winner(gpu_prof.name, "decode0"))
        self.assertIsNone(restored_lo.get_slice_winner(gpu_prof.name, "decode1"))

        # 1c. Standalone: second candidate has higher score -> evicts first
        db_std_hi = BootstrapIslandEvolutionDB(capacity_per_island=1)
        db_std_hi.add(self._make_standalone_candidate("c_low", "agx_decode", "decode0", 40.0))
        db_std_hi.add(self._make_standalone_candidate("c_high", "agx_decode", "decode1", 90.0))
        self._assert_db_synchronized_and_roundtrips(db_std_hi, "agx_decode", ["c_high"], {"decode1"})

        # 1d. Standalone: second candidate has lower score -> second is evicted
        db_std_lo = BootstrapIslandEvolutionDB(capacity_per_island=1)
        db_std_lo.add(self._make_standalone_candidate("c_high", "agx_decode", "decode0", 90.0))
        db_std_lo.add(self._make_standalone_candidate("c_low", "agx_decode", "decode1", 40.0))
        self._assert_db_synchronized_and_roundtrips(db_std_lo, "agx_decode", ["c_high"], {"decode0"})

    def test_p3_02_capacity_five_six_distinct_regimes(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("adreno830"))
        gpu_prof, _, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")

        # Sealed mode: 6 distinct regimes with capacity=5 (r2 is slowest at 300.0 us -> evicted)
        us_by_regime = [100.0, 120.0, 300.0, 140.0, 160.0, 180.0]
        sealed_meas = [
            self._make_sealed_measurement(
                f"s_r{i}", gpu_prof.name, f"decode{i}", us, cert, trace, bindings
            )
            for i, us in enumerate(us_by_regime)
        ]
        db_sealed = build_bootstrap_evolution_db(sealed, capacity_per_island=5, measurements=sealed_meas)
        self._assert_db_synchronized_and_roundtrips(
            db_sealed,
            gpu_prof.name,
            ["s_r0", "s_r1", "s_r3", "s_r4", "s_r5"],
            {"decode0", "decode1", "decode3", "decode4", "decode5"},
        )
        self.assertIsNone(db_sealed.get_slice_winner(gpu_prof.name, "decode2"))

        # Standalone mode: 6 distinct regimes with capacity=5 (c_r2 is lowest score -> evicted)
        db_std = BootstrapIslandEvolutionDB(capacity_per_island=5)
        scores = [95.0, 88.0, 20.0, 80.0, 72.0, 65.0]
        for i, sc in enumerate(scores):
            db_std.add(self._make_standalone_candidate(f"c_r{i}", "agx_decode", f"decode{i}", sc))
        self._assert_db_synchronized_and_roundtrips(
            db_std,
            "agx_decode",
            ["c_r0", "c_r1", "c_r3", "c_r4", "c_r5"],
            {"decode0", "decode1", "decode3", "decode4", "decode5"},
        )
        self.assertIsNone(db_std.get_slice_winner("agx_decode", "decode2"))

    def test_p3_03_repeated_candidate_id_cross_regime_and_same_regime(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("adreno830"))
        gpu_prof, _, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")

        # 3a. Sealed: repeated candidate_id across 2 regimes -> 1 retained, 1 winner
        db_sealed_cross = build_bootstrap_evolution_db(
            sealed,
            capacity_per_island=5,
            measurements=[
                self._make_sealed_measurement("dup_cand", gpu_prof.name, "decode0", 120.0, cert, trace, bindings),
                self._make_sealed_measurement("dup_cand", gpu_prof.name, "decode1", 200.0, cert, trace, bindings),
            ],
        )
        restored_sc = self._assert_db_synchronized_and_roundtrips(
            db_sealed_cross, gpu_prof.name, ["dup_cand"], {"decode1"}
        )
        self.assertIsNone(restored_sc.get_slice_winner(gpu_prof.name, "decode0"))

        # 3b. Sealed: repeated candidate_id in same regime with lower score -> 1 retained, updated winner
        db_sealed_same = build_bootstrap_evolution_db(
            sealed,
            capacity_per_island=5,
            measurements=[
                self._make_sealed_measurement("dup_cand", gpu_prof.name, "decode0", 100.0, cert, trace, bindings),
                self._make_sealed_measurement("dup_cand", gpu_prof.name, "decode0", 250.0, cert, trace, bindings),
            ],
        )
        restored_ss = self._assert_db_synchronized_and_roundtrips(
            db_sealed_same, gpu_prof.name, ["dup_cand"], {"decode0"}
        )
        win_ss = restored_ss.get_slice_winner(gpu_prof.name, "decode0")
        self.assertIsNotNone(win_ss)
        if win_ss is not None:
            self.assertAlmostEqual(win_ss.metrics["measured_us"], 250.0, places=6)

        # 3c. Standalone: repeated candidate_id across 2 regimes
        db_std_cross = BootstrapIslandEvolutionDB(capacity_per_island=5)
        db_std_cross.add(self._make_standalone_candidate("dup_cand", "agx_decode", "decode0", 85.0))
        db_std_cross.add(self._make_standalone_candidate("dup_cand", "agx_decode", "decode1", 60.0))
        restored_dc = self._assert_db_synchronized_and_roundtrips(
            db_std_cross, "agx_decode", ["dup_cand"], {"decode1"}
        )
        self.assertIsNone(restored_dc.get_slice_winner("agx_decode", "decode0"))

        # 3d. Standalone: repeated candidate_id in same regime with lower score
        db_std_same = BootstrapIslandEvolutionDB(capacity_per_island=5)
        db_std_same.add(self._make_standalone_candidate("dup_cand", "agx_decode", "decode0", 85.0))
        db_std_same.add(self._make_standalone_candidate("dup_cand", "agx_decode", "decode0", 55.0))
        restored_ds = self._assert_db_synchronized_and_roundtrips(
            db_std_same, "agx_decode", ["dup_cand"], {"decode0"}
        )
        win_ds = restored_ds.get_slice_winner("agx_decode", "decode0")
        self.assertIsNotNone(win_ds)
        if win_ds is not None:
            self.assertAlmostEqual(win_ds.island_score, 55.0, places=6)

    def test_p3_04_reset_island_after_preserved_native_exceeds_capacity(self) -> None:
        sealed = seal_runtime_profile(get_reference_probe("adreno830"))
        gpu_prof, cpu_prof, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert(target_profile="apple_agx_0x6f_coopmat", status="proved")
        trace = _build_valid_trace(bindings.candidate_spv_sha256 or "")

        # 4a. Sealed mode: preserved_native > capacity_per_island during reset_island()
        db_sealed = build_bootstrap_evolution_db(
            sealed,
            capacity_per_island=2,
            measurements=[
                self._make_sealed_measurement("s_top", gpu_prof.name, "decode0", 100.0, cert, trace, bindings),
                self._make_sealed_measurement("s_mid", gpu_prof.name, "decode1", 150.0, cert, trace, bindings),
                self._make_sealed_measurement("cpu_cand", cpu_prof.name, "decode0", 400.0, cert, trace, bindings, kernel_family="q1_0_neon_skvp"),
            ],
        )
        # Inject an overflow winner in slice_winners (simulating len(preserved_native) == 3 > capacity == 2)
        overflow_sealed = admit_evolved_candidate(
            candidate_id="s_overflow_low",
            island=gpu_prof.name,
            shape_regime="decode2",
            kernel_family="q1_0_sb8_popcnt",
            profile=gpu_prof,
            cert=cert,
            trace=trace,
            measured_us=300.0,
            bytes_moved=7.68e6,
            flops=1.0e8,
            compiler_ok=True,
            numerical_pass=True,
            non_regression_pass=True,
            bindings=bindings,
            gate=db_sealed.gate,
        )
        self.assertTrue(overflow_sealed.admitted)
        self.assertIsNotNone(overflow_sealed.candidate)
        if overflow_sealed.candidate is not None:
            db_sealed.slice_winners[(gpu_prof.name, "decode2")] = overflow_sealed.candidate

        evt_sealed = db_sealed.reset_island(gpu_prof.name, reason="overflow_reset")
        self.assertEqual(len(evt_sealed["preserved_slice_winner_ids"]), 3)
        self.assertEqual(evt_sealed["reseeded_ids"], ["s_top", "s_mid"])
        self._assert_db_synchronized_and_roundtrips(
            db_sealed, gpu_prof.name, ["s_top", "s_mid"], {"decode0", "decode1"}
        )

        # Verify reset_stagnant_or_worst_island() also stays synchronized and round-trips
        evt_worst = db_sealed.reset_stagnant_or_worst_island()
        self.assertIsNotNone(evt_worst)
        if evt_worst is not None:
            self.assertEqual(evt_worst["island"], cpu_prof.name)
        restored_after_worst = BootstrapIslandEvolutionDB.from_dict(db_sealed.to_dict())
        self.assertEqual(restored_after_worst.to_dict(), db_sealed.to_dict())

        # 4b. Standalone mode: preserved_native > capacity_per_island during reset_island()
        db_std = BootstrapIslandEvolutionDB(capacity_per_island=2)
        db_std.add(self._make_standalone_candidate("c_top", "agx_decode", "decode0", 95.0))
        db_std.add(self._make_standalone_candidate("c_mid", "agx_decode", "decode1", 75.0))
        db_std.add(self._make_standalone_candidate("c_other", "agx_prefill", "prefill0", 50.0))
        db_std.slice_winners[("agx_decode", "decode2")] = self._make_standalone_candidate(
            "c_overflow_low", "agx_decode", "decode2", 30.0
        )

        evt_std = db_std.reset_island("agx_decode", reason="overflow_reset")
        self.assertEqual(len(evt_std["preserved_slice_winner_ids"]), 3)
        self.assertEqual(evt_std["reseeded_ids"], ["c_top", "c_mid"])
        self._assert_db_synchronized_and_roundtrips(
            db_std, "agx_decode", ["c_top", "c_mid"], {"decode0", "decode1"}
        )

        evt_std_worst = db_std.reset_stagnant_or_worst_island()
        self.assertIsNotNone(evt_std_worst)
        if evt_std_worst is not None:
            self.assertEqual(evt_std_worst["island"], "agx_prefill")
        self.assertEqual(BootstrapIslandEvolutionDB.from_dict(db_std.to_dict()).to_dict(), db_std.to_dict())

    def test_p4_01_reset_history_and_rejected_log_fail_closed_validation(self) -> None:
        from tools.sandrune.sandrune_evolve import Candidate

        # Prepare both a sealed DB with real reset_history + rejected_log and a standalone DB
        sealed = seal_runtime_profile(get_reference_probe("apple_m4_kk"))
        gpu_prof, _, _, _ = verify_sealed_profile(sealed)
        cert, bindings = _build_valid_proof_cert()
        trace = _build_valid_trace(bindings.candidate_spv_sha256)

        db_sealed = build_bootstrap_evolution_db(
            sealed,
            [
                {
                    "candidate_id": "m4_good",
                    "island": gpu_prof.name,
                    "shape_regime": "decode_q1",
                    "kernel_family": "q1_0",
                    "cert": cert,
                    "trace": trace,
                    "bindings": bindings,
                    "measured_us": 100.0,
                    "bytes_moved": 8_000_000.0,
                    "flops": 100_000_000.0,
                    "compiler_ok": True,
                    "numerical_pass": True,
                    "non_regression_pass": True,
                }
            ],
        )
        db_sealed.reset_island(gpu_prof.name, reason="manual_reset")
        db_sealed.add(
            Candidate(
                candidate_id="m4_rej",
                island=gpu_prof.name,
                shape_regime="decode_q1",
                kernel_family="q1_0",
                metrics={"island_score": 10.0, "aggregate_score": 10.0},
                cert_status="failed",
                event_status="proved",
                compiler_ok=True,
                numerical_pass=True,
                spills=0,
                max_allowed_spills=0,
                non_regression_pass=True,
            )
        )
        valid_sealed = json.loads(json.dumps(db_sealed.to_dict(), allow_nan=False))
        self.assertEqual(BootstrapIslandEvolutionDB.from_dict(valid_sealed).to_dict(), valid_sealed)

        db_std = BootstrapIslandEvolutionDB(capacity_per_island=2)
        db_std.add(self._make_standalone_candidate("std_good", "agx_decode", "decode0", 80.0))
        db_std.reset_island("agx_decode", reason="manual_std_reset")
        db_std.add(
            Candidate(
                candidate_id="std_rej",
                island="agx_decode",
                shape_regime="decode0",
                kernel_family="q1_0",
                metrics={"island_score": 10.0, "aggregate_score": 10.0},
                cert_status="failed",
                event_status="proved",
                compiler_ok=True,
                numerical_pass=True,
                spills=0,
                max_allowed_spills=0,
                non_regression_pass=True,
            )
        )
        valid_std = json.loads(json.dumps(db_std.to_dict(), allow_nan=False))
        self.assertEqual(BootstrapIslandEvolutionDB.from_dict(valid_std).to_dict(), valid_std)

        for label, base_snap in (("sealed", valid_sealed), ("standalone", valid_std)):
            # Exhaustively cover Astra P2-01 malformed reset_history cases (must raise ValueError, never TypeError)
            bad_hist_cases = [
                [{}],
                [{**base_snap["reset_history"][0], "step": "oops"}],
                [{**base_snap["reset_history"][0], "step": True}],
                [{**base_snap["reset_history"][0], "step": -1}],
                [{**base_snap["reset_history"][0], "step": base_snap["step"] + 1}],
                [{**base_snap["reset_history"][0], "reseeded_ids": False}],
                [{**base_snap["reset_history"][0], "reseeded_ids": [123]}],
                [{**base_snap["reset_history"][0], "before_ids": "not_a_list"}],
                [{**base_snap["reset_history"][0], "preserved_slice_winner_ids": [False]}],
                [{**base_snap["reset_history"][0], "donor_inspiration_ids": [None]}],
                [{**base_snap["reset_history"][0], "island": []}],
                [{**base_snap["reset_history"][0], "island": "unknown_island"}],
                [{**base_snap["reset_history"][0], "reason": ""}],
                [{k: v for k, v in base_snap["reset_history"][0].items() if k != "reason"}],
                [{**base_snap["reset_history"][0], "extra_key": 1}],
            ]
            for idx, bad_hist in enumerate(bad_hist_cases):
                mut = copy.deepcopy(base_snap)
                mut["reset_history"] = bad_hist
                with self.subTest(mode=label, hist_case=idx):
                    with self.assertRaises(ValueError):
                        BootstrapIslandEvolutionDB.from_dict(mut)

            # Malformed rejected_log & out-of-range last_reset_step cases
            bad_rej_cases = [
                [{**base_snap["rejected_log"][0], "eligible": True}],
                [{**base_snap["rejected_log"][0], "reasons": "not_a_list"}],
                [{**base_snap["rejected_log"][0], "reasons": []}],
                [{**base_snap["rejected_log"][0], "reasons": [123]}],
                [{k: v for k, v in base_snap["rejected_log"][0].items() if k != "reasons"}],
            ]
            for idx, bad_rej in enumerate(bad_rej_cases):
                mut = copy.deepcopy(base_snap)
                mut["rejected_log"] = bad_rej
                with self.subTest(mode=label, rej_case=idx):
                    with self.assertRaises(ValueError):
                        BootstrapIslandEvolutionDB.from_dict(mut)

            mut_lrs = copy.deepcopy(base_snap)
            first_isl = next(iter(mut_lrs["last_reset_step"].keys()))
            mut_lrs["last_reset_step"][first_isl] = mut_lrs["step"] + 1
            with self.subTest(mode=label, case="last_reset_step_gt_step"):
                with self.assertRaises(ValueError):
                    BootstrapIslandEvolutionDB.from_dict(mut_lrs)

    def test_avx512_probe_roundtrip_seal_and_verify(self) -> None:
        """BUG-5 regression: AVX-512 CPU probes must seal & verify without downgrading avx512->avx2."""
        from dataclasses import replace
        from tools.sandrune.evolve.bootstrap import _canonical_sha256

        base_probe = get_reference_probe("adreno830")
        avx512_probe = replace(
            base_probe,
            device_name="Intel Xeon AVX-512 Test Host",
            cpu_arch="x86_64",
            cpu_isa="avx512",
            cpu_cores=16,
        )
        sealed = seal_runtime_profile(avx512_probe)
        gpu_prof, cpu_prof, probe_rt, arb = verify_sealed_profile(sealed)
        self.assertEqual(probe_rt.cpu_isa, "avx512")
        self.assertEqual(cpu_prof.name, "cpu_avx2")
        self.assertIn("CPU AVX512", cpu_prof.notes)
        self.assertEqual(arb["cpu_island"], "cpu_avx2")
        self.assertEqual(gpu_prof.vendor, "qualcomm")

        # Tampering CPU notes from AVX512 -> AVX2 must still fail closed even if SHA is recomputed
        tampered = copy.deepcopy(sealed)
        tampered["cpu_fallback_profile"]["notes"] = tampered["cpu_fallback_profile"]["notes"].replace("AVX512", "AVX2")
        body = {k: v for k, v in tampered.items() if k != "profile_sha256"}
        tampered["profile_sha256"] = _canonical_sha256(body)
        with self.assertRaises(ValueError):
            verify_sealed_profile(tampered)


if __name__ == "__main__":
    unittest.main()
