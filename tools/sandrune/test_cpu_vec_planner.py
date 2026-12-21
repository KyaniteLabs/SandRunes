"""Unit tests for tools/sandrune/cpu_vec_planner.py (KE-11)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.sandrune import cpu_vec_planner as ke11


APPLE_M4_TOPO = {
    "label": "Apple M4",
    "arch": "arm64",
    "features": ["neon", "dotprod", "i8mm", "sme"],
    "p_cores": 4,
    "e_cores": 6,
    "smt_threads": 1,
    "numa_nodes": 1,
    "l2_kib_per_core": 16384.0,
    "l3_mib": 24.0,
    "dram_bw_gbps": 120.0,
}

ARM_SERVER_TOPO = {
    "label": "Linux ARM Server",
    "arch": "arm64",
    "features": ["neon", "dotprod", "i8mm", "sve", "sve2"],
    "p_cores": 64,
    "e_cores": 0,
    "smt_threads": 1,
    "numa_nodes": 2,
    "l2_kib_per_core": 2048.0,
    "l3_mib": 128.0,
    "dram_bw_gbps": 400.0,
}

X86_VNNI_TOPO = {
    "label": "x86 Hybrid AVX-VNNI",
    "arch": "x86_64",
    "features": ["avx2", "avx_vnni"],
    "p_cores": 8,
    "e_cores": 16,
    "smt_threads": 2,
    "numa_nodes": 1,
    "l2_kib_per_core": 2048.0,
    "l3_mib": 36.0,
    "dram_bw_gbps": 89.6,
}

X86_AVX512_SERVER_TOPO = {
    "label": "x86 Dual-Socket AVX-512-VNNI",
    "arch": "x86_64",
    "features": ["avx2", "avx_vnni", "avx512", "avx512_vnni"],
    "p_cores": 32,
    "e_cores": 0,
    "smt_threads": 2,
    "numa_nodes": 2,
    "l2_kib_per_core": 2048.0,
    "l3_mib": 120.0,
    "dram_bw_gbps": 512.0,
}

X86_AMX_SERVER_TOPO = {
    "label": "x86 Dual-Socket AMX",
    "arch": "x86_64",
    "features": ["avx2", "avx_vnni", "avx512", "avx512_vnni", "amx"],
    "p_cores": 64,
    "e_cores": 0,
    "smt_threads": 2,
    "numa_nodes": 2,
    "l2_kib_per_core": 2048.0,
    "l3_mib": 210.0,
    "dram_bw_gbps": 614.0,
}


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tools.sandrune.cpu_vec_planner", *args],
        text=True,
        capture_output=True,
    )


class TestCpuVecPlanner(unittest.TestCase):
    def test_schema_constant_and_supported_quants(self) -> None:
        self.assertEqual(ke11.SCHEMA, "sandrune.cpu_vec_planner_ke11.v1")
        expected = (
            "q4_0", "q8_0", "q4_K", "q5_K", "q6_K", "q3_K", "q2_K",
            "iq4_nl", "iq4_xs", "iq2_xs", "q1_0", "tq1_0", "tq2_0", "mxfp4",
        )
        self.assertEqual(ke11.SUPPORTED_QUANTS, expected)

    def test_apple_m4_q4_0_and_q4_K_select_i8mm_and_flag_sme_gap(self) -> None:
        for quant in ("q4_0", "q4_K"):
            res = ke11.select_cpu_quant_kernel(APPLE_M4_TOPO, quant, op="mul_mat_vec")
            self.assertEqual(res["selected_isa"], "i8mm")
            self.assertEqual(res["target_isa"], "sme")
            self.assertTrue(res["has_coverage_gap"])
            self.assertFalse(res["is_scalar_fallback"])
            self.assertIn("sme", res["missing_isas"])
            self.assertGreater(res["potential_speedup"], 1.5)
            self.assertIn("sme", res["gap_reason"])

    def test_apple_m4_q5_K_and_iq4_xs_flag_i8mm_and_sme_gaps(self) -> None:
        for quant, expect_packed, expect_kind in (
            ("q5_K", True, "packed_gemm"),
            ("iq4_xs", False, "vec_dot_loop"),
        ):
            res = ke11.select_cpu_quant_kernel(APPLE_M4_TOPO, quant, op="mul_mat")
            self.assertEqual(res["selected_isa"], "dotprod")
            self.assertEqual(res["target_isa"], "sme")
            self.assertTrue(res["has_coverage_gap"])
            self.assertEqual(res["missing_isas"], ["sme", "i8mm"])
            self.assertGreater(res["potential_speedup"], 3.0)
            self.assertEqual(res["packed_gemm_supported"], expect_packed)
            self.assertEqual(res["kernel_kind"], expect_kind)

    def test_linux_arm_server_sve2_i8mm_dispatch(self) -> None:
        mm_q4k = ke11.select_cpu_quant_kernel(ARM_SERVER_TOPO, "q4_K", op="mul_mat")
        self.assertEqual(mm_q4k["selected_isa"], "i8mm")
        self.assertTrue(mm_q4k["packed_gemm_supported"])
        self.assertFalse(mm_q4k["has_coverage_gap"])
        self.assertEqual(mm_q4k["potential_speedup"], 1.0)

        mv_q4k = ke11.select_cpu_quant_kernel(ARM_SERVER_TOPO, "q4_K", op="mul_mat_vec")
        self.assertEqual(mv_q4k["selected_isa"], "i8mm")
        self.assertEqual(mv_q4k["target_isa"], "sve2")
        self.assertTrue(mv_q4k["has_coverage_gap"])
        self.assertEqual(mv_q4k["missing_isas"], ["sve2"])

        mv_q3k = ke11.select_cpu_quant_kernel(ARM_SERVER_TOPO, "q3_K", op="mul_mat_vec")
        self.assertEqual(mv_q3k["selected_isa"], "sve")
        self.assertEqual(mv_q3k["missing_isas"], ["sve2", "i8mm"])

    def test_arm_neon_only_no_gap_vs_scalar_fallback(self) -> None:
        neon_only = {"arch": "arm64", "features": ["neon"]}
        res = ke11.select_cpu_quant_kernel(neon_only, "q4_0")
        self.assertEqual(res["selected_isa"], "neon")
        self.assertFalse(res["has_coverage_gap"])
        self.assertEqual(res["potential_speedup"], 1.0)

        no_simd = {"arch": "arm64", "features": []}
        fb = ke11.select_cpu_quant_kernel(no_simd, "q4_0")
        self.assertEqual(fb["selected_isa"], "scalar")
        self.assertTrue(fb["is_scalar_fallback"])
        self.assertTrue(fb["has_coverage_gap"])
        self.assertEqual(fb["kernel_kind"], "scalar")

    def test_x86_avx_vnni_dispatch_and_gap_detection(self) -> None:
        q4_0 = ke11.select_cpu_quant_kernel(X86_VNNI_TOPO, "q4_0", op="mul_mat_vec")
        self.assertEqual(q4_0["selected_isa"], "avx_vnni")
        self.assertFalse(q4_0["has_coverage_gap"])
        self.assertEqual(q4_0["potential_speedup"], 1.0)

        q4_K = ke11.select_cpu_quant_kernel(X86_VNNI_TOPO, "q4_K", op="mul_mat_vec")
        self.assertEqual(q4_K["selected_isa"], "avx2")
        self.assertTrue(q4_K["has_coverage_gap"])
        self.assertEqual(q4_K["missing_isas"], ["avx_vnni"])
        self.assertEqual(q4_K["potential_speedup"], 1.5)

    def test_x86_avx512_vnni_dispatch_and_gap_detection(self) -> None:
        q8_0 = ke11.select_cpu_quant_kernel(X86_AVX512_SERVER_TOPO, "q8_0", op="mul_mat_vec")
        self.assertEqual(q8_0["selected_isa"], "avx512_vnni")
        self.assertFalse(q8_0["has_coverage_gap"])

        q1_0 = ke11.select_cpu_quant_kernel(X86_AVX512_SERVER_TOPO, "q1_0", op="mul_mat_vec")
        self.assertEqual(q1_0["selected_isa"], "avx512_vnni")
        self.assertFalse(q1_0["has_coverage_gap"])

        q6_K = ke11.select_cpu_quant_kernel(X86_AVX512_SERVER_TOPO, "q6_K", op="mul_mat_vec")
        self.assertEqual(q6_K["selected_isa"], "avx2")
        self.assertTrue(q6_K["has_coverage_gap"])
        self.assertEqual(q6_K["missing_isas"], ["avx512_vnni", "avx512", "avx_vnni"])
        self.assertGreater(q6_K["potential_speedup"], 2.0)

    def test_x86_amx_mul_mat_supported_vs_gap(self) -> None:
        q4_K = ke11.select_cpu_quant_kernel(X86_AMX_SERVER_TOPO, "q4_K", op="mul_mat")
        self.assertEqual(q4_K["selected_isa"], "amx")
        self.assertTrue(q4_K["packed_gemm_supported"])
        self.assertFalse(q4_K["has_coverage_gap"])

        q3_K = ke11.select_cpu_quant_kernel(X86_AMX_SERVER_TOPO, "q3_K", op="mul_mat")
        self.assertEqual(q3_K["selected_isa"], "avx2")
        self.assertFalse(q3_K["packed_gemm_supported"])
        self.assertTrue(q3_K["has_coverage_gap"])
        self.assertIn("amx", q3_K["missing_isas"])
        self.assertEqual(q3_K["potential_speedup"], 6.0)

    def test_x86_no_simd_scalar_fallback_all_quants(self) -> None:
        bare = {"arch": "x86_64", "features": []}
        for quant in ke11.SUPPORTED_QUANTS:
            res = ke11.select_cpu_quant_kernel(bare, quant)
            self.assertEqual(res["selected_isa"], "scalar")
            self.assertTrue(res["is_scalar_fallback"])
            self.assertTrue(res["has_coverage_gap"])

    def test_all_14_quants_supported_arm_and_x86(self) -> None:
        for quant in ke11.SUPPORTED_QUANTS:
            for op in ke11.SUPPORTED_OPS:
                a = ke11.select_cpu_quant_kernel(APPLE_M4_TOPO, quant, op=op)
                x = ke11.select_cpu_quant_kernel(X86_AVX512_SERVER_TOPO, quant, op=op)
                self.assertEqual(a["quant"], quant)
                self.assertEqual(x["quant"], quant)
                self.assertGreaterEqual(a["potential_speedup"], 1.0)
                self.assertGreaterEqual(x["potential_speedup"], 1.0)

    def test_l2_l3_packed_gemm_tile_sizing_scales_with_cache(self) -> None:
        small = {
            "arch": "x86_64",
            "features": ["avx2"],
            "p_cores": 8,
            "l2_kib_per_core": 256.0,
            "l3_mib": 8.0,
        }
        large = {
            "arch": "x86_64",
            "features": ["avx512_vnni"],
            "p_cores": 8,
            "l2_kib_per_core": 2048.0,
            "l3_mib": 128.0,
        }
        ts = ke11.select_cpu_quant_kernel(small, "q4_0", op="mul_mat")["tile"]
        tl = ke11.select_cpu_quant_kernel(large, "q4_0", op="mul_mat")["tile"]
        self.assertTrue(ts["fits_l2"])
        self.assertTrue(ts["fits_l3"])
        self.assertTrue(tl["fits_l2"])
        self.assertTrue(tl["fits_l3"])
        self.assertGreater(tl["mc"] * tl["kc"], ts["mc"] * ts["kc"])
        self.assertGreaterEqual(tl["nc"] * tl["kc"], ts["nc"] * ts["kc"])

    def test_tile_alignment_to_mr_nr_and_block_size(self) -> None:
        for topo, quant in (
            (APPLE_M4_TOPO, "q4_0"),
            (APPLE_M4_TOPO, "q4_K"),
            (X86_AMX_SERVER_TOPO, "q4_K"),
            (X86_VNNI_TOPO, "q1_0"),
        ):
            res = ke11.select_cpu_quant_kernel(topo, quant, op="mul_mat")
            tile = res["tile"]
            self.assertEqual(tile["mc"] % tile["mr"], 0)
            self.assertEqual(tile["nc"] % tile["nr"], 0)
            self.assertEqual(tile["kc"] % tile["qk_align"], 0)

    def test_hybrid_pe_core_decode_avoids_ecore_stragglers(self) -> None:
        plan = ke11.plan_cpu_threadpool(APPLE_M4_TOPO, workload="decode", batch_tokens=1)
        self.assertEqual(plan["naive_nproc"], 10)
        self.assertEqual(plan["threads_decode"], 4)
        self.assertEqual(plan["threads_batch"], 4)
        self.assertTrue(plan["p_core_pinned"])
        self.assertFalse(plan["uses_ecores_decode"])
        self.assertFalse(plan["uses_smt_decode"])
        self.assertEqual(plan["numa_policy"], "disabled")
        self.assertGreater(plan["predicted_speedup_vs_nproc"], 2.0)

    def test_hybrid_pe_core_moe_offload_pins_p_cores_only(self) -> None:
        plan = ke11.plan_cpu_threadpool(APPLE_M4_TOPO, workload="moe_offload", batch_tokens=1)
        self.assertEqual(plan["threads_decode"], 4)
        self.assertEqual(plan["threads_batch"], 4)
        self.assertFalse(plan["uses_ecores_decode"])
        self.assertFalse(plan["uses_ecores_batch"])
        self.assertEqual(plan["cli_flags"], ["-t", "4", "-tb", "4"])

    def test_smt_never_oversubscribed_on_decode_or_moe(self) -> None:
        for workload in ("decode", "moe_offload"):
            plan = ke11.plan_cpu_threadpool(X86_VNNI_TOPO, workload=workload, batch_tokens=1)
            self.assertEqual(plan["naive_nproc"], 32)
            self.assertEqual(plan["threads_decode"], 8)
            self.assertFalse(plan["uses_smt_decode"])
            self.assertFalse(plan["uses_smt_batch"])
            self.assertFalse(plan["uses_ecores_decode"])
            self.assertGreater(plan["predicted_speedup_vs_nproc"], 2.5)

    def test_prefill_and_encoder_batch_threads(self) -> None:
        pf = ke11.plan_cpu_threadpool(APPLE_M4_TOPO, workload="prefill", batch_tokens=512)
        self.assertEqual(pf["threads_decode"], 4)
        self.assertEqual(pf["threads_batch"], 10)
        self.assertTrue(pf["uses_ecores_batch"])
        self.assertFalse(pf["uses_ecores_decode"])

        enc = ke11.plan_cpu_threadpool(X86_VNNI_TOPO, workload="encoder", batch_tokens=128)
        self.assertEqual(enc["threads_decode"], 8)
        self.assertEqual(enc["threads_batch"], 24)
        self.assertFalse(enc["uses_smt_batch"])
        self.assertGreater(enc["predicted_speedup_vs_nproc"], 1.0)

    def test_single_socket_homogeneous_speedup_is_one(self) -> None:
        homo = {
            "p_cores": 8,
            "e_cores": 0,
            "smt_threads": 1,
            "numa_nodes": 1,
            "l2_kib_per_core": 1024.0,
            "l3_mib": 16.0,
            "dram_bw_gbps": 120.0,
        }
        plan = ke11.plan_cpu_threadpool(homo, workload="decode", batch_tokens=1)
        self.assertEqual(plan["naive_nproc"], 8)
        self.assertEqual(plan["threads_decode"], 8)
        self.assertEqual(plan["numa_policy"], "disabled")
        self.assertEqual(plan["predicted_speedup_vs_nproc"], 1.0)

    def test_multi_numa_policy_distribute_isolate_numactl(self) -> None:
        dist = ke11.plan_cpu_threadpool(ARM_SERVER_TOPO, workload="moe_offload", batch_tokens=1)
        self.assertEqual(dist["numa_policy"], "distribute")
        self.assertIn("--numa", dist["cli_flags"])
        self.assertIn("distribute", dist["cli_flags"])
        self.assertIsNone(dist["numactl_prefix"])

        iso = ke11.plan_cpu_threadpool(X86_AVX512_SERVER_TOPO, workload="decode", batch_tokens=1)
        self.assertEqual(iso["numa_policy"], "isolate")
        self.assertEqual(iso["threads_decode"], 16)
        self.assertEqual(iso["numactl_prefix"], ["numactl", "--cpunodebind=0", "--membind=0"])

        nc = ke11.plan_cpu_threadpool(X86_AVX512_SERVER_TOPO, workload="prefill", batch_tokens=256)
        self.assertEqual(nc["numa_policy"], "numactl")
        self.assertEqual(nc["numactl_prefix"], ["numactl", "--interleave=all"])

    def test_reject_bool_in_topology_and_batch_tokens(self) -> None:
        for field in ("p_cores", "e_cores", "smt_threads", "numa_nodes", "l2_kib_per_core", "l3_mib", "dram_bw_gbps"):
            bad = dict(APPLE_M4_TOPO)
            bad[field] = True
            with self.assertRaises(ke11.CpuVecPlannerError):
                ke11.plan_cpu_threadpool(bad)
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.plan_cpu_threadpool(APPLE_M4_TOPO, batch_tokens=True)

    def test_reject_nan_inf_and_huge_int_overflow(self) -> None:
        for bad_val in (float("nan"), float("inf"), float("-inf"), 10**400):
            bad = dict(APPLE_M4_TOPO)
            bad["dram_bw_gbps"] = bad_val
            with self.assertRaises(ke11.CpuVecPlannerError):
                ke11.plan_cpu_threadpool(bad)
        bad_p = dict(APPLE_M4_TOPO)
        bad_p["p_cores"] = 10**400
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.plan_cpu_threadpool(bad_p)

    def test_reject_extreme_cache_and_bw_floats_at_library_api(self) -> None:
        for field, bad_val in (
            ("l2_kib_per_core", 1e308),
            ("l3_mib", 1e305),
            ("dram_bw_gbps", 1e308),
            ("l2_kib_per_core", 1e9 + 1.0),
            ("l3_mib", 1e9 + 1.0),
            ("dram_bw_gbps", 1e9 + 1.0),
        ):
            bad = dict(APPLE_M4_TOPO)
            bad[field] = bad_val
            with self.assertRaises(ke11.CpuVecPlannerError):
                ke11.plan_cpu_threadpool(bad)
            with self.assertRaises(ke11.CpuVecPlannerError):
                ke11.select_cpu_quant_kernel(bad, "q4_0", op="mul_mat")
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11._strict_positive_float(1e12 + 1.0, "default_bound")

    def test_reject_non_positive_cores_cache_bw_and_numa_gt_pcores(self) -> None:
        for field, bad_val in (
            ("p_cores", 0),
            ("p_cores", -4),
            ("e_cores", -1),
            ("smt_threads", 0),
            ("numa_nodes", 0),
            ("l2_kib_per_core", 0.0),
            ("l3_mib", -8.0),
            ("dram_bw_gbps", 0.0),
            ("numa_nodes", 16),
        ):
            bad = dict(APPLE_M4_TOPO)
            bad[field] = bad_val
            with self.assertRaises(ke11.CpuVecPlannerError):
                ke11.plan_cpu_threadpool(bad)

    def test_reject_unknown_arch_cross_arch_features_quant_op_workload(self) -> None:
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.select_cpu_quant_kernel({"arch": "riscv64", "features": []}, "q4_0")
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.select_cpu_quant_kernel({"arch": "arm64", "features": ["avx2"]}, "q4_0")
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.select_cpu_quant_kernel({"arch": "x86_64", "features": ["neon"]}, "q4_0")
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.select_cpu_quant_kernel(APPLE_M4_TOPO, "q99_bad")
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.select_cpu_quant_kernel(APPLE_M4_TOPO, "q4_0", op="conv2d")
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.plan_cpu_threadpool(APPLE_M4_TOPO, workload="training")

    def test_reject_control_chars_in_strings_and_features(self) -> None:
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.select_cpu_quant_kernel({"arch": "arm64\n", "features": ["neon"]}, "q4_0")
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.select_cpu_quant_kernel({"arch": "arm64", "features": ["neon\x00"]}, "q4_0")
        bad = dict(APPLE_M4_TOPO)
        bad["label"] = "Apple\x1bM4"
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.plan_cpu_threadpool(bad)

    def test_cli_json_and_human_roundtrip(self) -> None:
        spec = {
            "schema": ke11.SCHEMA,
            "topology": APPLE_M4_TOPO,
            "op": "mul_mat",
            "workload": "moe_offload",
            "batch_tokens": 1,
            "quants": ["q4_0", "q4_K", "q5_K"],
        }
        with tempfile.TemporaryDirectory() as td:
            spec_path = Path(td) / "spec.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")

            proc_json = _run_cli("--spec", str(spec_path), "--json")
            self.assertEqual(proc_json.returncode, 0, proc_json.stderr)
            parsed = json.loads(proc_json.stdout)
            self.assertEqual(parsed["schema"], ke11.SCHEMA)
            self.assertEqual(parsed["coverage_gap_count"], 3)
            self.assertEqual(parsed["threadpool_plan"]["threads_decode"], 4)

            proc_txt = _run_cli("--spec", str(spec_path))
            self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
            self.assertIn("KE-11 CPU Vectorization & NUMA Plan", proc_txt.stdout)
            self.assertIn("q4_0: i8mm", proc_txt.stdout)

    def test_cli_exit_2_on_nan_inf_huge_int_bad_schema_and_missing_file(self) -> None:
        bad_payloads = [
            '{"topology": {"p_cores": 4, "e_cores": 0, "smt_threads": 1, "numa_nodes": 1, "l2_kib_per_core": NaN, "l3_mib": 16, "dram_bw_gbps": 100, "arch": "arm64", "features": ["neon"]}}',
            '{"topology": {"p_cores": 4, "e_cores": 0, "smt_threads": 1, "numa_nodes": 1, "l2_kib_per_core": 1024, "l3_mib": Infinity, "dram_bw_gbps": 100, "arch": "arm64", "features": ["neon"]}}',
            '{"topology": {"p_cores": 4, "e_cores": 0, "smt_threads": 1, "numa_nodes": 1, "l2_kib_per_core": 1024, "l3_mib": 16, "dram_bw_gbps": ' + str(10**400) + ', "arch": "arm64", "features": ["neon"]}}',
            json.dumps({"schema": "wrong.v0", "topology": APPLE_M4_TOPO}),
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, payload in enumerate(bad_payloads):
                p = Path(td) / f"bad_{idx}.json"
                p.write_text(payload, encoding="utf-8")
                proc = _run_cli("--spec", str(p), "--json")
                self.assertEqual(proc.returncode, 2, f"payload {idx}: {proc.stdout} {proc.stderr}")
                self.assertTrue(proc.stderr.startswith("ERROR:"), proc.stderr)

            missing = _run_cli("--spec", str(Path(td) / "does_not_exist.json"), "--json")
            self.assertEqual(missing.returncode, 2)
            self.assertTrue(missing.stderr.startswith("ERROR:"))

            nested = Path(td) / "nested.json"
            nested.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
            with self.assertRaises(ke11.CpuVecPlannerError):
                ke11._load_spec_json(str(nested))
            nested_proc = _run_cli("--spec", str(nested), "--json")
            self.assertEqual(nested_proc.returncode, 2, nested_proc.stderr)
            self.assertTrue(nested_proc.stderr.startswith("ERROR:"), nested_proc.stderr)
            self.assertNotIn("Traceback", nested_proc.stderr)

            oversized = Path(td) / "oversized.json"
            oversized.write_bytes(b" " * (ke11._MAX_SPEC_BYTES + 1))
            with self.assertRaises(ke11.CpuVecPlannerError):
                ke11._load_spec_json(str(oversized))

    def test_plan_cpu_backend_summary_and_coverage_audit(self) -> None:
        plan = ke11.plan_cpu_backend({"topology": ARM_SERVER_TOPO, "op": "mul_mat_vec", "workload": "moe_offload"})
        self.assertEqual(plan["schema"], ke11.SCHEMA)
        self.assertEqual(len(plan["quant_plans"]), len(ke11.SUPPORTED_QUANTS))
        self.assertEqual(plan["coverage_gap_count"], len(ke11.SUPPORTED_QUANTS))
        self.assertEqual(plan["threadpool_plan"]["numa_policy"], "distribute")


if __name__ == "__main__":
    unittest.main()
