"""Unit tests for tools/sandrune/cpu_vec_planner.py (KE-11)."""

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
from tools.sandrune import cpu_vec_planner as ke11  # noqa: E402

APPLE_M4_TOPO = {"label": "Apple M4", "arch": "arm64", "features": ["neon", "dotprod", "i8mm", "sme"], "p_cores": 4, "e_cores": 6, "smt_threads": 1, "numa_nodes": 1, "l2_kib_per_core": 16384.0, "l3_mib": 24.0, "dram_bw_gbps": 120.0}
ARM_SERVER_TOPO = {"label": "Linux ARM Server", "arch": "arm64", "features": ["neon", "dotprod", "i8mm", "sve", "sve2"], "p_cores": 64, "e_cores": 0, "smt_threads": 1, "numa_nodes": 2, "l2_kib_per_core": 2048.0, "l3_mib": 128.0, "dram_bw_gbps": 400.0}
X86_VNNI_TOPO = {"label": "x86 Hybrid AVX-VNNI", "arch": "x86_64", "features": ["avx2", "avx_vnni"], "p_cores": 8, "e_cores": 16, "smt_threads": 2, "numa_nodes": 1, "l2_kib_per_core": 2048.0, "l3_mib": 36.0, "dram_bw_gbps": 89.6}
X86_AVX512_SERVER_TOPO = {"label": "x86 Dual-Socket AVX-512-VNNI", "arch": "x86_64", "features": ["avx2", "avx_vnni", "avx512", "avx512_vnni"], "p_cores": 32, "e_cores": 0, "smt_threads": 2, "numa_nodes": 2, "l2_kib_per_core": 2048.0, "l3_mib": 120.0, "dram_bw_gbps": 512.0}
X86_AMX_SERVER_TOPO = {"label": "x86 Dual-Socket AMX", "arch": "x86_64", "features": ["avx2", "avx_vnni", "avx512", "avx512_vnni", "amx"], "p_cores": 64, "e_cores": 0, "smt_threads": 2, "numa_nodes": 2, "l2_kib_per_core": 2048.0, "l3_mib": 210.0, "dram_bw_gbps": 614.0}


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "tools.sandrune.cpu_vec_planner", *args], cwd=str(_ts.REPO_ROOT), text=True, capture_output=True)


class TestCpuVecPlanner(unittest.TestCase):
    def test_schema_and_isa_dispatch_matrix(self) -> None:
        self.assertEqual((ke11.SCHEMA, ke11.SUPPORTED_QUANTS), (
            "sandrune.cpu_vec_planner_ke11.v1",
            ("q4_0", "q8_0", "q4_K", "q5_K", "q6_K", "q3_K", "q2_K", "iq4_nl", "iq4_xs", "iq2_xs", "q1_0", "tq1_0", "tq2_0", "mxfp4"),
        ))

        for quant in ("q4_0", "q4_K"):
            r = ke11.select_cpu_quant_kernel(APPLE_M4_TOPO, quant, op="mul_mat_vec")
            self.assertEqual((r["selected_isa"], r["target_isa"], r["has_coverage_gap"], r["is_scalar_fallback"]), ("i8mm", "sme", True, False))
            self.assertTrue("sme" in r["missing_isas"] and "sme" in r["gap_reason"] and r["potential_speedup"] > 1.5)

        for quant, packed, kind in (("q5_K", True, "packed_gemm"), ("iq4_xs", False, "vec_dot_loop")):
            r = ke11.select_cpu_quant_kernel(APPLE_M4_TOPO, quant, op="mul_mat")
            self.assertEqual((r["selected_isa"], r["target_isa"], r["has_coverage_gap"], r["missing_isas"], r["packed_gemm_supported"], r["kernel_kind"]),
                             ("dotprod", "sme", True, ["sme", "i8mm"], packed, kind))
            self.assertGreater(r["potential_speedup"], 3.0)

        cases = [
            (ARM_SERVER_TOPO, "q4_K", "mul_mat", "i8mm", None, False, [], 1.0),
            (ARM_SERVER_TOPO, "q4_K", "mul_mat_vec", "i8mm", "sve2", True, ["sve2"], None),
            (ARM_SERVER_TOPO, "q3_K", "mul_mat_vec", "sve", None, True, ["sve2", "i8mm"], None),
            ({"arch": "arm64", "features": ["neon"]}, "q4_0", "mul_mat_vec", "neon", None, False, [], 1.0),
            (X86_VNNI_TOPO, "q4_0", "mul_mat_vec", "avx_vnni", None, False, [], 1.0),
            (X86_VNNI_TOPO, "q4_K", "mul_mat_vec", "avx2", None, True, ["avx_vnni"], 1.5),
            (X86_AVX512_SERVER_TOPO, "q8_0", "mul_mat_vec", "avx512_vnni", None, False, [], None),
            (X86_AVX512_SERVER_TOPO, "q1_0", "mul_mat_vec", "avx512_vnni", None, False, [], None),
            (X86_AVX512_SERVER_TOPO, "q6_K", "mul_mat_vec", "avx2", None, True, ["avx512_vnni", "avx512", "avx_vnni"], None),
            (X86_AMX_SERVER_TOPO, "q4_K", "mul_mat", "amx", None, False, [], None),
            (X86_AMX_SERVER_TOPO, "q3_K", "mul_mat", "avx2", None, True, None, 6.0),
        ]
        for topo, q, op, sel, tgt, gap, miss, sp in cases:
            with self.subTest(quant=q, op=op, sel=sel):
                r = ke11.select_cpu_quant_kernel(topo, q, op=op)
                self.assertEqual((r["selected_isa"], r["has_coverage_gap"]), (sel, gap))
                if tgt is not None:
                    self.assertEqual(r["target_isa"], tgt)
                if miss is not None:
                    self.assertEqual(r["missing_isas"], miss)
                if sp is not None:
                    self.assertEqual(r["potential_speedup"], sp)
        self.assertGreater(ke11.select_cpu_quant_kernel(X86_AVX512_SERVER_TOPO, "q6_K", op="mul_mat_vec")["potential_speedup"], 2.0)
        self.assertTrue(ke11.select_cpu_quant_kernel(X86_AMX_SERVER_TOPO, "q4_K", op="mul_mat")["packed_gemm_supported"])
        r_q3 = ke11.select_cpu_quant_kernel(X86_AMX_SERVER_TOPO, "q3_K", op="mul_mat")
        self.assertTrue(not r_q3["packed_gemm_supported"] and "amx" in r_q3["missing_isas"])

        fb = ke11.select_cpu_quant_kernel({"arch": "arm64", "features": []}, "q4_0")
        self.assertEqual((fb["selected_isa"], fb["is_scalar_fallback"], fb["has_coverage_gap"], fb["kernel_kind"]), ("scalar", True, True, "scalar"))
        for quant in ke11.SUPPORTED_QUANTS:
            r = ke11.select_cpu_quant_kernel({"arch": "x86_64", "features": []}, quant)
            self.assertEqual((r["selected_isa"], r["is_scalar_fallback"], r["has_coverage_gap"]), ("scalar", True, True))
            for op in ke11.SUPPORTED_OPS:
                a = ke11.select_cpu_quant_kernel(APPLE_M4_TOPO, quant, op=op)
                x = ke11.select_cpu_quant_kernel(X86_AVX512_SERVER_TOPO, quant, op=op)
                self.assertEqual((a["quant"], x["quant"]), (quant, quant))
                self.assertTrue(a["potential_speedup"] >= 1.0 and x["potential_speedup"] >= 1.0)

    def test_tiles_threadpool_and_numa_policies(self) -> None:
        ts = ke11.select_cpu_quant_kernel({"arch": "x86_64", "features": ["avx2"], "p_cores": 8, "l2_kib_per_core": 256.0, "l3_mib": 8.0}, "q4_0", op="mul_mat")["tile"]
        tl = ke11.select_cpu_quant_kernel({"arch": "x86_64", "features": ["avx512_vnni"], "p_cores": 8, "l2_kib_per_core": 2048.0, "l3_mib": 128.0}, "q4_0", op="mul_mat")["tile"]
        self.assertTrue(ts["fits_l2"] and ts["fits_l3"] and tl["fits_l2"] and tl["fits_l3"])
        self.assertTrue(tl["mc"] * tl["kc"] > ts["mc"] * ts["kc"] and tl["nc"] * tl["kc"] >= ts["nc"] * ts["kc"])
        for topo, quant in ((APPLE_M4_TOPO, "q4_0"), (APPLE_M4_TOPO, "q4_K"), (X86_AMX_SERVER_TOPO, "q4_K"), (X86_VNNI_TOPO, "q1_0")):
            t = ke11.select_cpu_quant_kernel(topo, quant, op="mul_mat")["tile"]
            self.assertEqual((t["mc"] % t["mr"], t["nc"] % t["nr"], t["kc"] % t["qk_align"]), (0, 0, 0))

        m4_d = ke11.plan_cpu_threadpool(APPLE_M4_TOPO, workload="decode", batch_tokens=1)
        self.assertEqual((m4_d["naive_nproc"], m4_d["threads_decode"], m4_d["threads_batch"], m4_d["p_core_pinned"], m4_d["uses_ecores_decode"], m4_d["uses_smt_decode"], m4_d["numa_policy"]), (10, 4, 4, True, False, False, "disabled"))
        self.assertGreater(m4_d["predicted_speedup_vs_nproc"], 2.0)

        m4_m = ke11.plan_cpu_threadpool(APPLE_M4_TOPO, workload="moe_offload", batch_tokens=1)
        self.assertEqual((m4_m["threads_decode"], m4_m["threads_batch"], m4_m["uses_ecores_decode"], m4_m["uses_ecores_batch"], m4_m["cli_flags"]), (4, 4, False, False, ["-t", "4", "-tb", "4"]))

        for wl in ("decode", "moe_offload"):
            p = ke11.plan_cpu_threadpool(X86_VNNI_TOPO, workload=wl, batch_tokens=1)
            self.assertEqual((p["naive_nproc"], p["threads_decode"], p["uses_smt_decode"], p["uses_smt_batch"], p["uses_ecores_decode"]), (32, 8, False, False, False))
            self.assertGreater(p["predicted_speedup_vs_nproc"], 2.5)

        pf = ke11.plan_cpu_threadpool(APPLE_M4_TOPO, workload="prefill", batch_tokens=512)
        self.assertEqual((pf["threads_decode"], pf["threads_batch"], pf["uses_ecores_batch"], pf["uses_ecores_decode"]), (4, 10, True, False))
        enc = ke11.plan_cpu_threadpool(X86_VNNI_TOPO, workload="encoder", batch_tokens=128)
        self.assertEqual((enc["threads_decode"], enc["threads_batch"], enc["uses_smt_batch"]), (8, 24, False))
        self.assertGreater(enc["predicted_speedup_vs_nproc"], 1.0)

        homo = ke11.plan_cpu_threadpool({"p_cores": 8, "e_cores": 0, "smt_threads": 1, "numa_nodes": 1, "l2_kib_per_core": 1024.0, "l3_mib": 16.0, "dram_bw_gbps": 120.0}, workload="decode", batch_tokens=1)
        self.assertEqual((homo["naive_nproc"], homo["threads_decode"], homo["numa_policy"], homo["predicted_speedup_vs_nproc"]), (8, 8, "disabled", 1.0))

        dist = ke11.plan_cpu_threadpool(ARM_SERVER_TOPO, workload="moe_offload", batch_tokens=1)
        self.assertTrue(dist["numa_policy"] == "distribute" and "--numa" in dist["cli_flags"] and "distribute" in dist["cli_flags"] and dist["numactl_prefix"] is None)
        iso = ke11.plan_cpu_threadpool(X86_AVX512_SERVER_TOPO, workload="decode", batch_tokens=1)
        self.assertEqual((iso["numa_policy"], iso["threads_decode"], iso["numactl_prefix"]), ("isolate", 16, ["numactl", "--cpunodebind=0", "--membind=0"]))
        nc = ke11.plan_cpu_threadpool(X86_AVX512_SERVER_TOPO, workload="prefill", batch_tokens=256)
        self.assertEqual((nc["numa_policy"], nc["numactl_prefix"]), ("numactl", ["numactl", "--interleave=all"]))

    def test_validation_rejections(self) -> None:
        fields = ("p_cores", "e_cores", "smt_threads", "numa_nodes", "l2_kib_per_core", "l3_mib", "dram_bw_gbps")
        bad_topos = [(f, True) for f in fields] + [
            ("dram_bw_gbps", float("nan")), ("dram_bw_gbps", float("inf")), ("dram_bw_gbps", float("-inf")), ("dram_bw_gbps", 10**400),
            ("p_cores", 10**400), ("p_cores", 0), ("p_cores", -4), ("e_cores", -1), ("smt_threads", 0),
            ("numa_nodes", 0), ("l2_kib_per_core", 0.0), ("l3_mib", -8.0), ("dram_bw_gbps", 0.0), ("numa_nodes", 16),
            ("label", "Apple\x1bM4"),
        ]
        for field, val in bad_topos:
            with self.subTest(field=field, val=repr(val)[:20]), self.assertRaises(ke11.CpuVecPlannerError):
                ke11.plan_cpu_threadpool({**APPLE_M4_TOPO, field: val})
        for field, val in (("l2_kib_per_core", 1e308), ("l3_mib", 1e305), ("dram_bw_gbps", 1e308), ("l2_kib_per_core", 1e9 + 1.0), ("l3_mib", 1e9 + 1.0), ("dram_bw_gbps", 1e9 + 1.0)):
            with self.subTest(extreme=field, val=val):
                bad = {**APPLE_M4_TOPO, field: val}
                with self.assertRaises(ke11.CpuVecPlannerError):
                    ke11.plan_cpu_threadpool(bad)
                with self.assertRaises(ke11.CpuVecPlannerError):
                    ke11.select_cpu_quant_kernel(bad, "q4_0", op="mul_mat")
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.plan_cpu_threadpool(APPLE_M4_TOPO, batch_tokens=True)
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11.plan_cpu_threadpool(APPLE_M4_TOPO, workload="training")
        with self.assertRaises(ke11.CpuVecPlannerError):
            ke11._strict_positive_float(1e12 + 1.0, "default_bound")
        for topo, q, op in (
            ({"arch": "riscv64", "features": []}, "q4_0", "mul_mat_vec"),
            ({"arch": "arm64", "features": ["avx2"]}, "q4_0", "mul_mat_vec"),
            ({"arch": "x86_64", "features": ["neon"]}, "q4_0", "mul_mat_vec"),
            (APPLE_M4_TOPO, "q99_bad", "mul_mat_vec"),
            (APPLE_M4_TOPO, "q4_0", "conv2d"),
            ({"arch": "arm64\n", "features": ["neon"]}, "q4_0", "mul_mat_vec"),
            ({"arch": "arm64", "features": ["neon\x00"]}, "q4_0", "mul_mat_vec"),
        ):
            with self.subTest(topo=topo, q=q, op=op), self.assertRaises(ke11.CpuVecPlannerError):
                ke11.select_cpu_quant_kernel(topo, q, op=op)

    def test_cli_and_backend_summary(self) -> None:
        spec = {"schema": ke11.SCHEMA, "topology": APPLE_M4_TOPO, "op": "mul_mat", "workload": "moe_offload", "batch_tokens": 1, "quants": ["q4_0", "q4_K", "q5_K"]}
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "spec.json"
            sp.write_text(json.dumps(spec), encoding="utf-8")
            pj = _run_cli("--spec", str(sp), "--json")
            parsed = json.loads(pj.stdout)
            self.assertEqual((pj.returncode, parsed["schema"], parsed["coverage_gap_count"], parsed["threadpool_plan"]["threads_decode"]), (0, ke11.SCHEMA, 3, 4), pj.stderr)
            pt = _run_cli("--spec", str(sp))
            self.assertTrue(pt.returncode == 0 and "KE-11 CPU Vectorization & NUMA Plan" in pt.stdout and "q4_0: i8mm" in pt.stdout, pt.stderr)

            bad_payloads = [
                '{"topology": {"p_cores": 4, "e_cores": 0, "smt_threads": 1, "numa_nodes": 1, "l2_kib_per_core": NaN, "l3_mib": 16, "dram_bw_gbps": 100, "arch": "arm64", "features": ["neon"]}}',
                '{"topology": {"p_cores": 4, "e_cores": 0, "smt_threads": 1, "numa_nodes": 1, "l2_kib_per_core": 1024, "l3_mib": Infinity, "dram_bw_gbps": 100, "arch": "arm64", "features": ["neon"]}}',
                '{"topology": {"p_cores": 4, "e_cores": 0, "smt_threads": 1, "numa_nodes": 1, "l2_kib_per_core": 1024, "l3_mib": 16, "dram_bw_gbps": ' + str(10**400) + ', "arch": "arm64", "features": ["neon"]}}',
                json.dumps({"schema": "wrong.v0", "topology": APPLE_M4_TOPO}),
                "[" * 5000 + "]" * 5000,
            ]
            for idx, payload in enumerate(bad_payloads):
                p = Path(td) / f"bad_{idx}.json"
                p.write_text(payload, encoding="utf-8")
                pr = _run_cli("--spec", str(p), "--json")
                self.assertTrue(pr.returncode == 2 and pr.stderr.startswith("ERROR:") and "Traceback" not in pr.stderr, pr.stderr)
            pr_m = _run_cli("--spec", str(Path(td) / "does_not_exist.json"), "--json")
            self.assertTrue(pr_m.returncode == 2 and pr_m.stderr.startswith("ERROR:"))
            nested = Path(td) / "bad_4.json"
            with self.assertRaises(ke11.CpuVecPlannerError):
                ke11._load_spec_json(str(nested))
            oversized = Path(td) / "oversized.json"
            oversized.write_bytes(b" " * (ke11._MAX_SPEC_BYTES + 1))
            with self.assertRaises(ke11.CpuVecPlannerError):
                ke11._load_spec_json(str(oversized))

        plan = ke11.plan_cpu_backend({"topology": ARM_SERVER_TOPO, "op": "mul_mat_vec", "workload": "moe_offload"})
        self.assertEqual((plan["schema"], len(plan["quant_plans"]), plan["coverage_gap_count"], plan["threadpool_plan"]["numa_policy"]),
                         (ke11.SCHEMA, len(ke11.SUPPORTED_QUANTS), len(ke11.SUPPORTED_QUANTS), "distribute"))


if __name__ == "__main__":
    unittest.main()
