#!/usr/bin/env python3
"""Wave 2 Lane 2B tests: live ISA probing (KE-11, TP-10) and QT-07 -> KE-05 seeding."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from tools.sandrune import arm_simd_planner as tp10, cpu_vec_planner as ke11
from tools.sandrune.evolve import autotune_db as ke05, vendor_matrix_profiles as qt07

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMIT_SHA, STAMP = "2ca91fe000000000000000000000000000000000", "2026-12-20T23:10:00Z"

EPYC_9354P_CPUINFO = (
    "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 9354P 32-Core Processor\n"
    "physical id\t: 0\ncore id\t\t: 0\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep avx avx2 fma f16c bmi2 avx512f avx512dq avx512bw avx512vl avx512_vnni avx512_bf16\n"
    "processor\t: 1\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 9354P 32-Core Processor\n"
    "physical id\t: 0\ncore id\t\t: 1\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep avx avx2 fma f16c bmi2 avx512f avx512dq avx512bw avx512vl avx512_vnni avx512_bf16\n"
)
JETSON_ORIN_CPUINFO = (
    "processor\t: 0\nBogoMIPS\t: 62.50\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp i8mm bf16\n"
    "Hardware\t: NVIDIA Orin Cortex-A78AE\nprocessor\t: 1\nBogoMIPS\t: 62.50\n"
    "Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp i8mm bf16\nHardware\t: NVIDIA Orin Cortex-A78AE\n"
)


def _fake_runner(outputs: list[tuple[int, str, str]]):
    idx = {"i": 0}

    def _run(cmd, **kwargs):
        i = idx["i"]
        idx["i"] += 1
        rc, out, err = outputs[min(i, len(outputs) - 1)]
        return SimpleNamespace(returncode=rc, stdout=out, stderr=err)

    return _run


def _darwin_sysctl_bool(key: str) -> bool:
    p = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=False)
    return p.returncode == 0 and p.stdout.strip() == "1"


class TestLiveMacOSAppleM4ISA(unittest.TestCase):
    @unittest.skipUnless(platform.system() == "Darwin", "requires macOS sysctl")
    def test_live_macos_sysctl_ke11_and_tp10(self) -> None:
        has_i8mm, has_bf16 = _darwin_sysctl_bool("hw.optional.arm.FEAT_I8MM"), _darwin_sysctl_bool("hw.optional.arm.FEAT_BF16")
        info = ke11.detect_host_isa()
        self.assertEqual((info["source"], info["arch"]), ("macos_sysctl", "arm64"))
        self.assertIn("dotprod", info["features"])
        self.assertIn("neon", info["features"])
        self.assertIn("fp16", info["extended_features"])
        (self.assertIn if has_i8mm else self.assertNotIn)("i8mm", info["features"])
        (self.assertIn if has_bf16 else self.assertNotIn)("bf16", info["extended_features"])
        if "Apple M4" in info.get("brand", ""):
            self.assertIn("sme", info["features"])
            self.assertIn("sme2", info["extended_features"])
            self.assertEqual(info["sme_svl_bits"], 512)
            self.assertGreaterEqual(info["p_cores"], 4)
            # Virtualized macOS VMs (kern.hv_vmm_present=1) expose uniform vCPUs with e_cores=0.
            if not _darwin_sysctl_bool("kern.hv_vmm_present"):
                self.assertGreaterEqual(info["e_cores"], 4)

        prof = tp10.detect_host_cpu_profile()
        self.assertEqual(prof.arch, "aarch64")
        for f in ("dotprod", "fp16", "neon"):
            self.assertIn(f, prof.features)
        (self.assertIn if has_i8mm else self.assertNotIn)("i8mm", prof.features)
        if "Apple M4" in prof.name:
            self.assertTrue({"sme", "sme2"} <= set(prof.features))
            self.assertEqual(prof.sme_svl_bits, 512)

        for mod_name, sub, getter in (("tools.sandrune.cpu_vec_planner", ["--probe-host"], lambda d: d["features"]),
                                      ("tools.sandrune.arm_simd_planner", ["probe"], lambda d: d["profile"]["features"])):
            p = subprocess.run([sys.executable, "-m", mod_name, *sub, "--json"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(p.returncode, 0, p.stderr)
            feats = getter(json.loads(p.stdout))
            self.assertIn("dotprod", feats)
            (self.assertIn if has_i8mm else self.assertNotIn)("i8mm", feats)

    def test_m4_probe_bin_detects_missing_i8mm_and_sme(self) -> None:
        m4_sysctl = (
            "machdep.cpu.brand_string: Apple M4\nhw.optional.arm64: 1\nhw.optional.arm.AdvSIMD: 1\n"
            "hw.optional.arm.FEAT_FP16: 1\nhw.optional.arm.FEAT_DotProd: 1\nhw.optional.arm.FEAT_I8MM: 1\n"
            "hw.optional.arm.FEAT_SME: 1\nhw.optional.arm.FEAT_SME2: 1\nhw.optional.arm.sme_max_svl_b: 64\nhw.ncpu: 10\n"
        )
        banner = "CPU : NEON = 1 | FP16_VA = 1 | DOTPROD = 1 | MATMUL_INT8 = 0 | SME = 0\n"
        for idx, mod in enumerate((ke11, tp10)):
            rec = mod.probe_live_cpu_isa("/fake/llama-bench", sysctl_text=m4_sysctl, runner=_fake_runner([(0, banner, "")]))
            self.assertEqual(rec["status"], "GAP")
            self.assertTrue({"i8mm", "sme"} <= set(rec["missing_compiled_features"]))
            if idx == 0:
                self.assertEqual(len(rec["receipt_sha256"]), 64)


class TestLinuxCpuinfoFixturesAndGaps(unittest.TestCase):
    def test_epyc_9354p_and_jetson_orin_detection_and_gap(self) -> None:
        epyc = ke11.parse_linux_cpuinfo_isa(EPYC_9354P_CPUINFO)
        self.assertEqual((epyc["arch"], epyc["p_cores"]), ("x86_64", 2))
        self.assertTrue({"avx2", "avx512", "avx512_vnni"} <= set(epyc["features"]))
        self.assertTrue({"avx512f", "avx512_bf16"} <= set(epyc["extended_features"]))
        rec_gap = ke11.probe_live_cpu_isa("/fake/llama-bench", cpuinfo_text=EPYC_9354P_CPUINFO,
                                          runner=_fake_runner([(0, "CPU : AVX2 = 1 | AVX512 = 0 | AVX512_VNNI = 0 | AVX512_BF16 = 0\n", "")]))
        self.assertEqual(rec_gap["status"], "GAP")
        for flag in ("avx512", "avx512f", "avx512_vnni", "avx512_bf16"):
            self.assertIn(flag, rec_gap["missing_compiled_features"])
        for cmk in ("-DGGML_AVX512=ON", "-DGGML_AVX512_VNNI=ON", "-DGGML_AVX512_BF16=ON"):
            self.assertIn(cmk, rec_gap["recommended_cmake_flags"])
        rec_ok = ke11.probe_live_cpu_isa("/fake/llama-bench", cpuinfo_text=EPYC_9354P_CPUINFO,
                                         runner=_fake_runner([(0, "CPU : AVX2 = 1 | AVX512 = 1 | AVX512F = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1\n", "")]))
        self.assertEqual((rec_ok["status"], rec_ok["missing_compiled_features"]), ("PASS", []))
        tp_ext = tp10.detect_extended_features_from_cpuinfo(EPYC_9354P_CPUINFO)
        self.assertEqual(tp_ext["arch"], "x86_64")
        self.assertTrue({"avx512f", "avx512_vnni", "avx512_bf16"} <= set(tp_ext["extended_features"]))

        orin = ke11.parse_linux_cpuinfo_isa(JETSON_ORIN_CPUINFO)
        self.assertEqual((orin["arch"], set(orin["features"])), ("arm64", {"neon", "dotprod", "i8mm"}))
        self.assertTrue({"fp16", "bf16"} <= set(orin["extended_features"]))
        ogap = ke11.probe_live_cpu_isa("/fake/test-backend-ops", cpuinfo_text=JETSON_ORIN_CPUINFO,
                                       runner=_fake_runner([(0, "", "CPU : NEON = 1 | FP16_VA = 1 | DOTPROD = 1 | MATMUL_INT8 = 0 | BF16 = 1\n")]))
        self.assertEqual((ogap["status"], ogap["missing_compiled_features"]), ("GAP", ["i8mm"]))
        self.assertIn("-DGGML_CPU_KLEIDIAI=ON", ogap["recommended_cmake_flags"])
        tp_prof = tp10.detect_host_cpu_profile(cpuinfo_text=JETSON_ORIN_CPUINFO)
        self.assertEqual(tp_prof.arch, "aarch64")
        self.assertTrue({"dotprod", "i8mm"} <= set(tp_prof.features))
        self.assertNotIn("sme", tp_prof.features)
        tok = tp10.probe_live_cpu_isa("/fake/llama-bench", cpuinfo_text=JETSON_ORIN_CPUINFO,
                                      runner=_fake_runner([(0, "CPU : NEON = 1 | FP16_VA = 1 | DOTPROD = 1 | MATMUL_INT8 = 1 | BF16 = 1\n", "")]))
        self.assertEqual((tok["status"], tok["missing_extended_features"]), ("PASS", []))


class TestVendorMatrixProfilesToAutotuneDB(unittest.TestCase):
    def test_emit_agx_and_target_profiles(self) -> None:
        cands = qt07.emit_autotune_seed_entries("agx_0x6f", op="mul_mm_cm1", quant="q4_K")
        self.assertGreaterEqual(len(cands), 4)
        s_ent = next(c for c in cands if c["config"]["pipeline_name"] == "mul_mat_id_s_128x16_bk32")
        self.assertEqual((s_ent["config"]["tile_bm"], s_ent["config"]["tile_bn"], s_ent["config"]["tile_bk"], s_ent["config"]["n_warps"]), (128, 16, 32, 8))
        self.assertEqual(s_ent["config"]["env_overrides"]["GGML_VK_AGX_ID_S_128X16"], "1")
        for c in cands:
            self.assertEqual((c["schema"], c["status"], set(c["key"].keys())), (ke05.AUTOTUNE_DB_SCHEMA, "CANDIDATE_UNVERIFIED", set(ke05.KEY_FIELDS)))
            self.assertNotEqual(c["verdict"], "WIN")
        for c in qt07.emit_autotune_seed_entries("apple_agx_m1", op="mul_mm_cm1", quant="bf16"):
            self.assertFalse(c["config"]["tile_bm"] == 128 and c["config"]["tile_bn"] == 128)
        for pid, quant in (("amd_rdna2", "f16"), ("amd_rdna3", "f16"), ("amd_rdna4", "fp8_e4m3"),
                           ("nvidia_turing", "q4_K"), ("nvidia_ada", "fp8_e4m3"), ("nvidia_blackwell", "mxfp4"), ("intel_xe2", "f16")):
            with self.subTest(profile=pid, quant=quant):
                rows = qt07.emit_autotune_seed_entries(pid, quant=quant, max_candidates=2)
                self.assertGreaterEqual(len(rows), 1)
                for c in rows:
                    self.assertEqual((c["status"], c["verdict"]), ("CANDIDATE_UNVERIFIED", "INCONCLUSIVE"))
                    self.assertTrue({"tile_bm", "tile_bn", "tile_bk", "n_warps", "split_k", "pipeline_name", "env_overrides"} <= set(c["config"]))
        with self.assertRaises(qt07.VendorMatrixProfileError):
            qt07.emit_autotune_seed_entries("amd_rdna3", quant="fp8_e4m3")

    def test_autotune_db_rejects_unverified_and_abba_seed_promotes_winners(self) -> None:
        cand = qt07.emit_autotune_seed_entries("nvidia_ada", quant="f16", max_candidates=1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            db = ke05.ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            with self.assertRaises(ke05.AutotuneDBError):
                db.record_seed_candidate(cand, baseline_us=100.0, candidate_us=80.0, verdict=cand["verdict"], receipt_sha256="b" * 64, commit=COMMIT_SHA, recorded_at=STAMP)
            self.assertEqual(len(db), 0)

        cands = qt07.emit_autotune_seed_entries("agx_0x6f", op="mul_mm_id", quant="q4_K", max_candidates=3)
        outputs = [(0, f"    10 runs -  {us:7.2f} us/run - 1.0 TFLOPS\n", "") for us in
                   (1000, 850, 848, 1002, 1000, 1120, 1118, 1001, 1000, 990, 1100, 1200)]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "autotune_seed.json"
            summary = qt07.run_abba_seed(cands, bench_bin="/fake/test-backend-ops", db_path=db_path, commit=COMMIT_SHA, recorded_at=STAMP, runner=_fake_runner(outputs))
            self.assertEqual((summary["promoted_count"], summary["rejected_count"], [r["verdict"] for r in summary["results"]]), (1, 2, ["WIN", "LOSS", "NOISE"]))
            reloaded = ke05.ShapeSpecializedAutotuneDB(db_path)
            hit = reloaded.lookup(cands[0]["key"])
            self.assertEqual((len(reloaded), hit["status"], hit["entry"]["verdict"]), (1, "hit", "WIN"))
            self.assertEqual((hit["entry"]["config"]["tile_bm"], hit["entry"]["config"]["tile_bn"]), (128, 16))
            self.assertEqual(reloaded.export_env_overrides(cands[0]["key"]), {"GGML_VK_AGX_ID_S_128X16": "1"})
            raw = json.loads(db_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema"], "sandrune.autotune_db_ke05.v1")
            for ent in raw["entries"].values():
                self.assertEqual(ent["verdict"], "WIN")
                self.assertLess(ent["candidate_us"], ent["baseline_us"])

    def test_run_abba_seed_llama_bench_jsonl_and_cli(self) -> None:
        cand = qt07.emit_autotune_seed_entries("nvidia_ada", quant="q4_K", max_candidates=1)[0]
        outputs = [(0, json.dumps({"avg_ns": ns, "avg_ts": ts}) + "\n", "") for ns, ts in
                   ((5e6, 200.0), (4e6, 250.0), (4.05e6, 246.9), (5.02e6, 199.2))]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "lb_db.json"
            summary = qt07.run_abba_seed([cand], bench_bin="/fake/llama-bench", db_path=db_path, commit=COMMIT_SHA, model_path="/fake/model.gguf", recorded_at=STAMP, runner=_fake_runner(outputs))
            self.assertEqual((summary["mode"], summary["promoted_count"]), ("llama-bench", 1))
            hit = ke05.ShapeSpecializedAutotuneDB(db_path).lookup(cand["key"])
            self.assertEqual(hit["status"], "hit")
            self.assertAlmostEqual(hit["entry"]["baseline_us"], 5010.0)
            self.assertAlmostEqual(hit["entry"]["candidate_us"], 4025.0)
            self.assertIsNotNone(hit["entry"]["candidate_t_s"])
        proc = subprocess.run([sys.executable, "-m", "tools.sandrune.evolve.vendor_matrix_profiles", "seed", "--profile", "agx_0x6f", "--op", "mul_mm_id", "--quant", "q4_K", "--json"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        c0 = payload["candidates"][0]
        self.assertEqual((payload["schema"], c0["config"]["tile_bm"], c0["config"]["tile_bn"], c0["verdict"]), ("sandrune.autotune_db_ke05.v1", 128, 16, "INCONCLUSIVE"))


if __name__ == "__main__":
    unittest.main()
