"""Local CPU-only unit tests for `tools/sandrune/verify_spirv`."""

from __future__ import annotations

import io, json, subprocess, tarfile, unittest

from tools.sandrune.verify_spirv import cli, remote
from tools.sandrune.verify_spirv.compiler import REPO_ROOT, compile_glsl_source, compile_shaders, disassemble_spv
from tools.sandrune.verify_spirv.mutations import compile_mutated_shaders
from tools.sandrune.verify_spirv.spv_parser import count_spirv_alu_stats, parse_spirv_bytes


class SpvParserAndCompilerTests(unittest.TestCase):
    def test_compile_subset_and_parse_agx_warptile(self) -> None:
        subset = compile_shaders(names=["mul_mat_vec_q8_0_f32_sg", "mul_mm_quant_f16_cm1_f16acc", "mul_mm_q1_0_pc"], workers=3)
        self.assertEqual(len(subset), 3)
        for name, cs in subset.items():
            self.assertTrue(cs.validated, msg=f"{name} failed spirv-val")
            self.assertGreater(len(cs.spv_bytes), 100)
            self.assertGreater(count_spirv_alu_stats(cs.module)["total_exec_ops"], 10)
        # AGX 128x128 BK=64 WM=32 WN=32 f16acc -> exact 32768B workgroup memory
        spec_agx_l = {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 0, 12: 8, 13: 0, 14: 0, 15: 0}
        total_b, breakdown = subset["mul_mm_quant_f16_cm1_f16acc"].module.workgroup_memory_bytes(spec_agx_l)
        self.assertEqual(total_b, 32768, msg=f"Unexpected AGX l_warptile shmem: {breakdown}")
        self.assertIn("OpEntryPoint GLCompute", disassemble_spv(subset["mul_mat_vec_q8_0_f32_sg"].spv_bytes))

    def test_compile_invalid_glsl_fails_cleanly(self) -> None:
        with self.assertRaises(RuntimeError):
            compile_glsl_source("#version 450\nvoid main() { syntax error here; }\n", name="bad_glsl")

    def test_count_alu_stats_synthetic_bytes(self) -> None:
        src = "#version 450\nlayout(local_size_x = 1) in;\nlayout(binding = 0) buffer Out { uint v[]; };\nvoid main() { v[0] = (v[0] & 0xFFu) + 1u; }\n"
        stats = count_spirv_alu_stats(parse_spirv_bytes(compile_glsl_source(src, name="tiny_alu_test", optimize=True).spv_bytes))
        self.assertGreaterEqual(stats["bitwise"], 1)
        self.assertEqual(stats["i2f_f2i"], 0)


class RemotePolicyTests(unittest.TestCase):
    def test_rejects_banned_and_unsafe_hosts(self) -> None:
        for bad in ("blocked-host", "BLOCKED-HOST", "user@blocked-host", "blocked-host.local", "foo@blocked-host.example", "", "x;rm -rf /", "host\nid"):
            with self.subTest(bad=bad), self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                remote.validate_remote_host(bad)
        self.assertEqual(remote.validate_remote_host(" gpu-worker.example "), "gpu-worker.example")
        self.assertEqual(remote.validate_remote_host("user@workstation.lan"), "user@workstation.lan")

    def test_cap_workers(self) -> None:
        for raw, expected in ((None, 4), (0, 1), (-3, 1), (2, 2), (16, 4)):
            with self.subTest(raw=raw):
                self.assertEqual(remote.cap_workers(raw), expected)

    def test_parse_uptime_load1(self) -> None:
        for sample, expected in ((" 23:47:50 up 24 days, 16:41,  5 users,  load average: 1.73, 3.34, 4.08", 1.73), ("12:00PM  up 1 day, load averages: 0.42 0.55 0.61", 0.42)):
            with self.subTest(expected=expected):
                self.assertAlmostEqual(remote.parse_uptime_load1(sample), expected)

    def test_build_remote_tar_bytes_contains_package_and_spv(self) -> None:
        tar_raw = remote.build_remote_tar_bytes(mode="verify", payload={"x": 1}, spv_files={"demo": b"SPV\x00"}, include_ggml_cpp=False, repo_root=REPO_ROOT)
        with tarfile.open(fileobj=io.BytesIO(tar_raw), mode="r:gz") as tf:
            names = tf.getnames()
            for expected in ("remote_request.json", "spv_bundle/demo.spv", "tools/sandrune/verify_spirv/verifiers.py"):
                self.assertIn(expected, names)
            self.assertEqual(json.loads(tf.extractfile("remote_request.json").read().decode("utf-8"))["mode"], "verify")


class MutationsAndCliTests(unittest.TestCase):
    def test_all_mutated_shaders_compile_and_pass_spirv_val(self) -> None:
        muts = compile_mutated_shaders(workers=4)
        expected = {"mut_q4_k_hi_nibble_scale", "mut_q4_k_hi_nibble_nan", "mut_q8_0_sign_xor", "mut_mul_mm_missing_bn_guard", "mut_mul_mm_iq4_xs_bk64", "mut_q1_0_pc_sign_flip", "mut_q1_0_pc_subgroup_nonportable"}
        self.assertEqual(set(muts.keys()), expected)
        for name, cs in muts.items():
            self.assertTrue(cs.validated, msg=f"{name} failed spirv-val")
            self.assertGreater(len(cs.spv_bytes), 100)

    def test_cli_rejects_banned_host(self) -> None:
        self.assertEqual(cli.main(["verify", "--remote", "blocked-host"]), 2)

    def test_cli_subprocess_help_and_banned_host_exit(self) -> None:
        proc = subprocess.run(["python3", "-m", "tools.sandrune.verify_spirv", "self-test", "--remote", "blocked-host"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("blocked-host", proc.stderr)

    def test_v07_dogfood_specs_import_without_z3_and_are_well_formed(self) -> None:
        from tools.sandrune.verify_spirv.dogfood_v07 import V07_DOGFOOD_SHADERS

        self.assertEqual(len(V07_DOGFOOD_SHADERS), 29)
        for key, spec in V07_DOGFOOD_SHADERS.items():
            self.assertEqual(key, spec.name)
            self.assertTrue(spec.source.endswith(".comp"), msg=f"{key} source={spec.source}")
            self.assertIsInstance(spec.pc_fields, tuple)
            self.assertGreater(len(spec.pc_fields), 0)
            for fname in spec.pc_fields:
                self.assertIsInstance(fname, str)
                self.assertGreater(len(fname), 0)

    def test_cli_dogfood_v07_parser(self) -> None:
        args = cli.build_parser().parse_args(["dogfood-v07", "--shader-dir", "/tmp/foo", "--remote", "gpu-worker.example", "--workers", "4", "--json"])
        self.assertEqual((args.command, args.shader_dir, args.remote, args.workers, args.json), ("dogfood-v07", "/tmp/foo", "gpu-worker.example", 4, True))


if __name__ == "__main__":
    unittest.main()
