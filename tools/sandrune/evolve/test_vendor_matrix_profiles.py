"""Unit tests for QT-07 vendor matrix-core device profiles and tile genomes."""
from __future__ import annotations

import json, os, tempfile, unittest
from pathlib import Path

from tools.sandrune.evolve import device_profiles as dp, vendor_matrix_profiles as vmp
from tools.sandrune.evolve._test_helpers import assert_all_in, assert_all_raise, run_py_mod


def _run_cli(*args: str):
    return run_py_mod("tools.sandrune.evolve.vendor_matrix_profiles", *args)


def _valid_ada(**ov) -> dict:
    return {
        "profile_id": "nvidia_ada", "quant": "fp8_e4m3", "bm": 128, "bn": 128, "bk": 64, "wm": 64, "wn": 32,
        "mma_m": 16, "mma_n": 16, "mma_k": 16, "n_warps": 8, "num_stages": 2, "stage_bytes": 16384,
        "elem_bytes": 1.0, "acc_dtype": "f32", **ov,
    }


class TestVendorMatrixProfiles(unittest.TestCase):
    def test_schema_and_all_five_profiles_registered(self):
        exp = ["amd_rdna3", "amd_rdna4", "intel_xe2", "nvidia_ada", "nvidia_blackwell"]
        self.assertEqual((vmp.SCHEMA, vmp.list_vendor_matrix_profiles(), sorted(vmp.VENDOR_MATRIX_PROFILES)),
                         ("sandrune.vendor_matrix_profiles_qt07.v1", exp, exp))

    def test_all_five_vendor_profile_specs(self):
        s16, s8 = [(16, 16, 16)], [(8, 16, 16), (16, 16, 16)]
        specs = [
            ("nvidia_ada", "nvidia", "sm_89", (), "VK_KHR_cooperative_matrix", 32, 100 << 10, (True, True, False, False),
             {"f16": s16, "bf16": s16, "fp8": s16, "int8": [(16, 16, 32)]}),
            ("nvidia_blackwell", "nvidia", None, ("sm_100", "sm_120"), "VK_NV_cooperative_matrix2", 32, 228 << 10, (True, None, True, True), {}),
            ("amd_rdna3", "amd", "gfx11", (), "VK_KHR_cooperative_matrix", 32, 64 << 10, (False, None, False, None), {"f16": s16, "bf16": s16, "int8": s16}),
            ("amd_rdna4", "amd", "gfx12", (), "VK_KHR_cooperative_matrix", 32, 64 << 10, (True, True, False, False), {"f16": s16, "bf16": s16, "fp8": s16, "int8": s16}),
            ("intel_xe2", "intel", None, ("BMG", "LNL"), "VK_KHR_cooperative_matrix", 16, 128 << 10, (False, None, False, None), {"f16": s8, "bf16": s8, "int8": s8}),
        ]
        for pid, vend, arch, arches, ext, warp, shm, flags, shapes in specs:
            with self.subTest(profile=pid):
                p = vmp.get_vendor_matrix_profile(pid)
                self.assertEqual((p.vendor, p.coopmat_extension, p.warp_size, p.max_shmem_bytes), (vend, ext, warp, shm))
                if arch:
                    self.assertEqual(p.arch, arch)
                assert_all_in(self, p.supported_arches, arches)
                for attr, exp in zip(("supports_fp8", "supports_fp8_e4m3", "supports_fp4", "supports_mxfp4"), flags):
                    if exp is not None:
                        self.assertIs(getattr(p, attr), exp)
                for q, exp_s in shapes.items():
                    self.assertEqual([s.as_tuple() for s in p.mma_shapes_for_quant(q)], exp_s)
        bw = vmp.get_vendor_matrix_profile("nvidia_blackwell")
        self.assertTrue(all(bw.supports_quant(q)[0] for q in ("fp8", "fp4", "mxfp4", "f16", "bf16")))
        r3, base = vmp.get_vendor_matrix_profile("amd_rdna3"), dp.DEVICE_PROFILES["amd_rdna3"]
        self.assertEqual((r3.regs_per_sm, r3.max_regs_per_thread, r3.sm_count), (base.regs_per_sm, base.max_regs_per_thread, base.sm_count))

    def test_to_device_profile_matches_identity(self):
        for pid in vmp.list_vendor_matrix_profiles():
            vp = vmp.get_vendor_matrix_profile(pid)
            d = vp.to_device_profile()
            self.assertIsInstance(d, dp.DeviceProfile)
            self.assertEqual((d.identity_tuple(), d.max_shmem_bytes, d.warp_size, d.coopmat_support),
                             (vp.identity_tuple(), vp.max_shmem_bytes, vp.warp_size, True))

    def test_tile_divisibility_shmem_regs_and_warps(self):
        for patch, needle in (
            ({"bm": 120, "wm": 60}, "bm (120) not divisible by mma_m"), ({"bn": 120, "wn": 30}, "bn (120) not divisible by mma_n"),
            ({"bk": 24}, "bk (24) not divisible by mma_k"), ({"n_warps": 4}, "warp grid"),
            ({"wm": 48, "wn": 32}, "not divisible by warp tile"),
            ({"bm": 64, "bn": 64, "wm": 64, "wn": 64, "n_warps": 1}, "n_warps"),
            ({"bm": 256, "bn": 128, "wm": 32, "wn": 32, "n_warps": 32, "stage_bytes": 0}, "n_warps"),
        ):
            with self.subTest(patch=patch):
                r = vmp.validate_tile_genome("nvidia_ada", _valid_ada(**patch))
                self.assertTrue(not r.valid and any(needle in x for x in r.reasons), r.reasons)

        ada = vmp.get_vendor_matrix_profile("nvidia_ada")
        ex = ada.max_shmem_bytes - 16384
        ok = vmp.validate_tile_genome(ada, _valid_ada(stage_bytes=ex))
        self.assertEqual((ok.valid, ok.shmem_bytes), (True, ada.max_shmem_bytes))
        over = vmp.validate_tile_genome(ada, _valid_ada(stage_bytes=ex + 1))
        self.assertTrue(not over.valid and any("shmem_bytes" in x for x in over.reasons))
        self.assertFalse(vmp.validate_tile_genome(ada, _valid_ada(stage_bytes=0), max_shmem_bytes=16383).valid)
        with self.assertRaises(vmp.VendorMatrixProfileError):
            vmp.validate_tile_genome(ada, _valid_ada(), max_shmem_bytes=ada.max_shmem_bytes + 1)

        huge = _valid_ada(profile_id="amd_rdna3", quant="f16", bm=256, bn=128, bk=32, wm=128, wn=128, n_warps=2, num_stages=1, stage_bytes=0, elem_bytes=2.0)
        rh = vmp.validate_tile_genome("amd_rdna3", huge)
        self.assertTrue(not rh.valid and any("regs/thread" in x for x in rh.reasons))
        self.assertLess(vmp.estimate_regs_per_thread(vmp.TileGenome.from_dict(_valid_ada(acc_dtype="f16")), 32),
                        vmp.estimate_regs_per_thread(vmp.TileGenome.from_dict(_valid_ada(acc_dtype="f32")), 32))

    def test_fp8_fp4_and_falsified_profile_gating(self):
        for pid in ("nvidia_ada", "nvidia_blackwell", "amd_rdna4"):
            cs = vmp.generate_valid_tile_genomes(pid, "fp8_e4m3", limit=5)
            self.assertTrue(len(cs) > 0 and all(vmp.validate_tile_genome(pid, c.genome).valid for c in cs))
        for pid in ("amd_rdna3", "intel_xe2"):
            with self.assertRaises(vmp.VendorMatrixProfileError):
                vmp.generate_valid_tile_genomes(pid, "fp8")
            r = vmp.validate_tile_genome(pid, _valid_ada(profile_id=pid, quant="fp8_e4m3", stage_bytes=0))
            self.assertTrue(not r.valid and any("FP8" in x for x in r.reasons))

        for q in ("fp4", "mxfp4", "nvfp4"):
            cs = vmp.generate_valid_tile_genomes("nvidia_blackwell", q, limit=5)
            self.assertTrue(len(cs) > 0 and all(c.genome.elem_bytes == 0.5 and vmp.validate_tile_genome("nvidia_blackwell", c.genome).valid for c in cs))
        for pid in ("nvidia_ada", "amd_rdna3", "amd_rdna4", "intel_xe2"):
            for q in ("fp4", "mxfp4"):
                with self.subTest(profile=pid, quant=q):
                    with self.assertRaises(vmp.VendorMatrixProfileError):
                        vmp.generate_valid_tile_genomes(pid, q)
                    r = vmp.validate_tile_genome(pid, _valid_ada(profile_id=pid, quant=q, elem_bytes=0.5, mma_k=32 if pid == "nvidia_ada" else 16, stage_bytes=0))
                    self.assertTrue(not r.valid and any("FP4" in x for x in r.reasons))

        for fid in sorted(vmp.FALSIFIED_NON_COOPMAT_PROFILES):
            with self.subTest(falsified=fid):
                with self.assertRaises(vmp.VendorMatrixProfileError):
                    vmp.get_vendor_matrix_profile(fid)
                with self.assertRaises(vmp.VendorMatrixProfileError):
                    vmp.generate_valid_tile_genomes(fid, "f16")
                r = vmp.validate_tile_genome(fid, _valid_ada(profile_id=fid, quant="f16", elem_bytes=2.0))
                self.assertTrue(not r.valid and any("Falsified regime" in x for x in r.reasons))
        for dev_id in ("amd_rdna2", "intel_uhd_gen9", "cpu_avx2_neon"):
            r = vmp.validate_tile_genome(dp.DEVICE_PROFILES[dev_id], _valid_ada(profile_id=dev_id, quant="f16", elem_bytes=2.0))
            self.assertTrue(not r.valid and any("Falsified regime" in x for x in r.reasons))

        agx = dp.DEVICE_PROFILES["apple_agx_m1"]
        bf16 = _valid_ada(profile_id="apple_agx_m1", quant="bf16", bm=128, bn=128, bk=32, wm=32, wn=32,
                          mma_m=8, mma_n=8, mma_k=8, n_warps=16, num_stages=1, stage_bytes=0, elem_bytes=2.0, acc_dtype="f16")
        for g_d, needle in ((bf16, "AGX falsified"), (dict(bf16, quant="f16", bm=64, bn=64, n_warps=4, mma_m=16, mma_n=16, mma_k=16), "16x16x16")):
            r = vmp.validate_tile_genome(agx, g_d)
            self.assertTrue(not r.valid and any(needle in x for x in r.reasons))

    def test_dequant_f16_quants_ranking_roundtrip_and_edge_cases(self):
        cs = vmp.generate_valid_tile_genomes("amd_rdna3", "q4_K", limit=5)
        self.assertTrue(len(cs) > 0 and all(c.genome.elem_bytes == 2.0 for c in cs))
        top_q = cs[0].genome
        self.assertGreater(vmp.compute_operational_intensity(top_q),
                           vmp.compute_operational_intensity(vmp.TileGenome.from_dict(dict(top_q.canonical_dict(), quant="f16"))))
        with self.assertRaises(vmp.VendorMatrixProfileError):
            vmp.TileGenome.from_dict(_valid_ada(quant="q4_K", elem_bytes=0.5))

        f1, f2 = vmp.generate_valid_tile_genomes("nvidia_blackwell", "mxfp4", limit=25), vmp.generate_valid_tile_genomes("nvidia_blackwell", "mxfp4", limit=25)
        self.assertEqual((len(f1), [c.genome.genome_id() for c in f1], [c.rank for c in f1], [c.score for c in f1]),
                         (25, [c.genome.genome_id() for c in f2], list(range(1, 26)), sorted((c.score for c in f1), reverse=True)))
        self.assertTrue(all(c.shmem_bytes <= c.shmem_limit and c.occupancy > 0 and c.operational_intensity > 0 for c in f1))

        all_a = vmp.generate_valid_tile_genomes("nvidia_ada", "f16")
        sm = [c for c in all_a if c.genome.bm <= 32 and c.genome.bn <= 32]
        self.assertTrue(len(sm) > 0 and all_a[0].genome.bm > 32 and all_a[0].genome.bn > 32
                        and all_a[0].score > sm[0].score and all_a[0].operational_intensity > sm[0].operational_intensity)

        g1 = vmp.TileGenome.from_dict(_valid_ada())
        self.assertEqual((g1.genome_id(), g1.to_dict()["shmem_bytes"]), (vmp.TileGenome.from_dict(g1.canonical_dict()).genome_id(), 32768))
        miss = {k: v for k, v in _valid_ada().items() if k != "bk"}
        assert_all_raise(self, vmp.VendorMatrixProfileError, vmp.TileGenome.from_dict, (dict(_valid_ada(), bogus=1), miss))

        assert_all_raise(self, vmp.VendorMatrixProfileError, lambda x: vmp.TileGenome.from_dict(_valid_ada(bm=x)),
                         (True, False, float("nan"), float("inf"), float("-inf"), 10**400, 0, -16, 16.5, "128"))
        assert_all_raise(self, vmp.VendorMatrixProfileError, lambda x: vmp.TileGenome.from_dict(_valid_ada(elem_bytes=x)),
                         (True, False, float("nan"), float("inf"), float("-inf"), 10**400, -1.0, 0.0, 3.0))
        assert_all_raise(self, vmp.VendorMatrixProfileError, lambda x: vmp.generate_valid_tile_genomes("nvidia_ada", "f16", max_shmem_bytes=x),
                         (True, False, 0, -1, 10**400))
        bad_s = ("", "  ", "nvidia_ada\n", "nvidia\x00ada", "amd_rdna3\t", "intel_xe2\x7f", " nvidia_ada")
        assert_all_raise(self, vmp.VendorMatrixProfileError, vmp.get_vendor_matrix_profile, bad_s)
        assert_all_raise(self, vmp.VendorMatrixProfileError, lambda s: vmp.generate_valid_tile_genomes(s, "f16"), bad_s)
        assert_all_raise(self, vmp.VendorMatrixProfileError, lambda q: vmp.generate_valid_tile_genomes("nvidia_ada", q),
                         ("", "fp8\n", "fp2", "f32", "q1_0", "f16\x00", 123))

    def test_cli_list_generate_validate_and_symlink_rejection(self):
        pr = _run_cli("list", "--json", "--include-falsified")
        d = json.loads(pr.stdout)
        self.assertEqual((pr.returncode, d["schema"], d["count"], [p["name"] for p in d["profiles"]]),
                         (0, vmp.SCHEMA, 5, ["amd_rdna3", "amd_rdna4", "intel_xe2", "nvidia_ada", "nvidia_blackwell"]))
        assert_all_in(self, d["falsified_non_coopmat"], ("amd_rdna2", "intel_uhd_gen9"))

        ok_g = _run_cli("generate", "--profile", "nvidia_blackwell", "--quant", "mxfp4", "--limit", "3", "--json")
        pg = json.loads(ok_g.stdout)
        self.assertEqual((ok_g.returncode, pg["schema"], pg["count"], pg["candidates"][0]["rank"]), (0, vmp.SCHEMA, 3, 1))
        for args, needle in (
            (("generate", "--profile", "amd_rdna3", "--quant", "fp8", "--json"), "FP8"),
            (("generate", "--profile", "amd_rdna2", "--quant", "f16", "--json"), "Falsified regime"),
            (("generate", "--profile", "nvidia_ada", "--quant", "f16", "--max-shmem-bytes", "1" + "0" * 400), "ERROR:"),
        ):
            r = _run_cli(*args)
            self.assertTrue(r.returncode == 2 and needle in r.stderr)

        vj = json.dumps(_valid_ada())
        ok_v = _run_cli("validate", "--profile", "nvidia_ada", "--genome", vj, "--json")
        self.assertEqual((ok_v.returncode, json.loads(ok_v.stdout)["valid"], json.loads(ok_v.stdout)["shmem_bytes"]), (0, True, 32768))
        inv = _run_cli("validate", "--profile", "intel_xe2", "--genome", json.dumps(_valid_ada(profile_id="intel_xe2", quant="fp8")), "--json")
        self.assertTrue(inv.returncode == 2 and not json.loads(inv.stdout)["valid"] and "FP8" in inv.stderr)

        for poisoned in (
            vj.replace('"elem_bytes": 1.0', '"elem_bytes": NaN'), vj.replace('"elem_bytes": 1.0', '"elem_bytes": Infinity'),
            vj.replace('"bm": 128', '"bm": 1e500'), vj.replace('"bm": 128', '"bm": 1' + "0" * 400),
            vj.replace('"bm": 128', '"bm": true'), '{"bm": 64, "bm": 128}', '{"profile_id": "nvidia_ada\\n", "quant": "f16"}',
        ):
            r = _run_cli("validate", "--profile", "nvidia_ada", "--genome", poisoned, "--json")
            self.assertTrue(r.returncode == 2 and "ERROR:" in r.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            p, lnk = Path(tmp) / "genome.json", Path(tmp) / "link.json"
            p.write_text(vj, encoding="ascii")
            os.symlink(p, lnk)
            self.assertEqual(_run_cli("validate", "--profile", "nvidia_ada", "--genome-file", str(p), "--json").returncode, 0)
            bad = _run_cli("validate", "--profile", "nvidia_ada", "--genome-file", str(lnk), "--json")
            self.assertTrue(bad.returncode == 2 and "symlink" in bad.stderr.lower())


if __name__ == "__main__":
    unittest.main()
