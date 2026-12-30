#!/usr/bin/env python3
"""Unit tests for KE-13 multimodal, audio, and diffusion Vulkan planner."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from tools.sandrune import multimodal_planner as mp


def _dev(vendor: str = "apple_agx", *, has_coopmat: bool = True, vram_gib: float = 16.0, shmem_bytes: int = 32768) -> mp.DeviceVulkanProfile:
    if vendor == "nvidia":
        return mp.DeviceVulkanProfile("rtx-4090-vk", "nvidia", vram_gib, 82.6, 1008.0, shmem_bytes, has_coopmat)
    if vendor == "intel":
        return mp.DeviceVulkanProfile("intel-arc", "intel", vram_gib, 19.0, 512.0, shmem_bytes, has_coopmat)
    return mp.DeviceVulkanProfile("apple-m1-hk", "apple_agx", vram_gib, 2.6, 68.25, shmem_bytes, has_coopmat)


class TestMultimodalPlanners(unittest.TestCase):
    def test_vit_tiling_cases(self) -> None:
        r = mp.plan_vit_tiling(mp.VisionTilingRequest(896, 448, 14, 448, 8, 2, 1024, 24, 1, 0.0), _dev())
        self.assertEqual((r["schema"], r["modality"], r["status"], r["feasible"]), (mp.SCHEMA, "vision_vit", "FEASIBLE", True))
        self.assertEqual((r["tile_grid"]["nx"], r["tile_grid"]["ny"], r["tile_grid"]["tile_count"], r["tile_grid"]["capped_by_max_tiles"], r["tile_grid"]["patches_per_tile"]), (2, 1, 2, False, 1024))
        self.assertEqual((r["tokens"]["pre_merge_per_image"], r["tokens"]["post_merge_per_image"], r["tokens"]["kept_per_image"]), (2048, 512, 512))
        self.assertAlmostEqual(r["tokens"]["attention_cost_reduction_ratio"], 16.0, places=6)

        rc = mp.plan_vit_tiling(mp.VisionTilingRequest(4096, 1024, 16, 512, 6, 2, 1024, 12, 1, 0.0), _dev("nvidia", vram_gib=24.0, shmem_bytes=49152))
        tg = rc["tile_grid"]
        self.assertTrue(tg["capped_by_max_tiles"] and (tg["raw_nx"], tg["raw_ny"]) == (8, 2) and tg["tile_count"] <= 6 and tg["nx"] > tg["ny"] and tg["tile_count"] == tg["nx"] * tg["ny"])

        rn = mp.plan_vit_tiling(mp.VisionTilingRequest(448, 448, 14, 448, 4, 1, 768, 12, 2, 0.0), _dev())
        rd = mp.plan_vit_tiling(mp.VisionTilingRequest(448, 448, 14, 448, 4, 4, 768, 12, 2, 0.5), _dev())
        self.assertEqual((rn["tokens"]["attention_cost_reduction_ratio"], rd["tokens"]["pre_merge_per_image"], rd["tokens"]["post_merge_per_image"], rd["tokens"]["kept_per_image"], rd["tokens"]["kept_total"]), (1.0, 1024, 64, 32, 64))
        self.assertAlmostEqual(rd["tokens"]["attention_cost_reduction_ratio"], 1024.0, places=4)

        rr = mp.plan_vit_tiling(mp.VisionTilingRequest(224, 224, 16, 224, 1, 4, 512, 6, 1, 0.75), _dev())
        self.assertTrue(rr["tokens"]["post_merge_per_image"] == 16 and rr["tokens"]["kept_per_image"] == 4 and rr["tokens"]["attention_cost_reduction_ratio"] >= 1.0)

        nv = _dev("nvidia", vram_gib=24.0, shmem_bytes=49152)
        b1 = mp.plan_vit_tiling(mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, 0.0), nv)
        b4 = mp.plan_vit_tiling(mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 4, 0.0), nv)
        self.assertEqual((b4["prefill"]["total_flops"], b4["prefill"]["activation_bytes"], b4["tokens"]["kept_total"]),
                         (4 * b1["prefill"]["total_flops"], 4 * b1["prefill"]["activation_bytes"], 4 * b1["tokens"]["kept_total"]))

        ri = mp.plan_vit_tiling(mp.VisionTilingRequest(1792, 1792, 14, 448, 16, 2, 1024, 24, 4, 0.0), _dev(vram_gib=0.01))
        self.assertTrue(ri["status"] == "INFEASIBLE_VRAM" and not ri["feasible"] and ri["prefill"]["activation_bytes"] > ri["prefill"]["vram_limit_bytes"] and ri["prefill"]["max_images_per_chunk"] == 0)

    def test_conv_split_k_cases(self) -> None:
        nv = _dev("nvidia", vram_gib=24.0, shmem_bytes=49152)
        r = mp.plan_conv_split_k(mp.ConvSplitKRequest(1, 1280, 640, 8, 8, 1, 3, 3, 1, 1, 2), nv)
        sk = r["split_k"]
        self.assertEqual((r["schema"], r["conv_rank"], r["status"], r["implicit_gemm"]["M"], r["implicit_gemm"]["N"], r["implicit_gemm"]["K"]), (mp.SCHEMA, 2, "FEASIBLE", 640, 64, 1280 * 9))
        self.assertTrue(1 < sk["factor"] <= mp.MAX_SPLIT_K and sk["factor"] & (sk["factor"] - 1) == 0 and sk["estimated_speedup"] > 1.0 and sk["split_occupancy"] > sk["base_occupancy"])

        rl = mp.plan_conv_split_k(mp.ConvSplitKRequest(2, 256, 512, 128, 128, 1, 3, 3, 1, 1, 2), _dev())
        self.assertEqual((rl["split_k"]["factor"], rl["split_k"]["workspace_bytes"], rl["split_k"]["estimated_speedup"]), (1, 0, 1.0))

        r3 = mp.plan_conv_split_k(mp.ConvSplitKRequest(1, 512, 256, 15, 15, 5, 3, 3, 3, 2, 2), nv)
        o = r3["output_shape"]
        self.assertEqual((r3["conv_rank"], r3["modality"], (o["out_d"], o["out_h"], o["out_w"]), r3["implicit_gemm"]["M"], r3["implicit_gemm"]["N"], r3["implicit_gemm"]["K"]),
                         (3, "diffusion_unet_dit", (3, 8, 8), 256, 192, 512 * 27))

        rk = mp.plan_conv_split_k(mp.ConvSplitKRequest(1, 16, 64, 4, 4, 1, 1, 1, 1, 1, 2), nv)
        self.assertEqual((rk["tiling"]["k_tiles"], rk["split_k"]["factor"]), (1, 1))

        rh = mp.plan_conv_split_k(mp.ConvSplitKRequest(1, 256, 256, 16, 16, 1, 3, 3, 1, 1, 4), _dev(shmem_bytes=65536))
        self.assertTrue(rh["tiling"]["shmem_cap_bytes"] == mp.HONEYKRISP_SHMEM_CAP_BYTES and rh["tiling"]["tile_shmem_bytes"] <= mp.HONEYKRISP_SHMEM_CAP_BYTES)

        ri = mp.plan_conv_split_k(mp.ConvSplitKRequest(4, 1024, 1024, 64, 64, 1, 3, 3, 1, 1, 4), _dev(vram_gib=0.001))
        self.assertEqual((ri["status"], ri["feasible"], ri["split_k"]["factor"]), ("INFEASIBLE_VRAM", False, 1))

    def test_groupnorm_and_dropin_profiles(self) -> None:
        r1 = mp.plan_group_norm_dispatch(mp.GroupNormRequest(1, 256, 32, 256), _dev())
        self.assertTrue(r1["schema"] == mp.SCHEMA and r1["dispatch_mode"] == "subgroup_fused" and r1["passes"] == 1 and r1["group_size"] == 2048 and r1["workgroup_shmem"] <= 32768 and r1["workgroups"] == 32)
        r2 = mp.plan_group_norm_dispatch(mp.GroupNormRequest(2, 320, 32, 4096), _dev())
        self.assertTrue(r2["dispatch_mode"] == "two_pass_welford" and r2["passes"] == 2 and r2["workgroup_shmem"] <= mp.HONEYKRISP_SHMEM_CAP_BYTES and r2["workgroup_shmem"] == r2["reduction_scratch_bytes"] and r2["fused_shmem_required"] > r2["shmem_cap_bytes"])
        ri = mp.plan_group_norm_dispatch(mp.GroupNormRequest(1, 128, 16, 1024), _dev("intel", shmem_bytes=16384))
        self.assertTrue(ri["subgroup_size"] == 16 and ri["dispatch_mode"] == "two_pass_welford" and ri["workgroup_shmem"] <= 16384)
        rv = mp.plan_group_norm_dispatch(mp.GroupNormRequest(8, 512, 32, 4096), _dev(vram_gib=0.001))
        self.assertEqual((rv["status"], rv["feasible"]), ("INFEASIBLE_VRAM", False))

        pw = mp.build_dropin_vulkan_profile("whisper.cpp", _dev(has_coopmat=True, shmem_bytes=65536))
        self.assertEqual((pw["schema"], pw["target"], pw["modality"], pw["library"], pw["shmem_cap_bytes"]), (mp.SCHEMA, "whisper.cpp", "audio_whisper", "libggml-vulkan.so", mp.HONEYKRISP_SHMEM_CAP_BYTES))
        self.assertEqual((pw["env_overrides"]["HK_ENABLE_COOPMAT"], pw["env_overrides"]["SANDRUNE_COOPMAT"], pw["env_overrides"]["GGML_VK_AGX_ID_BK"], pw["env_overrides"]["SANDRUNE_DISABLE_PIPELINE_CACHE"]), ("1", "1", "32", "0"))
        self.assertTrue({"honeykrisp_coopmat_optin", "honeykrisp_32kib_cap"}.issubset({c["check"] for c in pw["readiness_checklist"]}))
        ps = mp.build_dropin_vulkan_profile("stable-diffusion.cpp", _dev("nvidia", vram_gib=24.0, shmem_bytes=49152))
        self.assertTrue(ps["modality"] == "diffusion_unet_dit" and ps["library"] == "libggml-vulkan.so" and "HK_ENABLE_COOPMAT" not in ps["env_overrides"] and {"conv2d_split_k", "group_norm"}.issubset(ps["recommended_ops"]))
        pm = mp.build_dropin_vulkan_profile("llama-mtmd", _dev(has_coopmat=False))
        self.assertTrue(pm["modality"] == "vision_vit" and "HK_ENABLE_COOPMAT" not in pm["env_overrides"] and pm["env_overrides"]["GGML_VK_DISABLE_COOPMAT"] == "1" and "batched_mmproj_prefill" in pm["recommended_ops"])


class TestFailClosedValidation(unittest.TestCase):
    def test_all_input_and_json_rejections(self) -> None:
        calls = [
            lambda: mp.DeviceVulkanProfile("dev", "nvidia", True, 10.0, 100.0, 32768, True),  # type: ignore[arg-type]
            lambda: mp.DeviceVulkanProfile("dev", "nvidia", 10.0, 10.0, 100.0, True, True),  # type: ignore[arg-type]
            lambda: mp.DeviceVulkanProfile("dev", "nvidia", 10.0, 10.0, 100.0, 32768, 1),  # type: ignore[arg-type]
            lambda: mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, True, 0.0),  # type: ignore[arg-type]
            lambda: mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, False),  # type: ignore[arg-type]
            lambda: mp.VisionTilingRequest(10**400, 448, 14, 448, 4, 2, 1024, 12, 1, 0.0),
            lambda: mp._safe_float(10**400, "huge"),
            lambda: mp.DeviceVulkanProfile("dev", "nvidia", 0.0, 10.0, 100.0, 32768, True),
            lambda: mp.DeviceVulkanProfile("dev", "nvidia", 8.0, 10.0, 100.0, 8192, True),
            lambda: mp.VisionTilingRequest(448, 448, 14, 450, 4, 2, 1024, 12, 1, 0.0),
            lambda: mp.VisionTilingRequest(448, 448, 14, 7, 4, 2, 1024, 12, 1, 0.0),
            lambda: mp.GroupNormRequest(1, 30, 8, 64),
            lambda: mp.GroupNormRequest(1, 32, 0, 64),
            lambda: mp.ConvSplitKRequest(0, 32, 32, 8, 8, 1, 3, 3, 1, 1, 2),
            lambda: mp.VisionTilingRequest(448, 448, 14, 448, 4, 3, 1024, 12, 1, 0.0),
            lambda: mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, -0.01),
            lambda: mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, 0.76),
            lambda: mp.ConvSplitKRequest(1, 32, 32, 8, 8, 1, 3, 3, 1, 1, 3),
            lambda: mp.DeviceVulkanProfile("dev", "qualcomm", 8.0, 10.0, 100.0, 32768, True),
            lambda: mp.DeviceVulkanProfile("dev", " nvidia ", 8.0, 10.0, 100.0, 32768, True),
            lambda: mp.build_dropin_vulkan_profile("ollama", _dev()),
        ]
        for fn in calls:
            with self.assertRaises(ValueError):
                fn()
        for bad in (float("nan"), float("inf"), float("-inf"), 10**400):
            for fn in (
                lambda b=bad: mp.DeviceVulkanProfile("dev", "nvidia", b, 10.0, 100.0, 32768, True),
                lambda b=bad: mp.DeviceVulkanProfile("dev", "nvidia", 8.0, b, 100.0, 32768, True),
                lambda b=bad: mp.DeviceVulkanProfile("dev", "nvidia", 8.0, 10.0, b, 32768, True),
                lambda b=bad: mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, b),
            ):
                with self.assertRaises(ValueError):
                    fn()
        for v in (1e308, mp.MAX_DEVICE_VRAM_GIB + 1.0):
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile("dev", "nvidia", v, 10.0, 100.0, 32768, True)
        for v in (1e308, mp.MAX_DEVICE_FP16_TFLOPS + 1.0):
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile("dev", "nvidia", 8.0, v, 100.0, 32768, True)
        for v in (1e308, mp.MAX_DEVICE_MEM_BW_GBPS + 1.0):
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile("dev", "nvidia", 8.0, 10.0, v, 32768, True)
        dm = _dev("nvidia", vram_gib=24.0, shmem_bytes=49152)
        object.__setattr__(dm, "vram_gib", 1e308)
        for fn in (
            lambda: mp.plan_vit_tiling(mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, 0.0), dm),
            lambda: mp.plan_conv_split_k(mp.ConvSplitKRequest(1, 32, 32, 8, 8, 1, 3, 3, 1, 1, 2), dm),
            lambda: mp.plan_group_norm_dispatch(mp.GroupNormRequest(1, 32, 8, 64), dm),
        ):
            with self.assertRaises(ValueError):
                fn()
        for bad_name in ("", "   ", "bad\nname", "bad\x00name", "bad\x7fname", "gpu-\u2603"):
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile(bad_name, "nvidia", 8.0, 10.0, 100.0, 32768, True)
        for raw in ("NaN", '{"v": Infinity}', '{"v": -Infinity}', '{"a": 1e400}', '{"a": 1, "a": 2}', '{"v": "a\x00b"}', '{"v": "\u2603"}'):
            with self.assertRaises(ValueError):
                mp.strict_json_loads(raw)
        with self.assertRaises(ValueError) as cm:
            mp.strict_json_loads("[" * 20000 + "]" * 20000)
        self.assertRegex(str(cm.exception).lower(), r"nesting|recursion")
        with self.assertRaises(ValueError):
            mp.strict_json_dumps({"bad": float("nan")})
        self.assertEqual(mp.strict_json_loads(mp.strict_json_dumps({"ok": 1, "arr": [2, 3]})), {"ok": 1, "arr": [2, 3]})


class TestCLIAndInvariants(unittest.TestCase):
    def _cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            return mp.main(argv), out.getvalue(), err.getvalue()

    def test_cli_subcommands_errors_and_request_file(self) -> None:
        c, o, e = self._cli(["vit", "--width", "896", "--height", "448", "--patch-size", "14", "--tile-size", "448", "--max-tiles", "8", "--merge-ratio", "2", "--hidden-dim", "1024", "--n-layers", "24", "--batch-images", "2", "--token-drop-ratio", "0.25", "--json"])
        d = json.loads(o)
        self.assertEqual((c, e, d["schema"], d["status"], d["tile_grid"]["tile_count"], d["tokens"]["kept_total"]), (0, "", mp.SCHEMA, "FEASIBLE", 2, 768))
        c, o, e = self._cli(["conv", "--batch", "1", "--in-ch", "512", "--out-ch", "512", "--spatial-h", "8", "--spatial-w", "8", "--kernel-h", "3", "--kernel-w", "3", "--vendor", "nvidia", "--vram-gib", "24", "--fp16-tflops", "80", "--mem-bw-gbps", "1000", "--shmem-bytes", "49152", "--has-coopmat", "true", "--json"])
        self.assertTrue(c == 0 and json.loads(o)["conv_rank"] == 2 and json.loads(o)["split_k"]["factor"] >= 1, e)
        c, o, e = self._cli(["groupnorm", "--batch", "1", "--channels", "128", "--num-groups", "16", "--spatial-elements", "64", "--json"])
        self.assertEqual((c, json.loads(o)["dispatch_mode"]), (0, "subgroup_fused"), e)
        c, o, e = self._cli(["dropin", "--target", "whisper.cpp", "--json"])
        dd = json.loads(o)
        self.assertEqual((c, dd["library"], dd["env_overrides"]["HK_ENABLE_COOPMAT"]), (0, "libggml-vulkan.so", "1"), e)
        for argv in (
            ["dropin", "--target", "unknown"], ["dropin", "--target", "whisper.cpp", "--vram-gib", "nan"],
            ["dropin", "--target", "whisper.cpp", "--vram-gib", "1e500"],
            ["dropin", "--target", "whisper.cpp", "--device-json", '{"name":"x","vendor":"nvidia","vram_gib":NaN,"fp16_tflops":1,"mem_bw_gbps":1,"shmem_bytes":32768,"has_coopmat":true}'],
            ["groupnorm", "--batch", "1", "--channels", "30", "--num-groups", "8", "--spatial-elements", "64"],
            ["dropin", "--target", "whisper.cpp", "--device-file", "/nonexistent/ke13/device.json"],
            ["vit", "--width", "448", "--height", "448", "--patch-size", "14", "--tile-size", "448", "--max-tiles", "4", "--merge-ratio", "2", "--hidden-dim", "512", "--n-layers", "4", "--batch-images", "1", "--token-drop-ratio", "0.9"],
        ):
            c, o, e = self._cli(argv)
            self.assertTrue(c == 2 and o == "" and e.startswith("ERROR: ") and len(e.strip().splitlines()) == 1, (argv, c, e))
        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / "gn.json"
            rp.write_text(json.dumps({"batch": 1, "channels": 64, "num_groups": 8, "spatial_elements": 64}), encoding="utf-8")
            c, o, _ = self._cli(["groupnorm", "--request-file", str(rp), "--json"])
            self.assertEqual((c, json.loads(o)["dispatch_mode"]), (0, "subgroup_fused"))
            rp.write_text(json.dumps({"batch": 1, "channels": 64, "num_groups": 8, "spatial_elements": 64, "extra": 1}), encoding="utf-8")
            c, _, e = self._cli(["groupnorm", "--request-file", str(rp), "--json"])
            self.assertTrue(c == 2 and e.startswith("ERROR: "))
        c, o, _ = self._cli(["dropin", "--target", "llama-mtmd"])
        self.assertTrue(c == 0 and o.isascii() and "target=llama-mtmd" in o and "lib=libggml-vulkan.so" in o and math.isfinite(mp.HONEYKRISP_SHMEM_CAP_BYTES))

    def test_module_and_tests_strict_ascii_no_subprocess(self) -> None:
        for rel in ("tools/sandrune/multimodal_planner.py", "tools/sandrune/tests/test_multimodal_planner.py"):
            raw = Path(rel).read_bytes()
            self.assertTrue(raw.isascii(), rel)
            tree = ast.parse(raw.decode("ascii"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotEqual(a.name.split(".")[0], "subprocess")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotEqual(node.module.split(".")[0], "subprocess")
                elif isinstance(node, ast.keyword) and node.arg == "shell":
                    self.fail(f"{rel} passes shell=")


if __name__ == "__main__":
    unittest.main()
