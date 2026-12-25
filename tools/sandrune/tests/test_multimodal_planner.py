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


def _agx_device(*, has_coopmat: bool = True, vram_gib: float = 16.0, shmem_bytes: int = 32768) -> mp.DeviceVulkanProfile:
    return mp.DeviceVulkanProfile(
        name="apple-m1-hk",
        vendor="apple_agx",
        vram_gib=vram_gib,
        fp16_tflops=2.6,
        mem_bw_gbps=68.25,
        shmem_bytes=shmem_bytes,
        has_coopmat=has_coopmat,
    )


def _nvidia_device(*, has_coopmat: bool = True, vram_gib: float = 24.0, shmem_bytes: int = 49152) -> mp.DeviceVulkanProfile:
    return mp.DeviceVulkanProfile(
        name="rtx-4090-vk",
        vendor="nvidia",
        vram_gib=vram_gib,
        fp16_tflops=82.6,
        mem_bw_gbps=1008.0,
        shmem_bytes=shmem_bytes,
        has_coopmat=has_coopmat,
    )


class TestViTTilingPlanner(unittest.TestCase):
    def test_exact_grid_uncapped(self) -> None:
        dev = _agx_device()
        req = mp.VisionTilingRequest(
            width=896,
            height=448,
            patch_size=14,
            tile_size=448,
            max_tiles=8,
            merge_ratio=2,
            hidden_dim=1024,
            n_layers=24,
            batch_images=1,
            token_drop_ratio=0.0,
        )
        res = mp.plan_vit_tiling(req, dev)
        self.assertEqual(res["schema"], mp.SCHEMA)
        self.assertEqual(res["modality"], "vision_vit")
        self.assertEqual(res["status"], "FEASIBLE")
        self.assertTrue(res["feasible"])
        tg = res["tile_grid"]
        self.assertEqual((tg["nx"], tg["ny"], tg["tile_count"]), (2, 1, 2))
        self.assertFalse(tg["capped_by_max_tiles"])
        self.assertEqual(tg["patches_per_tile"], 32 * 32)
        tk = res["tokens"]
        self.assertEqual(tk["pre_merge_per_image"], 2 * 1024)
        self.assertEqual(tk["post_merge_per_image"], 2 * 256)
        self.assertEqual(tk["kept_per_image"], 512)
        self.assertAlmostEqual(tk["attention_cost_reduction_ratio"], 16.0, places=6)

    def test_grid_capped_by_max_tiles_preserves_aspect(self) -> None:
        dev = _nvidia_device()
        req = mp.VisionTilingRequest(
            width=4096,
            height=1024,
            patch_size=16,
            tile_size=512,
            max_tiles=6,
            merge_ratio=2,
            hidden_dim=1024,
            n_layers=12,
            batch_images=1,
            token_drop_ratio=0.0,
        )
        res = mp.plan_vit_tiling(req, dev)
        tg = res["tile_grid"]
        self.assertTrue(tg["capped_by_max_tiles"])
        self.assertEqual((tg["raw_nx"], tg["raw_ny"]), (8, 2))
        self.assertLessEqual(tg["tile_count"], 6)
        self.assertGreater(tg["nx"], tg["ny"])
        self.assertEqual(tg["tile_count"], tg["nx"] * tg["ny"])

    def test_token_merge_and_drop_reduction(self) -> None:
        dev = _agx_device()
        req_none = mp.VisionTilingRequest(
            width=448,
            height=448,
            patch_size=14,
            tile_size=448,
            max_tiles=4,
            merge_ratio=1,
            hidden_dim=768,
            n_layers=12,
            batch_images=2,
            token_drop_ratio=0.0,
        )
        req_drop = mp.VisionTilingRequest(
            width=448,
            height=448,
            patch_size=14,
            tile_size=448,
            max_tiles=4,
            merge_ratio=4,
            hidden_dim=768,
            n_layers=12,
            batch_images=2,
            token_drop_ratio=0.5,
        )
        res_none = mp.plan_vit_tiling(req_none, dev)
        res_drop = mp.plan_vit_tiling(req_drop, dev)
        self.assertEqual(res_none["tokens"]["attention_cost_reduction_ratio"], 1.0)
        self.assertEqual(res_drop["tokens"]["pre_merge_per_image"], 1024)
        self.assertEqual(res_drop["tokens"]["post_merge_per_image"], 64)
        self.assertEqual(res_drop["tokens"]["kept_per_image"], 32)
        self.assertEqual(res_drop["tokens"]["kept_total"], 64)
        self.assertAlmostEqual(res_drop["tokens"]["attention_cost_reduction_ratio"], 1024.0, places=4)

    def test_non_divisible_merge_axis_rounds_up(self) -> None:
        dev = _agx_device()
        req = mp.VisionTilingRequest(
            width=224,
            height=224,
            patch_size=16,
            tile_size=224,
            max_tiles=1,
            merge_ratio=4,
            hidden_dim=512,
            n_layers=6,
            batch_images=1,
            token_drop_ratio=0.75,
        )
        res = mp.plan_vit_tiling(req, dev)
        # 224 / 16 = 14 patches/axis; ceil(14 / 4) = 4 -> 16 post-merge tokens.
        self.assertEqual(res["tokens"]["post_merge_per_image"], 16)
        self.assertEqual(res["tokens"]["kept_per_image"], 4)
        self.assertGreaterEqual(res["tokens"]["attention_cost_reduction_ratio"], 1.0)

    def test_batched_mmproj_prefill_scales_with_batch(self) -> None:
        dev = _nvidia_device()
        base_kwargs = dict(
            width=448,
            height=448,
            patch_size=14,
            tile_size=448,
            max_tiles=4,
            merge_ratio=2,
            hidden_dim=1024,
            n_layers=12,
            token_drop_ratio=0.0,
        )
        r1 = mp.plan_vit_tiling(mp.VisionTilingRequest(batch_images=1, **base_kwargs), dev)
        r4 = mp.plan_vit_tiling(mp.VisionTilingRequest(batch_images=4, **base_kwargs), dev)
        self.assertEqual(r4["prefill"]["total_flops"], 4 * r1["prefill"]["total_flops"])
        self.assertEqual(r4["prefill"]["activation_bytes"], 4 * r1["prefill"]["activation_bytes"])
        self.assertEqual(r4["tokens"]["kept_total"], 4 * r1["tokens"]["kept_total"])

    def test_vram_infeasible_fails_closed(self) -> None:
        tiny_dev = _agx_device(vram_gib=0.01)
        req = mp.VisionTilingRequest(
            width=1792,
            height=1792,
            patch_size=14,
            tile_size=448,
            max_tiles=16,
            merge_ratio=2,
            hidden_dim=1024,
            n_layers=24,
            batch_images=4,
            token_drop_ratio=0.0,
        )
        res = mp.plan_vit_tiling(req, tiny_dev)
        self.assertEqual(res["status"], "INFEASIBLE_VRAM")
        self.assertFalse(res["feasible"])
        self.assertGreater(res["prefill"]["activation_bytes"], res["prefill"]["vram_limit_bytes"])
        self.assertEqual(res["prefill"]["max_images_per_chunk"], 0)


class TestConvSplitKPlanner(unittest.TestCase):
    def test_conv2d_implicit_gemm_and_small_n_split_k(self) -> None:
        dev = _nvidia_device()
        req = mp.ConvSplitKRequest(
            batch=1,
            in_ch=1280,
            out_ch=640,
            spatial_h=8,
            spatial_w=8,
            spatial_d=1,
            kernel_h=3,
            kernel_w=3,
            kernel_d=1,
            stride=1,
            dtype_bytes=2,
        )
        res = mp.plan_conv_split_k(req, dev)
        self.assertEqual(res["schema"], mp.SCHEMA)
        self.assertEqual(res["conv_rank"], 2)
        self.assertEqual(res["status"], "FEASIBLE")
        gemm = res["implicit_gemm"]
        self.assertEqual(gemm["M"], 640)
        self.assertEqual(gemm["N"], 64)
        self.assertEqual(gemm["K"], 1280 * 9)
        sk = res["split_k"]
        self.assertGreater(sk["factor"], 1)
        self.assertLessEqual(sk["factor"], mp.MAX_SPLIT_K)
        self.assertEqual(sk["factor"] & (sk["factor"] - 1), 0)
        self.assertGreater(sk["estimated_speedup"], 1.0)
        self.assertGreater(sk["split_occupancy"], sk["base_occupancy"])

    def test_conv2d_large_n_stays_split_k_1(self) -> None:
        dev = _agx_device()
        req = mp.ConvSplitKRequest(
            batch=2,
            in_ch=256,
            out_ch=512,
            spatial_h=128,
            spatial_w=128,
            spatial_d=1,
            kernel_h=3,
            kernel_w=3,
            kernel_d=1,
            stride=1,
            dtype_bytes=2,
        )
        res = mp.plan_conv_split_k(req, dev)
        self.assertEqual(res["split_k"]["factor"], 1)
        self.assertEqual(res["split_k"]["workspace_bytes"], 0)
        self.assertEqual(res["split_k"]["estimated_speedup"], 1.0)

    def test_conv3d_dimensions_and_stride_ceil(self) -> None:
        dev = _nvidia_device()
        req = mp.ConvSplitKRequest(
            batch=1,
            in_ch=512,
            out_ch=256,
            spatial_h=15,
            spatial_w=15,
            spatial_d=5,
            kernel_h=3,
            kernel_w=3,
            kernel_d=3,
            stride=2,
            dtype_bytes=2,
        )
        res = mp.plan_conv_split_k(req, dev)
        self.assertEqual(res["conv_rank"], 3)
        self.assertEqual(res["modality"], "diffusion_unet_dit")
        out = res["output_shape"]
        self.assertEqual((out["out_d"], out["out_h"], out["out_w"]), (3, 8, 8))
        gemm = res["implicit_gemm"]
        self.assertEqual(gemm["M"], 256)
        self.assertEqual(gemm["N"], 1 * 3 * 8 * 8)
        self.assertEqual(gemm["K"], 512 * 3 * 3 * 3)

    def test_conv_split_k_capped_by_k_tiles(self) -> None:
        dev = _nvidia_device()
        req = mp.ConvSplitKRequest(
            batch=1,
            in_ch=16,
            out_ch=64,
            spatial_h=4,
            spatial_w=4,
            spatial_d=1,
            kernel_h=1,
            kernel_w=1,
            kernel_d=1,
            stride=1,
            dtype_bytes=2,
        )
        res = mp.plan_conv_split_k(req, dev)
        self.assertEqual(res["tiling"]["k_tiles"], 1)
        self.assertEqual(res["split_k"]["factor"], 1)

    def test_conv_honeykrisp_shmem_cap_honored(self) -> None:
        dev = _agx_device(shmem_bytes=65536)
        req = mp.ConvSplitKRequest(
            batch=1,
            in_ch=256,
            out_ch=256,
            spatial_h=16,
            spatial_w=16,
            spatial_d=1,
            kernel_h=3,
            kernel_w=3,
            kernel_d=1,
            stride=1,
            dtype_bytes=4,
        )
        res = mp.plan_conv_split_k(req, dev)
        self.assertEqual(res["tiling"]["shmem_cap_bytes"], mp.HONEYKRISP_SHMEM_CAP_BYTES)
        self.assertLessEqual(res["tiling"]["tile_shmem_bytes"], mp.HONEYKRISP_SHMEM_CAP_BYTES)

    def test_conv_infeasible_vram(self) -> None:
        tiny_dev = _agx_device(vram_gib=0.001)
        req = mp.ConvSplitKRequest(
            batch=4,
            in_ch=1024,
            out_ch=1024,
            spatial_h=64,
            spatial_w=64,
            spatial_d=1,
            kernel_h=3,
            kernel_w=3,
            kernel_d=1,
            stride=1,
            dtype_bytes=4,
        )
        res = mp.plan_conv_split_k(req, tiny_dev)
        self.assertEqual(res["status"], "INFEASIBLE_VRAM")
        self.assertFalse(res["feasible"])
        self.assertEqual(res["split_k"]["factor"], 1)


class TestGroupNormPlanner(unittest.TestCase):
    def test_subgroup_fused_fits_in_shmem(self) -> None:
        dev = _agx_device(shmem_bytes=32768)
        req = mp.GroupNormRequest(
            batch=1,
            channels=256,
            num_groups=32,
            spatial_elements=256,
        )
        res = mp.plan_group_norm_dispatch(req, dev)
        self.assertEqual(res["schema"], mp.SCHEMA)
        self.assertEqual(res["dispatch_mode"], "subgroup_fused")
        self.assertEqual(res["passes"], 1)
        self.assertEqual(res["group_size"], 8 * 256)
        self.assertLessEqual(res["workgroup_shmem"], dev.shmem_bytes)
        self.assertEqual(res["workgroups"], 32)

    def test_two_pass_welford_when_exceeding_shmem(self) -> None:
        dev = _agx_device(shmem_bytes=32768)
        req = mp.GroupNormRequest(
            batch=2,
            channels=320,
            num_groups=32,
            spatial_elements=4096,
        )
        res = mp.plan_group_norm_dispatch(req, dev)
        self.assertEqual(res["dispatch_mode"], "two_pass_welford")
        self.assertEqual(res["passes"], 2)
        self.assertLessEqual(res["workgroup_shmem"], mp.HONEYKRISP_SHMEM_CAP_BYTES)
        self.assertEqual(res["workgroup_shmem"], res["reduction_scratch_bytes"])
        self.assertGreater(res["fused_shmem_required"], res["shmem_cap_bytes"])

    def test_vendor_subgroup_sizes_and_shmem_cap(self) -> None:
        intel = mp.DeviceVulkanProfile(
            name="intel-arc",
            vendor="intel",
            vram_gib=16.0,
            fp16_tflops=19.0,
            mem_bw_gbps=512.0,
            shmem_bytes=16384,
            has_coopmat=True,
        )
        req = mp.GroupNormRequest(
            batch=1,
            channels=128,
            num_groups=16,
            spatial_elements=1024,
        )
        res = mp.plan_group_norm_dispatch(req, intel)
        self.assertEqual(res["subgroup_size"], 16)
        self.assertEqual(res["dispatch_mode"], "two_pass_welford")
        self.assertLessEqual(res["workgroup_shmem"], 16384)

    def test_groupnorm_infeasible_vram(self) -> None:
        tiny_dev = _agx_device(vram_gib=0.001)
        req = mp.GroupNormRequest(
            batch=8,
            channels=512,
            num_groups=32,
            spatial_elements=4096,
        )
        res = mp.plan_group_norm_dispatch(req, tiny_dev)
        self.assertEqual(res["status"], "INFEASIBLE_VRAM")
        self.assertFalse(res["feasible"])


class TestDropInVulkanProfiles(unittest.TestCase):
    def test_whisper_honeykrisp_coopmat_optin(self) -> None:
        dev = _agx_device(has_coopmat=True, shmem_bytes=65536)
        res = mp.build_dropin_vulkan_profile("whisper.cpp", dev)
        self.assertEqual(res["schema"], mp.SCHEMA)
        self.assertEqual(res["target"], "whisper.cpp")
        self.assertEqual(res["modality"], "audio_whisper")
        self.assertEqual(res["library"], "libggml-vulkan.so")
        self.assertEqual(res["shmem_cap_bytes"], mp.HONEYKRISP_SHMEM_CAP_BYTES)
        env = res["env_overrides"]
        self.assertEqual(env["HK_ENABLE_COOPMAT"], "1")
        self.assertEqual(env["SANDRUNE_COOPMAT"], "1")
        self.assertEqual(env["GGML_VK_AGX_ID_BK"], "32")
        self.assertEqual(env["SANDRUNE_DISABLE_PIPELINE_CACHE"], "0")
        checks = {item["check"] for item in res["readiness_checklist"]}
        self.assertIn("honeykrisp_coopmat_optin", checks)
        self.assertIn("honeykrisp_32kib_cap", checks)

    def test_stable_diffusion_nvidia_no_hk_flag(self) -> None:
        dev = _nvidia_device(has_coopmat=True)
        res = mp.build_dropin_vulkan_profile("stable-diffusion.cpp", dev)
        self.assertEqual(res["modality"], "diffusion_unet_dit")
        self.assertEqual(res["library"], "libggml-vulkan.so")
        self.assertNotIn("HK_ENABLE_COOPMAT", res["env_overrides"])
        self.assertIn("conv2d_split_k", res["recommended_ops"])
        self.assertIn("group_norm", res["recommended_ops"])

    def test_llama_mtmd_agx_no_coopmat_disables_coopmat(self) -> None:
        dev = _agx_device(has_coopmat=False)
        res = mp.build_dropin_vulkan_profile("llama-mtmd", dev)
        self.assertEqual(res["modality"], "vision_vit")
        self.assertNotIn("HK_ENABLE_COOPMAT", res["env_overrides"])
        self.assertEqual(res["env_overrides"]["GGML_VK_DISABLE_COOPMAT"], "1")
        self.assertIn("batched_mmproj_prefill", res["recommended_ops"])


class TestFailClosedValidation(unittest.TestCase):
    def test_rejects_bool_and_non_bool_fields(self) -> None:
        with self.assertRaises(ValueError):
            mp.DeviceVulkanProfile("dev", "nvidia", True, 10.0, 100.0, 32768, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.DeviceVulkanProfile("dev", "nvidia", 10.0, 10.0, 100.0, True, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.DeviceVulkanProfile("dev", "nvidia", 10.0, 10.0, 100.0, 32768, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, True, 0.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, False)  # type: ignore[arg-type]

    def test_rejects_nan_inf_and_overflow(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), 10**400):
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile("dev", "nvidia", bad, 10.0, 100.0, 32768, True)
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile("dev", "nvidia", 8.0, bad, 100.0, 32768, True)
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile("dev", "nvidia", 8.0, 10.0, bad, 32768, True)
            with self.assertRaises(ValueError):
                mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, bad)

        # Overflow/bound rejection on huge integer dimension -> ValueError (not OverflowError)
        with self.assertRaises(ValueError):
            mp.VisionTilingRequest(10**400, 448, 14, 448, 4, 2, 1024, 12, 1, 0.0)
        with self.assertRaises(ValueError):
            mp._safe_float(10**400, "huge")

    def test_rejects_extreme_device_profile_floats(self) -> None:
        for bad_vram in (1e308, mp.MAX_DEVICE_VRAM_GIB + 1.0):
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile("dev", "nvidia", bad_vram, 10.0, 100.0, 32768, True)
        for bad_tflops in (1e308, mp.MAX_DEVICE_FP16_TFLOPS + 1.0):
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile("dev", "nvidia", 8.0, bad_tflops, 100.0, 32768, True)
        for bad_bw in (1e308, mp.MAX_DEVICE_MEM_BW_GBPS + 1.0):
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile("dev", "nvidia", 8.0, 10.0, bad_bw, 32768, True)
        dev = _nvidia_device()
        object.__setattr__(dev, "vram_gib", 1e308)
        with self.assertRaises(ValueError):
            mp.plan_vit_tiling(mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, 0.0), dev)
        with self.assertRaises(ValueError):
            mp.plan_conv_split_k(mp.ConvSplitKRequest(1, 32, 32, 8, 8, 1, 3, 3, 1, 1, 2), dev)
        with self.assertRaises(ValueError):
            mp.plan_group_norm_dispatch(mp.GroupNormRequest(1, 32, 8, 64), dev)

    def test_rejects_bad_dims_and_divisibility(self) -> None:
        with self.assertRaises(ValueError):
            mp.DeviceVulkanProfile("dev", "nvidia", 0.0, 10.0, 100.0, 32768, True)
        with self.assertRaises(ValueError):
            mp.DeviceVulkanProfile("dev", "nvidia", 8.0, 10.0, 100.0, 8192, True)
        with self.assertRaises(ValueError):
            mp.VisionTilingRequest(448, 448, 14, 450, 4, 2, 1024, 12, 1, 0.0)
        with self.assertRaises(ValueError):
            mp.VisionTilingRequest(448, 448, 14, 7, 4, 2, 1024, 12, 1, 0.0)
        with self.assertRaises(ValueError):
            mp.GroupNormRequest(1, 30, 8, 64)
        with self.assertRaises(ValueError):
            mp.GroupNormRequest(1, 32, 0, 64)
        with self.assertRaises(ValueError):
            mp.ConvSplitKRequest(0, 32, 32, 8, 8, 1, 3, 3, 1, 1, 2)

    def test_rejects_bad_ranges_and_enums(self) -> None:
        dev = _agx_device()
        with self.assertRaises(ValueError):
            mp.VisionTilingRequest(448, 448, 14, 448, 4, 3, 1024, 12, 1, 0.0)
        with self.assertRaises(ValueError):
            mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, -0.01)
        with self.assertRaises(ValueError):
            mp.VisionTilingRequest(448, 448, 14, 448, 4, 2, 1024, 12, 1, 0.76)
        with self.assertRaises(ValueError):
            mp.ConvSplitKRequest(1, 32, 32, 8, 8, 1, 3, 3, 1, 1, 3)
        with self.assertRaises(ValueError):
            mp.DeviceVulkanProfile("dev", "qualcomm", 8.0, 10.0, 100.0, 32768, True)
        with self.assertRaises(ValueError):
            mp.DeviceVulkanProfile("dev", " nvidia ", 8.0, 10.0, 100.0, 32768, True)
        with self.assertRaises(ValueError):
            mp.build_dropin_vulkan_profile("ollama", dev)

    def test_rejects_empty_control_and_non_ascii_strings(self) -> None:
        for bad_name in ("", "   ", "bad\nname", "bad\x00name", "bad\x7fname", "gpu-\u2603"):
            with self.assertRaises(ValueError):
                mp.DeviceVulkanProfile(bad_name, "nvidia", 8.0, 10.0, 100.0, 32768, True)

    def test_strict_json_rejects_non_finite_and_control(self) -> None:
        for raw in (
            "NaN",
            '{"v": Infinity}',
            '{"v": -Infinity}',
            '{"a": 1e400}',
            '{"a": 1, "a": 2}',
            '{"v": "a\x00b"}',
            '{"v": "\u2603"}',
        ):
            with self.assertRaises(ValueError):
                mp.strict_json_loads(raw)
        with self.assertRaises(ValueError) as cm:
            mp.strict_json_loads("[" * 20000 + "]" * 20000)
        self.assertIn("recursion", str(cm.exception).lower())
        with self.assertRaises(ValueError):
            mp.strict_json_dumps({"bad": float("nan")})
        roundtrip = mp.strict_json_loads(mp.strict_json_dumps({"ok": 1, "arr": [2, 3]}))
        self.assertEqual(roundtrip, {"ok": 1, "arr": [2, 3]})


class TestCLIAndInvariants(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = mp.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_vit_json_roundtrip(self) -> None:
        code, out, err = self._run_cli([
            "vit",
            "--width", "896",
            "--height", "448",
            "--patch-size", "14",
            "--tile-size", "448",
            "--max-tiles", "8",
            "--merge-ratio", "2",
            "--hidden-dim", "1024",
            "--n-layers", "24",
            "--batch-images", "2",
            "--token-drop-ratio", "0.25",
            "--json",
        ])
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertEqual(payload["schema"], mp.SCHEMA)
        self.assertEqual(payload["status"], "FEASIBLE")
        self.assertEqual(payload["tile_grid"]["tile_count"], 2)
        self.assertEqual(payload["tokens"]["kept_total"], 768)

    def test_cli_conv_and_groupnorm_and_dropin_json(self) -> None:
        code, out, err = self._run_cli([
            "conv",
            "--batch", "1",
            "--in-ch", "512",
            "--out-ch", "512",
            "--spatial-h", "8",
            "--spatial-w", "8",
            "--kernel-h", "3",
            "--kernel-w", "3",
            "--vendor", "nvidia",
            "--vram-gib", "24",
            "--fp16-tflops", "80",
            "--mem-bw-gbps", "1000",
            "--shmem-bytes", "49152",
            "--has-coopmat", "true",
            "--json",
        ])
        self.assertEqual(code, 0, err)
        conv_data = json.loads(out)
        self.assertEqual(conv_data["conv_rank"], 2)
        self.assertGreaterEqual(conv_data["split_k"]["factor"], 1)

        code, out, err = self._run_cli([
            "groupnorm",
            "--batch", "1",
            "--channels", "128",
            "--num-groups", "16",
            "--spatial-elements", "64",
            "--json",
        ])
        self.assertEqual(code, 0, err)
        gn_data = json.loads(out)
        self.assertEqual(gn_data["dispatch_mode"], "subgroup_fused")

        code, out, err = self._run_cli([
            "dropin",
            "--target", "whisper.cpp",
            "--json",
        ])
        self.assertEqual(code, 0, err)
        drop_data = json.loads(out)
        self.assertEqual(drop_data["library"], "libggml-vulkan.so")
        self.assertEqual(drop_data["env_overrides"]["HK_ENABLE_COOPMAT"], "1")

    def test_cli_exit_2_on_invalid_inputs_and_missing_file(self) -> None:
        bad_cases = [
            ["dropin", "--target", "unknown"],
            ["dropin", "--target", "whisper.cpp", "--vram-gib", "nan"],
            ["dropin", "--target", "whisper.cpp", "--vram-gib", "1e500"],
            ["dropin", "--target", "whisper.cpp", "--device-json", '{"name":"x","vendor":"nvidia","vram_gib":NaN,"fp16_tflops":1,"mem_bw_gbps":1,"shmem_bytes":32768,"has_coopmat":true}'],
            ["groupnorm", "--batch", "1", "--channels", "30", "--num-groups", "8", "--spatial-elements", "64"],
            ["dropin", "--target", "whisper.cpp", "--device-file", "/nonexistent/ke13/device.json"],
            ["vit", "--width", "448", "--height", "448", "--patch-size", "14", "--tile-size", "448",
             "--max-tiles", "4", "--merge-ratio", "2", "--hidden-dim", "512", "--n-layers", "4",
             "--batch-images", "1", "--token-drop-ratio", "0.9"],
        ]
        for argv in bad_cases:
            code, out, err = self._run_cli(argv)
            self.assertEqual(code, 2, f"expected exit 2 for {argv}, got {code}")
            self.assertEqual(out, "")
            self.assertTrue(err.startswith("ERROR: "), f"unexpected stderr: {err!r}")
            self.assertEqual(len(err.strip().splitlines()), 1, f"expected one-line error: {err!r}")

    def test_cli_request_file_roundtrip_and_unknown_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            req_path = Path(tmpdir) / "gn.json"
            req_path.write_text(
                json.dumps({
                    "batch": 1,
                    "channels": 64,
                    "num_groups": 8,
                    "spatial_elements": 64,
                }),
                encoding="utf-8",
            )
            code, out, err = self._run_cli([
                "groupnorm",
                "--request-file", str(req_path),
                "--json",
            ])
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["dispatch_mode"], "subgroup_fused")

            req_path.write_text(
                json.dumps({
                    "batch": 1,
                    "channels": 64,
                    "num_groups": 8,
                    "spatial_elements": 64,
                    "extra": 1,
                }),
                encoding="utf-8",
            )
            code, _, err = self._run_cli([
                "groupnorm",
                "--request-file", str(req_path),
                "--json",
            ])
            self.assertEqual(code, 2)
            self.assertTrue(err.startswith("ERROR: "))

    def test_cli_human_summary_is_ascii(self) -> None:
        code, out, err = self._run_cli(["dropin", "--target", "llama-mtmd"])
        self.assertEqual(code, 0, err)
        self.assertTrue(out.isascii())
        self.assertIn("target=llama-mtmd", out)
        self.assertIn("lib=libggml-vulkan.so", out)
        self.assertTrue(math.isfinite(mp.HONEYKRISP_SHMEM_CAP_BYTES))

    def test_module_and_tests_strict_ascii_no_subprocess(self) -> None:
        for rel in ("tools/sandrune/multimodal_planner.py", "tools/sandrune/tests/test_multimodal_planner.py"):
            raw = Path(rel).read_bytes()
            self.assertTrue(raw.isascii(), f"{rel} contains non-ASCII bytes")
            tree = ast.parse(raw.decode("ascii"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name.split(".")[0], "subprocess")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotEqual(node.module.split(".")[0], "subprocess")
                elif isinstance(node, ast.keyword) and node.arg == "shell":
                    self.fail(f"{rel} passes shell= keyword argument")


if __name__ == "__main__":
    unittest.main()
