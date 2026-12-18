# SandRunes Historical Kernel & Hardware Falsifications

Disclosed reference for `AGENTS.md` §5. Consult before proposing changes to Vulkan SoA layouts, FlashAttention, `GATED_DELTA_NET`, Metal TG-LUTs, or vendor-specific tile heuristics so already-falsified experiments are not repeated without new silicon evidence.

## `v0.7` Baseline 1 Empirical Falsifications
- *Type I (Silicon Wall):* `Q6_K_SB8` (`1,680 B`, nested struct `b[8]`) hits L1/L2 locality degradation in NVIDIA Turing `mul_mm` (`6.52 vs 9.55 TFLOPS` scalar, `9.11 TFLOPS -> 4.94 ms` `MMID`); gated OFF by default on NVIDIA (opt-in `GGML_VK_FORCE_Q6_K_SB8=1`) while winning strongly on Honeykrisp and Intel UHD.
- *Type II (Resolved):* `Q4_0_SB8 v1`/`v2` `K_PER_ITER=32` regressed multi-col (`-30%..-67%`) & DP4A `n=1` (`-2.2%`), resolved via `Q4_0_SB8_K8` in `v2`/`v2.1`; `Q2_K`/`Q3_K` multi-col spill (`255 GPR / 55 spills` AGX, `54.94 ms` Intel UHD) resolved via phased half-block split + FP16 pre-mul (`64/64` & `512/512` bit-exact) + Honeykrisp `cast_y_f16` (`3.10x` AGX, `3.36x` Intel UHD); `IQ4_XS` unweighted `H64` (`v1`) regressed coding KLD `+28.94%` on imatrixed models due to channel outlier variance, resolved in `v2` via Cauchy-Schwarz pooled diagonal scaling (`0.059970` Mean KLD, `64/64` chunks won).
- *Type II (Reverted):* `Q4_K`/`Q5_K` `NUM_COLS >= 4` phased B-split regressed `-27%..-50%` on Honeykrisp (`622.66 -> 936.61 us` `n=4`, `1,232.16 -> 2,477.65 us` `n=8`) because `cast_y_f16` was already active and `127/207` GPRs did not drop across `{}` scopes while B fetches doubled; cleanly reverted.

## `v0.7` `IQ4_NL_SB8` Empirical Falsifications
- *Type II (Resolved):* `IQ4_NL_SB8` `K_PER_ITER=32` / `MMVQ_USE_HOIST=1` serialized 16-entry LUT dependencies and register pressure, regressing `n=1` on Honeykrisp `0x6f` (`354.09` vs `342.34 us`) and Intel UHD (`3,714.93` vs `3,601.27 us`) and `n=4/8` Turing DP4A (`393.56` vs `293.76 us`); resolved across `n=1..8` via `IQ4_NL_SB8_K8` (`K_PER_ITER=8`) plus `NUM_COLS <= 2u` `qws`/`ds` hoisting (`75` GPRs `0` spills, `304.64 us` `n=1` M1 `0x6f`, `2.74 ms`/`5.26 ms`/`16.62 ms` `n=1/4/8` Intel UHD, `180.66 us`/`269.59 us`/`457.66 us` RTX 2060 DP4A).
- *Type II (Resolved):* Intel ANV `cast_y_f16` on AoS `IQ4_NL` regressed `n=8` (`53.69 -> 99.53 ms`) while accelerating `IQ4_NL_SB8` (`24.14 -> 16.62 ms`); gated `f16_b_type_intel` to `src0_soa == IQ4_NL_SB8` only.

## `v0.7` Cross-Vendor Roofline (`Beat 2`) Empirical Falsifications
- *Reverted FlashAttention probes:* `GGML_VK_AGX_FA_DOUBLE_BR=1` (`Br=32` prefill on Honeykrisp `0x6f`) hit `203` GPRs (up from `143`) and regressed `-17.7%..-45.5%`; `GGML_VK_INTEL_FA_STAGE=1` on Intel ANV `FA_SCALAR` regressed `-2.7x`; `GGML_VK_INTEL_FA_SG=1` on Intel ANV `FA_SCALAR` regressed `nr=1` `222.5 -> 237.0 us` and `nr=8` `1,440 -> 1,712 us`; `FA_COOPMAT1` `shmem_staging=1` for quantized KV on Honeykrisp `0x6f` regressed `nb=1` `-2.5%..-3.5%`; zero-`i2f` `flash_attn_dequant.glsl` regressed M1 `-1.5%..-3.2%` and ran flat on Intel ANV.
- *Reverted AGX `MXFP4` `n=1` `nr=4` (`agx_sg2_mult`):* Jumped from `71` to `95` GPRs on Honeykrisp `0x6f` and regressed `404.3 -> 543.36 us` (`-34.4%`); keep `agx_sg_mult*nr_mxfp4`.
- *Reverted removing `sh_smask`/`sh_smask16` TG-SRAM tables:* Runtime `bitCount` + shifts in `mul_mat_vec_iq2_xs.comp`, `mul_mat_vec_iq2_s.comp`, and `mul_mat_vec_iq3_s.comp` regressed M1 `0x6f` `n=1` by `-20%..-40%`.
- *Type II (Resolved):* Intel ANV non-DP4A `nr=2` for `IQ2_XS`, `IQ2_S`, `IQ3_S`, and `MXFP4` with `cast_y_f16` exceeded Gen9's 128-GRF budget under SIMD16 at `n=8`; capping `nr=1` at `n >= 5` while retaining `nr=2` at `n=3..4` resolved the regression.
- *Type II (Resolved):* Pure `f16vec2` accumulation in `Q5_0` overflowed FP16 on extreme activations (`|B| >= 16,384`); resolved via overflow-safe FP32 `fma` with `f16vec2` weight temporaries, Gen9 `nr_q50`, and disabling `4x` loop unrolling for `DATA_A_Q5_0` at `NUM_COLS >= 3u`.

## `v0.7` Cross-Vendor Roofline (`Beat 3` & `Batch 3`) Empirical Falsifications
- *Reverted NVIDIA Turing `cm1` `BK=64` `nv_sb_id_l` MoE tile:* Consumed `36,352 B` shared memory (`1` CTA/SM vs `2` CTAs/SM) and regressed `Q4_0_SB8 n=512`; replaced with `MM_WIDE_P16 ? 16u : 8u` (`19,456 B` SMEM = `2` CTAs/SM, `117` regs, `0` spills).
- *Resolved Intel Gen9 `MXFP4_SB16` `n=8` spill & `K_PER_ITER=32` / `e=254` zero-weight NaN:* Added `if (NUM_ROWS == 1u)` B-streaming, defaulted `MXFP4_SB16_K8`, and replaced `mxfp4_nib_val` with zero-`i2f` IEEE-754 bit construction emitting exact `0.0f` for `k==0`.
- *Resolved Mesa KosmicKrisp mixed `binding=0` struct aliasing & `MMID_BATCH` regression:* Eliminated mixed `data_a[...]` + `data_a_packed*[...]` reads across the 7 affected IQ/TQ shaders and scoped default `MMID_BATCH` to `ggml_vk_is_honeykrisp`.
- *Reverted `GGML_OP_GATED_DELTA_NET` in `ggml_vk_get_node_flops()`:* Triggered `908` submits instead of `10`, regressing RTX 2060 `n=512` `-65.9%`.
- *Resolved unsplit `gated_delta_net.comp` `sg=1` regression & rejected alternative GDN subgroup counts:* Split compile-time `#if USE_SLM_CHUNK` into `_slm` / `_nocluster_slm`; kept `sg=8` (NVIDIA) and `sg=16` (Intel).
- *Reverted unsafe FlashAttention probes on scalar `FA`:* Restricted `hsk/hsv <= 256` `shmem_staging=1` to `F16`/`F32` KV and guarded NVIDIA `FA_SCALAR` `4x split_k` with `std::max(HSK, HSV) <= 128` at `KV >= 16384`.

## `Dec 2026` Multi-Vendor Sweep (PRs `#93`-`#109`) Empirical Falsifications
- *Rejected `mmv_row_groups` in `mul_mat_vec_iq2_xxs.comp` / `mul_mat_vec_iq4_xs.comp` / `mul_mat_vecq.comp` on Steam Deck RDNA2:* Dropped occupancy and regressed `Qwen4-35B-A3B-IQ2XXS` `pp128` `-7.27%` and `tg64` `-2.66%`.
- *Rejected `simd_ballot` K-loop bit-plane pack, 8-entry ternary half-table LUT, `half` LUT overflow, and in-loop row branching in Apple Silicon Metal `Q1_0` matvec:* Shipped FP32-exact `float` 16-entry TG-LUT4 (`NSG=8, NR0=8, BLK=8, stride=17`, PR `#103`) for `+20.2%` on Apple7/Apple8 (and gated OFF on Apple9 in PR `#113`).
- *Rejected `Q2_0` Metal TG-LUT `stride=16` / `NR0=4`, `uint32_t`/`uchar4` shift-unpacking on Metal IQ2/IQ3, and inner-loop dynamic bounds on `IQ1_S` (PRs `#106`, `#108`).*
- *Rejected stock Honeykrisp unconditional `128x128` `tc[1]` override (`-6.2%` on `LFM3-1.7B pp128`, resolved via occupancy selector in PR `#107`).*
- *Rejected Steam Deck RDNA2 dense `k=14336` `IQ2_XXS`/`IQ2_S` `nr=4` and `GGML_VK_MOE_VEC_MAX_TPE=1`; scoped `mult=4, nr=8` LDS sharing strictly to `MUL_MAT_VEC_ID` with `default_max_tpe=2` (PR `#109`).*
- *Rejected `GGML_VK_FUSE_SWIGLU_MMV=1` on Intel UHD Gen9, `GEGLU_MMV` on Steam Deck RDNA2, `ROLL_SCALAR_K` on RDNA2 `BK=64`, `GATED_DELTA_NET` SLM on Apple M1 Pro Honeykrisp, `hsk > 128` `BR4` on Honeykrisp stock Mesa, and Metal Evolve `simdgroup_half8x8` (`f16acc=1` failed `nmse <= 1e-5`).*
