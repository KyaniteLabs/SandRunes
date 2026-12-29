# Sandrune Moonshot M3 Phase 1 Report: Geometric KV Cache vs. Existing Rotated KV

**Verdict (Phase 1 Kill Gate): CONDITIONAL PASS (ASTRA 6.3 SIGNED OFF: 0 P0, 0 P1, 3 P2 REMEDIATED) -- 3 Phase 2 targets advance; 5 pruned/falsified lines remain closed.**
Zero FlashAttention C++ or GLSL files were modified in Phase 1.

**BLUF:** Sandrune's existing per-block `QK=32` rotated KV cache (`src/llama-kv-cache.cpp` H128/H64 + `Q4_0`/`IQ4_NL`) already outperforms uniform block-128 spherical geometry on well-behaved hybrid models (`LFM3-1.7B`), but breaks down on models with severe early-layer Key logit sensitivity (`Qwen3-4B`, `L00` wide channel RMS ratio `345.56x` / `pilot_v1` `347.4x`, `delta_kld = 1.113503`). Adding calibration-fitted diagonal equilibration (`D_K = (E[K^2]/E[Q^2])^{1/4}`, `D_V = E[V^2]^{1/4}`) and component-selective layer targeting resolves the outlier bottleneck while cutting KV bytes:

1. **Zero-shader-change win at `4.500 bpb` (`equil_sandrune_rot_iq4_nl`):** Cuts Qwen3-4B held-out KLD **3.2x-3.9x** vs `sandrune_rot_q4_0` (`0.06435 -> 0.01638` at 4K; `0.05868 -> 0.01812` at 8K) and **4.8x-5.9x** vs `sandrune_rot_iq4_nl` (`0.09684 -> 0.01638`; `0.08773 -> 0.01812`), while matching existing `sandrune_rot_iq4_nl` within `<= 0.00131` nats (~`0.0013`, `0.0013071` at 8K) on LFM3-1.7B (`4K/8K/16K`). Keeps existing Vulkan FA inner loops (`0` extra shmem, `0` extra GPRs); charges `+128` pre-FWHT mul ops per head because Q/K RMSNorm (`src/models/qwen3.cpp:102`, `src/models/lfm3.cpp:111`) sits between projection and RoPE.
2. **Sub-4-bit selective winner at `<= 3.50 bpb` (`selective_sens_safe_iq4_eq2_le3.5b`):** Protects every measured `safe=false` KV component at `equil_sandrune_rot_iq4_nl` (`4.500 bpb`) while compressing `safe=true` components to `geom_equil_rht_sph_3b`/`2b` (`3.469 bpb` Qwen3; `3.439/3.443/3.446 bpb` exact and `3.423/3.434/3.441` padded LFM3). Beats EVERY uniform `3.500 bpb` baseline (`u3_qk32`, `ll3_qk32`, `equil_sandrune_rot_ll3_qk32`, and matched-rotation `equil_rht_ll3_qk32`) on **both** models across all context lengths (`4K/8K/16K`) and all strata (`prose_long`, `code_long`, `retrieval_long`) at fewer bytes, restoring Qwen3 8K NIAH from `4/10` (`ll3_qk32`) to `10/10` and hitting `0.06445` vs `0.05868` KLD for `rot_q4_0` (`-22.9%` KV bytes). Also note `asym_k_eq_iq4_v_eq_sph3` (`3.8125 bpb`, `-15.3%` KV) reaches `0.02655 / 0.02707` KLD on Qwen3 (`2.2x-2.4x` lower KLD than `rot_q4_0`).
3. **Ultra-low-bit lattice candidate at `2.125 bpb` (`geom_equil_d4_2b`):** 255-point antipodal 4D D4 lattice VQ (`1,020 B` `i8vec4` LUT, byte-aligned `2.0` ALU ops/elem, positive roofline speedup on all 5 GPUs: `1.21x` M1 Pro, `1.76x` RTX 2060, `2.06x` L4, `1.02x` Steam Deck, `1.45x` Intel Arc) beats `sandrune_rot_ll2_qk32` (`2.500 bpb`) across both models and all context lengths at `15%` fewer bytes (`0.2168/0.2598/0.3406` vs `0.2971/0.2896/0.4007` on LFM3; `0.4201/0.5628` vs `1.8498/2.3173` on Qwen3), and beats `geom_equil_rht_sph_2b`. **Phase 2 prerequisite:** evaluate `geom_equil_d4_2b` on NIAH/MCQ before kernel work (wide sweep measured KLD/PPL/Top-1 only on `2b` arms).

---

## 1. Problem Solved & Architectural Diagnosis (Surgeon Mode / Law 23)

Sandrune's baseline rotated KV path (`src/llama-kv-cache.cpp:304`, `fwht.comp`, `flash_attn_dequant.glsl`) applies Sylvester Hadamard `H128` to Keys/Queries and paired `H64` to Values/Outputs, then quantizes blocks of `32` elements (`QK=32`) to `Q4_0` or `IQ4_NL` (`4.500 bpb` = `72 B` per 128-element vector).

That uniform design encounters two distinct architectural failure regimes:
- **Regime A (Severe early-layer Key outliers -- `Qwen3-4B`, 36 layers / 72 components):** In `wide_v1_qwen3/wide_results.json` (`calibration_summary`), `layer_00_k` shows a `345.56x` channel RMS max/min ratio (`347.4x` in `pilot_v1`), and in `sensitivity_map_qwen3.json`, head-probe logit RMSE spans `[5.310..14.194]` with `delta_kld = 1.113503` nats (`211x` the model median `0.005263`). All `18` `safe=false` components (`> 0.012493`) are Key tensors; all `36` Value tensors are `safe=true` (`layer_29_v = 0.000880`). Plain FWHT without diagonal equilibration cannot absorb the Q*K dynamic range mismatch, causing un-equilibrated 3b/2b RHT and `ll3/ll2_qk32` to collapse (`KLD = 0.663-2.317`, 8K NIAH `4/10 -> 0/10`).
- **Regime B (Hybrid partial-RoPE + SWA `LFM3-1.7B`, 11 attention layers: 6 full partial-RoPE + 5 sliding=256 / 22 components):** Raw channel RMS max/min dynamic range is distinct from measured logit sensitivity (`delta_kld` / head-probe RMSE): in `wide_v1/wide_results.json`, `LFM3` actually records extreme raw channel RMS ratios from near-zero channels (`L02 = 29,731.61x`, `L16 = 38,804.97x`, `L18 = 50,318.16x`, `L22 = 30,034.43x`), yet logit sensitivity concentrates sharply in early `L02` (`layer_02_k = 0.277279`, `layer_02_v = 0.142802`), `L06` (`0.069324`/`0.052597`), `L04_K` (`0.057915`), and `L14_K` (`0.049185`), while deeper layers (`L18_K = 0.001354`, `L18_V = 0.001008`) sit >200x lower despite high RMS ratios. On `LFM3`, existing `QK=32` block scaling still beats uniform block-128 radial normalization (`geom_equil_rht_sph_4b` loses `2.3x` to `sandrune_rot_iq4_nl`, `0.06009` vs `0.02625` at 16K). Matched-rotation ablation (`equil_sandrune_rot_ll3_qk32` `0.06928` vs `equil_rht_ll3_qk32` `0.06978` vs `geom_equil_rht_sph_3b` `0.10039` at 8K) isolates the root cause cleanly to `QK=32` scale granularity rather than random signs vs FWHT.

---

## 2. Disjoint Experimental Provenance & Audit Integrity

| Run ID | Model(s) | GPU / Peak VRAM | Wall / Active / Util | Audit & Overlap Checks | Artifact SHA-256 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pilot_v1` | `lfm3`, `qwen3` (4K) | NVIDIA L4 / 11.923 GiB | 767.75s / 709.39s / 92.4% | `passed=True`, `identity_diff=0.0`, 0 issues | `9d97862aa719b69e6cd3f1b037625f571501edb837bb899e279cc826b8fa0bec` (`pilot_results.json`) |
| `wide_v1` | `lfm3` 4K/8K/16K (100%); `qwen3` partial | NVIDIA L4 / 14.219 GiB | 2958.44s / 1974.13s (lfm3) / 98.12% | `lfm3`: `stopped=False`, 0 `lfm3` issues, `calib_eval=0`, `cross_seq=0`, `skip=8192` | `06f805ccf2dc8750c69f32b83e38d971c953f6cc25f3b4437cc27b3d71ccd728` (`wide_results.json`) |
| `wide_v1_qwen3` | `qwen3` 4K/8K (100%) | NVIDIA L4 / 14.219 GiB | 2686.46s / 2648.72s / 98.6% | `passed=True`, `stopped=False`, 0 issues, `calib_eval=0`, `cross_seq=0`, `skip=8192` | `75eb33c7b7d627abe570161f7ca4efce7ee0e34d352ff239e4207c5887613f7c` (`wide_results.json`) |
| `roofline` | 32 codecs (5 GPUs) | Analytical (`kv_len=8192, GQA=4`) | N/A (`preflight` + `16/16` tests pass) | Self-consistent `t_q4/t_cand`; `vulkan_fa_compiled_verified=False` | `efbd9451819edb683bcc44d4d8e73b30c6010adf379c8d2e67eb0b7e75e7d294` (`roofline_report.json`) |

All datasets come strictly from Parquet sources (`Salesforce/wikitext` train vs test, `codeparrot/codeparrot-clean-valid` SHA-256 even/odd parity, held-out `zai-org/LongBench-v2`, and real-haystack NIAH). `wide_confirm` skips pilot's first 8,192 tokens, uses disjoint streaming offsets across `4096`/`8192`/`16384`, shifts MCQ slicing past pilot's first 6 documents (`n=12`), and samples fresh NIAH needles (`n=10`, 2 repeats x 5 depths).

---

## 3. Confirmed Results vs. Existing Rotated KV (`wide_v1` & `wide_v1_qwen3`)

### 3.1 `Qwen/Qwen3-4B` (`wide_v1_qwen3`: 9 windows/ctx, 12 MCQs, 10 NIAHs)

`identity` reference: `ppl_ref = 6.3511` (`4K`) / `6.2633` (`8K`), `MCQ = 5/12` (`4K`) / `4/12` (`8K`), `NIAH = 10/10` (`4K` & `8K`).

| Codec / Schedule | bpb | 4K KLD (p95) | 8K KLD (p95) | 8K Prose / Code / Retr KLD | 4K / 8K dPPL | 4K / 8K MCQ | 4K / 8K NIAH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `equil_sandrune_rot_iq4_nl` | **4.500** | **0.01638** (0.0560) | **0.01812** (0.0578) | 0.0169 / 0.0167 / 0.0208 | +0.053 / +0.062 | 4/12 / 5/12 | 10/10 / 10/10 |
| `equil_rc_sandrune_rot_iq4_nl` | 4.500 | 0.02188 (0.0745) | 0.01946 (0.0650) | - | +0.055 / +0.062 | 5/12 / 3/12 | 10/10 / 10/10 |
| `equil_sandrune_rot_q4_0` | 4.500 | 0.02038 (0.0747) | 0.02350 (0.0802) | - | +0.069 / +0.058 | - | - |
| `sandrune_rot_q4_0` (baseline) | 4.500 | 0.06435 (0.2370) | 0.05868 (0.2192) | 0.0915 / 0.0415 / 0.0431 | +0.330 / +0.187 | 4/12 / 4/12 | 10/10 / 10/10 |
| `sandrune_rot_iq4_nl` (baseline) | 4.500 | 0.09684 (0.3862) | 0.08773 (0.3509) | 0.1573 / 0.0570 / 0.0489 | +0.245 / +0.097 | 6/12 / 6/12 | 10/10 / 10/10 |
| `norot_q4_0` | 4.500 | 0.10307 (0.4168) | 0.09628 (0.3770) | - | +0.468 / +0.377 | - | - |
| `geom_equil_rht_sph_4b` | 4.125 | 0.03486 (0.1310) | 0.03931 (0.1384) | - | +0.240 / +0.313 | 3/12 / 5/12 | 10/10 / 10/10 |
| `asym_k_eq_iq4_v_eq_sph3` | **3.8125** | **0.02655** (0.1006) | **0.02707** (0.0947) | 0.0279 / 0.0248 / 0.0285 | +0.062 / +0.097 | 5/12 / 4/12 | 10/10 / 10/10 |
| `selective_sens_safe_iq4_eq2_le3.5b` | **3.469** | **0.06004** (0.2344) | **0.06445** (0.2460) | 0.0753 / 0.0574 / 0.0607 | +0.161 / +0.209 | **5/12 / 6/12** | **10/10 / 10/10** |
| `equil_sandrune_rot_ll3_qk32` | 3.500 | 0.09204 (0.3815) | 0.09891 (0.3924) | 0.1137 / 0.0821 / 0.1009 | +0.368 / +0.339 | 3/12 / 4/12 | 10/10 / 10/10 |
| `equil_rht_ll3_qk32` | 3.500 | 0.09299 (0.3739) | 0.09788 (0.3939) | - | +0.486 / +0.526 | 2/12 / 6/12 | 10/10 / 10/10 |
| `selective_surgical_top_le3.5b` | 3.498 | 0.09701 (0.3892) | 0.10422 (0.4157) | - | +0.357 / +0.385 | 3/12 / 4/12 | 10/10 / 10/10 |
| `geom_equil_rht_sph_3b` | 3.125 | 0.12110 (0.4923) | 0.13248 (0.5442) | 0.1473 / 0.1225 / 0.1277 | +0.482 / +0.595 | 4/12 / 5/12 | 10/10 / 10/10 |
| `sandrune_rot_u3_qk32` (baseline) | 3.500 | 0.36745 (1.6464) | 0.35739 (1.5728) | - | +1.640 / +1.497 | 4/12 / 3/12 | 10/10 / 10/10 |
| `sandrune_rot_ll3_qk32` (baseline) | 3.500 | 0.66321 (3.0643) | 0.81047 (3.7871) | 1.4103 / 0.4929 / 0.5282 | +3.438 / +4.892 | 3/12 / 6/12 | 7/10 / **4/10** |
| `geom_rht_spherical_3b` | 3.125 | 1.02490 (4.9424) | 1.58188 (7.4029) | - | +7.185 / +16.303 | - | - |
| `geom_equil_d4_2b` | **2.125** | **0.42008** (1.8522) | **0.56275** (2.4652) | 0.7678 / 0.4469 / 0.4736 | +2.408 / +3.381 | - (P2 req) | - (P2 req) |
| `equil_sandrune_rot_ll2_qk32` | 2.500 | 0.45116 (1.9138) | 0.56039 (2.3866) | - | +1.957 / +2.819 | - | - |
| `geom_equil_rht_sph_2b` | 2.125 | 0.95890 (3.7407) | 1.09637 (4.2051) | - | +6.543 / +8.438 | - | - |
| `sandrune_rot_ll2_qk32` (baseline) | 2.500 | 1.84978 (6.6785) | 2.31727 (7.9343) | 3.2628 / 1.9172 / 1.7718 | +21.062 / +37.442 | 4/12 / 4/12 | **0/10 / 0/10** |

### 3.2 `LiquidAI/LFM3-1.7B` (`wide_v1`: 9 windows/ctx at 4K/8K/16K, 12 MCQs & 10 NIAHs at 4K/8K)

`identity` reference: `ppl_ref = 11.0823` (`4K`) / `11.8748` (`8K`) / `13.6903` (`16K`), `MCQ = 2/12` (`4K` & `8K`), `NIAH = 9/10` (`4K`) / `8/10` (`8K`).

| Codec / Schedule | bpb (exact / pad at 16K) | 4K KLD | 8K KLD | 16K KLD (p95) | 16K Prose / Code / Retr KLD | 16K dPPL | 4K / 8K NIAH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `equil_rc_sandrune_rot_iq4_nl` | 4.500 | **0.01548** | **0.01633** | **0.02609** (0.0564) | - | +0.078 | 9/10 / 8/10 |
| `sandrune_rot_iq4_nl` (baseline) | 4.500 | 0.01564 | 0.01634 | 0.02625 (0.0598) | 0.0313 / 0.0220 / 0.0254 | +0.257 | 9/10 / 8/10 |
| `equil_sandrune_rot_iq4_nl` | 4.500 | 0.01571 | 0.01764 | 0.02694 (0.0549) | 0.0293 / 0.0204 / 0.0311 | +0.146 | 9/10 / 8/10 |
| `equil_sandrune_rot_q4_0` | 4.500 | 0.01913 | 0.02143 | 0.03092 (0.0726) | - | -0.017 | - |
| `sandrune_rot_q4_0` (baseline) | 4.500 | 0.02155 | 0.02153 | 0.03644 (0.0803) | 0.0378 / 0.0296 / 0.0419 | +0.192 | 9/10 / 8/10 |
| `geom_equil_rht_sph_4b` | 4.125 | 0.03585 | 0.03754 | 0.06009 (0.1560) | - | +0.182 | 9/10 / 8/10 |
| `selective_sens_safe_q8_eq3_le4.5b` | 4.356 / 4.338 | 0.03613 | 0.04185 | 0.05257 (0.1731) | - | +0.236 | 9/10 / 9/10 |
| `asym_k_eq_iq4_v_eq_sph3` | 3.8125 | 0.05315 | 0.04551 | 0.06507 (0.1746) | 0.0823 / 0.0504 / 0.0625 | -0.145 | 9/10 / 8/10 |
| `selective_surgical_top_le3.5b` | **3.471 / 3.477** | 0.04917 | **0.05347** | **0.06957** (0.2255) | - | +0.397 | 9/10 / 8/10 |
| `selective_sens_safe_iq4_eq2_le3.5b` | **3.446 / 3.441** | **0.04763** | 0.05477 | 0.07072 (0.2212) | 0.0907 / 0.0455 / 0.0760 | +0.381 | **9/10 / 9/10** |
| `equil_sandrune_rot_ll3_qk32` | 3.500 | 0.07138 | 0.06928 | 0.10428 (0.3041) | 0.1351 / 0.0734 / 0.1043 | +0.806 | 8/10 / 8/10 |
| `equil_rht_ll3_qk32` | 3.500 | 0.06665 | 0.06978 | 0.10678 (0.2941) | - | +0.309 | 8/10 / 8/10 |
| `sandrune_rot_ll3_qk32` (baseline) | 3.500 | 0.07037 | 0.06964 | 0.11454 (0.3220) | 0.1338 / 0.0860 / 0.1238 | +0.477 | 9/10 / 8/10 |
| `sandrune_rot_u3_qk32` (baseline) | 3.500 | 0.07942 | 0.08836 | 0.12571 (0.3646) | - | +0.687 | 9/10 / 8/10 |
| `geom_equil_rht_sph_3b` | 3.125 | 0.09262 | 0.10039 | 0.13551 (0.4058) | 0.1768 / 0.1006 / 0.1292 | +0.236 | 9/10 / 9/10 |
| `geom_equil_d4_2b` | **2.125** | **0.21680** | **0.25976** | **0.34060** (1.2001) | 0.4412 / 0.2295 / 0.3511 | +2.087 | - (P2 req) |
| `geom_equil_rht_sph_2b` | 2.125 | 0.26324 | 0.27260 | 0.35968 (1.2320) | - | -0.506 | - |
| `sandrune_rot_ll2_qk32` (baseline) | 2.500 | 0.29713 | 0.28958 | 0.40071 (1.3435) | 0.4194 / 0.2168 / 0.5659 | +2.293 | 8/10 / 8/10 |

Note on LongBench-v2 MCQ: On LFM3-1.7B, `identity` itself scores near random guess (`2/12`), while on Qwen3-4B (`identity` `5/12` @ 4K, `4/12` @ 8K) `selective_sens_safe_iq4_eq2_le3.5b` reaches `5/12` and `6/12` (matching/exceeding BF16 identity on 12 MCQs; `eval_m3.py` loads `torch.bfloat16`). Note also on 2-bit: `geom_equil_d4_2b` beats `sandrune_rot_ll2_qk32` and `geom_equil_rht_sph_2b`, while slightly trailing `equil_sandrune_rot_ll2_qk32` on Qwen3 8K (`0.56275` vs `0.56039`).

---

## 4. Analytical Vulkan FlashAttention Roofline (`kv_len=8192, GQA=4`)

All figures below come from `roofline_report.json` (`base_fa_scalar_shmem_bytes = 10,440 B`, `status = analytical_estimate_pending_compiled_spirv`).

| Codec | KV B/tok | Extra Shmem (B) | Dequant ALU/elem | Q Online Ops/head | M1 Pro | RTX 2060 | L4 | Steam Deck | Intel Arc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sandrune_rot_q4_0` | 144.0 | 0 | 2.0 | 1,664 | 1.000x | 1.000x | 1.000x | 1.000x | 1.000x |
| `equil_sandrune_rot_iq4_nl` | 144.0 | 0 | 2.5 | 1,792 | 1.000x | 1.000x | 1.000x | 0.975x | 1.000x |
| `sandrune_rot_ll3_qk32` | 112.0 | 16 | 3.2 | 1,664 | 1.015x | 1.276x | 1.276x | 0.915x | 1.213x |
| `equil_rht_ll3_qk32` | 112.0 | 16 | 3.2 | 1,920 | 1.015x | 1.276x | 1.276x | 0.915x | 1.213x |
| `geom_equil_rht_sph_3b` | 100.0 | 16 | 3.9 | 1,920 | **0.927x** | 1.353x | 1.423x | **0.863x** | 1.109x |
| `geom_equil_d4_2b` | 68.0 | 1,020 | 2.0 | 1,920 | **1.211x** | **1.761x** | **2.055x** | **1.022x** | **1.446x** |
| `geom_d4_lattice_3b` | 100.0 | 15,844 | 2.5 | 1,792 | 1.121x | 1.423x | 1.423x | 0.975x | 1.339x |
| `geom_d4_lattice_4b` | 132.0 | 252,484 | 18.0 | 1,792 | shmem fail | shmem fail | shmem fail | shmem fail | shmem fail |
| `geom_polar_recursive_3b` | 111.25 | 512 | 36.0 | 1,792 | 0.187x | 0.275x | 0.714x | 0.237x | 0.225x |
| `geom_rht_turbo_prod_3b` | 102.0 | 288 | 5.0 | 34,560 | 0.811x | 1.185x | 1.392x | 0.788x | 0.971x |

Two critical hardware caveats hold for Phase 2 planning:
1. **3-bit Spherical ALU limit on AGX and RDNA2:** On Apple M1 Pro (`2.6` ALU TOPS) and AMD Steam Deck (`1.6` ALU TOPS), non-byte-aligned 3-bit bitfield extraction plus LUT indexing (`3.9` ALU ops/elem) pushes `geom_equil_rht_sph_3b` into the compute-bound regime (`0.927x` and `0.863x` vs `Q4_0`), while discrete/high-ALU GPUs (`L4` `1.423x`, `RTX 2060` `1.353x`, `Intel Arc` `1.109x`) still gain from bandwidth savings. Heterogeneous `selective_sens_safe_iq4_eq2_le3.5b` mixes per-layer pipelines at `Q4_0/IQ4_NL` speed on unsafe layers and `3b/2b` speed on safe layers.
2. **Pre-FWHT equilibration scaling is explicit runtime math:** Because per-head RMSNorm sits between projection and RoPE (`src/models/qwen3.cpp:102`, `src/models/lfm3.cpp:111`), nonuniform `D_K` cannot fold zero-cost into `q_proj`/`k_proj`; runtime implementation requires an elementwise vector scale on Query (`+128` FLOPs) and Key before FWHT, and on V/O.

---

## 5. Constitution Article 23 Kill / Prune Accounting

| Line / Variant | Verdict | Article 23 Tag | Measured Root Cause & Silicon Scope | Residual Localization & v(N+1) Plan |
| :--- | :---: | :---: | :--- | :--- |
| `geom_polar_recursive_{4b,3b,2b}` | **KILLED** | **Type I** | Mathematical & ALU roofline bound: 127 recursive 2D polar trig reconstructions per vector (`36.0` ALU ops/elem) yield `0.187x-0.714x` decode slowdowns across all 5 GPU architectures while losing KLD to `sandrune_rot` at equal bpb (`pilot_v1`). | Failed worst on Qwen3 `prose_long` (`KLD = 3.237-5.964`), whereas LFM3 `retrieval_long` held `0.092` at 3b. Wall is mathematical/hardware ALU per-element on GPUs; line closed. |
| `geom_d4_lattice_4b` | **KILLED** | **Type I** | Hardware shared-memory wall: enumerated 4-bit D4 antipodal LUT requires `63,121 x i8vec4 = 252,484 B`, exceeding GPU shared memory limits (`32-64 KiB` on Apple AGX, Turing, Ada, RDNA2, Intel Xe) by `4x-8x`. | Cannot fit any target GPU shared memory limit at practical occupancy; mathematical cardinality wall (`63,121` shells through `R^2 = 160`) closes `4b` LUT path. |
| Uniform block-128 Spherical on LFM3 | **PARKED (uniform)** | **Type I** | Quantization block-granularity limit vs `QK=32`: matched-rotation ablation proves RHT vs FWHT differs `<1%` (`0.06978` vs `0.06928` at 8K), whereas 1 radial scale per `128` elements loses `1.3x-2.3x` KLD against 1 scale per `32` elements (`0.06009` vs `0.02625` at 16K) on low-outlier models. | Localized failure: LFM3 `layer_02_k` (`0.277`) and `prose_long` suffered under uniform 128-element scaling, whereas Qwen3 layers gained `1.88x-6.20x` vs baseline. Replaced uniform mode with component-selective targeting (`selective_sens_safe_*`). |
| `geom_rht_turbo_prod` / `geom_equil_turbo_prod` | **KILLED (this impl)** | **Type II** | Defect in 1-bit Gaussian QJL residual estimator: variance `[(pi/2)||q||^2 ||r||^2 - (q^T r)^2]/D` injects heavy logit noise into softmax, causing `2.350x` LFM3 (`0.2239` vs `0.0953`) and `3.787x` Qwen3 (`0.4297` vs `0.1135`) KLD regression at 3b plus `32,768` extra `Pi@Q` FMAs/head. | Failing slice: Qwen3 early Key layers (`layer_00_k`, `KLD = 4.51-8.31`, early-aborted on `prose_long` and `code_long`), while LFM3 deeper safe layers (`layer_18_v`) stayed intact. v(N+1): do not revisit unless replacing 1-bit sign projection with multi-bit variance-reduced residual codes, gated by early-abort gauge `KLD > 2.0` nats across `>= 2` strata and applied selectively to `safe=true` layers only. |
| `geom_d4_lattice_3b` / `geom_split_rope_nope` | **PRUNED** | Cost / Pruned | `D4-3b` (`15,844 B` LUT) drops AGX to 1 WG/core (`26.3 KiB` total shmem) while `selective_sens_safe_iq4_eq2_le3.5b` beats it on quality without extra LUTs; `split_rope_nope` lost to full-128 RHT on LFM3 partial-RoPE layers at `pilot_v1` (KLD `0.0426` vs `0.0410` at 4b). | Keep pruned in favor of `D4-2b` (`1,020 B` LUT, higher GPU speedup) and component-selective schedules. |

---

## 6. Recommended Gated Phase 2 Sequence (Zero C++/GLSL Modified in Phase 1)

1. **Pre-req GGUF & Runtime Verification (`equil_sandrune_rot_iq4_nl`):** Measure real offline calibration (`D_K`/`D_V` stored per tensor/head in GGUF metadata or sidecar) plus Vulkan pre-FWHT scaling shader cost inside `llama.cpp`/`Sandrune` on `Qwen3-4B` (`ggml/src/ggml-vulkan/ggml-vulkan.cpp` + `test-backend-ops`).
2. **Task Gate for `geom_equil_d4_2b`:** Run `LongBench-v2` MCQ and NIAH (`4K/8K`) specifically on `geom_equil_d4_2b` and verify 8b uint32-packed 255-entry LUT codegen compiles with zero register spills under `SANDRUNE_PROF=1` on Honeykrisp AGX before landing any `D4-2b` FlashAttention kernel.
3. **Component-Selective KV Cache API:** Prototype per-layer `safe=false` (`IQ4_NL` / `Q8_0`) + `safe=true` (`Sph-3b` / `D4-2b`) KV type assignment in `llama-kv-cache.cpp` driven by calibration sensitivity maps.

## 7. Independent Check-and-Balance Audit Status (Astra 6.3)

- **Pre-Colab Math & Fairness Audit (Completed & Remediated):** `gpt-6.3-astra` (`reasoningEffort="high"`) audited `codecs.py`, `eval_m3.py`, and `roofline_vulkan_fa.py`; all 11 findings were fixed and verified (`16/16` unit tests pass on a Linux x86_64 host).
- **Pre-Wide Real-Surface Audit (Completed & Remediated):** `gpt-6.3-astra` (`reasoningEffort="high"`) audited `pilot_v1` real outputs and v2 schedules; all 7 real-trigger findings were fixed before launching `wide_v1` and `wide_v1_qwen3`.
- **Final Phase 1 Kill-Gate Sign-Off (CONDITIONAL PASS -- Verified on Secondary Review Host):** `gpt-6.3-astra` (`reasoningEffort="high"`) completed full read-only Phase 1 sign-off on commit `991b1a13c0b2985dd9faf03a235a0ee9f085cdcf` on an independent review host.
  - **Verified PASS (`0 P0, 0 P1, 3 P2`):** `27` files (`0` `ggml/`/`src/` edits), `4/4` SHA-256 hashes, `356/356` table values, `118/118` quality rows, `66/66` task pairs, `0.0` identity parity, `0` calibration/eval intersections (`LFM3 6/27`, `Qwen3 6/18`), `160/160` analytical roofline outcomes reproduced, and `60/60` stratum KLD wins for `selective_sens_safe_iq4_eq2_le3.5b`.
  - **Candidate Rulings:** `equil_sandrune_rot_iq4_nl` -> **ADVANCE**; `selective_sens_safe_iq4_eq2_le3.5b` -> **ADVANCE**; `geom_equil_d4_2b` -> **ADVANCE TO TASK GATE ONLY** (requires NIAH/MCQ eval before kernel work; analytical roofline numbers are not hardware measurements).
  - **All 3 P2s Remediated Here:** `P2-1` (pilot `347.4x` vs wide `345.56x`, plus LFM3 `L02` `29,731.61x` channel RMS dynamic range vs logit sensitivity separation in Section 1), `P2-2` (LFM3 8K IQ4 diff `<= 0.00131` / `0.0013071` and BF16 identity precision in BLUF/Section 3.2), and `P2-3` (commit-bound `preflight_check.py` + `org-run-gate.py check-kill` transcript archived in `tools/sandrune/m3_geom_kv/receipts/phase1_preflight_receipt.txt`).
