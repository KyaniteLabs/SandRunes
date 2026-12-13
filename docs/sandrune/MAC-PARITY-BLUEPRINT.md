# SandRunes Master Blueprint: Full Apple Silicon Hardware Parity on Omarchy Linux

**North Star:** Make Omarchy Linux on Apple Silicon (`M1`/`M2`/`M3`/`M4`) exploit the full Mac hardware for local AI inference across LLMs, VLMs, Audio/Speech, Embeddings, and Diffusion — closing the remaining hardware gap with macOS Metal / MLX on open drivers.

**Live Baseline Hardware Probed (`2026-12-10`):**
- **Machine:** MacBook Pro M1 Pro (`G13S C0`), `15 GiB` UMA (`168.6 GB/s` peak DRAM BW), `6` Firestorm P-cores (`3.04 GHz`) + `2` Icestorm E-cores (`2.06 GHz`), `28 MiB` L2, `16 KiB` pages.
- **OS / Driver:** Arch Linux ARM (Omarchy), `linux-asahi 7.2.12.asahi3-1`, `mesa 26.3.1-3` (`vulkan-asahi` / Honeykrisp `Vulkan 1.4.363`).
- **SandRunes Repo:** `the SandRunes repo root` (`v0.4.0`, `HEAD = 29cdf48`, `4,934 / 4,934` `test-backend-ops` PASS on `Vulkan0`).

---

## 1. Silicon Block Inventory: What macOS Uses vs What Linux Can Touch Today

| Silicon Block | macOS Stack | Omarchy / Asahi Linux (`7.2.12` + `Mesa 26.3.1`) | SandRunes Strategy |
| :--- | :--- | :--- | :--- |
| **AGX GPU (`G13S`–`G16`)** | Metal 3 (`MTLCompute`) | **Mature:** Vulkan 1.4 via Honeykrisp (`subgroup=32`, `32 KiB` TG SRAM, `FP16`/`INT8`/`dot4`, `BDA`, `push_descriptor`, `sync2`, `timeline`, `calibrated_timestamps`, `pipeline_executable_properties`) | **Primary compute engine (~85% of macOS parity).** Optimize every shader, fusion, quant, and dispatch path specifically for AGX. |
| **AGX `simdgroup_matrix` (`8×8` HW MMA)** | Metal `simdgroup_float8x8` / `half8x8` | **MISSING in Mesa 26.3.1:** `VK_KHR_cooperative_matrix` is NOT exposed yet. All prefill GEMM (`mul_mm`) & FlashAttention prefill fall back to scalar FP16/FP32 FMA. | **#1 driver-level gap.** Short-term: optimize scalar `s_warptile` + `split_k` + `B=6`/LUT4. Long-term: ship/contribute `VK_KHR_cooperative_matrix` in Mesa `asahi/agx`. |
| **Unified Memory (UMA, `168.6 GB/s`)** | Metal `newBufferWithBytesNoCopy` (instant zero-copy `mmap`) | **Partial:** Single coherent heap (`DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED`), **BUT** `VK_EXT_external_memory_host` is NOT exposed in Mesa 26.3.1. | Short-term: direct `pread` into `vkMapMemory` UMA buffers (eliminates 2× RAM copy spike). Long-term: `VK_EXT_external_memory_host` in Mesa Honeykrisp for instant `<0.5s` `mmap` loads. |
| **Firestorm/Icestorm CPU (`NEON dotprod/fhm`)** | Accelerate + `ggml-cpu` | **Mature:** Full `asimddp` + `asimdfhm` + `28 MiB` L2. | Zero-VRAM CPU-resident `Engram v2` tables, tokenizers, audio/image preproc, N-gram draft matching, and per-unit systemd cgroup orchestration. |
| **Apple AMX (M1–M3) / ARMv9 `SME` (M4+)** | Accelerate / BNNS | **M1–M3 AMX:** Undocumented, no mainline Linux driver (out-of-tree EL0 research only). **M4+ `SME`:** Standard ARMv9.2 ISA with mainline Linux support. | Skip undocumented M1–M3 AMX for production stability (AGX GPU beats AMX on LLM workloads anyway). Target standard ARMv9 `SME` cleanly for M4+ Macs. |
| **Apple Neural Engine (ANE)** | Core ML | **No mainline driver** (`linux-asahi 7.2.12` has no `/dev/ane*`; only experimental out-of-tree `eiln/ane` PoC). | Skip for LLM decode (ANE is FP16-only, rigid static shapes, lower BW utility than AGX). Track only as future optional low-watt offload for always-on Whisper/Wakeword. |
| **Apple Video Decode (`apple_avd`)** | VideoToolbox | **Loaded today:** `apple_avd` (`v4l2_h264`, `v4l2_vp9`) already active in kernel. | Free hardware video decode for VLM video-understanding and local video tooling pipelines. |

---

## 2. All Hardware & Software Levers (Ranked by Impact)

### Tier 1 — High-Impact Engine Levers (Pure `SandRunes` C++/GLSL, Zero Mesa/Kernel Fork Needed)

1. **Unify SandRunes Base with Latest `llama.cpp` (`+23` Architectures + `FP8` + `KLOP v2` + `Engram v2`)**
   - **Finding:** Current `SandRunes` (`ba8becb`, Dec 4) is missing **23 architectures** already present in `SandRunes unified llama.cpp branch` (`MiniCPM5_MOE`, `LFM3`, `Kokoro`, `Moshi`, `Zonos3`, `Mistral-Large-4`, `Kimi-K3.1`, `HY-V4-Flash`, `Clover-MoE`, `Inkling2/Loop`, `Ricursive`, `Clef-Omni`, etc.) plus `dequant_f8_e4m3.comp` (`FP8`) and `KLOP v2` / `Engram v2`.
   - **Payoff:** One single `SandRunes` engine powers EVERY modern model (including our `#1` `91.7%` coding model `MiniCPM5-15B-A2.5B`, `LFM3-Omni/VL/Audio`, and `Bonsai-27B-Q1_0`).

2. **Close the Massive `agx_sg_mult = 4` & `mul_mat_vecq` / `mul_mat_vec_id` Coverage Gap**
   - **Finding (verified in `ggml-vulkan.cpp` L3021–L3259):**
     - `mul_mat_vecq` and `mul_mat_vec_id` (`Q8_1` integer-dot path — the EXACT decode path used by `MiniCPM5-15B-Q4_K_M` and all `Q4_K`/`Q6_K`/`Q8_0`/`MXFP4` MoE models!) currently have **`agx_sg_mult = False` on 100% of quant types!**
     - In `mul_mat_vec` (`f32`/`f16`), **17 quant types** STILL lack `agx_sg_mult = 4`: `F32`, `F16`, `Q5_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `MXFP4`, `NVFP4`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, `PQ2_0`, `Q2_0`.
   - **Bandwidth Paradox Proof:** `MiniCPM5-15B-A2.5B-Q4_K_M` (`k=12/64`, `~2.15 GB/tok`) currently runs at **`28.5 t/s`** on `168.6 GB/s` M1 Pro (`~36%` of its `78.4 t/s` DRAM roofline) — slower than the `88 GB/s` Steam Deck (`37.8 t/s`).
   - **Target Payoff:** **`1.8×–2.8×` decode speedup** on MoE (`MiniCPM5-15B`: `28.5 → 55–70+ t/s`), `IQ`-quants, `Q5_K`, `MXFP4`/`NVFP4`, `BitNet TQ1_0/TQ2_0`, and `F16` VLMs/embeddings.

3. **Port Missing macOS Metal Graph Fusions to SandRunes Vulkan**
   - **Audit diff (`ggml-metal-fusion.cpp` vs `ggml-vulkan.cpp`):** Metal fuses 4 critical hot-path chains that Vulkan executes as separate kernels + memory round-trips + full pipeline barriers:
     - **`MOE_REDUCE`:** Fuses `MUL_MAT_ID` + router-weight `MUL` + expert sum `ADD_ID`/`SUM_ROWS` across `k=4..12` experts (cuts dispatch count and DRAM writes dramatically on `MiniCPM5`, `LFM2.5-24B`, `Qwen3/4-MoE`, `DeepSeek`, `Llama 4`).
     - **`MUL_MAT + ADD` (Residual Fusion):** Eliminates 2 barriers + 2 full hidden-state read/writes per transformer block (`80–128` dispatches saved per token!).
     - **`GDN_CACHE`:** Fuses GatedDeltaNet recurrent state update (`Qwen3.5`, `Qwopus3.5-4B`, `Kimi-Linear`).
     - **`ADD + RMS_NORM + MUL`:** Fuses residual add + norm + scale in one memory pass.

4. **Activate Native Honeykrisp Vulkan 1.4 Infrastructure Currently Unused (`0` Refs in `ggml-vulkan.cpp`)**
   - **Persistent `VkPipelineCache` (`$XDG_CACHE_HOME/sandrune/vk_pipeline_cache_*.bin`, default `~/.cache/sandrune/vk_pipeline_cache_*.bin`):** `0` refs today → eliminates multi-second NIR→AGX shader recompilation on every boot/model swap via atomic `.tmp.<pid>` + `rename()` persistence and self-healing reset on corrupt cache headers.
   - **`VK_KHR_push_descriptor`:** Supported by Honeykrisp 26.3.1, `0` refs today → eliminates per-dispatch descriptor-pool allocation/update churn on CPU during MoE & hybrid graphs.
   - **`VK_KHR_synchronization2`:** Supported by Honeykrisp 26.3.1, `0` refs today → tighter barrier scopes (fewer full compute-pipe flushes between independent ops like Q/K/V or Gate/Up projections!).

5. **Build `sandrune-prof` Using Native Honeykrisp Hardware Telemetry**
   - Honeykrisp 26.3.1 natively supports **`VK_EXT_calibrated_timestamps`** (`timestampPeriod = 1`, `64-bit`) AND **`VK_KHR_pipeline_executable_properties`**.
   - **Payoff:** Zero-distortion unserialized per-kernel GPU timeline (replaces `GGML_VK_PERF_LOGGER` which injected `+24%` false sync overhead) + direct inspection of compiled AGX register count, spill bytes, and occupancy on every SandRunes shader.

6. **Push 1-Bit / Sub-2-Bit (`Q1_0`, `TQ1_0`, `TQ2_0`, `IQ1_M`) from `32%` Toward `65%+` DRAM Roofline**
   - `Q1_0` achieves **`5.22×` (`B=8`) – `5.75×` (`B=4`, `1.01 TFLOPS`)** matvec speedup and **`15.53 t/s`** (`2.58×` vs upstream `6.03 t/s`) on `Bonsai-27B-Q1_0`, sitting at `~33%` of M1 Pro's `168.6 GB/s` bus (`~44 t/s` theoretical ceiling) because 8 bit-plane popcount passes are ALU-bound.
   - **Levers:**
     - `B=6` bit-planes (`25%` fewer popcount passes; measure KL-divergence gate vs `B=8`).
     - **`T-MAC` 4-bit LUT in AGX `32 KiB` threadgroup SRAM** (replaces bit-plane popcount with 16-entry LUT lookups — huge win for both `Q1_0` and `BitNet TQ1_0/TQ2_0`).
     - `BK=4` register blocking + `agx_sg_mult` + SB8-style SoA layout for `TQ1_0`/`TQ2_0`/`IQ1_M`.

7. **Zero-Bounce UMA Model Loading & 15 GiB Memory Discipline**
   - Without `VK_EXT_external_memory_host`, standard `llama.cpp` `mmap` + `vkBufferWrite` creates transient page-cache + Vulkan GEM double-residency (triggering zram thrashing or OOM on 15 GiB Macs for 9–11 GiB models).
   - **Lever:** Direct `O_DIRECT` / chunked `pread()` streaming straight into `vkMapMemory` on Honeykrisp's `HOST_VISIBLE|HOST_CACHED|DEVICE_LOCAL` heap (`memoryTypes[0]`) + `posix_fadvise(DONTNEED)` so model load never inflates Linux page cache.
   - **OS Integration (`sandrune-omarchy`):** Systemd user unit generator (`sandrune serve`) with automatic `MemoryHigh`/`MemoryMax`/`MemorySwapMax`/`OOMScoreAdjust=500` guardrails, AC/Battery inference profiles (`--profile auto|ac|battery`: `threads=6/batch=512` on AC vs `threads=4/batch=256` on battery), `sandrune waybar` + `sandrune-tui`, and `macsmc_hwmon` telemetry. *(Active CPU governor switching and heatpipe-wattage capping remain planned v1.0 roadmap items.)*

8. **Algorithmic / Serving Multipliers (Mac-class Latency & UX)**
   - **Speculative / MTP / Prompt-Lookup Decoding:** Native `MTP` (`Qwopus3.5`), `Eagle3`, `DFlash`, and zero-weight N-gram / edit-overlap drafting (massive `1.5×–3×` wall-clock gain on coding/agent loops where tokens repeat from context).
   - **Quantized KV Cache (`q8_0`, `q4_0`, `iq4_nl`) + Prefix Caching:** Fits `32K–64K` context inside `15 GiB` UMA without spilling into swap.
   - **UX (`sandrune` CLI & `sandrune-tui`):** Shipped in `tools/sandrune/sandrune` (`doctor`, `models`, `advise`, `waybar`, `bench`, `prof`, `serve` with `--moe-k`/`--loop`/`--loop-passes`/`--engram`/`--coopmat`, `preload`) + zero-dep curses dashboard `tools/sandrune/sandrune-tui` + Omarchy configs (`tools/sandrune/omarchy/`) + declarative recipes (`tools/sandrune/recipes/`). *(HF/GGUF `sandrune pull`, `sandrune run`, and `sandrune convert` are planned v1.0 roadmap items; `libggml-vulkan.so` preload works today via `sandrune preload`.)*

---

### Tier 2 — Driver & Upstream Mesa Levers (The Final Wall to 100% macOS Metal Parity)

9. **Mesa Honeykrisp `VK_KHR_cooperative_matrix` (`AGX simdgroup_matrix` 8×8 FP16/FP32)**
   - **Why it is the single biggest remaining gap vs macOS:** Without hardware MMA, Apple Silicon's `~5.2 TFLOPS` FP16 matrix pipes sit idle during prompt prefill (`pp512`–`pp8192`), FlashAttention prefill, Vision ViT encoders, Audio encoders, and Diffusion DiT/UNet.
   - **Expected Payoff:** **`2×–4×`** faster prefill, Vision/Audio encoding, and image generation across ALL Asahi/Omarchy Apple Silicon machines (`M1`–`M4`).
   - **Execution Path:** Prototype as a standalone Mesa `asahi/agx` MR (or SandRunes COPR/AUR `mesa-sandrune` preview package while upstreaming to Mesa).

10. **Mesa Honeykrisp `VK_EXT_external_memory_host`**
    - Enables true macOS Metal `newBufferWithBytesNoCopy` semantics: `<0.5s` cold model startup, instant multi-model hot-swapping, and zero duplicate RAM footprint.

---

## 3. Complete Model & Workload Compatibility Matrix

Because **SandRunes** owns both the **GGML Vulkan backend (`libsandrune` / `libggml-vulkan.so`)** and the **unified server/CLI**, every model family in the GGML ecosystem maps cleanly onto Apple Silicon Linux:

| Model Family | Representative Models (Incl. On-Disk) | Current SandRunes Status | Target Parity Status & Key Lever |
| :--- | :--- | :--- | :--- |
| **Dense LLMs** | `Llama 3/4`, `Qwen 2.5/3`, `Gemma 3/4`, `Mistral 3/4`, `SmolLM3` | Works (`Q4_K`/`Q6_K`/`Q8_0` tuned; `F16`/`Q5_K`/`IQ*`/`MXFP4` untuned) | Full quant `agx_sg_mult` + `MUL_MAT+ADD` fusion + `coopmat` prefill |
| **Sparse MoE LLMs** | **`MiniCPM5-15B`**, **`LFM2.5-24B`**, `Qwen3/4-MoE`, `DeepSeek V3/V4`, `GLM-5`, `Llama 4` | `MiniCPM5_MOE` missing in `ba8becb`; `mul_mat_vec_id` has `agx_sg_mult=False` | Rebase onto SandRunes unified llama.cpp branch + `agx_sg_mult` on `mul_mat_vecq_id` + `MOE_REDUCE` fusion (`28.5 → 55–70+ t/s` target) |
| **Hybrid / SSM / Linear Attn** | **`Qwopus3.5-4B`**, `Qwen3.5`, `LFM2`, **`LFM3`**, `Mamba2`, `RWKV7`, `Kimi-Linear` | `LFM3` missing; GDN wave-32 tuned, `GDN_CACHE` unfused | Rebase (`LFM3`) + `GDN_CACHE` fusion + `ssm_conv`/`ssm_scan` AGX subgroup tuning |
| **1-Bit & Ternary** | **`Bonsai-27B-Q1_0`**, `BitNet b1.58` (`TQ1_0`/`TQ2_0`), `IQ1_S`/`IQ1_M`, `PQ1_0`/`PTQ1_0` | `Q1_0` **`5.75×`** matvec win (`15.53 t/s`, `2.58×` vs upstream `6.03 t/s`); `TQ1_0` `+13.5%` | `B=6` tuning + extend SB8 popcount to `TQ1_0`/`TQ2_0`/`IQ1_M` |
| **Looped & Memory-Aug** | **`KLOP v2` (`.kloop`)**, **`Engram v2` (`.keng`)**, `Inkling2-Loop` | Only in `SandRunes unified llama.cpp branch` / `loop-v5`, not yet in SandRunes | Unify `.kloop` + `.keng` (CPU Firestorm L2 + AGX GPU) directly into SandRunes |
| **Multimodal VLM & Omni** | **`LFM3-Omni-2B`**, **`LFM3-VL-2B`**, **`LFM3-Audio-2B`**, `Qwen3-VL`, `Gemma4-VL`, `PaddleOCR` | `libmtmd` builds, `LFM3` missing, `F16`/`BF16` ViT encoder slow without `coopmat` | Rebase (`LFM3`) + `F16`/`BF16` `agx_sg_mult` + `conv2d` tuning + `coopmat` |
| **Speech-to-Text (ASR)** | **`whisper.cpp`** (`voxtype.service` already live on `M1 Pro host`!) | Works via stock `ggml-vulkan` | Drop-in `libsandrune` (`F16`/`Q5_0`/`Q8_0` + `conv1d` + `flash_attn` tuning) |
| **TTS & Real-Time Audio** | **`Kokoro`**, `Qwen3-TTS`, `PocketTTS`, **`Moshi`**, **`Zonos3`** | `Kokoro`/`Moshi`/`Zonos3` missing in `ba8becb` | Enabled automatically by SandRunes unified llama.cpp branch rebase + `conv_transpose_1d` AGX tuning |
| **Embeddings & Rerankers** | **`embeddinggemma-2`**, `nomic-bert`, `jina-bert-v3`, `modern-bert` | Works (scalar prefill) | `F16`/`Q8_0` `agx_sg_mult` + `coopmat` for batch embedding throughput |
| **Image / Video Diffusion** | **`stable-diffusion.cpp`** (Flux, SD3.5, Wan, Qwen-Image) | Works via stock `ggml-vulkan` (slow without `coopmat`) | Drop-in `libsandrune` + `conv2d`/`group_norm` tuning + `VK_KHR_cooperative_matrix` |
| **MLX / Safetensors Ecosystem** | Hugging Face `.safetensors` / MLX models | Not native (MLX requires macOS Metal API) | **Planned v1.0:** 1-command `sandrune convert` + `sandrune pull` / `sandrune run` (HF → GGUF + SandRunes SB8 repack) for MLX-like DX |

---

## 4. Phased Execution Roadmap (Verified Gate by Gate)

- **Phase 1 — Unified SandRunes Engine + Quant/MoE Sweep (`v0.1 → v0.2`, pure C++/GLSL, highest immediate ROI):**
  1. Rebase SandRunes's clean Honeykrisp + `Q1_0` SB8/popcount stack onto the latest `llama.cpp` / SandRunes unified llama.cpp branch base (`+23` archs: `MiniCPM5_MOE`, `LFM3`, `Kokoro`, `Moshi`, `Zonos3`, `FP8`, `KLOP v2`, `Engram v2`).
  2. Enable `agx_sg_mult` + Honeykrisp tuning across ALL `mul_mat_vec`, `mul_mat_vecq`, and `mul_mat_vec_id` quants (especially `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ*`/`MXFP4`/`NVFP4`/`TQ*`/`F16`).
  3. Add persistent `VkPipelineCache` + `VK_KHR_push_descriptor` + `sandrune-prof` (`VK_EXT_calibrated_timestamps` + `VK_KHR_pipeline_executable_properties`).
  4. **Benchmark Gate on `M1 Pro host`:** `test-backend-ops` 100% PASS + `MiniCPM5-15B` (`28.5 → 50–70+ t/s`), `Qwopus3.5-4B`, `LFM2.5-24B`, `LFM3-Omni-2B`, `Bonsai-27B-Q1_0`, and `embeddinggemma-2`.

- **Phase 2 — Metal-Parity Graph Fusions, 1-Bit Roofline & Zero-Bounce UMA (`v0.3`):**
  1. Port `MOE_REDUCE`, `MUL_MAT + ADD`, `GDN_CACHE`, and `ADD + RMS_NORM + MUL` fusions to `ggml-vulkan`.
  2. Sweep `B=6` and extend SB8 popcount to `BitNet TQ1_0/TQ2_0` (building on `Bonsai-27B` `15.53 t/s`).
  3. Add direct `pread -> vkMapMemory` streaming loader (no double RAM spike on 15 GiB Macs) + `sandrune-omarchy` systemd/cgroup/thermal profiles + drop-in `libsandrune` test on `whisper.cpp` (`voxtype`).

- **Phase 3 — Mesa Honeykrisp Driver Breakthrough (`v1.0` — True macOS Metal Parity):**
  1. Implement/prototype **`VK_KHR_cooperative_matrix`** (`AGX simdgroup_matrix` 8×8 FP16/FP32) in Mesa `asahi/agx` (enables `2×–4×` prefill, FlashAttention prefill, Vision ViT, and Diffusion).
  2. Implement/prototype **`VK_EXT_external_memory_host`** in Mesa Honeykrisp (enables instant `<0.5s` zero-copy `mmap` like macOS Metal).
  3. Package via AUR / COPR (`sandrune`, `libsandrune`, optional `mesa-sandrune` preview) and upstream clean, human-authored driver MRs to Mesa.


---

## 7. Phase 1–3 Live Execution Receipts & Honest Falsifications (2026-12-10)

All measurements below were captured live on **Apple M1 Pro (`G13S C0`, Mesa Honeykrisp `26.3.1`, Vulkan `1.4.363`, Asahi Linux `7.2.12`, 15.3 GiB UMA)** against branch `v0.4.0` (`b181265`, 9 commits on `~/src/sandrune`, synced locally to `the SandRunes repo root`).

### 7.1 Correctness Verification (`test-backend-ops` on `Vulkan0`)
- **Full unified op suite (`08a5057`):** **`4,943 / 4,943` PASS (`100%`)** with `VK_KHR_push_descriptor`, `agx_sg_mult = 4` across all 41 previously untuned quant pipelines, `Q1_0` SB8/popcount, `TQ1_0`/`TQ2_0` multi-subgroup, `GET_ROWS` `Q1_0` SB8 fix, and `L6695` Honeykrisp dispatch consolidation active:
  - `GET_ROWS`: `263/263` · `RMS_NORM`: `121/121` · `GATED_DELTA_NET`: `98/98` · `CPY`: `259/259` · `MUL_MAT`: `2,907/2,907` · `MUL_MAT_ID`: `1,295/1,295`.
- **Phase 2 (`b181265`) incremental checks:**
  - `T-MAC LUT4` (`GGML_VK_Q1_0_LUT4=1`, `mul_mat_vec_q1_0_lut4.comp`): **`75 / 75` PASS (`100%`)**.
  - `Q4_K` & `Q5_K` (`nr=1, mult=4` occupancy fix): **`100%` PASS**.

### 7.2 Quant Roofline Shootout (`MUL_MAT m=4096, n=1, k=14336`, `Vulkan0`)
| Quant / Kernel | SandRunes (`b181265`) | Stock OFF | Speedup / Verdict |
|---|---:|---:|---|
| **`q1_0` Popcount B=4** | **`116.14 us` (`1.01 TFLOPS`)** | `667.32 us` (`176.0 GFLOPS`) | **`5.75×` faster** (memory/L2-bound) |
| **`q1_0` Popcount B=6** | **`120.43 us` (`975.2 GFLOPS`)** | `667.32 us` (`176.0 GFLOPS`) | **`5.54×` faster** |
| **`q1_0` Popcount B=8 (default)** | **`127.72 us` (`919.5 GFLOPS`)** | `667.32 us` (`176.0 GFLOPS`) | **`5.22×` faster** |
| **`q1_0` T-MAC LUT4 (TG SRAM)** | `294.51 us` (`398.8 GFLOPS`) | `667.32 us` (`176.0 GFLOPS`) | `2.27×` faster vs stock (**falsified vs Popcount: `2.31×` slower than B=8**) |
| **`nvfp4`** | **`1,070.32 us` (`109.7 GFLOPS`)** | `1,222.01 us` (`96.1 GFLOPS`) | **`+14.2%`** (`agx_sg_mult=4`) |
| **`tq1_0` (BitNet b1.58)** | **`783.20 us` (`150.0 GFLOPS`)** | `888.69 us` (`132.2 GFLOPS`) | **`+13.5%`** (multi-subgroup) |
| **`q4_K`** (after `nr=1, mult=4` fix) | **`398.76 us` (`294.5 GFLOPS`)** | `402.25 us` (`292.0 GFLOPS`) | **Fixed `-10.3%` regression (`445.29 -> 398.76 us`, `+11.7%` recovery)** |
| **`q6_K`** | **`431.62 us` (`272.1 GFLOPS`, `111.7 GB/s`)** | `438.17 us` (`268.0 GFLOPS`) | **`+1.5%`** (`66.3%` peak DRAM bus) |
| `q5_K` / `q4_0` / `q8_0` / `tq2_0` / `f8_e4m3` | `593.8 / 378.1 / 756.2 / 419.2 / 852.6 us` | `589.2 / 372.5 / 753.5 / 411.5 / 839.8 us` | Parity (`±1.5%` under active `background server` sharing) |

### 7.3 System Infrastructure Proofs
1. **Zero-Bounce UMA (`posix_fadvise(POSIX_FADV_DONTNEED)` in `llama-model-loader.cpp`):**
   - Instrument: Linux `mincore()` on `~/models/lfm3/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf` (`1,048.7 MiB`, `67,117` 16K pages) after `llama-cli` default `mmap` load.
   - **Stock (`SANDRUNE_DISABLE_UMA_FADVISE=1`):** `7,401 / 67,117` pages (`115.6 MiB`) left pinned in Linux page cache (`819.0 MiB` on `llama-bench`).
   - **SandRunes (default ON):** **`0 / 67,117` pages (`0.0 MiB / 1,048.7 MiB`)** — 100% duplicate page-cache elimination.
2. **Persistent Disk `VkPipelineCache` (`~/.cache/sandrune/vk_pipeline_cache_*.bin`):**
   - Eager flush in `ggml_backend_vk_free()` verified on disk: **`389 KiB`** after `test-backend-ops` (`936 ms` cold → `867 ms` warm), **`912 KiB`** after `llama-bench` on `LFM3-Omni-2B`.
3. **`VK_KHR_push_descriptor` & `SANDRUNE_PROF=1`:**
   - Auto-enabled on Honeykrisp (`4,943/4,943` clean); `SANDRUNE_PROF=1` directly diagnosed `background server` concurrent GPU queue contention (`8.3 ms` inter-op stalls when a concurrent client was streaming simultaneously).
4. **SandRunes CLI, TUI & Omarchy Control Plane (`tools/sandrune/sandrune`, `tools/sandrune/sandrune-tui`):**
   - **Shipped subcommands:** `sandrune doctor [--coopmat]`, `sandrune models [dir]`, `sandrune advise <model>`, `sandrune waybar`, `sandrune bench [--compare-stock] [--coopmat]`, `sandrune prof [--coopmat]`, `sandrune serve [--profile auto|ac|battery --moe-k N --loop PATH --loop-passes T --engram PATH --mmproj PATH --kv-type TYPE --coopmat --dry-run|--start]` (uses `--load-mode dio` + dynamic cgroup `MemoryHigh`/`MemoryMax`/`MemorySwapMax`), and `sandrune preload [--coopmat] -- <cmd>`.
   - **Shipped Omarchy UI & Packaging:** `tools/sandrune/sandrune-tui` (`--once` headless snapshot + interactive curses UI), `tools/sandrune/omarchy/{waybar-sandrune.jsonc,waybar-sandrune.css,hyprland-sandrune.conf,PKGBUILD}`, and `tools/sandrune/recipes/*.toml`.
   - **Planned v1.0 roadmap (not yet in `tools/sandrune/sandrune`):** `sandrune pull`, `sandrune run`, `sandrune convert`, and OS-level CPU governor / heatpipe-wattage capping.

### 7.4 Multi-Family Live Model Compatibility Matrix (`Vulkan0`, Co-Resident with Active `background server`)
*(Note: All runs below shared the single M1 Pro AGX queue 50/50 with live `background server` `MiniCPM5-15B` serving a concurrent client — 0 OOMs, 0 crashes.)*
- **Hybrid ShortConv (`LFM3-Omni-2B-Q4_K_M`, `1.02 GiB`):** `pp128 = 276.28 t/s`, `tg64 = 19.16 t/s`.
- **Hybrid ShortConv (`LFM3-1.7B-QAD-Q4_0`, `993 MiB`):** `pp128 = 303.50 t/s`, `tg64 = 21.00 t/s`.
- **Hybrid ShortConv (`LFM3-1.7B-Q5_K_M`, `1.16 GiB`):** `pp128 = 262.70 t/s`, `tg64 = 16.72 t/s`.
- **Multimodal Vision-Language (`LFM3-VL-2B-Q4_K_M` + `mmproj-LFM3-VL-2B-Q8_0` via `libmtmd.so`):** loaded & generated (`Prompt: 42.8 t/s | Generation: 20.7 t/s`).
- **Embeddings (`embeddinggemma-2-Q8_0`, `280 MiB`):** `pp128 = 833.75 t/s`, `tg64 = 27.94 t/s`.
- **Speculative Drafter (`dspark-Inkling-2-Mini-Q8_0`, `dflash` arch):** recognized natively (`dflash requires ctx_other to be set`).
- **Unified architecture base:** 185 architectures compiled in (including `MiniCPM5_MOE`, `LFM3`, `Qwen3.5/3.8`, `Gemma4`, `Kokoro`, `Moshi`, `Zonos3`, `KLOP v2`, `Engram v2`).

### 7.5 Honest Falsifications & Platform Realities
1. **T-MAC 4-bit LUT vs Bit-Plane Popcount on Apple AGX:** T-MAC LUT4 works (`75/75` PASS) and beats stock FP32 dequant by `2.27×`, **but** loses to SandRunes's Zero-`pcw` Bit-Plane Popcount (`127.72 us` vs `294.51 us` = `2.31×` slower) because Apple AGX `bitCount()` is 1-cycle register-only whereas LUT4 hits TG-SRAM bank conflicts + barriers. Kept opt-in (`GGML_VK_Q1_0_LUT4=1`), Popcount stays default.
2. **`q4_K` `nr=2, mult=4` over-packing:** Caught empirically (`445.29 us` vs `399.40 us` stock = `-10.3%` regression), fixed immediately to `nr=1, mult=4` (`398.76 us`, beating stock).
3. **`voxtype 1.3.1` on Omarchy:** Statically linked Rust binary (`ldd` verified) — `LD_LIBRARY_PATH` preload applies to dynamically linked `llama.cpp` / `mtmd` / `whisper.cpp` / `stable-diffusion.cpp` binaries, not static Rust builds.
4. **Phase 3 Mesa Honeykrisp Driver Status (`docs/sandrune/MESA-HONEYKRISP-COOPMAT-RFC.md`):**
   - **`VK_KHR_cooperative_matrix`** (`8×8×8` native + `16×16×16` tiled via AGX opcode `0x6f`) is **100% userspace Mesa** — complete **13-file (`+543/-5` lines)** RFC patch exported at `docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch`, built and verified live in §8–§9 (with `agx_register_allocate.c` `s < 2` early-kill guard + `agx_pack.c` `pack_assert` overlap/alignment checks; pending `agx_disasm`/`agx_validate`/unit tests/3-commit split + `dEQP-VK.compute.cooperative_matrix.*` CTS for upstream Mesa MR).
   - **`VK_EXT_external_memory_host`** is **kernel-blocked** in `drm/asahi` (no `DRM_IOCTL_ASAHI_GEM_USERPTR` / Rust `mmu_interval_notifier`), which is why SandRunes's userspace **Zero-Bounce UMA `posix_fadvise` + `--load-mode dio`** is the right production solution today.


---

## 8. Live Hardware Receipts: Mesa AGX `0x6f` Matrix Cores + SandRunes `v0.4` MoE Batching & Tile Selection (`3c11970c`)

All measurements below were captured live on **Apple M1 Pro (`G13S C0`, Asahi Linux `7.2.12`)** using our isolated Mesa 27.0 Honeykrisp `VK_KHR_cooperative_matrix` ICD (`~/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json`, `HK_ENABLE_COOPMAT=1`, zero modification to system `/usr` Mesa) + SandRunes `v0.4` (`3c11970c`), even while sharing the single AGX GPU queue 50/50 with live `background server` (`MiniCPM5-15B` `concurrent background benchmark`).

### 8.1 Apple AGX `0x6f` Hardware Matrix Cores (`VK_KHR_cooperative_matrix`) — LIVE & VERIFIED ON LINUX
- **Patch (`docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch`):** `13` files, `+543/-5` lines on Mesa `main` (`617/617` green in Debian Trixie ARM64 Docker):
  - `agx_recollect_vector` + `agx_emit_cached_split` in `agx_compile.c` for contiguous `vec2` FP16/FP32 register pairs.
  - Coalesced `vec2` row-major loads/stores in `hk_nir_lower_cooperative_matrix.c` (`2×` fewer LDS ops).
  - 2-pass `cmat` intrinsic + deref lowering + `cmat_copy` direct load/store + `nir_lower_var_copies` (enabled `FLASH_ATTN_EXT`!).
- **Live Numerical Correctness (`Vulkan0` `matrix cores: KHR_coopmat`):**
  - `MUL_MAT(f16)`: **`314 / 314` (`100%`) PASS**
  - `MUL_MAT(q4_K)`: **`121 / 121` (`100%`) PASS**
  - `MUL_MAT(q8_0)`: **`105 / 105` (`100%`) PASS**
  - `MUL_MAT_ID(q4_K)`: **`114 / 114` (`100%`) PASS**
  - `FLASH_ATTN_EXT` (`f32`/`f16`/`q8_0`/`q5_0`/`q4_1`/`q4_0`/`iq4_nl`, `sinks=1`, `mask=1`): **PASS (0 crashes, 0 errors)**
- **AGX Compiler Pipeline Stats (`matmul_f16_f32_f16acc_1`):**
  - Scalar: `2,640` instrs · `2,133` ALU · `105` GPRs · `896` threads/core · `0` spills
  - **AGX `0x6f` Coopmat:** **`1,850` instrs (`-30%`) · `1,185` ALU (`-44.4%`) · `95` GPRs · `1,024` threads/core (`+14.3%` max occupancy!) · `0` spills**
- **Dense `MUL_MAT` Roofline (`m=4096, n=512, k=14336`, `Vulkan0`):**
  - `q8_0`: `972.9 GFLOPS` (`61.80 ms`) → **`1.45 TFLOPS` (`41.43 ms`, `+49.2%` / `1.49×`!)**
  - `q4_K`: `955.7 GFLOPS` (`62.92 ms`) → **`1.41 TFLOPS` (`42.51 ms`, `+48.0%` / `1.48×`!)**
  - `f16`: `817.7 GFLOPS` (`73.53 ms`) → **`1.02 TFLOPS` (`59.04 ms`, `+24.5%` / `1.25×`!)**
  - *(Honest falsification: `128×128` `l_warptile` spilled AGX registers and dropped `q8_0` to `772 GFLOPS` — reverted cleanly to zero-spill `64×64` `m_warptile`!)*
- **Real End-to-End Model `-fa 1` Prefill Shootout (`llama-bench`):**
  - **`LFM3-Omni-2B-Q4_K_M` (`-fa 1`):**
    - `pp512`: `307.95 t/s` → **`485.46 t/s` (`+57.6%` / `1.58×`!)**
    - `pp2048`: `304.63 t/s` → **`463.77 t/s` (`+52.2%` / `1.52×`!)**
  - **`embeddinggemma-2-Q8_0` (`-fa 1`):**
    - `pp512`: `1,272.21 t/s` → **`2,287.74 t/s` (`+79.8%` / `1.80×`!)**
    - `pp2048`: `1,106.78 t/s` → **`1,621.27 t/s` (`+46.5%` / `1.46×`!)**

### 8.2 SandRunes `v0.4` MoE `MUL_MAT_ID` Batching & Tile Selection (`3c11970c`, `q4_K`)
- **Fixes shipped:**
  1. Auto-enabled `MMID_BATCH` (`group_experts_small`) on Honeykrisp (`114/114` PASS, opt-out `GGML_VK_DISABLE_MMID_BATCH=1`).
  2. Fixed MoE tile selection in `ggml_vk_mul_mat_id_q_f16`: pass avg tokens/expert `tpe = ceil(nei0 * nei1 / n_as)` instead of raw `nei1` (stops launching `bn=64/128` tiles for `8`-token experts).
  3. Raised `mul_mat_vec_id` cap from `64` → `128` tokens when `tpe <= max_tpe`.
  4. Added 4-warp (`128`-thread) `64×16` `s_warptile` / `s_warptile_mmqid` for Honeykrisp `coopmat_support`.
- **Measured `MUL_MAT_ID` Gains (Live M1 Pro `Vulkan0`):**
  - `n_mats=32, n_used=4, n=8` (MTP/speculative verify): `2,964.6 us` (`79.2 GFLOPS`) → **`863.7 us` (`272.0 GFLOPS`, `3.43×` faster!)**
  - `n_mats=32, n_used=4, n=128`: `15.02 ms` (`250.2 GFLOPS`) → **`9.35 ms` (`401.8 GFLOPS`, `1.61×` faster!)**
  - `n_mats=32, n_used=4, n=512`: **`23.12 ms` (`650.2 GFLOPS`!)**
  - `n_mats=128, n_used=8, n=128` (`-ub 128` `MiniCPM5-15B` / `Qwen4-35B` prefill!): `23.79 ms` (`135.4 GFLOPS`) → **`12.62 ms` (`255.3 GFLOPS`, `1.88×` faster!)**
  - `n_mats=128, n_used=8, n=256`: `24.30 ms` (`265.2 GFLOPS`) → **`14.62 ms` (`440.8 GFLOPS`, `1.66×` faster!)**
  - `n_mats=128, n_used=8, n=512`: `26.73 ms` (`482.1 GFLOPS`) → **`24.61 ms` (`523.6 GFLOPS`, `+8.6%` faster!)**
- **One-Flag Activation in `sandrune` CLI:** `sandrune bench --coopmat <model>` / `sandrune serve --coopmat ...` (`sandrune doctor` reports `READY via --coopmat (~/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json)`).

---

## 9. Formal Verification, End-to-End QA & Code Audit (`v0.4.0`)

All final checks below reflect the converged `v0.4.0` (`HEAD = 3ffd14c6`) C++/GLSL runtime, the `13`-file (`+543/-5` lines) Mesa Honeykrisp `0x6f` RFC patch, and the `tools/sandrune/` control plane:

### 9.1 Exhaustive Backend Sweep & `prefer_f16_b` (`3ffd14c6`)
- **Full `test-backend-ops` Sweep (`Vulkan0`, `HK_ENABLE_COOPMAT=1`):** **`15,268 / 15,268` PASS (`0` failures)** across **`16` ops** and **`30` GGUF dtypes**, covering scalar, subgroup (`agx_sg_mult = 4`), `Q1_0` SB8/popcount, and AGX `0x6f` `coopmat1` pipelines.
- **Honeykrisp `MUL_MAT_ID` `prefer_f16_b` (`3ffd14c6`):** Enabling `prefer_f16_b` for Honeykrisp AGX `0x6f` `coopmat1` quantized MoE paths in `ggml_vk_mul_mat_id_q_f16` delivered **`+6.3%`** throughput (**`566.1 GFLOPS`**).

### 9.2 Multi-Method Formal Verification (`tools/sandrune/verify_formal.py`)
Executed via `uv run --with z3-solver --with hypothesis --with sympy python3 tools/sandrune/verify_formal.py` — **8/8 suites PASS (`0` counterexamples):**
1. **Z3 Theorem 1.1:** `hk_nir_lower_cooperative_matrix.c` 32-lane → `8×8` tile mapping (`qid = lane >> 2`, `row = (qid & 4) | ((lane >> 1) & 3)`, `col0 = ((qid & 2) << 1) | ((lane & 1) << 1)`, `col1 = col0 + 1`) is a total bijection (`64/64` unique coords, even `col0`, coalesced row-major `vec2` addresses for strides `8..65536`).
2. **Z3 Theorem 1.2:** `agx_pack.c` 64-bit `0x6f` encoder has `0` pairwise bitfield collisions and exact round-trip decode across all `256` registers.
3. **Z3 Theorem 1.3:** SandRunes `Q1_0` Two's-Complement Zero-`pcw` Bit-Plane Popcount identity holds exact `∀ N ∈ ℕ` (`0` algebraic error).
4. **Z3 Theorem 1.4:** `agx_register_allocate.c` `s < 2` early-kill guard proves `D` never overlaps `A` or `B` while preserving in-place accumulation `D == C`.
5. **Z3 Theorem 1.5:** `sandrune serve` cgroup math satisfies `1 <= MemoryHigh < MemoryMax < MemTotal` across all `3..1024` GiB hosts.
6. **Model Check 2.1 (Abstract BFS model):** Mutex-serialized `VkPipelineCache` `.tmp.<pid>.<seq>` + `rename()` + post-rename `dirty=false` protocol verified across `55` reachable states, `90` interleavings, and `55` concurrent reader observations (`0` torn reads, `0` double-writes, `0` orphan `.tmp` leaks in clean error exits; excludes `SIGKILL`/`fsync`).
7. **SymPy 3.1:** `Q1_0` SB8 stride `144 B` (`n * 144 mod 16 == 0 ∀ n >= 0`) and textbook IEEE-754 FP32 Higham bound `gamma_256 = 1.53e-05` (`K=256`, F32-acc only).
8. **Hypothesis 4.1:** `1,700` CLI input-hygiene fuzz cases passed directly against `tools/sandrune/sandrune` (`systemd_quote_arg`, `systemd_env_line`, control-char rejection, `validate_host`, and `ALIAS_RE`).

### 9.3 Hostile End-to-End QA & Code Cleanup Sign-Off
- **Hostile E2E Verification:** Verified live `llama-server` chat serving, embeddings (`embeddinggemma-2-Q8_0`), multimodal vision (`LFM3-VL-2B` + `mmproj` via `libmtmd.so`), and self-healing `VkPipelineCache` recovery against corrupt/truncated `$XDG_CACHE_HOME/sandrune/vk_pipeline_cache_*.bin` inputs.
- **code cleanup Pass (`3ffd14c6`):** Extracted shared `ggml_vk_agx_tuning_disabled()` and `ggml_vk_q1_0_popcnt_disabled()` helpers, eliminated silent `catch (...)` blocks in `VkPipelineCache` load/save with explicit `GGML_LOG_WARN` diagnostics + automatic empty-cache reset + `.tmp` cleanup on failure, and achieved `0` compiler warnings.
- **Multi-Pass Code & Spec Audit:**
  - **Seat #1 (`P2-3`, Mesa RFC):** Resolved lane-mapping formula contradiction, updated diffstat to `13` files (`+543/-5` lines), enumerated all 3 advertised configs (`F16×F16+F16->F16`, `F16×F16+F32->F32`, `F32×F32+F32->F32`), documented `HK_ENABLE_COOPMAT`, `VK_SHADER_STAGE_COMPUTE_BIT`, `pNext`, byte-stride `access` preservation, `can_reorder = False`, `s < 2` RA guard, `pack_assert` checks, and upstream MR prerequisites.
  - **Seat #3 (`P1-13`, Blueprint vs CLI):** Unified `vk_pipeline_cache_*.bin` naming across blueprint/CLI/model-checker, aligned documented CLI/TUI/Omarchy flags with `tools/sandrune/sandrune` + `tools/sandrune/sandrune-tui`, and separated planned v1.0 items (`pull`, `run`, `convert`, OS governor/wattage capping) from shipped v0.4 functionality.

---

## 10. Live Hardware Receipts — SandRunes `v0.5.0` (2026-12-10 / 2026-12-11)

All measurements below were captured contention-free (`SLOT_BUSY=False` start & end) on **Apple MacBook Pro 14" M1 Pro (`G13S C0`, `15.3 GiB` UMA, Asahi / Omarchy Linux `7.2.12`, stock `Mesa 26.3.1` vs separate-prefix `Mesa 27.0-dev` `HK_ENABLE_COOPMAT=1`)**:

### 10.1 AGX `0x6f` 16-Warp `128x128 BK=64` Prefill, Row-Major `buf_b_rm` & `coopmat_stage` Aliasing (`mul_mm.comp` + `mul_mm_funcs.glsl` + `ggml-vulkan.cpp`)
- **Kernel changes:**
  1. Hoisted `coopMatLoad(cache_b)` out of the `cm_row` loop into `cache_b_col[cms_per_col]` in `mul_mm.comp` (`2x` to `4x` fewer TG-SRAM loads per `K`-step) and skipped `ggml_vk_roll_bk_loop` on AGX `0x6f` `cm1`.
  2. Stored `buf_b_rm` Row-Major (`COOPMAT_B_ROW_MAJOR`) so `coopMatLoad(cache_b_col)` uses 1 coalesced 32-bit `vec2` `local_load` instead of 2 scalar 16-bit loads, with explicit `loadc_b + l < BN` bounds guard for narrow `s_warptile` (`BN=16`).
  3. Aliased `coopmat_stage` onto dead `buf_a` for `f16acc` (`COOPMAT_STAGE_ALIAS_BUF_A`, gated `!defined(DATA_A_BF16)` with `buf_a[max(BM * SHMEM_STRIDE, NUM_WARPS * (TM * TN / 2))]` so out-of-bounds writes are impossible on all GPUs including Intel Xe) + `SHMEM_STRIDE_PAD = 0`, fitting **16-warp (`512`-thread) `128x128 BK=64` (`WM=32, WN=32`, `l_align=64`)** into **`32.0 KiB` TG-SRAM exact** (halving K-loop barriers). Exact `ggml_vk_matmul_shmem_support` (`buf_b_rm` + mirrored `BK=32` clamp) restored 16-warp `128x128` for all 11 LUT quants (`MXFP4`, `IQ4_XS`, etc.).
  4. Unlocked `BK=64` for `m_warptile` (`64x64`, `16 KiB`), MoE `l_warptile_id`/`l_warptile_mmqid` (`128x64`, `24.25 KiB`, wired to `tc_mm_id` + `tc_mmq_id`), `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`F8_E4M3`; added `K % 64 == 32` tail guard + zero-`i2f` on `Q8_0`; added `block_q4_K_packed128` + `block_q5_K_packed128` `uvec4` loads + zero-`i2f` FP16 dequant across `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`; enabled `prefer_f16_b` for `GGML_TYPE_F16` on Honeykrisp.
- **AGX ISA Stats (`VK_KHR_pipeline_executable_properties` on `BK=64` `128x128`):**
  - `q8_0`: `1,780` instrs, `1,277` ALU, **`83` GPRs**, **`1,024` threads/core**, **`0` spills**
  - `q4_K`: `1,988` instrs, `1,481` ALU, **`89` GPRs**, **`1,024` threads/core**, **`0` spills**
  - `f16`: `1,677` instrs, `1,184` ALU, **`79` GPRs**, **`1,024` threads/core**, **`0` spills**
- **Dense `MUL_MAT` Roofline (`m=4096, n=512, k=14336`):**
  - `q4_0`: **`2.70 TFLOPS`** (new M1 Pro record!)
  - `q8_0`: `1.45` (`v0.4`) -> **`2.62 TFLOPS`** (`22.96 ms`, **`+80.7%`** vs `v0.4`, **`2.69x`** vs scalar `972.9 GFLOPS`).
  - `q2_K`: **`2.54 TFLOPS`**; `mxfp4`: **`2.52 TFLOPS`**; `iq4_xs`: **`2.50 TFLOPS`**.
  - `f16`: `1.02` (`v0.4`) -> **`2.50 TFLOPS`** (`+145.1%` vs `v0.4`, **`3.06x`** vs scalar `817.7 GFLOPS`).
  - `q4_K`: `1.41` (`v0.4`) -> **`2.48 TFLOPS`** (`+75.9%` vs `v0.4`, **`2.59x`** vs scalar `955.7 GFLOPS`).
  - `q5_K`: **`2.38 TFLOPS`**; `q6_K`: **`2.14 TFLOPS`**.
- **Real-Model `llama-bench -ngl 99 -fa 1 -p 512 -n 64 -r 3` (`v0.5` Stock `Mesa 26.3.1` vs `--coopmat` `0x6f`):**
  - `Qwen3-4B-Instruct-2507-Q4_K_M` (`2.32 GiB`): `pp512` `121.00` -> **`321.07 ± 0.40 t/s` (`2.65x`)**, `tg64` **`29.23 ± 0.11 t/s`** (`+23.3%` vs `v0.4`).
  - `LFM3-Omni-2B-Q8_0` (`1.71 GiB`): `pp512` `329.57` -> **`841.18 ± 4.10 t/s` (`2.55x`)**, `tg64` **`41.08 ± 2.29 t/s`**.
  - `LFM3-Omni-2B-Q4_K_M` (`1.02 GiB`): `pp512` `300.10` -> **`776.48 ± 3.13 t/s` (`2.59x`)**, `tg64` **`54.38 ± 0.75 t/s`**.
  - `LFM3-VL-2B-Q4_K_M` (`1.02 GiB`): `pp512` `299.35` -> **`776.86 ± 3.45 t/s` (`2.60x`)**, `tg64` **`54.49 ± 0.66 t/s`** (`+19.6%` vs AGX off).
  - `Qwopus3.5-4B-Coder-MTP-Q4_K_M` (`2.58 GiB`, DeltaNet): `pp512` `113.10` -> **`275.31 ± 1.71 t/s` (`2.43x`)**, `tg64` **`24.87 ± 0.35 t/s`** (`+4.9%` via `rms_subgroups`).
  - `embeddinggemma-2-Q8_0` (`280 MiB`): `pp512` `1,408.17` -> **`2,947.31 ± 108.54 t/s` (`2.09x`)**.
  - `MiniCPM5-15B-A2.5B-Q4_K_M` (`8.49 GiB`, MoE): `pp512` `155.54` -> **`205.60 ± 1.60 t/s` (`1.32x`)**, `tg64` `34.05` (stock) / **`35.20 ± 0.03 t/s`** (`0x6f`).
  - `LFM2.5-24B-A2B-UD-Q3_K_XL` (`10.19 GiB`, MoE): `pp512` `142.38` -> **`248.90 ± 0.61 t/s` (`1.75x`)**, `tg64` `33.09` / **`33.17 ± 0.34 t/s`**.
  - `Inkling-2-Mini-UD-Q2_K_XL` (`8.50 GiB`, 26.07B `inkling2_loop`): `pp512` `50.24` -> **`82.81 ± 0.06 t/s` (`1.65x`)**, `tg64` `8.93` / **`9.15 ± 0.06 t/s`**.
  - `Bonsai-27B-Q1_0` (`3.53 GiB`, 26.90B 1-bit): Stock Mesa `pp512` **`50.08`–`50.52 t/s`**, `tg64` **`15.53`–`15.83 t/s`** (reverted `mul_mm_q1_0_pc.comp` 1-row streaming after catching a `-20%` `50.52 -> 40.03 t/s` real-model `pp512` regression).
- **MoE `MUL_MAT_ID` (`n_mats=128, n_used=8, m=768, k=2048`):**
  - `q8_0` `n=512` prefill: **`1.05 TFLOPS`**.
  - `q4_K` `n=512` prefill: `566.1` (`v0.4`) -> **`846.11 GFLOPS` (`+49.4%`)**.
  - `q4_K` `n=1` decode: `110.97 us` (`v0.4`) -> **`75.02 us` (`335.45 GFLOPS`, `+47.9%`)**.

### 10.2 Breaking the `90 GB/s` Matvec Wall: 8-Lane `uvec4` `Q4_K`/`Q5_K`, `RMS_NORM` Subgroups, Portable Subgroups & Auto Core Detection
- Measured raw `Vulkan0` `CPY` ceiling (`1.57 GB`): **`163.49 GB/s`** (`97%` of M1 Pro `168.6 GB/s` bus, proving `drm/asahi` does not cap streaming), pure `f32` 128-bit zero-dequant matvec ceiling: **`118.5 GB/s`** (`1,982.83 us`).
- Rewrote `mul_mat_vec_q4_k.comp` & `mul_mat_vec_q5_k.comp` (`NUM_COLS == 1`) as 8-lane 128-bit `uvec4` coalesced kernels (`1` cache-line burst per 128-byte superblock, `sg_mult=2, nr=4`) with overflow-safe `0x54005400u` + `f16vec2(-64.0)` `Q4_K` decode (eliminates FP16 `Inf`/`NaN` on real LLM `ffn_down` outliers while running faster!), enabled `rms_subgroups` on Honeykrisp (`ggml-vulkan.cpp:4158`), made all 17 `mul_mat_vec*.comp` shaders portable across Intel SIMD16 / Apple SIMD32 / AMD Wave64 via `gl_SubgroupSize`/`gl_SubgroupID`/`gl_SubgroupInvocationID`/`gl_NumSubgroups`, and converted `Q2_K`/`Q3_K`/`Q8_0` to zero-`i2f` + `IQ4_NL` pair-LUT + `MUL_MAT_ID` `Q8_0`/`Q4_0` `sg2_nr4`:
  - `Q4_K` (`1,024` threads, `0` spills, overflow-safe `0x54005400u`): `435.40 -> 286.96 us` (**`+51.7%`**, `409.25 GFLOPS` = **`115.1 GB/s`**).
  - `Q5_K` (`1,024` threads, `0` spills): `624.76 -> 373.89 us` (**`+67.1%`**, **`108.0 GB/s`**).
  - `IQ4_NL` (pair-LUT): **`332.57 us`** (**`99.3 GB/s`**); `Q4_0`: **`332.98 us`** (**`99.2 GB/s`**); `Q8_0`: **`637.45 us`** (**`97.9 GB/s`**).
  - `Q3_K` (`87` GPRs, `0` spills, `sg2_nr6`): `887.96 -> 514.27 us` (**`+72.7%`**); `Q2_K`: `651.20 -> 489.70 us` (**`+33.0%`**); `Q6_K`: `591.55 -> 510.98 us` (**`+15.8%`**).
- **`Q1_0` Contention-Free Matvec:** **`91.71 us`** (`1.28 TFLOPS`, `B=8`) / `81.75 us` (`1.44 TFLOPS`, `B=4`).
- **Overflow-Safe Power-of-2 FP16 Scaling Across K-Quants & `Q8_0`/`IQ4_NL`:** `Q8_0` uses `0x48004800u` + `-9.0` + `d * 128.0` (`|b| < 16,384`), `IQ4_NL` pre-scales `sh_agx_pair` by `1/128` (`|b| < 16,500`), `Q3_K` uses `0x50005000u` + `-33.0` + `d * 32.0` (`|b| < 2,048`), `Q2_K` uses `0x54005400u` + `-64.0` + `dm * 16.0` (`|b| < 2,911`), `Q4_K` high nibbles use `0x54005400u` + `-64.0`, and `Q5_K` promotes `plo`/`phi` at midpoint (`|b| < 528`). All zero-`i2f` identities proved exact by Z3 Model 1.6.
- **Auto GPU Core Detection (`ggml_vk_agx_detect_cores`):** Replaced hardcoded `14u` with `/proc/device-tree/compatible` (`apple,t8103` M1=8 through M4/M3 IDs `t8132`/`t6040`/`t6041` + `G13..G16` fallback; `GGML_VK_AGX_CORES` override preserved). Guarded `agx_small_m_large` with `!ggml_vk_agx_tuning_disabled()`. Deleted 3 stray `.bak*` shader files.

### 10.3 `v0.5.0` Correctness, True CPU-NEON WikiText-2 KLD, Hostile E2E & Honest Falsifications
- **Exhaustive All-Op Backend Verification (`test-backend-ops test -b Vulkan0`):**
  - Stock `Mesa 26.3.1`: **`25,721 / 25,721` PASS (`0` failures)** across every supported Vulkan op and GGUF quant type.
  - `0x6f` `HK_ENABLE_COOPMAT=1` (`Mesa 27.0-dev`): **`25,721 / 25,721` PASS (`0` failures)** (`51,442 / 51,442` total assertions).
  - Formal & property checks (`tools/sandrune/verify_formal.py`): **`12 / 12` PASS** (expanded with Z3 Models `1.6`–`1.8` for zero-`i2f`, `COOPMAT_STAGE_ALIAS_BUF_A`, `COOPMAT_B_ROW_MAJOR`, and SymPy `3.2` for `block_q4_K`/`q5_K_packed128` alignment).
- **True CPU-NEON Reference WikiText-2 KL-Divergence (`wiki.test.raw`, 16 chunks, `n_ctx=512`, `-fa on`, baseline = `-ngl 0` CPU NEON):**
  - `LFM3-Omni-2B-Q4_K_M` (CPU ref PPL `34.6617 ± 2.01413`): Stock Mesa `v0.5` = **`96.740 ± 0.278%`** same top-p; `0x6f` `BK=64` = **`96.422 ± 0.291%`** same top-p.
  - `LFM3-Omni-2B-Q8_0` (CPU ref PPL `34.3762 ± 2.01066`): Stock Mesa `v0.5` = **`97.230 ± 0.257%`** same top-p; `0x6f` `BK=64` = **`96.691 ± 0.280%`** same top-p.
- **Hostile Live E2E (`llama-server` + CLI/TUI):** Verified chat (`Qwopus3.5-4B` `Q8_0` KV `0x6f`, `LFM3-1.7B` `Q4_0` KV stock), embeddings (`embeddinggemma-2` `dim=768`, `norm=1.0`), multimodal VLM (`LFM3-VL-2B` + `mmproj` on 64×64 red PNG → `"Red"`), corrupt 18-byte `VkPipelineCache` self-healing recovery (`1.1M` valid rewrite), and `sandrune doctor`/`models`/`advise`/`waybar`/`prof`/`sandrune-tui --once`.
- **`v0.5` Honest Falsifications (Rejected & Reverted):**
  1. 8-column SLM B-panel reshape (`APPLY_SLM_A_RESHAPE` + `b_rm_index`): regressed `-0.8%` to `-1.6%` (`f16` `2.46` vs `2.50`, `q8_0` `2.60` vs `2.62`, `q4_K` `2.45` vs `2.48 TFLOPS`), proving AGX TG-SRAM is broadcast-friendly and linear addressing wins.
  2. `flash_attn_cm1_flip` (`kvsep` & `direct`): `kvsep` hit `255` GPRs / `227` spills (`-32.5%` `pp512`, `294.4 -> 248.9 t/s` on `Qwen3-4B` `pp2048`); `direct` regressed `Qwen3-4B` `pp2048` (`294.4 -> 281.0 t/s`).
  3. `FA_Q_IN_REGS=1` (`flash_attn_cm1`): `199` GPRs, `512` threads/core, flat (`1,805.53` vs `1,811.20 t/s`).
  4. 8-lane `Q6_K`: regressed `511 -> 627 us` (`-22.7%`) because `block_q6_K` (`210 B`) is not 16-byte aligned.
  5. Unhoisted `IQ4_XS` (`347.8 -> 376.5 us`) & `MXFP4` (`412.0 -> 691.2 us`) LUT matvec, plus 128-bit `F16` matvec (`1,214.3` vs `1,228.7 us`, flat).
  6. `cache_a_row[4]` preload (`2.54 -> 2.46 TFLOPS`), `16x16x16` coopmat (`1.96 TFLOPS`), `BK=16` (`1.78 TFLOPS`), `WM=64,WN=32 BK=64` (`2.31 TFLOPS`), `Q1_0` `rm_pc=8` (`-17.3%`), `DMMV_WG_SIZE_LARGE` `wg=256` (`483` vs `361 us`), and `LARGE_MAX_M=10000` (`Qwen3-4B` `23.4` vs `29.2 t/s`).

---

## 11. Roadmap — SandRunes `v0.6`: Next Parity Targets

- **Brand lock:** `SandRunes` (CLI/TUI: `sandrune` / `sandrunes`, `sandrune-tui` / `sandrunes-tui`; clean spelling, no l33t; official Sphene x Fulgurite Elder Futhark icon at `assets/branding/`).
- **Remaining `v0.6` engineering targets:**
  1. **Same-Machine macOS Metal vs SandRunes Benchmark Receipt:** Paired `llama-bench` shootout on identical M1 Pro hardware so any Metal parity/win claim carries direct empirical evidence.
  2. **Khronos Vulkan CTS (`dEQP-VK.compute.cooperative_matrix.*`):** Full conformance pass + `F32*F32+F32` hardware validation ahead of upstream Mesa submission.
  3. **Extend Zero-Spill Decode & Metal-Style Fusions:** Port sequential-row `nr=2` / packed loads to `IQ4_XS` / `IQ4_NL` / `Q2_K`, plus `MUL_MAT + ADD` and `MOE_REDUCE` graph fusions.
  4. **Long-Context FlashAttention (`16k–64k`):** Profile `fa_split_k` and `Bc`/`Br` tile shapes on AGX `32 KiB` TG-SRAM without triggering register spills.
