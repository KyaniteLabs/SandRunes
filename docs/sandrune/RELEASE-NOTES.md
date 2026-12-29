# SandRunes Release Notes & Performance Guide (`v1.0.0`)

**SandRunes runs local GGUF language, vision, and audio models faster and inside tighter memory budgets across Apple Silicon, AMD RDNA2, NVIDIA, Intel, and AVX-512 CPUs.**

Upstream `llama.cpp` ships general-purpose kernels that leave hardware speed unused on laptops, handhelds, and mixed GPU servers: drivers expose matrix cores that shaders never call, decode kernels read one weight block per lane instead of four, and long sessions stay on `f16` KV caches when `q8_0` cuts KV RAM in half. SandRunes measures those bottlenecks on real hardware, replaces the slow paths with vendor-scoped kernels and graph fusions, and gates each default behind operator matrices and paired `ABCCBA` benchmarks.

**Release line note:** This guide documents the **`v1.0.0`** production release (tag `v1.0.0` is published with all 12 release targets, `SHA256SUMS.txt`, SLSA build provenance, and `v1.0.0`-pinned Homebrew, Scoop, WinGet, and `sandrunes-bootstrap` manifests). It consolidates the flagship performance and efficiency work from `v0.6.0` through `v1.0.0` while keeping every historical `vs v0.10.3` baseline comparison intact. Full raw tables, confidence intervals, and archived scorecards live in [`BENCHMARKS.md`](../../BENCHMARKS.md), and the chronological commit log lives in [`CHANGELOG.md`](../../CHANGELOG.md).

---

## Six Pillars of Performance & Efficiency

SandRunes improves throughput, latency, memory footprint, and startup responsiveness across six engineering pillars. Each pillar below names the bottleneck it solves, the change that fixes it, and the measured hardware result.

1. **Per-vendor matrix and Wave64 compute kernels** - unlock tensor/matrix cores, narrow tiles, and occupancy-safe decode paths tuned per GPU family.
2. **Bandwidth-saturating weight layouts and low-bit math** - repack weights so each lane pulls aligned 128-bit vectors, run 1-bit math with popcount instructions, and add trellis-packed VRAM compression.
3. **Multi-op graph fusions and zero-flush Vulkan barriers** - merge chained kernels and shrink synchronization barriers to only the true data hazards.
4. **Memory efficiency, Zero-Bounce UMA, and instant KV splicing** - stop double-buffering weights in host RAM, shrink KV and PLE caches, and restore saved KV states in milliseconds.
5. **More tokens per weight read** - amortize DRAM reads with latent recurrence, speculative decoding, adaptive MoE caching, and zero-VRAM CPU Engram tables.
6. **Zero-bloat runtime stack and on-device `SandRunes-Evolve`** - cut CLI startup overhead, drop Electron, reuse existing model stores, and search for faster kernels directly on target silicon.

---

### 1. Per-Vendor Matrix and Wave64 Compute Kernels

Generic matrix tiles spill registers on mobile GPUs and miss specialized dot-product instructions on desktop and handheld parts. SandRunes isolates each vendor behind capability guards so a win on one chip never slows another.

- **Apple Silicon Linux (Honeykrisp AGX `0x6f` and scalar fallback):** Upstream's 4-warp `128x128` tile spills AGX registers (`772 GFLOPS`). SandRunes ships a 16-warp `128x128 BK=64` tile (`WM=32, WN=32`, row-major `buf_b_rm`, `COOPMAT_STAGE_ALIAS_BUF_A`, `32.0 KiB` shared memory for `f16acc`, `0` spills) reaching **`2.70 TFLOPS`** on `q4_0`. On `Apple M1 Pro 16 GiB`, `Qwen3.5-4B` across 7 quants jumps **`1.70x-2.29x` `pp512`** and **`1.31x-2.00x` `tg128`** vs stock (`Q6_K`: `2.29x` `pp512`, `Q8_0`: `2.00x` `tg128`). For MoE `MUL_MAT_ID`, 8-warp `BK=32` tiles keep shared memory under `16 KiB` (`2` workgroups per core) and beat `BK=64` by **`+18.5%` to `+37.9%`** at `n=256..512`, while `Cascade-3-30B-A3B` reaches **`254.6 pp512 / 30.10 tg64`** (**`2.38x`** `0x6f` coopmat vs scalar). Excluding `IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` from single-subgroup `MMID_BATCH` removes a **`1.84x`** regression (`620.47 -> 337.77 us`). Fixing the native `8x8` `GATED_DELTA_NET` coopmat lazy-compile path lifts `Qwen4-35B-A3B` to **`191.3 pp512 / 19.92 tg64`** (**`1.36x` `pp512` / `1.08x` `tg64`** vs `v0.10.3`) with zero environment workarounds. `LFM3-1.7B` hits **`957.39 pp512`** (**`2.29x`** vs stock Mesa on `Q4_K_M`; `Q5_K_M` scores `543.8 / 56.18`, `1.66x / 1.30x` vs stock in paired `N=12` runs).
- **Apple Silicon macOS (`KosmicKrisp` Vulkan and Metal `Apple9`):** On `Apple M1 8 GiB`, `KosmicKrisp` runs `Qwen3.5-4B Q4_K_M` at **`119.9 pp512 / 16.11 tg64`** (**`3.24x` `pp512` / `+5.1%` `tg64`** vs stock). On `Apple M4` Metal (`Apple9`), quantized-KV FlashAttention decode reuses unpacked KV across grouped query heads (`q4_0 kv=2048 nb=4`: `444.5 -> 787.9 GFLOPS`, **`+77.3%`**); `64x64` wide `mul_mm` tiles accelerate aligned `Q3_K`/`Q6_K`/`Q4_K`/`IQ3_S`/`IQ3_XXS` prefills (`+9-14%` peak prefill, `+4.31%-4.84%` M4 prefill); `Q3_K` coalescing lifts `n=1` decode **`+67.1%`** (`510.3 -> 305.3 us`); and short-`K` `Q8_0` (`GGML_METAL_Q8_SHORT_K`) lifts `Qwen4-35B-A3B IQ2_XXS` to **`35.29 tg128`** (**`+3.65%`** uncontended ABBA). Replacing an `O(N^2)` fusion scan with a lazy `O(N)` `ggml_metal_fusion_gdn_cache` and removing `GGML_OP_GLU` inplace aliasing restores Metal graph concurrency on `M4` `Qwen4-REAP-E176` (`chat_256`: **`29.78 t/s`**, **`1.022x`**).
- **AMD RDNA2 (`RADV`, Steam Deck):** Wave64 `q8_1` 9-quant MoE tiles (`+3-21%`) and 4-subgroup LDS IQ MoE matvec with `max_tpe=2` (`+49-136%` MoE prefill) raise `Qwen4-35B-A3B` to **`171.95 pp512 / 21.57 tg64`** (**`+37.0%` `pp512` / `+8.7%` `tg64`** vs `v0.10.3`). Lowering the RDNA2 DP4A `MMVQ` threshold from `k >= 2048` to `k >= 512` for `Q2_0`, `Q2_K`, and `Q3_K` eliminates scalar FP32 fallback on `k=1152` MoE layers (`328.6 -> 207.8 us/call`, `32` VGPRs, `0` spills), lifting `Inkling-2-Mini` to **`18.79 tg64`** (**`+10.3%`** vs stock). Decode kernels reach **`95.4%-98.5%`** of the Deck's measured `84.11 GB/s` DRAM roof.
- **NVIDIA Turing, Pascal, Jetson Orin, Hopper/Ada, and Blackwell:**
  - *RTX 2060 Max-Q (`sm_75`):* Evolved `DP4A`/`cm1` kernels read `Q5_K` at **`243.92 GB/s`** (**`98.7%`** of measured `247.12 GB/s` copy bandwidth) and lift `Q5_K cm1` to **`11.38 TFLOPS`** (`+74.3%`) and `Q6_K cm1` to **`9.25 TFLOPS`** (`+64.4%`). Excluding `Q1_0` from global row-major `buf_b_rm` on Turing Vulkan pushes `Bonsai-27B Q1_0` to **`325.8 pp512 / 35.12 tg64`** (**`2.54x` `tg64` / `+18.7%` `pp512`** vs stock, **`+33.1%` `pp512`** vs `v0.10.3`). On CUDA, `mul_mat_vec_q_small_k_fast` restores stock register footprints (`0/0` spills on `sm_75`/`sm_80`/`sm_89`) and recovers **`+2.3%` to `+7.4%`** decode vs `v0.10.3` across `Qwen3.5-4B`'s 7 quants.
  - *Pascal `sm_61` (`GTX 1060 6 GiB`):* A lean 2D dense F32 kernel (`mul_mat_vec_q4_k_f32_pascal_2d`) plus release `sm_61` cubins lift `LFM3-1.7B Q4_K_M` to **`1,847 pp512 / 91.55 tg64`** (**`+6.2%` `pp512` / `+5.9%` `tg64`** vs `v0.10.3`).
  - *Jetson Orin Nano (`sm_87`, `8 GiB`):* Tuned low-bit kernels deliver **`F8_E4M3 N=1 +266.6%`**, `Q5_1 N=8 +70.2%`, and `IQ4_XS N=5 +45.3%`, while `-DGGML_CUDA_NO_VMM=ON` avoids VMM over-reservation (`LFM3-1.7B`: **`40.06 tg64`**, **`+5.8%`** vs `v0.10.3`, **`0` OOMs**).
  - *Datacenter CUDA (`2x T4 sm_75`, `L40S sm_89`, `RTX PRO 6000 sm_120`):* `2x T4` (`-sm layer -ts 1/1`) runs `Muse-Glimmer-1.5-30B UD-Q4_K_XL` at **`322.3 pp512 / 15.02 tg128`** (**`-252 MiB`** VRAM vs `v0.10.3`). `RTX PRO 6000` runs `Qwen3.8-27B Q8_0` at **`4,794 pp512 / 50.67 tg128`** (**`-372 MiB`** VRAM) and `Muse-Glimmer-1.5-30B Q8_0` at **`5,056 pp512 / 49.66 tg128`** (**`-276 MiB`** VRAM). `L40S` restores `Inkling-2-Mini` to **`5,101 pp2048 / 110.6 tg256`** (**`1.64x` `pp2048` / `1.27x` `tg256`** vs `v0.10.3`, matching stock).
- **Intel UHD Gen9 (`ANV` non-DP4A) and AMD EPYC Zen 4 (`AVX-512`):** Zero-spill SIMD8/16 decode eliminates Gen9's `450:682` `F16` spills (`0:0` GRF spills, `0 B` scratch), lifting `Q4_K` **`+48.7%`**, `Q5_K` **`+41.5%`**, and MoE `MUL_MAT_ID` across `35/35` wins up to **`+188.7%`**. An `i915` pending-work guard ends silent 20-second `ErrorDeviceLost` hangs so `Bonsai-27B Q1_0` completes all `27.6 TFLOPs` cleanly (`5.53-5.66 t/s`). On `EPYC Zen 4` (`AVX-512`), SandRunes passes **`11,279/11,279`** CPU ops, `469/469` FITQ2 tests, and `192/192` OECP checks.

---

### 2. Bandwidth-Saturating Weight Layouts and Low-Bit Math

Reading unaligned quantized blocks forces extra shifts, scalar loads, and shared-memory bank conflicts. SandRunes repacks weights losslessly into lane-aligned superblocks and replaces table lookups with single-cycle ALU instructions where silicon rewards it.

- **`Q1_0` SB8 bit-plane popcount:** Each 8-block superblock packs `8 * 16 B` weights plus `8 * 2 B` `fp16` scales (`144 B`, so `144n mod 16 == 0` for 128-bit `uvec4` loads). Two's-complement bit-plane weights (`2^b` for `b=0..6`, `-128` for `b=7`) use 1-cycle `bitCount()` instructions instead of shared-memory tables. On `RTX 2060` Vulkan, `Bonsai-27B Q1_0` reaches **`2.54x` decode / `+18.7%` `pp512`** vs stock. T-MAC 4-bit LUT (`GGML_VK_Q1_0_LUT4=1`) runs **`2.31x` slower** on AGX due to TG-SRAM bank conflicts, so it remains opt-in only.
- **8-lane 128-bit `uvec4` K-quants and zero-`i2f` unpack:** `Q4_K` and `Q5_K` load 128-bit `uvec4` chunks per 8-lane slice (`Q4_K` high nibbles use `0x54005400u` minus `64.0` to prevent FP16 `Inf`/`NaN` overflow on SwiGLU outliers); `Q2_K`, `Q3_K`, and `Q8_0` decode with zero-`i2f` `unpackFloat2x16`; `Q6_K` stays on 16-lane `pack32` because its `210 B` blocks are not 16-byte aligned. On `M1 Pro`, `Q8_0` decode reads **`156.41 GB/s`** of a measured `167 GB/s`.
- **Lossless `SB4`/`SB8`/`SB16` SoA repacks:** `Q4_0_SB8`, `Q8_0_SB8`, `Q6_K_SB8`, `IQ4_NL_SB8`, exact `72 B` `uvec2` `IQ4_NL_SB4` (`ArrayStride 72`), `IQ3_XXS_SB8`, `IQ3_S_SB8`, `MXFP4_SB16`, and `Q2_K_SB4` stream-repack during chunked async uploads on iGPUs instead of falling back to AoS layouts.
- **`FITQ 2.0` trellis compression:** [`tools/sandrune/fitq_bridge.py`](../../tools/sandrune/fitq_bridge.py) verifies and transcodes `FITQ 2.0` Container v2 files into native C11/NEON/AVX2 trellis, FWHT, and A8 GEMM kernels in [`ggml/src/ggml-fitq2.c`](../../ggml/src/ggml-fitq2.c). On `Tesla T4x2`, `LFM3-1.7B` shrinks from `4,577 MiB` (`F16`) to **`2,481 MiB` (`fq4`, `1.845x`)** and **`2,131 MiB` (`fq2`, `2.148x`)** while matching `F16` perplexity (`23.39` vs `23.36`, `246.81` vs `245.66`). Honest trade-off: current `FITQ 2.0` decode trails mature K-quants (`26.73` vs `90.42 t/s` `Q4_K_M`, `40.21` vs `111.24 t/s` `Q2_K`), making it ideal when VRAM fit dominates.

---

### 3. Multi-Op Graph Fusions and Zero-Flush Vulkan Barriers

Launching separate small kernels between matrix multiplies stalls GPUs on memory round-trips and overly broad barriers. SandRunes fuses adjacent operators and tracks exact read/write hazards across graph nodes.

- **Chain fusions across decode and prefill:** Fused `QKV` and `gate-up` matvecs, `RMSNorm` and `LayerNorm` chains, `SwiGLU` (`+2.6%` to **`+17.6%`** on RTX 2060 `SWIGLU_{Q4_K,Q5_K,F16}`; **`+12.6%`** `SWIGLU_IQ4_NL` on Intel Gen9), `ReLU^2`, `SSM_CONV`, direct-to-cache `GATED_DELTA_NET` `state_out` writes (eliding trailing `VIEW + CPY`), partial-GQA base-2 FlashAttention (**`1.49x-3.24x`** on Turing, **`1.19x-2.16x`** on Intel Gen9), and batched `MOE_REDUCE` weighted expert reduction.
- **Hazard-classified Vulkan graph barriers:** `ggml-vulkan-barrier-plan.h` replaces blanket compute-and-transfer flushes with exact compute-only memory barriers for `RAW`/`WAW` hazards and zero-flush execution-only barriers for pure `WAR` hazards, verified across 128-state truth-table tests and Z3/SymPy proofs (`GGML_VK_DISABLE_TIGHT_BARRIERS=1` kill switch).
- **Native GPU recurrent layers:** Vulkan adds native `SSM_SCAN` `d_state == 64` decode and chunked prefill (`T=8`, `9,280 B` shared memory `<= 16 KiB`) for Mamba-2 / Zamba2 layers that previously fell back to CPU, and generalizes `GATED_DELTA_NET` to rectangular `S_k != S_v` across CPU, CUDA, Metal, and all 6 Vulkan shaders.
- **Crash-atomic shader caches and autotune DB:** `VkPipelineCache` writes to `<path>.tmp.<pid>.<seq>`, flushes, and renames atomically under a monotonic generation counter so concurrent pipeline builds never lose updates or corrupt disk state. `FLASH_ATTN_EXT` tile (`Br`/`Bc`) and `split_k` overrides load fail-closed from `SANDRUNE_AUTOTUNE_DB` with shared-memory and AGX spill guards (`GGML_VK_DISABLE_FA_AUTOTUNE=1` kill switch).

---

### 4. Memory Efficiency, Zero-Bounce UMA, and Instant KV Splicing

Integrated-memory laptops and 48 GiB servers both lose usable context when the OS double-buffers weights, leaves KV caches in `f16`, or recomputes identical prefixes from scratch.

- **Zero-Bounce UMA loading:** `llama_mmap::evict_range` drops read-only page-table entries (`madvise(MADV_DONTNEED)`) before `posix_fadvise(POSIX_FADV_DONTNEED)` so clean model pages actually leave the page cache on 16 GiB machines; `--load-mode dio` bypasses the page cache directly, and Linux `udmabuf` `dma-buf` export adds gated zero-copy host-memory import with atomic `UDMABUF_FLAGS_CLOEXEC` and memfd shrink/grow/seal protection (`GGML_VK_DISABLE_DMABUF_IMPORT` kill switch).
- **Bounded PLE and quantized KV caches:** `--ple-memory` caps `Qwen4`/`Inkling-2` PLE caches with a direct-I/O LRU. Default **`-ctk q8_0 -ctv q8_0`** stays within **`~1-3%`** of `f16` KV speed across Honeykrisp `0x6f`, RTX 2060 Vulkan, and RTX 2060 CUDA while cutting KV RAM roughly in half. On `L40S 48 GiB`, zero-flag `Qwen4 Q4_K_M` drops peak VRAM from **`44.5 -> 23.4 GiB`** (**`-47.4%`**) while beating stock decode (**`116.84`** vs `112.37 t/s`).
- **`OECP-1.0` (`NeuralSplice`) KV-state splicing:** Exposes `/v1/oecp/*` HTTP L0 discovery plus native UDS L1 restore ([`docs/sandrune/OECP.md`](OECP.md)). Restoring cached states beats cold prefill by **`5.33x-14.45x`** on `L40S` (`128.69/481.97 ms -> 24.14/33.35 ms`, `0` logit diff, `19.80 us` UDS ping), **`17.80x-43.59x`** on `Tesla T4x2` (`201.3/830.6 -> 11.31/19.05 ms`), and **`236.26x-782.39x`** on `EPYC Zen 4` AVX-512 CPU (`10,542/42,404 -> 44.62/54.20 ms`). Note: `LFM3` shows a backend-independent `kv_swa` boundary jump at `1536 -> 1537` tokens across both CUDA and CPU (`ctx >= 2048` batch-order parity is tracked for `v1.1`).
- **Prefix sharing and NVMe paged KV swap:** Cross-slot radix `seq_cp` sharing (`SANDRUNES_RADIX_PREFIX=1`) cuts warm prompt latency on `Apple M4` Metal by **`20.4x` / `19.6x`** (`147.6/141.6 ms -> 7.2 ms`). Shared-prefix multi-prompt coalescing (`server-shared-prefix.h`) evaluates prefixes `>= 16` tokens once and COW-clones KV state to sibling slots. Crash-atomic Tier-2 NVMe paged KV swap (`server-kv-paged-offload.h`, `O_NOFOLLOW` + FNV-1a64) demotes evicted snapshots instead of dropping them.

---

### 5. More Tokens per Weight Read

Once decode kernels approach hardware DRAM bandwidth, further speed comes from running fewer weight reads per output token and avoiding redundant expert or embedding work.

- **`Dory 2.0` Elastic Latent Recurrence:** Supports `k=1..4` recurrent passes (`last_loop`/`per_loop` KV modes) plus live self-speculative `--loop-draft`. On `RTX 2060 Max-Q 6 GiB` (`8192` ctx), every loop count stays under **`2.96 GiB`** peak VRAM (`2,958 MiB` `per_loop k=2`, `2,914 MiB` `last_loop k=4`; moving `k=1 -> k=4` adds only **`+80 MiB`**) while cutting HTML5 no-think output tokens by **`48%-52%`**. On `Apple M4` Metal, hoisted `(i, k)` loop conditioning reuses **`126` graphs** for **`15.30 t/s`** (`+6.8%` vs `14.33 t/s` without reuse).
- **Fourteen speculative decoding engines:** Includes `draft-dflash2`, `draft-eagle3`, `draft-mtp`, `draft-dspark`, `draft-lilicorr`, ngram, and suffix-retrieval drafters. On `Apple M4 Air 24 GiB`, `Qwen4-35B-A3B IQ3_XXS` + `DFlash-2` (`n_max=3`, locked default for MoE) reaches **`38.94 t/s` code / `34.34 t/s` JSON** (**`78.7%`** of the `49.50 t/s` DRAM roof).
- **Batch-aligned verification and shared pools:** `plan_post_draft_verify_batch()` groups ready speculative-verify slots by exact `n_ubatch`-aligned buckets ahead of plain decode (`server-spec-sched.h`). A single crash-atomic cross-slot N-gram pool replaces duplicated per-slot maps (`common/ngram-cache.cpp`). Lossless `SANDRUNE_DRAFT_VOCAB_LIMIT` trims full-vocab draft LM heads, `--spec-draft-adapt` tracks rolling acceptance, and `--spec-draft-place` offloads drafters to a spare GPU or CPU.
- **MoE caching, `.kloop` v4, and CPU-resident `.keng` Engram v2:** Cross-layer working-set EMA anti-thrash eviction plus opt-in Markov expert prefetch (`SANDRUNE_MOE_PREFETCH=1`) protect active experts on tight RAM hosts, and `.kloop` v4 extends sparse compounding loops. Batched `.keng` Engram v2 lookup (`EpochDedupIndexer`, monotonic `O(1)` epoch-stamped dedup with zero per-token `memset`/hash/sort) runs in **`0.0297 ms/tok`** (**`4,366x`** faster than the `129.7 ms/tok` baseline) with **`0` VRAM**, **`0.0` bit-diff**, and `100%` CJK/Japanese top-1 parity.

---

### 6. Zero-Bloat Runtime Stack and On-Device `SandRunes-Evolve`

Fast kernels lose their edge if the wrapper takes 90 ms to launch, ships a browser runtime, or forces users to re-download gigabytes of models they already have.

- **Optional C11 `sandrunes-fast` front-door:** [`tools/sandrune/fast_cli.c`](../../tools/sandrune/fast_cli.c) answers `--help` and TTL-validated cached queries in **`~0.3 ms`** instead of `~91 ms` of Python startup.
- **Thin UIs and zero-token utility routes:** The local Web Studio (`sandrunes ui serve --open`) ships in **`< 200 KB`** with zero Electron and zero CDN dependencies; `sandrunes-tui` runs pure stdlib `curses`. Opt-in `SANDRUNE_RESULT_CACHE=1` replays byte-identical greedy `/completion` responses via a SHA-256-keyed bounded LRU (`GET /result-cache/stats`) and deduplicates identical embedding texts inside one request. `POST /v1/systemone` handles zero-token (`usage.output_tokens == 0`) routing inside the Fleet Mesh router.
- **Reuse models and wire tools in one command:** `sandrunes discover` reuses existing Ollama, LM Studio, and Hugging Face GGUF stores without copying files. `sandrunes launch claude|codex|opencode|cline|aider|openwebui` prints or execs exact client environment wiring for a running local server.
- **`SandRunes-Evolve` kernel search:** [`tools/sandrune/evolve/README.md`](../../tools/sandrune/evolve/README.md) runs constrained MAP-Elites and `GF(2)` linear swizzle layout search directly on your GPU using persistent `ABBA`/`BAAB` timing (`vk_runner.cpp`), 5-fold CV Online Ridge surrogates, fail-closed Kill Gates, and idempotent C++/GLSL patch export.
- **Safety and regression gates:** `python3 tools/sandrune/preflight_check.py` enforces **`17/17`** formal checks (Z3, BFS, SymPy, Hypothesis), SVG drift checks, and public-doc leak scans. The Monotonic Ratchet Suite (`python3 -m tools.sandrune.ratchet self-test`) enforces **`7/7`** historical regression replay at `100%` sensitivity and specificity plus **`4/4`** metamorphic graph checks.

---

## What We Tested & Rejected

SandRunes keeps defaults strictly to changes that win on real silicon. Experiments that lost, spilled registers, or hurt quality stay reverted or opt-in; full details live in [`FALSIFICATIONS.md`](FALSIFICATIONS.md).

| Experiment | Hardware | Measured Outcome | Decision |
| :--- | :--- | :--- | :--- |
| T-MAC 4-bit LUT as default `Q1_0` | Apple AGX `0x6f` | `2.31x` slower than bit-plane popcount (TG-SRAM bank conflicts) | Opt-in only (`GGML_VK_Q1_0_LUT4=1`) |
| 4-warp `128x128` `0x6f` & `BF16` `mul_mat_l` | Apple AGX `0x6f` | Spills GPRs (`1.38 TF -> 772 GF`; `BF16`: `255` GPRs / `241` spills) | Keep 16-warp `WM=32, WN=32`; `BF16` off |
| `flash_attn_cm1_flip` (`kvsep`) | Apple AGX `0x6f` | `255` GPRs / `227` spills (`-32.5%` `pp512`, `294.4 -> 248.9 t/s` `pp2048`) | Reverted |
| `IQ2_XS` Part B `Q8_1` `sdot4` | Steam Deck RDNA2 | `-12.9%` `tg64` (`25.64 -> 22.34 t/s`) vs Part A `f16` | Keep Part A `f16` default |
| `DFlash-2` `n_max >= 6` on MoE | Apple M4 Metal | `34.34 / 38.94 t/s` (`n=3`) drops to `18.90 / 21.30 t/s` (`n=12`) | Lock `n_max=3` default for MoE |
| `DSpark` / `ngram-simple` on `60 GB/s` UMA | Steam Deck RDNA2 | Multi-token verify multiplies MoE reads (`ngram-simple`: `-16%` to `-41%`) | Off by default below `100 GB/s` |
| `IQ2_XXS` SIMD expert dedup (`M4-2`) | Apple M4 Metal | `-1.4%` mean with `DFlash-2` (low collision on 192E + LUT preload) | Reverted |
| `--state-type f16` & `q4_0` KV on `Qwen4-192E` | Apple M4 Metal | Breaks early EOS stop (`pred_n=50 -> 187/192`), `-13.5%` to `-19.2%` | Keep `f32` state and `q8_0` KV |
| 8-lane `Q6_K` & unhoisted `IQ4_XS`/`MXFP4` | Vulkan multi-vendor | `Q6_K` `-22.7%` (unaligned `210 B` blocks); LUT unhoist `-8%` to `-68%` | Keep 16-lane `Q6_K` & hoisted LUTs |

---

## Milestone Release Notes

- **[`v1.0.0`](../../CHANGELOG.md#v100---2026-12-28) (2026-12-28):** Production `1.0.0` release unifying 12 verified silicon targets, the six performance pillars, SLSA build provenance, `OECP-1.0` `NeuralSplice`, `Dory 2.0`, `FITQ 2.0`, C11 `sandrunes-fast`, `< 200 KB` Web Studio, `25,721` Vulkan operator checks, `17/17` formal proofs, Monotonic Ratchet Suite, and deterministic benchmark SVGs.
  - Added launch gates, SLSA build provenance attestations, canonical branding, and reproducible benchmark SVGs ([`#450`](https://github.com/KyaniteLabs/SandRunes/pull/450)), plus the Monotonic Ratchet Suite with historical regression replay and metamorphic graph checks ([`#445`](https://github.com/KyaniteLabs/SandRunes/pull/445)).
  - Completed cross-vendor multi-quant (`Qwen3.5-4B` 7-quant + `q8_0` KV) and `27B-30B` big-dense sweeps across Honeykrisp `0x6f`/scalar, `KosmicKrisp`, Metal `M1`/`M4`, RDNA2, RTX 2060 Vulkan/CUDA, `GTX 1060`, `Jetson Orin Nano`, `2x T4`, `L40S`, `RTX PRO 6000`, Intel Gen9, and `EPYC Zen 4`.
  - Fixed `Apple M4` `REAP-E176` Metal concurrency (`O(N)` GDN fusion cache, `GGML_OP_GLU` inplace removal), restored CUDA `small_k=true` `MMVQ` occupancy, added Pascal `sm_61` 2D `Q4_K`, fixed Honeykrisp `8x8` `GATED_DELTA_NET` lazy compile, added `OECP` `1536 -> 1537` SWA boundary parity notes, and updated `FITQ 2.0` GGUF v3 packing.
  - Landed batched CPU-resident `.keng` lookup (`4,366x`), tight Vulkan compute-only/execution-only WAR barriers, fail-closed `FLASH_ATTN_EXT` autotune DB, native Vulkan `SSM_SCAN` `d_state == 64`, crash-atomic Tier-2 NVMe paged KV swap, aligned speculative verify batching, shared cross-slot N-gram pool, shared-prefix multi-prompt coalescing, 2-step multi-target installers, PyPI/`uv` local wheel packaging + SHA-256 bootstrapper, and 4-target OCI `Dockerfile`.
- **[`v0.10.3`](../../CHANGELOG.md#v0103---2026-12-24) (2026-12-24):** Greedy-only SHA-256 server result dedup cache and embedding dedup fan-out, loop MoE route replay and live `loop_draft`, Linux `udmabuf` `dma-buf` zero-copy export with atomic `CLOEXEC` and memfd seals, Pascal `sm_61` cubins, Android Gradle 9 / AGP 9 migration, TypeScript SDK CI, and mobile diagnostic privacy redaction.
- **[`v0.10.2`](../../CHANGELOG.md#v0102---2026-12-23) (2026-12-23):** `NVIDIA Dory 2.0` Elastic Latent Recurrence with hoisted `(i, k)` loop conditioning, rectangular `GATED_DELTA_NET` (`S_k != S_v`) across CPU/CUDA/Metal/Vulkan, `depth_ladder_opd`, `.kloop` v4, smart-router `auto` proxy, and Homebrew formula packaging.
- **[`v0.10.1`](../../CHANGELOG.md#v0101---2026-12-22) (2026-12-22):** Durable append-only JSONL sessions, capability-scoped `sandrunes://pair` URIs, zero-token `POST /v1/systemone`, fail-closed MCP preconditions, cross-surface CLI/TUI/Web/mobile UX parity, and physical-ceiling wins (`M4` short-`K` `Q8_0`, `RDNA2` short-`K` `Q2_0`/`Q2_K`/`Q3_K`, Honeykrisp `IQ2_XS` `MMID_BATCH` exclusion).
- **[`v0.10.0`](../../CHANGELOG.md#v0100---2026-12-21) (2026-12-21):** Cross-slot radix KV sharing (`20.4x` M4 speedup), target `lm_head` vocab shortlist, `DFlash-2` + `LLGuidance` tuning, unified plural `sandrunes` CLI with backwards-compatible aliases, `sandrunes recommend`, `X-Sandrune-Priority` preemption, and release workflow packaging.
- **[`v0.9.0`](../../CHANGELOG.md#v090---2026-12-18) (2026-12-18):** Fleet Mesh LAN/Tailnet discovery (`_sandrune._tcp`, strict SSRF guards, native iOS/Android clients), Bare-Metal AMD RDNA2 Van Gogh PSP v11.5 firmware staging, AGX `0x6f` `dest_end` overlap guards, and relocatable RPATH packaging.
- **[`v0.8.1`](../../CHANGELOG.md#v081---2026-12-18) (2026-12-18):** Loopback enforcement in `ui_server.py`, shell-quoting hardening, PRO-KV restore fingerprint validation, 64-bit CUDA `mmvq.cu` offsets, iOS ARC lifecycle fixes, and SHA-pinned GitHub Actions.
- **[`v0.8.0`](../../CHANGELOG.md#v080---2026-12-18) (2026-12-18):** `Apple9` quantized-KV FlashAttention (`+77.3%`), `64x64` wide Metal `mul_mm`, Honeykrisp scalar `mul_mm` (`+34.8%` stock Mesa), RDNA2 4-subgroup LDS IQ MoE (`+49-136%`), `Jetson Orin Nano` `sm_87` kernels (`F8_E4M3 +266.6%`), Intel Gen9 `i915` pending-work guard, and universal blind `SandRunes-Evolve`.
- **[`v0.7.0`](../../CHANGELOG.md#v070---2026-12-17) (2026-12-17):** `_agx` `n=1` decode roof kernels, `MoltenVK` & `KosmicKrisp` per-chip tuning, Turing `cm1` & `Q5_K` `98.7%` roof, Gen9 zero-spill decode & MoE `+188.7%`, lossless SoA repacks, `SandRunes-Evolve`, native Windows/Android/iOS apps, and freestanding UEFI bare-metal mode.
- **[`v0.6.0`](../../CHANGELOG.md#v060) (prior tagged release):** Honeykrisp `0x6f` `128x128 BK=64` prefill, Zero-Bounce UMA (`posix_fadvise` + `--load-mode dio`), `Q1_0` SB8 bit-plane popcount, `RMS_NORM_SANDWICH`/`SSM_CONV_MUL` fusions, atomic `VkPipelineCache`, and `verify_formal.py`.

---

## Verify Downloads (SHA-256 & SLSA)

Every GitHub Release ships a unified `SHA256SUMS.txt` and SLSA build provenance attestations for all release archives.

```bash
# 1. Verify SLSA build provenance against this repository
gh attestation verify sandrunes-<tag>-<target>.tar.gz -R KyaniteLabs/SandRunes

# 2. Verify SHA-256 digest (Linux: sha256sum -c; macOS: shasum -a 256 -c)
sha256sum -c SHA256SUMS.txt --ignore-missing

# 3. Verify local GPU, driver, memory, and cache health
sandrunes doctor

# 4. Generate a privacy-scrubbed local benchmark receipt (zero auto-upload)
sandrunes prove /path/to/model.gguf --compare-stock --markdown --device-label "My GPU"
```

---

## Credits

SandRunes builds on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), [PrismML](https://github.com/PrismML-Eng/llama.cpp) (`Q1_0` / `Bonsai`), [FITQ](https://github.com/Morrowmake/fitq) (`FITQ 2.0`), [NeuralSplice / OECP-1.0](https://github.com/joshuaswarren/neuralsplice), [Mesa](https://gitlab.freedesktop.org/mesa/mesa), and [Asahi Linux](https://asahilinux.org/). Full attributions live in [`NOTICE`](../../NOTICE) and [`HARDWARE.md`](HARDWARE.md#credits-and-ai-disclosure).
