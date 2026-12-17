# Changelog

All notable changes to **SandRunes** (`KyaniteLabs/SandRunes`) are documented in this file.

## [v0.7.0] - 2026-12-17

Release preparation synced across `v0.6.0..main` (70+ merged PRs through PR #74) for `v0.7.0`.

### Branding & Cross-Vendor Vulkan Engine (`ggml-vulkan`)

- **SandRunes Branding & CLI Aliases (#13):** Adopted **SandRunes** as the public display name while keeping backwards-compatible `sandrune`/`sandrunes` and `sandrune-tui`/`sandrunes-tui` entrypoints.
- **Apple Silicon Linux (Honeykrisp AGX `0x6f` & Stock Mesa) (#7, #8, #28, #50, #55, #68):**
  - Added dedicated FP32-accumulating `_agx` `n=1` decode roof kernels (`AGX_ROLL_N1`, hoisted `uvec2` `Q8_0_SB8_K8`, `IQ4_NL_SB8_K16`, `Q4_0_SB8_K16`, 2-row pipelined `F16`, `Q5_K` pipe8), reaching `89.1%-96.5%` empirical roof (`q8_0` `156.4 GB/s`, `q4_0` `142.9 GB/s`, `f16` `142.8 GB/s`, `q6_K` `142.3 GB/s`, `q4_K` `136.2 GB/s`, `0` spills) and resolving K-quant FP16 overflow.
  - Added opt-in AGX `0x6f` BK64 B-prefetch and BK32 ping-pong matmul pipelines with SPIR-V/Z3 verification, fixed Honeykrisp F16 robustness, and sealed `prefer_f16_b`.
- **Apple Silicon macOS (`MoltenVK` & `KosmicKrisp`) (#9, #42, #45, #53, #54, #58, #59):**
  - Added per-chip M1 and M4 tuning (`ggml_vk_is_apple_m4`, opt-in guard `GGML_VK_ENABLE_M4_TUNING`) isolated from Linux Honeykrisp and discrete GPUs.
  - Matched native Metal on Apple M1 (`96.3%-101.8%` of Metal on KosmicKrisp, `93.3%-98.3%` on MoltenVK; `+87.6%` KK `pp512`, `+22.6%` MVK `tg64`, `20,950/20,950` `test-backend-ops` PASS).
  - Delivered `+59.4%` MoltenVK / `+93.8%` KosmicKrisp `pp512`, `+12.2%` MVK `tg64`, and `+394.1%` (`4.94x`) GDN `T=512` on Apple M4 (`Qwen4-35B-A3B-GSQ-RCO Q3_K`; `1,004/1,004` targeted + `8,456/8,456` `MUL_MAT`+`ID` matrix checks PASS).
- **NVIDIA Turing+ (`DP4A` + `KHR_coopmat`) (#40, #43, #46, #59, #60, #61, #68):**
  - Landed evolved `cm1` tiles (`Q6_K +64.4%` to `9.25 TF`, `Q5_K +74.3%` to `11.38 TF`, `Q4_K +22.8%` to `11.86 TF`), `Q5_K` `n=1` `243.92 GB/s` (`98.7%` empirical roof), multi-col `MMVQ` winners (`+88%` to `+221%` at `n=8`), live-verified Turing `Q6_K` wins, default fused `SWIGLU_{Q4_K,Q5_K,F16}` (up to `+17.6%`), expert-aware MoE `MUL_MAT_ID` (up to `+95.6%`), and generalized partial GQA FlashAttention (`1.49x-3.24x`).
- **AMD RDNA2 (Steam Deck `RADV`) (#21, #25, #26, #40, #47, #62, #68):**
  - Landed evolved `n=1` decode across `8/10` quants at `91.1%-93.7%` of `88.0 GB/s` LPDDR5 spec (`95.4%-99.5%` empirical roof, `0` VGPR spills; `q3_K +12.2%`, `q5_K +10.0%` at `81.1 GB/s`, `q2_K +9.4%`, `iq4_xs +8.2%`), `IQ4_NL` MMQ `+79.9%` (`2.51 TF`), `F16` MMQ `+26.2%`, `nr=4` K-quant decode, `Q4_0`/`Q3_K` MMVQ re-enablement, and `Q4_0_SB8` default gating.
- **Intel UHD Gen9 (`ANV` non-DP4A) (#30, #51, #59, #60, #61):**
  - Eliminated register spills (`0:0` GRF spills, `0 B` scratch) across tuned `n=1..8` decode (`Q4_K +48.7%`, `Q5_K +41.5%`), default fused QKV/SwiGLU (`SWIGLU_IQ4_NL +12.6%`, `QKV_Q4_0 +11.9%`), expert-aware MoE `MUL_MAT_ID` (`35/35` wins up to `+188.7%`), and partial GQA FlashAttention (`1.19x-2.16x`).
- **Lossless SoA Repacks, Fusions & Long-Context Kernels (#7, #8, #10, #11, #12, #18, #19, #29, #48, #64):**
  - Added lossless `Q4_0_SB8`, `Q6_K_SB8`, `IQ4_NL_SB8`, and `MXFP4_SB16` (`272 B`) SoA layouts, `H64+FWHT` pooled diagonal scaling, FP32-safe `Q5_0`/`Q5_K`/`IQ4_NL` fused decode, portable FP16 coopmat chunk-16 GDN prefill, QSA 1M scan (`top_k_rows`), MTP shared target/draft buffers, multi-view GGUF, CPU-resident lazy `mmap` preservation under `-lm auto` on Vulkan iGPUs, and geometric KV cache support (`SKVP` v1, `SPH2_PAIR16`, `SPH3_PAIR64`).

### `SandRunes-Evolve` Closed-Loop Kernel Optimizer & Roofline Calibration

- **Evolutionary Search & Verification Pipeline (#5, #14, #16, #24, #27, #32, #33, #62, #65, #66, #67):**
  - Built constrained MAP-Elites + island archive, `GF(2)` linear swizzle layout search, 5-fold CV Online Ridge surrogate, persistent ABBA/BAAB `vk_runner.cpp`, zero-knowledge unseen-chip bootstrap, fail-closed SPIR-V validation & `99.0%-99.9%` roof Kill Gates, idempotent per-device C++/GLSL patch export, and multi-threaded SIMD bare-metal CPU evaluator (`ARM64 SDOT` + `AVX2/VNNI`).
- **True-Silicon Memory-Roof & Cold-DRAM Calibration (#31, #55, #70, #73):**
  - Added standalone Vulkan 1.1+ DRAM read/copy calibrator (`bench_memory_roof.py`, `vk_roof_probe.cpp`), cold-DRAM rotating weight pool (`--cold-pool-mib`), unrolled STREAM roof probe, order-independent residency-aware flywheel anomaly gating, CPU `effective_working_set_bytes` residency verification, macOS/POSIX RAM fallbacks, and overflow-safe `VramTracker`.

### Silica Reticle v4.1 UI, Multi-Platform Support & OS-Less Bare-Metal UEFI

- **Silica Reticle v4.1 TUI & Opt-In Web GUI (#72):**
  - Upgraded pure-stdlib `curses` `sandrune-tui` with a HiDPI 2x4 Unicode Braille Chladni standing-wave renderer across 4 modes, `99.0%` floor / `99.9%` goal vernier ticks, honest `*SLC` vs `DRAM` labels, and 4 views (`Overview`, `Models`, `Fleet`, `Evolve`).
  - Added strictly opt-in `sandrune ui {status,install,uninstall,serve}` backed by `tools/sandrune/ui_server.py` and a self-contained web GUI (`0` CDN/Electron dependencies, atomic SHA-256 verification, strict CSP headers, `O_NOFOLLOW` symlink guards, validated localhost binding).
- **Native Windows, Android & iOS/iPadOS Support (#36, #37, #38, #39, #71, #73, #74):**
  - Shipped native Windows Vulkan (`VkPipelineCache`, Win32 Engram, CP1252-safe `sandrune-tui --once`, CI), Android NDK `arm64-v8a` Vulkan + JNI/AAR + `adb` Evolve + Gradle Kotlin compile/unit-test CI (`:compileDebugKotlin :testDebugUnitTest`), iOS/iPadOS `ggml-metal` XCFramework + SwiftPM + Jetsam guard + Xcode CI, and Silica Reticle v4.1 native iOS SwiftUI and Android Jetpack Compose GUIs with native local `.gguf` file pickers (`.fileImporter` / `OpenDocument`), off-main-thread streaming copies, startup model rediscovery, active-model replace guards, and `Mutex`-serialized load/unload lifecycle.
- **Optional Bare-Metal UEFI Mode (`baremetal/`) (#35, #41, #44, #69):**
  - Shipped freestanding `BOOTX64.EFI` and `BOOTAA64.EFI` OS-less LLM engines (`SSE2`/`AVX2+FMA` + LAPIC SMP on `x86-64`, `NEON` + PSCI `EL1`/`EL2` SMP on `ARM64`, strict W^X page tables, `Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`, Steam Deck USB target, QEMU/OVMF/AAVMF-verified `0.000e+00` NMSE across `1` vs `4` cores).
  - Added freestanding AMD RDNA2 PM4 Type-3 compute encoder, 2048-byte upstream-aligned `v10_compute_mqd`, and `gfx1033` Wave32 smoke kernel staging (`gpu_ready=0` honest fallback pending live PSP/MEC silicon bringup).

### Model Runtime Extensions (`.kloop` v3, `.keng`, MTP & MoE)

- **Compounding Sparse-Loop `.kloop` v3 Runtime (#49, #52, #56, #57):** Added `.kloop` v3 parser with shared SHA-256 verification, deterministic stable top-k, checked-finite op, variable-k MoE width, virtual KV slots, GPU-native hard expert exclusion, and prompt-only difficulty controller with CLI integration.
- **Engram, MTP & MoE Tooling (#15, #22, #23, #34):** Truncated Engram `.keng` LCP rollback history and pruned zero-alpha pass slots; added MTP TVD vocab-tail audit, `S_freq` vocab remap with DeepInfer bridge, MoE capacity flow solver, and GDN state-error envelope.

### Formal Verification, Tooling & Documentation

- **Compiled-SPIR-V Z3 & Preflight Guardrails (#3, #6, #17, #20, #63):** Added compiled-SPIR-V Z3 formal verifier with compositional DAG proof cache (`tools/sandrune/verify_spirv/`), deterministic `tools/sandrune/preflight_check.py` (`14/14` core checks in `verify_formal.py` + `10` standalone Z3/SymPy/Hypothesis verifiers), `docs/sandrune/REVIEW-CHECKLIST.md`, refreshed public README/docs/hero assets, and Kyanite Labs contribution terms.

---

## [v0.6.0]

Prior tagged release establishing Apple Silicon Linux Honeykrisp `0x6f` `128x128 BK=64` prefill, Zero-Bounce UMA (`posix_fadvise` + `--load-mode dio`), `Q1_0` Zero-`pcw` Bit-Plane Popcount + SB8 (`144 B`), `RMS_NORM_SANDWICH`/`SSM_CONV_MUL` graph fusions, multi-GPU `sandrune` CLI/TUI, atomic `VkPipelineCache`, and `verify_formal.py` (`14/14` checks).
