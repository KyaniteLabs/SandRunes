# Changelog

All notable changes to **SandRunes** (`KyaniteLabs/SandRunes`) are documented in this file.

## [v0.9.0] - 2026-12-18

Fleet Mesh inference across LAN and Tailnet devices, Bare-Metal AMD RDNA2 Van Gogh PSP v11.5 firmware staging & MMIO bring-up, Apple AGX `0x6f` formal register-overlap hardening, Vulkan `IQ3_XXS` matmul acceleration, and relocatable shared-library packaging (PRs [#124](https://github.com/KyaniteLabs/SandRunes/pull/124) through [#129](https://github.com/KyaniteLabs/SandRunes/pull/129)).

### SandRunes Mesh: Cross-Device LAN & Tailnet Inference ([#129](https://github.com/KyaniteLabs/SandRunes/pull/129))

- **Zero-Config Peer Discovery & Strict SSRF Guard (`tools/sandrune/mesh.py`, `tools/sandrune/test_mesh.py`):** Added a pure-stdlib RFC 6762/6763 `_sandrune._tcp` mDNS advertiser and browser (`dns-sd`, `avahi`, and raw UDP multicast fallback), Tailnet peer discovery (`100.64.0.0/10` and `*.ts.net`), `0600` saved peer persistence, and strict private-network validation rejecting link-local (`169.254.0.0/16`, `fe80::/10`), multicast, and public internet endpoints.
- **CLI Sharing & Discovery (`tools/sandrune/sandrune`):** Added `sandrune serve --share [--share-scope tailnet|lan] [--share-token]` (passing bearer credentials via `LLAMA_API_KEY` environment rather than `argv` and keeping `--bind` loopback-safe by default) and `sandrune peers` / `sandrune mesh` (`--json`, `--add`, `--remove`, `--probe`).
- **Web GUI & Terminal UI Routing (`tools/sandrune/ui_server.py`, `tools/sandrune/ui_assets/index.html`, `tools/sandrune/sandrune-tui`):** Added loopback-gated `GET`/`POST` `/api/peers` endpoints, verified `peer_id` SSE chat proxying in `/api/chat/stream`, an interactive Chat Node selector + `+ Add Tailnet / LAN peer` drawer in the Web UI, peer routing in `sandrune-tui`, and UTF-8 `LC_ALL=C` decoding hardening for systemd status reads.
- **Native Mobile Mesh Clients (`mobile/ios/`, `mobile/android/`):** Added `SandruneMesh.swift` (`NWBrowser` Bonjour + Tailnet validator + `SandruneRemoteChatClient` SSE streaming) with an interactive Fleet Mesh picker & `+ Add Fleet Peer` sheet in `SandruneMobileAppView.swift` that works with zero local GGUF loaded on iPhone/iPad (`MARKETING_VERSION` `0.9.0`, build `86`), plus `SandruneMeshClient.kt` (`NsdManager` + Tailnet validator + SSE client) on Android.

### Bare-Metal AMD RDNA2 Van Gogh GPU Bring-Up ([#126](https://github.com/KyaniteLabs/SandRunes/pull/126), [#128](https://github.com/KyaniteLabs/SandRunes/pull/128))

- **PSP v11.5 `SRFW` v2 Multi-Component Staging (`baremetal/gpu/`):** Added the `VGB2` multi-component firmware bundle parser, Van Gogh PSP v11.5 ring/command staging, real SteamOS `psp_firmware_header_v1_0` 256-byte wrapper stripping for `vangogh_toc.bin` and `vangogh_asd.bin`, and an injectable BAR5 MP0 MMIO submitter (`bm_rdna2_psp_mmio_submit_bringup` across `C2PMSG_35`/`64`/`67`/`69..71`) with fail-closed negative tests under hosted C17 ASan/UBSan.
- **Firmware Packer CLI (`sandrune baremetal pack-fw`):** Added `--from-dir` automatic component discovery with bounded `16 MiB` `.bin.zst` decompression and in-directory symlink validation, verified end-to-end against all 6 live Van Gogh firmware blobs.

### Apple AGX `0x6f` Safety, Vulkan `IQ3_XXS`, Packaging & CI ([#124](https://github.com/KyaniteLabs/SandRunes/pull/124), [#125](https://github.com/KyaniteLabs/SandRunes/pull/125), [#127](https://github.com/KyaniteLabs/SandRunes/pull/127))

- **AGX `0x6f` `dest_end` Guard (`mesa-honeykrisp-coopmat-rfc.patch`, `verify_formal.py`):** Added Z3 Theorem 1.4b and tightened the Mesa `0x6f` register-overlap guard to check full destination span `dest_end` against source registers.
- **Vulkan `IQ3_XXS` `mul_mm` (`mul_mm_funcs.glsl`, `ggml-vulkan.cpp`):** Enabled `LOAD_VEC_A=8` vectorized shared-memory staging for `IQ3_XXS` cooperative-matrix and scalar `mul_mm`.
- **Relocatable Shared-Lib RPATH & CI Guardrails (`CMakeLists.txt`, `.github/workflows/sandrune-ci.yml`, `preflight_check.py`):** Defaulted standalone `BUILD_SHARED_LIBS=ON` builds to `$ORIGIN` / `@loader_path` RPATH and wired full `preflight_check.py` invariants and `AGENTS.md` size-budget enforcement into CI.

---

## [v0.8.1] - 2026-12-18

Security, correctness, mobile lifecycle, packaging, and CI hardening release following the 6-pillar `v0.8.0` audit ([PR #122](https://github.com/KyaniteLabs/SandRunes/pull/122)).

### Security & Control-Plane Hardening (`tools/sandrune/`)

- **Loopback Enforcement (`ui_server.py`):** Restricted `create_ui_server()` to loopback bind hosts (`127.0.0.1`, `::1`, `localhost`) and enforced `_is_loopback_peer` across `_handle_read`, `_handle_code_post`, and `_handle_chat_stream`, closing a remote `/api/code/exec` & `/api/code/agent` bypass under `--host 0.0.0.0`.
- **Copy-Paste Shell-Injection Fix (`ui_assets/index.html`):** Replaced `shq()` blacklist quoting with strict whitelist `/^[A-Za-z0-9_@%+=:,./-]+$/` (matching `shlex.quote`) so shell metacharacters (`;`, `|`, `&`, `()`, `<>`, `!`) in local GGUF filenames are always quoted.
- **Sandbox, UI Server & Recommender (`code_mode.py`, `ui_server.py`, `sandrune`, `sandrune-tui`, `model_recommender.py`):** Added explicit boolean `seccomp` status to Code Mode receipts, acquired worker slots before `subprocess.Popen` with idempotent lock-guarded release, capped UI file reads (`max_bytes`), pinned `localhost -> 127.0.0.1` in `/api/chat/stream`, preserved `~/` expansion in display commands, hardened `ChatStream.request()` URL parsing and `RecursionError`/`NaN` handling in `sandrune-tui`, caught `RuntimeError` in `sandrune code`, and validated `kv_type` in `rank_local_models`.
- **Offline STT Deadlock Fix (`local_stt.py`):** Constructed and started `sounddevice.RawInputStream` outside `Dictation._lock` so PortAudio callbacks cannot deadlock `Pa_StartStream`.

### Engine Correctness (`src/`, `ggml/`)

- **PRO-KV Restore Integrity (`llama-kv-cache.{h,cpp}`, `llama-memory*.h`, `llama-context.cpp`):** Preserved restored RoPE fingerprints across restore -> immediate re-save, rejected unbound non-empty snapshots (`has_rope_fp != 1`), and validated restored RoPE fingerprints upfront during `state_read_data` / `state_seq_read_data` with hybrid recurrent rollback.
- **Vulkan & Cross-Backend Guards (`ggml-vulkan.cpp`, `ggml-backend.cpp`):** Added 512-invocation workgroup limit, `UINT32_MAX` flattened count, and `minStorageBufferOffsetAlignment` checks to `ggml_vk_can_fuse_snake`; replaced single scalar FA halving with a `row_split`-floored loop plus matching 13-arg `use_prokv=true` `supports_op` shmem validation; skipped no-op `soa_layout_gen` increments; batched `ggml_backend_tensor_copy_n` by contiguous destination `buft` runs to preserve mixed-backend copy ordering.
- **CUDA MMVQ 64-Bit Offsets (`mmvq.cu`):** Widened destination, bias, and gate-bias pointer offsets to `size_t` and `calc_launch_params` numerator to `int64_t`.

### iOS, Packaging & CI Supply Chain

- **iOS Lifecycle & ABI Safety (`sandrune_ios.mm`, `VoiceInput.swift`, `project.yml`):** Retained the `NSNotificationCenter` thermal observer under ARC on a serialized `NSOperationQueue`, wrapped all remaining `extern "C"` exports in `try/catch (...)`, restored `draft.original` safely after `finish()` on dictation `cancel()`, moved `deinit` `AVAudioSession` cleanup onto `DispatchQueue.main.async`, and bumped `MARKETING_VERSION` to `0.8.1`.
- **CI, Packaging & Docs (`.github/workflows/sandrune-ci.yml`, `PKGBUILD`, `preflight_check.py`, `README.md`, `BENCHMARKS.md`):** Pinned all GitHub Actions in `sandrune-ci.yml` to 40-hex SHAs with `permissions: { contents: read }`, expanded CI to run all 12 Python suites plus `thermal.cpp`, installed `ui_server.py` and `ui_assets/index.html` in `PKGBUILD`, expanded preflight lint and public-doc leak scans, and clarified M1 Pro Stock Mesa baseline labels.

---

## [v0.8.0] - 2026-12-18

Release preparation across `v0.7.0..main` (45 merged PRs through PR #120) with uncontended cross-silicon `v0.8.0` (`08f1c76`) vs `v0.7.0` (`01875f0`) verification across Apple M4 Metal (`Apple9`, 24 GB MBA & cooled 16 GB Mac Mini), Apple M1 Pro Linux (`Honeykrisp` scalar + `0x6f`), AMD RDNA2 (`Steam Deck` `RADV`), NVIDIA Jetson Orin Nano Super (`CUDA sm_87`), and Intel UHD Gen9 (`ANV`).

### Apple Silicon Metal (`ggml-metal`: Apple7 / Apple9)

- **Apple9 Quantized-KV FlashAttention Decode (#114):** Reuses unpacked KV across grouped query heads (`nq=1`) and F16 scratch storage (`nq=4`) on Apple9 (`+42.7%` median across 58 cells, `5,669/5,669` `FLASH_ATTN_EXT` PASS). Verified on cooled M4 Mac Mini: `q4_0` `kv=2048 nb=4` **`+77.3%`** (`301.9 -> 170.4 us`), `q4_0` `kv=4096 nb=4` **`+52.9%`**, `q8_0` `kv=4096 nb=4` **`+29.9%`**, `q8_0` `kv=2048 nb=4` **`+26.1%`**, `LFM2.5-8B-A1B` `q4_0` KV @ `d=2048` **`79.3 t/s`** (matching `f16` KV at 1/4 memory).
- **Apple9 64x64 Wide `mul_mm` Prefill & TG-LUT Gate (#113, #115):** Added `64x64` wide `mul_mm` tiles for aligned Apple9 `Q3_K`/`Q6_K` (`+9-14%` peak prefill) and gated `Q1_0`/`Q2_0`/`IQ2_S` TG-LUT off on Apple9 (`+109.7%` `Q1_0` / `+124.3%` `Q2_0` vs un-gated TG-LUT; M4 Mac Mini `Bonsai-27B-Q1_0` `69.0 pp512 / 20.3 tg64`).
- **Apple7/Apple9 Quantized Matvec & Qwen4/MoE Cache (#93, #101, #103, #106, #108):** Cooperative 4-bit FP32 TG-LUT on Apple7/Apple8 (`Q1_0 +20.2%`, `Q2_0 +16.6%`, `IQ1_S`/`IQ1_M`/`IQ2_S` `+13-18%`), `Q3_K` coalescing (M4 Mac Mini `Q3_K` `n=1` **`+67.1%`**, `510.3 -> 305.3 us`), and upstream `#34164`/`#34911`/`#34985`/`#34789` ports (`Qwen4-35B-A3B IQ3_XXS` M4 Air `pp512` `224.0 -> 250.5 t/s`, **`+11.8%`**).

### Cross-Vendor Vulkan Engine (`ggml-vulkan`: Honeykrisp, RDNA2, Intel ANV)

- **Apple M1 Pro Linux Honeykrisp Stock Scalar & `0x6f` (#86, #97, #107):** Added 8-warp `WMITER=1` scalar `mul_mm` tiles + occupancy selector, `ROLL_SCALAR_K`, and scalar FA staging on stock non-coopmat Mesa. Uncontended M1 Pro Linux receipts (`08f1c76`, `1,360/1,360` `MUL_MAT_ID` PASS):
  - `Qwen3-4B Q4_K_M`: `pp512` `161.1` (Stock Mesa) -> **`217.3 t/s` (`+34.8%` `v0.8.0` stock Mesa)** -> **`390.4 t/s` (`2.42x` `0x6f`)** | `tg64` `26.2 -> 31.0 t/s` (`+18.4%`).
  - `MiniCPM5-15B IQ4_XS`: `pp512` `191.5 -> 205.2` (scalar) -> **`414.8 t/s` (`2.17x` `0x6f`)** | `tg64` `30.0 -> 32.7 t/s` (`+8.8%`).
  - `LFM2.5-24B-A2B Q3_K`: `pp512` `164.5 -> 180.4` (scalar) -> **`347.9 t/s` (`2.12x` `0x6f`)** | `tg64` `27.2 -> 32.6 t/s` (`+20.0%`).
  - `Qwen4-35B-A3B IQ2_XXS` (`47.5B`, 192E): `pp512` `113.8 -> 128.7` (`+13.1%` scalar) -> **`231.5 t/s` (`2.03x` `0x6f`)** | `tg64` `14.2 -> 20.2 t/s` (`+42.4%`).
  - `Bonsai-27B Q1_0`: `pp512` `46.7 ->` **`62.0 t/s` (`+32.8%`)** | `tg64` `15.8 -> 16.8 t/s` (`+6.5%`).
- **AMD RDNA2 Steam Deck (`RADV`) (#84, #94, #96, #109, #116, #118):** Added hardened Vulkan command-buffer replay, 9-quant MoE `q8_1` wave64 (`+3-21%`), 4-subgroup LDS IQ MoE matvec + `max_tpe=2` (`+49-136%` MoE prefill), GDN SLM chunked prefill, SwiGLU decode fusion + `m<=8192` cliff fix, short-K `Q4_K`/`Q8_0`, `IQ1`/`IQ2` integer-dot `mul_mmq`, and `cpy_tensor_n` interval guard. Verified **`10/10` real-model cells positive** vs `v0.7.0` (`1,372/1,372` `MUL_MAT_ID` PASS): `Qwen4-35B-A3B IQ2_XXS` **`157.5 -> 190.8 t/s` `pp512` (`+21.1%`) / `21.3 -> 23.5 t/s` `tg64` (`+10.5%`)**, `MiniCPM5-15B` **`+6.5%`**, `Gemma4-E4B` **`+7.5%`**, `Qwen3.5-4B` **`+6.5%`**, `Qwen3.5-9B` **`+5.2%`**.
- **Intel UHD Gen9 (`ANV` non-DP4A) (#98, #116):** Tightened `DMMV_WG_SIZE_SUBGROUP` above `m=512` (`LFM2.5-1.2B Q8_0` `tg64` **`+13.1%`**, `7.08 -> 8.01 t/s`) and added the `i915` pending-work guard (`device->limit_pending_work`), eliminating silent 20-second `ErrorDeviceLost` kernel hangcheck cancellations on long 27B prefills (`Bonsai-27B-Q1_0` now completes all 27.6 TFLOPs cleanly at `281-288 GFLOP/s`, `5.53-5.66 t/s`, `1,372/1,372` `MUL_MAT_ID` PASS).
- **PRO-KV v2, `dequant_transpose` & Upstream Ports (#80, #83, #87, #100, #102):** Added PRO-KV v2 fused in-tile F32 FlashAttention RoPE add-back, `dequant_transpose` pre-pass (`Q4_0`/`IQ4_NL`/`SPH2_KV`/`SPH3_KV`), tiled CPU FlashAttention for quantized/asymmetric KV (`#33664`), child compute buffer sharing (`#34202`), and misaligned `MUL_MAT_ID` / `SNAKE` / `ggml-alloc` fixes (`#34898`, `#34679`, `#34678`, `#34737`).

### NVIDIA CUDA (`ggml-cuda`: Jetson Orin Nano `sm_87` & Universal `mmvq.cu`)

- **Jetson Orin Nano Super `sm_87` (8-SM) Kernels (#119):** Optimized FP8/NVFP4/MXFP4/Q4/Q5/IQ4_XS kernels and guarded `Q3_K` tail (`F8_E4M3 N=1 +266.6%`, `Q5_1 N=8 +70.2%`, `Q4_0 N=8 +67.2%`, `Q4_1 N=8 +64.5%`, `IQ4_XS N=5 +45.3%`, `Q5_0 N=8 +41.4%`, `MXFP4 N=1 +29.9%`, `NVFP4 N=512 +19.4%`, `Q4_K N=2/3 +14.0%/+12.0%`; `4,148/4,148` executed ops + 65,536/65,536 FP8 + 256/256 NVFP4 bit-exact).
- **Universal CUDA `mmvq.cu` Bounds & 64-Bit Rebase (#120):** Bounded partial-row bias reads and destination stores by `nrows_x` across all CUDA GPUs, clamped partial-block weight/gate/prefetch reads to `row0`, rebased per-row pointers in 64-bit `size_t` before K (preventing 32-bit `INT_MAX` overflow on large multi-expert / strided tensors), and added 22 odd-M (`m=45`) regression tests (`0` `nvcc 12.6.68` warnings across `sm_75/80/87/89`; `2,936/2,936` `MUL_MAT` PASS on Jetson `CUDA0`).

### SandRunes v6.0 UI, Mobile, STT & `SandRunes-Evolve`

- **Obsidian Basalt Silica v6.0 Design System & Craft Audit (#85, #89, #91, #92, #111, #112, #117):** Shipped the Obsidian Basalt Silica dark palette, iPad/tablet adaptive Command Deck, animated 15fps photolithographic ASCII backdrop + instrument frames across Web GUI, `sandrune-tui`, Android Compose, and iOS SwiftUI (`TasteCheck 2.0.1` CI gate, native iOS chat & on-device dictation, strictly local STT across Web/TUI/Android).
- **Universal Blind `SandRunes-Evolve` (#88, #95, #99, #105):** Added native Apple Metal ceiling probe + `simdgroup_matrix 8x8` + 128-bit coalesced MSL emitter, universal blind CUDA backend (`--backend auto`), and 4-API unseen-chip hardening.
- **Verification & Guardrails:** Updated `tools/sandrune/verify_batch3.py` Z3 AST proof for the 5th AMD RDNA2 GDN SLM branch and refreshed `tools/sandrune/evolve/export_patch.py` `dmmv_wg` anchor after PR #98.

---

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
