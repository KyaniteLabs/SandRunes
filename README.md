<p align="center">
  <img src="assets/sandrune-hero.png" alt="SandRunes by KyaniteLabs: Fast Local AI on Apple Silicon Linux" width="100%" />
</p>

**Run a 27B 1-bit model at 15.5 tok/s on a 16 GB M1 Pro MacBook under Linux (6.03 on upstream llama.cpp Vulkan, 2.58x faster, no Mesa patch needed).**

SandRunes (`KyaniteLabs/sandrune`, MIT) is a `llama.cpp` Vulkan build and Omarchy/Asahi Linux control plane tuned for Apple Silicon on Mesa Honeykrisp (tested on Apple M1 Pro `G13S C0`), paired with an optional separate-prefix Mesa `VK_KHR_cooperative_matrix` (`0x6f`) patch for dense prefill. Model used for the 1-bit headline below: [prism-ml/Bonsai-27B-gguf](https://huggingface.co/prism-ml/Bonsai-27B-gguf) (`Bonsai-27B-Q1_0.gguf`, 3.53 GiB, by [PrismML](https://github.com/PrismML-Eng/llama.cpp)).

```bash
git clone https://github.com/KyaniteLabs/sandrune.git && cd sandrune
cmake -B build-sandrune -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON && cmake --build build-sandrune -j "$(nproc)"
export SANDRUNE_BIN_DIR="$PWD/build-sandrune/bin"
./tools/sandrune/sandrune bench --compare-stock ~/models/Bonsai-27B-Q1_0.gguf
```

### Headline Results (Apple MacBook Pro 14" M1 Pro `G13S C0`, `15.3 GiB` UMA, Asahi / Omarchy Linux)

| Workload | Baseline (`Mesa 26.3.1`) | SandRunes `0.5` (`Vulkan0`) | Speedup / Delta |
| :--- | ---: | ---: | :--- |
| **1-Bit `Bonsai-27B-Q1_0` (`tg64`, `-r 3`)** | `6.03 ± 0.02 t/s` *(upstream `03ab4fa`)* | **`15.53 ± 0.03 t/s`** | **`2.58x`** vs upstream (`3.79x` vs kernels off) |
| **1-Bit `Bonsai-27B-Q1_0` (`pp16` / `pp512`, `-r 3`)** | `5.65` / `24.95 t/s` *(upstream `03ab4fa`)* | **`33.50`** / **`50.52 t/s`** | **`5.93x`** (`pp16`) / **`2.02x`** (`pp512`) |
| **Dense Prefill (`--coopmat`, `pp512`, `-fa 1`, `-r 3`)** | `329.6` / `121.0` / `300.1` / `1,408.2 t/s` | **`841.2`** / **`321.1`** / **`776.5`** / **`2,947.3 t/s`** | **`2.55x`** (`LFM3-2B-Q8`) / **`2.65x`** (`Qwen3-4B`) / **`2.59x`** (`LFM3-2B-Q4`) / **`2.09x`** (`emb-gemma2`) |
| **AGX `0x6f` Dense `MUL_MAT` (`4096x512x14336`)** | `972.9` / `955.7` / `817.7 GFLOPS` *(scalar)* | **`2.62`** / **`2.48`** / **`2.50 TFLOPS`** | **`2.69x`** (`q8_0`) / **`2.59x`** (`q4_K`) / **`3.06x`** (`f16`), `2.70` `q4_0`, `0` spills |
| **K-Quant & `Q8_0` Decode (`4096x1x14336`, stock Mesa)** | `435.4` / `624.8` / `888.0` / `756.2 us` *(`v0.4`)* | **`287.0`** / **`373.9`** / **`514.3`** / **`637.5 us`** | **`+51.7%`** (`q4_K`, `115.1 GB/s`) / **`+67.1%`** (`q5_K`) / **`+72.7%`** (`q3_K`) / **`+18.6%`** (`q8_0`) |
| **End-to-End Dense Decode (`tg64`, `-r 3`, `Qwen3-4B` / `LFM3-2B`)** | `23.7` / `47.5` / `36.3 t/s` *(`v0.4`)* | **`29.23`** / **`54.38`** / **`41.08 t/s`** | **`+23.3%`** (`Qwen3-4B-Q4_K_M`) / **`+14.5%`** (`LFM3-2B-Q4_K_M`) / **`+13.2%`** (`LFM3-2B-Q8_0`) |
| **MoE `MUL_MAT_ID` (`q4_K`, `128x8` `n=1` / `n=512`)** | `110.97 us` / `22.76 ms` *(`v0.4`)* | **`75.02 us`** / **`15.23 ms`** | **`+47.9%`** decode (`335.5 GFLOPS`) / **`+49.4%`** prefill (`846.1 GFLOPS`) |
| **16 GB Zero-Bounce UMA (`mincore()` on 1 GiB GGUF)** | `7,401` to `52,416` pages (`115.6` to `819.0 MiB`) | **`0 / 67,117` pages (`0.0 MiB`)** | **Zero duplicate Linux page-cache copy** |

---

### What SandRunes Is (10-Second Summary)

On macOS, local AI tools like `llama.cpp` use Apple's Metal GPU and matrix hardware out of the box. On Asahi and Omarchy Linux, Apple GPUs run on Vulkan instead, leaving Apple's `0x6f` matrix units unused by default, running 1-bit, K-quant, and Mixture-of-Experts models slowly, and double-loading large model files into Linux's page cache until a 16 GB MacBook hits zram or OOM.

**SandRunes fixes those three bottlenecks on top of `llama.cpp`:**
- **Faster on Apple Silicon GPUs:** Tuned Vulkan compute kernels deliver **2.58x** end-to-end 1-bit (`Q1_0`) `tg64` decode on `Bonsai-27B` vs unmodified upstream `ggml-org/llama.cpp` (`6.03 -> 15.53 t/s` on stock `Mesa 26.3.1`, and `3.79x` vs the same binary with SandRunes kernels switched off at `4.10 t/s`), **+33% to +73%** faster K-quant decode (`Q4_K`/`Q5_K` 8-lane 128-bit `uvec4` coalesced loads hitting `115.1 GB/s` / `108.0 GB/s`, `Q2_K`/`Q3_K`/`Q8_0` zero-`i2f` `unpackFloat2x16`, `RMS_NORM` subgroup reduction, pushing `Qwen3-4B-Q4_K_M` decode to `29.23 t/s`, `+23.3%` over `v0.4`), and **+47.9% / +49.4%** faster MoE `MUL_MAT_ID` (`335.5` decode / `846.1 GFLOPS` prefill, `1.05 TFLOPS` `q8_0`). With the optional separate-prefix Mesa `27.0-dev` patch (`--coopmat`), `v0.5`'s zero-spill 16-warp `128x128 BK=64` `0x6f` tile (with Row-Major `buf_b`, `coopmat_stage` aliased onto `buf_a` at `32.0 KiB` exact, and `F16` `prefer_f16_b`) pushes dense `MUL_MAT` to **2.70 TFLOPS** (`q4_0`) / **2.62 TFLOPS** (`q8_0`) / **2.50 TFLOPS** (`f16`) / **2.48 TFLOPS** (`q4_K`) and real-model `-fa 1` `pp512` prefill to **2.09x to 2.65x** on dense models (`1.32x to 1.75x` on MoE/looped) over stock Mesa without modifying `/usr`.
- **No duplicate RAM bloat on 16 GB Macs:** Streams weights directly into GPU-accessible buffers (`--load-mode dio` + `posix_fadvise(POSIX_FADV_DONTNEED)` across both `mmap` and `read()`) and leaves `0` duplicate pages pinned in Linux page cache.
- **Built for Omarchy & desktop Linux:** Auto-detects Apple Silicon GPU core counts (`M1` through `M2 Ultra` via `/proc/device-tree/compatible` and Vulkan `deviceName`), and ships the `sandrune` CLI (also aliased as `sandrunes`), a zero-dependency `curses` dashboard (`sandrune-tui` / `sandrunes-tui`), a Waybar status widget, AUR `PKGBUILD`, and AC/battery `systemd --user` service presets with per-unit memory caps.
- **How it compares to macOS Metal:** We have not yet run a same-machine macOS Metal head-to-head `llama-bench` comparison, so we make no direct speed claim against Metal. On 16 GB machines, Linux avoids macOS's default 75% wired-RAM cap and desktop daemon overhead; publishing paired same-machine macOS Metal vs Asahi/Omarchy receipts is tracked for `v0.7`.

*Status: `v0.6.0` (`185` model architectures in `src/llama-arch.cpp`). Verified across 4 Vulkan GPU vendors: Apple M1 Pro (`25,721 / 25,721` full all-op `test-backend-ops` on stock `Mesa 26.3.1` AND `25,721 / 25,721` on `0x6f` `Mesa 27.0-dev` + 64/64 bit-identical greedy parity on `LFM3-Omni-2B`, `LFM3-1.7B`, `Qwen3-4B` + WikiText-2 KLD vs CPU NEON), NVIDIA GeForce RTX 2060 Max-Q (`Vulkan1`, Turing `DP4A` + `KHR_coopmat`), Intel UHD CML GT2 (`Vulkan0`, Mesa ANV `SIMD16`), and AMD VanGogh RDNA2 (`RADV VANGOGH`, `fp16: dot2` + `DP4A`), plus `14 / 14` verification/fuzz checks (`10` Z3 models, `55`-state BFS model check, `2` SymPy checks, `2,500` Hypothesis CLI fuzz cases). Optional `--coopmat` Mesa patch remains opt-in until full Khronos Vulkan CTS (`dEQP-VK.compute.cooperative_matrix.*`) passes. `llama-server` runs unauthenticated without TLS: keep it bound to `127.0.0.1` unless firewalled or behind an authenticated proxy.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Asahi & Omarchy Linux ARM64](https://img.shields.io/badge/Platform-Asahi%20%2F%20Omarchy%20Linux%20ARM64-informational.svg)](#quick-start)
[![Backend: Mesa Honeykrisp Vulkan 1.4](https://img.shields.io/badge/Vulkan-Mesa%20Honeykrisp%20%2B%20AGX%200x6f-brightgreen.svg)](#mesa-honeykrisp-agx-0x6f-separate-prefix-icd)
[![test-backend-ops: 25,721/25,721 x2](https://img.shields.io/badge/test--backend--ops-25%2C721%2F25%2C721%20x2-success.svg)](#verification--honest-scope)
[![Verification Suite: 14/14 Checks](https://img.shields.io/badge/Verification%20Suite-14%2F14%20Checks%20PASS-success.svg)](#verification--honest-scope)
[![Architectures: 185](https://img.shields.io/badge/Architectures-185%20GGUF%20Families-blue.svg)](#supported-quantizations--runtime-scaling)

---

## Honest Falsifications (What Didn't Work)

Every rejected optimization we benchmarked on real Apple M1 Pro silicon is documented here so builders do not repeat dead ends:

| Idea Tested | Result on Apple AGX (`Vulkan0`) | Decision |
| :--- | :--- | :--- |
| **`T-MAC` 4-bit LUT in TG SRAM** (`mul_mat_vec_q1_0_lut4.comp`) | Passed `75/75` ops and beat stock FP32 dequant by `2.27x`, **but lost `2.31x`** (`294.51 us` vs `127.72 us`) to Zero-`pcw` Bit-Plane Popcount because AGX `bitCount()` is 1-cycle register-only while LUT4 hits TG-SRAM bank conflicts + barriers. | Kept opt-in (`GGML_VK_Q1_0_LUT4=1`); Popcount stays default. |
| **Upstream 4-warp `128x128` `l_warptile` (`WM=64, WN=64`)** | Quadrupled per-warp accumulators, spilled AGX registers, and dropped `q8_0` from `1.38 TFLOPS` down to `772 GFLOPS`. | Replaced in `v0.5` by a **16-warp (`512`-thread) `128x128 BK=64` (`WM=32, WN=32, PAD=0`)** zero-spill tile (`79` to `89` GPRs, `1,024` threads/core, `2.70 TFLOPS` `q4_0`, `2.62 TFLOPS` `q8_0`, `2.50 TFLOPS` `f16`, `2.48 TFLOPS` `q4_K`), gated `i != GGML_TYPE_BF16` because BF16 lacks `0x6f` and explodes to `255` GPRs / `241` spills. |
| **FP16 sign-select for `Q1_0`** | `2.15x` slower than bit-plane popcount on AGX. | Deleted. |
| **70/30 CPU + GPU UMA Split** | Killed by `6.70 t/s` CPU straggler math on shared Apple Silicon UMA bandwidth. | Rejected; full GPU offload (`-ngl 999`) wins. |
| **Hoisted `Q4_K` / `Q5_K` `nr=2` (`v0.4`)** | Hoisting `hdrs[NUM_ROWS]` / `qs[NUM_ROWS]` pushed AGX over its `104`-GPR cliff (`-10.3%` regression: `445.29 us` vs `399.40 us`). | Solved in `v0.5` by switching to sequential 8-lane `uvec4` coalesced `Q4_K`/`Q5_K` and zero-`i2f` `Q2_K`/`Q3_K`/`Q8_0` decode (`87` to `103` GPRs, `1,024` threads/core, `0` spills), delivering `+15.8%` to `+72.7%` faster decode (`Q4_K` `286.96 us` / `115.1 GB/s`, `Q5_K` `373.89 us`, `Q3_K` `514.27 us`). |
| **8-column SLM panel reshape on `buf_a`/`buf_b_rm`** | Tested `APPLY_SLM_A_RESHAPE` + 8-col `b_rm_index` to avoid 32-bank LDS conflicts; regressed `-0.8%` to `-1.6%` (`2.46` vs `2.50 TFLOPS` `f16`, `2.60` vs `2.62` `q8_0`, `2.45` vs `2.48` `q4_K`), proving AGX TG-SRAM is broadcast-friendly and div/mod index math loses to linear addressing. | Reverted cleanly; linear `k * B_RM_STRIDE + n` stays default. |
| **`flash_attn_cm1_flip` (`kvsep` / `direct`)** | `kvsep` compiled to `255` GPRs / `227` spills (`-32.5%` on `embeddinggemma-2` `pp512`, `294.39 -> 248.94 t/s` on `Qwen3-4B` `pp2048`); `direct` regressed `Qwen3-4B` `pp2048` (`294.39 -> 280.95 t/s`). | Rejected; standard `flash_attn_cm1` stays default. |
| **`FA_Q_IN_REGS=1` on `flash_attn_cm1`** | Raised register usage to `199` GPRs (`512` threads/core) and measured flat within noise (`1,805.53` vs `1,811.20 t/s` on `pp2048`). | Reverted. |
| **8-lane `Q6_K` (`mul_mat_vec_q6_k.comp`)** | Because `block_q6_K` is `210 B` (not 16-byte aligned), 8-lane forced 12 scalar 16-bit loads + doubled B registers (`511 -> 627 us`, `-22.7%` regression). | Reverted; 16-lane `pack32` `nr=2` (`511.0 us`) stays default. |
| **Unhoisting `IQ4_XS` / `MXFP4` LUT matvec & 128-bit `F16` matvec** | `IQ4_XS` (`347.8 -> 376.5 us`) and `MXFP4` (`412.0 -> 691.2 us`) need hoisted loads to hide TG-SRAM LUT latency; 128-bit `F16` matvec was flat (`1,214.3` vs `1,228.7 us`). | Reverted all three; kept `Q4_0` unhoisted (`332.98 us`) and `Q8_0` zero-`i2f` (`637.45 us`). |
| **`cache_a_row[4]` preload & `16x16x16` / `BK=16` / `WM=64,WN=32` `0x6f` tiles** | Preloading all 4 `cache_a` tiles serialized loads ahead of `0x6f` MMA (`2.54 -> 2.46 TFLOPS`); `16x16x16` (`1.96 TFLOPS`), `BK=16` (`1.78 TFLOPS`), and `WM=64,WN=32 BK=64` (`2.31 TFLOPS`) all lost to 16-warp `128x128 BK=64` (`2.62 TFLOPS`). | Reverted; 16-warp `128x128 BK=64` + Row-Major `buf_b` stays default. |
| **1-row streaming in `mul_mm_q1_0_pc.comp`** | Swapping the `c`/`r` loop order cut GPRs (`143 -> 111`) on `4096x512x14336`, **but** quadrupled TG-SRAM `sh_p` loads and regressed real `Bonsai-27B-Q1_0` `pp512` from `50.52` down to `40.03 t/s` (`-20%`). | Reverted cleanly; outer-loop-`c` (`50.08 to 50.52 t/s` `pp512`) stays default. |
| **`Q1_0` `rm_pc=8`, `DMMV_WG_SIZE_LARGE` `wg=256` & `LARGE_MAX_M=10000`** | `Q1_0` `rm_pc=8` regressed `-17.3%` (`106.99` vs `91.71 us`); `wg=256` regressed `Q4_K` (`483` vs `361 us`); raising `LARGE_MAX_M` to `10000` dropped `Qwen3-4B` decode from `29.2` to `23.4 t/s`. | Reverted; kept `Q1_0` `rm_pc=4`, `wg=128`, `LARGE_MAX_M=2048`. |
| **`VK_EXT_external_memory_host`** | Blocked in Linux `drm/asahi` today (no `DRM_IOCTL_ASAHI_GEM_USERPTR` or Rust `mmu_interval_notifier` bindings). | Shipped userspace Zero-Bounce UMA (`posix_fadvise` + `--load-mode dio`) until kernel userptr lands. |
| **Honeykrisp `tile_n_eff` / `prefer_f16_b` / `push_descriptor` on NVIDIA Turing** | `tile_n_eff` regressed RTX 2060 `MUL_MAT_ID` `q4_K` `n=512` (`9.58 ms` vs `4.33 ms`), `prefer_f16_b` regressed `n=128..256` (`6.01 ms` vs `3.76 ms`), and `push_descriptor` slightly regressed `q4_K` `pp512` (`6.51 ms` vs `6.18 ms`). | Kept Honeykrisp-only; never force Apple heuristics onto NVIDIA. |
| **DP4A `MMVQ` on AMD RDNA2 (`fp16: dot2`) for `IQ4_XS` / `Q4_0` / `Q3_K` / `MXFP4`** | On Steam Deck RDNA2 (`RADV VANGOGH`), `MMVQ` was slower than FP16 `dot2` + zero-`i2f` on `IQ4_XS` (`799.7` vs `497.8 us`, `-60.6%`), `Q4_0` (`684.8` vs `549.2 us`), `Q3_K` (`841.1` vs `708.4 us`), and `MXFP4` (`486.9` vs `461.9 us`), while `MMVQ` won `+37.9%` on `Q2_K` (`502.5` vs `693.0 us`). | Disabled `MMVQ` at `n=1` on `AMD_RDNA2` for those 4 quants; kept `MMVQ` on `Q2_K`/`Q4_K`/`Q5_K` and all `n > 1` batches. |
| **`v0.6` falsified micro-experiments (`MMID_BATCH` `Q4_K`/`Q5_K`, `F32` `nr=4`, 4-warp `128x32` MoE, short-K `Q4_K` clamp, compute-only barrier, unhoisted `MMVQ`)** | `MMID_BATCH` `Q4_K`/`Q5_K` regressed `n=4..8` by `2.1x` on AGX; Honeykrisp `F32` `nr=4, mult=2` regressed `1,980 -> 3,760 us` (unlike `F16` which won `+3.6%`); 4-warp `128x32 BK=64` (`WM=32,WN=32`) regressed `tpe=32` by `55%` (fixed by 8-warp `WM=16,WN=32`); short-K `Q4_K` clamp regressed `Qwen3-4B` `tg64` (`29.16 -> 28.75 t/s`); compute-only `ggml_vk_sync_buffers` was flat (`±0.6%`) with cross-submit hazard; unhoisted `mul_mat_vecq` regressed RTX 2060 `q4_K`/`q5_K`. | Reverted every regression cleanly; kept only verified wins (`Q1_0_SB8` native `mul_mm`, DP4A `uvec4` `Q4_K`/`Q5_K`, `mul_mm` subgroup store barrier, 8-warp `128x32 BK=64`, `F16` `nr=4`, `SSM_CONV` `{64,1}`, and RMSNorm/SSM-conv graph fusions). |

---

## Verified Benchmarks (Full Tables)

**Test Hardware & Instruments:** Apple MacBook Pro M1 Pro (`G13S C0`, `15.3 GiB` coherent UMA, `168.6 GB/s` measured sustained DRAM bandwidth, `16 KiB` pages), Asahi / Omarchy Linux ARM64 (`linux-asahi 7.2.12`), stock system `Mesa 26.3.1-arch1.3` vs separate-prefix `Mesa 27.0-dev` Honeykrisp ICD (`HK_ENABLE_COOPMAT=1`, zero changes to system `/usr` Mesa).

### 1. Apple AGX `0x6f` Hardware Matrix Cores (`VK_KHR_cooperative_matrix`)

#### Compiler Pipeline Impact (`VK_KHR_pipeline_executable_properties`)

| Pipeline / Metric | Scalar Honeykrisp | `v0.4` `0x6f` (`64x64`) | `v0.5` `0x6f` (`128x128 BK=64`, 16-warp `q8_0` / `q4_K` / `f16`) |
| :--- | ---: | ---: | :--- |
| Total AGX Instructions | `2,640` | `1,850` (`-29.9%`) | **`1,780`** (`q8_0`) / **`1,988`** (`q4_K`) / **`1,677`** (`f16`) |
| ALU Instructions | `2,133` | `1,185` (`-44.4%`) | **`1,277`** (`q8_0`) / **`1,481`** (`q4_K`) / **`1,184`** (`f16`) |
| GPRs Used | `105` | `95` | **`83`** (`q8_0`) / **`89`** (`q4_K`) / **`79`** (`f16`) |
| Max Occupancy (threads/core) | `896` | `1,024` | **`1,024` (`100%`)** |
| Register Spills | `0` | `0` | **`0` spills** |

#### Dense `MUL_MAT` Roofline (`m=4096, n=512, k=14336`, `Vulkan0`)

`v0.5` hoists `coopMatLoad(cache_b)` out of the `cm_row` loop, stores `buf_b_rm` Row-Major (replacing 2 scalar 16-bit `local_load`s per `coopMatLoad` with 1 coalesced 32-bit `vec2` load), aliases `coopmat_stage` onto `buf_a` (`buf_a[max(BM*SHMEM_STRIDE, NUM_WARPS*(TM*TN/2))]`) for `f16acc` so a **16-warp (`512`-thread) `128x128 BK=64` (`PAD=0`)** tile fits in `32.0 KiB` TG-SRAM exact (halving K-loop barriers), upgrades `m_warptile` (`64x64`) and MoE `l_warptile_id` (`128x64`) to `BK=64`, restores `128x128` (`BK=32`) for all 11 LUT quants (`IQ4_XS`, `MXFP4`, `NVFP4`, `IQ1_*` to `IQ3_*`), adds single-`uvec4` `Q4_K`/`Q5_K` headers + zero-`i2f` FP16 dequant (`Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) + `BK=64` for `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`F8_E4M3` in `mul_mm_funcs.glsl`, and enables `prefer_f16_b` for `F16` on Honeykrisp:

| Data Type | Scalar Honeykrisp | `v0.4` `0x6f` (`64x64`) | **`v0.5` `0x6f` (`128x128 BK=64`, 16-warp)** | Speedup vs Scalar (`vs v0.4`) |
| :--- | ---: | ---: | ---: | :--- |
| **`q4_0`** | n/a | n/a | **`2.70 TFLOPS` (`22.28 ms`)** | All-time M1 Pro prefill peak (`BK=64`) |
| **`q8_0`** | `972.9 GFLOPS` (`61.80 ms`) | `1.45 TFLOPS` (`41.43 ms`) | **`2.62 TFLOPS` (`22.96 ms`)** | **`2.69x`** (`+80.7%` vs `v0.4`) |
| **`q2_K`** | n/a | n/a | **`2.54 TFLOPS` (`23.70 ms`)** | Zero-`i2f` + `BK=64` |
| **`mxfp4`** | n/a | n/a | **`2.52 TFLOPS` (`23.86 ms`)** | Restored 16-warp `128x128 BK=32` LUT |
| **`f16`** | `817.7 GFLOPS` (`73.53 ms`) | `1.02 TFLOPS` (`59.04 ms`) | **`2.50 TFLOPS` (`24.10 ms`)** | **`3.06x`** (`+145.1%` vs `v0.4`) |
| **`iq4_xs`** | n/a | n/a | **`2.50 TFLOPS` (`24.00 ms`)** | Restored 16-warp `128x128 BK=32` LUT |
| **`q4_K`** | `955.7 GFLOPS` (`62.92 ms`) | `1.41 TFLOPS` (`42.51 ms`) | **`2.48 TFLOPS` (`24.21 ms`)** | **`2.59x`** (`+75.9%` vs `v0.4`) |
| **`q5_K`** | n/a | n/a | **`2.38 TFLOPS` (`25.29 ms`)** | Single-`uvec4` `p128` + zero-`i2f` `BK=64` |
| **`q6_K`** | n/a | n/a | **`2.14 TFLOPS` (`28.15 ms`)** | `0` spills (`BK=64` Row-Major `buf_b`) |

#### End-to-End Model `-fa 1` Prefill & Decode (`llama-bench -ngl 99 -fa 1 -p 512 -n 64 -r 3`, M1 Pro `Vulkan0`)

| Model | Workload | Stock `Mesa 26.3.1` (`v0.5`) | `v0.4` `--coopmat` | **`v0.5` `--coopmat` (`0x6f` `BK=64`)** | Speedup vs Stock |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`LFM3-Omni-2B-Q8_0`** (`1.71 GiB`) | `pp512` / `tg64` | `329.57` / `39.31 t/s` | n/a | **`841.18 ± 4.10`** / **`41.08 ± 2.29 t/s`** | **`2.55x`** `pp512` (`+13.2%` `tg64` vs `v0.4`) |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** (`2.32 GiB`) | `pp512` / `tg64` | `121.00` / `28.20 t/s` | n/a | **`321.07 ± 0.40`** / **`29.23 ± 0.11 t/s`** | **`2.65x`** `pp512` (`+23.3%` `tg64` vs `v0.4`) |
| **`LFM3-Omni-2B-Q4_K_M`** (`1.02 GiB`) | `pp512` / `tg64` | `300.10` / `53.91 t/s` | `504.45 t/s` | **`776.48 ± 3.13`** / **`54.38 ± 0.75 t/s`** | **`2.59x`** `pp512` (`+53.9%` vs `v0.4`) |
| **`LFM3-VL-2B-Q4_K_M`** (`1.02 GiB`, VLM) | `pp512` / `tg64` | `299.35` / `54.04 t/s` | n/a | **`776.86 ± 3.45`** / **`54.49 ± 0.66 t/s`** | **`2.60x`** `pp512` (`+19.6%` `tg64` vs AGX off) |
| **`Qwopus3.5-4B-Coder-MTP-Q4_K_M`** (`2.58 GiB`, DeltaNet) | `pp512` / `tg64` | `113.10` / `23.71 t/s` | n/a | **`275.31 ± 1.71`** / **`24.87 ± 0.35 t/s`** | **`2.43x`** `pp512` (`+4.9%` `tg64` via `RMS_NORM` sg) |
| **`embeddinggemma-2-Q8_0`** (`280 MiB`) | `pp512` | `1,408.17 ± 59.98 t/s` | `2,723.46 ± 23.74 t/s` | **`2,947.31 ± 108.54 t/s`** | **`2.09x`** `pp512` |
| **`MiniCPM5-15B-A2.5B-Q4_K_M`** (`8.49 GiB`, MoE) | `pp512` / `tg64` | `155.54` / `34.05 t/s` | n/a | **`205.60 ± 1.60`** / **`35.20 ± 0.03 t/s`** | **`1.32x`** `pp512` (`35.20 t/s` stock `k=16`) |
| **`LFM2.5-24B-A2B-UD-Q3_K_XL`** (`10.19 GiB`, MoE) | `pp512` / `tg64` | `142.38` / `33.09 t/s` | n/a | **`248.90 ± 0.61`** / **`33.17 ± 0.34 t/s`** | **`1.75x`** `pp512` |
| **`Inkling-2-Mini-UD-Q2_K_XL`** (`8.50 GiB`, 26B loop) | `pp512` / `tg64` | `50.24` / `8.93 t/s` | n/a | **`82.81 ± 0.06`** / **`9.15 ± 0.06 t/s`** | **`1.65x`** `pp512` |
| **`Bonsai-27B-Q1_0`** (`3.53 GiB`, 1-bit) | `pp512` / `tg64` | **`50.52`** / **`15.53 ± 0.03 t/s`** | `49.78` / `15.83 t/s` | `49.78` / **`15.83 ± 0.30 t/s`** | Stock Mesa default (`Q1_0` popcount; no `0x6f` needed) |

### 2. 1-Bit `Q1_0` Zero-`pcw` Bit-Plane Popcount & Quantized Decode

#### `MUL_MAT` Matvec (`m=4096, n=1, k=14336`, `Vulkan0`, Stock `Mesa 26.3.1`)

`v0.5` breaks the `90 GB/s` single-matvec wall on M1 Pro (raw `Vulkan0` `CPY` ceiling: `163.5 GB/s`, pure `f32` 128-bit matvec: `118.5 GB/s`) via 8-lane 128-bit `uvec4` coalesced `Q4_K`/`Q5_K` kernels (`Q4_K` high nibbles using `0x54005400u` + `-64.0` for full FP16 SwiGLU outlier headroom), zero-`i2f` `unpackFloat2x16` dequant across `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q8_0`, unhoisted `Q4_0` & `IQ4_NL` pair-LUT (`sg_mult=2, nr=4`), 16-lane `pack32` `Q6_K` (`sg_mult=4, nr=2`), portable `gl_Subgroup*` math, and `RMS_NORM` subgroup reduction on Honeykrisp:

| Quant / Kernel | Baseline | SandRunes `v0.5` | Speedup / AGX ISA |
| :--- | ---: | ---: | :--- |
| **`q1_0` Popcount `B=4`** | `667.32 us` (`176.0 GFLOPS`, stock) | **`81.75 us` (`1.44 TFLOPS`)** *(116.14 us shared)* | **`5.75x` to `8.16x`** |
| **`q1_0` Popcount `B=8` (default)** | `667.32 us` (`176.0 GFLOPS`, stock) | **`91.71 us` (`1.28 TFLOPS`)** *(127.72 us shared)* | **`5.22x` to `7.28x`** |
| **`q4_K` (8-lane `uvec4`, `sg2_nr4`)** | `435.40 us` (`v0.4` `nr=1`) | **`286.96 us` (`409.3 GFLOPS`, `115.1 GB/s`)** | **`+51.7%`** (`103` GPRs, `0x5400` overflow-safe, `0` spills) |
| **`q5_K` (8-lane `uvec4`, `sg2_nr4`)** | `624.76 us` (`v0.4` `nr=1`) | **`373.89 us` (`314.1 GFLOPS`, `108.0 GB/s`)** | **`+67.1%`** (`1,024` threads, `0` spills) |
| **`q3_K` (zero-`i2f`, `sg2_nr6`)** | `887.96 us` (`v0.4` `nr=1`) | **`514.27 us` (`228.4 GFLOPS`)** | **`+72.7%`** (`87` GPRs, `1,024` threads, `0` spills) |
| **`q2_K` (zero-`i2f`, `sg2_nr4`)** | `651.20 us` (`v0.4` `nr=1`) | **`489.70 us` (`239.8 GFLOPS`)** | **`+33.0%`** (`0` spills) |
| **`q6_K` (`nr=2` packed)** | `591.55 us` (`v0.4` `nr=1`) | **`510.98 us` (`229.8 GFLOPS`, `94.4 GB/s`)** | **`+15.8%`** (`87` GPRs, `1,024` threads, `0` spills) |
| **`q8_0` (zero-`i2f`, `sg2_nr4`)** | `756.20 us` (`v0.4`) | **`637.45 us` (`184.2 GFLOPS`, `97.9 GB/s`)** | **`+18.6%`** (`0` spills) |
| **`iq4_nl` (`sh_agx_pair`, `sg2_nr4`)** | n/a | **`332.57 us` (`353.1 GFLOPS`, `99.3 GB/s`)** | `0` spills |
| **`q4_0` (unhoisted, `sg2_nr4`)** | n/a | **`332.98 us` (`352.7 GFLOPS`, `99.2 GB/s`)** | `0` spills |
| **`iq4_xs`** (`sh_kvals2` LUT) | n/a | **`337.03 us` (`348.5 GFLOPS`, `92.5 GB/s`)** | `0` spills |
| **`mxfp4`** (`sh_agx_pair` LUT) | n/a | **`412.03 us` (`285.0 GFLOPS`)** | `0` spills |
| **`nvfp4`** (`agx_sg_mult=4`) | `1,222.01 us` (`96.1 GFLOPS`, stock) | **`1,070.32 us` (`109.7 GFLOPS`)** | **`+14.2%`** |
| **`tq1_0` BitNet b1.58** (multi-sg) | `888.69 us` (`132.2 GFLOPS`, stock) | **`783.20 us` (`150.0 GFLOPS`)** | **`+13.5%`** |

*(End-to-end dense `Q4_K_M` decode on `Qwen3-4B-Instruct-2507-Q4_K_M` `tg64` `-r 3`: `23.7 t/s` (`v0.4`) -> `28.20 ± 0.74 t/s` (stock Mesa) / **`29.23 ± 0.11 t/s`** (`0x6f`), **`+23.3%`**.)*

#### End-to-End 1-Bit Model Decode, Prefill & Quality Parity (`Bonsai-27B-Q1_0`, `3.53 GiB`, `26.90 B`)

Measured on `Apple MacBook Pro (14-inch, M1 Pro, 2021)` (`Apple M1 Pro (G13S C0)`, `Linux 7.2.12-3-1-ARCH`, `llama-bench -ngl 99 -fa 1 -p 16,512 -n 64 -r 3`) against both **unmodified upstream `ggml-org/llama.cpp` (`03ab4fa`)** and the same SandRunes binary with kernels switched off (`--compare-stock`):

| Workload | Upstream `llama.cpp` (`03ab4fa`, `Mesa 26.3.1`) | Same Binary, Kernels Off (`--compare-stock`) | SandRunes `0.5` (`Mesa 26.3.1`, default) | Speedup vs Upstream |
| :--- | ---: | ---: | ---: | ---: |
| `Bonsai-27B-Q1_0` (`tg64`) | `6.03 ± 0.02 t/s` | `4.10 ± 0.02 t/s` *(4.64 popcnt off only)* | **`15.53 ± 0.03 t/s`** | **`2.58x`** (`3.79x` vs kernels off) |
| `Bonsai-27B-Q1_0` (`pp16`) | `5.65 ± 0.01 t/s` | `5.63 ± 0.02 t/s` *(16.79 popcnt off only)* | **`33.50 ± 1.70 t/s`** *(33.27 in v0.4)* | **`5.93x`** (`5.95x` vs kernels off) |
| `Bonsai-27B-Q1_0` (`pp512`) | `24.95 ± 0.02 t/s` | `24.95 ± 0.01 t/s` | **`50.52 ± 0.06 t/s`** | **`2.02x`** |

- **No Mesa patch required for 1-bit `Q1_0`:** `Q1_0` decode and stock-Mesa prefill run on SandRunes's integer `bitCount()` bit-plane popcount shaders (optional `--coopmat` `0x6f` `Q1_0_SB8` `mul_mm` engages at `n >= 128` for `+6.6%` prefill at `2.39 TFLOPS`). In `v0.5`, running `Bonsai-27B-Q1_0` with `--coopmat` (`Mesa 27.0-dev`) measured `15.83 ± 0.30 t/s` (`tg64`), `33.28 ± 0.03 t/s` (`pp16`), and `49.78 ± 0.17 t/s` (`pp512`), which is within measurement noise of stock `Mesa 26.3.1` (`15.53 ± 0.03 t/s`) for decode, not a coopmat decode gain.
- **Why `--compare-stock` (`4.10 t/s`) is slower than upstream `llama.cpp` (`6.03 t/s`):** `--compare-stock` disables all SandRunes kernels plus Honeykrisp dispatch tuning in the same binary (`4.10 t/s`, or `4.64 t/s` with only `Q1_0` popcount off), whereas unmodified upstream `ggml-org/llama.cpp` (`03ab4fa`) uses its own Vulkan `Q1_0` scalar dequant shader at `6.03 ± 0.02 t/s`. Headline speedups above compare against unmodified upstream `03ab4fa`.
- **Output parity & perplexity check (`Bonsai-27B-Q1_0`, `B=8` popcount + `144 B` SB8 vs `GGML_VK_DISABLE_Q1_0_POPCNT=1` FP32 dequant reference):**
  - **64-token greedy output (`--temp 0 --seed 42`):** **100% bit-identical** (`sha256: ddfce75bbc52c03731718c402ba5199bd1d61df4bc6dcd8f760ff9e68174ed5e`).
  - **Real WikiText-2 KL-divergence vs independent CPU NEON reference (`llama-perplexity -f wiki.test.raw -fa on -c 512 --chunks 16`, comparing Vulkan `v0.5` against `-ngl 0` CPU reference):**
    - `LFM3-Omni-2B-Q4_K_M` (`CPU NEON ref PPL = 34.6617 ± 2.01413`):
      - `v0.5` stock Mesa (8-lane `uvec4` `Q4_K` + `Q6_K` `nr=2` + `RMS_NORM` sg) vs CPU ref: **`Same top p = 96.740 ± 0.278%`**.
      - `v0.5` `--coopmat` (`0x6f` `128x128 BK=64` + Row-Major `buf_b`) vs CPU ref: **`Same top p = 96.422 ± 0.291%`** (`0.32%` delta from scalar Vulkan).
    - `LFM3-Omni-2B-Q8_0` (`CPU NEON ref PPL = 34.3762 ± 2.01066`):
      - `v0.5` stock Mesa (zero-`i2f` `Q8_0` `sg2_nr4` + `RMS_NORM` sg) vs CPU ref: **`Same top p = 97.230 ± 0.257%`**.
      - `v0.5` `--coopmat` (`0x6f` `128x128 BK=64` + Row-Major `buf_b`) vs CPU ref: **`Same top p = 96.691 ± 0.280%`** (`0.54%` delta from scalar Vulkan).
  - **1-bit `Bonsai-27B-Q1_0` sanity check:** `64/64` bit-identical greedy tokens above (`sha256: ddfce75bbc52c03731718c402ba5199bd1d61df4bc6dcd8f760ff9e68174ed5e`), plus synthetic 4-chunk pass (`1.0344 -> 1.0371`, `2.05x` faster).

### 3. MoE `MUL_MAT_ID` Batching & Tile Selection (`q4_K` & `q8_0`, `Vulkan0`)

Combines auto-enabled `MMID_BATCH` (`group_experts_small`), average tokens-per-expert (`tpe = ceil(nei0 * nei1 / n_as)`) tile selection, `v0.5` 8-lane `uvec4` `Q4_K`/`Q5_K` & `sg2_nr4` `Q8_0`/`Q4_0`/`IQ4_NL` MoE matvec, 4-warp `64x16` `s_warptile`, `v0.5` 8-warp `128x64 BK=64` `0x6f` `l_warptile_id`/`l_warptile_mmqid`, and default Honeykrisp `prefer_f16_b`:

| Shape (`n_mats`, `n`) | Use Case | Baseline | SandRunes `v0.5` | Speedup / Throughput |
| :--- | :--- | ---: | ---: | :--- |
| `q4_K` `128, n_used=8, n=1` | MoE single-token decode | `110.97 us` (`v0.4` `nr=1`) | **`75.02 us`** (8-lane `uvec4`) | **`+47.9%` (`335.5 GFLOPS`)** |
| `q4_K` `32, n_used=4, n=8` | Speculative / MTP verify | `2,964.6 us` | **`863.7 us`** (`272.0 GFLOPS`) | **`3.43x`** |
| `q4_K` `128, n_used=8, n=128` | MoE `-ub 128` prefill | `23.79 ms` | **`12.62 ms`** (`255.3 GFLOPS`) | **`1.88x`** |
| `q4_K` `128, n_used=8, n=256` | MoE batched prefill | `24.30 ms` | **`13.36 ms`** (`482.1 GFLOPS`) | **`1.82x`** |
| `q4_K` `128, n_used=8, n=512` | High-batch MoE prefill | `22.76 ms` (`566.1 GFLOPS`, `v0.4`) | **`15.23 ms`** (`128x64 BK=64`) | **`+49.4%` (`846.1 GFLOPS`)** |
| `q8_0` `128, n_used=8, n=512` | High-batch MoE `Q8_0` prefill | n/a | **`12.32 ms`** (`128x64 BK=64`) | **`1.05 TFLOPS`** |

### 4. Zero-Bounce UMA Page-Cache Proof (`mincore()`)

Measured on `LFM3-Omni-2B-Q4_K_M.gguf` (`1,048.7 MiB`, `67,117` 16 KiB pages) immediately after loading into `Vulkan0`:

| Loader Configuration | Pages Pinned in Linux Page Cache | Duplicate RAM Consumed |
| :--- | ---: | ---: |
| Stock (`SANDRUNE_DISABLE_UMA_FADVISE=1`) | `7,401` to `52,416 / 67,117` | `115.6` to `819.0 MiB` |
| **SandRunes Default (`posix_fadvise` on `mmap` & `read()`)** | **`0 / 67,117`** | **`0.0 MiB`** |

### 5. Multi-Vendor Vulkan Verification & Tuning (`v0.5.1`, Paired `ON` vs `OFF`)

SandRunes `v0.5.1` adds Vulkan header portability (`1.3.204` through `1.4.363`), coopmat-aware MoE `MUL_MAT_ID` crossover (`max_tpe=2` on hardware-coopmat discrete GPUs vs `max_tpe=8` on non-coopmat/Honeykrisp GPUs), vendor-tuned `DP4A MMVQ` rows (`rows=4` on NVIDIA Turing+ `Q4_K`/`Q5_K`/`IQ4_XS`/`MXFP4`, `rows=2` on `Q4_0`, `K >= 2048`, plus zero-`i2f` FP16 `Q3_K`), `AMD_RDNA2` `fp16: dot2` selective `MMVQ`, and `nr=8` `Q4_K`/`Q5_K` decode on non-DP4A Intel ANV GPUs. All gains verified on live hardware (`test-backend-ops`, `4096xNx14336` unless noted):

| GPU / Driver | Workload | Stock (`OFF`) | SandRunes `v0.5.1` (`ON`) | Speedup |
| :--- | :--- | ---: | ---: | :--- |
| **NVIDIA RTX 2060 Max-Q** *(Turing, `DP4A` + `KHR_coopmat`, `264 GB/s`)* | `Q1_0` `n=1` (`4096x1x14336`) | `190.10 us` (`617.8 GFLOPS`) | **`48.22 us` (`2.44 TFLOPS`)** | **`3.94x`** |
| **NVIDIA RTX 2060 Max-Q** | `Q4_K` `n=4` batched (`4096x4x14336`) | `623.28 us` (`753.7 GFLOPS`) | **`290.28 us` (`1.62 TFLOPS`)** | **`2.15x`** |
| **NVIDIA RTX 2060 Max-Q** | `Q4_K` `n=1` (`K=14336` / `K=4096`) | `220.95` / `68.47 us` | **`160.63` / `47.93 us`** | **`+37.6%`** / **`+42.9%`** |
| **NVIDIA RTX 2060 Max-Q** | `Q5_K` / `IQ4_XS` / `MXFP4` `n=1` | `257.62` / `271.04` / `312.94 us` | **`204.87` / `223.18` / `238.66 us`** | **`+25.7%`** / **`+21.4%`** / **`+31.1%`** |
| **NVIDIA RTX 2060 Max-Q** | `Q3_K` (zero-`i2f`) / `Q8_0` (`95.5%` bus) / `Q4_0` (`93.6%` bus) | `301.28` / `279.27` / `301.03 us` | **`229.32` / `247.33` / `133.89 us`** | **`+31.4%`** / **`+12.9%`** / **`2.25x`** |
| **NVIDIA RTX 2060 Max-Q** | MoE `MUL_MAT_ID` `q4_K` `128x8` (`n=32` / `n=128`) | `3,161 us` (`TPE=0`) / `6,720 us` (`v0.5.0`) | **`1,823 us` / `3,610 us`** | **`1.73x`** (`n=32`) / **`1.86x`** (`n=128`) |
| **Intel UHD CML GT2** *(Mesa ANV `SIMD16`, no `DP4A`)* | `Q1_0` / `Q4_K` / `Q5_K` `n=1` | `1,557.8` / `3,715.1` / `4,468.5 us` | **`571.6` / `2,497.6` / `3,157.5 us`** | **`2.73x`** / **`+48.7%`** / **`+41.5%`** |
| **Intel UHD CML GT2** | MoE `MUL_MAT_ID` `q4_K` `128x8` (`n=64` / `n=128`) | `228.44` / `224.26 ms` (`TPE=0`) | **`55.29` / `112.12 ms`** | **`4.13x`** / **`2.00x`** |
| **AMD VanGogh RDNA2** *(Steam Deck `RADV`, `fp16: dot2` + `DP4A`)* | `Q2_K` `n=1` (`DP4A`) & `IQ4_XS` `n=1` (protected FP16) | `693.02 us` (`Q2_K`) / `799.74 us` (`IQ4_XS` `MMVQ`) | **`502.50 us` (`Q2_K`) / `497.84 us` (`IQ4_XS`)** | **`+37.9%`** (`Q2_K`) / **`+60.6%`** (`IQ4_XS` vs `MMVQ`) |

### 6. SandRunes `v0.6.0` Cross-Vendor Roofline, Graph Fusions & Correctness Hardening

SandRunes `v0.6.0` closes the remaining hardware gaps across Apple Silicon, NVIDIA, AMD, and Intel while fixing 4 subtle numerical/concurrency bugs caught by adversarial audit:

| Optimization / Fix (`v0.6.0`) | Target Hardware | Measured Before (`v0.5.1`) | Measured After (`v0.6.0`) | Delta / Impact |
| :--- | :--- | ---: | ---: | :--- |
| **Native `Q1_0_SB8` `mul_mm` (`KHR_coopmat` + scalar) & 3-regime dispatch** | NVIDIA RTX 2060 (`4096xNx14336`) | `489.75` (`n=4`) / `11,327.83 us` (`n=512`) | **`177.15`** (`n=4`) / **`4,446.05 us`** (`n=512`, `13.52 TFLOPS`) | **`2.76x`** (`n=4`) / **`2.55x`** (`n=512`), `0` extra VRAM |
| **Native `Q1_0_SB8` `mul_mm` (`0x6f`) + `n=4..8` multi-col popcount** | Apple M1 Pro (`4096xNx14336`) | `996.32` (`n=4`) / `26,845.11 us` (`n=512`) | **`385.52`** (`n=4`) / **`25,187.62 us`** (`n=512`, `2.39 TFLOPS`) | **`2.58x`** (`n=4`), **`2.20x`** (`n=5`), **`+6.6%`** (`n=512`) |
| **DP4A `uvec4` `packed128` loads in `mul_mat_vecq` (`Q4_K` & `Q5_K`)** | NVIDIA RTX 2060 (`4096x1x14336`) | `161.65 us` (`q4_K`) / `201.22 us` (`q5_K`) | **`136.53 us`** (`860.2 GFLOPS`) / **`173.23 us`** (`678.0 GFLOPS`) | **`+18.4%`** (`q4_K`) / **`+16.2%`** (`q5_K`), collapses `8->2` / `12->3` loads |
| **`mul_mm.comp` subgroup `controlBarrier` in `MUL_MAT_ID` store + 8-warp `128x32 BK=64`** | Apple M1 Pro `0x6f` & RTX 2060 (`q4_K`, `n=512`) | `21.82 ms` (M1 Pro) / `2.67 ms` (RTX 2060) | **`16.06 ms` (`935.8 GFLOPS`)** / **`2.59 ms` (`5.81 TFLOPS`)** | **`+35.9%`** (M1 Pro `32x4`) / **`+2.7%` to `+11.9%`** (RTX 2060) |
| **Dual-output `RMS_NORM_SANDWICH`, `ADD_RMS_NORM_MUL` & `SSM_CONV_MUL` fusions** | All Vulkan GPUs (`LFM3`, `Gemma`, `Qwen3`) | 2 dispatches + barrier per sandwich/conv-gate | **1 dispatch, 64/64 greedy bit-identical** | **`+3.4%`** `embeddinggemma-2` `pp512` (`2,963.7 t/s`), **`+8.4%`** vs unfused on `Qwen3-4B` |
| **Honeykrisp `F16` matvec `nr=4, mult=2` + `SSM_CONV` `n_t=1` `{64,1}` + FA short-KV `split_k` clamp** | Apple M1 Pro & all GPUs | `1,200.69 us` (`f16`) / `2.78 us` (RTX `ssm_conv`) | **`1,158.82 us`** (`f16`) / **`2.65 us`** (RTX) & **`10.27 us`** (M1 Pro) | **`+3.6%`** `F16` matvec, **`+4.9%`** / **`+1.9%`** `SSM_CONV` `n_t=1` |
| **4 Correctness & Safety Fixes** | All Vulkan GPUs | `Q1_0 B4/B6` `sy_sq4` bias; `IQ4_XS` FP16 overflow (`\|b\|>64.5`); `VkPipelineCache` dirty-flag race; `GGML_VK_ENABLE_MMID_BATCH="0"` | **Symmetric `B4/B6` (`0` bias), `IQ4_XS` `1/16` + midpoint promote (safe to `\|b\|=2,063`, exact at `2^-19`), atomic `gen` counter, `atoi != 0`** | Verified by Z3 Models `1.9` & `1.10` + `test-backend-ops` |

*Multi-GPU & Co-Resident Safety (`sandrune` CLI / `sandrune-tui` `v0.5.1`):* Adds `--device auto|Vulkan0|Vulkan1|MTL0` (prefers discrete GPUs on hybrid laptops, falls back to `llama-bench --list-devices` when `vulkaninfo` is absent), live free VRAM/GTT pre-flight warnings (detects AMD DRM `mem_info_gtt_used` saturation before `amdgpu ttm_global_swapout` lockups, NVIDIA `nvidia-smi`, and running `llama-server` PIDs/units), vendor-agnostic `hwmon` (`macsmc_hwmon`, `steamdeck_hwmon`, `amdgpu`, `dell_smm`, `ina3221`, `pwmfan`, `nvidia-smi`), macOS Darwin `sysctl`/`vm_stat` memory fallback, and MiniCPM5 `--moe-k-schedule` (`MINICPM5_LAYER_K_SCHEDULE`) + `--loop-repulsion-beta` (`MINICPM5_LOOP_REPULSION_BETA`). Note: on NVIDIA and AMD GPUs, build with `glslc >= 1.3.280` (Vulkan 1.4 SDK) so `GL_EXT_integer_dot_product` (`int dot: 1`) compiles; `sandrune doctor` warns automatically if built with `int dot: 0`.

---

## Architecture

```text
+-----------------------------------------------------------------------------+
|  User / Agent Surface (Omarchy & Asahi Linux ARM64)                         |
|  sandrune CLI (doctor | models | advise | bench | prof | serve | waybar)    |
|  sandrune-tui (curses)  |  llama-server (unauthenticated HTTP/SSE/VLM)      |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  Zero-Bounce UMA Model Loader (src/llama-model-loader.cpp)                  |
|  - --load-mode dio (O_DIRECT) + posix_fadvise(POSIX_FADV_DONTNEED)          |
|  - 0 / 67,117 duplicate page-cache pages retained on 15-16 GiB Macs         |
+--------------------+-------------------------------------+------------------+
                     |                                     |
                     v                                     v
+--------------------------------------------+  +-----------------------------+
|  SandRunes GGML Vulkan Engine              |  |  Firestorm/Icestorm CPU     |
|  (ggml/src/ggml-vulkan/ggml-vulkan.cpp)    |  |  (NEON dotprod/fhm + L2)    |
|  - 185 architectures, 30 GGUF types        |  |  - Zero-VRAM .keng Engram   |
|  - Q1_0 Zero-pcw Popcount + SB8 (144 B)    |  |    v2 lookup tables         |
|  - MoE MMID_BATCH + tpe fix + prefer_f16_b |  |  - Tokenization & mtmd      |
|  - Per-quant AGX matvec (8-lane uvec4/sg2) |  |    vision/audio preproc     |
|  - VK_KHR_push_descriptor + SANDRUNE_PROF  |  |  - Per-unit systemd cgroup  |
|  - Disk VkPipelineCache (.tmp + rename)    |  |    MemoryHigh/MemoryMax     |
+--------------------+-----------------------+  +-----------------------------+
                     |
                     v
+-----------------------------------------------------------------------------+
|  Mesa 27.0-dev Honeykrisp Vulkan 1.4 ICD (Separate Prefix, HK_ENABLE_COOPMAT)|
|  - 13-file (+543/-5 LOC) VK_KHR_cooperative_matrix implementation           |
|  - Native 8x8x8 & tiled 16x16x16 NIR lowering -> AGX opcode 0x6f            |
|  - agx_ra non-overlap guard (D disjoint from A/B, preserves D == C)         |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  Apple Silicon Hardware (verified on M1 Pro; Honeykrisp Vulkan target)      |
|  AGX GPU (32-lane SIMD, 32 KiB TG SRAM, 0x6f Matrix Cores) + Coherent UMA   |
+-----------------------------------------------------------------------------+
```

---

## Supported Quantizations & Runtime Scaling

### 30 Tested GGUF Data Types (`test-backend-ops` `MUL_MAT` under `HK_ENABLE_COOPMAT=1`)

| Family | Tested GGUF Types |
| :--- | :--- |
| **Floating Point** | `F32`, `F16`, `BF16`, `F8_E4M3` |
| **1-Bit & Ternary** | `Q1_0` (SB8 + Zero-`pcw` Popcount), `TQ1_0`, `TQ2_0` (BitNet b1.58) |
| **Microscaling FP4** | `MXFP4`, `NVFP4` |
| **K-Quants** | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` |
| **I-Quants** | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` |
| **Legacy & Integer** | `Q2_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` |

### Runtime Scaling & Model Capabilities (185 Model Architectures)

| Capability | CLI / Env Flag | What It Does |
| :--- | :--- | :--- |
| **MoE Width & Layer `k(l)` Scaling** | `sandrune serve --moe-k <k>` / `--moe-k-schedule <k0,k1,...>` (`MINICPM5_LAYER_K_SCHEDULE`) | Adjusts uniform or per-layer active experts at runtime with zero retraining and zero extra RAM. |
| **Looped Depth (`.kloop` v2)** | `--loop <file.kloop> --loop-passes <T> --loop-repulsion-beta <B>` (`LFM2_LOOP_*` / `MINICPM5_LOOP_*`) | Runs `T=1..16` recurrent core passes (`T=2` default escalation) with optional cross-pass expert repulsion and zero extra VRAM weight copies. |
| **Multi-GPU Device Selection** | `sandrune doctor\|advise\|bench\|prof\|serve --device auto\|Vulkan0\|Vulkan1\|MTL0` | Selects a specific GPU (default `auto` prefers Apple Silicon or discrete GPUs over integrated GPUs) with live VRAM/GTT pre-flight checks. |
| **Engram v2 Memory (`.keng`)** | `--engram <file.keng>` (`KYANITE_ENGRAM_PATH`) | Attaches CPU-resident Q8 lookup memory tables served from Firestorm L2/UMA with zero GPU VRAM overhead. |
| **Multimodal VLM & Omni** | `--mmproj <mmproj.gguf>` (`llama-mtmd-cli` / `llama-server`) | Vision & omni models (`LFM3-VL-2B`, `LFM3-Omni-2B`, `Qwen3-VL`, `Gemma4-VL`). |
| **Audio, TTS & Embeddings** | 185 model architectures in `src/llama-arch.cpp` | Serves dense, sparse MoE, hybrid SSM/GDN, VLM, TTS, and OpenAI `/v1/embeddings`. |
| **Drop-In `libggml-vulkan.so`** | `sandrune preload [--coopmat] -- <cmd>` | Prepends SandRunes's `libggml-vulkan.so` via `LD_LIBRARY_PATH`/`LD_PRELOAD` for dynamically linked GGML apps (`whisper.cpp`, `stable-diffusion.cpp`). Packaging convenience only, not a sandbox. |

---

## Quick Start

### 1. Build SandRunes on Asahi / Omarchy Linux

Requires `cmake`, `make` (or `ninja`), `vulkan-headers`, `vulkan-icd-loader`, `glslc` (from `shaderc`), and a Vulkan ICD (`mesa` / `vulkan-asahi` on Apple Silicon ARM64, `vulkan-radeon` on AMD, `vulkan-intel` on Intel, or the NVIDIA Vulkan driver).

```bash
git clone https://github.com/KyaniteLabs/sandrune.git
cd sandrune

cmake -B build-sandrune \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DBUILD_SHARED_LIBS=ON

cmake --build build-sandrune -j "$(nproc)"
```

### 2. Install the `sandrune` / `sandrunes` CLI & `sandrune-tui` / `sandrunes-tui`

```bash
mkdir -p ~/.local/bin
ln -sf "$PWD/tools/sandrune/sandrune" ~/.local/bin/sandrune
ln -sf "$PWD/tools/sandrune/sandrunes" ~/.local/bin/sandrunes
ln -sf "$PWD/tools/sandrune/sandrune-tui" ~/.local/bin/sandrune-tui
ln -sf "$PWD/tools/sandrune/sandrunes-tui" ~/.local/bin/sandrunes-tui
export SANDRUNE_BIN_DIR="$PWD/build-sandrune/bin"
```

### 3. Hardware Doctor, Advisor, Benchmark & Profile

```bash
sandrune doctor
sandrune doctor --coopmat
sandrune models ~/models
sandrune advise ~/models/Bonsai-27B-Q1_0.gguf
sandrune bench --compare-stock ~/models/Bonsai-27B-Q1_0.gguf
sandrune prof --coopmat --filter mul_mat ~/models/LFM3-Omni-2B-Q4_K_M.gguf
sandrune-tui
```

### 4. Serve with Per-Unit Cgroup Limits & Omarchy Waybar HUD

`sandrune serve` writes a user systemd unit (`~/.config/systemd/user/sandrune-<alias>.service`) with `--load-mode dio`, automatic `AC` vs `Battery` thread/batch profiles via `macsmc_hwmon`, and per-unit cgroup limits (`MemoryHigh`/`MemoryMax`/`MemorySwapMax=256M`, `OOMScoreAdjust=500`) to contain a single server's RAM.

> **Security & OOM boundary notes:** Per-unit cgroup limits do **not** prevent combined UMA exhaustion if co-resident apps or multiple `sandrune-*` services exceed system RAM together. Generated user units do not enable systemd sandboxing directives (`NoNewPrivileges`, `ProtectSystem`, `PrivateTmp`), and `llama-server` serves **unauthenticated HTTP without TLS**: keep `--host 127.0.0.1` (default) unless placed behind an authenticated TLS reverse proxy or firewall.

```bash
sandrune serve ~/models/LFM3-Omni-2B-Q4_K_M.gguf --alias lfm3 --port 8080 --ctx 16384 --kv-type q8_0 --coopmat --dry-run
sandrune serve ~/models/LFM3-Omni-2B-Q4_K_M.gguf --alias lfm3 --port 8080 --coopmat --start
```

Add the zero-daemon Waybar module to `~/.config/waybar/config.jsonc` (drop-in configs in `tools/sandrune/omarchy/` and presets in `tools/sandrune/recipes/`):

```jsonc
"custom/sandrune": {
  "exec": "sandrune waybar",
  "return-type": "json",
  "interval": 3,
  "on-click": "xdg-terminal-exec --app-id=sandrune-tui --title=SandRunes -e sandrune-tui"
}
```

---

## Mesa Honeykrisp AGX `0x6f` Separate-Prefix ICD

SandRunes's `VK_KHR_cooperative_matrix` patch (`docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch`, `13` files, `+543/-5` LOC against Mesa `27.0-dev` `main`) runs in userspace with zero kernel/DRM modifications and installs into a separate user prefix via `VK_DRIVER_FILES` without modifying `/usr` (packaging/filesystem separation only, not a security sandbox; both stock and patched ICDs execute in the same user UID and `/dev/dri/renderD*` trust domain).

### How This Patch Differs From `omacom/mesa`

Prior community work by **`netlinux-ai`**, **`@JoshuaSWarren`**, and **`omacom/mesa`** demonstrated `VK_KHR_cooperative_matrix` on Honeykrisp before us. SandRunes's standalone 13-file RFC patch takes a minimal, opt-in userspace approach designed to stay easy to audit and rebase on Mesa `main`:

- **Opt-in separate-prefix ICD (`HK_ENABLE_COOPMAT=1`):** Never replaces system `/usr` Mesa (`Mesa 26.3.1`), keeping desktop compositors (`Hyprland`/`Wayland`) completely untouched.
- **Native `8x8x8` + NIR-tiled `16x16x16` (`2x2x2 = 8` native `0x6f` ops/subgroup):** Targets `llama.cpp` `coopmat1` directly (`F16xF16+F16->F16` and `F16xF16+F32->F32`; `F32xF32+F32->F32` hardware semantics remain unverified against silicon).
- **Explicit `agx_register_allocate.c` early-kill non-overlap guard:** Prevents AGX `0x6f` destination `D` from overlapping last-used inputs `A`/`B` (`s < 2 || agx_is_equiv(src[s], src[0..1])`) while preserving in-place `D == C` accumulation, fixing edge-case corruption under high register pressure (`MUL_MAT_ID f32 n=129`, `FLASH_ATTN_EXT q4_0/hsk=96`).

```bash
git clone --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git ~/src/mesa-coopmat
cd ~/src/mesa-coopmat
git apply /path/to/sandrune/docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch

meson setup build-hk -Dplatforms=wayland -Dgallium-drivers= -Dvulkan-drivers=asahi \
  -Dbuildtype=release --prefix="$HOME/.local/opt/mesa-hk-coopmat"
ninja -C build-hk -j 4 && ninja -C build-hk install

export SANDRUNE_COOPMAT_ICD="$HOME/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json"
sandrune doctor --coopmat
```

See [MESA-HONEYKRISP-COOPMAT-RFC.md](docs/sandrune/MESA-HONEYKRISP-COOPMAT-RFC.md) for the `0x6f` 64-bit encoding, 32-lane mapping, and register-allocator invariants.

---

## Verification & Honest Scope

Every check below states **exactly what it tests and what it does not cover**.

### 1. Exhaustive Backend Operator Sweep (`test-backend-ops` on M1 Pro `Vulkan0`)

Full unfiltered `test-backend-ops test -b Vulkan0` across **every supported ggml-vulkan operator and 30 GGUF quant types** on both stock Mesa and the separate-prefix `0x6f` CoopMat ICD. This is **not** the Khronos Vulkan CTS (`dEQP-VK.compute.cooperative_matrix.*`), which has not yet been run.

| Verification Run | Passed / Total | Coverage |
| :--- | ---: | :--- |
| **Stock `Mesa 26.3.1` (`test-backend-ops test -b Vulkan0`)** | **`25,721 / 25,721`** | All supported Vulkan ops, 30 GGUF dtypes, 8-lane `uvec4` `Q4_K`/`Q5_K`, `RMS_NORM` subgroups, `Q1_0` popcount |
| **`0x6f` CoopMat (`Mesa 27.0-dev`, `HK_ENABLE_COOPMAT=1`)** | **`25,721 / 25,721`** | Full op suite + `128x128 BK=64` `0x6f`, `COOPMAT_B_ROW_MAJOR`, `COOPMAT_STAGE_ALIAS_BUF_A`, `FLASH_ATTN_EXT`, MoE `MUL_MAT_ID` |
| **WikiText-2 KLD vs CPU NEON ref (`-ngl 0`, 16 chunks, `-fa on`)** | **`96.4% to 97.2%` same top-p** | `LFM3-Omni-2B-Q4_K_M` (`34.66` ref PPL): `96.74%` stock / `96.42%` `0x6f`; `Q8_0` (`34.38` ref PPL): `97.23%` stock / `96.69%` `0x6f` |
| **Live Hostile E2E (`llama-server` + CLI/TUI)** | **PASS (`0` failures)** | Chat (`Q8_0`/`Q4_0` KV), embeddings (`dim=768`, `norm=1.0`), VLM (`LFM3-VL-2B` + `mmproj`), corrupt `VkPipelineCache` self-heal |

### 2. Verification & Property-Testing Suite (`14 / 14` Checks PASS)

```bash
uv run --no-project --with z3-solver --with hypothesis --with sympy python3 tools/sandrune/verify_formal.py
```

**Scope transparency:** Checks 1 to 13 verify **hand-transcribed Python mathematical/protocol models** of the equations implemented in C/C++/GLSL/Python; they do **not** formally verify C/C++ compiler code, GLSL shaders, or Apple silicon ISA behavior. Check 14 directly imports and fuzzes production `tools/sandrune/sandrune`.

| Method | Exact Scope & Explicit Limits | Result |
| :--- | :--- | :--- |
| **Z3 SMT (Bit-Vector Model 1.1)** | Python model of `hk_nir_lower_cooperative_matrix.c` 32-lane -> `8x8` equations (`64/64` bijection & even `col0` parity; does not verify C NIR lowering, `16x16x16` tiling, or col-major access) | **PASS (`unsat`)** |
| **Z3 SMT (Bit-Vector Model 1.2)** | Python model of `agx_pack.c` 64-bit `0x6f` bitfield packing (`0` overlap; round-trips opcode, F32 flag & even regs `0..254`; omits hint/cache/`ab_f32` fields; does not verify C compiler or silicon ISA) | **PASS (`unsat`)** |
| **Z3 SMT (Bit-Vector Proof 1.3)** | 1-element 8-bit two's-complement bit-plane popcount identity (extends to arbitrary block length by linearity in exact integer math; does not verify GLSL shaders, float scaling, or `B=4`/`B=6` quant error) | **PASS (`unsat`)** |
| **Z3 SMT (LIA Model 1.4)** | Abstract model of `agx_register_allocate.c` `s < 2` / `agx_is_equiv` guard (assumes `agx_is_equiv` captures overlap; does not verify C RA or SSA live-range interference) | **PASS (`unsat`)** |
| **Z3 SMT (LIA Model 1.5)** | Integer-GiB model of per-unit cgroup bounds (`1 <= MemoryHigh < MemoryMax < MemTotal` for `3..1024 GiB`; does not model `float -> int` truncation or multi-app UMA exhaustion) | **PASS (`unsat`)** |
| **Z3 SMT + IEEE-754 Check (Model 1.6)** | Zero-`i2f` FP16 bit-cast & overflow-safe power-of-2 scaling identities (`Q8_0` `0x4800 - 9.0` `* 128`, `Q4_K` `0x6400 - 1024` & `0x5400 - 64`, `Q3_K` `0x5000 - 33.0` `* 32`, `Q2_K` `0x5400 - 64.0` `* 16`, `Q6_K` `0x6400 - 1056`) exact across 100% of inputs | **PASS (`unsat`)** |
| **Z3 SMT (LIA Model 1.7)** | `COOPMAT_STAGE_ALIAS_BUF_A` OOB-impossibility (`max(BM * SHMEM_STRIDE, NUM_WARPS * (TM * TN / 2))`) across all warptiles (`AGX 128x128 BK=64 = 32,768 B` exact; Intel Xe safe) | **PASS (`unsat`)** |
| **Z3 SMT (LIA Model 1.8)** | `COOPMAT_B_ROW_MAJOR` linear indexing & `loadc_b + l < BN` bounds strictly in-bounds and injective for all `(BN, BK, PAD)` | **PASS (`unsat`)** |
| **Z3 SMT (Bit-Vector Model 1.9)** | `Q1_0_SB8` native `mul_mm` bit-unpacking bijection & symmetric `B4`/`B6`/`B8` two's-complement bit-plane zero-bias identity across all `(ib, iqs, q, w)` | **PASS (`unsat`)** |
| **Z3 SMT + IEEE-754 Check (Model 1.10)** | `IQ4_XS` `1/16` power-of-2 FP16 pre-scaling + 4-term midpoint FP32 promotion (safe to `\|b\| = 2,063`, zero underflow at `2^-19`) & DP4A `mul_mat_vecq` `Q4_K`/`Q5_K` `uvec4` `packed128` indexing bijection | **PASS (`unsat`)** |
| **Explicit-State BFS Model 2.1** | Abstract 55-state Python protocol model (`90` interleavings, `55` concurrent reader checks) of mutex + `.tmp.<pid>.<seq>` + `rename()` + post-rename commit (implemented via monotonic `pipeline_cache_gen` / `pipeline_cache_saved_gen`; excludes `SIGKILL` mid-write and OS `fsync`/power-loss) | **PASS (`0` torn reads)** |
| **SymPy Analytical Checks 3.1 & 3.2** | Verifies `144n mod 16 == 0` (`Q1_0` SB8 & `block_q4_K_packed128`), `176n mod 16 == 0` (`block_q5_K_packed128`), 8-lane `itid8` bijection over `256/256` weights, and textbook IEEE-754 FP32 Higham `gamma_256 = 1.53e-5` | **PASS** |
| **Hypothesis CLI Fuzzer 4.1** | `2,500` inputs directly fuzzing `tools/sandrune/sandrune` (`systemd_quote_arg`, `systemd_env_line`, control-char rejection, `validate_host`, `validate_device_arg`, `_validate_layer_k_schedule`, `_validate_repulsion_beta`, `_parse_vulkan_api_version`, `ALIAS_RE`) for unit-file escaping hygiene (not a security sandbox) | **PASS (`2,500 / 2,500`)** |

### 3. Live End-to-End Integration Receipts (`v0.5`)

- **`llama-server` chat + quantized KV:** Verified live `/v1/chat/completions` on `Qwopus3.5-4B-Coder-MTP-Q4_K_M` (Gated DeltaNet + `-ctk q8_0 -ctv q8_0` + `0x6f` -> exact Python output) and `LFM3-1.7B-Q4_K_M` (`-ctk q4_0 -ctv q4_0` + stock Mesa -> exact `"42"`).
- **OpenAI `/v1/embeddings`:** Verified live on `embeddinggemma-2-Q8_0` + `0x6f` (`dim=768`, finite, L2 `norm=1.0000`).
- **Multimodal Vision:** Verified `LFM3-VL-2B-Q4_K_M` + `mmproj-LFM3-VL-2B-Q8_0.gguf` (`0x6f`) accurately identifies a generated 64x64 solid red PNG (`"Red"`).
- **Corrupt Cache Self-Heal:** Verified writing 18 bytes of garbage (`0xdeadbeefBAD_CACHE_DATA`) to `SANDRUNE_PIPELINE_CACHE` recovers cleanly without crashing and atomically writes a valid `1.1 MiB` cache.

---

## Roadmap: v0.7 (Next Targets)

| Target | `v0.6.0` Status (M1 Pro `Vulkan0` + Multi-Vendor) | `v0.7` Engineering Lever |
| :--- | :--- | :--- |
| **AGX `0x6f` Dense & MoE Prefill** | **Hit `2.70 TFLOPS` `q4_0` / `2.62 TFLOPS` `q8_0` / `2.50 TFLOPS` `f16` / `2.48 TFLOPS` `q4_K` / `2.39 TFLOPS` `Q1_0_SB8`; MoE `1.05 TFLOPS` `q8_0` / `935.8 GFLOPS` `q4_K` (`32x4`) with 8-warp `128x32 BK=64` + subgroup store barrier** | Prototype native FP32 `0x6f` chunked `GATED_DELTA_NET` and explore double-buffered TG-SRAM staging. |
| **Dense & MoE Quant Decode** | **Hit `+15.8%` to `+72.7%` across `Q2_K` to `Q8_0` (`Q4_K` `115.1 GB/s`), RTX 2060 DP4A `uvec4` `Q4_K` `860.2 GFLOPS` (`+18.4%`) / `Q5_K` `678.0 GFLOPS` (`+16.2%`), dual-output `RMS_NORM_SANDWICH` / `ADD_RMS_NORM_MUL` / `SSM_CONV_MUL`** | Extend 8-lane `uvec4` to `NUM_COLS=2..4` (speculative / MTP), aligned superblock repacking for `Q6_K`/`MXFP4`, and `MUL_MAT + ADD` fusions. |
| **FlashAttention (`FLASH_ATTN_EXT`)** | `0x6f` enabled + short-KV `split_k` clamp (all-op sweep PASS; `cm1_flip` & `FA_Q_IN_REGS` falsified) | Shrink unused `kvsh` when `!stage_k && !stage_v` (`<= 16 KiB` -> `2` WGs/core) and profile `fa_split_k` for `16k` to `64k` context. |
| **Same-Machine Metal Head-to-Head** | No macOS Metal baseline on this M1 Pro yet | Publish reproducible paired `llama-bench` receipts (macOS Metal vs Asahi/Omarchy SandRunes on identical hardware, models, and flags). |
| **Khronos Vulkan CTS (`0x6f`)** | Full `25,721`-op `test-backend-ops` sweep + CPU-ref WikiText-2 KLD + `14/14` `verify_formal.py` | Pass `dEQP-VK.compute.cooperative_matrix.*` CTS across M1 / M1 Pro / M2 + verify `F32*F32+F32` silicon semantics before upstream Mesa MR. |

---

## Prior Art, Credits & AI-Assisted Development Disclosure

SandRunes builds directly on extraordinary open-source hardware reverse-engineering, graphics driver, and inference work. We make **zero "first" claims**:

- **[dougallj/applegpu](https://github.com/dougallj/applegpu):** Reverse-engineered Apple AGX ISA documentation (`0x6f` `simdgroup_matrix` encoding and lane layout).
- **[netlinux-ai](https://github.com/netlinux-ai), [@JoshuaSWarren](https://x.com/JoshuaSWarren), and [omacom/mesa](https://github.com/omacom/mesa):** Prior community work bringing `VK_KHR_cooperative_matrix` to Mesa Honeykrisp on Apple Silicon Linux.
- **[Asahi Linux](https://asahilinux.org/) & [Mesa Honeykrisp](https://gitlab.freedesktop.org/mesa/mesa):** Alyssa Rosenzweig, Faith Ekstrand, Asahi Lina, Hector Martin, and Mesa contributors for the open-source Apple AGX Vulkan 1.4 compiler and driver.
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp):** Core GGML tensor library, `ggml-vulkan` backend architecture, `llama-server`, and `llama-bench` (MIT License).
- **[PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) & [prism-ml/Bonsai-27B-gguf](https://huggingface.co/prism-ml/Bonsai-27B-gguf):** `Q1_0` 1-bit quantization format, upstream base tree, and the Bonsai-27B 1-bit model.

**AI-Assisted Development & Upstream Policy:**
- **Transparent AI disclosure:** AI coding agents assisted with shader/code drafting, auditing, and documentation under human engineering direction, line-by-line review, and live Apple M1 Pro verification.
- **Upstream contribution discipline:** Any patch submitted to upstream `ggml-org/llama.cpp` or `gitlab.freedesktop.org/mesa/mesa` will be narrow, human-authored/reviewed to each project's own AI-disclosure and style rules, and gated on full `test-backend-ops` / `dEQP-VK.compute.cooperative_matrix.*` CTS verification.

---

## FAQ

**Does SandRunes require modifying my system Mesa or Asahi Linux kernel?**
No. SandRunes's `ggml-vulkan` engine works out of the box on stock Mesa Honeykrisp (`Mesa 26.3.1`). To enable Apple AGX `0x6f` hardware matrix cores (`--coopmat`), build the 13-file Mesa patch into a separate user prefix and pass `VK_DRIVER_FILES` + `HK_ENABLE_COOPMAT=1` per process; `/usr` is never touched.

**Why does Zero-Bounce UMA matter on 15 to 16 GiB Apple Silicon Macs?**
Without `VK_EXT_external_memory_host`, loading a 9 to 11 GiB GGUF via `mmap` or `read()` fills both the Linux page cache and Vulkan GEM buffers, doubling RAM pressure and triggering zram thrashing or OOM kills. SandRunes calls `posix_fadvise(POSIX_FADV_DONTNEED)` across both `mmap` and `read()` paths and pairs it with `--load-mode dio` and per-unit systemd cgroup limits (`MemoryHigh`/`MemoryMax`), leaving `0 / 67,117` duplicate pages in page cache.

**When should I change `GGML_VK_Q1_0_BITS` from `8` to `6` or `4`?**
`B=8` (default) uses all 8 signed activation bit-planes (the integer bit-plane popcount identity is exact in Z3 for 1-element signed 8-bit arithmetic and extends by linearity; float scaling in the GLSL shader still uses FP32) and runs `5.22x` faster than stock (`127.72 us`). `B=6` (`5.54x`, `120.43 us`) and `B=4` (`5.75x`, `116.14 us`, `1.01 TFLOPS`) trade activation bit precision for additional matvec throughput: benchmark perplexity/KL-divergence on your target model before lowering `B`.

**Where should AI coding agents start?**
Read [AGENTS.md](AGENTS.md) for hardware invariants, environment variables, and verification gates, or [llms.txt](llms.txt) for a single-hop map of the repository.
