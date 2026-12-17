<p align="center">
  <img src="assets/sandrunes-hero.png" alt="SandRunes by KyaniteLabs" width="720" />
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="BENCHMARKS.md">Benchmarks</a> &nbsp;·&nbsp;
  <a href="docs/sandrune/INDEX.md">Docs</a> &nbsp;·&nbsp;
  <a href="https://github.com/KyaniteLabs/SandRunes/releases/tag/v0.7.0">v0.7.0</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a> &nbsp;·&nbsp;
  <a href="LICENSE">MIT</a>
</p>

# SandRunes

**Run local language models on the GPU you already own.** SandRunes is a [llama.cpp](https://github.com/ggml-org/llama.cpp) fork that tunes Vulkan for Apple Silicon, NVIDIA, AMD and Intel GPUs. Keep your GGUF files and use the familiar `llama-cli`, `llama-server` and `llama-bench` tools.

On a **24 GB M4 MacBook Air**, one round of tuning took Qwen4 prompt processing from **29.91 to 57.95 tokens/s** on KosmicKrisp. Generation went from **8.49 to 8.50 tokens/s**. That saves time when you paste in a file. The answer comes out at almost exactly the same pace. [See both drivers and the exact model](#benchmarks).

## Quick start

For this Linux or macOS example, use Git, Python 3.11+, a C++ compiler, CMake, Make or Ninja, and a working Vulkan driver. Install the Vulkan SDK with `glslc`, the loader, Vulkan headers and SPIR-V headers. On macOS, use MoltenVK or KosmicKrisp for this Vulkan example. [Windows build instructions](docs/build.md#vulkan) are separate.

```bash
git clone https://github.com/KyaniteLabs/SandRunes.git
cd SandRunes
cmake -S . -B build-sandrune -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON
cmake --build build-sandrune --parallel 3 --target llama-cli llama-bench
export SANDRUNE_BIN_DIR="$PWD/build-sandrune/bin"
"$SANDRUNE_BIN_DIR/llama-bench" --list-devices
```

Look for your GPU in the device list. If there's no Vulkan device, run `python3 tools/sandrune/sandrune doctor` and check the driver before benchmarking.

In the same shell, set `MODEL` to a local GGUF chat model that fits in memory. Replace `Vulkan0` with the device ID from the list if needed.

```bash
MODEL="$HOME/models/your-model.gguf"
GPU=Vulkan0
"$SANDRUNE_BIN_DIR/llama-cli" -m "$MODEL" -dev "$GPU" -ngl 99 -c 2048 -n 64 -st \
  -p "Why can a GPU read a prompt faster than it writes the answer?"
```

### Measure your GPU

```bash
python3 tools/sandrune/sandrune bench "$MODEL" --device "$GPU" --pp 512 --tg 64 --reps 3 --compare-stock
```

Compare the two runs row by row. **`pp512`** measures how fast the model processes 512 input tokens. **`tg64`** measures how fast it generates 64 new tokens. Higher is better for each.

`--compare-stock` switches off selected optimizations in the **same SandRunes binary**. To compare with upstream llama.cpp, pass `--baseline-bin` with the directory containing a separately built `llama-bench`. [See the benchmark options](tools/sandrune/sandrune).

## Benchmarks

**Real speeds for mid-December 2026 models people actually run (`e3b5c8f`, post-`v0.7.0`).** See [**BENCHMARKS.md**](BENCHMARKS.md) for the full 5-machine (6-GPU) matrix, Metal vs MoltenVK vs KosmicKrisp long-context tables, Arch Linux vs Bare-Metal Steam Deck comparison, and official manufacturer sampling parameters (`sandrune serve --sampling auto`).

| Hardware | Real-World Model | KV / Depth | Prompt (`pp512`) | Generation (`tg64`) | Highlight |
| :--- | :--- | :---: | ---: | ---: | :--- |
| **Apple M4 MBA** (24 GB, MoltenVK) | `Qwen4-35B-A3B-GSQ-RCO IQ3_XXS` | `iq4_nl` / `d=4096` | **98.50 t/s** | **13.56 t/s** | **2.03x `pp512`, +35.0% `tg64`** vs Metal @ `iq4_nl d=4096` (`48.60 / 10.04 t/s`) |
| **Steam Deck** (16 GB, `RADV`) | **`Qwen4-35B-A3B IQ2_XXS-192E`** (10.27 GiB) | `f16` / `d=0` | **157.68 t/s** | **21.31 t/s** | **35B MoE 100% on GPU in 16 GB RAM** |
| **Steam Deck** (16 GB, `RADV`) | `MiniCPM5-15B-A2.5B IQ4_XS` | `f16` / `d=0` | **286.27 t/s** | **33.77 t/s** | Fast daily-driver MoE on handheld |
| **Apple M1 Pro** (16 GB, Asahi `0x6f`) | `Qwopus3.5-4B-Coder-MTP Q4_K_M` | `f16` / `d=0` | **334.52 t/s** | **26.97 t/s** | **2.19x `pp512`** vs stock Mesa (`LFM3-1.7B` **957.39 t/s**) |
| **Apple M1 Mini** (8 GB, macOS, MTL / MVK / KK) | `Qwen3.5-4B Q4_K_M` | `f16` / `d=0` | **212.72** / 142.97 / 118.24 t/s | **19.19** / 12.65 / 15.96 t/s | KosmicKrisp **+26.2% `tg64`** vs MVK |
| **Intel UHD Gen9** (`ANV` non-DP4A) | `LFM3-1.7B Q4_K_M` | `f16` / `d=0` | **37.45 t/s** | **10.79 t/s** | `0:0` GRF spills (`Bonsai-27B` 1-bit runs on iGPU) |
| **RTX 2060 Max-Q** (6 GB, Turing `DP4A`) | `Q5_K` `cm1` / `n=1` decode (`v0.7.0`) | kernel | **11.38 TFLOPS** | **243.92 GB/s** | **98.7%** DRAM roof, **+74.3%** `cm1` |

*Same-Mac Vulkan tuning receipt ([PR #58](docs/sandrune/receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md)): on M4 `Qwen4-35B-A3B Q3_K`, PR #58 lifted MoltenVK from `47.35 -> 75.48 t/s` (`+59.4%`) and KosmicKrisp from `29.91 -> 57.95 t/s` (`+93.8%`).*

## How SandRunes works

The fastest way to split a matrix across one GPU can slow down another. On the M4, a shared-memory change helped MoltenVK but slowed the same operation on KosmicKrisp by 15.9%. [We kept it off that driver](docs/sandrune/receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md#correctness-verification-ee95055).

[**SandRunes-Evolve**](tools/sandrune/evolve/README.md) searches for better ways to arrange data and divide work across GPU threads. It times candidates against a baseline on the target device and checks their output. You can use the tuned kernels without running the search yourself.

| Goal | Start here |
| :--- | :--- |
| Run a local API | [Server guide](tools/server/README.md) · Build the `llama-server` target and keep it on `127.0.0.1` for local use |
| Build for mobile | [Android NDK](mobile/android/build_android.sh) · [iOS and iPadOS](mobile/ios/build_xcframework.sh) |
| Run without an operating system | [Bare-metal UEFI](baremetal/README.md) · [Steam Deck guide](baremetal/docs/STEAMDECK-BAREMETAL.md) |
| Explore Apple Silicon on Linux | [Honeykrisp matrix cores](docs/sandrune/MESA-HONEYKRISP-COOPMAT-RFC.md) · [Mac performance notes](docs/sandrune/MAC-PARITY-BLUEPRINT.md) |
| Check a change | [Review checklist](docs/sandrune/REVIEW-CHECKLIST.md) · [Formal suite](tools/sandrune/verify_formal.py) (14/14 checks) |

## Help us find the next slowdown

If a model slows down, [open an issue](https://github.com/KyaniteLabs/SandRunes/issues/new/choose) with your GPU, OS, driver version, model and quantization, SandRunes commit, command and both sets of `pp512` and `tg64` results. Replace private paths with the model filename. A slow run we can reproduce is especially useful.

For patches, start with [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).

## Engineering reference

<details>
<summary><strong>Hardware overview and M1 Metal comparisons</strong></summary>

## Cross-Vendor & Multi-Platform Headline Results

The table combines model benchmarks with individual kernel tests. Check the baseline in each row.

| Target Hardware / Runtime | Workload | Baseline | SandRunes Result | Verified Gain / Roof |
| :--- | :--- | ---: | ---: | :--- |
| **Apple M1 Pro (Linux Honeykrisp, stock Mesa `26.3.1`)** | 1-bit `Bonsai-27B-Q1_0` (`tg64` / `pp16` / `pp512`, `-r 3`) | `6.03` / `5.65` / `24.95 t/s` *(upstream `03ab4fa`)* | **`15.53`** / **`33.50`** / **`50.52 t/s`** | **`2.58x`** `tg64`, **`5.93x`** `pp16`, **`2.02x`** `pp512` (no Mesa patch needed) |
| **Apple M1 Pro (Linux Honeykrisp + `0x6f` `--coopmat`)** | Dense `MUL_MAT` (`4096x512x14336`) & `pp512` (`-fa 1`) | `972.9` / `955.7` / `817.7 GFLOPS` *(scalar)* | **`2.62`** (`q8_0`) / **`2.48`** (`q4_K`) / **`2.50 TFLOPS`** (`f16`), **`2.70 TFLOPS`** (`q4_0`) | **`2.59x-3.06x`** `MUL_MAT`, **`2.09x-2.65x`** dense `pp512`, `0` spills |
| **Apple M1 Pro (Linux Honeykrisp `v0.7.0`)** | `n=1` decode roof (`4096x1x14336`) & Zero-Bounce UMA | `7,401-52,416` cached pages; `v0.5` decode | **`156.4 GB/s`** `q8_0`, **`142.9`** `q4_0`, **`142.8`** `f16`, **`136.2`** `q4_K`; **`0 / 67,117`** pages | **`89.1%-96.5%`** empirical SB8/stream roof, `0` spills, **`0.0 MiB`** duplicate page cache |
| **Apple M4 (macOS `24 GB`, MoltenVK & KosmicKrisp `v0.7.0`)** | `Qwen4-35B-A3B-GSQ-RCO Q3_K` ([PR #58 receipt](docs/sandrune/receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md)) | Pre-PR #58 macOS Vulkan (`43d211b`) | MoltenVK **`+59.4%` `pp512` / `+12.2%` `tg64`** & **`+394.1%`** GDN (`4.94x`); KosmicKrisp **`+93.8%` `pp512`** | **`1,004/1,004`** targeted checks PASS (`e62d5da`); **`8,456/8,456`** `MUL_MAT`+`ID` x2 drivers (`1f8fa00`) |
| **Apple M1 (macOS `8 GB`, MoltenVK & KosmicKrisp `v0.7.0`)** | `n=1` decode & `Nanbeige4.3-3B` vs native Metal | Stock macOS Vulkan | **`58.3-62.3 GB/s`** (KK) / **`56.5-61.6 GB/s`** (MVK); **`+87.6%`** KK `pp512`, **`+22.6%`** MVK `tg64` | **`95.5%-106.4%`** empirical roof (`>100%` reflects L2/SLC cache residency vs cold STREAM; **`96.3%-101.8%`** of Metal on KK, **`93.3%-98.3%`** on MVK) |
| **NVIDIA RTX 2060 Max-Q (Turing `DP4A` + `KHR_coopmat`)** | Evolved `cm1`, `n=1` roof, fused SwiGLU, MoE, partial GQA FA | Stock `cm1` / unfused / stock `gqa_ratio=1` | `Q6_K cm1` **`+64.4%`** (`9.25 TF`), `Q5_K cm1` **`+74.3%`** (`11.38 TF`), `Q5_K` **`243.92 GB/s`**, `SWIGLU_Q5_K` **`+17.6%`**, MoE up to **`+95.6%`**, GQA FA **`1.49x-3.24x`** | **`98.7%`** of `247.12 GB/s` empirical roof on `Q5_K`, `Q1_0` **`3.94x`** (`2.44 TF`), `0` spills |
| **AMD Steam Deck (Van Gogh RDNA2, Mesa `RADV`)** | `88.0 GB/s` LPDDR5 decode (`952a089`) & MMQ prefill (`a378a90`) | Stock RADV / pre-Evolve RDNA2 | `q3_K` **`+12.2%`**, `q5_K` **`+10.0%`** (`81.1 GB/s`), `q2_K` **`+9.4%`**, `iq4_xs` **`+8.2%`**; `IQ4_NL` MMQ **`+79.9%`** (`2.51 TF`) | **`8/10`** quants at **`91.1%-93.7%`** of `88.0 GB/s` spec (**`95.4%-99.5%`** empirical roof), `0` VGPR spills |
| **Intel UHD Graphics Gen9 (CML GT2, Mesa `ANV` non-DP4A)** | Zero-spill decode, fused SwiGLU/QKV, MoE, partial GQA FA | Stock ANV (`450:682` spills on `F16`) | `Q4_K` **`+48.7%`**, `Q5_K` **`+41.5%`**, `SWIGLU_IQ4_NL` **`+12.6%`**, MoE **`35/35`** wins up to **`+188.7%`**, GQA FA **`1.19x-2.16x`** | **`0:0`** GRF spills across tuned decode, fused, and partial GQA FA pipelines (`0 B` scratch) |
| **OS-Less Bare-Metal UEFI (`x86-64` & `ARM64` SMP `v0.7.0`)** | Freestanding `BOOTX64.EFI` & `BOOTAA64.EFI` inference | N/A (no OS kernel or libc) | `SSE2`/`AVX2+FMA` + LAPIC SMP + PCIe ECAM/RDNA2 PM4 staging (`x86-64`); `NEON` + PSCI SMP `EL1`/`EL2` (`ARM64`) | QEMU/OVMF/AAVMF-verified **`0.000e+00` NMSE** bit-identical logits across `1` vs `4` cores |

*Model used for the Apple M1 Pro 1-bit headline: [prism-ml/Bonsai-27B-gguf](https://huggingface.co/prism-ml/Bonsai-27B-gguf) (`Bonsai-27B-Q1_0.gguf`, 3.53 GiB, by [PrismML](https://github.com/PrismML-Eng/llama.cpp)).*

### M1 Metal comparison and M4 Vulkan tuning

We compared SandRunes Vulkan (`MoltenVK` and `KosmicKrisp`) against native Metal on **Apple M1 (8 GB)** (`5a1eafc`) and compared two SandRunes revisions on **Apple M4 (24 GB)** ([PR #58 receipt](docs/sandrune/receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md)):

- **Apple M1 (8 GB, `68.25 GB/s` LPDDR4X):** KosmicKrisp `n=1` decode hits `58.32-62.27 GB/s` (`96.3%-101.8%` of Metal, matching or beating Metal on `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K`), while MoltenVK hits `56.53-61.59 GB/s` (`93.3%-98.3%` of Metal) and beats Metal on `6/7` quants at `n=4`.
- **Apple M4 (24 GB, `120.0 GB/s` LPDDR5X):** On `Qwen4-35B-A3B-GSQ-RCO-Q3_K`, PR #58 lifts MoltenVK `+59.4%` `pp512` (`47.35 -> 75.48 t/s`), `+12.2%` `tg64` (`7.44 -> 8.34 t/s`), and `+394.1%` (`4.94x`) on `GATED_DELTA_NET T=512`, and lifts KosmicKrisp `+93.8%` `pp512` (`29.91 -> 57.95 t/s`).
- **What remains open:** We have not yet published a dual-boot macOS Metal vs Asahi/Omarchy Linux head-to-head on the same M1 Pro laptop; on 16 GB machines, Linux avoids macOS's default wired-RAM cap and desktop daemon overhead.

</details>

<details>
<summary><strong>Detailed benchmarks by device, model and operation</strong></summary>

## Verified Benchmarks (Detailed Hardware Tables)

Live hardware measurements break down by platform and operator class across `v0.7.0` (noting historical `v0.5`/`v0.6.0` baselines where compared directly).

### 1. Apple Silicon Linux (M1 Pro `G13S C0`, `15.3 GiB` UMA, Mesa Honeykrisp)

Test platform: Apple MacBook Pro 14" M1 Pro (`200.0 GB/s` LPDDR5 spec, `166.9-167.1 GB/s` empirical `vk_roof_probe` stream read roof, `16 KiB` pages), Asahi / Omarchy Linux ARM64, stock `Mesa 26.3.1` vs separate-prefix `Mesa 27.0-dev` (`HK_ENABLE_COOPMAT=1`).

#### Dense `MUL_MAT` Roofline (`4096x512x14336`, `Vulkan0`, `0x6f` `16`-warp `128x128 BK=64`)

| Data Type | Scalar Honeykrisp | `v0.4` `0x6f` (`64x64`) | `0x6f` (`128x128 BK=64`, `0` spills) | Speedup / Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`q4_0`** | n/a | n/a | **`2.70 TFLOPS` (`22.28 ms`)** | M1 Pro prefill peak (`BK=64`) |
| **`q8_0`** | `972.9 GFLOPS` (`61.80 ms`) | `1.45 TFLOPS` (`41.43 ms`) | **`2.62 TFLOPS` (`22.96 ms`)** | **`2.69x`** vs scalar (`83` GPRs, `1,024` threads/core) |
| **`q2_K`** | n/a | n/a | **`2.54 TFLOPS` (`23.70 ms`)** | Zero-`i2f` + `BK=64` |
| **`mxfp4`** | n/a | n/a | **`2.52 TFLOPS` (`23.86 ms`)** | 16-warp `128x128 BK=32` LUT |
| **`f16`** | `817.7 GFLOPS` (`73.53 ms`) | `1.02 TFLOPS` (`59.04 ms`) | **`2.50 TFLOPS` (`24.10 ms`)** | **`3.06x`** vs scalar (`79` GPRs) |
| **`iq4_xs`** | n/a | n/a | **`2.50 TFLOPS` (`24.00 ms`)** | 16-warp `128x128 BK=32` LUT |
| **`q4_K`** | `955.7 GFLOPS` (`62.92 ms`) | `1.41 TFLOPS` (`42.51 ms`) | **`2.48 TFLOPS` (`24.21 ms`)** | **`2.59x`** vs scalar (`89` GPRs) |
| **`q5_K`** | n/a | n/a | **`2.38 TFLOPS` (`25.29 ms`)** | Single-`uvec4` `p128` + zero-`i2f` |
| **`q6_K`** | n/a | n/a | **`2.14 TFLOPS` (`28.15 ms`)** | `0` spills (`BK=64` Row-Major `buf_b`) |

#### End-to-End Model `-fa 1` Prefill & Decode (`llama-bench -ngl 99 -fa 1 -p 512 -n 64 -r 3`, M1 Pro `Vulkan0`)

| Model | Workload | Stock `Mesa 26.3.1` | `--coopmat` (`0x6f` `BK=64`) | Speedup vs Stock |
| :--- | :---: | ---: | ---: | ---: |
| **`LFM3-Omni-2B-Q8_0`** (`1.71 GiB`) | `pp512` / `tg64` | `329.57` / `39.31 t/s` | **`841.18 ± 4.10`** / **`41.08 ± 2.29 t/s`** | **`2.55x`** `pp512` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** (`2.32 GiB`) | `pp512` / `tg64` | `121.00` / `28.20 t/s` | **`321.07 ± 0.40`** / **`29.23 ± 0.11 t/s`** | **`2.65x`** `pp512` |
| **`LFM3-Omni-2B-Q4_K_M`** (`1.02 GiB`) | `pp512` / `tg64` | `300.10` / `53.91 t/s` | **`776.48 ± 3.13`** / **`54.38 ± 0.75 t/s`** | **`2.59x`** `pp512` |
| **`LFM3-VL-2B-Q4_K_M`** (`1.02 GiB`, VLM) | `pp512` / `tg64` | `299.35` / `54.04 t/s` | **`776.86 ± 3.45`** / **`54.49 ± 0.66 t/s`** | **`2.60x`** `pp512` |
| **`Qwopus3.5-4B-Coder-MTP-Q4_K_M`** (`2.58 GiB`, DeltaNet) | `pp512` / `tg64` | `113.10` / `23.71 t/s` | **`275.31 ± 1.71`** / **`24.87 ± 0.35 t/s`** | **`2.43x`** `pp512` |
| **`embeddinggemma-2-Q8_0`** (`280 MiB`) | `pp512` | `1,408.17 ± 59.98 t/s` | **`2,963.7 t/s`** *(`v0.6.0` fused; `2,947.3` `v0.5`)* | **`2.10x`** `pp512` |
| **`MiniCPM5-15B-A2.5B-Q4_K_M`** (`8.49 GiB`, MoE) | `pp512` / `tg64` | `155.54` / `34.05 t/s` | **`205.60 ± 1.60`** / **`35.20 ± 0.03 t/s`** | **`1.32x`** `pp512` |
| **`LFM2.5-24B-A2B-UD-Q3_K_XL`** (`10.19 GiB`, MoE) | `pp512` / `tg64` | `142.38` / `33.09 t/s` | **`248.90 ± 0.61`** / **`33.17 ± 0.34 t/s`** | **`1.75x`** `pp512` |
| **`Inkling-2-Mini-UD-Q2_K_XL`** (`8.50 GiB`, 26B) | `pp512` / `tg64` | `50.24` / `8.93 t/s` | **`82.81 ± 0.06`** / **`9.15 ± 0.06 t/s`** | **`1.65x`** `pp512` |
| **`Bonsai-27B-Q1_0`** (`3.53 GiB`, 1-bit) | `pp512` / `tg64` | **`50.52`** / **`15.53 ± 0.03 t/s`** | `49.78` / **`15.83 ± 0.30 t/s`** | Stock Mesa default (`2.58x` vs upstream `6.03 t/s`) |

#### Quantized `n=1` Decode & Zero-Bounce UMA on M1 Pro (`4096x1x14336`)

SandRunes `v0.7.0` adds dedicated FP32-accumulating Honeykrisp `_agx` kernels (`AGX_ROLL_N1`, hoisted `uvec2` `Q8_0_SB8_K8`, `IQ4_NL_SB8_K16`, `Q4_0_SB8_K16`, 2-row pipelined `F16`, `Q5_K` pipe8) and default fused QKV/SwiGLU decode with `0` register spills:

- **1-Bit `Q1_0` Popcount + SB8 (`144 B`, stock Mesa):** `91.71 us` (`1.28 TFLOPS`, `B=8` default; `5.22x` to `7.28x` vs stock) / `81.75 us` (`1.44 TFLOPS`, `B=4`). `64/64` bit-identical greedy parity vs FP32 dequant reference (`sha256: ddfce75bbc52c03731718c402ba5199bd1d61df4bc6dcd8f760ff9e68174ed5e`).
- **Honeykrisp `n=1` Bandwidth Roof (`v0.7.0`, `0` spills):** `q8_0` **`156.4 GB/s`** (`148.8` pre-hoist = `96.4%` 64M SB8 roof), `q4_0` **`142.9 GB/s`** (`96.5%`+ 32M SB8 roof), `f16` **`142.8 GB/s`** (native FP32 B, `89.9%`+ 128M roof), `q6_K` **`142.3 GB/s`** (`92.1%` 64M SB8 roof), `q4_K` **`136.2 GB/s`** (`95.6%` 32M SB8 roof), `iq4_nl` **`133.0 GB/s`**, `q5_K` **`130.6 GB/s`**.
- **Zero-Bounce UMA (`mincore()` on `LFM3-Omni-2B-Q4_K_M.gguf`, `1,048.7 MiB`, `67,117` 16 KiB pages):** Stock (`SANDRUNE_DISABLE_UMA_FADVISE=1`) pins `7,401` to `52,416` pages (`115.6` to `819.0 MiB`); SandRunes default (`posix_fadvise` on `mmap` and `read()`) pins **`0 / 67,117` pages (`0.0 MiB`)**.

### 2. Apple Silicon macOS (M1 `8 GB` & M4 `24 GB`, MoltenVK & KosmicKrisp)

SandRunes `v0.7.0` isolates macOS MoltenVK and KosmicKrisp tuning per chip (`ggml_vk_is_apple_m4` vs non-M4) with zero disturbance to Linux Honeykrisp or other GPU vendors:

| Hardware / Driver | Workload | Measured Result (`v0.7.0`) | Comparison / Verification |
| :--- | :--- | :--- | :--- |
| **Apple M4 (`24 GB`, MoltenVK)** | `Qwen4-35B-A3B-GSQ-RCO Q3_K` ([PR #58 receipt](docs/sandrune/receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md)) | **`+59.4%`** `pp512` (`47.35 -> 75.48 t/s`), **`+12.2%`** `tg64` (`7.44 -> 8.34 t/s`), **`+394.1%`** (`4.94x`) GDN `T=512`, **`+55.2%`** GDN `T=1`, **`+30.8%`** `256x8 q4_K n=1` | Warm BAAB (`43d211b` vs `ee95055`); `502/502` targeted checks PASS |
| **Apple M4 (`24 GB`, KosmicKrisp)** | `Qwen4-35B-A3B-GSQ-RCO Q3_K` ([PR #58 receipt](docs/sandrune/receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md)) | **`+93.8%`** `pp512` (`29.91 -> 57.95 t/s`), `tg64` `8.50 t/s`, `256x8` MoE **`+30.3%`** `q8_0` / **`+14.9%`** `q3_K` / **`+11.2%`** `q2_K` / **`+7.8%`** `q4_K` | ABBA (`43d211b` vs `ee95055`); `502/502` targeted checks PASS |
| **Apple M4 (`24 GB`, MVK & KK)** | Full matrix parity (`1f8fa00`) & targeted checks (`e62d5da`) | **`8,456/8,456`** (`2,913` `MUL_MAT` + `1,315` `MUL_MAT_ID` x2 drivers) + **`1,004/1,004`** targeted PR #58 checks | Both MoltenVK and KosmicKrisp PASS (`0` failures) |
| **Apple M1 (`8 GB`, KosmicKrisp)** | `n=1` decode, multi-col `n=4..8`, `Nanbeige4.3-3B` | `n=1` **`58.3-62.3 GB/s`** (`98.0%-106.4%` roof; `>100%` reflects L2/SLC residency), `n=4` **`1.12x-5.47x`**, `pp512` **`+87.6%`** (`+86.4%` FA + `15.3x` F16 `mul_mm`) | **`96.3%-101.8%`** of native Metal; `20,950/20,950` `test-backend-ops` PASS |
| **Apple M1 (`8 GB`, MoltenVK)** | `n=1` decode, `n=16` narrow GEMM, `Nanbeige4.3-3B` | `n=1` **`56.5-61.6 GB/s`** (`95.5%-104.2%` roof; `>100%` reflects L2/SLC residency), `n=16` `Q4_K` **`4.92x`**, `tg64` **`+22.6%`** to **`+25.0%`** | **`93.3%-98.3%`** of native Metal; beats Metal on `6/7` quants at `n=4` |

### 3. NVIDIA Turing, AMD RDNA2 (Steam Deck), and Intel UHD Gen9

All results below were measured on live GPUs with paired ON/OFF or 5-rep symmetric ABBA runs (`4096xNx14336` unless noted):

| GPU / Driver | Workload | Before / Stock | SandRunes | Gain / Notes |
| :--- | :--- | ---: | ---: | :--- |
| **NVIDIA RTX 2060 Max-Q** *(Turing, `247.12 GB/s` empirical roof)* | Evolved `cm1` `Q6_K` / `Q5_K` / `Q4_K` `n=512` | `5.63` / `6.53` / `9.66 TFLOPS` | **`9.25`** / **`11.38`** / **`11.86 TFLOPS`** | **`+64.4%`** / **`+74.3%`** / **`+22.8%`**, `0` spills |
| **NVIDIA RTX 2060 Max-Q** | Evolved `Q5_K` `n=1`, `Q4_K`/`Q5_K`/`Q8_0` `n=8` `MMVQ`, `Q1_0` `n=1` | `226.97 GB/s` (`Q5_K`), `190.10 us` (`Q1_0`) | **`243.92 GB/s`** (`Q5_K`), **`+88%` to `+221%`** (`n=8`), **`48.22 us`** (`Q1_0`, `2.44 TF`) | **`98.7%`** empirical roof on `Q5_K`, **`3.94x`** `Q1_0` |
| **NVIDIA RTX 2060 Max-Q** | Default fused `SWIGLU_{Q5_K,Q4_K}`, MoE `MUL_MAT_ID`, partial GQA FA | Unfused / stock `128x128` / `gqa_ratio=1` | `SWIGLU_Q5_K` **`+17.6%`**, `SWIGLU_Q4_K` **`+7.9%`**, MoE up to **`+95.6%`**, FA **`1.49x-3.24x`** | `116/116` `test-vk-fusion` PASS; `183/183` partial GQA PASS |
| **AMD Steam Deck (Van Gogh RDNA2)** *(Mesa `RADV`, `88.0 GB/s` LPDDR5 spec / `83.8-84.1 GB/s` empirical roof)* | Evolved `n=1` decode (`952a089` & `a378a90`) | Pre-Evolve RDNA2 | `q3_K` **`+12.2%`**, `q5_K` **`+10.0%`** (`81.1 GB/s`), `q2_K` **`+9.4%`**, `iq4_xs` **`+8.2%`** (`952a089`); `q4_0` `82.8 GB/s`, `f16` `82.6 GB/s` (`a378a90`) | **`8/10`** quants **`91.1%-93.7%`** of `88.0 GB/s` spec (**`95.4%-99.5%`** empirical roof), `0` VGPR spills |
| **AMD Steam Deck (Van Gogh RDNA2)** | `MMQ` `128x128` prefill (`a378a90`) & `q3_K` `BK_STEP=4` (`952a089`) | Stock RADV | `IQ4_NL` **`+79.9%`** (`2.51 TF`) & `F16` **`+26.2%`** (`a378a90`); `q3_K` **`+4.3%`** (`1.92 TF`, `952a089`) | `1,584/1,584` `test-backend-ops` PASS, `0` spills |
| **Intel UHD Gen9 (CML GT2)** *(Mesa `ANV` non-DP4A)* | Zero-spill `n=1..8` decode & default fused QKV/SwiGLU | Stock ANV (`450:682` `F16` spills) | `Q1_0` **`2.73x`**, `Q4_K` **`+48.7%`**, `Q5_K` **`+41.5%`**, `SWIGLU_IQ4_NL` **`+12.6%`**, `QKV_Q4_0` **`+11.9%`** | **`0:0`** GRF spills (`INTEL_DEBUG=cs`), `0 B` scratch |
| **Intel UHD Gen9 (CML GT2)** | Expert-aware MoE `MUL_MAT_ID` & partial GQA FA | Stock ANV tiles / `gqa_ratio=1` | MoE **`35/35`** wins up to **`+188.7%`** (`2.89x`); partial GQA FA **`1.19x-2.16x`** | **`0:0`** GRF spills on both default and FP32 FA paths |

*Note for NVIDIA and AMD builds: build with `glslc >= 1.3.280` (Vulkan 1.4 SDK) so `GL_EXT_integer_dot_product` (`int dot: 1`) compiles; `sandrune doctor` warns automatically if a build lacks integer dot product support.*

</details>

<details>
<summary><strong>Experiments that slowed things down</strong></summary>

## Honest Falsifications (What Didn't Work)

Recording rejected ideas saves other engineers from repeating dead ends. Every entry below was benchmarked on real silicon and reverted or gated off when the numbers failed to hold up:

| Idea Tested | Measured Result on Real Hardware | Decision |
| :--- | :--- | :--- |
| **`T-MAC` 4-bit LUT in TG SRAM** (`mul_mat_vec_q1_0_lut4.comp`) | Beat stock FP32 dequant by `2.27x`, **but lost `2.31x`** (`294.51` vs `127.72 us`) to Zero-`pcw` Popcount on Apple AGX (`bitCount()` is 1-cycle register-only vs TG-SRAM bank conflicts). | Kept opt-in (`GGML_VK_Q1_0_LUT4=1`); Popcount stays default. |
| **Upstream 4-warp `128x128` `l_warptile` (`WM=64, WN=64`) & `BF16` `mul_mat_l` on AGX `0x6f`** | Spilled AGX registers and dropped `q8_0` from `1.38 TFLOPS` to `772 GFLOPS`; `BF16` exploded to `255` GPRs / `241` spills. | Replaced by 16-warp `128x128 BK=64` (`WM=32, WN=32`, `79-89` GPRs, `0` spills), gated `i != GGML_TYPE_BF16`. |
| **`Q6_K_SB8` (`1,680 B`) on NVIDIA Turing `mul_mm` / `MMID`** | Hit L1/L2 locality degradation on RTX 2060 (`6.52` vs `9.55 TFLOPS` scalar; `9.11 TFLOPS -> 4.94 ms` `MMID`) despite strong wins on Honeykrisp and Intel UHD. | Gated OFF by default on NVIDIA (opt-in `GGML_VK_FORCE_Q6_K_SB8=1`). |
| **`Q4_K`/`Q5_K` `NUM_COLS >= 4` phased B-split on Honeykrisp** | Regressed `-27%` to `-50%` on M1 Pro (`622.66 -> 936.61 us` `n=4`, `1,232.16 -> 2,477.65 us` `n=8`) because `cast_y_f16` was already active and GPRs stayed flat while B fetches doubled. | Reverted cleanly. |
| **Intel Gen9 SIMD16 `nr=2` at `n >= 5` & `Br=8` scalar FlashAttention** | Exceeded Gen9's 128-GRF budget (`273:560` spills on `iq2_xs`, `345:775` on `iq3_s`, `17:80` / `268:598` on `Br=8` FA `H=128`/`256`). | Capped Gen9 non-DP4A to `nr=1` at `n >= 5` and `Br=4` (`0:0` GRF spills) for partial GQA FA. |
| **Fused 3-output `QKV` as default on NVIDIA Turing** | Hardware GPU timestamps showed standalone async 3-dispatch DP4A `rows=4` beating fused `QKV` on RTX 2060 (unlike fused `SWIGLU_{Q4_K,Q5_K,F16}`, which won `+2.6%` to `+17.6%`). | Enabled `SWIGLU` by default on Turing; kept `QKV` opt-in (`GGML_VK_FUSE_QKV_MMV=1`). |
| **Apple M4 KosmicKrisp `GDN` SLM prefill, `rms_subgroups`, and `Q3_K` `n=1` FP16-B** | Live M4 MacBook Air ABBA on `Qwen4-35B-A3B-GSQ-RCO` showed KosmicKrisp regressions on `GDN` (`-15.9%` `T=512`), `rms_subgroups` (`-36.9%`), and `Q3_K` `n=1` (`-31.4%`), while MoltenVK won strongly (`+311.8%` `GDN` `T=512`, `+27.2%` `rms_subgroups`). | Scoped `GDN` SLM and `rms_subgroups` strictly to MoltenVK on M4; trimmed KosmicKrisp regressions (PR #58). |
| **Honeykrisp `0x6f` FlashAttention probes (`kvsep`/`direct`, `FA_Q_IN_REGS=1`, `Br=32` double-Br)** | `kvsep` spilled `227` registers (`-32.5%` `pp512`); `Br=32` jumped from `143` to `203` GPRs (`-17.7%` to `-45.5%`); `FA_Q_IN_REGS=1` ran flat at `199` GPRs. | Reverted all three; kept standard `flash_attn_cm1`. |
| **8-column SLM panel reshape, 8-lane `Q6_K`, unhoisted `IQ4_XS`/`MXFP4`, `cache_a_row[4]` preload** | SLM reshape regressed `-0.8%` to `-1.6%` on AGX; 8-lane `Q6_K` regressed `-22.7%` (`210 B` unaligned blocks); unhoisted `IQ4_XS`/`MXFP4` regressed `-8%` to `-68%`; `cache_a_row[4]` dropped `2.54 -> 2.46 TFLOPS`. | Reverted cleanly; kept linear `buf_b_rm`, 16-lane `pack32` `Q6_K`, and hoisted LUTs. |
| **FP16 sign-select `Q1_0`, 70/30 CPU+GPU UMA split, 1-row streaming `mul_mm_q1_0_pc`, `rm_pc=8`** | FP16 sign-select lost `2.15x`; 70/30 split bottlenecked at `6.70 t/s` CPU straggler; 1-row streaming dropped `Bonsai-27B` `pp512` `50.52 -> 40.03 t/s` (`-20%`); `rm_pc=8` lost `-17.3%`. | Deleted/reverted; full GPU offload (`-ngl 999`) and outer-loop-`c` stay default. |
| **Honeykrisp heuristics (`tile_n_eff`, `prefer_f16_b`, `push_descriptor`) forced onto NVIDIA Turing** | Regressed RTX 2060 `MUL_MAT_ID` `q4_K` `n=512` (`4.33 -> 9.58 ms`), `n=128..256` (`3.76 -> 6.01 ms`), and `pp512` (`6.18 -> 6.51 ms`). | Kept strictly vendor-scoped; never apply Apple heuristics blindly across vendors. |
| **`VK_EXT_external_memory_host` in userspace Mesa Honeykrisp** | Blocked in Linux `drm/asahi` (no `DRM_IOCTL_ASAHI_GEM_USERPTR` or Rust `mmu_interval_notifier`). | Shipped userspace Zero-Bounce UMA (`posix_fadvise` + `--load-mode dio`) until kernel userptr lands. |

</details>

<details>
<summary><strong>SandRunes-Evolve search and verification</strong></summary>

## `SandRunes-Evolve`: Closed-Loop Evolutionary Kernel Optimizer

Hand-tuning Vulkan shaders for every combination of GPU architecture, quantization format, and batch size does not scale. **`SandRunes-Evolve`** (`tools/sandrune/evolve/`) automates that search as a closed-loop, hardware-verified pipeline that discovers faster memory layouts, tile geometries, and reduction strategies without touching shared backend code during exploration.

- **Constrained MAP-Elites + Island Evolution (`map_elites.py`, `gf2_layout.py`, `kernel_space.py`):** Searches discrete tile/warp/unroll genomes and `GF(2)` linear swizzle bit-matrices across occupancy, shared-memory, and layout niches, always scored against an equal-budget Random Search control.
- **Persistent ABBA/BAAB Harness, Cold-DRAM Pool & A/A Noise Calibration (`vk_runner.cpp`, `hardware_eval.py`):** Compiles candidate SPIR-V modules into a standalone C++17 Vulkan runner using pre-recorded `SIMULTANEOUS_USE_BIT` command buffers, cold-DRAM rotating weight pools (`--cold-pool-mib`), even/odd ABBA/BAAB alternation, quiet-`NaN` buffer poisoning, live `VK_KHR_pipeline_executable_properties` register/spill telemetry, and strict per-GPU VRAM/RAM guards (including `adb:<serial>` transport for Android).
- **5-Fold CV Ridge Surrogate & Formal Gates (`static_prefilter.py`, `unified_gate.py`, `verify_kill_gate.py`, `tools/sandrune/verify_spirv/`):** Filters candidates through exact shared-memory/bank-conflict models, a pure-Python 5-fold cross-validated `OnlineRidgeSurrogate` (with fail-closed analytical fallback), `spirv-val`, compiled-SPIR-V Z3 theorem checks, and an end-to-end `test-backend-ops` Kill Gate (`>= 5.0%` real gain, `0` spills, bit-exact parity).
- **True-Silicon Memory-Roof Calibrator (`tools/sandrune/bench_memory_roof.py`, `tools/sandrune/vk_roof_probe.cpp`):** Measures a GPU's actual empirical DRAM read/copy roof (contiguous `uvec4`/`uvec2` streams with single-dispatch FNV checksum validation) separately from nominal datasheet specs, preventing >100% roof artifacts.
- **Native CPU Evolve & Idempotent Patch Export (`baremetal_cpu_eval.py`, `export_patch.py`):** Evolves freestanding bare-metal `Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` CPU micro-kernels (`AVX2+FMA` / `NEON` / scalar) and exports per-architecture, strictly gated C++/GLSL patches idempotently into `ggml-vulkan`.

See [tools/sandrune/evolve/README.md](tools/sandrune/evolve/README.md) for CLI commands, Kill-Gate receipts, and search invariants.

</details>

<details>
<summary><strong>Platforms, drivers and build targets</strong></summary>

## Multi-Platform & Bare-Metal Support

SandRunes ships native build paths, runtime safety guards, and CI workflows across desktop, mobile, and OS-less environments while keeping vendor-specific tuning isolated behind explicit device predicates and opt-out environment variables.

| Platform | Runtime / Backend | Packaging, Guardrails & Key Paths |
| :--- | :--- | :--- |
| **Linux (`x86-64` & Asahi/Omarchy `ARM64`)** | Vulkan 1.3/1.4 (`Honeykrisp` + optional `0x6f`, `NVIDIA`, `RADV`, `ANV`) | Zero-Bounce UMA (`posix_fadvise` + `--load-mode dio`), `sandrune` / `sandrunes` CLI, Silica Reticle `sandrune-tui` + opt-in `sandrune ui` GUI, Waybar/Hyprland configs, per-unit `systemd --user` cgroup caps, Arch [`PKGBUILD`](tools/sandrune/omarchy/PKGBUILD) |
| **macOS (Apple Silicon `M1`-`M4`)** | `Metal`, `MoltenVK`, and `KosmicKrisp` Vulkan | Per-chip M1/M4 tile & decode tuning (`ggml_vk_is_apple_m4`), Darwin `sysctl`/`vm_stat` telemetry in `sandrune`, `GGML_VK_ENABLE_M4_TUNING` opt-in guard |
| **Windows (`x86-64`)** | Vulkan 1.3/1.4 (`NVIDIA`, `AMD`, `Intel`) | UTF-8 Win32 `VkPipelineCache`, Win32 memory-mapped Engram loader, `vk_runner`/`vk_roof_probe` MSVC support, CP1252-safe `sandrune-tui --once`, [`sandrune-windows.yml`](.github/workflows/sandrune-windows.yml) |
| **Android (`arm64-v8a`, API 28+)** | Android NDK Vulkan 1.3/1.4 | RAII C++17 JNI bridge with RFC 3629 UTF-16 safety & `/proc/meminfo` headroom guard, Kotlin `SandruneEngine` + Silica Reticle Jetpack Compose GUI, Gradle AAR, `adb` Evolve transport ([`mobile/android/`](mobile/android/build_android.sh), [`sandrune-android.yml`](.github/workflows/sandrune-android.yml)) |
| **iOS & iPadOS (`arm64`, iOS 16+)** | `ggml-metal` XCFramework + SwiftPM | Actor-isolated async Swift 5.9+ `SandruneEngine` + Silica Reticle SwiftUI GUI, live Jetsam guard (`os_proc_available_memory` + `recommendedMaxWorkingSetSize`), deterministic [`build_xcframework.sh`](mobile/ios/build_xcframework.sh), [`sandrune-ios.yml`](.github/workflows/sandrune-ios.yml) |
| **OS-Less Bare-Metal UEFI (`x86-64` & `ARM64` SMP)** | Freestanding `BOOTX64.EFI` & `BOOTAA64.EFI` (zero OS/libc) | `ExitBootServices` handoff, strict W^X private page tables, LAPIC (`x86-64`) & PSCI `EL1`/`EL2` (`ARM64`) SMP, `AVX2+FMA`/`NEON` `F32`/`F16`/`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`, PCIe ECAM + AMD RDNA2 PM4/MQD compute staging, Steam Deck USB boot target ([`baremetal/README.md`](baremetal/README.md), [`STEAMDECK-BAREMETAL.md`](baremetal/docs/STEAMDECK-BAREMETAL.md)) |

</details>

<details>
<summary><strong>Architecture diagram</strong></summary>

## Architecture

SandRunes layers a cross-platform control plane and an evolutionary verification loop on top of a vendor-aware `ggml-vulkan` engine and optional bare-metal UEFI runtime:

```text
+---------------------------------------------------------------------------------+
|  Control Plane, Mobile SDKs & CI                                                |
|  sandrune / sandrunes CLI (doctor|models|advise|bench|prof|serve|baremetal)     |
|  sandrune-tui (curses) | llama-server (HTTP/SSE/VLM) | Android AAR | iOS Swift  |
+-------------------+---------------------------------------------+---------------+
                    |                                             |
                    v                                             v
+---------------------------------------------+  +--------------------------------+
|  SandRunes-Evolve (tools/sandrune/evolve/)  |  |  Zero-Bounce UMA & Loaders     |
|  - MAP-Elites + GF(2) layout search         |  |  - O_DIRECT + posix_fadvise    |
|  - 5-fold CV Ridge surrogate + spirv-val    |  |    (0 / 67,117 cached pages)   |
|  - vk_runner persistent ABBA/BAAB + Z3      |  |  - Multi-view GGUF + QSA 1M    |
|  - vk_roof_probe empirical DRAM roof        |  |  - Shared target/draft MTP     |
|  - Idempotent per-device patch export       |  |  - Zero-copy draft prompt view |
+-------------------+-------------------------+  +----------------+---------------+
                    |                                             |
                    +----------------------+----------------------+
                                           |
                                           v
+---------------------------------------------------------------------------------+
|  SandRunes GGML Vulkan Engine (ggml/src/ggml-vulkan/)                           |
|  - 185 model architectures, 29 GGUF types, lossless SB8/SB16/SB2 SoA repacks    |
|  - Q1_0 Zero-pcw Bit-Plane Popcount + SB8 (144 B) + native mul_mm               |
|  - FP32-safe fused QKV/SwiGLU decode, RMS/SSM/GDN fusions, partial GQA FA       |
|  - Per-vendor dispatch: Apple AGX (Linux 0x6f / macOS MVK+KK), NVIDIA Turing+   |
|    DP4A+cm1, AMD RDNA2 RADV MMQ/MMVQ, Intel UHD Gen9 ANV zero-spill SIMD8/16    |
|  - Self-healing atomic VkPipelineCache (.tmp + rename) & SANDRUNE_PROF=1        |
+--------------------+------------------------------------+-----------------------+
                     |                                    |
                     v                                    v
+---------------------------------------------+  +--------------------------------+
|  GPU Drivers & Optional Mesa 0x6f ICD       |  |  Optional Bare-Metal UEFI Mode |
|  - Linux Mesa Honeykrisp (+ separate-prefix |  |  (baremetal/)                  |
|    Mesa 27.0-dev HK_ENABLE_COOPMAT=1)       |  |  - BOOTX64.EFI (AVX2+FMA SMP)  |
|  - macOS MoltenVK / KosmicKrisp / Metal     |  |  - BOOTAA64.EFI (NEON PSCI)    |
|  - NVIDIA / AMD RADV / Intel ANV / Android  |  |  - Strict W^X, zero OS kernel  |
+---------------------------------------------+  +--------------------------------+
```

</details>

<details>
<summary><strong>GGUF types, model support and runtime options</strong></summary>

## Supported Quantizations & Runtime Extensions

### 29 Tested GGUF Data Types (`test-backend-ops` `MUL_MAT`)

| Family | Tested GGUF Types |
| :--- | :--- |
| **Floating Point** | `F32`, `F16`, `BF16`, `F8_E4M3` |
| **1-Bit & Ternary** | `Q1_0` (SB8 + Zero-`pcw` Popcount + native `mul_mm`), `TQ1_0`, `TQ2_0` (BitNet b1.58) |
| **Microscaling FP4** | `MXFP4` (`MXFP4_SB16` `272 B` SoA), `NVFP4` |
| **K-Quants** | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` (`Q6_K_SB8`) |
| **I-Quants** | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL` (`IQ4_NL_SB8`), `IQ4_XS` (`IQ4_XS_SB2`, `1/16` prescale) |
| **Legacy & Integer** | `Q2_0`, `Q4_0` (`Q4_0_SB8`), `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` (`Q8_0_SB8`) |

### Runtime Extensions & Model Capabilities (`185` Architectures in `src/llama-arch.h`)

| Capability | CLI / Env Flag | What It Does |
| :--- | :--- | :--- |
| **Multi-GPU Device Selection** | `sandrune doctor\|advise\|bench\|prof\|serve --device auto\|Vulkan0\|Vulkan1\|MTL0` | Selects a target GPU (default `auto` prefers Apple Silicon or discrete GPUs over iGPUs) with live VRAM/GTT pre-flight checks. |
| **Long-Context QSA, GDN & MTP** | `SANDRUNE_QSA_INDEX_TYPE`, `SANDRUNE_MTP_CELLS`, `SANDRUNE_MTP_SHARE_EMBD` | Native Vulkan `top_k_rows` QSA row-list attention, fused `SSM_CONV_STATE` and `GATED_DELTA_NET` prologues, portable chunk-16 coopmat GDN prefill, and shared target/draft compute buffers. |
| **MoE Width & Layer `k(l)` Scaling** | `--moe-k <k>` / `--moe-k-schedule <k0,k1,...>` (`MINICPM5_LAYER_K_SCHEDULE`) | Adjusts uniform or per-layer active experts at runtime with zero retraining and zero extra RAM. |
| **Optional Looped Depth Loader (`.kloop`)** | `--loop <file.kloop> --loop-passes <T> --loop-repulsion-beta <B>` | Optional runtime adapter loader (`LFM2_LOOP_*` / `MINICPM5_LOOP_*`) supporting recurrent passes with sparse-loop difficulty control and zero extra VRAM weight copies. |
| **Optional CPU Engram Loader (`.keng`)** | `--engram <file.keng>` (`KYANITE_ENGRAM_PATH`) | Optional CPU-resident Q8 lookup table loader served from host RAM/L2 with zero GPU VRAM overhead (POSIX & Win32 mmap). |
| **Multimodal VLM, Audio & Embeddings** | `--mmproj <mmproj.gguf>` (`llama-mtmd-cli` / `llama-server`) | Vision, omni, TTS, hybrid SSM/GDN, and OpenAI `/v1/embeddings` across 185 architectures. |
| **Drop-In `libggml-vulkan.so`** | `sandrune preload [--coopmat] -- <cmd>` | Prepends SandRunes' `libggml-vulkan.so` via `LD_LIBRARY_PATH`/`LD_PRELOAD` for dynamically linked GGML apps (`whisper.cpp`, `stable-diffusion.cpp`). Packaging convenience only, not a sandbox. |

</details>

<details>
<summary><strong>Full build, CLI, terminal dashboard and Linux services</strong></summary>

## Additional setup

### 1. Build all targets on Linux or macOS

The Vulkan build uses SPIR-V headers, `vulkan-headers`, `vulkan-icd-loader`, `glslc` (from `shaderc`), and a Vulkan driver (`vulkan-asahi` on Apple Silicon Linux, `MoltenVK`/`KosmicKrisp` on macOS, `vulkan-radeon` on AMD, `vulkan-intel` on Intel, or the NVIDIA Vulkan driver).

```bash
git clone https://github.com/KyaniteLabs/SandRunes.git
cd SandRunes

cmake -B build-sandrune \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DBUILD_SHARED_LIBS=ON

cmake --build build-sandrune --parallel 3
```

For mobile and bare-metal targets, use the dedicated builders:
- **Android NDK (`arm64-v8a`):** `./mobile/android/build_android.sh --ndk "$ANDROID_NDK_HOME"`
- **iOS/iPadOS (`XCFramework`):** `./mobile/ios/build_xcframework.sh`
- **Bare-Metal UEFI (`x86-64` / `ARM64` / Steam Deck):** `python3 tools/sandrune/sandrune baremetal build --arch x86_64 --out build-baremetal` (see [baremetal/README.md](baremetal/README.md))

### 2. Install the `sandrune` / `sandrunes` CLI & TUI

```bash
mkdir -p ~/.local/bin
ln -sf "$PWD/tools/sandrune/sandrune" ~/.local/bin/sandrune
ln -sf "$PWD/tools/sandrune/sandrunes" ~/.local/bin/sandrunes
ln -sf "$PWD/tools/sandrune/sandrune-tui" ~/.local/bin/sandrune-tui
ln -sf "$PWD/tools/sandrune/sandrunes-tui" ~/.local/bin/sandrunes-tui
export SANDRUNE_BIN_DIR="$PWD/build-sandrune/bin"
```

### 3. Hardware Doctor, Roof Probe, Benchmark & Profile

```bash
sandrune doctor
sandrune doctor --coopmat
python3 tools/sandrune/bench_memory_roof.py --device 0
sandrune models ~/models
sandrune advise ~/models/Bonsai-27B-Q1_0.gguf
sandrune bench --compare-stock ~/models/Bonsai-27B-Q1_0.gguf
sandrune prof --coopmat --filter mul_mat ~/models/LFM3-Omni-2B-Q4_K_M.gguf
sandrune-tui
```

### 4. Serve with Per-Unit Cgroup Limits & Omarchy Waybar HUD (Linux)

`sandrune serve` writes a user systemd unit (`~/.config/systemd/user/sandrune-<alias>.service`) with `--load-mode dio`, automatic `AC` vs `Battery` profiles, and per-unit cgroup limits (`MemoryHigh`/`MemoryMax`/`MemorySwapMax=256M`, `OOMScoreAdjust=500`) to bound a single server's RAM.

> **Security & OOM boundary notes:** Per-unit cgroup limits do **not** prevent combined UMA exhaustion if co-resident apps or multiple `sandrune-*` services exceed system RAM together. Generated user units do not enable systemd sandboxing directives (`NoNewPrivileges`, `ProtectSystem`, `PrivateTmp`), and `llama-server` serves **unauthenticated HTTP without TLS**: keep `--host 127.0.0.1` (default) unless placed behind an authenticated TLS reverse proxy or firewall.

```bash
sandrune serve ~/models/LFM3-Omni-2B-Q4_K_M.gguf --alias lfm3 --port 8080 --ctx 16384 --kv-type q8_0 --coopmat --dry-run
sandrune serve ~/models/LFM3-Omni-2B-Q4_K_M.gguf --alias lfm3 --port 8080 --coopmat --start
```

Add the zero-daemon Waybar module to `~/.config/waybar/config.jsonc` (drop-in configs live in `tools/sandrune/omarchy/` and presets in `tools/sandrune/recipes/`):

```jsonc
"custom/sandrune": {
  "exec": "sandrune waybar",
  "return-type": "json",
  "interval": 3,
  "on-click": "xdg-terminal-exec --app-id=sandrune-tui --title=SandRunes -e sandrune-tui"
}
```

</details>

<details>
<summary><strong>Optional Honeykrisp driver for Apple Silicon Linux</strong></summary>

## Mesa Honeykrisp AGX `0x6f` Separate-Prefix ICD (Apple Silicon Linux)

SandRunes' `VK_KHR_cooperative_matrix` patch ([docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch](docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch), `13` files, `+543/-5` LOC against Mesa `27.0-dev` `main`) runs in userspace with zero kernel/DRM changes and installs into a separate user prefix via `VK_DRIVER_FILES` without modifying `/usr` (packaging separation only, not a security sandbox).

Prior community work by **`netlinux-ai`**, **`@JoshuaSWarren`**, and **`omacom/mesa`** demonstrated `VK_KHR_cooperative_matrix` on Honeykrisp before us. SandRunes' 13-file RFC patch stays minimal and opt-in for easy auditing and rebasing:

- **Opt-in separate-prefix ICD (`HK_ENABLE_COOPMAT=1`):** Leaves system `/usr` Mesa (`Mesa 26.3.1`) and Wayland compositors completely untouched.
- **Native `8x8x8` + NIR-tiled `16x16x16` (`2x2x2 = 8` native `0x6f` ops/subgroup):** Targets `llama.cpp` `coopmat1` (`F16xF16+F16->F16` and `F16xF16+F32->F32`; `F32xF32+F32->F32` hardware semantics remain unverified against silicon).
- **Explicit `agx_register_allocate.c` early-kill non-overlap guard:** Keeps AGX `0x6f` destination `D` disjoint from last-used inputs `A`/`B` while preserving in-place `D == C` accumulation.

```bash
git clone --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git ~/src/mesa-coopmat
cd ~/src/mesa-coopmat
git apply /path/to/SandRunes/docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch

meson setup build-hk -Dplatforms=wayland -Dgallium-drivers= -Dvulkan-drivers=asahi \
  -Dbuildtype=release --prefix="$HOME/.local/opt/mesa-hk-coopmat"
ninja -C build-hk -j 4 && ninja -C build-hk install

export SANDRUNE_COOPMAT_ICD="$HOME/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json"
sandrune doctor --coopmat
```

See [docs/sandrune/MESA-HONEYKRISP-COOPMAT-RFC.md](docs/sandrune/MESA-HONEYKRISP-COOPMAT-RFC.md) for the `0x6f` 64-bit encoding, 32-lane mapping, and register-allocator invariants.

</details>

<details>
<summary><strong>Hardware checks, formal verification and limitations</strong></summary>

## Verification & Honest Scope

Each verification check states both what it proves and what remains outside its scope.

### 1. Exhaustive Backend Operator & Parity Sweeps

Full `test-backend-ops` runs verify operator correctness across 29 GGUF quant types on live GPUs. This is **not** the Khronos Vulkan CTS (`dEQP-VK.compute.cooperative_matrix.*`), which remains open before an upstream Mesa MR.

| Verification Surface | Passed / Total | Scope |
| :--- | ---: | :--- |
| **Apple M1 Pro (`Mesa 26.3.1` & `0x6f` `Mesa 27.0-dev`)** | **`25,721 / 25,721` x2** | Full all-op `test-backend-ops` sweep across all 29 GGUF types + WikiText-2 KLD vs CPU NEON (`96.4%-97.2%` same top-p on `LFM3-Omni-2B`) |
| **Apple M1 & M4 macOS (`MoltenVK` & `KosmicKrisp`)** | **`20,950 / 20,950`** (M1) / **`8,456 / 8,456`** (`2,913` `MUL_MAT` + `1,315` `MUL_MAT_ID` x2 drivers, `1f8fa00`) + **`1,004 / 1,004`** targeted (M4, [PR #58 receipt](docs/sandrune/receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md)) | Full matrix parity across both macOS Vulkan drivers + live `test-vk-fusion` |
| **NVIDIA RTX 2060 Max-Q (`Vulkan1`, Turing)** | **`1,281 / 1,281`** Evolve Kill Gate + **`116 / 116`** `test-vk-fusion` + **`183 / 183`** partial GQA | Zero-spill `cm1`/`MMVQ`/fused/GQA parity + `x=40,000` DP4A zero-NaN regression tests |
| **AMD Steam Deck (`RADV`) & Intel UHD Gen9 (`ANV`)** | **`1,584 / 1,584`** (RADV) / **`2,848 / 2,848`** FA + **`116 / 116`** fusion (ANV) | `0` VGPR spills (RADV), `0:0` GRF spills (ANV), `10/10` exact `F16xF32` extreme precision (`B=2^-26`, `B=131072`) |
| **Bare-Metal UEFI (`x86-64` OVMF & `ARM64` AAVMF `EL1`/`EL2`)** | **`0.000e+00` NMSE** (`1` vs `4` cores) | QEMU boot, strict W^X page-table verification, `stories260K.gguf` + `Q8_0`/`Q4_K`/`Q6_K` reference logit parity |

### 2. Formal Verification, SPIR-V Proofs & Property-Testing (`14 / 14` + `10` Standalone Verifiers)

```bash
python3 tools/sandrune/preflight_check.py
```

`tools/sandrune/preflight_check.py` runs `tools/sandrune/verify_formal.py` (`14 / 14` checks) plus **10 additional standalone Z3/SymPy/Hypothesis verifier scripts**, alongside `pyflakes`, `PKGBUILD` syntax, dash hygiene, doc sync, and strict ASCII checks (`21 / 21` preflight checks total):

- **Core `verify_formal.py` (`14 / 14` checks):** 10 Z3 SMT models (`0x6f` 32-lane bijection, `0x6f` 64-bit encoder, `Q1_0` two's-complement popcount identity, `agx_ra` non-overlap guard, per-unit cgroup bounds, zero-`i2f` FP16 bit-cast identities, `COOPMAT_STAGE_ALIAS_BUF_A` OOB-impossibility, `COOPMAT_B_ROW_MAJOR` bounds, `Q1_0_SB8` bit-unpacking & `B4`/`B6`/`B8` zero-bias, and `IQ4_XS` `1/16` FP16 prescale safe to `|b|=2,063` & exact at `2^-19` + DP4A `uvec4 packed128` bijection), 1 explicit-state BFS `VkPipelineCache` model check (`55` states / `90` interleavings, `0` torn reads), 2 SymPy analytical checks (`144n mod 16 == 0` SB8 alignment, Higham FP32 bound `1.53e-5`), and `2,500` Hypothesis CLI fuzz cases directly exercising production `tools/sandrune/sandrune`.
- **10 Standalone Verifiers in `preflight_check.py`:** [`verify_fwht_kq.py`](tools/sandrune/verify_fwht_kq.py), [`verify_q4_0_sb8.py`](tools/sandrune/verify_q4_0_sb8.py), [`verify_q5_0_fp16.py`](tools/sandrune/verify_q5_0_fp16.py), [`verify_iq3_dp4a.py`](tools/sandrune/verify_iq3_dp4a.py), [`verify_mxfp4_sb16.py`](tools/sandrune/verify_mxfp4_sb16.py), [`verify_batch3.py`](tools/sandrune/verify_batch3.py), [`verify_gdn_chunk16.py`](tools/sandrune/verify_gdn_chunk16.py), [`verify_agx_pipeline.py`](tools/sandrune/verify_agx_pipeline.py), [`verify_vk_fusion.py`](tools/sandrune/verify_vk_fusion.py), and [`verify_qwen4_1m_wins.py`](tools/sandrune/verify_qwen4_1m_wins.py).
- **Compiled-SPIR-V Verifier (`tools/sandrune/verify_spirv/`):** Lifts compiled SPIR-V binaries into Z3 SMT with a compositional DAG proof cache and negative mutation tests.
- **Scope transparency:** Checks 1 to 13 of `verify_formal.py` verify Python mathematical/protocol models rather than C++ compiler code or silicon gates; Check 14 fuzzes production `tools/sandrune/sandrune`, and `tools/sandrune/verify_spirv/` plus the AST/preprocessor checks in the standalone verifiers inspect live shader/C++ artifacts directly.

</details>

<details>
<summary><strong>Frequently asked questions</strong></summary>

## FAQ

**Does SandRunes require modifying system Mesa or the Linux kernel?**
No. SandRunes' `ggml-vulkan` engine runs on stock Mesa (`Honeykrisp`, `RADV`, `ANV`), `MoltenVK`, `KosmicKrisp`, and the NVIDIA Vulkan driver. On Apple Silicon Linux, enabling optional AGX `0x6f` matrix cores (`--coopmat`) uses a separate user prefix via `VK_DRIVER_FILES` and `HK_ENABLE_COOPMAT=1` without touching `/usr`.

**Why does Zero-Bounce UMA matter on 15 to 16 GiB Apple Silicon Macs under Linux?**
Without `VK_EXT_external_memory_host`, loading a 9 to 11 GiB GGUF via `mmap` or `read()` populates both the Linux page cache and Vulkan GEM buffers, doubling RAM pressure until zram thrashes or OOM kills the process. Calling `posix_fadvise(POSIX_FADV_DONTNEED)` across both `mmap` and `read()` alongside `--load-mode dio` leaves `0 / 67,117` duplicate pages in page cache.

**When should I change `GGML_VK_Q1_0_BITS` from `8` to `6` or `4`?**
`B=8` (default) uses all 8 signed activation bit-planes (the integer bit-plane popcount identity is Z3-proven exact; float scaling in GLSL remains FP32) and runs `5.22x` faster than stock (`127.72 us`). `B=6` (`5.54x`) and `B=4` (`5.75x`, `1.01 TFLOPS` shared / `1.44 TFLOPS` dedicated) trade activation bit precision for additional matvec throughput: measure perplexity or KL-divergence on your model before lowering `B`.

**Where should contributors and AI coding agents start?**
Read [AGENTS.md](AGENTS.md) for hardware invariants, environment variables, and verification gates, [docs/sandrune/INDEX.md](docs/sandrune/INDEX.md) for the engineering docs hub, or [llms.txt](llms.txt) for a single-hop map of the repository.

</details>

## Credits and AI disclosure

SandRunes builds on work by the following projects and contributors.

- **[dougallj/applegpu](https://github.com/dougallj/applegpu):** Reverse-engineered Apple AGX ISA documentation (`0x6f` `simdgroup_matrix` encoding and lane layout).
- **[netlinux-ai](https://github.com/netlinux-ai), [@JoshuaSWarren](https://x.com/JoshuaSWarren), and [omacom/mesa](https://github.com/omacom/mesa):** Prior community work bringing `VK_KHR_cooperative_matrix` to Mesa Honeykrisp on Apple Silicon Linux.
- **[Asahi Linux](https://asahilinux.org/) & [Mesa](https://gitlab.freedesktop.org/mesa/mesa):** Alyssa Rosenzweig, Faith Ekstrand, Asahi Lina, Hector Martin, and Mesa contributors for Honeykrisp, KosmicKrisp, RADV, and ANV.
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp):** Core GGML tensor library, `ggml-vulkan` / `ggml-metal` backends, `llama-server`, and `llama-bench` (MIT License).
- **[PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) & [prism-ml/Bonsai-27B-gguf](https://huggingface.co/prism-ml/Bonsai-27B-gguf):** `Q1_0` 1-bit quantization format, upstream base tree, and the Bonsai-27B 1-bit model.

**AI-Assisted Development & Upstream Policy:**
- **Transparent AI disclosure:** AI coding agents assisted with shader/code drafting, auditing, and documentation under human engineering direction, line-by-line review, and live multi-vendor hardware verification.
- **Upstream contribution discipline:** Any patch submitted to upstream `ggml-org/llama.cpp` or `gitlab.freedesktop.org/mesa/mesa` will be narrow, human-reviewed to each project's AI-disclosure and style rules, and gated on full `test-backend-ops` or `dEQP-VK.compute.cooperative_matrix.*` CTS verification.
