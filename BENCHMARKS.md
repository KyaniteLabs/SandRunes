# SandRunes Benchmarks (Mid-December 2026)

**Real speeds for models people actually run, across five machines (six GPU targets).** Every row below comes from live hardware runs with `llama-bench -ngl 99 -fa 1 -r 3` (`-lm dio` on Linux UMA / RADV) unless a footnote explicitly marks a historical `v0.7.0` receipt. Every model family also ships with its official manufacturer sampling profile verified from the upstream model card and checked with a live generation smoke test.

- **Commit:** `e3b5c8f` (`main`, post-`v0.7.0`; `v0.7.0` receipts noted explicitly where cited)
- **Models tested:** `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Gemma4-E4B-it`, `Qwen3.5-9B`, `Qwen3.5-4B`, `Qwopus3.5-4B-Coder-MTP`, `Bonsai-27B-Q1_0`, and `LFM3-1.7B`
- **Reproduce or add your machine:** [`tools/sandrune/bench_matrix.py`](tools/sandrune/bench_matrix.py) and `sandrune bench`

---

## Headline Matrix Across All 6 GPU Targets (5 Machines)

| Machine (RAM / Driver) | Real-World Model | Size | KV / Depth | Prompt (`pp512`) | Generation (`tg64`) | Notes |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- |
| **Apple M4 MBA** (24 GB, macOS, Metal) | `Qwen4-35B-A3B-GSQ-RCO IQ3_XXS` | 34.74 GiB* | `f16` / `d=0` | **185.06 t/s** | **14.98 t/s** | Metal leads `d=0` (MVK `84.74 / 12.10 t/s`) |
| **Apple M4 MBA** (24 GB, macOS, **MoltenVK**) | `Qwen4-35B-A3B-GSQ-RCO IQ3_XXS` | 34.74 GiB* | `iq4_nl` / `d=4096` | **98.50 t/s** | **13.56 t/s** | **2.03x `pp512`, +35.0% `tg64`** vs Metal @ `iq4_nl d=4096` (`48.60 / 10.04 t/s`) |
| **Apple M1 Pro** (16 GB, Asahi Linux, `0x6f`) | `Qwopus3.5-4B-Coder-MTP Q4_K_M` | 2.58 GiB | `f16` / `d=0` | **334.52 t/s** | **26.97 t/s** | **2.19x `pp512`** vs stock Mesa (`153.05 t/s`) |
| **Apple M1 Pro** (16 GB, Asahi Linux, `0x6f`) | `LFM3-1.7B Q4_K_M` | 1.02 GiB | `f16` / `d=0` | **957.39 t/s** | **58.61 t/s** | **2.29x `pp512`** vs stock Mesa (`417.42 t/s`) |
| **Steam Deck** (16 GB, Arch/SteamOS `RADV`) | **`Qwen4-35B-A3B IQ2_XXS-192E`** | **10.27 GiB** | `f16` / `d=0` | **157.68 t/s** | **21.31 t/s** | **35B MoE 100% on GPU in 16 GB RAM** |
| **Steam Deck** (16 GB, Arch/SteamOS `RADV`) | `MiniCPM5-15B-A2.5B IQ4_XS` | 8.03 GiB | `f16` / `d=0` | **286.27 t/s** | **33.77 t/s** | Fast daily-driver MoE on handheld |
| **Apple M1 Mini** (8 GB, macOS, MTL / MVK / KK) | `Qwen3.5-4B Q4_K_M` | 2.55 GiB | `f16` / `d=0` | **212.72** / 142.97 / 118.24 t/s | **19.19** / 12.65 / 15.96 t/s | KK beats MVK by **+26.2% `tg64`** |
| **Intel UHD Gen9** (Dell XPS 17, Mesa `ANV`) | `LFM3-1.7B Q4_K_M` | 1.02 GiB | `f16` / `d=0` | **37.45 t/s** | **10.79 t/s** | `0:0` GRF spills (non-DP4A iGPU) |
| **NVIDIA RTX 2060 Max-Q** (Dell XPS 17, 6 GB) | `Q5_K` `n=512` `cm1` / `n=1` decode* | kernel* | N/A | **11.38 TFLOPS** | **243.92 GB/s** | `v0.7.0` receipt (`98.7%` DRAM roof, `0` spills) |

*\*Notes: `Qwen4-35B-A3B-GSQ-RCO` is a two-shard GSQ-RCO build (distinct from the standalone `unsloth/Qwen4-35B-A3B-GGUF` catalog weights) where shard 2 (`20.27 GiB`) holds CPU-mmap Engram tables while active weights stay in 24 GB UMA. Intel UHD Gen9 and NVIDIA RTX 2060 Max-Q are dual GPUs in the same Dell XPS 17; the RTX 2060 Max-Q row cites our verified `v0.7.0` kernel receipts because that GPU hosts an active 5.4 GiB production container we intentionally left running.*

---

## Running `Qwen4-35B-A3B` on 16 GB Hardware

Most people assume a 35B parameter model requires 24 GB or 32 GB of RAM. Because `Qwen4-35B-A3B` activates only 3B parameters per token, the 192-expert `IQ2_XXS` quant (`Jakevin/Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF`, two shards, **10.27 GiB total**) fits **100% on GPU** inside a standard 16 GB machine with headroom for 4K+ context.

### Live Steam Deck 16 GB Proof (`e3b5c8f`, Mesa `RADV`, `-ngl 99 -fa 1 -lm dio`)

| Config | KV Cache | Depth | `pp512` (t/s) | `tg64` (t/s) | Live Generation Smoke (Official Qwen4 Sampling) |
| :--- | :---: | ---: | ---: | ---: | :--- |
| Short prompt | `f16` | `0` | **157.68 +/- 0.76** | **21.31 +/- 0.27** | PASS (`20.6 t/s`, clean Python `is_prime(n)`) |
| 4K context | `iq4_nl` | `4096` | **124.23 +/- 1.53** | **18.78 +/- 0.14** | 4K-context quantized KV stays above 18.7 t/s |

### Exact Command (With Official Qwen4 Thinking Sampling)

```bash
# Download both shards (10.27 GiB total) from Jakevin/Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF
sandrune serve ~/models/Qwen4-35B-A3B-12GB-IQ2XXS-192E-00001-of-00002.gguf \
  --ctx 8192 --kv-type iq4_nl --sampling auto

# Or run llama-cli directly with official Qwen4 Thinking parameters (explicit --min-p 0):
./build-sandrune/bin/llama-cli \
  -m ~/models/Qwen4-35B-A3B-12GB-IQ2XXS-192E-00001-of-00002.gguf \
  -ngl 99 -fa 1 -c 8192 -ctk iq4_nl -ctv iq4_nl \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --presence-penalty 0.0 --repeat-penalty 1.0 --reasoning on
```

---

## Apple M4 MacBook Air (24 GB): Metal vs MoltenVK vs KosmicKrisp

**Hardware:** Apple M4 (24 GB LPDDR5X, 120 GB/s), macOS 26.7.3, Vulkan SDK `1.4.363.1`, MoltenVK `1.4.2`, KosmicKrisp `26.2.99`, commit `e3b5c8f`, `-ngl 99 -fa 1 -r 3`.

At depth 0 (`f16` KV), native Metal leads prompt processing (with high run-to-run thermal/paging variance on the 35 GiB split-shard GSQ-RCO model; MoltenVK is `0.46x` Metal at `d=0`). **At 4K context with `iq4_nl` quantized KV, SandRunes MoltenVK beats native Metal by 1.99x to 2.03x on prefill and +35.0% to +48.4% on decode.**

| Model (`Qwen4-35B-A3B-GSQ-RCO`) | KV / Depth | Backend | `pp512` (t/s) | `tg64` (t/s) | vs Metal (same KV / depth) |
| :--- | :---: | :--- | ---: | ---: | :--- |
| **`IQ3_XXS`** (34.74 GiB*) | `f16` / `d=0` | Metal | **185.06 +/- 89.56** | **14.98 +/- 3.88** | baseline |
| **`IQ3_XXS`** (34.74 GiB*) | `f16` / `d=0` | MoltenVK | 84.74 +/- 26.59 | 12.10 +/- 0.24 | 0.46x pp / 0.81x tg |
| **`IQ3_XXS`** (34.74 GiB*) | `f16` / `d=0` | KosmicKrisp | 100.13 +/- 15.68 | 10.59 +/- 0.96 | 0.54x pp / 0.71x tg |
| **`IQ3_XXS`** (34.74 GiB*) | `iq4_nl` / `d=4096` | Metal | 48.60 +/- 0.23 | 10.04 +/- 0.21 | baseline |
| **`IQ3_XXS`** (34.74 GiB*) | `iq4_nl` / `d=4096` | **MoltenVK** | **98.50 +/- 7.62** | **13.56 +/- 1.07** | **2.03x pp / +35.0% tg** |
| **`IQ3_XXS`** (34.74 GiB*) | `iq4_nl` / `d=4096` | KosmicKrisp | 5.88 +/- 0.22 | 6.66 +/- 0.16 | quantized FA bottleneck |
| **`Q3_K`** (35.74 GiB*) | `f16` / `d=0` | Metal | **168.29 +/- 65.27** | 11.82 +/- 2.00 | baseline |
| **`Q3_K`** (35.74 GiB*) | `f16` / `d=0` | MoltenVK | 76.80 +/- 3.85 | 11.47 +/- 0.64 | 0.46x pp / 0.97x tg |
| **`Q3_K`** (35.74 GiB*) | `f16` / `d=0` | KosmicKrisp | 91.83 +/- 14.28 | **12.01 +/- 1.35** | 0.55x pp / **+1.6% tg** |
| **`Q3_K`** (35.74 GiB*) | `iq4_nl` / `d=4096` | Metal | 39.46 +/- 2.25 | 7.99 +/- 0.20 | baseline |
| **`Q3_K`** (35.74 GiB*) | `iq4_nl` / `d=4096` | **MoltenVK** | **78.62 +/- 11.81** | **11.86 +/- 0.89** | **1.99x pp / +48.4% tg** |
| **`Q3_K`** (35.74 GiB*) | `iq4_nl` / `d=4096` | KosmicKrisp | 5.55 +/- 0.05 | 8.36 +/- 0.87 | quantized FA bottleneck |

*Honest note on KosmicKrisp `iq4_nl` `d=4096`: KosmicKrisp drops to ~5.6-5.9 t/s `pp512` on quantized FlashAttention; a planned Vulkan `dequant_transpose` pre-pass for `Q4_0`/`IQ4_NL`/`SPH2_KV`/`SPH3_KV` targets this exact class of quantized-KV prefill stall.*

---

## Steam Deck (16 GB): Arch Linux (`RADV`) vs Bare-Metal UEFI

**Hardware:** Valve Steam Deck (AMD Van Gogh APU: Zen 2 4C/8T AVX2+FMA, RDNA2 8-CU `1002:163f`, 16 GiB LPDDR5 at 88.0 GB/s).

### 1. Arch / SteamOS Linux (`RADV` Vulkan, `int dot: 1`, `fp16: dot2`, `e3b5c8f`)

| Model | Quant | Size | KV / Depth | `pp512` (t/s) | `tg64` (t/s) | Sampling Smoke |
| :--- | :---: | ---: | :---: | ---: | ---: | :---: |
| **`Qwen4-35B-A3B`** | `IQ2_XXS-192E` | 10.27 GiB | `f16` / `d=0` | **157.68 +/- 0.76** | **21.31 +/- 0.27** | PASS (`20.6 t/s`) |
| **`Qwen4-35B-A3B`** | `IQ2_XXS-192E` | 10.27 GiB | `iq4_nl` / `d=4096` | **124.23 +/- 1.53** | **18.78 +/- 0.14** | PASS |
| **`MiniCPM5-15B-A2.5B`** | `IQ4_XS` | 8.03 GiB | `f16` / `d=0` | **286.27 +/- 1.65** | **33.77 +/- 0.56** | PASS |
| **`Gemma4-E4B-it`** | `Q4_K_M` | 4.64 GiB | `f16` / `d=0` | **413.26 +/- 0.34** | **21.80 +/- 0.14** | PASS (`20.5 t/s`) |
| **`Qwen3.5-9B`** | `Q4_K_M` | 5.29 GiB | `f16` / `d=0` | **143.31 +/- 0.10** | **13.74 +/- 0.02** | PASS (`13.3 t/s`) |
| **`Qwen3.5-4B`** | `Q4_K_M` | 2.55 GiB | `f16` / `d=0` | **256.26 +/- 0.22** | **22.81 +/- 0.09** | PASS |

### 2. Arch Linux (`RADV`) vs OS-Less Bare-Metal UEFI (`--target steamdeck`)

| Dimension | Arch / SteamOS Linux (`RADV`) | Bare-Metal UEFI (`BOOTX64.EFI`) |
| :--- | :--- | :--- |
| **Compute backend today** | **Full RDNA2 GPU** (`RADV` Vulkan 1.4, `int dot`, `fp16: dot2`) | **Zen 2 4C/8T AVX2+FMA SMP CPU** (`0.000e+00` NMSE across 1 vs 4 cores) |
| **RDNA2 GPU bring-up status** | Production (91.1%-93.7% of 88.0 GB/s spec; 95.4%-99.5% empirical roof) | **Phase 4 shipped (PR #69, `8b79a70`):** ACPI MCFG / PCIe ECAM, BAR5 UC MMIO, 2048 B `v10_compute_mqd`, PM4 Type-3 compute packets, and pre-assembled/validated `gfx1033` Wave32 compute smoke kernels (not yet executed on GPU). **Pending:** signed AMD PSP -> RLC -> MEC microcode bring-up and live hardware EOP fence round-trip. |
| **Memory overhead** | Linux kernel + Mesa GEM + Wayland (~1.5-2.5 GiB OS overhead) | **Zero OS overhead** (all 16 GiB minus UEFI runtime regions stays in RAM; zero disk writes after `ExitBootServices`) |
| **Supported models** | Full GGUF ecosystem (`Qwen4`, `MiniCPM5`, `Gemma4`, `Qwen3.5`, `Bonsai`, `LFM3`) | Llama-arch `F32`/`F16`/`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` GGUFs on USB FAT32 ESP |
| **When to use it** | **Every daily-driver workload today** (`157-413 t/s` prefill, `13.7-33.8 t/s` decode) | Offline zero-OS appliance research, UEFI bring-up, and freestanding CPU kernel verification ([guide](baremetal/docs/STEAMDECK-BAREMETAL.md)) |

*Honest scope: Bare-Metal mode never fakes `gpu_ready = 1`. Until a verified AMD PSP/RLC/MEC microcode bundle brings up MEC hardware and passes a live hardware EOP fence round-trip on physical Van Gogh silicon, bare-metal Steam Deck boots log `reason=rdna2_pm4_staged_psp_bringup_pending` and execute cleanly on Zen 2 AVX2+FMA SMP.*

---

## Apple M1 Pro (16 GB, Asahi / Omarchy Linux)

**Hardware:** Apple MacBook Pro 14" M1 Pro (`G13S C0`, 15.3 GiB UMA, 200 GB/s LPDDR5, 16 KiB pages), stock `Mesa 26.3.1` vs isolated `Mesa 27.0-dev` (`HK_ENABLE_COOPMAT=1` AGX `0x6f` matrix cores).

### Fresh `e3b5c8f` Matrix (`-ngl 99 -fa 1 -lm dio -p 512 -n 64 -r 3`)

| Model | Quant | Size | Stock Mesa (`pp512` / `tg64`) | `0x6f` `--coopmat` (`pp512` / `tg64`) | `pp512` Speedup |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`LFM3-1.7B`** | `Q4_K_M` | 1.02 GiB | 417.42 / **60.76 t/s** | **957.39** / 58.61 t/s | **2.29x** |
| **`Qwopus3.5-4B-Coder-MTP`** | `Q4_K_M` | 2.58 GiB | 153.05 / 26.57 t/s | **334.52** / **26.97 t/s** | **2.19x** (`+21.5%` vs `v0.7.0` `275.31 t/s`) |

### Verified `v0.7.0` Large-Model Receipts on the Same M1 Pro (`-ngl 99 -fa 1 -r 3`)

*(Kept from `v0.7.0` because our M1 Pro runs an active 8.03 GiB `minicpm5-15b-omarchy.service` on port `46810`, leaving ~5 GiB free GPU GEM during the `e3b5c8f` sweep.)*

| Model | Quant | Size | Stock Mesa (`pp512` / `tg64`) | `0x6f` `--coopmat` (`pp512` / `tg64`) | Notes |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`MiniCPM5-15B-A2.5B`** | `Q4_K_M` | 8.49 GiB | 155.54 / 34.05 t/s | **205.60** / **35.20 t/s** | **1.32x** `pp512` |
| **`Bonsai-27B`** | `Q1_0` | 3.53 GiB | **50.52** / 15.53 t/s | 49.78 / **15.83 t/s** | **2.58x** `tg64` on stock Mesa vs upstream `6.03 t/s` (`2.63x` on `0x6f`) |
| **`Qwen3-4B-Instruct-2507`** | `Q4_K_M` | 2.32 GiB | 121.00 / 28.20 t/s | **321.07** / **29.23 t/s** | **2.65x** `pp512` |

---

## Apple M1 Mac Mini (8 GB, macOS)

**Hardware:** Apple M1 (8 GB LPDDR4X, 68.25 GB/s), macOS, commit `e3b5c8f`, `-ngl 99 -fa 1 -p 512 -n 64 -r 3`.

| Model | Quant | Size | Metal (`pp512` / `tg64`) | MoltenVK (`pp512` / `tg64`) | KosmicKrisp (`pp512` / `tg64`) | Notes |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **`Qwen3.5-4B`** | `Q4_K_M` | 2.55 GiB | **212.72** / **19.19 t/s** | 142.97 / 12.65 t/s | 118.24 / **15.96 t/s** | KK beats MVK by **+26.2% `tg64`** |
| **`Gemma4-E4B-it`** | `Q4_K_M` | 4.64 GiB | **342.12** / **18.14 t/s** | 221.33 / 11.73 t/s | *OOM (`ErrorDeviceLost`)* | Exceeds KosmicKrisp `4.1 GiB` cap on 8 GB macOS |
| **`Bonsai-27B`** | `Q1_0` | 3.53 GiB | **36.00** / **9.41 t/s** | **34.55** / 7.25 t/s | N/A | MVK reaches **96.0%** of Metal `pp512` |

All three models passed their official manufacturer sampling smoke tests (`Qwen3.5-4B` coding, `Gemma4-E4B-it`, and `Bonsai-27B`).

---

## Intel UHD Graphics Gen9 (Dell XPS 17, Mesa `ANV` Non-DP4A)

**Hardware:** Intel Comet Lake GT2 UHD Graphics (integrated, Mesa `ANV`, no integer dot product, 128-GRF register file), commit `e3b5c8f`, `-ngl 99 -fa 1 -lm dio -p 512 -n 64 -r 3`.

| Model | Quant | Size | `pp512` (t/s) | `tg64` (t/s) | Notes |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`LFM3-1.7B`** | `Q4_K_M` | 1.02 GiB | **37.45 +/- 1.18** | **10.79 +/- 0.03** | Best responsive edge pick on Intel iGPU |
| **`Gemma4-E4B-it`** | `Q4_K_M` | 4.64 GiB | **25.41 +/- 0.06** | **4.09 +/- 0.04** | `0:0` GRF spills |
| **`Qwen3.5-4B`** | `Q4_K_M` | 2.55 GiB | **25.50 +/- 0.03** | **4.06 +/- 0.02** | `0:0` GRF spills |
| **`Bonsai-27B`** | `Q1_0` | 3.53 GiB | **25.49 +/- 0.02** | **3.58 +/- 0.00** | 27B 1-bit model running on a laptop iGPU |

---

## NVIDIA RTX 2060 Max-Q (Dell XPS 17, 6 GB, Turing `DP4A` + `KHR_coopmat`)

Verified `v0.7.0` hardware receipts on our Dell XPS 17 `Vulkan1` (`247.12 GB/s` empirical DRAM roof; fresh `e3b5c8f` end-to-end model runs deferred while the GPU hosts an active 5.4 GiB container):

| Workload (`4096xNx14336`) | Stock Vulkan | SandRunes | Gain / Roof |
| :--- | ---: | ---: | :--- |
| **`Q5_K` `cm1` prefill (`n=512`)** | 6.53 TFLOPS | **11.38 TFLOPS** | **+74.3%**, `0` spills |
| **`Q6_K` `cm1` prefill (`n=512`)** | 5.63 TFLOPS | **9.25 TFLOPS** | **+64.4%**, `0` spills |
| **`Q5_K` `n=1` decode** | 226.97 GB/s | **243.92 GB/s** | **98.7%** empirical DRAM roof |
| **`Q1_0` 1-bit `n=1` decode** | 190.10 us | **48.22 us** (`2.44 TF`) | **3.94x** |
| **Fused `SWIGLU_Q5_K` / MoE `MUL_MAT_ID` / Partial GQA FA** | Unfused / stock | **+17.6%** / up to **+95.6%** / **1.49x-3.24x** | `116/116` fusion + `183/183` GQA PASS |

---

## Official Manufacturer Sampling Parameters (Mid-December 2026)

Every parameter below is verified directly from the upstream Hugging Face model card or `generation_config.json` and wired automatically into `sandrune serve --sampling auto` and `tools/sandrune/model_recommender.py`.

> **Important (`--min-p 0`):** `llama.cpp` defaults to `--min-p 0.05` if omitted. Always pass `--min-p 0` explicitly (or use `sandrune serve --sampling auto`) for families whose manufacturer spec requires `min_p = 0`. `sandrune serve --sampling instruct` also emits `--reasoning off` so thinking-capable templates disable reasoning cleanly.

| Model Family | Mode | Temp | Top-P | Top-K | Min-P | Presence Penalty | Repeat Penalty | Official Source |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Qwen4** | `thinking` | `1` | `0.95` | `20` | `0` | `0` | `1` | unsloth/Qwen4-35B-A3B-GGUF README (Qwen official) |
| **Qwen4** | `instruct` | `0.7` | `0.8` | `20` | `0` | `1.5` | `1` | unsloth/Qwen4-35B-A3B-GGUF README (Qwen official) |
| **Qwen3.5** | `thinking` | `1` | `0.95` | `20` | `0` | `1.5` | `1` | unsloth/Qwen3.5-*-GGUF README (Qwen official) |
| **Qwen3.5** | `coding` | `0.6` | `0.95` | `20` | `0` | `0` | `1` | unsloth/Qwen3.5-*-GGUF README (Qwen official) |
| **Qwen3.5** | `instruct` | `0.7` | `0.8` | `20` | `0` | `1.5` | `1` | unsloth/Qwen3.5-*-GGUF README (Qwen official) |
| **Gemma4** | `default` | `1` | `0.95` | `64` | `0` | `0` | `1` | unsloth/gemma-4-*-it-GGUF README (Google official) |
| **MiniCPM5** | `thinking` | `1` | `0.95` | `0` | `0` | `0` | `1` | openbmb/MiniCPM5-15B-A2.5B-GGUF README (OpenBMB official) |
| **MiniCPM5** | `instruct` | `0.7` | `0.8` | `20` | `0` | `1.5` | `1` | openbmb/MiniCPM5-15B-A2.5B-GGUF README (OpenBMB official) |
| **Bonsai** | `default` | `0.7` | `0.95` | `20` | `0` | `0` | `1` | prism-ml/Bonsai-27B-gguf README (PrismML official) |
| **LFM3** | `default` | `0.1` | `1` | `50` | `0` | `0` | `1.1` | LiquidAI/LFM3-1.7B generation_config.json & README (LiquidAI official) |
| **LFM3** | `thinking` | `1` | `0.95` | `20` | `0` | `0` | `1` | LiquidAI/LFM3-1.7B-GGUF README (LiquidAI official) |

Print this exact table from the CLI at any time:

```bash
python3 tools/sandrune/bench_matrix.py sampling-table
```

---

## Late-December 2026 Multi-Hardware Optimization Receipts (PRs #93-#109)

All speedups below were verified by A/B or symmetric ABBA on live physical hardware before merge:

| Target Hardware | PR | Optimization | Real Workload / Kernel | Before -> After | Gain |
| :--- | :---: | :--- | :--- | :---: | ---: |
| **Apple M1 Metal** (`MTL0`) | `#99` | Evolve MSL `simdgroup_matrix` 8x8 (`f32acc`) | `f16` / `f32` `2048x512x2048` matmul | `33.7` -> `1,423.9` / `1,477.8 GFLOPS` | **42.3x / 43.8x** |
| **Apple M1 Metal** (`MTL0`) | `#103` | Cooperative 4-bit FP32 threadgroup LUT (`Q1_0`) | `Bonsai-27B-Q1_0` (`tg64`, `fa=1`) | `9.46 +/- 0.01` -> `11.37 +/- 0.01 t/s` | **+20.2%** |
| **Apple M1 Metal** (`MTL0`) | `#106` | Cooperative 4-bit FP32 threadgroup LUT (`Q2_0`) | `Q2_0` matvec (`m=4096, n=1, k=14336`) | `373.16` -> `320.06 us` (`314.7` -> `366.9 GFLOPS`) | **+16.6%** |
| **Apple M1 Metal** (`MTL0`) | `#108` | `Q3_K` coalescing (`ix=tiisg/8`, `NR0=4`) + 8 KiB TG-LUT staging (`IQ1_S`/`IQ1_M`/`IQ2_S`) | `IQ1_S` / `IQ2_S` / `IQ1_M` / `Q3_K` (`m=4096, n=1, k=14336`) | `499.6->424.3` / `578.6->503.2` / `540.3->472.8` / `564.3->497.6 us` | **+17.8% / +15.0% / +14.3% / +13.4%** |
| **Apple M1 Metal** (`MTL0`) | `#95` | Evolve MSL 128-bit coalesced loads + 64-bit idx | `f16` cold-roof matvec (`61.29 GB/s` roof) | `96.95%` -> `99.66%` roof (`565.1` -> `549.7 us`) | **+2.8%** |
| **Apple M1 Pro** (stock Honeykrisp) | `#97` `#107` | `ROLL_SCALAR_K` + 8-warp `WMITER=1` scalar `64x64`/`128x128` tiles + occupancy selector | `Qwopus3.5-4B` / `LFM3-1.7B` (`pp512`; `pp64` `LFM3` `+28.7%`); 10 quant families | `150.48` -> `203.00 t/s` / `405.18` -> `537.71 t/s` (`+18.3%..+30.7%` kernels) | **+34.9% / +32.7%** |
| **Steam Deck RDNA2** (`RADV`) | `#109` | 4-subgroup LDS sharing for IQ MoE matvec (`mult=4, nr=8`) + RDNA2 `max_tpe=2` | `MiniCPM5-15B-A2.5B IQ4_XS` (`pp64`/`pp32`) & `Qwen4-35B-A3B IQ2_XXS` (`pp128`/`pp64`/`tg64`) | `61.47->145.01` / `58.77->93.36`; `70.85->139.30` / `69.52->104.08` / `21.92->23.02 t/s` | **+135.9% / +96.6% (`+5.0%` `tg64`)** |
| **Steam Deck RDNA2** (`RADV`) | `#94` `#96` `#101` | SwiGLU decode + `m<=8192` lift + GDN LDS prefill + Qwen4 PLE `conv_2d_dw_direct` | `Qwen4-35B-A3B-IQ2XXS` (`pp512`, `d=0`) | `157.68` -> `191.18 +/- 0.55 t/s` | **+21.2% (`pp512`)** |
| **Steam Deck RDNA2** (`RADV`) | `#96` | `GATED_DELTA_NET` LDS chunked prefill (`SG=32/64`) | `Qwen3.5-4B` / `Qwen3.5-9B` (`pp2048`) | `250.80` -> `259.35 t/s` (`+3.41%` / `+2.58%`) | **+3.4% / +2.6%** |
| **Intel UHD Gen9** (`ANV`) | `#98` | `DMMV_WG_SIZE_SUBGROUP` above `m=512` (quantized) | `LFM2.5-1.2B Q8_0` / `LFM3-1.7B Q4_K_M` (`tg64`) | `7.26` -> `8.29 t/s` / `8.83` -> `9.80 t/s` | **+14.2% / +11.0%** |
| **Cross-Platform** | `#93` `#100` `#102` | Upstream `#34985/#34789/#34957/#34973/#34898/#34679/#34678/#34737/#34164/#34911/#34202` | Allocator, misaligned MMID, Snake, Metal FA, MoE cache, shared draft compute buffers | Correctness + VRAM sharing | Verified |

---

## Reproduce Any Benchmark

```bash
# Single model vs stock flags (same SandRunes binary)
python3 tools/sandrune/sandrune bench /path/to/model.gguf --pp 512 --tg 64 --reps 3 --compare-stock

# Full multi-model matrix + live official sampling smoke + JSON receipt
python3 tools/sandrune/bench_matrix.py run \
  --bench-bin ./build-sandrune/bin/llama-bench \
  --cli-bin ./build-sandrune/bin/llama-cli \
  --machine-id my-gpu --machine-label "My Machine" \
  --out-json /tmp/sandrune-bench-receipt.json \
  /path/to/model1.gguf /path/to/model2.gguf

# Render Markdown tables from one or more fleet JSON receipts
python3 tools/sandrune/bench_matrix.py render --include-sampling /tmp/sandrune-bench-receipt.json
```
