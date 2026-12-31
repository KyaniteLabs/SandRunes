<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/KyaniteLabs/SandRunes@1cca6d5e4820a75f3544685b6ab3140bdba17a08/assets/sandrunes-hero.png" alt="SandRunes by KyaniteLabs" width="800">
</p>

<p align="center">
  <a href="https://sandrunes.dev">Website</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#the-sandrunes-cli">CLI</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/sandrune/INDEX.md">Docs</a> ·
  <a href="docs/sandrune/RELEASE-NOTES.md">Release notes</a> ·
  <a href="https://github.com/KyaniteLabs/SandRunes/releases/latest">Latest release</a> ·
  <a href="LICENSE">MIT</a>
</p>

# SandRunes

**SandRunes is a [llama.cpp](https://github.com/ggml-org/llama.cpp) fork that runs local GGUF language, vision and audio models faster on the silicon you already own: Apple Silicon under Linux or macOS, AMD RDNA, NVIDIA, and Intel.** It keeps the upstream tools (`llama-cli`, `llama-bench`, `llama-server`, the converters) and replaces the parts that read weights and compute each token with kernels tuned per GPU vendor. Your existing GGUF files work unchanged across 187 architectures and all 40 GGML/GGUF data types.

Upstream's kernels are written for the average GPU. On a 16 GB laptop or a handheld that leaves real speed on the table: a matrix-core path the driver exposes but the shader never asks for, a decode kernel that reads one weight block per lane instead of four, a KV cache that stays `f16` when `q8_0` would be indistinguishable. SandRunes finds those gaps with on-device measurement, closes them with vendor-scoped shader and graph changes, and proves each one against the operator test matrix before it ships. Decode kernels routinely run at 89 to 98 percent of the measured memory bandwidth of the device they were tuned on.

The same engine runs across a Fleet Mesh: phones and tablets as clients, a handheld or mini PC as the model server, and a router that sends each request to the peer with the matching cached prefix or fails over when one goes offline.

<p align="center">
  <img src="docs/sandrune/charts/v1-readme-terminal-demo.svg" alt="SandRunes 1.0 three-step workflow: install and doctor, discover and run Qwen3.5-4B up to 2.29x faster prefill and 2.00x faster decode, and prove 93.7% DRAM roof with 25,721/25,721 Vulkan ops and 17/17 formal proofs" width="840">
</p>

## Quick start

Two steps, under 60 seconds on macOS, Linux, or Windows:

### 1. Install

**macOS (Apple Silicon, Metal)**

```bash
brew install kyanitelabs/tap/sandrunes
```

**Linux (auto-detects CUDA, ROCm, Vulkan, or portable CPU; zero sudo)**

```bash
curl -fsSL https://sandrunes.dev/install.sh | sh
```

**Windows (auto-detects x64 Vulkan or ARM64 CPU; zero admin)**

```powershell
irm https://sandrunes.dev/install.ps1 | iex
```

### 2. Run

```bash
sandrunes doctor               # Check GPU, driver, memory, and cache health
sandrunes discover             # Reuse existing Ollama, LM Studio, or HF GGUFs
sandrunes run qwen3.5:4b       # Auto-sized context and GPU offload straight to chat
sandrunes ui serve --open      # Open the local Web GUI (< 200 KB, zero Electron)
```

Type `sandrunes` with no arguments for this starter card, or `sandrunes serve model.gguf --foreground` for an OpenAI-compatible API on `127.0.0.1:8080`.

<details>
<summary>Other install options (Scoop, WinGet, Arch/Omarchy PKGBUILD, or build from source)</summary>

- **Windows package managers:** use [`tools/sandrune/packaging/sandrunes.scoop.json`](tools/sandrune/packaging/sandrunes.scoop.json) or [`tools/sandrune/packaging/sandrunes.winget.yaml`](tools/sandrune/packaging/sandrunes.winget.yaml).
- **Arch / Omarchy:** build from [`tools/sandrune/omarchy/PKGBUILD`](tools/sandrune/omarchy/PKGBUILD).
- **Verify release provenance (SLSA):** run `gh attestation verify <archive> -R KyaniteLabs/SandRunes` after downloading any release archive.
- **Linux backend override:** pass `-s -- --backend cuda|rocm|vulkan|cpu` to `install.sh` (for example `... | sh -s -- --backend cpu`). Use `--dry-run` to preview the exact archive URL before downloading.
- **macOS note:** Homebrew is recommended on Apple Silicon because the prebuilt Metal archive dynamically links Homebrew's `openssl@4` and uses Homebrew `python@3`. On Linux with NVIDIA GPUs, use `install.sh` instead of Linuxbrew so you get the CUDA archive rather than Vulkan.

Building from source requires Git, a C++ compiler, CMake, Make or Ninja, and a Vulkan SDK with `glslc`, the Vulkan loader, and the Vulkan and SPIR-V headers. On Linux use your GPU's Vulkan driver; on macOS the example below uses MoltenVK or KosmicKrisp (the Metal backend builds alongside). For Visual Studio instructions see the [Windows build guide](docs/build.md#vulkan).

```bash
git clone https://github.com/KyaniteLabs/SandRunes.git
cd SandRunes
cmake -S . -B build-sandrune -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON
cmake --build build-sandrune --parallel 3 --target llama-cli llama-bench llama-server
export SANDRUNES_BIN_DIR="$PWD/build-sandrune/bin"
"$SANDRUNES_BIN_DIR/llama-bench" --list-devices
```

Pick a device from the list and a GGUF chat model that fits in memory. Set both in the same shell, then run it:

```bash
GPU=Vulkan0
MODEL="$HOME/models/your-model.gguf"
"$SANDRUNES_BIN_DIR/llama-cli" -m "$MODEL" -dev "$GPU" -ngl 99 -c 2048 -n 64 -st \
  -p "Why do GPUs need so much memory bandwidth?"
```

</details>

### Measure before and after

Run the same model twice with one command using Python 3.11 or newer:

```bash
python3 tools/sandrune/sandrunes bench "$MODEL" --device "$GPU" --pp 512 --tg 64 --reps 3 --compare-stock
```

`pp512` is prompt processing (a 512-token prompt) and `tg64` is generation (a 64-token answer), both in tokens per second. `--compare-stock` disables the SandRunes tuning in the same binary so the two columns differ only by the tuning. To compare against a different build, pass `--baseline-bin` with the directory that holds its `llama-bench`. If your GPU does not appear in the list, `python3 tools/sandrune/sandrunes doctor` reports which driver, ICD, or loader setting is missing.

## The `sandrunes` CLI

The [CLI setup guide](docs/sandrune/HARDWARE.md#additional-setup) installs the `sandrunes` command (backwards-compatible alias `sandrune`; both `SANDRUNES_*` and `SANDRUNE_*` environment variables work) and the optional `sandrunes-fast` C11 front-door ([`tools/sandrune/fast_cli.c`](tools/sandrune/fast_cli.c)). It wraps the engine with the checks that keep a local server fast, within memory, and bound to loopback.

- **Serve and OECP-1.0 splicing.** `sandrunes serve <model.gguf> --foreground` launches `llama-server` directly with a 16 GiB UMA fit guard, `--cors-origins localhost` on loopback binds (so DNS-rebinding and CSRF guards stay on), PID+fingerprint daemon tracking (`--status` / `--stop`), and grouped `--help` sections (`Basic & Lifecycle`, `Memory, Context & KV`, `Speculative & Adapters`, `Mesh, RPC & Security`, `Experimental Kernel Toggles`). `--recipe auto` applies a receipt-backed per-model, per-device recipe (explicit flags always win) and `sandrunes recipes` lists them. `--sampling auto` applies the manufacturer's sampling settings for recognized models. `--kv-policy <file>` loads a SHA-verified per-layer KV dtype policy, `SANDRUNES_KV_AUTO_POLICY` plans one per request behind a KLD gate, `--ple-memory` bounds `Qwen4`/`Inkling-2` PLE caches, and `OECP-1.0` (`NeuralSplice`) exposes `/v1/oecp/*` HTTP L0 discovery plus native UDS L1 KV-state splicing ([`docs/sandrune/OECP.md`](docs/sandrune/OECP.md)).
- **Speculative decoding and latent recurrence.** `--draft-model`, `--spec-type`, `--spec-draft-place auto|second-gpu|cpu`, and `--spec-draft-adapt` add a drafter, place it on a spare GPU or the CPU, and adapt its draft length to the live acceptance rate. `--draft-vocab-limit` caps the drafter's vocabulary without touching target verification, and `--loop-draft` pairs with `Dory 2.0` Elastic Latent Recurrence (`k=1..4`, `last_loop`/`per_loop`). `python3 -m tools.sandrune.drafter_catalog match` tells you which drafter families are verified for your target model and prints the serve flags.
- **Diagnose and plan.** `sandrunes doctor` checks Vulkan, UMA, cache, and thermal health. `sandrunes advise <model.gguf>` recommends a quant, KV type, and context that fit. `sandrunes ceiling <model.gguf>` prints the exact tensor-level decode and speculative roofline ceiling on your device. `sandrunes recommend` estimates which models fit your hardware.
- **Quantize with a quality gate and FITQ 2.0.** `sandrunes quantize <in.gguf> <out.gguf> --type Q4_K_M --imatrix-from <calibration.txt> --kld-gate` runs `llama-imatrix` calibration and `llama-quantize`, then measures the KLD against the base model; a failed gate exits non-zero and deletes the output. `python3 -m tools.sandrune.quant_planner` turns a size budget into per-tensor `--tensor-type` flags. For trellis-packed weights, [`tools/sandrune/fitq_bridge.py`](tools/sandrune/fitq_bridge.py) verifies and transcodes `FITQ 2.0` Container v2 files into the native C11/NEON/AVX2 trellis, FWHT, and A8 GEMM runtime in [`ggml/src/ggml-fitq2.c`](ggml/src/ggml-fitq2.c).
- **Chat, Code Mode, MCP, and Durable Harness.** `sandrunes chat [--session <id>]` is a unified local chat with `/help`, clean Ctrl-C handling, append-only JSONL session continuity (`~/.local/share/sandrune/sessions/`), and automatic routing into [Code Mode](tools/sandrune/code_mode.py) (RLIMITs plus seccomp-BPF, fail-closed) exposing `sr.peers()`, `sr.mesh_topology()`, `sr.mesh_split()`, and zero-token `sr.systemone()`. `mcp_bridge.py` enforces fail-closed `expected_state_hash` preconditions before tool RPCs, and `@swm_skill` compiles repeatable sandbox skills behind MDL, counterfactual, and first-violation auto-quarantine gates. See [Agentic Harness Patterns](docs/sandrune/AGENTIC-HARNESS-PATTERNS.md). [Local speech-to-text](tools/sandrune/local_stt.py) works on Android, iOS, the web UI (`127.0.0.1` and `localhost`), and the terminal UI with zero cloud calls.
- **Fleet Mesh and Pairing.** `sandrunes node` advertises this machine over LAN or Tailnet with a role (`serving`, `standby`, `rpc-worker`, `client-only`, `tailnet-peer`); `sandrunes peers --topology` (alias: `mesh`) lists live nodes. `sandrunes pair --role chat|admin` emits a capability-scoped `sandrunes://pair?...` URI consumed by Web GUI, iOS/iPadOS, and Android. `sandrunes router` serves one OpenAI- and Anthropic-compatible endpoint (`/v1/chat/completions`, `/v1/messages`, `POST /v1/systemone`, `GET /v1/mesh/status`, `GET/POST /api/sessions`) with KV-prefix affinity routing, thermal and link scoring, and failover before the first byte. `sandrunes split 20G` plans a `ggml-rpc` layer split across heterogeneous devices and `sandrunes serve --mesh-split` runs it. `sandrunes ui serve` auto-installs the default Web GUI bundle and supports responsive slide-over drawers and non-loopback Tailnet chat (`--tailnet`); `sandrunes-tui --view mesh` shows live topology in the terminal.

## Benchmarks

The table below summarizes verified `v1.0.0` `N=12` paired results across 12 silicon targets (Apple Silicon, AMD RDNA2, Intel UHD Gen9, NVIDIA GPUs, and AMD EPYC Zen 4 CPU; `46` receipts, `436` rows, `301/301` stored Holm values reconciled). Historical `vs v0.10.3` comparisons remain intact. Model rows report tokens per second (`pp` = prompt processing, `tg` = generation). Full per-device runs, confidence intervals, all four charts, and archived `v0.8.0` tables live in [BENCHMARKS.md](BENCHMARKS.md) and [docs/sandrune/HARDWARE.md#benchmarks](docs/sandrune/HARDWARE.md#benchmarks).

![Cross-Silicon Flagship Speedups (N=12 Cold ABCCBA, Holm-Bonferroni)](docs/sandrune/charts/v1-cross-silicon-speedup.svg)

![Qwen3.5-4B 7-Quant + q8_0 KV Cross-Backend Pareto](docs/sandrune/charts/v1-qwen35-7quant-pareto.svg)

| GPU and driver | Model / Workload | Measured result | vs baseline / notes |
| --- | --- | --- | --- |
| Apple M1 `8 GiB`, `KosmicKrisp` Vulkan | `Qwen3.5-4B Q4_K_M` | **119.9** `pp512` / **16.11** `tg64` | **3.24x** `pp512` / **+5.1%** `tg64` vs `stock` |
| Apple M1 Pro `16 GiB`, Honeykrisp `0x6f` | `Cascade-3-30B-A3B (XS-IQ4NL-IQ2XS)` | **254.6** `pp512` / **30.10** `tg64` | **2.38x** `0x6f` coopmat vs scalar |
| Apple M1 Pro `16 GiB`, Honeykrisp `0x6f` | `LFM3-1.7B Q5_K_M` | **543.8** `pp512` / **56.18** `tg64` | **1.66x** `pp512` / **1.30x** `tg64` vs `stock` |
| Apple M1 Pro `16 GiB`, Honeykrisp `0x6f` | `Qwen4-35B-A3B` native `8x8` GDN | **191.3** `pp512` / **19.92** `tg64` | **1.36x** `pp512` / **1.08x** `tg64` vs `v0.10.3` |
| Apple M4 `16 GiB`, Metal `MTL0` | `Qwen4-35B-A3B IQ2_XXS` | **35.29** `tg128` | **+3.65%** standalone |
| Apple M4 `16 GiB`, Metal `MTL0` | `Qwen4-REAP-E176` + `--ple-memory` | **276.6** `pp` / **33.00** `tg` / **29.78** `chat_256` | **1.022x** `chat_256` |
| AMD RDNA2 `14 GiB`, `RADV` | `Qwen4-35B-A3B` | **171.95** `pp512` / **21.57** `tg64` | **+37.0%** `pp512` / **+8.7%** `tg64` vs `v0.10.3` |
| AMD RDNA2 `14 GiB`, `RADV` | `Inkling-2-Mini` | **73.19** `pp512` / **18.79** `tg64` | **+10.3%** `tg64` vs `stock` |
| NVIDIA RTX 2060 Max-Q `6 GiB`, Vulkan | `Bonsai-27B Q1_0` | **325.8** `pp512` / **35.12** `tg64` | **2.54x** `tg64` / **+18.7%** `pp512` vs `stock` (+33.1% vs `v0.10.3`) |
| NVIDIA RTX 2060 Max-Q `6 GiB`, CUDA `sm_75` | `Dory 2.0-4B Q4_K_M` | **608.8** `pp512` / **28.41** `tg64` | `k=1..4` Elastic Latent Recurrence under `2.96 GiB` VRAM |
| NVIDIA `L40S 48 GiB`, CUDA `sm_89` | `Inkling-2-Mini` | **5,101** `pp2048` / **110.6** `tg256` | **1.64x** `pp2048` / **1.27x** `tg256` vs `v0.10.3`, `stock` parity |
| NVIDIA `L40S 48 GiB`, CUDA `sm_89` | Zero-flag `Qwen4 Q4_K_M` | **116.84** `tg` at `23.4 GiB` | vs `44.5 GiB` `stock` |
| Edge CUDA (`GTX 1060 sm_61` / `Jetson Orin Nano sm_87`) | `LFM3-1.7B Q4_K_M` | **91.55** `tg64` / **40.06** `tg64` | **+5.9%** (`GTX 1060`) / **+5.8%** (`Orin Nano`, `NO_VMM`) |
<!-- README_OPTB_START -->
| Apple M1 Pro `16 GiB`, Honeykrisp `0x6f` | `Qwen3.5-4B Q4_K_M` (`KHR_coopmat`) | **344.2** `pp512` / **28.46** `tg128` | **1.87x** `pp512` / **1.40x** `tg128` vs `stock` |
| Apple M1 Pro `16 GiB`, Honeykrisp `0x6f` | `Qwen3.5-4B Q8_0` (`KHR_coopmat`) | **350.5** `pp512` / **25.56** `tg128` | **1.76x** `pp512` / **2.00x** `tg128` vs `stock` |
| 2x NVIDIA `T4 sm_75` (`-sm layer -ts 1/1`) | `Muse-Glimmer-1.5-30B UD-Q4_K_XL` | **322.3** `pp512` / **15.02** `tg128` | **1.013x** `tg128` WIN vs `stock` (-252 MiB vs `v0.10.3`) |
| NVIDIA `RTX PRO 6000 sm_120` `96 GiB` | `Qwen3.8-27B Q8_0` | **4794** `pp512` / **50.67** `tg128` | **1.031x** `tg128` WIN vs `v0.10.3` (-372 MiB VRAM) |
<!-- README_OPTB_END -->
| `OECP-1.0` (`NeuralSplice`) & `FITQ 2.0` | KV-state restore & `LFM3-1.7B` `T4` VRAM | **5.3x-43.6x** GPU / **236x-782x** AVX-512 CPU restore | `FITQ 2.0`: **1.845x** (`fq4`) / **2.148x** (`fq2`) VRAM compression (lower decode throughput trade-off) |

Per-kernel results from the hardware kernel-bandwidth receipts: the Steam Deck decode kernels reach 95.4 to 98.5 percent of the Deck's measured 84.11 GB/s, the RTX 2060 Max-Q `Q5_K` decode kernel reads 243.92 GB/s (98.7 percent of measured copy bandwidth), and the M1 Pro `Q8_0` decode kernel reads 156.41 GB/s of a measured 167 GB/s. [SandRunes-Evolve](tools/sandrune/evolve/README.md) runs that search on your GPU: it tries different weight layouts and work divisions, checks each output, times each candidate, and exports the winners as a patch.

## What SandRunes changes

Read the curated [Release Notes & Performance Guide](docs/sandrune/RELEASE-NOTES.md) for the full six-pillar optimization catalog with hardware receipts, or browse [CHANGELOG.md](CHANGELOG.md) for chronological history.

- **Vendor-tuned matmul and decode kernels.** Apple Silicon Linux gets Honeykrisp tiles for the AGX `0x6f` matrix cores (16-warp `128x128 BK=64` cooperative-matrix tiles plus `BN=8`/`BN=16` narrow tiles and native `8x8` GDN coopmat for `Qwen4`, with a scalar fallback on stock Mesa), macOS adds tuned `KosmicKrisp` Vulkan and Metal `MTL0` paths, NVIDIA Turing and newer get DP4A `MMVQ` and `cm1` paths alongside CUDA `sm_61`/`sm_75`/`sm_87`/`sm_89` tuning, AMD RDNA2 gets wave64 `MMVQ`/`MMQ` and 9-quant MoE tiles, Intel Gen9 gets zero-spill SIMD8/16 tiles and an `i915` pending-work guard that ends silent 20-second hangs on long prefills, and Apple Metal gets Apple9 64x64 wide tiles and quantized-KV FlashAttention decode.
- **Weight layouts that read faster.** Lossless superblock SoA repacks (`Q1_0` SB8 popcount, `Q4_0`/`Q8_0`/`Q6_K`/`IQ4_NL`/`IQ3_XXS`/`IQ3_S`/`Q2_K`/`Q3_K`/`MXFP4` SB4/SB8/SB16) pack weights so each lane reads a full 128-bit vector; chunked async uploads on iGPUs repack on the way in. `FITQ 2.0` Container v2 adds a verified transcoder ([`tools/sandrune/fitq_bridge.py`](tools/sandrune/fitq_bridge.py)) and native C11/NEON/AVX2 trellis, FWHT, and A8 GEMM kernels ([`ggml/src/ggml-fitq2.c`](ggml/src/ggml-fitq2.c)).
- **Graph fusions.** Fused QKV and gate-up decode matvecs, RMSNorm and LayerNorm chains, SwiGLU, `ReLU^2`, SSM conv and `GATED_DELTA_NET` state writes into the recurrent cache, FlashAttention with partial grouped-query folding and a base-2 softmax, MoE `MUL_MAT_ID` and weighted expert reduction, and a crash-atomic pipeline cache that stays valid across restarts.
- **Memory that fits.** Zero-Bounce UMA loading (`posix_fadvise` plus `madvise(MADV_DONTNEED)`, `--load-mode dio`) avoids double residency on 16 GB machines; `--cache-ram auto`, `--ple-memory` (`Qwen4`/`Inkling-2`), `--state-type`, per-layer SKVP/SPH KV policies, `q8_0`/`q4_0`/`iq4_nl` KV caches, a protected-LRU prompt cache with exact token matching, and `OECP-1.0` (`NeuralSplice`) `/v1/oecp/*` HTTP L0 plus UDS L1 KV-state splicing ([`docs/sandrune/OECP.md`](docs/sandrune/OECP.md)) keep long sessions within budget.
- **More tokens per weight read.** Fourteen speculative decoding types (`draft-eagle3`, `draft-mtp`, `draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-lilicorr`, ngram and suffix-retrieval drafters), shared target/draft buffers, adaptive draft length, `--loop-draft`, and drafter placement on a second GPU or CPU.
- **Sparse, recurrent, and memory-augmented models.** `Dory 2.0` Elastic Latent Recurrence (`k=1..4`, `last_loop`/`per_loop`, `--loop-draft`), `Qwen4`/`Inkling-2` `--ple-memory` and native `8x8` GDN coopmat, per-layer MoE expert `k` schedules, confidence-gated expert-k, a MoE cache with CPU share and predictive prefetch, `.kloop` recurrent loop adapters for LFM2 and MiniCPM5, CPU-resident `.keng` Engram v2 lookup tables with zero VRAM cost, Nemotron-H expert padding, and Metal `ssm_conv` and GDN chunked prefill.
- **Verification and Monotonic Ratchet Suite.** `python3 tools/sandrune/preflight_check.py` runs the 17/17 formal suite (Z3 models of the `0x6f` register rules, `Q1_0` popcount identity, and `IQ4_XS` prescale; BFS models of the pipeline cache and mesh gate; SymPy and Hypothesis fuzzers), the consolidated invariant verifier (`tools/sandrune/verifiers/verify_invariants.py`, replacing 30 prior standalone scripts) plus `verify_agx_pipeline.py`, `verify_prefill_fusion.py`, and 7 C++/Vulkan feature verifiers under `tests/`, the deterministic SVG drift check (`tools/sandrune/generate_benchmark_svgs.py --check`), `pyflakes`, PKGBUILD, version and doc sync, and the leak scan across public docs. Alongside preflight, the **Monotonic Ratchet Suite** (`python3 -m tools.sandrune.ratchet self-test`, CI: [`.github/workflows/sandrune-ratchet.yml`](.github/workflows/sandrune-ratchet.yml)) enforces `7/7` historical regression replay at `100%` sensitivity and specificity, `4/4` metamorphic graph checks, planning invariants, and fail-closed promotion evidence compilation via [`tools/sandrune/ratchet_evidence.py`](tools/sandrune/ratchet_evidence.py). The [verification guide](docs/sandrune/HARDWARE.md#verification) lists the on-hardware gates (`test-backend-ops` sweeps, ABBA benchmarks under `SANDRUNE_PROF=1`).

Everything above is default-on only where it won on the target hardware. Every other path sits behind an opt-in flag or a vendor-scoped guard, and the experiments that lost are recorded in [docs/sandrune/HARDWARE.md#rejected-experiments](docs/sandrune/HARDWARE.md#rejected-experiments) and [docs/sandrune/FALSIFICATIONS.md](docs/sandrune/FALSIFICATIONS.md).

## Beyond the desktop

- **Mobile** · Build the [iOS and iPadOS Metal library](mobile/ios/build_xcframework.sh) or the [Android Vulkan library](mobile/android/build_android.sh). Both include native UI components, Fleet Mesh discovery and `sandrunes://pair` pairing, Stop/Cancel generation controls, `.keng` sibling import, persisted runtime settings, and local dictation so phones and tablets can drive a remote server with zero on-device model weights.
- **Bare metal** · The [UEFI runtime](baremetal/README.md) runs a Llama model on the CPU with no operating system; [x86-64 and ARM64 tests](https://github.com/KyaniteLabs/SandRunes/pull/44) run in QEMU. The [Steam Deck GPU path](baremetal/docs/STEAMDECK-BAREMETAL.md) is experimental; the Steam Deck results above use Linux and Vulkan.
- **Local API** · Build `llama-server` and follow the [server guide](tools/server/README.md). Keep a local server bound to `127.0.0.1`.

## Contributing

Found a slowdown? [Report it](https://github.com/KyaniteLabs/SandRunes/issues/new/choose) with the GPU, driver, OS, model filename, commit, command, and both benchmark runs. Remove private paths before sharing.

<!-- README_QUANT_INVITE_START -->
- **Quant selection tip:** Start with `Q4_K_M` or `IQ4_XS` and `-ctk q8_0 -ctv q8_0` KV (nearly matches `f16` KV speed at half the KV RAM). Skip legacy non-K quants (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`) and uncalibrated `Q2_K`. Full 7-quant curves and Vulkan vs CUDA RTX 2060 trade-offs live in [BENCHMARKS.md](BENCHMARKS.md).
- **Share your silicon (voluntary, privacy-first):** Running hardware we do not own (`Apple M5`, `M6`, `M7+`, AMD RDNA3/4/Strix Halo, Intel Arc/Battlemage, Blackwell, Snapdragon X, Arm/RISC-V)? Generate a privacy-scrubbed local Markdown table and JSON receipt with zero auto-upload (paths, usernames, hostnames, and IPs stripped) via `sandrunes prove <model.gguf> --compare-stock --markdown [--device-label "..."]`, and optionally submit it with [the Silicon Receipt issue template](.github/ISSUE_TEMPLATE/050-silicon-receipt.yml).
<!-- README_QUANT_INVITE_END -->

For patches, see [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), and the [review checklist](docs/sandrune/REVIEW-CHECKLIST.md). The [docs hub](docs/sandrune/INDEX.md) maps every engineering question to the file or command that answers it, and [CHANGELOG.md](CHANGELOG.md) records the `v1.0.0` release notes.

SandRunes builds on [llama.cpp](https://github.com/ggml-org/llama.cpp), [PrismML](https://github.com/PrismML-Eng/llama.cpp), [FITQ](https://github.com/Morrowmake/fitq), [NeuralSplice / OECP-1.0](https://github.com/joshuaswarren/neuralsplice), [Mesa](https://gitlab.freedesktop.org/mesa/mesa), and [Asahi Linux](https://asahilinux.org/). [Credits and AI disclosure](docs/sandrune/HARDWARE.md#credits-and-ai-disclosure) · [NOTICE](NOTICE) · [MIT license](LICENSE)
