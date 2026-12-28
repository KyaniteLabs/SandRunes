<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/KyaniteLabs/SandRunes@1cca6d5e4820a75f3544685b6ab3140bdba17a08/assets/sandrunes-hero.png" alt="SandRunes by KyaniteLabs" width="800">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#the-sandrunes-cli">CLI</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/sandrune/INDEX.md">Docs</a> ·
  <a href="https://github.com/KyaniteLabs/SandRunes/releases/tag/v0.10.3">v0.10.3</a> ·
  <a href="LICENSE">MIT</a>
</p>

# SandRunes

**SandRunes is a [llama.cpp](https://github.com/ggml-org/llama.cpp) fork that runs local GGUF language, vision and audio models faster on the silicon you already own: Apple Silicon under Linux or macOS, AMD RDNA, NVIDIA, and Intel.** It keeps the upstream tools (`llama-cli`, `llama-bench`, `llama-server`, the converters) and replaces the parts that read weights and compute each token with kernels tuned per GPU vendor. Your existing GGUF files work unchanged across 185 architectures and all 29 GGUF data types.

Upstream's kernels are written for the average GPU. On a 16 GB laptop or a handheld that leaves real speed on the table: a matrix-core path the driver exposes but the shader never asks for, a decode kernel that reads one weight block per lane instead of four, a KV cache that stays `f16` when `q8_0` would be indistinguishable. SandRunes finds those gaps with on-device measurement, closes them with vendor-scoped shader and graph changes, and proves each one against the operator test matrix before it ships. Decode kernels routinely run at 89 to 98 percent of the measured memory bandwidth of the device they were tuned on.

The same engine runs across a Fleet Mesh: phones and tablets as clients, a handheld or mini PC as the model server, and a router that sends each request to the peer with the matching cached prefix or fails over when one goes offline.

## Quick start

Two steps, under 60 seconds on macOS, Linux, or Windows:

### 1. Install

**macOS (Apple Silicon, Metal)**

```bash
brew install kyanitelabs/tap/sandrunes
```

**Linux (auto-detects CUDA, ROCm, Vulkan, or portable CPU; zero sudo)**

```bash
curl -fsSL https://raw.githubusercontent.com/KyaniteLabs/SandRunes/main/tools/sandrune/packaging/install.sh | sh
```

**Windows (auto-detects x64 Vulkan or ARM64 CPU; zero admin)**

```powershell
irm https://raw.githubusercontent.com/KyaniteLabs/SandRunes/main/tools/sandrune/packaging/install.ps1 | iex
```

### 2. Run

```bash
sandrunes doctor               # Check GPU, driver, memory, and cache health
sandrunes discover             # Reuse existing Ollama, LM Studio, or HF GGUFs
sandrunes run qwen3:4b         # Auto-sized context and GPU offload straight to chat
sandrunes ui serve --open      # Open the local Web GUI (< 160 KB, zero Electron)
```

Type `sandrunes` with no arguments for this starter card, or `sandrunes serve model.gguf --foreground` for an OpenAI-compatible API on `127.0.0.1:8080`.

<details>
<summary>Other install options (Scoop, WinGet, Arch/Omarchy PKGBUILD, or build from source)</summary>

- **Windows package managers:** use [`tools/sandrune/packaging/sandrunes.scoop.json`](tools/sandrune/packaging/sandrunes.scoop.json) or [`tools/sandrune/packaging/sandrunes.winget.yaml`](tools/sandrune/packaging/sandrunes.winget.yaml).
- **Arch / Omarchy:** build from [`tools/sandrune/omarchy/PKGBUILD`](tools/sandrune/omarchy/PKGBUILD).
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

The [CLI setup guide](docs/sandrune/HARDWARE.md#additional-setup) installs the `sandrunes` command (backwards-compatible alias `sandrune`; both `SANDRUNES_*` and `SANDRUNE_*` environment variables work). It wraps the engine with the checks that keep a local server fast, within memory, and bound to loopback.

- **Serve.** `sandrunes serve <model.gguf> --foreground` launches `llama-server` directly with a 16 GiB UMA fit guard, `--cors-origins localhost` on loopback binds (so DNS-rebinding and CSRF guards stay on), PID+fingerprint daemon tracking (`--status` / `--stop`), and grouped `--help` sections (`Basic & Lifecycle`, `Memory, Context & KV`, `Speculative & Adapters`, `Mesh, RPC & Security`, `Experimental Kernel Toggles`). `--recipe auto` applies a receipt-backed per-model, per-device recipe (explicit flags always win) and `sandrunes recipes` lists them. `--sampling auto` applies the manufacturer's sampling settings for recognized models. `--kv-policy <file>` loads a SHA-verified per-layer KV dtype policy, and `SANDRUNES_KV_AUTO_POLICY` plans one per request behind a KLD gate.
- **Speculative decoding.** `--draft-model`, `--spec-type`, `--spec-draft-place auto|second-gpu|cpu`, and `--spec-draft-adapt` add a drafter, place it on a spare GPU or the CPU, and adapt its draft length to the live acceptance rate. `--draft-vocab-limit` caps the drafter's vocabulary without touching target verification. `python3 -m tools.sandrune.drafter_catalog match` tells you which drafter families are verified for your target model and prints the serve flags.
- **Diagnose and plan.** `sandrunes doctor` checks Vulkan, UMA, cache, and thermal health. `sandrunes advise <model.gguf>` recommends a quant, KV type, and context that fit. `sandrunes ceiling <model.gguf>` prints the exact tensor-level decode and speculative roofline ceiling on your device. `sandrunes recommend` estimates which models fit your hardware.
- **Quantize with a quality gate.** `sandrunes quantize <in.gguf> <out.gguf> --type Q4_K_M --imatrix-from <calibration.txt> --kld-gate` runs `llama-imatrix` calibration and `llama-quantize`, then measures the KLD against the base model; a failed gate exits non-zero and deletes the output. `python3 -m tools.sandrune.quant_planner` turns a size budget into per-tensor `--tensor-type` flags.
- **Chat, Code Mode, MCP, and Durable Harness.** `sandrunes chat [--session <id>]` is a unified local chat with `/help`, clean Ctrl-C handling, append-only JSONL session continuity (`~/.local/share/sandrune/sessions/`), and automatic routing into [Code Mode](tools/sandrune/code_mode.py) (RLIMITs plus seccomp-BPF, fail-closed) exposing `sr.peers()`, `sr.mesh_topology()`, `sr.mesh_split()`, and zero-token `sr.systemone()`. `mcp_bridge.py` enforces fail-closed `expected_state_hash` preconditions before tool RPCs, and `@swm_skill` compiles repeatable sandbox skills behind MDL, counterfactual, and first-violation auto-quarantine gates. See [Agentic Harness Patterns](docs/sandrune/AGENTIC-HARNESS-PATTERNS.md). [Local speech-to-text](tools/sandrune/local_stt.py) works on Android, iOS, the web UI (`127.0.0.1` and `localhost`), and the terminal UI with zero cloud calls.
- **Fleet Mesh and Pairing.** `sandrunes node` advertises this machine over LAN or Tailnet with a role (`serving`, `standby`, `rpc-worker`, `client-only`, `tailnet-peer`); `sandrunes peers --topology` (alias: `mesh`) lists live nodes. `sandrunes pair --role chat|admin` emits a capability-scoped `sandrunes://pair?...` URI consumed by Web GUI, iOS/iPadOS, and Android. `sandrunes router` serves one OpenAI- and Anthropic-compatible endpoint (`/v1/chat/completions`, `/v1/messages`, `POST /v1/systemone`, `GET /v1/mesh/status`, `GET/POST /api/sessions`) with KV-prefix affinity routing, thermal and link scoring, and failover before the first byte. `sandrunes split 20G` plans a `ggml-rpc` layer split across heterogeneous devices and `sandrunes serve --mesh-split` runs it. `sandrunes ui serve` auto-installs the default Web GUI bundle and supports responsive slide-over drawers and non-loopback Tailnet chat (`--tailnet`); `sandrunes-tui --view mesh` shows live topology in the terminal.

## Benchmarks

The numbers below are the `v0.8.0` fleet receipts (`08f1c76` against `v0.7.0` `01875f0`, uncontended runs) and are refreshed before each release. Late-December 2026 `N=12` paired pre-`v1.0` multi-vendor receipts across `NVIDIA L40S`, `Tesla T4x2`, `GTX 1060 6GB`, `Jetson Orin Nano`, `Apple M1 Pro` Honeykrisp `0x6f`, `AMD RDNA2`, `Apple M4`, and `Intel UHD Graphics (CML GT2)` are recorded in [BENCHMARKS.md](BENCHMARKS.md). Both columns are tokens per second; the full 6-machine, 7-GPU matrix, the Jetson Orin Nano CUDA results, and the per-kernel bandwidth receipts are in [BENCHMARKS.md](BENCHMARKS.md) and [docs/sandrune/HARDWARE.md#benchmarks](docs/sandrune/HARDWARE.md#benchmarks).

| GPU and driver | Weight format | Prompt (pp512) | Generation (tg64) | vs baseline |
| --- | --- | ---: | ---: | --- |
| Apple M1 Pro, Asahi Linux, Mesa Honeykrisp with AGX `0x6f` matrix cores | `Q4_K_M` | **390.37** | **31.00** | **2.42x** prompt vs stock Mesa |
| Apple M1 Pro, Asahi Linux, Mesa Honeykrisp with AGX `0x6f` matrix cores | `IQ4_XS` | **414.81** | **32.67** | **2.17x** prompt vs stock Mesa |
| Apple M4 MacBook Air, 24 GB, Metal | `IQ3_XXS` | **250.50** | **22.36** | **+11.8%** prompt vs `v0.7.0` |
| Apple M4 Mac Mini, 16 GB, Metal, `q4_0` KV cache | `Q4_K_M` | **966.39** (d=0) | **79.30** (d=2048) | Matches `f16` KV at 1/4 the KV memory |
| Steam Deck, AMD RDNA2, `RADV` | `IQ2_XXS` | **190.82** | **23.52** | **+21.1%** / **+10.5%** vs `v0.7.0` |
| Dell XPS 17, Intel UHD Gen9, `ANV` | `Q8_0` | **105.92** | **8.01** | **+13.1%** generation vs `v0.7.0` |

Per-kernel results from the same receipts: the Steam Deck decode kernels reach 95.4 to 98.5 percent of the Deck's measured 84.11 GB/s, the RTX 2060 Max-Q `Q5_K` decode kernel reads 243.92 GB/s (98.7 percent of measured copy bandwidth), and the M1 Pro `Q8_0` decode kernel reads 156.41 GB/s of a measured 167 GB/s. [SandRunes-Evolve](tools/sandrune/evolve/README.md) runs that search on your GPU: it tries different weight layouts and work divisions, checks each output, times each candidate, and exports the winners as a patch.

## What SandRunes changes

- **Vendor-tuned matmul and decode kernels.** Apple Silicon Linux gets Honeykrisp tiles for the AGX `0x6f` matrix cores (16-warp `128x128 BK=64` cooperative-matrix tiles plus `BN=8`/`BN=16` narrow tiles, with a scalar fallback on stock Mesa), NVIDIA Turing and newer get DP4A `MMVQ` and `cm1` paths, AMD RDNA2 gets wave64 `MMVQ`/`MMQ` and 9-quant MoE tiles, Intel Gen9 gets zero-spill SIMD8/16 tiles and an `i915` pending-work guard that ends silent 20-second hangs on long prefills, and Apple Metal gets Apple9 64x64 wide tiles and quantized-KV FlashAttention decode.
- **Weight layouts that read faster.** Lossless superblock SoA repacks (`Q1_0` SB8 popcount, `Q4_0`/`Q8_0`/`Q6_K`/`IQ4_NL`/`IQ3_XXS`/`IQ3_S`/`Q2_K`/`Q3_K`/`MXFP4` SB4/SB8/SB16) pack weights so each lane reads a full 128-bit vector; chunked async uploads on iGPUs repack on the way in.
- **Graph fusions.** Fused QKV and gate-up decode matvecs, RMSNorm and LayerNorm chains, SwiGLU, `ReLU^2`, SSM conv and `GATED_DELTA_NET` state writes into the recurrent cache, FlashAttention with partial grouped-query folding and a base-2 softmax, MoE `MUL_MAT_ID` and weighted expert reduction, and a crash-atomic pipeline cache that stays valid across restarts.
- **Memory that fits.** Zero-Bounce UMA loading (`posix_fadvise` plus `madvise(MADV_DONTNEED)`, `--load-mode dio`) avoids double residency on 16 GB machines; `--cache-ram auto`, `--ple-memory`, `--state-type`, per-layer SKVP/SPH KV policies, `q8_0`/`q4_0`/`iq4_nl` KV caches, and a protected-LRU prompt cache with exact token matching keep long sessions within budget.
- **More tokens per weight read.** Thirteen speculative decoding types (`draft-eagle3`, `draft-mtp`, `draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-lilicorr`, ngram and suffix-retrieval drafters), shared target/draft buffers, adaptive draft length, and drafter placement on a second GPU or CPU.
- **Sparse, recurrent, and memory-augmented models.** Per-layer MoE expert `k` schedules, confidence-gated expert-k, a MoE cache with CPU share and predictive prefetch, `.kloop` recurrent loop adapters for LFM2 and MiniCPM5, CPU-resident `.keng` Engram v2 lookup tables with zero VRAM cost, Nemotron-H expert padding, and Metal `ssm_conv` and GDN chunked prefill.
- **Verification that runs before every merge.** `python3 tools/sandrune/preflight_check.py` runs the 17/17 formal suite (Z3 models of the `0x6f` register rules, `Q1_0` popcount identity, and `IQ4_XS` prescale; BFS models of the pipeline cache and mesh gate; SymPy and Hypothesis fuzzers), the consolidated invariant verifier (`tools/sandrune/verifiers/verify_invariants.py`, replacing 30 prior standalone scripts) plus `verify_agx_pipeline.py`, `verify_prefill_fusion.py`, and 7 C++/Vulkan feature verifiers under `tests/`, `pyflakes`, PKGBUILD, version and doc sync, and the leak scan across public docs. The [verification guide](docs/sandrune/HARDWARE.md#verification) lists the on-hardware gates (`test-backend-ops` sweeps, ABBA benchmarks under `SANDRUNE_PROF=1`).

Everything above is default-on only where it won on the target hardware. Every other path sits behind an opt-in flag or a vendor-scoped guard, and the experiments that lost are recorded in [docs/sandrune/HARDWARE.md#rejected-experiments](docs/sandrune/HARDWARE.md#rejected-experiments) and [docs/sandrune/FALSIFICATIONS.md](docs/sandrune/FALSIFICATIONS.md).

## Beyond the desktop

- **Mobile** · Build the [iOS and iPadOS Metal library](mobile/ios/build_xcframework.sh) or the [Android Vulkan library](mobile/android/build_android.sh). Both include native UI components, Fleet Mesh discovery and `sandrunes://pair` pairing, Stop/Cancel generation controls, `.keng` sibling import, persisted runtime settings, and local dictation so phones and tablets can drive a remote server with zero on-device model weights.
- **Bare metal** · The [UEFI runtime](baremetal/README.md) runs a Llama model on the CPU with no operating system; [x86-64 and ARM64 tests](https://github.com/KyaniteLabs/SandRunes/pull/44) run in QEMU. The [Steam Deck GPU path](baremetal/docs/STEAMDECK-BAREMETAL.md) is experimental; the Steam Deck results above use Linux and Vulkan.
- **Local API** · Build `llama-server` and follow the [server guide](tools/server/README.md). Keep a local server bound to `127.0.0.1`.

## Contributing

Found a slowdown? [Report it](https://github.com/KyaniteLabs/SandRunes/issues/new/choose) with the GPU, driver, OS, model filename, commit, command, and both benchmark runs. Remove private paths before sharing.

For patches, see [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), and the [review checklist](docs/sandrune/REVIEW-CHECKLIST.md). The [docs hub](docs/sandrune/INDEX.md) maps every engineering question to the file or command that answers it, and [CHANGELOG.md](CHANGELOG.md) records the `v0.10.3` release notes.

SandRunes builds on [llama.cpp](https://github.com/ggml-org/llama.cpp), [PrismML](https://github.com/PrismML-Eng/llama.cpp), [FITQ](https://github.com/Morrowmake/fitq), [NeuralSplice / OECP-1.0](https://github.com/joshuaswarren/neuralsplice), [Mesa](https://gitlab.freedesktop.org/mesa/mesa), and [Asahi Linux](https://asahilinux.org/). [Credits and AI disclosure](docs/sandrune/HARDWARE.md#credits-and-ai-disclosure) · [NOTICE](NOTICE) · [MIT license](LICENSE)
