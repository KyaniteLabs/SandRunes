<p align="center">
  <img src="assets/sandrunes-hero.png" alt="SandRunes by KyaniteLabs" width="800">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/sandrune/INDEX.md">Docs</a> ·
  <a href="https://github.com/KyaniteLabs/SandRunes/releases/tag/v0.9.0">v0.9.0</a> ·
  <a href="LICENSE">MIT</a>
</p>

# SandRunes

**SandRunes is a [llama.cpp](https://github.com/ggml-org/llama.cpp) fork for running local language models on Apple, AMD, NVIDIA and Intel GPUs.** It tunes the Vulkan, Metal and CUDA code that reads model weights and computes each token. Use your existing GGUF files with `llama-cli`, `llama-bench` and `llama-server`.

It started with a 16 GB M1 Pro MacBook Pro running Omarchy Linux. How much faster could it run a model before the hardware became the limit? In [v0.4.0](https://github.com/KyaniteLabs/SandRunes/releases/tag/v0.4.0), we compared one-bit Bonsai 27B with upstream llama.cpp. Generation went from **6.03 to 15.53 tokens/s** on the stock Mesa driver.

Then we tried a Steam Deck and both GPUs in a Dell XPS 17, the NVIDIA RTX 2060 Max-Q and Intel UHD Gen9. One of the biggest gains on the Deck came from [turning an optimization off](https://github.com/KyaniteLabs/SandRunes/pull/21).

On a 24 GB M4 MacBook Air, we could see the difference between reading a prompt and writing an answer. [Tuning Qwen4 on KosmicKrisp](docs/sandrune/receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md) took prompt processing from **29.91 to 57.95 tokens/s**. Generation barely changed, from 8.49 to 8.50 tokens/s.

## Quick start

For Linux or macOS, install Git, a C++ compiler, CMake, Make or Ninja, and a Vulkan SDK with `glslc`, the Vulkan loader, Vulkan headers and SPIR-V headers. On Linux, use your GPU's Vulkan driver. On macOS, this example uses MoltenVK or KosmicKrisp. See the [Windows build guide](docs/build.md#vulkan) for Visual Studio instructions.

```bash
git clone https://github.com/KyaniteLabs/SandRunes.git
cd SandRunes
cmake -S . -B build-sandrune -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON
cmake --build build-sandrune --parallel 3 --target llama-cli llama-bench
export SANDRUNE_BIN_DIR="$PWD/build-sandrune/bin"
"$SANDRUNE_BIN_DIR/llama-bench" --list-devices
```

Pick a device from the list and a GGUF chat model that fits in memory. Set both values in the same shell.

```bash
GPU=Vulkan0
MODEL="$HOME/models/your-model.gguf"
"$SANDRUNE_BIN_DIR/llama-cli" -m "$MODEL" -dev "$GPU" -ngl 99 -c 2048 -n 64 -st \
  -p "Why do GPUs need so much memory bandwidth?"
```

### Measure your GPU

Run the same model twice with one command using Python 3.11 or newer.

```bash
python3 tools/sandrune/sandrune bench "$MODEL" --device "$GPU" --pp 512 --tg 64 --reps 3 --compare-stock
```

Compare **`pp512`** for processing a 512-token prompt and **`tg64`** for generating a 64-token answer. Both report tokens per second.

`--compare-stock` disables selected optimizations in the same binary. For a comparison with another build, use `--baseline-bin` and the directory containing its `llama-bench`. If your GPU is missing, run `python3 tools/sandrune/sandrune doctor`.

## Benchmarks

### Running a model

Our [v0.8.0 benchmarks](BENCHMARKS.md) cover **6 machines / 7 GPU targets** (`08f1c76` vs `v0.7.0` `01875f0`, uncontended runs with prod services paused and restored). Both speed columns show tokens per second.

| Hardware and driver | Model and weight format | KV / depth | Prompt (pp512) | Generation (tg64) | vs Stock Mesa / v0.7.0 |
| --- | --- | --- | ---: | ---: | --- |
| Apple M1 Pro, 16 GB, Asahi Linux (`0x6f` / stock Mesa) | Qwen3-4B Q4_K_M | f16 / 0 | **390.37** / **217.26** | **31.00** / **30.59** | **2.42x** `0x6f` / **+34.8%** scalar vs Stock Mesa |
| Apple M1 Pro, 16 GB, Asahi Linux (`0x6f` / stock Mesa) | MiniCPM5-15B-A2.5B IQ4_XS | f16 / 0 | **414.81** / **205.21** | **32.67** / **31.61** | **2.17x** `0x6f` / **+8.8%** `tg64` vs Stock Mesa |
| Apple M1 Pro, 16 GB, Asahi Linux (`0x6f` / stock Mesa) | LFM2.5-24B-A2B Q3_K_XL | f16 / 0 | **347.94** / **180.40** | **32.42** / **32.62** | **2.12x** `0x6f` / **+20.0%** `tg64` vs Stock Mesa |
| Apple M1 Pro, 16 GB, Asahi Linux (`0x6f` / stock Mesa) | Qwen4-35B-A3B IQ2_XXS-192E | f16 / 0 | **231.49** / **128.73** | **20.15** / **19.58** | **2.03x** `0x6f` / **+42.4%** `tg64` vs Stock Mesa (14.15 -> 20.15) |
| Apple M1 Pro, 16 GB, Asahi Linux (`0x6f` / stock Mesa) | Bonsai-27B Q1_0 | f16 / 0 | **61.99** / 46.16 | **16.77** / **16.42** | **+32.8%** `pp512` / **+6.5%** `tg64` vs Stock Mesa |
| Steam Deck, 16 GB, AMD RDNA2 (`RADV`) | Qwen4-35B-A3B IQ2_XXS-192E | f16 / 0 | **190.82** | **23.52** | **+21.1%** `pp512` / **+10.5%** `tg64` vs v0.7.0 |
| Steam Deck, AMD RDNA2 (`RADV`) | MiniCPM5-15B-A2.5B IQ4_XS | f16 / 0 | **291.14** | **35.57** | **+6.5%** `tg64` vs v0.7.0 |
| Steam Deck, AMD RDNA2 (`RADV`) | Gemma4-E4B-it Q4_K_M | f16 / 0 | **415.67** | **23.46** | **+7.5%** `tg64` vs v0.7.0 |
| Apple M4 MacBook Air, 24 GB, Metal | Qwen4-35B-A3B-GSQ-RCO IQ3_XXS | q8_0 / 0 | **250.50** | **22.36** | **+11.8%** `pp512` vs v0.7.0 |
| Apple M4 Mac Mini, 16 GB, Metal | LFM2.5-8B-A1B Q4_K_M | q4_0 / 2048 | **966.39** (d=0) | **79.30** (d=2048) | Matches `f16` KV at 1/4 KV memory |
| Apple M4 Mac Mini, 16 GB, Metal | Bonsai-27B Q1_0 | f16 / 0 | **68.95** | **20.30** | Cooled Apple9 1-bit (`Q3_K` n=1 **+67.1%**) |
| Dell XPS 17, Intel UHD Gen9 (`ANV`) | LFM2.5-1.2B Q8_0 | f16 / 0 | **105.92** | **8.01** | **+13.1%** `tg64` vs v0.7.0 |
| Dell XPS 17, Intel UHD Gen9 (`ANV`) | Bonsai-27B Q1_0 | f16 / 0 | **5.66** | **2.92** | Completes 27.6 TFLOPs cleanly (`i915` fix, 288 GFLOP/s)* |

*Intel UHD honesty note: our earlier `v0.7.0` table listed `25.49 t/s` for `Bonsai-27B Q1_0` on Intel UHD Gen9; `SANDRUNE_PROF=1` bisect proved that pre-PR #116 runs silently died at Intel `i915`'s 20-second kernel hangcheck (`ErrorDeviceLost`, `512 / 20.3s`). SandRunes `v0.8.0` drains pending work so all 27.6 TFLOPs finish cleanly without GPU resets. See [BENCHMARKS.md](BENCHMARKS.md) for the full matrix, Jetson Orin Nano `sm_87` CUDA gains (`+266.6%` FP8, `+70.2%` Q5_1, `+67.2%` Q4_0), and official sampling settings.*

### Finding the hardware limit

During generation, a GPU often spends much of its time reading weights. We measure how fast each device can move data, then time the individual operations that use it. These tests isolate one part of inference. They don't predict whole-model speed.

| Device | What changed | Measured result |
| --- | --- | --- |
| [Steam Deck · AMD RDNA2](https://github.com/KyaniteLabs/SandRunes/pull/47) | Tuned single-token matrix operations for seven weight formats | 95.4% to 98.5% of the Deck's measured 84.11 GB/s |
| [Dell XPS · RTX 2060 Max-Q](https://github.com/KyaniteLabs/SandRunes/pull/46) | Tuned the Q5_K decode kernel | 226.97 to 243.92 GB/s, or 98.7% of measured copy bandwidth. The v0.7.0 Q5_K prefill kernel reached 11.38 TFLOPS |
| [Dell XPS · Intel UHD Gen9](https://github.com/KyaniteLabs/SandRunes/pull/51) | All 18 tuned configurations ran without register spills | The eight-column Q4_K test took 8.84 ms, down from 15.74 ms |
| [MacBook Pro · M1 Pro](https://github.com/KyaniteLabs/SandRunes/pull/55) | Tuned the Q8_0 decode kernel on Honeykrisp | 156.41 GB/s against a measured 166.9 to 167.1 GB/s |

[SandRunes-Evolve](tools/sandrune/evolve/README.md) tries different ways to lay out weights and divide the work across threads. It checks the output and times each candidate on the target GPU. You can use the tuned kernels without running the search.

[Hardware reference and kernel results](docs/sandrune/HARDWARE.md#benchmarks) · [Experiments that slowed things down](docs/sandrune/HARDWARE.md#rejected-experiments) · [How we measure bandwidth](tools/sandrune/bench_memory_roof.py)

## Running locally

The [CLI setup guide](docs/sandrune/HARDWARE.md#additional-setup) shows how to install the `sandrune` command. These options ship in v0.9.0.

- [`sandrune recommend`](tools/sandrune/sandrune) estimates which models fit your hardware.
- [`sandrune recipes`](tools/sandrune/serve_recipes.py) lists receipt-backed per-model/per-device serve recipes, and [`sandrune serve --recipe auto`](tools/sandrune/serve_recipes.py) applies one automatically (explicit flags still win).
- [`sandrune ceiling`](tools/sandrune/roofline_ceiling.py) prints the exact tensor-level decode and speculative roofline ceiling for a GGUF on your device.
- [`sandrune serve --cors-origins`](tools/sandrune/sandrune) pins the server's CORS origins; loopback binds default to `localhost` so the DNS-rebinding and CSRF guards stay on.
- [`sandrune serve --share` & `sandrune peers --topology`](tools/sandrune/mesh.py), [`sandrune node`](tools/sandrune/mesh_node.py), [`sandrune router`](tools/sandrune/mesh_router.py), and [`sandrune split` / `serve --mesh-split`](tools/sandrune/mesh_split.py) auto-discover LAN and Tailnet devices by role (`serving`, `standby`, `rpc-worker`, `client-only`, `tailnet-peer`), route chat with failover and SSE telemetry in the opt-in Web GUI (`sandrune ui serve --tailnet`) and TUI (`sandrune-tui --view mesh`), plan heterogeneous `ggml-rpc` layer splits (blocking DERP relays by default), and work from iOS/iPadOS and Android without loading a local model on your phone.
- [`sandrune serve --sampling auto`](BENCHMARKS.md#official-manufacturer-sampling-parameters-mid-december-2026) picks the manufacturer's sampling settings for recognized models.
- [Code Mode](tools/sandrune/code_mode.py) runs restricted Python with `sandrune code`.
- [Local speech-to-text](tools/sandrune/local_stt.py) lets you dictate on Android, in the web UI and in the terminal UI. Dictation processes audio in memory without cloud calls, saved recordings or transcript logs.
- [PRO-KV v2](src/llama-kv-cache.cpp) centers keys before rotary position encoding for single-sequence MiniCPM5 MoE inference. Set `SANDRUNE_PRO_KV=1` to opt in.

## Beyond the desktop

- **Mobile** · Build the [iOS and iPadOS Metal library](mobile/ios/build_xcframework.sh) or the [Android Vulkan library](mobile/android/build_android.sh). Both include native UI components.
- **Bare metal** · The [UEFI runtime](baremetal/README.md) runs a Llama model on the CPU without an operating system. [x86-64 and ARM64 tests](https://github.com/KyaniteLabs/SandRunes/pull/44) run in QEMU. The [Steam Deck GPU path](baremetal/docs/STEAMDECK-BAREMETAL.md) is experimental. The Deck results above use Linux and Vulkan.
- **Local API** · Build the `llama-server` target and follow the [server guide](tools/server/README.md). Keep a local server bound to `127.0.0.1`.

## Contributing

Found a slowdown? [Report it](https://github.com/KyaniteLabs/SandRunes/issues/new/choose) with the GPU, driver, OS, model filename, commit, command and both benchmark runs. Remove private paths before sharing.

For patches, see [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md) and the [review checklist](docs/sandrune/REVIEW-CHECKLIST.md). The [verification guide](docs/sandrune/HARDWARE.md#verification) covers the 17/17 core checks, additional verifiers and hardware tests.

SandRunes builds on [llama.cpp](https://github.com/ggml-org/llama.cpp), [PrismML](https://github.com/PrismML-Eng/llama.cpp), [Mesa](https://gitlab.freedesktop.org/mesa/mesa) and [Asahi Linux](https://asahilinux.org/). [Credits and AI disclosure](docs/sandrune/HARDWARE.md#credits-and-ai-disclosure) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
