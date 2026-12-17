<p align="center">
  <img src="assets/sandrunes-hero.png" alt="SandRunes by KyaniteLabs" width="800">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/sandrune/INDEX.md">Docs</a> ·
  <a href="https://github.com/KyaniteLabs/SandRunes/releases/tag/v0.7.0">v0.7.0</a> ·
  <a href="LICENSE">MIT</a>
</p>

# SandRunes

**SandRunes is a [llama.cpp](https://github.com/ggml-org/llama.cpp) fork for running local language models on Apple, AMD, NVIDIA and Intel GPUs.** It tunes the Vulkan code that reads model weights and computes each token. Use your existing GGUF files with `llama-cli`, `llama-bench` and `llama-server`.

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

Our [mid-December 2026 benchmarks](BENCHMARKS.md) cover **5 machines / 6 GPU targets**. The Dell has two GPUs. We ran models on its Intel GPU and used earlier kernel measurements for the RTX 2060 below.

These runs used `e3b5c8f` (after v0.7.0). Both speed columns show tokens per second. Depth counts tokens already in the KV cache.

| Hardware and driver | Model and weight format | KV / depth | Prompt (pp512) | Generation (tg64) |
| --- | --- | --- | ---: | ---: |
| M4 MacBook Air, 24 GB, MoltenVK | Qwen4-35B-A3B-GSQ-RCO IQ3_XXS | iq4_nl / 4096 | 98.50 | 13.56 |
| Steam Deck, 16 GB, RADV | Qwen4-35B-A3B IQ2_XXS-192E | f16 / 0 | 157.68 | 21.31 |
| Steam Deck, RADV | MiniCPM5-15B-A2.5B IQ4_XS | f16 / 0 | 286.27 | 33.77 |
| Steam Deck, RADV | Qwen3.5-9B Q4_K_M | f16 / 0 | 143.31 | 13.74 |
| M1 Pro, 16 GB, Asahi Linux with `0x6f` | Qwopus3.5-4B-Coder-MTP Q4_K_M | f16 / 0 | 334.52 | 26.97 |
| M1 Pro, Asahi Linux with `0x6f` | LFM3-1.7B Q4_K_M | f16 / 0 | 957.39 | 58.61 |
| M1 Mac mini, 8 GB, Metal / MoltenVK / KosmicKrisp | Qwen3.5-4B Q4_K_M | f16 / 0 | 212.72 / 142.97 / 118.24 | 19.19 / 12.65 / 15.96 |
| Dell XPS 17, Intel UHD Gen9, ANV | LFM3-1.7B Q4_K_M | f16 / 0 | 37.45 | 10.79 |
| Dell XPS 17, Intel UHD Gen9, ANV | Bonsai-27B Q1_0 | f16 / 0 | 25.49 | 3.58 |

The Deck fit all 10.27 GiB of the 192-expert Qwen4 weights on the GPU. See [BENCHMARKS.md](BENCHMARKS.md) for the full matrix, long-context tests and official sampling settings.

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

The [CLI setup guide](docs/sandrune/HARDWARE.md#additional-setup) shows how to install the `sandrune` command. These options include features added to main after v0.7.0.

- [`sandrune recommend`](tools/sandrune/sandrune) estimates which models fit your hardware.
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

For patches, see [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md) and the [review checklist](docs/sandrune/REVIEW-CHECKLIST.md). The [verification guide](docs/sandrune/HARDWARE.md#verification) covers the 14/14 core checks, additional verifiers and hardware tests.

SandRunes builds on [llama.cpp](https://github.com/ggml-org/llama.cpp), [PrismML](https://github.com/PrismML-Eng/llama.cpp), [Mesa](https://gitlab.freedesktop.org/mesa/mesa) and [Asahi Linux](https://asahilinux.org/). [Credits and AI disclosure](docs/sandrune/HARDWARE.md#credits-and-ai-disclosure) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
