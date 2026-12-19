# SandRunes Engineering Docs Hub: Cross-Vendor Vulkan, Evolve & Bare-Metal AI Inference

Canonical documentation, driver RFC patches, `SandRunes-Evolve` kernel search, multi-platform & bare-metal guides, formal verification suites, and CLI/TUI control-plane references for **SandRunes** (`KyaniteLabs/SandRunes`, `v0.9.0`) across Apple Silicon (`M1`-`M4` Linux Honeykrisp & macOS Metal/MoltenVK/KosmicKrisp), NVIDIA Turing+ & Jetson Orin `sm_87`, AMD RDNA2 (`RADV`), Intel UHD Gen9 (`ANV`), Windows, Android NDK, iOS/iPadOS, and OS-less Bare-Metal UEFI (`x86-64` & `ARM64` SMP).

> **Agent-First Manifest:** See [`docs/sandrune/llms.txt`](llms.txt) or the repo-root [`llms.txt`](../../llms.txt) for an `llmstxt.org`-formatted map of SandRunes documents, patches, verifiers, and recipes.

---

## Quick-Lookup Table (Questions to Exact Files & Commands)

| Question | Exact File(s) | Exact Command / Env |
| :--- | :--- | :--- |
| **How do I enable Apple AGX `0x6f` matrix cores on Linux?** | [`MESA-HONEYKRISP-COOPMAT-RFC.md`](MESA-HONEYKRISP-COOPMAT-RFC.md), [`mesa-honeykrisp-coopmat-rfc.patch`](patches/mesa-honeykrisp-coopmat-rfc.patch) | `HK_ENABLE_COOPMAT=1` + `VK_DRIVER_FILES=~/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json`, or `sandrune bench --coopmat <model>` |
| **How do I run `SandRunes-Evolve` or calibrate my GPU's true DRAM roof?** | [`tools/sandrune/evolve/README.md`](../../tools/sandrune/evolve/README.md), [`tools/sandrune/bench_memory_roof.py`](../../tools/sandrune/bench_memory_roof.py) | `python3 -m tools.sandrune.evolve self-test` and `python3 tools/sandrune/bench_memory_roof.py --device 0` |
| **How do I build or QEMU-test OS-less Bare-Metal UEFI mode?** | [`baremetal/README.md`](../../baremetal/README.md), [`baremetal/docs/STEAMDECK-BAREMETAL.md`](../../baremetal/docs/STEAMDECK-BAREMETAL.md) | `python3 tools/sandrune/sandrune baremetal build --arch x86_64 --out /tmp/bm-out` (`--arch aarch64` / `--target steamdeck`) |
| **How do I build for Android NDK or iOS/iPadOS?** | [`mobile/android/build_android.sh`](../../mobile/android/build_android.sh), [`mobile/ios/build_xcframework.sh`](../../mobile/ios/build_xcframework.sh) | `./mobile/android/build_android.sh --ndk "$ANDROID_NDK_HOME"` or `./mobile/ios/build_xcframework.sh` |
| **Where are the Z3, BFS, SymPy, Hypothesis & SPIR-V proofs?** | [`tools/sandrune/verify_formal.py`](../../tools/sandrune/verify_formal.py), [`tools/sandrune/preflight_check.py`](../../tools/sandrune/preflight_check.py) | `python3 tools/sandrune/preflight_check.py` (`14/14` core checks + `10` standalone verifiers) |
| **Where is the Vulkan shader & fusion review checklist?** | [`REVIEW-CHECKLIST.md`](REVIEW-CHECKLIST.md) | Required before landing custom Vulkan layouts, fusions, or FP16 bounds |
| **How do I check Vulkan, UMA, cache & thermal health?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune) (alias: `sandrunes`) | `sandrune doctor --coopmat` |
| **How do I discover Tailnet nodes, route chat, or split a model across devices?** | [`mesh.py`](../../tools/sandrune/mesh.py), [`mesh_node.py`](../../tools/sandrune/mesh_node.py), [`mesh_router.py`](../../tools/sandrune/mesh_router.py), [`mesh_split.py`](../../tools/sandrune/mesh_split.py) | `sandrune node`, `sandrune peers --topology`, `sandrune router`, `sandrune split 20G`, `sandrune serve --mesh-split`, `sandrune ui serve --tailnet` |
| **How do I open the SandRunes terminal dashboard?** | [`tools/sandrune/sandrune-tui`](../../tools/sandrune/sandrune-tui) (alias: `sandrunes-tui`) | `tools/sandrune/sandrune-tui` or `tools/sandrune/sandrune-tui --once --view mesh` |
| **How do I inventory models, serve safely in 16 GiB UMA, or add Waybar?** | [`tools/sandrune/recipes/README.md`](../../tools/sandrune/recipes/README.md), [`tools/sandrune/omarchy/waybar-sandrune.jsonc`](../../tools/sandrune/omarchy/waybar-sandrune.jsonc) | `sandrune models`, `sandrune advise <model.gguf>`, `sandrune serve <model.gguf> --alias <name> --dry-run`, `sandrune waybar` |
| **How do I benchmark vs stock Vulkan or profile GPU registers/spills?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune) | `sandrune bench <model.gguf> --compare-stock` and `sandrune prof <model.gguf>` (`SANDRUNE_PROF=1`) |
| **How do I accelerate `whisper.cpp` / `sd.cpp` with SandRunes?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune) | `sandrune preload [--coopmat] -- <command> [args...]` |
| **How do I package SandRunes on Arch / Omarchy?** | [`tools/sandrune/omarchy/PKGBUILD`](../../tools/sandrune/omarchy/PKGBUILD) | `makepkg -si` inside [`tools/sandrune/omarchy/`](../../tools/sandrune/omarchy) |
| **Where is the SandRunes C++/GLSL Vulkan backend source?** | [`ggml-vulkan.cpp`](../../ggml/src/ggml-vulkan/ggml-vulkan.cpp) | Repo root (`v0.9.0`) |

---

## Core Architecture & Engineering Documents

- **[SandRunes Benchmarks (`BENCHMARKS.md`)](../../BENCHMARKS.md)**: Clean mid-December 2026 mainstream model speeds across all 6 hardware targets (`Qwen4-35B-A3B` on 16 GB Steam Deck, M4 Metal vs MoltenVK vs KosmicKrisp, M1 Pro `0x6f`, M1 8 GB, Intel Gen9, RTX 2060), Steam Deck Arch vs Bare-Metal comparison, and official manufacturer sampling table.
- **[SandRunes README (`README.md`)](../../README.md)**: Cross-vendor headline results, `SandRunes-Evolve` overview, multi-platform & bare-metal support, architecture diagram, honest falsifications, verified benchmarks, and FAQ.
- **[Changelog (`CHANGELOG.md`)](../../CHANGELOG.md)**: Release history and `v0.9.0` engineering summary.
- **[Agent Guide (`AGENTS.md`)](../../AGENTS.md)**: Machine-first repo map, build/test/bench/formal commands, environment variable reference, and non-negotiable hardware invariants.
- **[SandRunes-Evolve Engine (`tools/sandrune/evolve/README.md`)](../../tools/sandrune/evolve/README.md)**: Constrained MAP-Elites, `GF(2)` memory layout search, persistent ABBA/BAAB `vk_runner.cpp`, 5-fold CV Online Ridge surrogate, Kill Gate verification, and idempotent per-device patch export.
- **[Bare-Metal UEFI Mode (`baremetal/README.md`)](../../baremetal/README.md)** and **[Steam Deck Guide (`baremetal/docs/STEAMDECK-BAREMETAL.md`)](../../baremetal/docs/STEAMDECK-BAREMETAL.md)**: Freestanding `BOOTX64.EFI` and `BOOTAA64.EFI` OS-less LLM runtimes with SMP, strict W^X paging, PCIe ECAM/GPU probe, and native CPU Evolve.
- **[Apple Silicon Parity Blueprint (`MAC-PARITY-BLUEPRINT.md`)](MAC-PARITY-BLUEPRINT.md)**: Apple Silicon (`M1`-`M4`) block inventory, optimization levers, model matrix, and M1 Pro hardware receipts.
- **[Apple M4 Qwen4-35B-A3B Vulkan Receipt (`APPLE-M4-QWEN4-35B-PR58-RECEIPT.md`)](receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md)**: Live Apple M4 MacBook Air (`24 GiB`, `120.0 GB/s` LPDDR5X) MoltenVK and KosmicKrisp ABBA receipts and `1,004/1,004` targeted parity (`43d211b` vs `ee95055`, merged `e62d5da`).
- **[Mesa Honeykrisp `VK_KHR_cooperative_matrix` RFC (`MESA-HONEYKRISP-COOPMAT-RFC.md`)](MESA-HONEYKRISP-COOPMAT-RFC.md)** and **[13-file Patch (`mesa-honeykrisp-coopmat-rfc.patch`)](patches/mesa-honeykrisp-coopmat-rfc.patch)**: AGX `0x6f` hardware matrix architecture, Z3-proven 32-lane bijection, separate-prefix build guide, and `drm/asahi` Zero-Bounce UMA analysis.
- **[Vulkan & Fusion Review Checklist (`REVIEW-CHECKLIST.md`)](REVIEW-CHECKLIST.md)**: Reviewer gates for custom Vulkan SoA storage layouts, graph fusions, and two-sided FP16 bounds.

---

## CLI, TUI, Verification & Packaging

- **[`tools/sandrune/sandrune`](../../tools/sandrune/sandrune)** (alias: [`sandrunes`](../../tools/sandrune/sandrunes)): Multi-GPU cross-platform control-plane CLI (`code`, `chat`, `mcp`, `node`, `router`, `rpc`, `split`, `doctor`, `models`, `recommend`, `advise`, `recipes`, `ceiling`, `waybar`, `bench`, `prof`, `serve`, `peers`, `preload`, `bootstrap`, `baremetal`, `ui`).
- **[`mesh.py`](../../tools/sandrune/mesh.py), [`mesh_node.py`](../../tools/sandrune/mesh_node.py), [`mesh_router.py`](../../tools/sandrune/mesh_router.py), [`mesh_split.py`](../../tools/sandrune/mesh_split.py)**: Tailnet/LAN role discovery (`serving`, `standby`, `rpc-worker`, `client-only`, `tailnet-peer`), `_sandrune-node._tcp` beacon daemon, prefix-affinity failover SSE router, and heterogeneous `ggml-rpc` layer split planner.
- **[`tools/sandrune/sandrune-tui`](../../tools/sandrune/sandrune-tui)** (alias: [`sandrunes-tui`](../../tools/sandrune/sandrunes-tui)) & **[`tools/sandrune/ui_server.py`](../../tools/sandrune/ui_server.py)**: Pure-stdlib `curses` Silica Reticle dashboard (`--once` / `--view mesh`, Braille standing-wave renderer, telemetry, active units, model inventory) plus opt-in `sandrune ui serve [--tailnet]` web GUI with Mesh Command Deck.
- **[`tools/sandrune/verify_formal.py`](../../tools/sandrune/verify_formal.py)** and **[`tools/sandrune/preflight_check.py`](../../tools/sandrune/preflight_check.py)**: `14/14` core formal/property checks (`10` Z3 SMT models covering `0x6f`, `Q1_0`, `IQ4_XS` `1/16` prescale, `COOPMAT_STAGE_ALIAS_BUF_A`, `COOPMAT_B_ROW_MAJOR`, and DP4A `uvec4`; `206`-state BFS `VkPipelineCache` check; `2` SymPy checks; `2,500` Hypothesis CLI fuzz cases) plus `10` standalone Z3/SymPy/Hypothesis verifiers (`verify_fwht_kq.py`, `verify_q4_0_sb8.py`, `verify_q5_0_fp16.py`, `verify_iq3_dp4a.py`, `verify_mxfp4_sb16.py`, `verify_batch3.py`, `verify_gdn_chunk16.py`, `verify_agx_pipeline.py`, `verify_vk_fusion.py`, `verify_qwen4_1m_wins.py`) and compiled-SPIR-V verification under [`tools/sandrune/verify_spirv/`](../../tools/sandrune/verify_spirv).
- **[`tools/sandrune/omarchy/`](../../tools/sandrune/omarchy)** and **[`tools/sandrune/recipes/`](../../tools/sandrune/recipes/README.md)**: Waybar/Hyprland drop-ins, Arch `PKGBUILD` (`v0.9.0`), and 16 GiB MacBook TOML presets.

---

## Verified Cross-Vendor Highlights (`v0.8.0`)

- **Apple Silicon Linux (M1 Pro Honeykrisp, `08f1c76`):** `1,360/1,360` `MUL_MAT_ID` PASS; `Qwen3-4B Q4_K_M` `pp512` `161.1` (Stock Mesa) -> `217.3 t/s` (`+34.8%` `v0.8.0` stock Mesa scalar) -> `390.4 t/s` (`2.42x` `0x6f`), `tg64` `26.2 -> 31.0 t/s` (`+18.4%`); `MiniCPM5-15B IQ4_XS` `414.8 t/s` `pp512` (`2.17x`) / `32.7 t/s` `tg64`; `LFM2.5-24B-A2B Q3_K` `347.9 t/s` `pp512` (`2.12x`) / `32.6 t/s` `tg64` (`+20.0%`); `Qwen4-35B-A3B IQ2_XXS` `231.5 t/s` `pp512` (`2.03x`) / `20.2 t/s` `tg64` (`+42.4%`); `Bonsai-27B Q1_0` `62.0 t/s` `pp512` (`+32.8%`) / `16.8 t/s` `tg64`.
- **Apple Silicon macOS (M4 Air 24G & M4 Mac Mini 16G Metal `Apple9`):** `9,786/9,786` (`MUL_MAT` + `MUL_MAT_ID` + `FLASH_ATTN_EXT`) PASS on both machines; `Q3_K` `n=1` decode `+67.1%` (`510.3 -> 305.3 us`); quantized-KV FlashAttention decode `+77.3%` (`q4_0 kv=2048 nb=4`) / `+52.9%` (`q4_0 kv=4096 nb=4`) / `+29.9%` (`q8_0 kv=4096 nb=4`); `Qwen4-35B-A3B IQ3_XXS` `+11.8% pp512` (`224.0 -> 250.5 t/s`); `Bonsai-27B Q1_0` `69.0 pp512 / 20.3 tg64` on M4 Mac Mini.
- **AMD RDNA2 (Steam Deck `RADV`, `08f1c76`):** `1,372/1,372` `MUL_MAT_ID` PASS; `10/10` real-model cells positive vs `v0.7.0`: `Qwen4-35B-A3B IQ2_XXS` `157.5 -> 190.8 t/s` `pp512` (`+21.1%`) / `21.3 -> 23.5 t/s` `tg64` (`+10.5%`), `MiniCPM5-15B IQ4_XS` `33.4 -> 35.6 t/s` (`+6.5%`), `Gemma4-E4B` `21.8 -> 23.5 t/s` (`+7.5%`), `Qwen3.5-4B` `+6.5%`, `Qwen3.5-9B` `+5.2%`.
- **NVIDIA Jetson Orin Nano Super (`sm_87` 8-SM CUDA) & Turing (RTX 2060 Max-Q):** Orin Nano `2,936/2,936` `MUL_MAT` PASS (`12/12` `m=45` odd-M) + universal `mmvq.cu` `nrows_x` bounds & 64-bit pointer rebase (`0` `nvcc` warnings across `sm_75/80/87/89`), `F8_E4M3 N=1 +266.6%`, `Q5_1 N=8 +70.2%`, `Q4_0 N=8 +67.2%`, `Q4_1 N=8 +64.5%`, `IQ4_XS N=5 +45.3%`, `MXFP4 N=1 +29.9%`, `NVFP4 N=512 +19.4%`. RTX 2060 `Q5_K cm1` `11.38 TFLOPS`, `n=1` `243.92 GB/s` (`98.7%` roof).
- **Intel UHD Gen9 (CML GT2 `ANV`):** `1,372/1,372` `MUL_MAT_ID` PASS; `LFM2.5-1.2B Q8_0` `tg64` `+13.1%` (`7.08 -> 8.01 t/s`); `i915` pending-work guard eliminates silent 20s `ErrorDeviceLost` hangs on long 27B prefills (`Bonsai-27B Q1_0` completes all 27.6 TFLOPs cleanly at `281-288 GFLOP/s`, `5.53-5.66 t/s`).
- **UI, Mobile, Evolve & Bare-Metal:** SandRunes v6.0 Obsidian Basalt Silica palette, iPad/tablet Command Deck, animated 15fps photolithographic ASCII backdrop across Web/TUI/iOS/Android, local STT, universal blind CUDA Evolve (`--backend auto`), and QEMU-verified `x86-64`/`ARM64` SMP UEFI (`0.000e+00` NMSE).
