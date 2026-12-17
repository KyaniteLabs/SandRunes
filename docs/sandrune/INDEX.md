# SandRunes Engineering Docs Hub: Cross-Vendor Vulkan, Evolve & Bare-Metal AI Inference

Canonical documentation, driver RFC patches, `SandRunes-Evolve` kernel search, multi-platform & bare-metal guides, formal verification suites, and CLI/TUI control-plane references for **SandRunes** (`KyaniteLabs/SandRunes`, `v0.7.0`) across Apple Silicon (`M1`-`M4` Linux Honeykrisp & macOS MoltenVK/KosmicKrisp/Metal), NVIDIA Turing+, AMD RDNA2 (`RADV`), Intel UHD Gen9 (`ANV`), Windows, Android NDK, iOS/iPadOS, and OS-less Bare-Metal UEFI (`x86-64` & `ARM64` SMP).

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
| **How do I open the SandRunes terminal dashboard?** | [`tools/sandrune/sandrune-tui`](../../tools/sandrune/sandrune-tui) (alias: `sandrunes-tui`) | `tools/sandrune/sandrune-tui` or `tools/sandrune/sandrune-tui --once` |
| **How do I inventory models, serve safely in 16 GiB UMA, or add Waybar?** | [`tools/sandrune/recipes/README.md`](../../tools/sandrune/recipes/README.md), [`tools/sandrune/omarchy/waybar-sandrune.jsonc`](../../tools/sandrune/omarchy/waybar-sandrune.jsonc) | `sandrune models`, `sandrune advise <model.gguf>`, `sandrune serve <model.gguf> --alias <name> --dry-run`, `sandrune waybar` |
| **How do I benchmark vs stock Vulkan or profile GPU registers/spills?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune) | `sandrune bench <model.gguf> --compare-stock` and `sandrune prof <model.gguf>` (`SANDRUNE_PROF=1`) |
| **How do I accelerate `whisper.cpp` / `sd.cpp` with SandRunes?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune) | `sandrune preload [--coopmat] -- <command> [args...]` |
| **How do I package SandRunes on Arch / Omarchy?** | [`tools/sandrune/omarchy/PKGBUILD`](../../tools/sandrune/omarchy/PKGBUILD) | `makepkg -si` inside [`tools/sandrune/omarchy/`](../../tools/sandrune/omarchy) |
| **Where is the SandRunes C++/GLSL Vulkan backend source?** | [`ggml-vulkan.cpp`](../../ggml/src/ggml-vulkan/ggml-vulkan.cpp) | Repo root (`v0.7.0`) |

---

## Core Architecture & Engineering Documents

- **[SandRunes Benchmarks (`BENCHMARKS.md`)](../../BENCHMARKS.md)**: Clean mid-December 2026 mainstream model speeds across all 6 hardware targets (`Qwen4-35B-A3B` on 16 GB Steam Deck, M4 Metal vs MoltenVK vs KosmicKrisp, M1 Pro `0x6f`, M1 8 GB, Intel Gen9, RTX 2060), Steam Deck Arch vs Bare-Metal comparison, and official manufacturer sampling table.
- **[SandRunes README (`README.md`)](../../README.md)**: Cross-vendor headline results, `SandRunes-Evolve` overview, multi-platform & bare-metal support, architecture diagram, honest falsifications, verified benchmarks, and FAQ.
- **[Changelog (`CHANGELOG.md`)](../../CHANGELOG.md)**: Release history and `v0.7.0` engineering summary.
- **[Agent Guide (`AGENTS.md`)](../../AGENTS.md)**: Machine-first repo map, build/test/bench/formal commands, environment variable reference, and non-negotiable hardware invariants.
- **[SandRunes-Evolve Engine (`tools/sandrune/evolve/README.md`)](../../tools/sandrune/evolve/README.md)**: Constrained MAP-Elites, `GF(2)` memory layout search, persistent ABBA/BAAB `vk_runner.cpp`, 5-fold CV Online Ridge surrogate, Kill Gate verification, and idempotent per-device patch export.
- **[Bare-Metal UEFI Mode (`baremetal/README.md`)](../../baremetal/README.md)** and **[Steam Deck Guide (`baremetal/docs/STEAMDECK-BAREMETAL.md`)](../../baremetal/docs/STEAMDECK-BAREMETAL.md)**: Freestanding `BOOTX64.EFI` and `BOOTAA64.EFI` OS-less LLM runtimes with SMP, strict W^X paging, PCIe ECAM/GPU probe, and native CPU Evolve.
- **[Apple Silicon Parity Blueprint (`MAC-PARITY-BLUEPRINT.md`)](MAC-PARITY-BLUEPRINT.md)**: Apple Silicon (`M1`-`M4`) block inventory, optimization levers, model matrix, and M1 Pro hardware receipts.
- **[Apple M4 Qwen4-35B-A3B Vulkan Receipt (`APPLE-M4-QWEN4-35B-PR58-RECEIPT.md`)](receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md)**: Live Apple M4 MacBook Air (`24 GiB`, `120.0 GB/s` LPDDR5X) MoltenVK and KosmicKrisp ABBA receipts and `1,004/1,004` targeted parity (`43d211b` vs `ee95055`, merged `e62d5da`).
- **[Mesa Honeykrisp `VK_KHR_cooperative_matrix` RFC (`MESA-HONEYKRISP-COOPMAT-RFC.md`)](MESA-HONEYKRISP-COOPMAT-RFC.md)** and **[13-file Patch (`mesa-honeykrisp-coopmat-rfc.patch`)](patches/mesa-honeykrisp-coopmat-rfc.patch)**: AGX `0x6f` hardware matrix architecture, Z3-proven 32-lane bijection, separate-prefix build guide, and `drm/asahi` Zero-Bounce UMA analysis.
- **[Vulkan & Fusion Review Checklist (`REVIEW-CHECKLIST.md`)](REVIEW-CHECKLIST.md)**: Reviewer gates for custom Vulkan SoA storage layouts, graph fusions, and two-sided FP16 bounds.

---

## CLI, TUI, Verification & Packaging

- **[`tools/sandrune/sandrune`](../../tools/sandrune/sandrune)** (alias: [`sandrunes`](../../tools/sandrune/sandrunes)): Multi-GPU cross-platform control-plane CLI (`doctor`, `models`, `advise`, `waybar`, `bench`, `prof`, `serve`, `preload`, `bootstrap`, `baremetal`, `ui`).
- **[`tools/sandrune/sandrune-tui`](../../tools/sandrune/sandrune-tui)** (alias: [`sandrunes-tui`](../../tools/sandrune/sandrunes-tui)) & **[`tools/sandrune/ui_server.py`](../../tools/sandrune/ui_server.py)**: Pure-stdlib `curses` Silica Reticle dashboard (`--once` headless snapshot mode, Braille standing-wave renderer, vendor-agnostic `hwmon`/`nvidia-smi`/Darwin telemetry, active units, model inventory) plus strictly opt-in `sandrune ui` localhost web GUI.
- **[`tools/sandrune/verify_formal.py`](../../tools/sandrune/verify_formal.py)** and **[`tools/sandrune/preflight_check.py`](../../tools/sandrune/preflight_check.py)**: `14/14` core formal/property checks (`10` Z3 SMT models covering `0x6f`, `Q1_0`, `IQ4_XS` `1/16` prescale, `COOPMAT_STAGE_ALIAS_BUF_A`, `COOPMAT_B_ROW_MAJOR`, and DP4A `uvec4`; `55`-state BFS `VkPipelineCache` check; `2` SymPy checks; `2,500` Hypothesis CLI fuzz cases) plus `10` standalone Z3/SymPy/Hypothesis verifiers (`verify_fwht_kq.py`, `verify_q4_0_sb8.py`, `verify_q5_0_fp16.py`, `verify_iq3_dp4a.py`, `verify_mxfp4_sb16.py`, `verify_batch3.py`, `verify_gdn_chunk16.py`, `verify_agx_pipeline.py`, `verify_vk_fusion.py`, `verify_qwen4_1m_wins.py`) and compiled-SPIR-V verification under [`tools/sandrune/verify_spirv/`](../../tools/sandrune/verify_spirv).
- **[`tools/sandrune/omarchy/`](../../tools/sandrune/omarchy)** and **[`tools/sandrune/recipes/`](../../tools/sandrune/recipes/README.md)**: Waybar/Hyprland drop-ins, Arch `PKGBUILD` (`v0.7.0`), and 16 GiB MacBook TOML presets.

---

## Verified Cross-Vendor Highlights (`v0.7.0`)

- **Apple Silicon Linux (M1 Pro Honeykrisp):** `25,721 / 25,721` x2 all-op `test-backend-ops` PASS (stock Mesa `26.3.1` & `0x6f` `Mesa 27.0-dev`); `Bonsai-27B-Q1_0` `15.53 t/s` (`2.58x` vs upstream `6.03 t/s`, stock Mesa); `0x6f` `128x128 BK=64` dense `MUL_MAT` up to `2.70 TFLOPS` (`q4_0`) / `2.62 TFLOPS` (`q8_0`); `n=1` decode roof `89.1%-96.5%` (`q8_0` `156.4 GB/s`, `0` spills); Zero-Bounce UMA `0 / 67,117` duplicate cached pages.
- **Apple Silicon macOS (M1 & M4 MoltenVK / KosmicKrisp):** M1 matches native Metal (`95.5%-106.4%` empirical roof where `>100%` reflects L2/SLC cache residency vs cold STREAM; `96.3%-101.8%` of Metal on KosmicKrisp, `+87.6%` KK `pp512`, `+22.6%` MVK `tg64`, `20,950/20,950` PASS); M4 reaches `+59.4% pp512 / +12.2% tg64` & `+394.1%` GDN (MVK) and `+93.8% pp512` (KK) on `Qwen4-35B-A3B-GSQ-RCO Q3_K` with `1,004/1,004` targeted checks PASS ([PR #58 receipt](receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md)) and `8,456/8,456` `MUL_MAT`+`ID` x2 drivers (`1f8fa00`).
- **NVIDIA Turing (RTX 2060 Max-Q):** Evolved `cm1` `Q6_K +64.4%` (`9.25 TF`), `Q5_K +74.3%` (`11.38 TF`), `Q5_K` `n=1` `243.92 GB/s` (`98.7%` roof), default fused `SWIGLU_Q5_K +17.6%`, partial GQA FA `1.49x-3.24x`, and expert-aware MoE up to `+95.6%`.
- **AMD RDNA2 (Steam Deck `RADV`):** Evolved `q3_K +12.2%`, `q5_K +10.0%` (`81.1 GB/s`), `8/10` quants at `91.1%-93.7%` of `88.0 GB/s` LPDDR5 spec (`95.4%-99.5%` empirical roof, `0` VGPR spills, `952a089`), and `IQ4_NL` MMQ `+79.9%` (`2.51 TF`, `a378a90`).
- **Intel UHD Gen9 (CML GT2 `ANV`):** Zero-spill (`0:0` GRF) decode across all tuned pipelines, default fused `SWIGLU_IQ4_NL +12.6%` (`0 B` scratch), partial GQA FA `1.19x-2.16x` (`0:0` spills), and MoE `35/35` wins up to `+188.7%`.
- **Multi-Platform & Bare-Metal:** Native Windows Vulkan, Android NDK (`arm64-v8a` JNI/AAR + `adb` Evolve), iOS/iPadOS (`Metal` XCFramework + SwiftPM + Jetsam guard), and QEMU-verified `x86-64`/`ARM64` SMP UEFI (`0.000e+00` NMSE across `1` vs `4` cores).
