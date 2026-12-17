# AGENTS.md — SandRunes (`KyaniteLabs/sandrune`)

Machine-first guide for AI coding agents working on **SandRunes** (Apple Silicon Linux LLM/VLM/Audio inference engine built on `llama.cpp` + Mesa Honeykrisp Vulkan 1.4 + AGX `0x6f` matrix cores).

If `AGENTS.local.md` exists at the repository root, read it first (git-ignored, takes precedence).

---

## Quick Commands

```bash
cmake -B build-sandrune -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build-sandrune -j 3
VK_DRIVER_FILES=~/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json HK_ENABLE_COOPMAT=1 ./build-sandrune/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT_ID
python3 tools/sandrune/preflight_check.py
sandrune doctor --coopmat && sandrune-tui --once
```

## 1. Repository Map (SandRunes-Specific Files)

| Path | Responsibility |
| :--- | :--- |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Core Vulkan backend: Honeykrisp tuning (auto GPU core detection, 16-warp `128x128 BK=64` `0x6f` `l_warptile`, 8-warp `128x64 BK=32` `l_warptile_id`, 8-warp `128x32 BK=32` (`WM=16, WN=32`) `m_warptile_id`, 4-warp `64x16` `s_warptile`, `sg2_nr4`/`sg2_nr6` K-quant + `Q8_0`/`Q4_0`/`F16` decode, `MMID_BATCH`, `tpe` tile fix, `prefer_f16_b`, FA short-KV `split_k` clamp), multi-vendor tuning (NVIDIA Turing+ `DP4A MMVQ` `rows=4` + `uvec4 packed128` `Q4_K`/`Q5_K` + `Q3_K` zero-`i2f` + `K>=2048` + `max_tpe=2`, AMD RDNA2 `fp16: dot2` selective `MMVQ`, Intel non-DP4A `nr=8` `Q4_K`/`Q5_K`), `Q1_0_SB8` native `mul_mm` 3-regime dispatch, RMSNorm/SSM-conv graph fusions (`RMS_NORM_SANDWICH`, `ADD_RMS_NORM_MUL`, `SSM_CONV_MUL`, `SSM_CONV` `{64,1}` `n_t=1`), `VK_KHR_push_descriptor`, race-free atomic `VkPipelineCache`, `SANDRUNE_PROF=1` |
| `ggml/src/ggml-vulkan/ggml-vulkan-common.h` | Shared Vulkan helpers, Honeykrisp detection, device-aware `ggml_vk_use_mul_mat_vec_id` |
| `ggml/src/ggml-vulkan/ggml-vulkan-types.h` | Device capability flags (`mul_mat_l`, `mul_mat_id_l`, pipeline cache state) |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp` & `mul_mm_funcs.glsl` | Hoisted `cache_b_col`, Row-Major `buf_b_rm` (1 coalesced `vec2` `coopMatLoad`), `coopmat_stage` aliased onto `buf_a` for `f16acc` (`32.0 KiB` exact at `BK=64`), `loadc_b < BN` bounds guard, single-`uvec4` zero-`i2f` `Q4_K` and FP16 `Q8_0` `load_a_to_shmem` |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q2_k.comp` .. `q6_k.comp`, `mul_mat_vec.comp`, `types.glsl` | 8-lane 128-bit `uvec4` `Q4_K`/`Q5_K` (`115.1` / `108.0 GB/s`), zero-`i2f` `unpackFloat2x16` `Q2_K`/`Q3_K`/`Q8_0`, unhoisted `Q4_0`, `IQ4_NL` pair-LUT, 16-lane `pack32` `Q6_K`, portable `gl_Subgroup*` (`0` spills) |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q1_0_pc.comp` | Default `Q1_0` Zero-`pcw` Two's-Complement Bit-Plane Popcount matvec shader (SB8 `144 B`) |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_q1_0_pc.comp` | `Q1_0` batched matmul popcount shader (`n >= GGML_VK_Q1_0_MM_MIN_N`, outer-loop-`c` `sh_p` reuse for `50+ t/s` `Bonsai-27B` `pp512`) |
| `ggml/src/ggml-vulkan/vulkan-shaders/quantize_q1_0_planes.comp` | Activation bit-plane packing shader for `Q1_0` (`B=4/6/8`) |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q1_0_lut4.comp` | Opt-in (`GGML_VK_Q1_0_LUT4=1`) T-MAC 4-bit LUT TG-SRAM shader (falsified vs Popcount; keep opt-in) |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq1_0.comp` | Multi-subgroup BitNet b1.58 `TQ1_0` matvec shader |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq2_0.comp` | Multi-subgroup BitNet `TQ2_0` matvec shader |
| `src/llama-model-loader.cpp` | Zero-Bounce UMA `posix_fadvise(POSIX_FADV_DONTNEED)` across both `mmap` and `read()` paths |
| `src/models/kyanite_engram_v2.hpp` | Zero-VRAM CPU-resident `.keng` Engram v2 lookup runtime (`KYANITE_ENGRAM_PATH`) |
| `src/models/lfm2moe.cpp`, `src/models/minicpm5-moe.cpp` & `src/models/models.h` | `.kloop` v2 recurrent loop state (`LFM2_LOOP_ADAPTER`, `LFM2_LOOP_PASSES`, `MINICPM5_LOOP_ADAPTER`), per-layer MoE `k(l)` schedule (`MINICPM5_LAYER_K_SCHEDULE`), and GPU-native cross-pass expert repulsion (`MINICPM5_LOOP_REPULSION_BETA`) |
| `tools/sandrune/sandrune` | Multi-GPU cross-platform control-plane CLI (`code`, `doctor`, `models`, `recommend`, `advise`, `waybar`, `bench`, `prof`, `serve` with `--device`, `--moe-k-schedule`, `--loop-repulsion-beta`, live VRAM/GTT guard, `preload`; alias: `tools/sandrune/sandrunes`) |
| `tools/sandrune/code_mode.py` | Pi-style sandboxed Python Code Mode runtime (POSIX RLIMITs + Linux x86_64/aarch64 seccomp BPF + AST/builtin allowlist + JSON-RPC typed `sr` SDK + local `llama-server` agent loop) |
| `tools/sandrune/sandrune-tui` | Zero-dependency Python `curses` TUI with live Recommend summary + interactive `c`-key Code Mode overlay (`--once` headless mode supported; alias: `tools/sandrune/sandrunes-tui`) |
| `tools/sandrune/verify_formal.py` | 4-method formal verification suite (Z3 SMT, BFS model checker, SymPy, Hypothesis) |
| `tools/sandrune/preflight_check.py` | Deterministic pre-PR guardrail (`verify_formal.py`, `pyflakes`, `PKGBUILD`, dash/ASCII/version/doc sync) |
| `docs/sandrune/REVIEW-CHECKLIST.md` | Reviewer checklist for custom Vulkan storage layouts, graph fusions, two-sided FP16 bounds, and multi-seat reviews |
| `docs/sandrune/MAC-PARITY-BLUEPRINT.md` | Silicon block inventory, roadmap, and live hardware receipts |
| `docs/sandrune/MESA-HONEYKRISP-COOPMAT-RFC.md` | AGX `0x6f` hardware ISA spec, `VK_KHR_cooperative_matrix` design, `drm/asahi` status |
| `docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch` | 13-file (`+543/-5` LOC) Mesa 27.0 Honeykrisp `VK_KHR_cooperative_matrix` patch |

---

## 2. Exact Commands (Build, Test, Bench, Formal Verify)

### Build SandRunes (Vulkan + Shared Libs)

```bash
cmake -B build-sandrune \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DBUILD_SHARED_LIBS=ON
cmake --build build-sandrune -j "$(nproc)"
```

### Run Backend Operator Correctness (`test-backend-ops`)

```bash
# Stock Honeykrisp
./build-sandrune/bin/test-backend-ops test -b Vulkan0

# With isolated Mesa 27.0 AGX 0x6f coopmat ICD (full 25,721-op matrix)
VK_DRIVER_FILES="$SANDRUNE_COOPMAT_ICD" HK_ENABLE_COOPMAT=1 \
  ./build-sandrune/bin/test-backend-ops test -b Vulkan0

# Targeted op subsets
VK_DRIVER_FILES="$SANDRUNE_COOPMAT_ICD" HK_ENABLE_COOPMAT=1 \
  ./build-sandrune/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT
VK_DRIVER_FILES="$SANDRUNE_COOPMAT_ICD" HK_ENABLE_COOPMAT=1 \
  ./build-sandrune/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT_ID
VK_DRIVER_FILES="$SANDRUNE_COOPMAT_ICD" HK_ENABLE_COOPMAT=1 \
  ./build-sandrune/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT
```

### Run Formal Verification Suite (`14 / 14` Checks)

```bash
uv run --no-project --with z3-solver --with hypothesis --with sympy python3 tools/sandrune/verify_formal.py
```

### Benchmark & Profile

```bash
# Dense MUL_MAT roofline (m=4096, n=512, k=14336)
VK_DRIVER_FILES="$SANDRUNE_COOPMAT_ICD" HK_ENABLE_COOPMAT=1 \
  ./build-sandrune/bin/test-backend-ops perf -b Vulkan0 -o MUL_MAT -p "type_a=q8_0,type_b=f32,m=4096,n=512,k=14336"

# Real-model A/B vs stock + power telemetry
sandrune bench --coopmat --compare-stock /path/to/model.gguf --pp 512 --tg 64 --reps 2

# Unserialized GPU timestamps + AGX register/spill stats
sandrune prof --coopmat --filter mul_mat /path/to/model.gguf
```

### Build Isolated Mesa Honeykrisp `0x6f` ICD (Never Touch `/usr`)

```bash
meson setup build-hk -Dplatforms=wayland -Dgallium-drivers= -Dvulkan-drivers=asahi \
  -Dbuildtype=release --prefix="$HOME/.local/opt/mesa-hk-coopmat"
ninja -C build-hk -j 4 && ninja -C build-hk install
```

---

## 3. Complete Environment Variable Reference

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `HK_ENABLE_COOPMAT` | unset (`0`) | Mesa Honeykrisp opt-in guard exposing `VK_KHR_cooperative_matrix` (`8x8x8` native + `16x16x16` tiled via AGX `0x6f`) |
| `VK_DRIVER_FILES` | system ICD | Points Vulkan loader at isolated `asahi_icd.aarch64.json` without modifying `/usr` |
| `SANDRUNE_COOPMAT` | unset (`0`) | Enables `--coopmat` by default in `sandrune` CLI subcommands |
| `SANDRUNE_COOPMAT_ICD` | CLI fallback | Overrides path to isolated Mesa `asahi_icd.aarch64.json` |
| `SANDRUNE_BIN_DIR` | auto-detect | Directory containing `llama-bench`, `llama-server`, `libggml-vulkan.so` |
| `SANDRUNE_PRO_KV` | `0` | Enables PRO-KV v2 pre-RoPE key mean centering + fused in-tile F32 FlashAttention RoPE add-back (MiniCPM5, single-sequence) |
| `SANDRUNE_PROF` | `0` | Enables hardware GPU timestamp profiling + AGX register/spill executable property stats |
| `SANDRUNE_MODELS_DIR` | unset | Override model directory scanned by `sandrune models` and `sandrune-tui` |
| `GGML_VK_AGX_ROLL_CM1` | `0` | Forces `ggml_vk_roll_bk_loop` on `0x6f` `cm1` pipelines (`0` keeps unrolled `BK=64`) |
| `GGML_VK_DISABLE_F16_B_MMV` | `0` | Disables `prefer_f16_b` FP16 B-vector staging on Honeykrisp |
| `GGML_VK_MOE_VEC_MAX_TPE` | `8` (AGX/non-coopmat) / `2` (discrete `KHR_coopmat`) | Avg tokens/expert threshold for `mul_mat_vec_id` vs `mul_mm_id` |
| `LFM2_ENGRAM_ADAPTER` | unset | Alternate env alias for `KYANITE_ENGRAM_PATH` |
| `MINICPM5_LOOP_PASSES` | unset | Loop pass count `T` for MiniCPM5 `.kloop` adapters |
| `MINICPM5_LAYER_K_SCHEDULE` | unset | Comma-separated per-layer MoE active expert counts `k(l)` (`1..1024`) for MiniCPM5 |
| `MINICPM5_LOOP_REPULSION_BETA` | unset (`0`) | Cumulative cross-pass MoE expert repulsion penalty `beta` (`0.0..100.0`) for MiniCPM5 `.kloop` (`T >= 2`) |
| `LFM2_LOOP_CD_OMEGA` | unset | Optional `.kloop` v2 residual damping coefficient |
| `LFM2_LOOP_ROUTER_DELTAS` | unset | Optional `.kloop` v2 per-pass MoE router delta toggle |
| `LFM2_LOOP_EARLY_EXIT` / `LFM2_LOOP_HALT_THRESH` | unset | Optional `.kloop` v2 adaptive early-exit threshold |
| `QWEN4_MTP_VOCAB_LIMIT` | unset | Optional vocab cap for Qwen4 MTP speculative head |
| `KYANITE_ENGRAM_VERIFY_SHA256` | `0` | Enforce SHA-256 verification when loading `.keng` tables |
| `SANDRUNE_PROF_FILTER` | `""` | Substring filter for `SANDRUNE_PROF=1` pipeline dump (e.g. `mul_mat_vec`) |
| `SANDRUNE_PIPELINE_CACHE` | `$XDG_CACHE_HOME/sandrune/vk_pipeline_cache_<uuid>.bin` | Overrides persistent disk `VkPipelineCache` path |
| `SANDRUNE_DISABLE_PIPELINE_CACHE` | `0` | Disables disk `VkPipelineCache` load/save |
| `SANDRUNE_PUSH_DESCRIPTORS` | auto on Honeykrisp | Forces `VK_KHR_push_descriptor` on |
| `SANDRUNE_DISABLE_PUSH_DESCRIPTORS` | `0` | Disables `VK_KHR_push_descriptor` |
| `SANDRUNE_DISABLE_UMA_FADVISE` | `0` | Disables Zero-Bounce UMA `posix_fadvise(POSIX_FADV_DONTNEED)` in `llama-model-loader.cpp` |
| `GGML_VK_DISABLE_AGX_TUNING` | `0` | Disables Honeykrisp AGX tile/subgroup/MoE `tpe`/`prefer_f16_b` tuning (used by `--compare-stock`) |
| `GGML_VK_AGX_CORES` | auto | Overrides detected AGX GPU core count for dispatch heuristics |
| `GGML_VK_AGX_SMALL_M_LARGE` | `1` | Keeps small-M Honeykrisp dispatch heuristic active (`0` for A/B) |
| `GGML_VK_AGX_ID_BK` | `32` | Honeykrisp MoE `m_warptile_id`/`l_warptile_id` K-tile (`32` default; `64` opt-in for A/B) |
| `GGML_VK_DISABLE_COOPMAT` | `0` | Forces scalar fallback even when `VK_KHR_cooperative_matrix` is advertised |
| `GGML_VK_DISABLE_MMID_BATCH` | `0` | Disables auto-enabled `group_experts_small` MoE batching on Honeykrisp |
| `GGML_VK_ENABLE_MMID_BATCH` | auto on Honeykrisp | Forces `MMID_BATCH` on |
| `GGML_VK_Q1_0_POPCNT` / `GGML_VK_DISABLE_Q1_0_POPCNT` | enabled (`1`) | Controls `Q1_0` Zero-`pcw` Bit-Plane Popcount path (`0` / `1` disables) |
| `GGML_VK_DISABLE_Q1_0_SB8` | `0` | Disables 8-block Superblock SoA (`144 B`) repacking for `Q1_0` |
| `GGML_VK_Q1_0_BITS` | `8` | Activation bit-plane count `B` (`4`, `6`, or `8`; `8` is Z3-proven bit-exact) |
| `GGML_VK_Q1_0_LUT4` | `0` | Opt-in T-MAC 4-bit LUT TG-SRAM kernel (`2.31x` slower than Popcount on AGX) |
| `GGML_VK_Q1_0_MM_MIN_N` | `9` (AGX) / `7` (other) | Minimum `n` threshold for `mul_mm_q1_0_pc.comp` |
| `GGML_VK_Q1_0_CM_MIN_N` | `128` (AGX) / `32` (`KHR_coopmat`) | Minimum `n` threshold for `Q1_0_SB8` native `mul_mm` `KHR_coopmat` path |
| `LFM2_LOOP_ADAPTER` / `MINICPM5_LOOP_ADAPTER` | unset | Path to `.kloop` v2 recurrent loop adapter |
| `LFM2_LOOP_PASSES` | model default | Number of recurrent loop passes `T` (`1..16`) |
| `KYANITE_ENGRAM_PATH` | unset | Path to zero-VRAM CPU-resident `.keng` Engram v2 table |
| `KYANITE_ENGRAM_THREADS` | auto | Worker thread count for CPU Engram v2 lookups |

---

## 4. Non-Negotiable Hardware & Engineering Invariants

Violating any invariant below causes silent numerical corruption, major regressions, crashes, or OOM kills:

1. **AGX `0x6f` Register Non-Overlap (`agx_register_allocate.c`):** Destination `D` must **NEVER** overlap `A` (`src[0]`) or `B` (`src[1]`). Early-kill is legal for `C` (`src[2]`) **only** when `C` is killed and disjoint from both `A` and `B` (preserving in-place `D == C`). `simd_matrix_fmadd32` requires even-aligned contiguous 32-bit register pairs (`assert_register_is_aligned`). Proven by Z3 Theorem 1.4.
2. **AGX `0x6f` `l_warptile` Rules on Honeykrisp:** Upstream's 4-warp (`WM=64, WN=64`) `128x128` tile spills AGX registers (`772 GFLOPS`). In `v0.5`, Honeykrisp uses a **16-warp (`512`-thread) `128x128 BK=64` (`WM=32, WN=32, PAD=0`, Row-Major `buf_b_rm`, `COOPMAT_STAGE_ALIAS_BUF_A` with `buf_a[max(BM*SHMEM_STRIDE, NUM_WARPS*(TM*TN/2))]` = `32.0 KiB` exact for `f16acc`, `l_align=64`)** `l_warptile` (`79` to `89` GPRs, `1,024` threads, `0` spills, `2.70 TFLOPS` `q4_0` / `2.62 TFLOPS` `q8_0` / `2.50 TFLOPS` `f16` / `2.48 TFLOPS` `q4_K`), a **4-warp `64x64 BK=64`** (`16.0 KiB`) `m_warptile`, and for MoE `MUL_MAT_ID` an **8-warp (`256`-thread) `128x32 BK=32`** (`10.1 KiB`) `m_warptile_id` and **8-warp `128x64 BK=32`** (`12.25 KiB`) `l_warptile_id`/`l_warptile_mmqid` (`tc_mm_id[2]` & `tc_mmq_id[2]`). MoE `BK=32` keeps shared memory `<= 16 KiB` (`2 WGs/core` occupancy) and wins symmetric ABBA on M1 `0x6f` (`n_mats=32, n_used=4, m=1792, k=2048`) by `+24.8%..+32.2%` on `q4_0`, `+28.1%..+37.9%` on `q8_0`, `+28.4%..+32.6%` on `q4_K`, and `+18.5%` on `q6_K` at `n=256..512` (`GGML_VK_AGX_ID_BK=64` remains opt-in for A/B). `create_mm_pipelines` and `ggml_vk_matmul_shmem_support` clamp `BK=64 -> 32` for `f32acc` (`128x128`, where `coopmat_stage` adds `16 KiB` = `16*8*8*4`? Note: `8x8` = `4 KiB` on AGX `TM=8,TN=8`, `16 KiB` on `16x16`) and LUT quants (so all 11 LUT quants keep `mul_mat_l = true` at `BK=32`, hitting `2.52 TFLOPS` `mxfp4` / `2.50 TFLOPS` `iq4_xs`). **NEVER** enable `mul_mat_l` for `GGML_TYPE_BF16`, **NEVER** remove `!defined(DATA_A_BF16)` or the `max(...)` size guard from `COOPMAT_STAGE_ALIAS_BUF_A`, and keep the `loadc_b + l < BN` guard in `mul_mm.comp` (proven by Z3 Models 1.7–1.8).
3. **Keep Per-Quant Matvec Dispatch & Portable Subgroup Invariants:** `Q4_K`/`Q5_K` use 8-lane 128-bit `uvec4` (`sg_mult=2, nr=4` for `i==0` & `id` and `LARGE`, `nr=2` for `i>0`; `Q4_K` high nibbles MUST use `0x54005400u` + `-64.0`, never `0x64006400u` + `* 0.0625`, to prevent FP16 `Inf`/`NaN` overflow on SwiGLU outliers); `Q3_K` uses zero-`i2f` (`sg_mult=2, nr=6`); `Q2_K`/`Q8_0`/`Q4_0`/`IQ4_NL` use `sg_mult=2, nr=4`; `Q6_K` stays 16-lane `pack32` (`sg_mult=4, nr=2` — 8-lane `Q6_K` regresses `-22.7%` because `210 B` blocks are not 16-byte aligned); `DATA_A_F32` uses 128-bit `data_a_packed128` inside `iter_aligned_nonquant`; `RMS_NORM*` enables `rms_subgroups` on Honeykrisp. Always use `gl_SubgroupSize`/`gl_SubgroupID`/`gl_SubgroupInvocationID`/`gl_NumSubgroups` (never hardcoded `32`) under `USE_SUBGROUP_ADD_NO_SHMEM`. Keep `IQ4_XS` and `MXFP4` LUT loads hoisted (`unhoisting` regresses `-8%` to `-68%`).
4. **NEVER Break `VkPipelineCache` Crash-Atomicity or Swallow Errors:** Always serialize to `<path>.tmp.<pid>.<seq>`, flush/close, and `rename()` atomically under `pipeline_cache_mutex` using monotonic `pipeline_cache_gen` and post-rename `pipeline_cache_saved_gen = gen` (preventing lost-update races across concurrent pipeline builds); delete `.tmp.<pid>.<seq>` on any write/rename failure. On corrupt, 0-byte, or unwritable cache files, reset cleanly and never crash. Verified across 55 reachable states / 90 interleavings in `verify_formal.py`.
5. **NEVER Emit HTTP `429` or Mask Errors in Server / Tooling:** Surface real upstream/runtime errors cleanly; do not fabricate rate-limit responses or swallow cache/IO failures.
6. **NEVER Break `Q1_0` SB8 Alignment or Popcount Identity:** Every 8-block superblock is `8 * 16 B (qs) + 8 * 2 B (fp16 d) = 144 B` (`144n mod 16 == 0` for `uvec4` loads). Keep two's-complement bit-plane weights `2^b` (`b=0..6`) and `-128` (`b=7`). Proven by Z3 Theorem 1.3 and SymPy 3.1.
7. **NEVER Relax `sandrune` CLI Validation or Cgroup Bounds:** Keep `reject_control_chars`, `systemd_quote_arg` (`% -> %%`, `$ -> $$`), `validate_host`, and `1 <= MemoryHigh < MemoryMax < MemTotal` (`MemorySwapMax=256M`). Proven by Z3 Theorem 1.5 and 2,500 Hypothesis fuzz cases.
8. **NEVER Modify System `/usr` Mesa:** All `HK_ENABLE_COOPMAT=1` testing uses an isolated prefix + `VK_DRIVER_FILES`.

---

## 5. Known Falsifications (Do Not Re-Attempt Without New Silicon Evidence)

- **T-MAC LUT4 as default `Q1_0` kernel:** `2.31x` slower than Zero-`pcw` Popcount on AGX (TG-SRAM bank conflicts vs 1-cycle `bitCount()`).
- **4-warp (`WM=64, WN=64`) `128x128` `l_warptile` or `BF16` `mul_mat_l` on AGX `0x6f`:** Spills GPRs (`1.38 TFLOPS -> 772 GFLOPS`, `BF16`: `255` GPRs / `241` spills). Keep 16-warp `WM=32, WN=32` gated `i != GGML_TYPE_BF16`.
- **`flash_attn_cm1_flip` (`kvsep` / `direct`) & `FA_Q_IN_REGS=1` on AGX:** `kvsep` explodes to `255` GPRs / `227` spills (`-32.5%` on `pp512`, `294.4 -> 248.9 t/s` on `Qwen3-4B` `pp2048`); `direct` regressed `Qwen3-4B` `pp2048` (`294.4 -> 281.0 t/s`); `FA_Q_IN_REGS=1` hits `199` GPRs and runs flat.
- **8-lane `Q6_K`, unhoisted `IQ4_XS`/`MXFP4` LUTs, and 128-bit `F16` matvec:** 8-lane `Q6_K` regressed `511 -> 627 us` (`210 B` non-16B-aligned blocks); unhoisting `IQ4_XS` (`348 -> 376 us`) and `MXFP4` (`412 -> 691 us`) hurt LUT latency hiding; 128-bit `F16` matvec was flat (`1,214` vs `1,229 us`).
- **8-column SLM panel reshape on `buf_a`/`buf_b_rm` (`APPLY_SLM_A_RESHAPE` + `b_rm_index`):** Regressed `-0.8%` to `-1.6%` (`2.46` vs `2.50 TFLOPS` `f16`, `2.60` vs `2.62` `q8_0`, `2.45` vs `2.48` `q4_K`), proving AGX TG-SRAM is broadcast-friendly and div/mod index math hurts vs linear `k * B_RM_STRIDE + n`. Reverted cleanly.
- **`cache_a_row[4]` preload, `16x16x16` / `BK=16` / `WM=64,WN=32` `0x6f` tiles:** All lost to 16-warp `128x128 BK=64` + Row-Major `buf_b_rm` (`2.70 TFLOPS` `q4_0`, `2.62 TFLOPS` `q8_0`, `2.50 TFLOPS` `f16`, `2.48 TFLOPS` `q4_K`).
- **`Q1_0` `rm_pc=8`, `DMMV_WG_SIZE_LARGE` `wg=256`, `LARGE_MAX_M=10000`:** All regressed (`Q1_0` `-17.3%`, `Q4_K` `483` vs `361 us`, `Qwen3-4B` `23.4` vs `29.2 t/s`).
- **FP16 sign-select for `Q1_0`:** `2.15x` slower than Popcount; deleted.
- **70/30 CPU+GPU UMA split:** Bottlenecked by `6.70 t/s` CPU straggler math on shared UMA bus.
- **`VK_EXT_external_memory_host` in userspace Mesa:** Blocked in `drm/asahi` kernel (no `DRM_IOCTL_ASAHI_GEM_USERPTR` / Rust `mmu_interval_notifier`); Zero-Bounce UMA `posix_fadvise` + `--load-mode dio` is the live solution.
- **`v0.6.0` falsified experiments:** `MMID_BATCH` for `Q4_K`/`Q5_K` regressed `n=4..8` by `2.1x` on AGX; Honeykrisp `F32` `nr=4, mult=2` regressed `1,980 -> 3,760 us` (unlike `F16` which won `+3.6%`); 4-warp `128x32 BK=64` (`WM=32,WN=32`) regressed `tpe=32` by `55%` (use 8-warp `WM=16,WN=32`); clamping `Q4_K`/`Q5_K` short-K (`k < 4096`) to `SUBGROUP` regressed `Qwen3-4B` `tg64` (`29.16 -> 28.75 t/s`); compute-only `ggml_vk_sync_buffers` was flat with a cross-submit hazard; unhoisted `mul_mat_vecq` regressed RTX 2060 `q4_K`/`q5_K`.
- **`v0.7` Baseline 1 empirical falsification findings:**
  - *Type I (Silicon Wall):* `Q6_K_SB8` (`1,680 B`, nested struct `b[8]`) hits L1/L2 locality degradation in NVIDIA Turing `mul_mm` (`6.52 vs 9.55 TFLOPS` scalar, `9.11 TFLOPS -> 4.94 ms` `MMID`); gated OFF by default on NVIDIA (opt-in `GGML_VK_FORCE_Q6_K_SB8=1`) while winning strongly on Honeykrisp and Intel UHD.
  - *Type II (Resolved):* `Q4_0_SB8 v1`/`v2` `K_PER_ITER=32` regressed multi-col (`-30%..-67%`) & DP4A `n=1` (`-2.2%`), resolved via `Q4_0_SB8_K8` in `v2`/`v2.1`; `Q2_K`/`Q3_K` multi-col spill (`255 GPR / 55 spills` AGX, `54.94 ms` Intel UHD) resolved via phased half-block split + FP16 pre-mul (`64/64` & `512/512` bit-exact) + Honeykrisp `cast_y_f16` (`3.10x` AGX, `3.36x` Intel UHD); `IQ4_XS` unweighted `H64` (`v1`) regressed coding KLD `+28.94%` on imatrixed models due to channel outlier variance, resolved in `v2` via Cauchy-Schwarz pooled diagonal scaling (`0.059970` Mean KLD, `64/64` chunks won).
  - *Type II (Reverted):* `Q4_K`/`Q5_K` `NUM_COLS >= 4` phased B-split regressed `-27%..-50%` on Honeykrisp (`622.66 -> 936.61 us` `n=4`, `1,232.16 -> 2,477.65 us` `n=8`) because `cast_y_f16` was already active and `127/207` GPRs did not drop across `{}` scopes while B fetches doubled; cleanly reverted.
- **`v0.7` `IQ4_NL_SB8` empirical falsification findings:**
  - *Type II (Resolved):* `IQ4_NL_SB8` `K_PER_ITER=32` / `MMVQ_USE_HOIST=1` serialized 16-entry LUT dependencies and register pressure, regressing `n=1` on Honeykrisp `0x6f` (`354.09` vs `342.34 us`) and Intel UHD (`3,714.93` vs `3,601.27 us`) and `n=4/8` Turing DP4A (`393.56` vs `293.76 us`); resolved across `n=1..8` via `IQ4_NL_SB8_K8` (`K_PER_ITER=8`) plus `NUM_COLS <= 2u` `qws`/`ds` hoisting (`75` GPRs `0` spills, `304.64 us` `n=1` M1 `0x6f`, `2.74 ms`/`5.26 ms`/`16.62 ms` `n=1/4/8` Intel UHD, `180.66 us`/`269.59 us`/`457.66 us` RTX 2060 DP4A).
  - *Type II (Resolved):* Intel ANV `cast_y_f16` on AoS `IQ4_NL` regressed `n=8` (`53.69 -> 99.53 ms`) while accelerating `IQ4_NL_SB8` (`24.14 -> 16.62 ms`); gated `f16_b_type_intel` to `src0_soa == IQ4_NL_SB8` only.
- **`v0.7` cross-vendor roofline (`Beat 2`) empirical falsification findings:**
  - *Reverted FlashAttention probes:* `GGML_VK_AGX_FA_DOUBLE_BR=1` (`Br=32` prefill on Honeykrisp `0x6f`) hit `203` GPRs (up from `143`) and regressed `-17.7%..-45.5%` (`hsk=64 nr=1`: `29,655 -> 35,747 us`; `hsk=128 nr=1`: `46,465 -> 83,661 us`; `hsk=128 nr=8`: `364,718 -> 671,589 us`); `GGML_VK_INTEL_FA_STAGE=1` on Intel ANV `FA_SCALAR` regressed `-2.7x` (`f16 2,702 -> 7,690 us`, `q4_0 5,744 -> 15,474 us`, `q8_0 6,036 -> 15,741 us`); `GGML_VK_INTEL_FA_SG=1` on Intel ANV `FA_SCALAR` regressed `nr=1` `222.5 -> 237.0 us` and `nr=8` `1,440 -> 1,712 us`; `FA_COOPMAT1` `shmem_staging=1` for quantized KV on Honeykrisp `0x6f` regressed `nb=1` `-2.5%..-3.5%` (`q4_0 1,177 -> 1,220 us`, `q8_0 1,119 -> 1,148 us`); zero-`i2f` `flash_attn_dequant.glsl` regressed M1 `-1.5%..-3.2%` and ran flat on Intel ANV (`±1%`) with 24 scalar 16-bit loads/block + `197` GPRs dominating. All reverted cleanly.
  - *Reverted AGX `MXFP4` `n=1` `nr=4` (`agx_sg2_mult`):* Jumped from `71` to `95` GPRs on Honeykrisp `0x6f` and regressed `404.3 -> 543.36 us` (`-34.4%`); keep `agx_sg_mult*nr_mxfp4`.
  - *Reverted removing `sh_smask`/`sh_smask16` TG-SRAM tables:* Runtime `bitCount` + shifts in `mul_mat_vec_iq2_xs.comp`, `mul_mat_vec_iq2_s.comp`, and `mul_mat_vec_iq3_s.comp` regressed M1 `0x6f` `n=1` by `-20%..-40%`; keep `sh_smask`/`sh_smask16` and the `NUM_COLS==1` path while phasing `l=0..1` + hoisting sign XOR in `NUM_COLS > 1`.
  - *Type II (Resolved):* Intel ANV non-DP4A `nr=2` for `IQ2_XS`, `IQ2_S`, `IQ3_S`, and `MXFP4` with `cast_y_f16` exceeded Gen9's 128-GRF budget under SIMD16 at `n=8` (`273:560` spills on `iq2_xs` `60.0 ms`; `345:775` spills on `iq3_s` `81.6 ms` via `INTEL_DEBUG=cs`); capping `nr=1` at `n >= 5` (`i >= 4u`) while retaining `nr=2` at `n=3..4` resolved the `n=8` performance regression (`16.01 ms` `iq2_xs`, `24.91 ms` `iq2_s`, `14.45 ms` `iq3_s`, `16.60 ms` `mxfp4`) and reduced residual SIMD16 spills (`273:560 -> 136:276` on `iq2_xs`, `345:775 -> 129:285` on `iq3_s`).
  - *Type II (Resolved):* Pure `f16vec2` accumulation in `Q5_0` overflowed FP16 on extreme activations (`|B| >= 16,384`); direct FP32 promotion with `4x` loop unrolling initially spilled `85:180` / `79:201` on Intel Gen9 (`7.26 / 16.69 ms`). Resolved across all three vendors via overflow-safe FP32 `fma` with `f16vec2` weight temporaries, Gen9 `nr_q50` (`nr=2` at `n=3..4`, `nr=1` at `n>=5`), and disabling `4x` loop unrolling for `DATA_A_Q5_0` at `NUM_COLS >= 3u` (`mul_mat_vec.comp`), yielding `0` spills / `982.81 us` (`n=8`) on M1 `0x6f` and `1:2` / `4:8` spills:fills (`5.90 / 11.51 ms`) on Intel Gen9.
- **`v0.7` cross-vendor roofline (`Beat 3`) empirical falsification findings:**
  - *Reverted NVIDIA Turing `cm1` `BK=64` `nv_sb_id_l` MoE tile:* Consumed `36,352 B` shared memory (`> 49,152 / 2`, capping Turing to `1` CTA/SM vs `2` CTAs/SM), regressed `Q4_0_SB8 n=512` (`1,902.51 -> 1,993.64 us`), and gave only `+2.4%` on `128x8 n=256`. Replaced with `MM_WIDE_P16 ? 16u : 8u` (`19,456 B` SMEM = `2` CTAs/SM, `117` regs, `0` spills), flipping RTX 2060 `MUL_MAT_ID n=64` (`+2.0%` `mxfp4`, `+5.5%` `q4_0`) and dense `MUL_MAT mxfp4 n=512` (`+5.5%`, peak `12.58 TFLOPS`) to wins; remaining `32x4` MoE `n=256/512` gap (`-6.3% / -7.5%` vs AoS at `tpe=32/64 < BN=128`) is a Turing `BK=32` L2 sector-split ceiling.
  - *Resolved Intel Gen9 `MXFP4_SB16` `n=8` spill:* Without row streaming, `f16vec2` B accumulators spilled `89:270` (`26.86-28.65 ms` vs `15.46 ms` AoS). Adding `if (NUM_ROWS == 1u)` B-streaming in `mul_mat_vec.comp` restored Gen9 parity (`13.13-13.20 ms`, matching AoS `13.08-13.41 ms`).
  - *Resolved `MXFP4_SB16` `K_PER_ITER=32` multi-col spill & `e=254` zero-weight NaN:* Defaulting `MXFP4_SB16_K8` eliminated `K32` multi-col register spills (`17.95 / 43.16 ms` Gen9 `n=4/8`, `453.80 us` RTX 2060 `n=4`), and replacing `0xC8643210u` + `int`-cast `mxfp4_nib_val` with zero-`i2f` IEEE-754 bit construction emitting exact `0.0f` for `k==0` fixed `e=254` NaN (`0.0f * Inf`).
  - *Resolved Mesa KosmicKrisp mixed `binding=0` struct aliasing & `MMID_BATCH` regression:* Mixing `data_a[...]` (`uint8_t`-containing struct) and `data_a_packed*[...]` on `binding=0` caused KosmicKrisp mislowering (`iq3_s` `0/56` `MUL_MAT` & `0/23` `MUL_MAT_ID`, `iq1_m` `22/49`); eliminated all `data_a[...]` reads across the 7 affected IQ/TQ shaders (and kept `MXFP4_SB16` strictly uniform `packed16`/`u32`), and scoped default `MMID_BATCH` to `ggml_vk_is_honeykrisp` (`ggml-vulkan.cpp:11392`) after `AGX_TUNING=1` regressed M4 KosmicKrisp `iq3_xxs MUL_MAT_ID n=4/8` (`1,696.5 -> 2,396.5 us`, `3,375.6 -> 4,219.7 us`).
- **`v0.7` Beat 3 Batch 3 (`GATED_DELTA_NET` / `FLASH_ATTN_EXT` / KosmicKrisp IQ parity) empirical falsification findings:**
  - *Reverted `GGML_OP_GATED_DELTA_NET` in `ggml_vk_get_node_flops()`:* Assigning GDN node FLOPs triggered per-node `vkQueueSubmit` flushes (`908` submits instead of `10`), regressing RTX 2060 `n=512` `-65.9%` (`1,431 -> 4,189 us`).
  - *Resolved unsplit `gated_delta_net.comp` `sg=1` regression:* Declaring unused `shared sh_*[1]` arrays carved out `16 B` SMEM and altered compiler scheduling on `sg=1`, regressing RTX 2060 `n=512` `-12.3%` (`1,837.9 -> 2,063.72 us`); fixed by compile-time splitting (`#if USE_SLM_CHUNK`) into `_slm` / `_nocluster_slm` (`8,256 B`/`12,320 B` SMEM) while leaving non-SLM decode/small-`S_V` shaders `0 B` SMEM (`approximately flat` decode).
  - *Rejected alternative GDN subgroup counts:* NVIDIA Turing `sg=2` (`12` warps/SM cliff, `1,788` vs `1,445 us` `sg=8`) and Intel Gen9 `sg=32` (`12.4` vs `11.2 ms` `sg=16`) both trailed `sg=8` (NVIDIA) / `sg=16` (Intel).
  - *Reverted unsafe FlashAttention probes & stacking cliffs on scalar `FA`:* Intel Gen9 `split_k 4x` regressed `-5.2%`; unguarded NVIDIA `split_k 4x` at `KV=8192/10000` regressed `-7.8%..-23.0%`; `hsk=256` quantized `q8_0` `shmem_staging=1` pushed Turing shared memory to `32,688 B` (`1 CTA/SM`, `191` GPRs), regressing `kv=10000` `-11.7%` (`291.63 -> 330.12 us`); `4x split_k` at `hsk=256` also regressed register-limited `hsk=256` shapes (`F16 kv=16384`: `369.11 -> 394.90 us` with `shmem_staging=1`, `q8_0 kv=20000` at `191` GPRs: `554.11 -> 689.86 us`, `-24.5%`), resolved by restricting `hsk/hsv <= 256` `shmem_staging=1` explicitly to `F16`/`F32` KV (`device->fp16 && result.block_cols == 32`, excluding `BF16` and quantized KV) and guarding NVIDIA `FA_SCALAR` `4x split_k` with `std::max(HSK, HSV) <= 128` at `KV >= 16384`.
- **`Dec 2026` multi-vendor hardware sweep (PRs `#93`-`#109`) empirical falsification findings:**
  - *Rejected `mmv_row_groups` in `mul_mat_vec_iq2_xxs.comp` / `mul_mat_vec_iq4_xs.comp` / `mul_mat_vecq.comp` on Steam Deck RDNA2:* Doubling VGPR accumulators (`rows` + `temp` in `reduce_result_row_groups`) dropped RDNA2 occupancy and regressed `Qwen4-35B-A3B-IQ2XXS` `pp128` `-7.27%` (`71.24 -> 66.06 t/s`), `tg64` `-2.66%` (`21.83 -> 21.25 t/s`), and `iq2_xxs m=2048 n=8 k=512` `-20.9%` (`195.7 -> 236.6 us`), while `Q8_0 k=256` stayed flat because `Q8_1` MMVQ requires `k >= 2048`. Dropped cleanly.
  - *Rejected `simd_ballot` K-loop bit-plane pack, 8-entry ternary half-table LUT, `half` LUT overflow, and in-loop row branching in Apple Silicon Metal `Q1_0` matvec:* Running `simd_ballot` inside the K-loop regressed `Bonsai-27B-Q1_0` `tg64` (`9.42 -> 3.09 t/s`); 8-entry half-table LUT regressed (`3.37-4.69 t/s`) from conditional negation inside the hot loop; `if (r < args.ne01)` inside `FOR_UNROLL` regressed AGX unrolling `-17.5%` (`11.48 -> 9.47 t/s`); `half` 16-entry LUT hit `12.43 t/s` (`+31.5%`) but risked FP16 overflow above `65504` on F32 activations. Shipped 100% FP32-exact `float` 16-entry TG-LUT4 (`NSG=8, NR0=8, BLK=8, stride=17, 17,408 B`, branchless `min()`) in PR `#103` for `+20.2%` (`9.46 -> 11.37 t/s`) with zero overflow or precision loss.
  - *Rejected `Q2_0` Metal TG-LUT `stride=16` (`453.65 us`) and `NR0=4` (`359.52 us`) vs `NSG=8, NR0=8, stride=17` (`320.06 us`, `+16.6%`, PR `#106`); rejected `uint32_t`/`uchar4` shift-unpacking on Metal `IQ2_XXS`/`IQ2_XS`/`IQ3_XXS`/`IQ3_S` (`-3.3%..-5.5%` vs native `threadgroup uint8_t` loads on AGX) and inner-loop dynamic `first_row + row < args.ne0` on `IQ1_S` (`-10.1%`, `423.8 -> 466.6 us`, resolved via threadgroup-uniform `check_bounds` template split in PR `#108`).*
  - *Rejected stock Honeykrisp unconditional `128x128` `tc[1]` override (`-6.2%` on `LFM3-1.7B pp128` from 16-WG core underfill; resolved via `8w 64x64` `m_warptile` + `8w 128x128` `l_warptile` + `tiles_l < max(16, cores*2)` occupancy selector in PR `#107`, turning `pp128` into `+12.5%` and `pp512` into `+26.1%`).*
  - *Rejected Steam Deck RDNA2 dense `k=14336` `IQ2_XXS`/`IQ2_S` `nr=4` (`-1.6%..-3.3%`) and `GGML_VK_MOE_VEC_MAX_TPE=1` (`-9.0%` on `Qwen4 pp32`, `72.59 -> 66.03 t/s`); scoped `mult=4, nr=8` LDS sharing strictly to `MUL_MAT_VEC_ID` (`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`) and set RDNA2 `default_max_tpe=2` in PR `#109` (`+49.7%..+135.9%` MoE prefill, `+5.0%` `Qwen4` decode).*
  - *Rejected `GGML_VK_FUSE_SWIGLU_MMV=1` on Intel UHD Gen9:* Regressed `LFM2.5-1.2B Q8_0` `-3.0%` (`8.23 -> 7.98 t/s`) and ran flat on `LFM3-1.7B Q4_K_M` (`9.98 -> 9.93 t/s`); keep Intel Gen9 decode on `DMMV_WG_SIZE_SUBGROUP` above `m=512` (PR `#98`).
  - *Rejected `GEGLU_MMV` on Steam Deck RDNA2 (`gemma-4-E4B`: `22.88` vs `22.93 t/s`), `ROLL_SCALAR_K` on RDNA2 `BK=64` (already uses `mul_mmq`), `GATED_DELTA_NET` SLM on Apple M1 Pro Honeykrisp (`sg=8` `-1.7%`, `sg=4` flat), `hsk > 128` `BR4` on Honeykrisp stock Mesa (`+1.1%` noise once `row_split=4` matched `block_rows=4`), and Metal Evolve `simdgroup_half8x8` (`f16acc=1`, failed `nmse <= 1e-5` at `4.37e-05` for `k=2048`).*

---

## 6. Code Style & Upstream Git Hygiene

- **Git confirmation gate:** Ask the human before `git commit`, `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, or `gh issue comment`.
- **Upstream PR hygiene :** When preparing PRs for `ggml-org/llama.cpp` or Mesa:
  - One logical change per PR; check for duplicate open PRs/issues first.
  - Use ASCII in C/C++/GLSL code comments (`-`, `->`, `x`, `...` — no Unicode arrows or em-dashes); keep comments concise and only for non-obvious invariants.
  - Use `Assisted-by: <model>` trailer (never `Co-authored-by:`) when targeting `ggml-org/llama.cpp`.
  - Never open batch/automated PRs or submit Mesa `0x6f` upstream before `dEQP-VK.compute.cooperative_matrix.*` CTS passes cleanly on real hardware.
- **Note on Jinja:** `llama.cpp` uses its built-in Jinja engine in `common/jinja`, not Minja.

---

## 7. Mandatory Verification Gates Before Claiming Done

Run every applicable gate and report exact pass counts:

1. **Vulkan backend / shader change:** Run `test-backend-ops test -b Vulkan0` (both stock and `HK_ENABLE_COOPMAT=1` if touching matmul/MoE/FlashAttention) and confirm `0` failures (`25,721 / 25,721` on both backends).
2. **Performance change:** Run `sandrune bench --coopmat --compare-stock` or `test-backend-ops perf` and report exact `us`, `GFLOPS`/`TFLOPS`, or `t/s` deltas. Check `SANDRUNE_PROF=1` for `0` register spills on AGX.
3. **Pre-PR / formal / CLI / docs change:** Run `python3 tools/sandrune/preflight_check.py` (`verify_formal.py` `14 / 14` PASS, `pyflakes` 0, `PKGBUILD` OK, dash/ASCII/version/doc sync) and check `docs/sandrune/REVIEW-CHECKLIST.md` when reviewing Vulkan storage layouts, graph fusions, or FP16 scaling.
4. **Model loader / UMA change:** Verify `0` duplicate page-cache pages with `mincore()` on a GGUF load.
5. **Server / E2E change:** Verify `llama-server` HTTP + SSE + mid-stream cancel + `SIGTERM`, `/v1/embeddings` (`norm=1.0000`), and hostile `VkPipelineCache` recovery.
