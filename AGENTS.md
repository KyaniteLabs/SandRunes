# AGENTS.md — SandRunes (`KyaniteLabs/sandrune`)

Machine-first guide for AI coding agents working on **SandRunes** (cross-vendor LLM/VLM/Audio inference engine on `llama.cpp`: Apple Silicon Linux Honeykrisp `0x6f` + macOS Metal, AMD RDNA2, NVIDIA, Intel).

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
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Core Vulkan backend: Honeykrisp `0x6f`/scalar `mul_mm` and MoE `MUL_MAT_ID` tiles (Section 4 #2), `sg2_nr4`/`sg2_nr6` K-quant + `Q8_0`/`Q4_0`/`F16` decode, `MMID_BATCH`, `tpe` tile fix, `prefer_f16_b`, FA short-KV `split_k` clamp, multi-vendor tuning (NVIDIA Turing+ `DP4A MMVQ` `rows=4` + `uvec4 packed128` `Q4_K`/`Q5_K` + `Q3_K` zero-`i2f` + `K>=2048` + `max_tpe=2`, AMD RDNA2 `fp16: dot2` selective `MMVQ`, Intel non-DP4A `nr=8` `Q4_K`/`Q5_K`), `Q1_0_SB8` native `mul_mm` 3-regime dispatch, RMSNorm/LayerNorm/SSM-conv/ReLU^2/MOE_REDUCE/GDN_CACHE graph fusions (`GDN_CACHE` opt-out via `GGML_VK_DISABLE_FUSE_GDN_CACHE`), `VK_KHR_push_descriptor`, race-free atomic `VkPipelineCache`, `SANDRUNE_PROF=1` |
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
| `tools/sandrune/sandrune` | Control-plane CLI (`code`, `chat`, `mcp`, `node`, `router`, `rpc`, `split`, `peers`, `doctor`, `models`, `recommend`, `advise`, `recipes`, `ceiling`, `waybar`, `bench`, `prof`, `quantize`, `serve`, `ui`, `preload`; alias: `sandrunes`) |
| `tools/sandrune/mesh.py`, `mesh_node.py`, `mesh_router.py`, `mesh_split.py` | Tailnet/LAN role discovery + keep-alive pool, `_sandrune-node._tcp` beacon daemon, prefix-affinity/failover SSE router, and `ggml-rpc` split planner (`test_mesh_fleet.py`) |
| `tools/sandrune/serve_recipes.py` | Receipt-backed serve recipe registry (`sandrune recipes`, `serve --recipe`) |
| `tools/sandrune/roofline_ceiling.py` | Coupled W/K/A ceiling, `QUALITY_GATE_REGISTRY`, ABBA ledger, and SKVP KV planner (`SANDRUNE_KV_POLICY`) |
| `tools/sandrune/quant_planner.py`, `drafter_catalog.py`, `context_compactor.py`, `cascade_router.py`, `moe_placement.py`, `trace_harvester.py` | Pure-stdlib lever planners (QT-01, SP-08, SV-08, SV-09, MO-04) + sanitized trace harvester; unit tests, `python3 -m tools.sandrune.<module>` CLIs. `docs/sandrune/INDEX.md` lists all 24 planners incl. Tier 2/3 |
| `tools/server/server-{radix-tree,prefix-*,cache-sched,spec-sched,block-sparse-attn,mla-latent,kv-*}.{h,cpp}`, `common/{speculative-tree,self-spec-draft,vocab-shortlist,dense-early-exit}.h`, `ggml-vulkan-{fp8-guard,tensor-core-select,prefill-fusion}.h` | Header-only C++17 inference components with standalone ASan/UBSan tests in `tests/` (opt-in runtime wiring tracked in `CHANGELOG.md` and `docs/sandrune/INDEX.md`) |
| `src/llama-moe-cache-policy.h` & `src/llama-moe-cache.cpp` | MoE cache policy (working-set EMA, anti-thrash) + opt-in `SANDRUNE_MOE_PREFETCH=1` Markov cross-layer prefetch (MO-03) |
| `tools/sandrune/mcp_bridge.py` | Host-mediated MCP bridge (stdio + DNS-pinned HTTP/SSE, `0600` config, redaction) |
| `tools/sandrune/test_server_security.py`, `test_inference_levers.py`, `test_nemotron_ne0_pad.py` | Offline live `llama-server` DNS-rebinding/CSRF/API-key guards; serve-lever, recipe, SKVP, quality-gate, ABBA-ledger, and `sandrune quantize` tests; Nemotron-H `--pad-moe-ne0-256` tests |
| `tools/sandrune/code_mode.py` | Sandboxed Python Code Mode (RLIMITs + seccomp BPF + `sr`/`mcp` SDK including `mesh_topology`, `mesh_split`, auto routing) |
| `tools/sandrune/sandrune-tui` | Zero-dep `curses` TUI: Recommend line, `Mesh` view (`--view mesh`), `c`-key Code Mode overlay (`--once`) |
| `tools/sandrune/verify_formal.py` | 4-method formal verification suite (Z3 SMT, BFS model checker, SymPy, Hypothesis) |
| `tools/sandrune/preflight_check.py` | Deterministic pre-PR guardrail (`verify_formal.py`, `pyflakes`, `PKGBUILD`, dash/ASCII/version/doc sync) |
| `docs/sandrune/REVIEW-CHECKLIST.md` | Reviewer checklist for custom Vulkan storage layouts, graph fusions, two-sided FP16 bounds, and multi-seat reviews |
| `docs/sandrune/MAC-PARITY-BLUEPRINT.md` | Silicon block inventory, roadmap, and live hardware receipts |
| `docs/sandrune/MESA-HONEYKRISP-COOPMAT-RFC.md` | AGX `0x6f` ISA spec, `VK_KHR_cooperative_matrix` design, `drm/asahi` status |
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

# Targeted op subsets (-o MUL_MAT_ID, -o FLASH_ATTN_EXT, ...)
VK_DRIVER_FILES="$SANDRUNE_COOPMAT_ICD" HK_ENABLE_COOPMAT=1 \
  ./build-sandrune/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT
```

### Run Formal Verification Suite (`17 / 17` Checks)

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

Full C++ `getenv()` registry (preflight-synced with `SANDRUNE_OVERRIDE_VARS`): [docs/sandrune/ENV-VARS.md](docs/sandrune/ENV-VARS.md).

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `HK_ENABLE_COOPMAT` | unset (`0`) | Mesa Honeykrisp opt-in guard exposing `VK_KHR_cooperative_matrix` (`8x8x8` native + `16x16x16` tiled via AGX `0x6f`) |
| `VK_DRIVER_FILES` | system ICD | Points Vulkan loader at isolated `asahi_icd.aarch64.json` without modifying `/usr` |
| `SANDRUNE_COOPMAT` / `SANDRUNE_COOPMAT_ICD` | unset (`0`) / CLI fallback | Enables `--coopmat` by default in `sandrune` subcommands / overrides path to isolated Mesa `asahi_icd.aarch64.json` |
| `SANDRUNE_BIN_DIR` | auto-detect | Directory containing `llama-bench`, `llama-server`, `libggml-vulkan.so` |
| `SANDRUNE_PRO_KV` | `0` | Enables PRO-KV v2 pre-RoPE key centering + fused in-tile F32 FlashAttention RoPE add-back (MiniCPM5, single-sequence) |
| `SANDRUNE_PROF` / `SANDRUNE_PROF_FILTER` | `0` / `""` | Hardware GPU timestamp profiling + AGX register/spill stats; substring filter for the pipeline dump (e.g. `mul_mat_vec`) |
| `SANDRUNE_MODELS_DIR` | unset | Override model directory scanned by `sandrune models` and `sandrune-tui` |
| `GGML_VK_AGX_ROLL_CM1` | `0` | Forces `ggml_vk_roll_bk_loop` on `0x6f` `cm1` pipelines (`0` keeps unrolled `BK=64`) |
| `GGML_VK_DISABLE_F16_B_MMV` | `0` | Disables `prefer_f16_b` FP16 B-vector staging on Honeykrisp |
| `GGML_VK_MOE_VEC_MAX_TPE` | `8` (AGX/non-coopmat) / `2` (discrete `KHR_coopmat`) | Avg tokens/expert threshold for `mul_mat_vec_id` vs `mul_mm_id` |
| `LFM2_ENGRAM_ADAPTER` | unset | Alternate env alias for `KYANITE_ENGRAM_PATH` |
| `MINICPM5_LOOP_PASSES` | unset | Loop pass count `T` for MiniCPM5 `.kloop` adapters |
| `MINICPM5_LAYER_K_SCHEDULE` | unset | Comma-separated per-layer MoE active expert counts `k(l)` (`1..1024`) for MiniCPM5 |
| `MINICPM5_LOOP_PASS_SPEC` / `MINICPM5_LOOP_PLAN_IDX` | unset | `.kloop` v3 plan selection (`fixed`/`auto`/`easy`/`medium`/`hard`) and its resolved tier index (`sandrune serve --loop-plan`/`--kloop-plan`) |
| `SANDRUNE_KV_POLICY` | unset | Per-layer KV dtype policy artifact (planned by `sandrune serve --kv-policy` / `roofline_ceiling.py`; SHA-256 + model-geometry verified; refused with `.kloop` v3) |
| `SANDRUNE_DRAFT_VOCAB_LIMIT` | unset | Lossless draft LM-head vocab tail cap for every full-vocab drafter (SP-09, `sandrune serve --draft-vocab-limit`; floor 256; `QWEN4_MTP_VOCAB_LIMIT` keeps precedence) |
| `SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE` | unset | Explicitly allows Code Mode to run unsandboxed when Linux seccomp-BPF is unavailable (default: fail closed) |
| `SANDRUNE_KV_AUTO_POLICY` | unset | Per-request KV dtype auto-policy (KV-16): a JSON `{kld, ppl_delta_pct, niah}` budget runs the planner per request and applies `-ctk/-ctv`; fails closed to `f16`; explicit `--kv-type` wins |
| `SANDRUNE_MOE_PREFETCH` | `0` | `1` enables Markov cross-layer expert prefetch in the MoE cache (MO-03, `src/llama-moe-cache-policy.h`) |
| `SANDRUNE_SPEC_DRAFT_PLACE` | unset | `sandrune serve --spec-draft-place auto|gpu|second-gpu|cpu` drafter placement (SP-07); `-devd` untouched when unset |
| `GGML_VK_ENABLE_PREFILL_QKV_GATEUP` | `0` | Opt-in prefill QKV/gate-up fusion planner (KE-03, `ggml-vulkan-prefill-fusion.h`); keeps Turing opt-in, BF16 exclusion, and AGX `Q4_K`/`Q5_K` falsification guards |
| `MINICPM5_LOOP_REPULSION_BETA` | unset (`0`) | Cumulative cross-pass MoE expert repulsion penalty `beta` (`0.0..100.0`) for MiniCPM5 `.kloop` (`T >= 2`) |
| `LFM2_LOOP_CD_OMEGA` / `LFM2_LOOP_ROUTER_DELTAS` / `LFM2_LOOP_EARLY_EXIT` / `LFM2_LOOP_HALT_THRESH` | unset | Optional `.kloop` v2 residual damping coefficient, per-pass MoE router delta toggle, and adaptive early-exit threshold |
| `QWEN4_MTP_VOCAB_LIMIT` | unset | Optional vocab cap for Qwen4 MTP speculative head |
| `KYANITE_ENGRAM_VERIFY_SHA256` | `1` | Enforce SHA-256 verification when loading `.keng` tables |
| `SANDRUNE_PIPELINE_CACHE` / `SANDRUNE_DISABLE_PIPELINE_CACHE` | `$XDG_CACHE_HOME/sandrune/vk_pipeline_cache_<uuid>.bin` / `0` | Overrides the persistent disk `VkPipelineCache` path / disables its load and save |
| `SANDRUNE_PUSH_DESCRIPTORS` / `SANDRUNE_DISABLE_PUSH_DESCRIPTORS` | auto on Honeykrisp | Forces `VK_KHR_push_descriptor` on / off |
| `SANDRUNE_DISABLE_UMA_FADVISE` | `0` | Disables Zero-Bounce UMA `posix_fadvise(POSIX_FADV_DONTNEED)` + `madvise(MADV_DONTNEED)` in the model loader |
| `GGML_VK_DISABLE_AGX_TUNING` | `0` | Disables Honeykrisp AGX tile/subgroup/MoE `tpe`/`prefer_f16_b` tuning (used by `--compare-stock`) |
| `GGML_VK_AGX_CORES` | auto | Overrides detected AGX GPU core count for dispatch heuristics |
| `GGML_VK_AGX_SMALL_M_LARGE` | `1` | Keeps small-M Honeykrisp dispatch heuristic active (`0` for A/B) |
| `GGML_VK_AGX_ID_BK` | `32` | Honeykrisp MoE `*_warptile_id` K-tile (`32` default; `64` opt-in for A/B) |
| `GGML_VK_DISABLE_COOPMAT` | `0` | Forces scalar fallback even when `VK_KHR_cooperative_matrix` is advertised |
| `GGML_VK_DISABLE_MMID_BATCH` / `GGML_VK_ENABLE_MMID_BATCH` | auto on Honeykrisp | Disables / forces the auto-enabled `group_experts_small` MoE batching on Honeykrisp |
| `GGML_VK_Q1_0_POPCNT` / `GGML_VK_DISABLE_Q1_0_POPCNT` | enabled (`1`) | Controls `Q1_0` Zero-`pcw` Bit-Plane Popcount path (`0` / `1` disables) |
| `GGML_VK_DISABLE_Q1_0_SB8` | `0` | Disables 8-block Superblock SoA (`144 B`) repacking for `Q1_0` |
| `GGML_VK_DISABLE_CHUNKED_SOA` | `0` | Disables deferred chunked-upload SoA repacking (streamed `1 MiB`/`64 MiB` weight chunks stay AoS) |
| `GGML_VK_Q1_0_BITS` | `8` | Activation bit-plane count `B` (`4`, `6`, or `8`; `8` is Z3-proven bit-exact) |
| `GGML_VK_Q1_0_LUT4` | `0` | Opt-in T-MAC 4-bit LUT TG-SRAM kernel (`2.31x` slower than Popcount on AGX) |
| `GGML_VK_Q1_0_MM_MIN_N` / `GGML_VK_Q1_0_CM_MIN_N` | `9` (AGX) / `7` (other); `128` (AGX) / `32` (`KHR_coopmat`) | Minimum `n` for `mul_mm_q1_0_pc.comp` / for the `Q1_0_SB8` native `mul_mm` `KHR_coopmat` path |
| `LFM2_LOOP_ADAPTER` / `MINICPM5_LOOP_ADAPTER` | unset | Path to `.kloop` v2 recurrent loop adapter |
| `LFM2_LOOP_PASSES` | model default | Number of recurrent loop passes `T` (`2..16`) |
| `KYANITE_ENGRAM_PATH` | unset | Path to zero-VRAM CPU-resident `.keng` Engram v2 table |
| `KYANITE_ENGRAM_THREADS` | auto | Worker thread count for CPU Engram v2 lookups |

---

## 4. Non-Negotiable Hardware & Engineering Invariants

Violating any invariant below causes silent numerical corruption, major regressions, crashes, or OOM kills:

1. **AGX `0x6f` Register Non-Overlap (`agx_register_allocate.c`):** Destination `D` must **NEVER** overlap `A` (`src[0]`) or `B` (`src[1]`). Early-kill is legal for `C` (`src[2]`) **only** when `C` is killed and disjoint from both `A` and `B` (preserving in-place `D == C`). `simd_matrix_fmadd32` requires even-aligned contiguous 32-bit register pairs (`assert_register_is_aligned`). Proven by Z3 Theorem 1.4.
2. **AGX `0x6f` `l_warptile` Rules on Honeykrisp:** Upstream's 4-warp (`WM=64, WN=64`) `128x128` tile spills AGX registers (`772 GFLOPS`). Honeykrisp uses a **16-warp (`512`-thread) `128x128 BK=64` (`WM=32, WN=32, PAD=0`, Row-Major `buf_b_rm`, `COOPMAT_STAGE_ALIAS_BUF_A` with `buf_a[max(BM*SHMEM_STRIDE, NUM_WARPS*(TM*TN/2))]` = `32.0 KiB` for `f16acc`, `l_align=64`)** `l_warptile` (`0` spills, `2.70 TFLOPS` `q4_0`), a **4-warp `64x64 BK=64`** (`16.0 KiB`) `m_warptile`, and for `MUL_MAT_ID` **8-warp `128x32 BK=32`** (`10.1 KiB`) `m_warptile_id` and **8-warp `128x64 BK=32`** (`12.25 KiB`) `l_warptile_id`. MoE `BK=32` keeps shared memory `<= 16 KiB` (`2 WGs/core`) and wins symmetric ABBA on M1 `0x6f` by `+18.5%..+37.9%` at `n=256..512` (`GGML_VK_AGX_ID_BK=64` opt-in for A/B). `create_mm_pipelines` and `ggml_vk_matmul_shmem_support` clamp `BK=64 -> 32` for `f32acc` and LUT quants (11 LUT quants keep `mul_mat_l = true` at `BK=32`). **NEVER** enable `mul_mat_l` for `GGML_TYPE_BF16`, **NEVER** remove `!defined(DATA_A_BF16)` or the `max(...)` guard from `COOPMAT_STAGE_ALIAS_BUF_A`, and keep the `loadc_b + l < BN` guard in `mul_mm.comp` (Z3 Models 1.7-1.8).
3. **Keep Per-Quant Matvec Dispatch & Portable Subgroup Invariants:** `Q4_K`/`Q5_K` use 8-lane 128-bit `uvec4` (`sg_mult=2, nr=4` for `i==0` & `id` and `LARGE`, `nr=2` for `i>0`; `Q4_K` high nibbles MUST use `0x54005400u` + `-64.0`, never `0x64006400u` + `* 0.0625`, to prevent FP16 `Inf`/`NaN` overflow on SwiGLU outliers); `Q3_K` uses zero-`i2f` (`sg_mult=2, nr=6`); `Q2_K`/`Q8_0`/`Q4_0`/`IQ4_NL` use `sg_mult=2, nr=4`; `Q6_K` stays 16-lane `pack32` (`sg_mult=4, nr=2` — 8-lane `Q6_K` regresses `-22.7%` because `210 B` blocks are not 16-byte aligned); `DATA_A_F32` uses 128-bit `data_a_packed128`; `RMS_NORM*` enables `rms_subgroups` on Honeykrisp. Always use `gl_SubgroupSize`/`gl_SubgroupID`/`gl_SubgroupInvocationID`/`gl_NumSubgroups` (never hardcoded `32`) under `USE_SUBGROUP_ADD_NO_SHMEM`. Keep `IQ4_XS` and `MXFP4` LUT loads hoisted (`unhoisting` regresses `-8%` to `-68%`).
4. **NEVER Break `VkPipelineCache` Crash-Atomicity or Swallow Errors:** Always serialize to `<path>.tmp.<pid>.<seq>`, flush/close, and `rename()` atomically under `pipeline_cache_mutex` using monotonic `pipeline_cache_gen` and post-rename `pipeline_cache_saved_gen = gen` (preventing lost-update races across concurrent pipeline builds); delete `.tmp.<pid>.<seq>` on any write/rename failure. On corrupt, 0-byte, or unwritable cache files, reset cleanly and never crash. Verified across 206 reachable states / 373 interleavings in `verify_formal.py`.
5. **NEVER Emit HTTP `429` or Mask Errors in Server / Tooling:** Surface real upstream/runtime errors cleanly; do not fabricate rate-limit responses or swallow cache/IO failures. For loopback binds, `sandrune serve` must keep `--cors-origins localhost` (never `*`), which is what keeps `llama-server`'s DNS-rebinding (`Host`) and CSRF (`Origin`) guards active.
6. **NEVER Break `Q1_0` SB8 Alignment or Popcount Identity:** Every 8-block superblock is `8 * 16 B (qs) + 8 * 2 B (fp16 d) = 144 B` (`144n mod 16 == 0` for `uvec4` loads). Keep two's-complement bit-plane weights `2^b` (`b=0..6`) and `-128` (`b=7`). Proven by Z3 Theorem 1.3 and SymPy 3.1.
7. **NEVER Relax `sandrune` CLI Validation or Cgroup Bounds:** Keep `reject_control_chars`, `systemd_quote_arg` (`% -> %%`, `$ -> $$`), `validate_host`, and `1 <= MemoryHigh < MemoryMax < MemTotal` (`MemorySwapMax=256M`). Proven by Z3 Theorem 1.5 and 2,500 Hypothesis fuzz cases.
8. **NEVER Modify System `/usr` Mesa:** All `HK_ENABLE_COOPMAT=1` testing uses an isolated prefix + `VK_DRIVER_FILES`.
9. **NEVER Leave Stale BF16->F16 Safety Verdicts (`ggml-vulkan.cpp`):** The per-`vk_buffer` `bf16_f16_safe` memo must be invalidated (`ggml_vk_buffer_invalidate_bf16_f16_cache()`) before every host-side write (`set_tensor`, `set_tensor_2d`, `set_tensor_n`, `memset_tensor`, `clear`, `cpy_tensor`, `cpy_tensor_n`); otherwise unscanned values reach the F16 matmul path. Hold `pipeline_cache_mutex` around `vkCreateComputePipelines`, because `VkPipelineCache` needs external synchronization against `vkGetPipelineCacheData`.

---

## 5. Known Falsifications (Do Not Re-Attempt Without New Silicon Evidence)

- **T-MAC LUT4 as default `Q1_0` kernel:** `2.31x` slower than Zero-`pcw` Popcount on AGX (TG-SRAM bank conflicts vs 1-cycle `bitCount()`).
- **4-warp (`WM=64, WN=64`) `128x128` `l_warptile` or `BF16` `mul_mat_l` on AGX `0x6f`:** Spills GPRs (`1.38 TFLOPS -> 772 GFLOPS`, `BF16`: `255` GPRs / `241` spills). Keep 16-warp `WM=32, WN=32` gated `i != GGML_TYPE_BF16`.
- **`flash_attn_cm1_flip` (`kvsep` / `direct`) & `FA_Q_IN_REGS=1` on AGX:** `kvsep` explodes to `255` GPRs / `227` spills (`-32.5%` `pp512`, `294.4 -> 248.9 t/s` `pp2048`); `direct` regressed `pp2048` (`294.4 -> 281.0 t/s`); `FA_Q_IN_REGS=1` hits `199` GPRs and runs flat.
- **8-lane `Q6_K`, unhoisted `IQ4_XS`/`MXFP4` LUTs, and 128-bit `F16` matvec:** 8-lane `Q6_K` regressed `511 -> 627 us` (`210 B` non-16B-aligned blocks); unhoisting `IQ4_XS` (`348 -> 376 us`) and `MXFP4` (`412 -> 691 us`) hurt LUT latency hiding; 128-bit `F16` matvec was flat (`1,214` vs `1,229 us`).
- **8-column SLM panel reshape on `buf_a`/`buf_b_rm` (`APPLY_SLM_A_RESHAPE` + `b_rm_index`):** Regressed `-0.8%` to `-1.6%` across `f16`/`q8_0`/`q4_K`, proving AGX TG-SRAM is broadcast-friendly and div/mod index math hurts vs linear `k * B_RM_STRIDE + n`. Reverted cleanly.
- **`cache_a_row[4]` preload, `16x16x16` / `BK=16` / `WM=64,WN=32` `0x6f` tiles:** All lost to 16-warp `128x128 BK=64` + Row-Major `buf_b_rm` (`2.48-2.70 TFLOPS`).
- **`Q1_0` `rm_pc=8`, `DMMV_WG_SIZE_LARGE` `wg=256`, `LARGE_MAX_M=10000`:** All regressed (`Q1_0` `-17.3%`, `Q4_K` `483` vs `361 us`).
- **FP16 sign-select for `Q1_0`:** `2.15x` slower than Popcount; deleted.
- **70/30 CPU+GPU UMA split:** Bottlenecked by `6.70 t/s` CPU straggler math on shared UMA bus.
- **`VK_EXT_external_memory_host` in userspace Mesa:** Blocked in `drm/asahi` kernel (no `DRM_IOCTL_ASAHI_GEM_USERPTR` / Rust `mmu_interval_notifier`); Zero-Bounce UMA `posix_fadvise` + `--load-mode dio` is the live solution.
- **`v0.6.0` falsified experiments:** `MMID_BATCH` for `Q4_K`/`Q5_K` regressed `n=4..8` by `2.1x` on AGX; Honeykrisp `F32` `nr=4, mult=2` regressed `1,980 -> 3,760 us`; 4-warp `128x32 BK=64` regressed `tpe=32` by `55%` (use 8-warp `WM=16,WN=32`); clamping `Q4_K`/`Q5_K` short-K (`k < 4096`) to `SUBGROUP` regressed `Qwen3-4B` `tg64`; unhoisted `mul_mat_vecq` regressed RTX 2060 `q4_K`/`q5_K`.
- **Historical `v0.7`–`v0.8` falsification log (SoA `SB8`/`SB16`, FlashAttention, `GATED_DELTA_NET`, RDNA2/Gen9/Metal TG-LUTs):** Read [docs/sandrune/FALSIFICATIONS.md](docs/sandrune/FALSIFICATIONS.md) before modifying Vulkan SoA layouts, FA staging, GDN subgroup counts, or Metal TG-LUTs.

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
3. **Pre-PR / formal / CLI / docs change:** Run `python3 tools/sandrune/preflight_check.py` (`verify_formal.py` `17 / 17` PASS, `pyflakes` 0, `PKGBUILD` OK, dash/ASCII/version/doc sync) and check `docs/sandrune/REVIEW-CHECKLIST.md` when reviewing Vulkan storage layouts, graph fusions, or FP16 scaling.
4. **Model loader / UMA change:** Verify `0` duplicate page-cache pages with `mincore()` on a GGUF load.
5. **Server / E2E change:** Verify `llama-server` HTTP + SSE + mid-stream cancel + `SIGTERM`, `/v1/embeddings` (`norm=1.0000`), and hostile `VkPipelineCache` recovery.
