# SandRunes Environment Variable Reference

Complete registry of every `SANDRUNE_*`, `SANDRUNES_*`, and `GGML_VK_*` environment variable read in C++ (`ggml/src`, `src`, `tools`, `common`, `mobile`) and synchronized with `SANDRUNE_OVERRIDE_VARS` / `SANDRUNE_DISABLE_PREFIXES` in `tools/sandrune/sandrune`.

Checked automatically by `tools/sandrune/preflight_check.py` (`Closes #291`).

## SandRunes Runtime, Speculative, KV, MoE & Mobile Variables

| Variable | Owning File | Purpose |
| :--- | :--- | :--- |
| `SANDRUNE_ANDROID_GPU_BACKEND` | `mobile/android/jni/sandrune_jni.cpp` | Pin the Android single-GPU routing policy to `vulkan`, `opencl`, or `cpu` (unset or unrecognized = automatic: Adreno/Qualcomm GPUs prefer OpenCL then Vulkan, every other GPU prefers Vulkan then OpenCL, no backend = CPU with `n_gpu_layers=0`; an override naming an absent backend falls back to the automatic policy). At most one GPU device is ever bound into `llama_model_params.devices`, so `LLAMA_SPLIT_MODE_LAYER` never splits across the Vulkan and OpenCL views of one SoC |
| `SANDRUNE_ANDROID_MIN_MEM_MIB` | `mobile/android/jni/sandrune_jni.cpp` | Minimum free RAM headroom floor (MiB, clamped 128..4096) before Android JNI load/generate |
| `SANDRUNE_AUTOTUNE_DB` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Path to KE-05 `autotune_db.json` (defaults to user cache or shipped seeded DB) |
| `SANDRUNE_BLOCK_SPARSE_PRUNE` | `tools/server/server-context.cpp` | Enable real KV `seq_rm` page compaction when `SANDRUNE_BLOCK_SPARSE_ATTN=1` (`0` or `1`; defaults to `0` dry-run selector unless explicitly set to `1`) |
| `SANDRUNE_CACHE_SCHED` | `tools/server/server-context.cpp` | Enable SV-02 cache-aware slot scheduling and multi-peer fleet routing (`SANDRUNE_CACHE_SCHED=1` or `sandrunes serve --cache-sched`; `0` or `1`, strict parser; empty, control-character, or any other value fails llama-server closed). Ranks slots and peers by prefill cost, queue-wait penalty, cached-prefix eviction penalty, and network latency under strict policy-fingerprint isolation (a mismatched fingerprint yields zero saved tokens). Opt-in only; not auto-enabled by the SV-13 `sandrunes serve` autoconfig |
| `SANDRUNE_DENSE_EARLY_EXIT` | `src/llama-graph.cpp` | Enable MO-11 dense early-exit drafting (`1`; defaults draft contexts to `3/4` depth when `SANDRUNE_EARLY_EXIT_LAYERS` is unset) |
| `SANDRUNE_DISABLE_AUTOTUNE_DB` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable KE-05 Vulkan autotune DB lookup |
| `SANDRUNE_DISABLE_DFLASH2_GRAMMAR` | `common/speculative.cpp` | Disable native LLGuidance grammar routing inside DFlash-2 (`SANDRUNES_DISABLE_DFLASH2_GRAMMAR` alias) |
| `SANDRUNE_DISABLE_KV_PAGED_OFFLOAD` | `tools/server/server-kv-paged-offload.h` | Disable KV-06 3-tier paged KV NVMe swap demotion/promotion under `SANDRUNE_PREFIX_SNAPSHOTS=1` |
| `SANDRUNE_DISABLE_LLG_JSON` | `common/chat-auto-parser-generator.cpp` | Disable native LLGuidance JSON auto-parser (`SANDRUNES_DISABLE_LLG_JSON` alias) |
| `SANDRUNE_DISABLE_NGRAM_LIVE_SHARE` | `common/speculative.cpp` | Disable SP-05 live cross-slot shared dynamic/static n-gram pool and periodic atomic persistence |
| `SANDRUNE_DISABLE_SV07_SHARED_PREFIX` | `tools/server/server-shared-prefix.h` | Disable SV-07 automatic shared-prefix multi-prompt batch coalescing (`seq_cp` parent/child KV sharing) |
| `SANDRUNE_DISABLE_UMA_FADVISE` | `src/llama-model-loader.cpp` | Disable Zero-Bounce UMA `posix_fadvise(POSIX_FADV_DONTNEED)` / `madvise` |
| `SANDRUNE_DORY2_KV_MODE` | `src/models/dory2.cpp` | Override Dory 2.0 recurrent KV cache mode (`last_loop` or `per_loop`; fail-closed on empty or invalid values) |
| `SANDRUNE_DORY2_LOOPS` | `src/llama-context.cpp` | Override Dory 2.0 active recurrent loop count (`1..4`, must be `<= n_loops`; skipped for `LLAMA_CONTEXT_TYPE_LOOP_DRAFT`) |
| `SANDRUNE_DRAFT_VOCAB_LIMIT` | `src/llama-graph.cpp` | Lossless draft LM-head vocabulary tail cap (SP-09, floor 256) |
| `SANDRUNE_EARLY_EXIT_LAYERS` | `src/llama-graph.cpp` | Optional dense early-exit layer cap for speculative drafting |
| `SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB` | `tools/server/server-context.cpp` | Memory pool budget (MiB) for adaptive `.kloop` auto-tier scheduler |
| `SANDRUNE_KV_CALIB_OUT` | `tools/perplexity/perplexity.cpp` | Output path for per-layer KV calibration stats from `llama-perplexity` |
| `SANDRUNE_KV_POLICY` | `src/llama-context.cpp` | Per-layer KV dtype policy JSON artifact (SHA-256 + geometry verified) |
| `SANDRUNE_LOOP_DRAFT` | `common/speculative.cpp` | Enable Dory 2.0 self-speculative `loop_draft` (`k_draft < k_verify`) with Input-Block sharing (`0` or `1`, fail-closed) |
| `SANDRUNE_LOOP_DRAFT_K` | `common/speculative.cpp` | Draft loop count `k_draft` for Dory 2.0 `loop_draft` (default `1`, positive integer `< n_loops`) |
| `SANDRUNE_LOOP_KV_REUSE_SINK` | `src/models/dory2.cpp` | ROLM attention-sink token count for Dory 2.0 windowed recurrent passes: positions `[0, sink)` stay visible on every pass (default `4` when `SANDRUNE_LOOP_KV_REUSE_WINDOW > 0`, else unused; `0` = pure trailing window; non-negative integer, fail-closed on empty or invalid values) |
| `SANDRUNE_LOOP_KV_REUSE_WINDOW` | `src/models/dory2.cpp` | ROLM loop KV reuse for Dory 2.0: recurrent passes `>= 1` attend only to the trailing `window` KV positions plus the sinks through a position-exact additive `KQ_mask` (pass `0`, Pre and Coda keep full attention; RoPE and KV cache layout untouched). `0`/unset = disabled; positive integer, fail-closed on empty or invalid values. On Vulkan FlashAttention the mask bounds the finite cells per row (`sink + window`), enabling the sparse gather path for long contexts |
| `SANDRUNE_LOOP_MOE_ROUTE_REPLAY` | `src/models/minicpm5-moe.cpp` | Replay pass-0 MoE router logits and expert weights across recurrent passes 1..T-1 (`1`) |
| `SANDRUNE_MOE_K_CONF_THRESH` | `src/llama-graph.cpp` | Router confidence threshold for MO-01 dynamic active-expert `k` pruning |
| `SANDRUNE_MOE_K_MIN` | `src/llama-graph.cpp` | Minimum active experts floor for MO-01 dynamic `k` pruning |
| `SANDRUNE_MOE_PREFETCH` | `src/llama-moe-cache.cpp` | Enable MO-03 Markov cross-layer expert prefetch (`1`); unreleased SV-13 candidate auto-selects for offloaded non-CPU MoE; performance qualification pending |
| `SANDRUNE_MOE_RAM_CACHE_MIB` | `src/llama-moe-cache.cpp` | Opt-in Tier-2 pinned/hugepage host-RAM block cache size in MiB (alias: `LLAMA_MOE_RAM_CACHE_MIB`) |
| `SANDRUNE_MTP_CELLS` | `common/speculative.cpp` | Number of Qwen4 MTP speculative cells |
| `SANDRUNE_MTP_OWN_KV` | `common/speculative.cpp` | Allocate dedicated KV state for Qwen4 MTP head |
| `SANDRUNE_MTP_SHARE_EMBD` | `src/models/qwen4exp.cpp` | Share main embedding weights with Qwen4 MTP head |
| `SANDRUNE_NGRAM_RAMP4` | `common/speculative.cpp` | Enable 4-step ramp schedule for n-gram speculative drafting |
| `SANDRUNE_PIPELINE_CACHE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Override atomic disk `VkPipelineCache` path |
| `SANDRUNE_PREFIX_INDEX_DIR` | `tools/server/server-context.cpp` | Directory for persistent prefix-cache index snapshots |
| `SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB` | `tools/server/server-context.cpp` | Size cap (MiB) for prefix-cache snapshot files |
| `SANDRUNE_PROF_FILTER` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Substring filter for `SANDRUNE_PROF=1` Vulkan pipeline timestamp dump |
| `SANDRUNE_PRO_KV` | `src/llama-kv-cache.cpp` | Enable PRO-KV v2 pre-RoPE key centering + fused RoPE add-back |
| `SANDRUNE_RADIX_PREFIX` | `tools/server/server-context.cpp` | Enable cross-slot radix prefix sharing (`0` or `1`, strict parser); proposed auto-enable by the unreleased SV-13 candidate; measured candidate qualification pending |
| `KYANITE_ENGRAM_PATH` | `src/models/kyanite_engram_v2.hpp` | Operator-selected trusted model-specific sidecar path; implicit sibling attachment is disabled because KENG v1 does not bind sidecar bytes to the target GGUF checkpoint. Use `--engram` for explicit CLI selection or the mobile "Load selected + .keng" action for one-shot operator selection; native integrity/geometry checks remain. Hub inventory paths are unverified discovery hints with `engram_auto_attach=false`, not trusted bindings. Explicit mobile attachment snapshots the verified open model and sidecar into app-private read-only paths; requires space for both files plus 256 MiB reserve. No copies for ordinary load. Model identity protects local file selection from replacement, not cryptographic sidecar provenance. Canonical split GGUF shard filenames are rejected before snapshotting; explicit multi-shard loading is unsupported; only marked private staging with no active lease is scavenged on startup or next explicit load.
| `SANDRUNE_RESULT_CACHE` | `tools/server/server-context.cpp` | Enable SV-10 deterministic result cache (`SANDRUNE_RESULT_CACHE=1`; proposed auto-enable by the unreleased `sandrunes serve` SV-13 candidate unless explicitly set to `0` or `--no-autoconfig`). Greedy-only requests are cached and replayed byte-identically; sampled requests are never cached; a `cache_salt` request field is the bypass; stays disabled when LoRA adapters are loaded, because `POST /lora-adapters` can rescale them at runtime |
| `SANDRUNE_RESULT_CACHE_MAX_ENTRIES` | `tools/server/server-context.cpp` | SV-10 LRU entry-count budget (`256`, `1..100000`) |
| `SANDRUNE_RESULT_CACHE_MAX_MIB` | `tools/server/server-context.cpp` | SV-10 total payload byte budget in MiB (`64`, `1..65536`); invalid values fail closed with the cache disabled |
| `SANDRUNE_RESULT_CACHE_MAX_VALUE_KIB` | `tools/server/server-context.cpp` | SV-10 per-entry payload cap in KiB (`2048`, `1..65536`) |
| `SANDRUNE_ROUTING_POLICY` | `tools/sandrune/sandrune` | Opt-in routing policy JSON path (or `'auto'` for `~/.config/sandrune/routing_policy.json`) |
| `SANDRUNE_SELF_SPEC` | `common/common.cpp` | Enable self-speculative drafting (opt-in via `--self-spec` or `SANDRUNE_SELF_SPEC=1`; auto-selects Dory 2.0 `loop_draft` when `n_loops >= 2`, `0` or `1`, fail-closed; not auto-enabled by default due to `-3.4%..-15.8%` decode and `-30%` prefill slowdown on Pascal `sm_61` and Intel `Vulkan0`) |
| `SANDRUNE_SPEC_PROMPT_VIEW` | `tools/server/server-context.cpp` | Zero-copy borrowed prompt view for text-only speculative drafting (default ON; set `0` to force per-round copy) |
| `SANDRUNE_TARGET_VOCAB_LIMIT` | `src/llama-graph.cpp` | Lossless target LM-head vocabulary tail cap (QT-14) |
| `SANDRUNE_VIT_TOKEN_MERGE_STRIDE` | `tools/mtmd/mtmd-graph.cpp` | ViT spatial token-merge stride for multimodal prefill (KE-13) |
| `SANDRUNE_VOCAB_SHORTLIST` | `src/llama-graph.cpp` | Enable draft LM-head vocabulary shortlist (`1`; defaults draft LM head to 32768 rows -- plus compact special-token tail on generic `build_lora_mm` drafters -- when `SANDRUNE_DRAFT_VOCAB_LIMIT` is unset) |
| `SANDRUNE_FAST_CACHE_OUT` | `tools/sandrune/fast_cli.c` | Atomic `0600` cache target path under `$XDG_CACHE_HOME/sandrune/fast_cli` populated on read-only CLI misses |
| `SANDRUNE_NO_FAST_CACHE` | `tools/sandrune/fast_cli.c` | Bypass `sandrunes-fast` stat-validated `TTL=60s` CLI output cache (`1`) |
| `SANDRUNE_PYTHON_DIR` | `tools/sandrune/fast_cli.c` | Override directory holding `tools/sandrune/sandrune` for `sandrunes-fast` (`SANDRUNES_PYTHON_DIR` alias) |
| `SANDRUNES_PYTHON_DIR` | `tools/sandrune/fast_cli.c` | Plural alias for `SANDRUNE_PYTHON_DIR` |
| `SANDRUNE_VULKAN_LIB` | `tools/sandrune/evolve/vk_runner.cpp` | Explicit `libvulkan` shared library path for Evolve microbench runner |
| `SANDRUNES_DISABLE_DFLASH2_GRAMMAR` | `common/speculative.cpp` | Plural alias for `SANDRUNE_DISABLE_DFLASH2_GRAMMAR` |
| `SANDRUNES_DISABLE_LLG_JSON` | `common/chat-auto-parser-generator.cpp` | Plural alias for `SANDRUNE_DISABLE_LLG_JSON` |

## Vulkan Backend Variables (`GGML_VK_*`)

| Variable | Owning File | Purpose |
| :--- | :--- | :--- |
| `GGML_VK_AGX_BN16_BK` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp AGX `BN=16` matmul K-tile override |
| `GGML_VK_AGX_BN16_BM` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp AGX `BN=16` matmul M-tile override |
| `GGML_VK_AGX_BN32_BK` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp AGX `BN=32` matmul K-tile override |
| `GGML_VK_AGX_BN32_BM` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp AGX `BN=32` matmul M-tile override |
| `GGML_VK_AGX_BN8_BK` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp AGX `BN=8` matmul K-tile override |
| `GGML_VK_AGX_BN8_BM` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp AGX `BN=8` matmul M-tile override |
| `GGML_VK_AGX_BN8_SPLIT_K` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp AGX `BN=8` split-K override |
| `GGML_VK_AGX_CORES` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Override detected AGX GPU core count for dispatch heuristics |
| `GGML_VK_AGX_ID_BK` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp MoE `*_warptile_id` K-tile (`32` default; `64` A/B opt-in) |
| `GGML_VK_AGX_IQ3_N4_NR` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp AGX `IQ3` n=4 rows/subgroup override |
| `GGML_VK_AGX_IQ3_N4_WG` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp AGX `IQ3` n=4 workgroup size override |
| `GGML_VK_AGX_MM_MIN_N` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Honeykrisp minimum `n` threshold for `mul_mm` vs `mul_mat_vec` |
| `GGML_VK_ALLOW_GRAPHICS_QUEUE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Allow Vulkan graphics queue fallback when no dedicated compute queue exists |
| `GGML_VK_ALLOW_SYSMEM_FALLBACK` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Allow system-memory staging fallback when device-local VRAM is exhausted |
| `GGML_VK_ALLREDUCE_SPIN_US` | `ggml/src/ggml-vulkan/ggml-vulkan-comm.cpp` | Multi-GPU Vulkan AllReduce spin-wait interval (microseconds) |
| `GGML_VK_ASYNC_USE_TRANSFER_QUEUE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Route async buffer transfers onto dedicated Vulkan transfer queue |
| `GGML_VK_DEBUG_MARKERS` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Emit `VK_EXT_debug_utils` command buffer markers |
| `GGML_VK_DISABLE_AGX_BN8` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable Honeykrisp AGX `BN=8` specialized tile path |
| `GGML_VK_DISABLE_AGX_IQ3_SHAPE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable Honeykrisp AGX `IQ3` shape-specialized dispatch |
| `GGML_VK_DISABLE_ALLREDUCE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable Vulkan multi-GPU AllReduce collectives |
| `GGML_VK_DISABLE_ASYNC` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable async transfer/compute overlap |
| `GGML_VK_DISABLE_BFLOAT16` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable Vulkan BF16 extension usage |
| `GGML_VK_DISABLE_COOPMAT` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Force scalar fallback even when `VK_KHR_cooperative_matrix` is advertised |
| `GGML_VK_DISABLE_COOPMAT2` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable `VK_NV_cooperative_matrix2` |
| `GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable coopmat2 decode vector path |
| `GGML_VK_DISABLE_COOPMAT_MAINTENANCE1` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable cooperative matrix maintenance1 features |
| `GGML_VK_DISABLE_DESCRIPTOR_REUSE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable descriptor set reuse cache |
| `GGML_VK_DISABLE_DMABUF_IMPORT` | `ggml/src/ggml-vulkan/ggml-vulkan-dmabuf-import.h` | Disable TP-07 Plan B zero-copy host memory via udmabuf/dma-buf import on Linux |
| `GGML_VK_DISABLE_DOT2` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable `fp16` dot2 paths |
| `GGML_VK_DISABLE_F16` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable FP16 storage/arithmetic pipelines |
| `GGML_VK_DISABLE_FA_AUTOTUNE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable KV-09 Vulkan FlashAttention autotune DB tile and `split_k` override lookup |
| `GGML_VK_DISABLE_FA_FP8` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable native FP8 (`F8_E4M3`) FlashAttention coopmat path |
| `GGML_VK_DISABLE_FP8_NATIVE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable `VK_EXT_shader_float8` native conversion shaders (use software FP8 conversion) |
| `GGML_VK_DISABLE_FUSE_MOE_REDUCE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable fused MoE reduce graph fusion |
| `GGML_VK_DISABLE_FUSE_RELU_SQR` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable fused `ReLU^2` graph fusion |
| `GGML_VK_DISABLE_FUSION` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable Vulkan graph operator fusion |
| `GGML_VK_DISABLE_FWHT_MUL_FUSION` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable FWHT multiply fusion |
| `GGML_VK_DISABLE_FWHT_SCALE_FUSION` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable FWHT scale fusion |
| `GGML_VK_DISABLE_FWHT_VEC` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable vectorized FWHT shader |
| `GGML_VK_DISABLE_GDN_CHUNK16` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable `GATED_DELTA_NET` chunk-16 shader; the unreleased candidate defaults to generic only on the scoped Apple M1 Pro/Honeykrisp path; explicit `0` or `1` retains precedence |
| `GGML_VK_DISABLE_GRAPH_OPTIMIZE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable Vulkan graph optimization passes |
| `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable host-visible device-local BAR allocations |
| `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable DP4A `VK_KHR_shader_integer_dot_product` |
| `GGML_VK_DISABLE_IQ2_XS_SHMEM_GRID` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Override the pre-decoded FP16 `iq2_xs` `sh_grid_f16[512]` TG-SRAM codebook in `mul_mat_vec` / `mul_mat_vec_id` (`0` forces on, `1` forces off; defaults on on Apple Mesa Honeykrisp except f32-B `n=1..2`, off elsewhere) |
| `GGML_VK_DISABLE_MULTI_ADD` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable multi-add fusion |
| `GGML_VK_DISABLE_NARROW_MUL_MAT` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable narrow `mul_mat` tile selection |
| `GGML_VK_DISABLE_OCP_FP4` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable OCP FP4 / MXFP4 hardware path |
| `GGML_VK_DISABLE_RDNA2_SHORT_K_Q2` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable RDNA2 short-`K` (`k >= 512`) wave64 DP4A `MMVQ` routing for `Q2_0`, `Q2_K`, and `Q3_K` |
| `GGML_VK_DISABLE_SHADER_CLOCK` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Disable `VK_KHR_shader_clock` instrumentation |
| `GGML_VK_DISABLE_TIGHT_BARRIERS` | `ggml/src/ggml-vulkan/ggml-vulkan-barrier-plan.h` | Disable KE-04 tight compute-only and execution-only WAR Vulkan graph barriers |
| `GGML_VK_ENABLE_FUSE_GDN_CACHE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Enable/toggle `GDN_CACHE` fusion (`GGML_VK_DISABLE_FUSE_GDN_CACHE` opts out) |
| `GGML_VK_ENABLE_MEMORY_PRIORITY` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Enable `VK_EXT_memory_priority` on allocations |
| `GGML_VK_FORCE_FA_FLIP` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Force FlashAttention cm1 flip mode for A/B experiments |
| `GGML_VK_FORCE_MAX_ALLOCATION_SIZE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Clamp reported `maxMemoryAllocationSize` |
| `GGML_VK_FORCE_MAX_BUFFER_SIZE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Clamp reported `maxStorageBufferRange` |
| `GGML_VK_FORCE_XE_FA` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Force Intel Xe FlashAttention dispatch path |
| `GGML_VK_FUSE_QKV_MMV` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Enable fused QKV matvec path |
| `GGML_VK_FUSE_SWIGLU_MMV` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Enable fused SwiGLU matvec path |
| `GGML_VK_KEEPALIVE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Submit periodic GPU keepalive work to avoid power-state downclocking |
| `GGML_VK_MAX_NODES_PER_SUBMIT` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Cap graph nodes batched per Vulkan queue submission |
| `GGML_VK_MEMORY_LOGGER` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Enable Vulkan buffer allocation logger |
| `GGML_VK_MIN_SPLIT_GFLOPS` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Minimum graph GFLOPS before Vulkan splits submissions (`1..200`, default `1`; `16` on Apple Mesa Honeykrisp unless AGX tuning is disabled) |
| `GGML_VK_MOE_VEC_MAX_TPE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Avg tokens/expert threshold for `mul_mat_vec_id` vs `mul_mm_id` |
| `GGML_VK_PERF_LOGGER` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Enable Vulkan kernel timing logger |
| `GGML_VK_PERF_LOGGER_CONCURRENT` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Enable concurrent perf logger capture |
| `GGML_VK_PERF_LOGGER_FREQUENCY` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Perf logger report cadence |
| `GGML_VK_PIPELINE_STATS` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Dump `VK_KHR_pipeline_executable_properties` register/spill stats |
| `GGML_VK_PREFER_HOST_MEMORY` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Prefer host-cached memory for buffers |
| `GGML_VK_Q1_0_BITS` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Activation bit-plane count `B` for `Q1_0` popcount (`4`/`6`/`8`) |
| `GGML_VK_Q1_0_CM_MIN_N` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Minimum `n` for `Q1_0_SB8` native `KHR_coopmat` matmul |
| `GGML_VK_Q1_0_MM_MIN_N` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Minimum `n` for `mul_mm_q1_0_pc.comp` |
| `GGML_VK_Q1_0_SG_SIZE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Override subgroup size heuristic for `Q1_0` popcount shader |
| `GGML_VK_SERIALIZE_SUBMISSIONS` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Serialize Vulkan queue submissions for debugging |
| `GGML_VK_SUBALLOCATION_BLOCK_SIZE` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Suballocator block size in bytes |
| `GGML_VK_SYNC_LOGGER` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Enable Vulkan fence/barrier synchronization logger |
| `GGML_VK_UMA_HEAP_MEMORY_PERCENT` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Percentage of UMA RAM exposed as Vulkan device heap |
| `GGML_VK_UMA_HOST_CACHED` | `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp` | Prefer host-cached UMA buffer allocations |
| `GGML_VK_VISIBLE_DEVICES` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Comma-separated Vulkan device indices (set `0` for `lavapipe` CPU Vulkan CI) |
