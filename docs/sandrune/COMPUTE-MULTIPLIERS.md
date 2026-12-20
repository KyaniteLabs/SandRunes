# SandRunes Compute Multipliers: Exhaustive Addable Lever Inventory

This document inventories every compute multiplier SandRunes can still add, separates them from multipliers the engine already ships, and excludes levers already falsified on real hardware. It is an engineering backlog and research map, not a claim that every estimated gain has been measured.

## 0. What Counts as a Compute Multiplier

A compute multiplier (CM) is an algorithmic or methodological improvement that increases the useful output obtained from a fixed amount of compute. Anthropic's S-1 glossary defines them as algorithmic and methodological improvements in training and inference that increase the effective output of a given amount of compute; a 4x multiplier means 25 units of compute reach a result that previously took 100, and multipliers compound. For an inference engine such as SandRunes, that reduces to five mechanisms:

1. Fewer bytes moved per token: model weights (W), KV cache (K), activations (A).
2. Fewer operations per token: sparsity, fusions, early exit, pruning, lower precision.
3. More useful tokens per target forward pass: speculative decoding, batched verification, shared-prefix decoding.
4. Work eliminated or reused: prefix caching, prompt compaction, deduplication, checkpoint restore, MoE cache.
5. Better hardware utilization: tiling, fusion, overlap, driver features, tensor cores, autotuning.

A candidate only counts as a multiplier if capability is preserved or gated: numerical parity for kernels, and a KLD/perplexity/NIAH gate for lossy compression or approximation. Gains compound, but the bottleneck oscillates between W, K, and A as multipliers stack, so combined stacks must be measured, not summed.

Status/estimate legend used below:

- SHIPPED: present in the current tree/receipts; listed in Section 1 only to avoid double-counting.
- ADD: not present in SandRunes; needs implementation.
- PARTIAL / EXTEND: a foundation exists (option, prototype, tool, or one vendor/model path) and needs completion or wiring.
- Est. gain: order-of-magnitude hypothesis unless a measured receipt is named. Effort: S (<1 week), M (2-6 weeks), L (1-3 months), XL (multi-month). Risk: L/M/H (H means capability or regression risk needs a gate).

## 1. Baseline: Multipliers SandRunes Already Ships

Do not propose these as new work; extend them instead (see Section 2).

| Area | Already shipped (anchors) |
| :--- | :--- |
| Weight formats and layouts | 29 tested GGUF types; Q1_0 SB8 zero-pcw popcount (144 B) + native mul_mm; TQ1_0/TQ2_0; MXFP4/NVFP4 SB16; Q4_0/Q8_0/Q6_K/IQ4_NL/Q4_0 SB8/SB16/SB2 SoA; IQ4_XS 1/16 prescale; FWHT H64 rotation kernels (AGENTS.md, HARDWARE.md). |
| Matrix and decode kernels | Honeykrisp AGX 0x6f 16-warp 128x128 BK=64 coopmat (2.48-2.70 TFLOPS dense); scalar 8-warp Honeykrisp tiles; AGX 0x6f BN=8/16 narrow cm1 tiles with per-quant split_k defaults, IQ3_XXS/IQ3_S N=4 routing and Q3_K_SB8/Q2_K_SB4 SoA (#149, KE-01/QT-04); NVIDIA Turing DP4A cm1 rows=4 and packed128 K-quants; AMD RDNA2 wave64 MMVQ/MMQ; Intel Gen9 zero-spill SIMD8/16; MoE m/l_warptile_id; MMID_BATCH (AGENTS.md, HARDWARE.md). |
| Hardware ceilings | Decode at ~89-98% of measured DRAM roof on M1 Pro, Steam Deck, RTX 2060 (HARDWARE.md); M1/M4 Metal parity receipts (receipts/APPLE-M4-QWEN4-35B-PR58-RECEIPT.md); 0x6f gives 2.03-2.42x pp512 on M1 Pro models (BENCHMARKS.md). |
| Graph fusions | Fused QKV and SwiGLU decode matvec; RMS_NORM (sandwich, add+mul, mul+rope, set_rows); LayerNorm NORM+MUL(+ADD) and RMS_NORM+SCALE parity (#188, KE-02); SSM conv/hist/state; GDN prologue; ReLU^2 (#193); top-k MoE modes; RoPE+set_rows; FWHT scale/mul; multi-add; MUL_MAT+ADD/ADD; MUL_MAT_ID+ADD_ID+MUL; fused MoE weighted expert reduction MOE_REDUCE (#187, MO-05); partial GQA FlashAttention folding; graph/command-buffer replay (ggml-vulkan.cpp). |
| Speculative decoding | 13 engine types in common/common.h: draft-simple, draft-eagle3, draft-mtp, draft-dflash, draft-dspark, draft-dflash2, draft-lilicorr, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache; docs/speculative.md; shared target/draft buffers and MTP flags; SANDRUNE_DRAFT_VOCAB_LIMIT and QWEN4_MTP_VOCAB_LIMIT tail caps; bounded O(N) longest-suffix retrieval drafter (#185, SP-04). |
| KV cache and attention | f16 + q8_0/q4_0/iq4_nl KV; rotated FWHT KV (QK=32, H128/H64); SKVP v1 per-layer policies + SPH3_KV (3.125 bpb) / SPH2_KV (2.125 bpb) + calibrator; PRO-KV v2; SWA/context checkpoints; unified KV, per-slot KV, preemption, cache-ram, cache-reuse, slot save/restore; QSA top_k_rows sparse attention; dequant-transpose pre-pass; quantized-KV Metal decode (M3 reports, AGENTS.md). |
| MoE, recurrent and memory-augmented models | --moe-k and per-layer MINICPM5_LAYER_K_SCHEDULE; opt-in per-token confidence-threshold expert-k gating with id -1-sentinelized MUL_MAT_ID skip (#193, MO-01); loop repulsion; .kloop v2/v3 adapters (pass count, plan, early-exit env hooks, sparse recurrence); .keng Engram v2 CPU-resident lookup; MoE cache with CPU share (docs/moe-cache.md); hybrid SSM/GDN fusions and GDN chunk-16 prefill; --ple-memory 64M bounded direct-I/O PLE cache (#194); --state-type f32/bf16/f16 recurrent state caches (#195); 185 architectures; diffusion examples (examples/diffusion). |
| Serving and scheduling | llama-server continuous batching, slots, unified KV preemption, prompt cache/RAM cache, cache reuse, idle-slot caching, slot similarity, context checkpoints, SWA checkpoints, speculative decoding in server, n_parallel/batch/ubatch controls, sampling profiles (common/arg.cpp); sandrune serve exposes -np/-b/-ub, --cache-ram auto, context-shift and the --spec-draft-* levers (#152, SV-01/SP-07). |
| Control plane, measurement, driver | sandrune ceiling/recommender (roofline_ceiling.py) with speculative ceiling and auto-f16 KV; coupled W/K/A roof, fail-closed QUALITY_GATE_REGISTRY and persistent ABBA receipt ledger with stacking interactions (roofline_ceiling.py, TP-01/TP-02/TP-04 core); ABBA dominance gate; macOS wired-memory helper; SandRunes-Evolve GF(2)/MAP-Elites/ABBA/Kill Gate; preflight + 14/14 formal suite + SPIR-V verifiers; atomic VkPipelineCache; push descriptors; Honeykrisp 0x6f patch and profiler. |

Headroom implication: decode is already at or near the measured memory roof for tuned formats, so most decode-side multipliers must either reduce bytes (KV/weights/lm_head), eliminate work (caching, pruning, early exit), or turn one weight load into several accepted tokens (speculation and prefix sharing). Prefill and long-context attention still have larger algorithmic and driver headroom. sandrune serve no longer bypasses the shipped server multipliers (SV-01 landed in #152); what remains there is per-device auto-configuration of those knobs (SV-13/TP-05).

## 2. Addable Multiplier Inventory (96 candidates)

Status sync 2026-12-20 (verified against origin/main 9ab63e5, identifier-level): landed since this inventory was written - SV-01 and SP-07 option exposure (#152), KE-01 and the Q3_K_SB8/Q2_K_SB4 half of QT-04 (#149), SP-04 (#185), the LayerNorm NORM+MUL and RMS_NORM+SCALE half of KE-02 (#188), MO-05 (#187), MO-01 (#193), ReLU^2 and IQ2_XS decode (#193), and the TP-01/TP-02/TP-04 core in roofline_ceiling.py. Rows keep their IDs for stability; each affected row now states its residual work. Branch existence is never evidence: check `git log -S'<identifier>' origin/main` before reviving a "pending branch".

The tables use seven families: SP (speculation/drafting), KV (KV cache and attention), MO (MoE/recurrent/architecture execution), QT (quantization/compression/model formats), KE (kernel/execution/graph), SV (serving/scheduling/fleet), TP (tooling/platform/driver). ID references are stable; cross-references use the same IDs.

### 2.1 Speculative Decoding and Drafting (SP-01 to SP-14, 14 items)

| ID | Lever | What to add in SandRunes | Est. gain | Effort/Risk |
| :--- | :--- | :--- | :--- | :--- |
| SP-01 | Adaptive confidence-gated draft length | Per-request rolling acceptance/confidence controller for n_max/n_min and early abort across draft-simple, draft-eagle3, draft-mtp and ngram-*; reuse the p-min pattern already present for DFlash2/DSpark/LiliCorr. Status: opt-in landed for draft-simple + ngram-* (`--spec-draft-adapt`, `--spec-draft-adapt-window`; `tools/sandrune/verify_sp01_adaptive_draft.py`); eagle3/mtp and GPU ABBA pending. | 1.1-1.4x over static n_max on mixed workloads | M / L |
| SP-02 | Self-speculative early-exit drafting | Draft from target intermediate layers or an attached early-exit head (LayerSkip-style), with no separate draft weights; requires speculative KV rollback and verification. | 1.2-2.0x memory-bound decode where it fits | L / M |
| SP-03 | Tree / multi-branch verification | Verify candidate trees (Medusa/Lookahead-style) with a tree attention mask in FlashAttention and one batched target pass, extending the current linear-chain verifiers. | 1.1-1.5x at moderate acceptance | L / M |
| SP-04 | Suffix-array / edit-aware retrieval drafting | SHIPPED (#185): bounded O(N) longest-suffix retrieval drafter. Residual: edit-diff draft proposals and history/file sourcing beyond the prompt; complements ngram-simple/ngram-mod. | 1.2-2x on code rewrite and agent edit workloads | M / L |
| SP-05 | Persistent corpus n-gram statistics | Auto-build and load per-project dynamic/static lookup caches (llama-lookup options exist), update from accepted generations, and share pools across sessions. | 1.1-1.5x on repetitive domains | S / M |
| SP-06 | Batched multi-slot speculative verify | Group verify requests by draft length and budget across parallel server slots so target verification fills the batch instead of forming per-request pocket batches. | 1.2-1.5x server throughput | M / M |
| SP-07 | Draft/target concurrency and placement | Option exposure SHIPPED (#152): sandrune serve passes --spec-draft-n-max/n-min/p-min/ubatch/threads and --spec-type. Placement SHIPPED (opt-in, `sandrune serve --spec-draft-place auto|gpu|second-gpu|cpu`, env `SANDRUNE_SPEC_DRAFT_PLACE`): resolves the drafter to the target GPU, the spare GPU with the most free memory (`-devd VulkanN -ngld 999`, fit-checked), or CPU (`-devd none -ngld 0` + default `--spec-draft-threads`), leaving `-devd` untouched when off; verified by `verify_spec_draft_placement.py`. Residual: true overlap of the draft step with target verification (second-GPU/CPU/mesh-peer pipelining) and benchmark receipts on hybrid hosts. | 1.1-1.5x latency on hybrid/multi-device hosts | M / M |
| SP-08 | Turnkey drafter catalog and conversion | Auto-detect sidecars; convert/quantize EAGLE-3/DFlash/DFlash2/DSpark/LiliCorr/MTP drafts for popular targets; add predicted acceptance and memory cost to sandrune ceiling/recommend; ship verified recipes. | 1.5-3x end-to-end where a drafter exists | M / L |
| SP-09 | Draft head and vocab compression | Generalize lossless draft vocab tail caps beyond the current DFlash-2/Qwen4 paths; quantize or prune draft LM heads with d2t remapping for every drafter. | 1.05-1.25x draft step; fits UMA | S / M |
| SP-10 | Copy-on-write KV rollback for speculation | Snapshot/COW KV for accepted tokens only; discard rejected suffix without full re-copy or recompute; keep state-policy fingerprints valid across rollback. | 1.05-1.15x speculative decode | M / M |
| SP-11 | Draft-aware ubatch and graph replay tuning | Auto-tune --spec-draft-n-ubatch and verify shapes per draft length; select replay templates so odd verify lengths do not trigger tile/FA fallbacks. | 1.05-1.25x speculative step | S / L |
| SP-12 | GPU-resident verification sampling | Fuse rejection sampling, temperature, top-k/min-p and acceptance checks on GPU with the verify pass; eliminate host syncs per draft token; audit --spec-draft-backend-sampling on Vulkan/Metal. | 1.02-1.1x speculative step | M / L |
| SP-13 | Drafter training pipeline | Ship scripts/recipes to train MTP/EAGLE-3/DFlash/DSpark/LiliCorr drafters from target outputs for local models without a released drafter, with acceptance-rate reporting. | Unlocks SP-08/SP-14 for many targets | L / M |
| SP-14 | MTP support beyond current models | Extend MTP checkpoint conversion and graph support to architectures lacking native MTP; share target/draft compute buffers and embeddings by default where safe. | 1.2-2x on MTP-capable models | M-L / M |

### 2.2 KV Cache and Attention (KV-01 to KV-16, 16 items)

| ID | Lever | What to add in SandRunes | Est. gain | Effort/Risk |
| :--- | :--- | :--- | :--- | :--- |
| KV-01 | Radix-tree shared prefix cache | Block-granular KV prefix trie shared across concurrent slots/branches with copy-on-write, extending the slot-level prompt cache and cache-reuse path; largest win for shared system prompts, tool schemas and agent forks. | 1.5-10x prefill compute on shared-prefix workloads | L / M |
| KV-02 | Automatic SKVP/SPH policy calibration | Wire the calibrator/export_skv.py flow into sandrune to generate SHA-verified SANDRUNE_KV_POLICY artifacts and auto-select per-layer iq4_nl/SPH3_KV/SPH2_KV from model, context and quality budget; ship policies for popular models. | 1.2-1.5x KV capacity/I/O (Phase 2 receipt: -23.89% KV allocation at d=4096 with lower PPL than F16) | M / M |
| KV-03 | Online / calibration-free per-head KV allocation | Track channel outliers and head sensitivity during prefill to assign per-head/component bit widths without offline calibration; safe fallback when no policy exists. | 1.1-1.3x KV reduction at parity | M-L / M |
| KV-04 | Attention-aware eviction and sinks | Landmark+recent eviction (StreamingLLM/H2O/SnapKV-style) integrated with FA and context shift; protect attention sinks and evict low-mass blocks; strict quality gate. | 2-5x KV memory/I/O at long context | M-L / H |
| KV-05 | Dense-model block-sparse attention | Page/block importance scoring (Quest/MInference-style top-k KV blocks) and sparse FA for models without a QSA indexer; the existing sparse-disable gate shows some plumbing exists. | 1.5-4x long-context attention | L / M |
| KV-06 | Paged KV plus CPU/NVMe offload | Block allocator with async swap/prefetch for cold KV blocks to host RAM or disk; enables more slots and longer contexts on 16 GB UMA without contiguous reallocation. | 1.2-2x usable context/slots | L / M |
| KV-07 | MLA / latent KV optimized path | Fused absorb/apply and quantized latent-cache kernels for MLA models (the dsv4 KV path exists); vendor tuning for MLA decode/prefill FA. | Large KV I/O reduction on MLA models | M-L / M |
| KV-08 | Full-prefix snapshot, branch and restore | Extend SWA/context checkpoints and slot save to full-prefix snapshots with COW branches for agent tool loops; restore without re-prefill while preserving RoPE and KV policy fingerprints. | 1.5-5x prefill saved per agent turn | M / M |
| KV-09 | FlashAttention coverage and autotuning | Complete quantized-KV FA across vendors, head dims, SWA, MLA, cross-attn, split-K and tree masks; per-GPU/shape autotune of Br/Bc/split_k. | 1.2-2x attention at long context | M-L / M |
| KV-10 | All-quant KV dequant-transpose | Extend the dequant_transpose pre-pass and native FA dequant to every KV type/vendor, fuse into tile loads where profitable, avoid a separate pass; keep existing opt-in guards. | 1.05-1.2x at quantized KV | M / M |
| KV-11 | Output-head / vocabulary projection acceleration | Shortlist or clustered softmax, quantized/pruned lm_head, shortlist cache; lossless path for target logits and grammar-constrained decoding; extend the draft-only vocab-limit idea. | 1.1-1.5x decode for large vocab/small hidden | M-L / H |
| KV-12 | Buffer reuse and allocator tuning | Shared target/draft compute buffers (partial today), in-place residual/norm views, scratch arenas per shape, removal of per-token allocations and syncs. | 1.03-1.1x decode; lower RAM | M / L |
| KV-13 | Cross-layer KV sharing support | Engine and sparse-kernel support for YOCO/CLA-style cross-layer KV reuse and alternating global/local layers, including quantized KV and checkpointing. | Model-dependent 1.5-3x KV reduction | M / M |
| KV-14 | Low-rank KV / token merging | Calibrated PCA/low-rank K/V projection for non-MLA models, or merge/compress cold KV tokens (CaM/AdaKV-style); strict KLD/NIAH gate. | 1.5-3x KV reduction (research) | L / H |
| KV-15 | SWA/hybrid cache policy auto-tune | Auto-pick swa-full vs checkpoints, checkpoint count and KV window from model metadata and memory ceiling; avoid allocating full SWA buffers. | 1.1-1.5x memory/prefill on hybrid models | S-M / L |
| KV-16 | Per-request KV dtype auto-policy | Extend ceiling/serve auto-selection from f16/q8_0 to q4_0/iq4_nl/SPH/SKVP based on context length, memory fit and estimated KLD; print the tradeoff. | 1.1-1.4x KV memory/bandwidth | S-M / L |

### 2.3 MoE, Recurrent and Architecture Execution (MO-01 to MO-13, 13 items)

| ID | Lever | What to add in SandRunes | Est. gain | Effort/Risk |
| :--- | :--- | :--- | :--- | :--- |
| MO-01 | Adaptive per-token/per-layer expert k | SHIPPED opt-in (#193): per-token confidence-threshold gating that zeroes trailing router weights, keeps k_min, and sentinelizes pruned slots to id -1 so MUL_MAT_ID kernels skip the GEMM. Residual: per-layer/per-pass extension and accuracy receipts. | 1.2-2x MoE decode | M-L / M |
| MO-02 | Expert/router pruning and merging tooling | Offline prune rarely routed experts, merge similar experts, prune router heads using routing traces; heal/recalibrate/quantize and export GGUF. | 1.3-2x smaller/faster MoE | L / H |
| MO-03 | Predictive expert prefetch and cache policy | Use layer-l routing to prefetch layer-(l+1) experts; replace/augment the MoE cache (--moe-cache-mib, --moe-cache-cpu-share) with frequency/predictive replacement and async upload. | 1.2-2x CPU-offloaded MoE | M / M |
| MO-04 | Trace-driven expert placement planner | Collect routing traces and optimize -ot/-cmoe placement, cache size and multi-GPU split for UMA/VRAM; integrate with sandrune advise/serve and scripts/moe-cache-tune.py. | 1.1-1.5x limited-VRAM MoE | M / M |
| MO-05 | Cross-vendor MoE fusion parity | SHIPPED (#187): Vulkan MOE_REDUCE weighted expert reduction (the batched/prefill complement of the mat-vec-only MUL_MAT_ID_MUL chain, which stays n_tokens <= 8 / tpe <= 2 on RDNA). Residual: fuse shared-expert path, gate and top-k; keep vendor-scoped defaults. | 1.05-1.2x MoE | M / M |
| MO-06 | Routing load-balance tuning | Use the moe_capacity_flow prototype and routing traces to tune k schedules, loop repulsion, batch routing and expert padding; reduce tail stragglers. | 1.05-1.15x MoE throughput | M / M |
| MO-07 | Engram loader acceleration | Quantize/compress .keng tables beyond Q8 (Q4/FP16), batch lookups, prefetch into L2, place hot tables on GPU while keeping zero-VRAM default. | 1.1-1.5x Engram lookup cost | M / L |
| MO-08 | Adaptive looped depth | Per-token/request confidence-based .kloop pass count (early-exit/halt env hooks exist), automatic plan selection for v3 bundles, expose in serve/recommender. | 1.2-2x on looped models | M / M |
| MO-09 | Recurrent state / GDN tuning | Autotune GDN chunk size, quantize/compress recurrent state and checkpoints, fuse state update and copy; close vendor gaps with scoped guards instead of global defaults. | 1.05-1.2x hybrid prefill/decode | M / M |
| MO-10 | SSM/Mamba2 kernel coverage | Tune conv-state, scan and chunked-scan kernels on Honeykrisp/Metal/RDNA2/Intel; fuse conv+activation; compress SSM checkpoints. | 1.2-2x hybrid prefill | M / M |
| MO-11 | Dense-model early exit / layer skip | Runtime confidence/layer-skip exit (CALM/LayerSkip-style) with correct KV/state handling, plus optional offline fine-tune objective for skipped layers. | 1.2-1.6x decode/prefill | L / H |
| MO-12 | Activation sparsity exploitation | Exploit sparse SwiGLU/ReLU activations or train sparsified variants; add segment-skipping/sparse kernels behind capability gates. | 1.2-2x research bet | L / H |
| MO-13 | Diffusion LM decoding optimization | For examples/diffusion models: reuse KV across denoise steps, adaptive step count/early unmasking, parallel token decoding, fused mask ops. | 1.2-3x diffusion token throughput | M-L / M |

### 2.4 Quantization, Compression and Model Formats (QT-01 to QT-14, 14 items)

| ID | Lever | What to add in SandRunes | Est. gain | Effort/Risk |
| :--- | :--- | :--- | :--- | :--- |
| QT-01 | Automatic mixed-precision quant planner | Per-layer/per-tensor sensitivity from imatrix/KLD drives a bit-width allocation and mixed GGUF output; optimize size/quality Pareto per device class. | 1.1-1.3x bytes at matched KLD | M / M |
| QT-02 | Calibration and KLD gate in CLI | Tier 0 LANDED (opt-in): `sandrune quantize` wraps llama-quantize with `--imatrix-from` (llama-imatrix calibration), `--max-size-gib`, and `--kld-gate` that runs the pre-registered QUALITY_GATE_REGISTRY (base + quant llama-perplexity via `--kl-divergence-base`, or supplied `--kld`/`--ppl-delta-pct`/`--niah`), writes a `*.qt02.json` receipt plus an optional ABBA ledger row, and fails closed (exit 3, rejected output deleted). Residual: a NIAH measurement tool (NIAH must currently be supplied) and the mixed-precision planner (QT-01). | Enables safe lower-bit choices | S-M / L |
| QT-03 | Activation-aware and rotation weight quant | AWQ-style per-channel scaling, calibrated orthogonal/FWHT rotations and incoherence processing at quantization time; reuse fused FWHT-scale/mul runtime kernels. | 0.5-1 bit equivalent at parity | M-L / M |
| QT-04 | Pending low-bit SB/SoA layouts | SHIPPED (#149): Q3_K_SB8 (880 B) and Q2_K_SB4 (336 B) SoA decode and mul_mm. Residual: extend SB2/4/8/16 SoA to Q5_0/Q2_0/Q4_1/TQ*/IQ3_S/IQ1 with producer/consumer/fallback verification. | 1.05-1.25x decode on those quants | M / M |
| QT-05 | Per-tensor placement planner | Auto-choose GPU/CPU/offload and dtype per tensor (-ot patterns) from the exact ceiling, protecting embeddings/lm_head/attention; avoid fit-driven rebuilds. | 1.1-1.5x fit/latency on UMA | S-M / L |
| QT-06 | W8A8 / FP8 / MXFP8 tensor-core GEMMs | Activation quantization with per-channel scales and fallback to F16/BF16; target NVIDIA Ada/Blackwell, AMD RDNA3+, Intel Xe2. | 1.3-2.5x prefill on supported GPUs | L / M |
| QT-07 | Vendor matrix-core coverage | Expose KHR_cooperative_matrix/coopmat2/FP4/FP8 and WMMA/DP4A paths on non-Apple GPUs; extend Evolve device profiles and tile genomes to them. | 2-4x prefill potential | L / M |
| QT-08 | Quantized auxiliary-op coverage | Fill GET_ROWS/embedding/indexer/top-k/cpy gaps for all quant types and vendors; eliminate hidden dequant fallbacks on hot paths. | 1.05-1.2x on affected models | M / L |
| QT-09 | Vocabulary and lm_head compression | Rare-token pruning with lossless tokenizer mapping, separately quantized lm_head, tied embeddings; multilingual round-trip tests required. | 1.05-1.3x decode and smaller model | M-L / M |
| QT-10 | Offline model pruning tooling | Depth (layer-drop), width/head and expert pruning with healing/distillation recovery; export GGUF and auto-benchmark. | 1.3-2x on pruned models | L / H |
| QT-11 | Distillation and adapter training tooling | Teacher-student logit/distillation recipes for local models; train MTP/EAGLE/DFlash/DSpark/LiliCorr drafters and .kloop adapters; LoRA merge/export. | Improves capability per compute; enables SP-08/SP-13 | L / M |
| QT-12 | QAT for 1-2 bit formats | QAT recipes for Q1_0/TQ/IQ and palette-aware rounding plus converter/quantizer support so lower bpw preserves quality. | Quality parity at -0.5 bit | L / H |
| QT-13 | sandrune convert/pull/run pipeline | Planned v1.0 commands; cover FP8, MLX/safetensors and new architectures; emit fused-quant-friendly GGUF plus optional drafters and recipes. | Unlocks model-side multipliers | M / L |
| QT-14 | Generalized lossless vocab tail truncation | Extend QWEN4_MTP_VOCAB_LIMIT/SANDRUNE_DRAFT_VOCAB_LIMIT lossless tail pruning to all drafters and request-time sampling where the tail is unreachable. | 1.05-1.15x head/draft cost | S-M / L |

### 2.5 Kernel, Execution and Graph (KE-01 to KE-14, 14 items)

| ID | Lever | What to add in SandRunes | Est. gain | Effort/Risk |
| :--- | :--- | :--- | :--- | :--- |
| KE-01 | Land pending AGX 0x6f branch | SHIPPED (#149): BN=8/16 narrow cm1 tiles, per-quant split_k defaults, IQ3_XXS/IQ3_S N=4 routing, Q3_K_SB8/Q2_K_SB4 SoA and the mul_mm grid (formerly perf/track1-hk-0x6f-bn8-bn16-sb, c05094e/b37dfc1). Kept for ID stability. | Realized; see HARDWARE.md receipts | M / M |
| KE-02 | Vulkan fusion parity with Metal | LayerNorm NORM+MUL/ADD/SCALE and RMS_NORM_SCALE SHIPPED (#188). Remaining verified gap: GATED_DELTA_NET+CPY (Metal GDN_CACHE) - write GDN state snapshots straight into the recurrent cache and elide the cpy. Add-chain variants and SSM_CONV+SiLU are already present on Vulkan and are falsified as gaps (MAX_FUSED_ADDS=9; pipeline_ssm_conv_silu_f32); add fusion tests. | 1.05-1.15x affected models | M / M |
| KE-03 | Prefill QKV and gate-up fusion | Extend fused QKV/SwiGLU decode matvec techniques to prefill mul_mm/coopmat where shared-memory and slot constraints allow, plus MoE expert-aware grouping; preserve vendor gates (Turing QKV opt-in). | 1.05-1.2x prefill | M / M |
| KE-04 | Graph concurrency and software pipeline | Overlap independent matmuls (Q/K/V, gate/up), async compute/transfer queues, timeline semaphores, pending AGX software-pipeline branch; replace full-pipe barriers with tight scopes. | 1.1-1.3x mixed graphs | M-L / M |
| KE-05 | Shape-specialized autotune database | Offline ABBA/Evolve sweep per (GPU, driver, quant, m/n/k, KV type) and persist tile/warp choices in a lookup DB; runtime lookup with deterministic replay. | 1.05-1.2x across shape cliffs | M / M |
| KE-06 | Evolve v2 unseen-chip bootstrap | Implement the planned item in tools/sandrune/design_space/design_space_matrix.json: auto device profile and search for hardware without hand tuning, gated by per-device patch export. | Prevents regressions; 1.05-1.3x on new GPUs | M / M |
| KE-07 | Shader specialization and compiler tuning | Specialization constants, removal of runtime branches and unnecessary robust accesses where safe, NIR/glslc flags, pipeline-cache prewarm; keep formal bounds. | 1.05-1.15x kernel time | M / L |
| KE-08 | Graph optimization pass expansion | Constant folding, view/contiguity propagation, redundant dequant/copy elimination, in-place ops, shape-specialized graph replay; verify with SPIR-V/event certificates. | 1.05-1.15x end-to-end | M / M |
| KE-09 | Scratch arenas and sync removal | Alias-safe scratch arenas, in-place residual/norm, async pinned uploads, remove host-device syncs and per-token allocations. | 1.03-1.1x and lower RAM | M / L |
| KE-10 | Host per-token overhead reduction | GPU sampling/top-k, faster sampler kernels, batch detokenization, allocation-light server request path; benchmark small-model tg64. | 1.05-1.2x on small models | S-M / L |
| KE-11 | CPU backend vectorization | NEON/SVE/i8mm/AVX-VNNI kernels for uncovered quants, packed GEMM/threadpool tuning, NUMA awareness; helps MoE offload, Engram, encoders and CPU-only. | 1.3-2x CPU-offload/encoder work | M-L / M |
| KE-12 | Bare-metal runtime multipliers | Extend freestanding CPU kernels beyond F32/F16/Q4_0/Q8_0/Q4_K/Q6_K, wider SIMD/SVE, RDNA2 PM4 GPU compute path, SMP scheduling. | Enables low-bit models; 1.5-3x bare-metal | L / M |
| KE-13 | Multimodal, audio and diffusion kernels | Conv2d/3d split-K, group_norm, attention/FA tuning, ViT token reduction/tiling, batched mmproj prefill; tune libggml-vulkan drop-in for whisper.cpp and stable-diffusion.cpp. | 1.3-3x encoder/diffusion | M-L / M |
| KE-14 | Local multi-GPU split planner | Auto-pick --split-mode, --tensor-split, main GPU, layer boundaries and pipeline micro-batches from bandwidth/VRAM; minimize cross-GPU transport. | 1.2-1.8x multi-GPU | M / M |

### 2.6 Serving, Scheduling and Fleet (SV-01 to SV-13, 13 items)

| ID | Lever | What to add in SandRunes | Est. gain | Effort/Risk |
| :--- | :--- | :--- | :--- | :--- |
| SV-01 | Unlock shipped multipliers in sandrune serve | SHIPPED (#152): serve exposes --parallel/-np 1..16, --batch-size, --ubatch-size, --cache-ram auto (half of safe headroom, off under 256 MiB, -1 refused on UMA), context-shift, and the --spec-draft-* levers with fit checks. Residual: per-device auto-configuration of those knobs (fold into SV-13). | Restores 1.2-3x on multi-turn/agent workloads | S / L |
| SV-02 | Cache-aware scheduling and routing | Route work to the slot or peer with the best matching cached prefix; combine with KV-01; schedule by cache-hit cost and avoid evicting hot prefixes (--cache-idle-slots hooks exist). | 1.2-3x effective prefill on server/fleet | M / M |
| SV-03 | Disaggregated prefill/decode | Split prefill and decode across local devices or mesh peers; compress/transport KV; long prompt prefill runs on a fast GPU while decode stays on a memory-rich node. | 1.2-2x heterogeneous fleet throughput | L / M |
| SV-04 | Mesh/multi-node model parallelism | Extend Fleet Mesh from whole-request proxying to pipeline/tensor/expert parallel across peers with planner, quantized activation/KV transport, timeouts and failover. | Up to N-device scale (network-bound) | XL / H |
| SV-05 | Speculative-aware continuous batching | Mixed prefill/decode batches with per-request draft budgets, draft-length grouping, fair preemption and tuned -b/-ub; expose scheduler controls. | 1.2-1.5x server throughput | M / M |
| SV-06 | Persistent prompt-cache index | Disk-persisted, content-addressed prefix cache surviving restart (model + KV policy + RoPE fingerprint keyed), hit-cost-aware LRU, optional peer sharing; validate SKVP state fingerprints. | 1.5-5x agentic/multi-session prefill | M / M |
| SV-07 | Shared-prefix parallel sampling | Best-of-N, beam or self-consistency with a shared KV prefix and COW at divergence; tree verification across n samples. | Up to n x prefill savings | M-L / M |
| SV-08 | Context compaction and prompt compression | Official chat/Code Mode context manager: dedup tool results, summarize old turns, select RAG snippets, prune tool schemas, stable prefix ordering for cache hits. | 1.2-5x effective on long agent loops | M / H |
| SV-09 | Model cascade routing | Cheap-first routing to a small local model or peer, escalating on confidence or task class to a larger model; per-task thresholds. | 1.5-3x average workload compute | M / M |
| SV-10 | Result dedup and caching | Hash identical deterministic requests and batch identical embedding inputs; optional semantic cache behind an explicit flag; never cache nondeterministic sampling without exact replay. | Workload-dependent up to 10x | S-M / L |
| SV-11 | Lifecycle and warm-start multipliers | Model preload/warmup, shared weights across worker processes, hot-swap, pipeline-cache distribution, memory-tiered configs; fewer cold starts and load stalls. | Startup/memory fit; less recompute | M / M |
| SV-12 | Sustained energy and thermal throughput | Active CPU governor, GPU power/clock caps (planned v1.0), thermal-aware batch/thread profiles, tokens/J reporting; protects sustained fanless throughput. | 1.1-1.5x sustained on constrained thermals | S-M / L |
| SV-13 | Auto-configuration planner | Combine ceiling/recommender with measured device flags to emit per-model serve setup (quant, KV policy, drafter, MoE cache, slots, batch) and predicted t/s. | Avoids misconfig; 1.1-2x real-world | S-M / L |

### 2.7 Tooling, Platform and Driver (TP-01 to TP-12, 12 items)

| ID | Lever | What to add in SandRunes | Est. gain | Effort/Risk |
| :--- | :--- | :--- | :--- | :--- |
| TP-01 | Quality gates for every multiplier | Core SHIPPED in roofline_ceiling.py: fail-closed QUALITY_GATE_REGISTRY with pre-registered KLD thresholds and registry versioning. Residual: automated KLD/perplexity/NIAH plus functional parity receipts for quant/KV/spec/pruning changes, fail closed in CI/preflight; fingerprint policies beyond SKVP (SKVP precedent). | Protects capability (gate) | M / L |
| TP-02 | ABBA autotune DB and perf CI | Core SHIPPED in roofline_ceiling.py: persistent ABBA receipt ledger (schema, validation, verdicts, stacking interactions). Residual: persist per-device/per-shape ABBA results and gate regressions on synthetic plus real models in CI; reuse vk_runner/test-inference-levers harness. | Ensures multipliers compound safely | M / L |
| TP-03 | Profiler and telemetry expansion | Op-level roofline attribution, W/K/A byte counters, server concurrency tracing, memory/KV breakdown, tokens/J; extend SANDRUNE_PROF/SANDRUNE_PROF_FILTER. | Finds the next bottleneck | M / L |
| TP-04 | Combined-stack ceiling estimator | Core SHIPPED in roofline_ceiling.py: coupled W/K/A roof with bottleneck shares and speculative acceptance (coupled_roof_tps, stack_multiplier). Residual: add MoE-cache and batching terms and emit the recommended config without double-counting. | Prioritization and auto config | M / M |
| TP-05 | Per-model/per-device recipes | Ship auto-validated recipes for flagship models with drafter, KV policy, k schedule, quant and batch; auto-apply in sandrune serve. | 1.1-2x vs generic defaults | S / L |
| TP-06 | Honeykrisp 0x6f driver upstream | Upstream the coopmat patch, pass CTS, verify F32 matrix semantics, improve tiling/register allocation and package a preview ICD cleanly. | 2-4x prefill potential on Linux AGX | L / M |
| TP-07 | Zero-copy external memory | Add VK_EXT_external_memory_host to Mesa and userptr support to drm/asahi; instant mmap load with no double residency (currently blocked in userspace only). | Startup latency and memory fit | XL / M |
| TP-08 | Vendor tensor-core driver exposure | Bring coopmat2/FP8/FP4/WMMA paths to NVIDIA Ada/Blackwell, AMD RDNA3/4 and Intel Xe2 via Vulkan extensions and portable shader selection. | 1.5-4x prefill on supported GPUs | L / M |
| TP-09 | OS memory and cache hints | Hugepages/madvise for 16 KiB Asahi pages, VK_EXT_memory_priority, L2/SLC persistence, zero-copy BO/DMA-BUF sharing, page-cache tuning. | 1.05-1.2x and better load/memory fit | M / M |
| TP-10 | ARM ISA / SME and bare-metal SIMD | SME/SVE2 kernels on M4+ for CPU-offload/Engram/draft; i8mm/dotprod for ARM servers; parity with desktop CPU SIMD in bare-metal. | 1.2-2x CPU-side work | M / M |
| TP-11 | Async scheduling and AOT compile | Timeline/sync2 barrier scopes, multi-queue scheduling, ahead-of-time shader/pipeline-cache prewarm per device; reduce bubbles and first-run cost. | 1.05-1.15x plus startup | M / L |
| TP-12 | Workload benchmark harness | Multi-user/agent-load server benchmark: concurrency, prefix hit rate, tokens/J, p50/p99 latency, memory headroom; wire into CI and recipes. | Measurement force multiplier | M / L |

## 3. Falsified, Blocked or Do Not Re-Try (Without New Silicon Evidence)

Consult AGENTS.md Section 5, docs/sandrune/FALSIFICATIONS.md, docs/sandrune/HARDWARE.md#rejected-experiments, and tools/sandrune/design_space/design_space_matrix.json before reviving any of these. Repeating them without new hardware evidence is not a candidate multiplier.

| Area | Rejected / falsified item | Evidence anchor |
| :--- | :--- | :--- |
| 1-bit kernels | T-MAC 4-bit LUT as default Q1_0 (2.31x slower than popcount on AGX) | HARDWARE.md rejected experiments; AGENTS.md |
| 1-bit kernels | FP16 sign-select Q1_0 (2.15x slower), 1-row streaming q1_0 pc (-20%), rm_pc=8 (-17.3%) | HARDWARE.md |
| AGX 0x6f tiles | 4-warp 128x128 (WM=64,WN=64) or BF16 mul_mat_l; 16x16x16, BK=16, WM=64/WN=32 tiles; cache_a_row preload; 8-column SLM reshape | AGENTS.md Section 5; HARDWARE.md |
| AGX FlashAttention | kvsep/direct, FA_Q_IN_REGS=1, Br=32 double-Br | AGENTS.md; FALSIFICATIONS.md |
| Quant matvec | 8-lane Q6_K (-22.7%), unhoisted IQ4_XS/MXFP4 LUTs (-8% to -68%), 128-bit F16 matvec (flat), Q6_K_SB8 default on NVIDIA | AGENTS.md; FALSIFICATIONS.md |
| MoE and cross-vendor | Q4_K/Q5_K phased B-split on Honeykrisp (-27% to -50%); Q4_K/Q5_K MMID_BATCH on AGX; fused 3-output QKV default on Turing; Intel Gen9 nr=2 at n>=5 and Br=8; RDNA2 mmv_row_groups | FALSIFICATIONS.md; HARDWARE.md |
| Apple M4 KosmicKrisp | GDN SLM prefill, rms_subgroups, Q3_K n=1 FP16-B regressions on KosmicKrisp (keep MoltenVK/M4 scoping) | HARDWARE.md |
| Memory and split | 70/30 CPU+GPU UMA split (6.70 t/s CPU straggler); VK_EXT_external_memory_host in userspace Mesa (kernel userptr missing) | AGENTS.md; HARDWARE.md |
| KV codecs | geom_equil_d4_2b 2-bit D4 lattice KV closed/pruned (Qwen3 NIAH 3/10, MCQ 2/12) | M3-GEOMETRIC-KV-PHASE2-REPORT.md |
| Quant prototypes | Paired-pipage dependent rounding and discrepancy-minimization heuristic verdicts were mixed/killed in wave1 receipts (do not productize without new gate) | tools/sandrune/design_space/design_space_matrix.json |
| MoE prototypes | Sinkhorn 2-switch gate failed capacity target; expander DeepSelect mixed | design_space_matrix.json |
| Ternary/LUT Metal | simd_ballot K-loop bit-plane pack, 8-entry ternary half-table LUT, half LUT overflow, in-loop row branching; Q2_0 Metal TG-LUT stride/NR changes | FALSIFICATIONS.md |

Parked items that need a fresh verdict before revive: pair-VQ / SPH pair KV prototypes on branch feat/pair-vq-falsification, and older experimental branches not merged into main. Treat branch existence as a lead, not as evidence.

## 4. Highest-ROI Sequence

Tier 0 (days to ~1 week each; mostly wiring, measurement, or verification). Status 2026-12-20 in brackets:

1. SV-01 expose shipped multipliers in sandrune serve. [LANDED #152]
2. TP-01/TP-02/TP-04 add quality gates, ABBA receipts and combined ceiling estimates so every later multiplier is safe and countable. [CORE LANDED in roofline_ceiling.py; residual: CI wiring, MoE-cache/batching terms]
3. KE-01 verify and land pending AGX branch; KE-02 close the clear Vulkan fusion gaps vs Metal. [KE-01 LANDED #149; KE-02 LayerNorm/RMS_NORM_SCALE LANDED #188; GDN+CPY in flight]
4. SP-01/SP-07/SP-09 improve draft control, expose all draft options, generalize vocab caps; KV-16/QT-02 automate KV dtype/quant quality choices.
5. TP-05/SV-13 ship validated per-model recipes and auto-configuration.

Tier 1 (weeks; algorithmic or wiring wins with existing infrastructure):

1. KV-01/ SV-02 / SV-06 radix prefix sharing, cache-aware scheduling, persistent cache index.
2. KV-02 integrate SKVP calibration; KV-08 full-prefix snapshots for agents.
3. SP-08 drafter catalog/conversion and acceptance prediction in ceiling/recommender.
4. MO-03/MO-04 expert prefetch and trace-driven placement; MO-05 cross-vendor MoE fusion parity.
5. QT-01/QT-03 mixed-precision and rotation/AWQ-style quantization pipeline.
6. KE-05 shape-specialized autotune DB; KE-03 prefill QKV/gate-up fusion; SV-05 speculative-aware batching.
7. SV-08 context compaction/prompt compression in chat/Code Mode; SV-09 cheap-first model cascade.

Tier 2 (multi-week to months; larger architectural bets with big ceilings):

1. KV-05 dense block-sparse attention; KV-07 MLA latent KV kernels; KV-11 lm_head/vocab acceleration.
2. MO-01 adaptive expert k; MO-08 adaptive looped depth; MO-13 diffusion decoding optimization.
3. SP-02 self-speculative early exit; SP-03 tree verification; SP-13/SP-14 drafter/MTP training and support.
4. QT-06/QT-07 W8A8/FP8/MXFP8 and vendor tensor-core paths; KE-11 CPU backend; KE-13 multimodal/audio/diffusion kernels.
5. SV-03 disaggregated prefill/decode; SV-04 mesh model parallelism; KE-14 local multi-GPU planner.
6. TP-06 Honeykrisp upstream/CTS; TP-07 external memory host; TP-08 vendor tensor-core exposure; TP-10 ARM SME/SVE.

Tier 3 (research or training-heavy; gate hard before productizing):

1. MO-02 expert pruning/merging; MO-11 dense early exit/layer skip; MO-12 activation sparsity.
2. QT-10 pruning tooling; QT-11 distillation/drafter training; QT-12 QAT for 1-2 bit.
3. KV-03 online per-head KV allocation; KV-04 attention-aware eviction; KV-13 cross-layer KV sharing; KV-14 low-rank/token-merged KV.
4. TP-07 kernel/driver userptr work; TP-08 vendor extensions; bare-metal GPU compute parity.

## 5. Validation Protocol and Ledger

Every candidate must produce the same five-part receipt before becoming a default:

1. Hypothesis: name the bottleneck flow (W, K, A), the mechanism, and the predicted token/byte/op change.
2. Correctness: test-backend-ops (stock and HK_ENABLE_COOPMAT=1 where applicable), fusion/event/SPIR-V checks, unit tests, zero register spills under SANDRUNE_PROF=1.
3. Capability gate: KLD/perplexity/NIAH (for lossy quant/KV/spec/pruning) against the reference with a pre-registered threshold; lossless paths must be bit/functional exact.
4. Performance gate: paired ABBA/BAAB on target silicon with real models (pp512 and tg64 plus long-context/agent shape where relevant); report exact us/GFLOPS/TFLOPS/t/s, memory, and tokens/Joule.
5. Promotion: enable by default only for the device/quant/shape where it won; keep opt-in env flags and vendor-scoped guards for everything else; record the result or falsification in docs/sandrune/FALSIFICATIONS.md and HARDWARE.md.

Ledger fields: ID, baseline commit, device/driver, model+quant, context/KV policy, draft config, measured delta (t/s, KLD, RAM, spills), stacking interaction (which other multipliers were active), config/flag, receipt path.

Stacking caution: do not sum individual multipliers. As the 2026 I/O survey notes, stacking shifts the dominant bottleneck between weight, KV and activation traffic; a speculative win can be erased when KV traffic dominates, and a KV compression win can expose a weight bottleneck. Measure the combined stack with SV-13/TP-04.

## 6. Evidence and Sources

Local repository evidence:

- AGENTS.md (repo map, invariants, environment reference, falsifications).
- docs/sandrune/HARDWARE.md (benchmarks, rejected experiments, platform support, verification).
- docs/sandrune/MAC-PARITY-BLUEPRINT.md (silicon inventory, serving multipliers, roadmap).
- docs/sandrune/FALSIFICATIONS.md (historical and Dec 2026 multi-vendor falsifications).
- docs/sandrune/M3-GEOMETRIC-KV-PHASE1-REPORT.md and PHASE2-REPORT.md (SKVP, SPH3/2 KV, D4 2-bit kill gate).
- docs/speculative.md and docs/moe-cache.md (shipped speculative and MoE-cache features).
- tools/sandrune/sandrune (serve flags and hardcoded defaults), tools/sandrune/roofline_ceiling.py, tools/sandrune/design_space/design_space_matrix.json, tools/sandrune/evolve/README.md.
- ggml/src/ggml-vulkan/ggml-vulkan.cpp and ggml/src/ggml-metal/ggml-metal-fusion.cpp (fusion coverage audit).
- BENCHMARKS.md and CHANGELOG.md (measured baselines).

External sources:

- Anthropic, Expanding our safeguards on AI research (compute multiplier definition): https://www.anthropic.com/news/expanding-safeguards-ai-research
- Fast Company, Anthropic IPO filing and compute multipliers: https://www.fastcompany.com/91640634/anthropics-ipo-filing-reveals-a-strategy-to-undercut-its-ai-rivals
- I/O for LLM inference: a survey of storage and memory bottlenecks (2026): https://link.springer.com/article/10.1007/s10462-026-11651-1
- LEAP: Layer-wise Exit-Aware Pretraining for Efficient Transformer Inference (2026): https://aclanthology.org/2026.acl-industry.52.pdf
