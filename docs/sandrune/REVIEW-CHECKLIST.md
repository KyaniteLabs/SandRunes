# SandRunes Code Review Checklist

Consult this checklist during **review** of Vulkan C++/GLSL, fusion, numerical, or CLI changes. Mechanical checks (syntax, lint, dashes, version sync, formal suite, ASCII) belong in `python3 tools/sandrune/preflight_check.py`; this document covers **judgement calls** that deterministic linters miss.

---

## 1. Custom Vulkan Storage Layouts (e.g., `Q1_0_SB8`)

When introducing or modifying a non-AoS storage layout, verify **every producer, transfer, consumer, and fallback** end to end:

- **Explicit provenance:** Track actual stored byte ranges per buffer (never infer storage format solely from tensor shape/device, because GPU `CPY`/`SET_ROWS` or host-mapped buffers write AoS).
- **Host transfers:** Cover `set_tensor`, `set_tensor_2d`, `set_tensor_async`, `set_tensor_2d_async`, `set_tensor_n`, `get_tensor`, `get_tensor_2d`, `get_tensor_async`, `get_tensor_2d_async`, `get_tensor_n`, `cpy_tensor`, `cpy_tensor_n`, `memset_tensor` (including unaligned partial ranges), and `buffer_clear`. Anchor read/write offsets to `vk_tensor_offset(tensor)` + `tensor->view_offs + offset`.
- **Sub-view safety:** Require `dst_full` (`!dst->view_src || (dst->view_offs == 0 && ggml_nbytes(dst) == ggml_nbytes(dst->view_src))`) before marking a destination base range in the custom layout.
- **GPU writers & `supports_op`:** Clear or preserve provenance in `ggml_vk_cpy` and `ggml_vk_set_rows`. Reject unsupported views (`view_offs % superblock_bytes != 0` or non-preserving `CPY`) in `ggml_backend_vk_device_supports_op` using a buffer-free shape check (`base->buffer` may be null during graph planning).
- **Consumer & fallback completeness:** Verify `mul_mat_b_type`, `mul_mat` (`swap_inputs`, small-N matvec redirect), `mul_mat_q_f16` (`dequant` fallback), `mul_mat_id` (`ggml_vk_use_mul_mat_vec_id` and `mul_mat_id_q_f16`), `get_rows`, and `cpy_quant_f32`. Exclude unsupported device tiers (`coopmat2`, `!fp16`) explicitly.
- **Fusion interaction:** If a small-N guard redirects `dst->ne[1] == 1` away from `mul_mat_vec` into `mul_mat_q_f16`, share the exact predicate with `ggml_vk_can_fuse` (`MUL_MAT + ADD`) and assert `ctx->num_additional_fused_ops == 0` before `mul_mat_q_f16`.

## 2. Vulkan Graph Fusions

When adding or modifying a fused op in `ggml-vulkan.cpp`:

- **Misalignment specialization:** If `can_fuse` relaxes alignment on any operand (`get_misalign_bytes(...) != 0`), specialize `init_pushconst_tensor_offsets` in `ggml-vulkan-push-constants.h` — the generic template runs `GGML_ASSERT(get_misalign_bytes == 0)` even in Release builds.
- **Elided-intermediate self-references:** `ggml_can_fuse_subgraph` checks total internal use count, not `use_count == 1`. Explicitly reject graphs where an auxiliary operand (`w`, `res`, `gate`) points to an elided intermediate node (`rms`, `mul0`, `conv`).
- **Exact-aliasing race check:** Setting `op_srcs_fused_elementwise[k] = true` permits exact base+size aliasing with `dst`. Reject overlap whenever strides differ (`nb[1]`/`nb[2]`) or misalignment differs, so workgroups cannot race across permuted elements.
- **Allocator liveness:** Call `add_pattern_alloc_deps` in `ggml_vk_graph_optimize` for multi-output or multi-stage patterns so `ggml_gallocr` does not alias inputs with outputs and silently disable fusion.
- **Dual-output & partials:** Set `ctx->fused_ops_write_mask` for every intermediate output that stays live, skip conflicting `do_add_rms_partials` paths, and verify 64-token bit-identical greedy parity (`fused` vs `GGML_VK_DISABLE_FUSION=1`).

## 3. FP16 Pre-Scaling & Tile Bounds

- **Two-sided FP16 bounds:** Whenever pre-scaling weights/scales into FP16 to prevent overflow, verify **both** the overflow ceiling (large outliers, e.g., `|b| > 1,000`) **and** the subnormal underflow floor (tiny inputs like `2^-19` and `17 * 2^-18`). Encode both checks in `tools/sandrune/verify_formal.py`.
- **`BK=64` tail guards:** Every `QUANT_K = 32` loader enabled for `BK=64` must guard the second 32-element block against `end_k` and zero-fill `buf_a` in the `else` branch.
- **Subgroup portability:** Never hardcode subgroup size `32`; require `subgroup_require_full_support` under `USE_SUBGROUP_ADD_NO_SHMEM` and verify `subgroup_min_size_16` when shifting `gl_SubgroupSize >> 3u` or `>> 4u`.
- **Shared-memory budgets:** Model exact `f16acc` and `f32acc` byte budgets (including `row_ids[BN] = BN * 4 B` for `MUL_MAT_ID`) in `ggml_vk_matmul_shmem_support` and Z3 Model 1.7.

## 4. Multi-Seat Review Hygiene

- Run **one live delegate per review seat**; never spawn a duplicate review while another is still running on the same scope.
- Cap external semantic audits at **1 round** after deterministic validators (`preflight_check.py` and `bench_ledger_validate.py`) pass. Reopen only for a new math, crash, or leak blocker.
- Keep review prompts scoped (`git diff <base>..<head>`) with explicit tool-call bounds for high-iteration models so reviews finish cleanly with concrete `file:line` verdicts.
- Verify every P0/P1 fix on real hardware across both `KHR_coopmat` and scalar/non-DP4A paths before merging.

## 5. Mobile UI (iOS Swift 5.9 / Android Compose) & Evolve Residency Gates

- **Hygiene & ASCII scans:** Exclude build/cache directories (`build`, `.gradle`, `.build`, `__pycache__`, `.swiftpm`, `.git`) and include `.mm`, `.m`, `.cc`, `.modulemap`, `.plist`, `.xcprivacy`, `.gitignore`, and `.gitattributes` in source scans. Set `PYTHONDONTWRITEBYTECODE: "1"` in CI workflows that run Python tests after Gradle/Xcode builds.
- **Swift 5.9 / Kotlin concurrency & file import safety:** Keep `@MainActor` initializers out of nonisolated default parameter expressions; stage large local model copies off `@MainActor` (`Task.detached`) while balancing `startAccessingSecurityScopedResource`; copy regular file bytes via streaming file handles rather than symlink-preserving `copyItem`; reject replacing an actively loaded model ID before opening document streams or touching disk; deduplicate case-insensitive model IDs on startup rediscovery; rethrow `CancellationException` cooperatively and delete temp files on cancel.
- **Cold-DRAM residency & anomaly gates (`tools/sandrune/evolve/`):** Treat missing or unknown measured working-set bytes fail-closed (`1.000` ceiling, never fall back to requested `cold_pool_mib`); evaluate every admitted candidate against its own measured `effective_working_set_bytes` so archive selection and anomaly stops are strictly order-independent; suppress patch export after any anomaly stop.

## 6. Benchmark Model Policy, Review Routing & Pre-Run Checks

- **Approved modern benchmark models:** Use `Qwen4-35B`, `Qwen3.8-27B`, or the smaller `Qwen3.5` line for Qwen runs, and latest `Gemma4` for Gemma runs (plus `MiniCPM5-15B-A2.5B`, `Bonsai-27B`, `LFM3`). Use an older Qwen/Gemma generation only when no equivalent size exists in those lines, and state the reason explicitly.
- **Independent multi-seat verification:** Route critical engine, inference, and harness changes through at least two independent review seats; adjudicate every finding against live code and tests before merging.
- **Pre-run host verification:** Before remote benchmarks or host troubleshooting, verify live target connectivity, check AC/battery power state on portable hosts so thermal throttling does not skew measurements, and verify local model cache sizes (`du -sh`) rather than assuming metadata directories hold full weights.

## 7. Control-Plane Single Source of Truth and Operator Journey Gates

- **Versioned routing logic:** Keep Auto routing policy, utility-role exclusion, system-turn normalization, concurrency semaphores, and attribution headers inside `tools/sandrune/`. Avoid out-of-tree wrapper scripts exceeding 20 lines that fork routing behavior away from the Web UI, CLI, or TUI.
- **Operator-journey acceptance:** Treat raw HTTP API probes as insufficient for user-facing changes. Run `python3 tools/sandrune/operator_journey_gate.py` against the Web UI, `sandrune chat`, `sandrune-tui --once`, and deployed host git-SHA parity before claiming readiness.
- **Safe transfers and cleanup:** Use `python3 tools/sandrune/fleet_ops.py` checks (`check-route` and `safe-rm`) before bulk transfers or staging removals so overlay WAN hairpins, `ssh -n` stdin swallowing, and symlink-targeted deletions fail closed.
