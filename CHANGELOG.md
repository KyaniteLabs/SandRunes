# Changelog

All notable changes to **SandRunes** (`KyaniteLabs/SandRunes`) are documented in this file.

## [Unreleased]

Correctness, security, and performance work landed on `main` after `v0.9.0` (PRs [#131](https://github.com/KyaniteLabs/SandRunes/pull/131) through [#161](https://github.com/KyaniteLabs/SandRunes/pull/161)). There is no version bump here: the current release remains `v0.9.0`.

### Security & Server Guards

- **Loopback CORS pinning (`tools/sandrune/sandrune`, `tools/sandrune/test_server_security.py`) ([#159](https://github.com/KyaniteLabs/SandRunes/pull/159)):** `sandrune serve` now passes `--cors-origins localhost` for loopback binds when the caller omits `--cors-origins`, so `llama-server` no longer keeps its upstream `cors_origins="*"` default, which short-circuits the DNS-rebinding (`Host`) and CSRF (`Origin` / `Sec-Fetch-Site`) guards. Explicit overrides and non-loopback `--share-token` flows are preserved. `test_server_security.py` adds a deterministic offline live-server suite (a foreign `Host` on a loopback connection is rejected with `403`, a cross-origin simple request is rejected with `403`, a same-origin authenticated request is allowed, `/health` is public, and `/v1/models` requires an API key).
- **CI live-guard fail-closed (`tools/sandrune/test_kloop_v3_server.py`, `.github/workflows/sandrune-ci.yml`) ([#159](https://github.com/KyaniteLabs/SandRunes/pull/159)):** `SANDRUNE_CI_REQUIRE_KLOOP_V3` makes the live `llama-server` tests fail instead of silently skip when no build directory is set.
- **Sandbox, mesh SSRF parity, ThermalGate, atomic saves (`tools/sandrune/code_mode.py`, `tools/sandrune/mcp_bridge.py`, `tools/sandrune/mesh.py`, `mobile/ios/src/ThermalGate.hpp`, `tests/mesh_ssrf_vectors.json`) ([#144](https://github.com/KyaniteLabs/SandRunes/pull/144)):** Code Mode fails closed when Linux seccomp-BPF is unavailable (unless `SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE=1`), reaps killed worker groups and joins serve threads, expands secret redaction (Basic, `X-Api-Key`, query tokens, JSON secret keys), guards `ThermalGate` hot/since with `std::mutex`, and shares one SSRF conformance vector suite across `mesh.py`, `mcp_bridge.py`, Swift, and Kotlin.
- **Control-plane and runtime guardrails (`tools/sandrune/`, `src/`, `mobile/`, `.github/workflows/`) ([#138](https://github.com/KyaniteLabs/SandRunes/pull/138), [#148](https://github.com/KyaniteLabs/SandRunes/pull/148)):** Engram v2 header-authenticated flag moved to a non-overlapping bit with pairwise `static_assert`, single-pass streaming payload-plus-header SHA-256, strict `KYANITE_ENGRAM_THREADS` parsing, and removal of the dead `Registry` class; mesh peers are DNS-pinned to a validated numeric IP (blocking rogue mDNS/split-DNS/metadata rebinding), the recommender models the SWA KV window, and the DFlash CLI guards fail fast when `--spec-type dflash` omits `--draft-model`.
- **Release and runtime invariants (`mobile/`, `src/`, `tools/server/`, `.github/workflows/`) ([#145](https://github.com/KyaniteLabs/SandRunes/pull/145), [#147](https://github.com/KyaniteLabs/SandRunes/pull/147)):** The Mesa Honeykrisp `0x6f` patch uses release-safe runtime checks instead of `-DNDEBUG`-strippable `assert`/`pack_assert`, the Metal backend fixes error-path leaks and unifies `DISABLE > ENABLE` env precedence, Engram v2 is owned via `std::shared_ptr<void>` on `llama_model` (eliminating a `64 GiB` mmap leak), and shared `src/models/sandrune_io.hpp` uses `O_NOFOLLOW` fail-closed probing.

### Engine Correctness (`src/`, `ggml/`)

- **SP-09 drafter-wide lossless vocab tail cap (`src/llama-graph.cpp`, `src/llama-graph.h`, `src/models/eagle3.cpp`, `src/models/dspark.cpp`, `src/models/qwen4exp.cpp`, `tools/sandrune/sandrune`, `tools/sandrune/verify_draft_vocab_cap.py`):** `SANDRUNE_DRAFT_VOCAB_LIMIT` (`sandrune serve --draft-vocab-limit`, opt-in, unset by default, floor 256) now caps the draft LM head for every full-vocab drafter (EAGLE-3, DSpark, Qwen4 MTP, DFlash-2) through one `llm_graph_context::build_draft_lm_head` helper: the head matmul runs over the first M rows, active logits are shifted by +1000 so the zero-padded tail has probability 0, and the result is padded back to the full-vocab shape so target verification stays lossless. Skipped for `d2t` heads and softcapped DSpark heads; `QWEN4_MTP_VOCAB_LIMIT` keeps precedence for Qwen4 MTP. Registered in `SANDRUNE_OVERRIDE_VARS`; verified by `tools/sandrune/verify_draft_vocab_cap.py` (preflight).
- **BF16->F16 safety-memo invalidation and pipeline-cache locking (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan-common.h`) ([#158](https://github.com/KyaniteLabs/SandRunes/pull/158)):** Host-side writes (`set_tensor`, `set_tensor_2d`, `set_tensor_n`, `memset_tensor`, `clear`, `cpy_tensor`, `cpy_tensor_n`) now invalidate the per-buffer BF16->F16 "safe to convert" memo, so newly written weights are rescanned before they can reach the F16 matmul path, and `vkCreateComputePipelines` is serialized against `vkGetPipelineCacheData` under `pipeline_cache_mutex`.
- **KengWorkerPool generation handoff (`src/models/kyanite_engram_v2.hpp`) ([#160](https://github.com/KyaniteLabs/SandRunes/pull/160)):** Idle workers now ack `done_count_`, the `gen_` publish / sleeper state use `memory_order_seq_cst`, and `parallel_for` waits for all workers before returning, removing a TSan data race and a latent stack use-after-free on Apple Silicon.
- **Vulkan SoA FSM, pipeline-cache fsync, env parsing (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`) ([#146](https://github.com/KyaniteLabs/SandRunes/pull/146)):** 3-state `vk_soa_range` FSM with queue drain on every unpack path, a shared checked-bounds write helper enforcing `tensor->type == base->type`, an RAII provenance transaction that commits only after writes succeed, strict `std::from_chars` env parsing, and fail-closed dispatch.
- **Server KV and fused-ops (`tools/server/`, `src/`) ([#133](https://github.com/KyaniteLabs/SandRunes/pull/133), [#134](https://github.com/KyaniteLabs/SandRunes/pull/134), [#139](https://github.com/KyaniteLabs/SandRunes/pull/139)):** Ported upstream `#33562` (pause and recompute the newest preemptible request when unified KV fills, with `llamacpp:kv_preemptions_total` / `llamacpp:kv_preempted_tokens_total` metrics and `--kv-unified-preempt` / `--no-kv-unified-preempt`) and upstream `#26460` (recreate an empty KV module with transposed V when `-fa auto` resolves to disabled on a non-quantized V cache); KV preemption is scoped per `.kloop` v3 tier, and Metal `ssm_conv` guards degenerate dimensions.

### Multi-Device Mesh, Command Deck & Layer Splitting

- **Node Beacon & Tailnet Role Discovery (`tools/sandrune/mesh.py`, `tools/sandrune/mesh_node.py`):** Added the pure-stdlib `_sandrune-node._tcp` beacon daemon (`sandrune node`) with persistent `0600` config, five-role classification (`serving`, `standby`, `rpc-worker`, `client-only`, `tailnet-peer`), direct-vs-DERP Tailnet detection, beacon-first discovery with agentless fallback, persistent HTTP/1.1 keep-alive pooling (`PinnedConnectionPool`), strict `models_dir` containment, systemd/launchd unit generators, and bearer-authenticated remote model, RPC, and role controls.
- **Smart Fleet Router & Telemetry Hub (`tools/sandrune/mesh_router.py`):** Added `sandrune router` with KV-prefix affinity LRU routing, P0/P1/P2 priority gating, slot/thermal/EWMA/link scoring (excluding `client-only`, offline, drained, thermal-abort, and open-circuit nodes), pre-first-byte failover with exponential half-open circuit breakers, a 500-call ring buffer, and bounded SSE pub/sub.
- **Heterogeneous `ggml-rpc` Layer Splitting (`tools/sandrune/mesh_split.py`, `tools/sandrune/sandrune`):** Added link-aware heterogeneous layer partitioning (`LOCAL > RDMA > TB-BR > LAN > TS-DIR > DERP`), DERP relay blocking (`--allow-derp` override), single-node short-circuiting, zero-layer straggler pruning, `sandrune split`, `sandrune rpc`, and `sandrune serve --mesh-split` / `--rpc-nodes` with positive-finite `--tensor-split` validation.
- **Mesh Command Deck, TUI, Agent SDK & Mobile Parity (`ui_server.py`, `ui_assets/index.html`, `sandrune-tui`, `code_mode.py`, `mobile/ios/`, `mobile/android/`):** Added `/api/mesh/{topology,calls,stream,placements,control}` and opt-in token-gated `--tailnet` cookie auth with hardened AST entry guards on `create_ui_server`, `_peer_allowed`, and sensitive handlers; added the Mesh Command Deck tab (live SSE sparkline, keyboard-accessible SVG topology, node inspector, split preview, call ledger), TUI `Mesh` view (`sandrune-tui --view mesh`), Code Mode `sr.mesh_topology`, `sr.mesh_split`, and `peer_id="auto"` smart routing, and iOS/Android beacon/role/RDMA manifest parity. Obsidian Basalt Silica design tokens remain unchanged across all surfaces.
- **Packaging, Preflight & Tests (`tools/sandrune/omarchy/PKGBUILD`, `tools/sandrune/preflight_check.py`, `tools/sandrune/test_mesh_fleet.py`):** Packaged `mesh_node.py`, `mesh_router.py`, and `mesh_split.py` (all 12 runtime assets enforced in preflight) and added fleet beacon, smart router, RPC split, UI control proxy, TUI, CLI, and sandboxed Code Mode agent tests.

### Inference Control Plane (`tools/sandrune/`)

- **Verified serve recipes and `--recipe` auto-config (`tools/sandrune/serve_recipes.py`, `sandrune`) ([#157](https://github.com/KyaniteLabs/SandRunes/pull/157)):** `sandrune recipes [--json] [--device]` lists receipt-backed per-model/per-device recipes, and `sandrune serve --recipe off|auto|<id>` applies a recipe's levers (explicit CLI flags always win) with a deterministic plan print.
- **SKVP serve KV dtype auto-policy planner (`tools/sandrune/roofline_ceiling.py`, `tools/sandrune/m3_geom_kv/export_skv.py`, `sandrune`) ([#155](https://github.com/KyaniteLabs/SandRunes/pull/155)):** `plan_serve_kv_policy` selects a per-layer KV dtype (`f16`/`iq4_nl`/`sph3_kv`/`sph2_kv`/`SKVP`), writes or loads a SHA-256 plus model-geometry-fingerprint verified SKVP v1 artifact, and exports `SANDRUNE_KV_POLICY`; lossy KV defaults sit behind a passing KLD/PPL/NIAH gate (fail closed to `f16`), and SPH/SKVP are refused on Metal. Served via `sandrune serve --kv-policy` and the `--kv-type skvp` path.
- **Coupled roofline, quality gates, and ABBA ledger (`tools/sandrune/roofline_ceiling.py`, `tools/sandrune/design_space/roof_device_anchors.json`, `roof_model_catalog.json`) ([#140](https://github.com/KyaniteLabs/SandRunes/pull/140), [#154](https://github.com/KyaniteLabs/SandRunes/pull/154)):** Coupled W/K/A overlap-roof plus serial-floor equations, speculative verify-token cost, and separate lossless vs KLD-gated tracks that are never summed; pre-registered KLD/PPL/NIAH thresholds in `QUALITY_GATE_REGISTRY` that fail closed on missing metric, `NaN`, or unknown track; and a persistent, schema-validated, atomic ABBA receipt ledger. `sandrune bench --abba [--max-regression-pct]` runs the symmetric A1 -> B1 -> B2 -> A2 dominance gate. `sandrune ceiling <model>` prints the exact GGUF tensor-level decode and speculative roofline ceiling, with an auto-f16 KV policy and a macOS "wired memory" check.
- **Bounded serve levers (`sandrune`, `tools/sandrune/roofline_ceiling.py`) ([#152](https://github.com/KyaniteLabs/SandRunes/pull/152)):** `--parallel/-np`, `--batch-size/-b`, `--ubatch-size/-ub` with worst-case context-by-slot fit checks, `--cache-ram auto` (bounded to half of safe headroom, capped at 2048 MiB), `--cache-reuse`, `--cache-idle-slots`, `--ctx-checkpoints`, `--ctx-overflow error|shift` (plus `--ctx-shift`), `--moe-cache-mib`, `--moe-cache-cpu-share`, and `--spec-draft-n-max/-n-min/-p-min/-ubatch/-threads`, all preserving the 16 GiB UMA fit guard and cgroup bounds.
- **Speculative decoding levers (`sandrune`, `src/models/dflash.cpp`) ([#136](https://github.com/KyaniteLabs/SandRunes/pull/136), [#151](https://github.com/KyaniteLabs/SandRunes/pull/151)):** `sandrune serve --draft-model/-md`, `--spec-type`, and `--draft-vocab-limit` (mapped to `SANDRUNE_DRAFT_VOCAB_LIMIT`); DFlash-2 skips full-vocab pad-back when the vocab cap is active, elides redundant contiguous copies, and packs the lookup lattice at a compact width.
- **Recommendation and unified chat/MCP (`tools/sandrune/model_recommender.py`, `tools/sandrune/mcp_bridge.py`, `sandrune`) ([#132](https://github.com/KyaniteLabs/SandRunes/pull/132), [#135](https://github.com/KyaniteLabs/SandRunes/pull/135), [#141](https://github.com/KyaniteLabs/SandRunes/pull/141)):** Added the Muse-Glimmer-1.5-30B catalog entry with SWA-aware KV math and the official Meta MuseGlimmer sampling profile, a host-mediated MCP bridge (local stdio and DNS-pinned SSRF-safe HTTP/SSE with `0600` config and redaction), and progressive `mcp.servers()` / `mcp.tools()` / `mcp.call()` inside Code Mode alongside a unified `sandrune chat` with automatic Code Mode routing; Code Mode also exposes `sr.peers()` and verified `peer_id`-routed chat with server-side bearer forwarding.

### Performance (Vulkan / Metal)

- **Honeykrisp AGX `0x6f` narrow tiles and SB8 layouts (`ggml/src/ggml-vulkan/`, shaders) ([#142](https://github.com/KyaniteLabs/SandRunes/pull/142), [#143](https://github.com/KyaniteLabs/SandRunes/pull/143), [#149](https://github.com/KyaniteLabs/SandRunes/pull/149), [#150](https://github.com/KyaniteLabs/SandRunes/pull/150)):** Added `IQ3_XXS_SB8` (784 B) and `IQ3_S_SB8` (880 B) SoA superblocks, `BN=8`/`BN=16` narrow cooperative-matrix tiles with verified `split_k` defaults, a 0.25x fp16 IQ3_XXS grid with zero-`i2f` `mul_mm` decode and `N=2` F16-B staging, and `mm_load_vec_a` 8->16 (`uvec4`) for `Q2_K_SB4` and `Q3_K_SB8` (bit-identical weights to the vec8 path).
- **BF16->F16 narrow fast path (`ggml-vulkan.cpp`, `ggml-vulkan-types.h`, `common/sampling.cpp`) ([#153](https://github.com/KyaniteLabs/SandRunes/pull/153)):** On Honeykrisp without `coopmat_bf16`, immutable contiguous BF16 weights are range-verified (cached per `vk_buffer`) and dispatched via `contig_cpy_bf16_f16` to `0x6f` `matmul_f16_f16acc BN=16` (`GGML_VK_AGX_BF16_F16`, default on; `mul_mat_l` stays off for BF16); the sampler now syncs once before the verify accept loop.
- **CS Radar Track A cherry-picks (`ggml/src/ggml-vulkan/`, `tests/test-backend-ops.cpp`) ([#156](https://github.com/KyaniteLabs/SandRunes/pull/156)):** Ported upstream Vulkan PRs `#34153` (RDNA scalar FlashAttention row-split tuning, strictly gated to AMD RDNA non-GCN with `subgroup_min_size <= 32`), `#35216` (reduce the `timestep_embedding` argument before `cos`/`sin`), `#35220` (16-bit `block_q1_0_packed16` loads in the non-SB8 dequant/`mul_mm` paths), and `#34871` (grow the FlashAttention KV scratch in 16 MiB steps).
- **Metal (`ggml/src/ggml-metal/`) ([#131](https://github.com/KyaniteLabs/SandRunes/pull/131), [#137](https://github.com/KyaniteLabs/SandRunes/pull/137)):** Pack up to 32 channels per threadgroup for single-token `SSM_CONV` decode (ported from upstream `#35013`), and extend the Apple9 64x64 wide `mul_mm` tiles to `Q4_K`, `IQ3_S`, and `IQ3_XXS` (measured M4 prefill `+4.31%` to `+4.84%`, with `GGML_METAL_WIDE_MM=0` kill-switch).

### Conversion & Models

- **Nemotron-H MoE expert padding (`convert_hf_to_gguf.py`, `conversion/`) ([#161](https://github.com/KyaniteLabs/SandRunes/pull/161)):** Opt-in `--pad-moe-ne0-256` zero-pads the MoE expert contraction axis (`GGML ne[0]`) of `ffn_up_exps`/`ffn_down_exps` to the next multiple of 256, enabling imatrix `IQ2_XXS`/`IQ2_XS` quants; unpadded GGUFs keep working either way.

## [v0.9.0] - 2026-12-18

Fleet Mesh inference across LAN and Tailnet devices, Bare-Metal AMD RDNA2 Van Gogh PSP v11.5 firmware staging & MMIO bring-up, Apple AGX `0x6f` formal register-overlap hardening, Vulkan `IQ3_XXS` matmul acceleration, and relocatable shared-library packaging (PRs [#124](https://github.com/KyaniteLabs/SandRunes/pull/124) through [#129](https://github.com/KyaniteLabs/SandRunes/pull/129)).

### SandRunes Mesh: Cross-Device LAN & Tailnet Inference ([#129](https://github.com/KyaniteLabs/SandRunes/pull/129))

- **Zero-Config Peer Discovery & Strict SSRF Guard (`tools/sandrune/mesh.py`, `tools/sandrune/test_mesh.py`):** Added a pure-stdlib RFC 6762/6763 `_sandrune._tcp` mDNS advertiser and browser (`dns-sd`, `avahi`, and raw UDP multicast fallback), Tailnet peer discovery (`100.64.0.0/10` and `*.ts.net`), `0600` saved peer persistence, and strict private-network validation rejecting link-local (`169.254.0.0/16`, `fe80::/10`), multicast, and public internet endpoints.
- **CLI Sharing & Discovery (`tools/sandrune/sandrune`):** Added `sandrune serve --share [--share-scope tailnet|lan] [--share-token]` (passing bearer credentials via `LLAMA_API_KEY` environment rather than `argv` and keeping `--bind` loopback-safe by default) and `sandrune peers` / `sandrune mesh` (`--json`, `--add`, `--remove`, `--probe`).
- **Web GUI & Terminal UI Routing (`tools/sandrune/ui_server.py`, `tools/sandrune/ui_assets/index.html`, `tools/sandrune/sandrune-tui`):** Added loopback-gated `GET`/`POST` `/api/peers` endpoints, verified `peer_id` SSE chat proxying in `/api/chat/stream`, an interactive Chat Node selector + `+ Add Tailnet / LAN peer` drawer in the Web UI, peer routing in `sandrune-tui`, and UTF-8 `LC_ALL=C` decoding hardening for systemd status reads.
- **Native Mobile Mesh Clients (`mobile/ios/`, `mobile/android/`):** Added `SandruneMesh.swift` (`NWBrowser` Bonjour + Tailnet validator + `SandruneRemoteChatClient` SSE streaming) with an interactive Fleet Mesh picker & `+ Add Fleet Peer` sheet in `SandruneMobileAppView.swift` that works with zero local GGUF loaded on iPhone/iPad (`MARKETING_VERSION` `0.9.0`, build `86`), plus `SandruneMeshClient.kt` (`NsdManager` + Tailnet validator + SSE client) on Android.

### Bare-Metal AMD RDNA2 Van Gogh GPU Bring-Up ([#126](https://github.com/KyaniteLabs/SandRunes/pull/126), [#128](https://github.com/KyaniteLabs/SandRunes/pull/128))

- **PSP v11.5 `SRFW` v2 Multi-Component Staging (`baremetal/gpu/`):** Added the `VGB2` multi-component firmware bundle parser, Van Gogh PSP v11.5 ring/command staging, real SteamOS `psp_firmware_header_v1_0` 256-byte wrapper stripping for `vangogh_toc.bin` and `vangogh_asd.bin`, and an injectable BAR5 MP0 MMIO submitter (`bm_rdna2_psp_mmio_submit_bringup` across `C2PMSG_35`/`64`/`67`/`69..71`) with fail-closed negative tests under hosted C17 ASan/UBSan.
- **Firmware Packer CLI (`sandrune baremetal pack-fw`):** Added `--from-dir` automatic component discovery with bounded `16 MiB` `.bin.zst` decompression and in-directory symlink validation, verified end-to-end against all 6 live Van Gogh firmware blobs.

### Apple AGX `0x6f` Safety, Vulkan `IQ3_XXS`, Packaging & CI ([#124](https://github.com/KyaniteLabs/SandRunes/pull/124), [#125](https://github.com/KyaniteLabs/SandRunes/pull/125), [#127](https://github.com/KyaniteLabs/SandRunes/pull/127))

- **AGX `0x6f` `dest_end` Guard (`mesa-honeykrisp-coopmat-rfc.patch`, `verify_formal.py`):** Added Z3 Theorem 1.4b and tightened the Mesa `0x6f` register-overlap guard to check full destination span `dest_end` against source registers.
- **Vulkan `IQ3_XXS` `mul_mm` (`mul_mm_funcs.glsl`, `ggml-vulkan.cpp`):** Enabled `LOAD_VEC_A=8` vectorized shared-memory staging for `IQ3_XXS` cooperative-matrix and scalar `mul_mm`.
- **Relocatable Shared-Lib RPATH & CI Guardrails (`CMakeLists.txt`, `.github/workflows/sandrune-ci.yml`, `preflight_check.py`):** Defaulted standalone `BUILD_SHARED_LIBS=ON` builds to `$ORIGIN` / `@loader_path` RPATH and wired full `preflight_check.py` invariants and `AGENTS.md` size-budget enforcement into CI.

---

## [v0.8.1] - 2026-12-18

Security, correctness, mobile lifecycle, packaging, and CI hardening release following the 6-pillar `v0.8.0` audit ([PR #122](https://github.com/KyaniteLabs/SandRunes/pull/122)).

### Security & Control-Plane Hardening (`tools/sandrune/`)

- **Loopback Enforcement (`ui_server.py`):** Restricted `create_ui_server()` to loopback bind hosts (`127.0.0.1`, `::1`, `localhost`) and enforced `_is_loopback_peer` across `_handle_read`, `_handle_code_post`, and `_handle_chat_stream`, closing a remote `/api/code/exec` & `/api/code/agent` bypass under `--host 0.0.0.0`.
- **Copy-Paste Shell-Injection Fix (`ui_assets/index.html`):** Replaced `shq()` blacklist quoting with strict whitelist `/^[A-Za-z0-9_@%+=:,./-]+$/` (matching `shlex.quote`) so shell metacharacters (`;`, `|`, `&`, `()`, `<>`, `!`) in local GGUF filenames are always quoted.
- **Sandbox, UI Server & Recommender (`code_mode.py`, `ui_server.py`, `sandrune`, `sandrune-tui`, `model_recommender.py`):** Added explicit boolean `seccomp` status to Code Mode receipts, acquired worker slots before `subprocess.Popen` with idempotent lock-guarded release, capped UI file reads (`max_bytes`), pinned `localhost -> 127.0.0.1` in `/api/chat/stream`, preserved `~/` expansion in display commands, hardened `ChatStream.request()` URL parsing and `RecursionError`/`NaN` handling in `sandrune-tui`, caught `RuntimeError` in `sandrune code`, and validated `kv_type` in `rank_local_models`.
- **Offline STT Deadlock Fix (`local_stt.py`):** Constructed and started `sounddevice.RawInputStream` outside `Dictation._lock` so PortAudio callbacks cannot deadlock `Pa_StartStream`.

### Engine Correctness (`src/`, `ggml/`)

- **PRO-KV Restore Integrity (`llama-kv-cache.{h,cpp}`, `llama-memory*.h`, `llama-context.cpp`):** Preserved restored RoPE fingerprints across restore -> immediate re-save, rejected unbound non-empty snapshots (`has_rope_fp != 1`), and validated restored RoPE fingerprints upfront during `state_read_data` / `state_seq_read_data` with hybrid recurrent rollback.
- **Vulkan & Cross-Backend Guards (`ggml-vulkan.cpp`, `ggml-backend.cpp`):** Added 512-invocation workgroup limit, `UINT32_MAX` flattened count, and `minStorageBufferOffsetAlignment` checks to `ggml_vk_can_fuse_snake`; replaced single scalar FA halving with a `row_split`-floored loop plus matching 13-arg `use_prokv=true` `supports_op` shmem validation; skipped no-op `soa_layout_gen` increments; batched `ggml_backend_tensor_copy_n` by contiguous destination `buft` runs to preserve mixed-backend copy ordering.
- **CUDA MMVQ 64-Bit Offsets (`mmvq.cu`):** Widened destination, bias, and gate-bias pointer offsets to `size_t` and `calc_launch_params` numerator to `int64_t`.

### iOS, Packaging & CI Supply Chain

- **iOS Lifecycle & ABI Safety (`sandrune_ios.mm`, `VoiceInput.swift`, `project.yml`):** Retained the `NSNotificationCenter` thermal observer under ARC on a serialized `NSOperationQueue`, wrapped all remaining `extern "C"` exports in `try/catch (...)`, restored `draft.original` safely after `finish()` on dictation `cancel()`, moved `deinit` `AVAudioSession` cleanup onto `DispatchQueue.main.async`, and bumped `MARKETING_VERSION` to `0.8.1`.
- **CI, Packaging & Docs (`.github/workflows/sandrune-ci.yml`, `PKGBUILD`, `preflight_check.py`, `README.md`, `BENCHMARKS.md`):** Pinned all GitHub Actions in `sandrune-ci.yml` to 40-hex SHAs with `permissions: { contents: read }`, expanded CI to run all 12 Python suites plus `thermal.cpp`, installed `ui_server.py` and `ui_assets/index.html` in `PKGBUILD`, expanded preflight lint and public-doc leak scans, and clarified M1 Pro Stock Mesa baseline labels.

---

## [v0.8.0] - 2026-12-18

Release preparation across `v0.7.0..main` (45 merged PRs through PR #120) with uncontended cross-silicon `v0.8.0` (`08f1c76`) vs `v0.7.0` (`01875f0`) verification across Apple M4 Metal (`Apple9`, 24 GB MBA & cooled 16 GB Mac Mini), Apple M1 Pro Linux (`Honeykrisp` scalar + `0x6f`), AMD RDNA2 (`Steam Deck` `RADV`), NVIDIA Jetson Orin Nano Super (`CUDA sm_87`), and Intel UHD Gen9 (`ANV`).

### Apple Silicon Metal (`ggml-metal`: Apple7 / Apple9)

- **Apple9 Quantized-KV FlashAttention Decode (#114):** Reuses unpacked KV across grouped query heads (`nq=1`) and F16 scratch storage (`nq=4`) on Apple9 (`+42.7%` median across 58 cells, `5,669/5,669` `FLASH_ATTN_EXT` PASS). Verified on cooled M4 Mac Mini: `q4_0` `kv=2048 nb=4` **`+77.3%`** (`301.9 -> 170.4 us`), `q4_0` `kv=4096 nb=4` **`+52.9%`**, `q8_0` `kv=4096 nb=4` **`+29.9%`**, `q8_0` `kv=2048 nb=4` **`+26.1%`**, `LFM2.5-8B-A1B` `q4_0` KV @ `d=2048` **`79.3 t/s`** (matching `f16` KV at 1/4 memory).
- **Apple9 64x64 Wide `mul_mm` Prefill & TG-LUT Gate (#113, #115):** Added `64x64` wide `mul_mm` tiles for aligned Apple9 `Q3_K`/`Q6_K` (`+9-14%` peak prefill) and gated `Q1_0`/`Q2_0`/`IQ2_S` TG-LUT off on Apple9 (`+109.7%` `Q1_0` / `+124.3%` `Q2_0` vs un-gated TG-LUT; M4 Mac Mini `Bonsai-27B-Q1_0` `69.0 pp512 / 20.3 tg64`).
- **Apple7/Apple9 Quantized Matvec & Qwen4/MoE Cache (#93, #101, #103, #106, #108):** Cooperative 4-bit FP32 TG-LUT on Apple7/Apple8 (`Q1_0 +20.2%`, `Q2_0 +16.6%`, `IQ1_S`/`IQ1_M`/`IQ2_S` `+13-18%`), `Q3_K` coalescing (M4 Mac Mini `Q3_K` `n=1` **`+67.1%`**, `510.3 -> 305.3 us`), and upstream `#34164`/`#34911`/`#34985`/`#34789` ports (`Qwen4-35B-A3B IQ3_XXS` M4 Air `pp512` `224.0 -> 250.5 t/s`, **`+11.8%`**).

### Cross-Vendor Vulkan Engine (`ggml-vulkan`: Honeykrisp, RDNA2, Intel ANV)

- **Apple M1 Pro Linux Honeykrisp Stock Scalar & `0x6f` (#86, #97, #107):** Added 8-warp `WMITER=1` scalar `mul_mm` tiles + occupancy selector, `ROLL_SCALAR_K`, and scalar FA staging on stock non-coopmat Mesa. Uncontended M1 Pro Linux receipts (`08f1c76`, `1,360/1,360` `MUL_MAT_ID` PASS):
  - `Qwen3-4B Q4_K_M`: `pp512` `161.1` (Stock Mesa) -> **`217.3 t/s` (`+34.8%` `v0.8.0` stock Mesa)** -> **`390.4 t/s` (`2.42x` `0x6f`)** | `tg64` `26.2 -> 31.0 t/s` (`+18.4%`).
  - `MiniCPM5-15B IQ4_XS`: `pp512` `191.5 -> 205.2` (scalar) -> **`414.8 t/s` (`2.17x` `0x6f`)** | `tg64` `30.0 -> 32.7 t/s` (`+8.8%`).
  - `LFM2.5-24B-A2B Q3_K`: `pp512` `164.5 -> 180.4` (scalar) -> **`347.9 t/s` (`2.12x` `0x6f`)** | `tg64` `27.2 -> 32.6 t/s` (`+20.0%`).
  - `Qwen4-35B-A3B IQ2_XXS` (`47.5B`, 192E): `pp512` `113.8 -> 128.7` (`+13.1%` scalar) -> **`231.5 t/s` (`2.03x` `0x6f`)** | `tg64` `14.2 -> 20.2 t/s` (`+42.4%`).
  - `Bonsai-27B Q1_0`: `pp512` `46.7 ->` **`62.0 t/s` (`+32.8%`)** | `tg64` `15.8 -> 16.8 t/s` (`+6.5%`).
- **AMD RDNA2 Steam Deck (`RADV`) (#84, #94, #96, #109, #116, #118):** Added hardened Vulkan command-buffer replay, 9-quant MoE `q8_1` wave64 (`+3-21%`), 4-subgroup LDS IQ MoE matvec + `max_tpe=2` (`+49-136%` MoE prefill), GDN SLM chunked prefill, SwiGLU decode fusion + `m<=8192` cliff fix, short-K `Q4_K`/`Q8_0`, `IQ1`/`IQ2` integer-dot `mul_mmq`, and `cpy_tensor_n` interval guard. Verified **`10/10` real-model cells positive** vs `v0.7.0` (`1,372/1,372` `MUL_MAT_ID` PASS): `Qwen4-35B-A3B IQ2_XXS` **`157.5 -> 190.8 t/s` `pp512` (`+21.1%`) / `21.3 -> 23.5 t/s` `tg64` (`+10.5%`)**, `MiniCPM5-15B` **`+6.5%`**, `Gemma4-E4B` **`+7.5%`**, `Qwen3.5-4B` **`+6.5%`**, `Qwen3.5-9B` **`+5.2%`**.
- **Intel UHD Gen9 (`ANV` non-DP4A) (#98, #116):** Tightened `DMMV_WG_SIZE_SUBGROUP` above `m=512` (`LFM2.5-1.2B Q8_0` `tg64` **`+13.1%`**, `7.08 -> 8.01 t/s`) and added the `i915` pending-work guard (`device->limit_pending_work`), eliminating silent 20-second `ErrorDeviceLost` kernel hangcheck cancellations on long 27B prefills (`Bonsai-27B-Q1_0` now completes all 27.6 TFLOPs cleanly at `281-288 GFLOP/s`, `5.53-5.66 t/s`, `1,372/1,372` `MUL_MAT_ID` PASS).
- **PRO-KV v2, `dequant_transpose` & Upstream Ports (#80, #83, #87, #100, #102):** Added PRO-KV v2 fused in-tile F32 FlashAttention RoPE add-back, `dequant_transpose` pre-pass (`Q4_0`/`IQ4_NL`/`SPH2_KV`/`SPH3_KV`), tiled CPU FlashAttention for quantized/asymmetric KV (`#33664`), child compute buffer sharing (`#34202`), and misaligned `MUL_MAT_ID` / `SNAKE` / `ggml-alloc` fixes (`#34898`, `#34679`, `#34678`, `#34737`).

### NVIDIA CUDA (`ggml-cuda`: Jetson Orin Nano `sm_87` & Universal `mmvq.cu`)

- **Jetson Orin Nano Super `sm_87` (8-SM) Kernels (#119):** Optimized FP8/NVFP4/MXFP4/Q4/Q5/IQ4_XS kernels and guarded `Q3_K` tail (`F8_E4M3 N=1 +266.6%`, `Q5_1 N=8 +70.2%`, `Q4_0 N=8 +67.2%`, `Q4_1 N=8 +64.5%`, `IQ4_XS N=5 +45.3%`, `Q5_0 N=8 +41.4%`, `MXFP4 N=1 +29.9%`, `NVFP4 N=512 +19.4%`, `Q4_K N=2/3 +14.0%/+12.0%`; `4,148/4,148` executed ops + 65,536/65,536 FP8 + 256/256 NVFP4 bit-exact).
- **Universal CUDA `mmvq.cu` Bounds & 64-Bit Rebase (#120):** Bounded partial-row bias reads and destination stores by `nrows_x` across all CUDA GPUs, clamped partial-block weight/gate/prefetch reads to `row0`, rebased per-row pointers in 64-bit `size_t` before K (preventing 32-bit `INT_MAX` overflow on large multi-expert / strided tensors), and added 22 odd-M (`m=45`) regression tests (`0` `nvcc 12.6.68` warnings across `sm_75/80/87/89`; `2,936/2,936` `MUL_MAT` PASS on Jetson `CUDA0`).

### SandRunes v6.0 UI, Mobile, STT & `SandRunes-Evolve`

- **Obsidian Basalt Silica v6.0 Design System & Craft Audit (#85, #89, #91, #92, #111, #112, #117):** Shipped the Obsidian Basalt Silica dark palette, iPad/tablet adaptive Command Deck, animated 15fps photolithographic ASCII backdrop + instrument frames across Web GUI, `sandrune-tui`, Android Compose, and iOS SwiftUI (`TasteCheck 2.0.1` CI gate, native iOS chat & on-device dictation, strictly local STT across Web/TUI/Android).
- **Universal Blind `SandRunes-Evolve` (#88, #95, #99, #105):** Added native Apple Metal ceiling probe + `simdgroup_matrix 8x8` + 128-bit coalesced MSL emitter, universal blind CUDA backend (`--backend auto`), and 4-API unseen-chip hardening.
- **Verification & Guardrails:** Updated `tools/sandrune/verify_batch3.py` Z3 AST proof for the 5th AMD RDNA2 GDN SLM branch and refreshed `tools/sandrune/evolve/export_patch.py` `dmmv_wg` anchor after PR #98.

---

## [v0.7.0] - 2026-12-17

Release preparation synced across `v0.6.0..main` (70+ merged PRs through PR #74) for `v0.7.0`.

### Branding & Cross-Vendor Vulkan Engine (`ggml-vulkan`)

- **SandRunes Branding & CLI Aliases (#13):** Adopted **SandRunes** as the public display name while keeping backwards-compatible `sandrune`/`sandrunes` and `sandrune-tui`/`sandrunes-tui` entrypoints.
- **Apple Silicon Linux (Honeykrisp AGX `0x6f` & Stock Mesa) (#7, #8, #28, #50, #55, #68):**
  - Added dedicated FP32-accumulating `_agx` `n=1` decode roof kernels (`AGX_ROLL_N1`, hoisted `uvec2` `Q8_0_SB8_K8`, `IQ4_NL_SB8_K16`, `Q4_0_SB8_K16`, 2-row pipelined `F16`, `Q5_K` pipe8), reaching `89.1%-96.5%` empirical roof (`q8_0` `156.4 GB/s`, `q4_0` `142.9 GB/s`, `f16` `142.8 GB/s`, `q6_K` `142.3 GB/s`, `q4_K` `136.2 GB/s`, `0` spills) and resolving K-quant FP16 overflow.
  - Added opt-in AGX `0x6f` BK64 B-prefetch and BK32 ping-pong matmul pipelines with SPIR-V/Z3 verification, fixed Honeykrisp F16 robustness, and sealed `prefer_f16_b`.
- **Apple Silicon macOS (`MoltenVK` & `KosmicKrisp`) (#9, #42, #45, #53, #54, #58, #59):**
  - Added per-chip M1 and M4 tuning (`ggml_vk_is_apple_m4`, opt-in guard `GGML_VK_ENABLE_M4_TUNING`) isolated from Linux Honeykrisp and discrete GPUs.
  - Matched native Metal on Apple M1 (`96.3%-101.8%` of Metal on KosmicKrisp, `93.3%-98.3%` on MoltenVK; `+87.6%` KK `pp512`, `+22.6%` MVK `tg64`, `20,950/20,950` `test-backend-ops` PASS).
  - Delivered `+59.4%` MoltenVK / `+93.8%` KosmicKrisp `pp512`, `+12.2%` MVK `tg64`, and `+394.1%` (`4.94x`) GDN `T=512` on Apple M4 (`Qwen4-35B-A3B-GSQ-RCO Q3_K`; `1,004/1,004` targeted + `8,456/8,456` `MUL_MAT`+`ID` matrix checks PASS).
- **NVIDIA Turing+ (`DP4A` + `KHR_coopmat`) (#40, #43, #46, #59, #60, #61, #68):**
  - Landed evolved `cm1` tiles (`Q6_K +64.4%` to `9.25 TF`, `Q5_K +74.3%` to `11.38 TF`, `Q4_K +22.8%` to `11.86 TF`), `Q5_K` `n=1` `243.92 GB/s` (`98.7%` empirical roof), multi-col `MMVQ` winners (`+88%` to `+221%` at `n=8`), live-verified Turing `Q6_K` wins, default fused `SWIGLU_{Q4_K,Q5_K,F16}` (up to `+17.6%`), expert-aware MoE `MUL_MAT_ID` (up to `+95.6%`), and generalized partial GQA FlashAttention (`1.49x-3.24x`).
- **AMD RDNA2 (Steam Deck `RADV`) (#21, #25, #26, #40, #47, #62, #68):**
  - Landed evolved `n=1` decode across `8/10` quants at `91.1%-93.7%` of `88.0 GB/s` LPDDR5 spec (`95.4%-99.5%` empirical roof, `0` VGPR spills; `q3_K +12.2%`, `q5_K +10.0%` at `81.1 GB/s`, `q2_K +9.4%`, `iq4_xs +8.2%`), `IQ4_NL` MMQ `+79.9%` (`2.51 TF`), `F16` MMQ `+26.2%`, `nr=4` K-quant decode, `Q4_0`/`Q3_K` MMVQ re-enablement, and `Q4_0_SB8` default gating.
- **Intel UHD Gen9 (`ANV` non-DP4A) (#30, #51, #59, #60, #61):**
  - Eliminated register spills (`0:0` GRF spills, `0 B` scratch) across tuned `n=1..8` decode (`Q4_K +48.7%`, `Q5_K +41.5%`), default fused QKV/SwiGLU (`SWIGLU_IQ4_NL +12.6%`, `QKV_Q4_0 +11.9%`), expert-aware MoE `MUL_MAT_ID` (`35/35` wins up to `+188.7%`), and partial GQA FlashAttention (`1.19x-2.16x`).
- **Lossless SoA Repacks, Fusions & Long-Context Kernels (#7, #8, #10, #11, #12, #18, #19, #29, #48, #64):**
  - Added lossless `Q4_0_SB8`, `Q6_K_SB8`, `IQ4_NL_SB8`, and `MXFP4_SB16` (`272 B`) SoA layouts, `H64+FWHT` pooled diagonal scaling, FP32-safe `Q5_0`/`Q5_K`/`IQ4_NL` fused decode, portable FP16 coopmat chunk-16 GDN prefill, QSA 1M scan (`top_k_rows`), MTP shared target/draft buffers, multi-view GGUF, CPU-resident lazy `mmap` preservation under `-lm auto` on Vulkan iGPUs, and geometric KV cache support (`SKVP` v1, `SPH2_PAIR16`, `SPH3_PAIR64`).

### `SandRunes-Evolve` Closed-Loop Kernel Optimizer & Roofline Calibration

- **Evolutionary Search & Verification Pipeline (#5, #14, #16, #24, #27, #32, #33, #62, #65, #66, #67):**
  - Built constrained MAP-Elites + island archive, `GF(2)` linear swizzle layout search, 5-fold CV Online Ridge surrogate, persistent ABBA/BAAB `vk_runner.cpp`, zero-knowledge unseen-chip bootstrap, fail-closed SPIR-V validation & `99.0%-99.9%` roof Kill Gates, idempotent per-device C++/GLSL patch export, and multi-threaded SIMD bare-metal CPU evaluator (`ARM64 SDOT` + `AVX2/VNNI`).
- **True-Silicon Memory-Roof & Cold-DRAM Calibration (#31, #55, #70, #73):**
  - Added standalone Vulkan 1.1+ DRAM read/copy calibrator (`bench_memory_roof.py`, `vk_roof_probe.cpp`), cold-DRAM rotating weight pool (`--cold-pool-mib`), unrolled STREAM roof probe, order-independent residency-aware flywheel anomaly gating, CPU `effective_working_set_bytes` residency verification, macOS/POSIX RAM fallbacks, and overflow-safe `VramTracker`.

### Silica Reticle v4.1 UI, Multi-Platform Support & OS-Less Bare-Metal UEFI

- **Silica Reticle v4.1 TUI & Opt-In Web GUI (#72):**
  - Upgraded pure-stdlib `curses` `sandrune-tui` with a HiDPI 2x4 Unicode Braille Chladni standing-wave renderer across 4 modes, `99.0%` floor / `99.9%` goal vernier ticks, honest `*SLC` vs `DRAM` labels, and 4 views (`Overview`, `Models`, `Fleet`, `Evolve`).
  - Added strictly opt-in `sandrune ui {status,install,uninstall,serve}` backed by `tools/sandrune/ui_server.py` and a self-contained web GUI (`0` CDN/Electron dependencies, atomic SHA-256 verification, strict CSP headers, `O_NOFOLLOW` symlink guards, validated localhost binding).
- **Native Windows, Android & iOS/iPadOS Support (#36, #37, #38, #39, #71, #73, #74):**
  - Shipped native Windows Vulkan (`VkPipelineCache`, Win32 Engram, CP1252-safe `sandrune-tui --once`, CI), Android NDK `arm64-v8a` Vulkan + JNI/AAR + `adb` Evolve + Gradle Kotlin compile/unit-test CI (`:compileDebugKotlin :testDebugUnitTest`), iOS/iPadOS `ggml-metal` XCFramework + SwiftPM + Jetsam guard + Xcode CI, and Silica Reticle v4.1 native iOS SwiftUI and Android Jetpack Compose GUIs with native local `.gguf` file pickers (`.fileImporter` / `OpenDocument`), off-main-thread streaming copies, startup model rediscovery, active-model replace guards, and `Mutex`-serialized load/unload lifecycle.
- **Optional Bare-Metal UEFI Mode (`baremetal/`) (#35, #41, #44, #69):**
  - Shipped freestanding `BOOTX64.EFI` and `BOOTAA64.EFI` OS-less LLM engines (`SSE2`/`AVX2+FMA` + LAPIC SMP on `x86-64`, `NEON` + PSCI `EL1`/`EL2` SMP on `ARM64`, strict W^X page tables, `Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`, Steam Deck USB target, QEMU/OVMF/AAVMF-verified `0.000e+00` NMSE across `1` vs `4` cores).
  - Added freestanding AMD RDNA2 PM4 Type-3 compute encoder, 2048-byte upstream-aligned `v10_compute_mqd`, and `gfx1033` Wave32 smoke kernel staging (`gpu_ready=0` honest fallback pending live PSP/MEC silicon bringup).

### Model Runtime Extensions (`.kloop` v3, `.keng`, MTP & MoE)

- **Compounding Sparse-Loop `.kloop` v3 Runtime (#49, #52, #56, #57):** Added `.kloop` v3 parser with shared SHA-256 verification, deterministic stable top-k, checked-finite op, variable-k MoE width, virtual KV slots, GPU-native hard expert exclusion, and prompt-only difficulty controller with CLI integration.
- **Engram, MTP & MoE Tooling (#15, #22, #23, #34):** Truncated Engram `.keng` LCP rollback history and pruned zero-alpha pass slots; added MTP TVD vocab-tail audit, `S_freq` vocab remap with DeepInfer bridge, MoE capacity flow solver, and GDN state-error envelope.

### Formal Verification, Tooling & Documentation

- **Compiled-SPIR-V Z3 & Preflight Guardrails (#3, #6, #17, #20, #63):** Added compiled-SPIR-V Z3 formal verifier with compositional DAG proof cache (`tools/sandrune/verify_spirv/`), deterministic `tools/sandrune/preflight_check.py` (`14/14` core checks in `verify_formal.py` + `10` standalone Z3/SymPy/Hypothesis verifiers), `docs/sandrune/REVIEW-CHECKLIST.md`, refreshed public README/docs/hero assets, and Kyanite Labs contribution terms.

---

## [v0.6.0]

Prior tagged release establishing Apple Silicon Linux Honeykrisp `0x6f` `128x128 BK=64` prefill, Zero-Bounce UMA (`posix_fadvise` + `--load-mode dio`), `Q1_0` Zero-`pcw` Bit-Plane Popcount + SB8 (`144 B`), `RMS_NORM_SANDWICH`/`SSM_CONV_MUL` graph fusions, multi-GPU `sandrune` CLI/TUI, atomic `VkPipelineCache`, and `verify_formal.py` (`14/14` checks).
