# SandRunes v1.0 Deep Viral-Excellence Reassessment (Astra 6.3 / `gpt-6.3-astra`, `xhigh`)

> **Date:** 2026-12-21
> **Reviewer:** `gpt-6.3-astra` (`reasoningEffort: xhigh`, read-only audit of working tree on `github/main` @ `0e40a3f` + both v1.0 audits)
> **Core Launch Thesis:** *"Run your existing model. Find out how fast your hardware can actually go. Prove it."*

---

## 1. Release-Stopping Defects Caught by Astra 6.3 & Immediate Remediation Status

| # | Severity | Defect Caught by Astra 6.3 | Status After Immediate Fix Pass |
| :-: | :-: | :--- | :--- |
| **1** | **P0** | New Mali & Adreno `64x64` 8-warp tile overrides in `ggml-vulkan.cpp:4498-4511` wrote only `2,048 / 4,096` outputs (columns `32..63` unwritten — 50% silent corruption!). | **FIXED** — Unverified tile overrides reverted immediately; clean Khronos vendor IDs & `vk_device_architecture` enums retained until real-device CPU-reference parity qualification. |
| **2** | **P0** | Nonexistent CMake target `rpc-server` (actual target is `ggml-rpc-server` in `tools/rpc/CMakeLists.txt:1`) across release CI, Dockerfile, Homebrew, Arch PKGBUILD, Scoop; CUDA release job never uploaded its archive; installers deleted `current` before verifying replacement; release smoke test didn't execute native binaries. | **FIXED** — Switched all targets to `ggml-rpc-server`, added CUDA release upload step, added atomic verify-before-swap with rollback in `install.sh`/`install.ps1`, and added native `llama-cli`/`llama-server --version` execution to release smoke tests. |
| **3** | **P0** | `sandrunes run` passed invalid `-cnv` to `llama-cli` (`LLAMA_EXAMPLE_CLI` vs `LLAMA_EXAMPLE_COMPLETION`); `pull` could hang waiting on stdin and used a different cache path than `run`; `serve --router` passed a missing `models_dir` rejected by `common/preset.cpp:387`; `--share` overrode `--no-mdns` and router advertised `auth_required=False`. | **FIXED** — Removed `-cnv`, unified `LLAMA_CACHE` across `pull`/`run`, added `--single-turn` / `llama download` path, auto-created `models_dir`, unified `--share-token` + `--no-mdns` semantics cleanly. |
| **4** | **P0** | 7 loopback HTTP compatibility defects in `mesh_router.py` / `ollama_compat.py`: streaming `/v1/responses` buffered as JSON; upstream `400` rewritten to `503`; raw PCM speech mislabeled `audio/wav`; Ollama `tool_calls` lost / string arguments / wrong `done_reason`; unknown `/api/show` returned `200` with invented metadata; `/api/ps` included inactive models. | **FIXED** — Preserved real upstream status + `Content-Type`, added streaming SSE passthrough on `/v1/responses`, normalized Ollama `tool_calls` (JSON object arguments + real `finish_reason`), returned `404` for unknown `/api/show`, and scoped `/api/ps` strictly to active loaded models. |
| **5** | **P1** | `seeded_autotune_db.json` used symbolic driver strings & `kv_type="f16"` instead of runtime numeric `format_vk_driver_version()` & `kv_type="none"` (`0/4` runtime hits). | **FIXED** — Re-seeded with exact runtime vendor slugs (`apple`/`amd`/`nvidia`/`intel`), numeric driver versions, and `kv_type="none"` for `mul_mm`. |
| **6** | **P1** | `silicon_receipt.py` validator accepted 6/6 invalid inputs (`bool` page size, `NaN` RAM, self-declared certified tier, `null` backend); `autoconfig_serve.py` assumed discrete memory on Steam Deck AMD APU. | **FIXED** — Strict fail-closed type/finiteness/tier checks in `validate_community_receipt()` + Steam Deck (`0x163f`) / Intel iGPU UMA detection in `autoconfig_serve.py`. |
| **7** | **P1** | `sandrune-silicon-ci.yml` `lavapipe` job didn't set `GGML_VK_VISIBLE_DEVICES=0` (ggml-vulkan skips CPU-type Vulkan devices by default) and lacked `MUL_MAT` coverage + nonzero pass assertion. | **FIXED** — Explicitly passed `GGML_VK_VISIBLE_DEVICES=0`, added `MUL_MAT` coverage, and asserted nonzero passed test counts. |
| **8** | **P1** | `sdk/python/pyproject.toml` pointed at `../../README.md` (`DistutilsOptionError`); `sdk/typescript/package.json` lacked `typescript` devDependency / `prepare` build hook. | **FIXED** — Added local `sdk/python/README.md` + `typescript` devDependency & `prepare` build script. |

---

## 2. Why Parity Alone Won't Make Users Switch
Incumbents each hold a clear switching barrier:
- **Ollama** already launches Claude Code (`ollama launch`), **LM Studio** already shows VRAM fit estimates, **`llama.cpp`** already supports `-hf`, **MLX** already ships quantization + distributed inference on Apple Silicon, and **Exo** already ships automatic cluster discovery.
- **Strategic Truth:** Matching Ollama/LM Studio table stakes makes SandRunes *viable*, **not** *viral*. SandRunes wins by owning **verified, hardware-aware execution + live self-optimization + reproducible proof** inside the Pale Silica 3-pane workbench.

---

## 3. Astra 6.3's Top 5 Extra-Mile Viral Engineering Bets (Ranked by Viral Impact x Feasibility)

1. **Bet #1 (25/25) — "Bring Your Existing GGUF, Get an Answer in 60 Seconds":**
   Auto-detect existing Ollama/LM Studio/HF GGUF inventories on disk with zero re-downloads or copying; show exact real weights + KV + overhead fit; stream the first answer inside the Pale Silica 3-pane workbench (with working Stop/Copy/Markdown + live Silicon Inspector) and launch the user's coding agent against that already-warm session.
2. **Bet #2 (20/25) — The Reproducible Silicon Receipt Challenge (`sandrunes prove`):**
   One command generating a leak-scrubbed PNG card + machine-readable JSON receipt (hardware, driver, build, model digest, measured DRAM copy roof, predicted ceiling vs achieved `t/s`, TTFT, peak RAM, matched stock baseline, variance, correctness verdict, and 1-command replay) — turning verifiable speedups (like M1 Pro Asahi `390.4 vs ~161 t/s`) into shareable, independently replayable proof.
3. **Bet #3 (16/25) — "Watch Evolve Optimize Your Own Machine" (1-Click Inspector Button):**
   An **Optimize this model** button in the Pale Silica Silicon Inspector running a bounded alternating ABBA sweep over prequalified kernel/dispatch configs, rejecting numerical mismatches, monitoring thermal drift, and persisting verified WINs — so users literally watch their own laptop get faster live, with instant rollback.
4. **Bet #4 (15/25) — "Prove a 16 GiB Everyday Machine Can Do Useful 27B Work" (`Bonsai-27B Q1_0`):**
   Repeatable real coding/document workflow on a 16 GiB laptop & Steam Deck showing task completion, peak RSS, zero swap thrash, sustained throughput, and honest quality comparison vs smaller Q4 models.
5. **Bet #5 (10/25) — "Phone + Laptop + Handheld Genuinely Cooperating":**
   iPhone/iPad controls a live session while laptop + Steam Deck either route separate workloads or split a model neither fits alone — with live layer placement, link/transfer telemetry, and honest unplug/failover recovery.

**Recommended Launch Sequence:** Ship P0+P1 rock-solid first -> lead launch with **Bet #1** (zero-copy existing-GGUF 60s onboarding) + **Bet #2** (`sandrunes prove` shareable Silicon Receipt challenge) -> showcase **Bet #3** (live Evolve self-tuning) as the technical centerpiece -> stage Bets #4 & #5 as independently qualified follow-up drops.
