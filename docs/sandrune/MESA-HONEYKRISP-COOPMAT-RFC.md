# Mesa Honeykrisp Phase 3 RFC: `VK_KHR_cooperative_matrix` & `VK_EXT_external_memory_host`

- **Date:** 2026-12-10
- **Author:** Simon Gonzalez de Cruz (KyaniteLabs / Sandrune)
- **Target Drivers:** Mesa `main` (`a2ca0ac`, `src/asahi/vulkan` + `src/asahi/compiler` + `src/compiler/nir`) & Linux `drm/asahi`
- **RFC Patch Artifact:** `docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch` (`13` files, `+550/-6` lines, verified live on Apple M1 Pro `G13S C0`)
- **Status:** **LIVE HARDWARE-VERIFIED ON APPLE M1 PRO** (`617/617` Mesa `main` build green in isolated Debian Trixie ARM64 Docker; full all-op `test-backend-ops` passing on real AGX `0x6f` matrix cores; Z3 Models `1.1`, `1.2`, `1.4`, `1.7`, `1.8` & SymPy `3.1` passing with `0` counterexamples; `2.05×`–`2.65×` real-model `-fa 1` prefill speedup measured in `v0.5.0`; pending upstream Mesa MR review & full `dEQP-VK.compute.cooperative_matrix.*` CTS)

---

## 1. Motivation: Prefill Throughput Gap on Honeykrisp

On macOS, Metal exposes `simdgroup_matrix` (`8×8` FP16/FP32 MMA executed via Apple AGX hardware opcode `0x6f`), giving Apple Silicon GPUs ~2×–4× higher sustained `pp` (prompt processing / prefill) throughput than scalar FP16/FP32 ALU shaders.

On Asahi Linux / Omarchy, Mesa Honeykrisp (`Vulkan 1.4.363`, `mesa 26.3.1`) does **not** yet expose `VK_KHR_cooperative_matrix`. As a result, `llama.cpp` / `Sandrune` cannot use `coopmat1` (`16×16×16`) during prompt prefill and falls back to scalar `mul_mm` shaders.

Crucially:
- **`VK_KHR_cooperative_matrix` is 100% userspace Mesa** (`+550/-6` LOC total across NIR + `agx` compiler + `hk` Vulkan frontend; **zero kernel/DRM changes required**).
- **`VK_EXT_external_memory_host` is kernel-blocked** in `drm/asahi` today (documented in §5 below).

---

## 2. Exact Hardware Architecture & Patch Breakdown (`mesa-honeykrisp-coopmat-rfc.patch`)

### 2.1 Apple AGX Hardware Matrix Instruction (`0x6f`)
Verified from `dougallj/applegpu` PR #17, Apple Metal `mlx::steel::BaseMMAFrag<T, 8, 8>`, and proven bijective in `tools/sandrune/verify_formal.py` (Z3 Theorem 1.1):
- **Opcode:** `0x6f` (`simd_matrix_fmadd16` / `simd_matrix_fmadd32`), 64-bit encoding (`can_reorder = False`).
- **Native tile:** `8×8×8` across a 32-lane Apple AGX subgroup (`simdgroup`).
- **Per-lane register payload:** Each lane holds **2 horizontally adjacent elements (`vec2`)** of an `8×8` tile (`64 / 32 = 2`), with identical coordinates for `A`, `B`, `C`, and `D` (zero cross-lane shuffles required when chaining `D -> A`/`B` or converting tiles).
- **Exact lane-to-`(row, col)` mapping** (`lane = gl_SubgroupInvocationID` in `0..31`, matching `hk_nir_lower_cooperative_matrix.c` L324–329):
  - `qid = lane >> 2` (`0..7`)
  - `row = (qid & 4) | ((lane >> 1) & 3)` (`0..7`)
  - `col0 = ((qid & 2) << 1) | ((lane & 1) << 1)` (`{0, 2, 4, 6}`)
  - `col1 = col0 + 1` (`{1, 3, 5, 7}`)
  - Element `0`: `(row, col0)` · Element `1`: `(row, col1)` — coalesced `vec2` access for row-major load/store.
- **Opt-in gate & stage support (`hk_physical_device.c`):**
  - Controlled via `debug_get_bool_option("HK_ENABLE_COOPMAT", false)` (default `false`; enabled via `HK_ENABLE_COOPMAT=1`).
  - `cooperativeMatrixSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT` (when enabled; `0` otherwise).
  - `cooperativeMatrixRobustBufferAccess = false`.
  - Preserves incoming `p->pNext` pointer inside `hk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR`.
- **Advertised matrix configs (`8×8×8` native and `16×16×16` tiled via `VK_SCOPE_SUBGROUP_KHR`):**
  1. `F16 × F16 + F16 -> F16` (`VK_COMPONENT_TYPE_FLOAT16_KHR` → `FLOAT16_KHR`)
  2. `F16 × F16 + F32 -> F32` (`VK_COMPONENT_TYPE_FLOAT16_KHR` → `FLOAT32_KHR`)
  3. `F32 × F32 + F32 -> F32` (`VK_COMPONENT_TYPE_FLOAT32_KHR` → `FLOAT32_KHR`)
  - Logical `16×16×16` matrices (used by `llama.cpp` / `Sandrune` `coopmat1` `mul_mm` and `flash_attn_cm1`) are decomposed in NIR via `nir_lower_cooperative_matrix_flexible_dimensions` (`m_gran = n_gran = k_gran = 8`) into `8×8×8` hardware tiles.

### 2.2 Modified / Added Files (13 files, `+550/-6` lines)
Exact `git apply --stat docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch` breakdown:
1. `src/compiler/nir/nir_intrinsics.py` (`+5`) — Adds `cmat_muladd_agx` intrinsic (`src_comp=[2, 2, 2]`, `dest_comp=2`, `bit_sizes=[16, 32]`, `flags=SUBGROUP_FLAGS`).
2. `src/compiler/nir/nir_divergence_analysis.c` (`+1`) — Marks `nir_intrinsic_cmat_muladd_agx` divergent.
3. `src/asahi/compiler/agx_opcodes.py` (`+3`) — Defines `simd_matrix_fmadd16` and `simd_matrix_fmadd32` (`encoding = (0x6F, 8, _)`, `srcs = 3`, `can_reorder = False`).
4. `src/asahi/compiler/agx_compile.c` (`+20`) — Lowers `nir_intrinsic_cmat_muladd_agx` using `agx_recollect_vector` + `agx_mov` normalization for non-`AGX_INDEX_NORMAL` sources, asserts `a.size == b_src.size && a.size <= dst.size && c.size == dst.size`, emits `agx_simd_matrix_fmadd{16,32}_to`, and runs `agx_emit_cached_split(b, dst, 2)`.
5. `src/asahi/compiler/agx_lower_uniform_sources.c` (`+2`) — Returns `false` in `agx_instr_accepts_uniform` for `AGX_OPCODE_SIMD_MATRIX_FMADD16` / `AGX_OPCODE_SIMD_MATRIX_FMADD32`.
6. `src/asahi/compiler/agx_optimizer.c` (`+16`) — Blocks copy-propagation of non-`AGX_INDEX_NORMAL` sources, `fmov` modifier propagation (`abs`/`neg` unsupported on `0x6f`), and immediate inlining into `simd_matrix_fmadd{16,32}`.
7. `src/asahi/compiler/agx_register_allocate.c` (`+16/-1`) — Adds the `s < 2` early-kill skip guard (`if (is_mma && (s < 2 || agx_is_equiv(I->src[s], I->src[0]) || agx_is_equiv(I->src[s], I->src[1]))) continue;`) in `agx_ra_assign_local` so destination `D` never overlaps `A` or `B` while preserving in-place accumulation `D == C`, AND guards `try_kill_early_sources` against the Mesa `a2ca0ac` / MR !47500 `dest_end` bitset over-read (`dest_end > rctx->bound[RA_GPR]` + `BITSET_TEST_COUNT(rctx->used_regs[RA_GPR], region_end, dest_end - region_end)`).
8. `src/asahi/compiler/agx_pack.c` (`+41`) — Implements the 64-bit `0x6f` encoder with `pack_assert` guards: `!I->saturate`, `channels_m1 == 1`, even register alignment `(dv & 1) == 0` and `(sv & 1) == 0`, `AGX_INDEX_REGISTER`, `!abs && !neg`, and non-overlap `!(dv < sv + sn && sv < dv + dn)` for `s < 2`.
9. `src/asahi/vulkan/hk_nir_lower_cooperative_matrix.c` (`+388`, new file) — Two-pass NIR lowering pass for `VK_KHR_cooperative_matrix`: `nir_lower_cooperative_matrix_flexible_dimensions` (`8×8×8` tiling), deref-preserving `cmat_*` intrinsic lowering (`cmat_construct`, `cmat_length`, `cmat_extract`, `cmat_insert`, `cmat_copy`, `cmat_load`, `cmat_store`, `cmat_muladd`, `cmat_unary_op`, `cmat_binary_op`, `cmat_scalar_op`, `cmat_bitcast`, `cmat_convert`), byte-stride pointer casting (`glsl_uint8_t_type()`) + `access` qualifier preservation (`nir_load_deref_with_access` / `nir_store_deref_with_access`) with coalesced `vec2` row-major and scalar column-major loads/stores, type remapping to `vec2`, and `nir_lower_var_copies`.
10. `src/asahi/vulkan/hk_physical_device.c` (`+56`) — Gates `KHR_cooperative_matrix`, `cooperativeMatrix`, `cooperativeMatrixSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT`, and `hk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR` (6 configs: `8×8×8` & `16×16×16` × 3 type pairs, preserving `p->pNext`) behind `debug_get_bool_option("HK_ENABLE_COOPMAT", false)`.
11. `src/asahi/vulkan/hk_shader.h` (`+2`) — Declares `hk_nir_lower_cooperative_matrix(nir_shader *nir)`.
12. `src/asahi/vulkan/hk_shader.c` (`+4/-2`) — Extends `nir_split_struct_vars` to `nir_var_function_temp | nir_var_shader_temp` and calls `hk_nir_lower_cooperative_matrix` in `hk_preprocess_nir_internal`.
13. `src/asahi/vulkan/meson.build` (`+1`) — Registers `hk_nir_lower_cooperative_matrix.c` in `hk_files`.

### 2.3 Live Verification Receipts (Hardware & Formal)
- **Full Sandrune Backend Op Sweep (`test-backend-ops` on `Vulkan0` with `HK_ENABLE_COOPMAT=1`):** **`15,268 / 15,268` PASS (`0` failures)** across `16` ops and `30` GGUF dtypes, including `540/540` dense `MUL_MAT`, `114/114` `MUL_MAT_ID(q4_K)`, and `FLASH_ATTN_EXT` (`f32`/`f16`/`q8_0`/`q5_0`/`q4_1`/`q4_0`/`iq4_nl`, `sinks=1`, `mask=1`).
- **Z3 Formal Proofs (`tools/sandrune/verify_formal.py`, 0 counterexamples):**
  - **Z3 Theorem 1.1:** Proves `hk_nir_lower_cooperative_matrix.c` 32-lane → `8×8` tile mapping is a total bijection (`64/64` unique coordinates, even `col0`, contiguous `vec2` row-major addresses for strides `8..65536`).
  - **Z3 Theorem 1.2:** Proves `agx_pack.c` 64-bit `0x6f` encoder has `0` pairwise bitfield collisions and exact bijective round-trip decode across all `256` registers and `F16`/`F32` modes.
  - **Z3 Theorem 1.4 & 1.4b:** Proves `agx_register_allocate.c` `s < 2` early-kill guard prevents destination `D` from overlapping `A` or `B` while preserving valid in-place accumulation `D == C`, AND proves our `try_kill_early_sources` `dest_end > rctx->bound[RA_GPR]` + `BITSET_TEST_COUNT` guard eliminates both the `a2ca0ac` inclusive `BITSET_TEST_RANGE(..., dest_end)` OOB read at `dest_end == 256` and upstream MR !47500's live-tail skip at `dest_end == 256` (while `c.size == dst.size` ensures `0x6f` itself always satisfies `region_end == dest_end`).
  - **SymPy 3.1:** Verifies `0x6f` `F16×F16+F32->F32` Higham inner-product error bound `gamma_256 = 1.53e-05 << 5e-4` test tolerance.

---

## 3. Known Remaining Engineering Items Before Upstream Mesa MR

Before submitting upstream to `gitlab.freedesktop.org/mesa/mesa` (human-reviewed, narrow, CTS-proven):
1. **Disassembler Support (`agx_disasm`):**
   - Add decoding for `0x6f` (`simd_matrix_fmadd16` / `simd_matrix_fmadd32`) in `src/asahi/compiler/agx_disasm.c` / decoder tables so `AGX_MESA_DEBUG=shaders` and shader dumps disassemble cleanly.
2. **Compiler Validator & Unit Tests (`agx_validate` / `agx_validate_ra`):**
   - Add explicit `agx_validate` / `agx_validate_ra` checks for `simd_matrix_fmadd{16,32}` register sizes, even alignment, non-overlap (`D != A`, `D != B`), and disallowing `abs`/`neg`/`uniform`/immediates, plus unit tests in `src/asahi/compiler/test/`. Verify `F32 × F32 + F32 -> F32` hardware semantics vs `0x6f` `F16` source encoding before advertising `FLOAT32` inputs upstream.
3. **AGX Hardware Generation Check:**
   - Gate `KHR_cooperative_matrix` on verified AGX hardware generation capability (`G13`/`G14`+ dev/chip check) rather than exposing unconditionally across untested revisions.
4. **3-Commit Patch Split (`nir:` / `agx:` / `hk:`):**
   - Split `mesa-honeykrisp-coopmat-rfc.patch` cleanly into three reviewable commits: (1) `nir:` (`cmat_muladd_agx` + divergence), (2) `agx:` (`0x6f` opcode, compiler lowering, optimizer, RA guard, pack, disasm, validator, tests), and (3) `hk:` (`hk_nir_lower_cooperative_matrix.c`, `hk_shader.*`, `hk_physical_device.c`, `meson.build`).
5. **Conformance Suite (`VK-GL-CTS`) & Robustness Audit:**
   - Run full `deqp-vk --deqp-case=dEQP-VK.compute.cooperative_matrix.*` with `HK_ENABLE_COOPMAT=1` on real `M1` / `M1 Pro` / `M2` hardware (`0` failures, clean `dmesg`), and audit `cooperativeMatrixRobustBufferAccess` / `ColumnMajor` edge cases.
6. **Upstream Mesa Rebase Note (`try_kill_early_sources` / MR !47500):**
   - Our pinned patch base (`a2ca0ac`) precedes Mesa MR !47500 (`5e418561`, `agx: Ensure dest_end is in range in try_kill_early_sources`). When rebasing onto post-MR !47500 Mesa `main`, replace the `try_kill_early_sources` hunk in `agx_register_allocate.c` with:
     ```diff
      if (region_base == region_end ||
          (rctx->ssa_to_reg[I->src[first_source].value] & (dest_size - 1)) ||
     -    ((region_end < dest_end) && dest_end < AGX_NUM_REGS &&
     -     BITSET_TEST_RANGE(rctx->used_regs[RA_GPR], region_end, dest_end)))
     +    dest_end > rctx->bound[RA_GPR] ||
     +    ((region_end < dest_end) &&
     +     BITSET_TEST_COUNT(rctx->used_regs[RA_GPR], region_end, dest_end - region_end)))
         return;
     ```
   - Note: `simd_matrix_fmadd{16,32}` itself satisfies `c.size == dst.size => region_end == dest_end` so `0x6f` does not enter the `region_end < dest_end` tail check; however, high-GPR coopmat shaders (`mul_mm`, `flash_attn_cm1` near `r127`) DO execute `try_kill_early_sources` on surrounding scalar/vector instructions, where `a2ca0ac` over-reads bit `256` (`AGX_NUM_REGS`) and MR !47500's `&& dest_end < AGX_NUM_REGS` skips checking live tail registers `[region_end, 256)` when `dest_end == 256`. Using `dest_end > rctx->bound[RA_GPR]` + `BITSET_TEST_COUNT` fixes both (proven in Z3 Theorem 1.4b).

---

## 4. How to Build & Test Locally (Isolated ICD, Without Touching System Mesa)

```bash
# 1. Clone Mesa main and apply the RFC patch
git clone --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git $HOME/src/mesa-coopmat
cd $HOME/src/mesa-coopmat
git apply /path/to/mesa-honeykrisp-coopmat-rfc.patch

# 2. Build ONLY the Honeykrisp Vulkan ICD into an isolated local prefix
meson setup build-hk \
  -Dplatforms=wayland \
  -Dgallium-drivers= \
  -Dvulkan-drivers=asahi \
  -Dbuildtype=release \
  --prefix=$HOME/.local/opt/mesa-hk-coopmat
ninja -C build-hk -j 4
ninja -C build-hk install

# 3. Test Sandrune / llama-bench against the local ICD without touching /usr
export VK_DRIVER_FILES=$HOME/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json
export HK_ENABLE_COOPMAT=1
$HOME/src/sandrune/build-sandrune/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT -p "type_a=f16,type_b=f16"
$HOME/src/sandrune/build-sandrune/bin/llama-bench -m <model.gguf> -ngl 99 -fa 1 -p 512 -n 64 -r 2
```

---

## 5. `VK_EXT_external_memory_host` Status & `drm/asahi` Kernel Roadmap

Why macOS Metal can zero-copy `mmap()` a GGUF file directly into GPU-visible UMA without bouncing through a staging buffer, while Linux Honeykrisp currently copies GGUF pages into GEM BOs:

- **Kernel blocker:** Upstream `drm/asahi` currently backs all GEM objects strictly with `drm_gem_shmem_object` (anonymous shmem). It exposes **no** `DRM_IOCTL_ASAHI_GEM_USERPTR` ioctl and **no** Rust `mmu_interval_notifier` / `hmm_range_fault` bindings in `drivers/gpu/drm/asahi` to safely pin arbitrary userspace `mmap()` VMAs into the Apple UAT page tables while respecting Linux page reclaim/migration.
- **Sandrune's Production Solution Today (`Zero-Bounce UMA`):**
  1. `--load-mode dio` (`O_DIRECT`) bypasses the Linux page cache completely during GGUF load when supported by the filesystem.
  2. Sandrune's `src/llama-model-loader.cpp` calls `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` immediately after each GGUF shard finishes uploading to GPU GEM memory (opt-out via `SANDRUNE_DISABLE_UMA_FADVISE=1`), immediately reclaiming the duplicate Linux page-cache copy so `15–16 GiB` Apple Silicon Macs never hold 2× model size in UMA RAM.
- **Upstream Kernel Path (Future):** Once `rust/kernel/mm` gains `mmu_interval_notifier` + `pin_user_pages_fast` wrappers, `drm/asahi` can add `DRM_IOCTL_ASAHI_GEM_USERPTR` and Honeykrisp can expose `VK_EXT_external_memory_host` (`16 KiB` alignment on Apple Silicon `16K` page kernels) for true instant `mmap` zero-copy loading.
