#pragma once

// KE-04: Fine-grained Vulkan compute graph barrier classifier.
//
// Separates graph dependency hazards into three minimal Vulkan Memory Model
// barrier tiers so compute-only passes avoid unnecessary transfer-stage stalls
// and pure Write-After-Read (WAR) hazards use execution-only barriers without
// flushing or invalidating GPU caches:
//
//   1. NONE: no RAW, WAW, or WAR overlap -> 0 barriers (concurrent execution).
//   2. COMPUTE_WAR_EXEC_ONLY: pure WAR (dst overlaps prior compute reads, zero
//      RAW/WAW overlap, zero transfer involvement) -> eComputeShader ->
//      eComputeShader execution-only barrier (0 memory barriers). Clears only
//      unsynced_reads; preserves unsynced_writes and prealloc_*_need_sync so
//      prior writes remain tracked until a memory barrier makes them visible.
//   3. COMPUTE_MEMORY: compute-only RAW or WAW (zero transfer involvement) ->
//      eComputeShader -> eComputeShader with srcAccess=eShaderWrite,
//      dstAccess=eShaderRead|eShaderWrite (no eTransfer stage/access stalls,
//      no redundant eShaderRead source flush).
//   4. FULL_TRANSFER_AND_COMPUTE: any transfer op involved, perf-logger active,
//      or GGML_VK_DISABLE_TIGHT_BARRIERS=1 kill switch -> legacy full barrier.
//
// Zero raw assertions, zero setenv calls, strictly ASCII.

#include <cstdint>
#include <cstdlib>

namespace ggml_vk_barrier {

enum class barrier_kind : uint8_t {
    NONE                      = 0u,
    COMPUTE_WAR_EXEC_ONLY     = 1u,
    COMPUTE_MEMORY            = 2u,
    FULL_TRANSFER_AND_COMPUTE = 3u,
};

struct hazard_flags {
    bool need_raw            = false;
    bool need_waw            = false;
    bool need_war            = false;
    bool unsynced_transfer   = false;
    bool cur_uses_transfer   = false;
    bool disable_tight       = false;
    bool perf_logger_active  = false;
};

struct barrier_decision {
    barrier_kind kind                  = barrier_kind::NONE;
    bool         clear_unsynced_reads  = false;
    bool         clear_unsynced_writes = false;
    bool         clear_prealloc_flags  = false;
};

inline bool is_tight_barriers_disabled_by_env() noexcept {
    const char * v = std::getenv("GGML_VK_DISABLE_TIGHT_BARRIERS");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline barrier_decision classify_graph_barrier(const hazard_flags & h) noexcept {
    barrier_decision d {};
    const bool any_hazard = h.need_raw || h.need_waw || h.need_war;
    if (!any_hazard) {
        return d;
    }

    if (h.disable_tight || h.perf_logger_active || h.unsynced_transfer || h.cur_uses_transfer) {
        d.kind                  = barrier_kind::FULL_TRANSFER_AND_COMPUTE;
        d.clear_unsynced_reads  = true;
        d.clear_unsynced_writes = true;
        d.clear_prealloc_flags  = true;
        return d;
    }

    if (h.need_raw || h.need_waw) {
        d.kind                  = barrier_kind::COMPUTE_MEMORY;
        d.clear_unsynced_reads  = true;
        d.clear_unsynced_writes = true;
        d.clear_prealloc_flags  = true;
        return d;
    }

    // Pure WAR: execution-only barrier orders future compute writes after prior
    // compute reads without flushing caches. Prior unsynced writes and prealloc
    // sync flags stay tracked until a memory barrier makes them visible.
    d.kind                  = barrier_kind::COMPUTE_WAR_EXEC_ONLY;
    d.clear_unsynced_reads  = true;
    d.clear_unsynced_writes = false;
    d.clear_prealloc_flags  = false;
    return d;
}

} // namespace ggml_vk_barrier
