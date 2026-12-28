#pragma once

#include "llama-arch.h"

#include <stdexcept>

// Explicit native parameter only. Null/empty still use the existing
// architecture-specific legacy environment fallback; that is not an
// attestation of attachment on an unsupported architecture.
inline bool llama_engram_attach_requested(const char * path) {
    return path != nullptr && path[0] != '\0';
}

// These are exactly the architectures whose native tensor loaders consume
// params.engram_path and install an EngramV2Runtime. A shared graph alone
// (e.g. dense LFM2) does not establish support.
inline void llama_engram_check_request(llm_arch arch, const char * path, bool vocab_only) {
    if (!llama_engram_attach_requested(path)) {
        return;
    }
    if (arch != LLM_ARCH_LFM2MOE && arch != LLM_ARCH_MINICPM5_MOE) {
        throw std::runtime_error("explicit Kyanite Engram attachment is supported only for LFM2MoE and MiniCPM5MoE");
    }
    if (vocab_only) {
        throw std::runtime_error("explicit Kyanite Engram attachment cannot be satisfied by a vocabulary-only load");
    }
}

// A successful model load must not silently drop an explicit selection.
// The actual runtime must have been installed by the architecture loader.
inline void llama_engram_require_attached(const char * path, bool attached) {
    if (llama_engram_attach_requested(path) && !attached) {
        throw std::runtime_error("explicit Kyanite Engram attachment requested but no native runtime was installed");
    }
}
