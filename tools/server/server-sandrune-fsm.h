#pragma once

/*
 * Explicit typed finite-state machine and pairwise compatibility matrix for
 * SandRunes server-context runtime multipliers (Closes #290).
 *
 * Lifecycle transitions:
 *   UNCONFIGURED --validate(opts, caps)--> VALIDATED | REJECTED_FAIL_CLOSED
 *   VALIDATED    --activate(active_mask)--> ACTIVE    | REJECTED_FAIL_CLOSED
 *   ANY          --fail_closed(reason) ---> REJECTED_FAIL_CLOSED (active_mask = 0)
 *   ANY          --reset()---------------> UNCONFIGURED (all masks = 0)
 *
 * Pure C++17 header: zero raw C assertions, strictly ASCII comments.
 */

#include <cstdint>
#include <string>

namespace sandrune_server_fsm {

enum class fsm_phase : uint8_t {
    UNCONFIGURED         = 0,
    VALIDATED            = 1,
    ACTIVE               = 2,
    REJECTED_FAIL_CLOSED = 3,
};

enum class multiplier_id : uint8_t {
    RADIX_PREFIX       = 0,
    CACHE_SCHED        = 1,
    PREFIX_SNAPSHOTS   = 2,
    SPEC_SCHED         = 3,
    KV_HEAD_ALLOC      = 4,
    KV_EVICT           = 5,
    BLOCK_SPARSE       = 6,
    BLOCK_SPARSE_PRUNE = 7,
    MLA_LATENT         = 8,
    KV_CROSSLAYER      = 9,
    COUNT              = 10,
};

inline constexpr uint32_t mult_bit(multiplier_id id) noexcept {
    return uint32_t{1u} << static_cast<uint8_t>(id);
}

inline constexpr uint32_t kAllMultipliersMask =
    (uint32_t{1u} << static_cast<uint8_t>(multiplier_id::COUNT)) - 1u;

struct multiplier_options {
    bool radix_prefix       = false;
    bool cache_sched        = false;
    bool prefix_snapshots   = false;
    bool spec_sched         = false;
    bool kv_head_alloc      = false;
    bool kv_evict           = false;
    bool block_sparse       = false;
    bool block_sparse_prune = false;
    bool mla_latent         = false;
    bool kv_crosslayer      = false;

    uint32_t to_mask() const noexcept {
        uint32_t m = 0u;
        if (radix_prefix)       m |= mult_bit(multiplier_id::RADIX_PREFIX);
        if (cache_sched)        m |= mult_bit(multiplier_id::CACHE_SCHED);
        if (prefix_snapshots)   m |= mult_bit(multiplier_id::PREFIX_SNAPSHOTS);
        if (spec_sched)         m |= mult_bit(multiplier_id::SPEC_SCHED);
        if (kv_head_alloc)      m |= mult_bit(multiplier_id::KV_HEAD_ALLOC);
        if (kv_evict)           m |= mult_bit(multiplier_id::KV_EVICT);
        if (block_sparse)       m |= mult_bit(multiplier_id::BLOCK_SPARSE);
        if (block_sparse_prune) m |= mult_bit(multiplier_id::BLOCK_SPARSE_PRUNE);
        if (mla_latent)         m |= mult_bit(multiplier_id::MLA_LATENT);
        if (kv_crosslayer)      m |= mult_bit(multiplier_id::KV_CROSSLAYER);
        return m;
    }
};

struct model_capabilities {
    bool    is_recurrent_or_hybrid = false;
    bool    has_iswa               = false;
    bool    has_kv_memory          = true;
    int32_t n_layer                = 0;
    int32_t n_head_kv              = 0;
    int32_t n_embd_head_k          = 0;
    int32_t n_embd_head_v          = 0;
    int32_t n_ctx                  = 0;
};

struct compatibility_rule {
    const char * id;
    uint32_t     mask_a;
    uint32_t     mask_b;
    bool         is_dependency; /* true: mask_a requires mask_b; false: mask_a and mask_b mutually exclusive */
    const char * message;
};

inline constexpr compatibility_rule kPairwiseRules[] = {
    {
        "P1_PRUNE_REQUIRES_SPARSE",
        mult_bit(multiplier_id::BLOCK_SPARSE_PRUNE),
        mult_bit(multiplier_id::BLOCK_SPARSE),
        true,
        "SANDRUNE_BLOCK_SPARSE_PRUNE=1 requires SANDRUNE_BLOCK_SPARSE_ATTN=1",
    },
    {
        "P2_EVICT_EXCLUDES_PRUNE",
        mult_bit(multiplier_id::KV_EVICT),
        mult_bit(multiplier_id::BLOCK_SPARSE_PRUNE),
        false,
        "SANDRUNE_KV_EVICT=1 and SANDRUNE_BLOCK_SPARSE_PRUNE=1 are mutually exclusive",
    },
    {
        "P3_MLA_EXCLUDES_KV_HEAD_ALLOC",
        mult_bit(multiplier_id::MLA_LATENT),
        mult_bit(multiplier_id::KV_HEAD_ALLOC),
        false,
        "SANDRUNE_MLA_LATENT=1 and SANDRUNE_KV_HEAD_ALLOC=1 are mutually exclusive",
    },
};

inline bool check_compatibility(
    uint32_t                   req_mask,
    const model_capabilities & caps,
    std::string              & err_out) {
    err_out.clear();

    if ((req_mask & ~kAllMultipliersMask) != 0u) {
        err_out = "unknown multiplier bit in requested mask";
        return false;
    }

    for (const auto & rule : kPairwiseRules) {
        const bool has_a = (req_mask & rule.mask_a) != 0u;
        const bool has_b = (req_mask & rule.mask_b) != 0u;
        if (rule.is_dependency) {
            if (has_a && !has_b) {
                err_out = rule.message;
                return false;
            }
        } else {
            if (has_a && has_b) {
                err_out = rule.message;
                return false;
            }
        }
    }

    const bool req_evict       = (req_mask & mult_bit(multiplier_id::KV_EVICT)) != 0u;
    const bool req_prune       = (req_mask & mult_bit(multiplier_id::BLOCK_SPARSE_PRUNE)) != 0u;
    const bool req_head_alloc  = (req_mask & mult_bit(multiplier_id::KV_HEAD_ALLOC)) != 0u;
    const bool req_sparse      = (req_mask & mult_bit(multiplier_id::BLOCK_SPARSE)) != 0u;
    const bool req_crosslayer  = (req_mask & mult_bit(multiplier_id::KV_CROSSLAYER)) != 0u;

    if ((req_evict || req_prune) && (caps.is_recurrent_or_hybrid || caps.has_iswa)) {
        err_out = "KV eviction/pruning is incompatible with recurrent/hybrid or ISWA models";
        return false;
    }

    if (req_head_alloc) {
        if (!caps.has_kv_memory || caps.is_recurrent_or_hybrid ||
            caps.n_head_kv <= 0 || caps.n_embd_head_k <= 0 ||
            caps.n_embd_head_k != caps.n_embd_head_v || caps.n_ctx <= 0) {
            err_out = "SANDRUNE_KV_HEAD_ALLOC incompatible with model KV geometry or recurrent architecture";
            return false;
        }
    }

    if (req_evict) {
        if (!caps.has_kv_memory || caps.n_layer <= 0 || caps.n_head_kv <= 0 || caps.n_ctx < 16) {
            err_out = "SANDRUNE_KV_EVICT incompatible model geometry";
            return false;
        }
    }

    if (req_sparse) {
        if (!caps.has_kv_memory || caps.n_head_kv <= 0 || caps.n_embd_head_k <= 0 || caps.n_ctx <= 0) {
            err_out = "SANDRUNE_BLOCK_SPARSE_ATTN incompatible model geometry";
            return false;
        }
    }

    if (req_crosslayer) {
        if (!caps.has_kv_memory || caps.n_layer < 2 || caps.n_head_kv <= 0 ||
            caps.n_embd_head_k <= 0 || caps.n_embd_head_v <= 0 || caps.n_ctx <= 0) {
            err_out = "SANDRUNE_KV_CROSSLAYER incompatible model geometry";
            return false;
        }
    }

    return true;
}

class multiplier_fsm {
public:
    fsm_phase phase() const noexcept { return phase_; }
    uint32_t requested_mask() const noexcept { return requested_mask_; }
    uint32_t validated_mask() const noexcept { return validated_mask_; }
    uint32_t active_mask() const noexcept { return active_mask_; }
    const std::string & last_error() const noexcept { return last_error_; }

    const char * phase_name() const noexcept {
        switch (phase_) {
            case fsm_phase::UNCONFIGURED:         return "UNCONFIGURED";
            case fsm_phase::VALIDATED:            return "VALIDATED";
            case fsm_phase::ACTIVE:               return "ACTIVE";
            case fsm_phase::REJECTED_FAIL_CLOSED: return "REJECTED_FAIL_CLOSED";
        }
        return "UNKNOWN";
    }

    bool is_active(multiplier_id id) const noexcept {
        return phase_ == fsm_phase::ACTIVE && (active_mask_ & mult_bit(id)) != 0u;
    }

    void reset() noexcept {
        phase_          = fsm_phase::UNCONFIGURED;
        requested_mask_ = 0u;
        validated_mask_ = 0u;
        active_mask_    = 0u;
        last_error_.clear();
    }

    bool validate(const multiplier_options & opts, const model_capabilities & caps) {
        if (phase_ != fsm_phase::UNCONFIGURED) {
            fail_closed("validate() requires UNCONFIGURED phase (call reset() before re-initializing)");
            return false;
        }
        requested_mask_ = opts.to_mask();
        std::string err;
        if (!check_compatibility(requested_mask_, caps, err)) {
            fail_closed(err);
            return false;
        }
        validated_mask_ = requested_mask_;
        active_mask_    = 0u;
        phase_          = fsm_phase::VALIDATED;
        last_error_.clear();
        return true;
    }

    bool activate(uint32_t actual_active_mask) {
        if (phase_ != fsm_phase::VALIDATED) {
            fail_closed("activate() requires VALIDATED phase");
            return false;
        }
        if ((actual_active_mask & ~validated_mask_) != 0u) {
            fail_closed("activate() attempted to enable an unvalidated multiplier");
            return false;
        }
        active_mask_ = actual_active_mask;
        phase_       = fsm_phase::ACTIVE;
        last_error_.clear();
        return true;
    }

    void fail_closed(const std::string & reason) {
        phase_          = fsm_phase::REJECTED_FAIL_CLOSED;
        validated_mask_ = 0u;
        active_mask_    = 0u;
        last_error_     = reason;
    }

private:
    fsm_phase   phase_          = fsm_phase::UNCONFIGURED;
    uint32_t    requested_mask_ = 0u;
    uint32_t    validated_mask_ = 0u;
    uint32_t    active_mask_    = 0u;
    std::string last_error_;
};

} // namespace sandrune_server_fsm
