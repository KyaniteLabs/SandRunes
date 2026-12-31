#ifndef SANDRUNE_MOBILE_AUTOTUNE_H
#define SANDRUNE_MOBILE_AUTOTUNE_H

/*
 * Capability-driven mobile runtime self-tuner shared by iOS/iPadOS and Android.
 * Pure C++17 header: zero OS-specific headers, zero hardcoded device/model allowlists,
 * zero raw assertions, zero process environment mutations.
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>

enum sandrune_mobile_kv_mode {
    SANDRUNE_MOBILE_KV_AUTO = 0,
    SANDRUNE_MOBILE_KV_F16  = 1,
    SANDRUNE_MOBILE_KV_Q8_0 = 2,
    SANDRUNE_MOBILE_KV_Q4_0 = 3
};

struct sandrune_mobile_hw_probe_t {
    uint64_t effective_mem_limit_bytes = 0;
    uint64_t physical_mem_bytes        = 0;
    uint64_t safety_headroom_bytes     = 512ULL * 1024ULL * 1024ULL;
    uint32_t cpu_cores                 = 1;
    bool     has_apple_gpu_family7_plus = false; /* Capability flag, never device marketing strings. */
    bool     has_gpu_offload           = false;
    uint32_t thermal_state             = 0;      /* 0=nominal, 1=fair, 2=serious, 3=critical. */
    uint64_t model_file_bytes          = 0;
    uint32_t model_n_layer             = 0;
    uint32_t model_n_head_kv           = 0;
    uint32_t model_head_dim_k          = 0;
    uint32_t model_head_dim_v          = 0;
    uint32_t model_n_ctx_train         = 0;
    uint32_t model_n_swa               = 0;
    bool     is_recurrent_or_hybrid    = false;
    bool     has_exact_kv_elems        = false;
    uint64_t model_kv_elems_per_tok    = 0;
    uint64_t model_kv_elems_per_tok_swa = 0;
};

struct sandrune_mobile_tune_overrides_t {
    int32_t  kv_mode            = SANDRUNE_MOBILE_KV_AUTO; /* 0=auto, 1=f16, 2=q8_0, 3=q4_0 */
    uint32_t requested_ctx      = 0;                       /* 0=auto-fit */
    uint32_t requested_batch    = 0;                       /* 0=auto */
    uint32_t requested_threads  = 0;                       /* 0=auto */
    int32_t  early_submit_mode  = -1;                      /* -1=auto, 0=off, 1=on */
    int32_t  reuse_history_mode = -1;                      /* -1=auto, 0=off, 1=on */
};

struct sandrune_mobile_tune_plan_t {
    int32_t  kv_type_k             = SANDRUNE_MOBILE_KV_Q4_0;
    int32_t  kv_type_v             = SANDRUNE_MOBILE_KV_Q4_0;
    uint64_t kv_bytes_per_token    = 32768ULL;
    uint32_t n_ctx                 = 2048U;
    uint32_t n_batch               = 512U;
    uint32_t n_ubatch              = 512U;
    uint32_t n_threads             = 1U;
    uint32_t n_outputs_max         = 1U;
    bool     flash_attn            = true;
    bool     swa_full              = false;
    bool     early_submit          = false;
    bool     reuse_history         = true;
    uint64_t estimated_kv_bytes    = 0ULL;
    uint64_t estimated_total_bytes = 0ULL;
    uint64_t effective_limit_bytes = 0ULL;
    bool     fits_in_budget        = false;
    const char * reason            = "insufficient memory probe";
};

inline uint64_t sandrune_mobile_sat_add(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
        ? std::numeric_limits<uint64_t>::max()
        : (a + b);
}

inline uint64_t sandrune_mobile_sat_mul(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    return (a > std::numeric_limits<uint64_t>::max() / b)
        ? std::numeric_limits<uint64_t>::max()
        : (a * b);
}

inline uint64_t sandrune_mobile_kv_bytes_for_mode(int32_t kv_mode, uint64_t kv_elems_per_token) {
    if (kv_elems_per_token > 0ULL) {
        if (kv_mode == SANDRUNE_MOBILE_KV_F16) return sandrune_mobile_sat_mul(kv_elems_per_token, 2ULL);
        const uint64_t blocks = sandrune_mobile_sat_add(kv_elems_per_token, 31ULL) / 32ULL;
        const uint64_t bytes_per_block = (kv_mode == SANDRUNE_MOBILE_KV_Q8_0) ? 34ULL : 18ULL;
        return sandrune_mobile_sat_mul(blocks, bytes_per_block);
    }
    if (kv_mode == SANDRUNE_MOBILE_KV_F16) return 131072ULL;
    if (kv_mode == SANDRUNE_MOBILE_KV_Q8_0) return 69632ULL;
    return 32768ULL;
}

inline const char * sandrune_mobile_kv_mode_name(int32_t kv_mode) {
    switch (kv_mode) {
        case SANDRUNE_MOBILE_KV_F16:  return "f16";
        case SANDRUNE_MOBILE_KV_Q8_0: return "q8_0";
        case SANDRUNE_MOBILE_KV_Q4_0: return "q4_0";
        default:                      return "auto";
    }
}

inline sandrune_mobile_tune_plan_t sandrune_mobile_autotune(
    const sandrune_mobile_hw_probe_t      & h,
    const sandrune_mobile_tune_overrides_t & o = {}) {
    sandrune_mobile_tune_plan_t p{};
    const uint64_t headroom = (h.safety_headroom_bytes > 0ULL)
        ? h.safety_headroom_bytes
        : (512ULL * 1024ULL * 1024ULL);
    const uint64_t limit = (h.effective_mem_limit_bytes > 0ULL)
        ? h.effective_mem_limit_bytes
        : ((h.physical_mem_bytes / 10ULL) * 6ULL);
    p.effective_limit_bytes = limit;

    const uint64_t head_dims = static_cast<uint64_t>(h.model_head_dim_k) + static_cast<uint64_t>(h.model_head_dim_v);
    uint64_t kv_elems_per_tok = 0ULL;
    if (h.has_exact_kv_elems) {
        kv_elems_per_tok = h.model_kv_elems_per_tok;
    } else if (h.model_n_layer > 0U && h.model_n_head_kv > 0U && head_dims > 0ULL) {
        kv_elems_per_tok = sandrune_mobile_sat_mul(
            sandrune_mobile_sat_mul(static_cast<uint64_t>(h.model_n_layer), static_cast<uint64_t>(h.model_n_head_kv)),
            head_dims);
    }

    auto calc_kv_bytes = [&](int32_t m) -> uint64_t {
        if (h.has_exact_kv_elems && kv_elems_per_tok == 0ULL) {
            return 0ULL;
        }
        return sandrune_mobile_kv_bytes_for_mode(m, kv_elems_per_tok);
    };

    const uint64_t fixed_floor = sandrune_mobile_sat_add(h.model_file_bytes, headroom);
    const uint64_t spare_for_kv = (limit > fixed_floor) ? (limit - fixed_floor) : 0ULL;
    const uint32_t desired_batch = (o.requested_batch > 0U) ? o.requested_batch : 512U;
    const bool has_swa_split = h.has_exact_kv_elems && h.model_n_swa > 0U && h.model_kv_elems_per_tok_swa > 0ULL;
    const uint64_t swa_elems = has_swa_split ? std::min(h.model_kv_elems_per_tok_swa, kv_elems_per_tok) : 0ULL;
    const uint64_t full_elems = has_swa_split ? (kv_elems_per_tok - swa_elems) : kv_elems_per_tok;

    auto calc_total_kv_bytes = [&](int32_t m, uint32_t ctx_val) -> uint64_t {
        if (has_swa_split) {
            const uint64_t full_b = (full_elems > 0ULL) ? sandrune_mobile_kv_bytes_for_mode(m, full_elems) : 0ULL;
            const uint64_t swa_b = sandrune_mobile_kv_bytes_for_mode(m, swa_elems);
            const uint64_t swa_cells = std::min<uint64_t>(
                static_cast<uint64_t>(ctx_val),
                sandrune_mobile_sat_add(static_cast<uint64_t>(h.model_n_swa), static_cast<uint64_t>(desired_batch)));
            return sandrune_mobile_sat_add(
                sandrune_mobile_sat_mul(static_cast<uint64_t>(ctx_val), full_b),
                sandrune_mobile_sat_mul(swa_cells, swa_b));
        }
        return sandrune_mobile_sat_mul(static_cast<uint64_t>(ctx_val), calc_kv_bytes(m));
    };

    /*
     * Memory-first KV precision policy:
     * On <= 8 GiB mobile devices (effective limit <= 8 GiB), prefer Q4_0 KV + FlashAttention
     * so freed RAM goes to Jetsam/LMK headroom and longer context rather than heavier KV quants.
     * On > 8 GiB devices with >= 2.5 GiB spare above 8K Q8_0 KV, step up automatically to Q8_0.
     */
    int32_t mode = o.kv_mode;
    if (mode < SANDRUNE_MOBILE_KV_F16 || mode > SANDRUNE_MOBILE_KV_Q4_0) {
        const uint64_t q8_8k = calc_total_kv_bytes(SANDRUNE_MOBILE_KV_Q8_0, 8192U);
        const uint64_t generous_margin = 2560ULL * 1024ULL * 1024ULL; /* 2.5 GiB spare above 8K Q8 KV */
        const uint64_t generous_q8_need = sandrune_mobile_sat_add(q8_8k, generous_margin);
        const bool high_ram_tier = (h.physical_mem_bytes > (8ULL << 30)) || (limit > (8ULL << 30));
        mode = (high_ram_tier && spare_for_kv >= generous_q8_need)
            ? SANDRUNE_MOBILE_KV_Q8_0
            : SANDRUNE_MOBILE_KV_Q4_0;
    }

    auto apply_kv_mode = [&](int32_t m, uint32_t ctx_val) {
        p.kv_type_k = m;
        p.kv_type_v = m;
        p.n_ctx = ctx_val;
        p.kv_bytes_per_token = calc_kv_bytes(m);
        p.estimated_kv_bytes = calc_total_kv_bytes(m, ctx_val);
        p.estimated_total_bytes = sandrune_mobile_sat_add(fixed_floor, p.estimated_kv_bytes);
    };

    const uint32_t max_auto_ctx = (h.model_n_ctx_train > 0U)
        ? std::min<uint32_t>(h.model_n_ctx_train, 8192U) : 8192U;
    const uint32_t target_ctx = (o.requested_ctx > 0U) ? o.requested_ctx : max_auto_ctx;
    apply_kv_mode(mode, target_ctx);

    if (limit > 0ULL && p.estimated_total_bytes > limit) {
        if (o.kv_mode == SANDRUNE_MOBILE_KV_AUTO && mode != SANDRUNE_MOBILE_KV_Q4_0) {
            mode = SANDRUNE_MOBILE_KV_Q4_0;
            apply_kv_mode(mode, target_ctx);
        }
        if (p.estimated_total_bytes > limit) {
            const uint32_t ladder[] = { 8192U, 4096U, 2048U, 1024U, 512U };
            for (uint32_t step : ladder) {
                if (step > target_ctx) continue;
                const uint64_t cand = sandrune_mobile_sat_add(
                    fixed_floor, calc_total_kv_bytes(mode, step));
                if (cand <= limit) {
                    apply_kv_mode(mode, step);
                    break;
                }
            }
        }
    }

    p.fits_in_budget = (limit > 0ULL && p.estimated_total_bytes <= limit);
    p.n_batch = std::max<uint32_t>(1U, std::min<uint32_t>(p.n_ctx, desired_batch));
    p.n_ubatch = p.n_batch;

    if (o.requested_threads > 0U) {
        p.n_threads = o.requested_threads;
    } else {
        const uint32_t half_cores = std::max<uint32_t>(1U, h.cpu_cores / 2U);
        const uint32_t cap = (h.thermal_state >= 2U) ? 2U : 4U;
        p.n_threads = std::min<uint32_t>(half_cores, cap);
    }

    p.n_outputs_max = 1U;
    p.flash_attn    = true;
    p.swa_full      = (h.model_n_swa == 0U);
    p.early_submit  = (o.early_submit_mode < 0)
        ? (h.has_apple_gpu_family7_plus && h.has_gpu_offload)
        : (o.early_submit_mode != 0);
    p.reuse_history = (o.reuse_history_mode < 0)
        ? true
        : (o.reuse_history_mode != 0);

    if (!p.fits_in_budget) {
        p.reason = "model, KV cache, and safety headroom exceed available memory limit";
    } else if (p.n_ctx < target_ctx) {
        p.reason = "auto-fit context downshifted to preserve memory headroom";
    } else {
        p.reason = "auto-fit memory plan";
    }
    return p;
}

inline size_t sandrune_mobile_lcp_reuse(
    const int32_t * prev,
    size_t          prev_n,
    const int32_t * cur,
    size_t          cur_n) {
    if (!prev || !cur || prev_n == 0U || cur_n <= 1U) {
        return 0U;
    }
    const size_t limit = std::min(prev_n, cur_n - 1U);
    size_t lcp = 0U;
    while (lcp < limit && prev[lcp] == cur[lcp]) {
        ++lcp;
    }
    return lcp;
}

inline int sandrune_mobile_format_plan_summary(
    const sandrune_mobile_tune_plan_t & p,
    char                              * buf,
    size_t                              buf_size) {
    if (!buf || buf_size == 0U) {
        return 0;
    }
    const unsigned long long total_mib = p.estimated_total_bytes / (1024ULL * 1024ULL);
    const unsigned long long limit_mib = p.effective_limit_bytes / (1024ULL * 1024ULL);
    return std::snprintf(
        buf,
        buf_size,
        "kv=%s ctx=%u batch=%u thr=%u fa=%d out=%u es=%d reuse=%d est=%lluMiB/%lluMiB (%s)",
        sandrune_mobile_kv_mode_name(p.kv_type_k),
        p.n_ctx,
        p.n_batch,
        p.n_threads,
        p.flash_attn ? 1 : 0,
        p.n_outputs_max,
        p.early_submit ? 1 : 0,
        p.reuse_history ? 1 : 0,
        total_mib,
        limit_mib,
        p.reason ? p.reason : "ok");
}

#endif /* SANDRUNE_MOBILE_AUTOTUNE_H */
