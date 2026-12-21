#include "../common/sandrune_mobile_autotune.h"

#include <cstdlib>
#include <cstring>
#include <iostream>

static void check(bool ok, const char * label) {
    if (!ok) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(1);
    }
}

int main() {
    /* 1. 4 GB phone auto-fit: prefers Q4_0 KV + 8K ctx cleanly inside 3 GiB Jetsam/LMK budget. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 4ULL << 30;
        h.effective_mem_limit_bytes = 3ULL << 30;
        h.model_file_bytes = 1ULL << 30;
        h.model_n_layer = 28;
        h.model_n_head_kv = 4;
        h.model_head_dim_k = 128;
        h.model_head_dim_v = 128;
        h.cpu_cores = 6;
        h.model_n_ctx_train = 8192;
        const auto p = sandrune_mobile_autotune(h);
        check(p.fits_in_budget && p.kv_type_k == SANDRUNE_MOBILE_KV_Q4_0 && p.n_ctx == 8192 && p.n_outputs_max == 1 && p.flash_attn, "4GB phone auto-fit");
    }

    /* 2. 6 GB iPhone (Apple GPU Family 7+): enables early_submit by capability, not model string. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 6ULL << 30;
        h.effective_mem_limit_bytes = (4ULL << 30);
        h.model_file_bytes = 1800ULL << 20;
        h.model_n_layer = 32;
        h.model_n_head_kv = 8;
        h.model_head_dim_k = 128;
        h.model_head_dim_v = 128;
        h.cpu_cores = 6;
        h.has_apple_gpu_family7_plus = true;
        h.has_gpu_offload = true;
        const auto p = sandrune_mobile_autotune(h);
        check(p.fits_in_budget && p.early_submit && p.kv_type_k == SANDRUNE_MOBILE_KV_Q4_0, "6GB iPhone capability early_submit");
    }

    /* 3. 8 GB iPad Air M2 (~5.33 GiB effective limit) with 3.52 GiB MiniCPM5-15B-A2.5B -> Q4_0, 8192 ctx, > 1.0 GiB spare. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 8ULL << 30;
        h.effective_mem_limit_bytes = uint64_t(5.33 * double(1ULL << 30));
        h.model_file_bytes = uint64_t(3.52 * double(1ULL << 30));
        h.model_n_layer = 40;
        h.model_n_head_kv = 2;
        h.model_head_dim_k = 128;
        h.model_head_dim_v = 128;
        h.cpu_cores = 8;
        h.has_apple_gpu_family7_plus = true;
        h.has_gpu_offload = true;
        const auto p = sandrune_mobile_autotune(h);
        const uint64_t spare = h.effective_mem_limit_bytes - p.estimated_total_bytes;
        check(p.fits_in_budget && p.kv_type_k == SANDRUNE_MOBILE_KV_Q4_0 && p.n_ctx == 8192 && p.early_submit && spare > (1ULL << 30), "8GB iPad M2 MiniCPM5-15B");
    }

    /* 4. 12 GB Android flagship: auto-steps up to Q8_0 KV when generous headroom (>2.5 GiB spare above 8K Q8) exists. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 12ULL << 30;
        h.effective_mem_limit_bytes = 9ULL << 30;
        h.model_file_bytes = 2500ULL << 20;
        h.model_n_layer = 32;
        h.model_n_head_kv = 8;
        h.model_head_dim_k = 128;
        h.model_head_dim_v = 128;
        h.cpu_cores = 8;
        h.has_gpu_offload = true;
        const auto p = sandrune_mobile_autotune(h);
        check(p.fits_in_budget && p.kv_type_k == SANDRUNE_MOBILE_KV_Q8_0 && p.n_ctx == 8192 && !p.early_submit, "12GB Android Q8_0 auto-step");
    }

    /* 5. 16 GB tablet: Q8_0 + 8192 ctx + early_submit on Apple GPU Family 7+. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 16ULL << 30;
        h.effective_mem_limit_bytes = 12ULL << 30;
        h.model_file_bytes = 4ULL << 30;
        h.model_n_layer = 32;
        h.model_n_head_kv = 8;
        h.model_head_dim_k = 128;
        h.model_head_dim_v = 128;
        h.cpu_cores = 10;
        h.has_apple_gpu_family7_plus = true;
        h.has_gpu_offload = true;
        const auto p = sandrune_mobile_autotune(h);
        check(p.fits_in_budget && p.kv_type_k == SANDRUNE_MOBILE_KV_Q8_0 && p.n_ctx == 8192 && p.n_threads == 4 && p.early_submit, "16GB tablet auto-fit");
    }

    /* 6. Tight RAM context downshift: 8192 overflows, 2048 fits cleanly. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 6ULL << 30;
        h.model_file_bytes = 3ULL << 30;
        h.model_n_layer = 32;
        h.model_n_head_kv = 8;
        h.model_head_dim_k = 128;
        h.model_head_dim_v = 128;
        h.cpu_cores = 6;
        const uint64_t q4_per_tok = sandrune_mobile_kv_bytes_for_mode(SANDRUNE_MOBILE_KV_Q4_0, 32ULL * 8ULL * 256ULL);
        h.effective_mem_limit_bytes = h.model_file_bytes + h.safety_headroom_bytes + 2048ULL * q4_per_tok;
        const auto p = sandrune_mobile_autotune(h);
        check(p.fits_in_budget && p.n_ctx == 2048 && p.kv_type_k == SANDRUNE_MOBILE_KV_Q4_0, "tight RAM context downshift");
    }

    /* 7. Thermal throttle drops CPU threads to 2. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 8ULL << 30;
        h.effective_mem_limit_bytes = 6ULL << 30;
        h.model_file_bytes = 1ULL << 30;
        h.cpu_cores = 8;
        h.thermal_state = 2;
        const auto p = sandrune_mobile_autotune(h);
        check(p.fits_in_budget && p.n_threads == 2, "thermal thread throttle");
    }

    /* 8. Recurrent/hybrid model disables reuse_history; SWA model sets swa_full=false. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 8ULL << 30;
        h.effective_mem_limit_bytes = 6ULL << 30;
        h.model_file_bytes = 1ULL << 30;
        h.model_n_swa = 4096;
        h.is_recurrent_or_hybrid = true;
        const auto p = sandrune_mobile_autotune(h);
        check(p.fits_in_budget && !p.reuse_history && !p.swa_full, "recurrent/hybrid + SWA guards");
    }

    /* 9. Explicit runtime overrides take precedence over auto defaults. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 16ULL << 30;
        h.effective_mem_limit_bytes = 12ULL << 30;
        h.model_file_bytes = 2ULL << 30;
        h.cpu_cores = 8;
        sandrune_mobile_tune_overrides_t o{};
        o.kv_mode = SANDRUNE_MOBILE_KV_F16;
        o.requested_ctx = 1024;
        o.requested_threads = 3;
        o.early_submit_mode = 1;
        o.reuse_history_mode = 0;
        const auto p = sandrune_mobile_autotune(h, o);
        check(p.fits_in_budget && p.kv_type_k == SANDRUNE_MOBILE_KV_F16 && p.n_ctx == 1024 && p.n_threads == 3 && p.early_submit && !p.reuse_history, "override precedence");
    }

    /* 10. Fail-closed OOM when even 512 ctx + headroom exceeds effective limit, plus summary formatting. */
    {
        sandrune_mobile_hw_probe_t h{};
        h.physical_mem_bytes = 4ULL << 30;
        h.effective_mem_limit_bytes = 1ULL << 30;
        h.model_file_bytes = 2ULL << 30;
        const auto p = sandrune_mobile_autotune(h);
        char summary[256];
        const int n = sandrune_mobile_format_plan_summary(p, summary, sizeof(summary));
        check(!p.fits_in_budget && n > 0 && std::strstr(summary, "kv=q4_0") != nullptr, "fail-closed OOM + summary");
    }

    std::cout << "10/10 mobile autotune cases passed\n";
    return 0;
}
