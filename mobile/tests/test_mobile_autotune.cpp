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

static sandrune_mobile_hw_probe_t make_probe(
    double phys_gib, double eff_gib, double model_gib,
    uint32_t layers, uint32_t kv_heads, uint32_t cores,
    bool apple7 = false, bool gpu = false, uint32_t ctx_train = 0,
    uint32_t thermal = 0, uint32_t swa = 0, bool recurrent = false) {
    sandrune_mobile_hw_probe_t h{};
    h.physical_mem_bytes = uint64_t(phys_gib * double(1ULL << 30));
    h.effective_mem_limit_bytes = uint64_t(eff_gib * double(1ULL << 30));
    h.model_file_bytes = uint64_t(model_gib * double(1ULL << 30));
    h.model_n_layer = layers;
    h.model_n_head_kv = kv_heads;
    h.model_head_dim_k = 128;
    h.model_head_dim_v = 128;
    h.cpu_cores = cores;
    h.has_apple_gpu_family7_plus = apple7;
    h.has_gpu_offload = gpu;
    h.model_n_ctx_train = ctx_train;
    h.thermal_state = thermal;
    h.model_n_swa = swa;
    h.is_recurrent_or_hybrid = recurrent;
    return h;
}

int main() {
    struct Case {
        const char * label;
        sandrune_mobile_hw_probe_t probe;
        sandrune_mobile_tune_overrides_t ov;
        bool expect_fit;
        int32_t expect_kv;
        uint32_t expect_ctx;
        uint32_t expect_threads; // 0 = skip check
        bool check_early;
        bool expect_early;
        bool check_reuse;
        bool expect_reuse;
        bool check_swa_false;
        uint64_t min_spare;
    };

    auto tight = make_probe(6, 0, 3, 32, 8, 6);
    const uint64_t q4_per_tok = sandrune_mobile_kv_bytes_for_mode(SANDRUNE_MOBILE_KV_Q4_0, 32ULL * 8ULL * 256ULL);
    tight.effective_mem_limit_bytes = tight.model_file_bytes + tight.safety_headroom_bytes + 2048ULL * q4_per_tok;

    sandrune_mobile_tune_overrides_t ov{};
    ov.kv_mode = SANDRUNE_MOBILE_KV_F16;
    ov.requested_ctx = 1024;
    ov.requested_threads = 3;
    ov.early_submit_mode = 1;
    ov.reuse_history_mode = 0;

    const Case cases[] = {
        {"4GB phone auto-fit", make_probe(4, 3, 1, 28, 4, 6, false, false, 8192), {}, true, SANDRUNE_MOBILE_KV_Q4_0, 8192, 0, false, false, false, false, false, 0},
        {"6GB iPhone capability early_submit", make_probe(6, 4, 1800.0 / 1024.0, 32, 8, 6, true, true), {}, true, SANDRUNE_MOBILE_KV_Q4_0, 0, 0, true, true, false, false, false, 0},
        {"8GB iPad M2 MiniCPM5-15B", make_probe(8, 5.33, 3.52, 40, 2, 8, true, true), {}, true, SANDRUNE_MOBILE_KV_Q4_0, 8192, 0, true, true, false, false, false, 1ULL << 30},
        {"12GB Android Q8_0 auto-step", make_probe(12, 9, 2500.0 / 1024.0, 32, 8, 8, false, true), {}, true, SANDRUNE_MOBILE_KV_Q8_0, 8192, 0, true, false, false, false, false, 0},
        {"16GB tablet auto-fit", make_probe(16, 12, 4, 32, 8, 10, true, true), {}, true, SANDRUNE_MOBILE_KV_Q8_0, 8192, 4, true, true, false, false, false, 0},
        {"tight RAM context downshift", tight, {}, true, SANDRUNE_MOBILE_KV_Q4_0, 2048, 0, false, false, false, false, false, 0},
        {"thermal thread throttle", make_probe(8, 6, 1, 0, 0, 8, false, false, 0, 2), {}, true, -1, 0, 2, false, false, false, false, false, 0},
        {"recurrent/hybrid + SWA guards", make_probe(8, 6, 1, 0, 0, 0, false, false, 0, 0, 4096, true), {}, true, -1, 0, 0, false, false, true, true, true, 0},
        {"override precedence", make_probe(16, 12, 2, 0, 0, 8), ov, true, SANDRUNE_MOBILE_KV_F16, 1024, 3, true, true, true, false, false, 0},
        {"fail-closed OOM + summary", make_probe(4, 1, 2, 0, 0, 0), {}, false, -1, 0, 0, false, false, false, false, false, 0},
    };

    for (const auto & c : cases) {
        const auto p = sandrune_mobile_autotune(c.probe, c.ov);
        bool ok = (p.fits_in_budget == c.expect_fit);
        if (c.expect_kv >= 0) ok = ok && p.kv_type_k == c.expect_kv;
        if (c.expect_ctx > 0) ok = ok && p.n_ctx == c.expect_ctx;
        if (c.expect_threads > 0) ok = ok && p.n_threads == c.expect_threads;
        if (c.check_early) ok = ok && p.early_submit == c.expect_early;
        if (c.check_reuse) ok = ok && p.reuse_history == c.expect_reuse;
        if (c.check_swa_false) ok = ok && !p.swa_full;
        if (c.min_spare > 0) ok = ok && (c.probe.effective_mem_limit_bytes - p.estimated_total_bytes > c.min_spare);
        if (!c.expect_fit) {
            char summary[256];
            ok = ok && sandrune_mobile_format_plan_summary(p, summary, sizeof(summary)) > 0 && std::strstr(summary, "kv=q4_0") != nullptr;
        }
        check(ok, c.label);
    }

    auto falcon_hyb = make_probe(6, 4.25, 3.0, 44, 8, 8, false, true, 8192, 0, 0, true);
    auto falcon_dns = make_probe(6, 4.25, 3.0, 44, 8, 8, false, true, 8192, 0, 0, false);
    const auto falcon_h = sandrune_mobile_autotune(falcon_hyb);
    const auto falcon_d = sandrune_mobile_autotune(falcon_dns);
    falcon_hyb.has_exact_kv_elems = true;
    falcon_hyb.model_kv_elems_per_tok = 44ULL * 8ULL * 256ULL;
    const auto falcon_exact = sandrune_mobile_autotune(falcon_hyb);
    check(falcon_h.kv_bytes_per_token == falcon_d.kv_bytes_per_token &&
          falcon_exact.kv_bytes_per_token == falcon_d.kv_bytes_per_token,
          "Falcon-H1 full-layer hybrid no underestimation");

    auto hybrid52_probe = make_probe(6, 4.25, 3.5, 52, 8, 8, false, true, 8192, 0, 0, true);
    hybrid52_probe.has_exact_kv_elems = true;
    hybrid52_probe.model_kv_elems_per_tok = 18ULL * 8ULL * 256ULL;
    const auto dense52_probe  = make_probe(6, 4.25, 3.5, 52, 8, 8, false, true, 8192, 0, 0, false);
    const auto hybrid52 = sandrune_mobile_autotune(hybrid52_probe);
    const auto dense52  = sandrune_mobile_autotune(dense52_probe);
    check(hybrid52.kv_bytes_per_token * 2ULL < dense52.kv_bytes_per_token &&
          hybrid52.fits_in_budget && hybrid52.n_ctx == 8192 && dense52.n_ctx < 8192,
          "Dory2/Qwen3.5 exact sparse hybrid 52L");

    auto recr_probe = make_probe(6, 4.25, 3.0, 48, 0, 8, false, true, 8192, 0, 0, true);
    recr_probe.has_exact_kv_elems = true;
    recr_probe.model_kv_elems_per_tok = 0ULL;
    const auto recr = sandrune_mobile_autotune(recr_probe);
    check(recr.kv_bytes_per_token == 0ULL && recr.estimated_kv_bytes == 0ULL && recr.fits_in_budget,
          "pure recurrent exact zero KV");

    auto swa_probe = make_probe(12, 6.0, 3.0, 35, 8, 8, false, true, 8192, 0, 512, false);
    swa_probe.has_exact_kv_elems = true;
    swa_probe.model_kv_elems_per_tok = 35ULL * 8ULL * 256ULL;
    swa_probe.model_kv_elems_per_tok_swa = 30ULL * 8ULL * 256ULL;
    auto swa_unbounded_probe = swa_probe;
    swa_unbounded_probe.model_kv_elems_per_tok_swa = 0ULL;
    const auto swa_bounded = sandrune_mobile_autotune(swa_probe);
    const auto swa_unbounded = sandrune_mobile_autotune(swa_unbounded_probe);
    check(swa_bounded.fits_in_budget && swa_bounded.n_ctx == 8192 &&
          swa_bounded.estimated_kv_bytes * 3ULL < swa_unbounded.estimated_kv_bytes,
          "Gemma4/LFM3 SWA bounded KV");

    std::cout << "14/14 mobile autotune cases passed\n";
    return 0;
}
