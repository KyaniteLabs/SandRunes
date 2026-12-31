#include "../tools/server/server-kv-head-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace server_kv_head_alloc;

static int g_checks = 0;
static int g_failed = 0;

static void check(bool cond, const char * msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

static bool approx_eq(double a, double b, double rel_tol = 1e-6, double abs_tol = 1e-6) {
    return std::fabs(a - b) <= std::max(abs_tol, rel_tol * std::max(std::fabs(a), std::fabs(b)));
}

static void test_streaming_stats_exact() {
    constexpr int32_t n_heads  = 2;
    constexpr int32_t head_dim = 64;
    constexpr int32_t n_tokens = 32;

    std::vector<std::vector<std::vector<float>>> k_data(
        n_heads, std::vector<std::vector<float>>(n_tokens, std::vector<float>(head_dim)));
    std::vector<std::vector<std::vector<float>>> v_data(
        n_heads, std::vector<std::vector<float>>(n_tokens, std::vector<float>(head_dim)));

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.25f, 1.5f);

    online_kv_stats_tracker tracker;
    CHECK(tracker.init(n_heads, head_dim));
    CHECK(tracker.is_initialized());
    CHECK(tracker.n_heads() == n_heads);
    CHECK(tracker.head_dim() == head_dim);

    for (int32_t h = 0; h < n_heads; ++h) {
        for (int32_t t = 0; t < n_tokens; ++t) {
            for (int32_t c = 0; c < head_dim; ++c) {
                float kv = dist(rng);
                float vv = dist(rng) * 0.5f;
                // Inject a massive-activation channel outlier in head 0 channel 7.
                if (h == 0 && c == 7) {
                    kv = 25.0f + static_cast<float>(t) * 0.25f;
                }
                // Inject a single transient spike in head 1 K token 19 channel 3.
                if (h == 1 && t == 19 && c == 3) {
                    kv = -30.0f;
                }
                k_data[h][t][c] = kv;
                v_data[h][t][c] = vv;
            }
            CHECK(tracker.update_kv(h, k_data[h][t].data(), v_data[h][t].data(), head_dim));
        }
        CHECK(tracker.update_attention_entropy(h, h == 0 ? 0.1 : 3.5));
    }

    const kv_prefill_stats stats = tracker.finalize();
    CHECK(!stats.has_non_finite);
    CHECK(stats.n_heads == n_heads);
    CHECK(stats.head_dim == head_dim);
    CHECK(stats.n_tokens == n_tokens);
    CHECK(stats.heads.size() == static_cast<size_t>(n_heads));

    // Compare streaming stats against exact two-pass batch computation.
    for (int32_t h = 0; h < n_heads; ++h) {
        auto verify_tensor = [&](const std::vector<std::vector<float>> & data,
                                 const head_tensor_stats & got) {
            double sum = 0.0;
            double sum_sq = 0.0;
            double absmax = 0.0;
            const double count = static_cast<double>(n_tokens * head_dim);
            for (int32_t t = 0; t < n_tokens; ++t) {
                for (int32_t c = 0; c < head_dim; ++c) {
                    const double x = static_cast<double>(data[t][c]);
                    sum += x;
                    sum_sq += x * x;
                    absmax = std::max(absmax, std::fabs(x));
                }
            }
            const double ref_mean = sum / count;
            double sum_var = 0.0;
            for (int32_t t = 0; t < n_tokens; ++t) {
                for (int32_t c = 0; c < head_dim; ++c) {
                    const double d = static_cast<double>(data[t][c]) - ref_mean;
                    sum_var += d * d;
                }
            }
            const double ref_var   = sum_var / count;
            const double ref_rms   = std::sqrt(sum_sq / count);
            const double ref_crest = absmax / ref_rms;

            // Exact max per-channel raw kurtosis.
            double ref_max_kurt = 0.0;
            for (int32_t c = 0; c < head_dim; ++c) {
                double cm = 0.0;
                for (int32_t t = 0; t < n_tokens; ++t) {
                    cm += static_cast<double>(data[t][c]);
                }
                cm /= static_cast<double>(n_tokens);
                double m2 = 0.0;
                double m4 = 0.0;
                for (int32_t t = 0; t < n_tokens; ++t) {
                    const double d = static_cast<double>(data[t][c]) - cm;
                    const double d2 = d * d;
                    m2 += d2;
                    m4 += d2 * d2;
                }
                if (m2 > 0.0) {
                    const double kurt = (static_cast<double>(n_tokens) * m4) / (m2 * m2);
                    ref_max_kurt = std::max(ref_max_kurt, kurt);
                }
            }

            CHECK(!got.has_non_finite);
            CHECK(got.n_tokens == n_tokens);
            CHECK(approx_eq(got.mean, ref_mean, 1e-6, 1e-6));
            CHECK(approx_eq(got.variance, ref_var, 1e-5, 1e-5));
            CHECK(approx_eq(got.rms, ref_rms, 1e-6, 1e-6));
            CHECK(approx_eq(got.absmax, absmax, 1e-6, 1e-6));
            CHECK(approx_eq(got.crest_factor, ref_crest, 1e-5, 1e-5));
            CHECK(approx_eq(got.kurtosis, ref_max_kurt, 1e-4, 1e-4));
        };

        verify_tensor(k_data[h], stats.heads[h].k);
        verify_tensor(v_data[h], stats.heads[h].v);
    }

    // Head 0 has low attention entropy -> high sensitivity (~0.909).
    // Head 1 has high attention entropy -> low sensitivity (~0.222).
    CHECK(stats.heads[0].has_sensitivity);
    CHECK(stats.heads[0].sensitivity > stats.heads[1].sensitivity);
    CHECK(approx_eq(stats.heads[0].sensitivity, 1.0 / 1.1, 1e-9, 1e-9));
    CHECK(approx_eq(stats.heads[1].sensitivity, 1.0 / 4.5, 1e-9, 1e-9));
}

static void test_outlier_protection_and_compression() {
    constexpr int32_t n_heads  = 8;
    constexpr int32_t head_dim = 128;
    constexpr int32_t n_tokens = 64;

    online_kv_stats_tracker tracker;
    CHECK(tracker.init(n_heads, head_dim));

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> smooth(-1.0f, 1.0f);

    std::vector<float> k_buf(head_dim);
    std::vector<float> v_buf(head_dim);
    for (int32_t h = 0; h < n_heads; ++h) {
        for (int32_t t = 0; t < n_tokens; ++t) {
            for (int32_t c = 0; c < head_dim; ++c) {
                k_buf[c] = smooth(rng);
                v_buf[c] = smooth(rng);
            }
            // Head 0: strong outlier channel in K and V.
            if (h == 0) {
                k_buf[0] = 20.0f;
                v_buf[1] = -20.0f;
            }
            // Head 1: moderate outlier in K only (asymmetric test).
            if (h == 1) {
                k_buf[2] = 6.5f;
            }
            CHECK(tracker.update_kv(h, k_buf.data(), v_buf.data(), head_dim));
        }
        // Head 2: marked high sensitivity via low attention entropy.
        if (h == 2) {
            CHECK(tracker.update_attention_entropy(h, 0.05));
        } else {
            CHECK(tracker.update_attention_entropy(h, 5.0));
        }
    }

    const kv_prefill_stats stats = tracker.finalize();
    head_kv_alloc_config cfg;
    cfg.n_heads            = n_heads;
    cfg.head_dim           = head_dim;
    cfg.budget_tokens      = 512;
    cfg.min_prefill_tokens = 16;

    const head_kv_alloc_result res = allocate_head_kv_dtypes(stats, cfg);
    std::string reason;
    CHECK(res.status == alloc_status::OK);
    CHECK(res.feasible);
    CHECK(verify_allocation_invariants(res, cfg, &stats, &reason));
    if (!reason.empty()) {
        std::fprintf(stderr, "invariant reason: %s\n", reason.c_str());
    }

    // Outlier head 0 stays F16.
    CHECK(res.allocations[0].k_dtype == kv_head_dtype::F16);
    CHECK(res.allocations[0].v_dtype == kv_head_dtype::F16);
    CHECK(res.allocations[0].k_critical && res.allocations[0].v_critical);

    // Head 1 K is at least Q8_0, while smooth V steps down to 4-bit.
    CHECK(dtype_rank(res.allocations[1].k_dtype) >= dtype_rank(kv_head_dtype::Q8_0));
    CHECK(dtype_rank(res.allocations[1].v_dtype) <= dtype_rank(kv_head_dtype::IQ4_NL));

    // High-sensitivity head 2 stays protected at F16.
    CHECK(res.allocations[2].k_dtype == kv_head_dtype::F16);
    CHECK(res.allocations[2].v_dtype == kv_head_dtype::F16);

    // Smooth heads (3..7) compress to Q4_0 / IQ4_NL.
    for (int32_t h = 3; h < n_heads; ++h) {
        CHECK(dtype_rank(res.allocations[h].k_dtype) <= dtype_rank(kv_head_dtype::IQ4_NL));
        CHECK(dtype_rank(res.allocations[h].v_dtype) <= dtype_rank(kv_head_dtype::IQ4_NL));
    }

    // Overall compression ratio sits firmly in meaningful savings range.
    CHECK(res.compression_ratio >= 1.5);
    CHECK(res.compression_ratio <= 4.0);

    // Budgeted allocation fits inside a tighter target (1.8x savings target).
    const uint64_t tight_target = (res.kv_bytes_baseline_f16 * 10ULL) / 18ULL;
    cfg.has_target_budget = true;
    cfg.target_kv_bytes   = tight_target;
    const head_kv_alloc_result bud_res = allocate_head_kv_dtypes(stats, cfg);
    CHECK(bud_res.status == alloc_status::OK);
    CHECK(bud_res.feasible);
    CHECK(bud_res.kv_bytes_allocated <= tight_target);
    CHECK(bud_res.compression_ratio >= 1.79);
    CHECK(verify_allocation_invariants(bud_res, cfg, &stats, &reason));

    // Symmetric mode keeps K and V equal per head.
    cfg.allow_asymmetric_kv = false;
    cfg.has_target_budget   = false;
    cfg.target_kv_bytes     = 0;
    const head_kv_alloc_result sym_res = allocate_head_kv_dtypes(stats, cfg);
    CHECK(sym_res.status == alloc_status::OK);
    CHECK(sym_res.allocations[1].k_dtype == sym_res.allocations[1].v_dtype);
    CHECK(dtype_rank(sym_res.allocations[1].v_dtype) >= dtype_rank(kv_head_dtype::Q8_0));
    CHECK(verify_allocation_invariants(sym_res, cfg, &stats, &reason));
}

static void test_fallbacks() {
    head_kv_alloc_config cfg;
    cfg.n_heads            = 4;
    cfg.head_dim           = 64;
    cfg.min_prefill_tokens = 16;
    cfg.default_dtype      = kv_head_dtype::F16;

    // 1. Empty stats -> FALLBACK_EMPTY_STATS with F16.
    kv_prefill_stats empty_stats;
    const head_kv_alloc_result r_empty = allocate_head_kv_dtypes(empty_stats, cfg);
    CHECK(r_empty.status == alloc_status::FALLBACK_EMPTY_STATS);
    CHECK(r_empty.fallback_dtype == kv_head_dtype::F16);
    CHECK(r_empty.compression_ratio == 1.0);
    CHECK(verify_allocation_invariants(r_empty, cfg));

    // 2. Empty stats with Q8_0 default_dtype -> fallback uses Q8_0.
    cfg.default_dtype = kv_head_dtype::Q8_0;
    const head_kv_alloc_result r_q8 = allocate_head_kv_dtypes(empty_stats, cfg);
    CHECK(r_q8.status == alloc_status::FALLBACK_EMPTY_STATS);
    CHECK(r_q8.fallback_dtype == kv_head_dtype::Q8_0);
    CHECK(r_q8.compression_ratio > 1.8);
    CHECK(verify_allocation_invariants(r_q8, cfg));

    // 3. Insufficient tokens (n_tokens < min_prefill_tokens) -> FALLBACK_INSUFFICIENT_DATA.
    online_kv_stats_tracker tracker;
    CHECK(tracker.init(4, 64));
    std::vector<float> vec(64, 1.0f);
    for (int32_t h = 0; h < 4; ++h) {
        for (int32_t t = 0; t < 8; ++t) {
            CHECK(tracker.update_kv(h, vec.data(), vec.data(), 64));
        }
    }
    const kv_prefill_stats short_stats = tracker.finalize();
    CHECK(short_stats.n_tokens == 8);
    const head_kv_alloc_result r_short = allocate_head_kv_dtypes(short_stats, cfg);
    CHECK(r_short.status == alloc_status::FALLBACK_INSUFFICIENT_DATA);
    CHECK(verify_allocation_invariants(r_short, cfg));

    // 4. Unaligned head_dim (not divisible by 32) -> FALLBACK_UNALIGNED_HEAD_DIM with F16.
    cfg.head_dim = 48;
    online_kv_stats_tracker unaligned_tracker;
    CHECK(unaligned_tracker.init(4, 48));
    std::vector<float> vec48(48, 0.5f);
    for (int32_t h = 0; h < 4; ++h) {
        for (int32_t t = 0; t < 20; ++t) {
            CHECK(unaligned_tracker.update_kv(h, vec48.data(), vec48.data(), 48));
        }
    }
    const kv_prefill_stats unaligned_stats = unaligned_tracker.finalize();
    const head_kv_alloc_result r_unaligned = allocate_head_kv_dtypes(unaligned_stats, cfg);
    CHECK(r_unaligned.status == alloc_status::FALLBACK_UNALIGNED_HEAD_DIM);
    CHECK(r_unaligned.fallback_dtype == kv_head_dtype::F16);
    CHECK(verify_allocation_invariants(r_unaligned, cfg));

    // 5. Fallback preserves sink-head critical_min_dtype floor when strict_critical_protection is true.
    head_kv_alloc_config sink_fb_cfg;
    sink_fb_cfg.n_heads                    = 4;
    sink_fb_cfg.head_dim                   = 64;
    sink_fb_cfg.min_prefill_tokens         = 8;
    sink_fb_cfg.default_dtype              = kv_head_dtype::Q4_0;
    sink_fb_cfg.critical_min_dtype         = kv_head_dtype::Q8_0;
    sink_fb_cfg.protect_first_n_heads      = 2;
    sink_fb_cfg.strict_critical_protection = true;

    online_kv_stats_tracker sink_fb_tracker;
    CHECK(sink_fb_tracker.init(4, 64));
    for (int32_t h = 0; h < 4; ++h) {
        for (int32_t t = 0; t < 4; ++t) {
            CHECK(sink_fb_tracker.update_kv(h, vec.data(), vec.data(), 64));
        }
    }
    const kv_prefill_stats sink_fb_stats = sink_fb_tracker.finalize();
    CHECK(sink_fb_stats.n_tokens == 4);
    const head_kv_alloc_result r_sink_fb = allocate_head_kv_dtypes(sink_fb_stats, sink_fb_cfg);
    CHECK(r_sink_fb.status == alloc_status::FALLBACK_INSUFFICIENT_DATA);
    CHECK(r_sink_fb.fallback_dtype == kv_head_dtype::Q4_0);
    for (int32_t h = 0; h < 2; ++h) {
        CHECK(r_sink_fb.allocations[h].k_dtype == kv_head_dtype::Q8_0);
        CHECK(r_sink_fb.allocations[h].v_dtype == kv_head_dtype::Q8_0);
        CHECK(r_sink_fb.allocations[h].k_critical);
        CHECK(r_sink_fb.allocations[h].v_critical);
    }
    for (int32_t h = 2; h < 4; ++h) {
        CHECK(r_sink_fb.allocations[h].k_dtype == kv_head_dtype::Q4_0);
        CHECK(r_sink_fb.allocations[h].v_dtype == kv_head_dtype::Q4_0);
        CHECK(!r_sink_fb.allocations[h].k_critical);
        CHECK(!r_sink_fb.allocations[h].v_critical);
    }
    uint64_t expected_q8_bytes = 0;
    uint64_t expected_q4_bytes = 0;
    CHECK(checked_head_bytes(kv_head_dtype::Q8_0, 64, 4, expected_q8_bytes));
    CHECK(checked_head_bytes(kv_head_dtype::Q4_0, 64, 4, expected_q4_bytes));
    CHECK(r_sink_fb.kv_bytes_allocated == 4ULL * expected_q8_bytes + 4ULL * expected_q4_bytes);
    CHECK(verify_allocation_invariants(r_sink_fb, sink_fb_cfg));

    // Verifier must reject tampering a fallback sink head down to Q4_0.
    head_kv_alloc_result tampered = r_sink_fb;
    tampered.allocations[0].k_dtype = kv_head_dtype::Q4_0;
    tampered.allocations[0].v_dtype = kv_head_dtype::Q4_0;
    tampered.kv_bytes_allocated = 2ULL * expected_q8_bytes + 6ULL * expected_q4_bytes;
    tampered.compression_ratio = static_cast<double>(tampered.kv_bytes_baseline_f16) /
                                 static_cast<double>(tampered.kv_bytes_allocated);
    std::string tamper_reason;
    CHECK(!verify_allocation_invariants(tampered, sink_fb_cfg, nullptr, &tamper_reason));
    CHECK(!tamper_reason.empty());

    // Verifier must also reject clearing critical flags on a fallback sink head.
    head_kv_alloc_result tampered_flag = r_sink_fb;
    tampered_flag.allocations[1].k_critical = false;
    tamper_reason.clear();
    CHECK(!verify_allocation_invariants(tampered_flag, sink_fb_cfg, nullptr, &tamper_reason));
    CHECK(!tamper_reason.empty());
}

static void test_guards_and_infeasible_budget() {
    // Signed budget helper rejects negative values.
    uint64_t parsed = 0;
    CHECK(!parse_target_kv_bytes_i64(-1, parsed));
    CHECK(!parse_target_kv_bytes_i64(std::numeric_limits<int64_t>::min(), parsed));
    CHECK(parse_target_kv_bytes_i64(0, parsed) && parsed == 0ULL);
    CHECK(parse_target_kv_bytes_i64(std::numeric_limits<int64_t>::max(), parsed));

    // Float narrowing guard catches NaN/Inf/overflow.
    float f_out = 0.0f;
    CHECK(!safe_double_to_float(std::numeric_limits<double>::quiet_NaN(), f_out));
    CHECK(!safe_double_to_float(std::numeric_limits<double>::infinity(), f_out));
    CHECK(!safe_double_to_float(1e300, f_out));
    CHECK(safe_double_to_float(42.5, f_out) && f_out == 42.5f);

    // uint64_t overflow guards in checked_head_bytes.
    uint64_t bytes = 0;
    CHECK(!checked_head_bytes(kv_head_dtype::F16, 0, 100, bytes));
    CHECK(!checked_head_bytes(kv_head_dtype::F16, -64, 100, bytes));
    CHECK(!checked_head_bytes(kv_head_dtype::F16, 64, 0, bytes));
    CHECK(!checked_head_bytes(kv_head_dtype::F16, 64, -1, bytes));
    CHECK(!checked_head_bytes(kv_head_dtype::F16, 128, std::numeric_limits<int64_t>::max(), bytes));
    CHECK(!checked_head_bytes(kv_head_dtype::Q8_0, 48, 16, bytes));
    CHECK(checked_head_bytes(kv_head_dtype::F16, 128, 10, bytes) && bytes == 2560ULL);
    CHECK(checked_head_bytes(kv_head_dtype::Q8_0, 128, 10, bytes) && bytes == 1360ULL);
    CHECK(checked_head_bytes(kv_head_dtype::Q4_0, 128, 10, bytes) && bytes == 720ULL);
    CHECK(checked_head_bytes(kv_head_dtype::IQ4_NL, 128, 10, bytes) && bytes == 720ULL);

    // Invalid configs fail closed with ERROR_INVALID_INPUT.
    kv_prefill_stats empty_stats;
    head_kv_alloc_config bad_cfg;
    bad_cfg.n_heads  = 0;
    bad_cfg.head_dim = 64;
    CHECK(allocate_head_kv_dtypes(empty_stats, bad_cfg).status == alloc_status::ERROR_INVALID_INPUT);

    bad_cfg.n_heads  = 4;
    bad_cfg.head_dim = -32;
    CHECK(allocate_head_kv_dtypes(empty_stats, bad_cfg).status == alloc_status::ERROR_INVALID_INPUT);

    bad_cfg.head_dim          = 64;
    bad_cfg.high_crest_thresh = std::numeric_limits<double>::quiet_NaN();
    CHECK(allocate_head_kv_dtypes(empty_stats, bad_cfg).status == alloc_status::ERROR_INVALID_INPUT);

    bad_cfg.high_crest_thresh = std::numeric_limits<double>::infinity();
    CHECK(allocate_head_kv_dtypes(empty_stats, bad_cfg).status == alloc_status::ERROR_INVALID_INPUT);

    bad_cfg.high_crest_thresh = 2.0;
    bad_cfg.mid_crest_thresh  = 5.0; // inverted thresholds
    CHECK(allocate_head_kv_dtypes(empty_stats, bad_cfg).status == alloc_status::ERROR_INVALID_INPUT);

    bad_cfg = head_kv_alloc_config{};
    bad_cfg.n_heads            = 4;
    bad_cfg.head_dim           = 64;
    bad_cfg.min_prefill_tokens = 0;
    CHECK(allocate_head_kv_dtypes(empty_stats, bad_cfg).status == alloc_status::ERROR_INVALID_INPUT);

    // Build valid stats where all heads are high-outlier critical heads.
    online_kv_stats_tracker tracker;
    CHECK(tracker.init(4, 64));
    std::vector<float> outlier(64, 0.5f);
    outlier[0] = 30.0f;
    for (int32_t h = 0; h < 4; ++h) {
        for (int32_t t = 0; t < 16; ++t) {
            CHECK(tracker.update_kv(h, outlier.data(), outlier.data(), 64));
        }
    }
    const kv_prefill_stats crit_stats = tracker.finalize();

    // Impossible budget (1 byte) and tight budget below protected floor -> INFEASIBLE_BUDGET.
    head_kv_alloc_config cfg;
    cfg.n_heads                    = 4;
    cfg.head_dim                   = 64;
    cfg.budget_tokens              = 128;
    cfg.min_prefill_tokens         = 8;
    cfg.critical_min_dtype         = kv_head_dtype::Q8_0;
    cfg.strict_critical_protection = true;
    cfg.has_target_budget          = true;
    cfg.target_kv_bytes            = 1ULL;

    const head_kv_alloc_result r_inf = allocate_head_kv_dtypes(crit_stats, cfg);
    CHECK(r_inf.status == alloc_status::INFEASIBLE_BUDGET);
    CHECK(!r_inf.feasible);
    CHECK(verify_allocation_invariants(r_inf, cfg, &crit_stats));
    // Critical heads must NOT be silently dropped below Q8_0.
    for (int32_t h = 0; h < 4; ++h) {
        CHECK(dtype_rank(r_inf.allocations[h].k_dtype) >= dtype_rank(kv_head_dtype::Q8_0));
        CHECK(dtype_rank(r_inf.allocations[h].v_dtype) >= dtype_rank(kv_head_dtype::Q8_0));
    }

    // Explicit zero budget (has_target_budget = true, target_kv_bytes = 0) -> INFEASIBLE_BUDGET.
    cfg.target_kv_bytes = 0ULL;
    const head_kv_alloc_result r_zero = allocate_head_kv_dtypes(crit_stats, cfg);
    CHECK(r_zero.status == alloc_status::INFEASIBLE_BUDGET);
    CHECK(!r_zero.feasible);
    CHECK(verify_allocation_invariants(r_zero, cfg, &crit_stats));

    // Overflowing budget_tokens = INT64_MAX -> ERROR_OVERFLOW.
    cfg.has_target_budget = false;
    cfg.budget_tokens     = std::numeric_limits<int64_t>::max();
    const head_kv_alloc_result r_ovf = allocate_head_kv_dtypes(crit_stats, cfg);
    CHECK(r_ovf.status == alloc_status::ERROR_OVERFLOW);
    CHECK(!r_ovf.feasible);
    CHECK(verify_allocation_invariants(r_ovf, cfg, &crit_stats));

    // Mismatched head counts -> ERROR_INVALID_INPUT.
    cfg.budget_tokens = 128;
    cfg.n_heads       = 8;
    CHECK(allocate_head_kv_dtypes(crit_stats, cfg).status == alloc_status::ERROR_INVALID_INPUT);

    // Non-finite input vector during tracking -> flagged and fallback safely.
    online_kv_stats_tracker nan_tracker;
    CHECK(nan_tracker.init(4, 64));
    std::vector<float> bad_vec(64, 1.0f);
    bad_vec[5] = std::numeric_limits<float>::quiet_NaN();
    for (int32_t h = 0; h < 4; ++h) {
        for (int32_t t = 0; t < 16; ++t) {
            const float * v = (h == 2 && t == 7) ? bad_vec.data() : outlier.data();
            const bool ok = nan_tracker.update_kv(h, v, outlier.data(), 64);
            // Sticky has_non_finite rejects subsequent updates on head 2 as well.
            CHECK(ok == !(h == 2 && t >= 7));
        }
    }
    const kv_prefill_stats nan_stats = nan_tracker.finalize();
    CHECK(nan_stats.has_non_finite);
    cfg.n_heads = 4;
    const head_kv_alloc_result r_nan = allocate_head_kv_dtypes(nan_stats, cfg);
    CHECK(r_nan.status == alloc_status::FALLBACK_NON_FINITE_STATS);
    CHECK(verify_allocation_invariants(r_nan, cfg));

    // Extreme finite float values stay exact and finite in double accumulators.
    online_kv_stats_tracker huge_tracker;
    CHECK(huge_tracker.init(1, 32));
    const float half_fmax = std::numeric_limits<float>::max() * 0.5f;
    std::vector<float> huge_vec(32, half_fmax);
    CHECK(huge_tracker.update_kv(0, huge_vec.data(), huge_vec.data(), 32));
    for (int i = 0; i < 32; ++i) {
        huge_vec[i] = -half_fmax;
    }
    CHECK(huge_tracker.update_kv(0, huge_vec.data(), huge_vec.data(), 32));
    const kv_prefill_stats huge_stats = huge_tracker.finalize();
    CHECK(!huge_stats.has_non_finite);
    CHECK(approx_eq(huge_stats.heads[0].k.absmax, static_cast<double>(half_fmax), 1e-6, 1e-6));
    CHECK(approx_eq(huge_stats.heads[0].k.crest_factor, 1.0, 1e-6, 1e-6));
    CHECK(approx_eq(huge_stats.heads[0].k.kurtosis, 1.0, 1e-6, 1e-6));

    // Crafted non-finite / negative stats trigger safe fallback.
    kv_prefill_stats crafted = crit_stats;
    crafted.heads[1].k.crest_factor = std::numeric_limits<double>::infinity();
    CHECK(allocate_head_kv_dtypes(crafted, cfg).status == alloc_status::FALLBACK_NON_FINITE_STATS);

    crafted = crit_stats;
    crafted.heads[1].v.rms = -1.0;
    CHECK(allocate_head_kv_dtypes(crafted, cfg).status == alloc_status::FALLBACK_NON_FINITE_STATS);

    crafted = crit_stats;
    crafted.heads[1].has_sensitivity = true;
    crafted.heads[1].sensitivity     = std::numeric_limits<double>::quiet_NaN();
    CHECK(allocate_head_kv_dtypes(crafted, cfg).status == alloc_status::FALLBACK_NON_FINITE_STATS);

    crafted = crit_stats;
    crafted.heads[1].has_attn_entropy = true;
    crafted.heads[1].attn_entropy     = -0.5;
    CHECK(allocate_head_kv_dtypes(crafted, cfg).status == alloc_status::FALLBACK_NON_FINITE_STATS);

    // Mismatched per-head token counts and head_idx fail closed with ERROR_INVALID_INPUT.
    crafted = crit_stats;
    crafted.heads[0].v.n_tokens = 1;
    CHECK(allocate_head_kv_dtypes(crafted, cfg).status == alloc_status::ERROR_INVALID_INPUT);

    crafted = crit_stats;
    crafted.heads[2].head_idx = 99;
    CHECK(allocate_head_kv_dtypes(crafted, cfg).status == alloc_status::ERROR_INVALID_INPUT);

    crafted = crit_stats;
    crafted.head_dim = 128;
    CHECK(allocate_head_kv_dtypes(crafted, cfg).status == alloc_status::ERROR_INVALID_INPUT);

    // strict_critical_protection with critical_min_dtype == F16 prevents even F16 -> Q8_0 downgrade.
    cfg.critical_min_dtype         = kv_head_dtype::F16;
    cfg.strict_critical_protection = true;
    cfg.has_target_budget          = true;
    cfg.target_kv_bytes            = 1ULL;
    const head_kv_alloc_result r_f16_floor = allocate_head_kv_dtypes(crit_stats, cfg);
    CHECK(r_f16_floor.status == alloc_status::INFEASIBLE_BUDGET);
    CHECK(!r_f16_floor.feasible);
    CHECK(verify_allocation_invariants(r_f16_floor, cfg, &crit_stats));
    for (int32_t h = 0; h < 4; ++h) {
        CHECK(r_f16_floor.allocations[h].k_dtype == kv_head_dtype::F16);
        CHECK(r_f16_floor.allocations[h].v_dtype == kv_head_dtype::F16);
    }

    // protect_first_n_heads protects a smooth sink head at critical_min_dtype.
    online_kv_stats_tracker sink_tracker;
    CHECK(sink_tracker.init(4, 64));
    std::vector<float> flat(64, 1.0f);
    for (int32_t h = 0; h < 4; ++h) {
        for (int32_t t = 0; t < 16; ++t) {
            CHECK(sink_tracker.update_kv(h, flat.data(), flat.data(), 64));
        }
    }
    const kv_prefill_stats sink_stats = sink_tracker.finalize();
    head_kv_alloc_config sink_cfg;
    sink_cfg.n_heads               = 4;
    sink_cfg.head_dim              = 64;
    sink_cfg.protect_first_n_heads = 1;
    sink_cfg.critical_min_dtype    = kv_head_dtype::F16;
    const head_kv_alloc_result r_sink = allocate_head_kv_dtypes(sink_stats, sink_cfg);
    CHECK(r_sink.status == alloc_status::OK);
    CHECK(r_sink.allocations[0].k_dtype == kv_head_dtype::F16);
    CHECK(r_sink.allocations[0].v_dtype == kv_head_dtype::F16);
    CHECK(r_sink.allocations[1].k_dtype == kv_head_dtype::Q4_0);
    CHECK(r_sink.allocations[1].v_dtype == kv_head_dtype::Q4_0);
    CHECK(verify_allocation_invariants(r_sink, sink_cfg, &sink_stats));

    // Invalid tracker init calls fail closed (including > k_max_tracker_elems).
    online_kv_stats_tracker bad_tracker;
    CHECK(!bad_tracker.init(0, 64));
    CHECK(!bad_tracker.init(4, 0));
    CHECK(!bad_tracker.init(-1, 64));
    CHECK(!bad_tracker.init(std::numeric_limits<int32_t>::max(), 64));
    CHECK(!bad_tracker.init(50000, 64)); // 3.2M elems > 3.0M cap
}

static void test_fuzz_1500_cases() {
    std::mt19937_64 rng(0xC0FFEE2026ULL);
    std::uniform_int_distribution<int32_t> heads_dist(1, 16);
    static const int32_t k_dims[] = {32, 48, 64, 96, 128};
    std::uniform_int_distribution<size_t> dim_idx_dist(0, 4);
    std::uniform_int_distribution<int64_t> tok_dist(0, 32);
    std::uniform_int_distribution<int32_t> min_tok_dist(1, 20);
    std::uniform_int_distribution<int64_t> bud_tok_dist(0, 4096);
    std::uniform_int_distribution<int> dtype_dist(0, 3);
    std::uniform_int_distribution<int> bool_dist(0, 1);
    std::uniform_real_distribution<double> val_dist(-2.0, 2.0);
    std::uniform_real_distribution<double> outlier_dist(0.0, 1.0);
    std::uniform_real_distribution<double> entropy_dist(0.0, 6.0);
    std::uniform_real_distribution<double> budget_frac_dist(0.1, 1.2);

    int ok_count = 0;
    int infeasible_count = 0;
    int fallback_count = 0;

    for (int iter = 0; iter < 1500; ++iter) {
        const int32_t n_heads  = heads_dist(rng);
        const int32_t head_dim = k_dims[dim_idx_dist(rng)];
        const int64_t n_tokens = tok_dist(rng);

        online_kv_stats_tracker tracker;
        CHECK(tracker.init(n_heads, head_dim));

        std::vector<float> k_vec(static_cast<size_t>(head_dim));
        std::vector<float> v_vec(static_cast<size_t>(head_dim));

        for (int32_t h = 0; h < n_heads; ++h) {
            const bool is_outlier_head = outlier_dist(rng) < 0.25;
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int32_t c = 0; c < head_dim; ++c) {
                    k_vec[c] = static_cast<float>(val_dist(rng));
                    v_vec[c] = static_cast<float>(val_dist(rng));
                }
                if (is_outlier_head && outlier_dist(rng) < 0.5) {
                    k_vec[0] = static_cast<float>(val_dist(rng) * 18.0);
                }
                CHECK(tracker.update_kv(h, k_vec.data(), v_vec.data(), head_dim));
            }
            if (bool_dist(rng)) {
                CHECK(tracker.update_attention_entropy(h, entropy_dist(rng)));
            }
        }

        const kv_prefill_stats stats = tracker.finalize();

        head_kv_alloc_config cfg;
        cfg.n_heads                    = n_heads;
        cfg.head_dim                   = head_dim;
        cfg.budget_tokens              = bud_tok_dist(rng);
        cfg.min_prefill_tokens         = min_tok_dist(rng);
        cfg.default_dtype              = static_cast<kv_head_dtype>(dtype_dist(rng));
        cfg.critical_min_dtype         = (bool_dist(rng) ? kv_head_dtype::F16 : kv_head_dtype::Q8_0);
        cfg.protect_first_n_heads      = bool_dist(rng) ? std::min(n_heads, 1) : 0;
        cfg.allow_asymmetric_kv        = bool_dist(rng) != 0;
        cfg.strict_critical_protection = bool_dist(rng) != 0;

        if (bool_dist(rng)) {
            const int64_t eff_tok = cfg.budget_tokens > 0
                ? cfg.budget_tokens
                : (stats.n_tokens > 0 ? stats.n_tokens : 1);
            uint64_t per_tensor_f16 = 0;
            CHECK(checked_head_bytes(kv_head_dtype::F16, head_dim, eff_tok, per_tensor_f16));
            const uint64_t total_f16 = per_tensor_f16 * static_cast<uint64_t>(n_heads) * 2ULL;
            cfg.has_target_budget = true;
            cfg.target_kv_bytes   = static_cast<uint64_t>(
                static_cast<double>(total_f16) * budget_frac_dist(rng));
        }

        const head_kv_alloc_result res = allocate_head_kv_dtypes(stats, cfg);
        std::string reason;
        const bool valid = verify_allocation_invariants(res, cfg, &stats, &reason);
        CHECK(valid);
        if (!valid) {
            std::fprintf(stderr, "fuzz iter %d failed invariant: %s (status=%s)\n",
                         iter, reason.c_str(), status_name(res.status));
            break;
        }

        if (res.status == alloc_status::OK) {
            ++ok_count;
        } else if (res.status == alloc_status::INFEASIBLE_BUDGET) {
            ++infeasible_count;
        } else if (is_fallback_status(res.status)) {
            ++fallback_count;
        }
    }

    CHECK(ok_count > 0);
    CHECK(infeasible_count > 0);
    CHECK(fallback_count > 0);
    std::printf("fuzz summary: 1500 cases (ok=%d, infeasible=%d, fallback=%d)\n",
                ok_count, infeasible_count, fallback_count);
}

int main() {
    test_streaming_stats_exact();
    test_outlier_protection_and_compression();
    test_fallbacks();
    test_guards_and_infeasible_budget();
    test_fuzz_1500_cases();

    if (g_failed == 0) {
        std::printf("ALL %d CHECKS PASSED\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "%d / %d CHECKS FAILED\n", g_failed, g_checks);
    return 1;
}
