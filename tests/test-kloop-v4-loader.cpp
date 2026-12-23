// Standalone ASan/UBSan unit tests for SandRunes .kloop v4 loader & primitives
// (src/models/kloop_v2_loader.hpp).

#include "kloop_v2_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace kv = kyanite::kloop_v2;

static int g_passed = 0;
static int g_failed = 0;

static void check_true(bool cond, const char * expr, int line) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

static void check_near(double actual, double expected, double tol, const char * label, int line) {
    if (std::isfinite(actual) && std::fabs(actual - expected) <= tol) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL line %d: %s (actual=%.9g expected=%.9g tol=%.3g)\n",
                     line, label, actual, expected, tol);
    }
}

template <typename Fn>
static void check_throws(Fn && fn, const char * substr, const char * label, int line) {
    try {
        fn();
        ++g_failed;
        std::fprintf(stderr, "FAIL line %d: %s did not throw (expected '%s')\n",
                     line, label, substr ? substr : "");
    } catch (const std::exception & e) {
        const std::string msg = e.what();
        if (substr == nullptr || msg.find(substr) != std::string::npos) {
            ++g_passed;
        } else {
            ++g_failed;
            std::fprintf(stderr, "FAIL line %d: %s threw '%s' (expected '%s')\n",
                         line, label, msg.c_str(), substr);
        }
    }
}

#define CHECK(expr) check_true((expr), #expr, __LINE__)
#define CHECK_NEAR(a, b, tol) check_near((a), (b), (tol), #a " ~= " #b, __LINE__)
#define CHECK_THROWS(expr, substr) check_throws([&]() { (void)(expr); }, (substr), #expr, __LINE__)

static void push_bytes(std::vector<uint8_t> & out, const void * data, size_t n) {
    const auto * p = static_cast<const uint8_t *>(data);
    out.insert(out.end(), p, p + n);
}

static void push_u32(std::vector<uint8_t> & out, uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    push_bytes(out, b, 4u);
}

static void push_i32(std::vector<uint8_t> & out, int32_t v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    push_u32(out, u);
}

static void push_f32(std::vector<uint8_t> & out, float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    push_u32(out, u);
}

static void push_f32_vec(std::vector<uint8_t> & out, const std::vector<float> & v) {
    for (float x : v) {
        push_f32(out, x);
    }
}

struct TestSpec {
    uint32_t version           = 4u;
    uint32_t flags             = 0u;
    uint32_t hidden_size       = 4u;
    uint32_t core_start        = 1u;
    uint32_t core_end          = 3u;
    uint32_t mixer_rank        = 2u;
    uint32_t max_passes        = 4u;
    uint32_t num_moe_layers    = 0u;
    uint32_t num_experts       = 0u;
    uint32_t router_delta_rank = 0u;
    uint32_t depth_scale_mode  = 1u;
    float    halt_threshold    = 0.5f;
    uint32_t reserved0         = 0u;
    uint32_t reserved1         = 0u;
    std::vector<int32_t> mixer_ids = { -1, 1 };
    bool     zero_adaln        = true;
    bool     zero_delta        = true;
    float    nan_adaln_gamma   = 0.0f; // set to NaN/Inf to inject
    float    nan_adaln_beta    = 0.0f;
    float    nan_delta_w       = 0.0f;
    float    delta_b_beta      = 0.0f;
    float    delta_gamma_step  = 0.0f;
};

static std::vector<uint8_t> build_klop(const TestSpec & s) {
    std::vector<uint8_t> buf;
    push_bytes(buf, "KLOP", 4u);
    push_u32(buf, s.version);
    push_u32(buf, s.flags);
    push_u32(buf, s.hidden_size);
    push_u32(buf, s.core_start);
    push_u32(buf, s.core_end);
    push_u32(buf, s.mixer_rank);
    push_u32(buf, static_cast<uint32_t>(s.mixer_ids.size()));
    push_u32(buf, s.max_passes);
    push_u32(buf, s.num_moe_layers);
    push_u32(buf, s.num_experts);
    push_u32(buf, s.router_delta_rank);
    push_u32(buf, s.depth_scale_mode);
    push_f32(buf, s.halt_threshold);
    push_u32(buf, s.reserved0);
    push_u32(buf, s.reserved1);

    const size_t D = s.hidden_size;
    const size_t R = s.mixer_rank;
    const size_t n_pass_slots = std::max<size_t>(1u, static_cast<size_t>(s.max_passes) - 1u);
    const bool has_pass_scales      = s.version >= 2u && (s.flags & kv::FLAG_HAS_PASS_SCALES) != 0u;
    const bool has_router_bias      = s.version >= 2u && (s.flags & kv::FLAG_HAS_ROUTER_BIAS) != 0u
                                      && s.num_moe_layers > 0u && s.num_experts > 0u;
    const bool has_router_lora      = has_router_bias && (s.flags & kv::FLAG_HAS_ROUTER_LORA) != 0u
                                      && s.router_delta_rank > 0u;
    const bool has_halting_head     = s.version >= 2u && (s.flags & kv::FLAG_HAS_HALTING_HEAD) != 0u;
    const bool has_sinusoidal_adaln = s.version >= 4u && (s.flags & kv::FLAG_HAS_SINUSOIDAL_ADALN) != 0u;
    const bool has_adaptive_delta   = s.version >= 4u && (s.flags & kv::FLAG_HAS_ADAPTIVE_DELTA) != 0u;

    for (size_t m = 0u; m < s.mixer_ids.size(); ++m) {
        push_i32(buf, s.mixer_ids[m]);
        push_f32(buf, 0.25f + 0.1f * static_cast<float>(m));
        push_f32_vec(buf, std::vector<float>(D, 1.0f));
        push_f32_vec(buf, std::vector<float>(D, 0.5f));
        push_f32_vec(buf, std::vector<float>(R * 2u * D, 0.05f));
        push_f32_vec(buf, std::vector<float>(D * R, -0.05f));
        push_f32_vec(buf, std::vector<float>(D, 0.1f));
        if (has_pass_scales) {
            std::vector<float> ps(n_pass_slots);
            for (size_t p = 0u; p < n_pass_slots; ++p) {
                ps[p] = 1.0f / static_cast<float>(p + 2u);
            }
            push_f32_vec(buf, ps);
        }
        if (has_sinusoidal_adaln) {
            const size_t adaln_n = D * kv::ADALN_EMBED_DIM;
            std::vector<float> ag(adaln_n, 0.0f);
            std::vector<float> ab(adaln_n, 0.0f);
            if (!s.zero_adaln) {
                for (size_t i = 0u; i < adaln_n; ++i) {
                    ag[i] = 0.01f * static_cast<float>(i + 1u);
                    ab[i] = -0.02f * static_cast<float>(i + 1u);
                }
            }
            if (!std::isfinite(s.nan_adaln_gamma) && !ag.empty()) {
                ag[0] = s.nan_adaln_gamma;
            }
            if (!std::isfinite(s.nan_adaln_beta) && !ab.empty()) {
                ab[ab.size() - 1u] = s.nan_adaln_beta;
            }
            push_f32_vec(buf, ag);
            push_f32_vec(buf, ab);
        }
        if (has_adaptive_delta) {
            std::vector<float> wb(D, s.zero_delta ? 0.0f : 0.2f);
            if (!std::isfinite(s.nan_delta_w) && !wb.empty()) {
                wb[0] = s.nan_delta_w;
            }
            push_f32_vec(buf, wb);
            push_f32(buf, s.delta_b_beta);
            push_f32(buf, s.delta_gamma_step);
        }
    }

    if (has_router_bias) {
        const size_t n_ml = s.num_moe_layers;
        const size_t n_ex = s.num_experts;
        const size_t rr   = s.router_delta_rank;
        for (size_t l = 0u; l < n_ml; ++l) {
            push_i32(buf, static_cast<int32_t>(s.core_start + l));
        }
        push_f32_vec(buf, std::vector<float>(n_pass_slots * n_ml * n_ex, 0.01f));
        if (has_router_lora) {
            push_f32_vec(buf, std::vector<float>(n_pass_slots * rr * D, 0.02f));
            push_f32_vec(buf, std::vector<float>(n_pass_slots * n_ml * n_ex * rr, -0.02f));
        }
    }

    if (has_halting_head) {
        push_f32_vec(buf, std::vector<float>(D, 1.0f));
        push_f32_vec(buf, std::vector<float>(D, 0.25f));
        push_f32(buf, -0.1f);
    }

    return buf;
}

static std::vector<uint8_t> build_legacy_kloop4(uint32_t D, uint32_t R, uint32_t core_start, uint32_t core_end, uint32_t rms_match) {
    std::vector<uint8_t> buf;
    const char magic[8] = { 'K', 'L', 'O', 'O', 'P', '4', '\0', '\0' };
    push_bytes(buf, magic, 8u);
    push_u32(buf, 4u);
    push_u32(buf, D);
    push_u32(buf, core_start);
    push_u32(buf, core_end);
    push_u32(buf, R);
    push_u32(buf, rms_match);
    push_u32(buf, 1u); // n_mixers
    push_u32(buf, 0u); // reserved

    push_i32(buf, static_cast<int32_t>(core_start));
    push_f32(buf, 0.5f);
    push_f32_vec(buf, std::vector<float>(D, 1.0f));
    push_f32_vec(buf, std::vector<float>(D, 1.0f));
    push_f32_vec(buf, std::vector<float>(R * 2u * D, 0.0f));
    push_f32_vec(buf, std::vector<float>(D * R, 0.0f));
    push_f32_vec(buf, std::vector<float>(D, 0.0f));
    return buf;
}

static void test_backward_compat() {
    constexpr int64_t D = 4;
    constexpr int n_phys = 4;

    // Legacy 40-byte KLOOP4
    {
        auto blob = build_legacy_kloop4(static_cast<uint32_t>(D), 2u, 1u, 3u, 1u);
        auto p = kv::parse_snapshot(blob, "legacy.kloop", D, n_phys, 1u, 4u, "test");
        CHECK(p.is_legacy_v4);
        CHECK(p.hdr.version == 4u);
        CHECK((p.hdr.flags & kv::FLAG_DELTA_RMS_MATCH) != 0u);
        CHECK(!p.has_pass_scales);
        CHECK(!p.has_sinusoidal_adaln);
        CHECK(!p.has_adaptive_delta);
        CHECK(!p.last_loop_kv_alias);
        CHECK(p.mixers.size() == 1u);
        CHECK_NEAR(p.mixers[0].tanh_ds, 0.5, 1e-6);
    }

    // KLOP v1
    {
        TestSpec s;
        s.version = 1u;
        s.flags   = kv::FLAG_DELTA_RMS_MATCH;
        auto blob = build_klop(s);
        auto p = kv::parse_snapshot(blob, "v1.kloop", D, n_phys, 1u, 4u, "test");
        CHECK(!p.is_legacy_v4);
        CHECK(p.hdr.version == 1u);
        CHECK(!p.has_pass_scales);
        CHECK(!p.has_sinusoidal_adaln);
        CHECK(!p.has_adaptive_delta);
        CHECK(!p.last_loop_kv_alias);
        CHECK(p.mixers.size() == 2u);
    }

    // KLOP v2 with all v2 flags
    {
        TestSpec s;
        s.version           = 2u;
        s.flags             = kv::FLAG_DELTA_RMS_MATCH | kv::FLAG_HAS_PASS_SCALES |
                              kv::FLAG_HAS_ROUTER_BIAS | kv::FLAG_HAS_ROUTER_LORA |
                              kv::FLAG_HAS_HALTING_HEAD;
        s.num_moe_layers    = 2u;
        s.num_experts       = 4u;
        s.router_delta_rank = 2u;
        auto blob = build_klop(s);
        auto p = kv::parse_snapshot(blob, "v2.kloop", D, n_phys, 1u, 4u, "test");
        CHECK(!p.is_legacy_v4);
        CHECK(p.hdr.version == 2u);
        CHECK(p.has_pass_scales);
        CHECK(p.has_router_bias);
        CHECK(p.has_router_lora);
        CHECK(p.has_halting_head);
        CHECK(!p.has_sinusoidal_adaln);
        CHECK(!p.has_adaptive_delta);
        CHECK(!p.last_loop_kv_alias);
        CHECK(p.mixers[0].pass_scales.size() == 3u);
    }
}

static void test_v4_flags_individual_and_combined() {
    constexpr int64_t D = 4;
    constexpr int n_phys = 4;

    // 1. FLAG_HAS_SINUSOIDAL_ADALN only
    {
        TestSpec s;
        s.version    = 4u;
        s.flags      = kv::FLAG_HAS_SINUSOIDAL_ADALN;
        s.zero_adaln = false;
        auto blob = build_klop(s);
        auto p = kv::parse_snapshot(blob, "v4_adaln.kloop", D, n_phys, 1u, 4u, "test");
        CHECK(!p.is_legacy_v4);
        CHECK(p.hdr.version == 4u);
        CHECK(p.has_sinusoidal_adaln);
        CHECK(!p.has_adaptive_delta);
        CHECK(!p.last_loop_kv_alias);
        CHECK(p.mixers[0].adaln_gamma.size() == static_cast<size_t>(D) * kv::ADALN_EMBED_DIM);
        CHECK(p.mixers[0].adaln_beta.size() == static_cast<size_t>(D) * kv::ADALN_EMBED_DIM);
        CHECK_NEAR(p.mixers[0].adaln_gamma[0], 0.01, 1e-6);
        CHECK_NEAR(p.mixers[0].adaln_beta[0], -0.02, 1e-6);
    }

    // 2. FLAG_HAS_ADAPTIVE_DELTA only
    {
        TestSpec s;
        s.version          = 4u;
        s.flags            = kv::FLAG_HAS_ADAPTIVE_DELTA;
        s.zero_delta       = false;
        s.delta_b_beta     = -0.25f;
        s.delta_gamma_step = 0.75f;
        auto blob = build_klop(s);
        auto p = kv::parse_snapshot(blob, "v4_delta.kloop", D, n_phys, 1u, 4u, "test");
        CHECK(!p.is_legacy_v4);
        CHECK(p.hdr.version == 4u);
        CHECK(!p.has_sinusoidal_adaln);
        CHECK(p.has_adaptive_delta);
        CHECK(!p.last_loop_kv_alias);
        CHECK(p.mixers[0].delta_w_beta.size() == static_cast<size_t>(D));
        CHECK_NEAR(p.mixers[0].delta_w_beta[0], 0.2, 1e-6);
        CHECK_NEAR(p.mixers[0].delta_b_beta, -0.25, 1e-6);
        CHECK_NEAR(p.mixers[0].delta_gamma_step, 0.75, 1e-6);
    }

    // 3. FLAG_LAST_LOOP_KV_ALIAS only
    {
        TestSpec s;
        s.version = 4u;
        s.flags   = kv::FLAG_LAST_LOOP_KV_ALIAS;
        auto blob = build_klop(s);
        auto p = kv::parse_snapshot(blob, "v4_kv.kloop", D, n_phys, 1u, 4u, "test");
        CHECK(!p.is_legacy_v4);
        CHECK(p.hdr.version == 4u);
        CHECK(!p.has_sinusoidal_adaln);
        CHECK(!p.has_adaptive_delta);
        CHECK(p.last_loop_kv_alias);
        CHECK(p.mixers[0].adaln_gamma.empty());
        CHECK(p.mixers[0].delta_w_beta.empty());
    }

    // 4. All v2 + v4 flags combined
    {
        TestSpec s;
        s.version           = 4u;
        s.flags             = kv::VALID_FLAGS_MASK;
        s.num_moe_layers    = 2u;
        s.num_experts       = 4u;
        s.router_delta_rank = 2u;
        s.zero_adaln        = true;
        s.zero_delta        = true;
        auto blob = build_klop(s);
        auto p = kv::parse_snapshot(blob, "v4_all.kloop", D, n_phys, 1u, 4u, "test");
        CHECK(!p.is_legacy_v4);
        CHECK(p.hdr.version == 4u);
        CHECK(p.has_pass_scales);
        CHECK(p.has_router_bias);
        CHECK(p.has_router_lora);
        CHECK(p.has_halting_head);
        CHECK(p.has_sinusoidal_adaln);
        CHECK(p.has_adaptive_delta);
        CHECK(p.last_loop_kv_alias);
        CHECK(p.mixers[0].adaln_gamma.size() == static_cast<size_t>(D) * kv::ADALN_EMBED_DIM);
        CHECK(p.mixers[0].delta_w_beta.size() == static_cast<size_t>(D));
    }
}

static void test_sinusoidal_adaln_math() {
    // Exact values at embed_dim = 4
    const auto e0 = kv::sinusoidal_progress_budget_embedding(0, 2, 4, 4u);
    CHECK(e0.size() == 4u);
    CHECK_NEAR(e0[0], std::sin(kv::KLOOP_PI * 0.5), 1e-6);  // progress = 1/2
    CHECK_NEAR(e0[1], std::cos(kv::KLOOP_PI * 0.5), 1e-6);
    CHECK_NEAR(e0[2], std::sin(kv::KLOOP_PI * 0.5), 1e-6);  // budget = 2/4
    CHECK_NEAR(e0[3], std::cos(kv::KLOOP_PI * 0.5), 1e-6);

    const auto e1 = kv::sinusoidal_progress_budget_embedding(1, 2, 4, 4u);
    CHECK_NEAR(e1[0], std::sin(kv::KLOOP_PI * 1.0), 1e-6);  // progress = 2/2 = 1.0
    CHECK_NEAR(e1[1], std::cos(kv::KLOOP_PI * 1.0), 1e-6);  // -1.0
    CHECK(std::fabs(e0[1] - e1[1]) > 0.5);

    // embed_dim = 8
    const auto e8 = kv::sinusoidal_progress_budget_embedding(1, 4, 8, 8u);
    CHECK(e8.size() == 8u);
    CHECK_NEAR(e8[2], std::sin(2.0 * kv::KLOOP_PI * 0.5), 1e-6);
    CHECK_NEAR(e8[3], std::cos(2.0 * kv::KLOOP_PI * 0.5), 1e-6);

    // Zero-init AdaLN yields exact identity for any total_passes
    constexpr size_t D = 4u;
    kv::MixerBlob mixer;
    kv::init_mixer_adaln_zero(mixer, D, kv::ADALN_EMBED_DIM);
    const std::vector<float> x = { 1.5f, -2.25f, 3.0f, 0.125f };
    const auto mod_zero = kv::compute_adaln_modulation(mixer.adaln_gamma, mixer.adaln_beta, e0, D, 2);
    const auto y_zero   = kv::apply_adaln_modulation(x, mod_zero);
    for (size_t d = 0u; d < D; ++d) {
        CHECK(mod_zero.scale[d] == 1.0f);
        CHECK(mod_zero.shift[d] == 0.0f);
        CHECK(y_zero[d] == x[d]);
    }

    // Non-zero AdaLN still yields exact identity at k=1 (total_passes == 1)
    std::vector<float> nz_g(D * kv::ADALN_EMBED_DIM, 0.3f);
    std::vector<float> nz_b(D * kv::ADALN_EMBED_DIM, -0.7f);
    const auto e_k1   = kv::sinusoidal_progress_budget_embedding(0, 1, 4, kv::ADALN_EMBED_DIM);
    const auto mod_k1 = kv::compute_adaln_modulation(nz_g, nz_b, e_k1, D, 1);
    const auto y_k1   = kv::apply_adaln_modulation(x, mod_k1);
    for (size_t d = 0u; d < D; ++d) {
        CHECK(mod_k1.scale[d] == 1.0f);
        CHECK(mod_k1.shift[d] == 0.0f);
        CHECK(y_k1[d] == x[d]);
    }

    // Non-zero AdaLN at k=2 applies scale/shift properly
    const auto mod_k2 = kv::compute_adaln_modulation(nz_g, nz_b, e0, D, 2);
    const double sum_e0 = static_cast<double>(e0[0]) + e0[1] + e0[2] + e0[3];
    const auto y_k2 = kv::apply_adaln_modulation(x, mod_k2);
    CHECK_NEAR(mod_k2.scale[0], 1.0 + 0.3 * sum_e0, 1e-5);
    CHECK_NEAR(mod_k2.shift[0], -0.7 * sum_e0, 1e-5);
    CHECK_NEAR(y_k2[0], x[0] * mod_k2.scale[0] + mod_k2.shift[0], 1e-5);

    // Invalid embedding arguments fail closed
    CHECK_THROWS(kv::sinusoidal_progress_budget_embedding(-1, 2, 4), "pass_idx");
    CHECK_THROWS(kv::sinusoidal_progress_budget_embedding(2, 2, 4), "pass_idx");
    CHECK_THROWS(kv::sinusoidal_progress_budget_embedding(0, 0, 4), "total_passes");
    CHECK_THROWS(kv::sinusoidal_progress_budget_embedding(0, 5, 4), "max_passes");
    CHECK_THROWS(kv::sinusoidal_progress_budget_embedding(0, 2, 4, 6u), "embed_dim");
}

static void test_adaptive_delta_math() {
    const std::vector<float> zero_w(4u, 0.0f);
    const std::vector<float> s_tilde = { 1.0f, -2.0f, 0.5f, 3.0f };

    // At W_beta=0, b_beta=0, gamma_step=0 -> beta_i = 0.5 * ln(2) ~= 0.346574
    const float beta_init = kv::compute_adaptive_delta_beta(zero_w, s_tilde, 0.0f, 0.0f);
    CHECK_NEAR(beta_init, 0.5 * std::log(2.0), 1e-6);
    CHECK_NEAR(beta_init, 0.346574, 1e-6);

    // Non-zero parameters
    const std::vector<float> w = { 0.5f, 0.0f, -1.0f, 0.25f };
    const float beta_nz = kv::compute_adaptive_delta_beta(w, s_tilde, 0.1f, 0.5f);
    const double expected_dot = 0.5 * 1.0 + 0.0 * (-2.0) + (-1.0) * 0.5 + 0.25 * 3.0;
    const double expected_nz = (1.0 / (1.0 + std::exp(-(expected_dot + 0.1)))) *
                               std::log1p(std::exp(0.5));
    CHECK_NEAR(beta_nz, expected_nz, 1e-6);

    // Extreme finite inputs stay finite (no exp overflow/NaN)
    CHECK(std::isfinite(kv::compute_adaptive_delta_beta(zero_w, s_tilde, 1000.0f, 1000.0f)));
    CHECK_NEAR(kv::compute_adaptive_delta_beta(zero_w, s_tilde, -1000.0f, -1000.0f), 0.0, 1e-9);

    // First-pass step (pi_1 = 1) with g_exit = 0
    const std::vector<float> s_prev = { 1.0f, 2.0f, 3.0f, 4.0f };
    const std::vector<float> r_curr = { 5.0f, 2.0f, -1.0f, 8.0f };
    const auto s1 = kv::apply_adaptive_delta_step(s_prev, r_curr, 0, beta_init, 0.0f);
    for (size_t d = 0u; d < s_prev.size(); ++d) {
        const double exp_v = s_prev[d] + static_cast<double>(beta_init) * (r_curr[d] - s_prev[d]);
        CHECK_NEAR(s1[d], exp_v, 1e-6);
    }

    // Subsequent pass (pi_{i>1} = 0) with g_exit = 0 is exact zero-tax identity
    const auto s2_noop = kv::apply_adaptive_delta_step(s1, r_curr, 1, beta_init, 0.0f);
    for (size_t d = 0u; d < s1.size(); ++d) {
        CHECK(s2_noop[d] == s1[d]);
    }

    // Subsequent pass with g_exit = 0.6 updates by g_exit * beta_i * (r_curr - s1)
    const float g_exit = 0.6f;
    const auto s2_step = kv::apply_adaptive_delta_step(s1, r_curr, 2, beta_init, g_exit);
    for (size_t d = 0u; d < s1.size(); ++d) {
        const double exp_v = s1[d] + static_cast<double>(g_exit) * beta_init * (r_curr[d] - s1[d]);
        CHECK_NEAR(s2_step[d], exp_v, 1e-6);
    }

    // Fail-closed validation
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    CHECK_THROWS(kv::compute_adaptive_delta_beta(zero_w, { 1.0f }, 0.0f, 0.0f), "size mismatch");
    CHECK_THROWS(kv::compute_adaptive_delta_beta(zero_w, s_tilde, nan_v, 0.0f), "non-finite");
    CHECK_THROWS(kv::compute_adaptive_delta_beta(zero_w, s_tilde, 0.0f, inf_v), "non-finite");
    CHECK_THROWS(kv::apply_adaptive_delta_step(s_prev, r_curr, -1, beta_init, 0.0f), "negative pass_idx");
    CHECK_THROWS(kv::apply_adaptive_delta_step(s_prev, r_curr, 0, nan_v, 0.0f), "non-finite");
}

static void test_last_loop_kv_aliasing() {
    // last_loop_kv == true aliases all passes onto the single 1.0x layer slot
    for (int il = 0; il < 8; ++il) {
        for (int p = 0; p < 4; ++p) {
            CHECK(kv::cache_layer_for_pass(il, p, 4, true) == il);
            CHECK(kv::cache_layer_for_pass(il, p, 4, true, 8) == il);
        }
    }

    // last_loop_kv == false gives distinct T x slots (default bijective layout)
    {
        std::unordered_set<int> seen;
        for (int il = 0; il < 8; ++il) {
            for (int p = 0; p < 4; ++p) {
                const int slot = kv::cache_layer_for_pass(il, p, 4, false);
                CHECK(seen.insert(slot).second);
            }
        }
        CHECK(seen.size() == 32u);
        CHECK(kv::cache_layer_for_pass(3, 0, 1, false) == 3);
    }

    // last_loop_kv == false with explicit n_phys_layers gives virtual layer layout
    {
        std::unordered_set<int> seen;
        for (int il = 0; il < 8; ++il) {
            CHECK(kv::cache_layer_for_pass(il, 0, 4, false, 8) == il);
            for (int p = 0; p < 4; ++p) {
                const int slot = kv::cache_layer_for_pass(il, p, 4, false, 8);
                CHECK(slot == p * 8 + il);
                CHECK(seen.insert(slot).second);
            }
        }
        CHECK(seen.size() == 32u);
    }

    // Fail-closed negative / OOB / overflow checks
    CHECK_THROWS(kv::cache_layer_for_pass(-1, 0, 4, true), "negative layer_id");
    CHECK_THROWS(kv::cache_layer_for_pass(0, -1, 4, true), "pass_idx");
    CHECK_THROWS(kv::cache_layer_for_pass(0, 4, 4, true), "pass_idx");
    CHECK_THROWS(kv::cache_layer_for_pass(0, 0, 0, true), "total_passes");
    CHECK_THROWS(kv::cache_layer_for_pass(8, 0, 4, true, 8), "layer_id out of range");
    CHECK_THROWS(kv::cache_layer_for_pass(0, 0, 4, true, -1), "negative n_phys_layers");
    CHECK_THROWS(kv::cache_layer_for_pass(std::numeric_limits<int>::max(), 1, 2, false), "overflow");
}

static void test_corruption_and_rejection() {
    constexpr int64_t D = 4;
    constexpr int n_phys = 4;
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    // Bad magic
    {
        std::vector<uint8_t> bad = { 'B', 'A', 'D', '!', 4, 0, 0, 0 };
        CHECK_THROWS(kv::parse_snapshot(bad, "bad.kloop", D, n_phys, 1u, 4u, "test"), "unrecognized magic");
    }

    // Truncated header
    {
        std::vector<uint8_t> trunc = { 'K', 'L', 'O', 'P' };
        CHECK_THROWS(kv::parse_snapshot(trunc, "trunc.kloop", D, n_phys, 1u, 4u, "test"), "truncated magic");
    }

    // Unsupported KLOP version (3 is PSP3, not kloop_v2_loader; 9 is invalid)
    for (uint32_t bad_ver : { 3u, 9u }) {
        TestSpec s;
        s.version = bad_ver;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "ver.kloop", D, n_phys, 1u, 4u, "test"), "unsupported KLOP version");
    }

    // Unknown flag bit
    {
        TestSpec s;
        s.version = 4u;
        s.flags   = 1u << 12;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "flag.kloop", D, n_phys, 1u, 4u, "test"), "unknown header flags");
    }

    // v4 flag rejected on KLOP v2
    {
        TestSpec s;
        s.version = 2u;
        s.flags   = kv::FLAG_LAST_LOOP_KV_ALIAS;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "v2_v4flag.kloop", D, n_phys, 1u, 4u, "test"), "require KLOP version 4");
    }

    // Non-zero reserved fields rejected on KLOP v4
    {
        TestSpec s;
        s.version   = 4u;
        s.reserved0 = 1u;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "res0.kloop", D, n_phys, 1u, 4u, "test"), "reserved");
    }

    // Truncated v4 payload
    {
        TestSpec s;
        s.version = 4u;
        s.flags   = kv::FLAG_HAS_SINUSOIDAL_ADALN | kv::FLAG_HAS_ADAPTIVE_DELTA;
        auto blob = build_klop(s);
        blob.resize(blob.size() - 4u);
        CHECK_THROWS(kv::parse_snapshot(blob, "short.kloop", D, n_phys, 1u, 4u, "test"), "exceeds adapter file size");
    }

    // Unaligned v4 size (extra 2 bytes)
    {
        TestSpec s;
        s.version = 4u;
        s.flags   = kv::FLAG_LAST_LOOP_KV_ALIAS;
        auto blob = build_klop(s);
        blob.push_back(0u);
        blob.push_back(0u);
        CHECK_THROWS(kv::parse_snapshot(blob, "unalign.kloop", D, n_phys, 1u, 4u, "test"), "unaligned");
    }

    // Aligned trailing garbage bytes rejected on v4
    {
        TestSpec s;
        s.version = 4u;
        s.flags   = kv::FLAG_LAST_LOOP_KV_ALIAS;
        auto blob = build_klop(s);
        push_u32(blob, 0xDEADBEEFu);
        CHECK_THROWS(kv::parse_snapshot(blob, "trail.kloop", D, n_phys, 1u, 4u, "test"), "trailing bytes");
    }

    // NaN / Inf rejection across v4 fields and halt_threshold
    {
        TestSpec s;
        s.version         = 4u;
        s.flags           = kv::FLAG_HAS_SINUSOIDAL_ADALN;
        s.nan_adaln_gamma = nan_v;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "nan_g.kloop", D, n_phys, 1u, 4u, "test"), "non-finite");
    }
    {
        TestSpec s;
        s.version        = 4u;
        s.flags          = kv::FLAG_HAS_SINUSOIDAL_ADALN;
        s.nan_adaln_beta = inf_v;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "inf_b.kloop", D, n_phys, 1u, 4u, "test"), "non-finite");
    }
    {
        TestSpec s;
        s.version     = 4u;
        s.flags       = kv::FLAG_HAS_ADAPTIVE_DELTA;
        s.nan_delta_w = nan_v;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "nan_dw.kloop", D, n_phys, 1u, 4u, "test"), "non-finite");
    }
    {
        TestSpec s;
        s.version      = 4u;
        s.flags        = kv::FLAG_HAS_ADAPTIVE_DELTA;
        s.delta_b_beta = inf_v;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "inf_db.kloop", D, n_phys, 1u, 4u, "test"), "non-finite");
    }
    {
        TestSpec s;
        s.version          = 4u;
        s.flags            = kv::FLAG_HAS_ADAPTIVE_DELTA;
        s.delta_gamma_step = nan_v;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "nan_dg.kloop", D, n_phys, 1u, 4u, "test"), "non-finite");
    }
    {
        TestSpec s;
        s.version        = 4u;
        s.halt_threshold = nan_v;
        auto blob = build_klop(s);
        CHECK_THROWS(kv::parse_snapshot(blob, "nan_ht.kloop", D, n_phys, 1u, 4u, "test"), "non-finite");
    }
}

int main() {
    test_backward_compat();
    test_v4_flags_individual_and_combined();
    test_sinusoidal_adaln_math();
    test_adaptive_delta_math();
    test_last_loop_kv_aliasing();
    test_corruption_and_rejection();

    std::printf("test-kloop-v4-loader: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
