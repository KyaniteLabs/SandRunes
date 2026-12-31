#include "../tools/server/server-mla-latent.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;
int g_checks   = 0;

void check_impl(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

template <typename T>
std::vector<T> sample_normal(std::mt19937_64 & rng, size_t n, double stddev) {
    std::normal_distribution<double> dist(0.0, stddev);
    std::vector<T> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<T>(dist(rng));
    }
    return out;
}

double compute_rel_mse(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size() || ref.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        sq_err += d * d;
        sq_ref += r * r;
    }
    return (sq_ref > 0.0) ? (sq_err / sq_ref) : sq_err;
}

void test_absorption_equivalence_double_200_trials() {
    std::mt19937_64 rng(0x4B5630374D4C41ull);
    std::uniform_int_distribution<size_t> heads_dist(1, 6);
    std::uniform_int_distribution<size_t> dk_dist(2, 16);
    std::uniform_int_distribution<size_t> dv_dist(2, 16);
    std::uniform_int_distribution<size_t> dc_dist(2, 24);
    std::uniform_int_distribution<size_t> dr_dist(0, 8);
    std::uniform_int_distribution<size_t> seq_dist(1, 20);

    double worst_err = 0.0;
    for (int trial = 0; trial < 200; ++trial) {
        server_mla_latent::mla_dims dims;
        dims.n_heads = heads_dist(rng);
        dims.d_k     = dk_dist(rng);
        dims.d_v     = dv_dist(rng);
        dims.d_c     = dc_dist(rng);
        dims.d_r     = dr_dist(rng);
        dims.seq_len = seq_dist(rng);

        const double w_std = 1.0 / std::sqrt(static_cast<double>(dims.d_c));
        const auto q_nope  = sample_normal<double>(rng, dims.n_heads * dims.d_k, 1.0);
        const auto w_uk    = sample_normal<double>(rng, dims.n_heads * dims.d_k * dims.d_c, w_std);
        const auto w_uv    = sample_normal<double>(rng, dims.n_heads * dims.d_v * dims.d_c, w_std);
        const auto c_kv    = sample_normal<double>(rng, dims.seq_len * dims.d_c, 1.0);
        const auto q_rope  = sample_normal<double>(rng, dims.n_heads * dims.d_r, 1.0);
        const auto k_rope  = sample_normal<double>(rng, dims.seq_len * dims.d_r, 1.0);

        const auto rep = server_mla_latent::verify_mla_absorption_equivalence<double>(
            q_nope, w_uk, c_kv, w_uv, q_rope, k_rope, dims, 0.0, 1e-11);
        CHECK(rep.valid);
        CHECK(rep.max_abs_err < 1e-11);
        if (rep.max_abs_err > worst_err) {
            worst_err = rep.max_abs_err;
        }
    }
    std::printf("double absorption equivalence (200 trials): worst_max_abs_err = %.3e\n", worst_err);
}

void test_absorption_equivalence_float() {
    std::mt19937_64 rng(0x123456789ABCDEF0ull);
    server_mla_latent::mla_dims dims;
    dims.n_heads = 8;
    dims.d_k     = 16;
    dims.d_v     = 16;
    dims.d_c     = 32;
    dims.d_r     = 8;
    dims.seq_len = 24;

    const double w_std = 1.0 / std::sqrt(static_cast<double>(dims.d_c));
    const auto q_nope  = sample_normal<float>(rng, dims.n_heads * dims.d_k, 1.0);
    const auto w_uk    = sample_normal<float>(rng, dims.n_heads * dims.d_k * dims.d_c, w_std);
    const auto w_uv    = sample_normal<float>(rng, dims.n_heads * dims.d_v * dims.d_c, w_std);
    const auto c_kv    = sample_normal<float>(rng, dims.seq_len * dims.d_c, 1.0);
    const auto q_rope  = sample_normal<float>(rng, dims.n_heads * dims.d_r, 1.0);
    const auto k_rope  = sample_normal<float>(rng, dims.seq_len * dims.d_r, 1.0);

    const auto rep = server_mla_latent::verify_mla_absorption_equivalence<float>(
        q_nope, w_uk, c_kv, w_uv, q_rope, k_rope, dims, 0.0, 1e-5);
    CHECK(rep.valid);
    CHECK(rep.max_abs_err < 1e-5);
    std::printf("float absorption equivalence: max_abs_err = %.3e\n", rep.max_abs_err);
}

void test_q8_latent_cache_accuracy_and_rope_preservation() {
    std::mt19937_64 rng(0xC0FFEE12345678ull);
    server_mla_latent::mla_dims dims;
    dims.n_heads = 8;
    dims.d_k     = 32;
    dims.d_v     = 32;
    dims.d_c     = 128;
    dims.d_r     = 32;
    dims.seq_len = 64;

    const double w_std = 1.0 / std::sqrt(static_cast<double>(dims.d_c));
    const auto q_nope  = sample_normal<float>(rng, dims.n_heads * dims.d_k, 1.0);
    const auto w_uk    = sample_normal<float>(rng, dims.n_heads * dims.d_k * dims.d_c, w_std);
    const auto w_uv    = sample_normal<float>(rng, dims.n_heads * dims.d_v * dims.d_c, w_std);
    const auto c_kv    = sample_normal<float>(rng, dims.seq_len * dims.d_c, 1.0);
    const auto q_rope  = sample_normal<float>(rng, dims.n_heads * dims.d_r, 1.0);
    const auto k_rope  = sample_normal<float>(rng, dims.seq_len * dims.d_r, 1.0);

    // Reference absorbed MLA in full F32.
    const auto ref = server_mla_latent::mla_absorb_q_and_score<float>(
        q_nope, w_uk, c_kv, w_uv, q_rope, k_rope, dims);
    CHECK(ref.valid);

    // Pack Q8_0 c_kv + unquantized F16 k_rope.
    server_mla_latent::mla_quantized_kv_cache cache_f16_rope;
    std::string err;
    CHECK(server_mla_latent::pack_mla_latent_cache_q8(
        c_kv, k_rope, dims.seq_len, dims.d_c, dims.d_r, cache_f16_rope, false, &err));
    CHECK(cache_f16_rope.total_bytes() == dims.seq_len * ((dims.d_c / 32) * 34 + dims.d_r * 2));

    const auto got_f16_rope = server_mla_latent::mla_absorb_q_and_score_q8<float>(
        q_nope, w_uk, cache_f16_rope, w_uv, q_rope, dims);
    CHECK(got_f16_rope.valid);

    const double rel_mse_f16_rope = compute_rel_mse(ref.output, got_f16_rope.output);
    CHECK(rel_mse_f16_rope < 1e-2);

    // Pack Q8_0 c_kv + exact F32 k_rope and verify exact k_rope round-trip.
    server_mla_latent::mla_quantized_kv_cache cache_f32_rope;
    CHECK(server_mla_latent::pack_mla_latent_cache_q8(
        c_kv, k_rope, dims.seq_len, dims.d_c, dims.d_r, cache_f32_rope, true, &err));
    std::vector<float> unpack_c;
    std::vector<float> unpack_r;
    CHECK(server_mla_latent::unpack_mla_latent_cache_q8(cache_f32_rope, unpack_c, unpack_r, &err));
    CHECK(unpack_r == k_rope);
    CHECK(unpack_c.size() == c_kv.size());

    const auto got_f32_rope = server_mla_latent::mla_absorb_q_and_score_q8<float>(
        q_nope, w_uk, cache_f32_rope, w_uv, q_rope, dims);
    CHECK(got_f32_rope.valid);
    const double rel_mse_f32_rope = compute_rel_mse(ref.output, got_f32_rope.output);
    CHECK(rel_mse_f32_rope < 1e-2);

    // Non-multiple-of-32 tail block test (d_c = 50 -> 2 blocks/token).
    const size_t tail_dc = 50;
    const size_t tail_sl = 7;
    const size_t tail_dr = 6;
    const auto tail_c = sample_normal<float>(rng, tail_sl * tail_dc, 1.0);
    const auto tail_r = sample_normal<float>(rng, tail_sl * tail_dr, 1.0);
    server_mla_latent::mla_quantized_kv_cache tail_cache;
    CHECK(server_mla_latent::pack_mla_latent_cache_q8(
        tail_c, tail_r, tail_sl, tail_dc, tail_dr, tail_cache, false, &err));
    CHECK(tail_cache.blocks_per_token == 2);
    std::vector<float> tail_uc;
    std::vector<float> tail_ur;
    CHECK(server_mla_latent::unpack_mla_latent_cache_q8(tail_cache, tail_uc, tail_ur, &err));
    CHECK(compute_rel_mse(tail_c, tail_uc) < 1e-3);

    // Zero block round-trip.
    const std::vector<float> zero_c(32 * 2, 0.0f);
    const std::vector<float> zero_r(8 * 2, 0.0f);
    server_mla_latent::mla_quantized_kv_cache zero_cache;
    CHECK(server_mla_latent::pack_mla_latent_cache_q8(zero_c, zero_r, 2, 32, 8, zero_cache, false, &err));
    std::vector<float> zero_uc;
    std::vector<float> zero_ur;
    CHECK(server_mla_latent::unpack_mla_latent_cache_q8(zero_cache, zero_uc, zero_ur, &err));
    CHECK(zero_uc == zero_c);
    CHECK(zero_ur == zero_r);

    std::printf("Q8_0 MLA output rel_mse: f16_rope = %.3e, f32_rope = %.3e\n",
                rel_mse_f16_rope, rel_mse_f32_rope);
}

void test_deepseek_v3_kv_savings_planner() {
    // DeepSeek-V3 dims: n_heads=128, d_k=128, d_v=128, d_c=512, d_r=64
    const uint64_t seq_len = 4096;
    const auto plan_f16 = server_mla_latent::plan_mla_kv_savings(128, 128, 128, 512, 64, seq_len, 16);
    CHECK(plan_f16.valid);
    CHECK(plan_f16.mha_bytes_per_token == 128ull * (128ull + 128ull) * 2ull);
    CHECK(plan_f16.mla_f16_bytes_per_token == (512ull + 64ull) * 2ull);
    CHECK(plan_f16.mla_q8_bytes_per_token == 16ull * 34ull + 64ull * 2ull);
    CHECK(plan_f16.selected_mla_bytes == plan_f16.mla_f16_bytes);
    CHECK(plan_f16.compression_ratio > 10.0);
    CHECK(plan_f16.bytes_saved == plan_f16.mha_bytes - plan_f16.mla_f16_bytes);

    const auto plan_q8 = server_mla_latent::plan_mla_kv_savings(128, 128, 128, 512, 64, seq_len, 8);
    CHECK(plan_q8.valid);
    CHECK(plan_q8.selected_mla_bytes == plan_q8.mla_q8_bytes);
    CHECK(plan_q8.compression_ratio > 10.0);
    CHECK(plan_q8.compression_ratio > plan_f16.compression_ratio);
    CHECK(plan_q8.bytes_saved == plan_q8.mha_bytes - plan_q8.mla_q8_bytes);
    CHECK(plan_q8.savings_fraction > 0.90);

    // d_r = 0 is valid (no decoupled RoPE key).
    const auto plan_no_rope = server_mla_latent::plan_mla_kv_savings(16, 64, 64, 128, 0, 128, 8);
    CHECK(plan_no_rope.valid);
    CHECK(plan_no_rope.mla_q8_bytes_per_token == 4ull * 34ull);

    std::printf("DeepSeek-V3 planner: MHA=%llu B/tok, F16-MLA=%llu B/tok (%.2fx), Q8-MLA=%llu B/tok (%.2fx)\n",
                static_cast<unsigned long long>(plan_q8.mha_bytes_per_token),
                static_cast<unsigned long long>(plan_q8.mla_f16_bytes_per_token),
                plan_q8.f16_compression_ratio,
                static_cast<unsigned long long>(plan_q8.mla_q8_bytes_per_token),
                plan_q8.q8_compression_ratio);
}

void test_fp16_roundtrip_edge_cases() {
    // Normal, subnormal boundary, zero, and exact powers of two.
    const float exact_vals[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, -65504.0f,
                                 6.103515625e-5f, 5.960464477539063e-8f };
    for (float v : exact_vals) {
        const uint16_t h = server_mla_latent::detail::f32_to_fp16(v);
        const float r    = server_mla_latent::detail::fp16_to_f32(h);
        CHECK(server_mla_latent::detail::fp16_is_finite(h));
        CHECK(r == v);
    }
    // Overflow to fp16 Inf.
    CHECK(!server_mla_latent::detail::fp16_is_finite(
        server_mla_latent::detail::f32_to_fp16(70000.0f)));
    // NaN / Inf remain non-finite.
    CHECK(!server_mla_latent::detail::fp16_is_finite(
        server_mla_latent::detail::f32_to_fp16(std::numeric_limits<float>::quiet_NaN())));
    CHECK(!server_mla_latent::detail::fp16_is_finite(
        server_mla_latent::detail::f32_to_fp16(std::numeric_limits<float>::infinity())));
}

void test_fail_closed_validation() {
    const uint64_t umax = std::numeric_limits<uint64_t>::max();

    // Planner invalid dims / bits / overflow.
    CHECK(!server_mla_latent::plan_mla_kv_savings(0, 128, 128, 512, 64, 16, 8).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(128, 0, 128, 512, 64, 16, 8).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(128, 128, 0, 512, 64, 16, 8).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(128, 128, 128, 0, 64, 16, 8).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(128, 128, 128, 512, 64, 0, 8).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(128, 128, 128, 512, 64, 16, 4).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(128, 128, 128, 512, 64, 16, 32).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(umax, 2, 2, 64, 8, 1, 8).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(128, umax, 1, 64, 8, 1, 8).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(128, 128, 128, umax, 8, 1, 8).valid);
    CHECK(!server_mla_latent::plan_mla_kv_savings(128, 128, 128, 512, 64, umax, 8).valid);

    // Absorbed attention invalid dims, size mismatch, NaN, Inf, bad scale.
    server_mla_latent::mla_dims dims{ 2, 4, 4, 8, 2, 3 };
    std::vector<double> q(2 * 4, 0.1);
    std::vector<double> w_uk(2 * 4 * 8, 0.1);
    std::vector<double> w_uv(2 * 4 * 8, 0.1);
    std::vector<double> c_kv(3 * 8, 0.1);
    std::vector<double> q_rope(2 * 2, 0.1);
    std::vector<double> k_rope(3 * 2, 0.1);

    CHECK(server_mla_latent::mla_absorb_q_and_score(q, w_uk, c_kv, w_uv, q_rope, k_rope, dims).valid);

    auto bad_dims = dims;
    bad_dims.n_heads = 0;
    CHECK(!server_mla_latent::mla_absorb_q_and_score(q, w_uk, c_kv, w_uv, q_rope, k_rope, bad_dims).valid);

    bad_dims = dims;
    bad_dims.d_c = 0;
    CHECK(!server_mla_latent::mla_absorb_q_and_score(q, w_uk, c_kv, w_uv, q_rope, k_rope, bad_dims).valid);

    bad_dims = dims;
    bad_dims.seq_len = std::numeric_limits<size_t>::max();
    CHECK(!server_mla_latent::mla_absorb_q_and_score(q, w_uk, c_kv, w_uv, q_rope, k_rope, bad_dims).valid);

    std::vector<double> short_c(c_kv.size() - 1, 0.1);
    CHECK(!server_mla_latent::mla_absorb_q_and_score(q, w_uk, short_c, w_uv, q_rope, k_rope, dims).valid);

    auto nan_q = q;
    nan_q[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!server_mla_latent::mla_absorb_q_and_score(nan_q, w_uk, c_kv, w_uv, q_rope, k_rope, dims).valid);

    auto inf_c = c_kv;
    inf_c[1] = std::numeric_limits<double>::infinity();
    CHECK(!server_mla_latent::mla_absorb_q_and_score(q, w_uk, inf_c, w_uv, q_rope, k_rope, dims).valid);

    CHECK(!server_mla_latent::mla_absorb_q_and_score(
        q, w_uk, c_kv, w_uv, q_rope, k_rope, dims, -1.0).valid);
    CHECK(!server_mla_latent::mla_absorb_q_and_score(
        q, w_uk, c_kv, w_uv, q_rope, k_rope, dims, std::numeric_limits<double>::quiet_NaN()).valid);
    CHECK(!server_mla_latent::mla_absorb_q_and_score(
        q, w_uk, c_kv, w_uv, q_rope, k_rope, dims, std::numeric_limits<double>::infinity()).valid);

    // Pack/unpack fail-closed checks (NaN, Inf, fp16 overflow, corrupted block scale).
    server_mla_latent::mla_quantized_kv_cache cache;
    std::string err;
    std::vector<float> cf(2 * 32, 0.25f);
    std::vector<float> rf(2 * 8, 0.25f);

    CHECK(!server_mla_latent::pack_mla_latent_cache_q8(cf, rf, 0, 32, 8, cache, false, &err));
    CHECK(!server_mla_latent::pack_mla_latent_cache_q8(cf, rf, 2, 0, 8, cache, false, &err));
    CHECK(!server_mla_latent::pack_mla_latent_cache_q8(cf, rf, 2, 33, 8, cache, false, &err));

    auto cf_nan = cf;
    cf_nan[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!server_mla_latent::pack_mla_latent_cache_q8(cf_nan, rf, 2, 32, 8, cache, false, &err));

    auto cf_huge = cf;
    cf_huge[0] = 1e30f; // scale overflows fp16
    CHECK(!server_mla_latent::pack_mla_latent_cache_q8(cf_huge, rf, 2, 32, 8, cache, false, &err));

    auto rf_inf = rf;
    rf_inf[0] = std::numeric_limits<float>::infinity();
    CHECK(!server_mla_latent::pack_mla_latent_cache_q8(cf, rf_inf, 2, 32, 8, cache, false, &err));

    auto rf_huge = rf;
    rf_huge[0] = 1e20f; // overflows fp16 when keep_rope_f32 == false
    CHECK(!server_mla_latent::pack_mla_latent_cache_q8(cf, rf_huge, 2, 32, 8, cache, false, &err));

    CHECK(server_mla_latent::pack_mla_latent_cache_q8(cf, rf, 2, 32, 8, cache, false, &err));
    cache.c_kv_q8[0].d = 0x7C00u; // inject fp16 +Inf into block scale
    std::vector<float> uc;
    std::vector<float> ur;
    CHECK(!server_mla_latent::unpack_mla_latent_cache_q8(cache, uc, ur, &err));

    // Corrupted k_rope_f16 (NaN).
    CHECK(server_mla_latent::pack_mla_latent_cache_q8(cf, rf, 2, 32, 8, cache, false, &err));
    cache.k_rope_f16[0] = 0x7E00u;
    CHECK(!server_mla_latent::unpack_mla_latent_cache_q8(cache, uc, ur, &err));

    // savings_fraction must stay clamped >= 0.0 when Q8 overhead exceeds F16 MHA (e.g. d_c == 1).
    const auto plan_overhead = server_mla_latent::plan_mla_kv_savings(1, 1, 1, 1, 0, 16, 8);
    CHECK(plan_overhead.valid);
    CHECK(plan_overhead.bytes_saved == 0u);
    CHECK(plan_overhead.savings_fraction >= 0.0);

    // Float cast overflow: double accumulator is finite (1e60), float cast overflows to Inf.
    {
        server_mla_latent::mla_dims ovf_dims{ 1, 1, 1, 1, 0, 1 };
        const std::vector<float> q1    = { 1.0f };
        const std::vector<float> w_uk1 = { 1.0f };
        const std::vector<float> c1    = { 1e30f };
        const std::vector<float> w_uv1 = { 1e30f };
        const std::vector<float> empty;
        const auto f32_ovf = server_mla_latent::mla_absorb_q_and_score<float>(
            q1, w_uk1, c1, w_uv1, empty, empty, ovf_dims);
        CHECK(!f32_ovf.valid);
        CHECK(!f32_ovf.error.empty());

        // Intermediate q_absorbed float overflow.
        const auto qabs_ovf = server_mla_latent::mla_absorb_q_and_score<float>(
            { 1e30f }, { 1e30f }, { 1.0f }, { 1.0f }, empty, empty, ovf_dims);
        CHECK(!qabs_ovf.valid);
        CHECK(!qabs_ovf.error.empty());

        // Intermediate scores float overflow.
        const auto score_ovf = server_mla_latent::mla_absorb_q_and_score<float>(
            { 1e20f }, { 1.0f }, { 1e20f }, { 1.0f }, empty, empty, ovf_dims);
        CHECK(!score_ovf.valid);
        CHECK(!score_ovf.error.empty());

        // Q8 path float overflow on output (c_kv fits in FP16 scale, w_uv * attn_latent overflows float).
        server_mla_latent::mla_quantized_kv_cache q8_ovf_cache;
        const std::vector<float> c1_q8 = { 60000.0f };
        CHECK(server_mla_latent::pack_mla_latent_cache_q8(
            c1_q8, empty, 1, 1, 0, q8_ovf_cache, false, &err));
        const auto q8_ovf = server_mla_latent::mla_absorb_q_and_score_q8<float>(
            q1, w_uk1, q8_ovf_cache, { 1e35f }, empty, ovf_dims);
        CHECK(!q8_ovf.valid);
        CHECK(!q8_ovf.error.empty());

        // Q8 packing rejects c_kv = {1e30f} (fp16 scale overflow).
        server_mla_latent::mla_quantized_kv_cache q8_pack_ovf;
        CHECK(!server_mla_latent::pack_mla_latent_cache_q8(
            c1, empty, 1, 1, 0, q8_pack_ovf, false, &err));

        // Materialized reference float overflow check in verify_mla_absorption_equivalence.
        const auto eq_ovf = server_mla_latent::verify_mla_absorption_equivalence<float>(
            q1, w_uk1, c1, w_uv1, empty, empty, ovf_dims);
        CHECK(!eq_ovf.valid);
        CHECK(!eq_ovf.error.empty());
    }
}

} // namespace

int main() {
    test_absorption_equivalence_double_200_trials();
    test_absorption_equivalence_float();
    test_q8_latent_cache_accuracy_and_rope_preservation();
    test_deepseek_v3_kv_savings_planner();
    test_fp16_roundtrip_edge_cases();
    test_fail_closed_validation();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: %d / %d checks passed\n", g_checks, g_checks);
    return 0;
}
