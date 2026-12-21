#include "../tools/server/server-kv-crosslayer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace server_kv_crosslayer;

int g_checks   = 0;
int g_failures = 0;

void check_impl(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

bool approx_eq(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

void test_yoco_topology() {
    const kv_layer_spec f16_spec{ 8, 128, 128, kv_cache_dtype::F16, false, 0 };

    // Even layer count: 32 layers -> 16 producers (0..15), 16 consumers -> layer 15.
    const auto p32 = build_yoco_kv_plan(32, f16_spec, 4096);
    CHECK(p32.valid);
    CHECK(p32.status == kv_plan_status::OK);
    CHECK(p32.topology == kv_sharing_topology::YOCO);
    CHECK(p32.n_layers == 32);
    CHECK(p32.physical_kv_layers == 16);
    CHECK(p32.physical_producers.size() == 16);
    CHECK(p32.checkpoint_slot_map.size() == 32);

    const uint64_t per_layer_bytes = uint64_t(4096) * 2 * (8 * 128 * 2);
    CHECK(p32.standard_kv_bytes == 32ULL * per_layer_bytes);
    CHECK(p32.shared_kv_bytes == 16ULL * per_layer_bytes);
    CHECK(p32.saved_kv_bytes == 16ULL * per_layer_bytes);
    CHECK(approx_eq(p32.kv_reduction_ratio, 2.0));
    CHECK(approx_eq(p32.sharing_reduction_ratio, 2.0));
    CHECK(checkpoint_total_bytes(p32) == p32.shared_kv_bytes);

    for (int32_t l = 0; l < 16; ++l) {
        CHECK(p32.producer_layer_of[static_cast<size_t>(l)] == l);
        CHECK(is_producer_layer(p32, l));
        CHECK(resolve_checkpoint_slot(p32, l) == l);
    }
    for (int32_t l = 16; l < 32; ++l) {
        CHECK(p32.producer_layer_of[static_cast<size_t>(l)] == 15);
        CHECK(!is_producer_layer(p32, l));
        CHECK(resolve_checkpoint_slot(p32, l) == 15);
    }
    CHECK(p32.slot_consumer_counts[15] == 17); // layer 15 + layers 16..31
    CHECK(p32.slot_consumer_counts[0] == 1);

    // Odd layer count: 33 layers -> 17 producers (0..16), 16 consumers -> layer 16.
    const auto p33 = build_yoco_kv_plan(33, f16_spec, 2048);
    CHECK(p33.valid);
    CHECK(p33.physical_kv_layers == 17);
    CHECK(approx_eq(p33.kv_reduction_ratio, 33.0 / 17.0));
    CHECK(p33.producer_layer_of[32] == 16);
    CHECK(resolve_checkpoint_slot(p33, 32) == resolve_checkpoint_slot(p33, 16));

    // Single layer YOCO.
    const auto p1 = build_yoco_kv_plan(1, f16_spec, 512);
    CHECK(p1.valid);
    CHECK(p1.physical_kv_layers == 1);
    CHECK(approx_eq(p1.kv_reduction_ratio, 1.0));
    CHECK(resolve_checkpoint_slot(p1, 0) == 0);

    // Invalid layer count / ctx_len.
    CHECK(!build_yoco_kv_plan(0, f16_spec, 512).valid);
    CHECK(build_yoco_kv_plan(-4, f16_spec, 512).status == kv_plan_status::ERR_INVALID_LAYER_COUNT);
    CHECK(build_yoco_kv_plan(std::vector<kv_layer_spec>{}, 512).status == kv_plan_status::ERR_INVALID_LAYER_COUNT);
    CHECK(build_yoco_kv_plan(8, f16_spec, 0).status == kv_plan_status::ERR_INVALID_CONTEXT_LEN);
}

void test_cla_topology() {
    const kv_layer_spec spec{ 4, 128, 128, kv_cache_dtype::F16, false, 0 };

    // group_size = 2 -> exact 2x reduction.
    const auto p_g2 = build_cla_kv_plan(32, 2, spec, 4096);
    CHECK(p_g2.valid);
    CHECK(p_g2.topology == kv_sharing_topology::CLA);
    CHECK(p_g2.physical_kv_layers == 16);
    CHECK(approx_eq(p_g2.kv_reduction_ratio, 2.0));
    for (int32_t l = 0; l < 32; ++l) {
        CHECK(p_g2.producer_layer_of[static_cast<size_t>(l)] == (l / 2) * 2);
        CHECK(resolve_checkpoint_slot(p_g2, l) == l / 2);
    }

    // group_size = 4 -> exact 4x reduction.
    const auto p_g4 = build_cla_kv_plan(32, 4, spec, 4096);
    CHECK(p_g4.valid);
    CHECK(p_g4.physical_kv_layers == 8);
    CHECK(approx_eq(p_g4.kv_reduction_ratio, 4.0));
    for (int32_t s = 0; s < 8; ++s) {
        CHECK(p_g4.slot_consumer_counts[static_cast<size_t>(s)] == 4);
    }

    // Non-multiple layer count: 10 layers, group_size=4 -> producers 0, 4, 8.
    const auto p_rem = build_cla_kv_plan(10, 4, spec, 1024);
    CHECK(p_rem.valid);
    CHECK(p_rem.physical_kv_layers == 3);
    CHECK(p_rem.physical_producers == (std::vector<int32_t>{ 0, 4, 8 }));
    CHECK(p_rem.slot_consumer_counts == (std::vector<int32_t>{ 4, 4, 2 }));
    CHECK(approx_eq(p_rem.kv_reduction_ratio, 10.0 / 3.0));

    // Invalid group_size / layer count.
    CHECK(build_cla_kv_plan(8, 0, spec, 1024).status == kv_plan_status::ERR_INVALID_GROUP_SIZE);
    CHECK(build_cla_kv_plan(8, -2, spec, 1024).status == kv_plan_status::ERR_INVALID_GROUP_SIZE);
    CHECK(build_cla_kv_plan(0, 2, spec, 1024).status == kv_plan_status::ERR_INVALID_LAYER_COUNT);
    CHECK(build_cla_kv_plan(std::vector<kv_layer_spec>{}, 2, 1024).status == kv_plan_status::ERR_INVALID_LAYER_COUNT);
}

void test_hybrid_swa_topology() {
    const kv_layer_spec base{ 8, 128, 128, kv_cache_dtype::F16, false, 0 };

    // Alternating G, L, G, L (global_period=2, global_first=true), window=1024, ctx=8192.
    const auto p_alt = build_hybrid_swa_plan(8, 2, 1024, base, 8192, 1, true);
    CHECK(p_alt.valid);
    CHECK(p_alt.topology == kv_sharing_topology::HYBRID_SWA);
    CHECK(p_alt.physical_kv_layers == 8);
    CHECK(!p_alt.layers[0].is_sliding_window);
    CHECK(p_alt.layers[1].is_sliding_window);
    CHECK(p_alt.layers[1].window_size == 1024);

    const uint64_t row_kv = 2ULL * (8 * 128 * 2);
    const uint64_t expected_std = 8ULL * 8192ULL * row_kv;
    const uint64_t expected_swa = (4ULL * 8192ULL + 4ULL * 1024ULL) * row_kv;
    CHECK(p_alt.standard_kv_bytes == expected_std);
    CHECK(p_alt.unshared_swa_kv_bytes == expected_swa);
    CHECK(p_alt.shared_kv_bytes == expected_swa);
    CHECK(p_alt.saved_kv_bytes == expected_std - expected_swa);
    CHECK(approx_eq(p_alt.sharing_reduction_ratio, 1.0));
    CHECK(approx_eq(p_alt.kv_reduction_ratio, 64.0 / 36.0));

    // Hybrid SWA + CLA (cla_group_size=2): global layers share {0<-2, 4<-6}, local share {1<-3, 5<-7}.
    const auto p_cla = build_hybrid_swa_plan(8, 2, 1024, base, 8192, 2, true);
    CHECK(p_cla.valid);
    CHECK(p_cla.physical_kv_layers == 4);
    CHECK(p_cla.producer_layer_of == (std::vector<int32_t>{ 0, 1, 0, 1, 4, 5, 4, 5 }));
    CHECK(p_cla.shared_kv_bytes == expected_swa / 2);
    CHECK(approx_eq(p_cla.sharing_reduction_ratio, 2.0));
    CHECK(approx_eq(p_cla.kv_reduction_ratio, 64.0 / 18.0));

    // Gemma-style 5 local + 1 global (global_period=6, global_first=false).
    const auto p_gemma = build_hybrid_swa_plan(12, 6, 512, base, 4096, 1, false);
    CHECK(p_gemma.valid);
    for (int32_t l = 0; l < 12; ++l) {
        const bool expect_global = (l == 5 || l == 11);
        CHECK(p_gemma.layers[static_cast<size_t>(l)].is_sliding_window == !expect_global);
    }

    // Gemma-style with CLA=2: global layer 11 shares from global layer 5, never from local layers.
    const auto p_gemma_cla = build_hybrid_swa_plan(12, 6, 512, base, 4096, 2, false);
    CHECK(p_gemma_cla.valid);
    CHECK(p_gemma_cla.producer_layer_of[5] == 5);
    CHECK(p_gemma_cla.producer_layer_of[11] == 5);
    CHECK(p_gemma_cla.producer_layer_of[0] == 0);
    CHECK(p_gemma_cla.producer_layer_of[1] == 0);
    CHECK(p_gemma_cla.producer_layer_of[2] == 2);
    CHECK(p_gemma_cla.producer_layer_of[3] == 2);
    CHECK(p_gemma_cla.producer_layer_of[4] == 4);
    CHECK(p_gemma_cla.producer_layer_of[6] == 4);
    CHECK(p_gemma_cla.physical_kv_layers == 6);

    // Invalid params.
    CHECK(build_hybrid_swa_plan(0, 2, 512, base, 4096).status == kv_plan_status::ERR_INVALID_LAYER_COUNT);
    CHECK(build_hybrid_swa_plan(8, 0, 512, base, 4096).status == kv_plan_status::ERR_INVALID_PERIOD);
    CHECK(build_hybrid_swa_plan(8, 2, 0, base, 4096).status == kv_plan_status::ERR_INVALID_WINDOW_SIZE);
    CHECK(build_hybrid_swa_plan(8, 2, 512, base, 4096, 0).status == kv_plan_status::ERR_INVALID_GROUP_SIZE);
}

void test_quantized_kv_byte_math() {
    struct dtype_case {
        kv_cache_dtype dtype;
        uint64_t       row_bytes; // for n_kv_heads=4, head_dim=128 (512 elems = 16 blocks of 32)
    };
    const std::vector<dtype_case> cases = {
        { kv_cache_dtype::F32,      512ULL * 4 },
        { kv_cache_dtype::F16,      512ULL * 2 },
        { kv_cache_dtype::BF16,     512ULL * 2 },
        { kv_cache_dtype::FP8_E4M3, 512ULL * 1 },
        { kv_cache_dtype::Q8_0,     16ULL * 34 },
        { kv_cache_dtype::Q4_0,     16ULL * 18 },
        { kv_cache_dtype::Q4_1,     16ULL * 20 },
        { kv_cache_dtype::Q5_0,     16ULL * 22 },
        { kv_cache_dtype::Q5_1,     16ULL * 24 },
        { kv_cache_dtype::IQ4_NL,   16ULL * 18 },
    };

    for (const auto & tc : cases) {
        const kv_layer_spec spec{ 4, 128, 128, tc.dtype, false, 0 };
        const auto plan = build_cla_kv_plan(16, 4, spec, 2048);
        CHECK(plan.valid);
        const uint64_t expected_per_layer = 2048ULL * 2ULL * tc.row_bytes;
        CHECK(plan.standard_kv_bytes == 16ULL * expected_per_layer);
        CHECK(plan.shared_kv_bytes == 4ULL * expected_per_layer);
        CHECK(approx_eq(plan.kv_reduction_ratio, 4.0));
        CHECK(checkpoint_total_bytes(plan) == plan.shared_kv_bytes);
    }

    // Asymmetric head_dim_k != head_dim_v with quantized KV.
    const kv_layer_spec asym{ 2, 128, 64, kv_cache_dtype::Q8_0, false, 0 };
    const auto p_asym = build_yoco_kv_plan(4, asym, 1024);
    CHECK(p_asym.valid);
    const uint64_t k_row = (2ULL * 128 / 32) * 34; // 8 * 34 = 272
    const uint64_t v_row = (2ULL * 64 / 32) * 34;  // 4 * 34 = 136
    CHECK(p_asym.slot_kv_bytes[0] == 1024ULL * (k_row + v_row));
    CHECK(p_asym.shared_kv_bytes == 2ULL * 1024ULL * (k_row + v_row));

    // Unaligned quantized head_dim rejected even when n_kv_heads * head_dim is aligned.
    const kv_layer_spec unaligned{ 1, 30, 30, kv_cache_dtype::Q4_0, false, 0 };
    CHECK(build_cla_kv_plan(4, 2, unaligned, 256).status == kv_plan_status::ERR_UNALIGNED_QUANT_DIM);
    const kv_layer_spec unaligned_per_head{ 2, 48, 48, kv_cache_dtype::Q8_0, false, 0 };
    CHECK(build_cla_kv_plan(4, 2, unaligned_per_head, 256).status == kv_plan_status::ERR_UNALIGNED_QUANT_DIM);
    const kv_layer_spec unaligned_k_only{ 2, 48, 64, kv_cache_dtype::Q8_0, false, 0 };
    CHECK(build_cla_kv_plan(4, 2, unaligned_k_only, 256).status == kv_plan_status::ERR_UNALIGNED_QUANT_DIM);
    const kv_layer_spec unaligned_v_only{ 2, 64, 48, kv_cache_dtype::Q8_0, false, 0 };
    CHECK(build_cla_kv_plan(4, 2, unaligned_v_only, 256).status == kv_plan_status::ERR_UNALIGNED_QUANT_DIM);

    // Invalid dtype enum cast rejected.
    const kv_layer_spec bad_dtype{ 4, 128, 128, static_cast<kv_cache_dtype>(200), false, 0 };
    CHECK(build_cla_kv_plan(4, 2, bad_dtype, 256).status == kv_plan_status::ERR_INVALID_DTYPE);
}

void test_checkpoint_slot_deduplication() {
    const kv_layer_spec spec{ 4, 64, 64, kv_cache_dtype::Q8_0, false, 0 };
    const std::vector<kv_layer_spec> layers(6, spec);
    // Custom sharing: 0<-1<-? no, direct: {0, 2, 5} share 0; {1} own; {3, 4} share 3.
    const std::vector<int32_t> map = { 0, 1, 0, 3, 3, 0 };
    const auto plan = validate_crosslayer_kv_plan(layers, map, 1024);
    CHECK(plan.valid);
    CHECK(plan.physical_kv_layers == 3);
    CHECK(plan.physical_producers == (std::vector<int32_t>{ 0, 1, 3 }));
    CHECK(plan.checkpoint_slot_map == (std::vector<int32_t>{ 0, 1, 0, 2, 2, 0 }));
    CHECK(plan.slot_consumer_counts == (std::vector<int32_t>{ 3, 1, 2 }));

    const auto unique_slots = collect_unique_checkpoint_slots(plan);
    CHECK(unique_slots.size() == 3);
    std::set<int32_t> seen;
    uint64_t restored_bytes = 0;
    for (int32_t l = 0; l < plan.n_layers; ++l) {
        const int32_t slot = resolve_checkpoint_slot(plan, l);
        CHECK(slot >= 0 && slot < plan.physical_kv_layers);
        if (seen.insert(slot).second) {
            restored_bytes += plan.slot_kv_bytes[static_cast<size_t>(slot)];
        }
    }
    CHECK(seen.size() == static_cast<size_t>(plan.physical_kv_layers));
    CHECK(restored_bytes == plan.shared_kv_bytes);
    CHECK(resolve_checkpoint_slot(plan, -1) == -1);
    CHECK(resolve_checkpoint_slot(plan, 6) == -1);
    CHECK(!is_producer_layer(plan, 2));
    CHECK(is_producer_layer(plan, 3));
}

void test_fail_closed_validation() {
    const kv_layer_spec g_f16{ 8, 128, 128, kv_cache_dtype::F16, false, 0 };
    const kv_layer_spec g_q8{ 8, 128, 128, kv_cache_dtype::Q8_0, false, 0 };
    const kv_layer_spec g_4h{ 4, 128, 128, kv_cache_dtype::F16, false, 0 };
    const kv_layer_spec g_dk64{ 8, 64, 128, kv_cache_dtype::F16, false, 0 };
    const kv_layer_spec g_dv64{ 8, 128, 64, kv_cache_dtype::F16, false, 0 };
    const kv_layer_spec swa_512{ 8, 128, 128, kv_cache_dtype::F16, true, 512 };
    const kv_layer_spec swa_1024{ 8, 128, 128, kv_cache_dtype::F16, true, 1024 };

    // Forward reference.
    {
        const auto p = validate_crosslayer_kv_plan({ g_f16, g_f16 }, { 1, 1 }, 1024);
        CHECK(!p.valid && p.status == kv_plan_status::ERR_FORWARD_REFERENCE);
    }
    // Out-of-range producer (negative and >= n_layers).
    {
        const auto p1 = validate_crosslayer_kv_plan({ g_f16, g_f16 }, { -1, 1 }, 1024);
        CHECK(!p1.valid && p1.status == kv_plan_status::ERR_PRODUCER_OUT_OF_RANGE);
        const auto p2 = validate_crosslayer_kv_plan({ g_f16, g_f16 }, { 0, 2 }, 1024);
        CHECK(!p2.valid && p2.status == kv_plan_status::ERR_PRODUCER_OUT_OF_RANGE);
    }
    // Transitive chain (2 -> 1 -> 0).
    {
        const auto p = validate_crosslayer_kv_plan({ g_f16, g_f16, g_f16 }, { 0, 0, 1 }, 1024);
        CHECK(!p.valid && p.status == kv_plan_status::ERR_TRANSITIVE_CHAIN);
    }
    // Map size mismatch.
    {
        const auto p = validate_crosslayer_kv_plan({ g_f16, g_f16 }, { 0 }, 1024);
        CHECK(!p.valid && p.status == kv_plan_status::ERR_MAP_SIZE_MISMATCH);
    }
    // Shape mismatches (heads, head_dim_k, head_dim_v).
    {
        CHECK(validate_crosslayer_kv_plan({ g_f16, g_4h }, { 0, 0 }, 1024).status == kv_plan_status::ERR_SHAPE_MISMATCH);
        CHECK(validate_crosslayer_kv_plan({ g_f16, g_dk64 }, { 0, 0 }, 1024).status == kv_plan_status::ERR_SHAPE_MISMATCH);
        CHECK(validate_crosslayer_kv_plan({ g_f16, g_dv64 }, { 0, 0 }, 1024).status == kv_plan_status::ERR_SHAPE_MISMATCH);
    }
    // Dtype mismatch.
    {
        const auto p = validate_crosslayer_kv_plan({ g_f16, g_q8 }, { 0, 0 }, 1024);
        CHECK(!p.valid && p.status == kv_plan_status::ERR_DTYPE_MISMATCH);
    }
    // SWA-to-global mismatch when window_size < ctx_len.
    {
        const auto p = validate_crosslayer_kv_plan({ swa_512, g_f16 }, { 0, 0 }, 2048);
        CHECK(!p.valid && p.status == kv_plan_status::ERR_SWA_INCOMPATIBLE);
    }
    // SWA-to-global allowed when window_size >= ctx_len.
    {
        const auto p = validate_crosslayer_kv_plan({ swa_512, g_f16 }, { 0, 0 }, 512);
        CHECK(p.valid);
    }
    // SWA consumer requiring larger window than SWA producer.
    {
        const auto p = validate_crosslayer_kv_plan({ swa_512, swa_1024 }, { 0, 0 }, 4096);
        CHECK(!p.valid && p.status == kv_plan_status::ERR_SWA_INCOMPATIBLE);
    }
    // Global producer -> SWA consumer is valid.
    {
        const auto p = validate_crosslayer_kv_plan({ g_f16, swa_512 }, { 0, 0 }, 4096);
        CHECK(p.valid);
    }
    // SWA with zero window_size rejected.
    {
        const kv_layer_spec bad_swa{ 8, 128, 128, kv_cache_dtype::F16, true, 0 };
        const auto p = validate_crosslayer_kv_plan({ bad_swa }, { 0 }, 1024);
        CHECK(!p.valid && p.status == kv_plan_status::ERR_INVALID_WINDOW_SIZE);
    }
    // Non-positive head shape rejected.
    {
        const kv_layer_spec bad_h{ 0, 128, 128, kv_cache_dtype::F16, false, 0 };
        CHECK(validate_crosslayer_kv_plan({ bad_h }, { 0 }, 1024).status == kv_plan_status::ERR_INVALID_HEAD_SHAPE);
    }
    // uint64_t overflow checks (per-layer multiply and cross-layer accumulation).
    {
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        const auto p_mul = build_cla_kv_plan(2, 1, g_f16, max_u64);
        CHECK(!p_mul.valid && p_mul.status == kv_plan_status::ERR_OVERFLOW);

        // Each layer individually fits in uint64_t, sum of 2 overflows uint64_t.
        const uint64_t row_kv = 2ULL * (8 * 128 * 2); // 4096 bytes
        const uint64_t huge_ctx = (max_u64 / row_kv); // layer bytes <= max_u64, > max_u64 / 2
        const auto p_add = build_cla_kv_plan(2, 1, g_f16, huge_ctx);
        CHECK(!p_add.valid && p_add.status == kv_plan_status::ERR_OVERFLOW);
    }
    // Invalid plan helpers fail closed.
    {
        const auto bad = validate_crosslayer_kv_plan({}, {}, 1024);
        CHECK(!bad.valid);
        CHECK(collect_unique_checkpoint_slots(bad).empty());
        CHECK(checkpoint_total_bytes(bad) == 0);
        CHECK(!is_producer_layer(bad, 0));
        CHECK(resolve_checkpoint_slot(bad, 0) == -1);
    }
    // checkpoint_total_bytes returns UINT64_MAX sentinel on uint64_t overflow.
    {
        kv_crosslayer_plan overflow_plan;
        overflow_plan.valid = true;
        overflow_plan.slot_kv_bytes = {
            std::numeric_limits<uint64_t>::max() - 10,
            20,
        };
        CHECK(checkpoint_total_bytes(overflow_plan) == std::numeric_limits<uint64_t>::max());
    }
}

void test_randomized_fuzz_1500() {
    std::mt19937_64 rng(0x5A4E1300C1AULL);

    const std::vector<kv_cache_dtype> dtypes = {
        kv_cache_dtype::F32,
        kv_cache_dtype::F16,
        kv_cache_dtype::BF16,
        kv_cache_dtype::Q8_0,
        kv_cache_dtype::Q4_0,
        kv_cache_dtype::Q4_1,
        kv_cache_dtype::Q5_0,
        kv_cache_dtype::Q5_1,
        kv_cache_dtype::IQ4_NL,
        kv_cache_dtype::FP8_E4M3,
    };
    const std::vector<int32_t> heads = { 1, 2, 4, 8 };
    const std::vector<int32_t> dims  = { 32, 64, 128 };
    const std::vector<uint64_t> wins = { 128, 512, 1024, 4096 };

    int valid_count   = 0;
    int invalid_count = 0;

    for (int trial = 0; trial < 1500; ++trial) {
        const int32_t n_layers = 1 + static_cast<int32_t>(rng() % 24);
        const uint64_t ctx_len = 128ULL * (1ULL + (rng() % 32));
        const bool force_valid = (trial % 3 == 0);

        std::vector<kv_layer_spec> layers(static_cast<size_t>(n_layers));
        std::vector<int32_t> map(static_cast<size_t>(n_layers), 0);

        if (force_valid) {
            const kv_layer_spec base{
                heads[rng() % heads.size()],
                dims[rng() % dims.size()],
                dims[rng() % dims.size()],
                dtypes[rng() % dtypes.size()],
                false,
                0,
            };
            std::vector<int32_t> producers;
            for (int32_t l = 0; l < n_layers; ++l) {
                kv_layer_spec s = base;
                if ((rng() % 2) == 0) {
                    s.is_sliding_window = true;
                    s.window_size       = wins[rng() % wins.size()];
                }
                layers[static_cast<size_t>(l)] = s;

                // Try attaching to an existing compatible producer.
                std::vector<int32_t> compat;
                const uint64_t c_win = s.is_sliding_window
                        ? (s.window_size < ctx_len ? s.window_size : ctx_len)
                        : ctx_len;
                for (int32_t p : producers) {
                    const auto & ps = layers[static_cast<size_t>(p)];
                    const uint64_t p_win = ps.is_sliding_window
                            ? (ps.window_size < ctx_len ? ps.window_size : ctx_len)
                            : ctx_len;
                    if (p_win >= c_win) {
                        compat.push_back(p);
                    }
                }
                if (!compat.empty() && (rng() % 2) == 0) {
                    map[static_cast<size_t>(l)] = compat[rng() % compat.size()];
                } else {
                    map[static_cast<size_t>(l)] = l;
                    producers.push_back(l);
                }
            }
        } else {
            // Unrestricted random specs and producer indices to exercise rejections.
            for (int32_t l = 0; l < n_layers; ++l) {
                kv_layer_spec s;
                s.n_kv_heads        = heads[rng() % heads.size()];
                s.head_dim_k        = dims[rng() % dims.size()];
                s.head_dim_v        = dims[rng() % dims.size()];
                s.kv_dtype          = dtypes[rng() % dtypes.size()];
                s.is_sliding_window = (rng() % 2) == 0;
                s.window_size       = s.is_sliding_window ? wins[rng() % wins.size()] : 0;
                layers[static_cast<size_t>(l)] = s;

                const int32_t roll = static_cast<int32_t>(rng() % 10);
                if (roll < 4) {
                    map[static_cast<size_t>(l)] = l;
                } else if (roll < 8) {
                    map[static_cast<size_t>(l)] = static_cast<int32_t>(rng() % static_cast<uint64_t>(n_layers));
                } else if (roll == 8) {
                    map[static_cast<size_t>(l)] = -1;
                } else {
                    map[static_cast<size_t>(l)] = n_layers + 1;
                }
            }
        }

        const auto plan = validate_crosslayer_kv_plan(layers, map, ctx_len);
        if (force_valid) {
            CHECK(plan.valid);
        }

        if (plan.valid) {
            ++valid_count;
            CHECK(plan.status == kv_plan_status::OK);
            CHECK(plan.physical_kv_layers >= 1 && plan.physical_kv_layers <= n_layers);
            CHECK(plan.physical_producers.size() == static_cast<size_t>(plan.physical_kv_layers));
            CHECK(plan.shared_kv_bytes <= plan.unshared_swa_kv_bytes);
            CHECK(plan.unshared_swa_kv_bytes <= plan.standard_kv_bytes);
            CHECK(plan.saved_kv_bytes == plan.standard_kv_bytes - plan.shared_kv_bytes);
            CHECK(plan.kv_reduction_ratio >= 1.0 - 1e-12);
            CHECK(plan.sharing_reduction_ratio >= 1.0 - 1e-12);
            CHECK(checkpoint_total_bytes(plan) == plan.shared_kv_bytes);

            int32_t total_consumers = 0;
            for (int32_t c : plan.slot_consumer_counts) {
                CHECK(c >= 1);
                total_consumers += c;
            }
            CHECK(total_consumers == n_layers);

            for (int32_t l = 0; l < n_layers; ++l) {
                const int32_t p = plan.producer_layer_of[static_cast<size_t>(l)];
                CHECK(p >= 0 && p <= l);
                CHECK(plan.producer_layer_of[static_cast<size_t>(p)] == p);
                CHECK(plan.checkpoint_slot_map[static_cast<size_t>(l)] ==
                      plan.checkpoint_slot_map[static_cast<size_t>(p)]);
            }
        } else {
            ++invalid_count;
            CHECK(plan.status != kv_plan_status::OK);
            CHECK(!plan.error.empty());
        }
    }

    CHECK(valid_count >= 500);
    CHECK(invalid_count > 0);
}

} // namespace

int main() {
    test_yoco_topology();
    test_cla_topology();
    test_hybrid_swa_topology();
    test_quantized_kv_byte_math();
    test_checkpoint_slot_deduplication();
    test_fail_closed_validation();
    test_randomized_fuzz_1500();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: %d / %d checks passed (including 1500-case fuzz)\n", g_checks, g_checks);
    return 0;
}
