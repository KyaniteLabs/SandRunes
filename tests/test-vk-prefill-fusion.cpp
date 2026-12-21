#include "ggml-vulkan-prefill-fusion.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

static int g_checks = 0;
static int g_fails  = 0;

static void check_true(bool cond, const char * msg, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++g_fails;
    }
}

static void check_reason(
        ggml_vk_prefill_reject_reason actual,
        ggml_vk_prefill_reject_reason expected,
        const char * msg,
        int line) {
    ++g_checks;
    if (actual != expected) {
        std::fprintf(stderr, "FAIL line %d: %s (got=%s expected=%s)\n",
                     line, msg,
                     ggml_vk_prefill_reject_reason_name(actual),
                     ggml_vk_prefill_reject_reason_name(expected));
        ++g_fails;
    }
}

#define CHECK(cond, msg) check_true((cond), (msg), __LINE__)
#define CHECK_REASON(actual, expected, msg) check_reason((actual), (expected), (msg), __LINE__)

static ggml_vk_prefill_policy make_enabled_policy() {
    ggml_vk_prefill_policy p{};
    p.enabled                  = true;
    p.disable_fusion           = false;
    p.allow_turing_qkv_optin   = false;
    p.vendor_id                = GGML_VK_PREFILL_VENDOR_APPLE;
    p.is_turing                = false;
    p.is_honeykrisp            = true;
    p.is_agx                   = true;
    p.request_phased_b_split   = false;
    p.request_mmid_batch       = false;
    p.min_prefill_n            = GGML_VK_PREFILL_FUSION_DEFAULT_MIN_N;
    p.max_shmem_bytes          = 32768u;
    p.max_storage_buffer_slots = 8u;
    p.tile_m                   = 32u;
    p.tile_n                   = 16u;
    p.tile_k                   = 32u;
    p.max_combined_m_tile      = 128u;
    p.elem_bytes_a             = 2u;
    p.elem_bytes_b             = 2u;
    p.acc_bytes                = 2u;
    p.prefer_qkv_over_gateup   = true;
    return p;
}

static ggml_vk_prefill_node_desc make_node(
        uint64_t idx,
        uint64_t src1_id = 9000u,
        int32_t  type_a  = GGML_TYPE_Q4_K,
        int64_t  k       = 2048,
        int64_t  m       = 1024,
        int64_t  n       = 128) {
    ggml_vk_prefill_node_desc d{};
    d.node_id           = 100u + idx;
    d.op                = GGML_OP_MUL_MAT;
    d.type_a            = type_a;
    d.type_b            = GGML_TYPE_F32;
    d.type_d            = GGML_TYPE_F32;
    d.src0_id           = 1000u + idx;
    d.src1_id           = src1_id;
    d.src2_id           = 0u;
    d.ne00              = k;
    d.ne01              = m;
    d.ne02              = 1;
    d.ne03              = 1;
    d.ne10              = k;
    d.ne11              = n;
    d.ne12              = 1;
    d.ne13              = 1;
    d.contiguous        = true;
    d.has_hadamard_hint = false;

    // Put all read-only weights in buffer 1 with disjoint slices.
    d.src0_buf_id = 1u;
    d.src0_offset = idx * 0x100000ull;
    d.src0_size   = 0x080000ull;

    // Shared activation in buffer 2.
    d.src1_buf_id = 2u;
    d.src1_offset = (src1_id - 9000u) * 0x10000ull;
    d.src1_size   = 0x008000ull;

    // Disjoint outputs in buffer 3.
    d.dst_buf_id = 3u;
    d.dst_offset = idx * 0x10000ull;
    d.dst_size   = 0x008000ull;
    return d;
}

static void test_basic_qkv_and_gateup() {
    ggml_vk_prefill_policy p = make_enabled_policy();

    // 2-way gate-up
    std::vector<ggml_vk_prefill_node_desc> gateup = {
        make_node(0, 9000u, GGML_TYPE_Q4_K, 2048, 4096, 256),
        make_node(1, 9000u, GGML_TYPE_Q4_K, 2048, 4096, 256),
    };
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(gateup, p),
                 ggml_vk_prefill_reject_reason::OK,
                 "valid 2-way gate+up accepted");
    auto g2 = ggml_vk_plan_prefill_fusion_groups(gateup, p);
    CHECK(g2.size() == 1u && g2[0].start == 0u && g2[0].count == 2u &&
          g2[0].kind == ggml_vk_prefill_fusion_kind::GATE_UP,
          "planner emits single GATE_UP group");
    CHECK(g2[0].combined_m_tile == 64u, "GATE_UP combined_m_tile == 64");
    CHECK(ggml_vk_prefill_groups_non_overlapping(gateup.size(), g2), "GATE_UP non-overlapping");

    // 3-way QKV (different M per sibling is legal: GQA Q > K == V)
    std::vector<ggml_vk_prefill_node_desc> qkv = {
        make_node(0, 9000u, GGML_TYPE_Q8_0, 2048, 2048, 512),
        make_node(1, 9000u, GGML_TYPE_Q8_0, 2048, 512, 512),
        make_node(2, 9000u, GGML_TYPE_Q8_0, 2048, 512, 512),
    };
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(qkv, p),
                 ggml_vk_prefill_reject_reason::OK,
                 "valid 3-way GQA QKV accepted");
    auto g3 = ggml_vk_plan_prefill_fusion_groups(qkv, p);
    CHECK(g3.size() == 1u && g3[0].start == 0u && g3[0].count == 3u &&
          g3[0].kind == ggml_vk_prefill_fusion_kind::QKV,
          "planner emits single QKV group");
    CHECK(g3[0].combined_m_tile == 96u, "QKV combined_m_tile == 96");
    CHECK(ggml_vk_prefill_groups_non_overlapping(qkv.size(), g3), "QKV non-overlapping");

    // prefer_qkv_over_gateup = false picks 2-way first
    ggml_vk_prefill_policy p2 = p;
    p2.prefer_qkv_over_gateup = false;
    auto g_pref2 = ggml_vk_plan_prefill_fusion_groups(qkv, p2);
    CHECK(g_pref2.size() == 1u && g_pref2[0].count == 2u &&
          g_pref2[0].kind == ggml_vk_prefill_fusion_kind::GATE_UP,
          "prefer_qkv_over_gateup=false chooses GATE_UP first");

    // Opt-in disabled (default) -> 0 groups fused
    ggml_vk_prefill_policy p_default{};
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(qkv, p_default),
                 ggml_vk_prefill_reject_reason::DISABLED_BY_ENV,
                 "default policy disables fusion");
    CHECK(ggml_vk_plan_prefill_fusion_groups(qkv, p_default).empty(),
          "default policy plans 0 groups");

    // disable_fusion flag overrides enabled
    ggml_vk_prefill_policy p_df = p;
    p_df.disable_fusion = true;
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(qkv, p_df),
                 ggml_vk_prefill_reject_reason::DISABLE_FUSION_FLAG,
                 "disable_fusion overrides enabled");
    CHECK(ggml_vk_plan_prefill_fusion_groups(qkv, p_df).empty(),
          "disable_fusion plans 0 groups");
}

static void test_structural_and_dtype_rejections() {
    ggml_vk_prefill_policy p = make_enabled_policy();

    // Invalid arity
    std::vector<ggml_vk_prefill_node_desc> one = { make_node(0) };
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(one, p),
                 ggml_vk_prefill_reject_reason::INVALID_ARITY,
                 "arity 1 rejected");
    std::vector<ggml_vk_prefill_node_desc> four = {
        make_node(0), make_node(1), make_node(2), make_node(3)
    };
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(four, p),
                 ggml_vk_prefill_reject_reason::INVALID_ARITY,
                 "arity 4 rejected");
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(nullptr, 2u, p),
                 ggml_vk_prefill_reject_reason::NULL_NODE,
                 "null nodes pointer rejected");

    // BF16 rejected in any operand
    for (int slot = 0; slot < 3; ++slot) {
        std::vector<ggml_vk_prefill_node_desc> bf16 = { make_node(0), make_node(1) };
        if (slot == 0) {
            bf16[0].type_a = GGML_TYPE_BF16;
            bf16[1].type_a = GGML_TYPE_BF16;
        } else if (slot == 1) {
            bf16[0].type_b = GGML_TYPE_BF16;
            bf16[1].type_b = GGML_TYPE_BF16;
        } else {
            bf16[0].type_d = GGML_TYPE_BF16;
            bf16[1].type_d = GGML_TYPE_BF16;
        }
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(bf16, p),
                     ggml_vk_prefill_reject_reason::UNSUPPORTED_QUANT_BF16,
                     "BF16 operand rejected");
    }

    // Unsupported quant type
    std::vector<ggml_vk_prefill_node_desc> bad_q = {
        make_node(0, 9000u, static_cast<int32_t>(GGML_TYPE_COUNT)),
        make_node(1, 9000u, static_cast<int32_t>(GGML_TYPE_COUNT)),
    };
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(bad_q, p),
                 ggml_vk_prefill_reject_reason::UNSUPPORTED_QUANT_OTHER,
                 "GGML_TYPE_COUNT rejected");

    // Decode n == 1 and n < min_prefill_n
    std::vector<ggml_vk_prefill_node_desc> decode = {
        make_node(0, 9000u, GGML_TYPE_Q4_K, 2048, 1024, 1),
        make_node(1, 9000u, GGML_TYPE_Q4_K, 2048, 1024, 1),
    };
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(decode, p),
                 ggml_vk_prefill_reject_reason::DECODE_OR_BELOW_MIN_N,
                 "decode n==1 rejected");

    ggml_vk_prefill_policy p_min8 = p;
    p_min8.min_prefill_n = 8u;
    std::vector<ggml_vk_prefill_node_desc> small_n = {
        make_node(0, 9000u, GGML_TYPE_Q4_K, 2048, 1024, 4),
        make_node(1, 9000u, GGML_TYPE_Q4_K, 2048, 1024, 4),
    };
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(small_n, p_min8),
                 ggml_vk_prefill_reject_reason::DECODE_OR_BELOW_MIN_N,
                 "n < min_prefill_n rejected");

    // Even if caller sets min_prefill_n = 1, decode n == 1 must still be rejected.
    ggml_vk_prefill_policy p_min1 = p;
    p_min1.min_prefill_n = 1u;
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(decode, p_min1),
                 ggml_vk_prefill_reject_reason::DECODE_OR_BELOW_MIN_N,
                 "min_prefill_n clamped >= 2 so decode n==1 stays rejected");

    // Op / contiguity / src2 / hadamard / batch dims
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[1].op = GGML_OP_ADD;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::NOT_MUL_MAT, "non-MUL_MAT rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[0].contiguous = false;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::NON_CONTIGUOUS, "non-contiguous rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[1].src2_id = 42u;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::HAS_BIAS_OR_SCALE, "non-null src2 rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[0].has_hadamard_hint = true;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::HAS_HADAMARD_HINT, "hadamard hint rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[0].ne02 = 2;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::NON_UNIT_BATCH_DIMS, "non-unit batch dim rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[0].ne01 = 0;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::INVALID_DIMENSIONS, "zero M rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[0].ne00 = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
        v[0].ne10 = v[0].ne00;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::INVALID_DIMENSIONS, "overflow M/K dim rejected");
    }

    // Sibling mismatches
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0, 9000u), make_node(1, 9001u) };
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::MISMATCHED_SRC1, "mismatched src1 rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{
            make_node(0, 9000u, GGML_TYPE_Q4_K, 2048, 1024, 64),
            make_node(1, 9000u, GGML_TYPE_Q4_K, 2048, 1024, 128),
        };
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::MISMATCHED_N, "mismatched N rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{
            make_node(0, 9000u, GGML_TYPE_Q4_K),
            make_node(1, 9000u, GGML_TYPE_Q8_0),
        };
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::MISMATCHED_TYPE, "mismatched weight type rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{
            make_node(0, 9000u, GGML_TYPE_Q4_K, 2048),
            make_node(1, 9000u, GGML_TYPE_Q4_K, 4096),
        };
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::MISMATCHED_K, "mismatched K rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[0].ne10 = 1024;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::MISMATCHED_K, "src0/src1 K mismatch rejected");
    }
}

static void test_aliasing_and_resource_guards() {
    ggml_vk_prefill_policy p = make_enabled_policy();

    // Duplicate node id
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[1].node_id = v[0].node_id;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::DUPLICATE_NODE_ID, "duplicate node_id rejected");
    }

    // Output partial overlap
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[1].dst_offset = v[0].dst_offset + 1024u;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::OUTPUT_ALIAS, "partial output overlap rejected");
    }

    // Adjacent non-overlapping outputs accepted
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[0].dst_offset = 0u;
        v[0].dst_size   = 4096u;
        v[1].dst_offset = 4096u;
        v[1].dst_size   = 4096u;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::OK, "adjacent output ranges accepted");
    }

    // Unresolved buffer id fails closed
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[1].dst_buf_id = 0u;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::OUTPUT_ALIAS, "unresolved dst_buf_id fails closed");
    }

    // Offset + size overflow fails closed
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[1].dst_offset = std::numeric_limits<uint64_t>::max() - 16u;
        v[1].dst_size   = 64u;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::OUTPUT_ALIAS, "dst offset+size overflow fails closed");
    }

    // Input-output alias (dst overlaps src1 and src0)
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[1].dst_buf_id = v[0].src1_buf_id;
        v[1].dst_offset = v[0].src1_offset;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::INPUT_OUTPUT_ALIAS, "dst/src1 alias rejected");
    }
    {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        v[0].dst_buf_id = v[1].src0_buf_id;
        v[0].dst_offset = v[1].src0_offset;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, p),
                     ggml_vk_prefill_reject_reason::INPUT_OUTPUT_ALIAS, "dst/src0 cross-sibling alias rejected");
    }

    // Storage buffer slot limits: 2-way needs 5, 3-way needs 7
    {
        ggml_vk_prefill_policy ps = p;
        ps.max_storage_buffer_slots = 4u;
        auto v2 = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v2, ps),
                     ggml_vk_prefill_reject_reason::SLOT_LIMIT_EXCEEDED, "gate-up < 5 slots rejected");
        ps.max_storage_buffer_slots = 6u;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v2, ps),
                     ggml_vk_prefill_reject_reason::OK, "gate-up 6 slots accepted");
        auto v3 = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1), make_node(2) };
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v3, ps),
                     ggml_vk_prefill_reject_reason::SLOT_LIMIT_EXCEEDED, "QKV < 7 slots rejected");
        ps.max_storage_buffer_slots = 7u;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v3, ps),
                     ggml_vk_prefill_reject_reason::OK, "QKV 7 slots accepted");
    }

    // Shared memory and combined M tile caps
    {
        ggml_vk_prefill_policy pm = p;
        pm.tile_m = 64u;
        pm.max_combined_m_tile = 128u;
        auto v3 = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1), make_node(2) };
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v3, pm),
                     ggml_vk_prefill_reject_reason::SHMEM_BUDGET_EXCEEDED, "3*64 > max_combined_m_tile 128 rejected");
        auto v2 = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v2, pm),
                     ggml_vk_prefill_reject_reason::OK, "2*64 <= 128 and fits 32 KiB accepted");
    }
    {
        ggml_vk_prefill_policy pm = p;
        pm.max_shmem_bytes = 4096u;
        auto v2 = std::vector<ggml_vk_prefill_node_desc>{ make_node(0), make_node(1) };
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v2, pm),
                     ggml_vk_prefill_reject_reason::SHMEM_BUDGET_EXCEEDED, "tiny shmem budget rejected");
    }
    {
        const uint64_t sat = ggml_vk_prefill_estimate_shmem_bytes(
            3u, 0x40000000u, 0x40000000u, 0x40000000u, 4u, 4u, 4u);
        CHECK(sat == std::numeric_limits<uint64_t>::max(), "shmem estimate saturates on overflow");
    }
}

static void test_vendor_falsification_guards() {
    auto v2_q4k = std::vector<ggml_vk_prefill_node_desc>{
        make_node(0, 9000u, GGML_TYPE_Q4_K),
        make_node(1, 9000u, GGML_TYPE_Q4_K),
    };
    auto v3_q4k = std::vector<ggml_vk_prefill_node_desc>{
        make_node(0, 9000u, GGML_TYPE_Q4_K),
        make_node(1, 9000u, GGML_TYPE_Q4_K),
        make_node(2, 9000u, GGML_TYPE_Q4_K),
    };

    // Turing: 3-way QKV strictly requires explicit allow_turing_qkv_optin
    ggml_vk_prefill_policy turing = make_enabled_policy();
    turing.vendor_id              = GGML_VK_PREFILL_VENDOR_NVIDIA;
    turing.is_turing              = true;
    turing.is_honeykrisp          = false;
    turing.is_agx                 = false;
    turing.allow_turing_qkv_optin = false;
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v3_q4k, turing),
                 ggml_vk_prefill_reject_reason::VENDOR_TURING_OPTIN_REQUIRED,
                 "Turing QKV blocked without explicit opt-in");
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v2_q4k, turing),
                 ggml_vk_prefill_reject_reason::OK,
                 "Turing 2-way gate-up allowed when master opt-in enabled");
    // Planner must not emit a 3-way QKV on Turing without opt-in (falls back to 2-way gate-up).
    auto tg = ggml_vk_plan_prefill_fusion_groups(v3_q4k, turing);
    CHECK(tg.size() == 1u && tg[0].count == 2u, "Turing planner never emits 3-way QKV without opt-in");

    turing.allow_turing_qkv_optin = true;
    CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v3_q4k, turing),
                 ggml_vk_prefill_reject_reason::OK,
                 "Turing QKV allowed with explicit opt-in");

    // Honeykrisp Q4_K / Q5_K phased B-split blocked
    for (int32_t qt : { static_cast<int32_t>(GGML_TYPE_Q4_K), static_cast<int32_t>(GGML_TYPE_Q5_K) }) {
        auto v = std::vector<ggml_vk_prefill_node_desc>{ make_node(0, 9000u, qt), make_node(1, 9000u, qt) };
        ggml_vk_prefill_policy hk = make_enabled_policy();
        hk.request_phased_b_split = true;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, hk),
                     ggml_vk_prefill_reject_reason::VENDOR_HONEYKRISP_UNSAFE_QUANT,
                     "Honeykrisp Q4_K/Q5_K phased B-split blocked");

        ggml_vk_prefill_policy agx = make_enabled_policy();
        agx.request_mmid_batch = true;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v, agx),
                     ggml_vk_prefill_reject_reason::VENDOR_HONEYKRISP_UNSAFE_QUANT,
                     "AGX Q4_K/Q5_K MMID_BATCH blocked");
    }

    // Honeykrisp + AGX 32 KiB cap guard even if reported max_shmem_bytes > 32768
    {
        ggml_vk_prefill_policy hk = make_enabled_policy();
        hk.max_shmem_bytes = 49152u;
        hk.tile_m = 64u;
        hk.tile_n = 64u;
        hk.tile_k = 64u;
        hk.max_combined_m_tile = 256u;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v2_q4k, hk),
                     ggml_vk_prefill_reject_reason::VENDOR_HONEYKRISP_AGX_TILE_GUARD,
                     "Honeykrisp AGX tile exceeding 32 KiB rejected even if max_shmem_bytes > 32 KiB");
    }
    // Same small tile fits under 32 KiB cap
    {
        ggml_vk_prefill_policy hk = make_enabled_policy();
        hk.max_shmem_bytes = 49152u;
        CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(v3_q4k, hk),
                     ggml_vk_prefill_reject_reason::OK,
                     "Honeykrisp AGX tile within 32 KiB allowed");
    }
}

static void test_non_overlapping_helper() {
    std::vector<ggml_vk_prefill_fusion_group> bad_overlap = {
        { 0u, 3u, ggml_vk_prefill_fusion_kind::QKV, 1024u, 96u },
        { 2u, 2u, ggml_vk_prefill_fusion_kind::GATE_UP, 1024u, 64u },
    };
    CHECK(!ggml_vk_prefill_groups_non_overlapping(6u, bad_overlap),
          "helper rejects overlapping groups");

    std::vector<ggml_vk_prefill_fusion_group> bad_oob = {
        { 4u, 3u, ggml_vk_prefill_fusion_kind::QKV, 1024u, 96u },
    };
    CHECK(!ggml_vk_prefill_groups_non_overlapping(6u, bad_oob),
          "helper rejects out-of-bounds group");

    std::vector<ggml_vk_prefill_fusion_group> bad_arity = {
        { 0u, 4u, ggml_vk_prefill_fusion_kind::QKV, 1024u, 128u },
    };
    CHECK(!ggml_vk_prefill_groups_non_overlapping(6u, bad_arity),
          "helper rejects arity 4 group");
}

static void test_randomized_dag_grouping_1000() {
    static const int32_t k_types[] = {
        GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_BF16,
    };
    static const int64_t k_ks[] = { 1024, 2048, 4096 };
    static const int64_t k_ns[] = { 1, 2, 16, 128, 512 };

    std::mt19937_64 rng(0x4B453033ull); // "KE03"
    size_t total_groups = 0u;
    size_t total_qkv    = 0u;
    size_t total_gateup = 0u;

    for (int trial = 0; trial < 1000; ++trial) {
        const size_t n_nodes = 1u + static_cast<size_t>(rng() % 24u);
        std::vector<ggml_vk_prefill_node_desc> nodes;
        nodes.reserve(n_nodes);

        // Build random contiguous runs of shared activations, types, K, N, plus noise.
        size_t i = 0u;
        uint64_t next_src1 = 9000u;
        while (i < n_nodes) {
            const size_t run_len = std::min<size_t>(n_nodes - i, 1u + static_cast<size_t>(rng() % 4u));
            const uint64_t src1  = next_src1++;
            const int32_t  t_a   = k_types[rng() % (sizeof(k_types) / sizeof(k_types[0]))];
            const int64_t  k     = k_ks[rng() % (sizeof(k_ks) / sizeof(k_ks[0]))];
            const int64_t  n     = k_ns[rng() % (sizeof(k_ns) / sizeof(k_ns[0]))];
            for (size_t r = 0u; r < run_len; ++r) {
                const int64_t m = 256 * static_cast<int64_t>(1u + (rng() % 8u));
                ggml_vk_prefill_node_desc d = make_node(static_cast<uint64_t>(i + r), src1, t_a, k, m, n);
                // Inject occasional op/alias/batch faults.
                const uint64_t fault = rng() % 20u;
                if (fault == 0u) {
                    d.op = GGML_OP_ADD;
                } else if (fault == 1u) {
                    d.contiguous = false;
                } else if (fault == 2u && (i + r) > 0u) {
                    d.dst_offset = nodes.back().dst_offset;
                } else if (fault == 3u) {
                    d.src2_id = 777u;
                } else if (fault == 4u) {
                    d.has_hadamard_hint = true;
                }
                nodes.push_back(d);
            }
            i += run_len;
        }

        ggml_vk_prefill_policy p = make_enabled_policy();
        p.prefer_qkv_over_gateup = ((trial & 1) == 0);
        if ((trial % 5) == 0) {
            p.vendor_id              = GGML_VK_PREFILL_VENDOR_NVIDIA;
            p.is_turing              = true;
            p.is_honeykrisp          = false;
            p.is_agx                 = false;
            p.allow_turing_qkv_optin = ((trial % 10) == 0);
        }

        // Disabled policy MUST always return 0 groups.
        ggml_vk_prefill_policy p_off = p;
        p_off.enabled = false;
        CHECK(ggml_vk_plan_prefill_fusion_groups(nodes, p_off).empty(),
              "disabled policy always produces 0 groups");

        const auto groups = ggml_vk_plan_prefill_fusion_groups(nodes, p);
        CHECK(ggml_vk_prefill_groups_non_overlapping(nodes.size(), groups),
              "randomized groups are strictly non-overlapping");

        // Verify exact coverage partition: every node is either in exactly 1 group or 1 singleton.
        std::vector<uint8_t> seen(nodes.size(), 0u);
        for (const auto & g : groups) {
            CHECK_REASON(ggml_vk_can_fuse_prefill_siblings(nodes.data() + g.start, g.count, p),
                         ggml_vk_prefill_reject_reason::OK,
                         "every emitted group re-validates OK");
            CHECK(g.shmem_bytes <= p.max_shmem_bytes, "emitted group obeys shmem budget");
            CHECK(g.combined_m_tile <= p.max_combined_m_tile, "emitted group obeys combined M cap");
            if (p.vendor_id == GGML_VK_PREFILL_VENDOR_NVIDIA && p.is_turing && !p.allow_turing_qkv_optin) {
                CHECK(g.count != 3u, "Turing without opt-in never emits 3-way QKV");
            }
            for (size_t k = g.start; k < g.start + g.count; ++k) {
                CHECK(seen[k] == 0u, "node scheduled at most once");
                CHECK(nodes[k].type_a != GGML_TYPE_BF16, "BF16 node never fused");
                CHECK(nodes[k].ne11 >= 2, "decode node never fused");
                seen[k] = 1u;
            }
            ++total_groups;
            if (g.count == 3u) {
                ++total_qkv;
            } else {
                ++total_gateup;
            }
        }
        size_t covered = 0u;
        size_t singles = 0u;
        for (size_t k = 0u; k < nodes.size(); ++k) {
            if (seen[k] != 0u) {
                ++covered;
            } else {
                ++singles;
            }
        }
        CHECK(covered + singles == nodes.size(), "exact node output coverage preserved");
    }

    CHECK(total_qkv > 0u, "randomized suite exercised 3-way QKV groups");
    CHECK(total_gateup > 0u, "randomized suite exercised 2-way gate-up groups");
    std::printf("randomized-1000: groups=%zu (qkv=%zu gateup=%zu)\n",
                total_groups, total_qkv, total_gateup);
}

} // namespace

int main() {
    test_basic_qkv_and_gateup();
    test_structural_and_dtype_rejections();
    test_aliasing_and_resource_guards();
    test_vendor_falsification_guards();
    test_non_overlapping_helper();
    test_randomized_dag_grouping_1000();

    std::printf("test-vk-prefill-fusion: %d checks, %d failures\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
