#pragma once

// KE-03: Opt-in prefill QKV (3-way) and gate-up (2-way) MUL_MAT sibling fusion
// eligibility checks, vendor/quant/tile/shared-memory guards, and non-overlapping
// contiguous group planner.
//
// Strictly gated behind GGML_VK_ENABLE_PREFILL_QKV_GATEUP=1 (default off).
// Preserves all AGENTS.md and COMPUTE-MULTIPLIERS.md falsification guards:
//   - Fused 3-output QKV stays opt-in on NVIDIA Turing (never default-on).
//   - Never enables Q4_K/Q5_K phased B-split on Honeykrisp.
//   - Never enables Q4_K/Q5_K MMID_BATCH on AGX.
//   - Never enables GGML_TYPE_BF16 prefill fusion or alters AGX 16-warp 128x128 BK=64 invariants.
//   - Delegates decode (n == 1) to existing decode fused MMV paths.

#include "ggml.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

static constexpr uint32_t GGML_VK_PREFILL_FUSION_DEFAULT_MIN_N = 2u;
static constexpr uint32_t GGML_VK_PREFILL_FUSION_MAX_SIBLINGS  = 3u;

static constexpr uint32_t GGML_VK_PREFILL_VENDOR_AMD    = 0x1002u;
static constexpr uint32_t GGML_VK_PREFILL_VENDOR_APPLE  = 0x106bu;
static constexpr uint32_t GGML_VK_PREFILL_VENDOR_INTEL  = 0x8086u;
static constexpr uint32_t GGML_VK_PREFILL_VENDOR_NVIDIA = 0x10deu;

enum class ggml_vk_prefill_fusion_kind : uint8_t {
    NONE    = 0,
    GATE_UP = 2,
    QKV     = 3,
};

enum class ggml_vk_prefill_reject_reason : uint8_t {
    OK = 0,
    DISABLED_BY_ENV,
    DISABLE_FUSION_FLAG,
    INVALID_ARITY,
    NULL_NODE,
    NOT_MUL_MAT,
    NON_CONTIGUOUS,
    HAS_BIAS_OR_SCALE,
    HAS_HADAMARD_HINT,
    UNSUPPORTED_QUANT_BF16,
    UNSUPPORTED_QUANT_OTHER,
    DECODE_OR_BELOW_MIN_N,
    NON_UNIT_BATCH_DIMS,
    MISMATCHED_SRC1,
    MISMATCHED_N,
    MISMATCHED_TYPE,
    MISMATCHED_K,
    INVALID_DIMENSIONS,
    DUPLICATE_NODE_ID,
    OUTPUT_ALIAS,
    INPUT_OUTPUT_ALIAS,
    SHMEM_BUDGET_EXCEEDED,
    SLOT_LIMIT_EXCEEDED,
    VENDOR_TURING_OPTIN_REQUIRED,
    VENDOR_HONEYKRISP_UNSAFE_QUANT,
    VENDOR_HONEYKRISP_AGX_TILE_GUARD,
};

static inline const char * ggml_vk_prefill_reject_reason_name(ggml_vk_prefill_reject_reason reason) {
    switch (reason) {
        case ggml_vk_prefill_reject_reason::OK:                               return "ok";
        case ggml_vk_prefill_reject_reason::DISABLED_BY_ENV:                  return "disabled_by_env";
        case ggml_vk_prefill_reject_reason::DISABLE_FUSION_FLAG:              return "disable_fusion_flag";
        case ggml_vk_prefill_reject_reason::INVALID_ARITY:                    return "invalid_arity";
        case ggml_vk_prefill_reject_reason::NULL_NODE:                        return "null_node";
        case ggml_vk_prefill_reject_reason::NOT_MUL_MAT:                      return "not_mul_mat";
        case ggml_vk_prefill_reject_reason::NON_CONTIGUOUS:                   return "non_contiguous";
        case ggml_vk_prefill_reject_reason::HAS_BIAS_OR_SCALE:                return "has_bias_or_scale";
        case ggml_vk_prefill_reject_reason::HAS_HADAMARD_HINT:                return "has_hadamard_hint";
        case ggml_vk_prefill_reject_reason::UNSUPPORTED_QUANT_BF16:           return "unsupported_quant_bf16";
        case ggml_vk_prefill_reject_reason::UNSUPPORTED_QUANT_OTHER:          return "unsupported_quant_other";
        case ggml_vk_prefill_reject_reason::DECODE_OR_BELOW_MIN_N:            return "decode_or_below_min_n";
        case ggml_vk_prefill_reject_reason::NON_UNIT_BATCH_DIMS:              return "non_unit_batch_dims";
        case ggml_vk_prefill_reject_reason::MISMATCHED_SRC1:                  return "mismatched_src1";
        case ggml_vk_prefill_reject_reason::MISMATCHED_N:                     return "mismatched_n";
        case ggml_vk_prefill_reject_reason::MISMATCHED_TYPE:                  return "mismatched_type";
        case ggml_vk_prefill_reject_reason::MISMATCHED_K:                     return "mismatched_k";
        case ggml_vk_prefill_reject_reason::INVALID_DIMENSIONS:               return "invalid_dimensions";
        case ggml_vk_prefill_reject_reason::DUPLICATE_NODE_ID:                return "duplicate_node_id";
        case ggml_vk_prefill_reject_reason::OUTPUT_ALIAS:                     return "output_alias";
        case ggml_vk_prefill_reject_reason::INPUT_OUTPUT_ALIAS:               return "input_output_alias";
        case ggml_vk_prefill_reject_reason::SHMEM_BUDGET_EXCEEDED:            return "shmem_budget_exceeded";
        case ggml_vk_prefill_reject_reason::SLOT_LIMIT_EXCEEDED:              return "slot_limit_exceeded";
        case ggml_vk_prefill_reject_reason::VENDOR_TURING_OPTIN_REQUIRED:     return "vendor_turing_optin_required";
        case ggml_vk_prefill_reject_reason::VENDOR_HONEYKRISP_UNSAFE_QUANT:   return "vendor_honeykrisp_unsafe_quant";
        case ggml_vk_prefill_reject_reason::VENDOR_HONEYKRISP_AGX_TILE_GUARD: return "vendor_honeykrisp_agx_tile_guard";
    }
    return "unknown";
}

struct ggml_vk_prefill_policy {
    // Master opt-in gate (GGML_VK_ENABLE_PREFILL_QKV_GATEUP=1). Default false.
    bool enabled = false;
    // Honors GGML_VK_DISABLE_FUSION=1.
    bool disable_fusion = false;
    // Explicit opt-in for 3-output QKV on NVIDIA Turing (GGML_VK_ENABLE_PREFILL_QKV_TURING=1).
    // Never enabled by default due to Turing standalone DP4A timestamp advantage.
    bool allow_turing_qkv_optin = false;

    uint32_t vendor_id = 0u;
    bool is_turing     = false;
    bool is_honeykrisp = false;
    bool is_agx        = false;

    // Falsification guards: must remain false for Q4_K/Q5_K on Honeykrisp/AGX.
    bool request_phased_b_split = false;
    bool request_mmid_batch     = false;

    // Prefill threshold: n == 1 (decode) always delegates to existing fused MMV.
    uint32_t min_prefill_n = GGML_VK_PREFILL_FUSION_DEFAULT_MIN_N;

    // Hardware resource budgets.
    uint32_t max_shmem_bytes          = 32768u;
    uint32_t max_storage_buffer_slots = 8u;

    // Tile geometry used to compute conservative combined M and shared-memory footprint.
    uint32_t tile_m              = 32u;
    uint32_t tile_n              = 16u;
    uint32_t tile_k              = 32u;
    uint32_t max_combined_m_tile = 128u;
    uint32_t elem_bytes_a        = 2u;
    uint32_t elem_bytes_b        = 2u;
    uint32_t acc_bytes           = 2u;

    // Grouping preference: try 3-way QKV before 2-way gate-up.
    bool prefer_qkv_over_gateup = true;
};

struct ggml_vk_prefill_node_desc {
    uint64_t node_id = 0u;
    int32_t  op      = GGML_OP_MUL_MAT;
    int32_t  type_a  = GGML_TYPE_F16;
    int32_t  type_b  = GGML_TYPE_F32;
    int32_t  type_d  = GGML_TYPE_F32;

    uint64_t src0_id = 0u;
    uint64_t src1_id = 0u;
    uint64_t src2_id = 0u;

    int64_t ne00 = 0; // K (src0->ne[0])
    int64_t ne01 = 0; // M (src0->ne[1])
    int64_t ne02 = 1; // src0->ne[2]
    int64_t ne03 = 1; // src0->ne[3]

    int64_t ne10 = 0; // K (src1->ne[0])
    int64_t ne11 = 0; // N (prefill token count)
    int64_t ne12 = 1; // src1->ne[2]
    int64_t ne13 = 1; // src1->ne[3]

    bool contiguous        = true;
    bool has_hadamard_hint = false;

    // Half-open [offset, offset + size) spans for alias checks.
    // buffer_id == 0 means unresolved and always fails closed as overlapping.
    uint64_t src0_buf_id = 0u;
    uint64_t src0_offset = 0u;
    uint64_t src0_size   = 0u;

    uint64_t src1_buf_id = 0u;
    uint64_t src1_offset = 0u;
    uint64_t src1_size   = 0u;

    uint64_t dst_buf_id = 0u;
    uint64_t dst_offset = 0u;
    uint64_t dst_size   = 0u;
};

struct ggml_vk_prefill_fusion_group {
    size_t                       start           = 0u;
    size_t                       count           = 0u;
    ggml_vk_prefill_fusion_kind  kind            = ggml_vk_prefill_fusion_kind::NONE;
    uint64_t                     shmem_bytes     = 0u;
    uint32_t                     combined_m_tile = 0u;
};

static inline bool ggml_vk_prefill_ranges_overlap(
        uint64_t buf_a, uint64_t off_a, uint64_t sz_a,
        uint64_t buf_b, uint64_t off_b, uint64_t sz_b) {
    if (buf_a == 0u || buf_b == 0u) {
        return true;
    }
    if (sz_a == 0u || sz_b == 0u) {
        return true;
    }
    if (sz_a > std::numeric_limits<uint64_t>::max() - off_a ||
        sz_b > std::numeric_limits<uint64_t>::max() - off_b) {
        return true;
    }
    if (buf_a != buf_b) {
        return false;
    }
    const uint64_t end_a = off_a + sz_a;
    const uint64_t end_b = off_b + sz_b;
    return end_a > off_b && end_b > off_a;
}

static inline bool ggml_vk_prefill_is_supported_weight_type(int32_t type_a) {
    switch (type_a) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

static inline uint64_t ggml_vk_prefill_estimate_shmem_bytes(
        uint32_t arity,
        uint32_t tile_m,
        uint32_t tile_n,
        uint32_t tile_k,
        uint32_t elem_bytes_a,
        uint32_t elem_bytes_b,
        uint32_t acc_bytes) {
    if (arity == 0u || tile_m == 0u || tile_n == 0u || tile_k == 0u ||
        elem_bytes_a == 0u || elem_bytes_b == 0u || acc_bytes == 0u) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t umax = std::numeric_limits<uint64_t>::max();
    auto mul_sat = [umax](uint64_t a, uint64_t b) -> uint64_t {
        if (a == 0u || b == 0u) {
            return 0u;
        }
        return (a > umax / b) ? umax : (a * b);
    };
    auto add_sat = [umax](uint64_t a, uint64_t b) -> uint64_t {
        return (a > umax - b) ? umax : (a + b);
    };

    // Sibling weight tiles (A_0..A_{arity-1}) + shared activation tile (B) + output staging tiles.
    const uint64_t a_bytes = mul_sat(mul_sat(mul_sat(arity, tile_m), tile_k), elem_bytes_a);
    const uint64_t b_bytes = mul_sat(mul_sat(tile_k, tile_n), elem_bytes_b);
    const uint64_t c_bytes = mul_sat(mul_sat(mul_sat(arity, tile_m), tile_n), acc_bytes);
    return add_sat(add_sat(a_bytes, b_bytes), c_bytes);
}

static inline ggml_vk_prefill_reject_reason ggml_vk_can_fuse_prefill_siblings(
        const ggml_vk_prefill_node_desc * nodes,
        size_t count,
        const ggml_vk_prefill_policy & policy) {
    if (!policy.enabled) {
        return ggml_vk_prefill_reject_reason::DISABLED_BY_ENV;
    }
    if (policy.disable_fusion) {
        return ggml_vk_prefill_reject_reason::DISABLE_FUSION_FLAG;
    }
    if (count != 2u && count != 3u) {
        return ggml_vk_prefill_reject_reason::INVALID_ARITY;
    }
    if (nodes == nullptr) {
        return ggml_vk_prefill_reject_reason::NULL_NODE;
    }

    const uint32_t arity = static_cast<uint32_t>(count);
    const uint32_t min_n = std::max<uint32_t>(GGML_VK_PREFILL_FUSION_DEFAULT_MIN_N, policy.min_prefill_n);

    // Per-node structural, dtype, and shape checks.
    for (size_t i = 0u; i < count; ++i) {
        const ggml_vk_prefill_node_desc & n = nodes[i];
        if (n.op != GGML_OP_MUL_MAT) {
            return ggml_vk_prefill_reject_reason::NOT_MUL_MAT;
        }
        if (!n.contiguous) {
            return ggml_vk_prefill_reject_reason::NON_CONTIGUOUS;
        }
        if (n.src2_id != 0u) {
            return ggml_vk_prefill_reject_reason::HAS_BIAS_OR_SCALE;
        }
        if (n.has_hadamard_hint) {
            return ggml_vk_prefill_reject_reason::HAS_HADAMARD_HINT;
        }
        if (n.type_a == GGML_TYPE_BF16 || n.type_b == GGML_TYPE_BF16 || n.type_d == GGML_TYPE_BF16) {
            return ggml_vk_prefill_reject_reason::UNSUPPORTED_QUANT_BF16;
        }
        if (!ggml_vk_prefill_is_supported_weight_type(n.type_a)) {
            return ggml_vk_prefill_reject_reason::UNSUPPORTED_QUANT_OTHER;
        }
        if (n.src0_id == 0u || n.src1_id == 0u) {
            return ggml_vk_prefill_reject_reason::NULL_NODE;
        }
        if (n.ne00 <= 0 || n.ne01 <= 0 || n.ne10 <= 0 || n.ne11 <= 0 ||
            n.ne00 > std::numeric_limits<int32_t>::max() ||
            n.ne01 > std::numeric_limits<int32_t>::max() ||
            n.ne11 > std::numeric_limits<int32_t>::max()) {
            return ggml_vk_prefill_reject_reason::INVALID_DIMENSIONS;
        }
        if (n.ne00 != n.ne10) {
            return ggml_vk_prefill_reject_reason::MISMATCHED_K;
        }
        if (n.ne02 != 1 || n.ne03 != 1 || n.ne12 != 1 || n.ne13 != 1) {
            return ggml_vk_prefill_reject_reason::NON_UNIT_BATCH_DIMS;
        }
        if (static_cast<uint64_t>(n.ne11) < static_cast<uint64_t>(min_n)) {
            return ggml_vk_prefill_reject_reason::DECODE_OR_BELOW_MIN_N;
        }
    }

    // Sibling consistency checks (shared src1, matching N, weight type, and K).
    const ggml_vk_prefill_node_desc & base = nodes[0];
    for (size_t i = 1u; i < count; ++i) {
        const ggml_vk_prefill_node_desc & n = nodes[i];
        if (n.src1_id != base.src1_id) {
            return ggml_vk_prefill_reject_reason::MISMATCHED_SRC1;
        }
        if (n.ne11 != base.ne11) {
            return ggml_vk_prefill_reject_reason::MISMATCHED_N;
        }
        if (n.type_a != base.type_a || n.type_b != base.type_b || n.type_d != base.type_d) {
            return ggml_vk_prefill_reject_reason::MISMATCHED_TYPE;
        }
        if (n.ne00 != base.ne00) {
            return ggml_vk_prefill_reject_reason::MISMATCHED_K;
        }
    }

    // Vendor and falsification guards.
    const bool is_k_q45 = (base.type_a == GGML_TYPE_Q4_K || base.type_a == GGML_TYPE_Q5_K);
    if (policy.vendor_id == GGML_VK_PREFILL_VENDOR_NVIDIA && policy.is_turing &&
        count == 3u && !policy.allow_turing_qkv_optin) {
        return ggml_vk_prefill_reject_reason::VENDOR_TURING_OPTIN_REQUIRED;
    }
    if (policy.is_honeykrisp && policy.request_phased_b_split && is_k_q45) {
        return ggml_vk_prefill_reject_reason::VENDOR_HONEYKRISP_UNSAFE_QUANT;
    }
    if (policy.is_agx && policy.request_mmid_batch && is_k_q45) {
        return ggml_vk_prefill_reject_reason::VENDOR_HONEYKRISP_UNSAFE_QUANT;
    }

    // Storage buffer descriptor slot check: arity weights + shared src1 + arity outputs.
    const uint32_t required_slots = 2u * arity + 1u;
    if (policy.max_storage_buffer_slots < required_slots) {
        return ggml_vk_prefill_reject_reason::SLOT_LIMIT_EXCEEDED;
    }

    // Combined M tile and shared-memory budget check.
    if (policy.tile_m == 0u || policy.max_combined_m_tile == 0u) {
        return ggml_vk_prefill_reject_reason::SHMEM_BUDGET_EXCEEDED;
    }
    const uint64_t combined_m = static_cast<uint64_t>(arity) * static_cast<uint64_t>(policy.tile_m);
    if (combined_m > static_cast<uint64_t>(policy.max_combined_m_tile)) {
        return ggml_vk_prefill_reject_reason::SHMEM_BUDGET_EXCEEDED;
    }
    const uint64_t req_shmem = ggml_vk_prefill_estimate_shmem_bytes(
        arity, policy.tile_m, policy.tile_n, policy.tile_k,
        policy.elem_bytes_a, policy.elem_bytes_b, policy.acc_bytes);
    const bool hk_agx_capped = policy.is_honeykrisp && policy.is_agx;
    const uint32_t effective_max_shmem = hk_agx_capped
        ? std::min<uint32_t>(policy.max_shmem_bytes, 32768u)
        : policy.max_shmem_bytes;
    if (req_shmem > static_cast<uint64_t>(effective_max_shmem)) {
        return hk_agx_capped && policy.max_shmem_bytes > 32768u
            ? ggml_vk_prefill_reject_reason::VENDOR_HONEYKRISP_AGX_TILE_GUARD
            : ggml_vk_prefill_reject_reason::SHMEM_BUDGET_EXCEEDED;
    }

    // Node identity uniqueness and fail-closed aliasing checks.
    for (size_t i = 0u; i < count; ++i) {
        for (size_t j = i + 1u; j < count; ++j) {
            if (nodes[i].node_id == nodes[j].node_id) {
                return ggml_vk_prefill_reject_reason::DUPLICATE_NODE_ID;
            }
            if (ggml_vk_prefill_ranges_overlap(
                    nodes[i].dst_buf_id, nodes[i].dst_offset, nodes[i].dst_size,
                    nodes[j].dst_buf_id, nodes[j].dst_offset, nodes[j].dst_size)) {
                return ggml_vk_prefill_reject_reason::OUTPUT_ALIAS;
            }
        }
        // Check dst[i] against shared src1.
        if (ggml_vk_prefill_ranges_overlap(
                nodes[i].dst_buf_id, nodes[i].dst_offset, nodes[i].dst_size,
                base.src1_buf_id, base.src1_offset, base.src1_size)) {
            return ggml_vk_prefill_reject_reason::INPUT_OUTPUT_ALIAS;
        }
        // Check dst[i] against every sibling weight src0[j].
        for (size_t j = 0u; j < count; ++j) {
            if (ggml_vk_prefill_ranges_overlap(
                    nodes[i].dst_buf_id, nodes[i].dst_offset, nodes[i].dst_size,
                    nodes[j].src0_buf_id, nodes[j].src0_offset, nodes[j].src0_size)) {
                return ggml_vk_prefill_reject_reason::INPUT_OUTPUT_ALIAS;
            }
        }
    }

    return ggml_vk_prefill_reject_reason::OK;
}

static inline ggml_vk_prefill_reject_reason ggml_vk_can_fuse_prefill_siblings(
        const std::vector<ggml_vk_prefill_node_desc> & nodes,
        const ggml_vk_prefill_policy & policy) {
    return ggml_vk_can_fuse_prefill_siblings(nodes.data(), nodes.size(), policy);
}

static inline std::vector<ggml_vk_prefill_fusion_group> ggml_vk_plan_prefill_fusion_groups(
        const ggml_vk_prefill_node_desc * nodes,
        size_t num_nodes,
        const ggml_vk_prefill_policy & policy) {
    std::vector<ggml_vk_prefill_fusion_group> groups;
    if (!policy.enabled || policy.disable_fusion || nodes == nullptr || num_nodes < 2u) {
        return groups;
    }

    const size_t first_arity  = policy.prefer_qkv_over_gateup ? 3u : 2u;
    const size_t second_arity = policy.prefer_qkv_over_gateup ? 2u : 3u;

    size_t i = 0u;
    while (i < num_nodes) {
        bool matched = false;
        const size_t tries[2] = { first_arity, second_arity };
        for (size_t t = 0u; t < 2u; ++t) {
            const size_t arity = tries[t];
            if (i + arity <= num_nodes &&
                ggml_vk_can_fuse_prefill_siblings(nodes + i, arity, policy) ==
                    ggml_vk_prefill_reject_reason::OK) {
                ggml_vk_prefill_fusion_group g;
                g.start = i;
                g.count = arity;
                g.kind  = (arity == 3u) ? ggml_vk_prefill_fusion_kind::QKV
                                        : ggml_vk_prefill_fusion_kind::GATE_UP;
                g.shmem_bytes = ggml_vk_prefill_estimate_shmem_bytes(
                    static_cast<uint32_t>(arity),
                    policy.tile_m, policy.tile_n, policy.tile_k,
                    policy.elem_bytes_a, policy.elem_bytes_b, policy.acc_bytes);
                g.combined_m_tile = static_cast<uint32_t>(arity) * policy.tile_m;
                groups.push_back(g);
                i += arity;
                matched = true;
                break;
            }
        }
        if (!matched) {
            ++i;
        }
    }
    return groups;
}

static inline std::vector<ggml_vk_prefill_fusion_group> ggml_vk_plan_prefill_fusion_groups(
        const std::vector<ggml_vk_prefill_node_desc> & nodes,
        const ggml_vk_prefill_policy & policy) {
    return ggml_vk_plan_prefill_fusion_groups(nodes.data(), nodes.size(), policy);
}

static inline bool ggml_vk_prefill_groups_non_overlapping(
        size_t num_nodes,
        const std::vector<ggml_vk_prefill_fusion_group> & groups) {
    std::vector<uint8_t> covered(num_nodes, 0u);
    for (const auto & g : groups) {
        if (g.count != 2u && g.count != 3u) {
            return false;
        }
        if (g.start > num_nodes || g.count > num_nodes - g.start) {
            return false;
        }
        for (size_t k = g.start; k < g.start + g.count; ++k) {
            if (covered[k] != 0u) {
                return false;
            }
            covered[k] = 1u;
        }
    }
    return true;
}
