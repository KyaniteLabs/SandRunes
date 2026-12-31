#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// Cross-layer KV cache sharing planner and validator (KV-13).
//
// Models and validates:
//   1. YOCO: first half of layers produce KV; second half cross-attend to the
//      single top producer layer's KV cache.
//   2. CLA (Cross-Layer Attention): every group_size layers share the KV cache
//      of the group's first layer (g * group_size).
//   3. Alternating Global/Local (SWA + Global) layers with optional per-kind
//      CLA sharing so global layers never alias sliding-window producers.
//   4. Explicit custom sharing maps with strict fail-closed validation:
//      - producer_layer_of[l] in [0, n_layers)
//      - producer_layer_of[l] <= l (no forward references, acyclic)
//      - producer_layer_of[p] == p (no transitive chains)
//      - matching (n_kv_heads, head_dim_k, head_dim_v, kv_dtype)
//      - sliding-window retention compatibility (producer >= consumer)
//      - quantized block alignment and checked uint64_t byte accounting
//
// Header-only C++17 with zero external dependencies.

namespace server_kv_crosslayer {

enum class kv_cache_dtype : uint8_t {
    F32      = 0,
    F16      = 1,
    BF16     = 2,
    Q8_0     = 3,
    Q4_0     = 4,
    Q4_1     = 5,
    Q5_0     = 6,
    Q5_1     = 7,
    IQ4_NL   = 8,
    FP8_E4M3 = 9,
};

struct kv_dtype_info {
    const char * name        = "";
    uint64_t     block_size  = 0;
    uint64_t     block_bytes = 0;
    bool         is_quant    = false;
};

inline bool get_kv_dtype_info(kv_cache_dtype dtype, kv_dtype_info & out) {
    switch (dtype) {
        case kv_cache_dtype::F32:
            out = { "f32", 1, 4, false };
            return true;
        case kv_cache_dtype::F16:
            out = { "f16", 1, 2, false };
            return true;
        case kv_cache_dtype::BF16:
            out = { "bf16", 1, 2, false };
            return true;
        case kv_cache_dtype::Q8_0:
            out = { "q8_0", 32, 34, true };
            return true;
        case kv_cache_dtype::Q4_0:
            out = { "q4_0", 32, 18, true };
            return true;
        case kv_cache_dtype::Q4_1:
            out = { "q4_1", 32, 20, true };
            return true;
        case kv_cache_dtype::Q5_0:
            out = { "q5_0", 32, 22, true };
            return true;
        case kv_cache_dtype::Q5_1:
            out = { "q5_1", 32, 24, true };
            return true;
        case kv_cache_dtype::IQ4_NL:
            out = { "iq4_nl", 32, 18, true };
            return true;
        case kv_cache_dtype::FP8_E4M3:
            out = { "f8_e4m3", 1, 1, false };
            return true;
        default:
            out = {};
            return false;
    }
}

inline const char * kv_dtype_name(kv_cache_dtype dtype) {
    kv_dtype_info info;
    if (!get_kv_dtype_info(dtype, info)) {
        return "unknown";
    }
    return info.name;
}

enum class kv_sharing_topology : uint8_t {
    NONE       = 0,
    YOCO       = 1,
    CLA        = 2,
    HYBRID_SWA = 3,
    CUSTOM     = 4,
};

inline const char * kv_topology_name(kv_sharing_topology topology) {
    switch (topology) {
        case kv_sharing_topology::NONE:       return "none";
        case kv_sharing_topology::YOCO:       return "yoco";
        case kv_sharing_topology::CLA:        return "cla";
        case kv_sharing_topology::HYBRID_SWA: return "hybrid_swa";
        case kv_sharing_topology::CUSTOM:     return "custom";
        default:                              return "unknown";
    }
}

enum class kv_plan_status : uint8_t {
    OK = 0,
    ERR_INVALID_LAYER_COUNT,
    ERR_INVALID_CONTEXT_LEN,
    ERR_INVALID_GROUP_SIZE,
    ERR_INVALID_PERIOD,
    ERR_INVALID_HEAD_SHAPE,
    ERR_INVALID_DTYPE,
    ERR_INVALID_WINDOW_SIZE,
    ERR_UNALIGNED_QUANT_DIM,
    ERR_MAP_SIZE_MISMATCH,
    ERR_PRODUCER_OUT_OF_RANGE,
    ERR_FORWARD_REFERENCE,
    ERR_TRANSITIVE_CHAIN,
    ERR_SHAPE_MISMATCH,
    ERR_DTYPE_MISMATCH,
    ERR_SWA_INCOMPATIBLE,
    ERR_OVERFLOW,
};

inline const char * kv_plan_status_name(kv_plan_status status) {
    switch (status) {
        case kv_plan_status::OK:                        return "ok";
        case kv_plan_status::ERR_INVALID_LAYER_COUNT:   return "invalid_layer_count";
        case kv_plan_status::ERR_INVALID_CONTEXT_LEN:   return "invalid_context_len";
        case kv_plan_status::ERR_INVALID_GROUP_SIZE:    return "invalid_group_size";
        case kv_plan_status::ERR_INVALID_PERIOD:        return "invalid_period";
        case kv_plan_status::ERR_INVALID_HEAD_SHAPE:    return "invalid_head_shape";
        case kv_plan_status::ERR_INVALID_DTYPE:         return "invalid_dtype";
        case kv_plan_status::ERR_INVALID_WINDOW_SIZE:   return "invalid_window_size";
        case kv_plan_status::ERR_UNALIGNED_QUANT_DIM:   return "unaligned_quant_dim";
        case kv_plan_status::ERR_MAP_SIZE_MISMATCH:     return "map_size_mismatch";
        case kv_plan_status::ERR_PRODUCER_OUT_OF_RANGE: return "producer_out_of_range";
        case kv_plan_status::ERR_FORWARD_REFERENCE:     return "forward_reference";
        case kv_plan_status::ERR_TRANSITIVE_CHAIN:      return "transitive_chain";
        case kv_plan_status::ERR_SHAPE_MISMATCH:        return "shape_mismatch";
        case kv_plan_status::ERR_DTYPE_MISMATCH:        return "dtype_mismatch";
        case kv_plan_status::ERR_SWA_INCOMPATIBLE:      return "swa_incompatible";
        case kv_plan_status::ERR_OVERFLOW:              return "overflow";
        default:                                        return "unknown";
    }
}

struct kv_layer_spec {
    int32_t        n_kv_heads        = 0;
    int32_t        head_dim_k        = 0;
    int32_t        head_dim_v        = 0;
    kv_cache_dtype kv_dtype          = kv_cache_dtype::F16;
    bool           is_sliding_window = false;
    uint64_t       window_size       = 0;
};

struct kv_crosslayer_plan {
    kv_sharing_topology        topology                = kv_sharing_topology::CUSTOM;
    kv_plan_status             status                  = kv_plan_status::OK;
    bool                       valid                   = false;
    std::string                error;

    int32_t                    n_layers                = 0;
    uint64_t                   ctx_len                 = 0;
    int32_t                    physical_kv_layers      = 0;

    std::vector<kv_layer_spec> layers;
    std::vector<int32_t>       producer_layer_of;
    std::vector<int32_t>       physical_producers;
    std::vector<int32_t>       checkpoint_slot_map;
    std::vector<int32_t>       slot_consumer_counts;
    std::vector<uint64_t>      slot_kv_bytes;

    // standard_kv_bytes: all logical layers at full ctx_len (no SWA, no sharing).
    // unshared_swa_kv_bytes: all logical layers at their effective window (SWA, no sharing).
    // shared_kv_bytes: unique physical producer slots at their effective window.
    uint64_t                   standard_kv_bytes       = 0;
    uint64_t                   unshared_swa_kv_bytes   = 0;
    uint64_t                   shared_kv_bytes         = 0;
    uint64_t                   saved_kv_bytes          = 0;
    double                     kv_reduction_ratio      = 1.0;
    double                     sharing_reduction_ratio = 1.0;
};

namespace detail {

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline kv_crosslayer_plan make_error(
        kv_sharing_topology topology,
        kv_plan_status      status,
        std::string         msg) {
    kv_crosslayer_plan plan;
    plan.topology = topology;
    plan.status   = status;
    plan.valid    = false;
    plan.error    = std::move(msg);
    return plan;
}

inline uint64_t effective_window_tokens(const kv_layer_spec & spec, uint64_t ctx_len) {
    if (!spec.is_sliding_window) {
        return ctx_len;
    }
    return spec.window_size < ctx_len ? spec.window_size : ctx_len;
}

inline kv_plan_status checked_row_bytes(
        int32_t        n_kv_heads,
        int32_t        head_dim,
        kv_cache_dtype dtype,
        uint64_t &     out,
        std::string &  err) {
    if (n_kv_heads <= 0 || head_dim <= 0) {
        err = "n_kv_heads and head_dim must be positive";
        return kv_plan_status::ERR_INVALID_HEAD_SHAPE;
    }
    kv_dtype_info info;
    if (!get_kv_dtype_info(dtype, info)) {
        err = "unknown KV cache dtype";
        return kv_plan_status::ERR_INVALID_DTYPE;
    }
    if ((static_cast<uint64_t>(head_dim) % info.block_size) != 0) {
        err = "head_dim is not aligned to dtype block size";
        return kv_plan_status::ERR_UNALIGNED_QUANT_DIM;
    }
    const uint64_t n_blocks = static_cast<uint64_t>(head_dim) / info.block_size;
    uint64_t head_bytes = 0;
    if (!checked_mul_u64(n_blocks, info.block_bytes, head_bytes)) {
        err = "overflow computing KV head byte size";
        return kv_plan_status::ERR_OVERFLOW;
    }
    if (!checked_mul_u64(head_bytes, static_cast<uint64_t>(n_kv_heads), out)) {
        err = "overflow computing KV row byte size";
        return kv_plan_status::ERR_OVERFLOW;
    }
    return kv_plan_status::OK;
}

inline kv_plan_status checked_layer_kv_bytes(
        const kv_layer_spec & spec,
        uint64_t              n_tokens,
        uint64_t &            out,
        std::string &         err) {
    uint64_t k_row = 0;
    uint64_t v_row = 0;
    kv_plan_status st = checked_row_bytes(spec.n_kv_heads, spec.head_dim_k, spec.kv_dtype, k_row, err);
    if (st != kv_plan_status::OK) {
        return st;
    }
    st = checked_row_bytes(spec.n_kv_heads, spec.head_dim_v, spec.kv_dtype, v_row, err);
    if (st != kv_plan_status::OK) {
        return st;
    }
    uint64_t kv_row = 0;
    if (!checked_add_u64(k_row, v_row, kv_row)) {
        err = "overflow summing K and V row bytes";
        return kv_plan_status::ERR_OVERFLOW;
    }
    if (!checked_mul_u64(kv_row, n_tokens, out)) {
        err = "overflow computing layer KV byte size";
        return kv_plan_status::ERR_OVERFLOW;
    }
    return kv_plan_status::OK;
}

} // namespace detail

inline kv_crosslayer_plan validate_crosslayer_kv_plan(
        const std::vector<kv_layer_spec> & layers,
        const std::vector<int32_t> &       producer_layer_of,
        uint64_t                           ctx_len,
        kv_sharing_topology                topology = kv_sharing_topology::CUSTOM) {
    if (layers.empty()) {
        return detail::make_error(
                topology,
                kv_plan_status::ERR_INVALID_LAYER_COUNT,
                "layer list must not be empty");
    }
    if (layers.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return detail::make_error(
                topology,
                kv_plan_status::ERR_INVALID_LAYER_COUNT,
                "layer count exceeds int32_t range");
    }
    if (ctx_len == 0) {
        return detail::make_error(
                topology,
                kv_plan_status::ERR_INVALID_CONTEXT_LEN,
                "ctx_len must be greater than zero");
    }
    if (producer_layer_of.size() != layers.size()) {
        return detail::make_error(
                topology,
                kv_plan_status::ERR_MAP_SIZE_MISMATCH,
                "producer_layer_of size must match layers size");
    }

    const int32_t n_layers = static_cast<int32_t>(layers.size());

    // Pass 1: validate per-layer specs and accumulate unshared baselines.
    std::vector<uint64_t> layer_eff_bytes(layers.size(), 0);
    uint64_t standard_kv_bytes     = 0;
    uint64_t unshared_swa_kv_bytes = 0;

    for (int32_t l = 0; l < n_layers; ++l) {
        const kv_layer_spec & spec = layers[static_cast<size_t>(l)];
        if (spec.n_kv_heads <= 0 || spec.head_dim_k <= 0 || spec.head_dim_v <= 0) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_INVALID_HEAD_SHAPE,
                    "layer " + std::to_string(l) + " has non-positive head shape");
        }
        if (spec.is_sliding_window && spec.window_size == 0) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_INVALID_WINDOW_SIZE,
                    "layer " + std::to_string(l) + " enables sliding window with window_size == 0");
        }

        std::string err;
        uint64_t full_bytes = 0;
        kv_plan_status st = detail::checked_layer_kv_bytes(spec, ctx_len, full_bytes, err);
        if (st != kv_plan_status::OK) {
            return detail::make_error(
                    topology, st, "layer " + std::to_string(l) + ": " + err);
        }

        const uint64_t eff_tokens = detail::effective_window_tokens(spec, ctx_len);
        uint64_t eff_bytes = 0;
        st = detail::checked_layer_kv_bytes(spec, eff_tokens, eff_bytes, err);
        if (st != kv_plan_status::OK) {
            return detail::make_error(
                    topology, st, "layer " + std::to_string(l) + ": " + err);
        }

        if (!detail::checked_add_u64(standard_kv_bytes, full_bytes, standard_kv_bytes)) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_OVERFLOW,
                    "overflow accumulating standard_kv_bytes at layer " + std::to_string(l));
        }
        if (!detail::checked_add_u64(unshared_swa_kv_bytes, eff_bytes, unshared_swa_kv_bytes)) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_OVERFLOW,
                    "overflow accumulating unshared_swa_kv_bytes at layer " + std::to_string(l));
        }
        layer_eff_bytes[static_cast<size_t>(l)] = eff_bytes;
    }

    // Pass 2: validate producer map topology, shapes, dtypes, and SWA compatibility.
    for (int32_t l = 0; l < n_layers; ++l) {
        const int32_t p = producer_layer_of[static_cast<size_t>(l)];
        if (p < 0 || p >= n_layers) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_PRODUCER_OUT_OF_RANGE,
                    "layer " + std::to_string(l) + " references out-of-range producer " + std::to_string(p));
        }
        if (p > l) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_FORWARD_REFERENCE,
                    "layer " + std::to_string(l) + " references forward producer " + std::to_string(p));
        }
        if (producer_layer_of[static_cast<size_t>(p)] != p) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_TRANSITIVE_CHAIN,
                    "layer " + std::to_string(l) + " references non-producer layer " + std::to_string(p));
        }
        if (p == l) {
            continue;
        }

        const kv_layer_spec & prod = layers[static_cast<size_t>(p)];
        const kv_layer_spec & cons = layers[static_cast<size_t>(l)];
        if (prod.n_kv_heads != cons.n_kv_heads ||
            prod.head_dim_k != cons.head_dim_k ||
            prod.head_dim_v != cons.head_dim_v) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_SHAPE_MISMATCH,
                    "layer " + std::to_string(l) + " head shape mismatches producer " + std::to_string(p));
        }
        if (prod.kv_dtype != cons.kv_dtype) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_DTYPE_MISMATCH,
                    "layer " + std::to_string(l) + " kv_dtype mismatches producer " + std::to_string(p));
        }
        // Global consumers require full ctx_len retention; sliding-window consumers
        // require producer retention >= their own effective window.
        const uint64_t prod_win = detail::effective_window_tokens(prod, ctx_len);
        const uint64_t cons_win = detail::effective_window_tokens(cons, ctx_len);
        if (prod_win < cons_win) {
            return detail::make_error(
                    topology,
                    kv_plan_status::ERR_SWA_INCOMPATIBLE,
                    "layer " + std::to_string(l) + " requires " + std::to_string(cons_win) +
                    " tokens but sliding-window producer " + std::to_string(p) +
                    " retains only " + std::to_string(prod_win));
        }
    }

    // Pass 3: allocate compact physical checkpoint slots and sum shared bytes.
    kv_crosslayer_plan plan;
    plan.topology              = topology;
    plan.status                = kv_plan_status::OK;
    plan.valid                 = true;
    plan.n_layers              = n_layers;
    plan.ctx_len               = ctx_len;
    plan.layers                = layers;
    plan.producer_layer_of     = producer_layer_of;
    plan.checkpoint_slot_map.assign(layers.size(), -1);
    plan.standard_kv_bytes     = standard_kv_bytes;
    plan.unshared_swa_kv_bytes = unshared_swa_kv_bytes;

    std::vector<int32_t> slot_of_producer(layers.size(), -1);
    uint64_t shared_kv_bytes = 0;

    for (int32_t l = 0; l < n_layers; ++l) {
        if (producer_layer_of[static_cast<size_t>(l)] == l) {
            const int32_t slot = static_cast<int32_t>(plan.physical_producers.size());
            slot_of_producer[static_cast<size_t>(l)] = slot;
            plan.physical_producers.push_back(l);
            plan.slot_consumer_counts.push_back(0);
            const uint64_t bytes = layer_eff_bytes[static_cast<size_t>(l)];
            plan.slot_kv_bytes.push_back(bytes);
            if (!detail::checked_add_u64(shared_kv_bytes, bytes, shared_kv_bytes)) {
                return detail::make_error(
                        topology,
                        kv_plan_status::ERR_OVERFLOW,
                        "overflow accumulating shared_kv_bytes at producer layer " + std::to_string(l));
            }
        }
    }

    for (int32_t l = 0; l < n_layers; ++l) {
        const int32_t p    = producer_layer_of[static_cast<size_t>(l)];
        const int32_t slot = slot_of_producer[static_cast<size_t>(p)];
        plan.checkpoint_slot_map[static_cast<size_t>(l)] = slot;
        plan.slot_consumer_counts[static_cast<size_t>(slot)] += 1;
    }

    plan.physical_kv_layers = static_cast<int32_t>(plan.physical_producers.size());
    plan.shared_kv_bytes    = shared_kv_bytes;
    plan.saved_kv_bytes     = standard_kv_bytes >= shared_kv_bytes
            ? (standard_kv_bytes - shared_kv_bytes)
            : 0;
    plan.kv_reduction_ratio = shared_kv_bytes > 0
            ? (static_cast<double>(standard_kv_bytes) / static_cast<double>(shared_kv_bytes))
            : 1.0;
    plan.sharing_reduction_ratio = shared_kv_bytes > 0
            ? (static_cast<double>(unshared_swa_kv_bytes) / static_cast<double>(shared_kv_bytes))
            : 1.0;

    return plan;
}

inline kv_crosslayer_plan build_yoco_kv_plan(
        const std::vector<kv_layer_spec> & layers,
        uint64_t                           ctx_len) {
    if (layers.empty()) {
        return detail::make_error(
                kv_sharing_topology::YOCO,
                kv_plan_status::ERR_INVALID_LAYER_COUNT,
                "layer count must be positive");
    }
    if (layers.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return detail::make_error(
                kv_sharing_topology::YOCO,
                kv_plan_status::ERR_INVALID_LAYER_COUNT,
                "layer count exceeds int32_t range");
    }
    const int32_t n_layers     = static_cast<int32_t>(layers.size());
    const int32_t n_producers  = (n_layers / 2) + (n_layers % 2);
    const int32_t top_producer = n_producers - 1;

    std::vector<int32_t> producer_layer_of(layers.size(), 0);
    for (int32_t l = 0; l < n_layers; ++l) {
        producer_layer_of[static_cast<size_t>(l)] = (l < n_producers) ? l : top_producer;
    }

    return validate_crosslayer_kv_plan(
            layers, producer_layer_of, ctx_len, kv_sharing_topology::YOCO);
}

inline kv_crosslayer_plan build_yoco_kv_plan(
        int32_t               n_layers,
        const kv_layer_spec & base_spec,
        uint64_t              ctx_len) {
    if (n_layers <= 0) {
        return detail::make_error(
                kv_sharing_topology::YOCO,
                kv_plan_status::ERR_INVALID_LAYER_COUNT,
                "n_layers must be positive");
    }
    std::vector<kv_layer_spec> layers(static_cast<size_t>(n_layers), base_spec);
    return build_yoco_kv_plan(layers, ctx_len);
}

inline kv_crosslayer_plan build_cla_kv_plan(
        const std::vector<kv_layer_spec> & layers,
        int32_t                            group_size,
        uint64_t                           ctx_len) {
    if (layers.empty()) {
        return detail::make_error(
                kv_sharing_topology::CLA,
                kv_plan_status::ERR_INVALID_LAYER_COUNT,
                "layer count must be positive");
    }
    if (layers.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return detail::make_error(
                kv_sharing_topology::CLA,
                kv_plan_status::ERR_INVALID_LAYER_COUNT,
                "layer count exceeds int32_t range");
    }
    if (group_size <= 0) {
        return detail::make_error(
                kv_sharing_topology::CLA,
                kv_plan_status::ERR_INVALID_GROUP_SIZE,
                "group_size must be positive");
    }
    const int32_t n_layers = static_cast<int32_t>(layers.size());
    std::vector<int32_t> producer_layer_of(layers.size(), 0);
    for (int32_t l = 0; l < n_layers; ++l) {
        producer_layer_of[static_cast<size_t>(l)] = (l / group_size) * group_size;
    }

    return validate_crosslayer_kv_plan(
            layers, producer_layer_of, ctx_len, kv_sharing_topology::CLA);
}

inline kv_crosslayer_plan build_cla_kv_plan(
        int32_t               n_layers,
        int32_t               group_size,
        const kv_layer_spec & base_spec,
        uint64_t              ctx_len) {
    if (n_layers <= 0) {
        return detail::make_error(
                kv_sharing_topology::CLA,
                kv_plan_status::ERR_INVALID_LAYER_COUNT,
                "n_layers must be positive");
    }
    if (group_size <= 0) {
        return detail::make_error(
                kv_sharing_topology::CLA,
                kv_plan_status::ERR_INVALID_GROUP_SIZE,
                "group_size must be positive");
    }
    std::vector<kv_layer_spec> layers(static_cast<size_t>(n_layers), base_spec);
    return build_cla_kv_plan(layers, group_size, ctx_len);
}

inline kv_crosslayer_plan build_hybrid_swa_plan(
        int32_t               n_layers,
        int32_t               global_period,
        uint64_t              window_size,
        const kv_layer_spec & base_spec,
        uint64_t              ctx_len,
        int32_t               cla_group_size = 1,
        bool                  global_first   = true) {
    if (n_layers <= 0) {
        return detail::make_error(
                kv_sharing_topology::HYBRID_SWA,
                kv_plan_status::ERR_INVALID_LAYER_COUNT,
                "n_layers must be positive");
    }
    if (global_period <= 0) {
        return detail::make_error(
                kv_sharing_topology::HYBRID_SWA,
                kv_plan_status::ERR_INVALID_PERIOD,
                "global_period must be positive");
    }
    if (cla_group_size <= 0) {
        return detail::make_error(
                kv_sharing_topology::HYBRID_SWA,
                kv_plan_status::ERR_INVALID_GROUP_SIZE,
                "cla_group_size must be positive");
    }
    if (window_size == 0) {
        return detail::make_error(
                kv_sharing_topology::HYBRID_SWA,
                kv_plan_status::ERR_INVALID_WINDOW_SIZE,
                "window_size must be greater than zero");
    }

    std::vector<kv_layer_spec> layers(static_cast<size_t>(n_layers), base_spec);
    std::vector<int32_t>       producer_layer_of(static_cast<size_t>(n_layers), 0);

    // Group global and local layers separately for CLA so a global layer never
    // aliases a sliding-window producer.
    int32_t global_seen           = 0;
    int32_t local_seen            = 0;
    int32_t active_global_prod    = -1;
    int32_t active_local_prod     = -1;

    for (int32_t l = 0; l < n_layers; ++l) {
        const bool is_global = global_first
                ? ((l % global_period) == 0)
                : ((l % global_period) == (global_period - 1));
        kv_layer_spec & spec = layers[static_cast<size_t>(l)];
        if (is_global) {
            spec.is_sliding_window = false;
            spec.window_size       = 0;
            if ((global_seen % cla_group_size) == 0) {
                active_global_prod = l;
            }
            producer_layer_of[static_cast<size_t>(l)] = active_global_prod;
            ++global_seen;
        } else {
            spec.is_sliding_window = true;
            spec.window_size       = window_size;
            if ((local_seen % cla_group_size) == 0) {
                active_local_prod = l;
            }
            producer_layer_of[static_cast<size_t>(l)] = active_local_prod;
            ++local_seen;
        }
    }

    return validate_crosslayer_kv_plan(
            layers, producer_layer_of, ctx_len, kv_sharing_topology::HYBRID_SWA);
}

inline bool is_producer_layer(const kv_crosslayer_plan & plan, int32_t layer) {
    return plan.valid &&
           layer >= 0 &&
           layer < plan.n_layers &&
           plan.producer_layer_of[static_cast<size_t>(layer)] == layer;
}

inline int32_t resolve_checkpoint_slot(const kv_crosslayer_plan & plan, int32_t layer) {
    if (!plan.valid || layer < 0 || layer >= plan.n_layers) {
        return -1;
    }
    return plan.checkpoint_slot_map[static_cast<size_t>(layer)];
}

inline std::vector<int32_t> collect_unique_checkpoint_slots(const kv_crosslayer_plan & plan) {
    std::vector<int32_t> slots;
    if (!plan.valid) {
        return slots;
    }
    slots.reserve(static_cast<size_t>(plan.physical_kv_layers));
    for (int32_t s = 0; s < plan.physical_kv_layers; ++s) {
        slots.push_back(s);
    }
    return slots;
}

inline uint64_t checkpoint_total_bytes(const kv_crosslayer_plan & plan) {
    if (!plan.valid) {
        return 0;
    }
    uint64_t total = 0;
    for (uint64_t bytes : plan.slot_kv_bytes) {
        if (!detail::checked_add_u64(total, bytes, total)) {
            return std::numeric_limits<uint64_t>::max();
        }
    }
    return total;
}

} // namespace server_kv_crosslayer
