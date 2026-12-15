#pragma once

#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <type_traits>
#include <vector>

#if defined(__CUDACC__)
#define GGML_QSA_HD __host__ __device__
#else
#define GGML_QSA_HD
#endif

inline bool ggml_qsa_env_flag(const char * primary, const char * alias) {
    const char * v = primary ? std::getenv(primary) : nullptr;
    if (!v || !v[0]) {
        v = alias ? std::getenv(alias) : nullptr;
    }
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool ggml_qsa_compact_device_enabled() {
    static const bool enabled = ggml_qsa_env_flag("SANDRUNE_QSA_COMPACT_DEVICE", "QWEN4OP_QSA_COMPACT_DEVICE");
    return enabled;
}

// Device-independent compact descriptor for 4-cell QSA pools in a single ordered sequence.
// Layout (151 x int32 = 604 bytes, trivially copyable for CPU/CUDA/Vulkan):
//   [0] first_cell, [1] dummy_cell, [2] sentinel,
//   [3] real_pools, [4] linear_pools, [5] tokens, [6] rank_representatives,
//   [7..134] suffix[128], [135..150] visible[16].
struct qsa_compact_pools {
    static constexpr uint32_t width        = 4;
    static constexpr uint32_t suffix_limit = 32;
    static constexpr uint32_t token_limit  = 16;

    int32_t  first_cell           = 0;
    int32_t  dummy_cell           = 0;
    int32_t  sentinel             = 0;
    uint32_t real_pools           = 0;
    uint32_t linear_pools         = 0;
    uint32_t tokens               = 0;
    uint32_t rank_representatives = 0;
    int32_t  suffix[width * suffix_limit]{};
    uint32_t visible[token_limit]{};

    GGML_QSA_HD int32_t member(uint32_t pool, uint32_t offset) const {
        if (pool >= real_pools) {
            return sentinel;
        }
        if (pool < linear_pools) {
            return first_cell + static_cast<int32_t>(width * pool + offset);
        }
        return suffix[width * (pool - linear_pools) + offset];
    }

    GGML_QSA_HD int32_t representative(uint32_t pool) const {
        if (pool >= real_pools) {
            return dummy_cell;
        }
        return rank_representatives ? static_cast<int32_t>(pool) : member(pool, width - 1);
    }
};

#undef GGML_QSA_HD

class qsa_compact_prefix {
public:
    void update(const std::vector<int32_t> & members, size_t retained_pools) {
        constexpr auto width = qsa_compact_pools::width;
        linear_members = std::min({ linear_members, retained_pools * width, members.size() });
        if (members.empty()) {
            return;
        }
        const int64_t base = members.front();
        while (linear_members < members.size() &&
               members[linear_members] == base + static_cast<int64_t>(linear_members)) {
            ++linear_members;
        }
    }

    std::optional<qsa_compact_pools> describe(
            const std::vector<int32_t> & members,
            int32_t dummy_cell,
            int32_t sentinel,
            const std::vector<int64_t> & ranks) const {
        constexpr auto width = qsa_compact_pools::width;
        const size_t real   = members.size() / width;
        const size_t linear = linear_members / width;
        if (members.size() % width != 0 || linear > real || real - linear > qsa_compact_pools::suffix_limit ||
                ranks.empty() || ranks.size() > qsa_compact_pools::token_limit ||
                dummy_cell < 0 || dummy_cell >= sentinel) {
            return std::nullopt;
        }
        const auto suffix_start = members.begin() + linear * width;
        if ((linear != 0 && (members.front() < 0 || members[linear * width - 1] >= sentinel)) ||
                std::any_of(suffix_start, members.end(),
                            [sentinel](int32_t cell) { return cell < 0 || cell >= sentinel; })) {
            return std::nullopt;
        }
        qsa_compact_pools out;
        out.first_cell   = members.empty() ? 0 : members.front();
        out.dummy_cell   = dummy_cell;
        out.sentinel     = sentinel;
        out.real_pools   = static_cast<uint32_t>(real);
        out.linear_pools = static_cast<uint32_t>(linear);
        out.tokens       = static_cast<uint32_t>(ranks.size());
        std::copy(suffix_start, members.end(), out.suffix);
        for (size_t i = 0; i < ranks.size(); ++i) {
            if (ranks[i] < 0 || static_cast<uint64_t>(ranks[i]) >= width * (real + 1)) {
                return std::nullopt;
            }
            out.visible[i] = static_cast<uint32_t>(std::min<int64_t>(real, (ranks[i] + 1) / width));
        }
        return out;
    }

private:
    size_t linear_members = 0;
};

// Separate dense pool-rank storage layout: eliminates storing empty pooled rows for 3/4 of cells.
struct qsa_ordinal_slots {
    static constexpr uint32_t width = 4;
    uint32_t cache_cells = 0;
    uint32_t batch_limit = 0;

    constexpr uint32_t live_capacity() const { return cache_cells / width; }
    constexpr uint32_t read_dummy() const { return live_capacity(); }
    constexpr uint32_t padding_capacity() const { return batch_limit / width + 1; }
    constexpr uint32_t total_rows() const { return read_dummy() + 1 + padding_capacity(); }

    constexpr uint32_t live(uint32_t rank) const {
        assert(rank < live_capacity());
        return rank;
    }

    constexpr uint32_t pad_write(uint32_t index) const {
        assert(index < padding_capacity());
        return read_dummy() + 1 + index;
    }
};

struct qsa_packed_pools {
    static constexpr uint32_t width = 4;
    std::vector<int32_t> indices;
    std::vector<int32_t> representatives;
    std::vector<uint8_t> occupied;
    qsa_compact_prefix   compact;

    void truncate(size_t count) {
        while (representatives.size() > count) {
            occupied[representatives.back()] = 0;
            representatives.pop_back();
        }
        indices.resize(representatives.size() * width);
        if (ggml_qsa_compact_device_enabled()) {
            compact.update(indices, representatives.size());
        }
    }

    template <class Pools, class Cells>
    void extend(uint32_t capacity, const Pools & pools, const Cells & cells) {
        occupied.resize(capacity, 0);
        const size_t retained = representatives.size();
        for (size_t i = representatives.size(); i < pools.size(); ++i) {
            const size_t j = pools[i];
            for (size_t k = 0; k < width; ++k) {
                indices.push_back(cells[j + k].second);
            }
            const int32_t rep = indices.back();
            representatives.push_back(rep);
            occupied[rep] = 1;
        }
        if (ggml_qsa_compact_device_enabled()) {
            compact.update(indices, retained);
        }
    }

    void publish(int32_t * cells, int32_t * members) const {
        std::copy(representatives.begin(), representatives.end(), cells);
        std::copy(indices.begin(), indices.end(), members);
    }
};

inline char qsa_compact_index_op[]      = "qwen4op_qsa_compact_indices_v1";
inline char qsa_compact_mask_op[]       = "qwen4op_qsa_compact_mask_v1";
inline char qsa_pool_mean_op[]          = "qwen4op_qsa_pool_mean_v1";
inline char qsa_decode_scan_op[]        = "qwen4op_qsa_decode_scan_v1";
inline char qsa_decode_scan_shape_op[]  = "qwen4op_qsa_decode_scan_shape_v1";

inline constexpr int64_t qsa_descriptor_cells = sizeof(qsa_compact_pools) / sizeof(int32_t);
inline constexpr int64_t qsa_members_and_rep  = qsa_compact_pools::width + 1;
static_assert(sizeof(qsa_compact_pools) % sizeof(int32_t) == 0);
static_assert(std::is_trivially_copyable_v<qsa_compact_pools>);
static_assert(qsa_descriptor_cells == 151);

inline bool qsa_shape_input_supported(const ggml_tensor * dst) {
    const ggml_tensor * desc = dst->src[0];
    return desc != nullptr && dst->src[1] == nullptr &&
           desc->type == GGML_TYPE_I32 && ggml_is_vector(desc) &&
           desc->ne[0] == qsa_descriptor_cells &&
           ggml_is_contiguous(desc) && ggml_is_contiguous(dst);
}

inline bool qsa_graph_indices_supported(const ggml_tensor * dst) {
    return qsa_shape_input_supported(dst) && dst->type == GGML_TYPE_I32 && ggml_is_vector(dst) &&
           dst->ne[0] > 0 && dst->ne[0] % qsa_members_and_rep == 0;
}

inline bool qsa_graph_mask_supported(const ggml_tensor * dst) {
    return qsa_shape_input_supported(dst) && dst->type == GGML_TYPE_F16 && ggml_is_matrix(dst) &&
           dst->ne[0] > 0 && dst->ne[1] > 0 && dst->ne[1] <= qsa_compact_pools::token_limit;
}

inline bool qsa_pool_mean_supported_common(const ggml_tensor * dst) {
    const ggml_tensor * raw = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    if (!raw || !ids || dst->src[2] != nullptr) {
        return false;
    }
    if (raw->type != GGML_TYPE_Q4_0 && raw->type != GGML_TYPE_Q8_0 && raw->type != GGML_TYPE_F16) {
        return false;
    }
    return ggml_is_matrix(raw) && ggml_is_contiguous_rows(raw) && raw->ne[0] == 128 &&
           (raw->nb[1] == ggml_row_size(raw->type, 128) || raw->nb[1] == ggml_row_size(raw->type, 256)) &&
           ids->type == GGML_TYPE_I32 && ids->ne[0] == 4 && ggml_is_matrix(ids) && ggml_is_contiguous(ids) &&
           ids->ne[1] >= 1 &&
           dst->type == GGML_TYPE_F32 && dst->ne[0] == 128 && dst->ne[1] == ids->ne[1] &&
           ggml_is_matrix(dst) && ggml_is_contiguous(dst);
}

inline bool qsa_decode_scan_supported_common(const ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * w    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * ids  = dst->src[4];
    if (!q || !k || !w || !mask || !ids || dst->src[5] != nullptr) {
        return false;
    }
    const int64_t n = q->ne[2];
    const int64_t p = ids->ne[0];
    return n >= 1 && n <= 4 && p > 0 && p <= k->ne[1] && p < INT32_MAX && k->ne[1] < INT32_MAX &&
           q->type == GGML_TYPE_F32 && q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1 &&
           q->nb[0] == sizeof(float) && q->nb[1] % sizeof(float) == 0 && q->nb[2] % sizeof(float) == 0 &&
           (k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_F16) &&
           k->ne[0] == 128 && ggml_is_matrix(k) && ggml_is_contiguous_rows(k) &&
           (k->nb[1] == ggml_row_size(k->type, 128) || k->nb[1] == ggml_row_size(k->type, 256)) &&
           ids->type == GGML_TYPE_I32 && ggml_is_vector(ids) && ggml_is_contiguous(ids) &&
           w->type == GGML_TYPE_F32 && w->ne[0] == 4 && w->ne[1] == n &&
           ggml_is_matrix(w) && ggml_is_contiguous(w) &&
           mask->type == GGML_TYPE_F16 && mask->ne[0] == p && mask->ne[1] == n &&
           ggml_is_matrix(mask) && ggml_is_contiguous(mask) &&
           dst->type == GGML_TYPE_F32 && dst->ne[0] == p && dst->ne[1] == n &&
           ggml_is_matrix(dst) && ggml_is_contiguous(dst);
}

inline bool qsa_decode_scan_shape_supported_common(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * w     = dst->src[2];
    const ggml_tensor * shape = dst->src[3];
    if (!q || !k || !w || !shape || dst->src[4] != nullptr || dst->src[5] != nullptr) {
        return false;
    }
    const int64_t n = q->ne[2];
    const int64_t p = dst->ne[0];
    return n >= 1 && n <= 4 && p > 0 && p <= k->ne[1] && p < INT32_MAX && k->ne[1] < INT32_MAX &&
           q->type == GGML_TYPE_F32 && q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1 &&
           q->nb[0] == sizeof(float) && q->nb[1] % sizeof(float) == 0 && q->nb[2] % sizeof(float) == 0 &&
           (k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_F16) &&
           k->ne[0] == 128 && ggml_is_matrix(k) && ggml_is_contiguous_rows(k) &&
           k->nb[1] == ggml_row_size(k->type, 128) &&
           shape->type == GGML_TYPE_I32 && shape->ne[0] == qsa_descriptor_cells &&
           ggml_is_vector(shape) && ggml_is_contiguous(shape) &&
           w->type == GGML_TYPE_F32 && w->ne[0] == 4 && w->ne[1] == n &&
           ggml_is_matrix(w) && ggml_is_contiguous(w) &&
           dst->type == GGML_TYPE_F32 && dst->ne[1] == n &&
           ggml_is_matrix(dst) && ggml_is_contiguous(dst);
}

struct qsa_graph_inputs {
    ggml_tensor * descriptor;
    ggml_tensor * members;
    ggml_tensor * representatives;
    ggml_tensor * mask;
};

inline qsa_graph_inputs qsa_graph_expand(ggml_context * ctx, int64_t pools, int64_t tokens) {
    constexpr int64_t width = qsa_compact_pools::width;
    ggml_tensor * desc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, qsa_descriptor_cells);
    ggml_set_input(desc);
    ggml_tensor * arguments[] = { desc };
    ggml_tensor * indices = ggml_custom_4d(ctx, GGML_TYPE_I32, pools * qsa_members_and_rep, 1, 1, 1,
                                           arguments, 1, nullptr, GGML_N_TASKS_MAX, qsa_compact_index_op);
    ggml_tensor * members = ggml_view_2d(ctx, indices, width, pools, width * sizeof(int32_t), 0);
    ggml_tensor * representatives = ggml_view_1d(ctx, indices, pools, pools * width * sizeof(int32_t));
    ggml_tensor * mask = ggml_custom_4d(ctx, GGML_TYPE_F16, pools, tokens, 1, 1,
                                        arguments, 1, nullptr, GGML_N_TASKS_MAX, qsa_compact_mask_op);
    return { desc, members, representatives, mask };
}
