#pragma once

// Pure-C++ static (i, k) loop-conditioning precomputation for Dory 2.0 (Track A2.3).
// Hoists sinusoidal (progress, budget) embeddings and per-loop/per-layer AdaLN/gate
// linear projections out of the per-token compute graph when conditioning weights
// are constant and no LoRA adapters are active.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sandrune {
namespace dory2 {

struct LinearF32 {
    int64_t in_dim = 0;
    int64_t out_dim = 0;
    std::vector<float> weight; // row-major [out_dim, in_dim]
    std::vector<float> bias;   // [out_dim]

    bool valid() const {
        return in_dim > 0 && out_dim > 0 &&
               weight.size() == size_t(in_dim) * size_t(out_dim) &&
               bias.size() == size_t(out_dim);
    }
};

struct LayerCondWeightsF32 {
    bool active = false;
    bool has_adapter = false;
    LinearF32 gamma;
    LinearF32 beta;
    LinearF32 gate;
    LinearF32 adapter_gate;
};

struct StaticCondCache {
    uint32_t n_loops = 0;
    uint32_t max_loops = 0;
    uint32_t n_embd = 0;
    uint32_t n_cond = 0;
    uint32_t adapter_rank = 0;
    bool input_mixing = false;

    // Indexed by loop k in [0, n_loops).
    std::vector<std::vector<float>> conditions;   // [n_cond]
    std::vector<std::vector<float>> entry_scale;  // [n_embd] (1 + entry_gamma(c_k))
    std::vector<std::vector<float>> entry_beta;   // [n_embd]
    std::vector<std::vector<float>> entry_mix;    // [n_embd] (populated iff input_mixing)
    std::vector<std::vector<float>> exit_gate;    // [n_embd] ((k == 0 ? 1 : 0) + exit_gate(c_k))

    // Indexed by virtual layer il in [0, n_layer).
    std::vector<std::vector<float>> layer_scale;        // [n_embd] (1 + gamma(c))
    std::vector<std::vector<float>> layer_beta;         // [n_embd]
    std::vector<std::vector<float>> layer_gate;         // [n_embd] (1 + gate(c))
    std::vector<std::vector<float>> layer_adapter_gate; // [adapter_rank]
};

inline bool is_all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

inline void sinusoidal_embed_f32(float value, uint32_t n_cond, std::vector<float> & out) {
    const uint32_t half = n_cond / 2u;
    out.assign(n_cond, 0.0f);
    if (half == 0u) {
        return;
    }
    const float inv_half_neg_log = -std::log(100.0f) / static_cast<float>(half);
    for (uint32_t j = 0u; j < half; ++j) {
        const float freq = std::exp(static_cast<float>(j) * inv_half_neg_log);
        const float arg = 100.0f * value * freq;
        out[j] = std::cos(arg);
        out[half + j] = std::sin(arg);
    }
}

inline bool linear_f32(const LinearF32 & layer, const std::vector<float> & x, std::vector<float> & out) {
    if (!layer.valid() || x.size() != static_cast<size_t>(layer.in_dim)) {
        return false;
    }
    out.resize(static_cast<size_t>(layer.out_dim));
    for (int64_t o = 0; o < layer.out_dim; ++o) {
        const float * w_row = layer.weight.data() + static_cast<size_t>(o) * static_cast<size_t>(layer.in_dim);
        double acc = static_cast<double>(layer.bias[static_cast<size_t>(o)]);
        for (int64_t j = 0; j < layer.in_dim; ++j) {
            acc += static_cast<double>(w_row[j]) * static_cast<double>(x[static_cast<size_t>(j)]);
        }
        out[static_cast<size_t>(o)] = static_cast<float>(acc);
    }
    return is_all_finite(out);
}

inline void silu_inplace_f32(std::vector<float> & x) {
    for (float & v : x) {
        v = v / (1.0f + std::exp(-v));
    }
}

inline void scale_bias_inplace_f32(std::vector<float> & x, float scale, float bias) {
    for (float & v : x) {
        v = v * scale + bias;
    }
}

inline bool compute_condition_f32(
    float progress,
    float budget,
    uint32_t n_cond,
    const LinearF32 & cond_up,
    const LinearF32 & cond_down,
    std::vector<float> & out
) {
    if (n_cond == 0u || (n_cond % 2u) != 0u || !std::isfinite(progress) || !std::isfinite(budget)) {
        return false;
    }
    std::vector<float> emb_p;
    std::vector<float> emb_b;
    sinusoidal_embed_f32(progress, n_cond, emb_p);
    sinusoidal_embed_f32(budget, n_cond, emb_b);
    std::vector<float> cat;
    cat.reserve(static_cast<size_t>(n_cond) * 2u);
    cat.insert(cat.end(), emb_p.begin(), emb_p.end());
    cat.insert(cat.end(), emb_b.begin(), emb_b.end());

    std::vector<float> hidden;
    if (!linear_f32(cond_up, cat, hidden)) {
        return false;
    }
    silu_inplace_f32(hidden);
    return linear_f32(cond_down, hidden, out);
}

inline bool build_static_cond_cache(
    uint32_t n_input,
    uint32_t n_recurrent,
    uint32_t n_output,
    uint32_t n_loops,
    uint32_t max_loops,
    uint32_t n_embd,
    uint32_t n_cond,
    uint32_t adapter_rank,
    bool input_mixing,
    const LinearF32 & cond_up,
    const LinearF32 & cond_down,
    const LinearF32 & entry_gamma,
    const LinearF32 & entry_beta,
    const LinearF32 & exit_gate,
    const LinearF32 & input_mix,
    const std::vector<LayerCondWeightsF32> & layer_weights,
    StaticCondCache & out
) {
    const uint64_t n_virtual_u64 = uint64_t(n_input) + uint64_t(n_recurrent) * uint64_t(n_loops) + uint64_t(n_output);
    if (!n_loops || !max_loops || !n_embd || !n_cond || (n_cond % 2u) != 0u ||
        layer_weights.size() != static_cast<size_t>(n_virtual_u64)) {
        return false;
    }
    if (!cond_up.valid() || !cond_down.valid() || !entry_gamma.valid() || !entry_beta.valid() || !exit_gate.valid()) {
        return false;
    }
    if (input_mixing && !input_mix.valid()) {
        return false;
    }

    StaticCondCache tmp;
    tmp.n_loops = n_loops;
    tmp.max_loops = max_loops;
    tmp.n_embd = n_embd;
    tmp.n_cond = n_cond;
    tmp.adapter_rank = adapter_rank;
    tmp.input_mixing = input_mixing;

    tmp.conditions.resize(n_loops);
    tmp.entry_scale.resize(n_loops);
    tmp.entry_beta.resize(n_loops);
    tmp.entry_mix.resize(n_loops);
    tmp.exit_gate.resize(n_loops);

    const float budget = static_cast<float>(std::min(n_loops, max_loops)) / static_cast<float>(max_loops);
    for (uint32_t k = 0u; k < n_loops; ++k) {
        const float progress = static_cast<float>(k + 1u) / static_cast<float>(n_loops);
        if (!compute_condition_f32(progress, budget, n_cond, cond_up, cond_down, tmp.conditions[k])) {
            return false;
        }
        if (k > 0u) {
            if (!linear_f32(entry_gamma, tmp.conditions[k], tmp.entry_scale[k])) {
                return false;
            }
            scale_bias_inplace_f32(tmp.entry_scale[k], 1.0f, 1.0f);
            if (!linear_f32(entry_beta, tmp.conditions[k], tmp.entry_beta[k])) {
                return false;
            }
            if (input_mixing && !linear_f32(input_mix, tmp.conditions[k], tmp.entry_mix[k])) {
                return false;
            }
        }
        if (!linear_f32(exit_gate, tmp.conditions[k], tmp.exit_gate[k])) {
            return false;
        }
        scale_bias_inplace_f32(tmp.exit_gate[k], 1.0f, k == 0u ? 1.0f : 0.0f);
    }

    const size_t n_virtual = static_cast<size_t>(n_virtual_u64);
    tmp.layer_scale.resize(n_virtual);
    tmp.layer_beta.resize(n_virtual);
    tmp.layer_gate.resize(n_virtual);
    tmp.layer_adapter_gate.resize(n_virtual);

    size_t il = n_input;
    for (uint32_t k = 0u; k < n_loops; ++k) {
        for (uint32_t i = 0u; i < n_recurrent; ++i, ++il) {
            const auto & lw = layer_weights[il];
            if (!lw.active) {
                return false;
            }
            if (!linear_f32(lw.gamma, tmp.conditions[k], tmp.layer_scale[il])) {
                return false;
            }
            scale_bias_inplace_f32(tmp.layer_scale[il], 1.0f, 1.0f);
            if (!linear_f32(lw.beta, tmp.conditions[k], tmp.layer_beta[il])) {
                return false;
            }
            if (!linear_f32(lw.gate, tmp.conditions[k], tmp.layer_gate[il])) {
                return false;
            }
            scale_bias_inplace_f32(tmp.layer_gate[il], 1.0f, 1.0f);
            if (lw.has_adapter) {
                if (!linear_f32(lw.adapter_gate, tmp.conditions[k], tmp.layer_adapter_gate[il])) {
                    return false;
                }
            }
        }
    }
    for (uint32_t i = 0u; i < n_output; ++i, ++il) {
        const auto & lw = layer_weights[il];
        if (!lw.active) {
            return false;
        }
        if (!linear_f32(lw.gamma, tmp.conditions.back(), tmp.layer_scale[il])) {
            return false;
        }
        scale_bias_inplace_f32(tmp.layer_scale[il], 1.0f, 1.0f);
        if (!linear_f32(lw.beta, tmp.conditions.back(), tmp.layer_beta[il])) {
            return false;
        }
        if (!linear_f32(lw.gate, tmp.conditions.back(), tmp.layer_gate[il])) {
            return false;
        }
        scale_bias_inplace_f32(tmp.layer_gate[il], 1.0f, 1.0f);
        if (lw.has_adapter) {
            if (!linear_f32(lw.adapter_gate, tmp.conditions.back(), tmp.layer_adapter_gate[il])) {
                return false;
            }
        }
    }

    out = std::move(tmp);
    return true;
}

} // namespace dory2
} // namespace sandrune
