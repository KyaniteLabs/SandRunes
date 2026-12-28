#include "dory2_cond_hoist.hpp"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

static void check_true(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

static sandrune::dory2::LinearF32 make_linear(std::mt19937 & rng, int64_t in_dim, int64_t out_dim, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    sandrune::dory2::LinearF32 l;
    l.in_dim = in_dim;
    l.out_dim = out_dim;
    l.weight.resize(static_cast<size_t>(in_dim) * static_cast<size_t>(out_dim));
    l.bias.resize(static_cast<size_t>(out_dim));
    for (float & v : l.weight) v = dist(rng);
    for (float & v : l.bias) v = dist(rng);
    return l;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return 1e30f;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

int main() {
    // Negative control: max_abs_diff must fail closed on NaN instead of returning 0.0.
    check_true(!std::isfinite(max_abs_diff({ std::numeric_limits<float>::quiet_NaN(), 1.0f }, { 0.0f, 1.0f })),
        "max_abs_diff fails closed on NaN");

    std::mt19937 rng(20261223u);
    const uint32_t n_input = 2;
    const uint32_t n_recurrent = 3;
    const uint32_t n_output = 2;
    const uint32_t n_loops = 4;
    const uint32_t max_loops = 4;
    const uint32_t n_embd = 16;
    const uint32_t n_cond = 8;
    const uint32_t adapter_rank = 4;
    const size_t n_virtual = n_input + n_recurrent * n_loops + n_output;

    auto cond_up = make_linear(rng, 2 * n_cond, n_cond, 0.2f);
    auto cond_down = make_linear(rng, n_cond, n_cond, 0.2f);
    auto entry_gamma = make_linear(rng, n_cond, n_embd, 0.1f);
    auto entry_beta = make_linear(rng, n_cond, n_embd, 0.1f);
    auto exit_gate = make_linear(rng, n_cond, n_embd, 0.1f);
    auto input_mix = make_linear(rng, n_cond, n_embd, 0.1f);

    std::vector<sandrune::dory2::LayerCondWeightsF32> lws(n_virtual);
    for (size_t il = n_input; il < n_virtual; ++il) {
        lws[il].active = true;
        lws[il].has_adapter = (il % 2 == 0);
        lws[il].gamma = make_linear(rng, n_cond, n_embd, 0.1f);
        lws[il].beta = make_linear(rng, n_cond, n_embd, 0.1f);
        lws[il].gate = make_linear(rng, n_cond, n_embd, 0.1f);
        if (lws[il].has_adapter) {
            lws[il].adapter_gate = make_linear(rng, n_cond, adapter_rank, 0.1f);
        }
    }

    sandrune::dory2::StaticCondCache cache;
    check_true(sandrune::dory2::build_static_cond_cache(
        n_input, n_recurrent, n_output, n_loops, max_loops,
        n_embd, n_cond, adapter_rank, true,
        cond_up, cond_down, entry_gamma, entry_beta, exit_gate, input_mix, lws, cache),
        "build_static_cond_cache valid");

    // Verify exact parity (< 1e-5) against direct unhoisted evaluation.
    const float budget = static_cast<float>(std::min(n_loops, max_loops)) / static_cast<float>(max_loops);
    for (uint32_t k = 0; k < n_loops; ++k) {
        const float progress = static_cast<float>(k + 1u) / static_cast<float>(n_loops);
        std::vector<float> ref_c;
        check_true(sandrune::dory2::compute_condition_f32(progress, budget, n_cond, cond_up, cond_down, ref_c),
            "ref compute_condition_f32");
        check_true(max_abs_diff(ref_c, cache.conditions[k]) < 1e-6f, "condition parity");

        std::vector<float> ref_xg;
        sandrune::dory2::linear_f32(exit_gate, ref_c, ref_xg);
        sandrune::dory2::scale_bias_inplace_f32(ref_xg, 1.0f, k == 0u ? 1.0f : 0.0f);
        check_true(max_abs_diff(ref_xg, cache.exit_gate[k]) < 1e-5f, "exit_gate parity");

        if (k > 0u) {
            std::vector<float> ref_eg, ref_eb, ref_im;
            sandrune::dory2::linear_f32(entry_gamma, ref_c, ref_eg);
            sandrune::dory2::scale_bias_inplace_f32(ref_eg, 1.0f, 1.0f);
            sandrune::dory2::linear_f32(entry_beta, ref_c, ref_eb);
            sandrune::dory2::linear_f32(input_mix, ref_c, ref_im);
            check_true(max_abs_diff(ref_eg, cache.entry_scale[k]) < 1e-5f, "entry_scale parity");
            check_true(max_abs_diff(ref_eb, cache.entry_beta[k]) < 1e-5f, "entry_beta parity");
            check_true(max_abs_diff(ref_im, cache.entry_mix[k]) < 1e-5f, "entry_mix parity");
        }
    }

    for (size_t il = n_input; il < n_virtual; ++il) {
        const uint32_t k = (il < n_input + n_recurrent * n_loops)
            ? static_cast<uint32_t>((il - n_input) / n_recurrent)
            : (n_loops - 1u);
        std::vector<float> ref_g, ref_b, ref_t;
        sandrune::dory2::linear_f32(lws[il].gamma, cache.conditions[k], ref_g);
        sandrune::dory2::scale_bias_inplace_f32(ref_g, 1.0f, 1.0f);
        sandrune::dory2::linear_f32(lws[il].beta, cache.conditions[k], ref_b);
        sandrune::dory2::linear_f32(lws[il].gate, cache.conditions[k], ref_t);
        sandrune::dory2::scale_bias_inplace_f32(ref_t, 1.0f, 1.0f);
        check_true(max_abs_diff(ref_g, cache.layer_scale[il]) < 1e-5f, "layer_scale parity");
        check_true(max_abs_diff(ref_b, cache.layer_beta[il]) < 1e-5f, "layer_beta parity");
        check_true(max_abs_diff(ref_t, cache.layer_gate[il]) < 1e-5f, "layer_gate parity");
        if (lws[il].has_adapter) {
            std::vector<float> ref_ag;
            sandrune::dory2::linear_f32(lws[il].adapter_gate, cache.conditions[k], ref_ag);
            check_true(max_abs_diff(ref_ag, cache.layer_adapter_gate[il]) < 1e-5f, "layer_adapter_gate parity");
        }
    }

    // Fail-closed checks: odd n_cond, NaN bias, missing input_mix.
    sandrune::dory2::StaticCondCache bad;
    check_true(!sandrune::dory2::build_static_cond_cache(
        n_input, n_recurrent, n_output, n_loops, max_loops,
        n_embd, n_cond + 1u, adapter_rank, true,
        cond_up, cond_down, entry_gamma, entry_beta, exit_gate, input_mix, lws, bad),
        "reject odd n_cond");

    auto nan_bias = entry_beta;
    nan_bias.bias[0] = std::nanf("");
    check_true(!sandrune::dory2::build_static_cond_cache(
        n_input, n_recurrent, n_output, n_loops, max_loops,
        n_embd, n_cond, adapter_rank, true,
        cond_up, cond_down, entry_gamma, nan_bias, exit_gate, input_mix, lws, bad),
        "reject NaN bias");

    sandrune::dory2::LinearF32 empty_lin;
    check_true(!sandrune::dory2::build_static_cond_cache(
        n_input, n_recurrent, n_output, n_loops, max_loops,
        n_embd, n_cond, adapter_rank, true,
        cond_up, cond_down, entry_gamma, entry_beta, exit_gate, empty_lin, lws, bad),
        "reject missing input_mix");

    // Public capability helper must fail closed on null buffer handle without dereferencing.
    check_true(!ggml_backend_buffer_supports_get_tensor(nullptr),
        "ggml_backend_buffer_supports_get_tensor(nullptr) returns false");

    std::printf("test-dory2-cond-hoist: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
