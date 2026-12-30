#include "models.h"
#include "dory2_cond_hoist.hpp"
#include "llama-memory-recurrent.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

// opt-in non-negative integer override; unset -> def, anything else fails closed
uint32_t dory2_env_u32(const char * name, uint32_t def) {
    const char * env = std::getenv(name);
    if (env == nullptr) {
        return def;
    }
    if (env[0] >= '0' && env[0] <= '9') {
        errno = 0;
        char * end = nullptr;
        const unsigned long v = std::strtoul(env, &end, 10);
        if (errno == 0 && end != env && *end == '\0' && v <= std::numeric_limits<uint32_t>::max()) {
            return (uint32_t) v;
        }
    }
    throw std::runtime_error(std::string(name) + " must be a non-negative integer");
}

bool dory2_read_tensor_f32(const ggml_tensor * t, std::vector<float> & out) {
    // common_fit_params probes tensors before allocation (buffer set, data null),
    // and CPU_REPACK / KleidiAI buffers leave iface.get_tensor null.
    ggml_backend_buffer_t buf = t ? (t->view_src ? t->view_src->buffer : t->buffer) : nullptr;
    if (!t || !buf || !ggml_backend_buffer_supports_get_tensor(buf) || !t->data || !ggml_is_contiguous(t)) {
        return false;
    }
    const int64_t n = ggml_nelements(t);
    if (n <= 0) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(t);
    out.resize(static_cast<size_t>(n));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, nbytes);
        return sandrune::dory2::is_all_finite(out);
    }
    const ggml_type_traits * traits = ggml_get_type_traits(t->type);
    if (!traits || !traits->to_float) {
        return false;
    }
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    traits->to_float(raw.data(), out.data(), n);
    return sandrune::dory2::is_all_finite(out);
}

bool dory2_read_linear_f32(const llama_model_dory2::linear & l, sandrune::dory2::LinearF32 & out) {
    if (!l.weight || !l.bias || l.weight->ne[1] != l.bias->ne[0]) {
        return false;
    }
    out.in_dim = l.weight->ne[0];
    out.out_dim = l.weight->ne[1];
    return dory2_read_tensor_f32(l.weight, out.weight) && dory2_read_tensor_f32(l.bias, out.bias) && out.valid();
}

class llm_graph_input_dory2_cond : public llm_graph_input_i {
public:
    struct Entry {
        ggml_tensor * tensor = nullptr;
        const std::vector<float> * data = nullptr;
    };

    explicit llm_graph_input_dory2_cond(std::shared_ptr<const sandrune::dory2::StaticCondCache> cache) :
        cache(std::move(cache)) {}

    void add(ggml_tensor * t, const std::vector<float> * d) {
        if (t && d && !d->empty()) {
            entries.push_back({ t, d });
        }
    }

    void set_input(const llama_ubatch * /*ubatch*/) override {
        // Always re-upload: ggml_gallocr may reclaim input slots across reused compute passes.
        for (const auto & e : entries) {
            GGML_ASSERT(e.tensor && e.data);
            ggml_backend_tensor_set(e.tensor, e.data->data(), 0, e.data->size() * sizeof(float));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return !params.loras || params.loras->empty();
    }

private:
    std::shared_ptr<const sandrune::dory2::StaticCondCache> cache;
    std::vector<Entry> entries;
};

class llm_graph_input_dory2_col : public llm_graph_input_i {
public:
    llm_graph_input_dory2_col(llama_dory2_graph_mode mode, const int64_t * col_ptr) :
        mode(mode), col_ptr(col_ptr) {}

    ggml_tensor * col_t = nullptr;

    void set_input(const llama_ubatch * /*ubatch*/) override {
        GGML_ASSERT(col_t && col_ptr);
        ggml_backend_tensor_set(col_t, col_ptr, 0, sizeof(int64_t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.dory2_mode == mode && params.dory2_record_col == col_ptr;
    }

private:
    llama_dory2_graph_mode mode;
    const int64_t * col_ptr = nullptr;
};

} // namespace

std::shared_ptr<const sandrune::dory2::StaticCondCache> llama_model_dory2::get_static_cond_cache(uint32_t active_loops) const {
    if (active_loops == 0 || active_loops > n_loops) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(static_cond_mutex);
    auto it = static_cond_caches.find(active_loops);
    if (it != static_cond_caches.end() && it->second) {
        return it->second;
    }
    sandrune::dory2::LinearF32 w_up, w_down, w_eg, w_eb, w_xg, w_im;
    if (!dory2_read_linear_f32(cond_up, w_up) ||
        !dory2_read_linear_f32(cond_down, w_down) ||
        !dory2_read_linear_f32(entry_gamma, w_eg) ||
        !dory2_read_linear_f32(entry_beta, w_eb) ||
        !dory2_read_linear_f32(exit_gate, w_xg)) {
        return nullptr;
    }
    if (input_mixing && !dory2_read_linear_f32(input_mix, w_im)) {
        return nullptr;
    }
    const size_t n_virtual_active = size_t(n_input) + size_t(active_loops) * size_t(n_recurrent) + size_t(n_output);
    const size_t full_out_base    = size_t(n_input) + size_t(n_loops) * size_t(n_recurrent);
    const size_t active_out_base  = size_t(n_input) + size_t(active_loops) * size_t(n_recurrent);
    std::vector<sandrune::dory2::LayerCondWeightsF32> lws(n_virtual_active);
    for (size_t il = n_input; il < n_virtual_active; ++il) {
        const size_t src_il = (il < active_out_base) ? il : (full_out_base + (il - active_out_base));
        const auto & c = cond[src_il];
        auto & lw = lws[il];
        if (!dory2_read_linear_f32(c.gamma, lw.gamma) ||
            !dory2_read_linear_f32(c.beta, lw.beta) ||
            !dory2_read_linear_f32(c.gate, lw.gate)) {
            return nullptr;
        }
        lw.active = true;
        if (c.adapter_down) {
            if (!dory2_read_linear_f32(c.adapter_gate, lw.adapter_gate)) {
                return nullptr;
            }
            lw.has_adapter = true;
        }
    }
    auto built = std::make_shared<sandrune::dory2::StaticCondCache>();
    if (!sandrune::dory2::build_static_cond_cache(
            n_input, n_recurrent, n_output, active_loops, max_loops,
            hparams.n_embd, n_cond, adapter_rank, input_mixing,
            w_up, w_down, w_eg, w_eb, w_xg, w_im, lws, *built)) {
        return nullptr;
    }
    static_cond_caches[active_loops] = built;
    return built;
}

void llama_model_dory2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_INPUT_LAYER_COUNT, n_input);
    ml.get_key(LLM_KV_RECURRENT_LAYER_COUNT, n_recurrent);
    ml.get_key(LLM_KV_OUTPUT_LAYER_COUNT, n_output);
    ml.get_key(LLM_KV_NUM_LOOPS, n_loops);
    ml.get_key(LLM_KV_LAYER_PATTERN, pattern);
    ml.get_key(LLM_KV_LOOP_CONDITIONING_HIDDEN_SIZE, n_cond);
    ml.get_key(LLM_KV_LOOP_CONDITIONING_MAX_LOOPS, max_loops);
    ml.get_key(LLM_KV_LOOP_ADAPTER_RANK, adapter_rank);
    ml.get_key(LLM_KV_LOOP_INPUT_MIXING, input_mixing);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL, hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE, hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE, hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT, hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_HOUSEHOLDER_COUNT, hparams.ssm_n_householder);
    std::string cache_mode;
    ml.get_key(LLM_KV_RECURRENT_KV_CACHE_MODE, cache_mode);
    if (params.dory2_kv_mode != nullptr) {
        cache_mode = params.dory2_kv_mode;
    } else if (const char * env_kv_mode = std::getenv("SANDRUNE_DORY2_KV_MODE"); env_kv_mode != nullptr) {
        if (env_kv_mode[0] == '\0') {
            throw std::runtime_error("SANDRUNE_DORY2_KV_MODE must be per_loop or last_loop");
        }
        cache_mode = env_kv_mode;
    }
    if (cache_mode != "per_loop" && cache_mode != "last_loop") {
        throw std::runtime_error("Dory 2.0 recurrent_kv_cache_mode must be per_loop or last_loop");
    }
    is_last_loop_kv = (cache_mode == "last_loop");

    // ROLM loop KV reuse (opt-in): windowed recurrent passes keep attention sinks by default
    loop_kv_window = dory2_env_u32("SANDRUNE_LOOP_KV_REUSE_WINDOW", 0);
    loop_kv_sink   = dory2_env_u32("SANDRUNE_LOOP_KV_REUSE_SINK", loop_kv_window > 0 ? 4 : 0);
    if (loop_kv_window > uint32_t(INT32_MAX / 2) || loop_kv_sink > uint32_t(INT32_MAX / 2)) {
        throw std::runtime_error("SANDRUNE_LOOP_KV_REUSE_WINDOW/SINK must be at most " + std::to_string(INT32_MAX / 2));
    }

    const uint64_t n_physical = uint64_t(n_input) + n_recurrent + n_output;
    const uint64_t n_virtual = uint64_t(n_input) + uint64_t(n_recurrent)*n_loops + n_output;
    if (!n_recurrent || !n_loops || !max_loops || n_virtual > LLAMA_MAX_LAYERS ||
            n_physical != hparams.n_layer_all || pattern.size() != n_physical ||
            pattern.find_first_not_of("M*-") != std::string::npos ||
            !n_cond || n_cond % 2 || n_cond > hparams.n_embd || adapter_rank > hparams.n_embd) {
        throw std::runtime_error("invalid Dory 2.0 recurrence metadata");
    }
    const uint32_t nh = hparams.n_head(0);
    const uint32_t nk = hparams.n_head_kv(0);
    const uint32_t nf = hparams.n_ff(0);
    const uint32_t hv = hparams.ssm_dt_rank;
    const uint32_t hk = hparams.ssm_n_group;
    const uint32_t sk = hparams.ssm_d_state;
    const uint32_t inner = hparams.ssm_d_inner;
    const uint32_t m = hparams.ssm_n_householder;
    if (!nh || !nk || nh % nk || !nf || !hparams.n_embd_head_k() ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() || !hv || !hk || hv % hk ||
            !inner || inner % hv || !sk || !m || m > 16 || hparams.ssm_d_conv < 2 ||
            !(hparams.f_norm_rms_eps > 0 && std::isfinite(hparams.f_norm_rms_eps))) {
        throw std::runtime_error("invalid Dory 2.0 attention dimensions");
    }
    const uint64_t conv_dim = uint64_t(m)*inner + uint64_t(m + 1)*hk*sk;
    if (conv_dim > std::numeric_limits<uint32_t>::max() / (hparams.ssm_d_conv - 1) ||
            uint64_t(sk)*inner > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Dory 2.0 recurrent state dimensions overflow");
    }

    for (uint32_t i = 0; i < n_input; ++i) {
        physical.push_back(i);
    }
    for (uint32_t k = 0; k < n_loops; ++k) {
        for (uint32_t i = 0; i < n_recurrent; ++i) {
            physical.push_back(n_input + i);
        }
    }
    for (uint32_t i = 0; i < n_output; ++i) {
        physical.push_back(n_input + n_recurrent + i);
    }
    hparams.n_layer_all = n_virtual;
    for (uint32_t il = 0; il < n_virtual; ++il) {
        const uint32_t p = physical[il];
        const char kind = pattern[p];
        const bool recurrent_attn = kind == '*' && p >= n_input && p < n_input + n_recurrent;
        // Only attention KV is shared across loops; GDP and convolution states remain per-loop.
        cache_layer.push_back(recurrent_attn && cache_mode == "last_loop" ? p : il);
        hparams.n_head_arr[il] = nh;
        hparams.n_head_kv_arr[il] = kind == '*' ? nk : 0;
        hparams.n_ff_arr[il] = kind == '-' ? nf : 0;
        hparams.is_recr_impl[il] = kind == 'M';
    }
    type = LLM_TYPE_4B;
}

void llama_model_dory2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    const auto load_linear = [&](linear & l, llm_tensor role, int64_t in, int64_t out, int p = -1) {
        l.weight = create_tensor(tn(role, "weight", p), {in, out}, 0);
        l.bias = create_tensor(tn(role, "bias", p), {out}, 0);
    };
    load_linear(cond_up, LLM_TENSOR_LOOP_COND_UP, 2*n_cond, n_cond);
    load_linear(cond_down, LLM_TENSOR_LOOP_COND_DOWN, n_cond, n_cond);
    load_linear(entry_gamma, LLM_TENSOR_LOOP_ENTRY_GAMMA, n_cond, n_embd);
    load_linear(entry_beta, LLM_TENSOR_LOOP_ENTRY_BETA, n_cond, n_embd);
    load_linear(exit_gate, LLM_TENSOR_LOOP_EXIT_GATE, n_cond, n_embd);
    if (input_mixing) {
        load_linear(input_mix, LLM_TENSOR_LOOP_INPUT_MIX, n_cond, n_embd);
    }
    load_linear(state_update, LLM_TENSOR_STATE_UPDATE, n_embd, n_embd);
    entry_norm = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM, "weight"), {n_embd}, 0);
    state_alpha = create_tensor(tn(LLM_TENSOR_STATE_ALPHA, "weight"), {n_embd}, 0);

    const int64_t hv = hparams.ssm_dt_rank;
    const int64_t key_dim = int64_t(hparams.ssm_n_group)*hparams.ssm_d_state;
    const int64_t value_dim = hparams.ssm_d_inner;
    const int64_t m = hparams.ssm_n_householder;
    const int64_t conv_dim = m*value_dim + (m + 1)*key_dim;
    cond.resize(n_layer);
    std::vector<int> first(pattern.size(), -1);
    for (int il = 0; il < n_layer; ++il) {
        const int p = physical[il];
        if (first[p] >= 0) {
            layers[il] = layers[first[p]];
            cond[il] = cond[first[p]];
            continue;
        }
        first[p] = il;
        auto & l = layers[il];
        auto & c = cond[il];
        l.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", p), {n_embd}, 0);
        if (p >= (int) n_input) {
            load_linear(c.gamma, LLM_TENSOR_LOOP_GAMMA, n_cond, n_embd, p);
            load_linear(c.beta, LLM_TENSOR_LOOP_BETA, n_cond, n_embd, p);
            load_linear(c.gate, LLM_TENSOR_LOOP_GATE, n_cond, n_embd, p);
            if (adapter_rank) {
                load_linear(c.adapter_gate, LLM_TENSOR_LOOP_ADAPTER_GATE, n_cond, adapter_rank, p);
                c.adapter_up = create_tensor(tn(LLM_TENSOR_LOOP_ADAPTER_UP, "weight", p), {adapter_rank, n_embd}, 0);
                c.adapter_down = create_tensor(tn(LLM_TENSOR_LOOP_ADAPTER_DOWN, "weight", p), {n_embd, adapter_rank}, 0);
            }
        }
        if (pattern[p] == '-') {
            l.ffn_up = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", p), {n_embd, hparams.n_ff(il)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", p), {hparams.n_ff(il), n_embd}, 0);
        } else if (pattern[p] == '*') {
            create_tensor_qkv(l, p, n_embd, n_head*n_embd_head_k, hparams.n_embd_k_gqa(il), hparams.n_embd_v_gqa(il), 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", p), {n_head*n_embd_head_k, n_embd}, 0);
        } else {
            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", p), {n_embd, key_dim}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", p), {n_embd, m*key_dim}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", p), {n_embd, m*value_dim}, 0);
            l.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", p), {n_embd, value_dim}, 0);
            l.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", p), {n_embd, hv}, 0);
            l.ssm_beta = create_tensor(tn(LLM_TENSOR_SSM_BETA, "weight", p), {n_embd, m*hv}, 0);
            l.ssm_a = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, p), {hv}, 0);
            l.ssm_dt = create_tensor(tn(LLM_TENSOR_SSM_DT, "bias", p), {hv}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", p), {hparams.ssm_d_conv, conv_dim}, 0);
            l.ssm_norm = create_tensor(tn(LLM_TENSOR_SSM_NORM, "weight", p), {value_dim}, 0);
            l.ssm_out = create_tensor(tn(LLM_TENSOR_SSM_OUT, "weight", p), {value_dim, n_embd}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_dory2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_dory2::graph::build_linear(const linear & layer, ggml_tensor * cur) {
    return ggml_add(ctx0, build_lora_mm(layer.weight, cur), layer.bias);
}

ggml_tensor * llama_model_dory2::graph::build_condition(float progress, float budget) {
    const int half = model.n_cond / 2;
    auto * freq = ggml_exp(ctx0, ggml_scale(ctx0, ggml_arange(ctx0, 0, half, 1), -logf(100.0f)/half));
    const auto embed = [&](float value) {
        auto * args = ggml_scale(ctx0, freq, 100.0f*value);
        return ggml_concat(ctx0, ggml_cos(ctx0, args), ggml_sin(ctx0, args), 0);
    };
    auto * cur = ggml_concat(ctx0, embed(progress), embed(budget), 0);
    cur = build_linear(model.cond_up, cur);
    return build_linear(model.cond_down, ggml_silu(ctx0, cur));
}

llama_model_dory2::graph::graph(const llama_model_dory2 & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    if (cparams.dory2_active_loops > model.n_loops) {
        throw std::runtime_error("invalid dory2_active_loops for model.n_loops");
    }
    active_loops = cparams.dory2_active_loops > 0 ? cparams.dory2_active_loops : model.n_loops;
    const bool skip_input   = (dory2_mode == LLAMA_DORY2_MODE_VERIFY_SKIP_INPUT && dory2_share != nullptr);
    const bool record_draft = (dory2_mode == LLAMA_DORY2_MODE_RECORD_DRAFT && dory2_share != nullptr && dory2_record_col != nullptr);
    const bool record_only  = (dory2_mode == LLAMA_DORY2_MODE_RECORD_INPUT_ONLY && dory2_share != nullptr && dory2_record_col != nullptr);

    auto * cur = skip_input ? nullptr : build_inp_embd(model.tok_embd);
    auto * out_ids = record_only ? nullptr : build_inp_out_ids();
    auto * inp = build_inp_mem_hybrid();

    // ROLM loop KV reuse: one explicit window mask per graph, read only by recurrent passes >= 1
    if (!record_only && model.loop_kv_window > 0 && active_loops >= 2) {
        build_attn_inp_window_mask(inp->get_attn(), model.loop_kv_window, model.loop_kv_sink);
    }

    if (record_draft || record_only) {
        auto inp_col = std::make_unique<llm_graph_input_dory2_col>(dory2_mode, dory2_record_col);
        dory2_col_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, 1);
        ggml_set_input(dory2_col_idx);
        inp_col->col_t = dory2_col_idx;
        res->add_input(std::move(inp_col));
    }

    if (skip_input) {
        // Populate Input-Block attention KV and GDP/conv states from the draft context's device cache.
        for (uint32_t i = 0; i < model.n_input; ++i) {
            const char kind = model.pattern[model.physical[i]];
            if (kind == '*' && dory2_share->input_k[i] && dory2_share->input_v[i]) {
                const int64_t k_dim = hparams.n_embd_k_gqa(i);
                const int64_t v_dim = hparams.n_embd_v_gqa(i);
                auto * k_2d = ggml_view_2d(ctx0, dory2_share->input_k[i], k_dim, n_tokens, dory2_share->input_k[i]->nb[1], 0);
                auto * v_2d = ggml_view_2d(ctx0, dory2_share->input_v[i], v_dim, n_tokens, dory2_share->input_v[i]->nb[1], 0);
                auto * k_3d = ggml_reshape_3d(ctx0, k_2d, hparams.n_embd_head_k(), hparams.n_head_kv(i), n_tokens);
                auto * v_3d = ggml_reshape_3d(ctx0, v_2d, hparams.n_embd_head_v(), hparams.n_head_kv(i), n_tokens);
                build_attn_store_kv_only(inp->get_attn(), k_3d, v_3d, model.cache_layer[i]);
            } else if (kind == 'M' && dory2_share->input_r[i] && dory2_share->input_s[i]) {
                auto * r_inp = inp->get_recr();
                auto * conv_all  = r_inp->mctx->get_r_l(i);
                auto * state_all = r_inp->mctx->get_s_l(i);
                const auto head  = r_inp->mctx->get_head();
                auto * conv_dst  = ggml_view_2d(ctx0, conv_all,  hparams.n_embd_r(), 1, conv_all->nb[1],  head * conv_all->nb[1]);
                auto * state_dst = ggml_view_2d(ctx0, state_all, hparams.n_embd_s(), 1, state_all->nb[1], head * state_all->nb[1]);
                ggml_build_forward_expand(gf, dory2_share::copy(ctx0, sched, dory2_share->input_r[i], conv_dst));
                ggml_build_forward_expand(gf, dory2_share::copy(ctx0, sched, dory2_share->input_s[i], state_dst));
            }
        }
        cur = ggml_view_2d(ctx0, dory2_share->input_h, hparams.n_embd, n_tokens, dory2_share->input_h->nb[1], 0);
    } else {
        for (uint32_t i = 0; i < model.n_input; ++i) {
            cur = build_layer(inp, cur, nullptr, (int) i, (int) i);
        }
        if ((record_draft || record_only) && dory2_col_idx) {
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dory2_share->input_h, dory2_share::stage_source(ctx0, sched, cur, dory2_share->input_h), dory2_col_idx));
        }
    }

    if (record_only) {
        res->t_embd   = nullptr;
        res->t_logits = nullptr;
        return;
    }

    // Hoist static (i, k) conditioning projections out of the per-token graph when no LoRA is active.
    if (!loras || loras->empty()) {
        hoisted_cond = model.get_static_cond_cache(active_loops);
    }
    const size_t n_virtual_active = size_t(model.n_input) + size_t(active_loops) * size_t(model.n_recurrent) + size_t(model.n_output);
    const size_t full_out_base    = size_t(model.n_input) + size_t(model.n_loops) * size_t(model.n_recurrent);
    const size_t active_out_base  = size_t(model.n_input) + size_t(active_loops) * size_t(model.n_recurrent);
    std::vector<ggml_tensor *> conditions;
    if (hoisted_cond) {
        auto inp_cond = std::make_unique<llm_graph_input_dory2_cond>(hoisted_cond);
        const int64_t ne_embd = hparams.n_embd;
        hoisted_entry_scale.assign(active_loops, nullptr);
        hoisted_entry_beta.assign(active_loops, nullptr);
        hoisted_entry_mix.assign(active_loops, nullptr);
        hoisted_exit_gate.assign(active_loops, nullptr);
        hoisted_layer_scale.assign(n_virtual_active, nullptr);
        hoisted_layer_beta.assign(n_virtual_active, nullptr);
        hoisted_layer_gate.assign(n_virtual_active, nullptr);
        hoisted_layer_adapter_gate.assign(n_virtual_active, nullptr);

        auto mk_vec = [&](const std::vector<float> & data, int64_t n) -> ggml_tensor * {
            ggml_tensor * t = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n);
            ggml_set_input(t);
            inp_cond->add(t, &data);
            return t;
        };
        for (uint32_t k = 0; k < active_loops; ++k) {
            if (k > 0) {
                hoisted_entry_scale[k] = mk_vec(hoisted_cond->entry_scale[k], ne_embd);
                hoisted_entry_beta[k]  = mk_vec(hoisted_cond->entry_beta[k],  ne_embd);
                if (model.input_mixing) {
                    hoisted_entry_mix[k] = mk_vec(hoisted_cond->entry_mix[k], ne_embd);
                }
            }
            hoisted_exit_gate[k] = mk_vec(hoisted_cond->exit_gate[k], ne_embd);
        }
        for (size_t il = model.n_input; il < n_virtual_active; ++il) {
            const size_t src_il = (il < active_out_base) ? il : (full_out_base + (il - active_out_base));
            hoisted_layer_scale[il] = mk_vec(hoisted_cond->layer_scale[il], ne_embd);
            hoisted_layer_beta[il]  = mk_vec(hoisted_cond->layer_beta[il],  ne_embd);
            hoisted_layer_gate[il]  = mk_vec(hoisted_cond->layer_gate[il],  ne_embd);
            if (model.cond[src_il].adapter_down) {
                hoisted_layer_adapter_gate[il] = mk_vec(hoisted_cond->layer_adapter_gate[il], model.adapter_rank);
            }
        }
        res->add_input(std::move(inp_cond));
    } else {
        const float budget = float(std::min(active_loops, model.max_loops))/model.max_loops;
        for (uint32_t k = 0; k < active_loops; ++k) {
            conditions.push_back(build_condition(float(k + 1)/active_loops, budget));
        }
    }
    auto * alpha = ggml_softplus(ctx0, model.state_alpha);
    auto * input_h = cur;
    auto * state = cur;
    for (uint32_t k = 0; k < active_loops; ++k) {
        auto * c = hoisted_cond ? nullptr : conditions[k];
        auto * loop_input = ggml_add(ctx0, state, input_h);
        cur = loop_input;
        const int entry_il = (int) (model.n_input + k * model.n_recurrent);
        if (k > 0) {
            auto * scale = hoisted_cond ? hoisted_entry_scale[k] : ggml_scale_bias(ctx0, build_linear(model.entry_gamma, c), 1.0f, 1.0f);
            auto * e_beta = hoisted_cond ? hoisted_entry_beta[k] : build_linear(model.entry_beta, c);
            cur = build_norm(cur, model.entry_norm, nullptr, LLM_NORM_RMS, entry_il);
            cur = ggml_add(ctx0, ggml_mul(ctx0, cur, scale), e_beta);
            if (model.input_mixing) {
                auto * e_mix = hoisted_cond ? hoisted_entry_mix[k] : build_linear(model.input_mix, c);
                cur = ggml_add(ctx0, cur, ggml_mul(ctx0, input_h, e_mix));
            }
        }
        for (uint32_t i = 0; i < model.n_recurrent; ++i) {
            const int il_r = entry_il + (int) i;
            cur = build_layer(inp, cur, c, il_r, il_r);
        }
        auto * beta = ggml_mul(ctx0, ggml_sigmoid(ctx0, build_linear(model.state_update, loop_input)), alpha);
        auto * new_state = ggml_add(ctx0, state, ggml_mul(ctx0, beta, ggml_sub(ctx0, cur, state)));
        auto * gate = hoisted_cond ? hoisted_exit_gate[k] : ggml_scale_bias(ctx0, build_linear(model.exit_gate, c), 1.0f, k == 0 ? 1.0f : 0.0f);
        state = ggml_add(ctx0, state, ggml_mul(ctx0, ggml_sub(ctx0, new_state, state), gate));
    }
    cur = state;
    for (uint32_t i = 0; i < model.n_output; ++i) {
        const int il_model = (int) (full_out_base + i);
        const int cond_il  = (int) (active_out_base + i);
        cur = build_layer(inp, cur, hoisted_cond ? nullptr : conditions.back(), il_model, cond_il);
    }
    if (out_ids) {
        cur = ggml_get_rows(ctx0, cur, out_ids);
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_embd = cur;
    cb(cur, "result_norm", -1);
    res->t_logits = build_lora_mm(model.output, cur);
    cb(res->t_logits, "result_output", -1);
}

int llama_model_dory2::graph::loop_index(int il) const {
    const int first_core = (int) model.n_input;
    const int last_core  = first_core + (int) active_loops * (int) model.n_recurrent;
    return (il >= first_core && il < last_core) ? (il - first_core) / (int) model.n_recurrent : 0;
}

ggml_tensor * llama_model_dory2::graph::build_layer(llm_graph_input_mem_hybrid * inp, ggml_tensor * cur, ggml_tensor * condition, int il, int cond_il) {
    const auto & l = model.layers[il];
    const auto & c = model.cond[il];
    auto * residual = cur;
    cur = build_norm(cur, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * gate = nullptr;
    if (hoisted_cond && il >= (int) model.n_input) {
        auto * scale = hoisted_layer_scale[cond_il];
        cur = ggml_add(ctx0, ggml_mul(ctx0, cur, scale), hoisted_layer_beta[cond_il]);
        gate = hoisted_layer_gate[cond_il];
        if (c.adapter_down) {
            auto * adapter = build_lora_mm(c.adapter_down, cur);
            adapter = ggml_mul(ctx0, adapter, hoisted_layer_adapter_gate[cond_il]);
            cur = ggml_add(ctx0, cur, build_lora_mm(c.adapter_up, adapter));
        }
    } else if (condition) {
        auto * scale = ggml_scale_bias(ctx0, build_linear(c.gamma, condition), 1.0f, 1.0f);
        cur = ggml_add(ctx0, ggml_mul(ctx0, cur, scale), build_linear(c.beta, condition));
        gate = ggml_scale_bias(ctx0, build_linear(c.gate, condition), 1.0f, 1.0f);
        if (c.adapter_down) {
            auto * adapter = build_lora_mm(c.adapter_down, cur);
            adapter = ggml_mul(ctx0, adapter, build_linear(c.adapter_gate, condition));
            cur = ggml_add(ctx0, cur, build_lora_mm(c.adapter_up, adapter));
        }
    }
    switch (model.pattern[model.physical[il]]) {
        case '-':
            cur = build_lora_mm(l.ffn_down, ggml_sqr(ctx0, ggml_relu(ctx0, build_lora_mm(l.ffn_up, cur))));
            break;
        case '*': {
            auto [q, k, v] = build_qkv(l, cur, hparams.n_embd_head_k(), hparams.n_head(il), hparams.n_head_kv(il), il);
            if ((dory2_mode == LLAMA_DORY2_MODE_RECORD_DRAFT || dory2_mode == LLAMA_DORY2_MODE_RECORD_INPUT_ONLY) &&
                dory2_share && dory2_col_idx && il < (int) model.n_input &&
                dory2_share->input_k[il] && dory2_share->input_v[il]) {
                auto * k_2d = ggml_cont_2d(ctx0, k, hparams.n_embd_k_gqa(il), n_tokens);
                auto * v_2d = ggml_cont_2d(ctx0, v, hparams.n_embd_v_gqa(il), n_tokens);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dory2_share->input_k[il], dory2_share::stage_source(ctx0, sched, k_2d, dory2_share->input_k[il]), dory2_col_idx));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dory2_share->input_v[il], dory2_share::stage_source(ctx0, sched, v_2d, dory2_share->input_v[il]), dory2_col_idx));
            }
            // pass 0 reads the full KV context; recurrent passes >= 1 read sinks + the trailing window
            const llm_attn_mask * window_mask =
                (loop_index(il) >= 1 && inp->get_attn()->self_attn_mask_window.raw) ? &inp->get_attn()->self_attn_mask_window : nullptr;
            cur = build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(hparams.n_embd_head_k()), model.cache_layer[il], window_mask);
        } break;
        case 'M':
            cur = build_gdp(inp->get_recr(), cur, il);
            break;
    }
    if (gate) {
        cur = ggml_mul(ctx0, cur, gate);
    }
    cur = ggml_add(ctx0, residual, cur);
    cb(cur, "l_out", il);
    return cur;
}

ggml_tensor * llama_model_dory2::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * cur, int il) {
    const auto & l = model.layers[il];
    const int64_t sk = hparams.ssm_d_state;
    const int64_t hk = hparams.ssm_n_group;
    const int64_t hv = hparams.ssm_dt_rank;
    const int64_t sv = hparams.ssm_d_inner / hv;
    const int64_t m = hparams.ssm_n_householder;
    const int64_t nt = ubatch.n_seq_tokens;
    const int64_t ns = ubatch.n_seqs;
    const int64_t kd = sk*hk;
    const int64_t vd = sv*hv;
    const int64_t cd = m*vd + (m + 1)*kd;
    GGML_ASSERT(ubatch.equal_seqs() && nt*ns == n_tokens);

    auto * q = build_lora_mm(l.wq, cur);
    auto * k = build_lora_mm(l.wk, cur);
    auto * v = build_lora_mm(l.wv, cur);
    auto * z = build_lora_mm(l.wqkv_gate, cur);
    auto * mixed = ggml_concat(ctx0, ggml_concat(ctx0, v, k, 0), q, 0);
    mixed = ggml_reshape_3d(ctx0, mixed, cd, nt, ns);
    auto * conv_all = inp->mctx->get_r_l(il);
    auto * state_all = inp->mctx->get_s_l(il);
    auto * conv_in = build_conv_state(inp, conv_all, mixed, hparams.ssm_d_conv, cd, il);
    auto * conv = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_in, l.ssm_conv1d));

    const auto section = [&](int64_t dim, int64_t count, int64_t offset) {
        return ggml_cont(ctx0, ggml_view_4d(ctx0, conv, dim, count, nt, ns,
                dim*ggml_element_size(conv), conv->nb[1], conv->nb[2], offset*ggml_element_size(conv)));
    };
    v = ggml_reshape_4d(ctx0, section(vd, m, 0), sv, hv, m*nt, ns);
    k = ggml_reshape_4d(ctx0, section(kd, m, m*vd), sk, hk, m*nt, ns);
    q = ggml_reshape_4d(ctx0, section(kd, 1, m*(vd + kd)), sk, hk, nt, ns);
    k = build_gdn_l2_norm(ctx0, k, 1e-6f);
    q = build_gdn_l2_norm(ctx0, q, 1e-6f);
    q = ggml_reshape_4d(ctx0, q, kd, 1, nt, ns);
    q = ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, q, kd, m, nt, ns), sk, hk, m*nt, ns);
    const auto repeat_heads = [&](ggml_tensor * x) {
        x = ggml_reshape_4d(ctx0, x, sk, 1, hk, m*nt*ns);
        return ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, x, sk, hv/hk, hk, m*nt*ns), sk, hv, m*nt, ns);
    };
    q = repeat_heads(q);
    k = repeat_heads(k);

    auto * a = ggml_add(ctx0, build_lora_mm(l.ssm_alpha, cur), l.ssm_dt);
    auto * g = ggml_mul(ctx0, ggml_softplus(ctx0, a), l.ssm_a);
    g = ggml_reshape_4d(ctx0, g, hv, 1, nt, ns);
    g = ggml_reshape_4d(ctx0, ggml_pad(ctx0, g, 0, m - 1, 0, 0), 1, hv, m*nt, ns);
    auto * b = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, cur)), 1, hv, m*nt, ns);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, state_all, hparams.n_embd_s(), ns), sk, sv, hv, ns);
    auto result = build_delta_net(q, k, v, g, b, state);
    auto * out = result.first;
    state = result.second;
    out = ggml_view_4d(ctx0, out, sv, hv, nt, ns, out->nb[1], m*out->nb[2], out->nb[3], (m - 1)*out->nb[2]);
    const size_t offset = inp->mctx->get_head()*hparams.n_embd_s()*ggml_element_size(state_all);
    auto * dst = ggml_view_2d(ctx0, state_all, hparams.n_embd_s(), ns, state_all->nb[1], offset);
    auto * state_cpy = ggml_cpy(ctx0, state, dst);
    ggml_build_forward_expand(gf, state_cpy);
    if (dory2_mode == LLAMA_DORY2_MODE_RECORD_INPUT_ONLY && dory2_share &&
        il < (int) model.n_input && dory2_share->input_r[il] && dory2_share->input_s[il]) {
        const int64_t n_conv = hparams.ssm_d_conv - 1;
        auto * last = ggml_view_3d(ctx0, conv_in, n_conv, cd, 1,
                conv_in->nb[1], conv_in->nb[2], ggml_row_size(conv_in->type, nt));
        auto * r_dst = ggml_view_3d(ctx0, dory2_share->input_r[il], n_conv, cd, 1,
                ggml_row_size(dory2_share->input_r[il]->type, n_conv),
                ggml_row_size(dory2_share->input_r[il]->type, n_conv * cd), 0);
        ggml_build_forward_expand(gf, dory2_share::copy(ctx0, sched, last, r_dst));
        // Copy from state_cpy (dst in state_all) rather than the GDN snapshot tail
        // view so fused GDN-to-cache kernels keep state_all and input_s in sync.
        ggml_build_forward_expand(gf, dory2_share::copy(ctx0, sched, state_cpy, dory2_share->input_s[il]));
    }
    out = ggml_cont_2d(ctx0, out, vd, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, z));
    out = ggml_reshape_3d(ctx0, out, vd/hk, hk, n_tokens);
    out = ggml_rms_norm(ctx0, out, hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, vd, n_tokens), l.ssm_norm);
    return build_lora_mm(l.ssm_out, out);
}
