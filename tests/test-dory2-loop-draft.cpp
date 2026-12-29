#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_true(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

struct GgufDeleter {
    void operator()(gguf_context * ctx) const {
        if (ctx) {
            gguf_free(ctx);
        }
    }
};

using GgufPtr = std::unique_ptr<gguf_context, GgufDeleter>;

constexpr uint32_t k_n_input       = 2;
constexpr uint32_t k_n_recurrent   = 3;
constexpr uint32_t k_n_output      = 2;
constexpr uint32_t k_n_physical    = k_n_input + k_n_recurrent + k_n_output;
constexpr uint32_t k_n_embd        = 64;
constexpr uint32_t k_n_head        = 2;
constexpr uint32_t k_n_head_kv     = 2;
constexpr uint32_t k_head_dim      = k_n_embd / k_n_head;
constexpr uint32_t k_n_ff          = 96;
constexpr uint32_t k_n_vocab       = 64;
constexpr uint32_t k_n_cond        = 16;
constexpr uint32_t k_max_loops     = 4;
constexpr uint32_t k_adapter_rank  = 8;
constexpr uint32_t k_ssm_inner     = 64;
constexpr uint32_t k_ssm_state     = 16;
constexpr uint32_t k_ssm_dt_rank   = 4;
constexpr uint32_t k_ssm_n_group   = 2;
constexpr uint32_t k_ssm_house     = 2;
constexpr uint32_t k_ssm_d_conv    = 2;
constexpr const char * k_pattern   = "*M-*M-*";

void add_tensor_spec(gguf_context * ctx, const std::string & name, std::initializer_list<int64_t> dims, ggml_type type = GGML_TYPE_F32) {
    ggml_tensor t;
    std::memset(&t, 0, sizeof(t));
    t.type = type;
    int64_t i = 0;
    for (int64_t d : dims) {
        t.ne[i++] = d;
    }
    for (; i < GGML_MAX_DIMS; ++i) {
        t.ne[i] = 1;
    }
    ggml_set_name(&t, name.c_str());
    gguf_add_tensor(ctx, &t);
}

void add_linear_spec(gguf_context * ctx, const std::string & base, int64_t in_dim, int64_t out_dim) {
    add_tensor_spec(ctx, base + ".weight", { in_dim, out_dim });
    add_tensor_spec(ctx, base + ".bias", { out_dim });
}

GgufPtr build_dory2_gguf(uint32_t n_loops, const char * cache_mode) {
    GgufPtr ctx(gguf_init_empty());
    GGML_ASSERT(ctx != nullptr);

    gguf_set_val_str(ctx.get(), "general.architecture", "dory2");
    gguf_set_val_str(ctx.get(), "general.name", "test-dory2-loop-draft");
    gguf_set_val_u32(ctx.get(), "dory2.block_count", k_n_physical);
    gguf_set_val_u32(ctx.get(), "dory2.context_length", 128);
    gguf_set_val_u32(ctx.get(), "dory2.embedding_length", k_n_embd);
    gguf_set_val_u32(ctx.get(), "dory2.feed_forward_length", k_n_ff);
    gguf_set_val_u32(ctx.get(), "dory2.attention.head_count", k_n_head);
    gguf_set_val_u32(ctx.get(), "dory2.attention.head_count_kv", k_n_head_kv);
    gguf_set_val_f32(ctx.get(), "dory2.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(ctx.get(), "dory2.input_layer_count", k_n_input);
    gguf_set_val_u32(ctx.get(), "dory2.recurrent_layer_count", k_n_recurrent);
    gguf_set_val_u32(ctx.get(), "dory2.output_layer_count", k_n_output);
    gguf_set_val_u32(ctx.get(), "dory2.num_loops", n_loops);
    gguf_set_val_str(ctx.get(), "dory2.layer_pattern", k_pattern);
    gguf_set_val_str(ctx.get(), "dory2.recurrent_kv_cache_mode", cache_mode);
    gguf_set_val_u32(ctx.get(), "dory2.loop_conditioning.hidden_size", k_n_cond);
    gguf_set_val_u32(ctx.get(), "dory2.loop_conditioning.max_loops", k_max_loops);
    gguf_set_val_u32(ctx.get(), "dory2.loop_adapter_rank", k_adapter_rank);
    gguf_set_val_bool(ctx.get(), "dory2.loop_input_mixing", true);
    gguf_set_val_u32(ctx.get(), "dory2.ssm.conv_kernel", k_ssm_d_conv);
    gguf_set_val_u32(ctx.get(), "dory2.ssm.inner_size", k_ssm_inner);
    gguf_set_val_u32(ctx.get(), "dory2.ssm.state_size", k_ssm_state);
    gguf_set_val_u32(ctx.get(), "dory2.ssm.time_step_rank", k_ssm_dt_rank);
    gguf_set_val_u32(ctx.get(), "dory2.ssm.group_count", k_ssm_n_group);
    gguf_set_val_u32(ctx.get(), "dory2.ssm.householder_count", k_ssm_house);

    std::vector<std::string> tok_strs;
    std::vector<const char *> tok_ptrs;
    std::vector<float> scores(k_n_vocab, 0.0f);
    std::vector<int32_t> tok_types(k_n_vocab, 1);
    tok_strs.reserve(k_n_vocab);
    tok_ptrs.reserve(k_n_vocab);
    for (uint32_t i = 0; i < k_n_vocab; ++i) {
        tok_strs.push_back("t" + std::to_string(i));
        tok_ptrs.push_back(tok_strs.back().c_str());
    }
    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "test");
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 1);

    add_tensor_spec(ctx.get(), "token_embd.weight", { k_n_embd, k_n_vocab });
    add_tensor_spec(ctx.get(), "output_norm.weight", { k_n_embd });
    add_tensor_spec(ctx.get(), "output.weight", { k_n_embd, k_n_vocab });

    add_linear_spec(ctx.get(), "loop_cond_up", 2 * k_n_cond, k_n_cond);
    add_linear_spec(ctx.get(), "loop_cond_down", k_n_cond, k_n_cond);
    add_linear_spec(ctx.get(), "loop_entry_gamma", k_n_cond, k_n_embd);
    add_linear_spec(ctx.get(), "loop_entry_beta", k_n_cond, k_n_embd);
    add_linear_spec(ctx.get(), "loop_exit_gate", k_n_cond, k_n_embd);
    add_linear_spec(ctx.get(), "loop_input_mix", k_n_cond, k_n_embd);
    add_linear_spec(ctx.get(), "state_update", k_n_embd, k_n_embd);
    add_tensor_spec(ctx.get(), "loop_entry_norm.weight", { k_n_embd });
    add_tensor_spec(ctx.get(), "state_alpha.weight", { k_n_embd });

    const int64_t key_dim = static_cast<int64_t>(k_ssm_n_group) * k_ssm_state;
    const int64_t val_dim = k_ssm_inner;
    const int64_t conv_dim = static_cast<int64_t>(k_ssm_house) * val_dim + (static_cast<int64_t>(k_ssm_house) + 1) * key_dim;

    for (uint32_t p = 0; p < k_n_physical; ++p) {
        const std::string pfx = "blk." + std::to_string(p);
        add_tensor_spec(ctx.get(), pfx + ".attn_norm.weight", { k_n_embd });
        if (p >= k_n_input) {
            add_linear_spec(ctx.get(), pfx + ".loop_gamma", k_n_cond, k_n_embd);
            add_linear_spec(ctx.get(), pfx + ".loop_beta", k_n_cond, k_n_embd);
            add_linear_spec(ctx.get(), pfx + ".loop_gate", k_n_cond, k_n_embd);
            add_linear_spec(ctx.get(), pfx + ".loop_adapter_gate", k_n_cond, k_adapter_rank);
            add_tensor_spec(ctx.get(), pfx + ".loop_adapter_up.weight", { k_adapter_rank, k_n_embd });
            add_tensor_spec(ctx.get(), pfx + ".loop_adapter_down.weight", { k_n_embd, k_adapter_rank });
        }
        const char kind = k_pattern[p];
        if (kind == '-') {
            add_tensor_spec(ctx.get(), pfx + ".ffn_up.weight", { k_n_embd, k_n_ff });
            add_tensor_spec(ctx.get(), pfx + ".ffn_down.weight", { k_n_ff, k_n_embd });
        } else if (kind == '*') {
            add_tensor_spec(ctx.get(), pfx + ".attn_q.weight", { k_n_embd, k_n_head * k_head_dim });
            add_tensor_spec(ctx.get(), pfx + ".attn_k.weight", { k_n_embd, k_n_head_kv * k_head_dim });
            add_tensor_spec(ctx.get(), pfx + ".attn_v.weight", { k_n_embd, k_n_head_kv * k_head_dim });
            add_tensor_spec(ctx.get(), pfx + ".attn_output.weight", { k_n_head * k_head_dim, k_n_embd });
        } else {
            add_tensor_spec(ctx.get(), pfx + ".attn_q.weight", { k_n_embd, key_dim });
            add_tensor_spec(ctx.get(), pfx + ".attn_k.weight", { k_n_embd, k_ssm_house * key_dim });
            add_tensor_spec(ctx.get(), pfx + ".attn_v.weight", { k_n_embd, k_ssm_house * val_dim });
            add_tensor_spec(ctx.get(), pfx + ".attn_gate.weight", { k_n_embd, val_dim });
            add_tensor_spec(ctx.get(), pfx + ".ssm_alpha.weight", { k_n_embd, k_ssm_dt_rank });
            add_tensor_spec(ctx.get(), pfx + ".ssm_beta.weight", { k_n_embd, k_ssm_house * k_ssm_dt_rank });
            add_tensor_spec(ctx.get(), pfx + ".ssm_a", { k_ssm_dt_rank });
            add_tensor_spec(ctx.get(), pfx + ".ssm_dt.bias", { k_ssm_dt_rank });
            add_tensor_spec(ctx.get(), pfx + ".ssm_conv1d.weight", { k_ssm_d_conv, conv_dim });
            add_tensor_spec(ctx.get(), pfx + ".ssm_norm.weight", { val_dim });
            add_tensor_spec(ctx.get(), pfx + ".ssm_out.weight", { val_dim, k_n_embd });
        }
    }

    return ctx;
}

void fill_tensor_data(ggml_tensor * t, void * user_data) {
    const uint32_t seed_base = *static_cast<const uint32_t *>(user_data);
    const std::string name(ggml_get_name(t));
    std::mt19937 rng(seed_base ^ static_cast<uint32_t>(std::hash<std::string>{}(name)));
    std::normal_distribution<float> dist(0.0f, 0.08f);
    const int64_t n = ggml_nelements(t);
    std::vector<float> buf(static_cast<size_t>(n));
    const bool is_norm = name.find("_norm.weight") != std::string::npos;
    const bool is_ssm_a = name.find("ssm_a") != std::string::npos;
    for (int64_t i = 0; i < n; ++i) {
        float v = dist(rng);
        if (is_norm) {
            v = 1.0f + 0.05f * v;
        } else if (is_ssm_a) {
            v = -std::fabs(v) - 0.1f;
        }
        buf[static_cast<size_t>(i)] = v;
    }
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(float));
}

llama_model_ptr make_model(gguf_context * gguf_ctx, bool cpu_only, uint32_t seed) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[1] = { nullptr };
    if (cpu_only) {
        mp.devices = devs;
        mp.n_gpu_layers = 0;
    } else {
        mp.n_gpu_layers = -1;
    }
    return llama_model_ptr(llama_model_init_from_user(gguf_ctx, fill_tensor_data, &seed, mp));
}

llama_context_ptr make_tgt_ctx(llama_model * model) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

llama_context_ptr make_dft_ctx(llama_model * model, llama_context * ctx_tgt, uint32_t k_draft) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_LOOP_DRAFT;
    cp.dory2_active_loops = k_draft;
    cp.ctx_other = ctx_tgt;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

std::vector<uint8_t> save_seq_state(llama_context * ctx, llama_seq_id seq_id) {
    const size_t sz = llama_state_seq_get_size(ctx, seq_id);
    std::vector<uint8_t> buf(sz);
    const size_t got = llama_state_seq_get_data(ctx, buf.data(), buf.size(), seq_id);
    GGML_ASSERT(got == sz);
    return buf;
}

void load_seq_state(llama_context * ctx, llama_seq_id seq_id, const std::vector<uint8_t> & buf) {
    llama_memory_seq_rm(llama_get_memory(ctx), seq_id, 0, -1);
    const size_t used = llama_state_seq_set_data(ctx, buf.data(), buf.size(), seq_id);
    GGML_ASSERT(used == buf.size());
}

llama_token argmax_tok(const float * logits, int32_t n_vocab) {
    if (logits == nullptr || n_vocab <= 0 || !std::isfinite(logits[0])) {
        return -1;
    }
    llama_token best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            return -1;
        }
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

float max_abs_diff(const float * a, const float * b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

std::vector<float> decode_partitioned_logits(
        llama_context * ctx,
        const llama_tokens & prompt,
        const llama_tokens & tail) {
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch bp(ctx);
    for (size_t i = 0; i < prompt.size(); ++i) {
        bp.add(prompt[i], static_cast<llama_pos>(i), 0, tail.empty() && (i + 1 == prompt.size()));
    }
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bp.get()) == 0);
    if (tail.empty()) {
        const float * logits = llama_get_logits_ith(ctx, static_cast<int32_t>(prompt.size() - 1));
        return std::vector<float>(logits, logits + k_n_vocab);
    }
    common_batch bt(ctx);
    for (size_t i = 0; i < tail.size(); ++i) {
        bt.add(tail[i], static_cast<llama_pos>(prompt.size() + i), 0, i + 1 == tail.size());
    }
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bt.get()) == 0);
    const float * logits = llama_get_logits_ith(ctx, static_cast<int32_t>(tail.size() - 1));
    return std::vector<float>(logits, logits + k_n_vocab);
}

void run_parity_for_mode(const char * cache_mode, bool cpu_only, int n_max = 3) {
    const bool is_last_loop = (std::strcmp(cache_mode, "last_loop") == 0);
    // On Ampere+ CUDA (mmvf.cu), F32 matmul uses IEEE FP32 MMVF for ne11 <= 3
    // (1-token RECORD_DRAFT and k=2 verify) and TF32 MMF for ne11 >= 4 (k=3 verify).
    const float cross_batch_tol = (cpu_only || n_max <= 2) ? 1e-4f : 1e-2f;
    const std::string tag = std::string(cache_mode) + (cpu_only ? "/cpu" : "/default") + "/k" + std::to_string(n_max);
    auto gguf = build_dory2_gguf(4, cache_mode);
    auto model_ref = make_model(gguf.get(), cpu_only, 42u);
    auto model_spec = make_model(gguf.get(), cpu_only, 42u);
    check_true(model_ref != nullptr && model_spec != nullptr, ("load models " + tag).c_str());
    if (!model_ref || !model_spec) {
        return;
    }

    auto ctx_ref = make_tgt_ctx(model_ref.get());
    auto ctx_tgt = make_tgt_ctx(model_spec.get());
    auto ctx_dft = make_dft_ctx(model_spec.get(), ctx_tgt.get(), 1);
    check_true(ctx_ref && ctx_tgt && ctx_dft, ("init contexts " + tag).c_str());
    if (!ctx_ref || !ctx_tgt || !ctx_dft) {
        return;
    }

    common_params_speculative sparams;
    sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_LOOP };
    sparams.draft.n_max = n_max;
    sparams.draft.n_min = 1;
    sparams.draft.p_min = 0.0f;
    sparams.draft.p_cum_min = 0.0f;
    sparams.draft.ctx_tgt = ctx_tgt.get();
    sparams.draft.ctx_dft = ctx_dft.get();
    sparams.draft.probabilistic = false;

    common_speculative_ptr spec(common_speculative_init(sparams, 1));
    check_true(spec != nullptr, ("init loop-draft spec " + tag).c_str());
    if (!spec) {
        return;
    }

    const llama_tokens prompt = { 3, 7, 11, 5, 19 };
    const int n_gen = 20;

    // For per_loop, compare against 1-token-at-a-time non-speculative k=4 decoding.
    // For last_loop, recurrent attention shares KV slots across loops so batch partition
    // changes logits; compare VERIFY_SKIP_INPUT directly against FULL with matching chunks.
    llama_tokens ref_seq = prompt;
    std::vector<std::vector<float>> ref_logits;
    if (!is_last_loop) {
        common_batch b(ctx_ref.get());
        for (size_t i = 0; i < prompt.size(); ++i) {
            b.add(prompt[i], static_cast<llama_pos>(i), 0, i + 1 == prompt.size());
        }
        check_true(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0, "ref prefill");
        for (int step = 0; step < n_gen; ++step) {
            const float * logits = llama_get_logits_ith(ctx_ref.get(), step == 0 ? static_cast<int32_t>(prompt.size() - 1) : 0);
            ref_logits.emplace_back(logits, logits + k_n_vocab);
            const llama_token next = argmax_tok(logits, k_n_vocab);
            ref_seq.push_back(next);
            if (step + 1 < n_gen) {
                b.clear();
                b.add(next, static_cast<llama_pos>(prompt.size() + step), 0, true);
                check_true(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0, "ref step");
            }
        }
    }

    // Speculative greedy decode using live loop-draft (k_draft=1 -> k_verify=4).
    llama_tokens spec_seq = prompt;
    llama_tokens ref_part_seq = prompt;
    float worst_diff = 0.0f;
    {
        common_batch b_tgt(ctx_tgt.get());
        for (size_t i = 0; i + 1 < prompt.size(); ++i) {
            b_tgt.add(prompt[i], static_cast<llama_pos>(i), 0, false);
        }
        b_tgt.add(prompt.back(), static_cast<llama_pos>(prompt.size() - 1), 0, true);
        check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b_tgt.get()) == 0, "spec tgt prefill");
        check_true(common_speculative_process(spec.get(), b_tgt), "spec dft prefill");
        common_speculative_begin(spec.get(), 0, prompt);

        if (is_last_loop) {
            llama_memory_clear(llama_get_memory(ctx_ref.get()), true);
            common_batch b_ref(ctx_ref.get());
            for (size_t i = 0; i + 1 < prompt.size(); ++i) {
                b_ref.add(prompt[i], static_cast<llama_pos>(i), 0, false);
            }
            b_ref.add(prompt.back(), static_cast<llama_pos>(prompt.size() - 1), 0, true);
            check_true(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b_ref.get()) == 0, "ref part prefill");
        }

        llama_pos n_past = static_cast<llama_pos>(prompt.size() - 1);
        const float * first_logits = llama_get_logits_ith(ctx_tgt.get(), static_cast<int32_t>(prompt.size() - 1));
        if (is_last_loop) {
            const float * ref_first = llama_get_logits_ith(ctx_ref.get(), static_cast<int32_t>(prompt.size() - 1));
            worst_diff = std::max(worst_diff, max_abs_diff(first_logits, ref_first, k_n_vocab));
            ref_part_seq.push_back(argmax_tok(ref_first, k_n_vocab));
        } else {
            worst_diff = std::max(worst_diff, max_abs_diff(first_logits, ref_logits[0].data(), k_n_vocab));
        }
        llama_token cur_emit = argmax_tok(first_logits, k_n_vocab);
        spec_seq.push_back(cur_emit);
        llama_tokens generated;
        generated.push_back(cur_emit);

        // Advance n_past past the prompt prefix; cur_emit is pending verification anchor.
        auto state_dft = save_seq_state(ctx_dft.get(), 0);
        auto state_tgt = save_seq_state(ctx_tgt.get(), 0);
        std::vector<uint8_t> state_ref;
        llama_pos pos_anchor = n_past + 1;
        llama_token id_anchor = cur_emit;

        while (static_cast<int>(generated.size()) < n_gen) {
            state_dft = save_seq_state(ctx_dft.get(), 0);
            state_tgt = save_seq_state(ctx_tgt.get(), 0);
            if (is_last_loop) {
                state_ref = save_seq_state(ctx_ref.get(), 0);
            }

            llama_tokens draft;
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp.drafting = true;
            dp.n_max = std::min(n_max, n_gen - static_cast<int>(generated.size()));
            dp.pos0 = pos_anchor;
            dp.id_last = id_anchor;
            dp.prompt = &spec_seq;
            dp.result = &draft;
            dp.result_q = nullptr;

            common_speculative_draft(spec.get());
            // Roll back ctx_dft to pre-draft checkpoint before verifying and accepting.
            load_seq_state(ctx_dft.get(), 0, state_dft);

            if (draft.empty()) {
                common_batch b1(ctx_tgt.get());
                b1.add(id_anchor, pos_anchor, 0, true);
                check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b1.get()) == 0, "tgt fallback");
                check_true(common_speculative_process(spec.get(), b1), "dft fallback");
                const float * lg = llama_get_logits_ith(ctx_tgt.get(), 0);
                if (is_last_loop) {
                    common_batch br1(ctx_ref.get());
                    br1.add(id_anchor, pos_anchor, 0, true);
                    check_true(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, br1.get()) == 0, "ref fallback");
                    const float * rlg = llama_get_logits_ith(ctx_ref.get(), 0);
                    worst_diff = std::max(worst_diff, max_abs_diff(lg, rlg, k_n_vocab));
                    ref_part_seq.push_back(argmax_tok(rlg, k_n_vocab));
                } else {
                    const size_t step_idx = generated.size();
                    worst_diff = std::max(worst_diff, max_abs_diff(lg, ref_logits[step_idx].data(), k_n_vocab));
                }
                const llama_token bonus = argmax_tok(lg, k_n_vocab);
                generated.push_back(bonus);
                spec_seq.push_back(bonus);
                id_anchor = bonus;
                pos_anchor += 1;
                continue;
            }

            // Verify [id_anchor, draft...] on ctx_tgt (triggers VERIFY_SKIP_INPUT when share cache is armed).
            common_batch bv(ctx_tgt.get());
            bv.add(id_anchor, pos_anchor, 0, true);
            for (size_t j = 0; j < draft.size(); ++j) {
                bv.add(draft[j], pos_anchor + static_cast<llama_pos>(j + 1), 0, true);
            }
            check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bv.get()) == 0, "tgt verify");

            if (is_last_loop) {
                common_batch bvr(ctx_ref.get());
                bvr.add(id_anchor, pos_anchor, 0, true);
                for (size_t j = 0; j < draft.size(); ++j) {
                    bvr.add(draft[j], pos_anchor + static_cast<llama_pos>(j + 1), 0, true);
                }
                check_true(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, bvr.get()) == 0, "ref part verify");
                for (size_t j = 0; j <= draft.size(); ++j) {
                    const float * lg = llama_get_logits_ith(ctx_tgt.get(), static_cast<int32_t>(j));
                    const float * rlg = llama_get_logits_ith(ctx_ref.get(), static_cast<int32_t>(j));
                    worst_diff = std::max(worst_diff, max_abs_diff(lg, rlg, k_n_vocab));
                }
            }

            uint16_t n_accept = 0;
            llama_token bonus = 0;
            for (size_t j = 0; j <= draft.size(); ++j) {
                const float * lg = llama_get_logits_ith(ctx_tgt.get(), static_cast<int32_t>(j));
                if (!is_last_loop) {
                    const size_t step_idx = generated.size() + j;
                    if (step_idx < ref_logits.size()) {
                        worst_diff = std::max(worst_diff, max_abs_diff(lg, ref_logits[step_idx].data(), k_n_vocab));
                    }
                }
                const llama_token t_tok = argmax_tok(lg, k_n_vocab);
                if (is_last_loop) {
                    const llama_token r_tok = argmax_tok(llama_get_logits_ith(ctx_ref.get(), static_cast<int32_t>(j)), k_n_vocab);
                    ref_part_seq.push_back(r_tok);
                }
                if (j < draft.size() && t_tok == draft[j]) {
                    ++n_accept;
                } else {
                    bonus = t_tok;
                    break;
                }
            }
            common_speculative_accept(spec.get(), 0, n_accept);

            // Commit accepted prefix [id_anchor, draft[0..n_accept-1]] cleanly.
            load_seq_state(ctx_tgt.get(), 0, state_tgt);
            common_batch bc(ctx_tgt.get());
            bc.add(id_anchor, pos_anchor, 0, false);
            for (uint16_t j = 0; j < n_accept; ++j) {
                generated.push_back(draft[j]);
                spec_seq.push_back(draft[j]);
                bc.add(draft[j], pos_anchor + static_cast<llama_pos>(j + 1), 0, false);
            }
            check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bc.get()) == 0, "tgt commit");
            check_true(common_speculative_process(spec.get(), bc), "dft commit");

            if (is_last_loop) {
                load_seq_state(ctx_ref.get(), 0, state_ref);
                common_batch bcr(ctx_ref.get());
                bcr.add(id_anchor, pos_anchor, 0, false);
                for (uint16_t j = 0; j < n_accept; ++j) {
                    bcr.add(draft[j], pos_anchor + static_cast<llama_pos>(j + 1), 0, false);
                }
                check_true(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, bcr.get()) == 0, "ref part commit");
            }

            if (static_cast<int>(generated.size()) < n_gen) {
                generated.push_back(bonus);
                spec_seq.push_back(bonus);
            }
            id_anchor = bonus;
            pos_anchor += static_cast<llama_pos>(n_accept + 1);
        }
    }

    if (is_last_loop) {
        check_true(spec_seq.size() == ref_part_seq.size() || spec_seq.size() + 1 == ref_part_seq.size(),
                ("greedy token count " + tag).c_str());
        const size_t n_cmp = std::min(spec_seq.size(), ref_part_seq.size());
        check_true(std::equal(spec_seq.begin(), spec_seq.begin() + n_cmp, ref_part_seq.begin()),
                ("greedy token parity " + tag).c_str());
    } else {
        check_true(spec_seq == ref_seq, ("greedy token parity " + tag).c_str());
    }
    check_true(worst_diff < cross_batch_tol, ("logit max_abs_diff < cross_batch_tol " + tag).c_str());
    const uint64_t skips = llama_dory2_get_input_block_skips(ctx_tgt.get());
    check_true(skips > 0, ("input block skips > 0 " + tag).c_str());

    common_speculative_tier23_stats st;
    check_true(common_speculative_get_tier23_stats(spec.get(), st), "get tier23 stats");
    check_true(st.self_spec_draft_plans > 0, ("self_spec_draft_plans > 0 " + tag).c_str());
    check_true(st.self_spec_commits > 0, ("self_spec_commits > 0 " + tag).c_str());
    std::fprintf(stderr, "  [%s] parity ok, worst_diff=%.2e, skips=%llu, plans=%llu, commits=%llu\n",
            tag.c_str(), worst_diff,
            static_cast<unsigned long long>(skips),
            static_cast<unsigned long long>(st.self_spec_draft_plans),
            static_cast<unsigned long long>(st.self_spec_commits));

    // Verify 100%, partial, and 0 accept rollback cases against matching (prompt, bc) partition.
    const int forced_accepts[3] = { 3, 1, 0 };
    for (int m_req : forced_accepts) {
        llama_memory_clear(llama_get_memory(ctx_tgt.get()), true);
        llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
        common_batch bp(ctx_tgt.get());
        for (size_t i = 0; i < prompt.size(); ++i) {
            bp.add(prompt[i], static_cast<llama_pos>(i), 0, i + 1 == prompt.size());
        }
        check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bp.get()) == 0, "rb prefill tgt");
        check_true(common_speculative_process(spec.get(), bp), "rb prefill dft");
        const auto s_tgt = save_seq_state(ctx_tgt.get(), 0);
        const auto s_dft = save_seq_state(ctx_dft.get(), 0);

        llama_tokens draft;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max = n_max;
        dp.pos0 = static_cast<llama_pos>(prompt.size());
        dp.id_last = 2;
        dp.prompt = &prompt;
        dp.result = &draft;
        dp.result_q = nullptr;
        common_speculative_draft(spec.get());
        load_seq_state(ctx_dft.get(), 0, s_dft);
        const uint16_t m = static_cast<uint16_t>(std::min<size_t>(static_cast<size_t>(m_req), draft.size()));

        common_batch bv(ctx_tgt.get());
        bv.add(2, static_cast<llama_pos>(prompt.size()), 0, true);
        for (size_t j = 0; j < draft.size(); ++j) {
            bv.add(draft[j], static_cast<llama_pos>(prompt.size() + j + 1), 0, true);
        }
        check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bv.get()) == 0, "rb verify");
        common_speculative_accept(spec.get(), 0, m);

        load_seq_state(ctx_tgt.get(), 0, s_tgt);
        llama_tokens committed_tail;
        committed_tail.push_back(2);
        common_batch bc(ctx_tgt.get());
        bc.add(2, static_cast<llama_pos>(prompt.size()), 0, m == 0);
        for (uint16_t j = 0; j < m; ++j) {
            committed_tail.push_back(draft[j]);
            bc.add(draft[j], static_cast<llama_pos>(prompt.size() + j + 1), 0, j + 1 == m);
        }
        check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bc.get()) == 0, "rb commit");
        const float * got_lg = llama_get_logits_ith(ctx_tgt.get(), static_cast<int32_t>(m));
        const auto ref_lg = decode_partitioned_logits(ctx_ref.get(), prompt, committed_tail);
        const float d = max_abs_diff(got_lg, ref_lg.data(), k_n_vocab);
        check_true(d < 1e-4f, "rollback post-step logit parity");
    }

    // Regression check for Bug 4: keep ctx_tgt state after a 100%-accept VERIFY_SKIP_INPUT
    // without rolling back, then run a subsequent token and verify exact parity with FULL.
    {
        llama_memory_clear(llama_get_memory(ctx_tgt.get()), true);
        llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
        llama_memory_clear(llama_get_memory(ctx_ref.get()), true);

        common_batch bp(ctx_tgt.get());
        common_batch bpr(ctx_ref.get());
        for (size_t i = 0; i < prompt.size(); ++i) {
            bp.add(prompt[i], static_cast<llama_pos>(i), 0, i + 1 == prompt.size());
            bpr.add(prompt[i], static_cast<llama_pos>(i), 0, i + 1 == prompt.size());
        }
        check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bp.get()) == 0, "norb prefill tgt");
        check_true(common_speculative_process(spec.get(), bp), "norb prefill dft");
        check_true(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, bpr.get()) == 0, "norb prefill ref");

        llama_tokens draft;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max = n_max;
        dp.pos0 = static_cast<llama_pos>(prompt.size());
        dp.id_last = 2;
        dp.prompt = &prompt;
        dp.result = &draft;
        dp.result_q = nullptr;
        common_speculative_draft(spec.get());

        common_batch bv(ctx_tgt.get());
        common_batch bvr(ctx_ref.get());
        bv.add(2, static_cast<llama_pos>(prompt.size()), 0, true);
        bvr.add(2, static_cast<llama_pos>(prompt.size()), 0, true);
        for (size_t j = 0; j < draft.size(); ++j) {
            bv.add(draft[j], static_cast<llama_pos>(prompt.size() + j + 1), 0, true);
            bvr.add(draft[j], static_cast<llama_pos>(prompt.size() + j + 1), 0, true);
        }
        check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bv.get()) == 0, "norb verify tgt");
        check_true(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, bvr.get()) == 0, "norb verify ref");
        common_speculative_accept(spec.get(), 0, static_cast<uint16_t>(draft.size()));

        // Advance one more token directly on top of VERIFY_SKIP_INPUT's committed GDN state.
        const llama_pos next_pos = static_cast<llama_pos>(prompt.size() + draft.size() + 1);
        common_batch bn(ctx_tgt.get());
        common_batch bnr(ctx_ref.get());
        bn.add(9, next_pos, 0, true);
        bnr.add(9, next_pos, 0, true);
        check_true(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bn.get()) == 0, "norb next tgt");
        check_true(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, bnr.get()) == 0, "norb next ref");

        const float * got_lg = llama_get_logits_ith(ctx_tgt.get(), 0);
        const float * ref_lg = llama_get_logits_ith(ctx_ref.get(), 0);
        const float d = max_abs_diff(got_lg, ref_lg, k_n_vocab);
        check_true(d < cross_batch_tol, ("no-rollback 100%-accept GDN state parity " + tag).c_str());
    }
}

void run_fail_closed_checks() {
    // n_loops == 1 rejected for LLAMA_CONTEXT_TYPE_LOOP_DRAFT.
    auto gguf_1 = build_dory2_gguf(1, "per_loop");
    auto m1 = make_model(gguf_1.get(), true, 7u);
    check_true(m1 != nullptr, "load 1-loop model");
    if (m1) {
        auto tgt1 = make_tgt_ctx(m1.get());
        check_true(tgt1 != nullptr, "init 1-loop tgt");
        if (tgt1) {
            check_true(make_dft_ctx(m1.get(), tgt1.get(), 1) == nullptr, "reject n_loops==1 loop-draft");
        }
    }

    // dory2_active_loops >= n_loops rejected.
    auto gguf_4 = build_dory2_gguf(4, "per_loop");
    auto m4 = make_model(gguf_4.get(), true, 9u);
    check_true(m4 != nullptr, "load 4-loop model");
    if (m4) {
        auto tgt4 = make_tgt_ctx(m4.get());
        check_true(tgt4 != nullptr, "init 4-loop tgt");
        if (tgt4) {
            check_true(make_dft_ctx(m4.get(), tgt4.get(), 4) == nullptr, "reject active_loops == n_loops");
            check_true(make_dft_ctx(m4.get(), tgt4.get(), 0) == nullptr, "reject active_loops == 0");
        }
    }

    // Env parser fail-closed checks via deterministic getenv callback.
    static const char * s_loop_val = nullptr;
    static const char * s_k_val    = nullptr;
    auto fake_getenv = [](const char * name) -> const char * {
        if (std::strcmp(name, "SANDRUNE_LOOP_DRAFT") == 0) {
            return s_loop_val;
        }
        if (std::strcmp(name, "SANDRUNE_LOOP_DRAFT_K") == 0) {
            return s_k_val;
        }
        return nullptr;
    };

    common_speculative_tier23_config cfg;
    std::string err;

    s_loop_val = "maybe";
    s_k_val = nullptr;
    check_true(!common_speculative_load_tier23_config_with_getenv(cfg, err, fake_getenv), "reject SANDRUNE_LOOP_DRAFT=maybe");

    s_loop_val = "1";
    s_k_val = "0";
    check_true(!common_speculative_load_tier23_config_with_getenv(cfg, err, fake_getenv), "reject SANDRUNE_LOOP_DRAFT_K=0");

    s_k_val = "abc";
    check_true(!common_speculative_load_tier23_config_with_getenv(cfg, err, fake_getenv), "reject SANDRUNE_LOOP_DRAFT_K=abc");

    s_k_val = "32";
    check_true(!common_speculative_load_tier23_config_with_getenv(cfg, err, fake_getenv), "reject SANDRUNE_LOOP_DRAFT_K=32");

    s_k_val = "2";
    check_true(common_speculative_load_tier23_config_with_getenv(cfg, err, fake_getenv) && cfg.loop_draft && cfg.loop_draft_k == 2,
            "accept SANDRUNE_LOOP_DRAFT=1 and K=2");
}

struct EnvGuard {
    std::string name;
    bool had_prev = false;
    std::string prev;

    EnvGuard(const char * key, const char * val) : name(key) {
        if (const char * old = std::getenv(key)) {
            had_prev = true;
            prev = old;
        }
        set(val);
    }

    ~EnvGuard() {
        set(had_prev ? prev.c_str() : nullptr);
    }

    void set(const char * val) const {
#ifdef _WIN32
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

llama_model_ptr make_model_with_kv_mode(gguf_context * gguf_ctx, const char * kv_mode, uint32_t seed) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[1] = { nullptr };
    mp.devices = devs;
    mp.n_gpu_layers = 0;
    mp.dory2_kv_mode = kv_mode;
    return llama_model_ptr(llama_model_init_from_user(gguf_ctx, fill_tensor_data, &seed, mp));
}

llama_context_ptr make_tgt_ctx_loops(llama_model * model, uint32_t active_loops) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.dory2_active_loops = active_loops;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

void run_dory2_runtime_flag_checks() {
    auto gguf_2 = build_dory2_gguf(2, "per_loop");
    auto gguf_4 = build_dory2_gguf(4, "per_loop");
    auto m2 = make_model(gguf_2.get(), true, 11u);
    auto m4 = make_model(gguf_4.get(), true, 13u);
    check_true(m2 != nullptr && m4 != nullptr, "load 2-loop and 4-loop models for runtime flag checks");
    if (!m2 || !m4) {
        return;
    }

    // Direct param bounds checks (> 4 and > n_loops).
    check_true(make_tgt_ctx_loops(m4.get(), 5) == nullptr, "reject dory2_active_loops=5");
    check_true(make_tgt_ctx_loops(m2.get(), 3) == nullptr, "reject dory2_active_loops=3 > n_loops=2");

    // SANDRUNE_DORY2_LOOPS fail-closed checks: "", "0", "5", "abc", "2x", " 2", and > n_loops.
    const char * bad_loops[] = { "", "0", "5", "abc", "2x", " 2" };
    for (const char * bad : bad_loops) {
        EnvGuard g("SANDRUNE_DORY2_LOOPS", bad);
        const std::string msg = std::string("reject SANDRUNE_DORY2_LOOPS=") + (bad[0] ? bad : "<empty>");
        check_true(make_tgt_ctx(m4.get()) == nullptr, msg.c_str());
    }
    {
        EnvGuard g("SANDRUNE_DORY2_LOOPS", "3");
        check_true(make_tgt_ctx(m2.get()) == nullptr, "reject SANDRUNE_DORY2_LOOPS=3 > n_loops=2");
    }

    // Valid SANDRUNE_DORY2_LOOPS=2 keeps loop_draft k_draft=1 while rejecting k_draft >= target active_loops.
    {
        EnvGuard g("SANDRUNE_DORY2_LOOPS", "2");
        auto tgt2 = make_tgt_ctx(m4.get());
        check_true(tgt2 != nullptr, "accept SANDRUNE_DORY2_LOOPS=2 on 4-loop model");
        if (tgt2) {
            check_true(make_dft_ctx(m4.get(), tgt2.get(), 2) == nullptr,
                    "reject loop_draft k_draft=2 >= target active_loops=2");
            auto dft1 = make_dft_ctx(m4.get(), tgt2.get(), 1);
            check_true(dft1 != nullptr,
                    "accept loop_draft k_draft=1 < target active_loops=2 (skips env fallback)");

            // Verify common_speculative_init_from_params rejects k_draft >= params.dory2_loops.
            common_params cparams;
            cparams.n_batch = 64;
            cparams.n_ubatch = 64;
            cparams.cpuparams.n_threads = 2;
            cparams.cpuparams_batch.n_threads = 2;
            cparams.cache_type_k = GGML_TYPE_F32;
            cparams.cache_type_v = GGML_TYPE_F32;
            cparams.dory2_loops = 2;
            cparams.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_LOOP };
            {
                EnvGuard gk("SANDRUNE_LOOP_DRAFT_K", "2");
                auto sres_bad = common_speculative_init_from_params(cparams, m4.get(), tgt2.get());
                check_true(sres_bad != nullptr && sres_bad->context() == nullptr,
                        "speculative init rejects k_draft=2 >= params.dory2_loops=2");
            }
            {
                EnvGuard gk("SANDRUNE_LOOP_DRAFT_K", "1");
                auto sres_ok = common_speculative_init_from_params(cparams, m4.get(), tgt2.get());
                check_true(sres_ok != nullptr && sres_ok->context() != nullptr,
                        "speculative init accepts k_draft=1 < params.dory2_loops=2");
            }
        }
    }

    // LLAMA_CONTEXT_TYPE_LOOP_DRAFT skips SANDRUNE_DORY2_LOOPS fallback when k_draft is valid.
    {
        auto tgt4 = make_tgt_ctx(m4.get());
        check_true(tgt4 != nullptr, "init full 4-loop target");
        if (tgt4) {
            EnvGuard g("SANDRUNE_DORY2_LOOPS", "4");
            check_true(make_dft_ctx(m4.get(), tgt4.get(), 1) != nullptr,
                    "loop_draft skips SANDRUNE_DORY2_LOOPS=4 fallback");
        }
    }

    // SANDRUNE_DORY2_KV_MODE and llama_model_params::dory2_kv_mode checks.
    {
        EnvGuard g("SANDRUNE_DORY2_KV_MODE", "bad");
        check_true(make_model(gguf_4.get(), true, 17u) == nullptr, "reject SANDRUNE_DORY2_KV_MODE=bad");
    }
    {
        EnvGuard g("SANDRUNE_DORY2_KV_MODE", "");
        check_true(make_model(gguf_4.get(), true, 19u) == nullptr, "reject SANDRUNE_DORY2_KV_MODE=<empty>");
    }
    {
        EnvGuard g("SANDRUNE_DORY2_KV_MODE", "last_loop");
        auto m_env = make_model(gguf_4.get(), true, 23u);
        bool is_last = false;
        const bool ok = m_env && llama_model_dory2_params(m_env.get(), nullptr, nullptr, nullptr, nullptr, &is_last);
        check_true(ok && is_last, "SANDRUNE_DORY2_KV_MODE=last_loop overrides GGUF per_loop");

        // Explicit struct field takes precedence over ambient env var.
        auto m_param = make_model_with_kv_mode(gguf_4.get(), "per_loop", 29u);
        bool is_last_p = true;
        const bool ok_p = m_param && llama_model_dory2_params(m_param.get(), nullptr, nullptr, nullptr, nullptr, &is_last_p);
        check_true(ok_p && !is_last_p, "dory2_kv_mode=per_loop overrides SANDRUNE_DORY2_KV_MODE=last_loop");
    }
    check_true(make_model_with_kv_mode(gguf_4.get(), "bad", 31u) == nullptr, "reject dory2_kv_mode=bad");
    check_true(make_model_with_kv_mode(gguf_4.get(), "", 37u) == nullptr, "reject dory2_kv_mode=<empty>");
}

} // namespace

int main() {
    // Negative control: comparators must fail closed on NaN instead of returning 0.0 / valid index.
    const float nan_vec[2] = { std::numeric_limits<float>::quiet_NaN(), 1.0f };
    const float ref_vec[2] = { 0.0f, 1.0f };
    check_true(!std::isfinite(max_abs_diff(nan_vec, ref_vec, 2)), "max_abs_diff fails closed on NaN");
    check_true(argmax_tok(nan_vec, 2) == -1, "argmax_tok fails closed on NaN");

    ggml_backend_load_all();
    llama_backend_init();

    run_parity_for_mode("per_loop", true, 3);
    run_parity_for_mode("last_loop", true, 3);
    run_parity_for_mode("per_loop", false, 2);
    run_parity_for_mode("last_loop", false, 2);
    run_parity_for_mode("per_loop", false, 3);
    run_parity_for_mode("last_loop", false, 3);
    run_fail_closed_checks();
    run_dory2_runtime_flag_checks();

    llama_backend_free();
    std::printf("test-dory2-loop-draft: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
