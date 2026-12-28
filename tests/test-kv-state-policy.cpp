#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

static void set_policy_env(const char * path) {
    if (path && path[0] != '\0') {
        setenv("SANDRUNE_KV_POLICY", path, 1);
    } else {
        unsetenv("SANDRUNE_KV_POLICY");
    }
}

struct ctx_deleter {
    void operator()(llama_context * ctx) const {
        if (ctx) {
            llama_free(ctx);
        }
    }
};

using ctx_ptr = std::unique_ptr<llama_context, ctx_deleter>;

static ctx_ptr make_ctx(llama_model * model, const char * policy_path) {
    set_policy_env(policy_path);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 512;
    cparams.n_batch         = 128;
    cparams.n_ubatch        = 128;
    cparams.n_seq_max       = 2;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k          = GGML_TYPE_IQ4_NL;
    cparams.type_v          = GGML_TYPE_IQ4_NL;
    cparams.offload_kqv     = true;
    return ctx_ptr(llama_init_from_model(model, cparams));
}

static std::vector<llama_token> tokenize_prompt(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(text.size() + 8);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tokens.data(), (int32_t) tokens.size(), true, false);
    if (n < 0) {
        tokens.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tokens.data(), (int32_t) tokens.size(), true, false);
    }
    if (n <= 0) {
        return {};
    }
    tokens.resize((size_t) n);
    return tokens;
}

static int32_t argmax_logits(const float * logits, int32_t n_vocab) {
    if (!logits || n_vocab <= 0) {
        return -1;
    }
    int32_t best = 0;
    float best_v = logits[0];
    if (!std::isfinite(best_v)) {
        return -1;
    }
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

static bool decode_seq(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos_start) {
    if (toks.empty()) {
        return true;
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        return false;
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
        const llama_pos p = pos_start + (llama_pos) i;
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p) ||
            !llama_batch_ext_set_output_logits(batch, idx, i + 1 == toks.size())) {
            llama_batch_ext_free(batch);
            return false;
        }
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return rc == 0;
}

struct cont_trace {
    std::vector<llama_token> step_inputs;
    std::vector<int32_t>     pred_tokens;
    std::vector<float>       last_logits;
};

static bool run_continuation(
        llama_context * ctx,
        const std::vector<llama_token> & forced_inputs,
        llama_pos pos_start,
        int32_t n_vocab,
        cont_trace & out) {
    out.step_inputs = forced_inputs;
    out.pred_tokens.clear();
    out.last_logits.clear();

    for (size_t s = 0; s < forced_inputs.size(); ++s) {
        llama_token tok = forced_inputs[s];
        if (!decode_seq(ctx, { tok }, pos_start + (llama_pos) s)) {
            return false;
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            return false;
        }
        const int32_t pred_tok = argmax_logits(logits, n_vocab);
        if (pred_tok < 0) {
            return false;
        }
        out.pred_tokens.push_back(pred_tok);
        if (s + 1 == forced_inputs.size()) {
            out.last_logits.assign(logits, logits + n_vocab);
        }
    }
    return true;
}

static bool generate_reference_continuation(
        llama_context * ctx,
        llama_token first_tok,
        int n_steps,
        llama_pos pos_start,
        int32_t n_vocab,
        cont_trace & out) {
    out.step_inputs.clear();
    out.pred_tokens.clear();
    out.last_logits.clear();

    llama_token cur = first_tok;
    for (int s = 0; s < n_steps; ++s) {
        out.step_inputs.push_back(cur);
        if (!decode_seq(ctx, { cur }, pos_start + s)) {
            return false;
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            return false;
        }
        const int32_t next_tok = argmax_logits(logits, n_vocab);
        if (next_tok < 0) {
            return false;
        }
        out.pred_tokens.push_back(next_tok);
        if (s + 1 == n_steps) {
            out.last_logits.assign(logits, logits + n_vocab);
        }
        cur = next_tok;
    }
    return true;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return 1e9f;
    }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

struct case_outcome {
    const char * name;
    bool         passed;
    std::string  detail;
};

int main(int argc, char ** argv) {
    if (argc < 7) {
        std::fprintf(stderr,
            "Usage: %s <model.gguf> <equil_iq4.skv> <sel_35b.skv> <swa_perturbed.skv> <rot_perturbed.skv> <out_receipt.json>\n",
            argv[0]);
        return 2;
    }

    const char * model_path      = argv[1];
    const char * equil_skv_path  = argv[2];
    const char * sel35b_skv_path = argv[3];
    const char * swa_pert_path   = argv[4];
    const char * rot_pert_path   = argv[5];
    const char * out_json_path   = argv[6];

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path);
        return 1;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);

    const std::string prompt_str =
        "In numerical linear algebra, diagonal channel equilibration scales keys and queries by fourth-root "
        "energy ratios prior to orthogonal Walsh-Hadamard rotation so quantization blocks preserve dot products accurately.";
    std::vector<llama_token> prompt = tokenize_prompt(vocab, prompt_str);
    if (prompt.size() < 16) {
        std::fprintf(stderr, "Prompt tokenized too short: %zu\n", prompt.size());
        llama_model_free(model);
        return 1;
    }

    const llama_token        pivot_tok = prompt.back();
    std::vector<llama_token> prefix(prompt.begin(), prompt.end() - 1);
    const llama_pos          n_prefix  = (llama_pos) prefix.size();

    const std::string sess_equil_path  = "/tmp/m3_p1_01_sess_equil.bin";
    const std::string seq_equil_path   = "/tmp/m3_p1_01_seq_equil.bin";
    const std::string sess_unscaled    = "/tmp/m3_p1_01_sess_unscaled.bin";
    const std::string seq_unscaled     = "/tmp/m3_p1_01_seq_unscaled.bin";
    const std::string seq_sel35b_path  = "/tmp/m3_p1_01_seq_sel35b.bin";

    std::vector<uint8_t> buf_equil;
    std::vector<uint8_t> buf_unscaled;
    cont_trace ref_equil;

    // Reference unscaled context baseline for rollback verification
    size_t empty_seq_size_unscaled = 0;
    {
        auto c_empty = make_ctx(model, nullptr);
        if (!c_empty) {
            return 1;
        }
        empty_seq_size_unscaled = llama_state_seq_get_size(c_empty.get(), 0);
    }

    size_t empty_seq_size_equil = 0;
    {
        auto c_empty = make_ctx(model, equil_skv_path);
        if (!c_empty) {
            return 1;
        }
        empty_seq_size_equil = llama_state_seq_get_size(c_empty.get(), 0);
    }

    std::vector<case_outcome> outcomes;

    // 1. same_policy_equil_iq4: save session file, seq file, seq buffer; verify 3x restore & 8-step logit/token match
    {
        auto c_save = make_ctx(model, equil_skv_path);
        bool ok = c_save && decode_seq(c_save.get(), prefix, 0);
        if (ok) {
            ok = llama_state_save_file(c_save.get(), sess_equil_path.c_str(), prefix.data(), prefix.size());
            ok = ok && (llama_state_seq_save_file(c_save.get(), seq_equil_path.c_str(), 0, prefix.data(), prefix.size()) > 0);
            const size_t sz = llama_state_seq_get_size(c_save.get(), 0);
            buf_equil.resize(sz);
            ok = ok && (sz > empty_seq_size_equil) && (llama_state_seq_get_data(c_save.get(), buf_equil.data(), buf_equil.size(), 0) == sz);
            ok = ok && generate_reference_continuation(c_save.get(), pivot_tok, 8, n_prefix, n_vocab, ref_equil);
        }

        float diff_sess = 1e9f, diff_seq_file = 1e9f, diff_seq_buf = 1e9f;
        bool tok_match = false;
        if (ok) {
            // 1a. session file restore
            auto c_r1 = make_ctx(model, equil_skv_path);
            std::vector<llama_token> toks_out(prefix.size() + 16);
            size_t n_tok = 0;
            cont_trace t1;
            ok = c_r1 && llama_state_load_file(c_r1.get(), sess_equil_path.c_str(), toks_out.data(), toks_out.size(), &n_tok);
            ok = ok && (n_tok == prefix.size()) && run_continuation(c_r1.get(), ref_equil.step_inputs, n_prefix, n_vocab, t1);
            if (ok) {
                diff_sess = max_abs_diff(ref_equil.last_logits, t1.last_logits);
                ok = ok && (t1.pred_tokens == ref_equil.pred_tokens) && (diff_sess < 1e-2f);
            }

            // 1b. seq file restore
            auto c_r2 = make_ctx(model, equil_skv_path);
            n_tok = 0;
            cont_trace t2;
            ok = ok && c_r2 && (llama_state_seq_load_file(c_r2.get(), seq_equil_path.c_str(), 0, toks_out.data(), toks_out.size(), &n_tok) > 0);
            ok = ok && (n_tok == prefix.size()) && run_continuation(c_r2.get(), ref_equil.step_inputs, n_prefix, n_vocab, t2);
            if (ok) {
                diff_seq_file = max_abs_diff(ref_equil.last_logits, t2.last_logits);
                ok = ok && (t2.pred_tokens == ref_equil.pred_tokens) && (diff_seq_file < 1e-2f);
            }

            // 1c. seq buffer restore
            auto c_r3 = make_ctx(model, equil_skv_path);
            cont_trace t3;
            ok = ok && c_r3 && (llama_state_seq_set_data(c_r3.get(), buf_equil.data(), buf_equil.size(), 0) == buf_equil.size());
            ok = ok && run_continuation(c_r3.get(), ref_equil.step_inputs, n_prefix, n_vocab, t3);
            if (ok) {
                diff_seq_buf = max_abs_diff(ref_equil.last_logits, t3.last_logits);
                tok_match = (t3.pred_tokens == ref_equil.pred_tokens);
                ok = ok && tok_match && (diff_seq_buf < 1e-2f);
            }
        }
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "8/8 tokens=%d max_diff(sess=%.3e, seq_file=%.3e, seq_buf=%.3e)",
            tok_match ? 1 : 0, diff_sess, diff_seq_file, diff_seq_buf);
        outcomes.push_back({"same_policy_equil_iq4", ok, msg});
    }

    // 2. reject_equil_to_unscaled_iq4: Astra P1-01 trigger (session file, seq file, seq buffer MUST fail & leave KV empty)
    {
        std::vector<llama_token> toks_out(prefix.size() + 16);
        size_t n_tok = 0;

        auto c1 = make_ctx(model, nullptr);
        const bool r1 = !llama_state_load_file(c1.get(), sess_equil_path.c_str(), toks_out.data(), toks_out.size(), &n_tok);
        const bool e1 = (llama_memory_seq_pos_max(llama_get_memory(c1.get()), 0) == -1) &&
                        (llama_state_seq_get_size(c1.get(), 0) == empty_seq_size_unscaled);

        auto c2 = make_ctx(model, nullptr);
        const bool r2 = (llama_state_seq_load_file(c2.get(), seq_equil_path.c_str(), 0, toks_out.data(), toks_out.size(), &n_tok) == 0);
        const bool e2 = (llama_memory_seq_pos_max(llama_get_memory(c2.get()), 0) == -1) &&
                        (llama_state_seq_get_size(c2.get(), 0) == empty_seq_size_unscaled);

        auto c3 = make_ctx(model, nullptr);
        const bool r3 = (llama_state_seq_set_data(c3.get(), buf_equil.data(), buf_equil.size(), 0) == 0);
        const bool e3 = (llama_memory_seq_pos_max(llama_get_memory(c3.get()), 0) == -1) &&
                        (llama_state_seq_get_size(c3.get(), 0) == empty_seq_size_unscaled);

        const bool ok = r1 && r2 && r3 && e1 && e2 && e3;
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "rejected=(sess:%d,seq_file:%d,seq_buf:%d) clean=(%d,%d,%d)",
            r1 ? 1 : 0, r2 ? 1 : 0, r3 ? 1 : 0, e1 ? 1 : 0, e2 ? 1 : 0, e3 ? 1 : 0);
        outcomes.push_back({"reject_equil_to_unscaled_iq4", ok, msg});
    }

    // 3. reject_unscaled_to_equil_iq4: save unscaled iq4_nl, verify restore into equil_iq4 fails across all 3 paths
    {
        auto c_save = make_ctx(model, nullptr);
        bool ok = c_save && decode_seq(c_save.get(), prefix, 0);
        if (ok) {
            ok = llama_state_save_file(c_save.get(), sess_unscaled.c_str(), prefix.data(), prefix.size());
            ok = ok && (llama_state_seq_save_file(c_save.get(), seq_unscaled.c_str(), 0, prefix.data(), prefix.size()) > 0);
            const size_t sz = llama_state_seq_get_size(c_save.get(), 0);
            buf_unscaled.resize(sz);
            ok = ok && (llama_state_seq_get_data(c_save.get(), buf_unscaled.data(), buf_unscaled.size(), 0) == sz);
        }

        std::vector<llama_token> toks_out(prefix.size() + 16);
        size_t n_tok = 0;
        auto c1 = make_ctx(model, equil_skv_path);
        const bool r1 = !llama_state_load_file(c1.get(), sess_unscaled.c_str(), toks_out.data(), toks_out.size(), &n_tok);
        const bool e1 = (llama_memory_seq_pos_max(llama_get_memory(c1.get()), 0) == -1) &&
                        (llama_state_seq_get_size(c1.get(), 0) == empty_seq_size_equil);

        auto c2 = make_ctx(model, equil_skv_path);
        const bool r2 = (llama_state_seq_load_file(c2.get(), seq_unscaled.c_str(), 0, toks_out.data(), toks_out.size(), &n_tok) == 0);
        const bool e2 = (llama_memory_seq_pos_max(llama_get_memory(c2.get()), 0) == -1) &&
                        (llama_state_seq_get_size(c2.get(), 0) == empty_seq_size_equil);

        auto c3 = make_ctx(model, equil_skv_path);
        const bool r3 = (llama_state_seq_set_data(c3.get(), buf_unscaled.data(), buf_unscaled.size(), 0) == 0);
        const bool e3 = (llama_memory_seq_pos_max(llama_get_memory(c3.get()), 0) == -1) &&
                        (llama_state_seq_get_size(c3.get(), 0) == empty_seq_size_equil);

        const bool all_ok = ok && r1 && r2 && r3 && e1 && e2 && e3;
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "rejected=(sess:%d,seq_file:%d,seq_buf:%d) clean=(%d,%d,%d)",
            r1 ? 1 : 0, r2 ? 1 : 0, r3 ? 1 : 0, e1 ? 1 : 0, e2 ? 1 : 0, e3 ? 1 : 0);
        outcomes.push_back({"reject_unscaled_to_equil_iq4", all_ok, msg});
    }

    // 4. reject_swa_only_perturbed_with_rollback: base ISWA layers match identically, SWA layer L08 scale differs -> must fail AND roll back kv_base
    {
        auto c_ref = make_ctx(model, swa_pert_path);
        const size_t empty_swa_sz = c_ref ? llama_state_seq_get_size(c_ref.get(), 0) : 0;

        auto c_swa = make_ctx(model, swa_pert_path);
        std::vector<llama_token> toks_out(prefix.size() + 16);
        size_t n_tok = 0;
        const bool rejected = c_swa && (llama_state_seq_load_file(c_swa.get(), seq_equil_path.c_str(), 0, toks_out.data(), toks_out.size(), &n_tok) == 0);
        const size_t post_sz = c_swa ? llama_state_seq_get_size(c_swa.get(), 0) : 1;
        const bool rolled_back = c_swa &&
            (llama_memory_seq_pos_max(llama_get_memory(c_swa.get()), 0) == -1) &&
            (llama_memory_seq_pos_min(llama_get_memory(c_swa.get()), 0) == -1) &&
            (post_sz == empty_swa_sz);
        // Also confirm fresh decode at pos=0 succeeds cleanly without leaked-cell collisions
        const bool fresh_decode_ok = c_swa && decode_seq(c_swa.get(), { prompt[0] }, 0);
        const bool ok = rejected && rolled_back && fresh_decode_ok;
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "rejected=%d empty_sz=%zu post_sz=%zu fresh_pos0_ok=%d",
            rejected ? 1 : 0, empty_swa_sz, post_sz, fresh_decode_ok ? 1 : 0);
        outcomes.push_back({"reject_swa_only_perturbed_with_rollback", ok, msg});
    }

    // 5. reject_per_layer_rot_same_max: same global max n_rot_k=128, but layer L04 uses n_rot_k=64 -> must fail
    {
        auto c_rot = make_ctx(model, rot_pert_path);
        const size_t empty_rot_sz = c_rot ? llama_state_seq_get_size(c_rot.get(), 0) : 0;
        std::vector<llama_token> toks_out(prefix.size() + 16);
        size_t n_tok = 0;
        const bool rejected = c_rot && (llama_state_seq_load_file(c_rot.get(), seq_equil_path.c_str(), 0, toks_out.data(), toks_out.size(), &n_tok) == 0);
        const bool clean = c_rot &&
            (llama_memory_seq_pos_max(llama_get_memory(c_rot.get()), 0) == -1) &&
            (llama_state_seq_get_size(c_rot.get(), 0) == empty_rot_sz);
        const bool ok = rejected && clean;
        char msg[256];
        std::snprintf(msg, sizeof(msg), "rejected=%d clean=%d", rejected ? 1 : 0, clean ? 1 : 0);
        outcomes.push_back({"reject_per_layer_rot_same_max", ok, msg});
    }

    // 6. same_policy_sel_35b_roundtrip: mixed iq4_nl + sph3_kv + sph2_kv session roundtrip
    {
        auto c_save = make_ctx(model, sel35b_skv_path);
        cont_trace ref_sel, got_sel;
        bool ok = c_save && decode_seq(c_save.get(), prefix, 0);
        ok = ok && (llama_state_seq_save_file(c_save.get(), seq_sel35b_path.c_str(), 0, prefix.data(), prefix.size()) > 0);
        ok = ok && generate_reference_continuation(c_save.get(), pivot_tok, 8, n_prefix, n_vocab, ref_sel);

        float diff_sel = 1e9f;
        bool tok_match = false;
        if (ok) {
            auto c_rest = make_ctx(model, sel35b_skv_path);
            std::vector<llama_token> toks_out(prefix.size() + 16);
            size_t n_tok = 0;
            ok = c_rest && (llama_state_seq_load_file(c_rest.get(), seq_sel35b_path.c_str(), 0, toks_out.data(), toks_out.size(), &n_tok) > 0);
            ok = ok && (n_tok == prefix.size()) && run_continuation(c_rest.get(), ref_sel.step_inputs, n_prefix, n_vocab, got_sel);
            if (ok) {
                diff_sel = max_abs_diff(ref_sel.last_logits, got_sel.last_logits);
                tok_match = (got_sel.pred_tokens == ref_sel.pred_tokens);
                ok = ok && tok_match && (diff_sel < 1e-2f);
            }
        }
        char msg[256];
        std::snprintf(msg, sizeof(msg), "8/8 tokens=%d max_diff=%.3e", tok_match ? 1 : 0, diff_sel);
        outcomes.push_back({"same_policy_sel_35b_roundtrip", ok, msg});
    }

    set_policy_env(nullptr);
    std::remove(sess_equil_path.c_str());
    std::remove(seq_equil_path.c_str());
    std::remove(sess_unscaled.c_str());
    std::remove(seq_unscaled.c_str());
    std::remove(seq_sel35b_path.c_str());
    llama_model_free(model);
    llama_backend_free();

    int n_pass = 0;
    for (const auto & o : outcomes) {
        if (o.passed) {
            ++n_pass;
        }
        std::printf("[%s] %-42s : %s\n", o.passed ? "PASS" : "FAIL", o.name, o.detail.c_str());
    }

    {
        std::ofstream ofs(out_json_path);
        ofs << "{\n";
        ofs << "  \"model\": \"" << model_path << "\",\n";
        ofs << "  \"n_pass\": " << n_pass << ",\n";
        ofs << "  \"n_total\": " << outcomes.size() << ",\n";
        ofs << "  \"passed\": " << (n_pass == (int) outcomes.size() ? "true" : "false") << ",\n";
        ofs << "  \"cases\": {\n";
        for (size_t i = 0; i < outcomes.size(); ++i) {
            ofs << "    \"" << outcomes[i].name << "\": {\"passed\": "
                << (outcomes[i].passed ? "true" : "false")
                << ", \"detail\": \"" << outcomes[i].detail << "\"}"
                << (i + 1 < outcomes.size() ? "," : "") << "\n";
        }
        ofs << "  }\n";
        ofs << "}\n";
    }

    return (n_pass == (int) outcomes.size()) ? 0 : 1;
}
