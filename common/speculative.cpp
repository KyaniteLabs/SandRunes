#include "speculative.h"
#include "speculative-policy.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <random>
#include <thread>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"loop-draft",     COMMON_SPECULATIVE_TYPE_DRAFT_LOOP},
    {"loop_draft",     COMMON_SPECULATIVE_TYPE_DRAFT_LOOP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"ngram-suffix",   COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    // SP-01: per-seq rolling acceptance controller (opt-in, draft-simple and ngram-* only)
    bool adaptive = false;
    std::vector<common_speculative_adaptive_nmax> adaptive_ctl;
    std::vector<int32_t> adaptive_n_offered; // tokens offered to the verifier in the current round

    void adaptive_init(int32_t window) {
        adaptive = true;
        adaptive_ctl.assign(n_seq, common_speculative_adaptive_nmax(window));
        adaptive_n_offered.assign(n_seq, 0);
    }

    void adaptive_reset(llama_seq_id seq_id) {
        if (adaptive) {
            adaptive_ctl[seq_id].reset();
            adaptive_n_offered[seq_id] = 0;
        }
    }

    // this round's draft cap in [floor, cap]; callers pass floor >= n_min so the cap never
    // drops below a length the n_min post-check would discard anyway
    int32_t adaptive_n_max(llama_seq_id seq_id, int32_t cap, int32_t floor) {
        return adaptive_ctl[seq_id].n_max_effective(cap, floor);
    }

    // clip a produced draft to the controller's cap (and the per-seq remaining-context cap
    // the caller applies anyway) and record what was offered for the verdict
    void adaptive_clip(llama_seq_id seq_id, llama_tokens & result, int32_t cap, int32_t floor, int32_t dp_n_max) {
        int32_t n = adaptive_n_max(seq_id, cap, floor);
        if (dp_n_max > 0 && dp_n_max < n) {
            n = dp_n_max;
        }
        if ((int32_t) result.size() > n) {
            result.resize(n);
        }
        adaptive_n_offered[seq_id] = (int32_t) result.size();
    }

    // feed the verifier's verdict for the draft recorded by adaptive_clip / adaptive_n_offered
    void adaptive_push(llama_seq_id seq_id, uint16_t n_accepted) {
        adaptive_ctl[seq_id].push((int32_t) n_accepted, adaptive_n_offered[seq_id]);
        adaptive_n_offered[seq_id] = 0;
    }

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;
    virtual bool process_rows(llama_seq_id /*seq_id*/, const std::vector<int32_t> & /*rows*/, const std::vector<llama_pos> & /*positions*/) {
        return true;
    }

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // >0 when the impl only depends on the last `swa_bound` prompt positions (0 = unbounded).
    virtual int32_t get_swa_bound() const { return 0; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);
        std::vector<common_speculative_confidence_tracker> conf(
                n_seq, common_speculative_confidence_tracker(params.p_min, params.p_cum_min));

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        // SP-01: per-round cap from the rolling controller (opt-in); static n_max otherwise
        std::vector<int32_t> n_max_round;
        if (adaptive) {
            n_max_round.resize(n_seq);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                n_max_round[seq_id] = adaptive_n_max(seq_id, params.n_max, std::max(1, params.n_min));
            }
        }

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const int32_t n_max_seq = adaptive ? n_max_round[seq_id] : params.n_max;

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect high-confidence draft tokens (per-token p_min and optional cumulative p_cum_min)
                if (!conf[seq_id].step(cur_p->data[0].p)) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((n_max_seq <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }

        if (adaptive) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (dparams[seq_id].drafting) {
                    adaptive_n_offered[seq_id] = (int32_t) dparams[seq_id].result->size();
                }
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (adaptive && !is_other) {
            adaptive_push(seq_id, n_accepted);
        }
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);
        std::vector<common_speculative_confidence_tracker> conf(
                n_seq, common_speculative_confidence_tracker(params.p_min, params.p_cum_min));

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect high-confidence draft tokens (per-token p_min and optional cumulative p_cum_min)
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (!conf[seq_id].step(cur_p->data[0].p)) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            const bool is_all_swa_dflash =
                (this->type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                 this->type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) &&
                llama_model_n_layer(model_dft) > 0 &&
                llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft);
            const bool is_swa_bounded = n_swa_dft > 1 &&
                (is_all_swa_dflash || llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0);
            if (is_swa_bounded) {
                GGML_ASSERT(llama_model_n_layer(model_dft) > 0 && llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft));
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
                LOG_DBG("%s: DFlash SWA-bounded prefill skip enabled (swa_bound=%d)\n", __func__, swa_bound);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    int32_t get_swa_bound() const override { return swa_bound; }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_dft = this->params.ctx_dft;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                // Clear stale draft KV whenever a gap precedes the kept window (including when start_offset == 0 after a skipped batch).
                const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (p_last >= 0 && p_first != p_last + 1) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
            }
            std::vector<int32_t>   rows;
            std::vector<llama_pos> positions;
            rows.reserve(n_rows - start_offset);
            positions.reserve(n_rows - start_offset);
            for (int32_t i = start_offset; i < n_rows; ++i) {
                const int32_t row = i_batch_beg[seq_id] + i;
                rows.push_back(row);
                positions.push_back(batch_in.tokens[row].pos[0]);
            }
            if (!process_rows(seq_id, rows, positions)) {
                return false;
            }
        }

        return true;
    }

    bool process_rows(llama_seq_id seq_id, const std::vector<int32_t> & rows, const std::vector<llama_pos> & positions) override {
        GGML_ASSERT(rows.size() == positions.size());
        if (rows.empty() || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return true;
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        const int32_t n_rows   = (int32_t) rows.size();
        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

            if (use_dev_features) {
                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p          = positions[offset + i];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd_row(rows[offset + i], pos_arr, seq_id, false);
                }
            } else {
                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) rows[offset + i] * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p          = positions[offset + i];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            if (rc != 0) {
                LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        __func__, rc, (int) n_chunk, (int) offset);
                return false;
            }
            store_context_features(seq_id, n_chunk);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;
            common_speculative_confidence_tracker conf(params.p_min, params.p_cum_min);

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (!conf.step(cur_p->data[0].p)) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// A speculative error belongs only to this branch. If the target reaches
// this position it evaluates the same constraint on its own live state.
static bool draft_grammar_step(llama_sampler * state, llama_token token) {
    try {
        const int32_t valid = common_sampler_llg_validate_token(state, token);
        if (valid < 0) {
            llama_token_data candidate { token, 0.0f, 0.0f };
            llama_token_data_array row { &candidate, 1, -1, false };
            llama_sampler_apply(state, &row);
            if (!std::isfinite(candidate.logit)) {
                return false;
            }
        } else if (!valid) {
            return false;
        }
        llama_sampler_accept(state, token);
        return true;
    } catch (const std::runtime_error &) {
        return false;
    } catch (const std::out_of_range &) {
        return false; // proposed id outside the target vocabulary
    }
}

llama_sampler_ptr common_speculative_grammar_branch(const llama_sampler * parent, llama_token token) {
    llama_sampler_ptr branch(llama_sampler_clone(parent));
    if (!branch || !draft_grammar_step(branch.get(), token)) {
        return nullptr;
    }
    return branch;
}

size_t common_speculative_grammar_prefix(const llama_sampler * grammar, const llama_tokens & draft) {
    if (!grammar || draft.empty()) {
        return draft.size();
    }
    llama_sampler_ptr state(llama_sampler_clone(grammar));
    size_t n = 0;
    while (state && n < draft.size() && draft_grammar_step(state.get(), draft[n])) {
        ++n;
    }
    return n;
}

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        auto dflash2_grammar_disabled = []() -> bool {
            const char * v1 = getenv("SANDRUNE_DISABLE_DFLASH2_GRAMMAR");
            if (v1 && v1[0] != '\0' && v1[0] != '0') {
                return true;
            }
            const char * v2 = getenv("SANDRUNES_DISABLE_DFLASH2_GRAMMAR");
            if (v2 && v2[0] != '\0' && v2[0] != '0') {
                return true;
            }
            return false;
        };
        const bool grmr_enabled = !dflash2_grammar_disabled();

        struct draft_grmr_vec_guard {
            std::vector<llama_sampler *> items;
            explicit draft_grmr_vec_guard(size_t n) : items(n, nullptr) {}
            ~draft_grmr_vec_guard() {
                for (llama_sampler * s : items) {
                    if (s) {
                        llama_sampler_free(s);
                    }
                }
            }
        } draft_grmrs(n_seq);

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n_draft = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;

            if (grmr_enabled && dp.grmr) {
                draft_grmrs.items[seq_id] = llama_sampler_clone(dp.grmr);
                if (draft_grmrs.items[seq_id] && n_draft > 0) {
                    std::vector<llama_token> ff_toks((size_t) n_draft);
                    const int32_t n_ff = common_sampler_llg_compute_ff_tokens(
                            draft_grmrs.items[seq_id], ff_toks.data(), ff_toks.size());
                    if (n_ff > 0 && (size_t) n_ff >= (size_t) params.n_min) {
                        const bool sample = params.probabilistic && dp.result_q;
                        auto & result = *dp.result;
                        for (int32_t j = 0; j < n_ff; ++j) {
                            result.push_back(ff_toks[j]);
                            if (sample) {
                                auto & q = dp.result_q->emplace_back();
                                q.push_back({ ff_toks[j], 0.0f, 1.0f });
                            }
                        }
                        // Deterministic grammar-forced tokens have 100% target acceptance;
                        // skip the DFlash-2 GPU forward pass for this sequence on this step.
                        continue;
                    }
                }
            }

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        const float * lattice = llama_get_embeddings_nextn(ctx_dft);
        GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");
        const int64_t row_stride = (int64_t) selector_top_k * ((int64_t) selector_top_k + 1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            if (dp.result_tree != nullptr && dp.tree_max_nodes > 0) {
                // calibrated exact best-first tree search over the DFlash2 [S, K, K] lattice
                auto & tree = *dp.result_tree;
                tree.clear();

                const int32_t n_depth = n_block_tokens - 1;
                const int32_t top_k   = selector_top_k;
                if (n_depth <= 0 || top_k <= 0) {
                    continue;
                }

                const float tau_rank = 1.5f;
                const float tau_q    = dp.temp > 0.0f ? dp.temp : 1.0f;

                struct cand_node {
                    float       cum_lp;
                    float       q_prob;
                    int32_t     parent;
                    int32_t     depth;
                    int32_t     k_idx;
                    llama_token tok;
                };

                // Clone only popped candidates, never the whole K x K frontier.
                std::vector<llama_sampler_ptr> branches;
                std::vector<cand_node> frontier;
                frontier.reserve((size_t) dp.tree_max_nodes * top_k);
                std::vector<float> p_rank(top_k);
                std::vector<float> p_q(top_k);

                auto push_children = [&](int32_t par_node, int32_t d, int32_t prev_k, float par_lp) {
                    const float * row = lattice + (size_t) (beg + 1 + d) * row_stride;
                    const float * sc  = row + top_k + (size_t) prev_k * top_k;
                    const float   mx  = *std::max_element(sc, sc + top_k);

                    float sm_r = 0.0f;
                    float sm_q = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        p_rank[k] = std::exp((sc[k] - mx) / tau_rank);
                        sm_r     += p_rank[k];
                        p_q[k]    = std::exp((sc[k] - mx) / tau_q);
                        sm_q     += p_q[k];
                    }
                    if (sm_r <= 0.0f || sm_q <= 0.0f) {
                        return;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        const float pr = p_rank[k] / sm_r;
                        const float pq = p_q[k] / sm_q;
                        frontier.push_back({ par_lp + std::log(std::max(1e-12f, pr)), pq, par_node, d, k, (llama_token) row[k] });
                    }
                };

                push_children(-1, 0, 0, 0.0f);

                while ((int32_t) tree.size() < dp.tree_max_nodes && !frontier.empty()) {
                    auto best_it = std::max_element(frontier.begin(), frontier.end(),
                            [](const cand_node & a, const cand_node & b) { return a.cum_lp < b.cum_lp; });
                    const cand_node best = *best_it;
                    *best_it = frontier.back();
                    frontier.pop_back();

                    if (auto * root = draft_grmrs.items[seq_id]) {
                        const auto * parent = best.parent < 0 ? root : branches[best.parent].get();
                        auto branch = common_speculative_grammar_branch(parent, best.tok);
                        if (!branch) {
                            continue;
                        }
                        branches.push_back(std::move(branch));
                    }
                    const int32_t u = (int32_t) tree.size();
                    tree.push_back({ best.tok, best.parent, best.depth, best.q_prob });

                    if (best.depth + 1 < n_depth) {
                        push_children(u, best.depth + 1, best.k_idx, best.cum_lp);
                    }
                }

                if (!tree.empty()) {
                    // signal non-empty draft to common_speculative_draft()
                    result.push_back(tree[0].token);
                }
                continue;
            }

            std::vector<float>            probs;
            std::vector<int32_t>          sorted_idx;
            std::vector<llama_token_data> grmr_cands;
            std::vector<float>            masked_scores;
            std::vector<llama_token>      ff_toks;
            common_speculative_confidence_tracker conf(params.p_min, params.p_cum_min);

            llama_sampler * draft_grmr = draft_grmrs.items[seq_id];

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                if (draft_grmr && i > 1) {
                    const int32_t rem = (n_block_tokens - 1) - (int32_t) result.size();
                    if (rem > 0) {
                        ff_toks.resize((size_t) rem);
                        const int32_t n_ff = common_sampler_llg_compute_ff_tokens(
                                draft_grmr, ff_toks.data(), ff_toks.size());
                        if (n_ff > 0) {
                            for (int32_t j = 0; j < n_ff; ++j) {
                                if (!draft_grammar_step(draft_grmr, ff_toks[j])) {
                                    break;
                                }
                                result.push_back(ff_toks[j]);
                                if (sample) {
                                    auto & q = dp.result_q->emplace_back();
                                    q.push_back({ ff_toks[j], 0.0f, 1.0f });
                                }
                            }
                            break;
                        }
                    }
                }

                const float * row = lattice + (size_t) (beg + i) * row_stride;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;
                const float * eff_scores = scores;

                if (draft_grmr) {
                    // Fast path for LLGuidance: validate only top_k candidates without building a full vocab bitmask.
                    const int32_t probe = top_k > 0
                        ? common_sampler_llg_validate_token(draft_grmr, (llama_token) row[0])
                        : -1;
                    if (probe >= 0) {
                        if (!sample && !conf.enabled()) {
                            sorted_idx.resize(top_k);
                            for (int32_t k = 0; k < top_k; ++k) {
                                sorted_idx[k] = k;
                            }
                            std::sort(sorted_idx.begin(), sorted_idx.end(),
                                    [scores](int32_t a, int32_t b) { return scores[a] > scores[b]; });
                            int32_t best_k = -1;
                            for (const int32_t k : sorted_idx) {
                                const int32_t ok = (k == 0)
                                    ? probe
                                    : common_sampler_llg_validate_token(draft_grmr, (llama_token) row[k]);
                                if (ok == 1) {
                                    best_k = k;
                                    break;
                                }
                            }
                            if (best_k < 0) {
                                break;
                            }
                            predecessor = best_k;
                        } else {
                            masked_scores.resize(top_k);
                            int32_t best_k = -1;
                            float   best_s = -INFINITY;
                            for (int32_t k = 0; k < top_k; ++k) {
                                const int32_t ok = (k == 0)
                                    ? probe
                                    : common_sampler_llg_validate_token(draft_grmr, (llama_token) row[k]);
                                const float s = (ok == 1) ? scores[k] : -INFINITY;
                                masked_scores[k] = s;
                                if (std::isfinite(s) && (best_k < 0 || s > best_s)) {
                                    best_k = k;
                                    best_s = s;
                                }
                            }
                            if (best_k < 0) {
                                break;
                            }
                            predecessor = best_k;
                            eff_scores  = masked_scores.data();
                        }
                    } else {
                        // Fallback for non-LLGuidance grammars (e.g. GBNF).
                        grmr_cands.resize(top_k);
                        masked_scores.resize(top_k);
                        for (int32_t k = 0; k < top_k; ++k) {
                            grmr_cands[k] = { (llama_token) row[k], scores[k], 0.0f };
                        }
                        llama_token_data_array grmr_arr = { grmr_cands.data(), grmr_cands.size(), -1, false };
                        try {
                            llama_sampler_apply(draft_grmr, &grmr_arr);
                        } catch (const std::runtime_error &) {
                            break; // settle the earlier target rows first
                        } catch (const std::out_of_range &) {
                            break;
                        }
                        int32_t best_k = -1;
                        float   best_s = -INFINITY;
                        for (int32_t k = 0; k < top_k; ++k) {
                            const float s = grmr_cands[k].logit;
                            masked_scores[k] = s;
                            if (std::isfinite(s) && (best_k < 0 || s > best_s)) {
                                best_k = k;
                                best_s = s;
                            }
                        }
                        if (best_k < 0) {
                            break;
                        }
                        predecessor = best_k;
                        eff_scores  = masked_scores.data();
                    }
                } else {
                    predecessor = (int32_t) std::distance(scores,
                            std::max_element(scores, scores + top_k));
                }

                if (conf.enabled() || sample) {
                    // softmax(eff_scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::isfinite(eff_scores[k])
                            ? std::exp((eff_scores[k] - eff_scores[predecessor]) / temp)
                            : 0.0f;
                        sum += probs[k];
                    }
                    if (!(sum > 0.0f) || !conf.step(1.0f / sum)) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], eff_scores[k], probs[k] });
                    }
                }
                const llama_token tok_draft = (llama_token) row[predecessor];
                if (draft_grmr && !draft_grammar_step(draft_grmr, tok_draft)) {
                    if (sample) {
                        dp.result_q->pop_back();
                    }
                    break;
                }
                result.push_back(tok_draft);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        const float * lattice = llama_get_embeddings_nextn(ctx_dft);
        GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            common_speculative_confidence_tracker conf(params.p_min, params.p_cum_min);

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (conf.enabled()) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (!conf.step(1.0f / sum)) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows           = false;
    int32_t n_batch_tgt        = 0;
    int32_t compact_window_cap = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        {
            char arch[64] = {};
            const int len = llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch));
            const bool is_qwen4 = len > 0 && std::string(arch) == "qwen4exp";
            const char * own_kv_env = std::getenv("SANDRUNE_MTP_OWN_KV");
            if (!own_kv_env || !own_kv_env[0]) {
                own_kv_env = std::getenv("FABLE_OWN_KV");
            }
            if (is_mem_shared && is_qwen4) {
                if (llama_memory_has_distinct_attn(llama_get_memory(ctx_tgt), llama_get_memory(ctx_dft))) {
                    is_mem_shared = false;
                    LOG_INF("%s: qwen4exp MTP reusing target embeddings with distinct draft KV/indexer memory\n", __func__);
                } else if (own_kv_env && own_kv_env[0] != '0') {
                    GGML_ASSERT(false && "SANDRUNE_MTP_OWN_KV requested but draft/target KV memories are not distinct");
                }
            }
        }
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        {
            const int32_t cap_dft = (int32_t) llama_n_ctx(ctx_dft);
            const int32_t cap_tgt = (int32_t) llama_n_ctx(ctx_tgt);
            if (cap_dft < cap_tgt) {
                if (!is_mem_shared && n_seq == 1 &&
                        llama_memory_can_trim_window(llama_get_memory(ctx_dft)) &&
                        n_batch_tgt > 0 && (n_batch_tgt % 4) == 0 &&
                        n_batch_tgt + this->n_max < cap_dft) {
                    compact_window_cap = cap_dft;
                } else {
                    LOG_WRN("%s: compact MTP draft window (%d < target %d) does not satisfy trim invariants (shared=%d, n_seq=%u, n_batch=%d, n_max=%d); trimming disabled\n",
                            __func__, cap_dft, cap_tgt, (int) is_mem_shared, n_seq, n_batch_tgt, this->n_max);
                }
            }
        }

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");
    }

    static int get_mtp_cells_env() {
        const char * window = std::getenv("SANDRUNE_MTP_CELLS");
        if (!window || !window[0]) {
            window = std::getenv("FABLE_MTP_CELLS");
        }
        if (!window || !window[0]) {
            return 0;
        }
        char * end = nullptr;
        long val = std::strtol(window, &end, 10);
        if (!end || *end != '\0' || val < 4096 || val > (1L << 24)) {
            return -1;
        }
        return (int) val;
    }

    // Keep absolute positions. Drop aligned prefix groups only from the draft KV/indexer.
    // Reserve one target batch and the MTP proposal; never move or rotate target K/V.
    void trim_window(llama_context * ctx, llama_pos start, int count) {
        if (compact_window_cap <= 0) {
            return;
        }
        const int cap = (int) llama_n_ctx(ctx);
        if (cap >= (int) llama_n_ctx(params.ctx_tgt)) {
            return;
        }
        GGML_ASSERT(cap == compact_window_cap && !is_mem_shared && n_seq == 1);
        llama_pos cut = 0;
        const bool ok = llama_memory_trim_window(
                llama_get_memory(ctx), 0, start, count, cap, n_batch_tgt, this->n_max, &cut);
        GGML_ASSERT(ok && "MTP trim_window invariant failed");
        if (cut > 0) {
            SPC_TRC("MTP trim_window cap=%d abs=%d tokens=%d cut=%d\n", cap, start, count, cut);
        }
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            trim_window(ctx_dft, batch_in.tokens[0].pos[0], n_tokens);
            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);
        std::vector<common_speculative_confidence_tracker> conf(
                n_seq, common_speculative_confidence_tracker(params.p_min, params.p_cum_min));

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect high-confidence draft tokens (per-token p_min and optional cumulative p_cum_min)
                if (!conf[seq_id].step(cur_p->data[0].p)) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
            if (adaptive) {
                adaptive_clip(seq_id, *dp.result, params.size_m, 1, dp.n_max);
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (adaptive && !is_other) {
            adaptive_push(seq_id, n_accepted);
        }
    }
};

// bounded longest-suffix retrieval self-speculation (SP-04): complements ngram-simple/ngram-mod
// for code-rewrite and agent-edit workloads by drafting the tokens that last followed the
// longest suffix of the recent history. Stateless and allocation-bounded (window <= max_history).
struct common_speculative_impl_ngram_suffix : public common_speculative_impl {
    common_params_speculative_ngram_suffix params;
    std::vector<llama_tokens> scratch;

    common_speculative_impl_ngram_suffix(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX, n_seq, params.ngram_suffix.n_draft)
        , params(params.ngram_suffix)
        , scratch(n_seq)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-suffix'\n");
        SPC_TRC("- max_history=%d, max_match=%d, min_match=%d, n_draft=%d\n",
                this->params.max_history, this->params.max_match,
                this->params.min_match, this->params.n_draft);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        common_speculative_suffix_config cfg;
        cfg.max_history = params.max_history;
        cfg.max_match   = params.max_match;
        cfg.min_match   = params.min_match;
        cfg.n_draft     = params.n_draft;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || dp.prompt == nullptr) {
                continue;
            }

            // build a bounded context: the most recent max_history tokens plus the just-sampled one
            const llama_tokens & prompt = *dp.prompt;
            const size_t window = params.max_history > 0 ? (size_t) params.max_history : (size_t) 0;
            const size_t keep   = prompt.size() > window ? window : prompt.size();

            llama_tokens & context = scratch[seq_id];
            context.clear();
            context.reserve(keep + 1);
            context.insert(context.end(), prompt.end() - (std::ptrdiff_t) keep, prompt.end());
            context.push_back(dp.id_last);

            *dp.result = common_speculative_suffix_draft(context, cfg);
            if (adaptive) {
                adaptive_clip(seq_id, *dp.result, params.n_draft, 1, dp.n_max);
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (adaptive && !is_other) {
            adaptive_push(seq_id, n_accepted);
        }
    }
};

// Prompt-only copy proposals. A cursor can only advance on target-accepted tokens.
class ngram_source_cursor {
public:
    enum class anchor { none, local, global };

    void begin(const llama_tokens & prompt) {
        reset();
        if (prompt.size() < min_source_tokens || prompt.size() > max_source_tokens) {
            return;
        }
        source = prompt;
        size_t buckets = 32;
        while (buckets < source.size() && buckets < max_bucket_count) {
            buckets *= 2;
        }
        heads.assign(buckets, missing);
        next.assign(source.size(), missing);
        for (size_t last = initial_anchor - 1; last + 1 < source.size(); ++last) {
            const size_t bucket = hash_source(last) & (heads.size() - 1);
            next[last] = heads[bucket];
            heads[bucket] = static_cast<uint32_t>(last);
        }
    }

    void reset() {
        source.clear();
        heads.clear();
        next.clear();
        break_run();
        confirmed_pos = missing;
        confirmed_history = 0;
        last_history_size = 0;
    }

    void discard_pending() {
        proposed_pos = missing;
        proposed_history = 0;
        proposed_count = 0;
    }

    void break_run() {
        ramp_width = 4;
        full_probes = 0;
        discard_pending();
    }

    void accept(size_t count) {
        ramp_width = proposed_pos != missing && count == proposed_count
                   ? std::min<size_t>(256, 2 * count) : 4;
        if (proposed_pos == missing || count != proposed_count) {
            full_probes = 0;
        } else if (count >= probe_size) {
            full_probes = 2;
        } else {
            full_probes = std::min(2u, full_probes + 1);
        }
        if (proposed_pos != missing && count > 0 && count <= proposed_count) {
            confirmed_pos = proposed_pos + 1 + count;
            confirmed_history = proposed_history + 1 + count;
        }
        discard_pending();
    }

    anchor draft(const llama_tokens & history, llama_token sampled, size_t key_size, size_t max_count,
                 llama_tokens & result) {
        if (proposed_pos != missing) {
            break_run();
        }
        if (source.empty() || max_count < 2) {
            return anchor::none;
        }
        if (history.size() < last_history_size || !same_prompt(history)) {
            reset();
            return anchor::none;
        }
        last_history_size = history.size();

        const size_t generated = history.size() - source.size() + 1;
        const size_t suffix = std::min(generated, max_suffix);
        const size_t minimum = std::max(key_size, initial_anchor);
        if (suffix < minimum) {
            return anchor::none;
        }

        const size_t predicted = prediction(history.size());
        choice best;
        if (predicted != missing && predicted + local_radius >= local_anchor - 1) {
            const size_t start = std::max(local_anchor - 1, predicted > local_radius ? predicted - local_radius : 0);
            const size_t end = std::min(source.size() - 2, predicted + local_radius);
            for (size_t pos = start; pos <= end; ++pos) {
                consider(best, history, sampled, pos, suffix, local_anchor, max_count, predicted);
            }
            if (offer(best, history.size(), max_count, result)) {
                return anchor::local;
            }
        }

        best = {};
        const size_t bucket = hash_generated(history, sampled) & (heads.size() - 1);
        uint32_t pos = heads[bucket];
        size_t checked = 0;
        for (; pos != missing && checked < max_candidates; pos = next[pos], ++checked) {
            consider(best, history, sampled, pos, suffix, minimum, max_count, predicted);
        }
        if (pos == missing && offer(best, history.size(), max_count, result)) {
            return anchor::global;
        }
        return anchor::none;
    }

private:
    static constexpr uint32_t missing = UINT32_MAX;
    static constexpr size_t initial_anchor = 6;
    static constexpr size_t probe_size = 8;
    static constexpr size_t local_anchor = initial_anchor;
    static constexpr size_t local_radius = 32;
    static constexpr size_t prediction_horizon = 64;
    static constexpr size_t max_suffix = 48;
    static constexpr size_t max_candidates = 64;
    static constexpr size_t min_source_tokens = 256;
    static constexpr size_t max_source_tokens = 1u << 20;
    static constexpr size_t max_bucket_count = 1u << 18;

    struct choice {
        size_t pos = missing;
        size_t suffix = 0;
        size_t distance = missing;
        bool ambiguous = false;
    };

    llama_tokens source;
    std::vector<uint32_t> heads;
    std::vector<uint32_t> next;
    size_t confirmed_pos = missing;
    size_t confirmed_history = 0;
    size_t last_history_size = 0;
    size_t proposed_pos = missing;
    size_t proposed_history = 0;
    size_t proposed_count = 0;
    unsigned full_probes = 0;
    size_t ramp_width = 4;
    const bool ramp = std::getenv("SANDRUNE_NGRAM_RAMP4") != nullptr || std::getenv("FABLE_NGRAM_RAMP4") != nullptr;

    static uint64_t mix(uint64_t hash, llama_token token) {
        return (hash ^ static_cast<uint32_t>(token)) * UINT64_C(1099511628211);
    }

    uint64_t hash_source(size_t last) const {
        uint64_t hash = UINT64_C(14695981039346656037);
        for (size_t pos = last + 1 - initial_anchor; pos <= last; ++pos) {
            hash = mix(hash, source[pos]);
        }
        return hash;
    }

    static uint64_t hash_generated(const llama_tokens & history, llama_token sampled) {
        uint64_t hash = UINT64_C(14695981039346656037);
        for (size_t pos = history.size() + 1 - initial_anchor; pos < history.size(); ++pos) {
            hash = mix(hash, history[pos]);
        }
        return mix(hash, sampled);
    }

    bool same_prompt(const llama_tokens & history) const {
        if (history.size() < source.size()) {
            return false;
        }
        const size_t witness = std::min<size_t>(8, source.size());
        return std::equal(source.begin(), source.begin() + witness, history.begin()) &&
               std::equal(source.end() - witness, source.end(), history.begin() + source.size() - witness);
    }

    size_t prediction(size_t history_size) const {
        if (confirmed_pos == missing || history_size < confirmed_history) {
            return missing;
        }
        const size_t drift = history_size - confirmed_history;
        return drift <= prediction_horizon ? confirmed_pos + drift : missing;
    }

    size_t bounded_count(size_t pos, size_t cap) const {
        return std::min(cap, source.size() - 1 - pos);
    }

    void consider(choice & best, const llama_tokens & history, llama_token sampled,
                  size_t pos, size_t max_match, size_t minimum, size_t max_count, size_t predicted) const {
        if (source[pos] != sampled || bounded_count(pos, max_count) < 2) {
            return;
        }
        size_t count = 1;
        while (count < max_match && pos >= count && source[pos - count] == history[history.size() - count]) {
            ++count;
        }
        if (count < minimum) {
            return;
        }
        const size_t distance = predicted == missing ? 0 : (pos < predicted ? predicted - pos : pos - predicted);
        if (count > best.suffix || (count == best.suffix && distance < best.distance)) {
            best = {pos, count, distance, false};
        } else if (count == best.suffix && distance == best.distance) {
            const size_t count_a = bounded_count(pos, max_count);
            const size_t count_b = bounded_count(best.pos, max_count);
            best.ambiguous |= count_a != count_b || !std::equal(source.begin() + pos + 1,
                    source.begin() + pos + 1 + count_a, source.begin() + best.pos + 1);
        }
    }

    bool offer(const choice & best, size_t history_size, size_t max_count, llama_tokens & result) {
        if (best.pos == missing || best.ambiguous) {
            return false;
        }
        if (history_size != confirmed_history || best.pos != confirmed_pos) {
            full_probes = 0;
            ramp_width = 4;
        }
        if (ramp) {
            max_count = std::min(max_count, ramp_width);
        } else if (full_probes < 2) {
            max_count = std::min(max_count, probe_size);
        }
        const auto start = source.begin() + best.pos + 1;
        const auto end = start + bounded_count(best.pos, max_count);
        const auto boundary = std::find_if(start, end, [](llama_token token) { return token < 0; });
        if (boundary - start < 2) {
            return false;
        }
        result.assign(start, boundary);
        proposed_pos = best.pos;
        proposed_history = history_size;
        proposed_count = result.size();
        return true;
    }
};

struct common_speculative_impl_source_cursor final : common_speculative_impl {
    std::vector<ngram_source_cursor> cursors;
    const size_t key_size;
    const bool trace;

    common_speculative_impl_source_cursor(const common_params_speculative_ngram_map & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, n_seq, params.size_m),
          cursors(n_seq), key_size(params.size_n), trace(std::getenv("LLAMA_NGRAM_CURSOR_TRACE") != nullptr) {
        LOG_INF("confirmed source cursor -> ngram-mod: probe=8 anchor=%zu cap=%d min_prompt=256\n", key_size, n_max);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        cursors.at(seq_id).begin(prompt);
    }

    bool process(const common_batch &) override { return true; }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (size_t i = 0; i < dparams.size(); ++i) {
            auto & dp = dparams[i];
            if (!dp.drafting) {
                continue;
            }
            const auto cap = dp.n_max > 0 ? std::min(n_max, dp.n_max) : n_max;
            const auto match = cursors[i].draft(*dp.prompt, dp.id_last, key_size, cap, *dp.result);
            if (trace && match != ngram_source_cursor::anchor::none) {
                LOG_INF("source cursor hit slot=%zu kind=%s history=%zu proposed=%zu\n", i,
                        match == ngram_source_cursor::anchor::local ? "local" : "global",
                        dp.prompt->size(), dp.result->size());
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t count, bool is_other) override {
        auto & cursor = cursors.at(seq_id);
        if (is_other) {
            cursor.break_run();
        } else {
            cursor.accept(count);
        }
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> &) override {
        cursors.at(seq_id).reset();
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
            if (adaptive) {
                adaptive_clip(seq_id, *dp.result, n_max, 1, dp.n_max);
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        if (adaptive) {
            adaptive_push(seq_id, n_accepted);
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams,
            int32_t n_max_round) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + n_max_round);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < n_max_round; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // SP-01: the per-round cap comes from the rolling controller when adaptive
            const int32_t n_max_round = adaptive ? adaptive_n_max(seq_id, params.n_max, std::max(1, params.n_min)) : params.n_max;

            draft_one(seq_id, dp, n_max_round);

            if (adaptive) {
                adaptive_n_offered[seq_id] = (int32_t) dp.result->size();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        if (adaptive) {
            adaptive_push(seq_id, n_accepted);
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;
    bool live_share_enabled = true;
    size_t pending_persist_tokens = 0;
    static constexpr size_t k_persist_token_stride = 256;

    // SP-05: single shared static + dynamic n-gram pool across all n_seq slots
    // instead of duplicating O(n_seq) copies per slot.
    common_ngram_cache shared_ngram_cache_dynamic;
    common_ngram_cache shared_ngram_cache_static;

    // Lazy background persistence worker so checkpoint saves never stall begin().
    std::mutex              persist_mu;
    std::condition_variable persist_cv;
    std::thread             persist_thread;
    common_ngram_cache      persist_snapshot;
    bool                    persist_pending = false;
    bool                    persist_busy    = false;
    bool                    persist_stop    = false;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;

        // Reusable O(1) sliding tail buffer for draft_one().
        llama_tokens tail_tokens;
    };

    std::vector<seq_info> sinfos;

    void persist_worker() {
        for (;;) {
            common_ngram_cache local_snapshot;
            {
                std::unique_lock<std::mutex> lock(persist_mu);
                persist_cv.wait(lock, [this]() {
                    return persist_pending || persist_stop;
                });
                if (persist_stop) {
                    // Destructor performs the final authoritative save after joining;
                    // discard any intermediate snapshot and exit promptly.
                    persist_snapshot.clear();
                    persist_pending = false;
                    persist_busy    = false;
                    break;
                }
                local_snapshot = std::move(persist_snapshot);
                persist_snapshot.clear();
                persist_pending = false;
            }

            try {
                common_ngram_cache_save(local_snapshot, params.lookup_cache_dynamic);
            } catch (...) {
                // Never allow exceptions to escape the background saver thread.
                SPC_WRN("failed to save dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
            }

            {
                std::lock_guard<std::mutex> lock(persist_mu);
                persist_busy = false;
            }
        }
    }

    static bool is_live_share_disabled() {
        const char * raw = std::getenv("SANDRUNE_DISABLE_NGRAM_LIVE_SHARE");
        if (raw == nullptr || raw[0] == '\0') {
            return false;
        }
        return !(raw[0] == '0' && raw[1] == '\0');
    }

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
        , live_share_enabled(!is_live_share_disabled())
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s, live_share=%d\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str(),
                live_share_enabled ? 1 : 0);

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                if (live_share_enabled) {
                    shared_ngram_cache_static = std::move(ngram_cache_static);
                } else {
                    for (auto & sinfo : sinfos) {
                        sinfo.ngram_cache_static = ngram_cache_static;
                    }
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                if (live_share_enabled) {
                    shared_ngram_cache_dynamic = std::move(ngram_cache_dynamic);
                } else {
                    for (auto & sinfo : sinfos) {
                        sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                    }
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on checkpoint or destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else if (live_share_enabled) {
                    SPC_WRN("corrupt or unreadable dynamic lookup cache: %s, resetting to empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        {
            std::lock_guard<std::mutex> lock(persist_mu);
            persist_stop = true;
        }
        persist_cv.notify_all();
        if (persist_thread.joinable()) {
            persist_thread.join();
        }

        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        if (live_share_enabled) {
            for (auto & sinfo : sinfos) {
                if (!sinfo.ngram_cache_context.empty()) {
                    common_ngram_cache_merge(shared_ngram_cache_dynamic, sinfo.ngram_cache_context);
                }
            }
            SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
            common_ngram_cache_save(shared_ngram_cache_dynamic, params.lookup_cache_dynamic);
        } else {
            auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
            for (size_t i = 0; i < sinfos.size(); ++i) {
                if (i > 0 && !sinfos[i].ngram_cache_dynamic.empty()) {
                    common_ngram_cache_merge(dynamic_cache, sinfos[i].ngram_cache_dynamic);
                }
                if (!sinfos[i].ngram_cache_context.empty()) {
                    common_ngram_cache_merge(dynamic_cache, sinfos[i].ngram_cache_context);
                }
            }
            SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
            common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];
        if (live_share_enabled) {
            // SP-05: fold completed session context n-grams and the new request's prompt
            // into the shared cross-slot dynamic pool at request boundaries (zero extra
            // hash-map or disk I/O work inside the token-decode hot path).
            if (!sinfo.ngram_cache_context.empty()) {
                common_ngram_cache_merge(shared_ngram_cache_dynamic, sinfo.ngram_cache_context);
                sinfo.ngram_cache_context.clear();
            }
            if (!prompt.empty()) {
                llama_tokens prompt_copy = prompt;
                common_ngram_cache_update(
                        shared_ngram_cache_dynamic,
                        LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                        prompt_copy, static_cast<int>(prompt_copy.size()), false);
                pending_persist_tokens += prompt_copy.size();
            }
            // Mark prompt tokens already indexed so draft_one() only inserts newly
            // generated tokens into ngram_cache_context and never double-counts prompt.
            sinfo.cache_size = prompt.size();

            if (!params.lookup_cache_dynamic.empty() && pending_persist_tokens >= k_persist_token_stride) {
                bool start_thread = false;
                bool queued       = false;
                {
                    std::lock_guard<std::mutex> lock(persist_mu);
                    if (!persist_busy && !persist_stop) {
                        persist_snapshot       = shared_ngram_cache_dynamic;
                        persist_pending        = true;
                        persist_busy           = true;
                        pending_persist_tokens = 0;
                        start_thread           = !persist_thread.joinable();
                        queued                 = true;
                    }
                }
                if (start_thread) {
                    try {
                        persist_thread = std::thread(&common_speculative_impl_ngram_cache::persist_worker, this);
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(persist_mu);
                        persist_snapshot.clear();
                        persist_pending = false;
                        persist_busy    = false;
                        queued          = false;
                    }
                }
                if (queued) {
                    persist_cv.notify_one();
                }
            }
        } else {
            if (!sinfo.ngram_cache_context.empty()) {
                common_ngram_cache_merge(sinfo.ngram_cache_dynamic, sinfo.ngram_cache_context);
            }
            sinfo.ngram_cache_context.clear();
            sinfo.cache_size = 0;
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;
        const size_t total_len = prompt.size() + 1;

        if (sinfo.cache_size > total_len) {
            // Context shift or truncation shrank the logical sequence.
            sinfo.cache_size = 0;
        }
        const size_t nnew = total_len - sinfo.cache_size;

        // Keep only the trailing window needed for n-gram updates and drafting
        // (at most nnew + LLAMA_NGRAM_MAX prefix tokens from prompt plus id_last),
        // turning per-step O(T) copies into O(1) during normal decode.
        const size_t need_prefix = std::min(prompt.size(), nnew + static_cast<size_t>(LLAMA_NGRAM_MAX));
        const size_t prefix_off  = prompt.size() - need_prefix;

        sinfo.tail_tokens.clear();
        sinfo.tail_tokens.reserve(need_prefix + 1);
        sinfo.tail_tokens.insert(
                sinfo.tail_tokens.end(),
                prompt.begin() + static_cast<std::ptrdiff_t>(prefix_off),
                prompt.end());
        sinfo.tail_tokens.push_back(dparams.id_last);

        if (nnew > 0) {
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    sinfo.tail_tokens, static_cast<int>(nnew), false);
            if (live_share_enabled) {
                pending_persist_tokens += nnew;
            }
            sinfo.cache_size = total_len;
        }

        result.push_back(dparams.id_last);

        common_ngram_cache & dyn_ref = live_share_enabled ? shared_ngram_cache_dynamic : sinfo.ngram_cache_dynamic;
        common_ngram_cache & stc_ref = live_share_enabled ? shared_ngram_cache_static  : sinfo.ngram_cache_static;

        common_ngram_cache_draft(
                sinfo.tail_tokens, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                dyn_ref,
                stc_ref);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
            if (adaptive) {
                adaptive_clip(seq_id, *dp.result, n_draft, 1, dp.n_max);
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (adaptive && !is_other) {
            adaptive_push(seq_id, n_accepted);
        }
    }
};

static bool common_speculative_parse_loop_draft_k(
        const char * raw,
        uint32_t & out,
        std::string & err) {
    out = 1;
    if (raw == nullptr || raw[0] == '\0') {
        return true;
    }
    for (const char * p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            err = std::string("invalid value for SANDRUNE_LOOP_DRAFT_K: expected integer in [1, 31], got '") + raw + "'";
            return false;
        }
    }
    char * endp = nullptr;
    errno = 0;
    const unsigned long val = std::strtoul(raw, &endp, 10);
    if (endp == raw || *endp != '\0' || errno != 0 || val < 1ul || val > 31ul) {
        err = std::string("invalid value for SANDRUNE_LOOP_DRAFT_K: expected integer in [1, 31], got '") + raw + "'";
        return false;
    }
    out = static_cast<uint32_t>(val);
    return true;
}

// Dory 2.0 self-speculative loop_draft (SP-02): drafts k_draft < k_verify using the
// target model's weights and shares device Input-Block I outputs with ctx_tgt.
static void loop_draft_full_vocab_top1(
        struct llama_context * ctx, int32_t idx, llama_token & out_id, float & out_p) {
    const float * logits = llama_get_logits_ith(ctx, idx);
    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int32_t n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
    if (!logits || n_vocab <= 0) {
        out_id = 0;
        out_p = 0.0f;
        return;
    }
    int32_t best_id = 0;
    float max_logit = -INFINITY;
    for (int32_t k = 0; k < n_vocab; ++k) {
        const float v = logits[k];
        if (v > max_logit) {
            max_logit = v;
            best_id = k;
        }
    }
    double sum_exp = 0.0;
    if (std::isfinite(max_logit)) {
        for (int32_t k = 0; k < n_vocab; ++k) {
            const float v = logits[k];
            if (v > -INFINITY) {
                sum_exp += std::exp((double) (v - max_logit));
            }
        }
    }
    out_id = best_id;
    out_p = (sum_exp > 0.0 && std::isfinite(sum_exp)) ? (float) (1.0 / sum_exp) : 0.0f;
}

struct common_speculative_impl_draft_loop : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;
    std::vector<common_sampler_ptr> smpls;
    std::vector<common_params_sampling> smpls_cfg;
    std::vector<self_spec_loop_controller> ctls;
    std::vector<std::vector<int32_t>> last_draft_tokens;
    uint32_t n_in = 0;
    uint32_t n_rec = 0;
    uint32_t n_out = 0;
    uint32_t k_draft = 1;
    uint32_t k_verify = 1;
    bool last_loop_kv = false;

    common_speculative_impl_draft_loop(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_LOOP, n_seq,
                std::max<int32_t>(1, params.draft.n_max > 0 ? params.draft.n_max : 3))
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "loop-draft requires ctx_tgt and ctx_dft");

        const bool is_d2 = llama_model_dory2_params(
                llama_get_model(ctx_tgt), &n_in, &n_rec, &n_out, &k_verify, &last_loop_kv);
        GGML_ASSERT(is_d2 && k_verify >= 2 && "loop-draft requires a Dory 2.0 model with n_loops >= 2");

        std::string k_err;
        if (!common_speculative_parse_loop_draft_k(std::getenv("SANDRUNE_LOOP_DRAFT_K"), k_draft, k_err)) {
            throw std::runtime_error(k_err);
        }
        if (k_draft >= k_verify) {
            throw std::runtime_error("SANDRUNE_LOOP_DRAFT_K must be strictly less than model n_loops");
        }
        this->params.n_max = std::min<int32_t>(this->n_max, self_spec_loop_config::k_max_draft_len);
        this->n_max = this->params.n_max;

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);
            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        ctls.resize(n_seq);
        last_draft_tokens.resize(n_seq);
        for (auto & ctl : ctls) {
            self_spec_loop_config lcfg;
            lcfg.input_layers     = static_cast<int32_t>(n_in);
            lcfg.recurrent_layers = static_cast<int32_t>(n_rec);
            lcfg.output_layers    = static_cast<int32_t>(n_out);
            lcfg.k_draft          = static_cast<int32_t>(k_draft);
            lcfg.k_verify         = static_cast<int32_t>(k_verify);
            lcfg.draft_len        = this->n_max;
            lcfg.min_draft_len    = 1;
            lcfg.max_draft_len    = this->n_max;
            lcfg.kv_mode          = last_loop_kv ? self_spec_loop_kv_mode::LAST_LOOP : self_spec_loop_kv_mode::PER_LOOP;
            const self_spec_status st = ctl.init(lcfg);
            GGML_ASSERT(st == self_spec_status::OK);
        }

        SPC_INF("loop-draft enabled (k_draft=%u, k_verify=%u, n_max=%d, last_loop_kv=%d)\n",
                k_draft, k_verify, this->n_max, last_loop_kv ? 1 : 0);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        common_sampler_reset(smpls[seq_id].get());
        last_draft_tokens[seq_id].clear();
        (void) ctls[seq_id].reset(0);
        llama_dory2_loop_draft_reset(params.ctx_dft);
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;
        llama_dory2_loop_draft_reset(ctx_dft);
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = (k == n_tokens - 1);
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                batch.add_embd(t.embd, t.pos.data(), t.seq_id, output);
            }
        }
        if (batch.size() == 0) {
            return true;
        }
        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("loop-draft process decode failed, ret = %d\n", ret);
            return false;
        }
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_dft = params.ctx_dft;
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq, false);
        std::vector<int32_t> planned_n(n_seq, 0);
        std::vector<common_speculative_confidence_tracker> conf(
                n_seq, common_speculative_confidence_tracker(params.p_min, params.p_cum_min));

        llama_seq_id sole_seq = -1;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            n_drafting++;
            sole_seq = seq_id;
            drafting[seq_id] = true;
            last_draft_tokens[seq_id].clear();
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            } else {
                common_sampler_reset(smpls[seq_id].get());
            }
            const int32_t cap = std::min<int32_t>(
                    dp.n_max > 0 ? dp.n_max : this->n_max,
                    std::min<int32_t>(this->n_max, self_spec_loop_config::k_max_draft_len));
            planned_n[seq_id] = std::max<int32_t>(1, cap);
            auto & ctl = ctls[seq_id];
            if (ctl.is_draft_pending()) {
                (void) ctl.abort_draft();
            }
            if (ctl.committed_pos() != (int64_t) dp.pos0) {
                (void) ctl.reset((int64_t) dp.pos0);
            }
            (void) ctl.plan_draft_step(planned_n[seq_id]);
        }

        if (n_drafting == 0) {
            return;
        }
        const bool share_ok = (n_drafting == 1 && sole_seq >= 0 &&
                llama_dory2_loop_draft_begin(ctx_dft, sole_seq, dparams[sole_seq].pos0));

        batch.clear();
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!drafting[seq_id]) {
                continue;
            }
            const auto & dp = dparams[seq_id];
            if (share_ok) {
                llama_dory2_loop_draft_set_step(ctx_dft, 0, dp.id_last, dp.pos0);
            }
            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("loop-draft anchor decode returned %d\n", ret);
            if (share_ok) {
                llama_dory2_loop_draft_reset(ctx_dft);
            }
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (drafting[seq_id]) {
                    (void) ctls[seq_id].abort_draft();
                }
            }
            return;
        }

        int i = 0;
        while (n_drafting > 0) {
            int i_batch = 0;
            batch.clear();
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }
                auto & dp = dparams[seq_id];
                llama_token top1_id = 0;
                float top1_p = 0.0f;
                loop_draft_full_vocab_top1(ctx_dft, i_batch, top1_id, top1_p);
                llama_token id = top1_id;
                const llama_token_data_array * cur_p = nullptr;
                auto * smpl = smpls[seq_id].get();
                if (dp.result_q) {
                    id = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                    cur_p = common_sampler_get_candidates(smpl, true);
                }
                ++i_batch;
                if (!conf[seq_id].step(top1_p)) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }
                if (dp.result_q) {
                    common_sampler_accept(smpl, id, true);
                }
                dp.result->push_back(id);
                last_draft_tokens[seq_id].push_back(static_cast<int32_t>(id));
                if (dp.result_q && cur_p) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }
                if ((int32_t) dp.result->size() >= planned_n[seq_id]) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }
                if (share_ok) {
                    llama_dory2_loop_draft_set_step(ctx_dft, i + 1, id, dp.pos0 + i + 1);
                }
                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }
            if (batch.size() == 0) {
                break;
            }
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("loop-draft step %d decode returned %d\n", i, ret);
                if (share_ok) {
                    llama_dory2_loop_draft_reset(ctx_dft);
                }
                break;
            }
            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            if (dp.result->size() < (size_t) params.n_min || dp.result->empty()) {
                dp.result->clear();
                last_draft_tokens[seq_id].clear();
                (void) ctls[seq_id].abort_draft();
                if (share_ok && seq_id == sole_seq) {
                    llama_dory2_loop_draft_reset(ctx_dft);
                }
                continue;
            }
            const int32_t d_actual = static_cast<int32_t>(dp.result->size());
            if (d_actual != planned_n[seq_id]) {
                (void) ctls[seq_id].abort_draft();
                (void) ctls[seq_id].plan_draft_step(d_actual);
            }
            if (share_ok && seq_id == sole_seq) {
                (void) llama_dory2_loop_draft_finalize(
                        ctx_dft, dp.result->back(), dp.pos0 + d_actual, seq_id);
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other || seq_id < 0 || static_cast<size_t>(seq_id) >= ctls.size()) {
            return;
        }
        auto & ctl = ctls[seq_id];
        auto & drafted = last_draft_tokens[seq_id];
        if (!ctl.is_draft_pending() || drafted.empty()) {
            return;
        }
        const size_t d = drafted.size();
        const size_t m = std::min<size_t>(n_accepted, d);
        std::vector<int32_t> target(d + 1, 0);
        for (size_t i = 0; i < m; ++i) {
            target[i] = drafted[i];
        }
        if (m < d) {
            target[m] = drafted[m] == 0 ? 1 : drafted[m] - 1;
        }
        const auto vplan = ctl.plan_verify_and_rollback(drafted, target);
        if (vplan.status == self_spec_status::OK) {
            (void) ctl.commit_verify(vplan);
        } else {
            (void) ctl.abort_draft();
        }
        drafted.clear();
    }
};

static bool common_speculative_type_is_lookup(common_speculative_type type) {
    static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 15);
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
        case COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX:
            return true;
        default:
            return false;
    }
}

static bool common_speculative_type_is_model(common_speculative_type type) {
    static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 15);
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
        case COMMON_SPECULATIVE_TYPE_DRAFT_LOOP:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            return true;
        default:
            return false;
    }
}

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    // opt-in speculative policy (safe defaults preserve 100% legacy behavior)
    common_speculative_policy_config policy;
    bool has_hybrid_pair = false;

    // opt-in Tier 2-3 standby helper state and counters (all off by default)
    struct tier23_atomic_stats {
        std::atomic<uint64_t> tree_verify_calls{0};
        std::atomic<uint64_t> tree_accepted_tokens{0};
        std::atomic<uint64_t> tree_kv_compactions{0};
        std::atomic<uint64_t> tree_kv_rows_kept{0};
        std::atomic<uint64_t> tree_kv_rows_discarded{0};
        std::atomic<uint64_t> tree_draft_builds{0};
        std::atomic<uint64_t> tree_draft_nodes{0};

        std::atomic<uint64_t> self_spec_draft_plans{0};
        std::atomic<uint64_t> self_spec_commits{0};
        std::atomic<uint64_t> self_spec_skew_rejects{0};

        std::atomic<uint64_t> vocab_shortlist_calls{0};
        std::atomic<uint64_t> vocab_shortlist_hits{0};
        std::atomic<uint64_t> vocab_full_fallbacks{0};

        std::atomic<uint64_t> early_exit_calls{0};
        std::atomic<uint64_t> early_exit_taken{0};
        std::atomic<uint64_t> early_exit_forced_full{0};
        std::atomic<uint64_t> dense_exit_decisions{0};
        std::atomic<uint64_t> dense_exit_accepted{0};

        common_speculative_tier23_stats snapshot() const {
            common_speculative_tier23_stats out;
            out.tree_verify_calls      = tree_verify_calls.load(std::memory_order_acquire);
            out.tree_accepted_tokens   = tree_accepted_tokens.load(std::memory_order_acquire);
            out.tree_kv_compactions    = tree_kv_compactions.load(std::memory_order_acquire);
            out.tree_kv_rows_kept      = tree_kv_rows_kept.load(std::memory_order_acquire);
            out.tree_kv_rows_discarded = tree_kv_rows_discarded.load(std::memory_order_acquire);
            out.tree_draft_builds      = tree_draft_builds.load(std::memory_order_acquire);
            out.tree_draft_nodes       = tree_draft_nodes.load(std::memory_order_acquire);
            out.self_spec_draft_plans  = self_spec_draft_plans.load(std::memory_order_acquire);
            out.self_spec_commits      = self_spec_commits.load(std::memory_order_acquire);
            out.self_spec_skew_rejects = self_spec_skew_rejects.load(std::memory_order_acquire);
            out.vocab_shortlist_calls  = vocab_shortlist_calls.load(std::memory_order_acquire);
            out.vocab_shortlist_hits   = vocab_shortlist_hits.load(std::memory_order_acquire);
            out.vocab_full_fallbacks   = vocab_full_fallbacks.load(std::memory_order_acquire);
            out.early_exit_calls       = early_exit_calls.load(std::memory_order_acquire);
            out.early_exit_taken       = early_exit_taken.load(std::memory_order_acquire);
            out.early_exit_forced_full = early_exit_forced_full.load(std::memory_order_acquire);
            out.dense_exit_decisions   = dense_exit_decisions.load(std::memory_order_acquire);
            out.dense_exit_accepted    = dense_exit_accepted.load(std::memory_order_acquire);
            return out;
        }
    };

    common_speculative_tier23_config             tier23_cfg;
    mutable std::mutex                           tier23_stats_mu;
    tier23_atomic_stats                          tier23_stats;
    bool                                         tier23_tree_enabled = false;
    std::vector<spec_draft_tree>                 draft_trees;
    std::vector<spec_tree_attention_mask>        draft_tree_masks;
    std::vector<uint8_t>                         draft_tree_valid;
    std::unique_ptr<self_spec_controller>        self_spec_ctl;
    std::vector<self_spec_draft_plan>            self_spec_plans;
    std::vector<uint8_t>                         self_spec_plan_valid;
    bool                                         self_spec_loop_pending = false;
    std::unique_ptr<vocab_shortlist_planner>     vocab_planner;
    std::unique_ptr<dense_early_exit_controller> early_exit_ctl;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LOOP:     return "loop-draft";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX:   return "ngram-suffix";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LOOP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX:
                n_max = std::max(n_max, std::max(0, spec->ngram_suffix.n_draft));
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.engram_path.clear(); // the explicit KENG sidecar belongs to the target, not the separate draft
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size      = 0;
    result.moe_cache_host_size = 0;
    result.moe_cache_fit       = false;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    const bool spec_loop = std::find(params.speculative.types.begin(),
                                     params.speculative.types.end(),
                                     COMMON_SPECULATIVE_TYPE_DRAFT_LOOP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);
    const int mtp_cells = common_speculative_impl_draft_mtp::get_mtp_cells_env();

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        // Validate BOTH target and draft architectures, alignment, and proposal headroom before shrinking draft KV window
        if (mtp_cells != 0) {
            char arch_tgt[64] = {};
            char arch_dft[64] = {};
            const int len_tgt = model_tgt ? llama_model_meta_val_str(model_tgt, "general.architecture", arch_tgt, sizeof(arch_tgt)) : -1;
            const int len_dft = llama_model_meta_val_str(model_dft, "general.architecture", arch_dft, sizeof(arch_dft));
            const bool is_qwen4_tgt = len_tgt > 0 && std::string(arch_tgt) == "qwen4exp";
            const bool is_qwen4_dft = len_dft > 0 && std::string(arch_dft) == "qwen4exp";
            const int32_t n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
            const int32_t n_max_req   = std::max(1, params.speculative.draft.n_max);
            const bool aligned_ok     = mtp_cells >= 4096 && (mtp_cells % 256) == 0;
            const bool headroom_ok    = n_batch_tgt > 0 && (n_batch_tgt % 4) == 0 && (int64_t) n_batch_tgt + n_max_req < (int64_t) mtp_cells;
            if (!aligned_ok || !spec_mtp || !is_qwen4_tgt || !is_qwen4_dft || params.n_parallel != 1 ||
                    !headroom_ok || (uint32_t) mtp_cells >= cparams.n_ctx ||
                    !llama_memory_can_trim_window(llama_get_memory(ctx_tgt))) {
                LOG_WRN("%s: ignoring SANDRUNE_MTP_CELLS=%d (requires qwen4exp target+draft standalone MTP, n_parallel=1, multiple of 256 >= 4096, n_batch(%d)%%4==0, n_batch+n_max(%d) < cells < target n_ctx=%u)\n",
                        __func__, mtp_cells, n_batch_tgt, n_batch_tgt + n_max_req, cparams.n_ctx);
            } else {
                cparams.n_ctx = (uint32_t) mtp_cells;
                LOG_INF("%s: compact MTP draft context window enabled: %u cells (target n_ctx=%u)\n",
                        __func__, cparams.n_ctx, llama_n_ctx(ctx_tgt));
            }
        }

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_loop) {
        uint32_t d2_loops = 0;
        if (!llama_model_dory2_params(model_tgt, nullptr, nullptr, nullptr, &d2_loops, nullptr) || d2_loops < 2) {
            LOG_ERR("%s: loop-draft requires a Dory 2.0 target model with n_loops >= 2\n", __func__);
            return;
        }
        uint32_t target_active_loops = params.dory2_loops > 0 ? params.dory2_loops : d2_loops;
        if (params.dory2_loops == 0) {
            if (const char * env_tgt = std::getenv("SANDRUNE_DORY2_LOOPS"); env_tgt != nullptr) {
                if (env_tgt[0] < '0' || env_tgt[0] > '9') {
                    LOG_ERR("%s: invalid SANDRUNE_DORY2_LOOPS='%s' (expected integer in [1, 4])\n", __func__, env_tgt);
                    return;
                }
                char * end = nullptr;
                errno = 0;
                const long v = std::strtol(env_tgt, &end, 10);
                if (errno != 0 || end == env_tgt || *end != '\0' || v < 1 || v > 4) {
                    LOG_ERR("%s: invalid SANDRUNE_DORY2_LOOPS='%s' (expected integer in [1, 4])\n", __func__, env_tgt);
                    return;
                }
                target_active_loops = (uint32_t) v;
            }
        }
        if (target_active_loops > d2_loops || target_active_loops < 2) {
            LOG_ERR("%s: loop-draft requires target active loops in [2, n_loops=%u], got %u\n",
                    __func__, d2_loops, target_active_loops);
            return;
        }
        uint32_t k_draft = 1;
        std::string k_err;
        if (!common_speculative_parse_loop_draft_k(std::getenv("SANDRUNE_LOOP_DRAFT_K"), k_draft, k_err) ||
            k_draft >= target_active_loops) {
            LOG_ERR("%s: invalid SANDRUNE_LOOP_DRAFT_K=%u for target active_loops=%u (n_loops=%u) (%s)\n",
                    __func__, k_draft, target_active_loops, d2_loops, k_err.c_str());
            return;
        }
        cparams.ctx_type           = LLAMA_CONTEXT_TYPE_LOOP_DRAFT;
        cparams.dory2_active_loops = k_draft;
        cparams.ctx_other          = ctx_tgt;
        LOG_INF("%s: creating Dory 2.0 loop-draft context (k_draft=%u, k_verify=%u, n_loops=%u)\n",
                __func__, k_draft, target_active_loops, d2_loops);
        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create loop-draft context\n", __func__);
            return;
        }
        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        if (mtp_cells != 0) {
            LOG_WRN("%s: ignoring SANDRUNE_MTP_CELLS=%d (requires a standalone MTP draft model)\n", __func__, mtp_cells);
        }
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
static bool common_speculative_parse_tier23_flag(
        const char * key,
        const char * val,
        bool & out,
        std::string & err) {
    if (val == nullptr) {
        out = false;
        return true;
    }
    if (val[0] == '0' && val[1] == '\0') {
        out = false;
        return true;
    }
    if (val[0] == '1' && val[1] == '\0') {
        out = true;
        return true;
    }
    err = std::string("invalid value for ") + key + ": expected exact '0' or '1', got '" + val + "'";
    return false;
}

bool common_speculative_load_tier23_config_with_getenv(
        common_speculative_tier23_config & out,
        std::string & err,
        const char * (*getenv_fn)(const char *)) {
    out = common_speculative_tier23_config{};
    err.clear();

    if (getenv_fn == nullptr) {
        return true;
    }

    common_speculative_tier23_config parsed;
    if (!common_speculative_parse_tier23_flag("SANDRUNE_SPEC_TREE", getenv_fn("SANDRUNE_SPEC_TREE"), parsed.spec_tree, err) ||
        !common_speculative_parse_tier23_flag("SANDRUNE_SELF_SPEC", getenv_fn("SANDRUNE_SELF_SPEC"), parsed.self_spec, err) ||
        !common_speculative_parse_tier23_flag("SANDRUNE_LOOP_DRAFT", getenv_fn("SANDRUNE_LOOP_DRAFT"), parsed.loop_draft, err) ||
        !common_speculative_parse_loop_draft_k(getenv_fn("SANDRUNE_LOOP_DRAFT_K"), parsed.loop_draft_k, err) ||
        !common_speculative_parse_tier23_flag("SANDRUNE_VOCAB_SHORTLIST", getenv_fn("SANDRUNE_VOCAB_SHORTLIST"), parsed.vocab_shortlist, err) ||
        !common_speculative_parse_tier23_flag("SANDRUNE_DENSE_EARLY_EXIT", getenv_fn("SANDRUNE_DENSE_EARLY_EXIT"), parsed.dense_early_exit, err)) {
        out = common_speculative_tier23_config{};
        return false;
    }

    out = parsed;
    return true;
}

static const char * common_speculative_default_getenv(const char * key) {
    return std::getenv(key);
}

bool common_speculative_load_tier23_config(
        common_speculative_tier23_config & out,
        std::string & err) {
    return common_speculative_load_tier23_config_with_getenv(
            out, err, common_speculative_default_getenv);
}

static int32_t common_speculative_parse_exit_layer_opt(const char * raw, int32_t n_layers) {
    if (raw == nullptr || n_layers < 2) {
        return 0;
    }
    const char * begin = raw;
    while (*begin != '\0' && std::isspace(static_cast<unsigned char>(*begin))) {
        ++begin;
    }
    const char * end = begin + std::strlen(begin);
    while (end > begin && std::isspace(static_cast<unsigned char>(*(end - 1)))) {
        --end;
    }
    if (begin == end) {
        return 0;
    }
    for (const char * p = begin; p < end; ++p) {
        if (!std::isdigit(static_cast<unsigned char>(*p))) {
            return 0;
        }
    }
    const std::string tok(begin, static_cast<size_t>(end - begin));
    char * endp = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(tok.c_str(), &endp, 10);
    if (endp == tok.c_str() || *endp != '\0' || errno != 0 ||
            parsed < 1 || parsed >= static_cast<long long>(n_layers)) {
        return 0;
    }
    return static_cast<int32_t>(parsed);
}

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    return common_speculative_init_with_getenv(params, n_seq, common_speculative_default_getenv);
}

common_speculative * common_speculative_init_with_getenv(
        common_params_speculative & params,
        uint32_t n_seq,
        const char * (*getenv_fn)(const char *)) {
    common_speculative_tier23_config tier23_cfg;
    std::string tier23_err;
    if (!common_speculative_load_tier23_config_with_getenv(tier23_cfg, tier23_err, getenv_fn)) {
        throw std::runtime_error(tier23_err);
    }

    common_speculative_policy_config policy_base;
    policy_base.p_cum_min           = params.draft.p_cum_min;
    policy_base.hybrid_arbitration  = params.hybrid_arbitration;
    policy_base.hybrid_min_copy_len = params.hybrid_min_copy_len;
    policy_base.hybrid_copy_max_len = params.hybrid_copy_max_len;
    policy_base.max_verify_rows     = params.max_verify_rows;

    const common_speculative_policy_config policy = common_speculative_policy_resolve_env(policy_base);

    common_params_speculative params_eff = params;
    params_eff.draft.p_cum_min           = policy.p_cum_min;
    params_eff.hybrid_arbitration        = policy.hybrid_arbitration;
    params_eff.hybrid_min_copy_len       = policy.hybrid_min_copy_len;
    params_eff.hybrid_copy_max_len       = policy.hybrid_copy_max_len;
    params_eff.max_verify_rows           = policy.max_verify_rows;

    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params_eff.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params_eff);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 15);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LOOP,     params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_LOOP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_loop>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                if (std::find(params.types.begin(), params.types.end(),
                              COMMON_SPECULATIVE_TYPE_NGRAM_MOD) != params.types.end()) {
                    impls.push_back(std::make_unique<common_speculative_impl_source_cursor>(config.params.ngram_map_k, n_seq));
                    break;
                }
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX: {
                impls.push_back(std::make_unique<common_speculative_impl_ngram_suffix>(config.params, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // SP-01: opt-in adaptive confidence-gated draft length for the draft-simple and ngram-* drafters
    if (params_eff.adaptive) {
        int n_adapted = 0;
        for (auto & impl : impls) {
            switch (impl->type) {
                case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
                case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                case COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX:
                    impl->adaptive_init(params_eff.adaptive_window);
                    n_adapted++;
                    SPC_TRC("adaptive draft length enabled for %s (window=%d)\n",
                            common_speculative_type_to_str(impl->type).c_str(), params_eff.adaptive_window);
                    break;
                default:
                    break;
            }
        }
        if (n_adapted == 0) {
            LOG_WRN("%s: --spec-draft-adapt has no effect: no draft-simple or ngram-* drafter is configured\n", __func__);
        }
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX:
                return false;
            default:
                return true;
        }
    });

    if (params_eff.draft.probabilistic && (params_eff.draft.p_min > 0.0f || params_eff.draft.p_cum_min > 0.0f) && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f / p_cum_min %.2f stops sampled drafts early, consider setting them to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params_eff.draft.p_min, (double) params_eff.draft.p_cum_min);
    }

    const bool has_lookup_impl = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        return common_speculative_type_is_lookup(impl->type);
    });
    const bool has_model_impl = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        return common_speculative_type_is_model(impl->type);
    });
    const bool has_hybrid_pair = has_lookup_impl && has_model_impl;

    if (!policy.is_default()) {
        SPC_INF("speculative policy: p_cum_min=%.3f, hybrid=%s (pair=%s, min_copy=%d, copy_max=%d), max_verify_rows=%d\n",
                (double) policy.p_cum_min,
                policy.hybrid_arbitration ? "on" : "off",
                has_hybrid_pair ? "yes" : "no",
                policy.hybrid_min_copy_len,
                policy.hybrid_copy_max_len,
                policy.max_verify_rows);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams             = */ common_speculative_draft_params_vec(n_seq),
        /* .impls               = */ std::move(impls),
        /* .impl_last           = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs         = */ {},
        /* .policy              = */ policy,
        /* .has_hybrid_pair     = */ has_hybrid_pair,
        /* .tier23_cfg          = */ tier23_cfg,
        /* .tier23_stats_mu     = */ {},
        /* .tier23_stats        = */ {},
        /* .tier23_tree_enabled = */ tier23_cfg.spec_tree,
        /* .draft_trees         = */ {},
        /* .draft_tree_masks    = */ {},
        /* .draft_tree_valid       = */ {},
        /* .self_spec_ctl          = */ {},
        /* .self_spec_plans        = */ {},
        /* .self_spec_plan_valid   = */ {},
        /* .self_spec_loop_pending = */ false,
        /* .vocab_planner          = */ {},
        /* .early_exit_ctl         = */ {},
    });

    if (tier23_cfg.spec_tree) {
        result->draft_trees.resize(n_seq);
        result->draft_tree_masks.resize(n_seq);
        result->draft_tree_valid.assign(n_seq, 0);
    }
    if (tier23_cfg.self_spec) {
        result->self_spec_ctl = std::make_unique<self_spec_controller>();
        result->self_spec_plans.resize(n_seq);
        result->self_spec_plan_valid.assign(n_seq, 0);
        if (params_eff.draft.ctx_tgt != nullptr) {
            const llama_model * model_tgt = llama_get_model(params_eff.draft.ctx_tgt);
            const int32_t n_layers_tgt = model_tgt != nullptr ? llama_model_n_layer(model_tgt) : 0;
            if (n_layers_tgt >= 2) {
                const char * exit_raw = getenv_fn != nullptr ? getenv_fn("SANDRUNE_EARLY_EXIT_LAYERS") : nullptr;
                const int32_t parsed_exit = common_speculative_parse_exit_layer_opt(exit_raw, n_layers_tgt);
                self_spec_config ss_cfg;
                ss_cfg.n_layers = n_layers_tgt;
                ss_cfg.exit_layer = parsed_exit > 0 ? parsed_exit : std::max(1, n_layers_tgt / 2);
                const int32_t n_max_hint = common_speculative_n_max(result.get());
                ss_cfg.draft_len = n_max_hint > 0
                    ? std::min(n_max_hint, self_spec_config::k_max_draft_len)
                    : 4;
                ss_cfg.prompt_len = 0;
                (void) result->self_spec_ctl->init(ss_cfg);
            }
        }
    }
    if (tier23_cfg.vocab_shortlist) {
        result->vocab_planner = std::make_unique<vocab_shortlist_planner>();
        const llama_context * ctx_v = params_eff.draft.ctx_dft != nullptr
            ? params_eff.draft.ctx_dft
            : params_eff.draft.ctx_tgt;
        if (ctx_v != nullptr) {
            const llama_model * model_v = llama_get_model(ctx_v);
            const llama_vocab * vocab_v = model_v != nullptr ? llama_model_get_vocab(model_v) : nullptr;
            const int32_t n_vocab_v = vocab_v != nullptr ? llama_vocab_n_tokens(vocab_v) : 0;
            if (n_vocab_v > 0) {
                result->vocab_planner->init(n_vocab_v);
            }
        }
    }
    if (tier23_cfg.dense_early_exit) {
        result->early_exit_ctl = std::make_unique<dense_early_exit_controller>();
        if (params_eff.draft.ctx_tgt != nullptr) {
            const llama_model * model_tgt = llama_get_model(params_eff.draft.ctx_tgt);
            const int32_t n_layers_tgt = model_tgt != nullptr ? llama_model_n_layer(model_tgt) : 0;
            if (n_layers_tgt >= 1) {
                dense_early_exit_config ee_cfg;
                ee_cfg.n_layers = n_layers_tgt;
                ee_cfg.min_exit_layer = n_layers_tgt > 1 ? std::max(1, n_layers_tgt / 2) : 0;
                ee_cfg.has_recurrent_layers = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
                ee_cfg.kv_sync_mode = dense_early_exit_kv_sync_mode::DEFERRED_BATCH_BACKFILL;
                ee_cfg.audit_every_n = 16;
                (void) result->early_exit_ctl->init(ee_cfg);
            }
        }
    }
    if (tier23_cfg.any_enabled()) {
        SPC_INF("tier23 opt-in flags: spec_tree=%d (draft_wiring), vocab_shortlist=%d (draft_wiring), self_spec=%d (draft_wiring), dense_early_exit=%d (draft_wiring)\n",
                tier23_cfg.spec_tree ? 1 : 0,
                tier23_cfg.vocab_shortlist ? 1 : 0,
                tier23_cfg.self_spec ? 1 : 0,
                tier23_cfg.dense_early_exit ? 1 : 0);
    }

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->adaptive_reset(seq_id);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_process_rows(
        common_speculative * spec,
        llama_seq_id seq_id,
        const std::vector<int32_t> & rows,
        const std::vector<llama_pos> & positions) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process_rows(seq_id, rows, positions);
    }

    return result;
}

int32_t common_speculative_swa_bound(const common_speculative * spec) {
    if (spec == nullptr || spec->impls.empty()) {
        return 0;
    }

    int32_t max_bound = 0;
    for (const auto & impl : spec->impls) {
        const int32_t b = impl->get_swa_bound();
        if (b <= 0) {
            return 0;
        }
        max_bound = std::max(max_bound, b);
    }

    return max_bound;
}

static bool common_speculative_record_draft_tree(
        common_speculative *                    spec,
        llama_seq_id                            seq_id,
        const common_speculative_draft_params & dp,
        const llama_tokens &                    draft_tokens) {
    if (spec == nullptr || !spec->tier23_cfg.spec_tree || draft_tokens.empty()) {
        return false;
    }
    if (seq_id < 0 || static_cast<size_t>(seq_id) >= spec->draft_trees.size()) {
        return false;
    }
    if (dp.id_last < 0 || dp.pos0 < 0) {
        return false;
    }

    const size_t n_draft = draft_tokens.size();
    const bool has_q = (dp.result_q != nullptr && !dp.result_q->empty());
    const size_t extra_cap = has_q ? n_draft : 0;
    const size_t max_nodes = std::min<size_t>(128, 1 + n_draft + extra_cap);
    const size_t max_depth = std::max<size_t>(1, n_draft);

    spec_draft_tree tree;
    if (tree.reset(dp.id_last, max_nodes, max_depth) != spec_tree_status::OK) {
        return false;
    }

    int32_t cur_parent = 0;
    for (size_t i = 0; i < n_draft; ++i) {
        const int32_t tok = draft_tokens[i];
        if (tok < 0) {
            return false;
        }
        float primary_prob = 1.0f;
        const std::vector<llama_token_data> * cands =
            (has_q && i < dp.result_q->size()) ? &(*dp.result_q)[i] : nullptr;
        if (cands != nullptr) {
            for (const auto & cand : *cands) {
                if (cand.id == tok && std::isfinite(cand.p) && cand.p >= 0.0f && cand.p <= 1.0f) {
                    primary_prob = cand.p;
                    break;
                }
            }
        }

        int32_t next_parent = -1;
        if (tree.add_child(cur_parent, tok, &next_parent, primary_prob) != spec_tree_status::OK) {
            return false;
        }

        // Attach up to one distinct high-probability alternative sibling when
        // candidate distributions are available from a probabilistic drafter.
        if (cands != nullptr) {
            int32_t best_alt_id = -1;
            float best_alt_prob = -1.0f;
            for (const auto & cand : *cands) {
                if (cand.id >= 0 && cand.id != tok &&
                    std::isfinite(cand.p) && cand.p > 0.0f && cand.p <= 1.0f &&
                    cand.p > best_alt_prob) {
                    best_alt_id = cand.id;
                    best_alt_prob = cand.p;
                }
            }
            if (best_alt_id >= 0) {
                (void) tree.add_child(cur_parent, best_alt_id, nullptr, best_alt_prob);
            }
        }

        cur_parent = next_parent;
    }

    spec_tree_attention_mask mask;
    if (tree.build_tree_attention_mask(static_cast<int64_t>(dp.pos0), mask) != spec_tree_status::OK) {
        return false;
    }
    if (!tree.verify_invariants(&mask, nullptr)) {
        return false;
    }

    const uint64_t n_nodes = static_cast<uint64_t>(tree.size());
    std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
    const size_t idx = static_cast<size_t>(seq_id);
    spec->draft_trees[idx] = std::move(tree);
    spec->draft_tree_masks[idx] = std::move(mask);
    spec->draft_tree_valid[idx] = 1;
    common_speculative_sat_add_u64(spec->tier23_stats.tree_draft_builds, 1);
    common_speculative_sat_add_u64(spec->tier23_stats.tree_draft_nodes, n_nodes);
    return true;
}

static bool common_speculative_record_self_spec_draft(
        common_speculative *                    spec,
        llama_seq_id                            seq_id,
        const common_speculative_draft_params & dp,
        const llama_tokens &                    draft_tokens) {
    if (spec == nullptr || !spec->tier23_cfg.self_spec ||
        spec->self_spec_ctl == nullptr || !spec->self_spec_ctl->is_initialized() ||
        draft_tokens.empty() || dp.pos0 < 0 || seq_id < 0) {
        return false;
    }
    if (static_cast<size_t>(seq_id) >= spec->self_spec_plans.size()) {
        return false;
    }

    if (spec->self_spec_loop_pending && spec->self_spec_ctl->is_draft_pending()) {
        (void) spec->self_spec_ctl->abort_draft();
        spec->self_spec_loop_pending = false;
    }
    if (spec->self_spec_ctl->is_draft_pending()) {
        return false;
    }

    const int64_t base_pos = static_cast<int64_t>(dp.pos0);
    if (spec->self_spec_ctl->committed_pos() != base_pos) {
        if (spec->self_spec_ctl->reset(base_pos) != self_spec_status::OK) {
            return false;
        }
    }

    const int32_t n_draft_raw = static_cast<int32_t>(
            std::min<size_t>(draft_tokens.size(), static_cast<size_t>(self_spec_config::k_max_draft_len)));
    const int32_t n_draft_plan = std::min(n_draft_raw, spec->self_spec_ctl->draft_len());
    if (n_draft_plan < 1) {
        return false;
    }

    const self_spec_draft_plan plan = common_speculative_plan_self_spec(spec, n_draft_plan, nullptr, nullptr);
    if (plan.status != self_spec_status::OK) {
        return false;
    }

    const int32_t n_layers = spec->self_spec_ctl->n_layers();
    const bool plan_valid =
            plan.n_draft == n_draft_plan &&
            plan.draft_layer_begin == 0 &&
            plan.draft_layer_end >= 1 &&
            plan.draft_layer_end == plan.frozen_layer_begin &&
            plan.frozen_layer_end == n_layers &&
            plan.lower_kv_target == plan.base_pos + static_cast<int64_t>(n_draft_plan) &&
            plan.upper_kv_target == plan.base_pos;
    if (!plan_valid) {
        (void) spec->self_spec_ctl->abort_draft();
        std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
        common_speculative_sat_add_u64(spec->tier23_stats.self_spec_skew_rejects, 1);
        return false;
    }

    spec->self_spec_loop_pending = true;
    std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
    const size_t idx = static_cast<size_t>(seq_id);
    spec->self_spec_plans[idx] = plan;
    spec->self_spec_plan_valid[idx] = 1;
    return true;
}

static bool common_speculative_eval_draft_dense_early_exit(
        common_speculative *                    spec,
        const common_speculative_draft_params & dp,
        const llama_tokens &                    draft_tokens) {
    if (spec == nullptr || !spec->tier23_cfg.dense_early_exit ||
        spec->early_exit_ctl == nullptr || !spec->early_exit_ctl->is_initialized() ||
        draft_tokens.empty() || dp.pos0 < 0 || draft_tokens[0] < 0) {
        return false;
    }
    if (dp.result_q == nullptr || dp.result_q->empty() || (*dp.result_q)[0].empty()) {
        return false;
    }

    const auto & cands = (*dp.result_q)[0];
    double sum_p = 0.0;
    int32_t top1_id = -1;
    int32_t top2_id = -1;
    double p_top1 = -1.0;
    double p_top2 = 0.0;

    for (const auto & cand : cands) {
        if (cand.id < 0 || !std::isfinite(cand.p) || cand.p < 0.0f || cand.p > 1.0f) {
            return false;
        }
        const double p = static_cast<double>(cand.p);
        sum_p += p;
        if (top1_id < 0 || p > p_top1) {
            if (top1_id >= 0 && top1_id != cand.id) {
                top2_id = top1_id;
                p_top2 = p_top1;
            }
            top1_id = static_cast<int32_t>(cand.id);
            p_top1 = p;
        } else if (cand.id != top1_id && (top2_id < 0 || p > p_top2)) {
            top2_id = static_cast<int32_t>(cand.id);
            p_top2 = p;
        }
    }

    if (top1_id < 0 || !(sum_p > 0.0) || !std::isfinite(sum_p) || sum_p > 1.0 + 1e-3) {
        return false;
    }
    if (p_top2 > p_top1) {
        p_top2 = p_top1;
    }

    double norm_entropy = 0.0;
    if (cands.size() > 1) {
        double h = 0.0;
        for (const auto & cand : cands) {
            const double q = static_cast<double>(cand.p) / sum_p;
            if (q > 0.0) {
                h -= q * std::log(q);
            }
        }
        const double max_h = std::log(static_cast<double>(cands.size()));
        if (!(max_h > 0.0) || !std::isfinite(h)) {
            return false;
        }
        norm_entropy = std::max(0.0, std::min(1.0, h / max_h));
    }

    const int32_t n_layers = spec->early_exit_ctl->config().n_layers;
    const int32_t layer_idx = spec->early_exit_ctl->effective_min_exit_layer();
    if (layer_idx < 0 || layer_idx >= n_layers) {
        return false;
    }

    dense_early_exit_observation obs;
    obs.layer_index        = layer_idx;
    obs.top1_token_id      = top1_id;
    obs.top2_token_id      = top2_id;
    obs.p_top1             = p_top1;
    obs.p_top2             = (top2_id >= 0) ? p_top2 : 0.0;
    obs.normalized_entropy = norm_entropy;
    obs.has_exit_head_conf = false;
    obs.exit_head_conf     = 0.0;

    if (dense_early_exit_validate_observation(obs, n_layers) != dense_early_exit_status::OK) {
        return false;
    }

    const std::vector<dense_early_exit_observation> obs_vec = { obs };
    common_speculative_dense_early_exit_request req;
    req.pos                   = static_cast<int64_t>(dp.pos0);
    req.is_prefill            = false;
    req.observations          = &obs_vec;
    req.final_token_id        = static_cast<int32_t>(draft_tokens[0]);
    req.final_layer_completed = true;

    const auto res = common_speculative_eval_dense_early_exit(spec, req, nullptr, nullptr);
    return res.ok();
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    int n_drafting_initial = 0;

    for (auto & dp : dparams) {
        GGML_ASSERT(!dp.drafting || dp.result->empty());

        if (dp.drafting) {
            n_drafting_initial++;
        }
    }

    if (n_drafting_initial == 0) {
        return;
    }

    // Mechanism 3: weight-bound verify-row budget allocator (0 = uncapped default)
    const int32_t verify_cap = common_speculative_verify_row_draft_cap(
            spec->policy.max_verify_rows, n_drafting_initial);

    if (verify_cap == 0) {
        SPC_DBG("verify-row budget saturated (max_verify_rows=%d, n_active_seqs=%d), skipping draft\n",
                spec->policy.max_verify_rows, n_drafting_initial);
        for (auto & dp : dparams) {
            dp.drafting = false;
        }
        return;
    }

    std::vector<int32_t> saved_n_max;
    if (verify_cap > 0) {
        saved_n_max.resize(dparams.size());
        int n_remaining = 0;
        for (size_t seq_id = 0; seq_id < dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            saved_n_max[seq_id] = dp.n_max;
            if (!dp.drafting) {
                continue;
            }
            dp.n_max = common_speculative_apply_verify_budget(dp.n_max, verify_cap);
            if (dp.n_max == 0) {
                dp.drafting = false;
            } else {
                n_remaining++;
            }
        }
        if (n_remaining == 0) {
            for (size_t seq_id = 0; seq_id < dparams.size(); ++seq_id) {
                dparams[seq_id].n_max = saved_n_max[seq_id];
            }
            return;
        }
    }

    // Mechanism 2: hybrid lookup + model-drafter arbitration (opt-in, active only when both exist)
    const bool use_hybrid = spec->policy.hybrid_arbitration && spec->has_hybrid_pair;

    std::vector<llama_tokens>              stashed_lookup;
    std::vector<common_speculative_impl *> stashed_lookup_impl;
    const llama_tokens                     empty_tokens;
    if (use_hybrid) {
        stashed_lookup.resize(dparams.size());
        stashed_lookup_impl.assign(dparams.size(), nullptr);
    }

    auto commit_draft = [&](llama_seq_id seq_id, common_speculative_impl * winner, int32_t max_len) {
        auto & dp     = dparams[seq_id];
        auto & result = *dp.result;

        dp.drafting = false;

        if (max_len > 0 && (int32_t) result.size() > max_len) {
            SPC_DBG("truncating draft to %d tokens\n", max_len);
            result.resize(max_len);

            // trim the candidates only if the drafter produced them (n-gram drafters do not)
            if (dp.result_q && !dp.result_q->empty()) {
                dp.result_q->resize(max_len);
            }
        }

        // DFlash2 handles its own lattice (and its explicit opt-out).
        if (dp.grmr && winner->type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) {
            result.resize(common_speculative_grammar_prefix(dp.grmr, result));
            if (dp.result_q && dp.result_q->size() > result.size()) {
                dp.result_q->resize(result.size());
            }
        }

        if (!result.empty()) {
            SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                    common_speculative_type_to_str(winner->type).c_str(),
                    dp.prompt ? dp.prompt->size() : (size_t) 0,
                    winner->n_call_draft, result.size());

            // remember which implementation was used
            spec->impl_last[seq_id] = winner;

            winner->n_gen_drafts++;
            winner->n_gen_tokens += result.size();

            if (spec->tier23_cfg.spec_tree) {
                (void) common_speculative_record_draft_tree(spec, seq_id, dp, result);
            }

            if (spec->tier23_cfg.self_spec) {
                (void) common_speculative_record_self_spec_draft(spec, seq_id, dp, result);
            } else if (winner->type == COMMON_SPECULATIVE_TYPE_DRAFT_LOOP) {
                std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
                common_speculative_sat_add_u64(spec->tier23_stats.self_spec_draft_plans, 1);
            }

            if (spec->tier23_cfg.dense_early_exit) {
                (void) common_speculative_eval_draft_dense_early_exit(spec, dp, result);
            }

            if (spec->tier23_cfg.vocab_shortlist &&
                spec->vocab_planner != nullptr &&
                spec->vocab_planner->valid() &&
                common_speculative_type_is_model(winner->type)) {
                constexpr size_t k_max_shortlist_ctx = 256;
                const int32_t full_vocab = spec->vocab_planner->full_vocab_size();
                std::vector<int32_t> ctx_tokens;
                ctx_tokens.reserve(k_max_shortlist_ctx + result.size());
                if (dp.prompt != nullptr && !dp.prompt->empty()) {
                    const size_t start = dp.prompt->size() > k_max_shortlist_ctx
                        ? dp.prompt->size() - k_max_shortlist_ctx
                        : 0;
                    for (size_t k = start; k < dp.prompt->size(); ++k) {
                        const int32_t tok = (*dp.prompt)[k];
                        if (tok >= 0 && tok < full_vocab) {
                            ctx_tokens.push_back(tok);
                        }
                    }
                }
                if (dp.id_last >= 0 && dp.id_last < full_vocab) {
                    ctx_tokens.push_back(dp.id_last);
                    if (ctx_tokens.size() > k_max_shortlist_ctx) {
                        ctx_tokens.erase(ctx_tokens.begin());
                    }
                }
                for (size_t i = 0; i < result.size(); ++i) {
                    const std::vector<llama_token_data> * cands =
                        (dp.result_q != nullptr && i < dp.result_q->size())
                        ? &(*dp.result_q)[i]
                        : nullptr;
                    (void) common_speculative_draft_check_vocab_shortlist(
                            spec, ctx_tokens, result[i], cands, nullptr);
                    const int32_t drafted_tok = result[i];
                    if (drafted_tok >= 0 && drafted_tok < full_vocab) {
                        ctx_tokens.push_back(drafted_tok);
                        if (ctx_tokens.size() > k_max_shortlist_ctx) {
                            ctx_tokens.erase(ctx_tokens.begin());
                        }
                    }
                }
            }
        }
    };

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        const bool is_lookup = common_speculative_type_is_lookup(impl->type);
        const bool is_model  = common_speculative_type_is_model(impl->type);

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            if (use_hybrid && is_lookup) {
                if (!result.empty()) {
                    if (common_speculative_lookup_preempts_model(result.size(), spec->policy.hybrid_min_copy_len)) {
                        const auto decision = common_speculative_arbitrate_hybrid(
                                result,
                                empty_tokens,
                                spec->policy.hybrid_min_copy_len,
                                spec->policy.hybrid_copy_max_len,
                                dp.n_max);
                        stashed_lookup[seq_id].clear();
                        stashed_lookup_impl[seq_id] = nullptr;
                        commit_draft(seq_id, impl.get(), decision.max_len);
                    } else {
                        // short chance n-gram hit: stash and let model drafter run to arbitrate
                        if (result.size() > stashed_lookup[seq_id].size()) {
                            stashed_lookup[seq_id] = std::move(result);
                            stashed_lookup_impl[seq_id] = impl.get();
                        }
                        result.clear();
                    }
                }
            } else if (use_hybrid && is_model && !stashed_lookup[seq_id].empty()) {
                if (!result.empty()) {
                    const auto decision = common_speculative_arbitrate_hybrid(
                            stashed_lookup[seq_id],
                            result,
                            spec->policy.hybrid_min_copy_len,
                            spec->policy.hybrid_copy_max_len,
                            dp.n_max);
                    if (decision.use_lookup()) {
                        result = std::move(stashed_lookup[seq_id]);
                        if (dp.result_q) {
                            dp.result_q->clear();
                        }
                        common_speculative_impl * lookup_winner = stashed_lookup_impl[seq_id];
                        stashed_lookup[seq_id].clear();
                        stashed_lookup_impl[seq_id] = nullptr;
                        commit_draft(seq_id, lookup_winner, decision.max_len);
                    } else {
                        stashed_lookup[seq_id].clear();
                        stashed_lookup_impl[seq_id] = nullptr;
                        commit_draft(seq_id, impl.get(), decision.max_len);
                    }
                }
            } else if (!result.empty()) {
                commit_draft(seq_id, impl.get(), dp.n_max);
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // if hybrid arbitration stashed a short lookup and no model draft succeeded, fall back to lookup
    if (use_hybrid) {
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || stashed_lookup[seq_id].empty() || stashed_lookup_impl[seq_id] == nullptr) {
                continue;
            }
            const auto decision = common_speculative_arbitrate_hybrid(
                    stashed_lookup[seq_id],
                    empty_tokens,
                    spec->policy.hybrid_min_copy_len,
                    spec->policy.hybrid_copy_max_len,
                    dp.n_max);
            if (decision.use_lookup() && decision.max_len > 0) {
                *dp.result = std::move(stashed_lookup[seq_id]);
                if (dp.result_q) {
                    dp.result_q->clear();
                }
                commit_draft(seq_id, stashed_lookup_impl[seq_id], decision.max_len);
            }
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }

    if (!saved_n_max.empty()) {
        for (size_t seq_id = 0; seq_id < dparams.size(); ++seq_id) {
            dparams[seq_id].n_max = saved_n_max[seq_id];
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
        if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_LOOP) {
            std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
            common_speculative_sat_add_u64(spec->tier23_stats.self_spec_commits, 1);
        }
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }

    if (spec->tier23_cfg.any_enabled()) {
        common_speculative_tier23_stats s;
        common_speculative_get_tier23_stats(spec, s);
        SPC_TRC("statistics tier23: tree=%d (calls=%" PRIu64 ", acc=%" PRIu64 ", kv_compact=%" PRIu64 ", kept=%" PRIu64 ", drop=%" PRIu64 ", draft_builds=%" PRIu64 ", draft_nodes=%" PRIu64 "), "
                "self_spec=%d (plans=%" PRIu64 ", commits=%" PRIu64 ", skew_rej=%" PRIu64 "), "
                "vocab_shortlist=%d (calls=%" PRIu64 ", hits=%" PRIu64 ", full_fb=%" PRIu64 "), "
                "dense_early_exit=%d (calls=%" PRIu64 ", exits=%" PRIu64 ", forced_full=%" PRIu64 ", decisions=%" PRIu64 ", accepted=%" PRIu64 ")\n",
                spec->tier23_cfg.spec_tree ? 1 : 0,
                s.tree_verify_calls, s.tree_accepted_tokens, s.tree_kv_compactions, s.tree_kv_rows_kept, s.tree_kv_rows_discarded,
                s.tree_draft_builds, s.tree_draft_nodes,
                spec->tier23_cfg.self_spec ? 1 : 0,
                s.self_spec_draft_plans, s.self_spec_commits, s.self_spec_skew_rejects,
                spec->tier23_cfg.vocab_shortlist ? 1 : 0,
                s.vocab_shortlist_calls, s.vocab_shortlist_hits, s.vocab_full_fallbacks,
                spec->tier23_cfg.dense_early_exit ? 1 : 0,
                s.early_exit_calls, s.early_exit_taken, s.early_exit_forced_full,
                s.dense_exit_decisions, s.dense_exit_accepted);
    }
}

bool common_speculative_get_tier23_config(
        const common_speculative * spec,
        common_speculative_tier23_config & out) {
    if (spec == nullptr) {
        out = common_speculative_tier23_config{};
        return false;
    }
    out = spec->tier23_cfg;
    return true;
}

bool common_speculative_get_tier23_stats(
        const common_speculative * spec,
        common_speculative_tier23_stats & out) {
    if (spec == nullptr) {
        out = common_speculative_tier23_stats{};
        return false;
    }
    std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
    out = spec->tier23_stats.snapshot();
    return true;
}

self_spec_status common_speculative_init_self_spec(
        common_speculative * spec,
        const self_spec_config & cfg) {
    if (spec == nullptr || spec->self_spec_ctl == nullptr) {
        return self_spec_status::INVALID_STATE;
    }
    return spec->self_spec_ctl->init(cfg);
}

vocab_shortlist_status common_speculative_init_vocab_shortlist(
        common_speculative * spec,
        int32_t full_vocab_size) {
    if (spec == nullptr || spec->vocab_planner == nullptr) {
        return vocab_shortlist_status::invalid_vocab_size;
    }
    return spec->vocab_planner->init(full_vocab_size);
}

dense_early_exit_status common_speculative_init_dense_early_exit(
        common_speculative * spec,
        const dense_early_exit_config & cfg) {
    if (spec == nullptr || spec->early_exit_ctl == nullptr) {
        return dense_early_exit_status::NOT_INITIALIZED;
    }
    return spec->early_exit_ctl->init(cfg);
}

// Verify probabilistic tree proposals with exact target marginal.
// - When branch_proposals is null, samples directly from target_probs[u] and
//   follows any matching child node (zero distribution shift on scalar-prob or
//   deduplicated sibling trees).
// - When branch_proposals is non-null, runs SpecInfer Alg. 1 sequential
//   residual sampling across the caller's full un-deduplicated independent
//   proposal sequence and distributions.
static spec_tree_verify_result common_speculative_verify_prob_exact(
        const spec_draft_tree &                                               tree,
        const std::vector<std::vector<float>> &                               target_probs,
        uint64_t                                                              seed,
        const std::vector<std::vector<float>> *                               draft_probs,
        const std::vector<std::vector<common_speculative_branch_proposal>> *  branch_proposals) {
    spec_tree_verify_result res;
    const size_t n = tree.size();
    if (n == 0) {
        res.status = spec_tree_status::ERR_EMPTY_TREE;
        return res;
    }
    if (target_probs.size() != n) {
        res.status = spec_tree_status::ERR_SIZE_MISMATCH;
        return res;
    }
    if (draft_probs != nullptr && draft_probs->size() != n) {
        res.status = spec_tree_status::ERR_SIZE_MISMATCH;
        return res;
    }
    if (branch_proposals != nullptr && branch_proposals->size() != n) {
        res.status = spec_tree_status::ERR_SIZE_MISMATCH;
        return res;
    }

    const auto & nodes = tree.nodes();
    std::vector<std::vector<double>> norm_target(n);
    std::vector<std::vector<std::vector<double>>> norm_branch;
    if (branch_proposals != nullptr) {
        norm_branch.resize(n);
    }

    const size_t vocab = target_probs[0].size();
    for (size_t i = 0; i < n; ++i) {
        if (target_probs[i].size() != vocab) {
            res.status = spec_tree_status::ERR_SIZE_MISMATCH;
            return res;
        }
        if (!spec_tree_detail::normalize_distribution(target_probs[i], norm_target[i])) {
            res.status = spec_tree_status::ERR_INVALID_DISTRIBUTION;
            return res;
        }
        if (draft_probs != nullptr) {
            std::vector<double> tmp_draft;
            if ((*draft_probs)[i].size() != vocab ||
                !spec_tree_detail::normalize_distribution((*draft_probs)[i], tmp_draft)) {
                res.status = spec_tree_status::ERR_INVALID_DISTRIBUTION;
                return res;
            }
        }
        for (int32_t child_id : nodes[i].children) {
            if (child_id < 0 || static_cast<size_t>(child_id) >= n) {
                res.status = spec_tree_status::ERR_INVALID_PARENT;
                return res;
            }
            const int32_t ctok = nodes[static_cast<size_t>(child_id)].token;
            if (ctok < 0 || static_cast<size_t>(ctok) >= vocab) {
                res.status = spec_tree_status::ERR_INVALID_TOKEN;
                return res;
            }
        }
        if (branch_proposals != nullptr) {
            const auto & props = (*branch_proposals)[i];
            norm_branch[i].resize(props.size());
            for (size_t j = 0; j < props.size(); ++j) {
                const auto & prop = props[j];
                if (prop.token < 0 || static_cast<size_t>(prop.token) >= vocab) {
                    res.status = spec_tree_status::ERR_INVALID_TOKEN;
                    return res;
                }
                if (prop.draft_dist.size() != vocab ||
                    !spec_tree_detail::normalize_distribution(prop.draft_dist, norm_branch[i][j])) {
                    res.status = spec_tree_status::ERR_INVALID_DISTRIBUTION;
                    return res;
                }
            }
        }
    }

    auto find_matching_child = [&](size_t u, int32_t tok) -> int32_t {
        for (int32_t child_id : nodes[u].children) {
            if (nodes[static_cast<size_t>(child_id)].token == tok) {
                return child_id;
            }
        }
        return -1;
    };

    uint64_t rng = seed;
    int32_t cur = 0;
    res.accepted_node_ids.push_back(0);
    size_t steps = 0;

    while (steps < n) {
        const size_t u = static_cast<size_t>(cur);
        const std::vector<double> & p = norm_target[u];

        if (branch_proposals == nullptr) {
            // Exact target marginal: sample directly from p and follow matching child.
            const int32_t tok = spec_tree_detail::sample_categorical(p, rng);
            if (tok < 0) {
                res = {};
                res.status = spec_tree_status::ERR_INVALID_DISTRIBUTION;
                return res;
            }
            const int32_t matched_child = find_matching_child(u, tok);
            if (matched_child < 0) {
                res.bonus_token = tok;
                res.has_bonus   = true;
                break;
            }
            res.accepted_node_ids.push_back(matched_child);
            res.accepted_tokens.push_back(tok);
            cur = matched_child;
            ++steps;
            continue;
        }

        // SpecInfer Alg. 1 sequential residual sampling over caller-supplied
        // full un-deduplicated independent per-branch proposal distributions.
        const auto & props = (*branch_proposals)[u];
        const auto & prop_dists = norm_branch[u];
        std::vector<double> residual = p;
        bool accepted = false;
        int32_t accepted_tok = -1;
        int32_t matched_child = -1;

        for (size_t j = 0; j < props.size(); ++j) {
            const size_t tok = static_cast<size_t>(props[j].token);
            const std::vector<double> & q = prop_dists[j];
            const double q_tok = q[tok];
            const double alpha = (q_tok > 0.0)
                ? std::min(1.0, residual[tok] / q_tok)
                : 0.0;
            const double u_rand = spec_tree_detail::splitmix64_uniform01(rng);

            if (u_rand < alpha) {
                accepted = true;
                accepted_tok = props[j].token;
                matched_child = find_matching_child(u, accepted_tok);
                break;
            }

            std::vector<double> next_res(residual.size(), 0.0);
            double next_sum = 0.0;
            for (size_t t = 0; t < residual.size(); ++t) {
                const double rv = std::max(0.0, residual[t] - q[t]);
                next_res[t] = rv;
                next_sum += rv;
            }
            if (!std::isfinite(next_sum) || next_sum <= 0.0) {
                break;
            }
            const double inv_sum = 1.0 / next_sum;
            for (double & rv : next_res) {
                rv *= inv_sum;
            }
            residual = std::move(next_res);
        }

        if (accepted) {
            if (matched_child >= 0) {
                res.accepted_node_ids.push_back(matched_child);
                res.accepted_tokens.push_back(accepted_tok);
                cur = matched_child;
                ++steps;
                continue;
            }
            // Accepted token was not present in tree (e.g. pruned); emit as
            // bonus token so target marginal remains exact.
            res.bonus_token = accepted_tok;
            res.has_bonus   = true;
            break;
        }

        int32_t bonus = -1;
        if (spec_tree_detail::vector_sum(residual) > 0.0) {
            bonus = spec_tree_detail::sample_categorical(residual, rng);
        }
        if (bonus < 0) {
            bonus = spec_tree_detail::sample_categorical(p, rng);
        }
        if (bonus < 0) {
            res = {};
            res.status = spec_tree_status::ERR_INVALID_DISTRIBUTION;
            return res;
        }
        res.bonus_token = bonus;
        res.has_bonus   = true;
        break;
    }

    res.keep_indices = res.accepted_node_ids;
    res.status       = spec_tree_status::OK;
    return res;
}

common_speculative_tree_verify_outcome common_speculative_verify_tree(
        common_speculative *                           spec,
        const common_speculative_tree_verify_request & req,
        common_speculative_tier23_stats *              stats_out) {
    common_speculative_tree_verify_outcome out;
    if (req.tree == nullptr || req.tree->empty()) {
        out.status = spec_tree_status::ERR_EMPTY_TREE;
        return out;
    }
    if (req.tree->init_status() != spec_tree_status::OK) {
        out.status = req.tree->init_status();
        return out;
    }

    const spec_tree_status mask_st = req.tree->build_tree_attention_mask(req.base_pos, out.mask);
    if (mask_st != spec_tree_status::OK) {
        out.status = mask_st;
        return out;
    }
    if (!req.tree->verify_invariants(&out.mask, nullptr)) {
        out.status = spec_tree_status::ERR_INVALID_CONFIG;
        return out;
    }

    const bool has_greedy = (req.target_argmax_tokens != nullptr);
    const bool has_prob   = (req.target_probs != nullptr);
    if (has_greedy == has_prob) {
        out.status = spec_tree_status::ERR_INVALID_CONFIG;
        return out;
    }

    if (has_greedy) {
        out.verify = req.tree->verify_greedy_tree(*req.target_argmax_tokens);
    } else {
        out.verify = common_speculative_verify_prob_exact(
                *req.tree, *req.target_probs, req.seed, req.draft_probs, req.branch_proposals);
    }
    if (!out.verify.ok()) {
        out.status = out.verify.status;
        return out;
    }

    uint64_t rows_kept = 0;
    uint64_t rows_discarded = 0;
    if (req.kv_rows_in != nullptr) {
        if (req.kv_rows_in->size() != req.tree->size()) {
            out.status = spec_tree_status::ERR_SIZE_MISMATCH;
            return out;
        }
        const spec_tree_status compact_st = spec_tree_compact_kv_rows(
                *req.kv_rows_in, out.verify.keep_indices, out.kv_rows_compacted);
        if (compact_st != spec_tree_status::OK) {
            out.status = compact_st;
            return out;
        }
        out.kv_compacted = true;
        rows_kept = static_cast<uint64_t>(out.kv_rows_compacted.size());
        rows_discarded = static_cast<uint64_t>(req.kv_rows_in->size() - out.kv_rows_compacted.size());
    }

    const uint64_t n_acc = static_cast<uint64_t>(out.verify.n_accepted());
    if (spec != nullptr) {
        std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
        common_speculative_sat_add_u64(spec->tier23_stats.tree_verify_calls, 1);
        common_speculative_sat_add_u64(spec->tier23_stats.tree_accepted_tokens, n_acc);
        if (out.kv_compacted) {
            common_speculative_sat_add_u64(spec->tier23_stats.tree_kv_compactions, 1);
            common_speculative_sat_add_u64(spec->tier23_stats.tree_kv_rows_kept, rows_kept);
            common_speculative_sat_add_u64(spec->tier23_stats.tree_kv_rows_discarded, rows_discarded);
        }
    }
    if (stats_out != nullptr) {
        common_speculative_sat_add_u64(stats_out->tree_verify_calls, 1);
        common_speculative_sat_add_u64(stats_out->tree_accepted_tokens, n_acc);
        if (out.kv_compacted) {
            common_speculative_sat_add_u64(stats_out->tree_kv_compactions, 1);
            common_speculative_sat_add_u64(stats_out->tree_kv_rows_kept, rows_kept);
            common_speculative_sat_add_u64(stats_out->tree_kv_rows_discarded, rows_discarded);
        }
    }

    out.status = spec_tree_status::OK;
    return out;
}

bool common_speculative_get_draft_tree(
        const common_speculative * spec,
        llama_seq_id               seq_id,
        spec_draft_tree &          tree_out,
        spec_tree_attention_mask & mask_out) {
    tree_out = spec_draft_tree{};
    mask_out = spec_tree_attention_mask{};
    if (spec == nullptr || !spec->tier23_cfg.spec_tree || seq_id < 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
    const size_t idx = static_cast<size_t>(seq_id);
    if (idx >= spec->draft_tree_valid.size() || spec->draft_tree_valid[idx] == 0) {
        return false;
    }
    tree_out = spec->draft_trees[idx];
    mask_out = spec->draft_tree_masks[idx];
    return true;
}

bool common_speculative_draft_check_vocab_shortlist(
        common_speculative *                  spec,
        const std::vector<int32_t> &          context_tokens,
        int32_t                               drafted_token,
        const std::vector<llama_token_data> * candidates,
        common_speculative_tier23_stats *     stats_out) {
    if (spec == nullptr || spec->vocab_planner == nullptr || !spec->vocab_planner->valid()) {
        return false;
    }

    auto bump_stats = [&](bool is_hit) {
        {
            std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
            common_speculative_sat_add_u64(spec->tier23_stats.vocab_shortlist_calls, 1);
            if (is_hit) {
                common_speculative_sat_add_u64(spec->tier23_stats.vocab_shortlist_hits, 1);
            } else {
                common_speculative_sat_add_u64(spec->tier23_stats.vocab_full_fallbacks, 1);
            }
        }
        if (stats_out != nullptr) {
            common_speculative_sat_add_u64(stats_out->vocab_shortlist_calls, 1);
            if (is_hit) {
                common_speculative_sat_add_u64(stats_out->vocab_shortlist_hits, 1);
            } else {
                common_speculative_sat_add_u64(stats_out->vocab_full_fallbacks, 1);
            }
        }
    };

    if (candidates == nullptr || candidates->empty()) {
        common_speculative_vocab_shortlist_request req;
        req.context_tokens = &context_tokens;
        (void) common_speculative_apply_vocab_shortlist(spec, req, nullptr, stats_out);
        return false;
    }

    const int32_t full_vocab = spec->vocab_planner->full_vocab_size();
    const vocab_shortlist_plan sl_plan = spec->vocab_planner->plan_shortlist(context_tokens);
    if (!sl_plan.ok()) {
        bump_stats(false);
        return false;
    }

    const auto & active_rows = sl_plan.active_rows;
    std::vector<uint8_t> seen_active(active_rows.size(), 0);
    std::vector<float> sl_logits_ordered(active_rows.size(), 0.0f);
    std::vector<float> sl_logits_sparse;
    sl_logits_sparse.reserve(candidates->size());

    bool cands_valid = true;
    bool dup_active = false;
    bool has_tail = false;
    double tail_ub = -std::numeric_limits<double>::infinity();
    size_t n_active_seen = 0;

    for (const auto & cand : *candidates) {
        if (cand.id < 0 || cand.id >= full_vocab || !std::isfinite(cand.logit)) {
            cands_valid = false;
            break;
        }
        const auto it = std::lower_bound(active_rows.begin(), active_rows.end(), cand.id);
        if (it != active_rows.end() && *it == cand.id) {
            const size_t pos = static_cast<size_t>(it - active_rows.begin());
            if (seen_active[pos] != 0) {
                dup_active = true;
                break;
            }
            seen_active[pos] = 1;
            sl_logits_ordered[pos] = cand.logit;
            sl_logits_sparse.push_back(cand.logit);
            ++n_active_seen;
        } else {
            const double dl = static_cast<double>(cand.logit);
            if (!has_tail || dl > tail_ub) {
                tail_ub = dl;
            }
            has_tail = true;
        }
    }

    const bool drafted_in_shortlist =
        (drafted_token >= 0 && drafted_token < full_vocab &&
         std::binary_search(active_rows.begin(), active_rows.end(), drafted_token));

    if (cands_valid && !dup_active &&
        n_active_seen == active_rows.size() &&
        candidates->size() == static_cast<size_t>(full_vocab)) {
        common_speculative_vocab_shortlist_request req;
        req.context_tokens       = &context_tokens;
        req.shortlist_logits     = &sl_logits_ordered;
        req.has_explicit_tail_ub = has_tail;
        req.explicit_tail_ub     = tail_ub;
        req.min_margin           = 0.0;
        const auto res = common_speculative_apply_vocab_shortlist(spec, req, nullptr, stats_out);
        return res.ok() && !res.used_full_vocab && !res.needs_full_eval && drafted_in_shortlist;
    }

    if (cands_valid && !dup_active &&
        drafted_in_shortlist && has_tail &&
        !sl_logits_sparse.empty() &&
        !vocab_shortlist_planner::needs_full_vocab_fallback(sl_logits_sparse, tail_ub, 0.0)) {
        bump_stats(true);
        return true;
    }

    bump_stats(false);
    return false;
}

bool common_speculative_get_self_spec_plan(
        const common_speculative * spec,
        llama_seq_id               seq_id,
        self_spec_draft_plan &     plan_out) {
    plan_out = self_spec_draft_plan{};
    if (spec == nullptr || !spec->tier23_cfg.self_spec || seq_id < 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
    const size_t idx = static_cast<size_t>(seq_id);
    if (idx >= spec->self_spec_plan_valid.size() || spec->self_spec_plan_valid[idx] == 0) {
        return false;
    }
    plan_out = spec->self_spec_plans[idx];
    return true;
}

self_spec_draft_plan common_speculative_plan_self_spec(
        common_speculative *              spec,
        int32_t                           n_draft,
        self_spec_controller *            ctl_override,
        common_speculative_tier23_stats * stats_out) {
    self_spec_draft_plan plan;
    self_spec_controller * ctl = ctl_override != nullptr
        ? ctl_override
        : (spec != nullptr ? spec->self_spec_ctl.get() : nullptr);
    if (ctl == nullptr || !ctl->is_initialized()) {
        plan.status = self_spec_status::INVALID_STATE;
        return plan;
    }

    auto bump_skew = [&]() {
        if (spec != nullptr) {
            std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
            common_speculative_sat_add_u64(spec->tier23_stats.self_spec_skew_rejects, 1);
        }
        if (stats_out != nullptr) {
            common_speculative_sat_add_u64(stats_out->self_spec_skew_rejects, 1);
        }
    };

    const self_spec_status inv = ctl->verify_invariants();
    if (inv != self_spec_status::OK) {
        if (inv == self_spec_status::KV_SKEW_DETECTED) {
            bump_skew();
        }
        plan.status = inv;
        return plan;
    }

    plan = ctl->plan_draft_step(n_draft);
    if (plan.status == self_spec_status::OK) {
        if (spec != nullptr) {
            std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
            common_speculative_sat_add_u64(spec->tier23_stats.self_spec_draft_plans, 1);
        }
        if (stats_out != nullptr) {
            common_speculative_sat_add_u64(stats_out->self_spec_draft_plans, 1);
        }
    } else if (plan.status == self_spec_status::KV_SKEW_DETECTED) {
        bump_skew();
    }
    return plan;
}

self_spec_status common_speculative_commit_self_spec(
        common_speculative *              spec,
        const std::vector<int32_t> &      draft_tokens,
        const std::vector<int32_t> &      target_tokens,
        self_spec_verify_plan &           verify_plan_out,
        self_spec_controller *            ctl_override,
        common_speculative_tier23_stats * stats_out) {
    verify_plan_out = self_spec_verify_plan{};
    self_spec_controller * ctl = ctl_override != nullptr
        ? ctl_override
        : (spec != nullptr ? spec->self_spec_ctl.get() : nullptr);
    if (ctl == nullptr || !ctl->is_initialized()) {
        return self_spec_status::INVALID_STATE;
    }

    // Validate all draft and target token IDs BEFORE touching any watermark.
    for (int32_t tok : draft_tokens) {
        if (tok < 0) {
            return self_spec_status::INVALID_STATE;
        }
    }
    for (int32_t tok : target_tokens) {
        if (tok < 0) {
            return self_spec_status::INVALID_STATE;
        }
    }

    auto bump_skew = [&]() {
        if (spec != nullptr) {
            std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
            common_speculative_sat_add_u64(spec->tier23_stats.self_spec_skew_rejects, 1);
        }
        if (stats_out != nullptr) {
            common_speculative_sat_add_u64(stats_out->self_spec_skew_rejects, 1);
        }
    };

    const self_spec_status pre_inv = ctl->verify_invariants();
    if (pre_inv != self_spec_status::OK) {
        if (pre_inv == self_spec_status::KV_SKEW_DETECTED) {
            bump_skew();
        }
        return pre_inv;
    }

    verify_plan_out = ctl->plan_verify_and_rollback(draft_tokens, target_tokens);
    if (verify_plan_out.status != self_spec_status::OK) {
        if (verify_plan_out.status == self_spec_status::KV_SKEW_DETECTED) {
            bump_skew();
        }
        return verify_plan_out.status;
    }

    if (verify_plan_out.lower_kv_len_after != verify_plan_out.kv_rollback_to ||
        verify_plan_out.upper_kv_len_after != verify_plan_out.kv_rollback_to ||
        verify_plan_out.upper_kv_rollback_to != verify_plan_out.kv_rollback_to) {
        bump_skew();
        return self_spec_status::KV_SKEW_DETECTED;
    }

    const self_spec_status commit_st = ctl->commit_verify(verify_plan_out);
    if (commit_st != self_spec_status::OK) {
        if (commit_st == self_spec_status::KV_SKEW_DETECTED) {
            bump_skew();
        }
        return commit_st;
    }

    if (!ctl->is_kv_synchronized() || ctl->verify_invariants() != self_spec_status::OK) {
        bump_skew();
        return self_spec_status::KV_SKEW_DETECTED;
    }

    if (ctl_override == nullptr && spec != nullptr) {
        spec->self_spec_loop_pending = false;
    }
    if (spec != nullptr) {
        std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
        common_speculative_sat_add_u64(spec->tier23_stats.self_spec_commits, 1);
    }
    if (stats_out != nullptr) {
        common_speculative_sat_add_u64(stats_out->self_spec_commits, 1);
    }
    return self_spec_status::OK;
}

self_spec_status common_speculative_abort_self_spec(
        common_speculative *   spec,
        self_spec_controller * ctl_override) {
    self_spec_controller * ctl = ctl_override != nullptr
        ? ctl_override
        : (spec != nullptr ? spec->self_spec_ctl.get() : nullptr);
    if (ctl == nullptr || !ctl->is_initialized()) {
        return self_spec_status::INVALID_STATE;
    }
    const self_spec_status st = ctl->abort_draft();
    if (st == self_spec_status::OK && ctl_override == nullptr && spec != nullptr) {
        spec->self_spec_loop_pending = false;
    }
    return st;
}

common_speculative_vocab_shortlist_result common_speculative_apply_vocab_shortlist(
        common_speculative *                               spec,
        const common_speculative_vocab_shortlist_request & req,
        const vocab_shortlist_planner *                    planner_override,
        common_speculative_tier23_stats *                  stats_out) {
    common_speculative_vocab_shortlist_result res;
    const vocab_shortlist_planner * planner = planner_override != nullptr
        ? planner_override
        : (spec != nullptr ? spec->vocab_planner.get() : nullptr);
    if (planner == nullptr || !planner->valid()) {
        res.status = vocab_shortlist_status::invalid_vocab_size;
        return res;
    }

    auto bump_stats = [&](bool used_full) {
        if (spec != nullptr) {
            std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
            common_speculative_sat_add_u64(spec->tier23_stats.vocab_shortlist_calls, 1);
            if (used_full) {
                common_speculative_sat_add_u64(spec->tier23_stats.vocab_full_fallbacks, 1);
            } else {
                common_speculative_sat_add_u64(spec->tier23_stats.vocab_shortlist_hits, 1);
            }
        }
        if (stats_out != nullptr) {
            common_speculative_sat_add_u64(stats_out->vocab_shortlist_calls, 1);
            if (used_full) {
                common_speculative_sat_add_u64(stats_out->vocab_full_fallbacks, 1);
            } else {
                common_speculative_sat_add_u64(stats_out->vocab_shortlist_hits, 1);
            }
        }
    };

    auto fallback_to_full = [&]() -> common_speculative_vocab_shortlist_result {
        res.plan = planner->plan_full_vocab();
        if (!res.plan.ok()) {
            res.status = res.plan.status;
            return res;
        }
        if (req.lm_head != nullptr && req.hidden_state != nullptr && req.hidden_dim > 0) {
            const vocab_shortlist_status proj_st = vocab_shortlist_planner::project_active_rows_f32(
                    req.lm_head,
                    planner->full_vocab_size(),
                    req.hidden_dim,
                    req.hidden_state,
                    res.plan.active_rows,
                    res.logits);
            if (proj_st != vocab_shortlist_status::ok) {
                res.status = proj_st;
                return res;
            }
            res.used_full_vocab = true;
            res.is_lossless = true;
            res.needs_full_eval = false;
            res.status = vocab_shortlist_status::ok;
            bump_stats(true);
            return res;
        }
        // Full-vocab evaluation is required but no LM-head weights/inputs were
        // provided: fail closed rather than claiming ok/lossless with empty logits.
        res.logits.clear();
        res.used_full_vocab = false;
        res.is_lossless = false;
        res.needs_full_eval = true;
        res.status = vocab_shortlist_status::full_eval_required;
        bump_stats(true);
        return res;
    };

    const std::vector<int32_t> empty_ctx;
    const std::vector<int32_t> & ctx = req.context_tokens != nullptr ? *req.context_tokens : empty_ctx;
    vocab_shortlist_plan sl_plan = planner->plan_shortlist(
            ctx, req.hidden_state, req.hidden_dim, req.top_k_clusters);
    if (!sl_plan.ok()) {
        return fallback_to_full();
    }

    std::vector<float> sl_logits;
    if (req.lm_head != nullptr && req.hidden_state != nullptr && req.hidden_dim > 0) {
        const vocab_shortlist_status proj_st = vocab_shortlist_planner::project_active_rows_f32(
                req.lm_head,
                planner->full_vocab_size(),
                req.hidden_dim,
                req.hidden_state,
                sl_plan.active_rows,
                sl_logits);
        if (proj_st != vocab_shortlist_status::ok) {
            res.status = proj_st;
            return res;
        }
    } else if (req.shortlist_logits != nullptr &&
               req.shortlist_logits->size() == sl_plan.active_rows.size()) {
        sl_logits = *req.shortlist_logits;
    } else {
        // Without logits aligned to active_rows, tail safety cannot be proven.
        return fallback_to_full();
    }

    if (sl_plan.is_lossless) {
        res.plan = std::move(sl_plan);
        res.logits = std::move(sl_logits);
        res.tail_bound.status = vocab_shortlist_status::ok;
        res.tail_bound.has_tail = false;
        res.tail_bound.upper_bound = -std::numeric_limits<double>::infinity();
        res.used_full_vocab = (res.plan.rows_computed == res.plan.full_vocab_size);
        res.is_lossless = true;
        res.needs_full_eval = false;
        res.status = vocab_shortlist_status::ok;
        bump_stats(res.used_full_vocab);
        return res;
    }

    bool tail_ok = false;
    if (req.has_explicit_tail_ub) {
        res.tail_bound.status = vocab_shortlist_status::ok;
        res.tail_bound.has_tail = true;
        res.tail_bound.upper_bound = req.explicit_tail_ub;
        tail_ok = std::isfinite(req.explicit_tail_ub);
    } else if (planner->has_clusters() && req.hidden_state != nullptr && req.hidden_dim > 0) {
        res.tail_bound = planner->compute_tail_upper_bound_clustered(
                sl_plan.active_rows, req.hidden_state, req.hidden_dim, req.f32_dot_rounding_guard);
        tail_ok = res.tail_bound.ok();
    } else if (req.lm_head != nullptr && req.hidden_state != nullptr && req.hidden_dim > 0) {
        res.tail_bound = vocab_shortlist_planner::compute_tail_upper_bound_from_lm_head(
                req.lm_head,
                planner->full_vocab_size(),
                req.hidden_dim,
                sl_plan.active_rows,
                req.hidden_state,
                req.f32_dot_rounding_guard);
        tail_ok = res.tail_bound.ok();
    } else {
        res.tail_bound.status = vocab_shortlist_status::invalid_cluster_spec;
        res.tail_bound.has_tail = true;
        res.tail_bound.upper_bound = std::numeric_limits<double>::infinity();
        tail_ok = false;
    }

    const bool must_fallback = !tail_ok ||
            (res.tail_bound.has_tail &&
             vocab_shortlist_planner::needs_full_vocab_fallback(
                 sl_logits, res.tail_bound.upper_bound, req.min_margin));
    if (must_fallback) {
        return fallback_to_full();
    }

    res.plan = std::move(sl_plan);
    res.logits = std::move(sl_logits);
    res.used_full_vocab = (res.plan.rows_computed == res.plan.full_vocab_size);
    res.is_lossless = res.used_full_vocab || res.plan.is_lossless;
    res.needs_full_eval = false;
    res.status = vocab_shortlist_status::ok;
    bump_stats(res.used_full_vocab);
    return res;
}

common_speculative_dense_early_exit_result common_speculative_eval_dense_early_exit(
        common_speculative *                                spec,
        const common_speculative_dense_early_exit_request & req,
        dense_early_exit_controller *                       ctl_override,
        common_speculative_tier23_stats *                   stats_out) {
    common_speculative_dense_early_exit_result res;
    dense_early_exit_controller * ctl = ctl_override != nullptr
        ? ctl_override
        : (spec != nullptr ? spec->early_exit_ctl.get() : nullptr);
    if (ctl == nullptr || !ctl->is_initialized()) {
        res.status = dense_early_exit_status::NOT_INITIALIZED;
        return res;
    }

    const dense_early_exit_status begin_st = ctl->begin_token(
            req.pos, req.is_prefill, res.token_decision);
    if (begin_st != dense_early_exit_status::OK) {
        res.status = begin_st;
        return res;
    }

    int32_t last_obs_token = -1;
    int32_t last_obs_layer = -1;
    if (req.observations != nullptr) {
        for (const auto & obs : *req.observations) {
            const dense_early_exit_status obs_st = ctl->observe_layer(
                    obs, res.last_layer_decision);
            if (obs_st != dense_early_exit_status::OK) {
                ctl->abort_token();
                res.status = obs_st;
                return res;
            }
            last_obs_layer = obs.layer_index;
            last_obs_token = obs.top1_token_id;
            if (!res.token_decision.force_full_pass &&
                res.last_layer_decision.action == dense_early_exit_action::EXIT_EARLY) {
                res.exited_early = true;
                res.executed_layers = obs.layer_index + 1;
                break;
            }
        }
    } else if (!res.token_decision.force_full_pass) {
        ctl->abort_token();
        res.status = dense_early_exit_status::INVALID_INPUT;
        return res;
    }

    int32_t final_tok = -1;
    if (res.token_decision.force_full_pass || !res.exited_early) {
        res.exited_early = false;
        const int32_t n_layers = ctl->config().n_layers;
        const bool saw_final_layer_obs = (last_obs_layer == n_layers - 1);
        const bool full_pass_confirmed = req.final_layer_completed || saw_final_layer_obs;
        final_tok = (req.final_token_id >= 0)
            ? req.final_token_id
            : (saw_final_layer_obs ? last_obs_token : -1);
        if (!full_pass_confirmed || final_tok < 0) {
            ctl->abort_token();
            res.executed_layers = (last_obs_layer >= 0) ? (last_obs_layer + 1) : 0;
            res.status = dense_early_exit_status::INVALID_STATE;
            return res;
        }
        res.executed_layers = n_layers;
    } else {
        final_tok = (req.final_token_id >= 0) ? req.final_token_id : last_obs_token;
        if (final_tok < 0) {
            ctl->abort_token();
            res.status = dense_early_exit_status::INVALID_INPUT;
            return res;
        }
    }

    const dense_early_exit_status fin_st = ctl->finish_token(
            res.executed_layers, final_tok, res.kv_plan);
    if (fin_st != dense_early_exit_status::OK) {
        ctl->abort_token();
        res.status = fin_st;
        return res;
    }

    if (!ctl->verify_invariants()) {
        res.status = dense_early_exit_status::INVALID_STATE;
        return res;
    }

    if (spec != nullptr) {
        std::lock_guard<std::mutex> lock(spec->tier23_stats_mu);
        common_speculative_sat_add_u64(spec->tier23_stats.early_exit_calls, 1);
        common_speculative_sat_add_u64(spec->tier23_stats.dense_exit_decisions, 1);
        if (res.exited_early) {
            common_speculative_sat_add_u64(spec->tier23_stats.early_exit_taken, 1);
            common_speculative_sat_add_u64(spec->tier23_stats.dense_exit_accepted, 1);
        }
        if (res.token_decision.force_full_pass) {
            common_speculative_sat_add_u64(spec->tier23_stats.early_exit_forced_full, 1);
        }
    }
    if (stats_out != nullptr) {
        common_speculative_sat_add_u64(stats_out->early_exit_calls, 1);
        common_speculative_sat_add_u64(stats_out->dense_exit_decisions, 1);
        if (res.exited_early) {
            common_speculative_sat_add_u64(stats_out->early_exit_taken, 1);
            common_speculative_sat_add_u64(stats_out->dense_exit_accepted, 1);
        }
        if (res.token_decision.force_full_pass) {
            common_speculative_sat_add_u64(stats_out->early_exit_forced_full, 1);
        }
    }

    res.status = dense_early_exit_status::OK;
    return res;
}
