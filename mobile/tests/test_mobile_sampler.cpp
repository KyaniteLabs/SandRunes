/*
 * Shift-left unit test for shared mobile anti-loop sampler chain (#293).
 * Uses a self-contained mock of the llama_sampler C API implementing the exact
 * penalty/top_k/top_p/min_p/temp/greedy/dist math from src/llama-sampler.cpp
 * so synthetic looping-logit fixtures run deterministically in milliseconds.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#define LLAMA_DEFAULT_SEED 0xFFFFFFFFU

typedef int32_t llama_token;

struct llama_sampler_chain_params {
    bool no_perf = false;
};

struct llama_token_data {
    llama_token id;
    float       logit;
    float       p;
};

struct llama_sampler {
    std::string name;
    int32_t n_vocab = 0;
    int32_t penalty_last_n = 0;
    float   repeat_penalty = 1.0f;
    float   freq_penalty = 0.0f;
    float   present_penalty = 0.0f;
    int32_t top_k = 0;
    float   top_p = 1.0f;
    float   min_p = 0.0f;
    float   temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;
    std::deque<llama_token> ring;
    std::vector<llama_sampler *> children;
    int32_t accept_calls = 0;

    ~llama_sampler() {
        for (auto * c : children) {
            delete c;
        }
    }
};

static llama_sampler_chain_params llama_sampler_chain_default_params() {
    return llama_sampler_chain_params{};
}

static llama_sampler * llama_sampler_chain_init(llama_sampler_chain_params /*p*/) {
    auto * s = new llama_sampler();
    s->name = "chain";
    return s;
}

static void llama_sampler_chain_add(llama_sampler * chain, llama_sampler * smpl) {
    chain->children.push_back(smpl);
}

static llama_sampler * llama_sampler_init_penalties(
    int32_t n_vocab, int32_t penalty_last_n, float repeat_p, float freq_p, float present_p) {
    auto * s = new llama_sampler();
    s->name = "penalties";
    s->n_vocab = n_vocab;
    s->penalty_last_n = penalty_last_n;
    s->repeat_penalty = repeat_p;
    s->freq_penalty = freq_p;
    s->present_penalty = present_p;
    return s;
}

static llama_sampler * llama_sampler_init_top_k(int32_t k) {
    auto * s = new llama_sampler();
    s->name = "top_k";
    s->top_k = k;
    return s;
}

static llama_sampler * llama_sampler_init_top_p(float p, size_t /*min_keep*/) {
    auto * s = new llama_sampler();
    s->name = "top_p";
    s->top_p = p;
    return s;
}

static llama_sampler * llama_sampler_init_min_p(float p, size_t /*min_keep*/) {
    auto * s = new llama_sampler();
    s->name = "min_p";
    s->min_p = p;
    return s;
}

static llama_sampler * llama_sampler_init_temp(float t) {
    auto * s = new llama_sampler();
    s->name = "temp";
    s->temp = t;
    return s;
}

static llama_sampler * llama_sampler_init_greedy() {
    auto * s = new llama_sampler();
    s->name = "greedy";
    return s;
}

static llama_sampler * llama_sampler_init_dist(uint32_t seed) {
    auto * s = new llama_sampler();
    s->name = "dist";
    s->seed = seed;
    return s;
}

static void llama_sampler_accept(llama_sampler * smpl, llama_token tok) {
    if (!smpl) return;
    smpl->accept_calls += 1;
    if (smpl->name == "chain") {
        for (auto * c : smpl->children) {
            llama_sampler_accept(c, tok);
        }
    } else if (smpl->name == "penalties" && smpl->penalty_last_n > 0) {
        smpl->ring.push_back(tok);
        while (static_cast<int32_t>(smpl->ring.size()) > smpl->penalty_last_n) {
            smpl->ring.pop_front();
        }
    }
}

#include "../common/sandrune_mobile_sampler.h"

static void check(bool ok, const char * label) {
    if (!ok) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(1);
    }
}

/* Executes the chain against synthetic logits matching src/llama-sampler.cpp semantics. */
static llama_token apply_chain_and_sample(
    llama_sampler * chain,
    const std::vector<float> & raw_logits,
    std::vector<llama_token_data> * out_candidates = nullptr) {
    std::vector<llama_token_data> cur;
    cur.reserve(raw_logits.size());
    for (size_t i = 0; i < raw_logits.size(); ++i) {
        cur.push_back(llama_token_data{static_cast<llama_token>(i), raw_logits[i], 0.0f});
    }

    auto softmax = [](std::vector<llama_token_data> & c) {
        float max_l = -std::numeric_limits<float>::infinity();
        for (const auto & t : c) max_l = std::max(max_l, t.logit);
        float sum = 0.0f;
        for (auto & t : c) {
            t.p = std::exp(t.logit - max_l);
            sum += t.p;
        }
        if (sum > 0.0f) {
            for (auto & t : c) t.p /= sum;
        }
    };

    for (auto * s : chain->children) {
        if (s->name == "penalties" && s->penalty_last_n > 0) {
            std::unordered_map<llama_token, int32_t> counts;
            for (llama_token tok : s->ring) {
                counts[tok] += 1;
            }
            for (auto & t : cur) {
                auto it = counts.find(t.id);
                if (it == counts.end()) continue;
                const int32_t cnt = it->second;
                if (s->repeat_penalty != 1.0f) {
                    if (t.logit <= 0.0f) {
                        t.logit *= s->repeat_penalty;
                    } else {
                        t.logit /= s->repeat_penalty;
                    }
                }
                t.logit -= static_cast<float>(cnt) * s->freq_penalty + s->present_penalty;
            }
        } else if (s->name == "top_k" && s->top_k > 0) {
            std::sort(cur.begin(), cur.end(), [](const auto & a, const auto & b) { return a.logit > b.logit; });
            if (static_cast<int32_t>(cur.size()) > s->top_k) {
                cur.resize(static_cast<size_t>(s->top_k));
            }
        } else if (s->name == "top_p" && s->top_p < 1.0f) {
            std::sort(cur.begin(), cur.end(), [](const auto & a, const auto & b) { return a.logit > b.logit; });
            softmax(cur);
            float cum = 0.0f;
            size_t keep = cur.size();
            for (size_t i = 0; i < cur.size(); ++i) {
                cum += cur[i].p;
                if (cum >= s->top_p && i + 1 >= 1) {
                    keep = i + 1;
                    break;
                }
            }
            cur.resize(keep);
        } else if (s->name == "min_p" && s->min_p > 0.0f) {
            std::sort(cur.begin(), cur.end(), [](const auto & a, const auto & b) { return a.logit > b.logit; });
            softmax(cur);
            const float thresh = cur.empty() ? 0.0f : (cur[0].p * s->min_p);
            size_t keep = 1;
            for (size_t i = 1; i < cur.size(); ++i) {
                if (cur[i].p >= thresh) {
                    keep = i + 1;
                } else {
                    break;
                }
            }
            cur.resize(keep);
        } else if (s->name == "temp" && s->temp > 0.0f) {
            for (auto & t : cur) t.logit /= s->temp;
        }
    }

    std::sort(cur.begin(), cur.end(), [](const auto & a, const auto & b) { return a.logit > b.logit; });
    if (out_candidates) {
        *out_candidates = cur;
    }
    const llama_token chosen = cur[0].id;
    /* Mirror src/llama-sampler.cpp:961 where llama_sampler_sample() accepts the chosen token once. */
    llama_sampler_accept(chain, chosen);
    return chosen;
}

int main() {
    /* 1. Default anti-loop parameters match mobile thinking-model guidance. */
    {
        const auto d = sandrune_mobile_default_sampler_params();
        check(d.top_k == 40, "default top_k == 40");
        check(std::fabs(d.min_p - 0.05f) < 1e-6f, "default min_p == 0.05");
        check(d.penalty_last_n == 64, "default penalty_last_n == 64");
        check(d.repeat_penalty > 1.0f, "default repeat_penalty > 1.0");
        check(d.presence_penalty > 0.0f, "default presence_penalty > 0.0");
    }

    /* 2. Sanitizer clamps NaN/Inf/out-of-range inputs cleanly without UB. */
    {
        sandrune_mobile_sampler_params_t bad{};
        bad.temperature = std::numeric_limits<float>::quiet_NaN();
        bad.top_k = -5;
        bad.top_p = 2.5f;
        bad.min_p = -1.0f;
        bad.penalty_last_n = 99999;
        bad.repeat_penalty = std::numeric_limits<float>::infinity();
        bad.frequency_penalty = 99.0f;
        bad.presence_penalty = -99.0f;
        const auto s = sandrune_mobile_sanitize_sampler_params(bad);
        check(s.temperature == 0.0f, "NaN temperature -> greedy 0.0");
        check(s.top_k == 0, "negative top_k -> 0");
        check(std::fabs(s.top_p - 0.90f) < 1e-6f, "invalid top_p -> 0.90");
        check(s.min_p == 0.0f, "negative min_p -> 0.0");
        check(s.penalty_last_n == 4096, "huge penalty_last_n clamped to 4096");
        check(std::fabs(s.repeat_penalty - 1.0f) < 1e-6f, "Inf repeat_penalty -> 1.0");
        check(std::fabs(s.frequency_penalty - 2.0f) < 1e-6f, "freq clamped to 2.0");
        check(std::fabs(s.presence_penalty + 2.0f) < 1e-6f, "present clamped to -2.0");
    }

    /* 3. Chain ordering parity for stochastic and greedy modes. */
    {
        auto p = sandrune_mobile_default_sampler_params();
        llama_sampler * stoch = sandrune_mobile_build_sampler_chain(32000, p);
        check(stoch != nullptr && stoch->children.size() == 6, "stochastic chain has 6 stages");
        check(stoch->children[0]->name == "penalties", "stage 0 is penalties");
        check(stoch->children[1]->name == "top_k", "stage 1 is top_k");
        check(stoch->children[2]->name == "top_p", "stage 2 is top_p");
        check(stoch->children[3]->name == "min_p", "stage 3 is min_p");
        check(stoch->children[4]->name == "temp", "stage 4 is temp");
        check(stoch->children[5]->name == "dist", "stage 5 is dist");
        delete stoch;

        p.temperature = 0.0f;
        llama_sampler * greedy = sandrune_mobile_build_sampler_chain(32000, p);
        check(greedy != nullptr && greedy->children.size() == 2, "greedy chain keeps penalties + greedy");
        check(greedy->children[0]->name == "penalties", "greedy stage 0 is penalties");
        check(greedy->children[1]->name == "greedy", "greedy stage 1 is greedy");
        delete greedy;
    }

    /* 4. Prompt-tail accept window slices to last penalty_last_n tokens only. */
    {
        check(sandrune_mobile_prompt_accept_start(100, 64) == 36, "accept_start(100, 64) == 36");
        check(sandrune_mobile_prompt_accept_start(12, 64) == 0, "accept_start(12, 64) == 0");
        check(sandrune_mobile_prompt_accept_start(12, 0) == 12, "accept_start(12, 0) == 12");
    }

    /* 5. Synthetic looping-logit fixture: old unpenalized sampler loops infinitely;
     *    SandRunes anti-loop chain suppresses the repeating token immediately. */
    {
        /* Token 0 is a sticky loop token (+5.0), Token 1 (+4.5) and Token 2 (+4.45) are exits. */
        const std::vector<float> sticky_logits = {5.0f, 4.50f, 4.45f, 1.0f, 0.5f};
        const std::vector<llama_token> prompt = {3, 4, 0};

        /* Baseline (broken old mobile sampler: no repeat/presence penalty). */
        sandrune_mobile_sampler_params_t old_p{};
        old_p.temperature = 0.0f;
        old_p.penalty_last_n = 0;
        old_p.repeat_penalty = 1.0f;
        old_p.presence_penalty = 0.0f;
        llama_sampler * old_chain = sandrune_mobile_build_sampler_chain(5, old_p);
        int32_t old_zeros = 0;
        for (int i = 0; i < 6; ++i) {
            if (apply_chain_and_sample(old_chain, sticky_logits) == 0) {
                ++old_zeros;
            }
        }
        check(old_zeros == 6, "unpenalized baseline loops on token 0");
        delete old_chain;

        /* Fixed SandRunes mobile sampler with prompt accept + default anti-loop penalties. */
        auto fixed_p = sandrune_mobile_default_sampler_params();
        fixed_p.temperature = 0.0f;
        llama_sampler * fixed_chain = sandrune_mobile_build_sampler_chain(5, fixed_p);
        sandrune_mobile_accept_prompt_tokens(
            fixed_chain, prompt.data(), static_cast<int32_t>(prompt.size()), fixed_p.penalty_last_n);
        check(fixed_chain->accept_calls == 3, "prompt accept fed exact 3 prompt tokens");

        /* Step 0: token 0 was in prompt -> 5.0 / 1.10 - 0.15 = 4.395 < 4.50 -> picks token 1! */
        const llama_token t0 = apply_chain_and_sample(fixed_chain, sticky_logits);
        /* Step 1: tokens 0 and 1 now penalized -> 4.50 / 1.10 - 0.15 = 3.94 < 4.45 -> picks token 2! */
        const llama_token t1 = apply_chain_and_sample(fixed_chain, sticky_logits);
        check(t0 == 1, "anti-loop penalty suppresses prompt-repeated token 0 in favor of token 1");
        check(t1 == 2, "anti-loop penalty suppresses newly generated token 1 in favor of token 2");
        delete fixed_chain;
    }

    /* 6. min_p prunes low-probability tail tokens that top_p=0.90 would keep. */
    {
        auto p = sandrune_mobile_default_sampler_params();
        p.penalty_last_n = 0;
        p.top_p = 0.99f;
        p.min_p = 0.05f;
        llama_sampler * chain = sandrune_mobile_build_sampler_chain(4, p);
        /* exp(0) = 1.0, exp(-1) = 0.368 (kept), exp(-4) = 0.0183 (< 0.05 -> pruned), exp(-6) = 0.0025 (pruned). */
        const std::vector<float> tail_logits = {10.0f, 9.0f, 6.0f, 4.0f};
        std::vector<llama_token_data> kept;
        (void) apply_chain_and_sample(chain, tail_logits, &kept);
        check(kept.size() == 2 && kept[0].id == 0 && kept[1].id == 1, "min_p=0.05 prunes low-prob tail tokens");
        delete chain;
    }

    std::cout << "6/6 mobile anti-loop sampler cases passed\n";
    return 0;
}
