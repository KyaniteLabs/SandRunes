#ifndef SANDRUNE_MOBILE_SAMPLER_H
#define SANDRUNE_MOBILE_SAMPLER_H

/*
 * Shared mobile anti-loop sampler chain configuration and builder for iOS/iPadOS
 * and Android. Pure C++17 header: zero OS headers, zero raw assertions, zero
 * process environment mutations.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

struct sandrune_mobile_sampler_params_t {
    float    temperature       = 0.7f;
    int32_t  top_k             = 40;
    float    top_p             = 0.90f;
    float    min_p             = 0.05f;
    int32_t  penalty_last_n    = 64;
    float    repeat_penalty    = 1.10f;
    float    frequency_penalty = 0.0f;
    float    presence_penalty  = 0.15f;
    uint32_t seed              = 0xFFFFFFFFU;
};

inline sandrune_mobile_sampler_params_t sandrune_mobile_default_sampler_params() {
    return sandrune_mobile_sampler_params_t{};
}

inline sandrune_mobile_sampler_params_t sandrune_mobile_sanitize_sampler_params(
    sandrune_mobile_sampler_params_t p) {
    if (!std::isfinite(p.temperature) || p.temperature <= 0.0f) {
        p.temperature = 0.0f;
    } else if (p.temperature > 5.0f) {
        p.temperature = 5.0f;
    }

    if (p.top_k < 0) {
        p.top_k = 0;
    } else if (p.top_k > 10000) {
        p.top_k = 10000;
    }

    if (!std::isfinite(p.top_p) || p.top_p <= 0.0f || p.top_p > 1.0f) {
        p.top_p = 0.90f;
    }

    if (!std::isfinite(p.min_p) || p.min_p < 0.0f) {
        p.min_p = 0.0f;
    } else if (p.min_p > 1.0f) {
        p.min_p = 1.0f;
    }

    if (p.penalty_last_n < 0) {
        p.penalty_last_n = 0;
    } else if (p.penalty_last_n > 4096) {
        p.penalty_last_n = 4096;
    }

    if (!std::isfinite(p.repeat_penalty) || p.repeat_penalty <= 0.0f) {
        p.repeat_penalty = 1.0f;
    } else if (p.repeat_penalty < 0.5f) {
        p.repeat_penalty = 0.5f;
    } else if (p.repeat_penalty > 2.0f) {
        p.repeat_penalty = 2.0f;
    }

    if (!std::isfinite(p.frequency_penalty)) {
        p.frequency_penalty = 0.0f;
    } else if (p.frequency_penalty < -2.0f) {
        p.frequency_penalty = -2.0f;
    } else if (p.frequency_penalty > 2.0f) {
        p.frequency_penalty = 2.0f;
    }

    if (!std::isfinite(p.presence_penalty)) {
        p.presence_penalty = 0.0f;
    } else if (p.presence_penalty < -2.0f) {
        p.presence_penalty = -2.0f;
    } else if (p.presence_penalty > 2.0f) {
        p.presence_penalty = 2.0f;
    }

    return p;
}

inline int32_t sandrune_mobile_prompt_accept_start(int32_t n_prompt, int32_t penalty_last_n) {
    if (n_prompt <= 0 || penalty_last_n <= 0) {
        return n_prompt > 0 ? n_prompt : 0;
    }
    return (n_prompt > penalty_last_n) ? (n_prompt - penalty_last_n) : 0;
}

#if defined(LLAMA_DEFAULT_SEED)

/*
 * Builds the canonical anti-loop sampler chain:
 *   penalties -> (greedy | top_k -> top_p -> min_p -> temp -> dist)
 * Penalties run before both greedy and stochastic selection so thinking models
 * cannot enter infinite repetition loops on mobile.
 */
inline llama_sampler * sandrune_mobile_build_sampler_chain(
    int32_t                                  n_vocab,
    const sandrune_mobile_sampler_params_t & raw_params) {
    const sandrune_mobile_sampler_params_t p = sandrune_mobile_sanitize_sampler_params(raw_params);

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf                    = true;
    llama_sampler * chain              = llama_sampler_chain_init(sparams);
    if (!chain) {
        return nullptr;
    }

    if (n_vocab > 0 && p.penalty_last_n > 0) {
        llama_sampler_chain_add(
            chain,
            llama_sampler_init_penalties(
                n_vocab,
                p.penalty_last_n,
                p.repeat_penalty,
                p.frequency_penalty,
                p.presence_penalty));
    }

    if (p.temperature <= 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        if (p.top_k > 0) {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(p.top_k));
        }
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(p.top_p, 1));
        if (p.min_p > 0.0f) {
            llama_sampler_chain_add(chain, llama_sampler_init_min_p(p.min_p, 1));
        }
        llama_sampler_chain_add(chain, llama_sampler_init_temp(p.temperature));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(p.seed));
    }

    return chain;
}

/*
 * Feeds the trailing prompt window into llama_sampler_accept() so stateful
 * penalty samplers see the prompt context before the first generated token.
 * Note: llama_sampler_sample() already calls llama_sampler_accept() internally
 * on each sampled token (src/llama-sampler.cpp), so generated tokens must not
 * be accepted a second time.
 */
inline void sandrune_mobile_accept_prompt_tokens(
    llama_sampler     * chain,
    const llama_token * tokens,
    int32_t             n_tokens,
    int32_t             penalty_last_n) {
    if (!chain || !tokens || n_tokens <= 0 || penalty_last_n <= 0) {
        return;
    }
    const int32_t start = sandrune_mobile_prompt_accept_start(n_tokens, penalty_last_n);
    for (int32_t i = start; i < n_tokens; ++i) {
        llama_sampler_accept(chain, tokens[i]);
    }
}

#endif /* defined(LLAMA_DEFAULT_SEED) */

#endif /* SANDRUNE_MOBILE_SAMPLER_H */
