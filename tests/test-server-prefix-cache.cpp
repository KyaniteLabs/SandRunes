#include "testing.h"

#include "../tools/server/server-checkpoint-policy.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-slot-sched.h"

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <list>
#include <memory>
#include <string>
#include <vector>

//
// server_prompt_cache: 2-segment SLRU + exact accounting
//

using prompt_state_list = std::list<server_prompt_cache_state>;
using prompt_state_it   = prompt_state_list::iterator;

static server_prompt make_prompt(int id, int n_tokens) {
    llama_tokens tokens;
    tokens.reserve(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        tokens.push_back(id * 1024 + i);
    }

    server_prompt prompt;
    prompt.tokens = server_tokens(tokens, false);
    return prompt;
}

static prompt_state_it find_state(server_prompt_cache & cache, int id) {
    for (auto it = cache.states.begin(); it != cache.states.end(); ++it) {
        const auto & tokens = it->prompt.tokens.get_tokens();
        if (!tokens.empty() && tokens.front() / 1024 == id) {
            return it;
        }
    }
    return cache.states.end();
}

static prompt_state_it add_state(server_prompt_cache & cache, int id, int n_tokens, size_t bytes_main, size_t bytes_dft = 0) {
    auto * state = cache.alloc(make_prompt(id, n_tokens), bytes_main, bytes_dft);
    if (state == nullptr) {
        return cache.states.end();
    }
    for (auto it = cache.states.begin(); it != cache.states.end(); ++it) {
        if (&*it == state) {
            return it;
        }
    }
    return cache.states.end();
}

static size_t protected_bytes(const server_prompt_cache & cache) {
    size_t total = 0;
    for (const auto & state : cache.states) {
        if (state.is_protected) {
            total += state.size();
        }
    }
    return total;
}

static size_t protected_tokens(const server_prompt_cache & cache) {
    size_t total = 0;
    for (const auto & state : cache.states) {
        if (state.is_protected) {
            total += state.prompt.n_tokens();
        }
    }
    return total;
}

static void test_slru_repeated_hits_survive_single_use_noise(testing & t) {
    server_prompt_cache cache(0, 0);
    cache.limit_size = 1000; // protected cap = 500 bytes

    auto shared = add_state(cache, /* id = */ 1, /* n_tokens = */ 5, /* bytes_main = */ 100);
    t.assert_true("shared state allocated", shared != cache.states.end());

    cache.note_hit(shared);
    t.assert_equal("hit_count after first hit", (uint32_t) 1, shared->hit_count);
    t.assert_true("entry stays probationary after first hit", !shared->is_protected);

    cache.note_hit(shared);
    t.assert_equal("hit_count after second hit", (uint32_t) 2, shared->hit_count);
    t.assert_true("entry is promoted on second hit", shared->is_protected);

    cache.note_hit(shared);
    t.assert_equal("hit_count after third hit", (uint32_t) 3, shared->hit_count);
    t.assert_true("entry stays protected", shared->is_protected);

    for (int i = 0; i < 40; ++i) {
        auto noise = add_state(cache, 100 + i, 5, 100);
        t.assert_true("noise state allocated", noise != cache.states.end());
        t.assert_true("new noise starts probationary", !noise->is_protected && noise->hit_count == 0);

        auto shared_it = find_state(cache, 1);
        t.assert_true("repeated entry survives single-use burst", shared_it != cache.states.end());
        t.assert_true("repeated entry remains protected", shared_it->is_protected);
        t.assert_true("protected segment within 50% cap", protected_bytes(cache) <= cache.limit_size / 2);
        t.assert_true("total cache within byte budget", cache.size() <= cache.limit_size);
    }

    t.assert_equal("cache holds capacity", (size_t) 10, cache.states.size());
    t.assert_equal("cache uses exactly its byte budget", (size_t) 1000, cache.size());
    t.assert_equal("protected cost is one entry", (size_t) 100, protected_bytes(cache));
    t.assert_equal("protected entry survived", (size_t) 3, find_state(cache, 1)->hit_count);
    t.assert_true("oldest probationary entries were evicted", find_state(cache, 100) == cache.states.end());
    t.assert_true("probationary LRU kept evicting in order", find_state(cache, 130) == cache.states.end());
    t.assert_true("next probationary entry survived", find_state(cache, 131) != cache.states.end());
    t.assert_true("newest probationary entry survived", find_state(cache, 139) != cache.states.end());

    size_t protected_entries = 0;
    for (const auto & state : cache.states) {
        if (state.is_protected) {
            ++protected_entries;
        }
    }
    t.assert_equal("only the repeated entry is protected", (size_t) 1, protected_entries);
}

static void test_slru_promotion_respects_protected_cap(testing & t) {
    server_prompt_cache cache(0, 0);
    cache.limit_size = 1000; // protected cap = 500 bytes

    for (int id = 1; id <= 9; ++id) {
        t.assert_true("state allocated", add_state(cache, id, 5, 100) != cache.states.end());
    }

    for (int id = 1; id <= 5; ++id) {
        auto it = find_state(cache, id);
        cache.note_hit(it);
        cache.note_hit(it);
    }
    t.assert_equal("five protected entries fill the byte cap", (size_t) 500, protected_bytes(cache));

    auto noise = add_state(cache, 10, 5, 100);
    t.assert_true("probationary entry allocated", noise != cache.states.end());
    t.assert_true("new live entry is probationary", !noise->is_protected);
    t.assert_equal("cache reaches the total budget", (size_t) 1000, cache.size());

    auto sixth = find_state(cache, 6);
    t.assert_true("sixth entry exists", sixth != cache.states.end());

    cache.note_hit(sixth);
    t.assert_true("one hit does not promote", !sixth->is_protected);
    t.assert_true("cap still holds after one hit", protected_bytes(cache) <= cache.limit_size / 2);

    cache.note_hit(sixth);
    t.assert_true("promotion happens on second hit", sixth->is_protected);
    t.assert_equal("demotion enforces the protected byte cap", (size_t) 500, protected_bytes(cache));

    auto oldest_protected = find_state(cache, 1);
    t.assert_true("oldest protected entry was demoted", oldest_protected != cache.states.end() && !oldest_protected->is_protected);
    t.assert_equal("demotion preserves hit_count", (uint32_t) 2, oldest_protected->hit_count);

    auto noise_after = find_state(cache, 10);
    t.assert_true("probationary entry remains live", noise_after != cache.states.end() && !noise_after->is_protected);
    t.assert_equal("promotion/demotion did not evict entries", (size_t) 10, cache.states.size());
    t.assert_equal("total memory is unchanged", (size_t) 1000, cache.size());
}

static void test_slru_token_budget_promotion_cap(testing & t) {
    server_prompt_cache cache(0, 0);
    cache.limit_tokens = 100; // protected token cap = 50

    for (int id = 1; id <= 5; ++id) {
        t.assert_true("state allocated", add_state(cache, id, 20, 10) != cache.states.end());
    }
    t.assert_equal("cache starts at the token budget", (size_t) 100, cache.n_tokens());

    for (int id = 1; id <= 2; ++id) {
        auto it = find_state(cache, id);
        cache.note_hit(it);
        cache.note_hit(it);
    }
    t.assert_equal("two protected entries stay within token cap", (size_t) 40, protected_tokens(cache));

    auto third = find_state(cache, 3);
    cache.note_hit(third);
    cache.note_hit(third);
    t.assert_true("third entry is promoted", third->is_protected);
    t.assert_true("protected tokens within 50% cap", protected_tokens(cache) <= cache.limit_tokens / 2);
    t.assert_equal("protected token cost is capped", (size_t) 40, protected_tokens(cache));

    auto first = find_state(cache, 1);
    t.assert_true("oldest protected entry demoted by token budget", first != cache.states.end() && !first->is_protected);
    t.assert_true("second protected entry retained", find_state(cache, 2)->is_protected);
    t.assert_equal("all entries remain cached", (size_t) 5, cache.states.size());
}

static void test_slru_update_demotes_when_budget_shrinks(testing & t) {
    server_prompt_cache cache(0, 0);
    cache.limit_size = 1000;

    for (int id = 1; id <= 10; ++id) {
        t.assert_true("state allocated", add_state(cache, id, 5, 100) != cache.states.end());
    }
    for (int id = 1; id <= 5; ++id) {
        auto it = find_state(cache, id);
        cache.note_hit(it);
        cache.note_hit(it);
    }
    t.assert_equal("five protected entries", (size_t) 500, protected_bytes(cache));

    cache.limit_size = 500; // protected cap = 250
    cache.update();

    t.assert_equal("update shrinks cache to new budget", (size_t) 500, cache.size());
    t.assert_equal("update leaves five entries", (size_t) 5, cache.states.size());
    t.assert_true("update enforces protected cap", protected_bytes(cache) <= cache.limit_size / 2);
    t.assert_equal("only two protected entries remain", (size_t) 200, protected_bytes(cache));
    t.assert_true("oldest protected demoted by update", !find_state(cache, 1)->is_protected);
    t.assert_true("most recent protected entries retained", find_state(cache, 4)->is_protected && find_state(cache, 5)->is_protected);
}

static void test_prompt_cache_unlimited_and_accounting(testing & t) {
    {
        server_prompt_cache unlimited(-1, 0);
        t.assert_equal("negative MiB disables byte limit", (size_t) 0, unlimited.limit_size);
        t.assert_equal("zero tokens disables token limit", (size_t) 0, unlimited.limit_tokens);

        for (int id = 1; id <= 20; ++id) {
            t.assert_true("unlimited state allocated", add_state(unlimited, id, 4, 100) != unlimited.states.end());
        }
        for (int id = 1; id <= 12; ++id) {
            auto it = find_state(unlimited, id);
            unlimited.note_hit(it);
            unlimited.note_hit(it);
        }
        t.assert_equal("unlimited cache keeps all states", (size_t) 20, unlimited.states.size());
        t.assert_equal("unlimited cache keeps all bytes", (size_t) 2000, unlimited.size());
        t.assert_equal("unlimited cache does not cap protected segment", (size_t) 1200, protected_bytes(unlimited));
        unlimited.update();
        t.assert_equal("update leaves unlimited cache intact", (size_t) 20, unlimited.states.size());
        t.assert_equal("unlimited protected entries stay protected", (size_t) 12, [&]() {
            size_t n = 0;
            for (const auto & state : unlimited.states) {
                n += state.is_protected ? 1 : 0;
            }
            return n;
        }());
    }

    {
        server_prompt_cache cache(0, 0);
        server_prompt prompt = make_prompt(77, 4);

        auto ckpt1 = std::make_shared<common_prompt_checkpoint>();
        ckpt1->data_tgt.resize(11);
        ckpt1->data_dft.resize(3);
        ckpt1->data_spec.resize(5);

        auto ckpt2 = std::make_shared<common_prompt_checkpoint>();
        ckpt2->data_tgt.resize(7);

        prompt.checkpoints.push_back(ckpt1);
        prompt.checkpoints.push_back(ckpt2);

        auto * state = cache.alloc(prompt, 70, 30);
        t.assert_true("accounting state allocated", state != nullptr);
        // main + drft + ckpt1 (11+3+5) + ckpt2 (7) = 126
        t.assert_equal("state size includes data and checkpoints", (size_t) 126, state->size());
        t.assert_equal("cache size sums state sizes", (size_t) 126, cache.size());
        t.assert_equal("cache token count sums prompt tokens", (size_t) 4, cache.n_tokens());
    }
}

//
// server_checkpoint_policy: periodic hybrid state anchors + anchor-preserving eviction
//

struct simulated_prefill_config {
    int32_t n_prompt               = 27648;
    int32_t n_batch                = 2048;
    int32_t n_ubatch               = 512;
    int32_t n_ctx_checkpoints      = 32;
    int32_t checkpoint_min_step    = 8192;
    bool    checkpoints_enabled    = true;
    bool    is_hybrid_or_recurrent = true;
    bool    has_mtmd               = false;
    int32_t n_swa                  = 0;
};

static server_prompt simulate_single_message_prefill(const simulated_prefill_config & cfg) {
    llama_tokens all_tokens;
    all_tokens.reserve(cfg.n_prompt);
    for (int32_t i = 0; i < cfg.n_prompt; ++i) {
        all_tokens.push_back(100 + (i % 10000));
    }

    server_prompt prompt;
    prompt.tokens = server_tokens({}, false);

    const int tail_guard_tokens = std::min(cfg.n_batch, 4 + cfg.n_ubatch);
    const int checkpoint_offsets[] = {4 + cfg.n_ubatch, 4};

    llama_pos mem_pos_min = -1;
    llama_pos mem_pos_max = -1;

    while (prompt.n_tokens() < cfg.n_prompt) {
        const int64_t n_tokens_batch_start = prompt.n_tokens();
        const int64_t last_ckpt_before_batch = prompt.checkpoints.empty()
                ? -1
                : prompt.checkpoints.back()->n_tokens;

        const bool batch_start_will_ckpt = server_checkpoint_policy::should_checkpoint_batch_start(
                cfg.checkpoints_enabled,
                cfg.is_hybrid_or_recurrent,
                cfg.n_ctx_checkpoints,
                cfg.checkpoint_min_step,
                cfg.has_mtmd,
                /* is_done_prompt       = */ false,
                /* is_user_start        = */ false,
                /* is_last_user_message = */ false,
                /* near_prompt_end      = */ false,
                mem_pos_min,
                n_tokens_batch_start,
                last_ckpt_before_batch);
        const int64_t effective_last_ckpt = batch_start_will_ckpt
                ? n_tokens_batch_start
                : last_ckpt_before_batch;

        int32_t batch_count = 0;
        while (prompt.n_tokens() < cfg.n_prompt && batch_count < cfg.n_batch) {
            prompt.tokens.push_back(all_tokens[prompt.n_tokens()]);
            ++batch_count;

            if (cfg.checkpoints_enabled) {
                bool should_break = false;
                for (int offset : checkpoint_offsets) {
                    const int n_last = std::min(cfg.n_batch, offset);
                    if (cfg.n_prompt == prompt.n_tokens() + n_last) {
                        should_break = true;
                        break;
                    }
                }
                if (should_break) {
                    break;
                }
            }

            if (server_checkpoint_policy::should_break_for_periodic_anchor(
                    cfg.checkpoints_enabled,
                    cfg.is_hybrid_or_recurrent,
                    cfg.n_ctx_checkpoints,
                    cfg.checkpoint_min_step,
                    cfg.has_mtmd,
                    prompt.n_tokens(),
                    cfg.n_prompt,
                    tail_guard_tokens,
                    effective_last_ckpt)) {
                break;
            }
        }

        const int64_t n_tokens_cur   = batch_count;
        const int64_t n_tokens_start = prompt.n_tokens() - n_tokens_cur;
        const bool near_prompt_end   = cfg.n_prompt < prompt.n_tokens() + cfg.n_ubatch;
        const bool is_done_prompt    = prompt.n_tokens() == cfg.n_prompt;
        const int64_t last_ckpt_cur  = prompt.checkpoints.empty()
                ? -1
                : prompt.checkpoints.back()->n_tokens;

        const bool do_ckpt = server_checkpoint_policy::should_checkpoint_batch_start(
                cfg.checkpoints_enabled,
                cfg.is_hybrid_or_recurrent && n_tokens_cur > 0,
                cfg.n_ctx_checkpoints,
                cfg.checkpoint_min_step,
                cfg.has_mtmd,
                is_done_prompt,
                /* is_user_start        = */ false,
                /* is_last_user_message = */ false,
                near_prompt_end,
                mem_pos_min,
                n_tokens_start,
                last_ckpt_cur);

        if (do_ckpt && cfg.n_ctx_checkpoints > 0) {
            for (auto it = prompt.checkpoints.begin(); it != prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_start) {
                    it = prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
            while (prompt.checkpoints.size() >= (size_t) cfg.n_ctx_checkpoints) {
                const size_t evict_idx = server_checkpoint_policy::choose_checkpoint_eviction_index(
                        prompt.checkpoints, n_tokens_start);
                auto it_evict = prompt.checkpoints.begin();
                std::advance(it_evict, evict_idx);
                prompt.checkpoints.erase(it_evict);
            }

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->id_task = 1;
            ckpt->update_pos(n_tokens_start, mem_pos_min, mem_pos_max);
            prompt.checkpoints.push_back(std::move(ckpt));
        }

        // advance simulated target memory state after llama_decode()
        const llama_pos decoded_last = (llama_pos) prompt.n_tokens() - 1;
        mem_pos_max = decoded_last;
        if (cfg.is_hybrid_or_recurrent) {
            // recurrent/hybrid live state holds only the latest recurrent position
            mem_pos_min = decoded_last;
        } else if (cfg.n_swa > 0) {
            mem_pos_min = std::max<llama_pos>(0, decoded_last - cfg.n_swa + 1);
        } else {
            mem_pos_min = 0;
        }
    }

    return prompt;
}

static std::vector<int64_t> checkpoint_token_positions(const server_prompt & prompt) {
    std::vector<int64_t> out;
    out.reserve(prompt.checkpoints.size());
    for (const auto & ckpt : prompt.checkpoints) {
        out.push_back(ckpt->n_tokens);
    }
    return out;
}

static void test_hybrid_27k_periodic_anchors_and_20k_reuse(testing & t) {
    // Direct guard tests for should_create_periodic_anchor
    t.assert_true("disabled for non-hybrid/non-recurrent",
            !server_checkpoint_policy::should_create_periodic_anchor(false, 32, 8192, false, 8192, -1));
    t.assert_true("disabled when n_ctx_checkpoints <= 0",
            !server_checkpoint_policy::should_create_periodic_anchor(true, 0, 8192, false, 8192, -1));
    t.assert_true("disabled when checkpoint_min_step <= 0 (no spam)",
            !server_checkpoint_policy::should_create_periodic_anchor(true, 32, 0, false, 512, -1));
    t.assert_true("disabled when has_mtmd is true",
            !server_checkpoint_policy::should_create_periodic_anchor(true, 32, 8192, true, 8192, -1));
    t.assert_true("disabled at token 0",
            !server_checkpoint_policy::should_create_periodic_anchor(true, 32, 8192, false, 0, -1));
    t.assert_true("disabled before first min_step boundary",
            !server_checkpoint_policy::should_create_periodic_anchor(true, 32, 8192, false, 8191, -1));
    t.assert_true("enabled at exact first 8K boundary",
            server_checkpoint_policy::should_create_periodic_anchor(true, 32, 8192, false, 8192, -1));
    t.assert_true("disabled before second 16K boundary",
            !server_checkpoint_policy::should_create_periodic_anchor(true, 32, 8192, false, 16383, 8192));
    t.assert_true("enabled at exact second 16K boundary",
            server_checkpoint_policy::should_create_periodic_anchor(true, 32, 8192, false, 16384, 8192));

    // Direct guard tests for periodic_anchor_within_window (SWA prefill skip safety)
    t.assert_true("window disabled for non-hybrid/non-recurrent",
            !server_checkpoint_policy::periodic_anchor_within_window(false, 8, 8192, 8191, 2047, -1));
    t.assert_true("window disabled when checkpoints off",
            !server_checkpoint_policy::periodic_anchor_within_window(true, 0, 8192, 8191, 2047, -1));
    t.assert_true("window disabled when step <= 0",
            !server_checkpoint_policy::periodic_anchor_within_window(true, 8, 0, 8191, 2047, -1));
    t.assert_true("outside window strictly before anchor - swa_bound",
            !server_checkpoint_policy::periodic_anchor_within_window(true, 8, 8192, 6144, 2047, -1));
    t.assert_true("inside window at exact anchor - swa_bound boundary",
            server_checkpoint_policy::periodic_anchor_within_window(true, 8, 8192, 6145, 2047, -1));
    t.assert_true("inside window right before anchor",
            server_checkpoint_policy::periodic_anchor_within_window(true, 8, 8192, 8191, 2047, -1));
    t.assert_true("outside next window after anchor checkpoint recorded",
            !server_checkpoint_policy::periodic_anchor_within_window(true, 8, 8192, 10239, 2047, 8192));
    t.assert_true("inside next window approaching second anchor",
            server_checkpoint_policy::periodic_anchor_within_window(true, 8, 8192, 14337, 2047, 8192));

    // 27K (27648 tokens = 27 * 1024) single-message hybrid prefill across aligned, unaligned, and oversized batches
    const int32_t n_prompt_27k = 27 * 1024; // 27648
    for (int32_t n_batch : {512, 2048, 3000, 16384}) {
        simulated_prefill_config cfg;
        cfg.n_prompt               = n_prompt_27k;
        cfg.n_batch                = n_batch;
        cfg.n_ubatch               = 512;
        cfg.n_ctx_checkpoints      = 32;
        cfg.checkpoint_min_step    = 8192;
        cfg.checkpoints_enabled    = true;
        cfg.is_hybrid_or_recurrent = true;

        const server_prompt prompt = simulate_single_message_prefill(cfg);
        const auto positions = checkpoint_token_positions(prompt);

        // Expect 3 periodic mid-prompt anchors (8K, 16K, 24K) + 2 tail anchors
        const std::vector<int64_t> expected = {
            8192,
            16384,
            24576,
            n_prompt_27k - std::min<int32_t>(n_batch, 4 + 512),
            n_prompt_27k - std::min<int32_t>(n_batch, 4),
        };
        t.assert_true("27K hybrid prefill creates exact 8K/16K/24K periodic + tail anchors",
                positions == expected);

        // Live recurrent state sits at the end of the 27K prompt (pos_min = n_prompt_27k - 1).
        // Suffix divergence at 20K (20480 tokens) must resume from the 16K (16384) anchor instead of token 0.
        const llama_pos live_pos_min = n_prompt_27k - 1;
        const auto reuse_20k = prompt.get_reuse(20 * 1024, /* has_new_tokens = */ true, /* n_swa = */ 0, live_pos_min);
        t.assert_true("20K divergence restores 16K checkpoint", reuse_20k.ckpt != nullptr);
        t.assert_equal("20K divergence checkpoint is 16K", (int64_t) 16384, reuse_20k.ckpt->n_tokens);
        t.assert_equal("20K divergence resumes at n_past=16384", (int32_t) 16384, reuse_20k.n_past);
        t.assert_equal("20K divergence resumes at pos_next=16384", (llama_pos) 16384, reuse_20k.pos_next);

        // Suffix divergence at 10K resumes from 8K; at 25K resumes from 24K; at 4K falls back to token 0.
        const auto reuse_10k = prompt.get_reuse(10 * 1024, true, 0, live_pos_min);
        t.assert_true("10K divergence restores 8K checkpoint", reuse_10k.ckpt != nullptr);
        t.assert_equal("10K divergence resumes at n_past=8192", (int32_t) 8192, reuse_10k.n_past);

        const auto reuse_25k = prompt.get_reuse(25 * 1024, true, 0, live_pos_min);
        t.assert_true("25K divergence restores 24K checkpoint", reuse_25k.ckpt != nullptr);
        t.assert_equal("25K divergence resumes at n_past=24576", (int32_t) 24576, reuse_25k.n_past);

        const auto reuse_4k = prompt.get_reuse(4 * 1024, true, 0, live_pos_min);
        t.assert_true("4K divergence before first anchor has no checkpoint", reuse_4k.ckpt == nullptr);
        t.assert_equal("4K divergence before first anchor starts from token 0", (int32_t) 0, reuse_4k.n_past);
    }
}

static void test_non_recurrent_models_retain_existing_behavior(testing & t) {
    const int32_t n_prompt_27k = 27 * 1024;

    // 1. Pure-KV non-SWA attention model: checkpoints are disabled, zero checkpoints created,
    //    and prefix divergence at 20K directly reuses all 20K live KV tokens.
    {
        simulated_prefill_config cfg;
        cfg.n_prompt               = n_prompt_27k;
        cfg.n_batch                = 2048;
        cfg.n_ubatch               = 512;
        cfg.n_ctx_checkpoints      = 32;
        cfg.checkpoint_min_step    = 8192;
        cfg.checkpoints_enabled    = false;
        cfg.is_hybrid_or_recurrent = false;
        cfg.n_swa                  = 0;

        const server_prompt prompt = simulate_single_message_prefill(cfg);
        t.assert_equal("pure-KV model creates zero checkpoints", (size_t) 0, prompt.checkpoints.size());

        const auto reuse_20k = prompt.get_reuse(20 * 1024, /* has_new_tokens = */ true, /* n_swa = */ 0, /* pos_min = */ 0);
        t.assert_true("pure-KV model reuses live KV without checkpoint", reuse_20k.ckpt == nullptr);
        t.assert_equal("pure-KV model keeps full 20K prefix", (int32_t) (20 * 1024), reuse_20k.n_past);
    }

    // 2. Pure-attention SWA model (checkpoints_enabled = true, is_hybrid_or_recurrent = false):
    //    no periodic mid-prompt checkpoints are added; only the two tail checkpoints remain.
    {
        simulated_prefill_config cfg;
        cfg.n_prompt               = n_prompt_27k;
        cfg.n_batch                = 2048;
        cfg.n_ubatch               = 512;
        cfg.n_ctx_checkpoints      = 32;
        cfg.checkpoint_min_step    = 8192;
        cfg.checkpoints_enabled    = true;
        cfg.is_hybrid_or_recurrent = false;
        cfg.n_swa                  = 1024;

        const server_prompt prompt = simulate_single_message_prefill(cfg);
        const auto positions = checkpoint_token_positions(prompt);
        const std::vector<int64_t> expected_tail_only = {
            n_prompt_27k - (4 + 512),
            n_prompt_27k - 4,
        };
        t.assert_true("pure-attention SWA model creates only tail checkpoints",
                positions == expected_tail_only);
    }
}

static void test_checkpoint_eviction_preserves_anchor0_and_thins_evenly(testing & t) {
    // Boundary cases for choose_checkpoint_eviction_index
    t.assert_equal("empty list returns 0",
            (size_t) 0, server_checkpoint_policy::choose_checkpoint_eviction_index(std::vector<int64_t>{}));
    t.assert_equal("single-element cap=1 returns 0",
            (size_t) 0, server_checkpoint_policy::choose_checkpoint_eviction_index(std::vector<int64_t>{8192}, 16384));
    t.assert_equal("two-element cap=2 protects index 0 and evicts index 1",
            (size_t) 1, server_checkpoint_policy::choose_checkpoint_eviction_index(std::vector<int64_t>{8192, 16384}, 24576));

    // Clustered tail checkpoints (e.g. 26484, 26996) are evicted before widely spaced prefix anchors
    {
        const std::vector<int64_t> with_tail_cluster = {8192, 16384, 24576, 26484, 26996};
        const size_t idx = server_checkpoint_policy::choose_checkpoint_eviction_index(with_tail_cluster, 32768);
        t.assert_equal("clustered tail checkpoint is evicted first", (size_t) 3, idx);
    }

    // Tie-break on tightest adjacent gap when merged spans are equal:
    // in [0, 12, 24, 48, 50, 72], i=1 (12 -> span 24, min_adj=12) and i=4 (50 -> span 24, min_adj=2)
    // tie for the global minimum merged span (24 < 36 and 24 < 26), and i=4 wins on min_adj=2.
    {
        const std::vector<int64_t> tied_span = {0, 12, 24, 48, 50, 72};
        const size_t idx = server_checkpoint_policy::choose_checkpoint_eviction_index(tied_span);
        t.assert_equal("tie-breaker evicts tightest redundant pair", (size_t) 4, idx);
    }

    // Long hybrid prefill past n_ctx_checkpoints = 8 up to 128K + tail:
    // Anchor 0 (8K) must survive every eviction and interior anchors must remain evenly spaced.
    {
        simulated_prefill_config cfg;
        cfg.n_prompt               = 132 * 1024; // 135168 (> 16 * 8192 = 131072)
        cfg.n_batch                = 2048;
        cfg.n_ubatch               = 512;
        cfg.n_ctx_checkpoints      = 8;
        cfg.checkpoint_min_step    = 8192;
        cfg.checkpoints_enabled    = true;
        cfg.is_hybrid_or_recurrent = true;

        const server_prompt prompt = simulate_single_message_prefill(cfg);
        const auto positions = checkpoint_token_positions(prompt);

        t.assert_equal("checkpoint count capped at n_ctx_checkpoints",
                (size_t) cfg.n_ctx_checkpoints, positions.size());
        t.assert_equal("anchor 0 (8K) is preserved after repeated evictions",
                (int64_t) 8192, positions.front());

        // Check interior thinning uniformity across [8K..132K]:
        // With 8 anchors spanning ~124K after anchor 0, no gap should exceed 32K (4 * min_step),
        // whereas FIFO eviction would have wiped everything below ~88K!
        int64_t max_gap = 0;
        int64_t min_interior_gap = std::numeric_limits<int64_t>::max();
        for (size_t i = 0; i + 1 < positions.size(); ++i) {
            t.assert_true("anchors remain strictly ascending", positions[i] < positions[i + 1]);
            const int64_t gap = positions[i + 1] - positions[i];
            max_gap = std::max(max_gap, gap);
            if (i + 2 < positions.size()) {
                min_interior_gap = std::min(min_interior_gap, gap);
            }
        }
        t.assert_true("interior anchors stay evenly spread (max_gap <= 32K)",
                max_gap <= 32768);
        t.assert_true("interior min gap thinned above single step (>= 16K)",
                min_interior_gap >= 16384);

        // Early prefix divergence at 12K and 30K still hits preserved early anchors instead of token 0!
        const llama_pos live_pos_min = cfg.n_prompt - 1;
        const auto reuse_12k = prompt.get_reuse(12 * 1024, true, 0, live_pos_min);
        t.assert_true("12K divergence after eviction still restores anchor 0 (8K)", reuse_12k.ckpt != nullptr);
        t.assert_equal("12K divergence resumes from 8192", (int32_t) 8192, reuse_12k.n_past);

        const auto reuse_30k = prompt.get_reuse(30 * 1024, true, 0, live_pos_min);
        t.assert_true("30K divergence after eviction restores thinned early interior anchor",
                reuse_30k.ckpt != nullptr && reuse_30k.n_past >= 24576);
    }
}

//
// server_token_cache: exact tokenization LRU
//

static size_t token_entry_bytes(const std::string & text, size_t n_tokens) {
    return sizeof(const llama_vocab *) + 2 + text.size() + sizeof(llama_token) * n_tokens;
}

static void test_token_cache_lru_bounds_and_oversize(testing & t, const llama_vocab * vocab) {
    {
        server_token_cache cache(2, 1024 * 1024, 0);

        const std::vector<llama_token> alpha_tokens = {1, 2};
        const std::vector<llama_token> beta_tokens  = {3, 4};
        const std::vector<llama_token> gamma_tokens = {5, 6};

        const size_t alpha_bytes = token_entry_bytes("alpha", alpha_tokens.size());
        const size_t beta_bytes  = token_entry_bytes("beta",  beta_tokens.size());
        const size_t gamma_bytes = token_entry_bytes("gamma", gamma_tokens.size());

        cache.insert(vocab, false, false, "alpha", alpha_tokens);
        cache.insert(vocab, false, false, "beta",  beta_tokens);
        t.assert_equal("two entries inserted", (size_t) 2, cache.n_entries());
        t.assert_equal("bytes account for both entries", alpha_bytes + beta_bytes, cache.n_bytes());

        std::vector<llama_token> out;
        t.assert_true("alpha found", cache.find(vocab, false, false, "alpha", out));
        t.assert_true("alpha ids match", out == alpha_tokens);

        cache.insert(vocab, false, false, "gamma", gamma_tokens);
        t.assert_equal("entry cap maintained", (size_t) 2, cache.n_entries());
        t.assert_true("alpha was refreshed", cache.find(vocab, false, false, "alpha", out));
        t.assert_true("beta was evicted as LRU", !cache.find(vocab, false, false, "beta", out));
        t.assert_true("gamma retained", cache.find(vocab, false, false, "gamma", out));
        t.assert_equal("bytes updated after eviction", alpha_bytes + gamma_bytes, cache.n_bytes());

        const std::vector<llama_token> gamma_new = {5, 6, 7};
        const size_t gamma_new_bytes = token_entry_bytes("gamma", gamma_new.size());
        cache.insert(vocab, false, false, "gamma", gamma_new);
        t.assert_equal("replacement does not add an entry", (size_t) 2, cache.n_entries());
        t.assert_equal("replacement updates bytes", alpha_bytes + gamma_new_bytes, cache.n_bytes());
        t.assert_true("replacement found", cache.find(vocab, false, false, "gamma", out));
        t.assert_true("replacement returns new ids", out == gamma_new);

        cache.clear();
        t.assert_equal("clear empties entry count", (size_t) 0, cache.n_entries());
        t.assert_equal("clear resets bytes", (size_t) 0, cache.n_bytes());
    }

    {
        server_token_cache cache(8, 1024 * 1024, 0);
        std::vector<llama_token> out;

        cache.insert(vocab, false, false, "same", {10});
        cache.insert(vocab, false, false, "same", {11});
        t.assert_equal("same key replaces", (size_t) 1, cache.n_entries());
        t.assert_true("replaced key found", cache.find(vocab, false, false, "same", out));
        t.assert_true("replaced key returns latest ids", out == std::vector<llama_token>{11});

        cache.insert(vocab, true,  false, "same", {12});
        cache.insert(vocab, false, true,  "same", {13});
        cache.insert(vocab, true,  true,  "same", {14});
        t.assert_equal("flags are part of the exact key", (size_t) 4, cache.n_entries());

        t.assert_true("plain found", cache.find(vocab, false, false, "same", out));
        t.assert_true("plain ids", out == std::vector<llama_token>{11});
        t.assert_true("add_special found", cache.find(vocab, true, false, "same", out));
        t.assert_true("add_special ids", out == std::vector<llama_token>{12});
        t.assert_true("parse_special found", cache.find(vocab, false, true, "same", out));
        t.assert_true("parse_special ids", out == std::vector<llama_token>{13});
        t.assert_true("both flags found", cache.find(vocab, true, true, "same", out));
        t.assert_true("both flags ids", out == std::vector<llama_token>{14});
    }

    {
        server_token_cache zero(0, 1024, 1024);
        zero.insert(vocab, false, false, "keep", {1});
        t.assert_equal("max_entries=0 rejects insert", (size_t) 0, zero.n_entries());
        t.assert_equal("max_entries=0 keeps bytes at zero", (size_t) 0, zero.n_bytes());
    }

    {
        const std::string keep = "keep";
        const size_t keep_bytes = token_entry_bytes(keep, 1);
        const size_t per_entry_cap = 40;

        server_token_cache cache(4, 1024, per_entry_cap);
        cache.insert(vocab, false, false, keep, {7});
        t.assert_equal("keep inserted", (size_t) 1, cache.n_entries());
        t.assert_equal("keep bytes", keep_bytes, cache.n_bytes());

        const std::string oversized(64, 'x');
        t.assert_true("oversized exceeds per-entry cap", token_entry_bytes(oversized, 0) > per_entry_cap);
        cache.insert(vocab, false, false, oversized, {});
        t.assert_equal("oversized insert rejected", (size_t) 1, cache.n_entries());
        t.assert_equal("oversized insert does not change bytes", keep_bytes, cache.n_bytes());
        std::vector<llama_token> out;
        t.assert_true("existing entry survives oversized insert", cache.find(vocab, false, false, keep, out));
        t.assert_true("existing ids intact after oversized insert", out == std::vector<llama_token>{7});
        t.assert_true("oversized entry not retained", !cache.find(vocab, false, false, oversized, out));
    }

    {
        // total-byte bound is smaller than the per-entry bound:
        // an entry over max_bytes but under max_entry_bytes must be rejected,
        // otherwise it can flush every existing entry before evicting itself.
        const std::string keep = "keep";
        const size_t max_bytes = token_entry_bytes(keep, 1);
        const size_t max_entry = max_bytes * 10 + 100;
        server_token_cache cache(4, max_bytes, max_entry);

        cache.insert(vocab, false, false, keep, {7});
        t.assert_equal("keep inserted under total bound", (size_t) 1, cache.n_entries());
        t.assert_equal("keep fills byte bound", max_bytes, cache.n_bytes());

        const std::string huge_text(max_bytes, 'y');
        const size_t huge_bytes = token_entry_bytes(huge_text, 0);
        t.assert_true("huge is over max_bytes", huge_bytes > max_bytes);
        t.assert_true("huge is under max_entry_bytes", huge_bytes <= max_entry);

        cache.insert(vocab, false, false, huge_text, {});
        t.assert_equal("huge insert rejected without flush", (size_t) 1, cache.n_entries());
        t.assert_equal("huge insert leaves byte count unchanged", max_bytes, cache.n_bytes());

        std::vector<llama_token> out;
        t.assert_true("keep survives huge insert", cache.find(vocab, false, false, keep, out));
        t.assert_true("keep ids intact", out == std::vector<llama_token>{7});
        t.assert_true("huge not retained", !cache.find(vocab, false, false, huge_text, out));
    }

    {
        const std::string alpha = "alpha";
        const std::string beta  = "beta";
        const std::string gamma = "gamma";
        const size_t sa = token_entry_bytes(alpha, 2);
        const size_t sb = token_entry_bytes(beta, 2);
        const size_t sg = token_entry_bytes(gamma, 2);
        const size_t max_bytes = 2 * std::max(sa, std::max(sb, sg));

        server_token_cache cache(100, max_bytes, max_bytes);
        cache.insert(vocab, false, false, alpha, {1, 2});
        cache.insert(vocab, false, false, beta,  {3, 4});
        std::vector<llama_token> out;
        t.assert_true("alpha found before byte eviction", cache.find(vocab, false, false, alpha, out));

        cache.insert(vocab, false, false, gamma, {5, 6});
        t.assert_true("byte budget respected", cache.n_bytes() <= max_bytes);
        t.assert_true("alpha retained after byte eviction", cache.find(vocab, false, false, alpha, out));
        t.assert_true("beta evicted by byte budget", !cache.find(vocab, false, false, beta, out));
        t.assert_true("gamma retained after byte eviction", cache.find(vocab, false, false, gamma, out));
        t.assert_equal("bytes equal retained entries", sa + sg, cache.n_bytes());
    }
}

static void test_tokenize_cached_exact(testing & t, const llama_vocab * vocab) {
    const std::vector<std::string> texts = {
        "",
        " ",
        "\n",
        "Hello",
        "Hello ",
        " Hello",
        "Hello world",
        "Hello, world!",
        "token",
        "ization",
        "tokenization",
        " tokenization",
        "low",
        "lower",
        " lowest",
        "a\n\nb",
        "....",
        "1234567890",
        "Hello, y'all! How are you \xf0\x9f\x98\x81 ?\xe6\x88\x91\xe6\x83\xb3\xe5\x9c\xa8" "apple\xe5\xb7\xa5\xe4\xbd\x9c" "1314151\xe5\xa4\xa9\xef\xbd\x9e",
        "<|begin_of_text|>",
        "<|begin_of_text|>Hello",
        "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
        "foo<|end_of_text|>bar",
        "caf\xc3\xa9",
        "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e",
        std::string("a\0b", 3),
    };

    // sanity-check that the special-token and add_special flags actually change tokenization
    const std::string special = "<|begin_of_text|>";
    t.assert_true("parse_special changes special tokenization",
            common_tokenize(vocab, special, false, true) != common_tokenize(vocab, special, false, false));
    t.assert_true("add_special changes tokenization",
            common_tokenize(vocab, "Hello", true, false) != common_tokenize(vocab, "Hello", false, false));

    server_token_cache cache(256, 1024 * 1024, 0);

    for (const auto & text : texts) {
        for (int flags = 0; flags < 4; ++flags) {
            const bool add_special   = (flags & 1) != 0;
            const bool parse_special = (flags & 2) != 0;

            const auto expected = common_tokenize(vocab, text, add_special, parse_special);
            const auto first    = common_tokenize_cached(cache, vocab, text, add_special, parse_special);
            const auto fresh    = common_tokenize(vocab, text, add_special, parse_special);
            const auto second   = common_tokenize_cached(cache, vocab, text, add_special, parse_special);

            t.assert_true("miss matches fresh common_tokenize", first == expected);
            t.assert_true("hit matches fresh common_tokenize", second == expected);
            t.assert_true("fresh call agrees with expected", fresh == expected);
        }
    }

    // BPE boundary: concatenated pieces must not be served from a prefix cache entry
    const std::string left  = "new";
    const std::string right = "s";
    const std::string joined = left + right;
    const auto full = common_tokenize(vocab, joined, false, false);
    auto got = common_tokenize_cached(cache, vocab, joined, false, false);
    t.assert_true("joined BPE string matches fresh", got == full);
    auto got_right = common_tokenize_cached(cache, vocab, right, false, false);
    t.assert_true("right piece matches fresh", got_right == common_tokenize(vocab, right, false, false));
    t.assert_true("joined string does not equal piece concatenation", full != [&]() {
        auto a = common_tokenize(vocab, left, false, false);
        auto b = common_tokenize(vocab, right, false, false);
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }());
    got = common_tokenize_cached(cache, vocab, joined, false, false);
    t.assert_true("joined string still exact after piece lookup", got == full);
}

static void test_tokenize_cached_bounded_exact(testing & t, const llama_vocab * vocab) {
    server_token_cache cache(2, 4096, 1024);

    for (int i = 0; i < 24; ++i) {
        const std::string text = "prompt " + std::to_string(i) + " tokenization <|eot_id|> 12345";

        const auto expected = common_tokenize(vocab, text, false, false);
        const auto first    = common_tokenize_cached(cache, vocab, text, false, false);
        const auto second   = common_tokenize_cached(cache, vocab, text, false, false);

        t.assert_true("bounded miss is exact", first == expected);
        t.assert_true("bounded hit is exact", second == expected);
        t.assert_true("entry count is bounded", cache.n_entries() <= cache.max_entries);
        t.assert_true("byte count is bounded", cache.n_bytes() <= cache.max_bytes);
    }
}

static void test_tokenize_mixed_exact(testing & t, const llama_vocab * vocab) {
    auto & global = server_token_cache_default();
    global.clear();

    const std::string str = "Hello, tokenization <|eot_id|>!";
    const auto expected_str = common_tokenize(vocab, str, true, false);
    const auto got1 = tokenize_mixed(vocab, json(str), true, false);
    const auto got2 = tokenize_mixed(vocab, json(str), true, false);
    t.assert_true("tokenize_mixed string miss exact", got1 == expected_str);
    t.assert_true("tokenize_mixed string hit exact", got2 == expected_str);

    const std::vector<std::string> parts = {"Hello", " token", "ization", "<|eot_id|>"};
    llama_tokens expected_array;
    for (size_t i = 0; i < parts.size(); ++i) {
        auto part = common_tokenize(vocab, parts[i], i == 0, false);
        expected_array.insert(expected_array.end(), part.begin(), part.end());
    }
    json arr = json::array();
    for (const auto & part : parts) {
        arr.push_back(part);
    }
    const auto got_arr1 = tokenize_mixed(vocab, arr, true, false);
    const auto got_arr2 = tokenize_mixed(vocab, arr, true, false);
    t.assert_true("tokenize_mixed array miss exact", got_arr1 == expected_array);
    t.assert_true("tokenize_mixed array hit exact", got_arr2 == expected_array);

    const std::vector<std::string> special_parts = {"<|begin_of_text|>", "Hello", "<|eot_id|>"};
    llama_tokens expected_special;
    for (size_t i = 0; i < special_parts.size(); ++i) {
        auto part = common_tokenize(vocab, special_parts[i], i == 0, true);
        expected_special.insert(expected_special.end(), part.begin(), part.end());
    }
    json arr_special = json::array();
    for (const auto & part : special_parts) {
        arr_special.push_back(part);
    }
    const auto got_special = tokenize_mixed(vocab, arr_special, true, true);
    t.assert_true("tokenize_mixed array parse_special exact", got_special == expected_special);

    global.clear();
}

static bool has_suffix(const std::string & value, const std::string & suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

int main(int argc, char ** argv) {
    std::string vocab_path = "models/ggml-vocab-llama-bpe.gguf";
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (has_suffix(arg, ".gguf")) {
            vocab_path = arg;
        } else {
            filter = arg;
        }
    }

    testing t;
    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (!filter.empty()) {
        t.set_filter(filter);
    }

    t.test("slru_repeated_hits_survive_single_use_noise", test_slru_repeated_hits_survive_single_use_noise);
    t.test("slru_promotion_respects_protected_cap", test_slru_promotion_respects_protected_cap);
    t.test("slru_token_budget_promotion_cap", test_slru_token_budget_promotion_cap);
    t.test("slru_update_demotes_when_budget_shrinks", test_slru_update_demotes_when_budget_shrinks);
    t.test("prompt_cache_unlimited_and_accounting", test_prompt_cache_unlimited_and_accounting);
    t.test("hybrid_27k_periodic_anchors_and_20k_reuse", test_hybrid_27k_periodic_anchors_and_20k_reuse);
    t.test("non_recurrent_models_retain_existing_behavior", test_non_recurrent_models_retain_existing_behavior);
    t.test("checkpoint_eviction_preserves_anchor0_and_thins_evenly", test_checkpoint_eviction_preserves_anchor0_and_thins_evenly);

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path.c_str(), mparams);
    if (model == nullptr) {
        std::cerr << "failed to load vocab model: " << vocab_path << "\n";
        llama_backend_free();
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    t.test("token_cache_lru_bounds_and_oversize", [&](testing & test) {
        test_token_cache_lru_bounds_and_oversize(test, vocab);
    });
    t.test("tokenize_cached_exact", [&](testing & test) {
        test_tokenize_cached_exact(test, vocab);
    });
    t.test("tokenize_cached_bounded_exact", [&](testing & test) {
        test_tokenize_cached_bounded_exact(test, vocab);
    });
    t.test("tokenize_mixed_exact", [&](testing & test) {
        test_tokenize_mixed_exact(test, vocab);
    });

    llama_model_free(model);
    llama_backend_free();

    return t.summary();
}
