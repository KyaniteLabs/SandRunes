#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <unordered_set>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (!it->prompt.kloop_plan_matches(prompt)) {
            continue;
        }
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        if (!it->prompt.kloop_plan_matches(prompt)) {
            ++it;
            continue;
        }
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        // protected-LRU-prefix-cache-segment: evict oldest probationary entries first,
        // keep the protected segment (shared/hot prefixes) within 50% of the byte budget
        while (!states.empty() && size() + state_size_new > limit_size) {
            evict_one(/* by_tokens = */ false, limit_size / 2);
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens            =*/ prompt.tokens.clone(),
            /*.checkpoints       =*/ prompt.checkpoints,
            /*.lora              =*/ prompt.lora,
            /*.kloop_plan_index  =*/ prompt.kloop_plan_index,
            /*.kloop_plan_digest =*/ prompt.kloop_plan_digest,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (!it->prompt.kloop_plan_matches(prompt)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other .kloop v3 plan/digest\n", it->prompt.tokens.size());
            continue;
        }

        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is copied out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        if (!it_best->prompt.kloop_plan_matches(prompt)) {
            SRV_ERR("%s", "refusing cross-plan .kloop v3 prompt cache restore\n");
            return false;
        }
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        // give the slot its own copy of the cached prompt and keep the entry in the cache:
        // protected-LRU-prefix-cache-segment keeps shared/hot prefixes available for the
        // next request instead of dropping them on the first reuse
        prompt = it_best->prompt.clone();

        note_hit(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::enforce_protected_cap(bool by_tokens, size_t protected_cap) {
    const auto cost = [by_tokens](const server_prompt_cache_state & state) -> size_t {
        return by_tokens ? (size_t) state.prompt.n_tokens() : state.size();
    };

    size_t protected_cost = 0;
    for (const auto & state : states) {
        if (state.is_protected) {
            protected_cost += cost(state);
        }
    }

    if (protected_cost > protected_cap) {
        for (auto it = states.begin(); it != states.end() && protected_cost > protected_cap; ++it) {
            if (it->is_protected) {
                it->is_protected = false;
                protected_cost -= cost(*it);
            }
        }
    }
}

// protected-LRU-prefix-cache-segment: hit accounting and promotion to the protected segment
void server_prompt_cache::note_hit(std::list<server_prompt_cache_state>::iterator it) {
    it->hit_count++;

    // a prefix that served at least two requests is worth protecting from one-off noise
    if (!it->is_protected && it->hit_count >= 2) {
        it->is_protected = true;
    }

    // refresh recency: the reused entry becomes the MRU back of the list
    states.splice(states.end(), states, it);

    // promotions must respect the same protected cap as eviction; otherwise a burst of
    // shared prefixes could leave no protected memory for live probationary entries
    if (limit_size > 0) {
        enforce_protected_cap(/* by_tokens = */ false, limit_size / 2);
    }
    if (limit_tokens > 0) {
        const size_t n_tok        = n_tokens();
        const size_t size_bytes   = size();
        const float  size_per_tok = std::max<float>(1.0f, float(size_bytes) / (std::max<size_t>(1, n_tok)));
        const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size / size_per_tok) : limit_tokens;
        enforce_protected_cap(/* by_tokens = */ true, limit_tokens_cur / 2);
    }
}

// protected-LRU-prefix-cache-segment: erase one entry under the SLRU policy
bool server_prompt_cache::evict_one(bool by_tokens, size_t protected_cap) {
    if (states.empty()) {
        return false;
    }

    // the protected segment may not exceed its cap: demote the oldest protected entries first
    enforce_protected_cap(by_tokens, protected_cap);

    // evict the oldest probationary entry; fall back to the oldest protected entry
    auto victim = states.end();
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (!it->is_protected) {
            victim = it;
            break;
        }
    }
    if (victim == states.end()) {
        victim = states.begin();
    }

    SRV_WRN(" - cache limit reached, removing %s entry (size = %.3f MiB)\n",
            victim->is_protected ? "protected" : "probationary",
            victim->size() / (1024.0 * 1024.0));

    states.erase(victim);

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        // protected-LRU-prefix-cache-segment: SLRU eviction, protected segment capped at 50%
        while (!states.empty() && size() > limit_size) {
            evict_one(/* by_tokens = */ false, limit_size / 2);
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        // protected-LRU-prefix-cache-segment: SLRU eviction on the token budget as well
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            evict_one(/* by_tokens = */ true, limit_tokens_cur / 2);
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(
        const std::vector<server_slot_info> & slots,
        size_t n_slots_needed,
        int exclude_id_slot,
        int32_t required_kloop_plan = -1) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot &&
            (required_kloop_plan < 0 || slot.kloop_plan_index == required_kloop_plan)) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

static void hash_append_u32(std::string & buf, uint32_t v) {
    char tmp[4];
    std::memcpy(tmp, &v, sizeof(tmp));
    buf.append(tmp, sizeof(tmp));
}

static void hash_append_u64(std::string & buf, uint64_t v) {
    char tmp[8];
    std::memcpy(tmp, &v, sizeof(tmp));
    buf.append(tmp, sizeof(tmp));
}

static void hash_append_str(std::string & buf, const std::string & s) {
    hash_append_u64(buf, static_cast<uint64_t>(s.size()));
    buf.append(s.data(), s.size());
}

bool server_slot_sched::is_lora_persistable(const std::vector<common_adapter_lora_info> & lora) {
    for (const auto & item : lora) {
        if (item.path.empty()) {
            return false;
        }
    }
    return true;
}

std::string server_slot_sched::compute_policy_fingerprint(
        const std::vector<common_adapter_lora_info> & lora,
        int32_t                                       kloop_plan_index,
        const std::array<uint8_t, 32> &               kloop_plan_digest) const {
    std::string material;
    material.reserve(128 + lora.size() * 64);
    hash_append_str(material, model_fingerprint);
    hash_append_str(material, kv_policy_fingerprint);
    hash_append_str(material, rope_fingerprint);
    hash_append_u32(material, static_cast<uint32_t>(kloop_plan_index));
    if (kloop_plan_index >= 0) {
        material.append(reinterpret_cast<const char *>(kloop_plan_digest.data()), kloop_plan_digest.size());
    }

    // Never hash process-local llama_adapter_lora * pointer addresses.
    // Canonicalize by sorting stable metadata tuples (path, task_name, prompt_prefix, scale_bits).
    struct canonical_lora {
        std::string path;
        std::string task_name;
        std::string prompt_prefix;
        uint32_t    scale_bits = 0;
    };
    std::vector<canonical_lora> sorted_lora;
    sorted_lora.reserve(lora.size());
    for (const auto & item : lora) {
        float norm_scale = item.scale == 0.0f ? 0.0f : item.scale;
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &norm_scale, sizeof(scale_bits));
        sorted_lora.push_back({
            item.path,
            item.task_name,
            item.prompt_prefix,
            scale_bits,
        });
    }
    std::sort(sorted_lora.begin(), sorted_lora.end(), [](const canonical_lora & a, const canonical_lora & b) {
        return std::tie(a.path, a.task_name, a.prompt_prefix, a.scale_bits) <
               std::tie(b.path, b.task_name, b.prompt_prefix, b.scale_bits);
    });

    hash_append_u64(material, static_cast<uint64_t>(sorted_lora.size()));
    for (const auto & item : sorted_lora) {
        hash_append_str(material, item.path);
        hash_append_str(material, item.task_name);
        hash_append_str(material, item.prompt_prefix);
        hash_append_u32(material, item.scale_bits);
    }
    return server_prefix_index::hash_to_hex(server_prefix_index::hash_string(material));
}

server_prefix_fingerprints server_slot_sched::make_snapshot_fingerprints(
        const std::vector<common_adapter_lora_info> & lora,
        int32_t                                       kloop_plan_index,
        const std::array<uint8_t, 32> &               kloop_plan_digest) const {
    std::string kv_fp = kv_policy_fingerprint;
    kv_fp.push_back('|');
    kv_fp += compute_policy_fingerprint(lora, kloop_plan_index, kloop_plan_digest);

    server_prefix_fingerprints fps;
    fps.model_fingerprint     = model_fingerprint.empty() ? "default-model" : model_fingerprint;
    fps.kv_policy_fingerprint = std::move(kv_fp);
    fps.rope_fingerprint      = rope_fingerprint.empty() ? "default-rope" : rope_fingerprint;
    return fps;
}

void server_slot_sched::record_cached_prefix(const server_prompt & prompt, size_t state_bytes) const {
    if (!enable_radix_prefix && !enable_prefix_snapshots) {
        return;
    }
    if (prompt.tokens.empty() || prompt.tokens.has_mtmd) {
        return;
    }

    const auto & toks = prompt.tokens.get_tokens();
    const std::string policy_fp = compute_policy_fingerprint(
            prompt.lora, prompt.kloop_plan_index, prompt.kloop_plan_digest);

    std::vector<server_radix_tree::kv_block_id_t> radix_block_ids;
    if (enable_radix_prefix && radix_tree.is_valid()) {
        const size_t blk_size = radix_tree.block_size();
        const size_t n_blocks = toks.size() / blk_size;
        if (n_blocks > 0) {
            const auto existing = radix_tree.peek_prefix(toks, policy_fp);
            const size_t reused = std::min(existing.matched_blocks(), n_blocks);
            radix_block_ids.reserve(n_blocks);
            for (size_t i = 0; i < reused; ++i) {
                radix_block_ids.push_back(existing.kv_block_ids[i]);
            }
            for (size_t i = reused; i < n_blocks; ++i) {
                radix_block_ids.push_back(next_radix_block_id++);
            }
            const auto ins = radix_tree.insert(toks, radix_block_ids, policy_fp);
            if (ins.ok && radix_tree.total_blocks() > radix_tree.max_blocks()) {
                radix_tree.evict_to_budget();
            }
        }
    }

    if (enable_prefix_snapshots) {
        const size_t eff_max_snapshots = max_snapshots > 0 ? max_snapshots : k_default_max_snapshots;
        const size_t eff_max_bytes = snapshot_store.max_bytes() > 0
                ? snapshot_store.max_bytes()
                : k_default_max_snapshot_bytes;
        if (snapshot_store.max_bytes() == 0) {
            snapshot_store.set_max_bytes(eff_max_bytes);
        }
        if (state_bytes > eff_max_bytes) {
            return;
        }

        const uint64_t tok_hash = server_prefix_snapshot_store::compute_token_hash(toks);
        const std::string snap_key = policy_fp + ":" + std::to_string(tok_hash) + ":" + std::to_string(toks.size());
        const auto existing_it = snapshot_index.find(snap_key);
        if (existing_it != snapshot_index.end()) {
            const auto * snap = snapshot_store.find_snapshot(existing_it->second);
            if (snap != nullptr && snap->tokens == toks) {
                return;
            }
            if (snap == nullptr) {
                snapshot_keys_by_id.erase(existing_it->second);
                snapshot_index.erase(existing_it);
            }
        }

        auto erase_snapshot_key = [&](uint64_t old_id) {
            const auto key_it = snapshot_keys_by_id.find(old_id);
            if (key_it != snapshot_keys_by_id.end()) {
                const auto idx_it = snapshot_index.find(key_it->second);
                if (idx_it != snapshot_index.end() && idx_it->second == old_id) {
                    snapshot_index.erase(idx_it);
                }
                snapshot_keys_by_id.erase(key_it);
            }
        };

        auto prune_dead_keys = [&]() {
            for (auto it = snapshot_keys_by_id.begin(); it != snapshot_keys_by_id.end();) {
                if (snapshot_store.find_snapshot(it->first) == nullptr) {
                    const auto idx_it = snapshot_index.find(it->second);
                    if (idx_it != snapshot_index.end() && idx_it->second == it->first) {
                        snapshot_index.erase(idx_it);
                    }
                    it = snapshot_keys_by_id.erase(it);
                } else {
                    ++it;
                }
            }
        };

        // Enforce both finite snapshot count cap and byte cap before inserting.
        while (snapshot_store.snapshot_count() >= eff_max_snapshots ||
               snapshot_store.total_bytes() > eff_max_bytes - state_bytes) {
            bool evicted_one = false;
            while (!snapshot_fifo.empty()) {
                const uint64_t old_id = snapshot_fifo.front();
                snapshot_fifo.pop_front();
                if (snapshot_store.find_snapshot(old_id) == nullptr) {
                    erase_snapshot_key(old_id);
                    continue;
                }
                snapshot_store.drop_snapshot(old_id);
                erase_snapshot_key(old_id);
                evicted_one = true;
                break;
            }
            if (!evicted_one) {
                if (snapshot_store.total_bytes() > eff_max_bytes - state_bytes) {
                    snapshot_store.evict_to_budget(eff_max_bytes - state_bytes);
                    prune_dead_keys();
                }
                if (snapshot_store.snapshot_count() >= eff_max_snapshots ||
                    snapshot_store.total_bytes() > eff_max_bytes - state_bytes) {
                    return;
                }
            }
        }

        const auto fps = make_snapshot_fingerprints(
                prompt.lora, prompt.kloop_plan_index, prompt.kloop_plan_digest);
        std::vector<int64_t> snap_blocks = radix_block_ids;
        if (snap_blocks.empty()) {
            const size_t n_blk = std::max<size_t>(1, (toks.size() + 15) / 16);
            snap_blocks.reserve(n_blk);
            for (size_t i = 0; i < n_blk; ++i) {
                snap_blocks.push_back(next_snapshot_block_id++);
            }
        }
        const uint64_t sid = snapshot_store.create_snapshot(
                0, toks, snap_blocks, fps, recurrent_state_tag, state_bytes);
        if (sid != 0) {
            const auto prev_it = snapshot_index.find(snap_key);
            if (prev_it != snapshot_index.end()) {
                snapshot_keys_by_id.erase(prev_it->second);
            }
            snapshot_index[snap_key] = sid;
            snapshot_keys_by_id[sid] = snap_key;
            snapshot_fifo.push_back(sid);
        }
    }
}

void server_slot_sched::reset_prefix_state() const {
    const int32_t blk_size = radix_tree.block_size() > 0 ? static_cast<int32_t>(radix_tree.block_size()) : 16;
    const size_t  max_blks = radix_tree.max_blocks() > 0 ? radix_tree.max_blocks() : 4096;
    const size_t  eff_max_bytes = snapshot_store.max_bytes() > 0
            ? snapshot_store.max_bytes()
            : k_default_max_snapshot_bytes;
    radix_tree = server_radix_tree(blk_size, max_blks);
    snapshot_store = server_prefix_snapshot_store(eff_max_bytes);
    snapshot_index.clear();
    snapshot_keys_by_id.clear();
    snapshot_fifo.clear();
    radix_hits             = 0;
    radix_matched_blocks   = 0;
    radix_kv_copied_tokens = 0;
    cache_sched_hits       = 0;
    snapshot_hits          = 0;
    next_radix_block_id    = 0;
    next_snapshot_block_id = 0;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // a new request would take the cells that a paused request needs to resume, so it waits
    // in .kloop v3 auto mode each tier owns a separate KV cache, so only check the task's tier
    for (const auto & slot : slots) {
        if (slot.is_paused && (task.kloop_plan_index < 0 || slot.kloop_plan_index == task.kloop_plan_index)) {
            return {};
        }
    }

    // opt-in KV-01 radix prefix lookup and KV-08 snapshot lookup tracking
    const bool has_text_tokens = !task.tokens.empty() && !task.tokens.has_mtmd;
    std::string req_policy_fp;
    if ((enable_radix_prefix || enable_cache_sched || enable_prefix_snapshots) && has_text_tokens) {
        req_policy_fp = compute_policy_fingerprint(lora, task.kloop_plan_index, task.kloop_plan_digest);
    }
    if (enable_radix_prefix && has_text_tokens && radix_tree.is_valid()) {
        const auto match = radix_tree.match_prefix(task.tokens.get_tokens(), req_policy_fp);
        if (match.matched_tokens > 0) {
            radix_hits++;
            radix_matched_blocks += match.matched_blocks();
        }
    }
    if (enable_prefix_snapshots && has_text_tokens && !snapshot_index.empty()) {
        const auto & req_toks = task.tokens.get_tokens();
        const uint64_t tok_hash = server_prefix_snapshot_store::compute_token_hash(req_toks);
        const std::string snap_key = req_policy_fp + ":" + std::to_string(tok_hash) + ":" + std::to_string(req_toks.size());
        const auto snap_it = snapshot_index.find(snap_key);
        if (snap_it != snapshot_index.end()) {
            if (snapshot_store.find_snapshot(snap_it->second) == nullptr) {
                snapshot_keys_by_id.erase(snap_it->second);
                snapshot_index.erase(snap_it);
            } else {
                const auto fps = make_snapshot_fingerprints(lora, task.kloop_plan_index, task.kloop_plan_digest);
                const auto rplan = snapshot_store.restore_plan(snap_it->second, req_toks, fps);
                if (rplan.ok && rplan.matched_tokens > 0) {
                    snapshot_hits++;
                }
            }
        }
    }

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            if (task.kloop_plan_index >= 0 && ret->kloop_plan_index != task.kloop_plan_index) {
                SLT_WRN(*ret, "requested slot %d belongs to .kloop v3 plan %d, incompatible with task plan %d\n",
                        ret->id, ret->kloop_plan_index, task.kloop_plan_index);
                return {};
            }

            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // opt-in SV-02 cache-aware slot scoring (falls back to existing logic if unavailable)
    bool selected_by_cache_sched = false;
    if (ret == nullptr && enable_cache_sched && has_text_tokens &&
            task.type == SERVER_TASK_TYPE_COMPLETION && task.params.cache_prompt && !task.is_stateless()) {
        server_cache_sched_config eff_cfg = cache_sched_config;
        eff_cfg.allow_busy_slot_wait = false;

        std::string cfg_err;
        if (server_cache_aware_scheduler::validate_config(eff_cfg, cfg_err)) {
            server_cache_request creq;
            creq.prompt_tokens      = task.tokens.get_tokens();
            creq.policy_fingerprint = req_policy_fp;
            creq.priority           = 0;

            std::vector<server_cache_slot_candidate> candidates;
            candidates.reserve(slots.size());
            for (const auto & slot : slots) {
                if (slot.is_processing || slot.prompt == nullptr) {
                    continue;
                }
                if (task.kloop_plan_index >= 0 && slot.kloop_plan_index != task.kloop_plan_index) {
                    continue;
                }

                server_cache_slot_candidate cand;
                cand.slot_id       = slot.id;
                cand.is_busy       = false;
                cand.last_used_seq = slot.t_last_used;

                const bool lora_ok = !lora_should_clear_cache(slot.prompt->lora, lora);
                const bool kloop_ok = (slot.prompt->kloop_plan_index == task.kloop_plan_index) &&
                                      (task.kloop_plan_index < 0 || slot.prompt->kloop_plan_digest == task.kloop_plan_digest);
                const bool text_ok = !slot.prompt->tokens.has_mtmd;

                if (lora_ok && kloop_ok && text_ok && !slot.prompt->tokens.empty()) {
                    cand.cached_tokens      = slot.prompt->tokens.get_tokens();
                    cand.policy_fingerprint = req_policy_fp;
                } else {
                    if (text_ok && !slot.prompt->tokens.empty()) {
                        cand.cached_tokens = slot.prompt->tokens.get_tokens();
                    }
                    // force 0 saved tokens on LoRA or .kloop v3 mismatch while keeping eviction cost
                    cand.policy_fingerprint = compute_policy_fingerprint(
                            slot.prompt->lora, slot.prompt->kloop_plan_index, slot.prompt->kloop_plan_digest);
                    if (cand.policy_fingerprint == req_policy_fp) {
                        cand.policy_fingerprint.append(":isolated");
                    }
                }
                candidates.push_back(std::move(cand));
            }

            if (!candidates.empty()) {
                server_cache_aware_scheduler sched(eff_cfg);
                const auto decision = sched.choose_slot(creq, candidates);
                if (decision.status == server_cache_sched_status::ok &&
                    decision.action == server_cache_dispatch_action::dispatch_now) {
                    for (const auto & slot : slots) {
                        if (slot.id == decision.slot_id) {
                            ret = &slot;
                            break;
                        }
                    }
                    if (ret != nullptr) {
                        selected_by_cache_sched = true;
                        if (decision.score.prefill_tokens_saved > 0) {
                            cache_sched_hits++;
                        }
                        const float f_keep = ret->prompt->tokens.size() > 0
                                ? static_cast<float>(decision.score.prefill_tokens_saved) / ret->prompt->tokens.size()
                                : 0.0f;
                        if (decision.score.prefill_tokens_saved == 0 || f_keep < 0.5f) {
                            update_cache = true;
                        }
                        SLT_INF(*ret, "selected slot by cache-sched, saved = %" PRId64 ", total_cost = %.4f\n",
                                decision.score.prefill_tokens_saved, decision.score.total_cost);
                    }
                }
            }
        }
    }

    // find the slot that has at least n% prompt similarity
    // preserve main's exact behavior when cache_sched did not pick a slot (including
    // explicit id_slot selection with dissimilar prompts and nonzero similarity threshold)
    if (!selected_by_cache_sched && slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }
            if (task.kloop_plan_index >= 0 && slot.kloop_plan_index != task.kloop_plan_index) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1, task.kloop_plan_index);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank) or run their own decode loop (TTS, realtime)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child() || slot.task->n_tokens_shared > 0) {
        return false;
    }

    // the tokens before the invocation of an aLoRA are processed without the adapter, the recompute does not
    if (slot.is_alora) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return slot.is_text_only;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing || slot.audio_wait) {
        return false;
    }

    // they drive their own decode loop and may stay open, nothing is gained by waiting for them
    if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    bool found_failed = false;
    int32_t target_kloop_plan = -1;
    for (const auto & slot : slots) {
        if (slot.id == id_failed) {
            target_kloop_plan = slot.kloop_plan_index;
            found_failed = true;
            break;
        }
    }
    if (!found_failed) {
        return -1;
    }

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (slot.kloop_plan_index != target_kloop_plan) {
            continue;
        }

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            if (slot.kloop_plan_index != target_kloop_plan) {
                return false;
            }
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    // a request that recomputes is going to hold all of its tokens again
    int64_t n_others = 0;

    for (const auto & other : slots) {
        if (other.kloop_plan_index != slot->kloop_plan_index) {
            continue;
        }
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += (other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}

//
// SV-05 helper
//

std::vector<server_spec_draft_decision> sandrune_apply_spec_sched_plan(
        const std::vector<int32_t> &   requested_slot_ids,
        const server_spec_batch_plan & plan) {
    std::vector<server_spec_draft_decision> out;
    out.reserve(requested_slot_ids.size());

    if (!plan.ok) {
        return out;
    }

    std::unordered_set<int32_t> deferred(plan.deferred_ids.begin(), plan.deferred_ids.end());
    std::unordered_map<int32_t, const server_spec_batch_entry *> entry_by_slot;
    entry_by_slot.reserve(plan.entries.size());
    for (const auto & e : plan.entries) {
        if (e.slot_id >= 0) {
            entry_by_slot[e.slot_id] = &e;
        }
    }

    for (int32_t slot_id : requested_slot_ids) {
        server_spec_draft_decision dec;
        dec.slot_id = slot_id;
        if (slot_id < 0 || deferred.count(slot_id) > 0) {
            dec.spec_draft_suppressed = true;
            dec.n_max_override        = -1;
            out.push_back(dec);
            continue;
        }
        const auto it = entry_by_slot.find(slot_id);
        if (it == entry_by_slot.end() || it->second == nullptr || it->second->scheduled_draft <= 0) {
            // Zero-grant or omitted slots must NOT pass n_max = 0 (drafters treat 0 as uncapped).
            dec.spec_draft_suppressed = true;
            dec.n_max_override        = -1;
            out.push_back(dec);
            continue;
        }
        dec.spec_draft_suppressed = false;
        dec.n_max_override        = it->second->clamped ? it->second->scheduled_draft : -1;
        out.push_back(dec);
    }

    return out;
}

//
// KV-07 MLA geometry helper
//

sandrune_mla_geometry sandrune_resolve_mla_geometry(
        int32_t n_head,
        int32_t n_embd_head_k,
        int32_t n_embd_head_v,
        int32_t kv_lora_rank,
        int32_t key_len_mla,
        int32_t val_len_mla,
        int32_t rope_dim,
        int32_t n_ctx) {
    sandrune_mla_geometry out;
    if (kv_lora_rank <= 0) {
        out.error = "model is not MLA (missing or non-positive kv_lora_rank)";
        return out;
    }
    if ((key_len_mla > 0) != (val_len_mla > 0)) {
        out.error = "inconsistent MLA metadata: key_length_mla and value_length_mla must both be set or unset";
        return out;
    }
    if (n_head <= 0 || n_ctx <= 0) {
        out.error = "invalid n_head or n_ctx";
        return out;
    }
    const int32_t d_k_mla = key_len_mla > 0 ? key_len_mla : n_embd_head_k;
    const int32_t d_v_mla = val_len_mla > 0 ? val_len_mla : n_embd_head_v;
    if (d_k_mla <= 0 || d_v_mla <= 0) {
        out.error = "invalid MLA head dimensions";
        return out;
    }
    // Decoupled RoPE width comes from <arch>.rope.dimension_count, never attention.key_length_mla.
    if (rope_dim <= 0 || rope_dim >= d_k_mla) {
        out.error = "missing or invalid decoupled rope.dimension_count for MLA model";
        return out;
    }

    out.valid        = true;
    out.d_k_nope     = d_k_mla - rope_dim;
    out.d_v_mla      = d_v_mla;
    out.kv_lora_rank = kv_lora_rank;
    out.d_r          = rope_dim;
    return out;
}

//
// server_prefix_sidecar
//

namespace {

constexpr uint8_t k_sidecar_magic[8]   = { 'S', 'R', 'P', 'M', '0', '0', '0', '1' };
constexpr size_t  k_sidecar_header_sz  = 16; // magic(8) + version(4) + count(4)
constexpr size_t  k_sidecar_trailer_sz = 32; // SHA-256
constexpr size_t  k_sidecar_fixed_sz   = 2 + 32 * 3 + 4 + 32 + 4; // fn_len + 3 hashes + plan_idx + digest + tok_count

std::atomic<uint64_t> g_sidecar_tmp_seq{0};

void sc_append_u16_le(std::vector<uint8_t> & buf, uint16_t v) {
    buf.push_back(uint8_t(v & 0xffu));
    buf.push_back(uint8_t((v >> 8) & 0xffu));
}

void sc_append_u32_le(std::vector<uint8_t> & buf, uint32_t v) {
    for (size_t i = 0; i < 4; ++i) {
        buf.push_back(uint8_t((v >> (i * 8u)) & 0xffu));
    }
}

bool sc_read_u16_le(const uint8_t * data, size_t len, size_t & offset, uint16_t & out) {
    if (len < offset || len - offset < 2) {
        return false;
    }
    out = uint16_t(data[offset]) | (uint16_t(data[offset + 1]) << 8);
    offset += 2;
    return true;
}

bool sc_read_u32_le(const uint8_t * data, size_t len, size_t & offset, uint32_t & out) {
    if (len < offset || len - offset < 4) {
        return false;
    }
    out = 0;
    for (size_t i = 0; i < 4; ++i) {
        out |= uint32_t(data[offset + i]) << (i * 8u);
    }
    offset += 4;
    return true;
}

bool sc_write_atomic(const std::filesystem::path & path, const std::vector<uint8_t> & bytes) {
    if (path.empty()) {
        return false;
    }
#ifdef _WIN32
    const uint64_t pid = static_cast<uint64_t>(_getpid());
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t seq = g_sidecar_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path tmp_path = path.string() + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
        HANDLE h = CreateFileW(tmp_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_FILE_EXISTS) {
                continue;
            }
            return false;
        }
        size_t written = 0;
        bool ok = true;
        while (written < bytes.size()) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes.size() - written, 1u << 24));
            DWORD out = 0;
            if (!WriteFile(h, bytes.data() + written, chunk, &out, nullptr) || out == 0) {
                ok = false;
                break;
            }
            written += out;
        }
        if (ok && !FlushFileBuffers(h)) {
            ok = false;
        }
        if (!CloseHandle(h)) {
            ok = false;
        }
        if (!ok) {
            DeleteFileW(tmp_path.c_str());
            return false;
        }
        if (!MoveFileExW(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            DeleteFileW(tmp_path.c_str());
            return false;
        }
        return true;
    }
    return false;
#else
    const std::filesystem::path parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    const uint64_t pid = static_cast<uint64_t>(getpid());
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t seq = g_sidecar_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path tmp_path = path.string() + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
        int fd = -1;
        do {
            fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        } while (fd < 0 && errno == EINTR);
        if (fd < 0) {
            if (errno == EEXIST) {
                continue;
            }
            return false;
        }
        size_t written = 0;
        bool ok = true;
        while (written < bytes.size()) {
            const ssize_t n = write(fd, bytes.data() + written, bytes.size() - written);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                ok = false;
                break;
            }
            if (n == 0) {
                ok = false;
                break;
            }
            written += static_cast<size_t>(n);
        }
        if (ok) {
            int rc = 0;
            do {
                rc = fsync(fd);
            } while (rc < 0 && errno == EINTR);
            if (rc != 0) {
                ok = false;
            }
        }
        int close_rc = 0;
        do {
            close_rc = close(fd);
        } while (close_rc < 0 && errno == EINTR);
        if (close_rc != 0) {
            ok = false;
        }
        if (!ok) {
            unlink(tmp_path.c_str());
            return false;
        }
        if (rename(tmp_path.c_str(), path.c_str()) != 0) {
            unlink(tmp_path.c_str());
            return false;
        }
        int dir_fd = -1;
        do {
            dir_fd = open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        } while (dir_fd < 0 && errno == EINTR);
        if (dir_fd >= 0) {
            int rc = 0;
            do {
                rc = fsync(dir_fd);
            } while (rc < 0 && errno == EINTR);
            do {
                rc = close(dir_fd);
            } while (rc < 0 && errno == EINTR);
        }
        return true;
    }
    return false;
#endif
}

server_prefix_sidecar::status sc_read_bounded(
        const std::filesystem::path & path,
        uint64_t max_bytes,
        std::vector<uint8_t> & out) {
    out.clear();
    if (path.empty()) {
        return server_prefix_sidecar::status::io_error;
    }
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        if (GetLastError() == ERROR_FILE_NOT_FOUND) {
            return server_prefix_sidecar::status::not_found;
        }
        return server_prefix_sidecar::status::io_error;
    }
    LARGE_INTEGER sz = {};
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0) {
        CloseHandle(h);
        return server_prefix_sidecar::status::io_error;
    }
    if (static_cast<uint64_t>(sz.QuadPart) > max_bytes) {
        CloseHandle(h);
        return server_prefix_sidecar::status::corrupt_format;
    }
    out.resize(static_cast<size_t>(sz.QuadPart));
    size_t offset = 0;
    while (offset < out.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(out.size() - offset, 1u << 24));
        DWORD n = 0;
        if (!ReadFile(h, out.data() + offset, chunk, &n, nullptr) || n == 0) {
            CloseHandle(h);
            out.clear();
            return server_prefix_sidecar::status::io_error;
        }
        offset += n;
    }
    CloseHandle(h);
    return server_prefix_sidecar::status::ok;
#else
    int fd = -1;
    do {
        fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        return errno == ENOENT
                ? server_prefix_sidecar::status::not_found
                : server_prefix_sidecar::status::io_error;
    }
    struct stat st = {};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return server_prefix_sidecar::status::io_error;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (file_size > max_bytes) {
        close(fd);
        return server_prefix_sidecar::status::corrupt_format;
    }
    out.resize(static_cast<size_t>(file_size));
    size_t offset = 0;
    while (offset < out.size()) {
        const ssize_t n = read(fd, out.data() + offset, out.size() - offset);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            out.clear();
            return server_prefix_sidecar::status::io_error;
        }
        if (n == 0) {
            break;
        }
        offset += static_cast<size_t>(n);
    }
    close(fd);
    if (offset != out.size()) {
        out.clear();
        return server_prefix_sidecar::status::truncated_file;
    }
    return server_prefix_sidecar::status::ok;
#endif
}

} // namespace

const char * server_prefix_sidecar::status_to_str(status s) {
    switch (s) {
        case status::ok:                return "ok";
        case status::not_found:         return "not_found";
        case status::corrupt_format:    return "corrupt_format";
        case status::truncated_file:    return "truncated_file";
        case status::version_mismatch:  return "version_mismatch";
        case status::checksum_mismatch: return "checksum_mismatch";
        case status::invalid_entry:     return "invalid_entry";
        case status::io_error:          return "io_error";
    }
    return "unknown";
}

bool server_prefix_sidecar::put(const entry & e) {
    if (!server_prefix_index::is_valid_slot_filename(e.slot_filename)) {
        return false;
    }
    if (e.tokens.empty() || e.tokens.size() > k_max_tokens_entry) {
        return false;
    }
    if (entries_.find(e.slot_filename) == entries_.end() && entries_.size() >= k_max_entries) {
        return false;
    }
    entries_[e.slot_filename] = e;
    return true;
}

const server_prefix_sidecar::entry * server_prefix_sidecar::find(const std::string & slot_filename) const {
    const auto it = entries_.find(slot_filename);
    return it == entries_.end() ? nullptr : &it->second;
}

bool server_prefix_sidecar::remove(const std::string & slot_filename) {
    return entries_.erase(slot_filename) > 0;
}

void server_prefix_sidecar::clear() {
    entries_.clear();
}

server_prefix_sidecar::status server_prefix_sidecar::save(const std::filesystem::path & path) const {
    if (path.empty()) {
        return status::io_error;
    }
    if (entries_.size() > k_max_entries) {
        return status::invalid_entry;
    }

    std::vector<const entry *> sorted;
    sorted.reserve(entries_.size());
    size_t est = k_sidecar_header_sz + k_sidecar_trailer_sz;
    for (const auto & kv : entries_) {
        if (!server_prefix_index::is_valid_slot_filename(kv.second.slot_filename) ||
            kv.second.tokens.empty() || kv.second.tokens.size() > k_max_tokens_entry) {
            return status::invalid_entry;
        }
        sorted.push_back(&kv.second);
        est += k_sidecar_fixed_sz + kv.second.slot_filename.size() + kv.second.tokens.size() * 4;
        if (est > k_max_file_bytes) {
            return status::invalid_entry;
        }
    }
    std::sort(sorted.begin(), sorted.end(), [](const entry * a, const entry * b) {
        return a->slot_filename < b->slot_filename;
    });

    std::vector<uint8_t> buf;
    buf.reserve(est);
    buf.insert(buf.end(), k_sidecar_magic, k_sidecar_magic + sizeof(k_sidecar_magic));
    sc_append_u32_le(buf, k_format_version);
    sc_append_u32_le(buf, static_cast<uint32_t>(sorted.size()));

    for (const entry * e : sorted) {
        sc_append_u16_le(buf, static_cast<uint16_t>(e->slot_filename.size()));
        buf.insert(buf.end(), e->slot_filename.begin(), e->slot_filename.end());
        buf.insert(buf.end(), e->key_fp.model.begin(), e->key_fp.model.end());
        buf.insert(buf.end(), e->key_fp.kv_policy.begin(), e->key_fp.kv_policy.end());
        buf.insert(buf.end(), e->key_fp.rope.begin(), e->key_fp.rope.end());
        sc_append_u32_le(buf, static_cast<uint32_t>(e->kloop_plan_index));
        buf.insert(buf.end(), e->kloop_plan_digest.begin(), e->kloop_plan_digest.end());
        sc_append_u32_le(buf, static_cast<uint32_t>(e->tokens.size()));
        for (int32_t tok : e->tokens) {
            sc_append_u32_le(buf, static_cast<uint32_t>(tok));
        }
    }

    const auto digest = server_prefix_index::hash_bytes(buf.data(), buf.size());
    buf.insert(buf.end(), digest.begin(), digest.end());

    return sc_write_atomic(path, buf) ? status::ok : status::io_error;
}

server_prefix_sidecar::status server_prefix_sidecar::load(const std::filesystem::path & path) {
    auto fail_closed = [&](status s) {
        entries_.clear();
        return s;
    };

    std::vector<uint8_t> raw;
    const status read_st = sc_read_bounded(path, k_max_file_bytes, raw);
    if (read_st != status::ok) {
        return fail_closed(read_st);
    }
    if (raw.size() < k_sidecar_header_sz + k_sidecar_trailer_sz) {
        return fail_closed(status::truncated_file);
    }
    if (std::memcmp(raw.data(), k_sidecar_magic, sizeof(k_sidecar_magic)) != 0) {
        return fail_closed(status::corrupt_format);
    }

    size_t offset = sizeof(k_sidecar_magic);
    uint32_t version = 0;
    uint32_t count = 0;
    if (!sc_read_u32_le(raw.data(), raw.size(), offset, version) ||
        !sc_read_u32_le(raw.data(), raw.size(), offset, count)) {
        return fail_closed(status::truncated_file);
    }
    if (version != k_format_version) {
        return fail_closed(status::version_mismatch);
    }
    if (count > k_max_entries) {
        return fail_closed(status::corrupt_format);
    }

    const size_t payload_end = raw.size() - k_sidecar_trailer_sz;
    const auto computed = server_prefix_index::hash_bytes(raw.data(), payload_end);
    if (std::memcmp(computed.data(), raw.data() + payload_end, k_sidecar_trailer_sz) != 0) {
        return fail_closed(status::checksum_mismatch);
    }

    std::unordered_map<std::string, entry> loaded;
    loaded.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint16_t fn_len = 0;
        if (!sc_read_u16_le(raw.data(), payload_end, offset, fn_len)) {
            return fail_closed(status::truncated_file);
        }
        if (fn_len == 0 || fn_len > server_prefix_index::k_max_filename_len ||
            payload_end < offset || payload_end - offset < fn_len) {
            return fail_closed(status::corrupt_format);
        }
        entry e;
        e.slot_filename.assign(reinterpret_cast<const char *>(raw.data() + offset), fn_len);
        offset += fn_len;
        if (!server_prefix_index::is_valid_slot_filename(e.slot_filename) ||
            loaded.find(e.slot_filename) != loaded.end()) {
            return fail_closed(status::invalid_entry);
        }
        if (payload_end < offset || payload_end - offset < 32 * 3 + 4 + 32 + 4) {
            return fail_closed(status::truncated_file);
        }
        std::memcpy(e.key_fp.model.data(), raw.data() + offset, 32);
        offset += 32;
        std::memcpy(e.key_fp.kv_policy.data(), raw.data() + offset, 32);
        offset += 32;
        std::memcpy(e.key_fp.rope.data(), raw.data() + offset, 32);
        offset += 32;
        uint32_t plan_bits = 0;
        if (!sc_read_u32_le(raw.data(), payload_end, offset, plan_bits)) {
            return fail_closed(status::truncated_file);
        }
        std::memcpy(&e.kloop_plan_index, &plan_bits, sizeof(e.kloop_plan_index));
        std::memcpy(e.kloop_plan_digest.data(), raw.data() + offset, 32);
        offset += 32;
        uint32_t tok_count = 0;
        if (!sc_read_u32_le(raw.data(), payload_end, offset, tok_count)) {
            return fail_closed(status::truncated_file);
        }
        if (tok_count == 0 || tok_count > k_max_tokens_entry ||
            payload_end < offset || (payload_end - offset) / 4 < tok_count) {
            return fail_closed(status::invalid_entry);
        }
        e.tokens.resize(tok_count);
        for (uint32_t j = 0; j < tok_count; ++j) {
            uint32_t tb = 0;
            if (!sc_read_u32_le(raw.data(), payload_end, offset, tb)) {
                return fail_closed(status::truncated_file);
            }
            std::memcpy(&e.tokens[j], &tb, sizeof(int32_t));
        }
        loaded.emplace(e.slot_filename, std::move(e));
    }

    if (offset != payload_end) {
        return fail_closed(status::corrupt_format);
    }
    entries_ = std::move(loaded);
    return status::ok;
}
