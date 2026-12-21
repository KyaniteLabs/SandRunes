#pragma once

#include "server-common.h"
#include "server-cache-sched.h"
#include "server-prefix-index.h"
#include "server-prefix-snapshot.h"
#include "server-radix-tree.h"
#include "server-spec-sched.h"
#include "server-task.h"

#include <array>
#include <deque>
#include <filesystem>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // MiniCPM5 .kloop v3 plan identity binding (partitions prompt cache across tiers and digests)
    int32_t                 kloop_plan_index  = -1;
    std::array<uint8_t, 32> kloop_plan_digest = {};

    bool kloop_plan_matches(const server_prompt & other) const {
        if (kloop_plan_index != other.kloop_plan_index) {
            return false;
        }
        return kloop_plan_index < 0 || kloop_plan_digest == other.kloop_plan_digest;
    }

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            kloop_plan_index,
            kloop_plan_digest,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // protected-LRU-prefix-cache-segment: a 2-segment SLRU keeps the shared prefixes
    // (e.g. a common system prompt) that several requests reuse from being evicted by
    // a stream of one-off prompt endings.
    // hit_count:      number of times a request reused this entry (see server_prompt_cache::note_hit)
    // is_protected:   the entry lives in the protected segment (promoted once hit_count >= 2)
    uint32_t hit_count    = 0;
    bool     is_protected = false;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    // protected-LRU-prefix-cache-segment: record that a request reused the entry `it`
    // (increment hit_count, promote to the protected segment after >= 2 hits) and refresh
    // its recency by moving it to the MRU back of `states`. The entry stays in the cache.
    void note_hit(std::list<server_prompt_cache_state>::iterator it);

    void update();

private:
    // protected-LRU-prefix-cache-segment: demote the oldest protected entries until their
    // combined cost fits `protected_cap`. by_tokens selects token count vs retained bytes.
    void enforce_protected_cap(bool by_tokens, size_t protected_cap);

    // protected-LRU-prefix-cache-segment: erase one entry under the SLRU policy and return
    // false when the cache is empty. The oldest probationary entry is evicted first; the
    // protected segment is capped at 50% of the enforced budget (a protected entry is
    // demoted before it can be evicted). by_tokens selects the accounting unit: token
    // count when true, retained bytes when false.
    bool evict_one(bool by_tokens, size_t protected_cap);
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    // MiniCPM5 .kloop v3 tier index owning this slot (-1 when inactive)
    int32_t kloop_plan_index = -1;

    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // opt-in Tier 1-3 prefix/cache scheduling flags (all default off)
    bool        enable_radix_prefix     = false; // SANDRUNE_RADIX_PREFIX=1 (KV-01)
    bool        enable_cache_sched      = false; // SANDRUNE_CACHE_SCHED=1 (SV-02)
    bool        enable_prefix_snapshots = false; // SANDRUNE_PREFIX_SNAPSHOTS=1 (KV-08)
    std::string prefix_index_dir;                // SANDRUNE_PREFIX_INDEX_DIR=<dir> (SV-06)

    // optional SV-02 cache-aware scheduler config and isolation fingerprints
    server_cache_sched_config cache_sched_config;
    std::string model_fingerprint     = "default-model";
    std::string kv_policy_fingerprint = "default-kv";
    std::string rope_fingerprint      = "default-rope";
    std::string recurrent_state_tag;

    // opt-in runtime tracking stores and counters (used only when flags are enabled)
    static constexpr size_t k_default_max_snapshots      = 1024;
    static constexpr size_t k_default_max_snapshot_bytes = 256ull * 1024ull * 1024ull; // 256 MiB
    size_t                                            max_snapshots          = k_default_max_snapshots;
    mutable server_radix_tree                         radix_tree{16, 4096};
    mutable server_prefix_snapshot_store              snapshot_store{k_default_max_snapshot_bytes};
    mutable std::unordered_map<std::string, uint64_t> snapshot_index;
    mutable std::unordered_map<uint64_t, std::string> snapshot_keys_by_id;
    mutable std::deque<uint64_t>                      snapshot_fifo;
    mutable uint64_t                                  radix_hits             = 0;
    mutable uint64_t                                  radix_matched_blocks   = 0;
    mutable uint64_t                                  radix_kv_copied_tokens = 0;
    mutable uint64_t                                  cache_sched_hits       = 0;
    mutable uint64_t                                  snapshot_hits          = 0;
    mutable int64_t                                   next_radix_block_id    = 0;
    mutable int64_t                                   next_snapshot_block_id = 0;

    // returns false if any LoRA adapter lacks a stable non-empty path (ineligible for disk index)
    static bool is_lora_persistable(const std::vector<common_adapter_lora_info> & lora);

    // builds a deterministic SHA-256 policy fingerprint binding model, KV policy,
    // RoPE config, stable LoRA metadata (never pointer addresses), and .kloop v3 plan index/digest
    std::string compute_policy_fingerprint(
            const std::vector<common_adapter_lora_info> & lora,
            int32_t                                       kloop_plan_index,
            const std::array<uint8_t, 32> &               kloop_plan_digest) const;

    // builds KV-08 snapshot fingerprints isolated by policy fingerprint
    server_prefix_fingerprints make_snapshot_fingerprints(
            const std::vector<common_adapter_lora_info> & lora,
            int32_t                                       kloop_plan_index,
            const std::array<uint8_t, 32> &               kloop_plan_digest) const;

    // mirrors a saved prompt prefix into the opt-in KV-01 radix tree and/or KV-08 snapshot store
    void record_cached_prefix(const server_prompt & prompt, size_t state_bytes = 0) const;

    // clears opt-in radix/snapshot tracking state while preserving configuration flags
    void reset_prefix_state() const;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;

    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};

// SV-05 helper: maps a server_spec_batch_plan to per-slot draft suppression/clamping.
// Never emits n_max_override == 0 (which drafters treat as uncapped); zero-grant and
// deferred slots set spec_draft_suppressed = true instead.
struct server_spec_draft_decision {
    int32_t slot_id               = -1;
    bool    spec_draft_suppressed = false;
    int32_t n_max_override        = -1; // > 0 only when drafting is allowed and clamped
};

std::vector<server_spec_draft_decision> sandrune_apply_spec_sched_plan(
        const std::vector<int32_t> &   requested_slot_ids,
        const server_spec_batch_plan & plan);

// KV-07 helper: resolves DeepSeek/MLA dimensions using rope.dimension_count (never key_length_mla)
// and verifies MLA metadata consistency.
struct sandrune_mla_geometry {
    bool        valid        = false;
    std::string error;
    int32_t     d_k_nope     = 0;
    int32_t     d_v_mla      = 0;
    int32_t     kv_lora_rank = 0;
    int32_t     d_r          = 0;
};

sandrune_mla_geometry sandrune_resolve_mla_geometry(
        int32_t n_head,
        int32_t n_embd_head_k,
        int32_t n_embd_head_v,
        int32_t kv_lora_rank,
        int32_t key_len_mla,
        int32_t val_len_mla,
        int32_t rope_dim,
        int32_t n_ctx);

// SV-06 sidecar metadata persisted alongside prefix-index.bin so SLOT_RESTORE can verify
// saved expected tokens, key_fp, and .kloop v3 plan index/digest across restarts.
class server_prefix_sidecar {
public:
    static constexpr uint32_t k_format_version   = 1;
    static constexpr size_t   k_max_entries      = 4096;
    static constexpr size_t   k_max_tokens_entry = 1u << 20;
    static constexpr uint64_t k_max_file_bytes   = 64ull * 1024ull * 1024ull;

    enum class status : int {
        ok = 0,
        not_found,
        corrupt_format,
        truncated_file,
        version_mismatch,
        checksum_mismatch,
        invalid_entry,
        io_error,
    };

    struct entry {
        std::string                      slot_filename;
        server_prefix_index::fingerprint key_fp            = {};
        int32_t                          kloop_plan_index  = -1;
        std::array<uint8_t, 32>          kloop_plan_digest = {};
        std::vector<int32_t>             tokens;
    };

    static const char * status_to_str(status s);

    bool put(const entry & e);
    const entry * find(const std::string & slot_filename) const;
    bool remove(const std::string & slot_filename);
    void clear();
    size_t size() const { return entries_.size(); }

    status save(const std::filesystem::path & path) const;
    status load(const std::filesystem::path & path);

private:
    std::unordered_map<std::string, entry> entries_;
};
