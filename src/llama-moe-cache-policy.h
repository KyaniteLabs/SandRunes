#pragma once

// Internal header: the SandRunes MoE expert-cache admission/eviction policy.
//
// This is the host-side bookkeeping of llama_moe_cache: it decides, for each
// MoE layer and each ubatch, which selected experts keep or gain a cache slot.
// It is split out of llama-moe-cache.cpp so the policy can be unit tested in
// isolation (see tests/test-moe-cache-policy.cpp).
//
// It is NOT part of the public ABI: src/llama-moe-cache.h is unchanged.

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#elif defined(__linux__)
#include <sys/mman.h>
#endif

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
// anti-thrash: during a wide prefill scan (n_tokens >= 16) or when the per-step cross-layer
// working set outgrows the cache (ws_ema > n_slots), victims are taken coldest-class-first so
// one-shot cold misses recycle among cold class-0/1 slots instead of wiping established hot experts
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    // a step this wide is a prefill scan rather than decode
    static constexpr int64_t wide_prefill_min_tokens = 16;
    // EMA weight of the newest step (half-life of about 5 steps)
    static constexpr double  ws_ema_alpha = 0.125;

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    // EMA of the working set demanded per step (ubatch): the union of the distinct
    // experts selected by every layer of this cache within one step, which is the
    // whole group's per-step footprint. plan() is called once per layer per ubatch,
    // so a step is the run of plan() calls up to the next plan of an already-planned
    // layer. A single layer's uniq is capped at n_slots by the check above, so only
    // this cross-layer union can exceed n_slots and make the anti-thrash branch fire.
    double ws_ema      = 0.0;
    bool   ws_ema_init = false;

    // cross-layer step bookkeeping: step_layer[il] == step_gen once layer il has been
    // planned in the current step; a second plan of any layer starts the next step
    std::vector<uint32_t> step_layer; // [n_layer]
    std::vector<uint32_t> step_seen;  // [n_layer*n_expert] key demanded in this step
    uint32_t step_gen = 1;
    int32_t  ws_step  = 0;            // distinct keys demanded so far in this step

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    int32_t  last_planned_layer = -1; // layer corresponding to the current seen_gen state
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    // CRF >= 4.0 corresponds to class >= 2 (floor(log2(4.0)) == 2)
    static constexpr float hot_crf_threshold = 4.0f;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        seen_gen = 0;
        last_planned_layer = -1;
        step_layer.assign(n_layer, 0);
        step_seen.assign((size_t) n_layer*n_expert, 0);
        step_gen = 1;
        ws_step  = 0;
        ws_ema   = 0.0;
        ws_ema_init = false;
        n_filled = 0;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    // pick a slot to evict in layer il for an expert admitted by this plan()
    //
    // normal decode (anti_thrash == false): the slot with the max age/2^class over the
    // per-class LRU candidates, which blends recency (age) with frequency (class)
    //
    // anti_thrash (wide prefill scan or working set > n_slots): frequency-protected ordering,
    // evict the least recently used slot of the coldest non-empty class first, so one-shot
    // cold class-0/1 slots recycle among themselves and hot experts (class >= 2) are only
    // evicted when no colder candidate exists
    int32_t victim(int32_t il, bool anti_thrash) const {
        if (anti_thrash) {
            for (int c = 0; c < n_class; ++c) {
                const int32_t s = candidate(c, il);
                if (s >= 0) {
                    return s;
                }
            }
            GGML_ABORT("no MoE cache victim");
        }

        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        // a new step (ubatch) starts when a layer is planned a second time: finalize
        // the working set of the whole previous step into the EMA, then start fresh
        if (step_layer[il] == step_gen) {
            const double ws = (double) ws_step;
            if (!ws_ema_init) {
                ws_ema      = ws;
                ws_ema_init = true;
            } else {
                ws_ema += ws_ema_alpha*(ws - ws_ema);
            }
            ws_step = 0;
            if (++step_gen == 0) {
                std::fill(step_layer.begin(), step_layer.end(), 0);
                std::fill(step_seen.begin(), step_seen.end(), 0);
                step_gen = 1;
            }
        }
        step_layer[il] = step_gen;
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            if (step_seen[key] != step_gen) {
                step_seen[key] = step_gen;
                ws_step++;
            }
        }

        // a wide prefill scan, or a per-step working set that no longer fits the
        // cache, both thrash a pure LRU: protect the established hot experts from
        // one-shot cold misses
        const bool anti_thrash =
            n_tokens >= wide_prefill_min_tokens || ws_ema > (double) n_slots;

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il, anti_thrash);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            // a wide-prefill cold miss (class 0/1) is admitted in class 0 so the next cold
            // miss evicts it first instead of displacing an established hot decode expert
            const int32_t cls = class_of(key);
            move(s, (anti_thrash && cls < 2) ? 0 : cls);
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        last_planned_layer = il;
        return true;
    }

    // an unused slot, -1 if all the slots are in use
    // slots move to the end of a list when they are filled, so the unused ones are at the start of list 0
    int32_t unused() const {
        return n_filled < n_slots ? head[0] : -1;
    }

    // give slot s to expert e of layer il, in place of the expert that it has, after use()
    void assign(int32_t s, int32_t il, int32_t e) {
        if (key_of[s] >= 0) {
            slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
        } else {
            n_filled++;
        }
        const int32_t key = make_key(il, e);
        key_of[s] = key;
        slot_map[il][e] = s;
        move(s, class_of(key));
    }

    // check whether a slot must be protected from speculative prefetch eviction
    bool is_protected_for_prefetch(int32_t s, int32_t target_layer, int32_t active_layer,
            const std::vector<int32_t> & candidates) const {
        const int32_t key = key_of[s];
        if (key < 0) {
            return false; // free slot
        }
        // never evict established hot experts (class >= 2); check crf directly to avoid log2(0)
        if (list_of[s] >= 2 || crf[key] >= hot_crf_threshold) {
            return true;
        }
        const int32_t il = key_layer(key);
        const int32_t e  = key_expert(key);
        if (active_layer >= 0 && il == active_layer) {
            if (last_planned_layer == active_layer) {
                if (is_selected(active_layer, key)) {
                    return true;
                }
            } else {
                // fallback if active_layer is not the most recently planned layer
                return true;
            }
        }
        if (il == target_layer) {
            for (int32_t c : candidates) {
                if (c == e) {
                    return true;
                }
            }
        }
        return false;
    }

    // pick a free slot first, else the LRU cold slot (class 0, then class 1) safe to evict
    int32_t find_prefetch_victim(int32_t target_layer, int32_t active_layer,
            const std::vector<int32_t> & candidates) const {
        for (int32_t s = head[0]; s >= 0; s = next[s]) {
            if (key_of[s] < 0) {
                return s;
            }
        }
        for (int c = 0; c < 2; ++c) {
            for (int32_t s = head[c]; s >= 0; s = next[s]) {
                if (!is_protected_for_prefetch(s, target_layer, active_layer, candidates)) {
                    return s;
                }
            }
        }
        return -1;
    }

    // admit predicted experts for target_layer ONLY into free slots or cold slots (class < 2)
    // without evicting active_layer experts, hot experts (class >= 2), or target candidates
    // preserves slot_map <-> key_of bijection and does not mutate crf, last_use, or clock
    bool plan_prefetch(int32_t target_layer, const std::vector<int32_t> & candidates,
            int32_t active_layer, std::vector<fill> & fills) {
        fills.clear();
        if (target_layer < 0 || target_layer >= (int32_t) slot_map.size() ||
                slot_map[target_layer] == nullptr || n_slots <= 0 || n_expert <= 0) {
            return false;
        }
        if (candidates.empty()) {
            return true;
        }

        int32_t * target_slots = slot_map[target_layer];
        for (int32_t e : candidates) {
            if (e < 0 || e >= n_expert) {
                continue;
            }
            if (target_slots[e] < n_slots) {
                continue; // already resident
            }
            const int32_t s = find_prefetch_victim(target_layer, active_layer, candidates);
            if (s < 0) {
                break; // no safe free or cold slot left
            }
            if (key_of[s] >= 0) {
                const int32_t old_key = key_of[s];
                slot_map[key_layer(old_key)][key_expert(old_key)] = empty;
            } else {
                n_filled++;
            }
            const int32_t new_key = make_key(target_layer, e);
            key_of[s]       = new_key;
            target_slots[e] = s;
            // keep prefetched experts in class 0 MRU so wrong guesses recycle first
            move(s, 0);
            fills.push_back({ e, s });
        }

        // sort admitted fills by expert id so consecutive expert/slot uploads coalesce
        std::sort(fills.begin(), fills.end(), [](const fill & a, const fill & b) {
            return a.expert < b.expert;
        });
        return true;
    }
};

// Bounded-memory Markov cross-layer routing predictor (MO-03).
// Tracks exponentially decayed top-K transitions (layer l, src_expert) -> (layer l+1, dst_expert)
// with fixed per-(layer, expert) capacity and deterministic tie-breaking.
struct moe_cache_predictor {
    static constexpr int32_t default_top_k          = 4;
    static constexpr float   default_decay          = 0.875f;
    static constexpr float   default_min_confidence = 0.35f;
    static constexpr float   default_min_obs        = 1.5f;

    struct entry {
        int32_t expert = -1;
        float   weight = 0.0f;
    };

    int32_t n_layer        = 0;
    int32_t n_expert       = 0;
    int32_t top_k          = default_top_k;
    float   decay          = default_decay;
    float   min_confidence = default_min_confidence;
    float   min_obs        = default_min_obs;

    std::vector<entry>    table;     // [n_layer * n_expert * top_k]
    std::vector<float>    obs_total; // [n_layer * n_expert]
    std::vector<uint32_t> seen;      // [n_expert] dedup scratch for observe()
    uint32_t              seen_gen = 0;

    void init(int32_t n_layer_in, int32_t n_expert_in,
            int32_t top_k_in = default_top_k,
            float decay_in = default_decay,
            float min_confidence_in = default_min_confidence,
            float min_obs_in = default_min_obs) {
        GGML_ASSERT(n_layer_in >= 0 && n_expert_in >= 0 && top_k_in > 0);
        n_layer        = n_layer_in;
        n_expert       = n_expert_in;
        top_k          = top_k_in;
        decay          = std::clamp(decay_in, 0.0f, 1.0f);
        min_confidence = std::clamp(min_confidence_in, 0.0f, 1.0f);
        min_obs        = std::max(0.0f, min_obs_in);

        const size_t n_rows = (size_t) n_layer * (size_t) n_expert;
        table.assign(n_rows * (size_t) top_k, entry{});
        obs_total.assign(n_rows, 0.0f);
        seen.assign((size_t) n_expert, 0);
        seen_gen = 0;
    }

    void reset() {
        std::fill(table.begin(), table.end(), entry{});
        std::fill(obs_total.begin(), obs_total.end(), 0.0f);
        std::fill(seen.begin(), seen.end(), 0u);
        seen_gen = 0;
    }

    bool empty() const {
        return n_layer <= 1 || n_expert <= 0 || table.empty();
    }

    size_t row_index(int32_t layer_l, int32_t src_expert) const {
        return (size_t) layer_l * (size_t) n_expert + (size_t) src_expert;
    }

    // record one transition observation from (layer_l, src_expert) to layer_l+1 dst_experts
    void observe(int32_t layer_l, int32_t src_expert, const int32_t * dst_experts, size_t n_dst) {
        if (layer_l < 0 || layer_l + 1 >= n_layer || src_expert < 0 || src_expert >= n_expert ||
                dst_experts == nullptr || n_dst == 0 || table.empty()) {
            return;
        }

        const size_t ridx = row_index(layer_l, src_expert);
        entry * row = table.data() + ridx * (size_t) top_k;

        // decay existing row weights and total observation count together so weight/total stays in [0, 1]
        for (int32_t j = 0; j < top_k; ++j) {
            if (row[j].expert >= 0) {
                row[j].weight *= decay;
            }
        }
        obs_total[ridx] = obs_total[ridx] * decay + 1.0f;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0u);
            seen_gen = 1;
        }

        for (size_t i = 0; i < n_dst; ++i) {
            const int32_t d = dst_experts[i];
            if (d < 0 || d >= n_expert) {
                continue;
            }
            if (seen[d] == seen_gen) {
                continue;
            }
            seen[d] = seen_gen;

            int32_t hit_idx   = -1;
            int32_t free_idx  = -1;
            int32_t min_idx   = 0;
            for (int32_t j = 0; j < top_k; ++j) {
                if (row[j].expert == d) {
                    hit_idx = j;
                    break;
                }
                if (row[j].expert < 0 && free_idx < 0) {
                    free_idx = j;
                }
                if (j > 0 && row[j].expert >= 0) {
                    if (row[min_idx].expert < 0 ||
                            row[j].weight < row[min_idx].weight ||
                            (row[j].weight == row[min_idx].weight && row[j].expert > row[min_idx].expert)) {
                        min_idx = j;
                    }
                }
            }

            if (hit_idx >= 0) {
                row[hit_idx].weight += 1.0f;
            } else if (free_idx >= 0) {
                row[free_idx].expert = d;
                row[free_idx].weight = 1.0f;
            } else if (row[min_idx].weight <= 1.0f) {
                // deterministic replacement when the weakest entry falls to or below a fresh observation
                row[min_idx].expert = d;
                row[min_idx].weight = 1.0f;
            } else {
                // decayed Misra-Gries decrement so regime shifts adapt without letting one-shot noise thrash
                row[min_idx].weight -= 1.0f;
            }
        }
    }

    void observe(int32_t layer_l, int32_t src_expert, const std::vector<int32_t> & dst_experts) {
        observe(layer_l, src_expert, dst_experts.data(), dst_experts.size());
    }

    // predict top expert IDs for layer_l + 1 given active_experts_l
    // aggregates conditional probabilities via noisy-OR, filters by min_confidence,
    // and breaks score ties deterministically by ascending expert ID
    void predict_next_layer(int32_t layer_l, const std::vector<int32_t> & active_experts_l,
            size_t max_prefetch, std::vector<int32_t> & out_candidates) const {
        out_candidates.clear();
        if (layer_l < 0 || layer_l + 1 >= n_layer || max_prefetch == 0 ||
                active_experts_l.empty() || table.empty()) {
            return;
        }

        struct cand {
            int32_t expert;
            float   score;
        };
        std::vector<cand> cands;
        cands.reserve(active_experts_l.size() * (size_t) top_k);

        for (size_t i = 0; i < active_experts_l.size(); ++i) {
            const int32_t src = active_experts_l[i];
            if (src < 0 || src >= n_expert) {
                continue;
            }
            bool dup = false;
            for (size_t prev_i = 0; prev_i < i; ++prev_i) {
                if (active_experts_l[prev_i] == src) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }

            const size_t ridx = row_index(layer_l, src);
            const float total = obs_total[ridx];
            if (total < min_obs || total <= 0.0f) {
                continue;
            }

            const entry * row = table.data() + ridx * (size_t) top_k;
            for (int32_t j = 0; j < top_k; ++j) {
                const int32_t dst = row[j].expert;
                if (dst < 0 || dst >= n_expert || row[j].weight <= 0.0f) {
                    continue;
                }
                const float p = std::clamp(row[j].weight / total, 0.0f, 1.0f);
                if (p <= 0.0f) {
                    continue;
                }
                bool merged = false;
                for (cand & c : cands) {
                    if (c.expert == dst) {
                        c.score = 1.0f - (1.0f - c.score) * (1.0f - p);
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    cands.push_back({ dst, p });
                }
            }
        }

        size_t keep = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cands[i].score >= min_confidence) {
                cands[keep++] = cands[i];
            }
        }
        cands.resize(keep);

        std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
            if (a.score != b.score) {
                return a.score > b.score;
            }
            return a.expert < b.expert;
        });

        const size_t n_out = std::min(max_prefetch, cands.size());
        out_candidates.reserve(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            out_candidates.push_back(cands[i].expert);
        }
    }
};

// Opt-in Tier-2 host-RAM block cache with O(1) 8-class Decayed-CRF eviction.
// Stores aligned blocks of host expert tensors in either caller-owned pinned
// GPU host memory (zero-copy DMA) or an owned 2 MiB-aligned host buffer.
struct moe_tier2_ram_cache {
    static constexpr size_t  DEFAULT_BLOCK_SHIFT = 18; // 256 KiB (multiple of 4 KiB O_DIRECT & 16 KiB F_NOCACHE)
    static constexpr int32_t N_CLASSES           = 8;  // 8-class segregated LRU lists for O(1) CRF victim selection
    static constexpr int32_t MIN_SLOTS           = 16;

    enum class eviction_policy : uint8_t {
        LRU       = 0,
        CRF       = 1,
        CRF_ADMIT = 2,
    };

    struct crf_hist {
        float    score     = 0.0f;
        uint64_t last_tick = 0;
    };

    uint8_t *       pool        = nullptr;
    bool            owns_pool   = false;
    bool            is_pinned   = false;
    size_t          block_shift = DEFAULT_BLOCK_SHIFT;
    size_t          block_size  = 1ull << DEFAULT_BLOCK_SHIFT;
    size_t          cap_bytes   = 0;
    int32_t         n_slots     = 0;
    int32_t         n_used      = 0;
    uint64_t        cur_gen     = 1;
    eviction_policy policy      = eviction_policy::CRF_ADMIT;
    float           half_life   = 512.0f;

    std::array<int32_t, N_CLASSES> head = {};
    std::array<int32_t, N_CLASSES> tail = {};

    std::vector<uint64_t> key_of;
    std::vector<uint64_t> gen_of;
    std::vector<float>    score_of;
    std::vector<uint64_t> tick_of;
    std::vector<uint8_t>  class_of;
    std::vector<int32_t>  prev;
    std::vector<int32_t>  next;
    std::unordered_map<uint64_t, int32_t>  index;
    std::unordered_map<uint64_t, crf_hist> hist;

    size_t hits       = 0;
    size_t misses     = 0;
    size_t hit_bytes  = 0;
    size_t miss_bytes = 0;
    size_t bypasses   = 0;

    moe_tier2_ram_cache() {
        head.fill(-1);
        tail.fill(-1);
    }

    moe_tier2_ram_cache(const moe_tier2_ram_cache &) = delete;
    moe_tier2_ram_cache & operator=(const moe_tier2_ram_cache &) = delete;

    ~moe_tier2_ram_cache() {
        reset();
    }

    void reset() {
        if (owns_pool && pool != nullptr) {
#if defined(_WIN32)
            _aligned_free(pool);
#else
            std::free(pool);
#endif
        }
        pool      = nullptr;
        owns_pool = false;
        is_pinned = false;
        cap_bytes = 0;
        n_slots   = 0;
        n_used    = 0;
        cur_gen   = 1;
        head.fill(-1);
        tail.fill(-1);
        key_of.clear();
        gen_of.clear();
        score_of.clear();
        tick_of.clear();
        class_of.clear();
        prev.clear();
        next.clear();
        index.clear();
        hist.clear();
        hits       = 0;
        misses     = 0;
        hit_bytes  = 0;
        miss_bytes = 0;
        bypasses   = 0;
    }

    static inline bool parse_env_i64(const char * s, long long & out) {
        if (s == nullptr || *s == '\0') {
            return false;
        }
        errno = 0;
        char * end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0') {
            return false;
        }
        out = v;
        return true;
    }

    static inline bool parse_env_f32(const char * s, float & out) {
        if (s == nullptr || *s == '\0') {
            return false;
        }
        errno = 0;
        char * end = nullptr;
        const float v = std::strtof(s, &end);
        if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) {
            return false;
        }
        out = v;
        return true;
    }

    static inline uint64_t make_key(uint32_t tensor_idx, uint64_t blk_idx) {
        return ((uint64_t) tensor_idx << 40) | (blk_idx & ((1ull << 40) - 1));
    }

    const char * policy_name() const {
        switch (policy) {
            case eviction_policy::LRU:       return "lru";
            case eviction_policy::CRF_ADMIT: return "crf_admit";
            case eviction_policy::CRF:
            default:                         return "crf";
        }
    }

    static inline int32_t score_to_class(float sc) {
        if (sc < 1.5f) {
            return 0;
        }
        int32_t c = 1 + (int32_t) std::floor(std::log2(sc - 0.5f));
        if (c < 1) {
            c = 1;
        }
        if (c >= N_CLASSES) {
            c = N_CLASSES - 1;
        }
        return c;
    }

    inline float decayed_score(float sc, uint64_t last_tick, uint64_t now) const {
        if (now <= last_tick) {
            return sc;
        }
        const float dt = (float) (now - last_tick);
        if (dt > half_life * 20.0f) {
            return 0.0f;
        }
        return sc * std::exp2(-dt / half_life);
    }

    inline float update_hist(uint64_t key) {
        const size_t max_hist = std::max<size_t>(65536, (size_t) n_slots * 8);
        if (hist.size() > max_hist) {
            const uint64_t stale_span = (uint64_t) (half_life * 8.0f);
            const uint64_t cutoff = cur_gen > stale_span ? cur_gen - stale_span : 0;
            for (auto it = hist.begin(); it != hist.end(); ) {
                if (it->second.last_tick < cutoff && index.find(it->first) == index.end()) {
                    it = hist.erase(it);
                } else {
                    ++it;
                }
            }
        }
        crf_hist & h = hist[key];
        if (h.last_tick == 0) {
            h.score     = 1.0f;
            h.last_tick = cur_gen;
        } else if (h.last_tick != cur_gen) {
            h.score     = decayed_score(h.score, h.last_tick, cur_gen) + 1.0f;
            h.last_tick = cur_gen;
        }
        return h.score;
    }

    void init_metadata(size_t b_shift, size_t capacity_bytes, eviction_policy pol, float hl) {
        block_shift = b_shift;
        block_size  = 1ull << b_shift;
        const size_t slots = capacity_bytes / block_size;
        cap_bytes   = slots * block_size;
        n_slots     = (int32_t) slots;
        n_used      = 0;
        cur_gen     = 1;
        policy      = pol;
        half_life   = std::clamp(hl, 8.0f, 1e7f);
        head.fill(-1);
        tail.fill(-1);
        key_of.assign(n_slots, UINT64_MAX);
        gen_of.assign(n_slots, 0);
        score_of.assign(n_slots, 1.0f);
        tick_of.assign(n_slots, 0);
        class_of.assign(n_slots, 0);
        prev.assign(n_slots, -1);
        next.assign(n_slots, -1);
        index.clear();
        hist.clear();
        index.reserve((size_t) n_slots * 2);
        if (policy != eviction_policy::LRU) {
            hist.reserve((size_t) n_slots * 4);
        }
        hits       = 0;
        misses     = 0;
        hit_bytes  = 0;
        miss_bytes = 0;
        bypasses   = 0;
    }

    bool init_with_pool(
            uint8_t * ext_pinned_pool,
            size_t cap_bytes_in,
            size_t b_shift = DEFAULT_BLOCK_SHIFT,
            eviction_policy pol = eviction_policy::CRF_ADMIT,
            float hl = 512.0f) {
        reset();
        if (ext_pinned_pool == nullptr || b_shift < 12 || b_shift > 24) {
            return false;
        }
        const size_t b_sz = 1ull << b_shift;
        if (cap_bytes_in / b_sz < (size_t) MIN_SLOTS) {
            return false;
        }
        pool      = ext_pinned_pool;
        owns_pool = false;
        is_pinned = true;
        init_metadata(b_shift, cap_bytes_in, pol, hl);
        return true;
    }

    bool init_owned(
            size_t cap_bytes_in,
            size_t b_shift = DEFAULT_BLOCK_SHIFT,
            eviction_policy pol = eviction_policy::CRF_ADMIT,
            float hl = 512.0f) {
        reset();
        if (b_shift < 12 || b_shift > 24) {
            return false;
        }
        const size_t b_sz  = 1ull << b_shift;
        const size_t slots = cap_bytes_in / b_sz;
        if (slots < (size_t) MIN_SLOTS) {
            return false;
        }
        const size_t aligned_bytes = slots * b_sz;
        uint8_t * p = nullptr;
#if defined(_WIN32)
        p = (uint8_t *) _aligned_malloc(aligned_bytes, 2 * 1024 * 1024);
#else
        void * raw = nullptr;
        if (posix_memalign(&raw, 2 * 1024 * 1024, aligned_bytes) == 0) {
            p = (uint8_t *) raw;
        }
#endif
        if (p == nullptr) {
            return false;
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(p, aligned_bytes, MADV_HUGEPAGE);
#endif
        volatile uint8_t * vp = p;
        for (size_t off = 0; off < aligned_bytes; off += 4096) {
            vp[off] = 0;
        }
        pool      = p;
        owns_pool = true;
        is_pinned = false;
        init_metadata(b_shift, aligned_bytes, pol, hl);
        return true;
    }

    inline bool enabled() const { return pool != nullptr && n_slots > 0; }

    // Advance DMA generation and skip admitting wide prefill sweeps (>25% of cache capacity).
    inline bool begin_step(size_t total_req_bytes) {
        cur_gen++;
        return total_req_bytes <= cap_bytes / 4;
    }

    inline void unlink(int32_t s) {
        const int32_t c = class_of[s];
        const int32_t p = prev[s];
        const int32_t n = next[s];
        if (p >= 0) next[p] = n; else head[c] = n;
        if (n >= 0) prev[n] = p; else tail[c] = p;
        prev[s] = -1;
        next[s] = -1;
    }

    inline void push_front(int32_t s, int32_t c) {
        class_of[s] = (uint8_t) c;
        prev[s] = -1;
        next[s] = head[c];
        if (head[c] >= 0) prev[head[c]] = s; else tail[c] = s;
        head[c] = s;
    }

    inline uint8_t * peek(uint64_t key) const {
        const auto it = index.find(key);
        if (it == index.end()) {
            return nullptr;
        }
        return pool + (size_t) it->second * block_size;
    }

    inline uint8_t * lookup(uint64_t key) {
        const auto it = index.find(key);
        if (it == index.end()) {
            return nullptr;
        }
        const int32_t s = it->second;
        gen_of[s] = cur_gen;
        if (policy == eviction_policy::LRU) {
            if (s != head[0]) {
                unlink(s);
                push_front(s, 0);
            }
        } else {
            const float sc = update_hist(key);
            score_of[s] = sc;
            tick_of[s]  = cur_gen;
            const int32_t new_cls = score_to_class(sc);
            if (new_cls != (int32_t) class_of[s] || s != head[new_cls]) {
                unlink(s);
                push_front(s, new_cls);
            }
        }
        return pool + (size_t) s * block_size;
    }

    // Insert an aligned block into Tier-2 RAM; returns false if bypassed or all candidates are pinned in cur_gen.
    inline bool insert(uint64_t key, const uint8_t * data, size_t n_valid) {
        if (!enabled() || data == nullptr) {
            return false;
        }
        const auto it = index.find(key);
        if (it != index.end()) {
            const int32_t s = it->second;
            gen_of[s] = cur_gen;
            if (policy == eviction_policy::LRU) {
                if (s != head[0]) {
                    unlink(s);
                    push_front(s, 0);
                }
            } else {
                const float sc = update_hist(key);
                score_of[s] = sc;
                tick_of[s]  = cur_gen;
                const int32_t new_cls = score_to_class(sc);
                if (new_cls != (int32_t) class_of[s] || s != head[new_cls]) {
                    unlink(s);
                    push_front(s, new_cls);
                }
            }
            return true;
        }

        const float sc = (policy == eviction_policy::LRU) ? 1.0f : update_hist(key);
        int32_t s = -1;
        if (n_used < n_slots) {
            s = n_used++;
        } else if (policy == eviction_policy::LRU) {
            int32_t cand = tail[0];
            while (cand >= 0 && gen_of[cand] == cur_gen) {
                cand = prev[cand];
            }
            if (cand < 0) {
                return false;
            }
            s = cand;
            unlink(s);
            index.erase(key_of[s]);
        } else {
            int32_t  best_s    = -1;
            float    best_live = 0.0f;
            uint64_t best_tick = UINT64_MAX;
            for (int32_t c = 0; c < N_CLASSES; ++c) {
                int32_t cand = tail[c];
                while (cand >= 0 && gen_of[cand] == cur_gen) {
                    cand = prev[cand];
                }
                if (cand < 0) {
                    continue;
                }
                const float live = decayed_score(score_of[cand], tick_of[cand], cur_gen);
                if (best_s < 0 || live < best_live || (live == best_live && tick_of[cand] < best_tick)) {
                    best_s    = cand;
                    best_live = live;
                    best_tick = tick_of[cand];
                }
            }
            if (best_s < 0) {
                return false;
            }
            if (policy == eviction_policy::CRF_ADMIT && sc < best_live) {
                bypasses++;
                return false;
            }
            s = best_s;
            unlink(s);
            index.erase(key_of[s]);
        }

        const size_t copy_n = std::min(n_valid, block_size);
        uint8_t * dst = pool + (size_t) s * block_size;
        std::memcpy(dst, data, copy_n);
        if (copy_n < block_size) {
            std::memset(dst + copy_n, 0, block_size - copy_n);
        }
        key_of[s]   = key;
        gen_of[s]   = cur_gen;
        score_of[s] = sc;
        tick_of[s]  = cur_gen;
        index[key]  = s;
        const int32_t dst_cls = (policy == eviction_policy::LRU) ? 0 : score_to_class(sc);
        push_front(s, dst_cls);
        return true;
    }

    bool check_invariants() const {
        if (!enabled()) {
            return n_used == 0 && index.empty();
        }
        if (n_used < 0 || n_used > n_slots || (int32_t) index.size() != n_used) {
            return false;
        }
        std::vector<uint8_t> seen((size_t) n_slots, 0);
        int32_t total = 0;
        for (int32_t c = 0; c < N_CLASSES; ++c) {
            int32_t p = -1;
            int32_t cur = head[c];
            while (cur >= 0) {
                if (cur >= n_slots || total >= n_slots) {
                    return false;
                }
                if (seen[(size_t) cur] || prev[cur] != p || class_of[cur] != (uint8_t) c) {
                    return false;
                }
                const auto it = index.find(key_of[cur]);
                if (it == index.end() || it->second != cur) {
                    return false;
                }
                seen[(size_t) cur] = 1;
                p = cur;
                cur = next[cur];
                total++;
            }
            if (p != tail[c]) {
                return false;
            }
        }
        return total == n_used;
    }
};
