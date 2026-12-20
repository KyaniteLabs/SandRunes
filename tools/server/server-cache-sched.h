#pragma once

// SV-02: Cache-aware slot scheduling and multi-peer fleet routing.
//
// Header-only, self-contained decision engine matching the "decides only,
// caller applies" convention of server_slot_sched in server-slot-sched.h.
//
// Objective (lower total_cost is better):
//   prefill_cost_s       = prefill_weight * (prefill_tokens_needed / prefill_rate)
//   queue_wait_penalty_s = queue_weight * priority_wait_scale(priority) * queue_wait_s
//   eviction_penalty_s   = eviction cost when displacing cached/hot/protected prefixes
//   network_latency_s    = per-peer network overhead (peer routing only)
//   total_cost           = prefill_cost_s + queue_wait_penalty_s + eviction_penalty_s + network_latency_s
//
// Guarantees:
//   - Strict policy_fingerprint isolation: mismatched fingerprints yield 0 saved tokens.
//   - --cache-idle-slots semantics: among idle slots with 0 prefix match, always selects
//     the coldest/lowest-hit-cost slot (empty -> unprotected cold -> lowest hit cost).
//   - Bounded sticky-wait: busy high-match slots wait only when prefill+eviction savings
//     outweigh queue wait penalty and wait <= max_sticky_wait_s.
//   - Fail-closed validation: rejects negative counts/rates/latencies, NaN/Inf weights,
//     duplicate ids, and empty/unhealthy candidate lists with structured status codes.
//   - Deterministic tie-breaking by slot_id / peer_id.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

enum class server_cache_sched_status {
    ok,
    not_found,
    invalid_argument,
};

enum class server_cache_dispatch_action {
    none,
    dispatch_now,
    wait_for_slot,
};

struct server_cache_sched_config {
    double prefill_weight           = 1.0;
    double queue_weight             = 1.0;
    double eviction_weight          = 0.25;
    double cold_eviction_factor     = 0.05;
    double protected_idle_penalty_s = 1000.0;
    double max_sticky_wait_s        = 5.0;
    double priority_wait_factor     = 0.5;
    double default_prefill_rate     = 512.0; // tokens/s
    double default_decode_rate      = 32.0;  // tokens/s
    bool   cache_idle_slots         = true;
    bool   allow_busy_slot_wait     = true;
};

struct server_cache_request {
    std::vector<int32_t> prompt_tokens;
    std::string          policy_fingerprint;
    int32_t              priority = 0; // higher = more latency-sensitive
};

struct server_cache_slot_candidate {
    int32_t              slot_id = -1;
    std::vector<int32_t> cached_tokens;
    std::string          policy_fingerprint;
    int64_t              hot_hit_count = 0;
    int64_t              hot_prefix_tokens = 0;
    bool                 protected_idle_slot = false;
    bool                 is_busy = false;
    int64_t              in_flight_tokens = 0;
    double               prefill_rate = 0.0; // 0 = use config.default_prefill_rate
    double               decode_rate = 0.0;  // 0 = use config.default_decode_rate
    int64_t              last_used_seq = 0;  // smaller = older (LRU)
};

struct server_cache_prefix_entry {
    std::vector<int32_t> tokens;
    std::string          policy_fingerprint;
    int64_t              hot_hit_count = 0;
    int64_t              hot_prefix_tokens = 0;
    bool                 protected_idle_slot = false;
};

struct server_cache_peer_candidate {
    std::string                            peer_id;
    std::vector<server_cache_prefix_entry> cached_prefixes;
    int64_t                                in_flight_tokens = 0;
    int64_t                                in_flight_requests = 0;
    double                                 prefill_rate = 0.0; // 0 = use config.default_prefill_rate
    double                                 decode_rate = 0.0;  // 0 = use config.default_decode_rate
    double                                 network_latency_s = 0.0;
    bool                                   healthy = true;
    bool                                   has_unprotected_slot = true;
};

struct server_cache_slot_score {
    int32_t slot_id = -1;
    int64_t prefill_tokens_saved = 0;
    int64_t prefill_tokens_needed = 0;
    int64_t displaced_tokens = 0;
    int64_t effective_hot_tokens = 0;
    int64_t hot_hit_count = 0;
    int64_t cached_tokens_len = 0;
    int64_t last_used_seq = 0;
    bool    policy_matched = false;
    bool    hot_prefix_evicted = false;
    bool    protected_idle_evicted = false;
    bool    wait_exceeded = false;
    bool    is_busy = false;
    double  prefill_cost_s = 0.0;
    double  queue_wait_s = 0.0;
    double  queue_wait_penalty_s = 0.0;
    double  eviction_penalty_s = 0.0;
    double  total_cost = 0.0;
};

struct server_cache_slot_decision {
    server_cache_sched_status            status = server_cache_sched_status::not_found;
    server_cache_dispatch_action         action = server_cache_dispatch_action::none;
    int32_t                              slot_id = -1;
    server_cache_slot_score              score;
    std::vector<server_cache_slot_score> all_scores;
    std::string                          error;
};

struct server_cache_peer_score {
    std::string peer_id;
    int64_t     prefill_tokens_saved = 0;
    int64_t     prefill_tokens_needed = 0;
    bool        policy_matched = false;
    bool        wait_exceeded = false;
    double      prefill_cost_s = 0.0;
    double      queue_wait_s = 0.0;
    double      queue_wait_penalty_s = 0.0;
    double      eviction_penalty_s = 0.0;
    double      network_latency_s = 0.0;
    double      total_cost = 0.0;
};

struct server_cache_peer_decision {
    server_cache_sched_status            status = server_cache_sched_status::not_found;
    std::string                          peer_id;
    server_cache_peer_score              score;
    std::vector<server_cache_peer_score> all_scores;
    std::string                          error;
};

class server_cache_aware_scheduler {
public:
    explicit server_cache_aware_scheduler(server_cache_sched_config config = {})
        : config_(config) {}

    const server_cache_sched_config & config() const {
        return config_;
    }

    static int64_t exact_prefix_match_tokens(
            const std::vector<int32_t> & req_tokens,
            const std::vector<int32_t> & cached_tokens,
            const std::string & req_policy_fingerprint,
            const std::string & cached_policy_fingerprint) {
        if (req_policy_fingerprint != cached_policy_fingerprint) {
            return 0;
        }
        const size_t limit = std::min(req_tokens.size(), cached_tokens.size());
        size_t matched = 0;
        while (matched < limit && req_tokens[matched] == cached_tokens[matched]) {
            ++matched;
        }
        return static_cast<int64_t>(matched);
    }

    static bool validate_config(const server_cache_sched_config & cfg, std::string & error) {
        auto check_non_neg = [&](double val, const char * name) -> bool {
            if (!std::isfinite(val) || val < 0.0) {
                error = std::string("invalid config: ") + name + " must be finite and >= 0";
                return false;
            }
            return true;
        };
        auto check_pos = [&](double val, const char * name) -> bool {
            if (!std::isfinite(val) || val <= 0.0) {
                error = std::string("invalid config: ") + name + " must be finite and > 0";
                return false;
            }
            return true;
        };

        return check_non_neg(cfg.prefill_weight, "prefill_weight") &&
               check_non_neg(cfg.queue_weight, "queue_weight") &&
               check_non_neg(cfg.eviction_weight, "eviction_weight") &&
               check_non_neg(cfg.cold_eviction_factor, "cold_eviction_factor") &&
               check_non_neg(cfg.protected_idle_penalty_s, "protected_idle_penalty_s") &&
               check_non_neg(cfg.max_sticky_wait_s, "max_sticky_wait_s") &&
               check_non_neg(cfg.priority_wait_factor, "priority_wait_factor") &&
               check_pos(cfg.default_prefill_rate, "default_prefill_rate") &&
               check_pos(cfg.default_decode_rate, "default_decode_rate");
    }

    server_cache_slot_decision choose_slot(
            const server_cache_request & req,
            const std::vector<server_cache_slot_candidate> & slots) const {
        server_cache_slot_decision decision;

        if (!validate_config(config_, decision.error)) {
            decision.status = server_cache_sched_status::invalid_argument;
            return decision;
        }

        if (slots.empty()) {
            decision.status = server_cache_sched_status::not_found;
            decision.error  = "no candidate slots provided";
            return decision;
        }

        std::unordered_set<int32_t> seen_ids;
        seen_ids.reserve(slots.size());
        decision.all_scores.reserve(slots.size());

        const double prio_scale = priority_wait_scale(req.priority);
        if (!std::isfinite(prio_scale) || prio_scale < 0.0) {
            decision.status = server_cache_sched_status::invalid_argument;
            decision.error  = "invalid priority wait scale";
            return decision;
        }

        for (const auto & slot : slots) {
            if (!validate_slot(slot, decision.error)) {
                decision.status = server_cache_sched_status::invalid_argument;
                decision.all_scores.clear();
                return decision;
            }
            if (!seen_ids.insert(slot.slot_id).second) {
                decision.status = server_cache_sched_status::invalid_argument;
                decision.error  = "duplicate slot_id in candidate list";
                decision.all_scores.clear();
                return decision;
            }

            server_cache_slot_score s;
            if (!score_slot(req, slot, prio_scale, s, decision.error)) {
                decision.status = server_cache_sched_status::invalid_argument;
                decision.all_scores.clear();
                return decision;
            }
            decision.all_scores.push_back(s);
        }

        const server_cache_slot_score * best_miss_idle = nullptr;
        const server_cache_slot_score * best_hit_idle  = nullptr;
        const server_cache_slot_score * best_busy_ok   = nullptr;
        const server_cache_slot_score * best_busy_any  = nullptr;

        for (const auto & s : decision.all_scores) {
            if (!s.is_busy) {
                if (s.prefill_tokens_saved == 0) {
                    if (!best_miss_idle || miss_idle_better(s, *best_miss_idle)) {
                        best_miss_idle = &s;
                    }
                } else {
                    if (!best_hit_idle || cost_better(s, *best_hit_idle)) {
                        best_hit_idle = &s;
                    }
                }
            } else {
                if (!best_busy_any || cost_better(s, *best_busy_any)) {
                    best_busy_any = &s;
                }
                if (!s.wait_exceeded && (!best_busy_ok || cost_better(s, *best_busy_ok))) {
                    best_busy_ok = &s;
                }
            }
        }

        const server_cache_slot_score * best_idle = nullptr;
        if (best_miss_idle && best_hit_idle) {
            best_idle = cost_better(*best_hit_idle, *best_miss_idle) ? best_hit_idle : best_miss_idle;
        } else {
            best_idle = best_hit_idle ? best_hit_idle : best_miss_idle;
        }

        const server_cache_slot_score * chosen = nullptr;
        if (best_idle) {
            chosen = best_idle;
            if (config_.allow_busy_slot_wait && best_busy_ok) {
                // Only wait for a busy slot if it strictly reduces total_cost.
                if (best_busy_ok->total_cost + k_score_eps < best_idle->total_cost) {
                    chosen = best_busy_ok;
                }
            }
        } else {
            chosen = best_busy_ok ? best_busy_ok : best_busy_any;
        }

        if (!chosen) {
            decision.status = server_cache_sched_status::not_found;
            decision.error  = "no eligible slot found";
            return decision;
        }

        const int32_t chosen_id = chosen->slot_id;
        std::sort(decision.all_scores.begin(), decision.all_scores.end(),
                [](const server_cache_slot_score & a, const server_cache_slot_score & b) {
                    return a.slot_id < b.slot_id;
                });

        // Re-locate chosen after sort so score is identical to the sorted snapshot.
        for (const auto & s : decision.all_scores) {
            if (s.slot_id == chosen_id) {
                decision.score = s;
                break;
            }
        }

        decision.status  = server_cache_sched_status::ok;
        decision.slot_id = decision.score.slot_id;
        decision.action  = decision.score.is_busy
                ? server_cache_dispatch_action::wait_for_slot
                : server_cache_dispatch_action::dispatch_now;
        return decision;
    }

    server_cache_peer_decision choose_peer(
            const server_cache_request & req,
            const std::vector<server_cache_peer_candidate> & peers) const {
        server_cache_peer_decision decision;

        if (!validate_config(config_, decision.error)) {
            decision.status = server_cache_sched_status::invalid_argument;
            return decision;
        }

        if (peers.empty()) {
            decision.status = server_cache_sched_status::not_found;
            decision.error  = "no candidate peers provided";
            return decision;
        }

        std::unordered_set<std::string> seen_ids;
        seen_ids.reserve(peers.size());

        const double prio_scale = priority_wait_scale(req.priority);
        if (!std::isfinite(prio_scale) || prio_scale < 0.0) {
            decision.status = server_cache_sched_status::invalid_argument;
            decision.error  = "invalid priority wait scale";
            return decision;
        }

        for (const auto & peer : peers) {
            if (!validate_peer(peer, decision.error)) {
                decision.status = server_cache_sched_status::invalid_argument;
                decision.all_scores.clear();
                return decision;
            }
            if (!seen_ids.insert(peer.peer_id).second) {
                decision.status = server_cache_sched_status::invalid_argument;
                decision.error  = "duplicate peer_id in candidate list";
                decision.all_scores.clear();
                return decision;
            }
            if (!peer.healthy) {
                continue;
            }

            server_cache_peer_score s;
            if (!score_peer(req, peer, prio_scale, s, decision.error)) {
                decision.status = server_cache_sched_status::invalid_argument;
                decision.all_scores.clear();
                return decision;
            }
            decision.all_scores.push_back(s);
        }

        if (decision.all_scores.empty()) {
            decision.status = server_cache_sched_status::not_found;
            decision.error  = "no healthy candidate peers available";
            return decision;
        }

        const server_cache_peer_score * best_ok  = nullptr;
        const server_cache_peer_score * best_any = nullptr;

        for (const auto & s : decision.all_scores) {
            if (!best_any || peer_cost_better(s, *best_any)) {
                best_any = &s;
            }
            if (!s.wait_exceeded && (!best_ok || peer_cost_better(s, *best_ok))) {
                best_ok = &s;
            }
        }

        const server_cache_peer_score * chosen = best_ok ? best_ok : best_any;
        if (!chosen) {
            decision.status = server_cache_sched_status::not_found;
            decision.error  = "no eligible peer found";
            return decision;
        }

        const std::string chosen_id = chosen->peer_id;
        std::sort(decision.all_scores.begin(), decision.all_scores.end(),
                [](const server_cache_peer_score & a, const server_cache_peer_score & b) {
                    return a.peer_id < b.peer_id;
                });

        for (const auto & s : decision.all_scores) {
            if (s.peer_id == chosen_id) {
                decision.score = s;
                break;
            }
        }

        decision.status  = server_cache_sched_status::ok;
        decision.peer_id = decision.score.peer_id;
        return decision;
    }

private:
    static constexpr double k_score_eps = 1e-12;

    server_cache_sched_config config_;

    double priority_wait_scale(int32_t priority) const {
        const double p = static_cast<double>(priority);
        if (p > 0.0) {
            return 1.0 + p * config_.priority_wait_factor;
        }
        if (p < 0.0) {
            return 1.0 / (1.0 + (-p) * config_.priority_wait_factor);
        }
        return 1.0;
    }

    static bool validate_slot(const server_cache_slot_candidate & slot, std::string & error) {
        if (slot.slot_id < 0) {
            error = "invalid slot: slot_id must be >= 0";
            return false;
        }
        if (slot.hot_hit_count < 0) {
            error = "invalid slot: hot_hit_count must be >= 0";
            return false;
        }
        if (slot.hot_prefix_tokens < 0) {
            error = "invalid slot: hot_prefix_tokens must be >= 0";
            return false;
        }
        if (slot.in_flight_tokens < 0) {
            error = "invalid slot: in_flight_tokens must be >= 0";
            return false;
        }
        if (!std::isfinite(slot.prefill_rate) || slot.prefill_rate < 0.0) {
            error = "invalid slot: prefill_rate must be finite and >= 0";
            return false;
        }
        if (!std::isfinite(slot.decode_rate) || slot.decode_rate < 0.0) {
            error = "invalid slot: decode_rate must be finite and >= 0";
            return false;
        }
        return true;
    }

    static bool validate_peer(const server_cache_peer_candidate & peer, std::string & error) {
        if (peer.peer_id.empty()) {
            error = "invalid peer: peer_id must be non-empty";
            return false;
        }
        if (peer.in_flight_tokens < 0) {
            error = "invalid peer: in_flight_tokens must be >= 0";
            return false;
        }
        if (peer.in_flight_requests < 0) {
            error = "invalid peer: in_flight_requests must be >= 0";
            return false;
        }
        if (!std::isfinite(peer.prefill_rate) || peer.prefill_rate < 0.0) {
            error = "invalid peer: prefill_rate must be finite and >= 0";
            return false;
        }
        if (!std::isfinite(peer.decode_rate) || peer.decode_rate < 0.0) {
            error = "invalid peer: decode_rate must be finite and >= 0";
            return false;
        }
        if (!std::isfinite(peer.network_latency_s) || peer.network_latency_s < 0.0) {
            error = "invalid peer: network_latency_s must be finite and >= 0";
            return false;
        }
        for (const auto & entry : peer.cached_prefixes) {
            if (entry.hot_hit_count < 0) {
                error = "invalid peer prefix: hot_hit_count must be >= 0";
                return false;
            }
            if (entry.hot_prefix_tokens < 0) {
                error = "invalid peer prefix: hot_prefix_tokens must be >= 0";
                return false;
            }
        }
        return true;
    }

    double compute_eviction_penalty(
            int64_t cached_len,
            int64_t matched,
            bool    policy_matched,
            int64_t hot_hit_count,
            int64_t hot_prefix_tokens,
            bool    protected_idle_slot,
            double  eff_prefill_rate,
            int64_t & out_displaced_tokens,
            int64_t & out_effective_hot_tokens,
            bool &    out_hot_evicted,
            bool &    out_protected_evicted) const {
        out_displaced_tokens     = 0;
        out_effective_hot_tokens = 0;
        out_hot_evicted          = false;
        out_protected_evicted    = false;

        if (cached_len <= 0) {
            return 0.0;
        }

        const bool is_hot = (hot_hit_count > 0) || protected_idle_slot;
        if (hot_prefix_tokens > 0) {
            out_effective_hot_tokens = std::min(hot_prefix_tokens, cached_len);
        } else {
            out_effective_hot_tokens = is_hot ? cached_len : int64_t{0};
        }

        if (!policy_matched) {
            out_displaced_tokens = cached_len;
        } else if (cached_len > matched) {
            out_displaced_tokens = cached_len - matched;
        }

        if (out_displaced_tokens <= 0) {
            return 0.0;
        }

        out_hot_evicted = is_hot && (!policy_matched || matched < out_effective_hot_tokens);
        out_protected_evicted = config_.cache_idle_slots && protected_idle_slot && out_hot_evicted;

        double penalty = config_.eviction_weight * config_.cold_eviction_factor *
                (static_cast<double>(out_displaced_tokens) / eff_prefill_rate);

        if (out_hot_evicted) {
            penalty += config_.eviction_weight *
                    (static_cast<double>(hot_hit_count) * static_cast<double>(out_effective_hot_tokens)) /
                    eff_prefill_rate;
        }
        if (out_protected_evicted) {
            penalty += config_.protected_idle_penalty_s;
        }
        return penalty;
    }

    bool score_slot(
            const server_cache_request & req,
            const server_cache_slot_candidate & slot,
            double prio_scale,
            server_cache_slot_score & out,
            std::string & error) const {
        const double eff_prefill_rate = slot.prefill_rate > 0.0 ? slot.prefill_rate : config_.default_prefill_rate;
        const double eff_decode_rate  = slot.decode_rate  > 0.0 ? slot.decode_rate  : config_.default_decode_rate;
        const int64_t req_len         = static_cast<int64_t>(req.prompt_tokens.size());
        const int64_t cached_len      = static_cast<int64_t>(slot.cached_tokens.size());

        out.slot_id           = slot.slot_id;
        out.is_busy           = slot.is_busy;
        out.hot_hit_count     = slot.hot_hit_count;
        out.cached_tokens_len = cached_len;
        out.last_used_seq     = slot.last_used_seq;
        out.policy_matched    = (req.policy_fingerprint == slot.policy_fingerprint);

        out.prefill_tokens_saved = exact_prefix_match_tokens(
                req.prompt_tokens, slot.cached_tokens,
                req.policy_fingerprint, slot.policy_fingerprint);
        out.prefill_tokens_needed = req_len > out.prefill_tokens_saved
                ? (req_len - out.prefill_tokens_saved) : 0;

        out.prefill_cost_s = config_.prefill_weight *
                (static_cast<double>(out.prefill_tokens_needed) / eff_prefill_rate);

        if (slot.is_busy && slot.in_flight_tokens > 0) {
            out.queue_wait_s = static_cast<double>(slot.in_flight_tokens) / eff_decode_rate;
        } else {
            out.queue_wait_s = 0.0;
        }
        out.wait_exceeded = slot.is_busy && (out.queue_wait_s > config_.max_sticky_wait_s);
        out.queue_wait_penalty_s = config_.queue_weight * prio_scale * out.queue_wait_s;

        out.eviction_penalty_s = compute_eviction_penalty(
                cached_len, out.prefill_tokens_saved, out.policy_matched,
                slot.hot_hit_count, slot.hot_prefix_tokens, slot.protected_idle_slot,
                eff_prefill_rate,
                out.displaced_tokens, out.effective_hot_tokens,
                out.hot_prefix_evicted, out.protected_idle_evicted);

        out.total_cost = out.prefill_cost_s + out.queue_wait_penalty_s + out.eviction_penalty_s;

        if (!std::isfinite(out.prefill_cost_s) ||
            !std::isfinite(out.queue_wait_s) ||
            !std::isfinite(out.queue_wait_penalty_s) ||
            !std::isfinite(out.eviction_penalty_s) ||
            !std::isfinite(out.total_cost)) {
            error = "numeric overflow while scoring slot";
            return false;
        }
        return true;
    }

    bool score_peer(
            const server_cache_request & req,
            const server_cache_peer_candidate & peer,
            double prio_scale,
            server_cache_peer_score & out,
            std::string & error) const {
        const double eff_prefill_rate = peer.prefill_rate > 0.0 ? peer.prefill_rate : config_.default_prefill_rate;
        const double eff_decode_rate  = peer.decode_rate  > 0.0 ? peer.decode_rate  : config_.default_decode_rate;
        const int64_t req_len         = static_cast<int64_t>(req.prompt_tokens.size());

        out.peer_id           = peer.peer_id;
        out.network_latency_s = peer.network_latency_s;

        int64_t best_match = 0;
        bool any_policy_match = false;
        for (const auto & entry : peer.cached_prefixes) {
            if (req.policy_fingerprint != entry.policy_fingerprint) {
                continue;
            }
            any_policy_match = true;
            const int64_t m = exact_prefix_match_tokens(
                    req.prompt_tokens, entry.tokens,
                    req.policy_fingerprint, entry.policy_fingerprint);
            if (m > best_match) {
                best_match = m;
            }
        }

        out.policy_matched        = any_policy_match;
        out.prefill_tokens_saved  = best_match;
        out.prefill_tokens_needed = req_len > best_match ? (req_len - best_match) : 0;

        out.prefill_cost_s = config_.prefill_weight *
                (static_cast<double>(out.prefill_tokens_needed) / eff_prefill_rate);

        out.queue_wait_s = peer.in_flight_tokens > 0
                ? (static_cast<double>(peer.in_flight_tokens) / eff_decode_rate) : 0.0;
        out.wait_exceeded = out.queue_wait_s > config_.max_sticky_wait_s;
        out.queue_wait_penalty_s = config_.queue_weight * prio_scale * out.queue_wait_s;

        // Eviction penalty applies on a peer only when it has no unprotected slot
        // available to absorb a request without displacing a cached prefix.
        double min_evict = 0.0;
        if (!peer.has_unprotected_slot && !peer.cached_prefixes.empty()) {
            bool first = true;
            for (const auto & entry : peer.cached_prefixes) {
                const bool p_match = (req.policy_fingerprint == entry.policy_fingerprint);
                const int64_t m = exact_prefix_match_tokens(
                        req.prompt_tokens, entry.tokens,
                        req.policy_fingerprint, entry.policy_fingerprint);
                int64_t displaced = 0;
                int64_t eff_hot   = 0;
                bool    hot_ev    = false;
                bool    prot_ev   = false;
                const double p = compute_eviction_penalty(
                        static_cast<int64_t>(entry.tokens.size()), m, p_match,
                        entry.hot_hit_count, entry.hot_prefix_tokens, entry.protected_idle_slot,
                        eff_prefill_rate, displaced, eff_hot, hot_ev, prot_ev);
                if (first || p < min_evict) {
                    min_evict = p;
                    first = false;
                }
            }
        }
        out.eviction_penalty_s = min_evict;
        out.total_cost = out.prefill_cost_s + out.queue_wait_penalty_s +
                out.eviction_penalty_s + out.network_latency_s;

        if (!std::isfinite(out.prefill_cost_s) ||
            !std::isfinite(out.queue_wait_s) ||
            !std::isfinite(out.queue_wait_penalty_s) ||
            !std::isfinite(out.eviction_penalty_s) ||
            !std::isfinite(out.total_cost)) {
            error = "numeric overflow while scoring peer";
            return false;
        }
        return true;
    }

    bool miss_idle_better(
            const server_cache_slot_score & a,
            const server_cache_slot_score & b) const {
        if (config_.cache_idle_slots) {
            const bool a_empty = (a.cached_tokens_len == 0);
            const bool b_empty = (b.cached_tokens_len == 0);
            if (a_empty != b_empty) {
                return a_empty;
            }
            if (a.protected_idle_evicted != b.protected_idle_evicted) {
                return !a.protected_idle_evicted;
            }
            if (a.hot_prefix_evicted != b.hot_prefix_evicted) {
                return !a.hot_prefix_evicted;
            }
            const double a_hit_cost = static_cast<double>(a.hot_hit_count) *
                    static_cast<double>(a.effective_hot_tokens);
            const double b_hit_cost = static_cast<double>(b.hot_hit_count) *
                    static_cast<double>(b.effective_hot_tokens);
            if (std::fabs(a_hit_cost - b_hit_cost) > k_score_eps) {
                return a_hit_cost < b_hit_cost;
            }
            if (a.hot_hit_count != b.hot_hit_count) {
                return a.hot_hit_count < b.hot_hit_count;
            }
            if (a.cached_tokens_len != b.cached_tokens_len) {
                return a.cached_tokens_len < b.cached_tokens_len;
            }
            if (a.last_used_seq != b.last_used_seq) {
                return a.last_used_seq < b.last_used_seq;
            }
            return a.slot_id < b.slot_id;
        }
        return cost_better(a, b);
    }

    static bool cost_better(
            const server_cache_slot_score & a,
            const server_cache_slot_score & b) {
        if (std::fabs(a.total_cost - b.total_cost) > k_score_eps) {
            return a.total_cost < b.total_cost;
        }
        if (a.prefill_tokens_saved != b.prefill_tokens_saved) {
            return a.prefill_tokens_saved > b.prefill_tokens_saved;
        }
        if (std::fabs(a.queue_wait_s - b.queue_wait_s) > k_score_eps) {
            return a.queue_wait_s < b.queue_wait_s;
        }
        if (a.hot_prefix_evicted != b.hot_prefix_evicted) {
            return !a.hot_prefix_evicted;
        }
        if (a.last_used_seq != b.last_used_seq) {
            return a.last_used_seq < b.last_used_seq;
        }
        return a.slot_id < b.slot_id;
    }

    static bool peer_cost_better(
            const server_cache_peer_score & a,
            const server_cache_peer_score & b) {
        if (std::fabs(a.total_cost - b.total_cost) > k_score_eps) {
            return a.total_cost < b.total_cost;
        }
        if (a.prefill_tokens_saved != b.prefill_tokens_saved) {
            return a.prefill_tokens_saved > b.prefill_tokens_saved;
        }
        if (std::fabs(a.queue_wait_s - b.queue_wait_s) > k_score_eps) {
            return a.queue_wait_s < b.queue_wait_s;
        }
        return a.peer_id < b.peer_id;
    }
};
