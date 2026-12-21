#include "testing.h"
#include "server-cache-sched.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

static std::vector<int32_t> make_tokens(int32_t prefix_id, int32_t prefix_len, int32_t tail_id, int32_t tail_len) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(prefix_len + tail_len));
    for (int32_t i = 0; i < prefix_len; ++i) {
        out.push_back(prefix_id * 10000 + i);
    }
    for (int32_t i = 0; i < tail_len; ++i) {
        out.push_back(500000 + tail_id * 1000 + i);
    }
    return out;
}

static void test_exact_prefix_and_policy_isolation(testing & t) {
    server_cache_aware_scheduler sched;

    const auto req_tokens = make_tokens(1, 512, 7, 64);
    server_cache_request req;
    req.prompt_tokens      = req_tokens;
    req.policy_fingerprint = "kloop-v3:plan=1:kv=q8";
    req.priority           = 0;

    // Slot 0 has a longer exact token match, but a DIFFERENT policy fingerprint.
    server_cache_slot_candidate s0;
    s0.slot_id            = 0;
    s0.cached_tokens      = make_tokens(1, 512, 7, 32);
    s0.policy_fingerprint = "kloop-v3:plan=2:kv=q8";
    s0.hot_hit_count      = 0;

    // Slot 1 has a shorter match (256 tokens), same policy fingerprint.
    server_cache_slot_candidate s1;
    s1.slot_id            = 1;
    s1.cached_tokens      = make_tokens(1, 256, 0, 0);
    s1.policy_fingerprint = "kloop-v3:plan=1:kv=q8";
    s1.hot_hit_count      = 2;

    // Slot 2 has a 512-token match, same policy fingerprint.
    server_cache_slot_candidate s2;
    s2.slot_id            = 2;
    s2.cached_tokens      = make_tokens(1, 512, 99, 16);
    s2.policy_fingerprint = "kloop-v3:plan=1:kv=q8";
    s2.hot_hit_count      = 5;
    s2.hot_prefix_tokens  = 512;
    s2.protected_idle_slot = true;

    const auto res = sched.choose_slot(req, { s0, s1, s2 });
    t.assert_true("status is ok", res.status == server_cache_sched_status::ok);
    t.assert_true("action is dispatch_now", res.action == server_cache_dispatch_action::dispatch_now);
    t.assert_equal("selects highest matching policy-compatible slot", 2, res.slot_id);
    t.assert_equal("saved tokens exact", int64_t{512}, res.score.prefill_tokens_saved);
    t.assert_equal("needed tokens exact", int64_t{64}, res.score.prefill_tokens_needed);
    t.assert_true("hot prefix preserved on extension", !res.score.hot_prefix_evicted);
    t.assert_true("mismatched slot 0 gets zero savings", res.all_scores[0].prefill_tokens_saved == 0);
    t.assert_true("mismatched slot 0 flagged policy mismatch", !res.all_scores[0].policy_matched);

    // If only slot 0 matches tokens but policy mismatches, compare against empty slot 3.
    server_cache_slot_candidate s3;
    s3.slot_id            = 3;
    s3.policy_fingerprint = "kloop-v3:plan=1:kv=q8";
    const auto iso = sched.choose_slot(req, { s0, s3 });
    t.assert_true("isolation status ok", iso.status == server_cache_sched_status::ok);
    t.assert_equal("empty slot beats policy-mismatched exact-token slot", 3, iso.slot_id);
    t.assert_equal("zero saved tokens on empty", int64_t{0}, iso.score.prefill_tokens_saved);

    // Empty-vs-empty policy_fingerprint must fail closed (no prefix sharing).
    server_cache_request empty_fp_req;
    empty_fp_req.prompt_tokens = req_tokens;
    server_cache_slot_candidate empty_fp_slot;
    empty_fp_slot.slot_id       = 10;
    empty_fp_slot.cached_tokens = req_tokens;
    t.assert_equal("direct exact_prefix_match_tokens rejects empty vs empty",
            int64_t{0},
            server_cache_aware_scheduler::exact_prefix_match_tokens(
                    empty_fp_req.prompt_tokens, empty_fp_slot.cached_tokens, "", ""));
    const auto empty_slot_res = sched.choose_slot(empty_fp_req, { empty_fp_slot });
    t.assert_true("empty fp slot status ok", empty_slot_res.status == server_cache_sched_status::ok);
    t.assert_equal("empty vs empty slot saves 0 tokens",
            int64_t{0}, empty_slot_res.score.prefill_tokens_saved);
    t.assert_equal("empty vs empty slot needs all prompt tokens",
            static_cast<int64_t>(req_tokens.size()), empty_slot_res.score.prefill_tokens_needed);
    t.assert_true("empty vs empty slot policy_matched is false",
            !empty_slot_res.score.policy_matched);

    server_cache_prefix_entry empty_fp_entry;
    empty_fp_entry.tokens = req_tokens;
    server_cache_peer_candidate empty_fp_peer;
    empty_fp_peer.peer_id              = "peer-empty-fp";
    empty_fp_peer.cached_prefixes      = { empty_fp_entry };
    empty_fp_peer.has_unprotected_slot = false;
    const auto empty_peer_res = sched.choose_peer(empty_fp_req, { empty_fp_peer });
    t.assert_true("empty fp peer status ok", empty_peer_res.status == server_cache_sched_status::ok);
    t.assert_equal("empty vs empty peer saves 0 tokens",
            int64_t{0}, empty_peer_res.score.prefill_tokens_saved);
    t.assert_equal("empty vs empty peer needs all prompt tokens",
            static_cast<int64_t>(req_tokens.size()), empty_peer_res.score.prefill_tokens_needed);
    t.assert_true("empty vs empty peer policy_matched is false",
            !empty_peer_res.score.policy_matched);
    t.assert_true("empty vs empty peer without unprotected slot incurs eviction penalty",
            empty_peer_res.score.eviction_penalty_s > 0.0);
}

static void test_hot_idle_prefix_protection(testing & t) {
    server_cache_sched_config cfg;
    cfg.cache_idle_slots = true;
    server_cache_aware_scheduler sched(cfg);

    // Incoming request has 0 overlap with all cached prefixes.
    server_cache_request req;
    req.prompt_tokens      = make_tokens(99, 256, 1, 32);
    req.policy_fingerprint = "default";

    // Slot 0: hot protected system prompt, oldest LRU (last_used_seq = 1).
    server_cache_slot_candidate s_hot;
    s_hot.slot_id             = 0;
    s_hot.cached_tokens       = make_tokens(1, 512, 0, 0);
    s_hot.policy_fingerprint  = "default";
    s_hot.hot_hit_count       = 25;
    s_hot.hot_prefix_tokens   = 512;
    s_hot.protected_idle_slot = true;
    s_hot.last_used_seq       = 1;

    // Slot 1: cold unprotected one-off slot, newer LRU (last_used_seq = 50).
    server_cache_slot_candidate s_cold;
    s_cold.slot_id             = 1;
    s_cold.cached_tokens       = make_tokens(2, 1024, 0, 0);
    s_cold.policy_fingerprint  = "default";
    s_cold.hot_hit_count       = 0;
    s_cold.hot_prefix_tokens   = 0;
    s_cold.protected_idle_slot = false;
    s_cold.last_used_seq       = 50;

    // Even though s_cold is larger and more recent, s_hot must be preserved.
    const auto r1 = sched.choose_slot(req, { s_hot, s_cold });
    t.assert_true("r1 ok", r1.status == server_cache_sched_status::ok);
    t.assert_equal("cold idle slot evicted instead of hot protected slot", 1, r1.slot_id);
    t.assert_true("cold slot did not evict hot prefix", !r1.score.hot_prefix_evicted);

    // Between two unprotected hot slots with 0 match, lower hit-cost is chosen.
    server_cache_slot_candidate s_warm;
    s_warm.slot_id            = 2;
    s_warm.cached_tokens      = make_tokens(3, 512, 0, 0);
    s_warm.policy_fingerprint = "default";
    s_warm.hot_hit_count      = 2;
    s_warm.hot_prefix_tokens  = 512;
    s_warm.last_used_seq      = 99;

    server_cache_slot_candidate s_hotter;
    s_hotter.slot_id            = 3;
    s_hotter.cached_tokens      = make_tokens(4, 512, 0, 0);
    s_hotter.policy_fingerprint = "default";
    s_hotter.hot_hit_count      = 12;
    s_hotter.hot_prefix_tokens  = 512;
    s_hotter.last_used_seq      = 2;

    const auto r2 = sched.choose_slot(req, { s_hotter, s_warm });
    t.assert_true("r2 ok", r2.status == server_cache_sched_status::ok);
    t.assert_equal("lower hit-cost idle slot chosen over hotter older slot", 2, r2.slot_id);

    // Empty slot beats both cold and hot occupied slots.
    server_cache_slot_candidate s_empty;
    s_empty.slot_id            = 4;
    s_empty.policy_fingerprint = "default";
    s_empty.last_used_seq      = 1000;

    const auto r3 = sched.choose_slot(req, { s_hot, s_cold, s_warm, s_empty });
    t.assert_true("r3 ok", r3.status == server_cache_sched_status::ok);
    t.assert_equal("empty slot chosen first on cache miss", 4, r3.slot_id);
}

static void test_busy_high_match_vs_idle_cold_crossover(testing & t) {
    server_cache_sched_config cfg;
    cfg.default_prefill_rate = 512.0; // 2048 tokens -> 4.0s prefill
    cfg.default_decode_rate  = 50.0;  // 100 tokens -> 2.0s wait, 250 tokens -> 5.0s wait
    cfg.prefill_weight       = 1.0;
    cfg.queue_weight         = 1.0;
    cfg.max_sticky_wait_s    = 10.0;
    cfg.priority_wait_factor = 0.5;
    server_cache_aware_scheduler sched(cfg);

    server_cache_request req;
    req.prompt_tokens      = make_tokens(1, 2048, 0, 0);
    req.policy_fingerprint = "default";
    req.priority           = 0;

    server_cache_slot_candidate busy_hot;
    busy_hot.slot_id            = 0;
    busy_hot.cached_tokens      = req.prompt_tokens;
    busy_hot.policy_fingerprint = "default";
    busy_hot.is_busy            = true;
    busy_hot.in_flight_tokens   = 100; // 2.0s wait < 4.0s prefill savings

    server_cache_slot_candidate idle_cold;
    idle_cold.slot_id            = 1;
    idle_cold.policy_fingerprint = "default";
    idle_cold.is_busy            = false;

    // Case 1: short queue wait (2.0s) < prefill savings (4.0s) -> wait for hot slot.
    const auto r_wait = sched.choose_slot(req, { busy_hot, idle_cold });
    t.assert_true("r_wait ok", r_wait.status == server_cache_sched_status::ok);
    t.assert_equal("waits for busy high-match slot when savings dominate", 0, r_wait.slot_id);
    t.assert_true("action wait_for_slot", r_wait.action == server_cache_dispatch_action::wait_for_slot);

    // Case 2: long queue wait (5.0s) > prefill savings (4.0s) -> spill to idle cold slot.
    busy_hot.in_flight_tokens = 250;
    const auto r_spill = sched.choose_slot(req, { busy_hot, idle_cold });
    t.assert_true("r_spill ok", r_spill.status == server_cache_sched_status::ok);
    t.assert_equal("spills to idle cold slot when queue wait dominates", 1, r_spill.slot_id);
    t.assert_true("action dispatch_now", r_spill.action == server_cache_dispatch_action::dispatch_now);

    // Case 3: high-priority request amplifies wait penalty, tipping 3.0s wait to cold slot.
    busy_hot.in_flight_tokens = 150; // 3.0s raw wait
    req.priority = 0;
    const auto r_p0 = sched.choose_slot(req, { busy_hot, idle_cold });
    t.assert_equal("normal priority waits at 3.0s < 4.0s", 0, r_p0.slot_id);

    req.priority = 2; // scale = 1 + 2*0.5 = 2.0 -> 6.0s penalty > 4.0s
    const auto r_p2 = sched.choose_slot(req, { busy_hot, idle_cold });
    t.assert_equal("high priority dispatches immediately at 6.0s penalty > 4.0s", 1, r_p2.slot_id);

    // Case 4: max_sticky_wait_s cap overrides even huge prefill savings.
    req.priority = -4; // background request, low wait scale
    busy_hot.in_flight_tokens = 600; // 12.0s > max_sticky_wait_s (10.0s)
    const auto r_cap = sched.choose_slot(req, { busy_hot, idle_cold });
    t.assert_equal("bounded sticky-wait dispatches to idle slot when wait exceeds cap", 1, r_cap.slot_id);
    t.assert_true("busy slot flagged wait_exceeded", r_cap.all_scores[0].wait_exceeded);

    // Case 5: all slots busy, one within cap -> chooses non-exceeded busy slot;
    // when all busy slots exceed max_sticky_wait_s -> returns not_found.
    server_cache_slot_candidate busy_cold;
    busy_cold.slot_id            = 2;
    busy_cold.policy_fingerprint = "default";
    busy_cold.is_busy            = true;
    busy_cold.in_flight_tokens   = 50; // 1.0s + 4.0s = 5.0s
    busy_hot.in_flight_tokens    = 600; // 12.0s > cap
    const auto r_all_busy = sched.choose_slot(req, { busy_hot, busy_cold });
    t.assert_true("all busy with one within cap returns ok", r_all_busy.status == server_cache_sched_status::ok);
    t.assert_equal("picks non-exceeded busy slot when all busy", 2, r_all_busy.slot_id);
    t.assert_true("action is wait_for_slot", r_all_busy.action == server_cache_dispatch_action::wait_for_slot);

    busy_cold.in_flight_tokens = 600; // 12.0s > cap (10.0s)
    const auto r_all_over_cap = sched.choose_slot(req, { busy_hot, busy_cold });
    t.assert_true("all busy over cap returns not_found",
            r_all_over_cap.status == server_cache_sched_status::not_found);
    t.assert_true("all busy over cap action is none",
            r_all_over_cap.action == server_cache_dispatch_action::none);
    t.assert_equal("all busy over cap retains diagnostic scores", size_t{2}, r_all_over_cap.all_scores.size());
    t.assert_true("both over-cap slots flagged wait_exceeded",
            r_all_over_cap.all_scores[0].wait_exceeded && r_all_over_cap.all_scores[1].wait_exceeded);

    // Case 6: allow_busy_slot_wait=false with busy-only slots returns not_found, even within cap.
    server_cache_sched_config no_wait_cfg = cfg;
    no_wait_cfg.allow_busy_slot_wait = false;
    server_cache_aware_scheduler no_wait_sched(no_wait_cfg);
    busy_hot.in_flight_tokens  = 50; // 1.0s <= cap
    busy_cold.in_flight_tokens = 50; // 1.0s <= cap
    const auto r_no_wait_busy_only = no_wait_sched.choose_slot(req, { busy_hot, busy_cold });
    t.assert_true("allow_busy_slot_wait=false busy-only returns not_found",
            r_no_wait_busy_only.status == server_cache_sched_status::not_found);
    t.assert_true("allow_busy_slot_wait=false busy-only action is none",
            r_no_wait_busy_only.action == server_cache_dispatch_action::none);

    // allow_busy_slot_wait=false with an idle option always dispatches now instead of waiting.
    const auto r_no_wait_with_idle = no_wait_sched.choose_slot(req, { busy_hot, idle_cold });
    t.assert_true("allow_busy_slot_wait=false with idle returns ok",
            r_no_wait_with_idle.status == server_cache_sched_status::ok);
    t.assert_equal("allow_busy_slot_wait=false chooses idle slot over lower-cost busy slot",
            1, r_no_wait_with_idle.slot_id);
    t.assert_true("allow_busy_slot_wait=false action is dispatch_now",
            r_no_wait_with_idle.action == server_cache_dispatch_action::dispatch_now);
}

static void test_multi_peer_cache_aware_load_balancing(testing & t) {
    server_cache_sched_config cfg;
    cfg.default_prefill_rate = 512.0; // 1024 tokens -> 2.0s
    cfg.default_decode_rate  = 64.0;
    cfg.max_sticky_wait_s    = 8.0;
    server_cache_aware_scheduler sched(cfg);

    server_cache_request req;
    req.prompt_tokens      = make_tokens(10, 1024, 3, 64);
    req.policy_fingerprint = "tenant-a";

    server_cache_prefix_entry warm_entry;
    warm_entry.tokens             = make_tokens(10, 1024, 0, 0);
    warm_entry.policy_fingerprint = "tenant-a";

    server_cache_prefix_entry wrong_policy;
    wrong_policy.tokens             = req.prompt_tokens;
    wrong_policy.policy_fingerprint = "tenant-b";

    // Peer A: has warm prefix, lightly loaded (64 in-flight -> 1.0s wait). Total = 0.125 + 1.0 = 1.125s.
    server_cache_peer_candidate peer_a;
    peer_a.peer_id         = "peer-a";
    peer_a.cached_prefixes = { warm_entry };
    peer_a.in_flight_tokens = 64;

    // Peer B: cold, idle (0 in-flight). Total = 2.125s.
    server_cache_peer_candidate peer_b;
    peer_b.peer_id         = "peer-b";
    peer_b.cached_prefixes = { wrong_policy }; // must be isolated!
    peer_b.in_flight_tokens = 0;

    // Peer C: unhealthy even though it has exact match.
    server_cache_peer_candidate peer_c;
    peer_c.peer_id         = "peer-c";
    peer_c.cached_prefixes = { warm_entry };
    peer_c.healthy         = false;

    const auto r1 = sched.choose_peer(req, { peer_c, peer_b, peer_a });
    t.assert_true("r1 ok", r1.status == server_cache_sched_status::ok);
    t.assert_equal("prefers warm lightly-loaded peer-a", std::string("peer-a"), r1.peer_id);
    t.assert_equal("exact match saved 1024", int64_t{1024}, r1.score.prefill_tokens_saved);
    t.assert_equal("unhealthy peer excluded from all_scores", size_t{2}, r1.all_scores.size());
    t.assert_equal("peer-b policy isolation yields 0 saved", int64_t{0}, r1.all_scores[1].prefill_tokens_saved);

    // Overload peer-a (256 in-flight -> 4.0s wait): total = 4.125s > peer-b's 2.125s.
    peer_a.in_flight_tokens = 256;
    const auto r2 = sched.choose_peer(req, { peer_a, peer_b });
    t.assert_true("r2 ok", r2.status == server_cache_sched_status::ok);
    t.assert_equal("avoids hot-spotting overloaded peer-a", std::string("peer-b"), r2.peer_id);

    // Burst simulation: 12 simultaneous requests with same prefix spread instead of thundering herd.
    peer_a.in_flight_tokens = 0;
    peer_b.in_flight_tokens = 0;
    int routed_a = 0;
    int routed_b = 0;
    std::vector<server_cache_peer_candidate> fleet = { peer_a, peer_b };
    for (int i = 0; i < 12; ++i) {
        const auto d = sched.choose_peer(req, fleet);
        t.assert_true("burst ok", d.status == server_cache_sched_status::ok);
        if (d.peer_id == "peer-a") {
            ++routed_a;
            fleet[0].in_flight_tokens += 64;
        } else {
            ++routed_b;
            fleet[1].in_flight_tokens += 64;
            fleet[1].cached_prefixes = { warm_entry }; // warms peer-b after first spillover
        }
    }
    t.assert_true("both peers receive traffic (no thundering herd)", routed_a > 0 && routed_b > 0);

    // All healthy peers exceed max_sticky_wait_s -> returns not_found.
    peer_a.in_flight_tokens = 1024; // 16.0s > max_sticky_wait_s (8.0s)
    peer_b.in_flight_tokens = 1024; // 16.0s > max_sticky_wait_s (8.0s)
    const auto r_peers_over_cap = sched.choose_peer(req, { peer_a, peer_b });
    t.assert_true("all peers over cap returns not_found",
            r_peers_over_cap.status == server_cache_sched_status::not_found);
    t.assert_equal("all peers over cap retains diagnostic scores",
            size_t{2}, r_peers_over_cap.all_scores.size());
    t.assert_true("both over-cap peers flagged wait_exceeded",
            r_peers_over_cap.all_scores[0].wait_exceeded && r_peers_over_cap.all_scores[1].wait_exceeded);
}

static void test_fail_closed_validation_and_tie_breaking(testing & t) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    server_cache_request req;
    req.prompt_tokens = make_tokens(1, 64, 0, 0);

    server_cache_slot_candidate valid_slot;
    valid_slot.slot_id = 5;

    // Empty candidate lists -> not_found.
    {
        server_cache_aware_scheduler sched;
        const auto rs = sched.choose_slot(req, {});
        t.assert_true("empty slots -> not_found", rs.status == server_cache_sched_status::not_found);
        const auto rp = sched.choose_peer(req, {});
        t.assert_true("empty peers -> not_found", rp.status == server_cache_sched_status::not_found);

        server_cache_peer_candidate down;
        down.peer_id = "down";
        down.healthy = false;
        const auto ru = sched.choose_peer(req, { down });
        t.assert_true("all unhealthy peers -> not_found", ru.status == server_cache_sched_status::not_found);
    }

    // Invalid weights / rates (NaN, Inf, negative, zero rate).
    {
        server_cache_sched_config bad;
        bad.prefill_weight = nan;
        t.assert_true("NaN weight rejected",
                server_cache_aware_scheduler(bad).choose_slot(req, { valid_slot }).status ==
                server_cache_sched_status::invalid_argument);

        bad = server_cache_sched_config{};
        bad.queue_weight = inf;
        t.assert_true("Inf weight rejected",
                server_cache_aware_scheduler(bad).choose_slot(req, { valid_slot }).status ==
                server_cache_sched_status::invalid_argument);

        bad = server_cache_sched_config{};
        bad.eviction_weight = -0.1;
        t.assert_true("negative weight rejected",
                server_cache_aware_scheduler(bad).choose_slot(req, { valid_slot }).status ==
                server_cache_sched_status::invalid_argument);

        bad = server_cache_sched_config{};
        bad.default_decode_rate = 0.0;
        t.assert_true("zero decode rate rejected",
                server_cache_aware_scheduler(bad).choose_slot(req, { valid_slot }).status ==
                server_cache_sched_status::invalid_argument);

        bad = server_cache_sched_config{};
        bad.default_prefill_rate = -10.0;
        t.assert_true("negative prefill rate rejected",
                server_cache_aware_scheduler(bad).choose_slot(req, { valid_slot }).status ==
                server_cache_sched_status::invalid_argument);

        // Invalid config checked before empty candidates.
        t.assert_true("invalid config beats empty list",
                server_cache_aware_scheduler(bad).choose_slot(req, {}).status ==
                server_cache_sched_status::invalid_argument);
    }

    // Invalid slot fields and duplicates.
    {
        server_cache_aware_scheduler sched;
        auto s = valid_slot;
        s.in_flight_tokens = -1;
        t.assert_true("negative in_flight_tokens rejected",
                sched.choose_slot(req, { s }).status == server_cache_sched_status::invalid_argument);

        s = valid_slot;
        s.hot_hit_count = -3;
        t.assert_true("negative hot_hit_count rejected",
                sched.choose_slot(req, { s }).status == server_cache_sched_status::invalid_argument);

        s = valid_slot;
        s.decode_rate = -1.0;
        t.assert_true("negative slot decode_rate rejected",
                sched.choose_slot(req, { s }).status == server_cache_sched_status::invalid_argument);

        s = valid_slot;
        s.prefill_rate = nan;
        t.assert_true("NaN slot prefill_rate rejected",
                sched.choose_slot(req, { s }).status == server_cache_sched_status::invalid_argument);

        t.assert_true("duplicate slot_id rejected",
                sched.choose_slot(req, { valid_slot, valid_slot }).status ==
                server_cache_sched_status::invalid_argument);
    }

    // Invalid peer fields and duplicates.
    {
        server_cache_aware_scheduler sched;
        server_cache_peer_candidate p;
        p.peer_id = "p1";

        auto bad_p = p;
        bad_p.peer_id.clear();
        t.assert_true("empty peer_id rejected",
                sched.choose_peer(req, { bad_p }).status == server_cache_sched_status::invalid_argument);

        bad_p = p;
        bad_p.network_latency_s = -0.01;
        t.assert_true("negative network_latency_s rejected",
                sched.choose_peer(req, { bad_p }).status == server_cache_sched_status::invalid_argument);

        t.assert_true("duplicate peer_id rejected",
                sched.choose_peer(req, { p, p }).status == server_cache_sched_status::invalid_argument);
    }

    // Deterministic tie-breaking by slot_id and peer_id.
    {
        server_cache_aware_scheduler sched;
        server_cache_slot_candidate a;
        a.slot_id = 7;
        server_cache_slot_candidate b;
        b.slot_id = 2;
        server_cache_slot_candidate c;
        c.slot_id = 4;
        const auto rs = sched.choose_slot(req, { a, b, c });
        t.assert_equal("deterministic slot tie-break chooses lowest id", 2, rs.slot_id);

        server_cache_peer_candidate pa;
        pa.peer_id = "node-z";
        server_cache_peer_candidate pb;
        pb.peer_id = "node-a";
        server_cache_peer_candidate pc;
        pc.peer_id = "node-m";
        const auto rp = sched.choose_peer(req, { pa, pb, pc });
        t.assert_equal("deterministic peer tie-break chooses lexicographically first id",
                std::string("node-a"), rp.peer_id);
    }
}

struct sim_metrics {
    int64_t total_prompt_tokens = 0;
    int64_t saved_tokens = 0;
    int64_t effective_prefill_tokens = 0;
    int64_t cache_hits = 0;
    int64_t requests = 0;
};

static sim_metrics run_multitenant_sim(bool cache_aware, bool use_round_robin, uint32_t seed) {
    constexpr int     k_num_slots = 4;
    constexpr int     k_steps     = 1500;
    constexpr int32_t k_sys_len   = 512;
    constexpr int32_t k_tail_len  = 64;

    // 3 hot tenants (80% of traffic, protected system prompts) + 20% one-off noise requests.
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> traffic_dist(0, 99);
    std::uniform_int_distribution<int> tenant_dist(0, 2);

    std::vector<server_cache_slot_candidate> slots(k_num_slots);
    for (int i = 0; i < k_num_slots; ++i) {
        slots[i].slot_id            = i;
        slots[i].policy_fingerprint = "default";
        slots[i].last_used_seq      = -1;
    }

    server_cache_sched_config cfg;
    cfg.cache_idle_slots = true;
    server_cache_aware_scheduler sched(cfg);

    sim_metrics m;
    int rr_idx = 0;

    for (int step = 0; step < k_steps; ++step) {
        const int draw = traffic_dist(rng);
        server_cache_request req;
        req.policy_fingerprint = "default";
        int32_t prefix_id = 0;
        if (draw < 80) {
            prefix_id = 1 + tenant_dist(rng); // tenants 1..3
        } else {
            prefix_id = 1000 + step; // one-off noise prompt
        }
        req.prompt_tokens = make_tokens(prefix_id, k_sys_len, step, k_tail_len);

        int chosen = 0;
        if (cache_aware) {
            const auto d = sched.choose_slot(req, slots);
            chosen = d.slot_id;
        } else if (use_round_robin) {
            chosen = rr_idx;
            rr_idx = (rr_idx + 1) % k_num_slots;
        } else {
            // Pure LRU baseline (lowest last_used_seq).
            int64_t oldest = slots[0].last_used_seq;
            for (int i = 1; i < k_num_slots; ++i) {
                if (slots[i].last_used_seq < oldest) {
                    oldest = slots[i].last_used_seq;
                    chosen = i;
                }
            }
        }

        auto & s = slots[chosen];
        const int64_t matched = server_cache_aware_scheduler::exact_prefix_match_tokens(
                req.prompt_tokens, s.cached_tokens,
                req.policy_fingerprint, s.policy_fingerprint);

        m.requests++;
        m.total_prompt_tokens      += static_cast<int64_t>(req.prompt_tokens.size());
        m.saved_tokens             += matched;
        m.effective_prefill_tokens += static_cast<int64_t>(req.prompt_tokens.size()) - matched;
        if (matched > 0) {
            m.cache_hits++;
            s.hot_hit_count++;
            if (s.hot_hit_count >= 2) {
                s.protected_idle_slot = true;
                s.hot_prefix_tokens   = matched;
            }
        } else {
            s.hot_hit_count       = 0;
            s.hot_prefix_tokens   = 0;
            s.protected_idle_slot = false;
        }
        s.cached_tokens = req.prompt_tokens;
        s.last_used_seq = step;
    }

    return m;
}

static void test_randomized_multitenant_workload(testing & t) {
    const sim_metrics m_aware = run_multitenant_sim(/*cache_aware=*/true,  /*use_round_robin=*/false, 42u);
    const sim_metrics m_rr    = run_multitenant_sim(/*cache_aware=*/false, /*use_round_robin=*/true,  42u);
    const sim_metrics m_lru   = run_multitenant_sim(/*cache_aware=*/false, /*use_round_robin=*/false, 42u);

    const double hit_aware = static_cast<double>(m_aware.cache_hits) / static_cast<double>(m_aware.requests);
    const double hit_rr    = static_cast<double>(m_rr.cache_hits)    / static_cast<double>(m_rr.requests);
    const double hit_lru   = static_cast<double>(m_lru.cache_hits)   / static_cast<double>(m_lru.requests);

    t.out << "  [sim 1500 steps] cache-aware hit=" << hit_aware
          << " prefill=" << m_aware.effective_prefill_tokens
          << " | rr hit=" << hit_rr
          << " prefill=" << m_rr.effective_prefill_tokens
          << " | lru hit=" << hit_lru
          << " prefill=" << m_lru.effective_prefill_tokens << "\n";

    t.assert_equal("1500 steps executed", int64_t{1500}, m_aware.requests);
    t.assert_true("cache-aware strictly beats round-robin hit rate", hit_aware > hit_rr);
    t.assert_true("cache-aware strictly beats LRU hit rate", hit_aware > hit_lru);
    t.assert_true("cache-aware strictly lowers prefill tokens vs round-robin",
            m_aware.effective_prefill_tokens < m_rr.effective_prefill_tokens);
    t.assert_true("cache-aware strictly lowers prefill tokens vs LRU",
            m_aware.effective_prefill_tokens < m_lru.effective_prefill_tokens);
    // With 3 hot tenants on 4 slots and 1 slot absorbing noise, hit rate should approach ~80%.
    t.assert_true("cache-aware achieves >70% hit rate on 80% hot workload", hit_aware > 0.70);
}

int main() {
    testing t;
    t.test("exact_prefix_and_policy_isolation", test_exact_prefix_and_policy_isolation);
    t.test("hot_idle_prefix_protection", test_hot_idle_prefix_protection);
    t.test("busy_high_match_vs_idle_cold_crossover", test_busy_high_match_vs_idle_cold_crossover);
    t.test("multi_peer_cache_aware_load_balancing", test_multi_peer_cache_aware_load_balancing);
    t.test("fail_closed_validation_and_tie_breaking", test_fail_closed_validation_and_tie_breaking);
    t.test("randomized_multitenant_workload", test_randomized_multitenant_workload);
    return t.summary();
}
