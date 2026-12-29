#include "testing.h"

#include "../src/llama-moe-cache-policy.h"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <vector>

// host-side driver for moe_cache_lru: owns the per-layer slot_map storage and
// exposes plan() plus a bijection check over the slot_map <-> key_of invariant
struct lru_fixture {
    moe_cache_lru lru;
    int32_t n_layer;
    int32_t n_expert;
    int32_t n_slots;
    std::vector<std::vector<int32_t>> maps; // [n_layer][n_expert]

    lru_fixture(int32_t n_layer, int32_t n_expert, int32_t n_slots)
        : n_layer(n_layer), n_expert(n_expert), n_slots(n_slots) {
        lru.init(n_layer, n_expert, n_slots);
        maps.assign(n_layer, std::vector<int32_t>(n_expert, n_slots));
        for (int32_t il = 0; il < n_layer; ++il) {
            lru.slot_map[il] = maps[il].data();
        }
    }

    // the invariant: every cached slot holds a key whose (layer, expert) points
    // back at that slot, and every cached expert points at a slot holding its key
    bool bijection() const {
        std::vector<char> slot_seen(n_slots, 0);
        for (int32_t s = 0; s < n_slots; ++s) {
            const int32_t key = lru.key_of[s];
            if (key < 0) {
                continue;
            }
            const int32_t il = lru.key_layer(key);
            const int32_t e  = lru.key_expert(key);
            if (il < 0 || il >= n_layer || e < 0 || e >= n_expert) {
                return false;
            }
            if (maps[il][e] != s) {
                return false;
            }
            if (slot_seen[s]) {
                return false;
            }
            slot_seen[s] = 1;
        }
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t s = maps[il][e];
                if (s < n_slots && lru.key_of[s] != lru.make_key(il, e)) {
                    return false;
                }
            }
        }
        return true;
    }

    // full structural check: bijection, exact n_filled, and LRU doubly-linked list integrity
    bool full_invariant() const {
        if (!bijection()) {
            return false;
        }
        int32_t occupied = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (lru.key_of[s] >= 0) {
                occupied++;
            }
        }
        if (occupied != lru.n_filled) {
            return false;
        }
        std::vector<int> seen_list(n_slots, 0);
        for (int c = 0; c < moe_cache_lru::n_class; ++c) {
            int32_t prev = -1;
            int32_t cur  = lru.head[c];
            int32_t count = 0;
            while (cur >= 0) {
                if (cur >= n_slots || count >= n_slots) {
                    return false;
                }
                if (lru.prev[cur] != prev || lru.list_of[cur] != c) {
                    return false;
                }
                if (seen_list[cur]) {
                    return false;
                }
                seen_list[cur] = 1;
                prev = cur;
                cur  = lru.next[cur];
                count++;
            }
            if (prev != lru.tail[c]) {
                return false;
            }
        }
        for (int32_t s = 0; s < n_slots; ++s) {
            if (!seen_list[s]) {
                return false;
            }
        }
        return true;
    }

    bool resident(int32_t il, int32_t e) const { return maps[il][e] < n_slots; }

    struct plan_result {
        bool ok = false;
        size_t n_hit = 0;
        std::vector<moe_cache_lru::fill> fills;
        std::vector<moe_cache_lru::fill> cpu;
    };

    plan_result run(int32_t il, const std::vector<int32_t> & ids, int64_t n_tokens, int32_t n_used,
            int32_t n_zero = 4, int32_t n_cpu_want = 0) {
        plan_result r;
        std::vector<moe_cache_lru::fill> fills;
        std::vector<moe_cache_lru::fill> cpu;
        size_t n_hit = 0;
        auto n_cpu = [&](size_t) -> size_t { return (size_t) n_cpu_want; };
        r.ok = lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit);
        r.n_hit = n_hit;
        r.fills.swap(fills);
        r.cpu.swap(cpu);
        return r;
    }
};

// a reference set-associative cache with a plain LRU eviction, the baseline the
// frequency-protected policy is compared against
struct ref_lru {
    int32_t n_slots;
    std::vector<int32_t> recency; // front = least recently used

    explicit ref_lru(int32_t n_slots) : n_slots(n_slots) {}

    bool resident(int32_t e) const {
        return std::find(recency.begin(), recency.end(), e) != recency.end();
    }

    bool access(int32_t e) {
        auto it = std::find(recency.begin(), recency.end(), e);
        if (it != recency.end()) {
            recency.erase(it);
            recency.push_back(e);
            return true;
        }
        if ((int32_t) recency.size() == n_slots) {
            recency.erase(recency.begin());
        }
        recency.push_back(e);
        return false;
    }
};

static void check_normal_decode(testing & t) {
    lru_fixture f(1, 16, 8);

    t.test("first decode miss", [&](testing & t) {
        const auto r = f.run(0, {5}, 1, 1);
        t.assert_true("plan ok", r.ok);
        t.assert_equal("no hit first time", (size_t) 0, r.n_hit);
        t.assert_equal("one fill", (size_t) 1, r.fills.size());
        t.assert_true("expert 5 cached", f.resident(0, 5));
        t.assert_true("bijection", f.bijection());
    });

    t.test("second decode hit", [&](testing & t) {
        const auto r = f.run(0, {5}, 1, 1);
        t.assert_equal("hit", (size_t) 1, r.n_hit);
        t.assert_equal("no fill", (size_t) 0, r.fills.size());
        t.assert_true("bijection", f.bijection());
    });

    t.test("mixed hit and miss", [&](testing & t) {
        const auto r = f.run(0, {5, 6}, 1, 2);
        t.assert_true("plan ok", r.ok);
        t.assert_equal("one hit", (size_t) 1, r.n_hit);
        t.assert_equal("one fill", (size_t) 1, r.fills.size());
        t.assert_true("bijection", f.bijection());
    });

    t.test("fill beyond capacity keeps bijection", [&](testing & t) {
        lru_fixture g(1, 32, 8);
        for (int32_t e = 7; e < 30; ++e) {
            const auto r = g.run(0, {e}, 1, 1);
            t.assert_true("plan ok", r.ok);
            t.assert_true("bijection", g.bijection());
            t.assert_equal("expert cached", true, g.resident(0, e));
        }
    });
}

static void check_over_capacity(testing & t) {
    t.test("uniq > n_slots returns false", [&](testing & t) {
        lru_fixture f(1, 16, 4);
        const auto r = f.run(0, {0, 1, 2, 3, 4}, 1, 5);
        t.assert_true("rejected", !r.ok);
        t.assert_true("bijection unchanged", f.bijection());
        t.assert_equal("nothing fills", (size_t) 0, r.fills.size());
    });

    t.test("uniq == n_slots accepted", [&](testing & t) {
        lru_fixture f(1, 16, 4);
        const auto r = f.run(0, {0, 1, 2, 3}, 1, 4);
        t.assert_true("accepted", r.ok);
        t.assert_equal("all fill", (size_t) 4, r.fills.size());
        t.assert_true("bijection", f.bijection());
    });
}

// cyclic oversubscription: repeated wide one-shot cold waves sweep a pure LRU
// clean (hot experts are the least recently used once a wave sweeps in), while
// the frequency-protected policy recycles the cold class-0 slots and keeps the
// warm hot experts (class >= 2) resident, so they hit on the next decode step
static void check_belady_thrash(testing & t) {
    const int32_t n_slots = 8;
    const int32_t n_expert = 64;
    const std::vector<int32_t> hot = {0, 1, 2, 3};
    const int32_t cold_base = 8;
    const int32_t cold_pool = 32;

    lru_fixture f(1, n_expert, n_slots);
    ref_lru baseline(n_slots);

    t.test("warm hot experts", [&](testing & t) {
        for (int32_t i = 0; i < 12; ++i) {
            const auto r = f.run(0, hot, 1, (int32_t) hot.size());
            t.assert_true("plan ok", r.ok);
            t.assert_true("bijection", f.bijection());
            for (int32_t e : hot) {
                baseline.access(e);
            }
        }
        t.assert_true("hot experts resident", std::all_of(hot.begin(), hot.end(),
                [&](int32_t e) { return f.resident(0, e); }));
    });

    t.test("wide cold waves keep hot experts", [&](testing & t) {
        bool ok = true;
        for (int32_t k = 0; k < 8 && ok; ++k) {
            std::vector<int32_t> wave;
            for (int32_t i = 0; i < 4; ++i) {
                wave.push_back(cold_base + (k*4 + i) % cold_pool);
            }
            std::vector<int32_t> ids;
            for (int32_t rep = 0; rep < 4; ++rep) { // 16 tokens, 4 distinct cold
                ids.insert(ids.end(), wave.begin(), wave.end());
            }
            const auto r = f.run(0, ids, (int64_t) ids.size(), 1);
            ok = ok && r.ok && f.bijection();
            for (int32_t e : ids) {
                baseline.access(e);
            }
            ok = ok && std::all_of(hot.begin(), hot.end(),
                    [&](int32_t e) { return f.resident(0, e); });
        }
        t.assert_true("hot experts survive every wave", ok);
    });

    t.test("hot experts hit on the next decode step", [&](testing & t) {
        const auto r = f.run(0, hot, 1, (int32_t) hot.size());
        t.assert_equal("all hot experts hit", (size_t) hot.size(), r.n_hit);
        t.assert_true("bijection", f.bijection());
    });

    t.test("pure LRU loses the hot experts", [&](testing & t) {
        t.assert_true("policy keeps hot experts", std::all_of(hot.begin(), hot.end(),
                [&](int32_t e) { return f.resident(0, e); }));
        t.assert_true("LRU dropped the hot experts", std::none_of(hot.begin(), hot.end(),
                [&](int32_t e) { return baseline.resident(e); }));
    });
}

// wide cold prefill: cold misses admitted by a wide prefill scan go to the
// coldest class and recycle the previous cold residents instead of the warm
// hot decode experts
static void check_wide_cold_prefill(testing & t) {
    t.test("prefill below free capacity keeps hot experts", [&](testing & t) {
        const int32_t n_slots = 64;
        const int32_t n_expert = 128;
        const std::vector<int32_t> hot = {0, 1, 2, 3};
        lru_fixture f(1, n_expert, n_slots);
        for (int32_t i = 0; i < 12; ++i) {
            const auto r = f.run(0, hot, 1, (int32_t) hot.size());
            t.assert_true("warm plan ok", r.ok);
        }

        std::vector<int32_t> cold;
        for (int32_t e = 8; e < 40; ++e) {
            cold.push_back(e);
        }
        const auto r = f.run(0, cold, (int64_t) cold.size(), 1);
        t.assert_true("prefill ok", r.ok);
        t.assert_true("bijection", f.bijection());
        t.assert_true("hot experts survived the prefill", std::all_of(hot.begin(), hot.end(),
                [&](int32_t e) { return f.resident(0, e); }));
        for (int32_t e : cold) {
            if (e == cold.front()) {
                const int32_t s = f.maps[0][e];
                t.assert_true("cold miss admitted in class 0", s < f.n_slots && f.lru.class_of(f.lru.key_of[s]) == 0);
            }
        }

        const auto rd = f.run(0, hot, 1, (int32_t) hot.size());
        t.assert_equal("hot experts hit after prefill", (size_t) hot.size(), rd.n_hit);
    });

    t.test("cold wave recycles cold residents before hot experts", [&](testing & t) {
        const int32_t n_slots = 8;
        const int32_t n_expert = 64;
        const std::vector<int32_t> hot = {0, 1, 2, 3};
        lru_fixture f(1, n_expert, n_slots);
        for (int32_t i = 0; i < 12; ++i) {
            const auto r = f.run(0, hot, 1, (int32_t) hot.size());
            t.assert_true("warm plan ok", r.ok);
        }

        // first wave: hot + 4 cold, fills the 4 free slots with cold class-0 experts
        std::vector<int32_t> ids1 = {0, 1, 2, 3, 8, 9, 10, 11};
        const auto r1 = f.run(0, ids1, (int64_t) ids1.size(), 1);
        t.assert_true("first wave ok", r1.ok);
        t.assert_true("bijection", f.bijection());
        t.assert_true("hot experts resident after first wave", std::all_of(hot.begin(), hot.end(),
                [&](int32_t e) { return f.resident(0, e); }));

        // second wave: 4 new cold only, the cache is full, so 4 experts are evicted;
        // the policy must evict the cold class-0 residents, not the hot experts
        std::vector<int32_t> ids2 = {12, 13, 14, 15};
        const auto r2 = f.run(0, ids2, (int64_t) ids2.size(), 1);
        t.assert_true("second wave ok", r2.ok);
        t.assert_true("bijection", f.bijection());
        t.assert_true("hot experts survived the eviction wave", std::all_of(hot.begin(), hot.end(),
                [&](int32_t e) { return f.resident(0, e); }));

        const auto rd = f.run(0, hot, 1, (int32_t) hot.size());
        t.assert_equal("hot experts hit after the waves", (size_t) hot.size(), rd.n_hit);
    });
}

static void check_edges(testing & t) {
    t.test("cpu zero slots keep bijection", [&](testing & t) {
        lru_fixture f(1, 32, 8);
        // warm 8 distinct experts to fill the cache
        for (int32_t e = 0; e < 8; ++e) {
            const auto r = f.run(0, {e}, 1, 1);
            t.assert_true("warm ok", r.ok);
        }
        t.assert_true("cache full", f.lru.n_filled == f.n_slots);
        // next step: 6 new experts, 3 of which go to the CPU as zero slots
        std::vector<int32_t> ids = {8, 9, 10, 11, 12, 13};
        const auto r = f.run(0, ids, 1, (int32_t) ids.size(), 4, 3);
        t.assert_true("plan ok", r.ok);
        t.assert_equal("three cpu misses", (size_t) 3, r.cpu.size());
        for (const auto & c : r.cpu) {
            t.assert_true("cpu slot is a zero slot", c.slot >= f.n_slots);
        }
        t.assert_true("bijection", f.bijection());
    });

    t.test("n_cpu exceeding n_zero falls back to caching", [&](testing & t) {
        lru_fixture f(1, 16, 8);
        std::vector<int32_t> ids = {0, 1, 2, 3};
        // only 1 zero slot available per token, 4 requested
        const auto r = f.run(0, ids, 1, (int32_t) ids.size(), 1, 4);
        t.assert_true("plan ok", r.ok);
        t.assert_true("at most one cpu miss", r.cpu.size() <= (size_t) 1);
        t.assert_true("bijection", f.bijection());
    });

    t.test("repeated plans never abort or break the bijection", [&](testing & t) {
        lru_fixture f(2, 24, 8);
        uint32_t seed = 0x1234abcd;
        bool ok = true;
        for (int32_t step = 0; step < 400 && ok; ++step) {
            std::vector<int32_t> ids;
            const int32_t n_used = 1 + (int32_t) (seed % 3);
            const int32_t n_tokens = 1 + (int32_t) ((seed >> 3) % 6);
            for (int32_t i = 0; i < n_tokens*n_used; ++i) {
                seed = seed*1664525u + 1013904223u;
                ids.push_back((int32_t) ((seed >> 9) % 24));
            }
            const int32_t il = (int32_t) ((seed >> 20) % 2);
            const auto r = f.run(il, ids, n_tokens, n_used, 4, 2);
            if (r.ok && !f.bijection()) {
                ok = false;
            }
        }
        t.assert_true("all repeated plans ok and bijective", ok);
    });
}

// cross-layer working set under n_tokens == 1: the per-layer distinct count is
// always <= n_slots, so the old per-layer ws could never exceed n_slots; the fix
// tracks the union of distinct keys demanded by both layers of a step, which a
// cyclic Belady decode pushes above n_slots and so enables the anti-thrash path
static void check_multilayer_window_thrash(testing & t) {
    const int32_t n_layer  = 2;
    const int32_t n_expert = 4096;
    const int32_t n_slots  = 8;
    const std::vector<int32_t> hot = {0, 1}; // hot experts of each layer
    lru_fixture f(n_layer, n_expert, n_slots);
    ref_lru baseline(n_slots); // keyed by make_key(il, e)

    int32_t baseline_hot_resident = 0;
    auto baseline_count_hot = [&]() {
        int32_t n = 0;
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e : hot) {
                if (baseline.resident(f.lru.make_key(il, e))) {
                    n++;
                }
            }
        }
        return n;
    };

    t.test("n_tokens==1 small working set keeps ws_ema <= n_slots", [&](testing & t) {
        for (int32_t step = 0; step < 16; ++step) {
            for (int32_t il = 0; il < n_layer; ++il) {
                const auto r = f.run(il, hot, 1, (int32_t) hot.size());
                t.assert_true("plan ok", r.ok);
                for (int32_t e : hot) {
                    baseline.access(f.lru.make_key(il, e));
                }
            }
        }
        t.assert_true("bijection", f.bijection());
        t.assert_true("ws_ema within n_slots", f.lru.ws_ema <= (double) n_slots);
    });

    t.test("n_tokens==1 cyclic thrash raises ws_ema above n_slots", [&](testing & t) {
        bool raised = false;
        for (int32_t step = 0; step < 40; ++step) {
            for (int32_t il = 0; il < n_layer; ++il) {
                std::vector<int32_t> ids = hot; // hot reused every step
                for (int32_t j = 0; j < 3; ++j) {
                    ids.push_back(8 + (step*3 + j)*2 + il); // fresh cold keys, never reused
                }
                const auto r = f.run(il, ids, 1, (int32_t) ids.size());
                t.assert_true("plan ok", r.ok);
                for (int32_t e : ids) {
                    baseline.access(f.lru.make_key(il, e));
                }
            }
            if (f.lru.ws_ema > (double) n_slots) {
                raised = true;
            }
        }
        baseline_hot_resident = baseline_count_hot();
        t.assert_true("bijection", f.bijection());
        t.assert_true("ws_ema exceeded n_slots under n_tokens==1 thrash", raised);
    });

    t.test("anti-thrash keeps hot experts, pure LRU loses them", [&](testing & t) {
        size_t hits = 0;
        for (int32_t il = 0; il < n_layer; ++il) {
            const auto r = f.run(il, hot, 1, (int32_t) hot.size());
            hits += r.n_hit;
        }
        t.assert_equal("policy keeps all hot experts", (size_t) n_layer*hot.size(), hits);
        t.assert_true("pure LRU keeps fewer hot experts than the policy",
                baseline_hot_resident < n_layer*(int32_t) hot.size());
    });
}

static void check_predictor_accuracy(testing & t) {
    t.test("correlated cross-layer transitions predicted accurately", [&](testing & t) {
        moe_cache_predictor pred;
        pred.init(4, 32);
        for (int step = 0; step < 8; ++step) {
            pred.observe(0, 1, { 10, 11 });
            pred.observe(0, 2, { 20, 21 });
            pred.observe(1, 10, { 3, 4 });
        }
        std::vector<int32_t> out;
        pred.predict_next_layer(0, { 1 }, 4, out);
        t.assert_equal("two candidates for l0 e1", (size_t) 2, out.size());
        t.assert_equal("first candidate", (int32_t) 10, out[0]);
        t.assert_equal("second candidate", (int32_t) 11, out[1]);

        pred.predict_next_layer(0, { 2 }, 1, out);
        t.assert_equal("respects max_prefetch=1", (size_t) 1, out.size());
        t.assert_equal("lowest id wins tie", (int32_t) 20, out[0]);

        pred.predict_next_layer(1, { 10 }, 4, out);
        t.assert_equal("layer 1 predicts layer 2", (size_t) 2, out.size());
        t.assert_equal("l2 first candidate", (int32_t) 3, out[0]);
        t.assert_equal("l2 second candidate", (int32_t) 4, out[1]);
    });

    t.test("uniform noise filtered by min_confidence threshold", [&](testing & t) {
        moe_cache_predictor pred;
        pred.init(2, 32, moe_cache_predictor::default_top_k,
                moe_cache_predictor::default_decay, 0.35f, 1.5f);
        for (int step = 0; step < 64; ++step) {
            const int32_t d = step % 32;
            pred.observe(0, 0, { d });
        }
        std::vector<int32_t> out;
        pred.predict_next_layer(0, { 0 }, 4, out);
        t.assert_equal("uniform noise produces zero confident predictions", (size_t) 0, out.size());
    });

    t.test("bounded capacity and regime shift adaptation", [&](testing & t) {
        moe_cache_predictor pred;
        pred.init(2, 32, 2);
        const size_t expected_table_size = (size_t) 2 * 32 * 2;
        for (int step = 0; step < 12; ++step) {
            pred.observe(0, 3, { 4, 5 });
        }
        std::vector<int32_t> out;
        pred.predict_next_layer(0, { 3 }, 2, out);
        t.assert_equal("initial regime matches", (size_t) 2, out.size());
        t.assert_equal("initial regime e0", (int32_t) 4, out[0]);
        t.assert_equal("initial regime e1", (int32_t) 5, out[1]);

        // shift to a new routing regime
        for (int step = 0; step < 24; ++step) {
            pred.observe(0, 3, { 18, 19 });
        }
        t.assert_equal("table size stays strictly bounded", expected_table_size, pred.table.size());
        pred.predict_next_layer(0, { 3 }, 2, out);
        t.assert_equal("adapted regime count", (size_t) 2, out.size());
        t.assert_equal("adapted regime e0", (int32_t) 18, out[0]);
        t.assert_equal("adapted regime e1", (int32_t) 19, out[1]);
    });

    t.test("duplicate aggregation boosts consensus score", [&](testing & t) {
        moe_cache_predictor pred;
        pred.init(2, 16, 4, 0.875f, 0.35f, 1.5f);
        // src 0 predicts 7 (100% -> 1.0) and 8 (50%); src 1 predicts 8 (100%)
        for (int i = 0; i < 10; ++i) {
            pred.observe(0, 0, { 7, (i % 2 == 0) ? 8 : 9 });
            pred.observe(0, 1, { 8 });
        }
        // Check noisy-OR consensus: src 3 -> 5 (p~0.6) and 6 (p~0.6), src 4 -> 6 (p~0.6)
        for (int i = 0; i < 20; ++i) {
            if (i % 5 < 3) {
                pred.observe(0, 3, { 5, 6 });
            } else {
                pred.observe(0, 3, { 14 });
            }
            if (i % 5 < 3) {
                pred.observe(0, 4, { 6 });
            } else {
                pred.observe(0, 4, { 15 });
            }
        }
        std::vector<int32_t> out;
        pred.predict_next_layer(0, { 3, 4, 3 }, 2, out);
        t.assert_equal("consensus returns two experts", (size_t) 2, out.size());
        t.assert_equal("consensus expert 6 ranks first", (int32_t) 6, out[0]);
        t.assert_equal("single-source expert 5 ranks second", (int32_t) 5, out[1]);
    });

    t.test("boundary inputs and reset safety", [&](testing & t) {
        moe_cache_predictor pred;
        pred.init(2, 16);
        std::vector<int32_t> out = { 1, 2 };
        pred.observe(-1, 0, { 1 });
        pred.observe(1, 0, { 1 }); // last layer has no next layer
        pred.observe(0, -1, { 1 });
        pred.observe(0, 16, { 1 });
        pred.observe(0, 0, { -1, 16, 2, 2, 2 });
        pred.observe(0, 0, { 2 });
        pred.predict_next_layer(1, { 0 }, 4, out);
        t.assert_equal("last layer predicts empty", (size_t) 0, out.size());
        pred.predict_next_layer(0, { 0 }, 0, out);
        t.assert_equal("max_prefetch=0 predicts empty", (size_t) 0, out.size());
        pred.predict_next_layer(0, { 0 }, 4, out);
        t.assert_equal("dedup dst expert predicted once", (size_t) 1, out.size());
        t.assert_equal("valid dst expert id", (int32_t) 2, out[0]);
        pred.reset();
        pred.predict_next_layer(0, { 0 }, 4, out);
        t.assert_equal("reset clears predictions", (size_t) 0, out.size());
    });
}

static void check_prefetch_cold_only_invariant(testing & t) {
    t.test("uses free slots first and leaves crf/clock untouched", [&](testing & t) {
        lru_fixture f(2, 16, 6);
        // warm layer 0 experts 0, 1 into class >= 2
        for (int i = 0; i < 6; ++i) {
            t.assert_true("warm ok", f.run(0, { 0, 1 }, 1, 2).ok);
        }
        const float   crf_before   = f.lru.crf[f.lru.make_key(1, 5)];
        const int64_t clock_before = f.lru.clock[1];
        const int64_t last_before  = f.lru.last_use[f.lru.make_key(1, 5)];

        std::vector<moe_cache_lru::fill> pfills;
        t.assert_true("plan_prefetch ok", f.lru.plan_prefetch(1, { 5, 6 }, 0, pfills));
        t.assert_equal("two free-slot prefetches", (size_t) 2, pfills.size());
        t.assert_true("expert 5 prefetched", f.resident(1, 5));
        t.assert_true("expert 6 prefetched", f.resident(1, 6));
        t.assert_equal("prefetched expert in class 0", (int8_t) 0, f.lru.list_of[f.maps[1][5]]);
        t.assert_equal("crf untouched", crf_before, f.lru.crf[f.lru.make_key(1, 5)]);
        t.assert_equal("clock untouched", clock_before, f.lru.clock[1]);
        t.assert_equal("last_use untouched", last_before, f.lru.last_use[f.lru.make_key(1, 5)]);
        t.assert_true("hot experts still resident", f.resident(0, 0) && f.resident(0, 1));
        t.assert_true("full invariant", f.full_invariant());
    });

    t.test("never evicts hot (class >= 2) or active-layer experts", [&](testing & t) {
        lru_fixture f(2, 16, 4);
        // fill slots with 2 hot experts (layer 0: 0, 1) -> class >= 2
        for (int i = 0; i < 6; ++i) {
            t.assert_true("warm hot ok", f.run(0, { 0, 1 }, 1, 2).ok);
        }
        t.assert_true("0 is hot", f.lru.crf[f.lru.make_key(0, 0)] >= moe_cache_lru::hot_crf_threshold);
        t.assert_true("1 is hot", f.lru.crf[f.lru.make_key(0, 1)] >= moe_cache_lru::hot_crf_threshold);

        // fill remaining 2 slots with cold active-layer experts (layer 0: 2, 3) -> class 0
        t.assert_true("active cold ok", f.run(0, { 0, 1, 2, 3 }, 1, 4).ok);
        t.assert_equal("cache full", (int32_t) 4, f.lru.n_filled);

        std::vector<moe_cache_lru::fill> pfills;
        t.assert_true("plan_prefetch ok", f.lru.plan_prefetch(1, { 8, 9 }, 0, pfills));
        t.assert_equal("zero evictions allowed", (size_t) 0, pfills.size());
        t.assert_true("hot 0 kept", f.resident(0, 0));
        t.assert_true("hot 1 kept", f.resident(0, 1));
        t.assert_true("active cold 2 kept", f.resident(0, 2));
        t.assert_true("active cold 3 kept", f.resident(0, 3));
        t.assert_true("full invariant", f.full_invariant());
    });

    t.test("evicts cold class-0/1 non-active slots without touching hot or candidates", [&](testing & t) {
        lru_fixture f(3, 16, 6);
        // 2 hot experts in layer 0 (class >= 2)
        for (int i = 0; i < 6; ++i) {
            t.assert_true("warm hot ok", f.run(0, { 0, 1 }, 1, 2).ok);
        }
        // 2 cold experts in layer 2 (class 0)
        t.assert_true("cold l2 ok", f.run(2, { 10, 11 }, 1, 2).ok);
        // 2 active cold experts in layer 0 (class 0)
        t.assert_true("active l0 ok", f.run(0, { 0, 1, 2, 3 }, 1, 4).ok);

        std::vector<moe_cache_lru::fill> pfills;
        // prefetch 3 candidates into layer 1: only 2 cold slots (layer 2: 10, 11) are evictable
        t.assert_true("plan_prefetch ok", f.lru.plan_prefetch(1, { 7, 8, 9 }, 0, pfills));
        t.assert_equal("exactly 2 cold slots reused", (size_t) 2, pfills.size());
        t.assert_true("hot 0 kept", f.resident(0, 0));
        t.assert_true("hot 1 kept", f.resident(0, 1));
        t.assert_true("active cold 2 kept", f.resident(0, 2));
        t.assert_true("active cold 3 kept", f.resident(0, 3));
        t.assert_true("candidate 7 prefetched", f.resident(1, 7));
        t.assert_true("candidate 8 prefetched", f.resident(1, 8));
        t.assert_true("candidate 9 skipped safely", !f.resident(1, 9));
        t.assert_true("full invariant", f.full_invariant());

        // null slot_map target layer fails cleanly
        f.lru.slot_map[2] = nullptr;
        t.assert_true("null slot_map returns false", !f.lru.plan_prefetch(2, { 4 }, 0, pfills));
    });

    t.test("fallback protects all active_layer slots when not last_planned_layer", [&](testing & t) {
        lru_fixture f(2, 16, 4);
        // layer 0 has cold experts 0, 1; layer 1 has cold experts 2, 3
        t.assert_true("l0 ok", f.run(0, { 0, 1 }, 1, 2).ok);
        t.assert_true("l1 ok", f.run(1, { 2, 3 }, 1, 2).ok);
        // last_planned_layer is 1, while active_layer passed is 0: all of layer 0 protected
        std::vector<moe_cache_lru::fill> pfills;
        t.assert_true("plan_prefetch ok", f.lru.plan_prefetch(1, { 5, 6 }, 0, pfills));
        t.assert_equal("only layer 1 non-candidate cold slots reused", (size_t) 2, pfills.size());
        t.assert_true("l0 e0 kept", f.resident(0, 0));
        t.assert_true("l0 e1 kept", f.resident(0, 1));
        t.assert_true("l1 e5 prefetched", f.resident(1, 5));
        t.assert_true("l1 e6 prefetched", f.resident(1, 6));
        t.assert_true("full invariant", f.full_invariant());
    });
}

static void check_prefetch_bijection_fuzz(testing & t) {
    t.test("1500 randomized steps with prefetch keep full invariant and protect hot/active", [&](testing & t) {
        const int32_t n_layer  = 4;
        const int32_t n_expert = 32;
        const int32_t n_slots  = 12;

        lru_fixture f(n_layer, n_expert, n_slots);
        moe_cache_predictor pred;
        pred.init(n_layer, n_expert);

        uint32_t seed = 0x51a3c0deu;
        auto next_u32 = [&]() {
            seed = seed * 1664525u + 1013904223u;
            return seed;
        };

        std::vector<int32_t> prev_uniq;
        int32_t prev_layer = -1;
        std::vector<int32_t> cands;
        std::vector<moe_cache_lru::fill> pfills;
        bool ok = true;

        for (int step = 0; step < 1500 && ok; ++step) {
            const int32_t il = step % n_layer;
            const bool is_wide = (step % 97) == 0;
            const int32_t n_tokens = is_wide ? 16 : (1 + (int32_t) (next_u32() % 4));
            const int32_t n_used   = 1 + (int32_t) (next_u32() % 3);
            std::vector<int32_t> ids;
            ids.reserve((size_t) n_tokens * (size_t) n_used);
            for (int32_t i = 0; i < n_tokens * n_used; ++i) {
                // mix hot low experts with randomized cold experts
                const uint32_t r = next_u32();
                const int32_t e = ((r & 3u) == 0u) ? (int32_t) ((r >> 2) % 4) : (int32_t) ((r >> 5) % n_expert);
                ids.push_back(e);
            }

            const auto r = f.run(il, ids, n_tokens, n_used, 4, (step % 5 == 0) ? 1 : 0);
            if (!r.ok) {
                continue;
            }
            if (!f.full_invariant()) {
                ok = false;
                break;
            }

            if (is_wide) {
                prev_layer = -1;
                prev_uniq.clear();
                continue;
            }

            if (prev_layer >= 0 && prev_layer + 1 == il && !prev_uniq.empty()) {
                for (int32_t src_e : prev_uniq) {
                    pred.observe(prev_layer, src_e, f.lru.uniq);
                }
            }
            prev_layer = il;
            prev_uniq  = f.lru.uniq;

            const int32_t next_il = il + 1;
            if (next_il < n_layer) {
                // snapshot hot experts and active-layer selected experts before prefetch
                std::vector<int32_t> protected_keys;
                for (int32_t s = 0; s < n_slots; ++s) {
                    const int32_t key = f.lru.key_of[s];
                    if (key < 0) {
                        continue;
                    }
                    const bool is_hot = f.lru.list_of[s] >= 2 || f.lru.crf[key] >= moe_cache_lru::hot_crf_threshold;
                    const bool is_active = f.lru.is_selected(il, key);
                    if (is_hot || is_active) {
                        protected_keys.push_back(key);
                    }
                }

                pred.predict_next_layer(il, f.lru.uniq, 3, cands);
                if (!f.lru.plan_prefetch(next_il, cands, il, pfills)) {
                    ok = false;
                    break;
                }
                if (!f.full_invariant()) {
                    ok = false;
                    break;
                }
                for (int32_t key : protected_keys) {
                    if (!f.resident(f.lru.key_layer(key), f.lru.key_expert(key))) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        t.assert_true("all 1500 prefetch steps preserve full invariant and protect hot/active", ok);
    });
}

static void check_prefetch_hit_rate_gain(testing & t) {
    t.test("correlated MoE decode trace improves hit rate over no-prefetch baseline", [&](testing & t) {
        const int32_t n_layer   = 4;
        const int32_t n_expert  = 128;
        const int32_t n_slots   = 16; // 4 hot (1/layer) + 12 cold working slots
        const int32_t n_topics  = 24; // 24 topics >> 12 cold slots -> LRU misses on topic switches
        const int32_t n_passes  = 3;  // episodic topics stay cold (class 0/1) while hot experts hit class >= 2
        const int32_t n_used    = 2;
        const int32_t n_steps   = n_topics * n_passes;

        // 1 shared hot expert (id 0) plus 1 topic-specific correlated expert per layer
        auto topic_experts = [&](int32_t topic, int32_t il) -> std::vector<int32_t> {
            const int32_t cold_e = 1 + ((topic * 5 + il * 17) % (n_expert - 1));
            return { 0, cold_e };
        };

        lru_fixture base_fix(n_layer, n_expert, n_slots);
        lru_fixture pref_fix(n_layer, n_expert, n_slots);
        moe_cache_predictor pred;
        pred.init(n_layer, n_expert);

        // warm the shared hot experts (0 per layer) so they reach class >= 2 before the trace
        for (int32_t w = 0; w < 6; ++w) {
            for (int32_t il = 0; il < n_layer; ++il) {
                t.assert_true("warm base ok", base_fix.run(il, { 0 }, 1, 1).ok);
                t.assert_true("warm pref ok", pref_fix.run(il, { 0 }, 1, 1).ok);
            }
        }

        size_t base_hits = 0;
        size_t pref_hits = 0;
        size_t base_cold_hits = 0;
        size_t pref_cold_hits = 0;
        size_t cold_lookups = 0;
        size_t total_lookups = 0;
        size_t total_prefetched = 0;
        bool hot_preserved = true;
        std::vector<int32_t> cands;
        std::vector<moe_cache_lru::fill> pfills;
        std::vector<int32_t> prev_uniq;
        int32_t prev_layer = -1;

        for (int32_t step = 0; step < n_steps; ++step) {
            // cycle through episodic topics so layer 0 predicts layers 1..3 ahead of demand
            const int32_t topic = step % n_topics;
            for (int32_t il = 0; il < n_layer; ++il) {
                const auto ids = topic_experts(topic, il);
                total_lookups += ids.size();
                cold_lookups += 1;

                const auto rb = base_fix.run(il, ids, 1, n_used);
                t.assert_true("base ok", rb.ok && base_fix.bijection());
                base_hits += rb.n_hit;
                if (rb.n_hit > 0) {
                    base_cold_hits += rb.n_hit - (base_fix.resident(il, 0) ? 1 : 0);
                }

                const auto rp = pref_fix.run(il, ids, 1, n_used);
                t.assert_true("pref ok", rp.ok && pref_fix.bijection());
                pref_hits += rp.n_hit;
                if (rp.n_hit > 0) {
                    pref_cold_hits += rp.n_hit - (pref_fix.resident(il, 0) ? 1 : 0);
                }

                if (prev_layer >= 0 && prev_layer + 1 == il && !prev_uniq.empty()) {
                    for (int32_t src_e : prev_uniq) {
                        pred.observe(prev_layer, src_e, pref_fix.lru.uniq);
                    }
                }
                prev_layer = il;
                prev_uniq  = pref_fix.lru.uniq;

                if (il + 1 < n_layer) {
                    // predict only from the topic-specific routing expert
                    pred.predict_next_layer(il, pref_fix.lru.uniq, (size_t) n_used, cands);
                    if (!cands.empty()) {
                        t.assert_true("prefetch ok", pref_fix.lru.plan_prefetch(il + 1, cands, il, pfills));
                        t.assert_true("prefetch bijection", pref_fix.bijection());
                        total_prefetched += pfills.size();
                        for (int32_t hl = 0; hl < n_layer; ++hl) {
                            hot_preserved = hot_preserved && pref_fix.resident(hl, 0);
                        }
                    }
                }
            }
        }

        const double base_rate = 100.0 * (double) base_hits / (double) total_lookups;
        const double pref_rate = 100.0 * (double) pref_hits / (double) total_lookups;
        const double base_cold_rate = 100.0 * (double) base_cold_hits / (double) cold_lookups;
        const double pref_cold_rate = 100.0 * (double) pref_cold_hits / (double) cold_lookups;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "MO-03 correlated trace: baseline=" << base_hits << "/" << total_lookups
            << " (" << base_rate << "%, cold " << base_cold_hits << "/" << cold_lookups
            << " = " << base_cold_rate << "%), prefetch=" << pref_hits << "/" << total_lookups
            << " (" << pref_rate << "%, cold " << pref_cold_hits << "/" << cold_lookups
            << " = " << pref_cold_rate << "%), admitted=" << total_prefetched;
        t.out << "  " << oss.str() << "\n";

        t.assert_true("all hot experts preserved during prefetch", hot_preserved);
        t.assert_true("prefetch admitted candidates", total_prefetched > 0);
        t.assert_true("prefetch strictly improves hit rate over baseline", pref_hits > base_hits);
        t.assert_true("prefetch cold hit rate gain >= 20pp on correlated trace", (pref_cold_rate - base_cold_rate) >= 20.0);
    });
}

static void check_prefetch_disabled_parity(testing & t) {
    t.test("disabled prefetch is state-identical to legacy plan()", [&](testing & t) {
        const int32_t n_layer  = 3;
        const int32_t n_expert = 24;
        const int32_t n_slots  = 10;
        lru_fixture legacy(n_layer, n_expert, n_slots);
        lru_fixture optin_off(n_layer, n_expert, n_slots);

        uint32_t seed = 0xfeedfaceu;
        bool identical = true;
        for (int step = 0; step < 200 && identical; ++step) {
            const int32_t il = step % n_layer;
            seed = seed * 1664525u + 1013904223u;
            const int32_t e0 = (int32_t) ((seed >> 4) % n_expert);
            seed = seed * 1664525u + 1013904223u;
            const int32_t e1 = (int32_t) ((seed >> 4) % n_expert);
            const std::vector<int32_t> ids = { e0, e1 };

            const auto rl = legacy.run(il, ids, 1, 2);
            const auto ro = optin_off.run(il, ids, 1, 2);
            // empty candidate list with prefetch disabled is a pure no-op
            std::vector<moe_cache_lru::fill> pfills;
            optin_off.lru.plan_prefetch(il + 1, {}, il, pfills);

            identical = identical &&
                pfills.empty() &&
                rl.ok == ro.ok &&
                rl.n_hit == ro.n_hit &&
                rl.fills.size() == ro.fills.size() &&
                legacy.maps == optin_off.maps &&
                legacy.lru.key_of == optin_off.lru.key_of &&
                legacy.lru.crf == optin_off.lru.crf &&
                legacy.lru.last_use == optin_off.lru.last_use &&
                legacy.lru.clock == optin_off.lru.clock;
        }
        t.assert_true("disabled prefetch matches legacy state identically", identical);
    });
}

static void test_tier2_ram_cache_lru_and_invariants(testing & t) {
    t.test("tier2 LRU invariants, partial tail zero-fill, and eviction order", [&](testing & t) {
        constexpr size_t B = 1ull << moe_tier2_ram_cache::DEFAULT_BLOCK_SHIFT; // 256 KiB
        constexpr size_t N_SLOTS = 16;
        moe_tier2_ram_cache cache;
        t.assert_true("init_owned succeeds", cache.init_owned(N_SLOTS * B, moe_tier2_ram_cache::DEFAULT_BLOCK_SHIFT, moe_tier2_ram_cache::eviction_policy::LRU));
        t.assert_true("initial invariants hold", cache.check_invariants());

        std::vector<uint8_t> payload(B, 0);
        for (uint64_t blk = 0; blk < N_SLOTS; ++blk) {
            std::fill(payload.begin(), payload.end(), (uint8_t) (0x20u + blk));
            const size_t n_valid = (blk == 5) ? (B / 2 + 17) : B;
            const uint64_t key = moe_tier2_ram_cache::make_key(1, blk);
            cache.begin_step(B);
            t.assert_true("insert succeeds", cache.insert(key, payload.data(), n_valid));
            t.assert_true("invariants hold after insert", cache.check_invariants());
        }

        // Verify partial tail block zero-fill and unaligned sub-block offset read.
        const uint64_t key5 = moe_tier2_ram_cache::make_key(1, 5);
        uint8_t * ptr5 = cache.peek(key5);
        t.assert_true("partial block resident", ptr5 != nullptr);
        if (ptr5 != nullptr) {
            t.assert_true("unaligned valid byte matches", ptr5[B / 2 + 16] == (uint8_t) (0x20u + 5));
            t.assert_true("tail padding zero-filled", ptr5[B / 2 + 17] == 0 && ptr5[B - 1] == 0);
        }

        // Touch block 0 so block 1 becomes the LRU victim.
        cache.begin_step(B);
        t.assert_true("lookup block 0 hits", cache.lookup(moe_tier2_ram_cache::make_key(1, 0)) != nullptr);
        t.assert_true("invariants hold after lookup", cache.check_invariants());

        std::fill(payload.begin(), payload.end(), (uint8_t) 0xEEu);
        cache.begin_step(B);
        t.assert_true("insert block 16 evicts LRU", cache.insert(moe_tier2_ram_cache::make_key(1, 16), payload.data(), B));
        t.assert_true("block 0 preserved after touch", cache.peek(moe_tier2_ram_cache::make_key(1, 0)) != nullptr);
        t.assert_true("block 1 evicted as LRU", cache.peek(moe_tier2_ram_cache::make_key(1, 1)) == nullptr);
        t.assert_true("block 16 present", cache.peek(moe_tier2_ram_cache::make_key(1, 16)) != nullptr);
        t.assert_true("invariants hold after eviction", cache.check_invariants());
    });
}

static void test_tier2_ram_cache_crf_admit_and_decay(testing & t) {
    t.test("tier2 CRF_ADMIT class promotion, cold scan bypass, and decay", [&](testing & t) {
        constexpr size_t B = 1ull << 12; // 4 KiB blocks for fast ASan test
        constexpr size_t N_SLOTS = 16;
        std::vector<uint8_t> backing(N_SLOTS * B, 0);
        moe_tier2_ram_cache cache;
        t.assert_true("init_with_pool succeeds", cache.init_with_pool(backing.data(), backing.size(), 12, moe_tier2_ram_cache::eviction_policy::CRF_ADMIT, 64.0f));

        std::vector<uint8_t> buf(B, 0x42u);
        // Fill all 16 slots across distinct generations.
        for (uint64_t blk = 0; blk < N_SLOTS; ++blk) {
            cache.begin_step(B);
            t.assert_true("fill insert ok", cache.insert(moe_tier2_ram_cache::make_key(0, blk), buf.data(), B));
        }
        // Promote every slot above score 1.0 so cold one-shot scans are bypassed by CRF_ADMIT.
        for (int round = 0; round < 3; ++round) {
            for (uint64_t blk = 0; blk < N_SLOTS; ++blk) {
                cache.begin_step(B);
                t.assert_true("hot lookup ok", cache.lookup(moe_tier2_ram_cache::make_key(0, blk)) != nullptr);
            }
        }
        const int32_t s0 = cache.index.at(moe_tier2_ram_cache::make_key(0, 0));
        t.assert_true("hot slot promoted above class 0", cache.class_of[s0] > 0);
        t.assert_true("invariants hold after promotion", cache.check_invariants());

        // Cold one-shot block should be bypassed when all resident slots have higher decayed score.
        cache.begin_step(B);
        const bool admitted_cold = cache.insert(moe_tier2_ram_cache::make_key(0, 99), buf.data(), B);
        t.assert_true("CRF_ADMIT rejects cold one-shot block", !admitted_cold);
        t.assert_true("bypasses counter incremented", cache.bypasses == 1);
        t.assert_true("invariants hold after bypass", cache.check_invariants());

        // Advance past many half-lives so stale hot scores decay below a fresh admission (sc=1.0).
        for (int step = 0; step < 220; ++step) {
            cache.begin_step(B);
        }
        const bool admitted_after_decay = cache.insert(moe_tier2_ram_cache::make_key(0, 100), buf.data(), B);
        t.assert_true("decayed stale hot slot can be evicted", admitted_after_decay);
        t.assert_true("new block resident after decay", cache.peek(moe_tier2_ram_cache::make_key(0, 100)) != nullptr);
        t.assert_true("invariants hold after decay eviction", cache.check_invariants());
    });
}

static void test_tier2_ram_cache_prefill_bypass_and_gen_pin(testing & t) {
    t.test("tier2 wide-prefill bypass (>25%) and same-generation pin safety", [&](testing & t) {
        constexpr size_t B = 1ull << 12; // 4 KiB
        constexpr size_t N_SLOTS = 16;
        std::vector<uint8_t> backing(N_SLOTS * B, 0);
        moe_tier2_ram_cache cache;
        t.assert_true("init_with_pool ok", cache.init_with_pool(backing.data(), backing.size(), 12, moe_tier2_ram_cache::eviction_policy::LRU, 64.0f));

        t.assert_true("request <= 25% allows admission", cache.begin_step((N_SLOTS * B) / 4));
        t.assert_true("request > 25% bypasses admission", !cache.begin_step((N_SLOTS * B) / 4 + 1));

        std::vector<uint8_t> buf(B, 0x7Au);
        // Touch all 16 slots in one generation so none may be evicted inside that same generation.
        cache.begin_step(B);
        for (uint64_t blk = 0; blk < N_SLOTS; ++blk) {
            t.assert_true("gen-pin insert ok", cache.insert(moe_tier2_ram_cache::make_key(2, blk), buf.data(), B));
        }
        const bool extra = cache.insert(moe_tier2_ram_cache::make_key(2, N_SLOTS), buf.data(), B);
        t.assert_true("no eviction inside same DMA generation", !extra);
        t.assert_true("invariants hold under gen-pin", cache.check_invariants());

        // Safe numeric env parser checks (reject trailing junk, empty, and overflow).
        long long iv = 0;
        float fv = 0.0f;
        t.assert_true("parse_env_i64 accepts valid", moe_tier2_ram_cache::parse_env_i64("512", iv) && iv == 512);
        t.assert_true("parse_env_i64 rejects trailing junk", !moe_tier2_ram_cache::parse_env_i64("512x", iv));
        t.assert_true("parse_env_i64 rejects overflow", !moe_tier2_ram_cache::parse_env_i64("99999999999999999999999", iv));
        t.assert_true("parse_env_f32 accepts valid", moe_tier2_ram_cache::parse_env_f32("128.5", fv) && fv == 128.5f);
        t.assert_true("parse_env_f32 rejects nan", !moe_tier2_ram_cache::parse_env_f32("nan", fv));
    });
}

static void check_host_tier(testing & t) {
    t.test("host tier: unused() and assign() fill the tier for large batches, plan() looks up the misses of the device", [&](testing & t) {
        // 2 layers, 8 experts, 4 slots of the host tier, as fill_host_slots / prepare_host_cache use it
        lru_fixture f(2, 8, 4);

        // the misses of the device cache of layer 0 are read into the tier: experts 0 and 1 take the first two slots
        const auto r0 = f.run(0, { 0, 1 }, 1, 2);
        t.assert_true("lookup of two misses plans two fills", r0.ok && r0.n_hit == 0 && r0.fills.size() == 2);
        t.assert_true("invariants hold after the fills", f.full_invariant());

        // a large batch fills the unused slots first, in order
        t.assert_true("the next unused slot is the first empty one", f.lru.unused() == 2);
        int32_t s = f.lru.unused();
        f.lru.use(1, f.lru.make_key(1, 5));
        f.lru.assign(s, 1, 5);
        t.assert_true("assigned expert maps to its slot", f.maps[1][5] == s && f.lru.key_of[s] == f.lru.make_key(1, 5) && f.lru.n_filled == 3);
        t.assert_true("invariants hold after assign", f.full_invariant());
        t.assert_true("the next unused slot follows", f.lru.unused() == 3);
        s = f.lru.unused();
        f.lru.use(1, f.lru.make_key(1, 6));
        f.lru.assign(s, 1, 6);
        t.assert_true("no unused slot once the tier is full", f.lru.n_filled == 4 && f.lru.unused() == -1);

        // a full tier gives a large batch the slot of an expert that the device cache also has: the old expert maps to empty again
        f.lru.use(0, f.lru.make_key(0, 3));
        f.lru.assign(0, 0, 3);
        t.assert_true("replaced expert is no longer in the tier", f.maps[0][0] == 4 && f.maps[0][3] == 0 && f.lru.n_filled == 4);
        t.assert_true("invariants hold after a replacement", f.full_invariant());

        // the device misses of layer 1: the two filled experts hit, the third takes the victim of plan()
        const auto r1 = f.run(1, { 5, 6, 7 }, 1, 3);
        t.assert_true("two hits and one miss", r1.ok && r1.n_hit == 2 && r1.fills.size() == 1 && r1.fills[0].expert == 7);
        t.assert_true("invariants hold after the lookup", f.full_invariant());

        // a lookup that demands more distinct experts than the tier holds fails, the caller reads without the tier
        const auto r2 = f.run(0, { 0, 1, 2, 3, 4 }, 1, 5);
        t.assert_true("more misses than slots fails", !r2.ok);
        t.assert_true("invariants hold after the failed lookup", f.full_invariant());
    });
}

int main() {
    testing t;
    t.test("normal_decode", [&](testing & t) { check_normal_decode(t); });
    t.test("over_capacity", [&](testing & t) { check_over_capacity(t); });
    t.test("belady_thrash", [&](testing & t) { check_belady_thrash(t); });
    t.test("multilayer_window_thrash", [&](testing & t) { check_multilayer_window_thrash(t); });
    t.test("wide_cold_prefill", [&](testing & t) { check_wide_cold_prefill(t); });
    t.test("edges", [&](testing & t) { check_edges(t); });
    t.test("predictor_accuracy", [&](testing & t) { check_predictor_accuracy(t); });
    t.test("prefetch_cold_only", [&](testing & t) { check_prefetch_cold_only_invariant(t); });
    t.test("prefetch_bijection_fuzz", [&](testing & t) { check_prefetch_bijection_fuzz(t); });
    t.test("prefetch_hit_rate_gain", [&](testing & t) { check_prefetch_hit_rate_gain(t); });
    t.test("prefetch_disabled_parity", [&](testing & t) { check_prefetch_disabled_parity(t); });
    t.test("host_tier", [&](testing & t) { check_host_tier(t); });
    t.test("tier2_ram_cache_lru", [&](testing & t) { test_tier2_ram_cache_lru_and_invariants(t); });
    t.test("tier2_ram_cache_crf_admit", [&](testing & t) { test_tier2_ram_cache_crf_admit_and_decay(t); });
    t.test("tier2_ram_cache_prefill_pin", [&](testing & t) { test_tier2_ram_cache_prefill_bypass_and_gen_pin(t); });
    return t.summary();
}
