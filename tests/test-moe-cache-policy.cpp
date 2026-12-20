#include "testing.h"

#include "../src/llama-moe-cache-policy.h"

#include <algorithm>
#include <cstdint>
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

int main() {
    testing t;
    t.test("normal_decode", [&](testing & t) { check_normal_decode(t); });
    t.test("over_capacity", [&](testing & t) { check_over_capacity(t); });
    t.test("belady_thrash", [&](testing & t) { check_belady_thrash(t); });
    t.test("multilayer_window_thrash", [&](testing & t) { check_multilayer_window_thrash(t); });
    t.test("wide_cold_prefill", [&](testing & t) { check_wide_cold_prefill(t); });
    t.test("edges", [&](testing & t) { check_edges(t); });
    return t.summary();
}
