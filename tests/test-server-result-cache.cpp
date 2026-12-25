// SV-10 unit test: deterministic result dedup and caching component.
// Standalone harness in the same style as the sibling server-lever tests.

#include "server-result-cache.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;
int g_checks   = 0;

void check(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

static sv10_request_fingerprint make_fp(
        const std::string & model    = "model:/models/tiny.gguf|size:1024|n_params:100|ftype:q4_0",
        const std::string & request  = "{\"prompt\":\"hello\",\"temperature\":0}") {
    return sv10_request_fingerprint{ model, request };
}

static sv10_generation_policy make_greedy_policy() {
    sv10_generation_policy p;
    p.temperature      = 0.0f;
    p.dynatemp_range   = 0.0f;
    p.mirostat         = 0;
    p.n_probs          = 0;
    p.n_cmpl           = 1;
    p.top_k            = 40;
    p.samplers_last    = sv10_sampler_hint::temperature;
    p.backend_sampling = false;
    p.stream           = false;
    return p;
}

// ---------------------------------------------------------------------------
// SHA-256 correctness (FIPS 180-4 test vectors).
// ---------------------------------------------------------------------------

static std::string hex_digest(const std::string & input) {
    return sv10_to_hex(sv10_sha256_bytes(input.data(), input.size()));
}

static void test_sha256_vectors() {
    CHECK(hex_digest("") ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(hex_digest("abc") ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    // Multi-block input covering the 448-bit boundary case.
    CHECK(hex_digest("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    // Incremental updates must equal the one-shot digest over the same bytes.
    const std::string msg = "stream-fed-message-split-across-multiple-update-calls";
    sv10_sha256 ctx;
    const size_t half = msg.size() / 2;
    ctx.update(msg.data(), half);
    ctx.update(msg.data() + half, msg.size() - half);
    const auto digest = ctx.finish();
    CHECK(sv10_to_hex(std::string(reinterpret_cast<const char *>(digest.data()), digest.size())) ==
        hex_digest(msg));
}

// ---------------------------------------------------------------------------
// Key computation: determinism, field sensitivity, salt bypass.
// ---------------------------------------------------------------------------

static void test_key_determinism_and_sensitivity() {
    const sv10_request_fingerprint fp = make_fp();
    CHECK(sv10_compute_result_key(fp) == sv10_compute_result_key(fp));
    CHECK(fp.is_valid());

    // Empty canonical request bytes are invalid input for callers.
    CHECK(!make_fp("model:x", "").is_valid());
    CHECK(!make_fp("", "{}").is_valid());

    // The key must change when the model identity changes.
    sv10_request_fingerprint other_model = make_fp("model:/models/other.gguf|size:2048|n_params:200|ftype:q8_0");
    CHECK(sv10_compute_result_key(fp) != sv10_compute_result_key(other_model));

    // The key must change when any output-affecting field changes.
    for (const char * req_alt : {
            "{\"prompt\":\"hello!!\",\"temperature\":0}",   // prompt bytes
            "{\"prompt\":\"hello\",\"temperature\":0.5}",   // temperature
            "{\"prompt\":\"hello\",\"temperature\":0,\"grammar\":\"root ::= x\"}", // grammar
            "{\"prompt\":\"hello\",\"temperature\":0,\"seed\":7}",
            "{\"prompt\":\"hello\",\"temperature\":0,\"cache_salt\":\"nonce-1\"}", // salt bypass
        }) {
        const sv10_request_fingerprint alt = make_fp(make_fp().model_identity, req_alt);
        CHECK(sv10_compute_result_key(fp) != sv10_compute_result_key(alt));
    }

    // Field boundaries must not alias: different split of the same bytes
    // across the two fields yields a different key.
    sv10_request_fingerprint shifted{
        make_fp().model_identity + "{\"prompt\":\"hello\",\"temperature\":0}",
        "",
    };
    CHECK(sv10_compute_result_key(fp) != sv10_compute_result_key(shifted));
}

// ---------------------------------------------------------------------------
// Determinism policy: greedy-only cacheability, sampled never cacheable.
// ---------------------------------------------------------------------------

static void test_generation_policy() {
    CHECK(make_greedy_policy().is_deterministic());

    // Any sampled configuration is rejected.
    {
        auto p = make_greedy_policy(); p.temperature = 0.8f;
        CHECK(!p.is_deterministic());
    }
    {
        // common/sampling.cpp tests temp == 0.0f exactly; negative temp with
        // a TEMPERATURE-last chain ends in dist(seed) and is sampled. The
        // server schema rejects negative temperature anyway.
        auto p = make_greedy_policy(); p.temperature = -0.01f;
        CHECK(!p.is_deterministic());
    }
    {
        auto p = make_greedy_policy(); p.dynatemp_range = 0.5f;
        CHECK(!p.is_deterministic());
    }
    {
        auto p = make_greedy_policy(); p.mirostat = 1;
        CHECK(!p.is_deterministic());
    }
    {
        auto p = make_greedy_policy(); p.n_probs = 5; // forces dist sampler
        CHECK(!p.is_deterministic());
    }
    {
        auto p = make_greedy_policy(); p.n_cmpl = 2;
        CHECK(!p.is_deterministic());
    }
    {
        auto p = make_greedy_policy(); p.stream = true;
        CHECK(!p.is_deterministic());
    }
    {
        auto p = make_greedy_policy(); p.backend_sampling = true;
        CHECK(!p.is_deterministic());
    }
    {
        // POST /control reasoning_end can mutate live slots mid-generation.
        auto p = make_greedy_policy(); p.reasoning_control = true;
        CHECK(!p.is_deterministic());
    }
    {
        auto p = make_greedy_policy(); p.samplers_last = sv10_sampler_hint::none;
        CHECK(!p.is_deterministic());
    }
    {
        auto p = make_greedy_policy(); p.samplers_last = sv10_sampler_hint::other;
        CHECK(!p.is_deterministic());
    }
    // top_k == 1 as the last sampler is the second greedy shape.
    {
        auto p = make_greedy_policy();
        p.samplers_last = sv10_sampler_hint::top_k;
        p.top_k = 1;
        CHECK(p.is_deterministic());
    }
    {
        auto p = make_greedy_policy();
        p.samplers_last = sv10_sampler_hint::top_k;
        p.top_k = 40;
        CHECK(!p.is_deterministic());
    }
    // top_k == 1 but temperature sampler last: only the temp==0 path counts.
    {
        auto p = make_greedy_policy();
        p.temperature = 0.7f;
        p.samplers_last = sv10_sampler_hint::temperature;
        CHECK(!p.is_deterministic());
    }
}

// ---------------------------------------------------------------------------
// Store: hit/miss semantics, immutability, exact metrics.
// ---------------------------------------------------------------------------

static void test_store_hit_miss_metrics() {
    sv10_result_cache cache;
    cache.set_enabled(true);
    std::string err;
    CHECK(cache.verify_invariants(&err));

    const std::string key = sv10_compute_result_key(make_fp());
    std::string payload;

    CHECK(!cache.lookup(key, payload));          // miss
    CHECK(cache.store(key, "{\"content\":\"hello\"}"));
    CHECK(cache.lookup(key, payload));           // hit
    CHECK(payload == "{\"content\":\"hello\"}");

    const sv10_cache_stats st = cache.stats();
    CHECK(st.lookups == 2);
    CHECK(st.hits == 1);
    CHECK(st.misses == 1);
    CHECK(st.stores == 1);
    CHECK(st.bytes_served == payload.size());
    CHECK(st.bytes_stored == payload.size());
    CHECK(cache.total_bytes() == payload.size());
    CHECK(cache.entry_count() == 1);
    CHECK(cache.verify_invariants(&err));

    // Re-store over the same key refreshes the payload without growth.
    CHECK(cache.store(key, "{\"content\":\"hello-2\"}"));
    CHECK(cache.lookup(key, payload));
    CHECK(payload == "{\"content\":\"hello-2\"}");
    CHECK(cache.entry_count() == 1);
    CHECK(cache.total_bytes() == payload.size());
    CHECK(cache.verify_invariants(&err));

    // Disabled cache never stores.
    sv10_result_cache off;
    CHECK(!off.store(key, "{}"));
    CHECK(!off.lookup(key, payload));
    CHECK(off.entry_count() == 0);

    // Empty keys and empty payloads are rejected without state changes.
    CHECK(!cache.store("", "{}"));
    CHECK(!cache.store("empty-payload-key", ""));
    CHECK(cache.entry_count() == 1);
    CHECK(cache.verify_invariants(&err));
}

// ---------------------------------------------------------------------------
// LRU eviction: entry budget and byte budget, oldest-first, exact counters.
// ---------------------------------------------------------------------------

static void test_lru_entry_eviction() {
    sv10_result_cache::config cfg;
    cfg.max_entries     = 3;
    cfg.max_bytes       = 1024 * 1024;
    cfg.max_value_bytes = 64 * 1024;
    sv10_result_cache cache(cfg);
    cache.set_enabled(true);

    std::vector<std::string> keys;
    for (int i = 0; i < 5; ++i) {
        keys.push_back(sv10_compute_result_key(make_fp("model:m", "{\"i\":" + std::to_string(i) + "}")));
    }
    for (int i = 0; i < 5; ++i) {
        std::string payload = "{\"i\":" + std::to_string(i) + "}";
        CHECK(cache.store(keys[i], payload));
    }
    CHECK(cache.entry_count() == 3);

    // The two oldest entries were evicted; the newest three survive.
    std::string payload;
    CHECK(!cache.lookup(keys[0], payload));
    CHECK(!cache.lookup(keys[1], payload));
    for (int i = 2; i < 5; ++i) {
        CHECK(cache.lookup(keys[i], payload));
    }
    const sv10_cache_stats st = cache.stats();
    CHECK(st.evictions_entries == 2);
    CHECK(st.evictions_bytes == 0);
    CHECK(st.stores == 5);
    CHECK(st.hits == 3);
    CHECK(st.misses == 2);

    // Touching keys[2] promotes it above keys[3] and keys[4].
    CHECK(cache.lookup(keys[2], payload));
    CHECK(cache.store(sv10_compute_result_key(make_fp("model:m", "{\"i\":5}")), "{\"i\":5}"));
    CHECK(!cache.lookup(keys[3], payload));
    CHECK(cache.lookup(keys[2], payload));
    CHECK(cache.entry_count() == 3);
    std::string err;
    CHECK(cache.verify_invariants(&err));
}

static void test_lru_byte_eviction() {
    sv10_result_cache::config cfg;
    cfg.max_entries     = 100;
    cfg.max_bytes       = 300;
    cfg.max_value_bytes = 128;
    sv10_result_cache cache(cfg);
    cache.set_enabled(true);

    std::vector<std::string> keys;
    for (int i = 0; i < 4; ++i) {
        keys.push_back(sv10_compute_result_key(make_fp("model:m", "{\"b\":" + std::to_string(i) + "}")));
        const std::string payload(100, char('a' + i)); // 100 bytes each
        CHECK(cache.store(keys[i], payload));
    }
    // Budget 300 holds at most three 100-byte payloads.
    CHECK(cache.entry_count() == 3);
    CHECK(cache.total_bytes() == 300);
    std::string payload;
    CHECK(!cache.lookup(keys[0], payload));
    for (int i = 1; i < 4; ++i) {
        CHECK(cache.lookup(keys[i], payload));
    }
    const sv10_cache_stats st = cache.stats();
    CHECK(st.evictions_bytes == 1);
    std::string err;
    CHECK(cache.verify_invariants(&err));

    // Oversized single entries are rejected before mutating state.
    const std::string big(129, 'x');
    sv10_result_cache::config cfg2;
    cfg2.max_value_bytes = 128;
    cfg2.max_bytes       = 300;
    cfg2.max_entries     = 100;
    sv10_result_cache cache2(cfg2);
    cache2.set_enabled(true);
    CHECK(!cache2.store(sv10_compute_result_key(make_fp("model:m", "{\"big\":1}")), big));
    CHECK(cache2.entry_count() == 0);
    CHECK(cache2.total_bytes() == 0);
    CHECK(cache2.stats().store_rejects_oversize == 1);
    CHECK(cache2.verify_invariants(&err));

    // A payload larger than the total budget is rejected too.
    const std::string huge(301, 'y');
    CHECK(!cache2.store(sv10_compute_result_key(make_fp("model:m", "{\"big\":2}")), huge));
    CHECK(cache2.total_bytes() == 0);
    CHECK(cache2.verify_invariants(&err));
}

static void test_clear_and_stats_json() {
    sv10_result_cache cache;
    cache.set_enabled(true);
    CHECK(cache.store("k1", "aaaa"));
    CHECK(cache.store("k2", "bb"));
    std::string sink;
    CHECK(cache.lookup("k1", sink));
    const std::string json = cache.stats_json();
    CHECK(json.find("\"enabled\":true") != std::string::npos);
    CHECK(json.find("\"entries\":2") != std::string::npos);
    CHECK(json.find("\"hits\":1") != std::string::npos);
    CHECK(json.find("\"bytes_served\":4") != std::string::npos);
    cache.clear();
    CHECK(cache.entry_count() == 0);
    CHECK(cache.total_bytes() == 0);
    std::string payload;
    CHECK(!cache.lookup("k1", payload));
    std::string err;
    CHECK(cache.verify_invariants(&err));
}

// ---------------------------------------------------------------------------
// Embedding dedup planning: unique compute slots + exact fan-out.
// ---------------------------------------------------------------------------

static void test_embedding_dedup_plan() {
    // All identical inputs: one compute slot, everyone fans out from it.
    {
        const sv10_dedup_plan plan = plan_embedding_dedup({ "t1", "t1", "t1" });
        CHECK(plan.ok);
        CHECK(plan.compute_slots.size() == 1);
        CHECK(plan.compute_slots[0] == 0);
        CHECK(plan.slot_of.size() == 3);
        CHECK(plan.slot_of[0] == 0 && plan.slot_of[1] == 0 && plan.slot_of[2] == 0);
    }
    // Mixed duplicates: first occurrence wins.
    {
        const sv10_dedup_plan plan = plan_embedding_dedup({ "a", "b", "a", "c", "b", "a" });
        CHECK(plan.ok);
        CHECK(plan.compute_slots == std::vector<size_t>({ 0, 1, 3 }));
        const std::vector<size_t> expected_slot_of = { 0, 1, 0, 2, 1, 0 };
        CHECK(plan.slot_of == expected_slot_of);
    }
    // All distinct: identity (no dedup, zero saved compute).
    {
        const sv10_dedup_plan plan = plan_embedding_dedup({ "x", "y", "z" });
        CHECK(plan.ok);
        CHECK(plan.compute_slots.size() == 3);
        for (size_t i = 0; i < 3; ++i) {
            CHECK(plan.slot_of[i] == i);
        }
    }
    // Empty request: valid empty plan.
    {
        const sv10_dedup_plan plan = plan_embedding_dedup({});
        CHECK(plan.ok);
        CHECK(plan.compute_slots.empty());
        CHECK(plan.slot_of.empty());
    }
    // Partition property on a pseudo-random workload: every index maps to a
    // real slot whose first occurrence equals the slot input, and distinct
    // slots never share an identity.
    {
        std::vector<std::string> keys;
        for (int i = 0; i < 200; ++i) {
            keys.push_back("ident-" + std::to_string((i * 37) % 23));
        }
        const sv10_dedup_plan plan = plan_embedding_dedup(keys);
        CHECK(plan.ok);
        CHECK(plan.slot_of.size() == keys.size());
        CHECK(plan.compute_slots.size() == 23);
        std::set<std::string> slot_idents;
        for (size_t s = 0; s < plan.compute_slots.size(); ++s) {
            slot_idents.insert(keys[plan.compute_slots[s]]);
        }
        CHECK(slot_idents.size() == plan.compute_slots.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            CHECK(plan.slot_of[i] < plan.compute_slots.size());
            CHECK(keys[plan.compute_slots[plan.slot_of[i]]] == keys[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// Concurrency: parallel lookups and stores keep exact accounting.
// ---------------------------------------------------------------------------

static void test_thread_safety() {
    sv10_result_cache::config cfg;
    cfg.max_entries     = 64;
    cfg.max_bytes       = 64 * 1024;
    cfg.max_value_bytes = 4096;
    sv10_result_cache cache(cfg);
    cache.set_enabled(true);

    std::vector<std::string> keys;
    for (int i = 0; i < 32; ++i) {
        keys.push_back(sv10_compute_result_key(make_fp("model:m", "{\"t\":" + std::to_string(i) + "}")));
    }

    std::atomic<int> bad_payloads(0);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([t, &cache, &keys, &bad_payloads]() {
            std::string payload;
            for (int round = 0; round < 500; ++round) {
                for (int i = 0; i < 32; ++i) {
                    if (cache.lookup(keys[i], payload)) {
                        // Payload must be self-consistent with its key.
                        if (payload.find("\"t\":" + std::to_string(i)) == std::string::npos) {
                            bad_payloads.fetch_add(1);
                        }
                    } else if ((i % 4) == t) {
                        cache.store(keys[i], "{\"t\":" + std::to_string(i) + "}");
                    }
                }
            }
        });
    }
    for (auto & th : threads) {
        th.join();
    }
    CHECK(bad_payloads.load() == 0);

    const sv10_cache_stats st = cache.stats();
    CHECK(st.hits + st.misses == st.lookups);
    CHECK(cache.entry_count() <= cfg.max_entries);
    CHECK(cache.total_bytes() <= cfg.max_bytes);
    std::string err;
    CHECK(cache.verify_invariants(&err));
}

} // namespace

int main() {
    test_sha256_vectors();
    test_key_determinism_and_sensitivity();
    test_generation_policy();
    test_store_hit_miss_metrics();
    test_lru_entry_eviction();
    test_lru_byte_eviction();
    test_clear_and_stats_json();
    test_embedding_dedup_plan();
    test_thread_safety();

    std::fprintf(stdout, "%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
