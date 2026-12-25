#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// SV-10: deterministic result dedup and caching for the server request path.
//
// Design invariants:
//   1. OFF by default: nothing is cached or served until the operator opts in
//      (SANDRUNE_RESULT_CACHE=1, parsed by the server). This header never
//      reads the environment itself, so policy stays explicit and testable.
//   2. Only deterministic generation is cacheable: greedy decoding
//      (last sampler TEMPERATURE with temperature == 0 and dynatemp_range 0,
//      or last sampler TOP_K with top_k == 1), n_probs == 0, mirostat
//      disabled, backend sampling disabled, and exactly one completion.
//      This mirrors the greedy predicate in common/sampling.cpp: any other
//      chain ends with llama_sampler_init_dist(seed), whose exact replay
//      cannot be guaranteed, so sampled requests are never cached. A
//      per-request salt/nonce field (cache_salt) is hashed into the key and
//      is the documented bypass.
//   3. The cache key is a self-contained FIPS 180-4 SHA-256 over a
//      length-prefixed frame of the model identity (path + size + n_params +
//      ftype) and the canonical request bytes (the full request object minus
//      fields that cannot affect output). A field absent from the key can
//      only cause false misses, never false hits, so the denylist direction
//      is fail-safe.
//   4. Bounded: dual LRU budgets (entry count and total payload bytes) plus
//      a per-entry cap. Eviction only ever shrinks the store; oversize
//      stores are rejected before mutating state.
//   5. Thread-safe: every public method holds the lock; no re-entrant calls.
//   6. Metrics are exact counters: hits + misses == lookups, and bytes
//      tracked equal the sum of live payload sizes at all times.
//   7. Embedding dedup planning is a pure function over exact binary
//      identity keys: each input index maps to the unique slot of its first
//      occurrence, so identical inputs fan out from one computation and the
//      result is numerically identical to the uncached path.

//
// Self-contained FIPS 180-4 SHA-256 (same construction as the one used by
// the persistent prefix index), so this header compiles standalone with
// zero external dependencies.
//
struct sv10_sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t bit_len = 0;
    uint8_t  buf[64] = {};
    size_t   buf_len = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    static uint32_t read_be32(const uint8_t * p) {
        return (uint32_t(p[0]) << 24) |
               (uint32_t(p[1]) << 16) |
               (uint32_t(p[2]) << 8)  |
               uint32_t(p[3]);
    }

    static void write_be32(uint8_t * p, uint32_t v) {
        p[0] = uint8_t((v >> 24) & 0xffu);
        p[1] = uint8_t((v >> 16) & 0xffu);
        p[2] = uint8_t((v >>  8) & 0xffu);
        p[3] = uint8_t( v        & 0xffu);
    }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            w[i] = read_be32(block + i * 4);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

        for (size_t i = 0; i < 64; ++i) {
            const uint32_t S1  = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch  = (e & f) ^ ((~e) & g);
            const uint32_t t1  = h + S1 + ch + k[i] + w[i];
            const uint32_t S0  = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ ((a ^ b) & c);
            const uint32_t t2  = S0 + maj;

            h = g; g = f; f = e;
            e = d + t1;
            d = c; c = b; b = a;
            a = t1 + t2;
        }

        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void * data, size_t len) {
        if (len == 0) {
            return;
        }
        const auto * p = static_cast<const uint8_t *>(data);
        bit_len += static_cast<uint64_t>(len) * 8u;

        size_t offset = 0;
        if (buf_len > 0) {
            const size_t take = std::min(64 - buf_len, len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            offset += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (offset + 64 <= len) {
            compress(p + offset);
            offset += 64;
        }
        if (offset < len) {
            std::memcpy(buf, p + offset, len - offset);
            buf_len = len - offset;
        }
    }

    // Single-shot finalization: the context must not be updated afterwards.
    std::array<uint8_t, 32> finish() {
        std::array<uint8_t, 32> out;
        const uint64_t bits = bit_len; // message length saved before padding
        const uint8_t one = 0x80;
        update(&one, 1);
        const uint8_t zero = 0x00;
        while (buf_len != 56) {
            update(&zero, 1); // padding bytes reaching bit_len are dead state
        }
        const uint8_t tail[8] = {
            uint8_t((bits >> 56) & 0xffu), uint8_t((bits >> 48) & 0xffu),
            uint8_t((bits >> 40) & 0xffu), uint8_t((bits >> 32) & 0xffu),
            uint8_t((bits >> 24) & 0xffu), uint8_t((bits >> 16) & 0xffu),
            uint8_t((bits >>  8) & 0xffu), uint8_t( bits        & 0xffu),
        };
        update(tail, 8);
        for (size_t i = 0; i < 8; ++i) {
            write_be32(out.data() + i * 4, state[i]);
        }
        return out;
    }
};

// Binary 32-byte SHA-256 digest of [data, data + len).
inline std::string sv10_sha256_bytes(const void * data, size_t len) {
    sv10_sha256 ctx;
    ctx.update(data, len);
    const auto digest = ctx.finish();
    return std::string(reinterpret_cast<const char *>(digest.data()), digest.size());
}

// Lowercase hex encoding of a binary digest.
inline std::string sv10_to_hex(const std::string & binary) {
    static const char * hexdigits = "0123456789abcdef";
    std::string out;
    out.reserve(binary.size() * 2);
    for (unsigned char ch : binary) {
        out.push_back(hexdigits[(ch >> 4) & 0xfu]);
        out.push_back(hexdigits[ ch       & 0xfu]);
    }
    return out;
}

namespace sv10_detail {

inline void append_field(std::string & frame, const std::string & field) {
    const uint64_t len = static_cast<uint64_t>(field.size());
    uint8_t len_be[8] = {
        uint8_t((len >> 56) & 0xffu), uint8_t((len >> 48) & 0xffu),
        uint8_t((len >> 40) & 0xffu), uint8_t((len >> 32) & 0xffu),
        uint8_t((len >> 24) & 0xffu), uint8_t((len >> 16) & 0xffu),
        uint8_t((len >>  8) & 0xffu), uint8_t( len        & 0xffu),
    };
    frame.append(reinterpret_cast<const char *>(len_be), sizeof(len_be));
    frame.append(field);
}

} // namespace sv10_detail

struct sv10_request_fingerprint {
    std::string model_identity;     // stable model id (path + size + n_params + ftype)
    std::string canonical_request;  // canonical request bytes (denylisted fields removed)

    bool is_valid() const {
        return !model_identity.empty() && !canonical_request.empty();
    }
};

// Cache key: SHA-256 over a domain-separated, length-prefixed frame so field
// boundaries can never alias across different request shapes.
inline std::string sv10_compute_result_key(const sv10_request_fingerprint & fp) {
    std::string frame = "SV10-result-key-v1";
    sv10_detail::append_field(frame, fp.model_identity);
    sv10_detail::append_field(frame, fp.canonical_request);
    return sv10_to_hex(sv10_sha256_bytes(frame.data(), frame.size()));
}

//
// Deterministic-generation policy. Values are the EFFECTIVE request values
// (request override, else server default), resolved by the caller. The
// predicate mirrors common/sampling.cpp: the chain ends greedy only when
// n_probs == 0, the sampler list is non-empty, and its last entry is
// TEMPERATURE with temp == 0 and dynatemp_range == 0, or TOP_K with
// top_k == 1. Anything else ends with dist(seed) and must not be cached.
//
enum class sv10_sampler_hint : int32_t {
    none        = 0, // empty sampler list
    temperature = 1,
    top_k       = 2,
    other       = 3,
};

struct sv10_generation_policy {
    float              temperature       = 0.0f;
    float              dynatemp_range    = 0.0f;
    int32_t            mirostat          = 0;
    int32_t            n_probs           = 0;
    int32_t            n_cmpl            = 1;
    int32_t            top_k             = 0;
    sv10_sampler_hint  samplers_last     = sv10_sampler_hint::none;
    bool               backend_sampling  = false;
    bool               reasoning_control = false;
    bool               stream            = true;

    bool is_deterministic() const {
        if (stream || backend_sampling || reasoning_control) {
            return false;
        }
        if (mirostat != 0 || n_probs != 0 || n_cmpl != 1) {
            return false;
        }
        if (samplers_last == sv10_sampler_hint::temperature) {
            return temperature == 0.0f && dynatemp_range == 0.0f;
        }
        if (samplers_last == sv10_sampler_hint::top_k) {
            return top_k == 1;
        }
        return false;
    }
};

//
// Bounded thread-safe LRU result store.
//
struct sv10_cache_stats {
    uint64_t lookups      = 0;
    uint64_t hits         = 0;
    uint64_t misses       = 0;
    uint64_t stores       = 0;
    uint64_t store_rejects_policy   = 0; // caller-side policy rejects (informational)
    uint64_t store_rejects_oversize = 0;
    uint64_t evictions_entries      = 0;
    uint64_t evictions_bytes        = 0;
    uint64_t bytes_stored = 0; // cumulative stored payload bytes (live + evicted)
    uint64_t bytes_served = 0; // cumulative payload bytes returned on hits
};

class sv10_result_cache {
public:
    struct config {
        size_t max_entries     = 256;      // entry-count budget
        size_t max_bytes       = 64u << 20; // total payload byte budget
        size_t max_value_bytes = 2u << 20;  // per-entry cap
    };

    sv10_result_cache() = default;

    explicit sv10_result_cache(config cfg) : cfg_(cfg) {}

    const config & get_config() const { return cfg_; }

    // Returns nullptr on miss. On hit, `payload` is set to the stored bytes.
    bool lookup(const std::string & key, std::string & payload_out) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.lookups;
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++stats_.misses;
            return false;
        }
        // splice to the back = most recently used
        lru_.splice(lru_.end(), lru_, it->second);
        payload_out = it->second->payload;
        ++stats_.hits;
        stats_.bytes_served += it->second->payload.size();
        return true;
    }

    // Stores an immutable payload. Fails (without mutating state) when the
    // cache is disabled, the key is empty, or the payload exceeds the
    // per-entry cap; evicts LRU entries until both budgets hold.
    bool store(const std::string & key, const std::string & payload) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!enabled_ || key.empty()) {
            return false;
        }
        const size_t payload_bytes = payload.size();
        if (payload_bytes == 0 || payload_bytes > cfg_.max_value_bytes) {
            ++stats_.store_rejects_oversize;
            return false;
        }
        if (payload_bytes > cfg_.max_bytes || cfg_.max_entries == 0) {
            ++stats_.store_rejects_oversize;
            return false;
        }

        auto existing = index_.find(key);
        if (existing != index_.end()) {
            // refresh payload, byte size, and recency; account the byte delta
            total_bytes_ -= existing->second->payload.size();
            existing->second->payload = payload;
            existing->second->byte_size = payload_bytes;
            total_bytes_ += payload_bytes;
            lru_.splice(lru_.end(), lru_, existing->second);
            ++stats_.stores;
            stats_.bytes_stored += payload_bytes;
            evict_until_budgets();
            return true;
        }

        lru_.push_back(sv10_cache_entry{ key, payload, payload_bytes, ++tick_ });
        index_[key] = std::prev(lru_.end());
        total_bytes_ += payload_bytes;
        ++stats_.stores;
        stats_.bytes_stored += payload_bytes;
        evict_until_budgets();
        return true;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        lru_.clear();
        index_.clear();
        total_bytes_ = 0;
    }

    void set_enabled(bool enabled) {
        std::lock_guard<std::mutex> lock(mutex_);
        enabled_ = enabled;
    }

    // Replaces the budgets under the lock (the type is non-copyable because
    // of the mutex, so configuration is applied in place).
    void apply_config(const config & cfg) {
        std::lock_guard<std::mutex> lock(mutex_);
        cfg_ = cfg;
    }

    bool is_enabled() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return enabled_;
    }

    sv10_cache_stats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }

    size_t entry_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return index_.size();
    }

    size_t total_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_bytes_;
    }

    // Exact accounting and structural checks. Returns false with `err` set
    // when any invariant is violated.
    bool verify_invariants(std::string * err = nullptr) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto fail = [&](const char * msg) {
            if (err != nullptr) {
                *err = msg;
            }
            return false;
        };

        if (index_.size() != lru_.size()) {
            return fail("index size does not match LRU list size");
        }
        if (lru_.size() > cfg_.max_entries) {
            return fail("entry count exceeds max_entries budget");
        }
        if (total_bytes_ > cfg_.max_bytes) {
            return fail("total bytes exceed max_bytes budget");
        }

        size_t sum_bytes = 0;
        std::unordered_map<std::string, size_t> seen;
        for (const auto & entry : lru_) {
            if (entry.key.empty()) {
                return fail("empty key in LRU list");
            }
            if (entry.payload.size() != entry.byte_size) {
                return fail("entry byte_size does not match payload size");
            }
            if (entry.byte_size > cfg_.max_value_bytes) {
                return fail("entry exceeds max_value_bytes cap");
            }
            if (!seen.emplace(entry.key, entry.byte_size).second) {
                return fail("duplicate key in LRU list");
            }
            if (entry.stored_tick == 0) {
                return fail("entry with zero stored_tick");
            }
            // Note: stored_tick is creation order; LRU order is the list
            // order and changes on lookup splice, so ticks are not expected
            // to increase along the list.
            sum_bytes += entry.byte_size;
        }
        if (sum_bytes != total_bytes_) {
            return fail("total_bytes does not equal the sum of live payloads");
        }
        if (index_.size() != seen.size()) {
            return fail("index key set does not match LRU key set");
        }
        for (const auto & kv : index_) {
            auto it = seen.find(kv.first);
            if (it == seen.end()) {
                return fail("index key missing from LRU list");
            }
            if (kv.second->payload.size() != it->second) {
                return fail("index iterator does not reference its own entry");
            }
        }

        if (stats_.hits + stats_.misses != stats_.lookups) {
            return fail("hits + misses does not equal lookups");
        }
        return true;
    }

    // Fixed-format JSON snapshot for the stats endpoint (no JSON dependency).
    std::string stats_json() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string out = "{\"enabled\":";
        out += enabled_ ? "true" : "false";
        out += ",\"entries\":"  + std::to_string(index_.size());
        out += ",\"max_entries\":" + std::to_string(cfg_.max_entries);
        out += ",\"max_bytes\":"   + std::to_string(cfg_.max_bytes);
        out += ",\"max_value_bytes\":" + std::to_string(cfg_.max_value_bytes);
        out += ",\"total_bytes\":" + std::to_string(total_bytes_);
        out += ",\"lookups\":"  + std::to_string(stats_.lookups);
        out += ",\"hits\":"     + std::to_string(stats_.hits);
        out += ",\"misses\":"   + std::to_string(stats_.misses);
        out += ",\"stores\":"   + std::to_string(stats_.stores);
        out += ",\"store_rejects_policy\":"  + std::to_string(stats_.store_rejects_policy);
        out += ",\"store_rejects_oversize\":" + std::to_string(stats_.store_rejects_oversize);
        out += ",\"evictions_entries\":" + std::to_string(stats_.evictions_entries);
        out += ",\"evictions_bytes\":"   + std::to_string(stats_.evictions_bytes);
        out += ",\"bytes_stored\":" + std::to_string(stats_.bytes_stored);
        out += ",\"bytes_served\":" + std::to_string(stats_.bytes_served);
        out += "}";
        return out;
    }

private:
    struct sv10_cache_entry {
        std::string key;
        std::string payload;
        size_t   byte_size  = 0;
        uint64_t stored_tick = 0;
    };

    // Evicts least-recently-used entries until both budgets hold.
    void evict_until_budgets() {
        while (index_.size() > cfg_.max_entries) {
            if (lru_.empty()) {
                break;
            }
            total_bytes_ -= lru_.front().payload.size();
            index_.erase(lru_.front().key);
            lru_.pop_front();
            ++stats_.evictions_entries;
        }
        while (total_bytes_ > cfg_.max_bytes && !lru_.empty()) {
            total_bytes_ -= lru_.front().payload.size();
            index_.erase(lru_.front().key);
            lru_.pop_front();
            ++stats_.evictions_bytes;
        }
        if (index_.size() != lru_.size()) {
            // Structural corruption guard; unreachable by construction.
            index_.clear();
            lru_.clear();
            total_bytes_ = 0;
        }
    }

    config cfg_;
    bool enabled_ = false;
    size_t total_bytes_ = 0;
    uint64_t tick_ = 0;
    sv10_cache_stats stats_;
    std::list<sv10_cache_entry> lru_; // front = least recently used
    std::unordered_map<std::string, std::list<sv10_cache_entry>::iterator> index_;
    mutable std::mutex mutex_;
};

//
// Pure embedding-dedup planning. Given the exact binary identity key of each
// embedding input (tokens + media ids) in request order, returns the slots
// to compute (first occurrence of each distinct identity) and, for every
// input index, the slot whose result it must receive. Exact identities make
// the fan-out numerically identical to the uncached path.
//
struct sv10_dedup_plan {
    bool ok = false;
    std::vector<size_t> compute_slots; // indices of unique inputs to compute
    std::vector<size_t> slot_of;       // per input index -> compute_slots position
};

inline sv10_dedup_plan plan_embedding_dedup(const std::vector<std::string> & identity_keys) {
    sv10_dedup_plan plan;
    plan.slot_of.resize(identity_keys.size());
    std::unordered_map<std::string, size_t> first_seen;
    first_seen.reserve(identity_keys.size() * 2);
    for (size_t i = 0; i < identity_keys.size(); ++i) {
        auto it = first_seen.find(identity_keys[i]);
        if (it != first_seen.end()) {
            plan.slot_of[i] = it->second;
            continue;
        }
        first_seen.emplace(identity_keys[i], plan.compute_slots.size());
        plan.slot_of[i] = plan.compute_slots.size();
        plan.compute_slots.push_back(i);
    }
    plan.ok = true;
    return plan;
}
