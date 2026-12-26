#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// SV-06: Disk-persisted, content-addressed prompt-cache index.
//
// Each entry maps a deterministic composite key derived from:
//   (model_fingerprint, kv_policy_fingerprint, rope_fingerprint,
//    prefix_token_hash, prefix_len)
// to metadata referencing a separately stored slot file relative name.
//
// Safety invariants:
//   - Strict fingerprint isolation: lookups never return entries whose model,
//     KV policy, or RoPE fingerprint differs from the query.
//   - Exact token-prefix verification: lookup_exact() and lookup_longest()
//     require a non-empty verification hook and fail closed if it is absent
//     or returns false.
//   - Strict filename validation: rejects empty names, ".", "..", any ".."
//     substring, '/', '\\', ':', NUL, control characters, and names > 255 bytes.
//   - Crash-atomic persistence: save() writes to <index_path>.tmp.<pid>.<seq>,
//     fsyncs the file, atomically renames into place, best-effort fsyncs the
//     parent directory, and unlinks the temp file on any error.
//   - Fail-closed reload: load() clears the in-memory index and returns a
//     non-ok status on missing, corrupt, truncated, wrong-version, bad-checksum,
//     or invalid entries. Never crashes on malformed input.
class server_prefix_index {
public:
    using hash_t = std::array<uint8_t, 32>; // SHA-256 digest

    static constexpr uint32_t k_format_version       = 1;
    static constexpr size_t   k_max_filename_len     = 255;
    static constexpr uint32_t k_max_entries_on_disk  = 1u << 20;
    static constexpr uint64_t k_max_index_file_bytes = 256ull * 1024ull * 1024ull;

    enum class status : int {
        ok = 0,
        not_found,
        corrupt_format,
        truncated_file,
        version_mismatch,
        checksum_mismatch,
        invalid_filename,
        invalid_entry,
        io_error,
        oversized_entry,
    };

    struct fingerprint {
        hash_t model     = {};
        hash_t kv_policy = {};
        hash_t rope      = {};

        bool operator==(const fingerprint & other) const {
            return model == other.model &&
                   kv_policy == other.kv_policy &&
                   rope == other.rope;
        }

        bool operator!=(const fingerprint & other) const {
            return !(*this == other);
        }
    };

    struct entry {
        fingerprint key_fp            = {};
        hash_t      prefix_token_hash = {};
        uint64_t    prefix_len        = 0;
        std::string slot_filename;          // relative filename only (validated)
        uint64_t    hit_count         = 0;
        uint64_t    last_used_tick    = 0;
        uint64_t    byte_size         = 0;
        double      hit_cost_score    = 0.0; // tokens saved / bytes
    };

    struct insert_result {
        status                   code     = status::ok;
        bool                     inserted = false;
        bool                     replaced = false;
        std::vector<std::string> evicted_filenames;
    };

    // Hook invoked after composite-key/fingerprint/hash match to confirm that the
    // backing slot file's exact token prefix matches query_tokens[0..candidate.prefix_len).
    using verify_prefix_fn = std::function<bool(
            const entry & candidate,
            const int32_t * query_tokens,
            size_t query_len)>;

    explicit server_prefix_index(uint64_t max_bytes = 0);

    static const char * status_to_str(status s);

    // Deterministic SHA-256 helpers.
    static hash_t hash_bytes(const void * data, size_t len);
    static hash_t hash_string(const std::string & s);
    static hash_t hash_tokens(const int32_t * tokens, size_t count);
    static hash_t hash_tokens(const std::vector<int32_t> & tokens);
    static std::string hash_to_hex(const hash_t & h);

    // Composite key binding (model, kv_policy, rope, prefix_token_hash, prefix_len).
    static hash_t compute_composite_key(
            const fingerprint & fp,
            const hash_t & prefix_token_hash,
            uint64_t prefix_len);

    // Returns tokens saved / bytes.
    // For hit_count <= 1: prefix_len / max(1, byte_size).
    // For hit_count >= 2: (prefix_len * hit_count) / max(1, byte_size).
    static double compute_hit_cost_score(
            uint64_t prefix_len,
            uint64_t hit_count,
            uint64_t byte_size);

    // Strictly validates a slot relative filename.
    static bool is_valid_slot_filename(const std::string & filename);

    // Insert or replace an entry. Enforces byte budget via hit-cost-aware LRU eviction
    // (lowest hit_cost_score first, then oldest last_used_tick).
    // An entry larger than max_bytes (when max_bytes > 0) returns status::oversized_entry
    // without evicting existing entries.
    insert_result insert(const entry & e);

    // Exact prefix-hash lookup with strict fingerprint isolation and mandatory verify_fn.
    // On hit, increments hit_count, refreshes last_used_tick, recomputes hit_cost_score,
    // and copies the updated entry into out_entry.
    status lookup_exact(
            const fingerprint & fp,
            const hash_t & prefix_token_hash,
            uint64_t prefix_len,
            const int32_t * query_tokens,
            size_t query_len,
            const verify_prefix_fn & verify_fn,
            entry & out_entry);

    // Longest-prefix match over query_tokens with strict fingerprint isolation and
    // mandatory verify_fn. Skips any candidate whose verify_fn returns false.
    status lookup_longest(
            const fingerprint & fp,
            const int32_t * query_tokens,
            size_t query_len,
            const verify_prefix_fn & verify_fn,
            entry & out_entry);

    status lookup_longest(
            const fingerprint & fp,
            const std::vector<int32_t> & query_tokens,
            const verify_prefix_fn & verify_fn,
            entry & out_entry);

    // Remove a single entry by composite key. Returns removed filename if found.
    status remove(
            const fingerprint & fp,
            const hash_t & prefix_token_hash,
            uint64_t prefix_len,
            std::string * removed_filename = nullptr);

    // Clear all entries and reset accounting. Returns previously held filenames.
    std::vector<std::string> clear();

    // Adjust byte budget and evict lowest hit-cost / oldest entries if over budget.
    std::vector<std::string> set_max_bytes(uint64_t max_bytes);

    // Crash-atomic persistence to disk.
    status save(const std::filesystem::path & path) const;

    // Fail-closed reload from disk. On any error, clears the index to empty and
    // returns the specific non-ok status code.
    status load(
            const std::filesystem::path & path,
            std::vector<std::string> * evicted_filenames = nullptr);

    // Thread-safe inspection helpers.
    size_t   size() const;
    bool     empty() const;
    uint64_t total_bytes() const;
    uint64_t max_bytes() const;
    uint64_t current_tick() const;
    std::vector<entry> entries() const;

private:
    struct hash_t_hasher {
        size_t operator()(const hash_t & h) const noexcept;
    };

    static std::string make_fp_key(const fingerprint & fp);
    void add_prefix_len_unlocked(const fingerprint & fp, uint64_t prefix_len);
    void remove_prefix_len_unlocked(const fingerprint & fp, uint64_t prefix_len);
    void clear_unlocked(std::vector<std::string> * removed = nullptr);
    std::vector<std::string> evict_to_budget_unlocked(uint64_t incoming_bytes, const std::string * exclude_filename);
    static void append_u16_le(std::vector<uint8_t> & buf, uint16_t v);
    static void append_u32_le(std::vector<uint8_t> & buf, uint32_t v);
    static void append_u64_le(std::vector<uint8_t> & buf, uint64_t v);
    static bool read_u16_le(const uint8_t * data, size_t len, size_t & offset, uint16_t & out);
    static bool read_u32_le(const uint8_t * data, size_t len, size_t & offset, uint32_t & out);
    static bool read_u64_le(const uint8_t * data, size_t len, size_t & offset, uint64_t & out);

    mutable std::mutex mutex_;
    std::unordered_map<hash_t, entry, hash_t_hasher> map_;
    std::unordered_map<std::string, hash_t> filenames_; // enforces unique slot filenames
    // Per-fingerprint descending active prefix_len -> refcount (avoids full map scans in lookup_longest).
    std::unordered_map<std::string, std::map<uint64_t, size_t, std::greater<uint64_t>>> fp_prefix_lens_;
    uint64_t max_bytes_ = 0;
    uint64_t cur_bytes_ = 0;
    uint64_t tick_      = 0;
};
