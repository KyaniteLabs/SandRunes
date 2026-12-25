#pragma once

// KV-06: 3-tier Paged KV Cache Swap & NVMe Offload Manager
// (GPU_RESIDENT -> HOST_RAM -> NVME_SWAP).
//
// When Tier 1 (Host RAM bounded LRU snapshot cache) evicts a victim or receives
// a KV snapshot exceeding the RAM budget, KV-06 demotes the serialized KV state
// to a bounded, crash-atomic Tier 2 NVMe swap directory instead of discarding it,
// and promotes matching prefixes back to GPU on demand.
//
// Invariants:
//   1. Strict budget conservation: cur_nvme_bytes <= max_nvme_bytes after every
//      operation; oldest unreferenced LRU swap entries are evicted and unlinked
//      before writing a new entry.
//   2. Crash-atomic writes: payload written to <dir>/kvswap_<id>.bin.tmp.<pid>.<seq>
//      with O_NOFOLLOW | O_CREAT | O_EXCL | O_CLOEXEC (mode 0600 on POSIX), flushed,
//      closed, and atomically rename()'d to kvswap_<id>.bin. Partial/temp files are
//      unlinked on any write or rename error.
//   3. Fail-closed reads: O_NOFOLLOW regular-file validation, exact header magic/version,
//      exact byte-size check, and 64-bit FNV-1a payload integrity verification.
//      Any corruption, truncation, symlink, or mismatch fails closed and evicts the
//      damaged entry without crashing.
//   4. Strict isolation: swap entries match only when policy_fingerprint, kloop plan,
//      draft presence, and exact token prefix match.
//   5. Clean lifecycle: destructor removes all session-owned swap files and ephemeral
//      directory if created by this instance.
//   6. Zero raw assertions, zero setenv calls, zero raw std::ifstream, strictly ASCII.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace server_kv_paged_detail {

inline constexpr uint64_t kSwapMagic   = 0x50415753564B5253ULL; // "SRKVSWAP" LE
inline constexpr uint32_t kSwapVersion = 1u;

struct swap_file_header {
    uint64_t magic;
    uint32_t version;
    uint32_t reserved;
    uint64_t tgt_bytes;
    uint64_t dft_bytes;
    uint64_t payload_fnv1a;
};

inline uint64_t fnv1a_update(uint64_t h, const uint8_t * data, size_t len) noexcept {
    constexpr uint64_t kPrime = 1099511628211ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kPrime;
    }
    return h;
}

inline uint64_t fnv1a_payload(const std::vector<uint8_t> & tgt, const std::vector<uint8_t> & dft) noexcept {
    constexpr uint64_t kOffset = 14695981039346656037ULL;
    uint64_t h = kOffset;
    if (!tgt.empty()) {
        h = fnv1a_update(h, tgt.data(), tgt.size());
    }
    if (!dft.empty()) {
        h = fnv1a_update(h, dft.data(), dft.size());
    }
    return h;
}

inline uint64_t get_pid_u64() noexcept {
#if defined(_WIN32)
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

inline bool write_all_fd(int fd, const void * buf, size_t n) noexcept {
#if defined(_WIN32)
    (void) fd;
    (void) buf;
    (void) n;
    return false;
#else
    const uint8_t * p = static_cast<const uint8_t *>(buf);
    size_t written = 0;
    while (written < n) {
        const ssize_t w = ::write(fd, p + written, n - written);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (w == 0) {
            return false;
        }
        written += static_cast<size_t>(w);
    }
    return true;
#endif
}

inline bool read_all_fd(int fd, void * buf, size_t n) noexcept {
#if defined(_WIN32)
    (void) fd;
    (void) buf;
    (void) n;
    return false;
#else
    uint8_t * p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
#endif
}

inline bool atomic_write_swap_file(
        const std::filesystem::path & final_path,
        uint64_t                      seq,
        const std::vector<uint8_t> &  data_tgt,
        const std::vector<uint8_t> &  data_dft) noexcept {
    swap_file_header hdr {};
    hdr.magic         = kSwapMagic;
    hdr.version       = kSwapVersion;
    hdr.reserved      = 0u;
    hdr.tgt_bytes     = static_cast<uint64_t>(data_tgt.size());
    hdr.dft_bytes     = static_cast<uint64_t>(data_dft.size());
    hdr.payload_fnv1a = fnv1a_payload(data_tgt, data_dft);

    const std::string tmp_name = final_path.string() + ".tmp." +
        std::to_string(get_pid_u64()) + "." + std::to_string(seq);

#if defined(_WIN32)
    std::FILE * fp = std::fopen(tmp_name.c_str(), "wb");
    if (!fp) {
        return false;
    }
    bool ok = (std::fwrite(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr));
    if (ok && !data_tgt.empty()) {
        ok = (std::fwrite(data_tgt.data(), 1, data_tgt.size(), fp) == data_tgt.size());
    }
    if (ok && !data_dft.empty()) {
        ok = (std::fwrite(data_dft.data(), 1, data_dft.size(), fp) == data_dft.size());
    }
    if (ok) {
        ok = (std::fflush(fp) == 0);
    }
    if (std::fclose(fp) != 0) {
        ok = false;
    }
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp_name, ec);
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp_name, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_name, ec);
        return false;
    }
    return true;
#else
    const int flags = O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC;
    const int fd = ::open(tmp_name.c_str(), flags, 0600);
    if (fd < 0) {
        return false;
    }
    bool ok = write_all_fd(fd, &hdr, sizeof(hdr));
    if (ok && !data_tgt.empty()) {
        ok = write_all_fd(fd, data_tgt.data(), data_tgt.size());
    }
    if (ok && !data_dft.empty()) {
        ok = write_all_fd(fd, data_dft.data(), data_dft.size());
    }
    if (::close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        ::unlink(tmp_name.c_str());
        return false;
    }
    if (::rename(tmp_name.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_name.c_str());
        return false;
    }
    return true;
#endif
}

inline bool read_swap_file_verified(
        const std::filesystem::path & path,
        size_t                        expected_tgt_bytes,
        size_t                        expected_dft_bytes,
        std::vector<uint8_t> &        out_tgt,
        std::vector<uint8_t> &        out_dft) noexcept {
    if (expected_tgt_bytes == 0 ||
        expected_dft_bytes > std::numeric_limits<size_t>::max() - expected_tgt_bytes ||
        sizeof(swap_file_header) > std::numeric_limits<size_t>::max() - (expected_tgt_bytes + expected_dft_bytes)) {
        return false;
    }
    const uint64_t expected_total = static_cast<uint64_t>(sizeof(swap_file_header)) +
                                    static_cast<uint64_t>(expected_tgt_bytes) +
                                    static_cast<uint64_t>(expected_dft_bytes);

    swap_file_header hdr {};
    std::vector<uint8_t> tmp_tgt;
    std::vector<uint8_t> tmp_dft;
    try {
        tmp_tgt.resize(expected_tgt_bytes);
        tmp_dft.resize(expected_dft_bytes);
    } catch (...) {
        return false;
    }

#if defined(_WIN32)
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(path, ec);
    if (ec || !std::filesystem::is_regular_file(st) || std::filesystem::is_symlink(st)) {
        return false;
    }
    const auto fsz = std::filesystem::file_size(path, ec);
    if (ec || static_cast<uint64_t>(fsz) != expected_total) {
        return false;
    }
    std::FILE * fp = std::fopen(path.string().c_str(), "rb");
    if (!fp) {
        return false;
    }
    bool ok = (std::fread(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr));
    if (ok && hdr.magic == kSwapMagic && hdr.version == kSwapVersion &&
        hdr.tgt_bytes == expected_tgt_bytes && hdr.dft_bytes == expected_dft_bytes) {
        if (!tmp_tgt.empty()) {
            ok = (std::fread(tmp_tgt.data(), 1, tmp_tgt.size(), fp) == tmp_tgt.size());
        }
        if (ok && !tmp_dft.empty()) {
            ok = (std::fread(tmp_dft.data(), 1, tmp_dft.size(), fp) == tmp_dft.size());
        }
    } else {
        ok = false;
    }
    std::fclose(fp);
    if (!ok || fnv1a_payload(tmp_tgt, tmp_dft) != hdr.payload_fnv1a) {
        return false;
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) != expected_total) {
        ::close(fd);
        return false;
    }
    bool ok = read_all_fd(fd, &hdr, sizeof(hdr));
    if (ok && hdr.magic == kSwapMagic && hdr.version == kSwapVersion &&
        hdr.tgt_bytes == expected_tgt_bytes && hdr.dft_bytes == expected_dft_bytes) {
        if (!tmp_tgt.empty()) {
            ok = read_all_fd(fd, tmp_tgt.data(), tmp_tgt.size());
        }
        if (ok && !tmp_dft.empty()) {
            ok = read_all_fd(fd, tmp_dft.data(), tmp_dft.size());
        }
    } else {
        ok = false;
    }
    ::close(fd);
    if (!ok || fnv1a_payload(tmp_tgt, tmp_dft) != hdr.payload_fnv1a) {
        return false;
    }
#endif

    out_tgt = std::move(tmp_tgt);
    out_dft = std::move(tmp_dft);
    return true;
}

} // namespace server_kv_paged_detail

struct server_kv_swap_entry {
    uint64_t                swap_id = 0;
    std::vector<int32_t>    tokens;
    std::string             policy_fingerprint;
    int32_t                 kloop_plan_index = -1;
    std::array<uint8_t, 32> kloop_plan_digest {};
    bool                    has_draft = false;
    size_t                  tgt_bytes = 0;
    size_t                  dft_bytes = 0;
    size_t                  total_bytes = 0;
    std::filesystem::path   file_path;
};

struct server_kv_paged_stats {
    uint64_t demotions_to_nvme   = 0;
    uint64_t promotions_from_nvme = 0;
    uint64_t nvme_bytes_written  = 0;
    uint64_t nvme_bytes_read     = 0;
    uint64_t nvme_evictions      = 0;
    uint64_t nvme_corrupt_drops  = 0;
    size_t   nvme_entries        = 0;
    size_t   nvme_current_bytes  = 0;
};

class server_kv_paged_offload {
public:
    server_kv_paged_offload() = default;

    ~server_kv_paged_offload() {
        shutdown_cleanup();
    }

    server_kv_paged_offload(const server_kv_paged_offload &) = delete;
    server_kv_paged_offload & operator=(const server_kv_paged_offload &) = delete;

    static bool is_disabled_by_env() noexcept {
        const char * v = std::getenv("SANDRUNE_DISABLE_KV_PAGED_OFFLOAD");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }

    bool init(const std::filesystem::path & swap_dir, size_t max_nvme_bytes, bool own_dir = false) {
        shutdown_cleanup();
        if (swap_dir.empty() || max_nvme_bytes == 0) {
            return false;
        }
        std::error_code ec;
        std::filesystem::create_directories(swap_dir, ec);
        if (ec) {
            return false;
        }
#if !defined(_WIN32)
        ::chmod(swap_dir.c_str(), 0700);
#endif
        swap_dir_       = swap_dir;
        max_nvme_bytes_ = max_nvme_bytes;
        own_dir_        = own_dir;
        active_         = true;
        return true;
    }

    void shutdown_cleanup() noexcept {
        for (const auto & e : lru_) {
            std::error_code ec;
            std::filesystem::remove(e.file_path, ec);
        }
        lru_.clear();
        by_id_.clear();
        cur_nvme_bytes_ = 0;
        if (own_dir_ && !swap_dir_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(swap_dir_, ec);
        }
        swap_dir_.clear();
        max_nvme_bytes_ = 0;
        own_dir_        = false;
        active_         = false;
    }

    bool active() const noexcept { return active_; }
    size_t size() const noexcept { return lru_.size(); }
    size_t current_bytes() const noexcept { return cur_nvme_bytes_; }
    size_t max_bytes() const noexcept { return max_nvme_bytes_; }

    server_kv_paged_stats stats() const noexcept {
        server_kv_paged_stats s;
        s.demotions_to_nvme    = demotions_to_nvme_.load(std::memory_order_relaxed);
        s.promotions_from_nvme = promotions_from_nvme_.load(std::memory_order_relaxed);
        s.nvme_bytes_written   = nvme_bytes_written_.load(std::memory_order_relaxed);
        s.nvme_bytes_read      = nvme_bytes_read_.load(std::memory_order_relaxed);
        s.nvme_evictions       = nvme_evictions_.load(std::memory_order_relaxed);
        s.nvme_corrupt_drops   = nvme_corrupt_drops_.load(std::memory_order_relaxed);
        s.nvme_entries         = lru_.size();
        s.nvme_current_bytes   = cur_nvme_bytes_;
        return s;
    }

    // Demote a serialized KV state (tgt + optional dft) from Tier 1 RAM to Tier 2 NVMe.
    // Returns assigned swap_id (>= 1), or 0 on failure/budget overflow.
    uint64_t demote_to_nvme(
            const std::vector<int32_t> &    tokens,
            const std::string &             policy_fingerprint,
            int32_t                         kloop_plan_index,
            const std::array<uint8_t, 32> & kloop_plan_digest,
            const std::vector<uint8_t> &    data_tgt,
            const std::vector<uint8_t> &    data_dft) {
        if (!active_ || tokens.empty() || data_tgt.empty()) {
            return 0;
        }
        if (data_dft.size() > std::numeric_limits<size_t>::max() - data_tgt.size()) {
            return 0;
        }
        const size_t total_sz = data_tgt.size() + data_dft.size();
        if (total_sz > max_nvme_bytes_) {
            return 0;
        }

        // Deduplicate exact token+policy entries before allocating space.
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            if (it->policy_fingerprint == policy_fingerprint &&
                it->kloop_plan_index == kloop_plan_index &&
                (kloop_plan_index < 0 || it->kloop_plan_digest == kloop_plan_digest) &&
                it->has_draft == !data_dft.empty() &&
                it->tokens == tokens) {
                erase_it(it, false);
                break;
            }
        }

        // Evict oldest LRU entries until total_sz fits inside max_nvme_bytes_.
        while (!lru_.empty() && cur_nvme_bytes_ > max_nvme_bytes_ - total_sz) {
            auto victim = std::prev(lru_.end());
            erase_it(victim, true);
        }

        const uint64_t id  = next_id_++;
        const uint64_t seq = write_seq_++;
        const std::filesystem::path file_path = swap_dir_ / ("kvswap_" + std::to_string(id) + ".bin");

        if (!server_kv_paged_detail::atomic_write_swap_file(file_path, seq, data_tgt, data_dft)) {
            return 0;
        }

        server_kv_swap_entry entry;
        entry.swap_id            = id;
        entry.tokens             = tokens;
        entry.policy_fingerprint = policy_fingerprint;
        entry.kloop_plan_index   = kloop_plan_index;
        entry.kloop_plan_digest  = kloop_plan_digest;
        entry.has_draft          = !data_dft.empty();
        entry.tgt_bytes          = data_tgt.size();
        entry.dft_bytes          = data_dft.size();
        entry.total_bytes        = total_sz;
        entry.file_path          = file_path;

        lru_.push_front(std::move(entry));
        by_id_[id] = lru_.begin();
        cur_nvme_bytes_ += total_sz;

        demotions_to_nvme_.fetch_add(1, std::memory_order_relaxed);
        nvme_bytes_written_.fetch_add(static_cast<uint64_t>(total_sz), std::memory_order_relaxed);
        return id;
    }

    struct match_candidate {
        uint64_t swap_id = 0;
        size_t   lcp     = 0;
    };

    // Find the Tier 2 NVMe entry with the longest common prefix strictly beating min_lcp_exclusive
    // and >= min_tokens.
    match_candidate find_best_match(
            const std::vector<int32_t> &    req_tokens,
            const std::string &             policy_fingerprint,
            int32_t                         kloop_plan_index,
            const std::array<uint8_t, 32> & kloop_plan_digest,
            bool                            has_draft,
            size_t                          min_tokens,
            size_t                          min_lcp_exclusive,
            size_t                          max_lcp_cap) const noexcept {
        match_candidate best {};
        if (!active_ || lru_.empty()) {
            return best;
        }
        for (const auto & e : lru_) {
            if (e.policy_fingerprint != policy_fingerprint ||
                e.has_draft != has_draft ||
                e.kloop_plan_index != kloop_plan_index ||
                (kloop_plan_index >= 0 && e.kloop_plan_digest != kloop_plan_digest)) {
                continue;
            }
            const size_t limit = std::min(req_tokens.size(), e.tokens.size());
            size_t lcp = 0;
            while (lcp < limit && req_tokens[lcp] == e.tokens[lcp]) {
                ++lcp;
            }
            if (max_lcp_cap > 0 && lcp > max_lcp_cap) {
                lcp = max_lcp_cap;
            }
            if (lcp < min_tokens || lcp <= min_lcp_exclusive || lcp <= best.lcp) {
                continue;
            }
            best.swap_id = e.swap_id;
            best.lcp     = lcp;
        }
        return best;
    }

    // Promote a matched Tier 2 NVMe swap entry back into memory.
    // Fails closed and evicts the entry if the file is missing, symlinked, truncated, or corrupted.
    bool promote_from_nvme(
            uint64_t               swap_id,
            std::vector<int32_t> & out_tokens,
            std::vector<uint8_t> & out_tgt,
            std::vector<uint8_t> & out_dft) {
        if (!active_ || swap_id == 0) {
            return false;
        }
        auto map_it = by_id_.find(swap_id);
        if (map_it == by_id_.end()) {
            return false;
        }
        auto it = map_it->second;
        if (!server_kv_paged_detail::read_swap_file_verified(
                it->file_path, it->tgt_bytes, it->dft_bytes, out_tgt, out_dft)) {
            nvme_corrupt_drops_.fetch_add(1, std::memory_order_relaxed);
            erase_it(it, false);
            return false;
        }
        out_tokens = it->tokens;
        const size_t bytes = it->total_bytes;
        lru_.splice(lru_.begin(), lru_, it);
        promotions_from_nvme_.fetch_add(1, std::memory_order_relaxed);
        nvme_bytes_read_.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
        return true;
    }

private:
    void erase_it(std::list<server_kv_swap_entry>::iterator it, bool is_eviction) noexcept {
        std::error_code ec;
        std::filesystem::remove(it->file_path, ec);
        if (cur_nvme_bytes_ >= it->total_bytes) {
            cur_nvme_bytes_ -= it->total_bytes;
        } else {
            cur_nvme_bytes_ = 0;
        }
        by_id_.erase(it->swap_id);
        lru_.erase(it);
        if (is_eviction) {
            nvme_evictions_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    std::filesystem::path swap_dir_;
    size_t                max_nvme_bytes_ = 0;
    size_t                cur_nvme_bytes_ = 0;
    bool                  own_dir_        = false;
    bool                  active_         = false;
    uint64_t              next_id_        = 1;
    uint64_t              write_seq_      = 1;

    std::list<server_kv_swap_entry>                                   lru_;
    std::unordered_map<uint64_t, std::list<server_kv_swap_entry>::iterator> by_id_;

    std::atomic<uint64_t> demotions_to_nvme_    { 0 };
    std::atomic<uint64_t> promotions_from_nvme_ { 0 };
    std::atomic<uint64_t> nvme_bytes_written_   { 0 };
    std::atomic<uint64_t> nvme_bytes_read_      { 0 };
    std::atomic<uint64_t> nvme_evictions_       { 0 };
    std::atomic<uint64_t> nvme_corrupt_drops_   { 0 };
};
