#include "llama-ple-cache.h"

#include "ggml.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define ple_fseek _fseeki64
#define ple_ftell _ftelli64
#else
#define ple_fseek fseeko
#define ple_ftell ftello
#endif

namespace {

constexpr uint32_t PLE_INVALID_SLOT = std::numeric_limits<uint32_t>::max();

struct ple_lru_node {
    uint64_t row_id = 0;
    uint32_t prev   = PLE_INVALID_SLOT;
    uint32_t next   = PLE_INVALID_SLOT;
};

#if defined(__APPLE__) || defined(__linux__)
bool ple_pread_exact(int fd, uint64_t offset, void * dst, size_t len) {
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (offset > max_off || static_cast<uint64_t>(len) > max_off - offset) {
        return false;
    }

    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < len) {
        const size_t chunk = len - done;
        const off_t pos = static_cast<off_t>(offset + done);
        const ssize_t n = ::pread(fd, out + done, chunk, pos);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}
#endif

#if defined(__linux__)
void ple_fadvise_dontneed_ranges(int fd, std::vector<std::pair<uint64_t, uint64_t>> & ranges, size_t page_size) {
    if (ranges.empty() || fd < 0 || page_size == 0) {
        return;
    }
    std::sort(ranges.begin(), ranges.end());
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());

    uint64_t cur_beg = ranges[0].first;
    uint64_t cur_end = ranges[0].second;
    auto flush_range = [&](uint64_t beg, uint64_t end) {
        if (end <= beg || beg > max_off) {
            return;
        }
        const uint64_t len = std::min<uint64_t>(end - beg, max_off - beg);
        if (len > 0) {
            (void) ::posix_fadvise(fd, static_cast<off_t>(beg), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
        }
    };

    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first <= cur_end) {
            cur_end = std::max(cur_end, ranges[i].second);
        } else {
            flush_range(cur_beg, cur_end);
            cur_beg = ranges[i].first;
            cur_end = ranges[i].second;
        }
    }
    flush_range(cur_beg, cur_end);
}
#endif

bool ple_stdio_read_exact(FILE * fp, uint64_t offset, void * dst, size_t len) {
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    if (fp == nullptr || offset > max_off || static_cast<uint64_t>(len) > max_off - offset) {
        return false;
    }
    if (ple_fseek(fp, static_cast<int64_t>(offset), SEEK_SET) != 0) {
        return false;
    }
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < len) {
        const size_t n = std::fread(out + done, 1, len - done, fp);
        if (n == 0) {
            return false;
        }
        done += n;
    }
    return true;
}

} // namespace

bool llama_ple_cache::compute_bounds(
        uint64_t   file_size,
        uint64_t   data_offset,
        uint64_t   n_rows,
        size_t     row_bytes,
        size_t     cache_cap_bytes,
        uint64_t & out_table_bytes,
        uint64_t & out_end_offset,
        size_t   & out_capacity_rows) {
    if (row_bytes == 0 || n_rows == 0) {
        return false;
    }

    const uint64_t rb_u64 = static_cast<uint64_t>(row_bytes);
    if (n_rows > std::numeric_limits<uint64_t>::max() / rb_u64) {
        return false;
    }
    const uint64_t table_bytes = n_rows * rb_u64;
    if (data_offset > std::numeric_limits<uint64_t>::max() - table_bytes) {
        return false;
    }
    const uint64_t end_offset = data_offset + table_bytes;
    if (end_offset > file_size) {
        return false;
    }

    uint64_t cap_rows = 0;
    if (cache_cap_bytes > 0) {
        const uint64_t max_rows_by_cap = static_cast<uint64_t>(cache_cap_bytes / row_bytes);
        cap_rows = std::min<uint64_t>(n_rows, max_rows_by_cap);
        const uint64_t max_slot = static_cast<uint64_t>(PLE_INVALID_SLOT - 1);
        cap_rows = std::min<uint64_t>(cap_rows, max_slot);
    }

    out_table_bytes   = table_bytes;
    out_end_offset    = end_offset;
    out_capacity_rows = static_cast<size_t>(cap_rows);
    return true;
}

struct llama_ple_cache::impl {
    std::string tensor_name;
    std::string shard_path;
    uint64_t    data_offset     = 0;
    uint64_t    n_rows          = 0;
    size_t      row_bytes       = 0;
    size_t      cache_cap_bytes = 0;
    size_t      capacity_rows   = 0;
    uint64_t    file_size       = 0;
    bool        log_lifecycle   = true;
    const char * io_mode        = "stdio";

#if defined(__APPLE__) || defined(__linux__)
    int    fd        = -1;
    size_t page_size = 4096;
#else
    FILE * fp        = nullptr;
#endif

    mutable std::mutex mtx;
    mutable std::vector<uint8_t> pool;
    mutable std::vector<ple_lru_node> nodes;
    mutable std::unordered_map<uint64_t, uint32_t> index;
    mutable uint32_t head = PLE_INVALID_SLOT;
    mutable uint32_t tail = PLE_INVALID_SLOT;
    mutable size_t   used = 0;

    mutable uint64_t hits         = 0;
    mutable uint64_t misses       = 0;
    mutable uint64_t evictions    = 0;
    mutable uint64_t bytes_read   = 0;
    mutable uint64_t clamped_rows = 0;

    impl(
            const std::string & tensor_name_,
            const std::string & shard_path_,
            uint64_t data_offset_,
            uint64_t n_rows_,
            size_t   row_bytes_,
            size_t   cache_cap_bytes_,
            bool     log_lifecycle_)
        : tensor_name(tensor_name_)
        , shard_path(shard_path_)
        , data_offset(data_offset_)
        , n_rows(n_rows_)
        , row_bytes(row_bytes_)
        , cache_cap_bytes(cache_cap_bytes_)
        , log_lifecycle(log_lifecycle_) {
        if (shard_path.empty()) {
            throw std::runtime_error("llama_ple_cache: empty shard path for " + tensor_name);
        }

#if defined(__APPLE__) || defined(__linux__)
        fd = ::open(shard_path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error(format("llama_ple_cache: failed to open '%s': %s",
                    shard_path.c_str(), std::strerror(errno)));
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            const int err = errno;
            ::close(fd);
            fd = -1;
            throw std::runtime_error(format("llama_ple_cache: invalid shard file '%s': %s",
                    shard_path.c_str(), err != 0 ? std::strerror(err) : "not a regular file"));
        }
        file_size = static_cast<uint64_t>(st.st_size);

        const long ps = ::sysconf(_SC_PAGESIZE);
        page_size = (ps > 0) ? static_cast<size_t>(ps) : 4096;

#if defined(__APPLE__)
        if (::fcntl(fd, F_NOCACHE, 1) == 0) {
            io_mode = "F_NOCACHE";
        } else {
            io_mode = "pread";
            LLAMA_LOG_WARN("llama_ple_cache: fcntl(F_NOCACHE) failed on '%s': %s (falling back to pread)\n",
                    shard_path.c_str(), std::strerror(errno));
        }
#if defined(F_RDAHEAD)
        (void) ::fcntl(fd, F_RDAHEAD, 0);
#endif
#elif defined(__linux__)
        io_mode = "fadvise";
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
#else
        fp = ggml_fopen(shard_path.c_str(), "rb");
        if (fp == nullptr) {
            throw std::runtime_error(format("llama_ple_cache: failed to open '%s': %s",
                    shard_path.c_str(), std::strerror(errno)));
        }
        if (ple_fseek(fp, 0, SEEK_END) != 0) {
            std::fclose(fp);
            fp = nullptr;
            throw std::runtime_error(format("llama_ple_cache: failed to seek end of '%s'", shard_path.c_str()));
        }
        const int64_t sz = static_cast<int64_t>(ple_ftell(fp));
        if (sz < 0 || ple_fseek(fp, 0, SEEK_SET) != 0) {
            std::fclose(fp);
            fp = nullptr;
            throw std::runtime_error(format("llama_ple_cache: failed to stat '%s'", shard_path.c_str()));
        }
        file_size = static_cast<uint64_t>(sz);
        io_mode = "stdio";
#endif

        uint64_t table_bytes = 0;
        uint64_t end_offset  = 0;
        if (!llama_ple_cache::compute_bounds(
                file_size, data_offset, n_rows, row_bytes, cache_cap_bytes,
                table_bytes, end_offset, capacity_rows)) {
#if defined(__APPLE__) || defined(__linux__)
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
#else
            if (fp != nullptr) {
                std::fclose(fp);
                fp = nullptr;
            }
#endif
            throw std::runtime_error(format(
                    "llama_ple_cache: invalid bounds for '%s' in '%s' (file_size=%" PRIu64
                    ", offset=%" PRIu64 ", n_rows=%" PRIu64 ", row_bytes=%zu)",
                    tensor_name.c_str(), shard_path.c_str(), file_size, data_offset, n_rows, row_bytes));
        }

        if (capacity_rows > 0) {
            GGML_ASSERT(capacity_rows <= cache_cap_bytes / row_bytes);
            pool.resize(capacity_rows * row_bytes);
            nodes.resize(capacity_rows);
            index.reserve(std::min<size_t>(capacity_rows, 65536));
        }

        if (log_lifecycle) {
            LLAMA_LOG_INFO(
                "llama_ple_cache: enabled for %s (shard_size = %.2f MiB, cache_cap = %.2f MiB, direct_io = %s)\n",
                tensor_name.c_str(),
                static_cast<double>(file_size) / (1024.0 * 1024.0),
                static_cast<double>(cache_cap_bytes) / (1024.0 * 1024.0),
                io_mode);
        }
    }

    ~impl() {
        if (log_lifecycle) {
            const auto st = stats_unlocked();
            LLAMA_LOG_INFO(
                "llama_ple_cache: stats for %s (hits = %" PRIu64 ", misses = %" PRIu64
                ", hit_rate = %.2f%%, ssd_read_mib = %.2f)\n",
                tensor_name.c_str(),
                st.hits,
                st.misses,
                st.hit_rate(),
                static_cast<double>(st.bytes_read) / (1024.0 * 1024.0));
        }
#if defined(__APPLE__) || defined(__linux__)
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#else
        if (fp != nullptr) {
            std::fclose(fp);
            fp = nullptr;
        }
#endif
    }

    uint64_t row_file_offset(uint64_t row_id) const {
        GGML_ASSERT(row_id < n_rows);
        return data_offset + row_id * static_cast<uint64_t>(row_bytes);
    }

    void move_to_front(uint32_t slot) const {
        if (slot == head) {
            return;
        }
        const uint32_t p = nodes[slot].prev;
        const uint32_t n = nodes[slot].next;
        if (p != PLE_INVALID_SLOT) {
            nodes[p].next = n;
        }
        if (n != PLE_INVALID_SLOT) {
            nodes[n].prev = p;
        }
        if (slot == tail) {
            tail = p;
        }
        nodes[slot].prev = PLE_INVALID_SLOT;
        nodes[slot].next = head;
        if (head != PLE_INVALID_SLOT) {
            nodes[head].prev = slot;
        }
        head = slot;
        if (tail == PLE_INVALID_SLOT) {
            tail = slot;
        }
    }

    void insert_row(uint64_t row_id, const uint8_t * data) const {
        GGML_ASSERT(capacity_rows > 0);
        uint32_t slot = PLE_INVALID_SLOT;
        if (used < capacity_rows) {
            slot = static_cast<uint32_t>(used++);
            nodes[slot].row_id = row_id;
            nodes[slot].prev   = PLE_INVALID_SLOT;
            nodes[slot].next   = head;
            if (head != PLE_INVALID_SLOT) {
                nodes[head].prev = slot;
            }
            head = slot;
            if (tail == PLE_INVALID_SLOT) {
                tail = slot;
            }
        } else {
            slot = tail;
            GGML_ASSERT(slot != PLE_INVALID_SLOT);
            index.erase(nodes[slot].row_id);
            ++evictions;
            nodes[slot].row_id = row_id;
            move_to_front(slot);
        }

        const size_t pool_off = static_cast<size_t>(slot) * row_bytes;
        GGML_ASSERT(pool_off + row_bytes <= pool.size());
        std::memcpy(pool.data() + pool_off, data, row_bytes);
        index.emplace(row_id, slot);
    }

    bool read_row(uint64_t row_id, uint8_t * dst_row) const {
        const uint64_t off = row_file_offset(row_id);
#if defined(__APPLE__) || defined(__linux__)
        return ple_pread_exact(fd, off, dst_row, row_bytes);
#else
        return ple_stdio_read_exact(fp, off, dst_row, row_bytes);
#endif
    }

    llama_ple_cache_stats stats_unlocked() const {
        llama_ple_cache_stats st;
        st.hits            = hits;
        st.misses          = misses;
        st.evictions       = evictions;
        st.bytes_read      = bytes_read;
        st.clamped_rows    = clamped_rows;
        st.cached_rows     = used;
        st.capacity_rows   = capacity_rows;
        st.row_bytes       = row_bytes;
        st.cache_cap_bytes = cache_cap_bytes;
        return st;
    }

    bool gather_rows(
            const int32_t * row_ids,
            size_t          n_rows_req,
            void *          dst,
            bool            reject_out_of_range) const {
        if (n_rows_req == 0) {
            return true;
        }
        if (row_ids == nullptr || dst == nullptr) {
            return false;
        }

        if (reject_out_of_range) {
            for (size_t i = 0; i < n_rows_req; ++i) {
                const int64_t raw_id = static_cast<int64_t>(row_ids[i]);
                if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= n_rows) {
                    return false;
                }
            }
        }

        uint8_t * out_base = static_cast<uint8_t *>(dst);

#if defined(__APPLE__) || defined(__linux__)
        // Parallel sorted qd=16 path for multi-row prefill batches (n_rows_req > 2).
        // Single/two-token decode keeps the zero-allocation fast path below.
        if (n_rows_req > 2) {
            constexpr size_t PLE_INVALID_REQ = std::numeric_limits<size_t>::max();
            struct ple_unique_miss {
                uint64_t file_off;
                uint64_t row_id;
                size_t   head_req_idx;
                uint32_t req_count;
            };

            std::vector<ple_unique_miss> unique_misses;
            std::vector<size_t> next_req;
            std::unordered_map<uint64_t, size_t> miss_map;

            // Phase 1 (under mtx): satisfy LRU hits directly and deduplicate misses.
            std::unique_lock<std::mutex> lock(mtx);
            for (size_t i = 0; i < n_rows_req; ++i) {
                const int64_t raw_id = static_cast<int64_t>(row_ids[i]);
                uint64_t row_id = 0;
                if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= n_rows) {
                    if (reject_out_of_range) {
                        return false;
                    }
                    ++clamped_rows;
                    row_id = raw_id < 0 ? 0 : (n_rows - 1);
                } else {
                    row_id = static_cast<uint64_t>(raw_id);
                }

                uint8_t * dst_row = out_base + i * row_bytes;
                if (capacity_rows > 0) {
                    const auto it = index.find(row_id);
                    if (it != index.end()) {
                        const uint32_t slot = it->second;
                        move_to_front(slot);
                        const size_t pool_off = static_cast<size_t>(slot) * row_bytes;
                        GGML_ASSERT(pool_off + row_bytes <= pool.size());
                        std::memcpy(dst_row, pool.data() + pool_off, row_bytes);
                        ++hits;
                        continue;
                    }
                }

                if (next_req.empty()) {
                    next_req.assign(n_rows_req, PLE_INVALID_REQ);
                    unique_misses.reserve(n_rows_req - i);
                    miss_map.reserve(n_rows_req - i);
                }

                const auto mit = miss_map.find(row_id);
                if (mit != miss_map.end()) {
                    ple_unique_miss & um = unique_misses[mit->second];
                    next_req[i]     = um.head_req_idx;
                    um.head_req_idx = i;
                    ++um.req_count;
                } else {
                    const size_t m_idx = unique_misses.size();
                    unique_misses.push_back({ row_file_offset(row_id), row_id, i, 1u });
                    miss_map.emplace(row_id, m_idx);
                }
            }

            if (unique_misses.empty()) {
                return true;
            }
            lock.unlock();

            // Phase 2 (lock-free): sort ascending by file offset for NVMe locality and pread in parallel.
            std::sort(unique_misses.begin(), unique_misses.end(),
                    [](const ple_unique_miss & a, const ple_unique_miss & b) {
                        return a.file_off < b.file_off;
                    });

            const size_t n_unique = unique_misses.size();
            std::atomic<bool> io_ok{ true };

            if (n_unique >= 4) {
                const size_t hw = std::max<size_t>(2, static_cast<size_t>(std::thread::hardware_concurrency()));
                const size_t n_workers = std::min<size_t>({ n_unique / 2, static_cast<size_t>(16), hw });
                std::atomic<size_t> next_idx{ 0 };

                auto worker = [&]() {
                    while (io_ok.load(std::memory_order_relaxed)) {
                        const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= n_unique) {
                            break;
                        }
                        const ple_unique_miss & um = unique_misses[idx];
                        uint8_t * slot_ptr = out_base + um.head_req_idx * row_bytes;
                        if (!ple_pread_exact(fd, um.file_off, slot_ptr, row_bytes)) {
                            io_ok.store(false, std::memory_order_relaxed);
                            break;
                        }
                    }
                };

                std::vector<std::thread> threads;
                threads.reserve(n_workers > 1 ? (n_workers - 1) : 0);
                try {
                    for (size_t w = 1; w < n_workers; ++w) {
                        threads.emplace_back(worker);
                    }
                    worker();
                } catch (...) {
                    next_idx.store(n_unique, std::memory_order_relaxed);
                    io_ok.store(false, std::memory_order_relaxed);
                    for (auto & th : threads) {
                        if (th.joinable()) {
                            th.join();
                        }
                    }
                    throw;
                }
                for (auto & th : threads) {
                    th.join();
                }
            } else {
                for (size_t idx = 0; idx < n_unique; ++idx) {
                    const ple_unique_miss & um = unique_misses[idx];
                    uint8_t * slot_ptr = out_base + um.head_req_idx * row_bytes;
                    if (!ple_pread_exact(fd, um.file_off, slot_ptr, row_bytes)) {
                        io_ok.store(false, std::memory_order_relaxed);
                        break;
                    }
                }
            }

#if defined(__linux__)
            const uint64_t ps_u64 = static_cast<uint64_t>(page_size);
            if (ps_u64 > 0) {
                std::vector<std::pair<uint64_t, uint64_t>> miss_pages;
                miss_pages.reserve(n_unique);
                for (size_t idx = 0; idx < n_unique; ++idx) {
                    const uint64_t off = unique_misses[idx].file_off;
                    const uint64_t adv_beg = (off / ps_u64) * ps_u64;
                    const uint64_t raw_end = off + static_cast<uint64_t>(row_bytes);
                    const uint64_t adv_end = raw_end <= std::numeric_limits<uint64_t>::max() - (ps_u64 - 1)
                        ? ((raw_end + ps_u64 - 1) / ps_u64) * ps_u64
                        : file_size;
                    miss_pages.emplace_back(adv_beg, std::min<uint64_t>(adv_end, file_size));
                }
                ple_fadvise_dontneed_ranges(fd, miss_pages, page_size);
            }
#endif

            if (!io_ok.load(std::memory_order_relaxed)) {
                return false;
            }

            // Phase 3 (re-acquire mtx): scatter duplicate rows and insert unique misses into LRU.
            lock.lock();
            for (size_t idx = 0; idx < n_unique; ++idx) {
                const ple_unique_miss & um = unique_misses[idx];
                const uint8_t * slot_ptr = out_base + um.head_req_idx * row_bytes;

                for (size_t req_i = next_req[um.head_req_idx]; req_i != PLE_INVALID_REQ; req_i = next_req[req_i]) {
                    std::memcpy(out_base + req_i * row_bytes, slot_ptr, row_bytes);
                }

                if (capacity_rows > 0) {
                    const auto it = index.find(um.row_id);
                    if (it != index.end()) {
                        // A concurrent thread inserted this row while mtx was unlocked.
                        move_to_front(it->second);
                    } else {
                        insert_row(um.row_id, slot_ptr);
                    }
                    misses += 1;
                    hits   += static_cast<uint64_t>(um.req_count - 1u);
                } else {
                    misses += static_cast<uint64_t>(um.req_count);
                }
                bytes_read += static_cast<uint64_t>(row_bytes);
            }
            return true;
        }
#endif

        std::lock_guard<std::mutex> lock(mtx);

#if defined(__linux__)
        std::vector<std::pair<uint64_t, uint64_t>> miss_pages;
        const uint64_t ps_u64 = static_cast<uint64_t>(page_size);
#endif

        for (size_t i = 0; i < n_rows_req; ++i) {
            const int64_t raw_id = static_cast<int64_t>(row_ids[i]);
            uint64_t row_id = 0;
            if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= n_rows) {
                if (reject_out_of_range) {
                    return false;
                }
                ++clamped_rows;
                row_id = raw_id < 0 ? 0 : (n_rows - 1);
            } else {
                row_id = static_cast<uint64_t>(raw_id);
            }

            uint8_t * dst_row = out_base + i * row_bytes;
            if (capacity_rows > 0) {
                const auto it = index.find(row_id);
                if (it != index.end()) {
                    const uint32_t slot = it->second;
                    move_to_front(slot);
                    const size_t pool_off = static_cast<size_t>(slot) * row_bytes;
                    GGML_ASSERT(pool_off + row_bytes <= pool.size());
                    std::memcpy(dst_row, pool.data() + pool_off, row_bytes);
                    ++hits;
                    continue;
                }
            }

            if (!read_row(row_id, dst_row)) {
#if defined(__linux__)
                ple_fadvise_dontneed_ranges(fd, miss_pages, page_size);
#endif
                return false;
            }
            ++misses;
            bytes_read += static_cast<uint64_t>(row_bytes);

#if defined(__linux__)
            if (ps_u64 > 0) {
                const uint64_t off = row_file_offset(row_id);
                const uint64_t adv_beg = (off / ps_u64) * ps_u64;
                const uint64_t raw_end = off + static_cast<uint64_t>(row_bytes);
                const uint64_t adv_end = raw_end <= std::numeric_limits<uint64_t>::max() - (ps_u64 - 1)
                    ? ((raw_end + ps_u64 - 1) / ps_u64) * ps_u64
                    : file_size;
                miss_pages.emplace_back(adv_beg, std::min<uint64_t>(adv_end, file_size));
            }
#endif

            if (capacity_rows > 0) {
                insert_row(row_id, dst_row);
            }
        }

#if defined(__linux__)
        ple_fadvise_dontneed_ranges(fd, miss_pages, page_size);
#endif
        return true;
    }
};

llama_ple_cache::llama_ple_cache(
        const std::string & tensor_name,
        const std::string & shard_path,
        uint64_t data_offset,
        uint64_t n_rows,
        size_t   row_bytes,
        size_t   cache_cap_bytes,
        bool     log_lifecycle)
    : pimpl(std::make_unique<impl>(
          tensor_name, shard_path, data_offset, n_rows, row_bytes, cache_cap_bytes, log_lifecycle)) {}

llama_ple_cache::~llama_ple_cache() = default;

bool llama_ple_cache::gather_rows(
        const int32_t * row_ids,
        size_t          n_rows_req,
        void *          dst,
        bool            reject_out_of_range) const {
    return pimpl->gather_rows(row_ids, n_rows_req, dst, reject_out_of_range);
}

size_t llama_ple_cache::capacity_rows() const {
    return pimpl->capacity_rows;
}

size_t llama_ple_cache::row_bytes() const {
    return pimpl->row_bytes;
}

uint64_t llama_ple_cache::n_rows() const {
    return pimpl->n_rows;
}

size_t llama_ple_cache::cache_cap_bytes() const {
    return pimpl->cache_cap_bytes;
}

const char * llama_ple_cache::direct_io_mode() const {
    return pimpl->io_mode;
}

llama_ple_cache_stats llama_ple_cache::stats() const {
    std::lock_guard<std::mutex> lock(pimpl->mtx);
    return pimpl->stats_unlocked();
}
