#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

struct llama_ple_cache_stats {
    uint64_t hits            = 0;
    uint64_t misses          = 0;
    uint64_t evictions       = 0;
    uint64_t bytes_read      = 0;
    uint64_t clamped_rows    = 0;
    size_t   cached_rows     = 0;
    size_t   capacity_rows   = 0;
    size_t   row_bytes       = 0;
    size_t   cache_cap_bytes = 0;

    double hit_rate() const {
        const uint64_t total = hits + misses;
        return total > 0 ? (100.0 * static_cast<double>(hits)) / static_cast<double>(total) : 0.0;
    }
};

// Bounded direct-I/O LRU row cache for TENSOR_READ_LAZY lookup tables
// (e.g. per_layer_token_embd.weight in Qwen4 and other PLE architectures).
//
// Platform I/O strategy:
//   - macOS (__APPLE__): open() + fcntl(fd, F_NOCACHE, 1) + pread()
//     (bypasses Unified Buffer Cache completely; zero OS page-cache growth).
//   - Linux (__linux__): open() + pread() + posix_fadvise(..., POSIX_FADV_DONTNEED)
//     plus POSIX_FADV_RANDOM on open (keeps OS page cache flat and disables readahead).
//   - Portable fallback (Windows / other): FILE* + fseek/fread under mutex.
//
// Memory invariant:
//   The cached row storage pool allocates exactly capacity_rows * row_bytes bytes,
//   where capacity_rows = min(n_rows, cache_cap_bytes / row_bytes).
//   Cached row bytes never exceed cache_cap_bytes.
//
// Thread safety:
//   gather_rows() and stats() are synchronized under an internal mutex.
class llama_ple_cache {
public:
    static constexpr size_t DEFAULT_MEMORY_BYTES = 64ull * 1024ull * 1024ull;

    // Backed by [data_offset, data_offset + n_rows * row_bytes) inside shard_path.
    // Throws std::runtime_error on invalid geometry, integer overflow, shard bounds
    // violation, or file open failure.
    // If cache_cap_bytes == 0, runs in uncached direct pass-through mode (0 cached bytes).
    llama_ple_cache(
        const std::string & tensor_name,
        const std::string & shard_path,
        uint64_t data_offset,
        uint64_t n_rows,
        size_t   row_bytes,
        size_t   cache_cap_bytes,
        bool     log_lifecycle = true);
    ~llama_ple_cache();

    llama_ple_cache(const llama_ple_cache &) = delete;
    llama_ple_cache & operator=(const llama_ple_cache &) = delete;

    // Gather n_rows_req rows indexed by row_ids into contiguous dst
    // (n_rows_req * row_bytes bytes), preserving exact native tensor row bytes.
    // Returns false on null buffers (when n_rows_req > 0), I/O error, or out-of-range
    // row id when reject_out_of_range is true. When reject_out_of_range is false,
    // out-of-range row ids are clamped to [0, n_rows - 1] and counted in clamped_rows.
    bool gather_rows(
        const int32_t * row_ids,
        size_t          n_rows_req,
        void *          dst,
        bool            reject_out_of_range = true) const;

    size_t   capacity_rows() const;
    size_t   row_bytes() const;
    uint64_t n_rows() const;
    size_t   cache_cap_bytes() const;
    const char * direct_io_mode() const;
    llama_ple_cache_stats stats() const;

    // Validate shard bounds and compute exact overflow-safe capacity_rows.
    static bool compute_bounds(
        uint64_t   file_size,
        uint64_t   data_offset,
        uint64_t   n_rows,
        size_t     row_bytes,
        size_t     cache_cap_bytes,
        uint64_t & out_table_bytes,
        uint64_t & out_end_offset,
        size_t   & out_capacity_rows);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
