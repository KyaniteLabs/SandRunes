// Standalone unit tests for llama_ple_cache (Stage 1A bounded direct-I/O LRU cache).
//
// Tests:
//   1. Bit-exact single and multi-row batch gather against raw shard bytes (with non-zero offset).
//   2. LRU eviction order and strict capacity cap under tight memory budget.
//   3. Out-of-range row id atomic rejection (reject_out_of_range = true) and clamping (false).
//   4. 0-byte cache_cap_bytes uncached pass-through mode (0 cached rows, exact bytes).
//   5. Cache capacity smaller than 1 row falls back cleanly to 0 cached rows without over-alloc.
//   6. compute_bounds overflow and shard-bounds rejection.
//   7. Repeated row ids inside one gather_rows() batch produce hits without extra disk reads.
//   8. Empty batch gather (n_rows_req == 0) succeeds cleanly.
//   9. llama_ple_cache::DEFAULT_MEMORY_BYTES is 64 MiB.

#include "llama-ple-cache.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

static int g_failures = 0;

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

static fs::path write_synthetic_shard(
        const fs::path & dir,
        size_t header_bytes,
        uint64_t n_rows,
        size_t row_bytes,
        std::vector<uint8_t> & out_table) {
    const fs::path path = dir / "ple_shard.bin";
    FILE * fp = std::fopen(path.string().c_str(), "wb");
    if (!fp) {
        throw std::runtime_error("failed to create synthetic shard");
    }

    std::vector<uint8_t> header(header_bytes, 0xA5);
    if (!header.empty() && std::fwrite(header.data(), 1, header.size(), fp) != header.size()) {
        std::fclose(fp);
        throw std::runtime_error("failed to write shard header");
    }

    out_table.resize(static_cast<size_t>(n_rows) * row_bytes);
    for (uint64_t r = 0; r < n_rows; ++r) {
        for (size_t c = 0; c < row_bytes; ++c) {
            out_table[static_cast<size_t>(r) * row_bytes + c] =
                static_cast<uint8_t>((r * 37u + c * 13u + 0x5Au) & 0xFFu);
        }
    }
    if (!out_table.empty() && std::fwrite(out_table.data(), 1, out_table.size(), fp) != out_table.size()) {
        std::fclose(fp);
        throw std::runtime_error("failed to write shard table");
    }
    std::fclose(fp);
    return path;
}

static bool rows_match(
        const std::vector<uint8_t> & table,
        const std::vector<uint8_t> & got,
        const std::vector<int32_t> & ids,
        size_t row_bytes,
        uint64_t n_rows,
        bool expect_clamped) {
    if (got.size() != ids.size() * row_bytes) {
        return false;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        int64_t id = static_cast<int64_t>(ids[i]);
        if (expect_clamped) {
            if (id < 0) {
                id = 0;
            }
            if (static_cast<uint64_t>(id) >= n_rows) {
                id = static_cast<int64_t>(n_rows - 1);
            }
        }
        const uint8_t * exp = table.data() + static_cast<size_t>(id) * row_bytes;
        const uint8_t * act = got.data() + i * row_bytes;
        if (std::memcmp(exp, act, row_bytes) != 0) {
            return false;
        }
    }
    return true;
}

int main() {
    const fs::path tmp_dir = fs::temp_directory_path() / "sandrune-test-ple-cache";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    if (ec) {
        std::fprintf(stderr, "[FAIL] failed to create temp dir: %s\n", ec.message().c_str());
        return 1;
    }

    constexpr size_t   kHeaderBytes = 4128; // unaligned non-4K offset to exercise offset math
    constexpr uint64_t kNRows       = 32;
    constexpr size_t   kRowBytes    = 88;   // e.g. Q5_0 ple_head_dim=128 (4 * 22 B)

    std::vector<uint8_t> table;
    const fs::path shard = write_synthetic_shard(tmp_dir, kHeaderBytes, kNRows, kRowBytes, table);

    // 1. Default cache cap constant check
    {
        check(llama_ple_cache::DEFAULT_MEMORY_BYTES == 64ull * 1024ull * 1024ull,
              "llama_ple_cache::DEFAULT_MEMORY_BYTES == 64 MiB");
    }

    // 2. compute_bounds overflow & shard-bounds checks
    {
        uint64_t table_bytes = 0;
        uint64_t end_offset  = 0;
        size_t   cap_rows    = 0;

        check(!llama_ple_cache::compute_bounds(1000, 0, 10, 0, 1024, table_bytes, end_offset, cap_rows),
              "compute_bounds rejects row_bytes == 0");
        check(!llama_ple_cache::compute_bounds(1000, 0, 0, 88, 1024, table_bytes, end_offset, cap_rows),
              "compute_bounds rejects n_rows == 0");
        check(!llama_ple_cache::compute_bounds(
                  std::numeric_limits<uint64_t>::max(), 0,
                  std::numeric_limits<uint64_t>::max(), 8, 1024,
                  table_bytes, end_offset, cap_rows),
              "compute_bounds rejects n_rows * row_bytes overflow");
        check(!llama_ple_cache::compute_bounds(
                  std::numeric_limits<uint64_t>::max(),
                  std::numeric_limits<uint64_t>::max() - 10, 2, 8, 1024,
                  table_bytes, end_offset, cap_rows),
              "compute_bounds rejects data_offset + table_bytes overflow");
        check(!llama_ple_cache::compute_bounds(100, 40, 10, 8, 1024, table_bytes, end_offset, cap_rows),
              "compute_bounds rejects table past EOF");
        check(llama_ple_cache::compute_bounds(kHeaderBytes + kNRows * kRowBytes, kHeaderBytes,
                                              kNRows, kRowBytes, 3 * kRowBytes + 50,
                                              table_bytes, end_offset, cap_rows) &&
              cap_rows == 3 &&
              table_bytes == kNRows * kRowBytes &&
              end_offset == kHeaderBytes + kNRows * kRowBytes,
              "compute_bounds floors capacity_rows strictly within cache_cap_bytes");
    }

    // 3. Bit-exact multi-row gather, LRU eviction, and intra-batch dedup hits
    {
        const size_t cap_bytes = 3 * kRowBytes + (kRowBytes - 1); // must hold strictly 3 rows
        llama_ple_cache cache("per_layer_token_embd.weight", shard.string(),
                              kHeaderBytes, kNRows, kRowBytes, cap_bytes, /*log_lifecycle=*/ true);
        check(cache.capacity_rows() == 3, "cache capacity_rows == 3 under tight cap");
        check(cache.capacity_rows() * cache.row_bytes() <= cap_bytes,
              "cached byte footprint strictly <= cache_cap_bytes");

        // Empty batch
        check(cache.gather_rows(nullptr, 0, nullptr, true), "empty gather succeeds");

        // Fill cache with [0, 1, 2] -> 3 misses
        std::vector<int32_t> batch1 = { 0, 1, 2 };
        std::vector<uint8_t> got1(batch1.size() * kRowBytes);
        check(cache.gather_rows(batch1.data(), batch1.size(), got1.data(), true), "batch1 gather ok");
        check(rows_match(table, got1, batch1, kRowBytes, kNRows, false), "batch1 bit-exact");

        // Touch row 0 (hit -> MRU order becomes [0, 2, 1], LRU is 1)
        std::vector<int32_t> batch2 = { 0 };
        std::vector<uint8_t> got2(kRowBytes);
        check(cache.gather_rows(batch2.data(), batch2.size(), got2.data(), true), "batch2 gather ok");
        check(rows_match(table, got2, batch2, kRowBytes, kNRows, false), "batch2 bit-exact");

        // Insert row 3 -> must evict row 1 (LRU), keep 0 and 2
        std::vector<int32_t> batch3 = { 3, 2, 0 };
        std::vector<uint8_t> got3(batch3.size() * kRowBytes);
        check(cache.gather_rows(batch3.data(), batch3.size(), got3.data(), true), "batch3 gather ok");
        check(rows_match(table, got3, batch3, kRowBytes, kNRows, false), "batch3 bit-exact");

        auto st = cache.stats();
        check(st.misses == 4, "4 misses after [0,1,2], [0], [3,2,0]");
        check(st.hits == 3, "3 hits (0 in batch2, plus 2 and 0 in batch3)");
        check(st.evictions == 1, "1 eviction (row 1 evicted)");
        check(st.cached_rows == 3, "cached_rows stays capped at 3");
        check(st.bytes_read == 4 * kRowBytes, "bytes_read matches exactly 4 row reads");

        // Row 1 must now miss (proving row 1 was evicted, not 0 or 2)
        std::vector<int32_t> batch4 = { 1, 1, 1 };
        std::vector<uint8_t> got4(batch4.size() * kRowBytes);
        check(cache.gather_rows(batch4.data(), batch4.size(), got4.data(), true), "batch4 gather ok");
        check(rows_match(table, got4, batch4, kRowBytes, kNRows, false), "batch4 bit-exact");
        st = cache.stats();
        check(st.misses == 5, "row 1 missed after eviction");
        check(st.hits == 5, "duplicate row 1 inside batch4 hit cache twice");
        check(st.evictions == 2, "2 total evictions");

        // Out-of-range atomic rejection must not mutate stats or cache
        const auto before_reject = cache.stats();
        std::vector<int32_t> bad_neg = { 1, -1 };
        std::vector<uint8_t> bad_buf(bad_neg.size() * kRowBytes);
        check(!cache.gather_rows(bad_neg.data(), bad_neg.size(), bad_buf.data(), true),
              "negative row id rejected");
        std::vector<int32_t> bad_oob = { 1, static_cast<int32_t>(kNRows) };
        check(!cache.gather_rows(bad_oob.data(), bad_oob.size(), bad_buf.data(), true),
              "row id >= n_rows rejected");
        const auto after_reject = cache.stats();
        check(after_reject.hits == before_reject.hits &&
              after_reject.misses == before_reject.misses &&
              after_reject.evictions == before_reject.evictions,
              "rejected out-of-range batch leaves cache stats unchanged");

        // Out-of-range clamping mode
        std::vector<int32_t> clamp_ids = { -5, 1000, 7 };
        std::vector<uint8_t> clamp_buf(clamp_ids.size() * kRowBytes);
        check(cache.gather_rows(clamp_ids.data(), clamp_ids.size(), clamp_buf.data(), false),
              "clamping mode succeeds");
        check(rows_match(table, clamp_buf, clamp_ids, kRowBytes, kNRows, true),
              "clamped rows match rows 0, n_rows-1, 7 bit-exactly");
        check(cache.stats().clamped_rows == 2, "clamped_rows == 2");
    }

    // 4. 0-byte disabled cache mode (pass-through, 0 cached rows, bit-exact)
    {
        llama_ple_cache cache("per_layer_token_embd.weight", shard.string(),
                              kHeaderBytes, kNRows, kRowBytes, 0, /*log_lifecycle=*/ false);
        check(cache.capacity_rows() == 0, "0-byte cap has capacity_rows == 0");
        std::vector<int32_t> ids = { 5, 5, 31, 0 };
        std::vector<uint8_t> got(ids.size() * kRowBytes);
        check(cache.gather_rows(ids.data(), ids.size(), got.data(), true), "0-byte gather ok");
        check(rows_match(table, got, ids, kRowBytes, kNRows, false), "0-byte gather bit-exact");
        const auto st = cache.stats();
        check(st.cached_rows == 0 && st.hits == 0 && st.misses == 4 && st.evictions == 0,
              "0-byte cap performs uncached direct reads");
    }

    // 5. Sub-row cache cap (< row_bytes) never over-allocates
    {
        llama_ple_cache cache("per_layer_token_embd.weight", shard.string(),
                              kHeaderBytes, kNRows, kRowBytes, kRowBytes - 1, /*log_lifecycle=*/ false);
        check(cache.capacity_rows() == 0, "sub-row cap clamps capacity_rows to 0");
        std::vector<int32_t> ids = { 12, 13 };
        std::vector<uint8_t> got(ids.size() * kRowBytes);
        check(cache.gather_rows(ids.data(), ids.size(), got.data(), true), "sub-row cap gather ok");
        check(rows_match(table, got, ids, kRowBytes, kNRows, false), "sub-row cap gather bit-exact");
    }

    // 6. Constructor throws on out-of-bounds table
    {
        bool threw = false;
        try {
            llama_ple_cache bad("per_layer_token_embd.weight", shard.string(),
                                kHeaderBytes, kNRows + 1, kRowBytes, 1024, false);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "constructor throws when table extends past shard EOF");
    }

    // 7. Duplicate-row parallel gather bit-exactness (hits + deduplicated misses)
    {
        const size_t cap_bytes = 16 * kRowBytes;
        llama_ple_cache cache("per_layer_token_embd.weight", shard.string(),
                              kHeaderBytes, kNRows, kRowBytes, cap_bytes, /*log_lifecycle=*/ false);
        // Pre-warm rows 2 and 9 so batch mixes LRU hits and parallel deduplicated misses.
        std::vector<int32_t> warm = { 2, 9 };
        std::vector<uint8_t> warm_buf(warm.size() * kRowBytes);
        check(cache.gather_rows(warm.data(), warm.size(), warm_buf.data(), true), "dup warm ok");

        std::vector<int32_t> dup_ids;
        dup_ids.reserve(128);
        for (int i = 0; i < 128; ++i) {
            dup_ids.push_back(static_cast<int32_t>((i * 7 + (i % 5)) % static_cast<int>(kNRows)));
        }
        // Guarantee repeated misses and repeated pre-warmed hits in unsorted file-offset order.
        dup_ids[0] = 31;
        dup_ids[1] = 2;
        dup_ids[2] = 31;
        dup_ids[3] = 0;
        dup_ids[4] = 9;
        dup_ids[5] = 0;
        std::vector<uint8_t> dup_got(dup_ids.size() * kRowBytes, 0xCC);
        check(cache.gather_rows(dup_ids.data(), dup_ids.size(), dup_got.data(), true), "dup parallel gather ok");
        check(rows_match(table, dup_got, dup_ids, kRowBytes, kNRows, false), "dup parallel gather bit-exact");

        // Uncached duplicate-row batch (> 2 rows, >= 4 unique misses -> exercises parallel workers).
        llama_ple_cache uncached("per_layer_token_embd.weight", shard.string(),
                                 kHeaderBytes, kNRows, kRowBytes, 0, /*log_lifecycle=*/ false);
        std::vector<uint8_t> uncached_got(dup_ids.size() * kRowBytes, 0xEE);
        check(uncached.gather_rows(dup_ids.data(), dup_ids.size(), uncached_got.data(), true),
              "dup uncached parallel gather ok");
        check(rows_match(table, uncached_got, dup_ids, kRowBytes, kNRows, false),
              "dup uncached parallel gather bit-exact");
        check(uncached.stats().misses == dup_ids.size(), "dup uncached counts all requests as misses");
    }

    // 8. Multi-thread concurrent gather_rows safety (shared LRU under contention)
    {
        const size_t cap_bytes = 8 * kRowBytes; // tight cap forces concurrent evictions + races
        llama_ple_cache cache("per_layer_token_embd.weight", shard.string(),
                              kHeaderBytes, kNRows, kRowBytes, cap_bytes, /*log_lifecycle=*/ false);
        constexpr int kThreads = 8;
        constexpr int kIters   = 16;
        std::atomic<int> thread_failures{ 0 };
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t]() {
                std::mt19937 rng(0xC0FFEEu + static_cast<uint32_t>(t) * 97u);
                std::uniform_int_distribution<int32_t> dist(0, static_cast<int32_t>(kNRows - 1));
                for (int it = 0; it < kIters; ++it) {
                    const size_t batch_n = 16 + static_cast<size_t>((t + it) % 17);
                    std::vector<int32_t> ids(batch_n);
                    for (size_t j = 0; j < batch_n; ++j) {
                        ids[j] = dist(rng);
                    }
                    std::vector<uint8_t> got(batch_n * kRowBytes);
                    if (!cache.gather_rows(ids.data(), ids.size(), got.data(), true) ||
                        !rows_match(table, got, ids, kRowBytes, kNRows, false)) {
                        thread_failures.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (auto & th : workers) {
            th.join();
        }
        check(thread_failures.load() == 0, "multi-thread concurrent gather_rows bit-exact");
        check(cache.stats().cached_rows <= cache.capacity_rows(),
              "multi-thread concurrent gather_rows respects LRU capacity");
    }

    // 9. Multi-row prefill benchmark (6,144 random rows: single-thread vs parallel sorted qd=16)
    {
        constexpr uint64_t kBenchNRows    = 16384;
        constexpr size_t   kBenchRowBytes = 4096; // 64 MiB shard
        constexpr size_t   kBenchBatch    = 6144;

        const fs::path bench_path = tmp_dir / "ple_bench_shard.bin";
        {
#if defined(__APPLE__) || defined(__linux__)
            // Bypass page cache on write so the benchmark measures real uncached storage I/O.
            const int wfd = ::open(bench_path.string().c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            check(wfd >= 0, "bench shard open ok");
            if (wfd >= 0) {
#if defined(__APPLE__)
                (void) ::fcntl(wfd, F_NOCACHE, 1);
#endif
                std::vector<uint8_t> chunk(256 * kBenchRowBytes);
                for (uint64_t base = 0; base < kBenchNRows; base += 256) {
                    for (uint64_t j = 0; j < 256; ++j) {
                        const uint64_t r = base + j;
                        uint8_t * dst = chunk.data() + static_cast<size_t>(j) * kBenchRowBytes;
                        const uint8_t tag = static_cast<uint8_t>((r * 31u + 17u) & 0xFFu);
                        std::memset(dst, tag, kBenchRowBytes);
                        std::memcpy(dst, &r, sizeof(r));
                    }
                    const ssize_t n = ::write(wfd, chunk.data(), chunk.size());
                    if (n != static_cast<ssize_t>(chunk.size())) {
                        check(false, "bench shard write ok");
                        break;
                    }
                }
                (void) ::fsync(wfd);
#if defined(__linux__)
                (void) ::posix_fadvise(wfd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                ::close(wfd);
            }
#else
            FILE * fp = std::fopen(bench_path.string().c_str(), "wb");
            check(fp != nullptr, "bench shard open ok");
            if (fp != nullptr) {
                std::vector<uint8_t> row(kBenchRowBytes);
                for (uint64_t r = 0; r < kBenchNRows; ++r) {
                    const uint8_t tag = static_cast<uint8_t>((r * 31u + 17u) & 0xFFu);
                    std::memset(row.data(), tag, row.size());
                    std::memcpy(row.data(), &r, sizeof(r));
                    if (std::fwrite(row.data(), 1, row.size(), fp) != row.size()) {
                        check(false, "bench shard write ok");
                        break;
                    }
                }
                std::fclose(fp);
            }
#endif
        }

        std::mt19937 rng(0x5A1D0005u);
        std::uniform_int_distribution<int32_t> dist(0, static_cast<int32_t>(kBenchNRows - 1));
        std::vector<int32_t> bench_ids(kBenchBatch);
        for (size_t i = 0; i < kBenchBatch; ++i) {
            bench_ids[i] = dist(rng);
        }

        // Use uncached mode (cache_cap_bytes = 0) so both measurements test raw storage gather I/O.
        llama_ple_cache bench_cache("bench.ple", bench_path.string(),
                                    0, kBenchNRows, kBenchRowBytes, 0, /*log_lifecycle=*/ false);
        std::vector<uint8_t> seq_buf(kBenchBatch * kBenchRowBytes);
        std::vector<uint8_t> par_buf(kBenchBatch * kBenchRowBytes);

        const auto t0 = std::chrono::steady_clock::now();
        bool seq_ok = true;
        for (size_t i = 0; i < kBenchBatch; ++i) {
            if (!bench_cache.gather_rows(&bench_ids[i], 1, seq_buf.data() + i * kBenchRowBytes, true)) {
                seq_ok = false;
                break;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const bool par_ok = bench_cache.gather_rows(bench_ids.data(), bench_ids.size(), par_buf.data(), true);
        const auto t2 = std::chrono::steady_clock::now();

        check(seq_ok, "bench single-thread gather ok");
        check(par_ok, "bench parallel sorted qd=16 gather ok");
        check(std::memcmp(seq_buf.data(), par_buf.data(), seq_buf.size()) == 0,
              "bench parallel sorted qd=16 matches single-thread bit-exactly");

        const double seq_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double par_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const double speedup = par_ms > 0.0 ? (seq_ms / par_ms) : 0.0;
        std::printf("test-ple-cache bench (6144 random 4 KiB rows, mode=%s): single-thread=%.2f ms, parallel-sorted-qd16=%.2f ms (%.2fx)\n",
                    bench_cache.direct_io_mode(), seq_ms, par_ms, speedup);
    }

    fs::remove_all(tmp_dir, ec);

    if (g_failures > 0) {
        std::fprintf(stderr, "test-ple-cache FAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("test-ple-cache PASSED\n");
    return 0;
}
