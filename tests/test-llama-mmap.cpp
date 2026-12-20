#include "testing.h"

#include "../src/llama-mmap.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

static constexpr size_t test_file_size = LLAMA_DIRECT_IO_BUFFER_SIZE + 3*1024*1024 + 1;
static constexpr size_t test_io_size   = 1024*1024;

static uint8_t test_byte(size_t offset) {
    // Mix high offset bits into each byte to detect repeated chunks.
    uint64_t value = offset;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint8_t>(value ^ (value >> 31));
}

static bool matches(const void * data, size_t offset, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        if (bytes[i] != test_byte(offset + i)) {
            return false;
        }
    }
    return true;
}

static void check_test_pattern(testing & t) {
    uint8_t buffer[256];
    for (size_t i = 0; i < sizeof(buffer); ++i) {
        buffer[i] = test_byte(i);
    }
    t.assert_true("reject data repeated after 512 KiB", !matches(buffer, 512 * 1024, sizeof(buffer)));
    t.assert_true("reject data repeated after a direct I/O chunk", !matches(buffer, LLAMA_DIRECT_IO_BUFFER_SIZE, sizeof(buffer)));
}

struct temporary_file {
    std::filesystem::path path;

    temporary_file() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("test-llama-mmap-" + std::to_string(now) + ".bin");
    }

    ~temporary_file() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

struct aligned_buffer {
    void * data = nullptr;

    aligned_buffer(size_t alignment, size_t size) {
        alignment = std::max(alignment, alignof(std::max_align_t));
#if defined(_WIN32)
        data = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&data, alignment, size) != 0) {
            data = nullptr;
        }
#endif
    }

    ~aligned_buffer() {
#if defined(_WIN32)
        _aligned_free(data);
#else
        free(data);
#endif
    }

    aligned_buffer(const aligned_buffer &) = delete;
    aligned_buffer & operator=(const aligned_buffer &) = delete;
};

static void write_test_file(const std::filesystem::path & path) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to create test file");
    }

    std::vector<uint8_t> buffer(test_io_size);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        for (size_t i = 0; i < size; ++i) {
            buffer[i] = test_byte(offset + i);
        }
        file.write(reinterpret_cast<const char *>(buffer.data()), size);
        if (!file) {
            throw std::runtime_error("failed to write test file");
        }
    }
}

static void check_file(testing & t, const std::filesystem::path & path, bool use_direct_io) {
    llama_file file(path.string().c_str(), "rb", use_direct_io);
    if (use_direct_io && !file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_equal("requested I/O mode", use_direct_io, file.has_direct_io());
    t.assert_equal(test_file_size, file.size());
    t.assert_true("read alignment is nonzero", file.read_alignment() != 0);

    const size_t alignment = file.read_alignment();
    const std::vector<std::pair<size_t, size_t>> ranges = {
        { 0, 1 },
        { 1, 31 },
        { alignment - 1, alignment + 3 },
        { LLAMA_DIRECT_IO_BUFFER_SIZE - 11, 27 },
        { test_file_size - 31, 31 },
        { 1, LLAMA_DIRECT_IO_BUFFER_SIZE + 31 },
        { 1, test_file_size - 1 },
        {0, test_file_size}
    };
    for (const auto & range : ranges) {
        std::vector<uint8_t> buffer(range.second);
        file.seek(range.first, SEEK_SET);
        file.read_raw(buffer.data(), buffer.size());
        t.assert_equal("I/O mode after read", use_direct_io, file.has_direct_io());
        t.assert_true("read expected bytes", matches(buffer.data(), range.first, buffer.size()));
        t.assert_equal(range.first + range.second, file.tell());
    }

    std::vector<uint8_t> buffer(test_io_size - 1);
    file.seek(0, SEEK_SET);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        file.read_raw(buffer.data(), size);
        t.assert_equal("I/O mode after sequential read", use_direct_io, file.has_direct_io());
        t.assert_true("sequential read expected bytes", matches(buffer.data(), offset, size));
        t.assert_equal(offset + size, file.tell());
    }

    const size_t unsafe_size = ((LLAMA_DIRECT_IO_BUFFER_SIZE + 3 * alignment - 1) / alignment) * alignment;
    aligned_buffer buffer_aligned(alignment, unsafe_size);
    t.assert_true("allocate aligned buffer", buffer_aligned.data != nullptr);
    if (buffer_aligned.data != nullptr) {
        const size_t offset = 7 * alignment;
        file.seek(offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, unsafe_size);
        t.assert_equal("I/O mode after unsafe read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe read expected bytes", matches(buffer_aligned.data, offset, unsafe_size));
        t.assert_equal(offset + unsafe_size, file.tell());

        const size_t final_offset = (test_file_size - 1) & ~(alignment - 1);
        file.seek(final_offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, alignment);
        t.assert_equal("I/O mode after unsafe EOF read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe EOF read expected bytes", matches(buffer_aligned.data, final_offset, test_file_size - final_offset));
        t.assert_equal(test_file_size, file.tell());
    }
}

static void check_direct_io_fallback(testing & t, const std::filesystem::path & path) {
    llama_file file(path.string().c_str(), "rb", true);
    if (!file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_true("direct I/O is enabled before fallback", file.has_direct_io());

    const size_t alignment = file.read_alignment();
    aligned_buffer buffer(alignment, alignment + 1);
    if (!t.assert_true("allocate aligned buffer", buffer.data != nullptr)) {
        return;
    }
    auto * unaligned = static_cast<uint8_t *>(buffer.data) + 1;
    const size_t offset = 7 * alignment;
    file.seek(offset, SEEK_SET);
    file.read_raw_unsafe(unaligned, alignment);

#ifdef _WIN32
    t.assert_true("unaligned read disables direct I/O", !file.has_direct_io());
    t.assert_equal(size_t(1), file.read_alignment());
#endif
    t.assert_true("fallback read expected bytes", matches(unaligned, offset, alignment));
    t.assert_equal(offset + alignment, file.tell());

    file.read_raw(unaligned, alignment);
#ifdef _WIN32
    t.assert_true("subsequent read stays buffered", !file.has_direct_io());
#endif
    t.assert_true("subsequent read expected bytes", matches(unaligned, offset + alignment, alignment));
    t.assert_equal(offset + 2 * alignment, file.tell());
}

// supports_direct_io_buffer() probes whether an O_DIRECT read can target a host
// buffer without EFAULT (device-mapped VM_PFNMAP host memory cannot). The probe
// must be non-destructive: it never closes the fd, changes the alignment, or
// moves the lseek()/tell() offset.
static void check_supports_direct_io_buffer(testing & t, const std::filesystem::path & path) {
    llama_file file(path.string().c_str(), "rb", true);
    if (!file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    const size_t alignment = file.read_alignment();
    t.assert_true("direct I/O enabled before probe", file.has_direct_io());

    aligned_buffer buffer(alignment, alignment * 4);
    if (!t.assert_true("allocate aligned buffer", buffer.data != nullptr)) {
        return;
    }

    const size_t tell_before = file.tell();

    t.assert_true("aligned buffer is pinnable", file.supports_direct_io_buffer(buffer.data, alignment * 4));
    t.assert_true("probe keeps direct I/O enabled", file.has_direct_io());
    t.assert_equal("probe does not move the file offset", tell_before, file.tell());

    t.assert_true("null pointer is not pinnable", !file.supports_direct_io_buffer(nullptr, alignment * 4));
    t.assert_true("null probe keeps direct I/O enabled", file.has_direct_io());
    t.assert_equal("null probe does not move the file offset", tell_before, file.tell());

    t.assert_true("buffer shorter than alignment is not pinnable", !file.supports_direct_io_buffer(buffer.data, alignment - 1));

    auto * unaligned = static_cast<uint8_t *>(buffer.data) + 1;
    t.assert_true("unaligned buffer without room is not pinnable", !file.supports_direct_io_buffer(unaligned, alignment));
    t.assert_true("unaligned buffer with room is pinnable", file.supports_direct_io_buffer(unaligned, alignment * 3));
    t.assert_equal("probe leaves the file offset untouched", tell_before, file.tell());

#if defined(__linux__)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        t.skip("page size unavailable");
        return;
    }
    const size_t page = static_cast<size_t>(page_size);
    size_t map_size = std::max(alignment, page);
    map_size = ((map_size + page - 1) / page) * page;
    void * region = mmap(nullptr, map_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) {
        t.skip("mmap(PROT_NONE) unavailable");
    } else {
        const size_t before = file.tell();
        t.assert_true("PROT_NONE page is not pinnable", !file.supports_direct_io_buffer(region, map_size));
        t.assert_true("EFAULT probe keeps direct I/O enabled", file.has_direct_io());
        t.assert_equal("EFAULT probe does not move the file offset", before, file.tell());
        munmap(region, map_size);
    }
#endif
}

static void check_mmap(testing & t, const std::filesystem::path & path) {
    if (!llama_mmap::SUPPORTED) {
        return;
    }

    llama_file file(path.string().c_str(), "rb");
    llama_mmap mapping(&file, 0, false);
    t.assert_equal(test_file_size, mapping.size());
    const auto * data = static_cast<const uint8_t *>(mapping.addr());
    t.assert_true("mapping has an address", data != nullptr);
    if (data != nullptr) {
        t.assert_true("first byte", matches(data, 0, 1));
        t.assert_true("chunk boundary", matches(data + LLAMA_DIRECT_IO_BUFFER_SIZE - 11, LLAMA_DIRECT_IO_BUFFER_SIZE - 11, 27));
        t.assert_true("last bytes", matches(data + test_file_size - 31, test_file_size - 31, 31));
    }
}

// Sandrune Zero-Bounce UMA: evict_range() drops page-cache-backed pages of a read-only
// file-backed mapping without invalidating it. The mapping must stay usable (later reads
// fault back in from the file) and unaligned/oversized/out-of-range requests must be
// clamped page-wise rather than crash.
static void check_mmap_evict(testing & t, const std::filesystem::path & path) {
    if (!llama_mmap::SUPPORTED) {
        return;
    }

    llama_file file(path.string().c_str(), "rb");
    llama_mmap mapping(&file, 0, false);
    const auto * data = static_cast<const uint8_t *>(mapping.addr());
    if (!t.assert_true("mapping has an address", data != nullptr)) {
        return;
    }

    // unaligned offset and size: interior-aligned via align_range(), mapping stays valid
    mapping.evict_range(1, test_io_size + 3);
    t.assert_true("read after unaligned eviction", matches(data + 1, 1, test_io_size + 3));
    t.assert_true("byte before unaligned eviction intact", matches(data, 0, 1));

    // whole mapping
    mapping.evict_range(0, mapping.size());
    t.assert_true("first byte after whole eviction", matches(data, 0, 1));
    t.assert_true("last bytes after whole eviction", matches(data + test_file_size - 31, test_file_size - 31, 31));

    // zero size, past-the-end offset, and size overflow must be safe no-ops / clamped
    mapping.evict_range(0, 0);
    mapping.evict_range(mapping.size() + 4096, 4096);
    mapping.evict_range(mapping.size() - 1, 8192); // clamped to the mapping
    mapping.evict_range(mapping.size() - 1, std::numeric_limits<size_t>::max()); // overflow-safe clamp

    // evicting an already-unmapped tail is a safe no-op
    mapping.unmap_fragment(test_file_size - 2 * 1024 * 1024, test_file_size);
    mapping.evict_range(0, mapping.size());
    t.assert_true("read after eviction over unmap", matches(data, 0, 1));
}

int main() {
    testing t;
    temporary_file test_file;
    t.test("test_pattern", [&] (testing & t) { check_test_pattern(t); });
    t.test("write_test_file", [&] (testing &) { write_test_file(test_file.path); });

    t.test("llama_file.buffered", [&] (testing & t) { check_file(t, test_file.path, false); });
    t.test("llama_file.direct", [&] (testing & t) { check_file(t, test_file.path, true); });
    t.test("llama_file.direct_fallback", [&] (testing & t) { check_direct_io_fallback(t, test_file.path); });
    t.test("llama_file.supports_direct_io_buffer", [&] (testing & t) { check_supports_direct_io_buffer(t, test_file.path); });
    t.test("llama_mmap", [&] (testing & t) { check_mmap(t, test_file.path); });
    t.test("llama_mmap.evict_range", [&] (testing & t) { check_mmap_evict(t, test_file.path); });
    return t.summary();
}
