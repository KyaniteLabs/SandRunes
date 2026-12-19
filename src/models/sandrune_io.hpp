#pragma once

// Shared zero-dependency I/O, zero-copy LE parsing, and strict env parsing
// helpers for SandRunes custom binary formats (.kloop v2/v3, .keng, .skv).

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kyanite {
namespace io {

#if !defined(_WIN32)
struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    ScopedFd(const ScopedFd &) = delete;
    ScopedFd & operator=(const ScopedFd &) = delete;
    int get() const { return fd; }
};

inline int open_regular_nofollow_fd(const std::string & path, const char * tag, struct stat * out_st = nullptr) {
    int open_flags = O_RDONLY;
#ifdef O_NOFOLLOW
    open_flags |= O_NOFOLLOW;
#endif
    const int fd = ::open(path.c_str(), open_flags);
    if (fd < 0) {
        throw std::runtime_error(std::string(tag) + ": cannot open file: " + path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error(std::string(tag) + ": path is not a regular file: " + path);
    }
    if (out_st != nullptr) {
        *out_st = st;
    }
    return fd;
}

inline size_t read_exact_fd(int fd, uint8_t * dst, size_t max_bytes, const std::string & path, const char * tag) {
    size_t total = 0u;
    while (total < max_bytes) {
        const ssize_t got = ::read(fd, dst + total, max_bytes - total);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string(tag) + ": I/O error reading file: " + path);
        }
        if (got == 0) {
            break;
        }
        total += static_cast<size_t>(got);
    }
    return total;
}
#endif

inline std::vector<uint8_t> read_regular_file_bounded(
    const std::string & path,
    uint64_t            max_bytes,
    const char *        tag = "sandrune_io",
    uint64_t            min_bytes = 0u
) {
#if !defined(_WIN32)
    struct stat st{};
    ScopedFd sfd(open_regular_nofollow_fd(path, tag, &st));
    const int fd = sfd.get();
    if (st.st_size < 0) {
        throw std::runtime_error(std::string(tag) + ": invalid negative file size: " + path);
    }
    const uint64_t reported = static_cast<uint64_t>(st.st_size);
    if (reported < min_bytes) {
        throw std::runtime_error(std::string(tag) + ": file is too small: " + path);
    }
    if (reported > max_bytes) {
        throw std::runtime_error(
            std::string(tag) + ": file size exceeds limit (" +
            std::to_string(reported) + " > " + std::to_string(max_bytes) + "): " + path);
    }
    std::vector<uint8_t> buf;
    buf.reserve(static_cast<size_t>(reported));
    uint8_t chunk[65536];
    while (true) {
        const ssize_t got = ::read(fd, chunk, sizeof(chunk));
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string(tag) + ": I/O error reading file: " + path);
        }
        if (got == 0) {
            break;
        }
        const uint64_t new_size = static_cast<uint64_t>(buf.size()) + static_cast<uint64_t>(got);
        if (new_size > max_bytes) {
            throw std::runtime_error(
                std::string(tag) + ": file size exceeds limit while reading: " + path);
        }
        buf.insert(buf.end(), chunk, chunk + static_cast<size_t>(got));
    }
    if (static_cast<uint64_t>(buf.size()) < min_bytes) {
        throw std::runtime_error(std::string(tag) + ": file is too small: " + path);
    }
    return buf;
#else
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error(std::string(tag) + ": cannot open file: " + path);
    }
    const std::streamoff end_pos = in.tellg();
    if (end_pos < 0) {
        throw std::runtime_error(std::string(tag) + ": failed to determine file size: " + path);
    }
    const uint64_t reported = static_cast<uint64_t>(end_pos);
    if (reported < min_bytes) {
        throw std::runtime_error(std::string(tag) + ": file is too small: " + path);
    }
    if (reported > max_bytes) {
        throw std::runtime_error(
            std::string(tag) + ": file size exceeds limit (" +
            std::to_string(reported) + " > " + std::to_string(max_bytes) + "): " + path);
    }
    in.seekg(0, std::ios::beg);
    if (!in) {
        throw std::runtime_error(std::string(tag) + ": failed to seek file: " + path);
    }
    std::vector<uint8_t> buf;
    buf.reserve(static_cast<size_t>(reported));
    uint8_t chunk[65536];
    while (in) {
        in.read(reinterpret_cast<char *>(chunk), static_cast<std::streamsize>(sizeof(chunk)));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            const uint64_t new_size = static_cast<uint64_t>(buf.size()) + static_cast<uint64_t>(got);
            if (new_size > max_bytes) {
                throw std::runtime_error(
                    std::string(tag) + ": file size exceeds limit while reading: " + path);
            }
            buf.insert(buf.end(), chunk, chunk + static_cast<size_t>(got));
        }
    }
    if (!in.eof()) {
        throw std::runtime_error(std::string(tag) + ": I/O error reading file: " + path);
    }
    if (static_cast<uint64_t>(buf.size()) < min_bytes) {
        throw std::runtime_error(std::string(tag) + ": file is too small: " + path);
    }
    return buf;
#endif
}

inline uint64_t checked_add_u64(uint64_t a, uint64_t b, const char * tag, const char * what) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        throw std::runtime_error(std::string(tag) + ": integer overflow adding " + what);
    }
    return a + b;
}

inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char * tag, const char * what) {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::runtime_error(std::string(tag) + ": integer overflow multiplying " + what);
    }
    return a * b;
}

struct SpanCursor {
    const uint8_t * data = nullptr;
    size_t          size = 0u;
    size_t          pos  = 0u;

    size_t remaining() const {
        return size >= pos ? size - pos : 0u;
    }

    void read_bytes(void * dst, size_t n_bytes, const char * tag, const char * what) {
        if (remaining() < n_bytes) {
            throw std::runtime_error(std::string(tag) + ": truncated reading " + what);
        }
        if (n_bytes > 0u) {
            std::memcpy(dst, data + pos, n_bytes);
            pos += n_bytes;
        }
    }

    uint32_t read_u32_le(const char * tag, const char * what) {
        uint8_t b[4] = {};
        read_bytes(b, 4u, tag, what);
        return static_cast<uint32_t>(b[0]) |
               (static_cast<uint32_t>(b[1]) << 8) |
               (static_cast<uint32_t>(b[2]) << 16) |
               (static_cast<uint32_t>(b[3]) << 24);
    }

    int32_t read_i32_le(const char * tag, const char * what) {
        const uint32_t u = read_u32_le(tag, what);
        int32_t out = 0;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    }

    float read_f32_le(const char * tag, const char * what) {
        const uint32_t u = read_u32_le(tag, what);
        float out = 0.0f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    }

    void read_f32_vec(std::vector<float> & dst, size_t count, const char * tag, const char * what) {
        if (count > remaining() / sizeof(float)) {
            throw std::runtime_error(std::string(tag) + ": truncated reading " + what);
        }
        dst.resize(count);
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = read_f32_le(tag, what);
        }
    }

    void read_i32_vec(std::vector<int32_t> & dst, size_t count, const char * tag, const char * what) {
        if (count > remaining() / sizeof(int32_t)) {
            throw std::runtime_error(std::string(tag) + ": truncated reading " + what);
        }
        dst.resize(count);
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = read_i32_le(tag, what);
        }
    }
};

inline void validate_all_finite(const std::vector<float> & v, const char * tag, const char * what) {
    for (size_t i = 0u; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            throw std::runtime_error(
                std::string(tag) + ": non-finite value in " + what + " at index " + std::to_string(i));
        }
    }
}

inline std::string trim_ascii(const char * raw) {
    if (raw == nullptr) {
        return {};
    }
    const char * a = raw;
    while (*a != '\0' && std::isspace(static_cast<unsigned char>(*a))) {
        ++a;
    }
    const char * b = a + std::strlen(a);
    while (b > a && std::isspace(static_cast<unsigned char>(*(b - 1)))) {
        --b;
    }
    return std::string(a, static_cast<size_t>(b - a));
}

inline int64_t parse_strict_i64(const char * raw, int64_t min_v, int64_t max_v, const char * name) {
    const std::string s = trim_ascii(raw);
    if (s.empty()) {
        throw std::runtime_error(std::string(name) + ": empty integer value");
    }
    int64_t val = 0;
    const char * begin = s.data();
    const char * end   = begin + s.size();
    const auto res = std::from_chars(begin, end, val);
    if (res.ec != std::errc{} || res.ptr != end) {
        throw std::runtime_error(std::string(name) + ": invalid integer '" + s + "'");
    }
    if (val < min_v || val > max_v) {
        throw std::runtime_error(
            std::string(name) + ": integer " + s + " out of range [" +
            std::to_string(min_v) + ", " + std::to_string(max_v) + "]");
    }
    return val;
}

inline int32_t parse_strict_i32(const char * raw, int32_t min_v, int32_t max_v, const char * name) {
    return static_cast<int32_t>(parse_strict_i64(raw, min_v, max_v, name));
}

inline float parse_strict_f32(const char * raw, float min_v, float max_v, const char * name) {
    const std::string s = trim_ascii(raw);
    if (s.empty()) {
        throw std::runtime_error(std::string(name) + ": empty float value");
    }
    errno = 0;
    char * endptr = nullptr;
    const float val = std::strtof(s.c_str(), &endptr);
    if (errno == ERANGE || endptr == s.c_str() || *endptr != '\0' || !std::isfinite(val)) {
        throw std::runtime_error(std::string(name) + ": invalid finite float '" + s + "'");
    }
    if (val < min_v || val > max_v) {
        throw std::runtime_error(
            std::string(name) + ": float " + s + " out of range");
    }
    return val;
}

inline bool parse_strict_bool01(const char * raw, const char * name) {
    const std::string s = trim_ascii(raw);
    if (s == "0" || s == "false") {
        return false;
    }
    if (s == "1" || s == "true") {
        return true;
    }
    throw std::runtime_error(
        std::string(name) + ": invalid boolean '" + s + "' (expected 0/1/false/true)");
}

using LegacyEnvWarnFn = void (*)(const char * primary, const char * legacy, bool conflict);

// Single shared resolver for SandRunes env vars with optional legacy alias (e.g. QWEN4OP_*).
// Emits a one-time warning per (primary, legacy) conflict or legacy usage via warn_fn.
inline const char * getenv_with_legacy(
    const char *    primary,
    const char *    legacy,
    LegacyEnvWarnFn warn_fn = nullptr
) {
    const char * p = (primary && primary[0] != '\0') ? std::getenv(primary) : nullptr;
    const char * l = (legacy && legacy[0] != '\0') ? std::getenv(legacy) : nullptr;
    const bool has_p = (p != nullptr && p[0] != '\0');
    const bool has_l = (l != nullptr && l[0] != '\0');
    if (has_p && has_l && std::strcmp(p, l) != 0) {
        static std::mutex mu;
        static std::unordered_set<std::string> warned;
        std::lock_guard<std::mutex> lk(mu);
        const std::string key = std::string("conflict:") + primary + ":" + legacy;
        if (warn_fn != nullptr && warned.insert(key).second) {
            warn_fn(primary, legacy, true);
        }
        return p;
    }
    if (has_p) {
        return p;
    }
    if (has_l) {
        static std::mutex mu;
        static std::unordered_set<std::string> warned;
        std::lock_guard<std::mutex> lk(mu);
        if (warn_fn != nullptr && warned.insert(legacy).second) {
            warn_fn(primary, legacy, false);
        }
        return l;
    }
    return nullptr;
}

} // namespace io
} // namespace kyanite
