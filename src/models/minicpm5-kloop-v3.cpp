#include "minicpm5-kloop-v3.h"
#include "kyanite_sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kyanite {
namespace minicpm5_kloop_v3 {

namespace detail {

[[noreturn]] static void fail_at(const char * field, uint64_t offset, const std::string & msg) {
    std::ostringstream oss;
    oss << "kloop v3 error [field=" << field << ", offset=" << offset << "]: " << msg;
    throw std::runtime_error(oss.str());
}

[[noreturn]] static void fail_msg(const char * field, const std::string & msg) {
    std::ostringstream oss;
    oss << "kloop v3 error [field=" << field << "]: " << msg;
    throw std::runtime_error(oss.str());
}

static bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

static bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

static bool checked_align_u64(uint64_t val, uint64_t align, uint64_t & out) {
    if (align == 0u || (align & (align - 1u)) != 0u) {
        return false;
    }
    uint64_t sum = 0;
    if (!checked_add_u64(val, align - 1u, sum)) {
        return false;
    }
    out = sum & ~(align - 1u);
    return true;
}

static bool checked_to_size_t(uint64_t val, size_t & out) {
    if (val > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    out = static_cast<size_t>(val);
    return true;
}

static bool checked_to_i64(uint64_t val, int64_t & out) {
    if (val > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    out = static_cast<int64_t>(val);
    return true;
}

static uint16_t read_u16_le(const uint8_t * data, size_t len, uint64_t off, const char * field) {
    uint64_t end = 0;
    if (!checked_add_u64(off, 2u, end) || end > static_cast<uint64_t>(len)) {
        fail_at(field, off, "truncated read (expected 2 bytes)");
    }
    const size_t idx = static_cast<size_t>(off);
    return static_cast<uint16_t>(
        static_cast<uint16_t>(data[idx]) |
        (static_cast<uint16_t>(data[idx + 1u]) << 8u));
}

static uint32_t read_u32_le(const uint8_t * data, size_t len, uint64_t off, const char * field) {
    uint64_t end = 0;
    if (!checked_add_u64(off, 4u, end) || end > static_cast<uint64_t>(len)) {
        fail_at(field, off, "truncated read (expected 4 bytes)");
    }
    const size_t idx = static_cast<size_t>(off);
    return static_cast<uint32_t>(data[idx]) |
           (static_cast<uint32_t>(data[idx + 1u]) << 8u) |
           (static_cast<uint32_t>(data[idx + 2u]) << 16u) |
           (static_cast<uint32_t>(data[idx + 3u]) << 24u);
}

static int32_t read_i32_le(const uint8_t * data, size_t len, uint64_t off, const char * field) {
    const uint32_t u = read_u32_le(data, len, off, field);
    int32_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

static uint64_t read_u64_le(const uint8_t * data, size_t len, uint64_t off, const char * field) {
    uint64_t end = 0;
    if (!checked_add_u64(off, 8u, end) || end > static_cast<uint64_t>(len)) {
        fail_at(field, off, "truncated read (expected 8 bytes)");
    }
    const size_t idx = static_cast<size_t>(off);
    return static_cast<uint64_t>(data[idx]) |
           (static_cast<uint64_t>(data[idx + 1u]) << 8u) |
           (static_cast<uint64_t>(data[idx + 2u]) << 16u) |
           (static_cast<uint64_t>(data[idx + 3u]) << 24u) |
           (static_cast<uint64_t>(data[idx + 4u]) << 32u) |
           (static_cast<uint64_t>(data[idx + 5u]) << 40u) |
           (static_cast<uint64_t>(data[idx + 6u]) << 48u) |
           (static_cast<uint64_t>(data[idx + 7u]) << 56u);
}

static float read_f32_le(const uint8_t * data, size_t len, uint64_t off, const char * field, uint32_t * out_bits = nullptr) {
    const uint32_t bits = read_u32_le(data, len, off, field);
    if (out_bits != nullptr) {
        *out_bits = bits;
    }
    float val = 0.0f;
    std::memcpy(&val, &bits, sizeof(val));
    return val;
}

static float stable_sigmoid_f32(float x) {
    const double xd = static_cast<double>(x);
    if (xd >= 0.0) {
        const double z = std::exp(-xd);
        return static_cast<float>(1.0 / (1.0 + z));
    }
    const double z = std::exp(xd);
    return static_cast<float>(z / (1.0 + z));
}

static TensorSpan validate_f32_span(
    const uint8_t * data,
    size_t          len,
    uint64_t &      cursor,
    uint64_t        n_elements,
    const char *    field,
    bool            check_range,
    float           min_val,
    float           max_val,
    std::vector<float> * copy_out = nullptr) {

    uint64_t byte_len = 0;
    if (!checked_mul_u64(n_elements, 4u, byte_len)) {
        fail_at(field, cursor, "byte length overflow");
    }
    uint64_t end = 0;
    if (!checked_add_u64(cursor, byte_len, end) || end > static_cast<uint64_t>(len)) {
        fail_at(field, cursor, "truncated tensor stream");
    }
    int64_t ne_i64 = 0;
    size_t  n_sz   = 0;
    if (!checked_to_i64(n_elements, ne_i64) || !checked_to_size_t(n_elements, n_sz)) {
        fail_at(field, cursor, "tensor element count exceeds host/ggml bounds");
    }
    (void) ne_i64;

    if (copy_out != nullptr) {
        copy_out->resize(n_sz);
    }

    const uint64_t start_off = cursor;
    for (uint64_t i = 0; i < n_elements; ++i) {
        const uint64_t elem_off = start_off + i * 4u;
        const float val = read_f32_le(data, len, elem_off, field);
        if (!std::isfinite(val)) {
            fail_at(field, elem_off, "non-finite float parameter (NaN/Inf)");
        }
        if (check_range && (val < min_val || val > max_val)) {
            std::ostringstream oss;
            oss << "parameter value " << val << " outside expected domain ["
                << min_val << ", " << max_val << "]";
            fail_at(field, elem_off, oss.str());
        }
        if (copy_out != nullptr) {
            (*copy_out)[static_cast<size_t>(i)] = val;
        }
    }

    cursor = end;
    TensorSpan span;
    span.byte_offset = start_off;
    span.byte_length = byte_len;
    span.n_elements  = n_elements;
    return span;
}

static bool bit_is_set(const std::vector<uint32_t> & words, uint32_t core_j) {
    return ((words[core_j / 32u] >> (core_j % 32u)) & 1u) != 0u;
}

static PassEntryMode required_subsequent_entry(LoopPlanMode mode) {
    switch (mode) {
        case LoopPlanMode::EXPERT_ISO_COVERAGE:
        case LoopPlanMode::EXPERT_PARTITIONED:
            return PassEntryMode::ENTRY_MIXER;
        case LoopPlanMode::LAYER_ISO_COVERAGE:
        case LoopPlanMode::INTERLEAVED_COMPLEMENTARY:
            return PassEntryMode::PREVIOUS_PASS_BRIDGE;
        case LoopPlanMode::WAVEFRONT_OVERLAP:
            return PassEntryMode::DEPTH_MATCHED;
    }
    return PassEntryMode::PREAMBLE;
}

static bool mode_requires_bridge(LoopPlanMode mode) {
    return mode == LoopPlanMode::LAYER_ISO_COVERAGE ||
           mode == LoopPlanMode::INTERLEAVED_COMPLEMENTARY;
}

static uint64_t checked_tensor_stream_bytes(const KloopV3Header & hdr) {
    const uint64_t D = hdr.D;
    const uint64_t R = hdr.R;
    const uint64_t M = hdr.M;
    const uint64_t P = hdr.P;
    const uint64_t S = hdr.pass_slots();
    const uint64_t L = hdr.L;
    const uint64_t E = hdr.E;
    const uint64_t r = hdr.r;

    // 1. Mixers: M * 4 * (2 + 3*D + 3*D*R + S)
    uint64_t d3 = 0, dr = 0, dr3 = 0, mixer_words = 0, mixer_bytes_each = 0, total_mixer_bytes = 0;
    if (!checked_mul_u64(3u, D, d3) ||
        !checked_mul_u64(D, R, dr) ||
        !checked_mul_u64(3u, dr, dr3) ||
        !checked_add_u64(2u, d3, mixer_words) ||
        !checked_add_u64(mixer_words, dr3, mixer_words) ||
        !checked_add_u64(mixer_words, S, mixer_words) ||
        !checked_mul_u64(mixer_words, 4u, mixer_bytes_each) ||
        !checked_mul_u64(M, mixer_bytes_each, total_mixer_bytes)) {
        fail_msg("mixer_bytes", "uint64 overflow computing mixer section size");
    }

    // 2. Router: if bit 2 -> 4 * (L + S*L*E + S*r*D + S*L*E*r)
    uint64_t total_router_bytes = 0;
    if (hdr.has_router_bias()) {
        uint64_t sl = 0, sle = 0, sr = 0, srd = 0, sler = 0, router_words = 0;
        if (!checked_mul_u64(S, L, sl) ||
            !checked_mul_u64(sl, E, sle) ||
            !checked_mul_u64(S, r, sr) ||
            !checked_mul_u64(sr, D, srd) ||
            !checked_mul_u64(sle, r, sler) ||
            !checked_add_u64(L, sle, router_words) ||
            !checked_add_u64(router_words, srd, router_words) ||
            !checked_add_u64(router_words, sler, router_words) ||
            !checked_mul_u64(router_words, 4u, total_router_bytes)) {
            fail_msg("router_bytes", "uint64 overflow computing router section size");
        }
    }

    // 3. Halting head: if bit 4 -> 4 * (2*D + 1)
    uint64_t total_halt_bytes = 0;
    if (hdr.has_halting_head()) {
        uint64_t d2 = 0, halt_words = 0;
        if (!checked_mul_u64(2u, D, d2) ||
            !checked_add_u64(d2, 1u, halt_words) ||
            !checked_mul_u64(halt_words, 4u, total_halt_bytes)) {
            fail_msg("halt_bytes", "uint64 overflow computing halting head size");
        }
    }

    // 4. Skip bridge: if bit 6 -> 4 * (2*P + P*D + S + S*D)
    uint64_t total_bridge_bytes = 0;
    if (hdr.has_skip_bridge()) {
        uint64_t p2 = 0, pd = 0, sd = 0, bridge_words = 0;
        if (!checked_mul_u64(2u, P, p2) ||
            !checked_mul_u64(P, D, pd) ||
            !checked_mul_u64(S, D, sd) ||
            !checked_add_u64(p2, pd, bridge_words) ||
            !checked_add_u64(bridge_words, S, bridge_words) ||
            !checked_add_u64(bridge_words, sd, bridge_words) ||
            !checked_mul_u64(bridge_words, 4u, total_bridge_bytes)) {
            fail_msg("bridge_bytes", "uint64 overflow computing skip bridge size");
        }
    }

    uint64_t total = 0;
    if (!checked_add_u64(total_mixer_bytes, total_router_bytes, total) ||
        !checked_add_u64(total, total_halt_bytes, total) ||
        !checked_add_u64(total, total_bridge_bytes, total)) {
        fail_msg("tensor_stream", "uint64 overflow summing tensor sections");
    }
    return total;
}

} // namespace detail

std::array<uint8_t, 32> sha256_bytes(const uint8_t * data, size_t len) {
    return ::kyanite::sha256::sha256_bytes(data, len);
}

std::array<uint8_t, 32> sha256_kloop_v3_zeroed_digest(const uint8_t * data, size_t len) {
    if (data == nullptr || len < KLOOP_V3_HEADER_BYTES) {
        detail::fail_at("file_sha256", 0u, "buffer shorter than 192-byte v3 header");
    }
    static constexpr uint8_t kZeros32[32] = {};
    ::kyanite::sha256::Sha256 hasher;
    hasher.update(data, KLOOP_V3_SHA256_OFFSET);
    hasher.update(kZeros32, sizeof(kZeros32));
    hasher.update(data + KLOOP_V3_SRC_SHA_OFFSET, len - KLOOP_V3_SRC_SHA_OFFSET);
    return hasher.finalize();
}

std::string sha256_hex(const std::array<uint8_t, 32> & digest) {
    return ::kyanite::sha256::sha256_hex(digest);
}

KloopFormat detect_kloop_format(const uint8_t * data, size_t len, uint32_t * out_version) {
    if (out_version != nullptr) {
        *out_version = 0u;
    }
    if (data == nullptr || len < 8u) {
        return KloopFormat::UNKNOWN;
    }
    if (std::memcmp(data, "KLOOP4\0\0", 8u) == 0) {
        if (out_version != nullptr) {
            *out_version = 4u;
        }
        return KloopFormat::LEGACY_V4;
    }
    if (std::memcmp(data, "KLOP", 4u) == 0) {
        const uint32_t ver =
            static_cast<uint32_t>(data[4]) |
            (static_cast<uint32_t>(data[5]) << 8u) |
            (static_cast<uint32_t>(data[6]) << 16u) |
            (static_cast<uint32_t>(data[7]) << 24u);
        if (out_version != nullptr) {
            *out_version = ver;
        }
        if (ver == 1u) {
            return KloopFormat::KLOP_V1;
        }
        if (ver == 2u) {
            return KloopFormat::KLOP_V2;
        }
        if (ver == 3u) {
            return KloopFormat::KLOP_V3;
        }
        return KloopFormat::KLOP_OTHER;
    }
    return KloopFormat::UNKNOWN;
}

KloopFormat detect_kloop_format_file(const std::string & path, uint32_t * out_version) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        detail::fail_msg("file", "cannot open adapter file: " + path);
    }
    uint8_t peek[8] = {};
    in.read(reinterpret_cast<char *>(peek), static_cast<std::streamsize>(sizeof(peek)));
    const std::streamsize got = in.gcount();
    if (got < 8) {
        if (out_version != nullptr) {
            *out_version = 0u;
        }
        return KloopFormat::UNKNOWN;
    }
    return detect_kloop_format(peek, sizeof(peek), out_version);
}

KloopFormat probe_kloop_adapter_header(const uint8_t * data, size_t len, const std::string & source_desc) {
    if (data == nullptr || len < 8u) {
        detail::fail_at("magic", 0u,
            "truncated adapter header (< 8 bytes, got " + std::to_string(len) + ") in " + source_desc);
    }
    uint32_t ver = 0u;
    const KloopFormat fmt = detect_kloop_format(data, len, &ver);
    if (fmt == KloopFormat::KLOP_OTHER) {
        detail::fail_at("version", 4u,
            "unsupported KLOP version " + std::to_string(ver) + " in " + source_desc);
    }
    if (fmt == KloopFormat::UNKNOWN) {
        detail::fail_at("magic", 0u,
            "unrecognized adapter magic in " + source_desc);
    }
    return fmt;
}

KloopFormat probe_kloop_adapter_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        detail::fail_msg("file", "cannot open adapter file: " + path);
    }
    uint8_t peek[8] = {};
    in.read(reinterpret_cast<char *>(peek), static_cast<std::streamsize>(sizeof(peek)));
    const std::streamsize got = in.gcount();
    if (got < 8) {
        detail::fail_at("magic", 0u,
            "truncated adapter header (< 8 bytes, got " + std::to_string(got) + ") in " + path);
    }
    return probe_kloop_adapter_header(peek, static_cast<size_t>(got), path);
}

std::vector<uint8_t> read_file_snapshot(const std::string & path) {
#if !defined(_WIN32)
    int open_flags = O_RDONLY;
#ifdef O_NOFOLLOW
    open_flags |= O_NOFOLLOW;
#endif
    const int fd = ::open(path.c_str(), open_flags);
    if (fd < 0) {
        detail::fail_msg("file", "cannot open adapter file: " + path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        detail::fail_msg("file", "adapter path is not a regular file: " + path);
    }
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > KLOOP_V3_MAX_FILE_BYTES) {
        ::close(fd);
        detail::fail_at("file_length", 0u,
            "file size exceeds 512 MiB limit (reported=" + std::to_string(st.st_size) + ")");
    }
    std::vector<uint8_t> buf;
    buf.reserve(static_cast<size_t>(st.st_size));
    uint8_t chunk[65536];
    while (true) {
        const ssize_t got = ::read(fd, chunk, sizeof(chunk));
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            ::close(fd);
            detail::fail_msg("file", "I/O error reading adapter file: " + path);
        }
        if (got == 0) {
            break;
        }
        const uint64_t new_size = static_cast<uint64_t>(buf.size()) + static_cast<uint64_t>(got);
        if (new_size > KLOOP_V3_MAX_FILE_BYTES) {
            ::close(fd);
            detail::fail_at("file_length", static_cast<uint64_t>(buf.size()),
                "file size exceeds 512 MiB limit while reading");
        }
        buf.insert(buf.end(), chunk, chunk + static_cast<size_t>(got));
    }
    ::close(fd);
    return buf;
#else
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        detail::fail_msg("file", "cannot open adapter file: " + path);
    }

    std::vector<uint8_t> buf;
    in.seekg(0, std::ios::end);
    const std::streamoff end_pos = in.tellg();
    if (end_pos > 0) {
        const uint64_t reported = static_cast<uint64_t>(end_pos);
        if (reported > KLOOP_V3_MAX_FILE_BYTES) {
            detail::fail_at("file_length", 0u,
                "file size exceeds 512 MiB limit (reported=" + std::to_string(reported) + ")");
        }
        size_t reserve_sz = 0u;
        if (detail::checked_to_size_t(reported, reserve_sz)) {
            buf.reserve(reserve_sz);
        }
    }
    in.seekg(0, std::ios::beg);
    if (!in) {
        detail::fail_msg("file", "failed to seek adapter file: " + path);
    }

    uint8_t chunk[65536];
    while (in) {
        in.read(reinterpret_cast<char *>(chunk), static_cast<std::streamsize>(sizeof(chunk)));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            const uint64_t new_size = static_cast<uint64_t>(buf.size()) + static_cast<uint64_t>(got);
            if (new_size > KLOOP_V3_MAX_FILE_BYTES) {
                detail::fail_at("file_length", static_cast<uint64_t>(buf.size()),
                    "file size exceeds 512 MiB limit while reading");
            }
            buf.insert(buf.end(), chunk, chunk + static_cast<size_t>(got));
        }
    }
    if (!in.eof()) {
        detail::fail_msg("file", "I/O error reading adapter file: " + path);
    }
    return buf;
#endif
}

KloopV3Bundle parse_kloop_v3(const std::vector<uint8_t> & snapshot) {
    return parse_kloop_v3(snapshot.data(), snapshot.size());
}

KloopV3Bundle parse_kloop_v3(const uint8_t * data, size_t len) {
    if (data == nullptr && len > 0u) {
        detail::fail_at("snapshot", 0u, "null data pointer with non-zero length");
    }
    if (len < KLOOP_V3_HEADER_BYTES) {
        detail::fail_at("header", 0u,
            "file shorter than 192-byte v3 header (got " + std::to_string(len) + " bytes)");
    }
    if (static_cast<uint64_t>(len) > KLOOP_V3_MAX_FILE_BYTES) {
        detail::fail_at("file_length", 0u,
            "file exceeds 512 MiB limit (got " + std::to_string(len) + " bytes)");
    }

    // 1. Magic, version, extension magic, header size, exact file length
    if (std::memcmp(data, "KLOP", 4u) != 0) {
        detail::fail_at("magic", 0u, "expected ASCII 'KLOP'");
    }

    KloopV3Bundle bundle;
    auto & hdr = bundle.header;

    hdr.version = detail::read_u32_le(data, len, 4u, "version");
    if (hdr.version != KLOOP_V3_VERSION) {
        detail::fail_at("version", 4u,
            "expected version 3, got " + std::to_string(hdr.version));
    }

    if (std::memcmp(data + 64u, "PSP3", 4u) != 0) {
        detail::fail_at("ext_magic", 64u, "expected ASCII 'PSP3'");
    }

    hdr.header_size = detail::read_u32_le(data, len, 68u, "header_size");
    if (hdr.header_size != KLOOP_V3_HEADER_BYTES) {
        detail::fail_at("header_size", 68u,
            "expected 192, got " + std::to_string(hdr.header_size));
    }

    hdr.file_length = detail::read_u64_le(data, len, 72u, "file_length");
    if (hdr.file_length != static_cast<uint64_t>(len)) {
        detail::fail_at("file_length", 72u,
            "header file_length=" + std::to_string(hdr.file_length) +
            " does not match actual size=" + std::to_string(len));
    }

    // 2. Whole-file SHA-256 verification (offset 128..159 zeroed) + non-zero source digest
    std::memcpy(hdr.file_sha256.data(), data + KLOOP_V3_SHA256_OFFSET, 32u);
    std::memcpy(hdr.source_sha256.data(), data + KLOOP_V3_SRC_SHA_OFFSET, 32u);

    const std::array<uint8_t, 32> computed_sha = sha256_kloop_v3_zeroed_digest(data, len);
    if (computed_sha != hdr.file_sha256) {
        detail::fail_at("file_sha256", KLOOP_V3_SHA256_OFFSET,
            "SHA-256 mismatch: stored=" + sha256_hex(hdr.file_sha256) +
            " computed=" + sha256_hex(computed_sha));
    }
    hdr.full_file_sha256 = sha256_bytes(data, len);

    bool source_nonzero = false;
    for (uint8_t byte : hdr.source_sha256) {
        if (byte != 0u) {
            source_nonzero = true;
            break;
        }
    }
    if (!source_nonzero) {
        detail::fail_at("source_sha256", KLOOP_V3_SRC_SHA_OFFSET,
            "all-zero source safetensors SHA-256 digest is forbidden");
    }

    // 3. Parse remaining header fields (explicit LE decoding)
    hdr.flags          = detail::read_u32_le(data, len, 8u, "flags");
    hdr.D              = detail::read_u32_le(data, len, 12u, "D");
    hdr.A              = detail::read_u32_le(data, len, 16u, "A");
    hdr.Z              = detail::read_u32_le(data, len, 20u, "Z");
    hdr.R              = detail::read_u32_le(data, len, 24u, "R");
    hdr.M              = detail::read_u32_le(data, len, 28u, "M");
    hdr.P              = detail::read_u32_le(data, len, 32u, "P");
    hdr.L              = detail::read_u32_le(data, len, 36u, "L");
    hdr.E              = detail::read_u32_le(data, len, 40u, "E");
    hdr.r              = detail::read_u32_le(data, len, 44u, "r");
    hdr.decay          = detail::read_u32_le(data, len, 48u, "decay");
    uint32_t halt_bits = 0u;
    hdr.halt_threshold = detail::read_f32_le(data, len, 52u, "halt_threshold", &halt_bits);

    const uint32_t reserved0 = detail::read_u32_le(data, len, 56u, "reserved0");
    const uint32_t reserved1 = detail::read_u32_le(data, len, 60u, "reserved1");
    if (reserved0 != 0u) {
        detail::fail_at("reserved0", 56u, "expected 0, got " + std::to_string(reserved0));
    }
    if (reserved1 != 0u) {
        detail::fail_at("reserved1", 60u, "expected 0, got " + std::to_string(reserved1));
    }

    hdr.N         = detail::read_u32_le(data, len, 80u, "N");
    hdr.B         = detail::read_u32_le(data, len, 84u, "B");
    hdr.Q         = detail::read_u32_le(data, len, 88u, "Q");
    hdr.scoring   = detail::read_u32_le(data, len, 92u, "scoring");
    hdr.probe_cap = detail::read_u32_le(data, len, 96u, "probe_cap");

    uint32_t easy_bits = 0u;
    uint32_t hard_bits = 0u;
    hdr.easy_threshold = detail::read_f32_le(data, len, 100u, "easy_threshold", &easy_bits);
    hdr.hard_threshold = detail::read_f32_le(data, len, 104u, "hard_threshold", &hard_bits);
    hdr.pass_stride    = detail::read_u32_le(data, len, 108u, "pass_stride");
    hdr.weight_offset  = detail::read_u64_le(data, len, 112u, "weight_offset");

    const uint64_t reserved2 = detail::read_u64_le(data, len, 120u, "reserved2");
    if (reserved2 != 0u) {
        detail::fail_at("reserved2", 120u, "expected 0, got " + std::to_string(reserved2));
    }

    // 4. Validate header domain invariants
    if ((hdr.flags & ~KLOOP_V3_VALID_FLAGS_MASK) != 0u) {
        detail::fail_at("flags", 8u,
            "unknown high flag bits set (expected subset of 0x7f, got " + std::to_string(hdr.flags) + ")");
    }
    if ((hdr.flags & KLOOP_V3_REQUIRED_FLAGS_MASK) != KLOOP_V3_REQUIRED_FLAGS_MASK) {
        detail::fail_at("flags", 8u,
            "required flag bits 1 (HAS_PASS_SCALES) and 5 (HAS_PASS_SPEC) must be set");
    }

    if (hdr.D == 0u) {
        detail::fail_at("D", 12u, "expected D >= 1");
    }
    if (hdr.N == 0u || hdr.N > KLOOP_V3_MAX_LAYERS) {
        detail::fail_at("N", 80u, "expected 1 <= N <= 512, got " + std::to_string(hdr.N));
    }
    if (!(hdr.A > 0u && hdr.A < hdr.Z && hdr.Z <= hdr.N)) {
        detail::fail_at("A/Z", 16u,
            "expected 0 < A < Z <= N (got A=" + std::to_string(hdr.A) +
            ", Z=" + std::to_string(hdr.Z) + ", N=" + std::to_string(hdr.N) + ")");
    }
    const uint32_t C = hdr.core_count();

    if (hdr.R == 0u || hdr.R > hdr.D) {
        detail::fail_at("R", 24u, "expected 1 <= R <= D");
    }
    if (hdr.M == 0u || hdr.M > C + 1u) {
        detail::fail_at("M", 28u, "expected 1 <= M <= C+1");
    }
    if (hdr.P < KLOOP_V3_MIN_PASSES || hdr.P > KLOOP_V3_MAX_PASSES) {
        detail::fail_at("P", 32u, "expected 2 <= P <= 16");
    }
    if (hdr.B == 0u || hdr.E == 0u || hdr.B > hdr.E || hdr.E > KLOOP_V3_MAX_EXPERTS) {
        detail::fail_at("B/E", 40u, "expected 1 <= B <= E <= 1024");
    }

    if (hdr.has_router_lora() && !hdr.has_router_bias()) {
        detail::fail_at("flags", 8u, "HAS_ROUTER_LORA requires HAS_ROUTER_BIAS");
    }
    if (!hdr.has_router_bias()) {
        if (hdr.L != 0u) {
            detail::fail_at("L", 36u, "expected L=0 when HAS_ROUTER_BIAS is clear");
        }
        if (hdr.r != 0u) {
            detail::fail_at("r", 44u, "expected r=0 when HAS_ROUTER_BIAS is clear");
        }
    } else {
        if (hdr.L == 0u || hdr.L > C) {
            detail::fail_at("L", 36u, "expected 1 <= L <= C when HAS_ROUTER_BIAS is set");
        }
        if (hdr.has_router_lora()) {
            if (hdr.r == 0u || hdr.r > hdr.D) {
                detail::fail_at("r", 44u, "expected 1 <= r <= D when HAS_ROUTER_LORA is set");
            }
        } else {
            if (hdr.r != 0u) {
                detail::fail_at("r", 44u, "expected r=0 when HAS_ROUTER_LORA is clear");
            }
        }
    }

    if (hdr.decay > 2u) {
        detail::fail_at("decay", 48u, "expected decay in {0, 1, 2}");
    }
    if (!hdr.has_halting_head()) {
        // Canonical 0.5f (IEEE binary32 0x3f000000) required when halting head is absent.
        static constexpr uint32_t kCanonicalHalfBits = 0x3F000000u;
        if (halt_bits != kCanonicalHalfBits) {
            detail::fail_at("halt_threshold", 52u,
                "expected canonical 0.5 (0x3f000000) when HAS_HALTING_HEAD is clear");
        }
    } else {
        if (!std::isfinite(hdr.halt_threshold) || hdr.halt_threshold < 0.0f || hdr.halt_threshold > 1.0f) {
            detail::fail_at("halt_threshold", 52u, "expected finite float in [0.0, 1.0]");
        }
    }

    if (hdr.scoring == static_cast<uint32_t>(ScoringMode::FIXED)) {
        if (hdr.Q != 1u) {
            detail::fail_at("Q", 88u, "scoring=0 (fixed) requires Q=1");
        }
        if (hdr.probe_cap != 0u) {
            detail::fail_at("probe_cap", 96u, "scoring=0 (fixed) requires probe_cap=0");
        }
        if (easy_bits != 0u) {
            detail::fail_at("easy_threshold", 100u, "scoring=0 (fixed) requires positive-zero bits (0x00000000)");
        }
        if (hard_bits != 0u) {
            detail::fail_at("hard_threshold", 104u, "scoring=0 (fixed) requires positive-zero bits (0x00000000)");
        }
    } else if (hdr.scoring == static_cast<uint32_t>(ScoringMode::ENTROPY_MARGIN) ||
               hdr.scoring == static_cast<uint32_t>(ScoringMode::HALT_HEAD)) {
        if (hdr.scoring == static_cast<uint32_t>(ScoringMode::HALT_HEAD) && !hdr.has_halting_head()) {
            detail::fail_at("scoring", 92u, "scoring=2 (halt_head) requires HAS_HALTING_HEAD flag");
        }
        if (hdr.Q != 3u) {
            detail::fail_at("Q", 88u, "auto scoring (1 or 2) requires Q=3");
        }
        if (hdr.probe_cap < KLOOP_V3_MIN_PROBE_CAP || hdr.probe_cap > KLOOP_V3_MAX_PROBE_CAP) {
            detail::fail_at("probe_cap", 96u, "auto scoring requires probe_cap in [2, 512]");
        }
        if (!std::isfinite(hdr.easy_threshold) || !std::isfinite(hdr.hard_threshold) ||
            !(0.0f <= hdr.easy_threshold && hdr.easy_threshold < hdr.hard_threshold && hdr.hard_threshold <= 1.0f)) {
            detail::fail_at("easy_threshold/hard_threshold", 100u,
                "auto scoring requires finite 0.0 <= easy < hard <= 1.0");
        }
    } else {
        detail::fail_at("scoring", 92u, "expected scoring in {0, 1, 2}");
    }

    const uint32_t W = (C + 31u) / 32u;
    uint64_t row_raw_bytes = 0u;
    uint64_t expected_stride_u64 = 0u;
    if (!detail::checked_add_u64(8u, static_cast<uint64_t>(W) * 4u, row_raw_bytes) ||
        !detail::checked_add_u64(row_raw_bytes, static_cast<uint64_t>(C) * 2u, row_raw_bytes) ||
        !detail::checked_align_u64(row_raw_bytes, 4u, expected_stride_u64)) {
        detail::fail_at("pass_stride", 108u, "overflow computing pass_stride");
    }
    if (static_cast<uint64_t>(hdr.pass_stride) != expected_stride_u64) {
        detail::fail_at("pass_stride", 108u,
            "expected pass_stride=" + std::to_string(expected_stride_u64) +
            ", got " + std::to_string(hdr.pass_stride));
    }

    if (hdr.weight_offset < KLOOP_V3_HEADER_BYTES ||
        hdr.weight_offset > static_cast<uint64_t>(len) ||
        (hdr.weight_offset % 64u) != 0u) {
        detail::fail_at("weight_offset", 112u,
            "weight_offset must be 64-byte aligned in [192, file_length]");
    }

    // 5. Parse & validate Q consecutive plans starting at byte 192
    uint64_t cursor = KLOOP_V3_HEADER_BYTES;
    bundle.plans.resize(hdr.Q);

    for (uint32_t q = 0u; q < hdr.Q; ++q) {
        const uint64_t plan_off = cursor;
        uint64_t plan_hdr_end = 0u;
        if (!detail::checked_add_u64(plan_off, KLOOP_V3_PLAN_HDR_BYTES, plan_hdr_end) ||
            plan_hdr_end > hdr.weight_offset) {
            detail::fail_at("plan_header", plan_off, "truncated plan header before weight_offset");
        }

        auto & plan = bundle.plans[q];
        plan.plan_index = detail::read_u32_le(data, len, plan_off + 0u, "plan.plan_index");
        plan.T          = detail::read_u32_le(data, len, plan_off + 4u, "plan.T");
        const uint32_t mode_u32   = detail::read_u32_le(data, len, plan_off + 8u, "plan.mode");
        const uint32_t policy_u32 = detail::read_u32_le(data, len, plan_off + 12u, "plan.policy");
        uint32_t beta_bits = 0u;
        plan.beta = detail::read_f32_le(data, len, plan_off + 16u, "plan.beta", &beta_bits);

        const uint32_t p_res0 = detail::read_u32_le(data, len, plan_off + 20u, "plan.reserved0");
        const uint32_t p_res1 = detail::read_u32_le(data, len, plan_off + 24u, "plan.reserved1");
        const uint32_t p_res2 = detail::read_u32_le(data, len, plan_off + 28u, "plan.reserved2");
        if (p_res0 != 0u || p_res1 != 0u || p_res2 != 0u) {
            detail::fail_at("plan.reserved", plan_off + 20u, "plan header reserved words must be zero");
        }

        if (plan.plan_index != q) {
            detail::fail_at("plan.plan_index", plan_off,
                "expected sequential plan_index=" + std::to_string(q) +
                ", got " + std::to_string(plan.plan_index));
        }
        if (plan.T < KLOOP_V3_MIN_PASSES || plan.T > hdr.P || plan.T > KLOOP_V3_MAX_PASSES) {
            detail::fail_at("plan.T", plan_off + 4u,
                "expected 2 <= T <= P <= 16, got T=" + std::to_string(plan.T));
        }
        if (mode_u32 < 1u || mode_u32 > 5u) {
            detail::fail_at("plan.mode", plan_off + 8u,
                "expected mode in {1..5}, got " + std::to_string(mode_u32));
        }
        if (policy_u32 > 2u) {
            detail::fail_at("plan.policy", plan_off + 12u,
                "expected policy in {0, 1, 2}, got " + std::to_string(policy_u32));
        }

        plan.mode   = static_cast<LoopPlanMode>(mode_u32);
        plan.policy = static_cast<RepulsionPolicy>(policy_u32);

        if (plan.policy == RepulsionPolicy::LEGACY_SOFT) {
            if (!std::isfinite(plan.beta) || !(plan.beta > 0.0f && plan.beta <= 100.0f)) {
                detail::fail_at("plan.beta", plan_off + 16u,
                    "policy=2 (legacy_soft) requires finite beta in (0.0, 100.0]");
            }
        } else {
            if (beta_bits != 0u) {
                detail::fail_at("plan.beta", plan_off + 16u,
                    "policy != 2 requires positive-zero bits (0x00000000) for beta");
            }
        }

        const bool need_bridge = detail::mode_requires_bridge(plan.mode);
        if (need_bridge && !hdr.has_skip_bridge()) {
            detail::fail_at("flags/plan.mode", plan_off + 8u,
                "mode requires HAS_SKIP_BRIDGE (bit 6) tensors");
        }
        if (!need_bridge && hdr.has_skip_bridge()) {
            detail::fail_at("flags/plan.mode", plan_off + 8u,
                "incompatible HAS_SKIP_BRIDGE presence for this mode");
        }

        if (plan.mode == LoopPlanMode::EXPERT_ISO_COVERAGE && plan.policy != RepulsionPolicy::HARD) {
            detail::fail_at("plan.policy", plan_off + 12u,
                "mode=1 (expert_iso_coverage) requires policy=1 (hard)");
        }
        if (plan.mode == LoopPlanMode::EXPERT_PARTITIONED &&
            plan.policy != RepulsionPolicy::HARD &&
            plan.policy != RepulsionPolicy::LEGACY_SOFT) {
            detail::fail_at("plan.policy", plan_off + 12u,
                "mode=2 (expert_partitioned) requires policy=1 (hard) or policy=2 (legacy_soft)");
        }

        cursor = plan_hdr_end;

        uint64_t rows_bytes = 0u;
        uint64_t rows_end   = 0u;
        if (!detail::checked_mul_u64(plan.T, hdr.pass_stride, rows_bytes) ||
            !detail::checked_add_u64(cursor, rows_bytes, rows_end) ||
            rows_end > hdr.weight_offset) {
            detail::fail_at("pass_rows", cursor, "truncated pass rows before weight_offset");
        }

        plan.passes.resize(plan.T);
        plan.active_passes.assign(hdr.N, {});

        std::vector<uint32_t> visit_count(C, 0u);
        std::vector<uint64_t> cum_k(C, 0u);
        uint32_t prev_win_start = 0u;
        uint32_t prev_win_end   = 0u;

        const PassEntryMode req_entry = detail::required_subsequent_entry(plan.mode);

        for (uint32_t p = 0u; p < plan.T; ++p) {
            const uint64_t row_off = cursor;
            auto & pass = plan.passes[p];

            const uint32_t row_p     = detail::read_u32_le(data, len, row_off + 0u, "pass.p");
            const uint32_t row_entry = detail::read_u32_le(data, len, row_off + 4u, "pass.entry");
            if (row_p != p) {
                detail::fail_at("pass.p", row_off,
                    "expected pass index " + std::to_string(p) + ", got " + std::to_string(row_p));
            }
            if (p == 0u) {
                if (row_entry != static_cast<uint32_t>(PassEntryMode::PREAMBLE)) {
                    detail::fail_at("pass.entry", row_off + 4u,
                        "pass p=0 requires entry=0 (preamble)");
                }
            } else {
                if (row_entry != static_cast<uint32_t>(req_entry)) {
                    detail::fail_at("pass.entry", row_off + 4u,
                        "expected subsequent entry=" + std::to_string(static_cast<uint32_t>(req_entry)) +
                        ", got " + std::to_string(row_entry));
                }
            }

            pass.pass_index = row_p;
            pass.entry      = static_cast<PassEntryMode>(row_entry);
            pass.mask_words.resize(W);
            for (uint32_t w = 0u; w < W; ++w) {
                pass.mask_words[w] = detail::read_u32_le(
                    data, len, row_off + 8u + static_cast<uint64_t>(w) * 4u, "pass.mask");
            }

            // High unused mask bits must be zero
            const uint32_t rem_bits = C % 32u;
            if (rem_bits != 0u) {
                const uint32_t high_mask = ~((1u << rem_bits) - 1u);
                if ((pass.mask_words[W - 1u] & high_mask) != 0u) {
                    detail::fail_at("pass.mask", row_off + 8u + static_cast<uint64_t>(W - 1u) * 4u,
                        "high unused mask bits must be zero");
                }
            }

            // Budgets
            const uint64_t budget_off = row_off + 8u + static_cast<uint64_t>(W) * 4u;
            pass.budgets.resize(C);
            uint32_t active_in_row = 0u;
            uint64_t row_k_sum     = 0u;
            uint32_t first_set     = C;
            uint32_t last_set      = 0u;

            for (uint32_t j = 0u; j < C; ++j) {
                const uint64_t k_off = budget_off + static_cast<uint64_t>(j) * 2u;
                const uint16_t k_val = detail::read_u16_le(data, len, k_off, "pass.budget");
                pass.budgets[j] = k_val;
                const bool is_set = detail::bit_is_set(pass.mask_words, j);
                if (is_set) {
                    if (k_val == 0u || static_cast<uint32_t>(k_val) > hdr.B) {
                        detail::fail_at("pass.budget", k_off,
                            "active layer requires budget k in [1, B]");
                    }
                    ++active_in_row;
                    row_k_sum += k_val;
                    if (first_set == C) {
                        first_set = j;
                    }
                    last_set = j;
                    ++visit_count[j];
                    cum_k[j] += k_val;
                    plan.active_passes[hdr.A + j].push_back(p);
                } else {
                    if (k_val != 0u) {
                        detail::fail_at("pass.budget", k_off,
                            "inactive layer must have budget k=0");
                    }
                }
            }

            // Tail zero pad to pass_stride
            const uint64_t tail_off = budget_off + static_cast<uint64_t>(C) * 2u;
            const uint64_t row_end  = row_off + hdr.pass_stride;
            for (uint64_t off = tail_off; off < row_end; ++off) {
                if (data[static_cast<size_t>(off)] != 0u) {
                    detail::fail_at("pass.pad", off, "pass row tail padding byte must be zero");
                }
            }

            if (active_in_row == 0u) {
                detail::fail_at("pass.mask", row_off + 8u, "pass row mask must be non-empty");
            }
            if (row_k_sum >= static_cast<uint64_t>(C) * static_cast<uint64_t>(hdr.B)) {
                detail::fail_at("pass.budget", budget_off,
                    "multi-pass partial coverage requires row budget sum < C * B");
            }

            // Per-mode row validation
            switch (plan.mode) {
                case LoopPlanMode::EXPERT_ISO_COVERAGE:
                case LoopPlanMode::EXPERT_PARTITIONED:
                    if (active_in_row != C) {
                        detail::fail_at("pass.mask", row_off + 8u,
                            "expert modes require full core mask on every pass");
                    }
                    for (uint32_t j = 0u; j < C; ++j) {
                        if (static_cast<uint32_t>(pass.budgets[j]) >= hdr.B) {
                            detail::fail_at("pass.budget", budget_off + static_cast<uint64_t>(j) * 2u,
                                "expert modes require every active k < B");
                        }
                    }
                    break;

                case LoopPlanMode::LAYER_ISO_COVERAGE:
                case LoopPlanMode::INTERLEAVED_COMPLEMENTARY:
                    if (active_in_row >= C) {
                        detail::fail_at("pass.mask", row_off + 8u,
                            "layer modes require proper subset masks (< C layers)");
                    }
                    for (uint32_t j = 0u; j < C; ++j) {
                        if (detail::bit_is_set(pass.mask_words, j) &&
                            static_cast<uint32_t>(pass.budgets[j]) != hdr.B) {
                            detail::fail_at("pass.budget", budget_off + static_cast<uint64_t>(j) * 2u,
                                "layer modes require k == B on all active layers");
                        }
                    }
                    break;

                case LoopPlanMode::WAVEFRONT_OVERLAP: {
                    if (active_in_row >= C) {
                        detail::fail_at("pass.mask", row_off + 8u,
                            "wavefront_overlap requires proper subset windows (< C layers)");
                    }
                    const uint32_t win_start = first_set;
                    const uint32_t win_end   = last_set + 1u;
                    if (win_end - win_start != active_in_row) {
                        detail::fail_at("pass.mask", row_off + 8u,
                            "wavefront_overlap requires contiguous windows without gaps");
                    }
                    if (p > 0u && (win_start < prev_win_start || win_end < prev_win_end)) {
                        detail::fail_at("pass.mask", row_off + 8u,
                            "wavefront_overlap requires non-decreasing window starts and ends");
                    }
                    prev_win_start = win_start;
                    prev_win_end   = win_end;
                    for (uint32_t j = win_start; j < win_end; ++j) {
                        if (static_cast<uint32_t>(pass.budgets[j]) != hdr.B) {
                            detail::fail_at("pass.budget", budget_off + static_cast<uint64_t>(j) * 2u,
                                "wavefront_overlap requires k == B on all active layers");
                        }
                    }
                    break;
                }
            }

            cursor = row_end;
        }

        // Cross-pass plan invariants
        for (uint32_t j = 0u; j < C; ++j) {
            if (visit_count[j] == 0u) {
                detail::fail_at("plan.mask_union", plan_off,
                    "core layer " + std::to_string(hdr.A + j) + " is uncovered across all passes");
            }
            if (plan.mode == LoopPlanMode::EXPERT_ISO_COVERAGE && cum_k[j] != hdr.B) {
                detail::fail_at("plan.budget_sum", plan_off,
                    "expert_iso_coverage requires sum_p k(p, l) == B at every core layer");
            }
            if (plan.mode == LoopPlanMode::EXPERT_PARTITIONED && cum_k[j] < hdr.B) {
                detail::fail_at("plan.budget_sum", plan_off,
                    "expert_partitioned requires sum_p k(p, l) >= B at every core layer");
            }
            if (plan.mode == LoopPlanMode::LAYER_ISO_COVERAGE && visit_count[j] != 1u) {
                detail::fail_at("plan.mask_partition", plan_off,
                    "layer_iso_coverage requires an exact disjoint partition (each core layer visited once)");
            }
            if (plan.policy == RepulsionPolicy::HARD && cum_k[j] > hdr.E) {
                detail::fail_at("plan.hard_capacity", plan_off,
                    "hard exclusion cumulative k=" + std::to_string(cum_k[j]) +
                    " exceeds routed expert count E=" + std::to_string(hdr.E));
            }
        }
    }

    // 6. Verify 64-byte alignment padding at end of all plans matches weight_offset
    uint64_t aligned_plans_end = 0u;
    if (!detail::checked_align_u64(cursor, 64u, aligned_plans_end)) {
        detail::fail_at("weight_offset", cursor, "overflow aligning plans end to 64 bytes");
    }
    if (aligned_plans_end != hdr.weight_offset) {
        detail::fail_at("weight_offset", 112u,
            "expected weight_offset=" + std::to_string(aligned_plans_end) +
            " (align64 of plans end " + std::to_string(cursor) +
            "), got " + std::to_string(hdr.weight_offset));
    }
    for (uint64_t off = cursor; off < aligned_plans_end; ++off) {
        if (data[static_cast<size_t>(off)] != 0u) {
            detail::fail_at("plans.pad", off, "64-byte alignment padding after plans must be zero");
        }
    }

    // 7. Auto scoring Section 4 ordered expert-iso tier verification
    if (hdr.scoring == static_cast<uint32_t>(ScoringMode::ENTROPY_MARGIN) ||
        hdr.scoring == static_cast<uint32_t>(ScoringMode::HALT_HEAD)) {
        if (hdr.B != 16u) {
            detail::fail_at("B", 84u, "auto scoring (Section 4) requires baseline B=16");
        }
        static constexpr uint32_t kExpectedT[3] = { 2u, 4u, 8u };
        static constexpr uint16_t kExpectedK[3] = { 8u, 4u, 2u };
        for (uint32_t q = 0u; q < 3u; ++q) {
            const auto & plan = bundle.plans[q];
            if (plan.mode != LoopPlanMode::EXPERT_ISO_COVERAGE ||
                plan.policy != RepulsionPolicy::HARD ||
                plan.T != kExpectedT[q]) {
                detail::fail_at("auto_plans", KLOOP_V3_HEADER_BYTES,
                    "auto scoring requires ordered expert-iso hard plans with T=(2,4,8)");
            }
            for (const auto & pass : plan.passes) {
                for (uint16_t kv : pass.budgets) {
                    if (kv != kExpectedK[q]) {
                        detail::fail_at("auto_plans", KLOOP_V3_HEADER_BYTES,
                            "auto scoring requires uniform widths k=(8,4,2) for tiers (0,1,2)");
                    }
                }
            }
        }
    }

    // 8. Compile immutable visits & virtual KV-slot tables (Section 3)
    bundle.capacity.assign(hdr.N, 1u);
    for (uint32_t l = hdr.A; l < hdr.Z; ++l) {
        uint32_t cap = 1u;
        for (uint32_t q = 0u; q < hdr.Q; ++q) {
            const uint32_t visits_q = static_cast<uint32_t>(bundle.plans[q].active_passes[l].size());
            if (visits_q > cap) {
                cap = visits_q;
            }
        }
        bundle.capacity[l] = cap;
    }

    bundle.virtual_base.assign(hdr.N, 0u);
    uint64_t slot_cursor = hdr.N;
    for (uint32_t l = hdr.A; l < hdr.Z; ++l) {
        bundle.virtual_base[l] = static_cast<uint32_t>(slot_cursor);
        const uint64_t extra = static_cast<uint64_t>(bundle.capacity[l] - 1u);
        if (!detail::checked_add_u64(slot_cursor, extra, slot_cursor)) {
            detail::fail_msg("logical_count", "overflow computing virtual KV slot count");
        }
    }
    if (slot_cursor > KLOOP_V3_MAX_LAYERS) {
        detail::fail_msg("logical_count",
            "compiled logical_count=" + std::to_string(slot_cursor) +
            " exceeds LLAMA_MAX_LAYERS (512)");
    }
    bundle.logical_count = static_cast<uint32_t>(slot_cursor);

    bundle.slot_to_physical.assign(bundle.logical_count, 0u);
    for (uint32_t l = 0u; l < hdr.N; ++l) {
        bundle.slot_to_physical[l] = l;
    }
    for (uint32_t l = hdr.A; l < hdr.Z; ++l) {
        for (uint32_t j = 1u; j < bundle.capacity[l]; ++j) {
            const uint32_t slot = bundle.virtual_base[l] + (j - 1u);
            bundle.slot_to_physical[slot] = l;
        }
    }

    bundle.slot_max_k.assign(bundle.logical_count, 0u);
    for (uint32_t l = 0u; l < hdr.A; ++l) {
        bundle.slot_max_k[l] = hdr.B;
    }
    for (uint32_t l = hdr.Z; l < hdr.N; ++l) {
        bundle.slot_max_k[l] = hdr.B;
    }

    for (uint32_t q = 0u; q < hdr.Q; ++q) {
        auto & plan = bundle.plans[q];
        plan.n_phys = hdr.N;
        plan.pass_layer_slot.assign(static_cast<size_t>(plan.T) * static_cast<size_t>(hdr.N), -1);
        plan.active_slot_mask.assign(bundle.logical_count, 0u);
        plan.total_core_visits = 0u;

        // Preamble and coda always use their physical slots
        for (uint32_t l = 0u; l < hdr.A; ++l) {
            plan.active_slot_mask[l] = 1u;
        }
        for (uint32_t l = hdr.Z; l < hdr.N; ++l) {
            plan.active_slot_mask[l] = 1u;
        }

        std::vector<uint32_t> visit_ord(hdr.N, 0u);
        for (uint32_t p = 0u; p < plan.T; ++p) {
            auto & pass = plan.passes[p];
            pass.visits.clear();
            for (uint32_t j = 0u; j < C; ++j) {
                if (!detail::bit_is_set(pass.mask_words, j)) {
                    continue;
                }
                const uint32_t phys = hdr.A + j;
                const uint32_t ord  = visit_ord[phys]++;
                const uint32_t slot = (ord == 0u) ? phys : (bundle.virtual_base[phys] + (ord - 1u));
                const bool is_first = (ord == 0u);
                const bool is_last  = (ord + 1u == static_cast<uint32_t>(plan.active_passes[phys].size()));

                KloopV3Visit v;
                v.physical = phys;
                v.slot     = slot;
                v.k        = pass.budgets[j];
                v.first    = is_first;
                v.last     = is_last;
                pass.visits.push_back(v);

                plan.pass_layer_slot[static_cast<size_t>(p) * static_cast<size_t>(hdr.N) +
                                     static_cast<size_t>(phys)] = static_cast<int32_t>(slot);
                plan.active_slot_mask[slot] = 1u;
                ++plan.total_core_visits;

                if (static_cast<uint32_t>(v.k) > bundle.slot_max_k[slot]) {
                    bundle.slot_max_k[slot] = static_cast<uint32_t>(v.k);
                }
            }
        }

        plan.active_slots.clear();
        for (uint32_t s = 0u; s < bundle.logical_count; ++s) {
            if (plan.active_slot_mask[s] != 0u) {
                plan.active_slots.push_back(s);
            }
        }
    }

    // 9. Validate exact tensor stream byte length & EOF equality
    const uint64_t expected_tensor_bytes = detail::checked_tensor_stream_bytes(hdr);
    uint64_t computed_eof = 0u;
    if (!detail::checked_add_u64(hdr.weight_offset, expected_tensor_bytes, computed_eof)) {
        detail::fail_at("file_length", hdr.weight_offset, "overflow computing tensor stream EOF");
    }
    if (computed_eof != static_cast<uint64_t>(len)) {
        detail::fail_at("file_length", hdr.weight_offset,
            "computed EOF=" + std::to_string(computed_eof) +
            " does not equal file length=" + std::to_string(len));
    }

    // 10. Parse & validate tensor stream in exact Section 1 order
    cursor = hdr.weight_offset;
    const uint64_t D = hdr.D;
    const uint64_t R = hdr.R;
    const uint64_t P = hdr.P;
    const uint64_t S = hdr.pass_slots();
    const uint64_t L = hdr.L;
    const uint64_t E = hdr.E;
    const uint64_t r = hdr.r;

    // 10.1 Mixers
    bundle.mixers.resize(hdr.M);
    int32_t prev_mixer_id = -2;
    for (uint32_t m = 0u; m < hdr.M; ++m) {
        auto & mix = bundle.mixers[m];
        const uint64_t id_off = cursor;
        const int32_t  lid    = detail::read_i32_le(data, len, cursor, "mixer.layer_id");
        cursor += 4u;

        if (m == 0u) {
            if (lid != -1) {
                detail::fail_at("mixer.layer_id", id_off,
                    "first mixer must be entry mixer with id=-1, got " + std::to_string(lid));
            }
        } else {
            if (lid < static_cast<int32_t>(hdr.A) || lid >= static_cast<int32_t>(hdr.Z)) {
                detail::fail_at("mixer.layer_id", id_off,
                    "mixer layer_id " + std::to_string(lid) + " outside core [A, Z)");
            }
            if (lid <= prev_mixer_id) {
                detail::fail_at("mixer.layer_id", id_off,
                    "mixer layer_ids must be strictly increasing unique IDs");
            }
        }
        prev_mixer_id = lid;
        mix.layer_id  = lid;

        const uint64_t tds_off = cursor;
        const float    tds     = detail::read_f32_le(data, len, cursor, "mixer.tanh_delta_scale");
        cursor += 4u;
        if (!std::isfinite(tds) || tds < -1.0f || tds > 1.0f) {
            detail::fail_at("mixer.tanh_delta_scale", tds_off,
                "expected finite tanh_delta_scale in [-1.0, 1.0]");
        }
        mix.tanh_delta_scale = tds;

        mix.norm_h    = detail::validate_f32_span(data, len, cursor, D,            "mixer.norm_h",    false, 0.0f, 0.0f);
        mix.norm_s    = detail::validate_f32_span(data, len, cursor, D,            "mixer.norm_s",    false, 0.0f, 0.0f);
        mix.w_down    = detail::validate_f32_span(data, len, cursor, R * 2u * D,   "mixer.w_down",    false, 0.0f, 0.0f);
        mix.w_up      = detail::validate_f32_span(data, len, cursor, D * R,        "mixer.w_up",      false, 0.0f, 0.0f);
        mix.tanh_gate = detail::validate_f32_span(data, len, cursor, D,            "mixer.tanh_gate", true, -1.0f, 1.0f);
        (void) detail::validate_f32_span(data, len, cursor, S, "mixer.pass_scales", true, 0.0f, 2.0f, &mix.pass_scales);
    }

    // 10.2 Router Deltas (if HAS_ROUTER_BIAS)
    if (hdr.has_router_bias()) {
        bundle.router.present  = true;
        bundle.router.has_lora = hdr.has_router_lora();
        bundle.router.moe_layer_ids.resize(static_cast<size_t>(L));

        int32_t prev_moe_id = -1;
        for (uint64_t li = 0u; li < L; ++li) {
            const uint64_t id_off = cursor;
            const int32_t  lid    = detail::read_i32_le(data, len, cursor, "router.moe_layer_id");
            cursor += 4u;
            if (lid < static_cast<int32_t>(hdr.A) || lid >= static_cast<int32_t>(hdr.Z)) {
                detail::fail_at("router.moe_layer_id", id_off,
                    "router MoE layer ID outside core [A, Z)");
            }
            if (li > 0u && lid <= prev_moe_id) {
                detail::fail_at("router.moe_layer_id", id_off,
                    "router MoE layer IDs must be strictly increasing unique IDs");
            }
            prev_moe_id = lid;
            bundle.router.moe_layer_ids[static_cast<size_t>(li)] = lid;
        }

        bundle.router.bias = detail::validate_f32_span(
            data, len, cursor, S * L * E, "router.bias", false, 0.0f, 0.0f);

        if (hdr.has_router_lora()) {
            bundle.router.lora_down = detail::validate_f32_span(
                data, len, cursor, S * r * D, "router.lora_down", false, 0.0f, 0.0f);
            bundle.router.lora_up = detail::validate_f32_span(
                data, len, cursor, S * L * E * r, "router.lora_up", false, 0.0f, 0.0f);
        }
    }

    // 10.3 Halting Head (if HAS_HALTING_HEAD)
    if (hdr.has_halting_head()) {
        bundle.halting_head.present     = true;
        bundle.halting_head.norm_weight = detail::validate_f32_span(
            data, len, cursor, D, "halting_head.norm_weight", false, 0.0f, 0.0f);
        bundle.halting_head.proj_weight = detail::validate_f32_span(
            data, len, cursor, D, "halting_head.proj_weight", false, 0.0f, 0.0f);
        bundle.halting_head.proj_bias   = detail::validate_f32_span(
            data, len, cursor, 1u, "halting_head.proj_bias", false, 0.0f, 0.0f);
    }

    // 10.4 Skip Bridge (if HAS_SKIP_BRIDGE)
    if (hdr.has_skip_bridge()) {
        bundle.skip_bridge.present = true;
        std::vector<float> res_logits;
        std::vector<float> norm_logits;
        std::vector<float> blend_logits;

        bundle.skip_bridge.pass_res_logits = detail::validate_f32_span(
            data, len, cursor, P, "skip_bridge.pass_res_logits", false, 0.0f, 0.0f, &res_logits);
        bundle.skip_bridge.skip_norm_weights = detail::validate_f32_span(
            data, len, cursor, P * D, "skip_bridge.skip_norm_weights", false, 0.0f, 0.0f);
        bundle.skip_bridge.skip_norm_logits = detail::validate_f32_span(
            data, len, cursor, P, "skip_bridge.skip_norm_logits", false, 0.0f, 0.0f, &norm_logits);
        bundle.skip_bridge.pass_entry_blend_logits = detail::validate_f32_span(
            data, len, cursor, S, "skip_bridge.pass_entry_blend_logits", false, 0.0f, 0.0f, &blend_logits);
        bundle.skip_bridge.pass_bridge_norm_weights = detail::validate_f32_span(
            data, len, cursor, S * D, "skip_bridge.pass_bridge_norm_weights", false, 0.0f, 0.0f);

        bundle.skip_bridge.pass_res_scale.resize(res_logits.size());
        for (size_t i = 0u; i < res_logits.size(); ++i) {
            bundle.skip_bridge.pass_res_scale[i] = 2.0f * detail::stable_sigmoid_f32(res_logits[i]);
        }
        bundle.skip_bridge.skip_norm_gate.resize(norm_logits.size());
        for (size_t i = 0u; i < norm_logits.size(); ++i) {
            bundle.skip_bridge.skip_norm_gate[i] = detail::stable_sigmoid_f32(norm_logits[i]);
        }
        bundle.skip_bridge.pass_entry_blend.resize(blend_logits.size());
        for (size_t i = 0u; i < blend_logits.size(); ++i) {
            bundle.skip_bridge.pass_entry_blend[i] = detail::stable_sigmoid_f32(blend_logits[i]);
        }
    }

    if (cursor != static_cast<uint64_t>(len)) {
        detail::fail_at("eof", cursor,
            "trailing bytes or length mismatch at EOF (cursor=" + std::to_string(cursor) +
            ", len=" + std::to_string(len) + ")");
    }

    return bundle;
}

void decode_f32_span(const uint8_t * data, size_t len, const TensorSpan & span, std::vector<float> & out) {
    uint64_t end = 0u;
    size_t   n_sz = 0u;
    if (data == nullptr ||
        !detail::checked_add_u64(span.byte_offset, span.byte_length, end) ||
        end > static_cast<uint64_t>(len) ||
        span.byte_length != span.n_elements * 4u ||
        !detail::checked_to_size_t(span.n_elements, n_sz)) {
        detail::fail_at("decode_f32_span", span.byte_offset, "invalid tensor span");
    }
    out.resize(n_sz);
    for (uint64_t i = 0u; i < span.n_elements; ++i) {
        out[static_cast<size_t>(i)] = detail::read_f32_le(
            data, len, span.byte_offset + i * 4u, "tensor_f32");
    }
}

void validate_against_model(const KloopV3Bundle & bundle, const ModelCompatibility & model) {
    const auto & hdr = bundle.header;
    if (hdr.N != model.n_layer) {
        detail::fail_msg("model.N",
            "adapter N=" + std::to_string(hdr.N) +
            " does not match GGUF physical n_layer=" + std::to_string(model.n_layer));
    }
    if (hdr.D != model.n_embd) {
        detail::fail_msg("model.D",
            "adapter D=" + std::to_string(hdr.D) +
            " does not match GGUF n_embd=" + std::to_string(model.n_embd));
    }
    if (hdr.E != model.n_expert) {
        detail::fail_msg("model.E",
            "adapter E=" + std::to_string(hdr.E) +
            " does not match GGUF n_expert=" + std::to_string(model.n_expert));
    }
    if (hdr.B != model.n_expert_used) {
        detail::fail_msg("model.B",
            "adapter B=" + std::to_string(hdr.B) +
            " does not match GGUF baseline n_expert_used=" + std::to_string(model.n_expert_used));
    }
    if (model.n_layer_dense_lead > hdr.A) {
        detail::fail_msg("model.n_layer_dense_lead",
            "all core layers [A, Z) must be routed MoE layers (dense_lead=" +
            std::to_string(model.n_layer_dense_lead) + " > A=" + std::to_string(hdr.A) + ")");
    }
    if (!model.is_full_gqa) {
        detail::fail_msg("model.attention", "v3 requires full GQA (no SWA or recurrent layers)");
    }
    if (!model.is_sigmoid_gating) {
        detail::fail_msg("model.expert_gating_func", "v3 requires sigmoid expert gating");
    }
    if (model.n_expert_groups > 1u) {
        detail::fail_msg("model.n_expert_groups",
            "v3 forbids restricted group top-k routing (n_expert_groups=" +
            std::to_string(model.n_expert_groups) + " > 1)");
    }
    if (!model.expert_weights_norm) {
        detail::fail_msg("model.expert_weights_norm", "v3 requires normalized expert weights");
    }
    if (!std::isfinite(model.expert_weights_scale) || model.expert_weights_scale <= 0.0f) {
        detail::fail_msg("model.expert_weights_scale", "v3 requires finite positive expert_weights_scale");
    }
}

PassSpecSelection parse_pass_spec(const char * raw_spec, uint32_t num_plans, uint32_t scoring) {
    if (num_plans != 1u && num_plans != 3u) {
        detail::fail_msg("MINICPM5_LOOP_PASS_SPEC", "unsupported plan count Q=" + std::to_string(num_plans));
    }

    if (raw_spec == nullptr) {
        PassSpecSelection sel;
        sel.kind       = (num_plans == 3u) ? PassSpecKind::AUTO : PassSpecKind::FIXED;
        sel.plan_index = 0u;
        return sel;
    }

    // Reject control characters first
    bool all_spaces = true;
    for (const char * p = raw_spec; *p != '\0'; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        if (ch < 0x20u || ch == 0x7Fu) {
            detail::fail_msg("MINICPM5_LOOP_PASS_SPEC", "control characters are forbidden");
        }
        if (ch != ' ') {
            all_spaces = false;
        }
    }
    if (all_spaces) {
        PassSpecSelection sel;
        sel.kind       = (num_plans == 3u) ? PassSpecKind::AUTO : PassSpecKind::FIXED;
        sel.plan_index = 0u;
        return sel;
    }

    const std::string spec(raw_spec);
    if (spec == "auto") {
        if (num_plans != 3u || scoring == static_cast<uint32_t>(ScoringMode::FIXED)) {
            detail::fail_msg("MINICPM5_LOOP_PASS_SPEC", "'auto' is invalid on Q=1 fixed bundle");
        }
        return PassSpecSelection{ PassSpecKind::AUTO, 0u };
    }
    if (spec == "fixed") {
        if (num_plans != 1u || scoring != static_cast<uint32_t>(ScoringMode::FIXED)) {
            detail::fail_msg("MINICPM5_LOOP_PASS_SPEC", "'fixed' is invalid on Q=3 auto bundle");
        }
        return PassSpecSelection{ PassSpecKind::FIXED, 0u };
    }
    if (spec.rfind("tier=", 0u) == 0u) {
        const std::string num_str = spec.substr(5u);
        if (num_str.empty()) {
            detail::fail_msg("MINICPM5_LOOP_PASS_SPEC", "missing tier index in '" + spec + "'");
        }
        uint64_t idx = 0u;
        for (char c : num_str) {
            if (c < '0' || c > '9') {
                detail::fail_msg("MINICPM5_LOOP_PASS_SPEC", "invalid tier index in '" + spec + "'");
            }
            idx = idx * 10u + static_cast<uint64_t>(c - '0');
            if (idx >= num_plans) {
                detail::fail_msg("MINICPM5_LOOP_PASS_SPEC",
                    "tier index out of range for Q=" + std::to_string(num_plans));
            }
        }
        return PassSpecSelection{ PassSpecKind::TIER, static_cast<uint32_t>(idx) };
    }

    detail::fail_msg("MINICPM5_LOOP_PASS_SPEC",
        "expected auto, fixed, or tier=<0..Q-1>, got '" + spec + "'");
}

void reject_conflicting_v3_env(const EnvOverrides & env) {
    if (env.has_layer_k_schedule) {
        detail::fail_msg("MINICPM5_LAYER_K_SCHEDULE",
            "conflicting external layer k schedule is forbidden with .kloop v3");
    }
    if (env.has_loop_passes) {
        detail::fail_msg("MINICPM5_LOOP_PASSES",
            "conflicting loop pass override (including LFM2 alias) is forbidden with .kloop v3");
    }
    if (env.has_repulsion_beta) {
        detail::fail_msg("MINICPM5_LOOP_REPULSION_BETA",
            "conflicting external repulsion beta is forbidden with .kloop v3");
    }
    if (env.has_loop_cd_omega) {
        detail::fail_msg("MINICPM5_LOOP_CD_OMEGA",
            "conflicting LoopCD omega override (including LFM2 alias) is forbidden with .kloop v3");
    }
    if (env.has_router_deltas) {
        detail::fail_msg("MINICPM5_LOOP_ROUTER_DELTAS",
            "conflicting router delta override (including LFM2 alias) is forbidden with .kloop v3");
    }
    if (env.has_early_exit) {
        detail::fail_msg("MINICPM5_LOOP_EARLY_EXIT",
            "conflicting early-exit override (including LFM2 alias) is forbidden with .kloop v3");
    }
    if (env.has_halt_thresh) {
        detail::fail_msg("MINICPM5_LOOP_HALT_THRESH",
            "conflicting halt-threshold override (including LFM2 alias) is forbidden with .kloop v3");
    }
    if (env.tls_passes_override != 0) {
        detail::fail_msg("llama_minicpm5_set_active_passes",
            "non-zero TLS active passes override is forbidden with .kloop v3");
    }
}

void reject_conflicting_v3_kv_overrides(const std::vector<std::string> & override_keys) {
    // Exhaustive list of architecture-relative GGUF keys read by llama_model::load_hparams()
    // and llama_model_minicpm5_moe::load_arch_hparams() that affect .kloop v3 admission,
    // physical geometry, full-GQA/KV/RoPE invariants, or MoE routing semantics.
    static const char * const kProtectedArchRelativeKeys[] = {
        // Architecture / layer / embedding / FFN geometry
        "block_count",
        "nextn_predict_layers",
        "embedding_length",
        "embedding_length_out",
        "leading_dense_block_count",
        "feed_forward_length",
        "expert_feed_forward_length",
        "expert_shared_feed_forward_length",
        // MoE routing & weighting
        "expert_count",
        "expert_used_count",
        "expert_shared_count",
        "expert_group_count",
        "expert_group_used_count",
        "expert_weights_scale",
        "expert_weights_norm",
        "expert_gating_func",
        // Attention / full-GQA / KV / SWA / recurrent
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "attention.key_length_swa",
        "attention.value_length_swa",
        "attention.layer_norm_rms_epsilon",
        "attention.causal",
        "attention.sliding_window",
        "attention.sliding_window_pattern",
        "attention.rope_pattern",
        "attention.kv_source_layers",
        "attention.kv_source_map",
        "attention.shared_kv_layers",
        "attention.recurrent_layers",
        // RoPE parameters
        "rope.dimension_count",
        "rope.dimension_count_swa",
        "rope.dimension_sections",
        "rope.section_order",
        "rope.freq_base",
        "rope.freq_base_swa",
        "rope.scale_linear",
        "rope.scaling.type",
        "rope.scaling.factor",
        "rope.scaling.alpha",
        "rope.scaling.attn_factor",
        "rope.scaling.original_context_length",
        "rope.scaling.finetuned",
        "rope.scaling.yarn_log_multiplier",
        "rope.scaling.yarn_ext_factor",
        "rope.scaling.yarn_attn_factor",
        "rope.scaling.yarn_beta_fast",
        "rope.scaling.yarn_beta_slow",
    };

    for (const std::string & key : override_keys) {
        if (key == "general.architecture") {
            detail::fail_msg("kv_override",
                "explicit --override-kv for '" + key +
                "' is forbidden with .kloop v3 (adapter must match original physical GGUF)");
        }
        const size_t dot = key.find('.');
        const std::string rel = (dot == std::string::npos) ? key : key.substr(dot + 1u);
        for (const char * prot : kProtectedArchRelativeKeys) {
            if (rel == prot || key == prot) {
                detail::fail_msg("kv_override",
                    "explicit --override-kv for '" + key +
                    "' is forbidden with .kloop v3 (adapter must match original physical GGUF)");
            }
        }
    }
}

void guard_pre_arch_selection(
    const char *                     env_minicpm5_adapter,
    const char *                     env_lfm2_adapter,
    const char *                     env_pass_spec,
    const std::string &              resolved_arch_name,
    const std::vector<std::string> & override_keys) {

    const bool has_mcpm5_env = (env_minicpm5_adapter != nullptr && env_minicpm5_adapter[0] != '\0');
    const bool has_lfm2_env  = (env_lfm2_adapter != nullptr && env_lfm2_adapter[0] != '\0');

    bool has_pass_spec = false;
    if (env_pass_spec != nullptr) {
        for (const char * p = env_pass_spec; *p != '\0'; ++p) {
            if (!std::isspace(static_cast<unsigned char>(*p))) {
                has_pass_spec = true;
                break;
            }
        }
    }

    if (!has_mcpm5_env && !has_lfm2_env && !has_pass_spec) {
        return; // zero-overhead no-op for stock runs
    }

    bool has_arch_override = false;
    for (const std::string & key : override_keys) {
        if (key == "general.architecture") {
            has_arch_override = true;
            break;
        }
    }

    // 1. Any explicit general.architecture override is forbidden when MINICPM5_LOOP_ADAPTER is set.
    if (has_mcpm5_env && has_arch_override) {
        detail::fail_msg("kv_override",
            "explicit --override-kv for 'general.architecture' is forbidden when MINICPM5_LOOP_ADAPTER is set");
    }

    // 2. If only LFM2_LOOP_ADAPTER is set and it points to a .kloop v3 file, forbid arch override and non-MiniCPM5.
    if (!has_mcpm5_env && has_lfm2_env) {
        bool lfm2_is_v3 = false;
        {
            std::ifstream in(env_lfm2_adapter, std::ios::binary);
            if (in) {
                uint8_t peek[8] = {};
                in.read(reinterpret_cast<char *>(peek), static_cast<std::streamsize>(sizeof(peek)));
                if (in.gcount() == 8 && detect_kloop_format(peek, sizeof(peek)) == KloopFormat::KLOP_V3) {
                    lfm2_is_v3 = true;
                }
            }
        }
        if (lfm2_is_v3) {
            if (has_arch_override) {
                detail::fail_msg("kv_override",
                    "explicit --override-kv for 'general.architecture' is forbidden with .kloop v3");
            }
            if (resolved_arch_name != "minicpm5_moe") {
                detail::fail_msg("general.architecture",
                    ".kloop v3 adapter is only supported on minicpm5_moe (got '" + resolved_arch_name + "')");
            }
        }
    }

    // 3. Reject non-MiniCPM5 architectures when MINICPM5_LOOP_ADAPTER or MINICPM5_LOOP_PASS_SPEC is set.
    if (resolved_arch_name != "minicpm5_moe") {
        if (has_mcpm5_env) {
            const KloopFormat fmt = probe_kloop_adapter_file(env_minicpm5_adapter);
            if (fmt == KloopFormat::KLOP_V3) {
                detail::fail_msg("general.architecture",
                    ".kloop v3 adapter is only supported on minicpm5_moe (got '" + resolved_arch_name + "')");
            }
            detail::fail_msg("general.architecture",
                "MINICPM5_LOOP_ADAPTER is only supported on minicpm5_moe (got '" + resolved_arch_name + "')");
        }
        if (has_pass_spec) {
            detail::fail_msg("MINICPM5_LOOP_PASS_SPEC",
                "MINICPM5_LOOP_PASS_SPEC requires a .kloop v3 adapter on minicpm5_moe (got '" +
                resolved_arch_name + "')");
        }
    }
}

} // namespace minicpm5_kloop_v3
} // namespace kyanite
