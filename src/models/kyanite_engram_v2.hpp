#pragma once
// ============================================================================
// Kyanite Engram v2 (`qwen4_ple Q8_0`, `.keng` v1) -- Self-Contained C++17 Header
// ============================================================================
// Dual-mode header:
//   1. Pure C++17 standalone core (`namespace kyanite::engram_v2`) -- compiles with
//      zero external headers (`g++ -O2 -std=c++17`) for parity & latency testing.
//   2. `llama.cpp` / GGML integration (`#define KYANITE_ENGRAM_V2_WITH_GGML`
//      after `#include "models.h"`) -- provides `llm_graph_input_kyanite_engram_v2`,
//      `attach_graph_input(...)`, and pure-CPU `ggml_custom1_op_t` helper.
//
// Zero GPU VRAM for the sparse N-gram table (host-RAM `mmap` read-only).
// 100% no-op when `KYANITE_ENGRAM_PATH` (and `LFM2_ENGRAM_ADAPTER`) are unset.
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kyanite_sha256.hpp"
#include "sandrune_io.hpp"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH 1
#else
#define KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH 0
#endif

#if (defined(__aarch64__) || defined(__ARM_NEON)) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#define KYANITE_ENGRAM_HAS_ARM_NEON 1
#else
#define KYANITE_ENGRAM_HAS_ARM_NEON 0
#endif

#if defined(__unix__) || defined(__APPLE__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define KYANITE_ENGRAM_HAS_POSIX_MMAP 1
#else
#define KYANITE_ENGRAM_HAS_POSIX_MMAP 0
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX 1
#endif
#include <windows.h>
#define KYANITE_ENGRAM_HAS_WIN32_MMAP 1
#else
#define KYANITE_ENGRAM_HAS_WIN32_MMAP 0
#endif

namespace kyanite {
namespace engram_v2 {

static constexpr int32_t  DSV41_ENGRAM_DEAD     = -1;
static constexpr uint32_t KENG_VERSION          = 1;
static constexpr uint32_t KENG_FLAG_TABLE_Q8_0           = 1u << 0;
static constexpr uint32_t KENG_FLAG_DENSE_F16            = 1u << 1;
static constexpr uint32_t KENG_FLAG_MASK_DEAD            = 1u << 2;
static constexpr uint32_t KENG_FLAG_DENSE_Q8_0           = 1u << 3;
static constexpr uint32_t KENG_FLAG_HEADER_AUTHENTICATED = 1u << 4;
static constexpr int      KENG_Q8_0_BLOCK_SIZE           = 32;

static_assert(
    (KENG_FLAG_TABLE_Q8_0 != 0u) &&
    (KENG_FLAG_DENSE_F16 != 0u) &&
    (KENG_FLAG_MASK_DEAD != 0u) &&
    (KENG_FLAG_DENSE_Q8_0 != 0u) &&
    (KENG_FLAG_HEADER_AUTHENTICATED != 0u) &&
    ((KENG_FLAG_TABLE_Q8_0 & KENG_FLAG_DENSE_F16) == 0u) &&
    ((KENG_FLAG_TABLE_Q8_0 & KENG_FLAG_MASK_DEAD) == 0u) &&
    ((KENG_FLAG_TABLE_Q8_0 & KENG_FLAG_DENSE_Q8_0) == 0u) &&
    ((KENG_FLAG_TABLE_Q8_0 & KENG_FLAG_HEADER_AUTHENTICATED) == 0u) &&
    ((KENG_FLAG_DENSE_F16  & KENG_FLAG_MASK_DEAD) == 0u) &&
    ((KENG_FLAG_DENSE_F16  & KENG_FLAG_DENSE_Q8_0) == 0u) &&
    ((KENG_FLAG_DENSE_F16  & KENG_FLAG_HEADER_AUTHENTICATED) == 0u) &&
    ((KENG_FLAG_MASK_DEAD  & KENG_FLAG_DENSE_Q8_0) == 0u) &&
    ((KENG_FLAG_MASK_DEAD  & KENG_FLAG_HEADER_AUTHENTICATED) == 0u) &&
    ((KENG_FLAG_DENSE_Q8_0 & KENG_FLAG_HEADER_AUTHENTICATED) == 0u),
    "KENG_FLAG_* constants must be distinct non-overlapping bits"
);

enum class KengDenseDtype : uint8_t {
    F32  = 0,
    F16  = 1,
    Q8_0 = 2,
};

// Exact 64-byte `.keng` v1 binary preamble (matches `convert_engram_v2_to_keng.py`)
struct KengPreambleV1 {
    char     magic[4];
    uint32_t version;
    uint32_t flags;
    uint32_t alignment;
    uint64_t header_json_off;
    uint64_t header_json_len;
    uint64_t payload_off;
    uint64_t payload_len;
    uint8_t  payload_sha256_16[16];
};
static_assert(sizeof(KengPreambleV1) == 64, "KengPreambleV1 must be exactly 64 bytes");

// Exact GGML Q8_0 block (34 bytes per 32 weights)
struct alignas(2) KengBlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(KengBlockQ8_0) == 34, "KengBlockQ8_0 must be exactly 34 bytes");

// ----------------------------------------------------------------------------
// 1. IEEE-754 FP16 -> FP32 256 KiB Lookup Table (Exact, Thread-Safe)
// ----------------------------------------------------------------------------

inline const float * fp16_to_fp32_lut() {
    static float lut[65536];
    static std::once_flag once;
    std::call_once(once, []() {
        for (uint32_t h = 0; h < 65536u; ++h) {
            const uint32_t sign = (h & 0x8000u) << 16;
            const uint32_t exp  = (h >> 10) & 0x1Fu;
            uint32_t       mant = h & 0x03FFu;
            uint32_t       bits = 0;
            if (exp == 0u) {
                if (mant == 0u) {
                    bits = sign;
                } else {
                    int e = -14;
                    while ((mant & 0x0400u) == 0u) {
                        mant <<= 1;
                        --e;
                    }
                    mant &= 0x03FFu;
                    bits = sign | (uint32_t(e + 127) << 23) | (mant << 13);
                }
            } else if (exp == 31u) {
                bits = sign | 0x7F800000u | (mant << 13);
            } else {
                bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
            }
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            lut[h] = f;
        }
    });
    return lut;
}

inline float fp16_to_fp32(uint16_t h) {
    return fp16_to_fp32_lut()[h];
}

// ----------------------------------------------------------------------------
// 2. Self-Contained FIPS 180-4 SHA-256 (Shared via kyanite_sha256.hpp)
// ----------------------------------------------------------------------------

inline std::array<uint8_t, 32> sha256_bytes(const uint8_t * data, size_t len) {
    return ::kyanite::sha256::sha256_bytes(data, len);
}

inline std::string sha256_hex(const std::array<uint8_t, 32> & digest) {
    return ::kyanite::sha256::sha256_hex(digest);
}

// ----------------------------------------------------------------------------
// 3. Minimal Recursive-Descent JSON Parser (Header Metadata Only)
// ----------------------------------------------------------------------------

struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool                               b = false;
    double                             num = 0.0;
    int64_t                            i64 = 0;
    bool                               is_int = false;
    std::string                        str;
    std::vector<JsonVal>               arr;
    std::map<std::string, JsonVal>     obj;

    const JsonVal & at(const std::string & k) const {
        if (type != J_OBJ) {
            throw std::runtime_error("keng JSON: expected object for key " + k);
        }
        auto it = obj.find(k);
        if (it == obj.end()) {
            throw std::runtime_error("keng JSON: missing key " + k);
        }
        return it->second;
    }

    bool has(const std::string & k) const {
        return type == J_OBJ && obj.find(k) != obj.end();
    }

    int64_t as_i64() const {
        if (type != J_NUM || !is_int) {
            throw std::runtime_error("keng JSON: expected integer number");
        }
        return i64;
    }

    uint64_t as_u64() const {
        const int64_t v = as_i64();
        if (v < 0) {
            throw std::runtime_error("keng JSON: expected non-negative integer");
        }
        return static_cast<uint64_t>(v);
    }

    double as_double() const {
        if (type != J_NUM) {
            throw std::runtime_error("keng JSON: expected number");
        }
        return num;
    }

    bool as_bool() const {
        if (type != J_BOOL) {
            throw std::runtime_error("keng JSON: expected bool");
        }
        return b;
    }

    const std::string & as_str() const {
        if (type != J_STR) {
            throw std::runtime_error("keng JSON: expected string");
        }
        return str;
    }
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(const char * data, size_t len) : p_(data), end_(data + len) {}

    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_val();
        skip_ws();
        if (p_ != end_) {
            throw std::runtime_error("keng JSON: trailing garbage");
        }
        return v;
    }

private:
    const char * p_;
    const char * end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) {
            ++p_;
        }
    }

    char peek() const {
        if (p_ >= end_) {
            throw std::runtime_error("keng JSON: unexpected EOF");
        }
        return *p_;
    }

    JsonVal parse_val(int depth = 0) {
        if (depth > 64) {
            throw std::runtime_error("keng JSON: nesting depth limit exceeded");
        }
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_obj(depth + 1);
        if (c == '[') return parse_arr(depth + 1);
        if (c == '"') {
            JsonVal v;
            v.type = JsonVal::J_STR;
            v.str  = parse_str();
            return v;
        }
        if (c == 't') {
            expect_lit("true");
            JsonVal v; v.type = JsonVal::J_BOOL; v.b = true; return v;
        }
        if (c == 'f') {
            expect_lit("false");
            JsonVal v; v.type = JsonVal::J_BOOL; v.b = false; return v;
        }
        if (c == 'n') {
            expect_lit("null");
            return JsonVal{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_num();
        }
        throw std::runtime_error("keng JSON: unexpected token");
    }

    void expect_lit(const char * lit) {
        while (*lit) {
            if (p_ >= end_ || *p_ != *lit) {
                throw std::runtime_error("keng JSON: invalid literal");
            }
            ++p_;
            ++lit;
        }
    }

    std::string parse_str() {
        if (peek() != '"') throw std::runtime_error("keng JSON: expected '\"'");
        ++p_;
        std::string out;
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return out;
            if (c == '\\') {
                if (p_ >= end_) throw std::runtime_error("keng JSON: truncated escape");
                char e = *p_++;
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(e);    break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("keng JSON: unterminated string");
    }

    JsonVal parse_num() {
        const char * start = p_;
        if (*p_ == '-') ++p_;
        bool is_float = false;
        while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        std::string tok(start, static_cast<size_t>(p_ - start));
        JsonVal v;
        v.type = JsonVal::J_NUM;
        errno = 0;
        char * end_d = nullptr;
        v.num = std::strtod(tok.c_str(), &end_d);
        if (errno == ERANGE || end_d != tok.c_str() + tok.size() || !std::isfinite(v.num)) {
            throw std::runtime_error("keng JSON: numeric overflow or invalid float");
        }
        if (!is_float) {
            errno = 0;
            char * end_i = nullptr;
            v.i64 = std::strtoll(tok.c_str(), &end_i, 10);
            if (errno == ERANGE || end_i != tok.c_str() + tok.size()) {
                throw std::runtime_error("keng JSON: integer overflow");
            }
            v.is_int = true;
        }
        return v;
    }

    JsonVal parse_arr(int depth) {
        ++p_; // '['
        JsonVal v;
        v.type = JsonVal::J_ARR;
        skip_ws();
        if (peek() == ']') { ++p_; return v; }
        while (true) {
            v.arr.push_back(parse_val(depth));
            skip_ws();
            char c = peek();
            if (c == ']') { ++p_; return v; }
            if (c != ',') throw std::runtime_error("keng JSON: expected ',' or ']'");
            ++p_;
        }
    }

    JsonVal parse_obj(int depth) {
        ++p_; // '{'
        JsonVal v;
        v.type = JsonVal::J_OBJ;
        skip_ws();
        if (peek() == '}') { ++p_; return v; }
        while (true) {
            skip_ws();
            std::string k = parse_str();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("keng JSON: expected ':'");
            ++p_;
            v.obj.emplace(std::move(k), parse_val(depth));
            skip_ws();
            char c = peek();
            if (c == '}') { ++p_; return v; }
            if (c != ',') throw std::runtime_error("keng JSON: expected ',' or '}'");
            ++p_;
        }
    }
};

// ----------------------------------------------------------------------------
// 4. Read-Only Host-RAM Mmap Container (0 MiB GPU VRAM)
// ----------------------------------------------------------------------------

class KengMmapFile {
public:
    KengMmapFile() = default;
    ~KengMmapFile() { close_mapping(); }

    KengMmapFile(const KengMmapFile &) = delete;
    KengMmapFile & operator=(const KengMmapFile &) = delete;

    void open_file(const std::string & path) {
        close_mapping();
#if KYANITE_ENGRAM_HAS_POSIX_MMAP
        int open_flags = O_RDONLY;
#ifdef O_NOFOLLOW
        open_flags |= O_NOFOLLOW;
#endif
        const int fd = ::open(path.c_str(), open_flags);
        if (fd < 0) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: cannot open " + path);
        }
        struct stat st{};
        constexpr uint64_t KENG_MAX_FILE_BYTES = (64ULL << 30);
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            static_cast<uint64_t>(st.st_size) > KENG_MAX_FILE_BYTES) {
            ::close(fd);
            throw std::runtime_error("KYANITE_ENGRAM_PATH: invalid file type or size for " + path);
        }
        const size_t fsize = static_cast<size_t>(st.st_size);
        void * ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: mmap failed for " + path);
        }
        mapped_ptr_  = static_cast<const uint8_t *>(ptr);
        mapped_size_ = fsize;
        is_mmap_     = true;
#elif KYANITE_ENGRAM_HAS_WIN32_MMAP
        if (path.empty()) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: empty path");
        }
        auto to_wide = [](const std::string & s, UINT cp, DWORD flags) -> std::wstring {
            const int n = ::MultiByteToWideChar(cp, flags, s.c_str(), -1, nullptr, 0);
            if (n <= 1) {
                return {};
            }
            std::wstring w(static_cast<size_t>(n), L'\0');
            const int written = ::MultiByteToWideChar(cp, flags, s.c_str(), -1, w.data(), n);
            if (written <= 1 || written > n) {
                return {};
            }
            w.resize(static_cast<size_t>(written - 1));
            return w;
        };
        std::wstring wpath = to_wide(path, CP_UTF8, MB_ERR_INVALID_CHARS);
        if (wpath.empty()) {
            wpath = to_wide(path, CP_ACP, 0);
        }
        if (wpath.empty()) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: invalid path encoding for " + path);
        }
        HANDLE fh = ::CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
            nullptr);
        if (fh == INVALID_HANDLE_VALUE) {
            const DWORD err = ::GetLastError();
            throw std::runtime_error(
                "KYANITE_ENGRAM_PATH: CreateFileW failed for " + path +
                " (Win32 error " + std::to_string(err) + ")");
        }
        LARGE_INTEGER fsz{};
        if (!::GetFileSizeEx(fh, &fsz)) {
            const DWORD err = ::GetLastError();
            ::CloseHandle(fh);
            throw std::runtime_error(
                "KYANITE_ENGRAM_PATH: GetFileSizeEx failed for " + path +
                " (Win32 error " + std::to_string(err) + ")");
        }
        if (fsz.QuadPart <= 0) {
            ::CloseHandle(fh);
            throw std::runtime_error("KYANITE_ENGRAM_PATH: empty file " + path);
        }
        if (static_cast<uint64_t>(fsz.QuadPart) > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            ::CloseHandle(fh);
            throw std::runtime_error("KYANITE_ENGRAM_PATH: file too large to map for " + path);
        }
        const size_t fsize = static_cast<size_t>(fsz.QuadPart);
        HANDLE mh = ::CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mh == nullptr) {
            const DWORD err = ::GetLastError();
            ::CloseHandle(fh);
            throw std::runtime_error(
                "KYANITE_ENGRAM_PATH: CreateFileMappingW failed for " + path +
                " (Win32 error " + std::to_string(err) + ")");
        }
        void * ptr = ::MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (ptr == nullptr) {
            const DWORD err = ::GetLastError();
            ::CloseHandle(mh);
            ::CloseHandle(fh);
            throw std::runtime_error(
                "KYANITE_ENGRAM_PATH: MapViewOfFile failed for " + path +
                " (Win32 error " + std::to_string(err) + ")");
        }
        win_file_handle_ = fh;
        win_map_handle_  = mh;
        mapped_ptr_      = static_cast<const uint8_t *>(ptr);
        mapped_size_     = fsize;
        is_mmap_         = true;
#else
        owned_buf_ = kyanite::io::read_regular_file_bounded(
            path, static_cast<uint64_t>(KENG_MAX_FILE_BYTES), "KYANITE_ENGRAM_PATH", 1u);
        mapped_ptr_  = owned_buf_.data();
        mapped_size_ = owned_buf_.size();
        is_mmap_     = false;
#endif
    }

    const uint8_t * data() const { return mapped_ptr_; }
    size_t          size() const { return mapped_size_; }

private:
    void close_mapping() {
#if KYANITE_ENGRAM_HAS_POSIX_MMAP
        if (is_mmap_ && mapped_ptr_ != nullptr) {
            ::munmap(const_cast<uint8_t *>(mapped_ptr_), mapped_size_);
        }
#elif KYANITE_ENGRAM_HAS_WIN32_MMAP
        if (is_mmap_ && mapped_ptr_ != nullptr) {
            ::UnmapViewOfFile(mapped_ptr_);
        }
        if (win_map_handle_ != nullptr) {
            ::CloseHandle(win_map_handle_);
            win_map_handle_ = nullptr;
        }
        if (win_file_handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(win_file_handle_);
            win_file_handle_ = INVALID_HANDLE_VALUE;
        }
#endif
        mapped_ptr_  = nullptr;
        mapped_size_ = 0;
        is_mmap_     = false;
        owned_buf_.clear();
    }

#if KYANITE_ENGRAM_HAS_WIN32_MMAP
    HANDLE               win_file_handle_ = INVALID_HANDLE_VALUE;
    HANDLE               win_map_handle_  = nullptr;
#endif
    const uint8_t *      mapped_ptr_  = nullptr;
    size_t               mapped_size_ = 0;
    bool                 is_mmap_     = false;
    std::vector<uint8_t> owned_buf_;
};

// ----------------------------------------------------------------------------
// 5. Thread-Safe Per-Sequence Token History (Prefill + Autoregressive Decode)
// ----------------------------------------------------------------------------

class TokenHistoryCache {
public:
    void reset_all() {
        std::lock_guard<std::mutex> lk(mu_);
        seqs_.clear();
    }

    void reset_seq(int32_t seq_id) {
        std::lock_guard<std::mutex> lk(mu_);
        seqs_.erase(seq_id);
    }

    void clear_all() {
        reset_all();
    }

    void clear_seq(int32_t seq_id) {
        reset_seq(seq_id);
    }

    // Record current token at (seq_id, pos) and fetch `n_prev` lagged tokens [pos-1, ..., pos-n_prev].
    void record_and_get_prev(
        int32_t seq_id,
        int32_t pos,
        int32_t tok_or_dead,
        int     n_prev,
        int32_t * prev_out
    ) {
        std::lock_guard<std::mutex> lk(mu_);
        auto & hist = seqs_[seq_id];
        if (pos == 0) {
            hist.clear();
        } else if (pos > 0 && static_cast<size_t>(pos) < hist.size()) {
            // Purge stale suffix tokens from prior LCP-prefix reuse, KV eviction, or LoopMax rollback.
            hist.resize(static_cast<size_t>(pos));
        }
        if (pos >= 0) {
            if (static_cast<size_t>(pos) >= hist.size()) {
                hist.resize(static_cast<size_t>(pos) + 1, DSV41_ENGRAM_DEAD);
            }
            hist[static_cast<size_t>(pos)] = tok_or_dead;
        }
        for (int s = 1; s <= n_prev; ++s) {
            const int64_t p = (int64_t) pos - (int64_t) s;
            if (p >= 0 && static_cast<size_t>(p) < hist.size()) {
                prev_out[s - 1] = hist[static_cast<size_t>(p)];
            } else {
                prev_out[s - 1] = DSV41_ENGRAM_DEAD;
            }
        }
    }

private:
    std::mutex                                  mu_;
    std::unordered_map<int32_t, std::vector<int32_t>> seqs_;
};

// ----------------------------------------------------------------------------
// 6. Pass-Cached Per-Batch `(keys, value)` Projections (1 Lookup per Token!)
// ----------------------------------------------------------------------------

struct LayerKVCache {
    int32_t            layer_id = -1;
    std::vector<float> keys;  // [hc, n_tokens, H]  -> GGML contiguous [H, n_tokens, hc]!
    std::vector<float> value; // [n_tokens, H]      -> GGML contiguous [H, n_tokens]!
};

// MO-07 (arxiv:2612.38926): O(1) flat epoch-stamped membership/dedup indexer.
// Avoids per-token memset, hash-sets, and sorting across batched .keng lookups.
struct EpochDedupIndexer {
    static constexpr int64_t MAX_FLAT_ROWS = (1LL << 25); // 33.5M rows max (256 MiB host cap)

    std::vector<uint32_t> epoch_stamp;   // [total_rows], monotonic epoch tag per row
    std::vector<uint32_t> unique_slot;   // [total_rows], dense slot when epoch_stamp[r] == cur_epoch
    std::vector<int32_t>  unique_rows;   // [n_unique], unique table row IDs in first-seen order
    std::vector<uint32_t> scatter_idx;   // [n_lookups], dense index into unique_rows
    std::vector<float>    unique_buf;    // [n_unique * head_dim], dequantized unique rows
    uint32_t              cur_epoch           = 0;
    uint64_t              epoch_wraps         = 0;
    uint64_t              last_total_lookups  = 0;
    uint64_t              last_unique_lookups = 0;

    bool index_batch(const int32_t * ids, size_t n_lookups, int64_t total_rows) {
        if (!ids || total_rows <= 0 || total_rows > MAX_FLAT_ROWS) {
            return false;
        }
        const size_t n_rows = static_cast<size_t>(total_rows);
        if (epoch_stamp.size() != n_rows) {
            epoch_stamp.assign(n_rows, 0u);
            unique_slot.resize(n_rows);
            cur_epoch = 0u;
        }
        ++cur_epoch;
        if (cur_epoch == 0u) {
            // Wrap reset once every 2^32 - 1 batches so stale stamps can never alias.
            std::fill(epoch_stamp.begin(), epoch_stamp.end(), 0u);
            cur_epoch = 1u;
            ++epoch_wraps;
        }

        unique_rows.clear();
        const size_t max_u = std::min(n_lookups, n_rows);
        if (unique_rows.capacity() < max_u) {
            unique_rows.reserve(max_u);
        }
        scatter_idx.resize(n_lookups);

        uint32_t * __restrict stamps = epoch_stamp.data();
        uint32_t * __restrict slots  = unique_slot.data();
        uint32_t * __restrict sc     = scatter_idx.data();
        const uint32_t ep            = cur_epoch;
        const uint32_t n_rows_u32    = static_cast<uint32_t>(total_rows);

        for (size_t i = 0; i < n_lookups; ++i) {
            const int32_t r = ids[i];
            const uint32_t ur = static_cast<uint32_t>(r);
            if (r < 0 || ur >= n_rows_u32) {
                return false;
            }
            if (stamps[ur] != ep) {
                stamps[ur] = ep;
                const uint32_t u = static_cast<uint32_t>(unique_rows.size());
                slots[ur] = u;
                unique_rows.push_back(r);
                sc[i] = u;
            } else {
                sc[i] = slots[ur];
            }
        }
        last_total_lookups  = static_cast<uint64_t>(n_lookups);
        last_unique_lookups = static_cast<uint64_t>(unique_rows.size());
        return true;
    }
};

namespace detail {

struct alignas(32) ActBlockQ8_0 {
    float  d;
    int8_t qs[32];
};

struct BatchLayerTile {
    size_t  m;
    int64_t t_begin;
    int64_t t_end;
};

} // namespace detail

struct PassKVCache {
    int64_t                           n_tokens = 0;
    std::vector<int32_t>              hash_ids;   // [n_tokens, n_heads]
    std::vector<uint8_t>              is_dead;    // [n_tokens] (1 if dead, 0 if active)
    std::vector<float>                shared_emb; // [n_tokens, embed_dim] scratch
    std::vector<float>                mid_buf;    // [ple_rank] scratch
    std::vector<float>                all_mid_buf;
    std::vector<detail::ActBlockQ8_0> all_mid_q8_buf;
    std::vector<detail::BatchLayerTile> tiles_buf;
    std::vector<LayerKVCache>         layers;     // indexed by hooked layer slot `m`
    EpochDedupIndexer                 dedup;      // MO-07 persistent O(1) epoch-stamped dedup state
};

// ----------------------------------------------------------------------------
// 7. Layer View & Core EngramV2Runtime (`qwen4_ple Q8_0`)
// ----------------------------------------------------------------------------

struct EngramLayerView {
    int32_t            layer_id      = -1;
    KengDenseDtype     dense_dtype   = KengDenseDtype::F32;
    const void *       down_proj_ptr = nullptr; // [ple_rank, embed_dim] F32 / F16 / Q8_0
    const void *       up_kv_ptr     = nullptr; // [(hc + 1) * H, ple_rank] F32 / F16 / Q8_0
    const float *      egate         = nullptr; // [hc, H] F32
    const float *      alpha_engram  = nullptr; // [hc] F32
    std::vector<float> tanh_alpha;              // [hc] precomputed tanh(alpha_engram[p])
};

namespace detail {

inline float dot_f32_f32(const float * __restrict a, const float * __restrict b, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline float dot_f16_f32(const uint16_t * __restrict a, const float * __restrict b, int n, const float * __restrict lut) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += lut[a[i + 0]] * b[i + 0];
        s1 += lut[a[i + 1]] * b[i + 1];
        s2 += lut[a[i + 2]] * b[i + 2];
        s3 += lut[a[i + 3]] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        s += lut[a[i]] * b[i];
    }
    return s;
}

inline void matvec_4row_f32_scalar(
    const float * __restrict W, // [M, K]
    const float * __restrict x, // [K]
    float * __restrict       y, // [M]
    int                      M,
    int                      K
) {
    int r = 0;
    for (; r + 3 < M; r += 4) {
        const float * w0 = W + (size_t) (r + 0) * (size_t) K;
        const float * w1 = W + (size_t) (r + 1) * (size_t) K;
        const float * w2 = W + (size_t) (r + 2) * (size_t) K;
        const float * w3 = W + (size_t) (r + 3) * (size_t) K;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int j = 0; j < K; ++j) {
            const float xj = x[j];
            s0 += w0[j] * xj;
            s1 += w1[j] * xj;
            s2 += w2[j] * xj;
            s3 += w3[j] * xj;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        y[r] = dot_f32_f32(W + (size_t) r * (size_t) K, x, K);
    }
}

inline void matvec_4row_f16_scalar(
    const uint16_t * __restrict W, // [M, K]
    const float * __restrict    x, // [K]
    float * __restrict          y, // [M]
    int                         M,
    int                         K,
    const float * __restrict    lut
) {
    int r = 0;
    for (; r + 3 < M; r += 4) {
        const uint16_t * w0 = W + (size_t) (r + 0) * (size_t) K;
        const uint16_t * w1 = W + (size_t) (r + 1) * (size_t) K;
        const uint16_t * w2 = W + (size_t) (r + 2) * (size_t) K;
        const uint16_t * w3 = W + (size_t) (r + 3) * (size_t) K;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int j = 0; j < K; ++j) {
            const float xj = x[j];
            s0 += lut[w0[j]] * xj;
            s1 += lut[w1[j]] * xj;
            s2 += lut[w2[j]] * xj;
            s3 += lut[w3[j]] * xj;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        y[r] = dot_f16_f32(W + (size_t) r * (size_t) K, x, K, lut);
    }
}

#if KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH

__attribute__((target("avx2,fma")))
inline float hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
inline void matvec_4row_f32_avx2(
    const float * __restrict W, // [M, K]
    const float * __restrict x, // [K]
    float * __restrict       y, // [M]
    int                      M,
    int                      K
) {
    int r = 0;
    for (; r + 3 < M; r += 4) {
        const float * w0 = W + (size_t) (r + 0) * (size_t) K;
        const float * w1 = W + (size_t) (r + 1) * (size_t) K;
        const float * w2 = W + (size_t) (r + 2) * (size_t) K;
        const float * w3 = W + (size_t) (r + 3) * (size_t) K;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 7 < K; j += 8) {
            const __m256 vx = _mm256_loadu_ps(x + j);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j), vx, a3);
        }
        float s0 = hsum256_ps(a0);
        float s1 = hsum256_ps(a1);
        float s2 = hsum256_ps(a2);
        float s3 = hsum256_ps(a3);
        for (; j < K; ++j) {
            const float xj = x[j];
            s0 += w0[j] * xj;
            s1 += w1[j] * xj;
            s2 += w2[j] * xj;
            s3 += w3[j] * xj;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const float * w0 = W + (size_t) r * (size_t) K;
        __m256 a0 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 7 < K; j += 8) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), _mm256_loadu_ps(x + j), a0);
        }
        float s0 = hsum256_ps(a0);
        for (; j < K; ++j) {
            s0 += w0[j] * x[j];
        }
        y[r] = s0;
    }
}

__attribute__((target("avx2,fma,f16c")))
inline void matvec_4row_f16_avx2_f16c(
    const uint16_t * __restrict W, // [M, K]
    const float * __restrict    x, // [K]
    float * __restrict          y, // [M]
    int                         M,
    int                         K,
    const float * __restrict    lut
) {
    int r = 0;
    for (; r + 3 < M; r += 4) {
        const uint16_t * w0 = W + (size_t) (r + 0) * (size_t) K;
        const uint16_t * w1 = W + (size_t) (r + 1) * (size_t) K;
        const uint16_t * w2 = W + (size_t) (r + 2) * (size_t) K;
        const uint16_t * w3 = W + (size_t) (r + 3) * (size_t) K;
        if (r + 7 < M) {
            _mm_prefetch(reinterpret_cast<const char *>(w0 + 4 * K), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(w1 + 4 * K), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(w2 + 4 * K), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(w3 + 4 * K), _MM_HINT_T0);
        }
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 15 < K; j += 16) {
            const __m256 vx0 = _mm256_loadu_ps(x + j);
            const __m256 vx1 = _mm256_loadu_ps(x + j + 8);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w0 + j))),     vx0, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w1 + j))),     vx0, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w2 + j))),     vx0, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w3 + j))),     vx0, a3);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w0 + j + 8))), vx1, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w1 + j + 8))), vx1, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w2 + j + 8))), vx1, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w3 + j + 8))), vx1, a3);
        }
        for (; j + 7 < K; j += 8) {
            const __m256 vx = _mm256_loadu_ps(x + j);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w0 + j))), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w1 + j))), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w2 + j))), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w3 + j))), vx, a3);
        }
        float s0 = hsum256_ps(a0);
        float s1 = hsum256_ps(a1);
        float s2 = hsum256_ps(a2);
        float s3 = hsum256_ps(a3);
        for (; j < K; ++j) {
            const float xj = x[j];
            s0 += lut[w0[j]] * xj;
            s1 += lut[w1[j]] * xj;
            s2 += lut[w2[j]] * xj;
            s3 += lut[w3[j]] * xj;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const uint16_t * w0 = W + (size_t) r * (size_t) K;
        __m256 a0 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 7 < K; j += 8) {
            a0 = _mm256_fmadd_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w0 + j))),
                _mm256_loadu_ps(x + j),
                a0);
        }
        float s0 = hsum256_ps(a0);
        for (; j < K; ++j) {
            s0 += lut[w0[j]] * x[j];
        }
        y[r] = s0;
    }
}

inline bool cpu_has_avx2_fma() {
    static const bool ok = (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
    return ok;
}

inline bool cpu_has_avx2_fma_f16c() {
    static const bool ok = cpu_has_avx2_fma() && (__builtin_cpu_supports("f16c") != 0);
    return ok;
}

#endif // KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH

#if KYANITE_ENGRAM_HAS_ARM_NEON && defined(__aarch64__)

inline void matvec_4row_f32_neon(
    const float * __restrict W,
    const float * __restrict x,
    float * __restrict       y,
    int                      M,
    int                      K
) {
    int r = 0;
    for (; r + 3 < M; r += 4) {
        const float * w0 = W + (size_t) (r + 0) * (size_t) K;
        const float * w1 = W + (size_t) (r + 1) * (size_t) K;
        const float * w2 = W + (size_t) (r + 2) * (size_t) K;
        const float * w3 = W + (size_t) (r + 3) * (size_t) K;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 7 < K; j += 8) {
            const float32x4_t vx0 = vld1q_f32(x + j);
            const float32x4_t vx1 = vld1q_f32(x + j + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), vx0);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), vx0);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), vx0);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), vx0);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j + 4), vx1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j + 4), vx1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j + 4), vx1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j + 4), vx1);
        }
        for (; j + 3 < K; j += 4) {
            const float32x4_t vx = vld1q_f32(x + j);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), vx);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), vx);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), vx);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), vx);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        for (; j < K; ++j) {
            const float xj = x[j];
            s0 += w0[j] * xj;
            s1 += w1[j] * xj;
            s2 += w2[j] * xj;
            s3 += w3[j] * xj;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const float * w0 = W + (size_t) r * (size_t) K;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 3 < K; j += 4) {
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), vld1q_f32(x + j));
        }
        float s0 = vaddvq_f32(a0);
        for (; j < K; ++j) {
            s0 += w0[j] * x[j];
        }
        y[r] = s0;
    }
}

#if defined(__ARM_FP16_FORMAT_IEEE)
inline void matvec_4row_f16_neon(
    const uint16_t * __restrict W,
    const float * __restrict    x,
    float * __restrict          y,
    int                         M,
    int                         K,
    const float * __restrict    lut
) {
    int r = 0;
    for (; r + 3 < M; r += 4) {
        const uint16_t * w0 = W + (size_t) (r + 0) * (size_t) K;
        const uint16_t * w1 = W + (size_t) (r + 1) * (size_t) K;
        const uint16_t * w2 = W + (size_t) (r + 2) * (size_t) K;
        const uint16_t * w3 = W + (size_t) (r + 3) * (size_t) K;
        if (r + 7 < M) {
            __builtin_prefetch(w0 + 4 * K, 0, 1);
            __builtin_prefetch(w1 + 4 * K, 0, 1);
            __builtin_prefetch(w2 + 4 * K, 0, 1);
            __builtin_prefetch(w3 + 4 * K, 0, 1);
        }
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 7 < K; j += 8) {
            const float32x4_t vx0 = vld1q_f32(x + j);
            const float32x4_t vx1 = vld1q_f32(x + j + 4);
            const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(w0 + j));
            const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(w1 + j));
            const float16x8_t h2 = vreinterpretq_f16_u16(vld1q_u16(w2 + j));
            const float16x8_t h3 = vreinterpretq_f16_u16(vld1q_u16(w3 + j));
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)), vx0);
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_low_f16(h1)), vx0);
            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h2)), vx0);
            a3 = vfmaq_f32(a3, vcvt_f32_f16(vget_low_f16(h3)), vx0);
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_high_f16(h0)), vx1);
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h1)), vx1);
            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_high_f16(h2)), vx1);
            a3 = vfmaq_f32(a3, vcvt_f32_f16(vget_high_f16(h3)), vx1);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        for (; j < K; ++j) {
            const float xj = x[j];
            s0 += lut[w0[j]] * xj;
            s1 += lut[w1[j]] * xj;
            s2 += lut[w2[j]] * xj;
            s3 += lut[w3[j]] * xj;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const uint16_t * w0 = W + (size_t) r * (size_t) K;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 7 < K; j += 8) {
            const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(w0 + j));
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)), vld1q_f32(x + j));
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_high_f16(h0)), vld1q_f32(x + j + 4));
        }
        float s0 = vaddvq_f32(a0);
        for (; j < K; ++j) {
            s0 += lut[w0[j]] * x[j];
        }
        y[r] = s0;
    }
}
#endif // __ARM_FP16_FORMAT_IEEE

#endif // KYANITE_ENGRAM_HAS_ARM_NEON && defined(__aarch64__)

inline void matvec_4row_f32(const float * W, const float * x, float * y, int M, int K) {
#if KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH
    if (cpu_has_avx2_fma()) {
        matvec_4row_f32_avx2(W, x, y, M, K);
        return;
    }
#elif KYANITE_ENGRAM_HAS_ARM_NEON && defined(__aarch64__)
    matvec_4row_f32_neon(W, x, y, M, K);
    return;
#endif
    matvec_4row_f32_scalar(W, x, y, M, K);
}

inline void matvec_4row_f16(const uint16_t * W, const float * x, float * y, int M, int K, const float * lut) {
#if KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH
    if (cpu_has_avx2_fma_f16c()) {
        matvec_4row_f16_avx2_f16c(W, x, y, M, K, lut);
        return;
    }
#elif KYANITE_ENGRAM_HAS_ARM_NEON && defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    matvec_4row_f16_neon(W, x, y, M, K, lut);
    return;
#endif
    matvec_4row_f16_scalar(W, x, y, M, K, lut);
}

inline void quantize_act_q8_0(const float * __restrict x, ActBlockQ8_0 * __restrict out, int n_blocks) {
    for (int b = 0; b < n_blocks; ++b) {
        const float * xb = x + (size_t) b * 32u;
#if KYANITE_ENGRAM_HAS_ARM_NEON && defined(__aarch64__)
        float32x4_t vm0 = vabsq_f32(vld1q_f32(xb + 0));
        float32x4_t vm1 = vabsq_f32(vld1q_f32(xb + 4));
        for (int j = 8; j < 32; j += 8) {
            vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(xb + j)));
            vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(xb + j + 4)));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
        const float d    = (amax > 1e-8f * 127.0f) ? (amax / 127.0f) : 1e-8f;
        const float inv  = 1.0f / d;
        out[b].d = d;
        const int32x4_t v_lo = vdupq_n_s32(-127);
        const int32x4_t v_hi = vdupq_n_s32(127);
        for (int j = 0; j < 32; j += 8) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j), inv));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j + 4), inv));
            q0 = vminq_s32(vmaxq_s32(q0, v_lo), v_hi);
            q1 = vminq_s32(vmaxq_s32(q1, v_lo), v_hi);
            const int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            vst1_s8(out[b].qs + j, vqmovn_s16(q16));
        }
#else
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float a = std::fabs(xb[j]);
            if (a > amax) amax = a;
        }
        const float d   = (amax > 1e-8f * 127.0f) ? (amax / 127.0f) : 1e-8f;
        const float inv = 1.0f / d;
        out[b].d = d;
        for (int j = 0; j < 32; ++j) {
            int q = (int) std::lrintf(xb[j] * inv);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            out[b].qs[j] = (int8_t) q;
        }
#endif
    }
}

inline void matvec_4row_q8_0_scalar(
    const KengBlockQ8_0 * __restrict W, // [M, n_blocks]
    const ActBlockQ8_0 * __restrict  x, // [n_blocks]
    float * __restrict               y, // [M]
    int                              M,
    int                              n_blocks,
    const float * __restrict         lut
) {
    for (int r = 0; r < M; ++r) {
        const KengBlockQ8_0 * wr = W + (size_t) r * (size_t) n_blocks;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            int32_t isum = 0;
            for (int j = 0; j < 32; ++j) {
                isum += (int32_t) wr[b].qs[j] * (int32_t) x[b].qs[j];
            }
            sum += (lut[wr[b].d] * x[b].d) * (float) isum;
        }
        y[r] = sum;
    }
}

#if KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH

__attribute__((target("avx2,fma")))
inline void matvec_4row_q8_0_avx2(
    const KengBlockQ8_0 * __restrict W, // [M, n_blocks]
    const ActBlockQ8_0 * __restrict  x, // [n_blocks]
    float * __restrict               y, // [M]
    int                              M,
    int                              n_blocks,
    const float * __restrict         lut
) {
    const __m256i ones16 = _mm256_set1_epi16(1);

    // Hot path for ple_rank == 128 (n_blocks == 4): hoist x[0..3] into YMM registers outside row loop
    if (n_blocks == 4) {
        const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[0].qs));
        const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[1].qs));
        const __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[2].qs));
        const __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[3].qs));
        const float   dx0 = x[0].d;
        const float   dx1 = x[1].d;
        const float   dx2 = x[2].d;
        const float   dx3 = x[3].d;

#define KYANITE_ACC4_ROW(WP, ACC) do { \
            const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>((WP)[0].qs)); \
            const __m256i p0  = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx0, vw0)), ones16); \
            (ACC) = _mm256_mul_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(lut[(WP)[0].d] * dx0)); \
            const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>((WP)[1].qs)); \
            const __m256i p1  = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx1, vw1)), ones16); \
            (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(lut[(WP)[1].d] * dx1), (ACC)); \
            const __m256i vw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>((WP)[2].qs)); \
            const __m256i p2  = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(vx2, vw2)), ones16); \
            (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(lut[(WP)[2].d] * dx2), (ACC)); \
            const __m256i vw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>((WP)[3].qs)); \
            const __m256i p3  = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(vx3, vw3)), ones16); \
            (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(lut[(WP)[3].d] * dx3), (ACC)); \
        } while (0)

        int r = 0;
        for (; r + 3 < M; r += 4) {
            const KengBlockQ8_0 * w0 = W + (size_t) (r + 0) * 4u;
            const KengBlockQ8_0 * w1 = W + (size_t) (r + 1) * 4u;
            const KengBlockQ8_0 * w2 = W + (size_t) (r + 2) * 4u;
            const KengBlockQ8_0 * w3 = W + (size_t) (r + 3) * 4u;
            if (r + 7 < M) {
                _mm_prefetch(reinterpret_cast<const char *>(w0 + 16), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w2 + 16), _MM_HINT_T0);
            }
            __m256 a0, a1, a2, a3;
            KYANITE_ACC4_ROW(w0, a0);
            KYANITE_ACC4_ROW(w1, a1);
            KYANITE_ACC4_ROW(w2, a2);
            KYANITE_ACC4_ROW(w3, a3);
            y[r + 0] = hsum256_ps(a0);
            y[r + 1] = hsum256_ps(a1);
            y[r + 2] = hsum256_ps(a2);
            y[r + 3] = hsum256_ps(a3);
        }
        for (; r < M; ++r) {
            __m256 a0;
            KYANITE_ACC4_ROW(W + (size_t) r * 4u, a0);
            y[r] = hsum256_ps(a0);
        }
#undef KYANITE_ACC4_ROW
        return;
    }

    int r = 0;
    for (; r + 3 < M; r += 4) {
        const KengBlockQ8_0 * w0 = W + (size_t) (r + 0) * (size_t) n_blocks;
        const KengBlockQ8_0 * w1 = W + (size_t) (r + 1) * (size_t) n_blocks;
        const KengBlockQ8_0 * w2 = W + (size_t) (r + 2) * (size_t) n_blocks;
        const KengBlockQ8_0 * w3 = W + (size_t) (r + 3) * (size_t) n_blocks;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[b].qs));
            const float   dx = x[b].d;

#define KYANITE_ACC_Q8_BLK(WB, ACC) do { \
                const __m256i vw  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>((WB).qs)); \
                const __m256i aw  = _mm256_sign_epi8(vw, vw); \
                const __m256i sx  = _mm256_sign_epi8(vx, vw); \
                const __m256i p16 = _mm256_maddubs_epi16(aw, sx); \
                const __m256i p32 = _mm256_madd_epi16(p16, ones16); \
                (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(lut[(WB).d] * dx), (ACC)); \
            } while (0)

            KYANITE_ACC_Q8_BLK(w0[b], a0);
            KYANITE_ACC_Q8_BLK(w1[b], a1);
            KYANITE_ACC_Q8_BLK(w2[b], a2);
            KYANITE_ACC_Q8_BLK(w3[b], a3);
#undef KYANITE_ACC_Q8_BLK
        }
        y[r + 0] = hsum256_ps(a0);
        y[r + 1] = hsum256_ps(a1);
        y[r + 2] = hsum256_ps(a2);
        y[r + 3] = hsum256_ps(a3);
    }
    for (; r < M; ++r) {
        const KengBlockQ8_0 * w0 = W + (size_t) r * (size_t) n_blocks;
        __m256 a0 = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[b].qs));
            const __m256i vw  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w0[b].qs));
            const __m256i aw  = _mm256_sign_epi8(vw, vw);
            const __m256i sx  = _mm256_sign_epi8(vx, vw);
            const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
            const __m256i p32 = _mm256_madd_epi16(p16, ones16);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(lut[w0[b].d] * x[b].d), a0);
        }
        y[r] = hsum256_ps(a0);
    }
}

#endif // KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH

#if KYANITE_ENGRAM_HAS_ARM_NEON && defined(__aarch64__)

inline int32_t dot_q8_0_blk_neon(const int8_t * wq, int8x16_t vx0, int8x16_t vx1) {
    const int8x16_t vw0 = vld1q_s8(wq);
    const int8x16_t vw1 = vld1q_s8(wq + 16);
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), vw0, vx0);
    acc = vdotq_s32(acc, vw1, vx1);
    return vaddvq_s32(acc);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(vw0), vget_low_s8(vx0));
    p0 = vmlal_s8(p0, vget_high_s8(vw0), vget_high_s8(vx0));
    int16x8_t p1 = vmull_s8(vget_low_s8(vw1), vget_low_s8(vx1));
    p1 = vmlal_s8(p1, vget_high_s8(vw1), vget_high_s8(vx1));
    const int32x4_t acc = vpadalq_s16(vpaddlq_s16(p0), p1);
    return vaddvq_s32(acc);
#endif
}

inline void matvec_4row_q8_0_neon(
    const KengBlockQ8_0 * __restrict W,
    const ActBlockQ8_0 * __restrict  x,
    float * __restrict               y,
    int                              M,
    int                              n_blocks,
    const float * __restrict         lut
) {
    if (n_blocks == 4) {
        const int8x16_t x0a = vld1q_s8(x[0].qs);
        const int8x16_t x0b = vld1q_s8(x[0].qs + 16);
        const int8x16_t x1a = vld1q_s8(x[1].qs);
        const int8x16_t x1b = vld1q_s8(x[1].qs + 16);
        const int8x16_t x2a = vld1q_s8(x[2].qs);
        const int8x16_t x2b = vld1q_s8(x[2].qs + 16);
        const int8x16_t x3a = vld1q_s8(x[3].qs);
        const int8x16_t x3b = vld1q_s8(x[3].qs + 16);
        const float dx0 = x[0].d, dx1 = x[1].d, dx2 = x[2].d, dx3 = x[3].d;

        auto row_sum4 = [&](const KengBlockQ8_0 * wp) -> float {
            float s = (lut[wp[0].d] * dx0) * (float) dot_q8_0_blk_neon(wp[0].qs, x0a, x0b);
            s +=      (lut[wp[1].d] * dx1) * (float) dot_q8_0_blk_neon(wp[1].qs, x1a, x1b);
            s +=      (lut[wp[2].d] * dx2) * (float) dot_q8_0_blk_neon(wp[2].qs, x2a, x2b);
            s +=      (lut[wp[3].d] * dx3) * (float) dot_q8_0_blk_neon(wp[3].qs, x3a, x3b);
            return s;
        };

        int r = 0;
        for (; r + 3 < M; r += 4) {
            const KengBlockQ8_0 * w0 = W + (size_t) (r + 0) * 4u;
            const KengBlockQ8_0 * w1 = W + (size_t) (r + 1) * 4u;
            const KengBlockQ8_0 * w2 = W + (size_t) (r + 2) * 4u;
            const KengBlockQ8_0 * w3 = W + (size_t) (r + 3) * 4u;
            if (r + 7 < M) {
                __builtin_prefetch(w0 + 16, 0, 1);
                __builtin_prefetch(w2 + 16, 0, 1);
            }
            y[r + 0] = row_sum4(w0);
            y[r + 1] = row_sum4(w1);
            y[r + 2] = row_sum4(w2);
            y[r + 3] = row_sum4(w3);
        }
        for (; r < M; ++r) {
            y[r] = row_sum4(W + (size_t) r * 4u);
        }
        return;
    }

    int r = 0;
    for (; r + 3 < M; r += 4) {
        const KengBlockQ8_0 * w0 = W + (size_t) (r + 0) * (size_t) n_blocks;
        const KengBlockQ8_0 * w1 = W + (size_t) (r + 1) * (size_t) n_blocks;
        const KengBlockQ8_0 * w2 = W + (size_t) (r + 2) * (size_t) n_blocks;
        const KengBlockQ8_0 * w3 = W + (size_t) (r + 3) * (size_t) n_blocks;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const int8x16_t vx0 = vld1q_s8(x[b].qs);
            const int8x16_t vx1 = vld1q_s8(x[b].qs + 16);
            const float dx = x[b].d;
            s0 += (lut[w0[b].d] * dx) * (float) dot_q8_0_blk_neon(w0[b].qs, vx0, vx1);
            s1 += (lut[w1[b].d] * dx) * (float) dot_q8_0_blk_neon(w1[b].qs, vx0, vx1);
            s2 += (lut[w2[b].d] * dx) * (float) dot_q8_0_blk_neon(w2[b].qs, vx0, vx1);
            s3 += (lut[w3[b].d] * dx) * (float) dot_q8_0_blk_neon(w3[b].qs, vx0, vx1);
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const KengBlockQ8_0 * w0 = W + (size_t) r * (size_t) n_blocks;
        float s0 = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const int8x16_t vx0 = vld1q_s8(x[b].qs);
            const int8x16_t vx1 = vld1q_s8(x[b].qs + 16);
            s0 += (lut[w0[b].d] * x[b].d) * (float) dot_q8_0_blk_neon(w0[b].qs, vx0, vx1);
        }
        y[r] = s0;
    }
}

#endif // KYANITE_ENGRAM_HAS_ARM_NEON && defined(__aarch64__)

inline void matvec_4row_q8_0(
    const KengBlockQ8_0 * W,
    const ActBlockQ8_0 *  x,
    float *               y,
    int                   M,
    int                   n_blocks,
    const float *         lut
) {
#if KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH
    if (cpu_has_avx2_fma()) {
        matvec_4row_q8_0_avx2(W, x, y, M, n_blocks, lut);
        return;
    }
#elif KYANITE_ENGRAM_HAS_ARM_NEON && defined(__aarch64__)
    matvec_4row_q8_0_neon(W, x, y, M, n_blocks, lut);
    return;
#endif
    matvec_4row_q8_0_scalar(W, x, y, M, n_blocks, lut);
}

// Persistent low-latency worker pool (zero heap alloc per dispatch, spin-wait for sub-10us wakeup)
class KengWorkerPool {
public:
    explicit KengWorkerPool(int n_threads) {
        const int n_workers = std::max(0, n_threads - 1);
        workers_.reserve((size_t) n_workers);
        for (int w = 0; w < n_workers; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w + 1); });
        }
    }

    ~KengWorkerPool() {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_start_.notify_all();
        for (auto & t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    template <typename Fn>
    void parallel_for(size_t count, const Fn & fn) {
        if (count <= 1 || workers_.empty()) {
            for (size_t i = 0; i < count; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        const int n_total = (int) workers_.size() + 1;
        const int active  = std::min((int) count, n_total);
        auto thunk = [](void * ctx, int tid, size_t cnt, int act) {
            const Fn & f = *static_cast<const Fn *>(ctx);
            for (size_t i = (size_t) tid; i < cnt; i += (size_t) act) {
                f(i);
            }
        };
        task_ctx_       = const_cast<Fn *>(&fn);
        task_thunk_     = thunk;
        task_count_     = count;
        active_total_   = active;
        active_workers_ = active - 1;
        done_count_.store(0, std::memory_order_relaxed);
        // Dekker pair with worker_loop: seq_cst on the gen_ publish and the sleeper check
        // (vs. the worker's sleeper count and gen_ predicate); release/acquire permits the
        // store-load reorder on ARM64 (Apple Silicon) and a missed wakeup.
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_start_.notify_all();
        }
        thunk(task_ctx_, 0, count, active);
        // Wait for every worker, not just the active ones: idle workers are still reading
        // active_workers_ for this generation and fn lives in the caller's scope.
        const int n_workers = (int) workers_.size();
        while (done_count_.load(std::memory_order_acquire) < n_workers) {
#if KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH
            _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
            __asm__ __volatile__("yield" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }
    }

    static KengWorkerPool & global() {
        static KengWorkerPool pool([]() {
            unsigned int hw = std::thread::hardware_concurrency();
            if (hw == 0) hw = 1;
            if (const char * env_t = std::getenv("KYANITE_ENGRAM_THREADS"); env_t && env_t[0] != '\0') {
                errno = 0;
                char * end_t = nullptr;
                const long req = std::strtol(env_t, &end_t, 10);
                if (errno == 0 && end_t != env_t && *end_t == '\0' && req > 0 && req <= 256) {
                    hw = (unsigned int) req;
                }
            }
            return (int) std::min<unsigned int>(hw, 8u);
        }());
        return pool;
    }

private:
    using ThunkFn = void (*)(void *, int, size_t, int);

    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            // Brief spin before sleeping for ultra-low wakeup latency during autoregressive decode
            bool woke = false;
            for (int spin = 0; spin < 2048; ++spin) {
                if (gen_.load(std::memory_order_seq_cst) != my_gen) {
                    woke = true;
                    break;
                }
#if KYANITE_ENGRAM_HAS_X86_AVX2_DISPATCH
                _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
                __asm__ __volatile__("yield" ::: "memory");
#endif
            }
            if (!woke) {
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return gen_.load(std::memory_order_seq_cst) != my_gen || stop_.load(std::memory_order_acquire); });
                lk.unlock();
                sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            my_gen = gen_.load(std::memory_order_seq_cst);
            if (tid <= active_workers_) {
                task_thunk_(task_ctx_, tid, task_count_, active_total_);
            }
            // Idle workers ack too so parallel_for can wait on all workers_.size() before
            // overwriting task_* or letting fn leave scope.
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    std::mutex               call_mu_;
    std::mutex               mu_;
    std::condition_variable  cv_start_;
    std::vector<std::thread> workers_;
    void *                   task_ctx_       = nullptr;
    ThunkFn                  task_thunk_     = nullptr;
    size_t                   task_count_     = 0;
    int                      active_total_   = 1;
    int                      active_workers_ = 0;
    std::atomic<uint64_t>    gen_{0};
    std::atomic<int>         done_count_{0};
    std::atomic<int>         sleeping_workers_{0};
    std::atomic<bool>        stop_{false};
};

} // namespace detail

class EngramV2Runtime {
public:
    std::string path;
    std::string mode;
    int         hidden_size          = 0;
    int         vocab_size           = 0;
    int         canonical_vocab_size = 0;
    int         core_start           = 0;
    int         core_end             = 0;
    int         max_passes           = 1;
    int         ngram_size           = 4;
    int         heads_per_ngram      = 8;
    int         n_heads              = 24;
    int         head_dim             = 64;
    int         embed_dim            = 1536;
    int         ple_rank             = 128;
    int64_t     total_rows           = 0;
    int32_t     engram_pad_id        = 0;
    bool        mask_dead_tokens     = true;
    float       norm_eps             = 1e-5f;
    bool           table_is_q8_0        = true;
    KengDenseDtype dense_dtype          = KengDenseDtype::F32;
    std::string    payload_sha256;

    const int32_t *        canonical_map    = nullptr;
    const uint64_t *       multipliers      = nullptr;
    const uint32_t *       head_vocab_sizes = nullptr;
    const uint32_t *       head_offsets     = nullptr;
    const KengBlockQ8_0 *  table_q8         = nullptr;
    const float *          table_f32        = nullptr;

    std::vector<EngramLayerView>     layers;
    std::unordered_map<int, int>     layer_id_to_slot;
    mutable TokenHistoryCache        history;
    mutable std::atomic<uint64_t>    lookup_count{0};

    static std::shared_ptr<EngramV2Runtime> load_file(const std::string & file_path, bool verify_sha256 = true) {
        auto rt = std::make_shared<EngramV2Runtime>();
        rt->init_from_file(file_path, verify_sha256);
        return rt;
    }

    static std::string getenv_utf8(const char * name) {
#if defined(_WIN32)
        if (!name || name[0] == '\0') {
            return {};
        }
        const int wname_n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, -1, nullptr, 0);
        if (wname_n <= 1) {
            return {};
        }
        std::wstring wname(static_cast<size_t>(wname_n), L'\0');
        const int wname_written = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, -1, wname.data(), wname_n);
        if (wname_written <= 1 || wname_written > wname_n) {
            return {};
        }
        wname.resize(static_cast<size_t>(wname_written - 1));

        const DWORD wlen = ::GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
        if (wlen == 0) {
            return {};
        }
        std::wstring wval(static_cast<size_t>(wlen), L'\0');
        const DWORD written = ::GetEnvironmentVariableW(wname.c_str(), wval.data(), wlen);
        if (written == 0 || written >= wlen) {
            return {};
        }
        wval.resize(static_cast<size_t>(written));

        const int n = ::WideCharToMultiByte(CP_UTF8, 0, wval.c_str(), -1, nullptr, 0, nullptr, nullptr);
        if (n <= 1) {
            return {};
        }
        std::string out(static_cast<size_t>(n), '\0');
        const int out_written = ::WideCharToMultiByte(CP_UTF8, 0, wval.c_str(), -1, out.data(), n, nullptr, nullptr);
        if (out_written <= 1 || out_written > n) {
            return {};
        }
        out.resize(static_cast<size_t>(out_written - 1));
        return out;
#else
        const char * v = std::getenv(name);
        return (v && v[0] != '\0') ? std::string(v) : std::string();
#endif
    }

    static bool parse_verify_sha256_env() {
        const std::string env_v = getenv_utf8("KYANITE_ENGRAM_VERIFY_SHA256");
        if (env_v.empty()) {
            return true; // enabled by default for fail-closed integrity verification
        }
        return kyanite::io::parse_strict_bool01(env_v.c_str(), "KYANITE_ENGRAM_VERIFY_SHA256");
    }

    static std::shared_ptr<EngramV2Runtime> load_from_params(
        const char * explicit_path,
        int64_t      expected_hidden = -1,
        int64_t      expected_vocab  = -1
    ) {
        std::string resolved_path;
        if (explicit_path != nullptr && explicit_path[0] != '\0') {
            resolved_path = explicit_path;
        } else {
            resolved_path = getenv_utf8("KYANITE_ENGRAM_PATH");
            if (resolved_path.empty()) {
                resolved_path = getenv_utf8("LFM2_ENGRAM_ADAPTER");
            }
        }
        if (resolved_path.empty()) {
            return nullptr;
        }
        const bool verify = parse_verify_sha256_env();
        auto rt = load_file(resolved_path, verify);
        if (expected_hidden > 0 && rt->hidden_size != (int) expected_hidden) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: hidden_size mismatch (" +
                std::to_string(rt->hidden_size) + " vs model " + std::to_string(expected_hidden) + ")");
        }
        if (expected_vocab > 0 && rt->vocab_size != (int) expected_vocab) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: vocab_size mismatch (" +
                std::to_string(rt->vocab_size) + " vs model " + std::to_string(expected_vocab) + ")");
        }
        return rt;
    }

    static std::shared_ptr<EngramV2Runtime> load_from_env(int64_t expected_hidden = -1, int64_t expected_vocab = -1) {
        return load_from_params(nullptr, expected_hidden, expected_vocab);
    }

    int find_layer_slot(int layer_id) const {
        auto it = layer_id_to_slot.find(layer_id);
        return (it == layer_id_to_slot.end()) ? -1 : it->second;
    }

    int active_pass_count(size_t m, int pass_limit = -1) const {
        if (m >= layers.size() || max_passes <= 0) {
            return 0;
        }
        const auto & ta = layers[m].tanh_alpha;
        int lim = std::min((int) ta.size(), max_passes);
        if (pass_limit >= 0) {
            lim = std::min(lim, pass_limit);
        }
        int active = 0;
        for (int p = 0; p < lim; ++p) {
            if (std::isfinite(ta[(size_t) p]) && ta[(size_t) p] != 0.0f) {
                active = p + 1;
            }
        }
        return active;
    }

    int effective_pass_count(size_t m, bool outer_pass0_only) const {
        if (m >= layers.size()) {
            return 0;
        }
        const bool in_core = (layers[m].layer_id >= core_start && layers[m].layer_id < core_end);
        const int  raw_hc  = (outer_pass0_only && !in_core) ? 1 : max_passes;
        return active_pass_count(m, raw_hc);
    }

    // Stateless exact hash over a single contiguous sequence `[0..n_tokens-1]` (matches PyTorch `[1, S]`)
    void hash_sequence(
        const int32_t * tokens,
        int64_t         n_tokens,
        int32_t *       ids_out,
        uint8_t *       is_dead_out
    ) const {
        const int64_t pad = (int64_t) canonical_map[engram_pad_id];
        auto cid = [&](int32_t t) -> int64_t {
            return (t < 0 || t >= vocab_size) ? int64_t(DSV41_ENGRAM_DEAD) : (int64_t) canonical_map[t];
        };
        std::vector<uint64_t> toks((size_t) ngram_size);
        for (int64_t i = 0; i < n_tokens; ++i) {
            int64_t c = cid(tokens[i]);
            bool blocked = (c == DSV41_ENGRAM_DEAD);
            is_dead_out[i] = blocked ? uint8_t(1) : uint8_t(0);
            toks[0] = (uint64_t) (blocked ? pad : c);
            for (int s = 1; s < ngram_size; ++s) {
                if (!blocked) {
                    c = (i - s < 0) ? int64_t(DSV41_ENGRAM_DEAD) : cid(tokens[i - s]);
                    blocked = (c == DSV41_ENGRAM_DEAD);
                }
                toks[(size_t) s] = (uint64_t) (blocked ? pad : c);
            }
            uint64_t rolling = toks[0] * multipliers[0];
            for (int o = 1; o < ngram_size; ++o) {
                rolling ^= toks[(size_t) o] * multipliers[(size_t) o];
                for (int h = 0; h < heads_per_ngram; ++h) {
                    const int col = (o - 1) * heads_per_ngram + h;
                    ids_out[(size_t) i * (size_t) n_heads + (size_t) col] =
                        (int32_t) ((rolling % (uint64_t) head_vocab_sizes[(size_t) col]) +
                                   (uint64_t) head_offsets[(size_t) col]);
                }
            }
        }
    }

    // Stateful hash using per-sequence TokenHistoryCache (supports prefill S>1 AND decode S=1!)
    void hash_batch_with_history(
        const int32_t * tokens,
        const int32_t * pos,
        const int32_t * seq_ids,
        const uint8_t * is_embd,
        int64_t         n_tokens,
        int32_t *       ids_out,
        uint8_t *       is_dead_out
    ) const {
        const int64_t pad    = (int64_t) canonical_map[engram_pad_id];
        const int     n_prev = ngram_size - 1;
        auto cid = [&](int32_t t) -> int64_t {
            return (t < 0 || t >= vocab_size) ? int64_t(DSV41_ENGRAM_DEAD) : (int64_t) canonical_map[t];
        };
        int32_t prev_stack[16];
        uint64_t toks_stack[16];
        std::vector<int32_t>  prev_heap;
        std::vector<uint64_t> toks_heap;
        int32_t * prev_buf = prev_stack;
        uint64_t * toks = toks_stack;
        if (ngram_size > 16) {
            prev_heap.resize((size_t) std::max(1, n_prev));
            toks_heap.resize((size_t) ngram_size);
            prev_buf = prev_heap.data();
            toks = toks_heap.data();
        }

        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool    embd_flag = (!tokens) || (is_embd && is_embd[i] != 0);
            const int32_t raw_tok   = embd_flag ? DSV41_ENGRAM_DEAD : tokens[i];
            const int32_t p         = pos ? pos[i] : (int32_t) i;
            const int32_t sid       = seq_ids ? seq_ids[i] : 0;

            history.record_and_get_prev(sid, p, raw_tok, n_prev, prev_buf);

            int64_t c = embd_flag ? int64_t(DSV41_ENGRAM_DEAD) : cid(raw_tok);
            bool blocked = (c == DSV41_ENGRAM_DEAD);
            is_dead_out[i] = blocked ? uint8_t(1) : uint8_t(0);
            toks[0] = (uint64_t) (blocked ? pad : c);
            for (int s = 1; s < ngram_size; ++s) {
                if (!blocked) {
                    c = (p - s < 0) ? int64_t(DSV41_ENGRAM_DEAD) : cid(prev_buf[(size_t) (s - 1)]);
                    blocked = (c == DSV41_ENGRAM_DEAD);
                }
                toks[(size_t) s] = (uint64_t) (blocked ? pad : c);
            }
            uint64_t rolling = toks[0] * multipliers[0];
            for (int o = 1; o < ngram_size; ++o) {
                rolling ^= toks[(size_t) o] * multipliers[(size_t) o];
                for (int h = 0; h < heads_per_ngram; ++h) {
                    const int col = (o - 1) * heads_per_ngram + h;
                    ids_out[(size_t) i * (size_t) n_heads + (size_t) col] =
                        (int32_t) ((rolling % (uint64_t) head_vocab_sizes[(size_t) col]) +
                                   (uint64_t) head_offsets[(size_t) col]);
                }
            }
        }
    }

    // 1 CPU-resident shared table gather per batch (0 MiB GPU VRAM)
    void gather_shared_table(
        const int32_t * ids,
        int64_t         n_tokens,
        float *         emb_out
    ) const {
        lookup_count.fetch_add(1, std::memory_order_relaxed);
        if (table_is_q8_0) {
            const float * __restrict lut = fp16_to_fp32_lut();
            const int blocks_per_row = head_dim / KENG_Q8_0_BLOCK_SIZE;
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int32_t * row_ids = ids + (size_t) t * (size_t) n_heads;
                float *         t_dst   = emb_out + (size_t) t * (size_t) embed_dim;
                for (int h = 0; h < n_heads; ++h) {
                    const int64_t row = (int64_t) row_ids[h];
                    const KengBlockQ8_0 * blk = table_q8 + (size_t) row * (size_t) blocks_per_row;
                    float * dst = t_dst + (size_t) h * (size_t) head_dim;
                    for (int b = 0; b < blocks_per_row; ++b) {
                        const float scale = lut[blk[b].d];
                        const int8_t * __restrict qs = blk[b].qs;
                        float * __restrict out_b = dst + (size_t) b * KENG_Q8_0_BLOCK_SIZE;
                        for (int j = 0; j < KENG_Q8_0_BLOCK_SIZE; ++j) {
                            out_b[j] = scale * static_cast<float>(qs[j]);
                        }
                    }
                }
            }
        } else {
            const size_t row_bytes = (size_t) head_dim * sizeof(float);
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int32_t * row_ids = ids + (size_t) t * (size_t) n_heads;
                float *         t_dst   = emb_out + (size_t) t * (size_t) embed_dim;
                for (int h = 0; h < n_heads; ++h) {
                    const int64_t row = (int64_t) row_ids[h];
                    std::memcpy(t_dst + (size_t) h * (size_t) head_dim,
                                table_f32 + (size_t) row * (size_t) head_dim,
                                row_bytes);
                }
            }
        }
    }

    // MO-07: Batched CPU-resident shared table gather using O(1) epoch-stamped dedup.
    // Bit-exact (0 ULP, max_abs_diff == 0.0f) against gather_shared_table().
    void gather_shared_table_batched(
        const int32_t *     ids,
        int64_t             n_tokens,
        float *             emb_out,
        EpochDedupIndexer & indexer
    ) const {
        if (n_tokens <= 0 || n_heads <= 0) {
            return;
        }
        const size_t n_lookups = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_heads);
        if (!indexer.index_batch(ids, n_lookups, total_rows)) {
            gather_shared_table(ids, n_tokens, emb_out);
            return;
        }
        lookup_count.fetch_add(1, std::memory_order_relaxed);

        const size_t n_unique = indexer.unique_rows.size();
        const size_t hd       = static_cast<size_t>(head_dim);
        indexer.unique_buf.resize(n_unique * hd);
        float * __restrict ubuf = indexer.unique_buf.data();
        const int32_t * __restrict urows = indexer.unique_rows.data();

        if (table_is_q8_0) {
            const float * __restrict lut = fp16_to_fp32_lut();
            const int blocks_per_row     = head_dim / KENG_Q8_0_BLOCK_SIZE;
            auto dequant_chunk = [&](size_t u_begin, size_t u_end) {
                for (size_t u = u_begin; u < u_end; ++u) {
#if defined(__GNUC__) || defined(__clang__)
                    if (u + 4 < u_end) {
                        const int64_t pf_row = static_cast<int64_t>(urows[u + 4]);
                        __builtin_prefetch(
                            table_q8 + static_cast<size_t>(pf_row) * static_cast<size_t>(blocks_per_row),
                            0, 1);
                    }
#endif
                    const int64_t row         = static_cast<int64_t>(urows[u]);
                    const KengBlockQ8_0 * blk = table_q8 + static_cast<size_t>(row) * static_cast<size_t>(blocks_per_row);
                    float * dst               = ubuf + u * hd;
                    for (int b = 0; b < blocks_per_row; ++b) {
                        const float scale            = lut[blk[b].d];
                        const int8_t * __restrict qs = blk[b].qs;
                        float * __restrict out_b     = dst + static_cast<size_t>(b) * KENG_Q8_0_BLOCK_SIZE;
                        for (int j = 0; j < KENG_Q8_0_BLOCK_SIZE; ++j) {
                            out_b[j] = scale * static_cast<float>(qs[j]);
                        }
                    }
                }
            };
            constexpr size_t kUniqueTile = 64u;
            if (n_unique >= 256u) {
                const size_t n_tiles = (n_unique + kUniqueTile - 1u) / kUniqueTile;
                detail::KengWorkerPool::global().parallel_for(n_tiles, [&](size_t ti) {
                    const size_t ub = ti * kUniqueTile;
                    const size_t ue = std::min(ub + kUniqueTile, n_unique);
                    dequant_chunk(ub, ue);
                });
            } else {
                dequant_chunk(0u, n_unique);
            }
        } else {
            const size_t row_bytes = hd * sizeof(float);
            auto copy_chunk = [&](size_t u_begin, size_t u_end) {
                for (size_t u = u_begin; u < u_end; ++u) {
#if defined(__GNUC__) || defined(__clang__)
                    if (u + 4 < u_end) {
                        const int64_t pf_row = static_cast<int64_t>(urows[u + 4]);
                        __builtin_prefetch(table_f32 + static_cast<size_t>(pf_row) * hd, 0, 1);
                    }
#endif
                    const int64_t row = static_cast<int64_t>(urows[u]);
                    std::memcpy(ubuf + u * hd, table_f32 + static_cast<size_t>(row) * hd, row_bytes);
                }
            };
            constexpr size_t kUniqueTile = 64u;
            if (n_unique >= 256u) {
                const size_t n_tiles = (n_unique + kUniqueTile - 1u) / kUniqueTile;
                detail::KengWorkerPool::global().parallel_for(n_tiles, [&](size_t ti) {
                    const size_t ub = ti * kUniqueTile;
                    const size_t ue = std::min(ub + kUniqueTile, n_unique);
                    copy_chunk(ub, ue);
                });
            } else {
                copy_chunk(0u, n_unique);
            }
        }

        // Scatter dequantized unique rows into emb_out (L2-warm sequential writes).
        const uint32_t * __restrict sc = indexer.scatter_idx.data();
        const size_t row_bytes         = hd * sizeof(float);
        auto scatter_tokens = [&](int64_t t_begin, int64_t t_end) {
            for (int64_t t = t_begin; t < t_end; ++t) {
                const size_t base = static_cast<size_t>(t) * static_cast<size_t>(n_heads);
                float * t_dst     = emb_out + static_cast<size_t>(t) * static_cast<size_t>(embed_dim);
                for (int h = 0; h < n_heads; ++h) {
                    const uint32_t u = sc[base + static_cast<size_t>(h)];
                    std::memcpy(t_dst + static_cast<size_t>(h) * hd, ubuf + static_cast<size_t>(u) * hd, row_bytes);
                }
            }
        };
        if (n_tokens >= 32 && n_lookups >= 1024u) {
            constexpr int64_t kTokTile = 16;
            const size_t n_tiles = static_cast<size_t>((n_tokens + kTokTile - 1) / kTokTile);
            detail::KengWorkerPool::global().parallel_for(n_tiles, [&](size_t ti) {
                const int64_t tb = static_cast<int64_t>(ti) * kTokTile;
                const int64_t te = std::min(tb + kTokTile, n_tokens);
                scatter_tokens(tb, te);
            });
        } else {
            scatter_tokens(0, n_tokens);
        }
    }

    // Prepare cached `(keys [hc, n_tokens, H], value [n_tokens, H])` ONCE per token batch across ALL hooked layers.
    // When `outer_pass0_only` is true, outer preamble/coda layers (`layer_id < core_start || layer_id >= core_end`)
    // only project key slot 0 + value (skipping unused pass>=1 keys for 25% lower bandwidth at zero accuracy loss).
    void prepare_batch(
        const int32_t * tokens,
        int64_t         n_tokens,
        const int32_t * pos,
        const int32_t * seq_ids,
        const uint8_t * is_embd,
        PassKVCache &   cache,
        bool            use_history      = true,
        bool            outer_pass0_only = false
    ) const {
        cache.n_tokens = n_tokens;
        cache.hash_ids.resize((size_t) n_tokens * (size_t) n_heads);
        cache.is_dead.resize((size_t) n_tokens);

        if (use_history) {
            hash_batch_with_history(tokens, pos, seq_ids, is_embd, n_tokens,
                                    cache.hash_ids.data(), cache.is_dead.data());
        } else {
            hash_sequence(tokens, n_tokens, cache.hash_ids.data(), cache.is_dead.data());
        }

        const size_t n_layers = layers.size();
        if (cache.layers.size() != n_layers) {
            cache.layers.resize(n_layers);
        }
        bool any_active_layer = false;
        for (size_t m = 0; m < n_layers; ++m) {
            const int eff_hc = effective_pass_count(m, outer_pass0_only);
            if (eff_hc > 0) {
                any_active_layer = true;
            }
            auto & lkv   = cache.layers[m];
            lkv.layer_id = layers[m].layer_id;
            lkv.keys.resize((size_t) eff_hc * (size_t) n_tokens * (size_t) hidden_size);
            lkv.value.resize(eff_hc > 0 ? (size_t) n_tokens * (size_t) hidden_size : 0u);
        }
        if (!any_active_layer) {
            return;
        }

        cache.shared_emb.resize((size_t) n_tokens * (size_t) embed_dim);
        cache.mid_buf.resize((size_t) ple_rank);

        // Single CPU shared-table gather model-wide (MO-07 batched epoch dedup for n_tokens > 1).
        if (n_tokens > 1) {
            gather_shared_table_batched(cache.hash_ids.data(), n_tokens, cache.shared_emb.data(), cache.dedup);
        } else {
            gather_shared_table(cache.hash_ids.data(), n_tokens, cache.shared_emb.data());
        }

        const int keys_dim       = max_passes * hidden_size;
        const int emb_q8_blocks  = embed_dim / KENG_Q8_0_BLOCK_SIZE;
        const int rank_q8_blocks = ple_rank / KENG_Q8_0_BLOCK_SIZE;
        const float * lut        = fp16_to_fp32_lut();

        // Pre-quantize shared_emb ONCE across all hooked layers when dense_dtype == Q8_0
        detail::ActBlockQ8_0 emb_q8_stack[64];
        std::vector<detail::ActBlockQ8_0> emb_q8_heap;
        detail::ActBlockQ8_0 * emb_q8_all = nullptr;
        if (dense_dtype == KengDenseDtype::Q8_0) {
            const size_t need = (size_t) n_tokens * (size_t) emb_q8_blocks;
            if (need <= 64) {
                emb_q8_all = emb_q8_stack;
            } else {
                emb_q8_heap.resize(need);
                emb_q8_all = emb_q8_heap.data();
            }
            if (n_tokens >= 16) {
                constexpr int64_t kQTile = 8;
                const size_t n_qtiles = static_cast<size_t>((n_tokens + kQTile - 1) / kQTile);
                detail::KengWorkerPool::global().parallel_for(n_qtiles, [&](size_t ti) {
                    const int64_t tb = static_cast<int64_t>(ti) * kQTile;
                    const int64_t te = std::min(tb + kQTile, n_tokens);
                    for (int64_t t = tb; t < te; ++t) {
                        detail::quantize_act_q8_0(
                            cache.shared_emb.data() + (size_t) t * (size_t) embed_dim,
                            emb_q8_all + (size_t) t * (size_t) emb_q8_blocks,
                            emb_q8_blocks
                        );
                    }
                });
            } else {
                for (int64_t t = 0; t < n_tokens; ++t) {
                    detail::quantize_act_q8_0(
                        cache.shared_emb.data() + (size_t) t * (size_t) embed_dim,
                        emb_q8_all + (size_t) t * (size_t) emb_q8_blocks,
                        emb_q8_blocks
                    );
                }
            }
        }

        // Fast balanced 2-phase dispatch for single-token autoregressive decode (n_tokens == 1):
        //   Phase 1: parallel_for across L layers for down_proj + SiLU (+ optional Q8_0 act quant)
        //   Phase 2: parallel_for across balanced H-sized up_kv slices (e.g. 12 equal slices across 4 cores!)
        if (n_tokens == 1) {
            cache.all_mid_buf.resize(n_layers * (size_t) ple_rank);
            if (dense_dtype == KengDenseDtype::Q8_0) {
                cache.all_mid_q8_buf.resize(n_layers * (size_t) rank_q8_blocks);
            }
            auto & all_mid = cache.all_mid_buf;
            auto & all_mid_q8 = cache.all_mid_q8_buf;
            const float * emb_0 = cache.shared_emb.data();

            detail::KengWorkerPool::global().parallel_for(n_layers, [&](size_t m) {
                const auto & lv = layers[m];
                if (effective_pass_count(m, outer_pass0_only) <= 0) {
                    return;
                }
                float * mid     = all_mid.data() + m * (size_t) ple_rank;
                if (lv.dense_dtype == KengDenseDtype::Q8_0) {
                    detail::matvec_4row_q8_0(
                        static_cast<const KengBlockQ8_0 *>(lv.down_proj_ptr),
                        emb_q8_all, mid, ple_rank, emb_q8_blocks, lut);
                } else if (lv.dense_dtype == KengDenseDtype::F16) {
                    detail::matvec_4row_f16(static_cast<const uint16_t *>(lv.down_proj_ptr),
                                            emb_0, mid, ple_rank, embed_dim, lut);
                } else {
                    detail::matvec_4row_f32(static_cast<const float *>(lv.down_proj_ptr),
                                            emb_0, mid, ple_rank, embed_dim);
                }
                for (int r = 0; r < ple_rank; ++r) {
                    const float x = mid[r];
                    mid[r] = x / (1.0f + std::exp(-x));
                }
                if (lv.dense_dtype == KengDenseDtype::Q8_0) {
                    detail::quantize_act_q8_0(mid, all_mid_q8.data() + m * (size_t) rank_q8_blocks, rank_q8_blocks);
                }
            });

            struct UpJob {
                size_t  m;
                int     w_row_off; // row offset in up_kv
                float * dst;       // [hidden_size]
            };
            UpJob jobs_stack[64];
            std::vector<UpJob> jobs_heap;
            size_t n_jobs = 0;
            for (size_t m = 0; m < n_layers; ++m) {
                const int hc_proj = effective_pass_count(m, outer_pass0_only);
                if (hc_proj > 0) {
                    n_jobs += (size_t) hc_proj + 1u;
                }
            }
            UpJob * jobs = jobs_stack;
            if (n_jobs > 64) {
                jobs_heap.resize(n_jobs);
                jobs = jobs_heap.data();
            }
            size_t ji = 0;
            for (size_t m = 0; m < n_layers; ++m) {
                const int hc_proj = effective_pass_count(m, outer_pass0_only);
                if (hc_proj <= 0) {
                    continue;
                }
                auto & lkv = cache.layers[m];
                for (int s = 0; s < hc_proj; ++s) {
                    jobs[ji++] = UpJob{m, s * hidden_size, lkv.keys.data() + (size_t) s * (size_t) hidden_size};
                }
                jobs[ji++] = UpJob{m, keys_dim, lkv.value.data()};
            }

            detail::KengWorkerPool::global().parallel_for(n_jobs, [&](size_t idx) {
                const auto & jb = jobs[idx];
                const auto & lv = layers[jb.m];
                if (lv.dense_dtype == KengDenseDtype::Q8_0) {
                    const auto * up_q8 = static_cast<const KengBlockQ8_0 *>(lv.up_kv_ptr);
                    detail::matvec_4row_q8_0(
                        up_q8 + (size_t) jb.w_row_off * (size_t) rank_q8_blocks,
                        all_mid_q8.data() + jb.m * (size_t) rank_q8_blocks,
                        jb.dst, hidden_size, rank_q8_blocks, lut);
                } else if (lv.dense_dtype == KengDenseDtype::F16) {
                    const auto * up_f16 = static_cast<const uint16_t *>(lv.up_kv_ptr);
                    detail::matvec_4row_f16(
                        up_f16 + (size_t) jb.w_row_off * (size_t) ple_rank,
                        all_mid.data() + jb.m * (size_t) ple_rank,
                        jb.dst, hidden_size, ple_rank, lut);
                } else {
                    const auto * up_f32 = static_cast<const float *>(lv.up_kv_ptr);
                    detail::matvec_4row_f32(
                        up_f32 + (size_t) jb.w_row_off * (size_t) ple_rank,
                        all_mid.data() + jb.m * (size_t) ple_rank,
                        jb.dst, hidden_size, ple_rank);
                }
            });
            return;
        }

        // MO-07: Shard (layer, token_tile) across all worker threads and write each key/value slice
        // directly into cache.layers[m] with zero temporary kv_tok allocation and bit-exact order.
        const int64_t tok_tile = (n_tokens >= 64) ? 16 : std::max<int64_t>(1, (n_tokens + 3) / 4);
        auto & tiles = cache.tiles_buf;
        tiles.clear();
        const size_t est_tiles = n_layers * static_cast<size_t>((n_tokens + tok_tile - 1) / tok_tile);
        if (tiles.capacity() < est_tiles) {
            tiles.reserve(est_tiles);
        }
        for (size_t m = 0; m < n_layers; ++m) {
            if (effective_pass_count(m, outer_pass0_only) <= 0) {
                continue;
            }
            for (int64_t tb = 0; tb < n_tokens; tb += tok_tile) {
                tiles.push_back(detail::BatchLayerTile{ m, tb, std::min(tb + tok_tile, n_tokens) });
            }
        }

        auto project_tile = [&](size_t tile_idx) {
            const auto & tile = tiles[tile_idx];
            const auto & lv   = layers[tile.m];
            auto & lkv        = cache.layers[tile.m];
            const int hc_proj = effective_pass_count(tile.m, outer_pass0_only);
            if (hc_proj <= 0) {
                return;
            }
            // Zero-alloc stack buffers for common ple_rank <= 512
            float mid_stack[512];
            std::vector<float> mid_heap;
            float * mid = mid_stack;
            if (ple_rank > 512) {
                mid_heap.resize((size_t) ple_rank);
                mid = mid_heap.data();
            }
            detail::ActBlockQ8_0 mid_q8_stack[16];
            std::vector<detail::ActBlockQ8_0> mid_q8_heap;
            detail::ActBlockQ8_0 * mid_q8 = mid_q8_stack;
            if (lv.dense_dtype == KengDenseDtype::Q8_0 && rank_q8_blocks > 16) {
                mid_q8_heap.resize((size_t) rank_q8_blocks);
                mid_q8 = mid_q8_heap.data();
            }

            for (int64_t t = tile.t_begin; t < tile.t_end; ++t) {
                const float * emb_t = cache.shared_emb.data() + (size_t) t * (size_t) embed_dim;

                // 1. low-rank down_proj: [ple_rank, embed_dim] @ [embed_dim] -> [ple_rank]
                if (lv.dense_dtype == KengDenseDtype::Q8_0) {
                    detail::matvec_4row_q8_0(
                        static_cast<const KengBlockQ8_0 *>(lv.down_proj_ptr),
                        emb_q8_all + (size_t) t * (size_t) emb_q8_blocks,
                        mid, ple_rank, emb_q8_blocks, lut);
                } else if (lv.dense_dtype == KengDenseDtype::F16) {
                    detail::matvec_4row_f16(static_cast<const uint16_t *>(lv.down_proj_ptr),
                                            emb_t, mid, ple_rank, embed_dim, lut);
                } else {
                    detail::matvec_4row_f32(static_cast<const float *>(lv.down_proj_ptr),
                                            emb_t, mid, ple_rank, embed_dim);
                }

                // 2. SiLU activation (exact match with `engram_v2.py::project_kv`: `up_kv(F.silu(down_proj(emb)))`)
                for (int r = 0; r < ple_rank; ++r) {
                    const float x = mid[r];
                    mid[r] = x / (1.0f + std::exp(-x));
                }

                if (lv.dense_dtype == KengDenseDtype::Q8_0) {
                    detail::quantize_act_q8_0(mid, mid_q8, rank_q8_blocks);
                }

                // 3. up_kv: write each pass key slice [hidden_size] and value [hidden_size] directly
                // (exact same per-slice row offsets and M=hidden_size as n_tokens == 1 -> 0 ULP bit-exact!)
                if (lv.dense_dtype == KengDenseDtype::Q8_0) {
                    const auto * up_q8 = static_cast<const KengBlockQ8_0 *>(lv.up_kv_ptr);
                    for (int slot = 0; slot < hc_proj; ++slot) {
                        detail::matvec_4row_q8_0(
                            up_q8 + (size_t) (slot * hidden_size) * (size_t) rank_q8_blocks,
                            mid_q8,
                            lkv.keys.data() + ((size_t) slot * (size_t) n_tokens + (size_t) t) * (size_t) hidden_size,
                            hidden_size, rank_q8_blocks, lut);
                    }
                    detail::matvec_4row_q8_0(
                        up_q8 + (size_t) keys_dim * (size_t) rank_q8_blocks,
                        mid_q8,
                        lkv.value.data() + (size_t) t * (size_t) hidden_size,
                        hidden_size, rank_q8_blocks, lut);
                } else if (lv.dense_dtype == KengDenseDtype::F16) {
                    const auto * up_f16 = static_cast<const uint16_t *>(lv.up_kv_ptr);
                    for (int slot = 0; slot < hc_proj; ++slot) {
                        detail::matvec_4row_f16(
                            up_f16 + (size_t) (slot * hidden_size) * (size_t) ple_rank,
                            mid,
                            lkv.keys.data() + ((size_t) slot * (size_t) n_tokens + (size_t) t) * (size_t) hidden_size,
                            hidden_size, ple_rank, lut);
                    }
                    detail::matvec_4row_f16(
                        up_f16 + (size_t) keys_dim * (size_t) ple_rank,
                        mid,
                        lkv.value.data() + (size_t) t * (size_t) hidden_size,
                        hidden_size, ple_rank, lut);
                } else {
                    const auto * up_f32 = static_cast<const float *>(lv.up_kv_ptr);
                    for (int slot = 0; slot < hc_proj; ++slot) {
                        detail::matvec_4row_f32(
                            up_f32 + (size_t) (slot * hidden_size) * (size_t) ple_rank,
                            mid,
                            lkv.keys.data() + ((size_t) slot * (size_t) n_tokens + (size_t) t) * (size_t) hidden_size,
                            hidden_size, ple_rank);
                    }
                    detail::matvec_4row_f32(
                        up_f32 + (size_t) keys_dim * (size_t) ple_rank,
                        mid,
                        lkv.value.data() + (size_t) t * (size_t) hidden_size,
                        hidden_size, ple_rank);
                }
            }
        };

        detail::KengWorkerPool::global().parallel_for(tiles.size(), project_tile);
    }

    // Apply cached `(k_p, v)` for `(layer_id, pass_idx)` with exact DeepSeek-V4.1 signed-sqrt gate (0 extra table reads!)
    void apply_layer_cpu(
        int                 layer_id,
        int                 pass_idx,
        const float *       h_in,
        float *             h_out,
        const PassKVCache & cache
    ) const {
        const int m = find_layer_slot(layer_id);
        const size_t total_elems = (cache.n_tokens > 0 && hidden_size > 0)
            ? (size_t) cache.n_tokens * (size_t) hidden_size
            : 0u;
        if (m < 0 || cache.n_tokens <= 0 || hidden_size <= 0 || max_passes <= 0 || (size_t) m >= cache.layers.size()) {
            if (h_out != h_in && total_elems > 0) {
                std::memcpy(h_out, h_in, total_elems * sizeof(float));
            }
            return;
        }
        const auto & lv  = layers[(size_t) m];
        const auto & lkv = cache.layers[(size_t) m];
        const int slot = std::min(std::max(pass_idx, 0), max_passes - 1);
        if ((size_t) slot >= lv.tanh_alpha.size()) {
            if (h_out != h_in) {
                std::memcpy(h_out, h_in, total_elems * sizeof(float));
            }
            return;
        }
        const float tanh_alpha = lv.tanh_alpha[(size_t) slot];
        const size_t req_keys = ((size_t) slot + 1u) * total_elems;
        if (!std::isfinite(tanh_alpha) || tanh_alpha == 0.0f ||
            req_keys > lkv.keys.size() || total_elems > lkv.value.size()) {
            if (h_out != h_in) {
                std::memcpy(h_out, h_in, total_elems * sizeof(float));
            }
            return;
        }

        const float   inv_sqrt_h = 1.0f / std::sqrt((float) hidden_size);
        const float * eg         = lv.egate + (size_t) slot * (size_t) hidden_size;
        const int64_t nt         = cache.n_tokens;

        for (int64_t t = 0; t < nt; ++t) {
            const float * x = h_in  + (size_t) t * (size_t) hidden_size;
            float *       y = h_out + (size_t) t * (size_t) hidden_size;
            if (mask_dead_tokens && cache.is_dead[(size_t) t] != 0) {
                if (y != x) {
                    std::memcpy(y, x, (size_t) hidden_size * sizeof(float));
                }
                continue;
            }
            const float * k = lkv.keys.data() + ((size_t) slot * (size_t) nt + (size_t) t) * (size_t) hidden_size;
            const float * v = lkv.value.data() + (size_t) t * (size_t) hidden_size;

            double sum_x2 = 0.0;
            double sum_k2 = 0.0;
            for (int j = 0; j < hidden_size; ++j) {
                const float xj = x[j];
                const float kj = k[j];
                sum_x2 += (double) xj * (double) xj;
                sum_k2 += (double) kj * (double) kj;
            }
            const float x_inv_rms = 1.0f / std::sqrt((float) (sum_x2 / (double) hidden_size) + norm_eps);
            const float k_inv_rms = 1.0f / std::sqrt((float) (sum_k2 / (double) hidden_size) + norm_eps);

            double dot_acc = 0.0;
            for (int j = 0; j < hidden_size; ++j) {
                dot_acc += (double) ((x[j] * x_inv_rms) * (k[j] * k_inv_rms) * eg[j]);
            }
            const float dot        = (float) dot_acc * inv_sqrt_h;
            const float mag        = std::sqrt(std::fmax(std::fabs(dot), 1e-6f));
            const float signed_mag = (dot < 0.0f) ? -mag : mag; // exact sign(0) = +1!
            const float gate       = 1.0f / (1.0f + std::exp(-signed_mag));
            const float scale      = tanh_alpha * gate;
            for (int j = 0; j < hidden_size; ++j) {
                y[j] = x[j] + scale * v[j];
            }
        }
    }

private:
    KengMmapFile mmap_;

    static uint64_t checked_add_u64(uint64_t a, uint64_t b, const char * ctx) {
        if (b > std::numeric_limits<uint64_t>::max() - a) {
            throw std::runtime_error(std::string("KYANITE_ENGRAM_PATH: uint64 addition overflow in ") + ctx);
        }
        return a + b;
    }

    static size_t checked_mul_size(size_t a, size_t b, const char * ctx) {
        if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
            throw std::runtime_error(std::string("KYANITE_ENGRAM_PATH: size_t multiplication overflow in ") + ctx);
        }
        return a * b;
    }

    mutable std::vector<std::pair<uint64_t, uint64_t>> seen_sections_;

    const uint8_t * section_ptr(const JsonVal & sec, size_t expected_bytes, uint64_t payload_off, uint64_t payload_len, size_t align = 1) const {
        const uint64_t off    = sec.at("offset").as_u64();
        const uint64_t nbytes = sec.at("nbytes").as_u64();
        if (nbytes != expected_bytes) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: section size mismatch (" +
                std::to_string(nbytes) + " vs expected " + std::to_string(expected_bytes) + ")");
        }
        if (off > payload_len || nbytes > payload_len - off) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: section out of payload bounds");
        }
        if (nbytes > 0u) {
            const uint64_t end = off + nbytes;
            for (const auto & prev : seen_sections_) {
                if (off < prev.second && prev.first < end) {
                    throw std::runtime_error("KYANITE_ENGRAM_PATH: overlapping payload sections detected");
                }
            }
            seen_sections_.emplace_back(off, end);
        }
        const uint8_t * ptr = mmap_.data() + payload_off + off;
        if (align > 1 && (reinterpret_cast<uintptr_t>(ptr) % align) != 0u) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: misaligned section pointer");
        }
        return ptr;
    }

    void init_from_file(const std::string & file_path, bool verify_sha256) {
        path = file_path;
        mmap_.open_file(file_path);
        if (mmap_.size() < sizeof(KengPreambleV1)) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: truncated preamble in " + file_path);
        }

        KengPreambleV1 pre{};
        std::memcpy(&pre, mmap_.data(), sizeof(KengPreambleV1));
        if (std::memcmp(pre.magic, "KENG", 4) != 0) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: invalid magic (expected KENG) in " + file_path);
        }
        if (pre.version != KENG_VERSION) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: unsupported version " + std::to_string(pre.version));
        }
        if (pre.alignment == 0 || (pre.alignment & (pre.alignment - 1u)) != 0u) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: invalid alignment");
        }
        constexpr uint64_t KENG_MAX_HEADER_JSON_BYTES = (16ULL << 20);
        if (pre.header_json_off < sizeof(KengPreambleV1) ||
            pre.header_json_len == 0 ||
            pre.header_json_len > KENG_MAX_HEADER_JSON_BYTES) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: invalid header JSON bounds in " + file_path);
        }
        const uint64_t hdr_end = checked_add_u64(pre.header_json_off, pre.header_json_len, "header_json");
        const uint64_t pay_end = checked_add_u64(pre.payload_off, pre.payload_len, "payload");
        if (hdr_end > pre.payload_off || pay_end > static_cast<uint64_t>(mmap_.size())) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: corrupted section bounds in " + file_path);
        }

        std::array<uint8_t, 32> verified_digest{};
        if (verify_sha256) {
            const uint8_t * pay_ptr = mmap_.data() + pre.payload_off;
            const size_t    pay_len = static_cast<size_t>(pre.payload_len);
            if ((pre.flags & KENG_FLAG_HEADER_AUTHENTICATED) != 0u) {
                // Single streaming pass over payload: authenticate preamble+header+payload
                // and compute payload digest simultaneously without reading multi-GiB mmap twice.
                KengPreambleV1 pre_zero = pre;
                std::memset(pre_zero.payload_sha256_16, 0, sizeof(pre_zero.payload_sha256_16));
                kyanite::sha256::Sha256 h_full;
                kyanite::sha256::Sha256 h_payload;
                h_full.update(reinterpret_cast<const uint8_t *>(&pre_zero), sizeof(pre_zero));
                h_full.update(mmap_.data() + pre.header_json_off, static_cast<size_t>(pre.header_json_len));
                constexpr size_t kChunk = 1u << 20;
                for (size_t off = 0; off < pay_len; off += kChunk) {
                    const size_t n = std::min(kChunk, pay_len - off);
                    h_full.update(pay_ptr + off, n);
                    h_payload.update(pay_ptr + off, n);
                }
                const auto full_digest = h_full.finalize();
                verified_digest = h_payload.finalize();
                if (std::memcmp(full_digest.data(), pre.payload_sha256_16, 16) != 0) {
                    throw std::runtime_error("KYANITE_ENGRAM_PATH: preamble+header SHA-256 integrity check failed for " + file_path);
                }
            } else {
                verified_digest = sha256_bytes(pay_ptr, pay_len);
                if (std::memcmp(verified_digest.data(), pre.payload_sha256_16, 16) != 0) {
                    throw std::runtime_error("KYANITE_ENGRAM_PATH: preamble SHA-256 integrity check failed for " + file_path);
                }
            }
        }

        const char * json_ptr = reinterpret_cast<const char *>(mmap_.data() + pre.header_json_off);
        const JsonVal hdr = MiniJsonParser(json_ptr, static_cast<size_t>(pre.header_json_len)).parse();

        mode                 = hdr.at("mode").as_str();
        if (mode != "qwen4_ple") {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: expected mode='qwen4_ple', got " + mode);
        }
        auto req_range_i64 = [&](const char * field, int64_t lo, int64_t hi) -> int64_t {
            const int64_t v = hdr.at(field).as_i64();
            if (v < lo || v > hi) {
                throw std::runtime_error(std::string("KYANITE_ENGRAM_PATH: field out of bounds: ") + field);
            }
            return v;
        };
        hidden_size          = (int) req_range_i64("hidden_size", 1, 1 << 20);
        vocab_size           = (int) req_range_i64("vocab_size", 1, 1 << 24);
        canonical_vocab_size = (int) req_range_i64("canonical_vocab_size", 1, vocab_size);
        core_start           = (int) req_range_i64("core_start", 0, 4096);
        core_end             = (int) req_range_i64("core_end", core_start + 1, 4096);
        max_passes           = (int) req_range_i64("max_passes", 1, 64);
        ngram_size           = (int) req_range_i64("ngram_size", 2, 16);
        heads_per_ngram      = (int) req_range_i64("heads_per_ngram", 1, 256);
        n_heads              = (int) req_range_i64("n_heads", 1, 4096);
        head_dim             = (int) req_range_i64("head_dim", 1, 65536);
        embed_dim            = (int) req_range_i64("embed_dim", 1, 1 << 20);
        ple_rank             = (int) req_range_i64("ple_rank", 1, 65536);
        total_rows           = req_range_i64("total_rows", 1, std::numeric_limits<int32_t>::max());
        engram_pad_id        = (int32_t) req_range_i64("engram_pad_id", 0, vocab_size - 1);
        mask_dead_tokens     = hdr.at("mask_dead_tokens").as_bool();
        norm_eps             = static_cast<float>(hdr.at("norm_eps").as_double());
        if (!std::isfinite(norm_eps) || norm_eps <= 0.0f) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: invalid non-finite or non-positive norm_eps");
        }
        table_is_q8_0        = (hdr.at("table_dtype").as_str() == "q8_0");
        const std::string dense_dt_str = hdr.at("dense_dtype").as_str();
        if (dense_dt_str == "f32") {
            dense_dtype = KengDenseDtype::F32;
        } else if (dense_dt_str == "f16") {
            dense_dtype = KengDenseDtype::F16;
        } else if (dense_dt_str == "q8_0") {
            dense_dtype = KengDenseDtype::Q8_0;
        } else {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: unsupported dense_dtype " + dense_dt_str);
        }
        payload_sha256       = hdr.at("payload_sha256").as_str();

        if ((int64_t) n_heads != (int64_t) (ngram_size - 1) * (int64_t) heads_per_ngram ||
            (int64_t) embed_dim != (int64_t) n_heads * (int64_t) head_dim) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: inconsistent head/embed dims");
        }
        if (table_is_q8_0 && (head_dim % KENG_Q8_0_BLOCK_SIZE != 0)) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: Q8_0 requires head_dim % 32 == 0");
        }
        if (dense_dtype == KengDenseDtype::Q8_0 &&
            ((embed_dim % KENG_Q8_0_BLOCK_SIZE != 0) || (ple_rank % KENG_Q8_0_BLOCK_SIZE != 0))) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: Q8_0 dense requires embed_dim and ple_rank divisible by 32");
        }

        if (verify_sha256 && sha256_hex(verified_digest) != payload_sha256) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: SHA-256 header mismatch for " + file_path);
        }

        seen_sections_.clear();
        const auto & secs = hdr.at("sections");
        canonical_map = reinterpret_cast<const int32_t *>(
            section_ptr(secs.at("canonical_map"), checked_mul_size((size_t) vocab_size, sizeof(int32_t), "canonical_map"),
                        pre.payload_off, pre.payload_len, alignof(int32_t)));
        if (canonical_map[engram_pad_id] < 0) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: canonical_map[engram_pad_id] must be >= 0");
        }
        for (int vi = 0; vi < vocab_size; ++vi) {
            if (canonical_map[vi] < -1 || canonical_map[vi] >= canonical_vocab_size) {
                throw std::runtime_error("KYANITE_ENGRAM_PATH: canonical_map entry out of range");
            }
        }
        multipliers = reinterpret_cast<const uint64_t *>(
            section_ptr(secs.at("shared_multipliers"), checked_mul_size((size_t) ngram_size, sizeof(uint64_t), "multipliers"),
                        pre.payload_off, pre.payload_len, alignof(uint64_t)));
        head_vocab_sizes = reinterpret_cast<const uint32_t *>(
            section_ptr(secs.at("shared_head_vocab_sizes"), checked_mul_size((size_t) n_heads, sizeof(uint32_t), "head_vocab_sizes"),
                        pre.payload_off, pre.payload_len, alignof(uint32_t)));
        head_offsets = reinterpret_cast<const uint32_t *>(
            section_ptr(secs.at("shared_head_offsets"), checked_mul_size((size_t) n_heads, sizeof(uint32_t), "head_offsets"),
                        pre.payload_off, pre.payload_len, alignof(uint32_t)));

        for (int h = 0; h < n_heads; ++h) {
            if (head_vocab_sizes[h] == 0u) {
                throw std::runtime_error("KYANITE_ENGRAM_PATH: head_vocab_sizes[h] must be > 0");
            }
            const uint64_t head_end = checked_add_u64((uint64_t) head_offsets[h], (uint64_t) head_vocab_sizes[h], "head_span");
            if (head_end > (uint64_t) total_rows) {
                throw std::runtime_error("KYANITE_ENGRAM_PATH: head offset + vocab_size exceeds total_rows");
            }
        }

        if (table_is_q8_0) {
            const size_t n_blocks = checked_mul_size((size_t) total_rows, (size_t) (head_dim / KENG_Q8_0_BLOCK_SIZE), "table_q8_blocks");
            const size_t n_bytes  = checked_mul_size(n_blocks, sizeof(KengBlockQ8_0), "table_q8_bytes");
            table_q8 = reinterpret_cast<const KengBlockQ8_0 *>(
                section_ptr(secs.at("shared_table"), n_bytes, pre.payload_off, pre.payload_len, alignof(KengBlockQ8_0)));
        } else {
            const size_t n_elems = checked_mul_size((size_t) total_rows, (size_t) head_dim, "table_f32_elems");
            const size_t n_bytes = checked_mul_size(n_elems, sizeof(float), "table_f32_bytes");
            table_f32 = reinterpret_cast<const float *>(
                section_ptr(secs.at("shared_table"), n_bytes, pre.payload_off, pre.payload_len, alignof(float)));
        }

        const auto & layers_arr = secs.at("layers").arr;
        if (layers_arr.size() > 4096u) {
            throw std::runtime_error("KYANITE_ENGRAM_PATH: excessive layer count");
        }
        layers.clear();
        layer_id_to_slot.clear();
        layers.reserve(layers_arr.size());

        auto dense_matrix_bytes = [&](size_t rows, size_t cols) -> size_t {
            if (dense_dtype == KengDenseDtype::Q8_0) {
                const size_t nb = checked_mul_size(rows, cols / (size_t) KENG_Q8_0_BLOCK_SIZE, "dense_q8_blocks");
                return checked_mul_size(nb, sizeof(KengBlockQ8_0), "dense_q8_bytes");
            }
            const size_t ne = checked_mul_size(rows, cols, "dense_elems");
            return checked_mul_size(ne, dense_dtype == KengDenseDtype::F16 ? sizeof(uint16_t) : sizeof(float), "dense_bytes");
        };
        const size_t dense_align = (dense_dtype == KengDenseDtype::F32) ? alignof(float) : alignof(uint16_t);

        for (size_t m = 0; m < layers_arr.size(); ++m) {
            const auto & lobj = layers_arr[m];
            EngramLayerView lv{};
            const int64_t lid_raw = lobj.at("layer_id").as_i64();
            if (lid_raw < 0 || lid_raw > 4096) {
                throw std::runtime_error("KYANITE_ENGRAM_PATH: invalid layer_id");
            }
            lv.layer_id = (int32_t) lid_raw;
            if (layer_id_to_slot.find(lv.layer_id) != layer_id_to_slot.end()) {
                throw std::runtime_error("KYANITE_ENGRAM_PATH: duplicate layer_id " + std::to_string(lv.layer_id));
            }
            lv.dense_dtype   = dense_dtype;
            lv.down_proj_ptr = section_ptr(
                lobj.at("down_proj"), dense_matrix_bytes((size_t) ple_rank, (size_t) embed_dim),
                pre.payload_off, pre.payload_len, dense_align);
            const size_t up_rows = checked_mul_size((size_t) max_passes + 1u, (size_t) hidden_size, "up_kv_rows");
            lv.up_kv_ptr = section_ptr(
                lobj.at("up_kv"), dense_matrix_bytes(up_rows, (size_t) ple_rank),
                pre.payload_off, pre.payload_len, dense_align);
            const size_t egate_bytes = checked_mul_size(
                checked_mul_size((size_t) max_passes, (size_t) hidden_size, "egate_elems"),
                sizeof(float), "egate_bytes");
            lv.egate = reinterpret_cast<const float *>(
                section_ptr(lobj.at("egate"), egate_bytes, pre.payload_off, pre.payload_len, alignof(float)));
            const size_t alpha_bytes = checked_mul_size((size_t) max_passes, sizeof(float), "alpha_bytes");
            lv.alpha_engram = reinterpret_cast<const float *>(
                section_ptr(lobj.at("alpha_engram"), alpha_bytes, pre.payload_off, pre.payload_len, alignof(float)));
            lv.tanh_alpha.resize((size_t) max_passes);
            for (int p = 0; p < max_passes; ++p) {
                if (!std::isfinite(lv.alpha_engram[p])) {
                    throw std::runtime_error("KYANITE_ENGRAM_PATH: non-finite alpha_engram in layer " + std::to_string(lv.layer_id));
                }
                lv.tanh_alpha[(size_t) p] = std::tanh(lv.alpha_engram[p]);
            }
            layer_id_to_slot[lv.layer_id] = (int) m;
            layers.push_back(std::move(lv));
        }
    }
};

// ============================================================================
// 8. Optional `llama.cpp` / GGML Graph Integration
// ============================================================================
#if defined(KYANITE_ENGRAM_V2_WITH_GGML)

// Pure-CPU GGML custom1 op entrypoint (for CPU-only custom-op graph testing/usage)
struct EngramCustom1Args {
    const EngramV2Runtime * rt       = nullptr;
    const PassKVCache *     cache    = nullptr;
    int                     layer_id = -1;
    int                     pass_idx = 0;
};

inline void engram_v2_custom1_cpu_op(
    struct ggml_tensor *       dst,
    const struct ggml_tensor * a,
    int                        ith,
    int                        nth,
    void *                     userdata
) {
    if (ith != 0) {
        return; // single-threaded slice or extend via token sharding if nth > 1
    }
    (void) nth;
    const auto * args = static_cast<const EngramCustom1Args *>(userdata);
    if (!args || !args->rt || !args->cache) {
        return;
    }
    args->rt->apply_layer_cpu(
        args->layer_id,
        args->pass_idx,
        static_cast<const float *>(a->data),
        static_cast<float *>(dst->data),
        *args->cache
    );
}

// Backend-agnostic `llm_graph_input_i`:
//   - Runs 1 CPU hash + 1 CPU Q8_0 table gather + 1 low-rank projection per hooked layer in `set_input()`
//     (0 MiB GPU VRAM for the sparse table!)
//   - Uploads tiny per-batch `(keys [H, n_tokens, hc], value [H, n_tokens], egate [H, hc], keep [1, n_tokens])`
//   - `build_apply(ctx0, cur, phys_il, pass_idx, inp_out_ids)` slices cached `k_p` with zero copies and
//     computes the exact DeepSeek-V4.1 signed-sqrt gate natively on CPU / Vulkan / CUDA / Metal!
class llm_graph_input_kyanite_engram_v2 : public llm_graph_input_i {
public:
    llm_graph_input_kyanite_engram_v2(
        std::shared_ptr<EngramV2Runtime> rt_in,
        int64_t                          n_tokens_in
    ) : rt(std::move(rt_in)), n_tokens(n_tokens_in) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (!rt || !ubatch || ubatch->n_tokens == 0) {
            return;
        }
        const int64_t nt = (int64_t) ubatch->n_tokens;
        toks_buf.resize((size_t) nt);
        poss_buf.resize((size_t) nt);
        sids_buf.resize((size_t) nt);
        embd_buf.resize((size_t) nt);

        for (int64_t i = 0; i < nt; ++i) {
            const bool is_e = (!ubatch->token) || (ubatch->is_mixed() && ubatch->type[i] != 0);
            embd_buf[(size_t) i] = is_e ? uint8_t(1) : uint8_t(0);
            toks_buf[(size_t) i] = is_e ? DSV41_ENGRAM_DEAD : (int32_t) ubatch->token[i];
            poss_buf[(size_t) i] = ubatch->pos ? (int32_t) ubatch->pos[i] : (int32_t) i;
            sids_buf[(size_t) i] = (ubatch->seq_id && ubatch->seq_id[i]) ? (int32_t) ubatch->seq_id[i][0] : 0;
        }

        rt->prepare_batch(toks_buf.data(), nt, poss_buf.data(), sids_buf.data(), embd_buf.data(), cache,
                          /*use_history=*/true, /*outer_pass0_only=*/true);

        if (keep_t && keep_t->buffer) {
            keep_vals_buf.resize((size_t) nt);
            for (int64_t i = 0; i < nt; ++i) {
                keep_vals_buf[(size_t) i] = (cache.is_dead[(size_t) i] != 0) ? 0.0f : 1.0f;
            }
            ggml_backend_tensor_set(keep_t, keep_vals_buf.data(), 0, keep_vals_buf.size() * sizeof(float));
        }

        for (size_t m = 0; m < rt->layers.size(); ++m) {
            const int ap = (m < layer_active_passes.size())
                ? layer_active_passes[m]
                : rt->effective_pass_count(m, /*outer_pass0_only=*/true);
            if (ap <= 0) {
                continue;
            }
            const auto & lv  = rt->layers[m];
            const auto & lkv = cache.layers[m];
            if (m < keys_t.size() && keys_t[m] && keys_t[m]->buffer) {
                const size_t k_bytes = std::min(
                    (size_t) ap * (size_t) nt * (size_t) rt->hidden_size * sizeof(float),
                    lkv.keys.size() * sizeof(float)
                );
                if (k_bytes > 0) {
                    ggml_backend_tensor_set(keys_t[m], lkv.keys.data(), 0, k_bytes);
                }
            }
            if (m < val_t.size() && val_t[m] && val_t[m]->buffer && !lkv.value.empty()) {
                ggml_backend_tensor_set(val_t[m], lkv.value.data(), 0, lkv.value.size() * sizeof(float));
            }
            if (m < egate_t.size() && egate_t[m] && egate_t[m]->buffer) {
                // Always upload active egate slices: ggml_gallocr may free/alias GGML_TENSOR_FLAG_INPUT
                // compute buffers across reused-graph decode steps.
                const size_t eg_bytes = (size_t) ap * (size_t) rt->hidden_size * sizeof(float);
                ggml_backend_tensor_set(egate_t[m], lv.egate, 0, eg_bytes);
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return rt != nullptr && n_tokens == (int64_t) params.ubatch.n_tokens;
    }

    ggml_tensor * build_apply(
        ggml_context * ctx0,
        ggml_tensor *  cur,
        int            phys_il,
        int            pass_idx,
        ggml_tensor *  inp_out_ids = nullptr
    ) const {
        if (!rt) {
            return cur;
        }
        const int m = rt->find_layer_slot(phys_il);
        if (m < 0) {
            return cur;
        }
        const int slot = std::min(std::max(pass_idx, 0), rt->max_passes - 1);
        if ((size_t) slot >= rt->layers[(size_t) m].tanh_alpha.size()) {
            return cur;
        }
        const float tanh_alpha = rt->layers[(size_t) m].tanh_alpha[(size_t) slot];
        if (!std::isfinite(tanh_alpha) || tanh_alpha == 0.0f) {
            return cur; // Exact step-0 zero-init bypass (0 extra graph nodes!)
        }
        if ((size_t) m >= keys_t.size() || (size_t) m >= val_t.size() || (size_t) m >= egate_t.size() ||
            keys_t[(size_t) m] == nullptr || val_t[(size_t) m] == nullptr || egate_t[(size_t) m] == nullptr) {
            return cur;
        }
        if ((int64_t) slot >= keys_t[(size_t) m]->ne[2] || (int64_t) slot >= egate_t[(size_t) m]->ne[1]) {
            return cur;
        }

        const int64_t H = (int64_t) rt->hidden_size;
        // Zero-copy contiguous [H, n_tokens] view for pass `slot`
        ggml_tensor * k_p = ggml_view_2d(ctx0, keys_t[(size_t) m], H, n_tokens,
                                         keys_t[(size_t) m]->nb[1],
                                         (size_t) slot * keys_t[(size_t) m]->nb[2]);
        ggml_tensor * v   = val_t[(size_t) m];
        ggml_tensor * eg  = ggml_view_1d(ctx0, egate_t[(size_t) m], H,
                                         (size_t) slot * egate_t[(size_t) m]->nb[1]);
        ggml_tensor * kp  = keep_t;

        if (inp_out_ids != nullptr && cur->ne[1] != n_tokens) {
            k_p = ggml_get_rows(ctx0, k_p, inp_out_ids);
            v   = ggml_get_rows(ctx0, v,   inp_out_ids);
            if (kp) {
                kp = ggml_get_rows(ctx0, kp, inp_out_ids);
            }
        }

        ggml_tensor * xn   = ggml_rms_norm(ctx0, cur, rt->norm_eps);
        ggml_tensor * kn   = ggml_rms_norm(ctx0, k_p, rt->norm_eps);
        ggml_tensor * prod = ggml_mul(ctx0, ggml_mul(ctx0, xn, kn), eg);
        ggml_tensor * dot  = ggml_scale(ctx0, ggml_sum_rows(ctx0, prod), 1.0f / std::sqrt((float) H));

        // Exact deepseek41.cpp signed-sqrt gate: sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)), sign(0) = +1
        ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
        ggml_tensor * sign = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_neg(ctx0, dot)), -2.0f, 1.0f);
        ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, mag, sign));
        if (kp) {
            gate = ggml_mul(ctx0, gate, kp);
        }

        ggml_tensor * delta = ggml_scale(ctx0, ggml_mul(ctx0, v, gate), tanh_alpha);
        return ggml_add(ctx0, cur, delta);
    }

    std::shared_ptr<EngramV2Runtime> rt;
    int64_t                          n_tokens = 0;
    ggml_tensor *                    keep_t   = nullptr;
    std::vector<int>                 layer_active_passes;
    std::vector<ggml_tensor *>       keys_t;
    std::vector<ggml_tensor *>       val_t;
    std::vector<ggml_tensor *>       egate_t;
    PassKVCache                      cache;
    std::vector<int32_t>             toks_buf;
    std::vector<int32_t>             poss_buf;
    std::vector<int32_t>             sids_buf;
    std::vector<uint8_t>             embd_buf;
    std::vector<float>               keep_vals_buf;
};

inline llm_graph_input_kyanite_engram_v2 * attach_graph_input(
    ggml_context *       ctx0,
    llm_graph_result *   res,
    const llama_model *  model,
    const llama_ubatch & ubatch,
    int64_t              n_tokens
) {
    (void) ubatch;
    if (!model || !model->engram_v2_rt) {
        return nullptr; // 100% no-op when KYANITE_ENGRAM_PATH is unset!
    }
    auto rt = std::static_pointer_cast<EngramV2Runtime>(model->engram_v2_rt);
    const size_t n_layers = rt->layers.size();
    std::vector<int> active_passes(n_layers, 0);
    bool any_active = false;
    for (size_t m = 0; m < n_layers; ++m) {
        active_passes[m] = rt->effective_pass_count(m, /*outer_pass0_only=*/true);
        if (active_passes[m] > 0) {
            any_active = true;
        }
    }
    if (!any_active) {
        return nullptr; // Exact 0-alpha bypass (0 allocations, 0 lookups, 0 transfers!)
    }

    auto inp = std::make_unique<llm_graph_input_kyanite_engram_v2>(rt, n_tokens);
    inp->layer_active_passes = std::move(active_passes);
    inp->keys_t.resize(n_layers, nullptr);
    inp->val_t.resize(n_layers, nullptr);
    inp->egate_t.resize(n_layers, nullptr);

    if (rt->mask_dead_tokens) {
        inp->keep_t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
        ggml_set_name(inp->keep_t, "keng.keep");
        ggml_set_input(inp->keep_t);
    }

    for (size_t m = 0; m < n_layers; ++m) {
        const int ap = inp->layer_active_passes[m];
        if (ap <= 0) {
            continue;
        }
        const int lid = rt->layers[m].layer_id;
        inp->keys_t[m]  = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, rt->hidden_size, n_tokens, ap);
        inp->val_t[m]   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rt->hidden_size, n_tokens);
        inp->egate_t[m] = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rt->hidden_size, ap);
        ggml_format_name(inp->keys_t[m],  "keng.l%d.keys",  lid);
        ggml_format_name(inp->val_t[m],   "keng.l%d.val",   lid);
        ggml_format_name(inp->egate_t[m], "keng.l%d.egate", lid);
        ggml_set_input(inp->keys_t[m]);
        ggml_set_input(inp->val_t[m]);
        ggml_set_input(inp->egate_t[m]);
    }

    auto * raw = inp.get();
    res->add_input(std::move(inp));
    return raw;
}

#endif // KYANITE_ENGRAM_V2_WITH_GGML

} // namespace engram_v2
} // namespace kyanite
