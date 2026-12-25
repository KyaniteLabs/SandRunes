#pragma once

// KE-05: Header-only C++17 zero-dependency loader and exact lookup hook for
// shape-specialized autotune databases (schema: sandrune.autotune_db_ke05.v1).
//
// Matches tools/sandrune/evolve/autotune_db.py strictly:
// - Fail closed on missing, leaf symlink, non-regular, empty, oversized, corrupt,
//   duplicate-key, non-finite, schema-mismatched, or non-WIN payloads.
// - Zero raw assert calls, zero atoi/stoi/stoul, zero setenv/unsetenv.
// - Uses POSIX open(O_NOFOLLOW | O_NONBLOCK) + fstat + bounded read on non-Windows hosts.
// - Default off unless SANDRUNE_AUTOTUNE_DB is explicitly set by the caller.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <filesystem>
#include <fstream>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ggml_vk_autotune {

inline constexpr const char * kAutotuneDbSchema = "sandrune.autotune_db_ke05.v1";
inline constexpr size_t       kMaxDbFileBytes   = 16u * 1024u * 1024u;
inline constexpr size_t       kMaxDbEntries     = 65536u;
inline constexpr size_t       kMaxJsonDepth     = 16u;
inline constexpr size_t       kMaxJsonStringLen = 4096u;
inline constexpr size_t       kMaxEnvOverrides  = 128u;

inline constexpr uint32_t kPciVendorAmd      = 0x1002u;
inline constexpr uint32_t kPciVendorApple    = 0x106bu;
inline constexpr uint32_t kPciVendorIntel    = 0x8086u;
inline constexpr uint32_t kPciVendorNvidia   = 0x10deu;
inline constexpr uint32_t kPciVendorQualcomm = 0x5143u;

struct query_key {
    std::string gpu_vendor;
    std::string device_id;
    std::string driver_version;
    std::string op;
    std::string quant;
    std::string kv_type = "none";
    int64_t     m       = 0;
    int64_t     n       = 0;
    int64_t     k       = 0;
};

struct config_hint {
    bool        has_tile_bm = false;
    uint32_t    tile_bm     = 0u;
    bool        has_tile_bn = false;
    uint32_t    tile_bn     = 0u;
    bool        has_tile_bk = false;
    uint32_t    tile_bk     = 0u;
    bool        has_n_warps = false;
    uint32_t    n_warps     = 0u;
    bool        has_split_k = false;
    uint32_t    split_k     = 0u;
    std::string pipeline_name;
    std::vector<std::pair<std::string, std::string>> env_overrides;
};

struct db_entry {
    query_key   key;
    config_hint config;
    double      baseline_us  = 0.0;
    double      candidate_us = 0.0;
    double      speedup_pct  = 0.0;
    std::string receipt_sha256;
    std::string commit;
    std::string recorded_at;
};

inline const char * vk_vendor_slug(uint32_t vendor_id, bool is_honeykrisp = false) noexcept {
    if (is_honeykrisp || vendor_id == kPciVendorApple) {
        return "apple";
    }
    switch (vendor_id) {
        case kPciVendorNvidia:   return "nvidia";
        case kPciVendorAmd:      return "amd";
        case kPciVendorIntel:    return "intel";
        case kPciVendorQualcomm: return "qualcomm";
        default:                 return "unknown";
    }
}

inline std::string format_vk_device_id_hex(uint32_t device_id) {
    char buf[16] = {};
    if (device_id <= 0xFFFFu) {
        std::snprintf(buf, sizeof(buf), "0x%04x", static_cast<unsigned>(device_id));
    } else {
        std::snprintf(buf, sizeof(buf), "0x%08x", static_cast<unsigned>(device_id));
    }
    return std::string(buf);
}

inline std::string format_vk_driver_version(
    uint32_t vendor_id,
    uint32_t raw_version,
    bool     is_amd_proprietary = false) {
    char buf[64] = {};
    if (vendor_id == kPciVendorNvidia) {
        const uint32_t major = (raw_version >> 22) & 0x3FFu;
        const uint32_t minor = (raw_version >> 14) & 0xFFu;
        const uint32_t sec   = (raw_version >> 6) & 0xFFu;
        if (sec == 0u) {
            std::snprintf(buf, sizeof(buf), "%u.%u", major, minor);
        } else {
            std::snprintf(buf, sizeof(buf), "%u.%u.%u", major, minor, sec);
        }
        return std::string(buf);
    }
    if (vendor_id == kPciVendorAmd && is_amd_proprietary) {
        const uint32_t major = raw_version >> 22;
        const uint32_t build = raw_version & 0x3FFFFFu;
        std::snprintf(buf, sizeof(buf), "2.%u.%u", major, build);
        return std::string(buf);
    }
    const uint32_t major = (raw_version >> 22) & 0x3FFu;
    const uint32_t minor = (raw_version >> 12) & 0x3FFu;
    const uint32_t patch = raw_version & 0xFFFu;
    std::snprintf(buf, sizeof(buf), "%u.%u.%u", major, minor, patch);
    return std::string(buf);
}

inline bool entry_matches_tile_dims(const config_hint & cfg, uint32_t wg_m, uint32_t wg_n) noexcept {
    return cfg.has_tile_bm && cfg.has_tile_bn && cfg.tile_bm == wg_m && cfg.tile_bn == wg_n;
}

struct tile_candidate {
    uint32_t wg_m         = 0u;
    uint32_t wg_n         = 0u;
    uint32_t align        = 0u;
    uint32_t narrow_n_max = 0u;
    bool     has_pipeline = false;
};

struct dispatch_counters {
    std::atomic<uint64_t> autotune_hits    { 0u };
    std::atomic<uint64_t> autotune_applied { 0u };
};

struct dispatch_override_result {
    uint32_t tile_idx          = 0u;
    bool     hit               = false;
    bool     tile_matched      = false;
    bool     tile_overridden   = false;
    bool     has_split_k       = false;
    bool     split_k_valid     = false;
    uint32_t split_k           = 0u;
    double   speedup_pct       = 0.0;
    const char * matched_op    = "";
};

inline bool is_safe_tile_candidate(
    const tile_candidate & c,
    int64_t n,
    bool is_honeykrisp,
    const char * quant) noexcept {
    if (!c.has_pipeline || c.wg_m == 0u || c.wg_n == 0u) {
        return false;
    }
    if (c.narrow_n_max != 0u && n > static_cast<int64_t>(c.narrow_n_max)) {
        return false;
    }
    // AGX 0x6f BF16 128x128 (mul_mat_l) spills registers and is banned even on DB hits.
    if (is_honeykrisp && quant != nullptr && std::strcmp(quant, "bf16") == 0 &&
        c.wg_m >= 128u && c.wg_n >= 128u) {
        return false;
    }
    return true;
}

inline bool is_valid_split_k_override(
    uint32_t split_k,
    int64_t k,
    uint32_t max_split_k) noexcept {
    if (split_k < 1u || split_k > max_split_k || k <= 0) {
        return false;
    }
    if (split_k == 1u) {
        return true;
    }
    const uint64_t ku = static_cast<uint64_t>(k);
    const uint64_t sk = static_cast<uint64_t>(split_k);
    const uint64_t per_split = (ku + sk - 1u) / sk;
    if (per_split > std::numeric_limits<uint64_t>::max() - 255u) {
        return false;
    }
    const uint64_t k_split = (per_split + 255u) & ~uint64_t(255u);
    if (k_split == 0u || k_split >= ku) {
        return false;
    }
    // Keep the final 256-value-aligned split non-empty without uint64 overflow.
    if (k_split > ku / (sk - 1u)) {
        return false;
    }
    return k_split * (sk - 1u) < ku;
}

namespace detail {

inline bool has_control_chars(const std::string & s) noexcept {
    for (unsigned char ch : s) {
        if (ch < 0x20u || ch == 0x7Fu) {
            return true;
        }
    }
    return false;
}

inline bool is_ascii_ws(unsigned char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

inline bool is_valid_key_str(const std::string & s) noexcept {
    if (s.empty() || s.size() > kMaxJsonStringLen || has_control_chars(s)) {
        return false;
    }
    if (is_ascii_ws(static_cast<unsigned char>(s.front())) ||
        is_ascii_ws(static_cast<unsigned char>(s.back()))) {
        return false;
    }
    return true;
}

inline bool is_valid_sha256_lower_hex(const std::string & s) noexcept {
    if (s.size() != 64u) {
        return false;
    }
    for (unsigned char ch : s) {
        const bool is_digit = (ch >= '0' && ch <= '9');
        const bool is_lower = (ch >= 'a' && ch <= 'f');
        if (!is_digit && !is_lower) {
            return false;
        }
    }
    return true;
}

inline bool is_leap_year(int year) noexcept {
    return (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
}

inline int days_in_month(int year, int month) noexcept {
    static constexpr int kDays[12] = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
    if (month < 1 || month > 12) {
        return 0;
    }
    if (month == 2 && is_leap_year(year)) {
        return 29;
    }
    return kDays[month - 1];
}

inline bool parse_digits_u32(const char * p, size_t n, uint32_t & out) noexcept {
    uint32_t val = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const unsigned char ch = static_cast<unsigned char>(p[i]);
        if (ch < '0' || ch > '9') {
            return false;
        }
        val = val * 10u + static_cast<uint32_t>(ch - '0');
    }
    out = val;
    return true;
}

// Strict YYYY-MM-DDTHH:MM:SSZ UTC timestamp check matching autotune_db.py.
inline bool is_valid_utc_timestamp(const std::string & s) noexcept {
    if (s.size() != 20u) {
        return false;
    }
    if (s[4] != '-' || s[7] != '-' || s[10] != 'T' ||
        s[13] != ':' || s[16] != ':' || s[19] != 'Z') {
        return false;
    }
    uint32_t year = 0u, mon = 0u, day = 0u, hour = 0u, min = 0u, sec = 0u;
    if (!parse_digits_u32(s.data() + 0, 4u, year) ||
        !parse_digits_u32(s.data() + 5, 2u, mon) ||
        !parse_digits_u32(s.data() + 8, 2u, day) ||
        !parse_digits_u32(s.data() + 11, 2u, hour) ||
        !parse_digits_u32(s.data() + 14, 2u, min) ||
        !parse_digits_u32(s.data() + 17, 2u, sec)) {
        return false;
    }
    if (year < 1u || mon < 1u || mon > 12u) {
        return false;
    }
    const int dim = days_in_month(static_cast<int>(year), static_cast<int>(mon));
    if (day < 1u || static_cast<int>(day) > dim) {
        return false;
    }
    if (hour > 23u || min > 59u || sec > 59u) {
        return false;
    }
    return true;
}

inline void append_u16_escape(std::string & out, uint32_t cp) {
    char buf[8] = {};
    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(cp & 0xFFFFu));
    out.append(buf, 6u);
}

inline void append_utf8_cp(std::string & out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Matches Python json.dumps(s, ensure_ascii=True).
inline void append_json_string_ascii(std::string & out, const std::string & s) {
    out.push_back('"');
    size_t i = 0u;
    while (i < s.size()) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        if (b == '"') {
            out.append("\\\"");
            ++i;
        } else if (b == '\\') {
            out.append("\\\\");
            ++i;
        } else if (b == '\b') {
            out.append("\\b");
            ++i;
        } else if (b == '\f') {
            out.append("\\f");
            ++i;
        } else if (b == '\n') {
            out.append("\\n");
            ++i;
        } else if (b == '\r') {
            out.append("\\r");
            ++i;
        } else if (b == '\t') {
            out.append("\\t");
            ++i;
        } else if (b < 0x20u) {
            append_u16_escape(out, b);
            ++i;
        } else if (b < 0x80u) {
            out.push_back(static_cast<char>(b));
            ++i;
        } else {
            uint32_t cp = 0u;
            size_t   len = 0u;
            if ((b & 0xE0u) == 0xC0u && i + 1u < s.size()) {
                cp  = ((b & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1u]) & 0x3Fu);
                len = 2u;
            } else if ((b & 0xF0u) == 0xE0u && i + 2u < s.size()) {
                cp  = ((b & 0x0Fu) << 12) |
                      ((static_cast<unsigned char>(s[i + 1u]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[i + 2u]) & 0x3Fu);
                len = 3u;
            } else if ((b & 0xF8u) == 0xF0u && i + 3u < s.size()) {
                cp  = ((b & 0x07u) << 18) |
                      ((static_cast<unsigned char>(s[i + 1u]) & 0x3Fu) << 12) |
                      ((static_cast<unsigned char>(s[i + 2u]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[i + 3u]) & 0x3Fu);
                len = 4u;
            } else {
                append_u16_escape(out, b);
                ++i;
                continue;
            }
            if (cp <= 0xFFFFu) {
                append_u16_escape(out, cp);
            } else {
                const uint32_t u = cp - 0x10000u;
                append_u16_escape(out, 0xD800u + (u >> 10));
                append_u16_escape(out, 0xDC00u + (u & 0x3FFu));
            }
            i += len;
        }
    }
    out.push_back('"');
}

inline int hex_digit(char ch) noexcept {
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
        return 10 + (ch - 'a');
    }
    if (ch >= 'A' && ch <= 'F') {
        return 10 + (ch - 'A');
    }
    return -1;
}

class json_parser {
public:
    explicit json_parser(const std::string & input) : src_(input) {}

    void skip_ws() noexcept {
        while (pos_ < src_.size() && is_ascii_ws(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }

    bool eof() const noexcept {
        return pos_ >= src_.size();
    }

    char peek() const noexcept {
        return pos_ < src_.size() ? src_[pos_] : '\0';
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t & out) noexcept {
        if (pos_ + 4u > src_.size()) {
            return false;
        }
        uint32_t val = 0u;
        for (size_t i = 0u; i < 4u; ++i) {
            const int d = hex_digit(src_[pos_ + i]);
            if (d < 0) {
                return false;
            }
            val = (val << 4) | static_cast<uint32_t>(d);
        }
        pos_ += 4u;
        out = val;
        return true;
    }

    bool parse_string(std::string & out, std::string & err) {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            err = "expected JSON string";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const unsigned char ch = static_cast<unsigned char>(src_[pos_++]);
            if (ch == '"') {
                return true;
            }
            if (ch < 0x20u) {
                err = "unescaped control character in JSON string";
                return false;
            }
            if (ch == '\\') {
                if (pos_ >= src_.size()) {
                    err = "unterminated JSON escape";
                    return false;
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!parse_hex4(cp)) {
                            err = "invalid \\uXXXX escape";
                            return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2u > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1u] != 'u') {
                                err = "lone high surrogate in JSON string";
                                return false;
                            }
                            pos_ += 2u;
                            uint32_t low = 0u;
                            if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
                                err = "invalid low surrogate in JSON string";
                                return false;
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            err = "lone low surrogate in JSON string";
                            return false;
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default:
                        err = "invalid JSON escape character";
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(ch));
            }
            if (out.size() > kMaxJsonStringLen) {
                err = "JSON string exceeds max length";
                return false;
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    // Parses a raw RFC 8259 number token and reports whether it has fraction/exponent syntax.
    bool parse_number_token(std::string & token, bool & is_int_syntax, std::string & err) {
        skip_ws();
        const size_t start = pos_;
        is_int_syntax = true;
        if (pos_ < src_.size() && src_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= src_.size()) {
            err = "expected JSON number";
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            err = "invalid JSON number";
            return false;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_int_syntax = false;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                err = "invalid JSON fraction";
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_int_syntax = false;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                err = "invalid JSON exponent";
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }
        token.assign(src_.data() + start, pos_ - start);
        if (token.size() > 128u) {
            err = "JSON number token too long";
            return false;
        }
        return true;
    }

    bool parse_positive_i64(int64_t & out, std::string & err) {
        std::string tok;
        bool is_int = false;
        if (!parse_number_token(tok, is_int, err)) {
            return false;
        }
        if (!is_int || tok.empty() || tok[0] == '-') {
            err = "expected strictly positive integer";
            return false;
        }
        int64_t val = 0;
        const auto res = std::from_chars(tok.data(), tok.data() + tok.size(), val, 10);
        if (res.ec != std::errc() || res.ptr != tok.data() + tok.size() || val <= 0) {
            err = "integer out of positive int64 range";
            return false;
        }
        out = val;
        return true;
    }

    bool parse_positive_u32(uint32_t & out, std::string & err) {
        int64_t val = 0;
        if (!parse_positive_i64(val, err)) {
            return false;
        }
        if (val > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            err = "integer out of positive uint32 range";
            return false;
        }
        out = static_cast<uint32_t>(val);
        return true;
    }

    bool parse_finite_double(double & out, std::string & err) {
        std::string tok;
        bool is_int = false;
        if (!parse_number_token(tok, is_int, err)) {
            return false;
        }
        errno = 0;
        char * endptr = nullptr;
        const double val = std::strtod(tok.c_str(), &endptr);
        if (endptr != tok.c_str() + tok.size() || errno == ERANGE || !std::isfinite(val)) {
            err = "non-finite or out-of-range JSON number";
            return false;
        }
        out = val;
        return true;
    }

    bool consume_literal(const char * lit) noexcept {
        skip_ws();
        const size_t n = std::strlen(lit);
        if (pos_ + n <= src_.size() && std::memcmp(src_.data() + pos_, lit, n) == 0) {
            pos_ += n;
            return true;
        }
        return false;
    }

    bool skip_value(size_t depth, std::string & err) {
        if (depth > kMaxJsonDepth) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (eof()) {
            err = "unexpected end of JSON";
            return false;
        }
        const char ch = peek();
        if (ch == '"') {
            std::string tmp;
            return parse_string(tmp, err);
        }
        if (ch == '{') {
            ++pos_;
            skip_ws();
            if (consume('}')) {
                return true;
            }
            std::unordered_map<std::string, bool> seen;
            for (;;) {
                std::string k;
                if (!parse_string(k, err)) {
                    return false;
                }
                if (!seen.emplace(std::move(k), true).second) {
                    err = "duplicate JSON object key";
                    return false;
                }
                if (!consume(':')) {
                    err = "expected ':' in JSON object";
                    return false;
                }
                if (!skip_value(depth + 1u, err)) {
                    return false;
                }
                skip_ws();
                if (consume('}')) {
                    return true;
                }
                if (!consume(',')) {
                    err = "expected ',' or '}' in JSON object";
                    return false;
                }
            }
        }
        if (ch == '[') {
            ++pos_;
            skip_ws();
            if (consume(']')) {
                return true;
            }
            for (;;) {
                if (!skip_value(depth + 1u, err)) {
                    return false;
                }
                skip_ws();
                if (consume(']')) {
                    return true;
                }
                if (!consume(',')) {
                    err = "expected ',' or ']' in JSON array";
                    return false;
                }
            }
        }
        if (ch == 't') {
            if (consume_literal("true")) {
                return true;
            }
            err = "invalid JSON literal";
            return false;
        }
        if (ch == 'f') {
            if (consume_literal("false")) {
                return true;
            }
            err = "invalid JSON literal";
            return false;
        }
        if (ch == 'n') {
            if (consume_literal("null")) {
                return true;
            }
            err = "invalid JSON literal";
            return false;
        }
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            double tmp = 0.0;
            return parse_finite_double(tmp, err);
        }
        err = "unexpected character in JSON value";
        return false;
    }

private:
    const std::string & src_;
    size_t              pos_ = 0u;
};

inline bool read_file_no_symlink(const std::string & path, std::string & out, std::string & err) {
    out.clear();
    if (path.empty() || has_control_chars(path)) {
        err = "autotune db path is empty or contains control characters";
        return false;
    }
#if defined(_WIN32)
    std::error_code ec;
    const std::filesystem::path fsp = std::filesystem::u8path(path);
    const std::filesystem::file_status st = std::filesystem::symlink_status(fsp, ec);
    if (ec || !std::filesystem::exists(st)) {
        err = "autotune db file not found";
        return false;
    }
    if (std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st)) {
        err = "autotune db path must be a regular non-symlink file";
        return false;
    }
    const auto fsz = std::filesystem::file_size(fsp, ec);
    if (ec || fsz == 0u || fsz > kMaxDbFileBytes) {
        err = "autotune db file is empty or exceeds size limit";
        return false;
    }
    std::ifstream ifs(fsp, std::ios::binary);
    if (!ifs.is_open()) {
        err = "failed to open autotune db file";
        return false;
    }
    out.resize(static_cast<size_t>(fsz));
    if (!ifs.read(out.data(), static_cast<std::streamsize>(fsz))) {
        out.clear();
        err = "failed to read autotune db file";
        return false;
    }
    char extra = '\0';
    if (ifs.read(&extra, 1)) {
        out.clear();
        err = "autotune db file grew while reading";
        return false;
    }
    return true;
#else
    int flags = O_RDONLY;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
#ifdef O_NONBLOCK
    flags |= O_NONBLOCK;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        if (errno == ELOOP) {
            err = "refusing symlink autotune db path";
        } else {
            err = "failed to open autotune db file";
        }
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        err = "fstat failed on autotune db file";
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "autotune db path is not a regular file";
        return false;
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(kMaxDbFileBytes)) {
        ::close(fd);
        err = "autotune db file is empty or exceeds size limit";
        return false;
    }

    const size_t expected = static_cast<size_t>(st.st_size);
    out.reserve(expected);
    char buf[8192];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            ::close(fd);
            out.clear();
            err = "read failed on autotune db file";
            return false;
        }
        if (n == 0) {
            break;
        }
        if (out.size() + static_cast<size_t>(n) > kMaxDbFileBytes) {
            ::close(fd);
            out.clear();
            err = "autotune db file exceeds size limit";
            return false;
        }
        out.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    if (out.empty()) {
        err = "autotune db file is empty";
        return false;
    }
    return true;
#endif
}

inline bool parse_key_object(json_parser & p, query_key & q, std::string & err) {
    if (!p.consume('{')) {
        err = "entry.key must be an object";
        return false;
    }
    uint32_t seen_mask = 0u;
    if (p.consume('}')) {
        err = "entry.key is empty";
        return false;
    }
    for (;;) {
        std::string field;
        if (!p.parse_string(field, err)) {
            return false;
        }
        if (!p.consume(':')) {
            err = "expected ':' in entry.key";
            return false;
        }
        uint32_t bit = 0u;
        if (field == "gpu_vendor") {
            bit = 1u << 0;
            if (!p.parse_string(q.gpu_vendor, err) || !is_valid_key_str(q.gpu_vendor)) {
                err = "invalid entry.key.gpu_vendor";
                return false;
            }
        } else if (field == "device_id") {
            bit = 1u << 1;
            if (!p.parse_string(q.device_id, err) || !is_valid_key_str(q.device_id)) {
                err = "invalid entry.key.device_id";
                return false;
            }
        } else if (field == "driver_version") {
            bit = 1u << 2;
            if (!p.parse_string(q.driver_version, err) || !is_valid_key_str(q.driver_version)) {
                err = "invalid entry.key.driver_version";
                return false;
            }
        } else if (field == "op") {
            bit = 1u << 3;
            if (!p.parse_string(q.op, err) || !is_valid_key_str(q.op)) {
                err = "invalid entry.key.op";
                return false;
            }
        } else if (field == "quant") {
            bit = 1u << 4;
            if (!p.parse_string(q.quant, err) || !is_valid_key_str(q.quant)) {
                err = "invalid entry.key.quant";
                return false;
            }
        } else if (field == "kv_type") {
            bit = 1u << 5;
            if (!p.parse_string(q.kv_type, err) || !is_valid_key_str(q.kv_type)) {
                err = "invalid entry.key.kv_type";
                return false;
            }
        } else if (field == "m") {
            bit = 1u << 6;
            if (!p.parse_positive_i64(q.m, err)) {
                return false;
            }
        } else if (field == "n") {
            bit = 1u << 7;
            if (!p.parse_positive_i64(q.n, err)) {
                return false;
            }
        } else if (field == "k") {
            bit = 1u << 8;
            if (!p.parse_positive_i64(q.k, err)) {
                return false;
            }
        } else {
            err = "unexpected field in entry.key";
            return false;
        }
        if ((seen_mask & bit) != 0u) {
            err = "duplicate field in entry.key";
            return false;
        }
        seen_mask |= bit;
        p.skip_ws();
        if (p.consume('}')) {
            break;
        }
        if (!p.consume(',')) {
            err = "expected ',' or '}' in entry.key";
            return false;
        }
    }
    constexpr uint32_t kAllKeyFields = (1u << 9) - 1u;
    if (seen_mask != kAllKeyFields) {
        err = "entry.key missing required field(s)";
        return false;
    }
    return true;
}

inline bool parse_env_overrides(
    json_parser & p,
    std::vector<std::pair<std::string, std::string>> & out,
    std::string & err) {
    if (!p.consume('{')) {
        err = "config.env_overrides must be an object";
        return false;
    }
    out.clear();
    if (p.consume('}')) {
        return true;
    }
    std::unordered_map<std::string, bool> seen;
    for (;;) {
        std::string ek;
        std::string ev;
        if (!p.parse_string(ek, err)) {
            return false;
        }
        if (!is_valid_key_str(ek) || ek.find('=') != std::string::npos) {
            err = "invalid config.env_overrides key";
            return false;
        }
        if (!seen.emplace(ek, true).second) {
            err = "duplicate key in config.env_overrides";
            return false;
        }
        if (!p.consume(':')) {
            err = "expected ':' in config.env_overrides";
            return false;
        }
        if (!p.parse_string(ev, err) || has_control_chars(ev)) {
            err = "invalid config.env_overrides value";
            return false;
        }
        if (out.size() >= kMaxEnvOverrides) {
            err = "config.env_overrides exceeds max count";
            return false;
        }
        out.emplace_back(std::move(ek), std::move(ev));
        p.skip_ws();
        if (p.consume('}')) {
            break;
        }
        if (!p.consume(',')) {
            err = "expected ',' or '}' in config.env_overrides";
            return false;
        }
    }
    std::sort(out.begin(), out.end(),
              [](const auto & a, const auto & b) { return a.first < b.first; });
    return true;
}

inline bool parse_config_object(json_parser & p, config_hint & cfg, std::string & err) {
    if (!p.consume('{')) {
        err = "entry.config must be an object";
        return false;
    }
    if (p.consume('}')) {
        err = "entry.config must not be empty";
        return false;
    }
    std::unordered_map<std::string, bool> seen;
    for (;;) {
        std::string field;
        if (!p.parse_string(field, err) || !is_valid_key_str(field)) {
            err = "invalid key in entry.config";
            return false;
        }
        if (!seen.emplace(field, true).second) {
            err = "duplicate key in entry.config";
            return false;
        }
        if (!p.consume(':')) {
            err = "expected ':' in entry.config";
            return false;
        }
        if (field == "tile_bm") {
            if (!p.parse_positive_u32(cfg.tile_bm, err)) {
                return false;
            }
            cfg.has_tile_bm = true;
        } else if (field == "tile_bn") {
            if (!p.parse_positive_u32(cfg.tile_bn, err)) {
                return false;
            }
            cfg.has_tile_bn = true;
        } else if (field == "tile_bk") {
            if (!p.parse_positive_u32(cfg.tile_bk, err)) {
                return false;
            }
            cfg.has_tile_bk = true;
        } else if (field == "n_warps") {
            if (!p.parse_positive_u32(cfg.n_warps, err)) {
                return false;
            }
            cfg.has_n_warps = true;
        } else if (field == "split_k") {
            if (!p.parse_positive_u32(cfg.split_k, err)) {
                return false;
            }
            cfg.has_split_k = true;
        } else if (field == "pipeline_name") {
            if (!p.parse_string(cfg.pipeline_name, err) || !is_valid_key_str(cfg.pipeline_name)) {
                err = "invalid entry.config.pipeline_name";
                return false;
            }
        } else if (field == "env_overrides") {
            if (!parse_env_overrides(p, cfg.env_overrides, err)) {
                return false;
            }
        } else {
            if (!p.skip_value(2u, err)) {
                return false;
            }
        }
        p.skip_ws();
        if (p.consume('}')) {
            break;
        }
        if (!p.consume(',')) {
            err = "expected ',' or '}' in entry.config";
            return false;
        }
    }
    return true;
}

inline bool parse_entry_object(json_parser & p, db_entry & ent, std::string & err) {
    if (!p.consume('{')) {
        err = "autotune db entry must be an object";
        return false;
    }
    if (p.consume('}')) {
        err = "autotune db entry is empty";
        return false;
    }
    std::string verdict;
    uint32_t seen_mask = 0u;
    std::unordered_map<std::string, bool> seen_fields;
    for (;;) {
        std::string field;
        if (!p.parse_string(field, err)) {
            return false;
        }
        if (!seen_fields.emplace(field, true).second) {
            err = "duplicate field in autotune db entry";
            return false;
        }
        if (!p.consume(':')) {
            err = "expected ':' in autotune db entry";
            return false;
        }
        if (field == "key") {
            seen_mask |= (1u << 0);
            if (!parse_key_object(p, ent.key, err)) {
                return false;
            }
        } else if (field == "config") {
            seen_mask |= (1u << 1);
            if (!parse_config_object(p, ent.config, err)) {
                return false;
            }
        } else if (field == "verdict") {
            seen_mask |= (1u << 2);
            if (!p.parse_string(verdict, err)) {
                return false;
            }
        } else if (field == "baseline_us") {
            seen_mask |= (1u << 3);
            if (!p.parse_finite_double(ent.baseline_us, err) || !(ent.baseline_us > 0.0)) {
                err = "entry.baseline_us must be finite and > 0";
                return false;
            }
        } else if (field == "candidate_us") {
            seen_mask |= (1u << 4);
            if (!p.parse_finite_double(ent.candidate_us, err) || !(ent.candidate_us > 0.0)) {
                err = "entry.candidate_us must be finite and > 0";
                return false;
            }
        } else if (field == "receipt_sha256") {
            seen_mask |= (1u << 5);
            if (!p.parse_string(ent.receipt_sha256, err) || !is_valid_sha256_lower_hex(ent.receipt_sha256)) {
                err = "entry.receipt_sha256 must be 64-char lowercase hex";
                return false;
            }
        } else if (field == "commit") {
            seen_mask |= (1u << 6);
            if (!p.parse_string(ent.commit, err) || !is_valid_key_str(ent.commit)) {
                err = "invalid entry.commit";
                return false;
            }
        } else if (field == "recorded_at") {
            seen_mask |= (1u << 7);
            if (!p.parse_string(ent.recorded_at, err) || !is_valid_utc_timestamp(ent.recorded_at)) {
                err = "invalid entry.recorded_at UTC timestamp";
                return false;
            }
        } else if (field == "baseline_t_s" || field == "candidate_t_s") {
            p.skip_ws();
            if (p.peek() == 'n') {
                if (!p.consume_literal("null")) {
                    err = "invalid optional throughput literal";
                    return false;
                }
            } else {
                double ts = 0.0;
                if (!p.parse_finite_double(ts, err) || !(ts > 0.0)) {
                    err = "optional throughput must be null or finite > 0";
                    return false;
                }
            }
        } else if (field == "speedup_pct") {
            if (!p.parse_finite_double(ent.speedup_pct, err)) {
                return false;
            }
        } else {
            if (!p.skip_value(1u, err)) {
                return false;
            }
        }
        p.skip_ws();
        if (p.consume('}')) {
            break;
        }
        if (!p.consume(',')) {
            err = "expected ',' or '}' in autotune db entry";
            return false;
        }
    }
    constexpr uint32_t kRequiredEntryFields = (1u << 8) - 1u;
    if (seen_mask != kRequiredEntryFields) {
        err = "autotune db entry missing required field(s)";
        return false;
    }
    if (verdict != "WIN") {
        err = "refusing non-WIN autotune db entry";
        return false;
    }
    if (!(ent.candidate_us < ent.baseline_us)) {
        err = "WIN entry must have candidate_us < baseline_us";
        return false;
    }
    return true;
}

} // namespace detail

class ggml_vk_autotune_db {
public:
    static bool is_valid_key(const query_key & q) noexcept {
        return detail::is_valid_key_str(q.gpu_vendor) &&
               detail::is_valid_key_str(q.device_id) &&
               detail::is_valid_key_str(q.driver_version) &&
               detail::is_valid_key_str(q.op) &&
               detail::is_valid_key_str(q.quant) &&
               detail::is_valid_key_str(q.kv_type) &&
               q.m > 0 && q.n > 0 && q.k > 0;
    }

    static std::string format_db_key(const query_key & q) {
        std::string out;
        out.reserve(128u);
        out.push_back('[');
        detail::append_json_string_ascii(out, q.gpu_vendor);
        out.push_back(',');
        detail::append_json_string_ascii(out, q.device_id);
        out.push_back(',');
        detail::append_json_string_ascii(out, q.driver_version);
        out.push_back(',');
        detail::append_json_string_ascii(out, q.op);
        out.push_back(',');
        detail::append_json_string_ascii(out, q.quant);
        out.push_back(',');
        detail::append_json_string_ascii(out, q.kv_type);
        out.push_back(',');
        out.append(std::to_string(q.m));
        out.push_back(',');
        out.append(std::to_string(q.n));
        out.push_back(',');
        out.append(std::to_string(q.k));
        out.push_back(']');
        return out;
    }

    void clear() noexcept {
        loaded_ = false;
        entries_.clear();
        index_.clear();
    }

    bool is_loaded() const noexcept {
        return loaded_;
    }

    size_t size() const noexcept {
        return entries_.size();
    }

    bool load_from_json(const std::string & text, std::string & err_out) {
        clear();
        err_out.clear();
        if (text.empty() || text.size() > kMaxDbFileBytes) {
            err_out = "autotune db payload is empty or exceeds size limit";
            return false;
        }

        detail::json_parser p(text);
        if (!p.consume('{')) {
            err_out = "autotune db root must be a JSON object";
            return false;
        }
        if (p.consume('}')) {
            err_out = "autotune db root object is empty";
            return false;
        }

        bool has_schema  = false;
        bool has_entries = false;
        std::string schema;
        std::vector<db_entry> parsed_entries;
        std::unordered_map<std::string, size_t> parsed_index;
        std::unordered_map<std::string, bool> seen_root;

        for (;;) {
            std::string root_key;
            if (!p.parse_string(root_key, err_out)) {
                return false;
            }
            if (!seen_root.emplace(root_key, true).second) {
                err_out = "duplicate root key in autotune db";
                return false;
            }
            if (!p.consume(':')) {
                err_out = "expected ':' in autotune db root";
                return false;
            }
            if (root_key == "schema") {
                has_schema = true;
                if (!p.parse_string(schema, err_out)) {
                    return false;
                }
            } else if (root_key == "entries") {
                has_entries = true;
                if (!p.consume('{')) {
                    err_out = "autotune db 'entries' must be an object";
                    return false;
                }
                if (!p.consume('}')) {
                    for (;;) {
                        std::string map_key;
                        if (!p.parse_string(map_key, err_out)) {
                            return false;
                        }
                        if (!p.consume(':')) {
                            err_out = "expected ':' in autotune db entries";
                            return false;
                        }
                        if (parsed_entries.size() >= kMaxDbEntries) {
                            err_out = "autotune db exceeds maximum entry count";
                            return false;
                        }
                        db_entry ent;
                        if (!detail::parse_entry_object(p, ent, err_out)) {
                            return false;
                        }
                        const std::string canonical = format_db_key(ent.key);
                        if (map_key != canonical) {
                            err_out = "autotune db entry key does not match canonical key";
                            return false;
                        }
                        if (!parsed_index.emplace(canonical, parsed_entries.size()).second) {
                            err_out = "duplicate entry key in autotune db";
                            return false;
                        }
                        parsed_entries.push_back(std::move(ent));
                        p.skip_ws();
                        if (p.consume('}')) {
                            break;
                        }
                        if (!p.consume(',')) {
                            err_out = "expected ',' or '}' in autotune db entries";
                            return false;
                        }
                    }
                }
            } else {
                if (!p.skip_value(1u, err_out)) {
                    return false;
                }
            }
            p.skip_ws();
            if (p.consume('}')) {
                break;
            }
            if (!p.consume(',')) {
                err_out = "expected ',' or '}' in autotune db root";
                return false;
            }
        }

        p.skip_ws();
        if (!p.eof()) {
            err_out = "trailing data after autotune db JSON root";
            return false;
        }
        if (!has_schema || schema != kAutotuneDbSchema) {
            err_out = "autotune db schema mismatch";
            return false;
        }
        if (!has_entries) {
            err_out = "autotune db missing 'entries' object";
            return false;
        }

        entries_ = std::move(parsed_entries);
        index_   = std::move(parsed_index);
        loaded_  = true;
        return true;
    }

    bool load_from_file(const std::string & path, std::string & err_out) {
        clear();
        std::string text;
        if (!detail::read_file_no_symlink(path, text, err_out)) {
            return false;
        }
        return load_from_json(text, err_out);
    }

    const db_entry * lookup_exact(const query_key & q) const {
        if (!loaded_ || !is_valid_key(q)) {
            return nullptr;
        }
        const std::string key = format_db_key(q);
        const auto it = index_.find(key);
        if (it == index_.end() || it->second >= entries_.size()) {
            return nullptr;
        }
        return &entries_[it->second];
    }

    const db_entry * lookup_exact(
        const std::string & gpu_vendor,
        const std::string & device_id,
        const std::string & driver_version,
        const std::string & op,
        const std::string & quant,
        const std::string & kv_type,
        int64_t             m,
        int64_t             n,
        int64_t             k) const {
        query_key q;
        q.gpu_vendor     = gpu_vendor;
        q.device_id      = device_id;
        q.driver_version = driver_version;
        q.op             = op;
        q.quant          = quant;
        q.kv_type        = kv_type;
        q.m              = m;
        q.n              = n;
        q.k              = k;
        return lookup_exact(q);
    }

    const db_entry * lookup_with_op_fallback(
        const std::string & gpu_vendor,
        const std::string & device_id,
        const std::string & driver_version,
        const std::string & primary_op,
        const char *        fallback_op,
        const char *        quant,
        const char *        kv_type,
        int64_t             m,
        int64_t             n,
        int64_t             k,
        const char **       matched_op_out = nullptr) const {
        if (!loaded_ || quant == nullptr || kv_type == nullptr) {
            return nullptr;
        }
        const db_entry * hit = lookup_exact(
            gpu_vendor, device_id, driver_version, primary_op, quant, kv_type, m, n, k);
        if (hit != nullptr) {
            if (matched_op_out != nullptr) {
                *matched_op_out = primary_op.c_str();
            }
            return hit;
        }
        if (fallback_op != nullptr && fallback_op[0] != '\0' && primary_op != fallback_op) {
            hit = lookup_exact(
                gpu_vendor, device_id, driver_version, fallback_op, quant, kv_type, m, n, k);
            if (hit != nullptr) {
                if (matched_op_out != nullptr) {
                    *matched_op_out = fallback_op;
                }
                return hit;
            }
        }
        return nullptr;
    }

private:
    bool                                    loaded_ = false;
    std::vector<db_entry>                   entries_;
    std::unordered_map<std::string, size_t> index_;
};

// Fail-closed matmul dispatch override selector shared by ggml-vulkan.cpp and unit tests.
inline dispatch_override_result select_dispatch_override(
    const ggml_vk_autotune_db & db,
    const std::string &         vendor_slug,
    const std::string &         device_id_hex,
    const std::string &         driver_version_str,
    const std::string &         primary_op,
    const char *                fallback_op,
    const char *                quant,
    const char *                kv_type,
    int64_t                     m,
    int64_t                     n,
    int64_t                     k,
    bool                        is_honeykrisp,
    const tile_candidate *      candidates,
    uint32_t                    candidate_count,
    uint32_t                    default_idx,
    uint32_t                    max_split_k = 8u,
    dispatch_counters *         counters    = nullptr,
    bool                        count_hit   = true) {
    dispatch_override_result res {};
    if (candidate_count > 0u && default_idx >= candidate_count) {
        default_idx = candidate_count - 1u;
    }
    res.tile_idx = default_idx;

    if (!db.is_loaded() || quant == nullptr || kv_type == nullptr) {
        return res;
    }
    const char * matched_op = "";
    const db_entry * hit = db.lookup_with_op_fallback(
        vendor_slug, device_id_hex, driver_version_str,
        primary_op, fallback_op, quant, kv_type, m, n, k, &matched_op);
    if (hit == nullptr) {
        return res;
    }

    res.hit         = true;
    res.speedup_pct = hit->speedup_pct;
    res.matched_op  = matched_op;
    if (counters != nullptr && count_hit) {
        counters->autotune_hits.fetch_add(1u, std::memory_order_relaxed);
    }

    if (candidates != nullptr && candidate_count > 0u &&
        hit->config.has_tile_bm && hit->config.has_tile_bn) {
        for (uint32_t i = 0u; i < candidate_count; ++i) {
            if (!is_safe_tile_candidate(candidates[i], n, is_honeykrisp, quant)) {
                continue;
            }
            if (entry_matches_tile_dims(hit->config, candidates[i].wg_m, candidates[i].wg_n)) {
                res.tile_matched    = true;
                res.tile_idx        = i;
                res.tile_overridden = (i != default_idx);
                if (counters != nullptr && count_hit && res.tile_overridden) {
                    counters->autotune_applied.fetch_add(1u, std::memory_order_relaxed);
                }
                break;
            }
        }
    }

    if (hit->config.has_split_k) {
        res.has_split_k = true;
        if (is_valid_split_k_override(hit->config.split_k, k, max_split_k)) {
            res.split_k_valid = true;
            res.split_k       = hit->config.split_k;
        }
    }
    return res;
}

inline uint32_t select_split_k_override(
    const ggml_vk_autotune_db & db,
    const std::string &         vendor_slug,
    const std::string &         device_id_hex,
    const std::string &         driver_version_str,
    const std::string &         primary_op,
    const char *                fallback_op,
    const char *                quant,
    const char *                kv_type,
    int64_t                     m,
    int64_t                     n,
    int64_t                     k,
    uint32_t                    default_split_k,
    uint32_t                    max_split_k = 8u,
    dispatch_counters *         counters    = nullptr,
    bool *                      applied_out = nullptr) {
    if (applied_out != nullptr) {
        *applied_out = false;
    }
    if (!db.is_loaded() || quant == nullptr || kv_type == nullptr || max_split_k < 1u) {
        return default_split_k;
    }
    const db_entry * hit = db.lookup_with_op_fallback(
        vendor_slug, device_id_hex, driver_version_str,
        primary_op, fallback_op, quant, kv_type, m, n, k);
    if (hit == nullptr || !hit->config.has_split_k) {
        return default_split_k;
    }
    if (counters != nullptr && !(hit->config.has_tile_bm && hit->config.has_tile_bn)) {
        counters->autotune_hits.fetch_add(1u, std::memory_order_relaxed);
    }
    if (!is_valid_split_k_override(hit->config.split_k, k, max_split_k)) {
        return default_split_k;
    }
    if (hit->config.split_k != default_split_k) {
        if (counters != nullptr) {
            counters->autotune_applied.fetch_add(1u, std::memory_order_relaxed);
        }
        if (applied_out != nullptr) {
            *applied_out = true;
        }
    }
    return hit->config.split_k;
}

// KV-09: Fail-closed FlashAttention (FLASH_ATTN_EXT) autotune override selector.
// Enforces power-of-two tile geometry, coopmat1/scalar alignment, Honeykrisp AGX
// register-spill bans (Br <= 16 on coopmat1, short-KV split_k clamp), and non-empty
// KV splits. Caller additionally verifies exact device shared-memory support.
struct fa_dispatch_override {
    bool     hit              = false;
    bool     tile_overridden  = false;
    uint32_t block_rows       = 0u;
    uint32_t block_cols       = 0u;
    bool     has_split_k      = false;
    bool     split_k_valid    = false;
    uint32_t split_k          = 1u;
    double   speedup_pct      = 0.0;
};

inline bool is_pow2_u32(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

inline bool is_safe_fa_tile_override(
    uint32_t tile_br,
    uint32_t tile_bc,
    bool     is_coopmat1,
    bool     is_coopmat2,
    bool     is_honeykrisp,
    uint32_t n_rows,
    uint32_t row_split) noexcept {
    if (!is_pow2_u32(tile_br) || !is_pow2_u32(tile_bc)) {
        return false;
    }
    if (tile_bc < 16u || tile_bc > 64u) {
        return false;
    }
    if (is_coopmat2) {
        return (tile_br == 32u || tile_br == 64u) && (tile_bc == 32u || tile_bc == 64u);
    }
    if (is_coopmat1) {
        // AGX 0x6f coopmat1 Br=32 spills registers (AGENTS.md Section 5); cap at Br=16.
        if (is_honeykrisp && tile_br > 16u) {
            return false;
        }
        return (tile_br == 16u || tile_br == 32u) && (tile_bc == 16u || tile_bc == 32u || tile_bc == 64u);
    }
    // Scalar path: Br in [1, 16], Bc in {32, 64}, Br >= max(1, row_split) for n_rows > 1.
    if (n_rows <= 1u) {
        return tile_br == 1u && (tile_bc == 32u || tile_bc == 64u);
    }
    const uint32_t min_br = std::max(1u, row_split);
    return tile_br >= min_br && tile_br <= 16u && (tile_bc == 32u || tile_bc == 64u);
}

inline bool is_valid_fa_split_k_override(
    uint32_t split_k,
    uint32_t n_kv,
    uint32_t block_cols,
    uint32_t max_split_k,
    bool     is_honeykrisp,
    bool     is_short_q_agx) noexcept {
    if (split_k < 1u || split_k > max_split_k || block_cols == 0u || n_kv == 0u) {
        return false;
    }
    if (split_k == 1u) {
        return true;
    }
    const uint32_t kv_blocks = (n_kv + block_cols - 1u) / block_cols;
    if (split_k > kv_blocks) {
        return false;
    }
    if (is_honeykrisp && is_short_q_agx) {
        const uint32_t useful_splits = std::max(1u, kv_blocks / 4u);
        if (split_k > useful_splits) {
            return false;
        }
    }
    return true;
}

inline fa_dispatch_override select_fa_dispatch_override(
    const ggml_vk_autotune_db & db,
    const std::string &         vendor_slug,
    const std::string &         device_id_hex,
    const std::string &         driver_version_str,
    const char *                k_type_name,
    const char *                v_type_name,
    int64_t                     n_rows,
    int64_t                     n_kv,
    int64_t                     hsk,
    bool                        is_coopmat1,
    bool                        is_coopmat2,
    bool                        is_honeykrisp,
    bool                        is_short_q_agx,
    uint32_t                    default_br,
    uint32_t                    default_bc,
    uint32_t                    row_split,
    uint32_t                    default_split_k,
    uint32_t                    max_split_k = 32u,
    dispatch_counters *         counters    = nullptr) {
    fa_dispatch_override res {};
    res.block_rows = default_br;
    res.block_cols = default_bc;
    res.split_k    = default_split_k;

    if (!db.is_loaded() || k_type_name == nullptr || v_type_name == nullptr ||
        n_rows <= 0 || n_kv <= 0 || hsk <= 0) {
        return res;
    }

    const db_entry * hit = db.lookup_with_op_fallback(
        vendor_slug, device_id_hex, driver_version_str,
        "FLASH_ATTN_EXT", "flash_attn",
        k_type_name, v_type_name,
        n_rows, n_kv, hsk);
    if (hit == nullptr) {
        return res;
    }

    res.hit         = true;
    res.speedup_pct = hit->speedup_pct;
    if (counters != nullptr) {
        counters->autotune_hits.fetch_add(1u, std::memory_order_relaxed);
    }

    if (hit->config.has_tile_bm && hit->config.has_tile_bn &&
        is_safe_fa_tile_override(
            hit->config.tile_bm, hit->config.tile_bn,
            is_coopmat1, is_coopmat2, is_honeykrisp,
            static_cast<uint32_t>(n_rows), row_split)) {
        res.block_rows      = hit->config.tile_bm;
        res.block_cols      = hit->config.tile_bn;
        res.tile_overridden = (res.block_rows != default_br || res.block_cols != default_bc);
    }

    if (hit->config.has_split_k) {
        res.has_split_k = true;
        if (is_valid_fa_split_k_override(
                hit->config.split_k,
                static_cast<uint32_t>(n_kv),
                res.block_cols,
                max_split_k,
                is_honeykrisp,
                is_short_q_agx)) {
            res.split_k_valid = true;
            res.split_k       = hit->config.split_k;
        }
    }

    if (counters != nullptr && (res.tile_overridden || (res.split_k_valid && res.split_k != default_split_k))) {
        counters->autotune_applied.fetch_add(1u, std::memory_order_relaxed);
    }
    return res;
}

} // namespace ggml_vk_autotune
