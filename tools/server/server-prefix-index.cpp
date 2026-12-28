#include "server-prefix-index.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

constexpr uint8_t k_index_magic[8] = { 'S', 'R', 'P', 'I', '0', '0', '0', '1' };
constexpr size_t  k_header_size    = 32; // magic(8) + version(4) + flags(4) + next_tick(8) + entry_count(4) + reserved(4)
constexpr size_t  k_trailer_size   = 32; // SHA-256 over [0, file_size - 32)
constexpr size_t  k_entry_fixed_sz = 32 * 4 + 8 * 5 + 2; // 4 hashes + 5 u64 + u16 filename_len = 170

std::atomic<uint64_t> g_tmp_seq{0};

// Self-contained FIPS 180-4 SHA-256 so this unit compiles standalone with zero external deps.
struct sha256_ctx {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t bit_len = 0;
    uint8_t  buf[64] = {};
    size_t   buf_len = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    static uint32_t read_be32(const uint8_t * p) {
        return (uint32_t(p[0]) << 24) |
               (uint32_t(p[1]) << 16) |
               (uint32_t(p[2]) << 8)  |
               uint32_t(p[3]);
    }

    static void write_be32(uint8_t * p, uint32_t v) {
        p[0] = uint8_t((v >> 24) & 0xffu);
        p[1] = uint8_t((v >> 16) & 0xffu);
        p[2] = uint8_t((v >> 8)  & 0xffu);
        p[3] = uint8_t(v & 0xffu);
    }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            w[i] = read_be32(block + i * 4);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];
        uint32_t e = state[4];
        uint32_t f = state[5];
        uint32_t g = state[6];
        uint32_t h = state[7];

        for (size_t i = 0; i < 64; ++i) {
            const uint32_t S1  = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch  = (e & f) ^ ((~e) & g);
            const uint32_t t1  = h + S1 + ch + k[i] + w[i];
            const uint32_t S0  = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2  = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(const void * data, size_t len) {
        if (len == 0) {
            return;
        }
        const auto * p = static_cast<const uint8_t *>(data);
        bit_len += static_cast<uint64_t>(len) * 8u;

        size_t offset = 0;
        if (buf_len > 0) {
            const size_t take = std::min(64 - buf_len, len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            offset += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (offset + 64 <= len) {
            compress(p + offset);
            offset += 64;
        }
        if (offset < len) {
            buf_len = len - offset;
            std::memcpy(buf, p + offset, buf_len);
        }
    }

    void update_u64_le(uint64_t v) {
        uint8_t b[8];
        for (size_t i = 0; i < 8; ++i) {
            b[i] = uint8_t((v >> (i * 8u)) & 0xffu);
        }
        update(b, sizeof(b));
    }

    server_prefix_index::hash_t finalize() {
        uint8_t pad[64] = {};
        pad[0] = 0x80u;
        const size_t pad_len = (buf_len < 56) ? (56 - buf_len) : (120 - buf_len);
        const uint64_t total_bits = bit_len;
        update(pad, pad_len);

        uint8_t len_be[8];
        for (size_t i = 0; i < 8; ++i) {
            len_be[i] = uint8_t((total_bits >> ((7 - i) * 8u)) & 0xffu);
        }
        // Append length directly without mutating bit_len.
        std::memcpy(buf + buf_len, len_be, 8);
        compress(buf);

        server_prefix_index::hash_t out = {};
        for (size_t i = 0; i < 8; ++i) {
            write_be32(out.data() + i * 4, state[i]);
        }
        return out;
    }
};

uint64_t current_pid() {
#ifdef _WIN32
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(getpid());
#endif
}

bool eviction_less(const server_prefix_index::entry & a, const server_prefix_index::entry & b) {
    if (a.hit_cost_score != b.hit_cost_score) {
        return a.hit_cost_score < b.hit_cost_score;
    }
    if (a.last_used_tick != b.last_used_tick) {
        return a.last_used_tick < b.last_used_tick;
    }
    if (a.prefix_len != b.prefix_len) {
        return a.prefix_len < b.prefix_len;
    }
    return a.slot_filename < b.slot_filename;
}

bool write_file_atomic(const std::filesystem::path & path, const std::vector<uint8_t> & bytes) {
    if (path.empty()) {
        return false;
    }
    const std::filesystem::path parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    const uint64_t pid = current_pid();

#ifdef _WIN32
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path tmp_path = path.string() + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);

        HANDLE h = CreateFileW(
                tmp_path.c_str(),
                GENERIC_WRITE,
                0,
                nullptr,
                CREATE_NEW,
                FILE_ATTRIBUTE_NORMAL,
                nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_FILE_EXISTS) {
                continue;
            }
            return false;
        }

        size_t written = 0;
        bool ok = true;
        while (written < bytes.size()) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes.size() - written, 1u << 24));
            DWORD out = 0;
            if (!WriteFile(h, bytes.data() + written, chunk, &out, nullptr) || out == 0) {
                ok = false;
                break;
            }
            written += out;
        }
        if (ok && !FlushFileBuffers(h)) {
            ok = false;
        }
        if (!CloseHandle(h)) {
            ok = false;
        }
        if (!ok) {
            DeleteFileW(tmp_path.c_str());
            return false;
        }
        if (!MoveFileExW(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            DeleteFileW(tmp_path.c_str());
            return false;
        }
        return true;
    }
    return false;
#else
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path tmp_path = path.string() + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);

        int fd = -1;
        do {
            fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        } while (fd < 0 && errno == EINTR);

        if (fd < 0) {
            if (errno == EEXIST) {
                continue;
            }
            return false;
        }

        size_t written = 0;
        bool ok = true;
        while (written < bytes.size()) {
            const ssize_t n = write(fd, bytes.data() + written, bytes.size() - written);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                ok = false;
                break;
            }
            if (n == 0) {
                ok = false;
                break;
            }
            written += static_cast<size_t>(n);
        }

        if (ok) {
            int rc = 0;
            do {
                rc = fsync(fd);
            } while (rc < 0 && errno == EINTR);
            if (rc != 0) {
                ok = false;
            }
        }

        int close_rc = 0;
        do {
            close_rc = close(fd);
        } while (close_rc < 0 && errno == EINTR);
        if (close_rc != 0) {
            ok = false;
        }

        if (!ok) {
            unlink(tmp_path.c_str());
            return false;
        }

        if (rename(tmp_path.c_str(), path.c_str()) != 0) {
            unlink(tmp_path.c_str());
            return false;
        }

        // Best-effort directory fsync so the renamed entry survives power loss.
        int dir_fd = -1;
        do {
            dir_fd = open(parent.c_str(), O_RDONLY | O_DIRECTORY);
        } while (dir_fd < 0 && errno == EINTR);
        if (dir_fd >= 0) {
            int rc = 0;
            do {
                rc = fsync(dir_fd);
            } while (rc < 0 && errno == EINTR);
            do {
                rc = close(dir_fd);
            } while (rc < 0 && errno == EINTR);
        }
        return true;
    }
    return false;
#endif
}

server_prefix_index::status read_file_bounded(
        const std::filesystem::path & path,
        uint64_t max_bytes,
        std::vector<uint8_t> & out) {
    out.clear();
    if (path.empty()) {
        return server_prefix_index::status::io_error;
    }
#ifdef _WIN32
    HANDLE h = CreateFileW(
            path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return server_prefix_index::status::io_error;
    }
    LARGE_INTEGER sz = {};
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0) {
        CloseHandle(h);
        return server_prefix_index::status::io_error;
    }
    const uint64_t file_size = static_cast<uint64_t>(sz.QuadPart);
    if (file_size > max_bytes) {
        CloseHandle(h);
        return server_prefix_index::status::corrupt_format;
    }
    out.resize(static_cast<size_t>(file_size));
    size_t offset = 0;
    while (offset < out.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(out.size() - offset, 1u << 24));
        DWORD n = 0;
        if (!ReadFile(h, out.data() + offset, chunk, &n, nullptr) || n == 0) {
            CloseHandle(h);
            out.clear();
            return server_prefix_index::status::io_error;
        }
        offset += n;
    }
    CloseHandle(h);
    return server_prefix_index::status::ok;
#else
    int fd = -1;
    do {
        fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        return server_prefix_index::status::io_error;
    }

    struct stat st = {};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return server_prefix_index::status::io_error;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (file_size > max_bytes) {
        close(fd);
        return server_prefix_index::status::corrupt_format;
    }

    out.resize(static_cast<size_t>(file_size));
    size_t offset = 0;
    while (offset < out.size()) {
        const ssize_t n = read(fd, out.data() + offset, out.size() - offset);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            out.clear();
            return server_prefix_index::status::io_error;
        }
        if (n == 0) {
            break;
        }
        offset += static_cast<size_t>(n);
    }
    close(fd);
    if (offset != out.size()) {
        out.clear();
        return server_prefix_index::status::truncated_file;
    }
    return server_prefix_index::status::ok;
#endif
}

} // namespace

server_prefix_index::server_prefix_index(uint64_t max_bytes)
    : max_bytes_(max_bytes) {}

const char * server_prefix_index::status_to_str(status s) {
    switch (s) {
        case status::ok:                return "ok";
        case status::not_found:         return "not_found";
        case status::corrupt_format:    return "corrupt_format";
        case status::truncated_file:    return "truncated_file";
        case status::version_mismatch:  return "version_mismatch";
        case status::checksum_mismatch: return "checksum_mismatch";
        case status::invalid_filename:  return "invalid_filename";
        case status::invalid_entry:     return "invalid_entry";
        case status::io_error:          return "io_error";
        case status::oversized_entry:   return "oversized_entry";
    }
    return "unknown";
}

size_t server_prefix_index::hash_t_hasher::operator()(const hash_t & h) const noexcept {
    size_t out = 0;
    std::memcpy(&out, h.data(), std::min(sizeof(out), h.size()));
    return out;
}

server_prefix_index::hash_t server_prefix_index::hash_bytes(const void * data, size_t len) {
    sha256_ctx ctx;
    if (data != nullptr && len > 0) {
        ctx.update(data, len);
    }
    return ctx.finalize();
}

server_prefix_index::hash_t server_prefix_index::hash_string(const std::string & s) {
    return hash_bytes(s.data(), s.size());
}

server_prefix_index::hash_t server_prefix_index::hash_tokens(const int32_t * tokens, size_t count) {
    static constexpr char k_domain[] = "SV06-TOK-V1";
    sha256_ctx ctx;
    ctx.update(k_domain, sizeof(k_domain) - 1);
    ctx.update_u64_le(static_cast<uint64_t>(count));
    if (tokens != nullptr && count > 0) {
        uint8_t buf[64];
        size_t i = 0;
        while (i < count) {
            const size_t n = std::min<size_t>(count - i, sizeof(buf) / 4);
            for (size_t j = 0; j < n; ++j) {
                const uint32_t v = static_cast<uint32_t>(tokens[i + j]);
                buf[j * 4 + 0] = uint8_t(v & 0xffu);
                buf[j * 4 + 1] = uint8_t((v >> 8) & 0xffu);
                buf[j * 4 + 2] = uint8_t((v >> 16) & 0xffu);
                buf[j * 4 + 3] = uint8_t((v >> 24) & 0xffu);
            }
            ctx.update(buf, n * 4);
            i += n;
        }
    }
    return ctx.finalize();
}

server_prefix_index::hash_t server_prefix_index::hash_tokens(const std::vector<int32_t> & tokens) {
    return hash_tokens(tokens.data(), tokens.size());
}

std::string server_prefix_index::hash_to_hex(const hash_t & h) {
    static constexpr char k_hex[] = "0123456789abcdef";
    std::string out;
    out.resize(h.size() * 2);
    for (size_t i = 0; i < h.size(); ++i) {
        out[i * 2 + 0] = k_hex[(h[i] >> 4) & 0x0fu];
        out[i * 2 + 1] = k_hex[h[i] & 0x0fu];
    }
    return out;
}

server_prefix_index::hash_t server_prefix_index::compute_composite_key(
        const fingerprint & fp,
        const hash_t & prefix_token_hash,
        uint64_t prefix_len) {
    static constexpr char k_domain[] = "SV06-KEY-V1";
    sha256_ctx ctx;
    ctx.update(k_domain, sizeof(k_domain) - 1);
    ctx.update(fp.model.data(), fp.model.size());
    ctx.update(fp.kv_policy.data(), fp.kv_policy.size());
    ctx.update(fp.rope.data(), fp.rope.size());
    ctx.update(prefix_token_hash.data(), prefix_token_hash.size());
    ctx.update_u64_le(prefix_len);
    return ctx.finalize();
}

double server_prefix_index::compute_hit_cost_score(
        uint64_t prefix_len,
        uint64_t hit_count,
        uint64_t byte_size) {
    const double tokens_saved = static_cast<double>(prefix_len) *
                                static_cast<double>(hit_count > 0 ? hit_count : 1u);
    const double denom = static_cast<double>(byte_size > 0 ? byte_size : 1u);
    return tokens_saved / denom;
}

bool server_prefix_index::is_valid_slot_filename(const std::string & filename) {
    if (filename.empty() || filename.size() > k_max_filename_len) {
        return false;
    }
    if (filename == "." || filename == "..") {
        return false;
    }
    if (filename.find("..") != std::string::npos) {
        return false;
    }
    for (char ch : filename) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (ch == '/' || ch == '\\' || ch == '\0' || ch == ':') {
            return false;
        }
        if (uc < 0x20u || uc == 0x7fu) {
            return false;
        }
    }
    return true;
}

void server_prefix_index::append_u16_le(std::vector<uint8_t> & buf, uint16_t v) {
    buf.push_back(uint8_t(v & 0xffu));
    buf.push_back(uint8_t((v >> 8) & 0xffu));
}

void server_prefix_index::append_u32_le(std::vector<uint8_t> & buf, uint32_t v) {
    for (size_t i = 0; i < 4; ++i) {
        buf.push_back(uint8_t((v >> (i * 8u)) & 0xffu));
    }
}

void server_prefix_index::append_u64_le(std::vector<uint8_t> & buf, uint64_t v) {
    for (size_t i = 0; i < 8; ++i) {
        buf.push_back(uint8_t((v >> (i * 8u)) & 0xffu));
    }
}

bool server_prefix_index::read_u16_le(const uint8_t * data, size_t len, size_t & offset, uint16_t & out) {
    if (len < offset || len - offset < 2) {
        return false;
    }
    out = uint16_t(data[offset]) | (uint16_t(data[offset + 1]) << 8);
    offset += 2;
    return true;
}

bool server_prefix_index::read_u32_le(const uint8_t * data, size_t len, size_t & offset, uint32_t & out) {
    if (len < offset || len - offset < 4) {
        return false;
    }
    out = 0;
    for (size_t i = 0; i < 4; ++i) {
        out |= uint32_t(data[offset + i]) << (i * 8u);
    }
    offset += 4;
    return true;
}

bool server_prefix_index::read_u64_le(const uint8_t * data, size_t len, size_t & offset, uint64_t & out) {
    if (len < offset || len - offset < 8) {
        return false;
    }
    out = 0;
    for (size_t i = 0; i < 8; ++i) {
        out |= uint64_t(data[offset + i]) << (i * 8u);
    }
    offset += 8;
    return true;
}

std::string server_prefix_index::make_fp_key(const fingerprint & fp) {
    std::string out;
    out.reserve(fp.model.size() + fp.kv_policy.size() + fp.rope.size());
    out.append(reinterpret_cast<const char *>(fp.model.data()), fp.model.size());
    out.append(reinterpret_cast<const char *>(fp.kv_policy.data()), fp.kv_policy.size());
    out.append(reinterpret_cast<const char *>(fp.rope.data()), fp.rope.size());
    return out;
}

void server_prefix_index::add_prefix_len_unlocked(const fingerprint & fp, uint64_t prefix_len) {
    fp_prefix_lens_[make_fp_key(fp)][prefix_len] += 1;
}

void server_prefix_index::remove_prefix_len_unlocked(const fingerprint & fp, uint64_t prefix_len) {
    const std::string fp_key = make_fp_key(fp);
    auto fp_it = fp_prefix_lens_.find(fp_key);
    if (fp_it == fp_prefix_lens_.end()) {
        return;
    }
    auto len_it = fp_it->second.find(prefix_len);
    if (len_it == fp_it->second.end()) {
        return;
    }
    if (len_it->second <= 1) {
        fp_it->second.erase(len_it);
        if (fp_it->second.empty()) {
            fp_prefix_lens_.erase(fp_it);
        }
    } else {
        --len_it->second;
    }
}

void server_prefix_index::clear_unlocked(std::vector<std::string> * removed) {
    if (removed != nullptr) {
        removed->clear();
        removed->reserve(map_.size());
        for (const auto & kv : map_) {
            removed->push_back(kv.second.slot_filename);
        }
        std::sort(removed->begin(), removed->end());
    }
    map_.clear();
    filenames_.clear();
    fp_prefix_lens_.clear();
    cur_bytes_ = 0;
    tick_      = 0;
}

std::vector<std::string> server_prefix_index::evict_to_budget_unlocked(
        uint64_t incoming_bytes,
        const std::string * exclude_filename) {
    std::vector<std::string> evicted;
    if (max_bytes_ == 0) {
        return evicted;
    }
    while (!map_.empty() && (cur_bytes_ > max_bytes_ || incoming_bytes > max_bytes_ - cur_bytes_)) {
        auto victim = map_.end();
        for (auto it = map_.begin(); it != map_.end(); ++it) {
            if (victim == map_.end() || eviction_less(it->second, victim->second)) {
                victim = it;
            }
        }
        if (victim == map_.end()) {
            break;
        }
        if (exclude_filename == nullptr || victim->second.slot_filename != *exclude_filename) {
            evicted.push_back(victim->second.slot_filename);
        }
        filenames_.erase(victim->second.slot_filename);
        remove_prefix_len_unlocked(victim->second.key_fp, victim->second.prefix_len);
        cur_bytes_ -= victim->second.byte_size;
        map_.erase(victim);
    }
    return evicted;
}

server_prefix_index::insert_result server_prefix_index::insert(const entry & e) {
    insert_result res;
    if (e.prefix_len == 0) {
        res.code = status::invalid_entry;
        return res;
    }
    if (!is_valid_slot_filename(e.slot_filename)) {
        res.code = status::invalid_filename;
        return res;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (max_bytes_ > 0 && e.byte_size > max_bytes_) {
        res.code = status::oversized_entry;
        return res;
    }

    const hash_t key = compute_composite_key(e.key_fp, e.prefix_token_hash, e.prefix_len);

    // Reject filename aliasing across distinct composite keys so eviction cannot
    // unlink a slot file that is still referenced by another entry.
    const auto fn_it = filenames_.find(e.slot_filename);
    if (fn_it != filenames_.end() && fn_it->second != key) {
        res.code = status::invalid_entry;
        return res;
    }

    auto existing = map_.find(key);
    std::string replaced_old_filename;
    if (existing != map_.end()) {
        if (existing->second.slot_filename != e.slot_filename) {
            replaced_old_filename = existing->second.slot_filename;
        }
        filenames_.erase(existing->second.slot_filename);
        remove_prefix_len_unlocked(existing->second.key_fp, existing->second.prefix_len);
        cur_bytes_ -= existing->second.byte_size;
        map_.erase(existing);
        res.replaced = true;
    }

    if (cur_bytes_ > std::numeric_limits<uint64_t>::max() - e.byte_size) {
        res.code = status::oversized_entry;
        return res;
    }

    res.evicted_filenames = evict_to_budget_unlocked(e.byte_size, &e.slot_filename);
    if (!replaced_old_filename.empty()) {
        res.evicted_filenames.push_back(std::move(replaced_old_filename));
    }

    entry stored = e;
    stored.last_used_tick = ++tick_;
    stored.hit_cost_score = compute_hit_cost_score(stored.prefix_len, stored.hit_count, stored.byte_size);

    add_prefix_len_unlocked(stored.key_fp, stored.prefix_len);
    filenames_.emplace(stored.slot_filename, key);
    map_.emplace(key, std::move(stored));
    cur_bytes_ += e.byte_size;
    res.inserted = true;
    res.code     = status::ok;
    return res;
}

server_prefix_index::status server_prefix_index::lookup_exact(
        const fingerprint & fp,
        const hash_t & prefix_token_hash,
        uint64_t prefix_len,
        const int32_t * query_tokens,
        size_t query_len,
        const verify_prefix_fn & verify_fn,
        entry & out_entry) {
    if (!verify_fn || prefix_len == 0) {
        return status::invalid_entry;
    }
    if (query_tokens == nullptr && query_len > 0) {
        return status::invalid_entry;
    }
    if (query_len < prefix_len) {
        return status::not_found;
    }

    const hash_t key = compute_composite_key(fp, prefix_token_hash, prefix_len);

    std::lock_guard<std::mutex> lock(mutex_);
    auto it = map_.find(key);
    if (it == map_.end()) {
        return status::not_found;
    }
    if (it->second.key_fp != fp ||
        it->second.prefix_len != prefix_len ||
        it->second.prefix_token_hash != prefix_token_hash) {
        return status::not_found;
    }
    if (!verify_fn(it->second, query_tokens, query_len)) {
        return status::not_found;
    }

    ++it->second.hit_count;
    it->second.last_used_tick = ++tick_;
    it->second.hit_cost_score = compute_hit_cost_score(
            it->second.prefix_len, it->second.hit_count, it->second.byte_size);
    out_entry = it->second;
    return status::ok;
}

server_prefix_index::status server_prefix_index::lookup_longest(
        const fingerprint & fp,
        const int32_t * query_tokens,
        size_t query_len,
        const verify_prefix_fn & verify_fn,
        entry & out_entry) {
    if (!verify_fn) {
        return status::invalid_entry;
    }
    if (query_tokens == nullptr || query_len == 0) {
        return status::not_found;
    }

    const std::string fp_key = make_fp_key(fp);
    std::vector<uint64_t> active_lens;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto fp_it = fp_prefix_lens_.find(fp_key);
        if (fp_it == fp_prefix_lens_.end() || fp_it->second.empty()) {
            return status::not_found;
        }
        // Map is ordered descending via std::greater<uint64_t>, so lower_bound(query_len)
        // starts at the largest active prefix_len <= query_len.
        for (auto it = fp_it->second.lower_bound(query_len); it != fp_it->second.end(); ++it) {
            if (it->first > 0 && it->second > 0) {
                active_lens.push_back(it->first);
            }
        }
    }
    if (active_lens.empty()) {
        return status::not_found;
    }

    for (uint64_t len : active_lens) {
        const hash_t h   = hash_tokens(query_tokens, static_cast<size_t>(len));
        const hash_t key = compute_composite_key(fp, h, len);

        entry cand;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = map_.find(key);
            if (it == map_.end()) {
                continue;
            }
            if (it->second.key_fp != fp ||
                it->second.prefix_len != len ||
                it->second.prefix_token_hash != h) {
                continue;
            }
            cand = it->second;
        }

        // Release mutex_ before verify_fn so disk open/fstat/read never stalls concurrent slots.
        if (!verify_fn(cand, query_tokens, query_len)) {
            continue;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        auto it = map_.find(key);
        if (it == map_.end() ||
            it->second.slot_filename != cand.slot_filename ||
            it->second.key_fp != fp ||
            it->second.prefix_len != len ||
            it->second.prefix_token_hash != h) {
            // Entry was evicted or replaced while verify_fn ran without the lock.
            continue;
        }

        ++it->second.hit_count;
        it->second.last_used_tick = ++tick_;
        it->second.hit_cost_score = compute_hit_cost_score(
                it->second.prefix_len, it->second.hit_count, it->second.byte_size);
        out_entry = it->second;
        return status::ok;
    }

    return status::not_found;
}

server_prefix_index::status server_prefix_index::lookup_longest(
        const fingerprint & fp,
        const std::vector<int32_t> & query_tokens,
        const verify_prefix_fn & verify_fn,
        entry & out_entry) {
    return lookup_longest(fp, query_tokens.data(), query_tokens.size(), verify_fn, out_entry);
}

server_prefix_index::status server_prefix_index::remove(
        const fingerprint & fp,
        const hash_t & prefix_token_hash,
        uint64_t prefix_len,
        std::string * removed_filename) {
    const hash_t key = compute_composite_key(fp, prefix_token_hash, prefix_len);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = map_.find(key);
    if (it == map_.end()) {
        return status::not_found;
    }
    if (removed_filename != nullptr) {
        *removed_filename = it->second.slot_filename;
    }
    filenames_.erase(it->second.slot_filename);
    remove_prefix_len_unlocked(it->second.key_fp, it->second.prefix_len);
    cur_bytes_ -= it->second.byte_size;
    map_.erase(it);
    return status::ok;
}

std::vector<std::string> server_prefix_index::clear() {
    std::vector<std::string> removed;
    std::lock_guard<std::mutex> lock(mutex_);
    clear_unlocked(&removed);
    return removed;
}

std::vector<std::string> server_prefix_index::set_max_bytes(uint64_t max_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_bytes_ = max_bytes;
    return evict_to_budget_unlocked(0, nullptr);
}

server_prefix_index::status server_prefix_index::save(const std::filesystem::path & path) const {
    if (path.empty()) {
        return status::io_error;
    }

    std::vector<uint8_t> buf;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (map_.size() > k_max_entries_on_disk) {
            return status::corrupt_format;
        }

        std::vector<const entry *> sorted;
        sorted.reserve(map_.size());
        size_t est_size = k_header_size + k_trailer_size;
        for (const auto & kv : map_) {
            if (!is_valid_slot_filename(kv.second.slot_filename)) {
                return status::invalid_filename;
            }
            sorted.push_back(&kv.second);
            est_size += k_entry_fixed_sz + kv.second.slot_filename.size();
        }
        std::sort(sorted.begin(), sorted.end(), [](const entry * a, const entry * b) {
            return a->slot_filename < b->slot_filename;
        });

        buf.reserve(est_size);
        buf.insert(buf.end(), k_index_magic, k_index_magic + sizeof(k_index_magic));
        append_u32_le(buf, k_format_version);
        append_u32_le(buf, 0u); // flags
        append_u64_le(buf, tick_);
        append_u32_le(buf, static_cast<uint32_t>(sorted.size()));
        append_u32_le(buf, 0u); // reserved

        for (const entry * e : sorted) {
            buf.insert(buf.end(), e->key_fp.model.begin(), e->key_fp.model.end());
            buf.insert(buf.end(), e->key_fp.kv_policy.begin(), e->key_fp.kv_policy.end());
            buf.insert(buf.end(), e->key_fp.rope.begin(), e->key_fp.rope.end());
            buf.insert(buf.end(), e->prefix_token_hash.begin(), e->prefix_token_hash.end());
            append_u64_le(buf, e->prefix_len);
            append_u64_le(buf, e->hit_count);
            append_u64_le(buf, e->last_used_tick);
            append_u64_le(buf, e->byte_size);
            uint64_t score_bits = 0;
            static_assert(sizeof(double) == sizeof(uint64_t), "IEEE-754 double expected");
            std::memcpy(&score_bits, &e->hit_cost_score, sizeof(score_bits));
            append_u64_le(buf, score_bits);
            append_u16_le(buf, static_cast<uint16_t>(e->slot_filename.size()));
            buf.insert(buf.end(), e->slot_filename.begin(), e->slot_filename.end());
        }

        const hash_t digest = hash_bytes(buf.data(), buf.size());
        buf.insert(buf.end(), digest.begin(), digest.end());
    }

    if (!write_file_atomic(path, buf)) {
        return status::io_error;
    }
    return status::ok;
}

server_prefix_index::status server_prefix_index::load(
        const std::filesystem::path & path,
        std::vector<std::string> * evicted_filenames) {
    if (evicted_filenames != nullptr) {
        evicted_filenames->clear();
    }

    auto fail_closed = [&](status s) {
        std::lock_guard<std::mutex> lock(mutex_);
        clear_unlocked(nullptr);
        return s;
    };

    std::vector<uint8_t> raw;
    const status read_st = read_file_bounded(path, k_max_index_file_bytes, raw);
    if (read_st != status::ok) {
        return fail_closed(read_st);
    }
    if (raw.size() < k_header_size + k_trailer_size) {
        return fail_closed(status::truncated_file);
    }

    if (std::memcmp(raw.data(), k_index_magic, sizeof(k_index_magic)) != 0) {
        return fail_closed(status::corrupt_format);
    }

    size_t offset = sizeof(k_index_magic);
    uint32_t version = 0;
    uint32_t flags = 0;
    uint64_t next_tick = 0;
    uint32_t entry_count = 0;
    uint32_t reserved = 0;
    if (!read_u32_le(raw.data(), raw.size(), offset, version) ||
        !read_u32_le(raw.data(), raw.size(), offset, flags) ||
        !read_u64_le(raw.data(), raw.size(), offset, next_tick) ||
        !read_u32_le(raw.data(), raw.size(), offset, entry_count) ||
        !read_u32_le(raw.data(), raw.size(), offset, reserved)) {
        return fail_closed(status::truncated_file);
    }

    if (version != k_format_version) {
        return fail_closed(status::version_mismatch);
    }
    if (flags != 0 || reserved != 0 || entry_count > k_max_entries_on_disk) {
        return fail_closed(status::corrupt_format);
    }

    const size_t payload_end = raw.size() - k_trailer_size;
    const hash_t computed_digest = hash_bytes(raw.data(), payload_end);
    if (std::memcmp(computed_digest.data(), raw.data() + payload_end, k_trailer_size) != 0) {
        return fail_closed(status::checksum_mismatch);
    }

    std::unordered_map<hash_t, entry, hash_t_hasher> loaded_map;
    std::unordered_map<std::string, hash_t> loaded_filenames;
    std::unordered_map<std::string, std::map<uint64_t, size_t, std::greater<uint64_t>>> loaded_fp_prefix_lens;
    uint64_t loaded_bytes = 0;
    uint64_t max_entry_tick = 0;

    for (uint32_t i = 0; i < entry_count; ++i) {
        if (payload_end < offset || payload_end - offset < k_entry_fixed_sz) {
            return fail_closed(status::truncated_file);
        }

        entry e;
        std::memcpy(e.key_fp.model.data(), raw.data() + offset, 32);
        offset += 32;
        std::memcpy(e.key_fp.kv_policy.data(), raw.data() + offset, 32);
        offset += 32;
        std::memcpy(e.key_fp.rope.data(), raw.data() + offset, 32);
        offset += 32;
        std::memcpy(e.prefix_token_hash.data(), raw.data() + offset, 32);
        offset += 32;

        uint64_t score_bits = 0;
        uint16_t filename_len = 0;
        if (!read_u64_le(raw.data(), payload_end, offset, e.prefix_len) ||
            !read_u64_le(raw.data(), payload_end, offset, e.hit_count) ||
            !read_u64_le(raw.data(), payload_end, offset, e.last_used_tick) ||
            !read_u64_le(raw.data(), payload_end, offset, e.byte_size) ||
            !read_u64_le(raw.data(), payload_end, offset, score_bits) ||
            !read_u16_le(raw.data(), payload_end, offset, filename_len)) {
            return fail_closed(status::truncated_file);
        }

        if (e.prefix_len == 0) {
            return fail_closed(status::invalid_entry);
        }
        if (filename_len == 0 || filename_len > k_max_filename_len) {
            return fail_closed(status::invalid_filename);
        }
        if (payload_end < offset || payload_end - offset < filename_len) {
            return fail_closed(status::truncated_file);
        }

        e.slot_filename.assign(reinterpret_cast<const char *>(raw.data() + offset), filename_len);
        offset += filename_len;
        if (!is_valid_slot_filename(e.slot_filename)) {
            return fail_closed(status::invalid_filename);
        }

        double stored_score = 0.0;
        static_assert(sizeof(double) == sizeof(uint64_t), "IEEE-754 double expected");
        std::memcpy(&stored_score, &score_bits, sizeof(stored_score));
        if (!std::isfinite(stored_score) || stored_score < 0.0) {
            return fail_closed(status::corrupt_format);
        }

        e.hit_cost_score = compute_hit_cost_score(e.prefix_len, e.hit_count, e.byte_size);

        const hash_t key = compute_composite_key(e.key_fp, e.prefix_token_hash, e.prefix_len);
        if (loaded_map.find(key) != loaded_map.end() ||
            loaded_filenames.find(e.slot_filename) != loaded_filenames.end()) {
            return fail_closed(status::corrupt_format);
        }
        if (loaded_bytes > std::numeric_limits<uint64_t>::max() - e.byte_size) {
            return fail_closed(status::corrupt_format);
        }

        max_entry_tick = std::max(max_entry_tick, e.last_used_tick);
        loaded_bytes += e.byte_size;
        loaded_fp_prefix_lens[make_fp_key(e.key_fp)][e.prefix_len] += 1;
        loaded_filenames.emplace(e.slot_filename, key);
        loaded_map.emplace(key, std::move(e));
    }

    if (offset != payload_end) {
        return fail_closed(status::corrupt_format);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    map_            = std::move(loaded_map);
    filenames_      = std::move(loaded_filenames);
    fp_prefix_lens_ = std::move(loaded_fp_prefix_lens);
    cur_bytes_      = loaded_bytes;
    tick_           = std::max(next_tick, max_entry_tick);

    auto evicted = evict_to_budget_unlocked(0, nullptr);
    if (evicted_filenames != nullptr) {
        *evicted_filenames = std::move(evicted);
    }
    return status::ok;
}

size_t server_prefix_index::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return map_.size();
}

bool server_prefix_index::empty() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return map_.empty();
}

uint64_t server_prefix_index::total_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cur_bytes_;
}

uint64_t server_prefix_index::max_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_bytes_;
}

uint64_t server_prefix_index::current_tick() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tick_;
}

std::vector<server_prefix_index::entry> server_prefix_index::entries() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<entry> out;
    out.reserve(map_.size());
    for (const auto & kv : map_) {
        out.push_back(kv.second);
    }
    std::sort(out.begin(), out.end(), [](const entry & a, const entry & b) {
        return a.slot_filename < b.slot_filename;
    });
    return out;
}
