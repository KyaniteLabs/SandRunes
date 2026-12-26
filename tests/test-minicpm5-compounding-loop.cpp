// Unit tests for SandRunes .kloop v3 (KLOP v3 + PSP3) binary parser,
// fail-closed validator, and virtual KV-slot compiler (Astra 6.3 Patch 2).

#include "minicpm5-kloop-v3.h"
#include "kyanite_sha256.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef SANDRUNE_TEST_INTERNAL_GRAPH
#include "llama.h"
#include "llama-arch.h"
#include "llama-context.h"
#include "llama-graph.h"
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "models.h"
#include "gguf.h"
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#endif

namespace kv3 = kyanite::minicpm5_kloop_v3;

namespace {

int g_tests_run    = 0;
int g_tests_failed = 0;

void require_true(bool cond, const char * expr, const char * file, int line) {
    ++g_tests_run;
    if (!cond) {
        ++g_tests_failed;
        std::cerr << "[FAIL] " << file << ":" << line << ": " << expr << "\n";
    }
}

#define CHECK(expr) require_true((expr), #expr, __FILE__, __LINE__)

template <typename Fn>
void require_throws(Fn && fn, const char * desc, const char * substr, const char * file, int line) {
    ++g_tests_run;
    try {
        fn();
        ++g_tests_failed;
        std::cerr << "[FAIL] " << file << ":" << line << ": expected exception (" << desc << ") but succeeded\n";
    } catch (const std::runtime_error & e) {
        if (substr != nullptr && std::string(e.what()).find(substr) == std::string::npos) {
            ++g_tests_failed;
            std::cerr << "[FAIL] " << file << ":" << line << ": exception for (" << desc
                      << ") missing expected substring '" << substr << "'; got: " << e.what() << "\n";
        }
    } catch (...) {
        ++g_tests_failed;
        std::cerr << "[FAIL] " << file << ":" << line << ": unexpected non-runtime_error for (" << desc << ")\n";
    }
}

#define CHECK_THROWS(expr, substr) require_throws([&]() { (expr); }, #expr, (substr), __FILE__, __LINE__)

// Shared write/close/unlink loop with partial-write, EINTR, and cleanup guarantees.
// WriteFn(const uint8_t * ptr, size_t rem, int & err_out) -> ptrdiff_t (>0 bytes written, <=0 failure)
// CloseFn() -> int (0 on success, non-zero on failure)
// UnlinkFn() -> void (best-effort removal of partial file on any error)
template <typename WriteFn, typename CloseFn, typename UnlinkFn>
void write_all_and_close_checked(
    const uint8_t * data,
    size_t          len,
    const std::string & path_desc,
    WriteFn &&      write_fn,
    CloseFn &&      close_fn,
    UnlinkFn &&     unlink_fn) {

    size_t off = 0u;
    while (off < len) {
        int err = 0;
        const std::ptrdiff_t n = write_fn(data + off, len - off, err);
        if (n < 0) {
            if (err == EINTR) {
                continue;
            }
            (void) close_fn();
            unlink_fn();
            throw std::runtime_error("ScopedTempDir: write failed for " + path_desc);
        }
        if (n == 0) {
            (void) close_fn();
            unlink_fn();
            throw std::runtime_error("ScopedTempDir: zero-byte short write for " + path_desc);
        }
        off += static_cast<size_t>(n);
    }
    if (close_fn() != 0) {
        unlink_fn();
        throw std::runtime_error("ScopedTempDir: close failed for " + path_desc);
    }
}

// Exclusive RAII temporary directory/file helper (never touches pre-existing files)
class ScopedTempDir {
public:
    ScopedTempDir() {
        const std::filesystem::path base = std::filesystem::temp_directory_path();
#if defined(__unix__) || defined(__APPLE__)
        std::string tmpl = (base / "sandrune_kloop_v3_test_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char * created = ::mkdtemp(buf.data());
        if (created == nullptr) {
            throw std::runtime_error("ScopedTempDir: mkdtemp failed");
        }
        dir_ = std::filesystem::path(created);
#else
        std::random_device rd;
        std::mt19937_64 gen(rd());
        for (int attempt = 0; attempt < 64; ++attempt) {
            const uint64_t r = gen();
            const auto candidate = base / ("sandrune_kloop_v3_test_" + std::to_string(r));
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec) && !ec) {
                dir_ = candidate;
                return;
            }
        }
        throw std::runtime_error("ScopedTempDir: failed to create unique temp directory");
#endif
    }

    ~ScopedTempDir() {
        if (!dir_.empty()) {
            std::error_code ec;
            for (const auto & f : created_files_) {
                std::filesystem::remove(f, ec);
            }
            std::filesystem::remove(dir_, ec);
        }
    }

    ScopedTempDir(const ScopedTempDir &) = delete;
    ScopedTempDir & operator=(const ScopedTempDir &) = delete;

    std::filesystem::path write_exclusive(const std::string & name, const uint8_t * data, size_t len) {
        const std::filesystem::path p = dir_ / name;
        auto unlink_partial = [&]() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        };
#if defined(__unix__) || defined(__APPLE__)
        const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) {
            throw std::runtime_error("ScopedTempDir: exclusive open failed for " + p.string());
        }
        write_all_and_close_checked(
            data, len, p.string(),
            [fd](const uint8_t * ptr, size_t rem, int & err) -> std::ptrdiff_t {
                errno = 0;
                const ssize_t rc = ::write(fd, ptr, rem);
                if (rc < 0) {
                    err = errno;
                }
                return static_cast<std::ptrdiff_t>(rc);
            },
            [fd]() -> int { return ::close(fd); },
            unlink_partial);
#elif defined(_WIN32)
        const std::string ps = p.string();
        const int fd = ::_open(ps.c_str(), _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
        if (fd < 0) {
            throw std::runtime_error("ScopedTempDir: exclusive _open failed for " + ps);
        }
        write_all_and_close_checked(
            data, len, ps,
            [fd](const uint8_t * ptr, size_t rem, int & err) -> std::ptrdiff_t {
                const unsigned int chunk = static_cast<unsigned int>(
                    rem > (1u << 24) ? (1u << 24) : rem);
                errno = 0;
                const int rc = ::_write(fd, ptr, chunk);
                if (rc < 0) {
                    err = errno;
                }
                return static_cast<std::ptrdiff_t>(rc);
            },
            [fd]() -> int { return ::_close(fd); },
            unlink_partial);
#else
        if (std::filesystem::exists(p)) {
            throw std::runtime_error("ScopedTempDir: target file already exists: " + p.string());
        }
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            throw std::runtime_error("ScopedTempDir: open failed for " + p.string());
        }
        if (len > 0u) {
            ofs.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(len));
            if (!ofs) {
                ofs.close();
                unlink_partial();
                throw std::runtime_error("ScopedTempDir: write failed for " + p.string());
            }
        }
        ofs.close();
        if (!ofs) {
            unlink_partial();
            throw std::runtime_error("ScopedTempDir: close failed for " + p.string());
        }
#endif
        created_files_.push_back(p);
        return p;
    }

    const std::filesystem::path & path() const { return dir_; }

    std::filesystem::path register_path(const std::string & name) {
        const std::filesystem::path p = dir_ / name;
        created_files_.push_back(p);
        return p;
    }

    std::string write_exclusive_vec(const std::string & name, const std::vector<uint8_t> & buf) {
        return write_exclusive(name, buf.data(), buf.size()).string();
    }

private:
    std::filesystem::path              dir_;
    std::vector<std::filesystem::path> created_files_;
};

// Explicit little-endian writers for building test wire images in memory
void push_bytes(std::vector<uint8_t> & buf, const void * src, size_t n) {
    const auto * p = static_cast<const uint8_t *>(src);
    buf.insert(buf.end(), p, p + n);
}

void push_u16_le(std::vector<uint8_t> & buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void push_u32_le(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void push_i32_le(std::vector<uint8_t> & buf, int32_t v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    push_u32_le(buf, u);
}

void push_u64_le(std::vector<uint8_t> & buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void push_f32_le(std::vector<uint8_t> & buf, float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    push_u32_le(buf, bits);
}

void patch_u16_le(std::vector<uint8_t> & buf, size_t off, uint16_t v) {
    buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

void patch_u32_le(std::vector<uint8_t> & buf, size_t off, uint32_t v) {
    buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void patch_i32_le(std::vector<uint8_t> & buf, size_t off, int32_t v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    patch_u32_le(buf, off, u);
}

void patch_u64_le(std::vector<uint8_t> & buf, size_t off, uint64_t v) {
    for (size_t i = 0; i < 8u; ++i) {
        buf[off + i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
    }
}

void patch_f32_le(std::vector<uint8_t> & buf, size_t off, float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    patch_u32_le(buf, off, bits);
}

void recompute_v3_checksum(std::vector<uint8_t> & buf) {
    CHECK(buf.size() >= kv3::KLOOP_V3_HEADER_BYTES);
    patch_u64_le(buf, 72u, static_cast<uint64_t>(buf.size()));
    std::memset(buf.data() + kv3::KLOOP_V3_SHA256_OFFSET, 0, 32u);
    const auto d = kv3::sha256_bytes(buf.data(), buf.size());
    std::memcpy(buf.data() + kv3::KLOOP_V3_SHA256_OFFSET, d.data(), 32u);
}

struct PassRowSpec {
    uint32_t              p     = 0u;
    uint32_t              entry = 0u;
    std::vector<uint32_t> mask_words;
    std::vector<uint16_t> budgets;
};

struct PlanSpec {
    uint32_t                 plan_index = 0u;
    uint32_t                 T          = 2u;
    uint32_t                 mode       = 1u;
    uint32_t                 policy     = 1u;
    float                    beta       = 0.0f;
    std::vector<PassRowSpec> rows;
};

struct WireBuilderConfig {
    uint32_t flags          = 34u; // HAS_PASS_SCALES | HAS_PASS_SPEC
    uint32_t D              = 4u;
    uint32_t N              = 4u;
    uint32_t A              = 1u;
    uint32_t Z              = 3u;
    uint32_t E              = 4u;
    uint32_t B              = 2u;
    uint32_t R              = 1u;
    uint32_t M              = 1u;
    uint32_t P              = 2u;
    uint32_t L              = 0u;
    uint32_t r              = 0u;
    uint32_t decay          = 0u;
    float    halt_threshold = 0.5f;
    uint32_t scoring        = 0u;
    uint32_t probe_cap      = 0u;
    float    easy_threshold = 0.0f;
    float    hard_threshold = 0.0f;

    std::array<uint8_t, 32> source_sha{};
    std::vector<PlanSpec>   plans;
    std::vector<int32_t>    mixer_ids;
    std::vector<int32_t>    router_ids;

    // Optional custom tensor fills
    float mixer_tanh_ds    = 0.0f;
    float mixer_norm_val   = 1.0f;
    float mixer_weight_val = 0.0f;
    float mixer_gate_val   = 0.0f;
    float mixer_pass_scale = 1.0f;
    float bridge_res_logit   = 0.0f;
    float bridge_norm_logit  = 0.0f;
    float bridge_blend_logit = 0.0f;
};

uint32_t calc_stride(uint32_t C) {
    const uint32_t W   = (C + 31u) / 32u;
    const uint32_t raw = 8u + 4u * W + 2u * C;
    return (raw + 3u) & ~3u;
}

std::vector<uint8_t> build_wire_image(const WireBuilderConfig & cfg) {
    const uint32_t C      = cfg.Z - cfg.A;
    const uint32_t W      = (C + 31u) / 32u;
    const uint32_t S      = cfg.P - 1u;
    const uint32_t Q      = static_cast<uint32_t>(cfg.plans.size());
    const uint32_t stride = calc_stride(C);

    // Pack plans first to know weight_offset
    std::vector<uint8_t> plans_buf;
    for (const auto & plan : cfg.plans) {
        push_u32_le(plans_buf, plan.plan_index);
        push_u32_le(plans_buf, plan.T);
        push_u32_le(plans_buf, plan.mode);
        push_u32_le(plans_buf, plan.policy);
        push_f32_le(plans_buf, plan.beta);
        push_u32_le(plans_buf, 0u);
        push_u32_le(plans_buf, 0u);
        push_u32_le(plans_buf, 0u);

        for (const auto & row : plan.rows) {
            const size_t row_start = plans_buf.size();
            push_u32_le(plans_buf, row.p);
            push_u32_le(plans_buf, row.entry);
            for (uint32_t w = 0u; w < W; ++w) {
                push_u32_le(plans_buf, w < row.mask_words.size() ? row.mask_words[w] : 0u);
            }
            for (uint32_t j = 0u; j < C; ++j) {
                push_u16_le(plans_buf, j < row.budgets.size() ? row.budgets[j] : 0u);
            }
            while (plans_buf.size() - row_start < stride) {
                plans_buf.push_back(0u);
            }
        }
    }

    const uint64_t plans_end     = 192u + static_cast<uint64_t>(plans_buf.size());
    const uint64_t weight_offset = (plans_end + 63u) & ~63ull;
    while (192u + plans_buf.size() < weight_offset) {
        plans_buf.push_back(0u);
    }

    // Pack tensor stream
    std::vector<uint8_t> tensors_buf;

    // 1. Mixers
    for (uint32_t m = 0u; m < cfg.M; ++m) {
        const int32_t lid = (m < cfg.mixer_ids.size())
            ? cfg.mixer_ids[m]
            : (m == 0u ? -1 : static_cast<int32_t>(cfg.A + m - 1u));
        push_i32_le(tensors_buf, lid);
        push_f32_le(tensors_buf, cfg.mixer_tanh_ds);
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(tensors_buf, cfg.mixer_norm_val);
        }
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(tensors_buf, cfg.mixer_norm_val);
        }
        for (uint64_t i = 0u; i < static_cast<uint64_t>(cfg.R) * 2u * cfg.D; ++i) {
            push_f32_le(tensors_buf, cfg.mixer_weight_val);
        }
        for (uint64_t i = 0u; i < static_cast<uint64_t>(cfg.D) * cfg.R; ++i) {
            push_f32_le(tensors_buf, cfg.mixer_weight_val);
        }
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(tensors_buf, cfg.mixer_gate_val);
        }
        for (uint32_t s = 0u; s < S; ++s) {
            push_f32_le(tensors_buf, cfg.mixer_pass_scale);
        }
    }

    // 2. Router deltas
    if ((cfg.flags & kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS) != 0u) {
        for (uint32_t li = 0u; li < cfg.L; ++li) {
            const int32_t lid = (li < cfg.router_ids.size())
                ? cfg.router_ids[li]
                : static_cast<int32_t>(cfg.A + li);
            push_i32_le(tensors_buf, lid);
        }
        const uint64_t n_bias = static_cast<uint64_t>(S) * cfg.L * cfg.E;
        for (uint64_t i = 0u; i < n_bias; ++i) {
            push_f32_le(tensors_buf, 0.0f);
        }
        if ((cfg.flags & kv3::KLOOP_V3_FLAG_HAS_ROUTER_LORA) != 0u) {
            const uint64_t n_down = static_cast<uint64_t>(S) * cfg.r * cfg.D;
            for (uint64_t i = 0u; i < n_down; ++i) {
                push_f32_le(tensors_buf, 0.0f);
            }
            const uint64_t n_up = static_cast<uint64_t>(S) * cfg.L * cfg.E * cfg.r;
            for (uint64_t i = 0u; i < n_up; ++i) {
                push_f32_le(tensors_buf, 0.0f);
            }
        }
    }

    // 3. Halting head
    if ((cfg.flags & kv3::KLOOP_V3_FLAG_HAS_HALTING_HEAD) != 0u) {
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(tensors_buf, 1.0f);
        }
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(tensors_buf, 0.0f);
        }
        push_f32_le(tensors_buf, 0.0f);
    }

    // 4. Skip bridge
    if ((cfg.flags & kv3::KLOOP_V3_FLAG_HAS_SKIP_BRIDGE) != 0u) {
        for (uint32_t p = 0u; p < cfg.P; ++p) {
            push_f32_le(tensors_buf, cfg.bridge_res_logit);
        }
        for (uint64_t i = 0u; i < static_cast<uint64_t>(cfg.P) * cfg.D; ++i) {
            push_f32_le(tensors_buf, 1.0f);
        }
        for (uint32_t p = 0u; p < cfg.P; ++p) {
            push_f32_le(tensors_buf, cfg.bridge_norm_logit);
        }
        for (uint32_t s = 0u; s < S; ++s) {
            push_f32_le(tensors_buf, cfg.bridge_blend_logit);
        }
        for (uint64_t i = 0u; i < static_cast<uint64_t>(S) * cfg.D; ++i) {
            push_f32_le(tensors_buf, 1.0f);
        }
    }

    const uint64_t total_len = weight_offset + static_cast<uint64_t>(tensors_buf.size());

    // Pack 192-byte header
    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(total_len));
    push_bytes(out, "KLOP", 4u);
    push_u32_le(out, 3u);
    push_u32_le(out, cfg.flags);
    push_u32_le(out, cfg.D);
    push_u32_le(out, cfg.A);
    push_u32_le(out, cfg.Z);
    push_u32_le(out, cfg.R);
    push_u32_le(out, cfg.M);
    push_u32_le(out, cfg.P);
    push_u32_le(out, cfg.L);
    push_u32_le(out, cfg.E);
    push_u32_le(out, cfg.r);
    push_u32_le(out, cfg.decay);
    push_f32_le(out, cfg.halt_threshold);
    push_u32_le(out, 0u);
    push_u32_le(out, 0u);

    push_bytes(out, "PSP3", 4u);
    push_u32_le(out, 192u);
    push_u64_le(out, total_len);
    push_u32_le(out, cfg.N);
    push_u32_le(out, cfg.B);
    push_u32_le(out, Q);
    push_u32_le(out, cfg.scoring);
    push_u32_le(out, cfg.probe_cap);
    push_f32_le(out, cfg.easy_threshold);
    push_f32_le(out, cfg.hard_threshold);
    push_u32_le(out, stride);
    push_u64_le(out, weight_offset);
    push_u64_le(out, 0u);

    // Zeroed digest slot [128..159]
    out.insert(out.end(), 32u, 0u);
    // Source digest [160..191]
    push_bytes(out, cfg.source_sha.data(), 32u);
    CHECK(out.size() == 192u);

    push_bytes(out, plans_buf.data(), plans_buf.size());
    CHECK(out.size() == weight_offset);
    push_bytes(out, tensors_buf.data(), tensors_buf.size());
    CHECK(out.size() == total_len);

    recompute_v3_checksum(out);
    return out;
}

WireBuilderConfig make_golden_config() {
    WireBuilderConfig cfg;
    cfg.flags          = 34u;
    cfg.D              = 4u;
    cfg.N              = 4u;
    cfg.A              = 1u;
    cfg.Z              = 3u;
    cfg.E              = 4u;
    cfg.B              = 2u;
    cfg.R              = 1u;
    cfg.M              = 1u;
    cfg.P              = 2u;
    cfg.L              = 0u;
    cfg.r              = 0u;
    cfg.decay          = 0u;
    cfg.halt_threshold = 0.5f;
    cfg.scoring        = 0u;
    cfg.probe_cap      = 0u;
    cfg.easy_threshold = 0.0f;
    cfg.hard_threshold = 0.0f;
    for (uint8_t i = 0u; i < 32u; ++i) {
        cfg.source_sha[i] = i;
    }

    PlanSpec plan;
    plan.plan_index = 0u;
    plan.T          = 2u;
    plan.mode       = 1u;
    plan.policy     = 1u;
    plan.beta       = 0.0f;
    plan.rows = {
        PassRowSpec{ 0u, 0u, { 3u }, { 1u, 1u } },
        PassRowSpec{ 1u, 1u, { 3u }, { 1u, 1u } },
    };
    cfg.plans = { plan };
    cfg.mixer_ids = { -1 };
    return cfg;
}

std::vector<uint32_t> mask_for_range(uint32_t C, uint32_t start_j, uint32_t end_j) {
    const uint32_t W = (C + 31u) / 32u;
    std::vector<uint32_t> words(W, 0u);
    for (uint32_t j = start_j; j < end_j; ++j) {
        words[j / 32u] |= (1u << (j % 32u));
    }
    return words;
}

PlanSpec make_uniform_expert_plan(uint32_t plan_idx, uint32_t C, uint32_t T, uint16_t k,
                                  uint32_t mode = 1u, uint32_t policy = 1u, float beta = 0.0f) {
    PlanSpec plan;
    plan.plan_index = plan_idx;
    plan.T          = T;
    plan.mode       = mode;
    plan.policy     = policy;
    plan.beta       = beta;
    const auto full_mask = mask_for_range(C, 0u, C);
    for (uint32_t p = 0u; p < T; ++p) {
        PassRowSpec row;
        row.p          = p;
        row.entry      = (p == 0u) ? 0u : 1u;
        row.mask_words = full_mask;
        row.budgets.assign(C, k);
        plan.rows.push_back(row);
    }
    return plan;
}

// ----------------------------------------------------------------------------
// 1. Exact Golden Wire Vector Test (Section 5)
// ----------------------------------------------------------------------------
void test_golden_wire_vector() {
    const WireBuilderConfig cfg = make_golden_config();
    const std::vector<uint8_t> wire = build_wire_image(cfg);

    CHECK(wire.size() == 364u);

    const auto stored_digest = kv3::sha256_kloop_v3_zeroed_digest(wire.data(), wire.size());
    const auto final_digest  = kv3::sha256_bytes(wire.data(), wire.size());

    CHECK(kv3::sha256_hex(stored_digest) ==
          "345d4fbd49cddbaf26be2d75b926da7b2eaba5fdf3aeadd344b1706675e71aa3");
    CHECK(kv3::sha256_hex(final_digest) ==
          "312893bc557a6a963cc69e15d58c9c57bbed47e38f51107fd1754c6651ec276f");

    const kv3::KloopV3Bundle b = kv3::parse_kloop_v3(wire);
    CHECK(b.header.version == 3u);
    CHECK(b.header.flags == 34u);
    CHECK(b.header.D == 4u);
    CHECK(b.header.N == 4u);
    CHECK(b.header.A == 1u);
    CHECK(b.header.Z == 3u);
    CHECK(b.header.E == 4u);
    CHECK(b.header.B == 2u);
    CHECK(b.header.R == 1u);
    CHECK(b.header.M == 1u);
    CHECK(b.header.P == 2u);
    CHECK(b.header.L == 0u);
    CHECK(b.header.r == 0u);
    CHECK(b.header.decay == 0u);
    CHECK(b.header.halt_threshold == 0.5f);
    CHECK(b.header.Q == 1u);
    CHECK(b.header.scoring == 0u);
    CHECK(b.header.pass_stride == 16u);
    CHECK(b.header.weight_offset == 256u);
    CHECK(b.header.file_length == 364u);
    CHECK(kv3::sha256_hex(b.header.file_sha256) ==
          "345d4fbd49cddbaf26be2d75b926da7b2eaba5fdf3aeadd344b1706675e71aa3");
    CHECK(kv3::sha256_hex(b.header.full_file_sha256) ==
          "312893bc557a6a963cc69e15d58c9c57bbed47e38f51107fd1754c6651ec276f");

    CHECK(b.logical_count == 6u); // N=4 + 2*(2-1) = 6
    CHECK(b.plans.size() == 1u);
    CHECK(b.plans[0].active_slots == std::vector<uint32_t>({ 0u, 1u, 2u, 3u, 4u, 5u }));
    CHECK(b.plans[0].passes[0].visits.size() == 2u);
    CHECK(b.plans[0].passes[0].visits[0].physical == 1u);
    CHECK(b.plans[0].passes[0].visits[0].slot == 1u);
    CHECK(b.plans[0].passes[0].visits[0].k == 1u);
    CHECK(b.plans[0].passes[0].visits[0].first && !b.plans[0].passes[0].visits[0].last);
    CHECK(b.plans[0].passes[1].visits[0].physical == 1u);
    CHECK(b.plans[0].passes[1].visits[0].slot == 4u);
    CHECK(!b.plans[0].passes[1].visits[0].first && b.plans[0].passes[1].visits[0].last);
    CHECK(b.plans[0].passes[1].visits[1].physical == 2u);
    CHECK(b.plans[0].passes[1].visits[1].slot == 5u);

    CHECK(b.mixers.size() == 1u);
    CHECK(b.mixers[0].layer_id == -1);
    CHECK(b.mixers[0].tanh_delta_scale == 0.0f);
    CHECK(b.mixers[0].pass_scales == std::vector<float>({ 1.0f }));
    CHECK(!b.router.present);
    CHECK(!b.halting_head.present);
    CHECK(!b.skip_bridge.present);

    std::vector<float> nh;
    kv3::decode_f32_span(wire.data(), wire.size(), b.mixers[0].norm_h, nh);
    CHECK(nh == std::vector<float>({ 1.0f, 1.0f, 1.0f, 1.0f }));

    // File snapshot round-trip test (exclusive unique temp path with RAII cleanup)
    std::filesystem::path created_dir;
    {
        ScopedTempDir tmp;
        created_dir = tmp.path();
        const auto tmp_path = tmp.write_exclusive("golden_v3.kloop", wire.data(), wire.size());
        uint32_t detected_ver = 0u;
        CHECK(kv3::detect_kloop_format_file(tmp_path.string(), &detected_ver) == kv3::KloopFormat::KLOP_V3);
        CHECK(detected_ver == 3u);
        CHECK(kv3::probe_kloop_adapter_file(tmp_path.string()) == kv3::KloopFormat::KLOP_V3);
        const auto snap = kv3::read_file_snapshot(tmp_path.string());
        CHECK(snap == wire);
    }
    CHECK(!std::filesystem::exists(created_dir));
}

// ----------------------------------------------------------------------------
// 2. Canonical Geometry & Slot Compiler Tests (Section 1 & Section 3)
// ----------------------------------------------------------------------------
void test_canonical_3plan_expert_iso_and_exact_sizes() {
    WireBuilderConfig cfg;
    cfg.flags = kv3::KLOOP_V3_FLAG_DELTA_RMS_MATCH |
                kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS |
                kv3::KLOOP_V3_FLAG_HAS_ROUTER_LORA |
                kv3::KLOOP_V3_FLAG_HAS_HALTING_HEAD |
                kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC;
    cfg.D              = 2048u;
    cfg.N              = 28u;
    cfg.A              = 3u;
    cfg.Z              = 23u;
    cfg.E              = 160u;
    cfg.B              = 16u;
    cfg.R              = 128u;
    cfg.M              = 6u;
    cfg.P              = 8u;
    cfg.L              = 20u;
    cfg.r              = 8u;
    cfg.decay          = 1u;
    cfg.halt_threshold = 0.5f;
    cfg.scoring        = 1u; // entropy + margin
    cfg.probe_cap      = 128u;
    cfg.easy_threshold = 0.35f;
    cfg.hard_threshold = 0.65f;
    for (uint8_t i = 0u; i < 32u; ++i) {
        cfg.source_sha[i] = static_cast<uint8_t>(i + 1u);
    }

    cfg.plans = {
        make_uniform_expert_plan(0u, 20u, 2u, 8u),
        make_uniform_expert_plan(1u, 20u, 4u, 4u),
        make_uniform_expert_plan(2u, 20u, 8u, 2u),
    };
    cfg.mixer_ids = { -1, 6, 10, 14, 18, 22 };

    const std::vector<uint8_t> wire = build_wire_image(cfg);
    // Exact byte sizes from Astra 6.3 Section 1 example:
    // stride=52, plans=824, weights=1024, mixers=19022040, router=1265232, head=16388, total=20304684
    CHECK(wire.size() == 20304684u);

    const kv3::KloopV3Bundle b = kv3::parse_kloop_v3(wire);
    CHECK(b.header.pass_stride == 52u);
    CHECK(b.header.weight_offset == 1024u);
    CHECK(b.header.file_length == 20304684u);
    CHECK(b.logical_count == 168u);
    CHECK(b.plans.size() == 3u);
    CHECK(b.plans[0].active_slots.size() == 48u);  // easy: 28 + 20*(2-1)
    CHECK(b.plans[1].active_slots.size() == 88u);  // medium: 28 + 20*(4-1)
    CHECK(b.plans[2].active_slots.size() == 168u); // hard: 28 + 20*(8-1)

    // Verify exact slot(l, j) formula for L3 (first core) and L22 (last core)
    // capacity(i) = 8 for all i in [3,23) -> virtual_base(l) = 28 + (l - 3) * 7
    for (uint32_t l = 3u; l < 23u; ++l) {
        CHECK(b.capacity[l] == 8u);
        const uint32_t expected_base = 28u + (l - 3u) * 7u;
        CHECK(b.virtual_base[l] == expected_base);
        CHECK(b.plans[2].slot_for(0u, l, 28u) == static_cast<int32_t>(l));
        for (uint32_t p = 1u; p < 8u; ++p) {
            CHECK(b.plans[2].slot_for(p, l, 28u) == static_cast<int32_t>(expected_base + (p - 1u)));
            CHECK(b.slot_to_physical[expected_base + (p - 1u)] == l);
        }
        // Check reserved max k per slot across all 3 plans:
        // ord 0 (phys l): max(8,4,2)=8; ord 1: max(8,4,2)=8; ord 2..3: max(4,2)=4; ord 4..7: 2
        CHECK(b.slot_max_k[l] == 8u);
        CHECK(b.slot_max_k[expected_base + 0u] == 8u);
        CHECK(b.slot_max_k[expected_base + 1u] == 4u);
        CHECK(b.slot_max_k[expected_base + 2u] == 4u);
        CHECK(b.slot_max_k[expected_base + 3u] == 2u);
        CHECK(b.slot_max_k[expected_base + 6u] == 2u);
    }
    // Outer layers keep baseline B=16
    CHECK(b.slot_max_k[0] == 16u);
    CHECK(b.slot_max_k[2] == 16u);
    CHECK(b.slot_max_k[23] == 16u);
    CHECK(b.slot_max_k[27] == 16u);

    // Check router & head spans
    CHECK(b.router.present);
    CHECK(b.router.has_lora);
    CHECK(b.router.moe_layer_ids.size() == 20u);
    CHECK(b.router.bias.byte_length == 7ull * 20u * 160u * 4u);
    CHECK(b.router.lora_down.byte_length == 7ull * 8u * 2048u * 4u);
    CHECK(b.router.lora_up.byte_length == 7ull * 20u * 160u * 8u * 4u);
    CHECK(b.halting_head.present);
    CHECK(b.halting_head.norm_weight.byte_length == 2048u * 4u);
    CHECK(b.halting_head.proj_weight.byte_length == 2048u * 4u);
    CHECK(b.halting_head.proj_bias.byte_length == 4u);

    // Validate against canonical MiniCPM5 model compatibility
    kv3::ModelCompatibility compat;
    compat.n_layer              = 28u;
    compat.n_embd               = 2048u;
    compat.n_expert             = 160u;
    compat.n_expert_used        = 16u;
    compat.n_layer_dense_lead   = 1u;
    compat.n_expert_groups      = 0u;
    compat.is_sigmoid_gating    = true;
    compat.expert_weights_norm  = true;
    compat.expert_weights_scale = 2.5f;
    compat.is_full_gqa          = true;
    kv3::validate_against_model(b, compat);
}

void test_canonical_layer_iso_strided_and_bridge() {
    WireBuilderConfig cfg;
    cfg.flags = kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC |
                kv3::KLOOP_V3_FLAG_HAS_SKIP_BRIDGE;
    cfg.D = 8u;
    cfg.N = 28u;
    cfg.A = 3u;
    cfg.Z = 23u;
    cfg.E = 160u;
    cfg.B = 16u;
    cfg.R = 4u;
    cfg.M = 2u;
    cfg.P = 2u;
    cfg.L = 0u;
    cfg.r = 0u;
    cfg.scoring = 0u;
    cfg.bridge_res_logit   = 0.0f;    // 2*sigmoid(0) = 1.0
    cfg.bridge_norm_logit  = 1000.0f; // sigmoid(+1000) = 1.0 (no overflow)
    cfg.bridge_blend_logit = -1000.0f; // sigmoid(-1000) = 0.0 (no underflow)
    for (uint8_t i = 0u; i < 32u; ++i) {
        cfg.source_sha[i] = static_cast<uint8_t>(0xA0u + i);
    }

    // Strided 2-pass partition: p=0 -> L3,L5,...,L21 (even j); p=1 -> L4,L6,...,L22 (odd j)
    uint32_t mask0 = 0u;
    uint32_t mask1 = 0u;
    std::vector<uint16_t> b0(20u, 0u);
    std::vector<uint16_t> b1(20u, 0u);
    for (uint32_t j = 0u; j < 20u; ++j) {
        if ((j % 2u) == 0u) {
            mask0 |= (1u << j);
            b0[j] = 16u;
        } else {
            mask1 |= (1u << j);
            b1[j] = 16u;
        }
    }

    PlanSpec plan;
    plan.plan_index = 0u;
    plan.T          = 2u;
    plan.mode       = static_cast<uint32_t>(kv3::LoopPlanMode::LAYER_ISO_COVERAGE);
    plan.policy     = static_cast<uint32_t>(kv3::RepulsionPolicy::NONE);
    plan.beta       = 0.0f;
    plan.rows = {
        PassRowSpec{ 0u, 0u, { mask0 }, b0 },
        PassRowSpec{ 1u, 2u, { mask1 }, b1 },
    };
    cfg.plans     = { plan };
    cfg.mixer_ids = { -1, 10 };

    const auto wire = build_wire_image(cfg);
    const auto b    = kv3::parse_kloop_v3(wire);

    CHECK(b.logical_count == 28u);
    CHECK(b.plans[0].active_slots.size() == 28u);
    CHECK(b.plans[0].total_core_visits == 20u);

    // L4 (phys=4, core j=1) first executes at p=1 in physical slot 4!
    CHECK(b.plans[0].slot_for(0u, 4u, 28u) == -1);
    CHECK(b.plans[0].slot_for(1u, 4u, 28u) == 4);
    CHECK(b.plans[0].active_passes[4] == std::vector<uint32_t>({ 1u }));
    CHECK(b.plans[0].passes[1].visits[0].physical == 4u);
    CHECK(b.plans[0].passes[1].visits[0].slot == 4u);
    CHECK(b.plans[0].passes[1].visits[0].first);
    CHECK(b.plans[0].passes[1].visits[0].last);

    // Precomputed skip-bridge sigmoid factors
    CHECK(b.skip_bridge.present);
    CHECK(b.skip_bridge.pass_res_scale.size() == 2u);
    CHECK(std::fabs(b.skip_bridge.pass_res_scale[0] - 1.0f) < 1e-6f);
    CHECK(std::fabs(b.skip_bridge.skip_norm_gate[0] - 1.0f) < 1e-6f);
    CHECK(std::fabs(b.skip_bridge.pass_entry_blend[0] - 0.0f) < 1e-6f);
}

void test_canonical_wavefront_overlap() {
    WireBuilderConfig cfg;
    cfg.flags = kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC;
    cfg.D = 8u;
    cfg.N = 28u;
    cfg.A = 3u;
    cfg.Z = 23u;
    cfg.E = 160u;
    cfg.B = 16u;
    cfg.R = 4u;
    cfg.M = 1u;
    cfg.P = 3u;
    cfg.L = 0u;
    cfg.r = 0u;
    cfg.scoring = 0u;
    for (uint8_t i = 0u; i < 32u; ++i) {
        cfg.source_sha[i] = static_cast<uint8_t>(0x50u + i);
    }

    // Windows [3,15), [9,21), [15,23) -> core offsets [0,12), [6,18), [12,20)
    auto make_win_row = [](uint32_t p, uint32_t start_j, uint32_t end_j) -> PassRowSpec {
        PassRowSpec row;
        row.p          = p;
        row.entry      = (p == 0u) ? 0u : 3u;
        row.mask_words = mask_for_range(20u, start_j, end_j);
        row.budgets.assign(20u, 0u);
        for (uint32_t j = start_j; j < end_j; ++j) {
            row.budgets[j] = 16u;
        }
        return row;
    };

    PlanSpec plan;
    plan.plan_index = 0u;
    plan.T          = 3u;
    plan.mode       = static_cast<uint32_t>(kv3::LoopPlanMode::WAVEFRONT_OVERLAP);
    plan.policy     = static_cast<uint32_t>(kv3::RepulsionPolicy::HARD);
    plan.beta       = 0.0f;
    plan.rows = {
        make_win_row(0u, 0u, 12u),
        make_win_row(1u, 6u, 18u),
        make_win_row(2u, 12u, 20u),
    };
    cfg.plans     = { plan };
    cfg.mixer_ids = { -1 };

    const auto wire = build_wire_image(cfg);
    const auto b    = kv3::parse_kloop_v3(wire);

    CHECK(b.plans[0].total_core_visits == 32u);
    CHECK(b.plans[0].active_slots.size() == 40u);
    CHECK(b.logical_count == 40u);

    // L9 -> {9, 28}
    CHECK(b.plans[0].active_passes[9] == std::vector<uint32_t>({ 0u, 1u }));
    CHECK(b.plans[0].slot_for(0u, 9u, 28u) == 9);
    CHECK(b.plans[0].slot_for(1u, 9u, 28u) == 28);
    CHECK(b.plans[0].slot_for(2u, 9u, 28u) == -1);

    // L15 -> {15, 34}
    CHECK(b.plans[0].active_passes[15] == std::vector<uint32_t>({ 1u, 2u }));
    CHECK(b.plans[0].slot_for(0u, 15u, 28u) == -1);
    CHECK(b.plans[0].slot_for(1u, 15u, 28u) == 15);
    CHECK(b.plans[0].slot_for(2u, 15u, 28u) == 34);

    // L21 -> {21}
    CHECK(b.plans[0].active_passes[21] == std::vector<uint32_t>({ 2u }));
    CHECK(b.plans[0].slot_for(0u, 21u, 28u) == -1);
    CHECK(b.plans[0].slot_for(1u, 21u, 28u) == -1);
    CHECK(b.plans[0].slot_for(2u, 21u, 28u) == 21);
}

void test_interleaved_visit_gap_and_expert_partitioned_soft() {
    // 1. Interleaved complementary with visit gap {0, 2} on L1
    {
        WireBuilderConfig cfg = make_golden_config();
        cfg.flags |= kv3::KLOOP_V3_FLAG_HAS_SKIP_BRIDGE;
        cfg.N = 5u;
        cfg.A = 1u;
        cfg.Z = 4u; // C=3
        cfg.P = 3u;
        cfg.E = 8u;
        cfg.B = 2u;

        PlanSpec plan;
        plan.plan_index = 0u;
        plan.T          = 3u;
        plan.mode       = static_cast<uint32_t>(kv3::LoopPlanMode::INTERLEAVED_COMPLEMENTARY);
        plan.policy     = static_cast<uint32_t>(kv3::RepulsionPolicy::HARD);
        plan.beta       = 0.0f;
        // p=0: {L1, L2} (mask=0b011); p=1: {L2, L3} (mask=0b110); p=2: {L1, L3} (mask=0b101)
        // L1 visits at {0, 2} with gap at p=1!
        plan.rows = {
            PassRowSpec{ 0u, 0u, { 0x3u }, { 2u, 2u, 0u } },
            PassRowSpec{ 1u, 2u, { 0x6u }, { 0u, 2u, 2u } },
            PassRowSpec{ 2u, 2u, { 0x5u }, { 2u, 0u, 2u } },
        };
        cfg.plans = { plan };

        const auto wire = build_wire_image(cfg);
        const auto b    = kv3::parse_kloop_v3(wire);
        CHECK(b.logical_count == 8u); // N=5 + 3*(2-1) = 8
        CHECK(b.plans[0].slot_for(0u, 1u, 5u) == 1);
        CHECK(b.plans[0].slot_for(1u, 1u, 5u) == -1);
        CHECK(b.plans[0].slot_for(2u, 1u, 5u) == 5);
    }

    // 2. Expert partitioned (mode 2) with legacy_soft (policy 2, beta=2.5) + bias-only router (r=0)
    {
        WireBuilderConfig cfg = make_golden_config();
        cfg.flags |= kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS;
        cfg.L = 2u;
        cfg.r = 0u;
        cfg.P = 3u;
        cfg.B = 2u;
        cfg.E = 4u;
        cfg.plans = { make_uniform_expert_plan(0u, 2u, 3u, 1u, 2u, 2u, 2.5f) }; // sum_k = 3 >= B=2
        cfg.router_ids = { 1, 2 };

        const auto wire = build_wire_image(cfg);
        const auto b    = kv3::parse_kloop_v3(wire);
        CHECK(b.plans[0].mode == kv3::LoopPlanMode::EXPERT_PARTITIONED);
        CHECK(b.plans[0].policy == kv3::RepulsionPolicy::LEGACY_SOFT);
        CHECK(b.plans[0].beta == 2.5f);
        CHECK(b.router.present);
        CHECK(!b.router.has_lora);
        CHECK(b.router.moe_layer_ids == std::vector<int32_t>({ 1, 2 }));
    }

    // 3. Auto scoring=2 (halt_head) with compact geometry (B=16, T=(2,4,8), k=(8,4,2))
    {
        WireBuilderConfig cfg = make_golden_config();
        cfg.flags |= kv3::KLOOP_V3_FLAG_HAS_HALTING_HEAD;
        cfg.E = 16u;
        cfg.B = 16u;
        cfg.P = 8u;
        cfg.scoring        = 2u;
        cfg.probe_cap      = 64u;
        cfg.easy_threshold = 0.25f;
        cfg.hard_threshold = 0.75f;
        cfg.plans = {
            make_uniform_expert_plan(0u, 2u, 2u, 8u),
            make_uniform_expert_plan(1u, 2u, 4u, 4u),
            make_uniform_expert_plan(2u, 2u, 8u, 2u),
        };
        const auto wire = build_wire_image(cfg);
        const auto b    = kv3::parse_kloop_v3(wire);
        CHECK(b.header.scoring == 2u);
        CHECK(b.halting_head.present);
        CHECK(b.logical_count == 18u); // N=4 + 2*(8-1) = 18
    }
}

// ----------------------------------------------------------------------------
// 3. Comprehensive Rejection Tests
// ----------------------------------------------------------------------------
void test_corruption_truncation_and_trailing_bytes() {
    const auto golden = build_wire_image(make_golden_config());

    // Flipped header bit (offset 8 flags, offset 52 halt, offset 128 sha, offset 160 src_sha)
    for (size_t off : { size_t(8), size_t(52), size_t(128), size_t(160) }) {
        auto bad = golden;
        bad[off] ^= 0x01u;
        CHECK_THROWS(kv3::parse_kloop_v3(bad), "file_sha256");
    }

    // Flipped payload bit (plan header, pass row, mixer tensor)
    for (size_t off : { size_t(192), size_t(230), size_t(256), size_t(363) }) {
        auto bad = golden;
        bad[off] ^= 0x80u;
        CHECK_THROWS(kv3::parse_kloop_v3(bad), "file_sha256");
    }

    // Truncated at every section boundary
    for (size_t cut : { size_t(0), size_t(4), size_t(8), size_t(64), size_t(191),
                        size_t(192), size_t(210), size_t(240), size_t(256), size_t(300), size_t(363) }) {
        std::vector<uint8_t> trunc(golden.begin(), golden.begin() + static_cast<std::ptrdiff_t>(cut));
        CHECK_THROWS(kv3::parse_kloop_v3(trunc), "");
    }

    // Appended trailing byte (raw & with recomputed checksum)
    {
        auto extra = golden;
        extra.push_back(0x00u);
        CHECK_THROWS(kv3::parse_kloop_v3(extra), "file_length");

        recompute_v3_checksum(extra);
        CHECK_THROWS(kv3::parse_kloop_v3(extra), "computed EOF");
    }
}

void test_semantic_rejections_with_valid_checksums() {
    // Helper: mutate golden bytes, recompute checksum, expect throw
    auto mutate_and_reject = [](auto mutator, const char * expected_substr) {
        auto buf = build_wire_image(make_golden_config());
        mutator(buf);
        recompute_v3_checksum(buf);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), expected_substr);
    };

    // Bad flags: missing bit 1, missing bit 5, unknown high bit 7, LoRA without bias
    mutate_and_reject([](auto & b) { patch_u32_le(b, 8u, 32u); }, "flags");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 8u, 2u); }, "flags");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 8u, 34u | 0x80u); }, "flags");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 8u, 34u | kv3::KLOOP_V3_FLAG_HAS_ROUTER_LORA); }, "flags");

    // Non-zero reserved words
    mutate_and_reject([](auto & b) { patch_u32_le(b, 56u, 1u); }, "reserved0");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 60u, 1u); }, "reserved1");
    mutate_and_reject([](auto & b) { patch_u64_le(b, 120u, 1u); }, "reserved2");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 192u + 20u, 1u); }, "plan.reserved");

    // Zero source digest
    mutate_and_reject([](auto & b) { std::memset(b.data() + 160u, 0, 32u); }, "source_sha256");

    // Bad halt_threshold, bad decay, negative-zero easy_threshold in fixed scoring
    mutate_and_reject([](auto & b) { patch_f32_le(b, 52u, 1.5f); }, "halt_threshold");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 48u, 3u); }, "decay");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 100u, 0x80000000u); }, "easy_threshold");

    // Bad beta: nonzero or -0.0f under policy=1 (hard)
    mutate_and_reject([](auto & b) { patch_f32_le(b, 192u + 16u, 1.0f); }, "plan.beta");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 192u + 16u, 0x80000000u); }, "plan.beta");

    // Bad T (T=1 < 2, T=3 > P=2)
    mutate_and_reject([](auto & b) { patch_u32_le(b, 192u + 4u, 1u); }, "plan.T");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 192u + 4u, 3u); }, "plan.T");

    // Bad pass index sequence and bad entry codes
    mutate_and_reject([](auto & b) { patch_u32_le(b, 192u + 32u, 1u); }, "pass.p");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 192u + 32u + 4u, 1u); }, "pass.entry");
    mutate_and_reject([](auto & b) { patch_u32_le(b, 192u + 32u + 16u + 4u, 0u); }, "pass.entry");

    // Bad high unused mask tail bits (C=2, bit 2 is invalid)
    mutate_and_reject([](auto & b) { patch_u32_le(b, 192u + 32u + 8u, 0x7u); }, "pass.mask");

    // k/mask mismatch: set bit with k=0, clear bit with k=1
    mutate_and_reject([](auto & b) { patch_u16_le(b, 192u + 32u + 12u, 0u); }, "pass.budget");
    mutate_and_reject([](auto & b) {
        patch_u32_le(b, 192u + 32u + 8u, 0x1u); // clear bit 1, leave k[1]=1
    }, "pass.budget");

    // NaN weight, out-of-range tanh_delta_scale, tanh_gate, pass_scales
    mutate_and_reject([](auto & b) {
        patch_f32_le(b, 256u + 8u, std::numeric_limits<float>::quiet_NaN());
    }, "non-finite");
    mutate_and_reject([](auto & b) { patch_f32_le(b, 256u + 4u, 1.01f); }, "tanh_delta_scale");
    mutate_and_reject([](auto & b) { patch_f32_le(b, 256u + 4u, -1.01f); }, "tanh_delta_scale");
    // tanh_gate starts at 256 + 4*(2 + 4 + 4 + 8 + 4) = 256 + 88 = 344
    mutate_and_reject([](auto & b) { patch_f32_le(b, 344u, -1.5f); }, "tanh_gate");
    // pass_scales starts at 256 + 4*(2 + 4 + 4 + 8 + 4 + 4) = 256 + 104 = 360
    mutate_and_reject([](auto & b) { patch_f32_le(b, 360u, -0.01f); }, "pass_scales");
    mutate_and_reject([](auto & b) { patch_f32_le(b, 360u, 2.01f); }, "pass_scales");

    // Entry mixer ID != -1
    mutate_and_reject([](auto & b) { patch_i32_le(b, 256u, 1); }, "mixer.layer_id");

    // Duplicate mixer IDs
    {
        auto cfg = make_golden_config();
        cfg.M = 3u;
        cfg.mixer_ids = { -1, 1, 1 };
        auto buf = build_wire_image(cfg);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "mixer.layer_id");
    }

    // Duplicate router MoE IDs
    {
        auto cfg = make_golden_config();
        cfg.flags |= kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS;
        cfg.L = 2u;
        cfg.router_ids = { 1, 1 };
        auto buf = build_wire_image(cfg);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "router.moe_layer_id");
    }

    // Non-zero pass row tail pad byte (C=3 -> raw=18 -> stride=20 -> pad bytes at 18,19)
    {
        auto cfg = make_golden_config();
        cfg.N = 5u;
        cfg.A = 1u;
        cfg.Z = 4u; // C=3
        cfg.plans = { make_uniform_expert_plan(0u, 3u, 2u, 1u) };
        auto buf = build_wire_image(cfg);
        // Row 0 starts at 192+32=224, tail pad at 224+18=242
        buf[242u] = 0x55u;
        recompute_v3_checksum(buf);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "pass.pad");
    }

    // Non-zero 64-byte alignment pad between plans and weight_offset
    {
        auto cfg = make_golden_config();
        cfg.N = 5u;
        cfg.A = 1u;
        cfg.Z = 4u; // C=3, stride=20, plans=32+40=72, plans_end=264, weight_offset=320
        cfg.plans = { make_uniform_expert_plan(0u, 3u, 2u, 1u) };
        auto buf = build_wire_image(cfg);
        buf[270u] = 0x01u;
        recompute_v3_checksum(buf);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "plans.pad");
    }

    // Uncovered core layer in mode 4 (interleaved_complementary)
    {
        auto cfg = make_golden_config();
        cfg.flags |= kv3::KLOOP_V3_FLAG_HAS_SKIP_BRIDGE;
        cfg.N = 5u;
        cfg.A = 1u;
        cfg.Z = 4u; // C=3
        PlanSpec plan;
        plan.plan_index = 0u;
        plan.T          = 2u;
        plan.mode       = 4u;
        plan.policy     = 0u;
        plan.beta       = 0.0f;
        // Layer core j=2 (L3) never covered!
        plan.rows = {
            PassRowSpec{ 0u, 0u, { 0x1u }, { 2u, 0u, 0u } },
            PassRowSpec{ 1u, 2u, { 0x2u }, { 0u, 2u, 0u } },
        };
        cfg.plans = { plan };
        auto buf = build_wire_image(cfg);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "uncovered");
    }

    // Incompatible bridge presence: bridge set on mode 1, missing on mode 3, set on mode 5
    {
        auto cfg = make_golden_config();
        cfg.flags |= kv3::KLOOP_V3_FLAG_HAS_SKIP_BRIDGE;
        auto buf = build_wire_image(cfg);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "incompatible HAS_SKIP_BRIDGE");
    }
    {
        auto cfg = make_golden_config();
        // mode 3 without HAS_SKIP_BRIDGE
        PlanSpec plan;
        plan.plan_index = 0u;
        plan.T          = 2u;
        plan.mode       = 3u;
        plan.policy     = 0u;
        plan.rows = {
            PassRowSpec{ 0u, 0u, { 0x1u }, { 2u, 0u } },
            PassRowSpec{ 1u, 2u, { 0x2u }, { 0u, 2u } },
        };
        cfg.plans = { plan };
        auto buf = build_wire_image(cfg);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "requires HAS_SKIP_BRIDGE");
    }

    // Mode 2 hard capacity overflow (cumulative k > E)
    {
        auto cfg = make_golden_config();
        cfg.P = 4u;
        cfg.B = 2u;
        cfg.E = 3u; // sum_k = 4*1 = 4 > E=3!
        cfg.plans = { make_uniform_expert_plan(0u, 2u, 4u, 1u, 2u, 1u, 0.0f) };
        auto buf = build_wire_image(cfg);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "hard_capacity");
    }

    // Mode 5 non-contiguous window rejection
    {
        auto cfg = make_golden_config();
        cfg.N = 5u;
        cfg.A = 1u;
        cfg.Z = 4u; // C=3
        PlanSpec plan;
        plan.plan_index = 0u;
        plan.T          = 2u;
        plan.mode       = 5u;
        plan.policy     = 0u;
        // p=0 has bits 0 and 2 (gap at bit 1)
        plan.rows = {
            PassRowSpec{ 0u, 0u, { 0x5u }, { 2u, 0u, 2u } },
            PassRowSpec{ 1u, 3u, { 0x6u }, { 0u, 2u, 2u } },
        };
        cfg.plans = { plan };
        auto buf = build_wire_image(cfg);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "contiguous");
    }

    // Scoring=2 (halt_head) without HAS_HALTING_HEAD
    {
        auto cfg = make_golden_config();
        cfg.E = 16u;
        cfg.B = 16u;
        cfg.P = 8u;
        cfg.scoring        = 2u;
        cfg.probe_cap      = 32u;
        cfg.easy_threshold = 0.3f;
        cfg.hard_threshold = 0.7f;
        cfg.plans = {
            make_uniform_expert_plan(0u, 2u, 2u, 8u),
            make_uniform_expert_plan(1u, 2u, 4u, 4u),
            make_uniform_expert_plan(2u, 2u, 8u, 2u),
        };
        auto buf = build_wire_image(cfg);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "HAS_HALTING_HEAD");
    }

    // Overflow logical_count > 512 (N=100, A=10, Z=90 -> C=80, T=8 -> 100 + 80*7 = 660 > 512)
    {
        auto cfg = make_golden_config();
        cfg.D = 4u;
        cfg.N = 100u;
        cfg.A = 10u;
        cfg.Z = 90u; // C=80
        cfg.E = 16u;
        cfg.B = 8u;
        cfg.P = 8u;
        cfg.plans = { make_uniform_expert_plan(0u, 80u, 8u, 1u) };
        auto buf = build_wire_image(cfg);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "logical_count");
    }
}

void test_model_compat_pass_spec_and_env_conflicts() {
    const auto b = kv3::parse_kloop_v3(build_wire_image(make_golden_config()));

    kv3::ModelCompatibility good;
    good.n_layer              = 4u;
    good.n_embd               = 4u;
    good.n_expert             = 4u;
    good.n_expert_used        = 2u;
    good.n_layer_dense_lead   = 1u;
    good.n_expert_groups      = 1u;
    good.is_sigmoid_gating    = true;
    good.expert_weights_norm  = true;
    good.expert_weights_scale = 1.0f;
    good.is_full_gqa          = true;
    kv3::validate_against_model(b, good);

    { auto m = good; m.n_layer = 5u; CHECK_THROWS(kv3::validate_against_model(b, m), "model.N"); }
    { auto m = good; m.n_embd = 8u; CHECK_THROWS(kv3::validate_against_model(b, m), "model.D"); }
    { auto m = good; m.n_expert = 8u; CHECK_THROWS(kv3::validate_against_model(b, m), "model.E"); }
    { auto m = good; m.n_expert_used = 1u; CHECK_THROWS(kv3::validate_against_model(b, m), "model.B"); }
    { auto m = good; m.n_layer_dense_lead = 2u; CHECK_THROWS(kv3::validate_against_model(b, m), "dense_lead"); }
    { auto m = good; m.is_full_gqa = false; CHECK_THROWS(kv3::validate_against_model(b, m), "full GQA"); }
    { auto m = good; m.is_sigmoid_gating = false; CHECK_THROWS(kv3::validate_against_model(b, m), "sigmoid"); }
    { auto m = good; m.n_expert_groups = 2u; CHECK_THROWS(kv3::validate_against_model(b, m), "n_expert_groups"); }
    { auto m = good; m.expert_weights_norm = false; CHECK_THROWS(kv3::validate_against_model(b, m), "normalized"); }
    { auto m = good; m.expert_weights_scale = 0.0f; CHECK_THROWS(kv3::validate_against_model(b, m), "positive"); }

    // Pass spec validation
    {
        const auto s0 = kv3::parse_pass_spec(nullptr, 1u, 0u);
        CHECK(s0.kind == kv3::PassSpecKind::FIXED && s0.plan_index == 0u);
        const auto s1 = kv3::parse_pass_spec("fixed", 1u, 0u);
        CHECK(s1.kind == kv3::PassSpecKind::FIXED && s1.plan_index == 0u);
        const auto s2 = kv3::parse_pass_spec("tier=0", 1u, 0u);
        CHECK(s2.kind == kv3::PassSpecKind::TIER && s2.plan_index == 0u);
        const auto s3 = kv3::parse_pass_spec(nullptr, 3u, 1u);
        CHECK(s3.kind == kv3::PassSpecKind::AUTO);
        const auto s4 = kv3::parse_pass_spec("auto", 3u, 1u);
        CHECK(s4.kind == kv3::PassSpecKind::AUTO);
        const auto s5 = kv3::parse_pass_spec("tier=2", 3u, 1u);
        CHECK(s5.kind == kv3::PassSpecKind::TIER && s5.plan_index == 2u);

        CHECK_THROWS(kv3::parse_pass_spec("auto", 1u, 0u), "auto");
        CHECK_THROWS(kv3::parse_pass_spec("fixed", 3u, 1u), "fixed");
        CHECK_THROWS(kv3::parse_pass_spec("tier=1", 1u, 0u), "out of range");
        CHECK_THROWS(kv3::parse_pass_spec("tier=3", 3u, 1u), "out of range");
        CHECK_THROWS(kv3::parse_pass_spec("tier=0\n", 1u, 0u), "control");
        CHECK_THROWS(kv3::parse_pass_spec("bogus", 1u, 0u), "expected");
    }

    // Conflicting env & TLS overrides
    {
        kv3::EnvOverrides clean;
        kv3::reject_conflicting_v3_env(clean);

        { auto e = clean; e.has_layer_k_schedule = true; CHECK_THROWS(kv3::reject_conflicting_v3_env(e), "MINICPM5_LAYER_K_SCHEDULE"); }
        { auto e = clean; e.has_loop_passes      = true; CHECK_THROWS(kv3::reject_conflicting_v3_env(e), "MINICPM5_LOOP_PASSES"); }
        { auto e = clean; e.has_repulsion_beta   = true; CHECK_THROWS(kv3::reject_conflicting_v3_env(e), "MINICPM5_LOOP_REPULSION_BETA"); }
        { auto e = clean; e.has_loop_cd_omega    = true; CHECK_THROWS(kv3::reject_conflicting_v3_env(e), "MINICPM5_LOOP_CD_OMEGA"); }
        { auto e = clean; e.has_router_deltas    = true; CHECK_THROWS(kv3::reject_conflicting_v3_env(e), "MINICPM5_LOOP_ROUTER_DELTAS"); }
        { auto e = clean; e.has_early_exit       = true; CHECK_THROWS(kv3::reject_conflicting_v3_env(e), "MINICPM5_LOOP_EARLY_EXIT"); }
        { auto e = clean; e.has_halt_thresh      = true; CHECK_THROWS(kv3::reject_conflicting_v3_env(e), "MINICPM5_LOOP_HALT_THRESH"); }
        { auto e = clean; e.tls_passes_override  = 2;    CHECK_THROWS(kv3::reject_conflicting_v3_env(e), "TLS"); }
    }
}

// ----------------------------------------------------------------------------
// 4. Legacy Format Detection & Isolation
// ----------------------------------------------------------------------------
void test_legacy_format_boundary() {
    uint32_t ver = 0u;

    const uint8_t kloop4[8] = { 'K', 'L', 'O', 'O', 'P', '4', 0, 0 };
    CHECK(kv3::detect_kloop_format(kloop4, sizeof(kloop4), &ver) == kv3::KloopFormat::LEGACY_V4);
    CHECK(ver == 4u);

    const uint8_t klop_v1[8] = { 'K', 'L', 'O', 'P', 1, 0, 0, 0 };
    CHECK(kv3::detect_kloop_format(klop_v1, sizeof(klop_v1), &ver) == kv3::KloopFormat::KLOP_V1);
    CHECK(ver == 1u);

    const uint8_t klop_v2[8] = { 'K', 'L', 'O', 'P', 2, 0, 0, 0 };
    CHECK(kv3::detect_kloop_format(klop_v2, sizeof(klop_v2), &ver) == kv3::KloopFormat::KLOP_V2);
    CHECK(ver == 2u);

    const uint8_t klop_v3[8] = { 'K', 'L', 'O', 'P', 3, 0, 0, 0 };
    CHECK(kv3::detect_kloop_format(klop_v3, sizeof(klop_v3), &ver) == kv3::KloopFormat::KLOP_V3);
    CHECK(ver == 3u);

    const uint8_t klop_v4[8] = { 'K', 'L', 'O', 'P', 4, 0, 0, 0 };
    CHECK(kv3::detect_kloop_format(klop_v4, sizeof(klop_v4), &ver) == kv3::KloopFormat::KLOP_V4);
    CHECK(ver == 4u);

    const uint8_t klop_v9[8] = { 'K', 'L', 'O', 'P', 9, 0, 0, 0 };
    CHECK(kv3::detect_kloop_format(klop_v9, sizeof(klop_v9), &ver) == kv3::KloopFormat::KLOP_OTHER);
    CHECK(ver == 9u);

    const uint8_t bogus[8] = { 'N', 'O', 'P', 'E', 0, 0, 0, 0 };
    CHECK(kv3::detect_kloop_format(bogus, sizeof(bogus), &ver) == kv3::KloopFormat::UNKNOWN);
    CHECK(kv3::detect_kloop_format(klop_v3, 4u, &ver) == kv3::KloopFormat::UNKNOWN);

    // Passing legacy v2 bytes (even padded to 192 bytes) to parse_kloop_v3 must reject cleanly
    std::vector<uint8_t> v2_pad(192u, 0u);
    std::memcpy(v2_pad.data(), klop_v2, sizeof(klop_v2));
    CHECK_THROWS(kv3::parse_kloop_v3(v2_pad), "version");

    std::vector<uint8_t> leg_pad(192u, 0u);
    std::memcpy(leg_pad.data(), kloop4, sizeof(kloop4));
    CHECK_THROWS(kv3::parse_kloop_v3(leg_pad), "magic");
}

// ----------------------------------------------------------------------------
// 5. Targeted Audit Regression Tests (P1-1, P1-2, P2-3, P2-4, P2-5)
// ----------------------------------------------------------------------------
void test_p1_1_truncated_adapter_probe_fail_closed() {
    const auto golden = build_wire_image(make_golden_config());
    ScopedTempDir tmp;

    // 0-byte, 4-byte, and 7-byte truncated prefixes of golden v3 MUST be rejected immediately
    // by probe_kloop_adapter_file BEFORE any MINICPM5_LOOP_PASSES=1 branch can skip them.
    for (size_t cut : { size_t(0), size_t(4), size_t(7) }) {
        const auto p = tmp.write_exclusive(
            "trunc_" + std::to_string(cut) + ".kloop", golden.data(), cut);
        CHECK_THROWS(kv3::probe_kloop_adapter_file(p.string()), "truncated");
    }

    // Unrecognized magic, unsupported KLOP version (v9), and missing file must also fail closed
    {
        const uint8_t bogus[8] = { 'N', 'O', 'P', 'E', 1, 0, 0, 0 };
        const auto p = tmp.write_exclusive("bogus.kloop", bogus, sizeof(bogus));
        CHECK_THROWS(kv3::probe_kloop_adapter_file(p.string()), "unrecognized");
    }
    {
        const uint8_t v9[8] = { 'K', 'L', 'O', 'P', 9, 0, 0, 0 };
        const auto p = tmp.write_exclusive("v9.kloop", v9, sizeof(v9));
        CHECK_THROWS(kv3::probe_kloop_adapter_file(p.string()), "unsupported KLOP version");
    }
    CHECK_THROWS(kv3::probe_kloop_adapter_file((tmp.path() / "does_not_exist.kloop").string()), "cannot open");
#if !defined(_WIN32)
    // Symlink must be rejected by probe_kloop_adapter_file (O_NOFOLLOW)
    {
        const auto target = tmp.write_exclusive("real_v3.kloop", golden.data(), 8u);
        const auto link   = tmp.path() / "link_v3.kloop";
        std::filesystem::create_symlink(target, link);
        CHECK_THROWS(kv3::probe_kloop_adapter_file(link.string()), "cannot open");
    }
    // guard_pre_arch_selection must fail closed for unreadable/truncated LFM2_LOOP_ADAPTER too
    {
        const auto trunc_lfm = tmp.write_exclusive("trunc_lfm.kloop", golden.data(), 4u);
        CHECK_THROWS(kv3::guard_pre_arch_selection(nullptr, trunc_lfm.string().c_str(), nullptr, "llama", {}), "truncated");
        const std::string missing_lfm = (tmp.path() / "missing_lfm.kloop").string();
        CHECK_THROWS(kv3::guard_pre_arch_selection(nullptr, missing_lfm.c_str(), nullptr, "llama", {}), "cannot open");
    }
#endif

    // 8-byte prefix of golden v3 identifies KLOP_V3 -> dispatches to v3 where both
    // MINICPM5_LOOP_PASSES=1 and truncated header fail closed (never falls back to stock).
    {
        const auto p8 = tmp.write_exclusive("trunc_8.kloop", golden.data(), 8u);
        CHECK(kv3::probe_kloop_adapter_file(p8.string()) == kv3::KloopFormat::KLOP_V3);
        kv3::EnvOverrides passes1;
        passes1.has_loop_passes = true;
        CHECK_THROWS(kv3::reject_conflicting_v3_env(passes1), "MINICPM5_LOOP_PASSES");
        CHECK_THROWS(kv3::parse_kloop_v3(kv3::read_file_snapshot(p8.string())), "shorter than 192");
    }

    // Valid legacy KLOOP4, KLOP v1, KLOP v2 headers pass the format probe cleanly
    {
        const uint8_t k4[8] = { 'K', 'L', 'O', 'O', 'P', '4', 0, 0 };
        const uint8_t v1[8] = { 'K', 'L', 'O', 'P', 1, 0, 0, 0 };
        const uint8_t v2[8] = { 'K', 'L', 'O', 'P', 2, 0, 0, 0 };
        CHECK(kv3::probe_kloop_adapter_header(k4, sizeof(k4), "k4") == kv3::KloopFormat::LEGACY_V4);
        CHECK(kv3::probe_kloop_adapter_header(v1, sizeof(v1), "v1") == kv3::KloopFormat::KLOP_V1);
        CHECK(kv3::probe_kloop_adapter_header(v2, sizeof(v2), "v2") == kv3::KloopFormat::KLOP_V2);
    }
}

void test_p1_2_kv_override_rejection() {
    // Benign unrelated overrides are allowed
    kv3::reject_conflicting_v3_kv_overrides({});
    kv3::reject_conflicting_v3_kv_overrides({ "general.name", "minicpm5_moe.context_length" });

    // Explicit --override-kv on expert_used_count, nextn_predict_layers,
    // attention.head_count_kv, and ALL admission-affecting architecture keys MUST fail
    const std::vector<std::string> forbidden_keys = {
        "general.architecture",
        "minicpm5_moe.block_count",
        "minicpm5_moe.nextn_predict_layers",
        "minicpm5_moe.embedding_length",
        "minicpm5_moe.embedding_length_out",
        "minicpm5_moe.leading_dense_block_count",
        "minicpm5_moe.feed_forward_length",
        "minicpm5_moe.expert_feed_forward_length",
        "minicpm5_moe.expert_shared_feed_forward_length",
        "minicpm5_moe.expert_count",
        "minicpm5_moe.expert_used_count",
        "minicpm5_moe.expert_shared_count",
        "minicpm5_moe.expert_group_count",
        "minicpm5_moe.expert_group_used_count",
        "minicpm5_moe.expert_weights_scale",
        "minicpm5_moe.expert_weights_norm",
        "minicpm5_moe.expert_gating_func",
        "minicpm5_moe.attention.head_count",
        "minicpm5_moe.attention.head_count_kv",
        "minicpm5_moe.attention.key_length",
        "minicpm5_moe.attention.value_length",
        "minicpm5_moe.attention.key_length_swa",
        "minicpm5_moe.attention.value_length_swa",
        "minicpm5_moe.attention.layer_norm_rms_epsilon",
        "minicpm5_moe.attention.causal",
        "minicpm5_moe.attention.sliding_window",
        "minicpm5_moe.attention.sliding_window_pattern",
        "minicpm5_moe.attention.rope_pattern",
        "minicpm5_moe.attention.kv_source_layers",
        "minicpm5_moe.attention.kv_source_map",
        "minicpm5_moe.attention.shared_kv_layers",
        "minicpm5_moe.attention.recurrent_layers",
        "minicpm5_moe.rope.dimension_count",
        "minicpm5_moe.rope.dimension_count_swa",
        "minicpm5_moe.rope.dimension_sections",
        "minicpm5_moe.rope.section_order",
        "minicpm5_moe.rope.freq_base",
        "minicpm5_moe.rope.freq_base_swa",
        "minicpm5_moe.rope.scale_linear",
        "minicpm5_moe.rope.scaling.type",
        "minicpm5_moe.rope.scaling.factor",
        "minicpm5_moe.rope.scaling.alpha",
        "minicpm5_moe.rope.scaling.attn_factor",
        "minicpm5_moe.rope.scaling.original_context_length",
        "minicpm5_moe.rope.scaling.finetuned",
        "minicpm5_moe.rope.scaling.yarn_log_multiplier",
        "minicpm5_moe.rope.scaling.yarn_ext_factor",
        "minicpm5_moe.rope.scaling.yarn_attn_factor",
        "minicpm5_moe.rope.scaling.yarn_beta_fast",
        "minicpm5_moe.rope.scaling.yarn_beta_slow",
    };
    for (const std::string & key : forbidden_keys) {
        CHECK_THROWS(kv3::reject_conflicting_v3_kv_overrides({ "general.name", key }), "kv_override");
    }
}

void test_p2_3_slot_lookup_internal_stride() {
    const kv3::KloopV3Bundle b = kv3::parse_kloop_v3(build_wire_image(make_golden_config()));
    const auto & plan = b.plans[0];

    CHECK(plan.n_phys == 4u);
    CHECK(plan.slot_for(0u, 1u) == 1);
    CHECK(plan.slot_for(1u, 1u) == 4);
    CHECK(plan.slot_for(1u, 1u, 4u) == 4);

    // Mismatched external stride (exact reproducer: stride 5 on N=4 golden bundle) MUST return -1
    CHECK(plan.slot_for(1u, 1u, 5u) == -1);
    CHECK(plan.slot_for(1u, 1u, 3u) == -1);
    CHECK(plan.slot_for(1u, 1u, 0u) == -1);

    // Out-of-bounds pass / layer and preamble/coda lookups return -1
    CHECK(plan.slot_for(1u, 4u) == -1);
    CHECK(plan.slot_for(2u, 1u) == -1);
    CHECK(plan.slot_for(0u, 0u) == -1);
    CHECK(plan.slot_for(0u, 3u) == -1);
}

void test_p2_4_noncanonical_headless_halt_threshold() {
    // Exact reproducer: mutate golden offset 52 (HAS_HALTING_HEAD clear) to 0.75f and recompute SHA-256
    for (float bad_thresh : { 0.75f, 0.0f, 1.0f, 0.500001f, -0.0f }) {
        auto buf = build_wire_image(make_golden_config());
        patch_f32_le(buf, 52u, bad_thresh);
        recompute_v3_checksum(buf);
        CHECK_THROWS(kv3::parse_kloop_v3(buf), "canonical 0.5");
    }

    // With HAS_HALTING_HEAD set, valid thresholds in [0, 1] such as 0.75f ARE accepted
    {
        auto cfg = make_golden_config();
        cfg.flags |= kv3::KLOOP_V3_FLAG_HAS_HALTING_HEAD;
        cfg.halt_threshold = 0.75f;
        const auto wire = build_wire_image(cfg);
        const auto b    = kv3::parse_kloop_v3(wire);
        CHECK(b.halting_head.present);
        CHECK(b.header.halt_threshold == 0.75f);

        auto bad = wire;
        patch_f32_le(bad, 52u, 1.01f);
        recompute_v3_checksum(bad);
        CHECK_THROWS(kv3::parse_kloop_v3(bad), "halt_threshold");
    }
}

void test_p2_5_shared_sha256_parity() {
    // Verify kyanite::sha256 shared header matches FIPS 180-4 test vectors and kv3 wrapper
    const auto empty_shared = kyanite::sha256::sha256_hex(kyanite::sha256::sha256_bytes(nullptr, 0u));
    const auto empty_kv3    = kv3::sha256_hex(kv3::sha256_bytes(nullptr, 0u));
    CHECK(empty_shared == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(empty_shared == empty_kv3);

    const uint8_t abc[3] = { 'a', 'b', 'c' };
    const auto abc_shared = kyanite::sha256::sha256_hex(kyanite::sha256::sha256_bytes(abc, 3u));
    const auto abc_kv3    = kv3::sha256_hex(kv3::sha256_bytes(abc, 3u));
    CHECK(abc_shared == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(abc_shared == abc_kv3);
}

void test_p2_6_scoped_temp_exclusive_and_cleanup() {
    const std::vector<uint8_t> payload = { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u };

    // 1. Exclusive creation forbids overwriting an existing filename in the same temp dir
    std::filesystem::path dir_path;
    {
        ScopedTempDir tmp;
        dir_path = tmp.path();
        (void) tmp.write_exclusive("dup.kloop", payload.data(), payload.size());
        CHECK_THROWS(tmp.write_exclusive("dup.kloop", payload.data(), payload.size()), "exclusive");
    }
    CHECK(!std::filesystem::exists(dir_path));

    // 2. Partial writes + EINTR retry complete writing all bytes and close cleanly
    {
        std::vector<uint8_t> sink;
        int  calls    = 0;
        bool closed   = false;
        bool unlinked = false;
        write_all_and_close_checked(
            payload.data(), payload.size(), "partial_ok.kloop",
            [&](const uint8_t * ptr, size_t rem, int & err) -> std::ptrdiff_t {
                ++calls;
                if (calls == 2) {
                    err = EINTR;
                    return -1;
                }
                const size_t take = rem > 3u ? 3u : rem;
                sink.insert(sink.end(), ptr, ptr + take);
                return static_cast<std::ptrdiff_t>(take);
            },
            [&]() -> int { closed = true; return 0; },
            [&]() { unlinked = true; });
        CHECK(sink == payload);
        CHECK(closed);
        CHECK(!unlinked);
    }

    // 3. Mid-write error closes and unlinks the partial file
    {
        int  calls    = 0;
        bool closed   = false;
        bool unlinked = false;
        CHECK_THROWS(
            write_all_and_close_checked(
                payload.data(), payload.size(), "mid_write_fail.kloop",
                [&](const uint8_t *, size_t rem, int & err) -> std::ptrdiff_t {
                    ++calls;
                    if (calls == 1) {
                        return static_cast<std::ptrdiff_t>(rem > 4u ? 4u : rem);
                    }
                    err = EIO;
                    return -1;
                },
                [&]() -> int { closed = true; return 0; },
                [&]() { unlinked = true; }),
            "write failed");
        CHECK(closed);
        CHECK(unlinked);
    }

    // 4. Close error unlinks the file
    {
        bool unlinked = false;
        CHECK_THROWS(
            write_all_and_close_checked(
                payload.data(), payload.size(), "close_fail.kloop",
                [](const uint8_t *, size_t rem, int &) -> std::ptrdiff_t {
                    return static_cast<std::ptrdiff_t>(rem);
                },
                []() -> int { return -1; },
                [&]() { unlinked = true; }),
            "close failed");
        CHECK(unlinked);
    }
}

void test_p1_2_pre_arch_selection_guard() {
    const auto golden = build_wire_image(make_golden_config());
    const uint8_t legacy_v2[8] = { 'K', 'L', 'O', 'P', 2, 0, 0, 0 };

    ScopedTempDir tmp;
    const auto v3_path = tmp.write_exclusive("golden_v3.kloop", golden.data(), golden.size()).string();
    const auto v2_path = tmp.write_exclusive("legacy_v2.kloop", legacy_v2, sizeof(legacy_v2)).string();

    // 1. Stock (no loop env vars): general.architecture override is untouched
    kv3::guard_pre_arch_selection(nullptr, nullptr, nullptr, "llama", { "general.architecture" });
    kv3::guard_pre_arch_selection("", "", "", "llama", { "general.architecture" });

    // 2. Exact Pass #3 reproducer: MINICPM5_LOOP_ADAPTER + --override-kv general.architecture=llama
    //    MUST fail BEFORE model-class selection!
    CHECK_THROWS(
        kv3::guard_pre_arch_selection(
            v3_path.c_str(), nullptr, nullptr, "llama", { "general.architecture" }),
        "general.architecture");

    // 3. Reverse arch spoofing: llama GGUF overridden to minicpm5_moe with MINICPM5_LOOP_ADAPTER set
    CHECK_THROWS(
        kv3::guard_pre_arch_selection(
            v3_path.c_str(), nullptr, nullptr, "minicpm5_moe", { "general.architecture" }),
        "general.architecture");

    // 4. LFM2_LOOP_ADAPTER alias pointing to a .kloop v3 file with general.architecture override or non-MiniCPM5
    CHECK_THROWS(
        kv3::guard_pre_arch_selection(
            nullptr, v3_path.c_str(), nullptr, "llama", { "general.architecture" }),
        "general.architecture");
    CHECK_THROWS(
        kv3::guard_pre_arch_selection(
            nullptr, v3_path.c_str(), nullptr, "lfm2moe", {}),
        "only supported on minicpm5_moe");

    // 5. MINICPM5_LOOP_ADAPTER or MINICPM5_LOOP_PASS_SPEC on non-MiniCPM5 without override
    CHECK_THROWS(
        kv3::guard_pre_arch_selection(
            v3_path.c_str(), nullptr, nullptr, "llama", {}),
        "only supported on minicpm5_moe");
    CHECK_THROWS(
        kv3::guard_pre_arch_selection(
            nullptr, nullptr, "fixed", "llama", {}),
        "MINICPM5_LOOP_PASS_SPEC");

    // 6. Valid minicpm5_moe with unrelated override (general.name) passes pre-selection guard
    kv3::guard_pre_arch_selection(
        v3_path.c_str(), nullptr, "fixed", "minicpm5_moe", { "general.name" });

    // 7. Legacy LFM2_LOOP_ADAPTER pointing to v2 on lfm2moe remains 100% untouched
    kv3::guard_pre_arch_selection(
        nullptr, v2_path.c_str(), nullptr, "lfm2moe", { "general.name" });
}

// ============================================================================
// Patch 3 Tests: Stable Desc Top-K, checked_finite, Hard Exclusion, Variable-k
// ============================================================================

struct BackendFixture {
    std::string    name;
    ggml_backend_t backend = nullptr;
};

static std::vector<BackendFixture> open_test_backends() {
    ggml_backend_load_all();
    std::vector<BackendFixture> out;
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu != nullptr) {
        out.push_back({ ggml_backend_name(cpu), cpu });
    }
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev == nullptr) {
            continue;
        }
        const char * dname = ggml_backend_dev_name(dev);
        if (dname != nullptr && std::strncmp(dname, "Vulkan", 6) == 0) {
            ggml_backend_t vk = ggml_backend_dev_init(dev, nullptr);
            if (vk != nullptr) {
                out.push_back({ ggml_backend_name(vk), vk });
            }
        }
    }
    return out;
}

static void close_test_backends(std::vector<BackendFixture> & backends) {
    for (auto & b : backends) {
        if (b.backend != nullptr) {
            ggml_backend_free(b.backend);
            b.backend = nullptr;
        }
    }
}

static uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static std::vector<int32_t> ref_stable_desc_top_k_row(const std::vector<float> & row, int k) {
    std::vector<int32_t> idx(row.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const float va = row[(size_t) a];
        const float vb = row[(size_t) b];
        const bool a_nan = std::isnan(va);
        const bool b_nan = std::isnan(vb);
        if (a_nan != b_nan) {
            return !a_nan;
        }
        if (a_nan) {
            return a < b;
        }
        return va > vb || (va == vb && a < b);
    });
    idx.resize((size_t) k);
    return idx;
}

static void test_patch3_stable_topk_and_checked_finite(const std::vector<BackendFixture> & backends) {
    CHECK(!backends.empty());
    for (const auto & bf : backends) {
        std::cout << "  [Patch3] Exercising backend: " << bf.name << "\n";

        // 1. E=160 ties, -INF masks, signed zeros, NaN deterministic order across k=1,2,4,8,16
        for (int k : { 1, 2, 4, 8, 16 }) {
            const int64_t E = 160;
            const int64_t N = 5;
            ggml_init_params p{ 4 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, N);
            ggml_tensor * topk   = ggml_argsort_top_k_stable_desc(ctx, scores, k);
            ggml_tensor * out    = ggml_cont(ctx, topk);

            CHECK(ggml_backend_supports_op(bf.backend, topk->src[0]));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bf.backend);
            CHECK(buf != nullptr);

            std::vector<float> host_scores((size_t) (E * N), 0.0f);
            for (int64_t t = 0; t < N; ++t) {
                for (int64_t e = 0; e < E; ++e) {
                    float v = 0.0f;
                    if (t == 0) {
                        // All tied at 0.5f -> MUST select 0, 1, ..., k-1
                        v = 0.5f;
                    } else if (t == 1) {
                        // Tied high values interleaved with -INF masked prior entries
                        v = (e % 3 == 0) ? -std::numeric_limits<float>::infinity()
                                         : float((e * 5) % 4) * 0.25f;
                    } else if (t == 2) {
                        // Signed zeros tie (-0.0f == +0.0f) + -FLT_MAX + -INF
                        if (e % 4 == 0) { v = -0.0f; }
                        else if (e % 4 == 1) { v = +0.0f; }
                        else if (e % 4 == 2) { v = -FLT_MAX; }
                        else { v = -std::numeric_limits<float>::infinity(); }
                    } else if (t == 3) {
                        // Deterministic NaN handling: finite > -INF > NaN, ties ascending ID
                        if (e == 7 || e == 13) { v = 1.0f; }
                        else if (e == 5) { v = -std::numeric_limits<float>::infinity(); }
                        else { v = std::numeric_limits<float>::quiet_NaN(); }
                    } else {
                        // -FLT_MAX strictly beats -INF
                        v = (e % 2 == 0) ? -std::numeric_limits<float>::infinity() : -FLT_MAX;
                    }
                    host_scores[(size_t) (t * E + e)] = v;
                }
            }
            ggml_backend_tensor_set(scores, host_scores.data(), 0, host_scores.size() * sizeof(float));
            CHECK(ggml_backend_graph_compute(bf.backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<int32_t> got((size_t) (k * N), -1);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(int32_t));
            for (int64_t t = 0; t < N; ++t) {
                std::vector<float> row(host_scores.begin() + (size_t) (t * E),
                                       host_scores.begin() + (size_t) ((t + 1) * E));
                auto ref = ref_stable_desc_top_k_row(row, k);
                for (int j = 0; j < k; ++j) {
                    CHECK(got[(size_t) (t * k + j)] == ref[(size_t) j]);
                }
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        // 2. Vulkan fail-closed supports_op gate for oversized / invalid stable argsort
        if (bf.name.rfind("Vulkan", 0) == 0) {
            ggml_init_params p{ 2 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * big = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 1);
            ggml_tensor * big_topk = ggml_argsort_top_k_stable_desc(ctx, big, 4);
            CHECK(!ggml_backend_supports_op(bf.backend, big_topk->src[0]));

            ggml_tensor * small = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 1);
            ggml_tensor * bad_order = ggml_argsort(ctx, small, GGML_SORT_ORDER_ASC);
            bad_order->op_params[1] = 1;
            CHECK(!ggml_backend_supports_op(bf.backend, bad_order));
            ggml_free(ctx);
        }

        // 3. ggml_checked_finite: all-finite (-0.0f, subnormals, +-FLT_MAX), +Inf, -Inf, NaN, status preservation, chaining
        struct CheckedCase {
            std::vector<float> inputs;
            int32_t            init_status;
            int32_t            expect_status;
        };
        const float pos_inf = std::numeric_limits<float>::infinity();
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float qnan    = std::numeric_limits<float>::quiet_NaN();
        const float sub_pos = std::numeric_limits<float>::denorm_min();
        const float sub_neg = -std::numeric_limits<float>::denorm_min();

        const std::vector<CheckedCase> cases = {
            { { -0.0f, +0.0f, sub_pos, sub_neg, FLT_MAX, -FLT_MAX, 1.25f, -3.5f }, 0, 0 },
            { { -0.0f, sub_pos, -FLT_MAX, 42.0f }, 4, 4 },
            { { 1.0f, pos_inf, -2.0f }, 0, 1 },
            { { 1.0f, neg_inf, -2.0f }, 0, 1 },
            { { 1.0f, qnan, -2.0f }, 0, 1 },
            { { pos_inf, neg_inf, qnan, -0.0f, sub_neg }, 4, 5 },
        };

        for (const auto & tc : cases) {
            ggml_init_params p{ 2 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * a      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) tc.inputs.size());
            ggml_tensor * status = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_tensor * out    = ggml_checked_finite(ctx, a, status);

            CHECK(ggml_backend_supports_op(bf.backend, out));
            CHECK((status->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bf.backend);
            CHECK(buf != nullptr);

            ggml_backend_tensor_set(a, tc.inputs.data(), 0, tc.inputs.size() * sizeof(float));
            ggml_backend_tensor_set(status, &tc.init_status, 0, sizeof(tc.init_status));
            CHECK(ggml_backend_graph_compute(bf.backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> got(tc.inputs.size(), 0.0f);
            int32_t got_status = -1;
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
            ggml_backend_tensor_get(status, &got_status, 0, sizeof(got_status));

            CHECK(got_status == tc.expect_status);
            for (size_t i = 0; i < tc.inputs.size(); ++i) {
                const uint32_t in_b = f32_bits(tc.inputs[i]);
                const uint32_t exp_b = ((in_b & 0x7f800000u) == 0x7f800000u) ? 0xff7fffffu : in_b;
                CHECK(f32_bits(got[i]) == exp_b);
            }

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        // 4. Multiple chained ggml_checked_finite ops sharing one graph_status tensor
        {
            ggml_init_params p{ 2 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * a0     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
            ggml_tensor * a1     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
            ggml_tensor * a2     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
            ggml_tensor * status = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_tensor * c0     = ggml_checked_finite(ctx, a0, status);
            ggml_tensor * c1     = ggml_checked_finite(ctx, a1, status);
            ggml_tensor * c2     = ggml_checked_finite(ctx, a2, status);
            ggml_tensor * sum    = ggml_add(ctx, ggml_add(ctx, c0, c1), c2);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, sum);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bf.backend);
            CHECK(buf != nullptr);

            std::vector<float> v0(16, 1.0f), v1(16, 2.0f), v2(16, 3.0f);
            v1[9] = qnan;
            int32_t z = 0;
            ggml_backend_tensor_set(a0, v0.data(), 0, v0.size() * sizeof(float));
            ggml_backend_tensor_set(a1, v1.data(), 0, v1.size() * sizeof(float));
            ggml_backend_tensor_set(a2, v2.data(), 0, v2.size() * sizeof(float));
            ggml_backend_tensor_set(status, &z, 0, sizeof(z));
            CHECK(ggml_backend_graph_compute(bf.backend, gf) == GGML_STATUS_SUCCESS);

            int32_t got_status = 0;
            ggml_backend_tensor_get(status, &got_status, 0, sizeof(got_status));
            CHECK(got_status == 1);

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
}

static void test_patch3_p0_1_hard_exclusion_and_iso_coverage(const std::vector<BackendFixture> & backends) {
    for (const auto & bf : backends) {
        // 1. Blueprint P0-1 two-expert tie/exclusion reproducer:
        //    E=2, k=1, logits=[0, 0], corrections=[0.6, 0.0], 2 visits.
        //    Pass 0 selects ID 0 (0.5+0.6=1.1 > 0.5+0.0=0.5); Pass 1 masks ID 0 to -INF
        //    AFTER correction and MUST select ID 1!
        {
            ggml_init_params p{ 4 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            const int64_t E = 2;
            const int64_t N = 3;
            ggml_tensor * z0     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, N);
            ggml_tensor * z1     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, N);
            ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
            ggml_tensor * status = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

            // Pass 0
            ggml_tensor * prob0   = ggml_sigmoid(ctx, z0);
            ggml_tensor * choice0 = ggml_checked_finite(ctx, ggml_add(ctx, prob0, bias), status);
            ggml_tensor * ids0    = ggml_cont(ctx, ggml_argsort_top_k_stable_desc(ctx, choice0, 1));
            ggml_tensor * prior   = ids0; // [1, N]

            // Pass 1: hard exclusion via SET_ROWS(-INF) AFTER correction
            ggml_tensor * prob1   = ggml_sigmoid(ctx, z1);
            ggml_tensor * choice1 = ggml_checked_finite(ctx, ggml_add(ctx, prob1, bias), status);
            ggml_tensor * shape1  = ggml_reshape_3d(ctx, ggml_cast(ctx, prior, GGML_TYPE_F32), 1, prior->ne[0], N);
            ggml_tensor * neg1    = ggml_fill(ctx, shape1, -std::numeric_limits<float>::infinity());
            ggml_tensor * dst1    = ggml_reshape_3d(ctx, choice1, 1, E, N);
            ggml_tensor * masked1 = ggml_set_rows(ctx, dst1, neg1, prior);
            ggml_tensor * c1_2d   = ggml_reshape_2d(ctx, masked1, E, N);
            ggml_tensor * ids1    = ggml_cont(ctx, ggml_argsort_top_k_stable_desc(ctx, c1_2d, 1));
            ggml_tensor * all_ids = ggml_concat(ctx, prior, ids1, 0); // [2, N]

            // Unbiased weight gather from prob1 with 1e-20f norm eps
            ggml_tensor * w1      = ggml_get_rows(ctx, ggml_reshape_3d(ctx, prob1, 1, E, N), ids1);
            w1                    = ggml_reshape_2d(ctx, w1, 1, N);
            ggml_tensor * w1_sum  = ggml_scale_bias(ctx, ggml_sum_rows(ctx, w1), 1.0f, 1e-20f);
            ggml_tensor * w1_norm = ggml_div(ctx, w1, w1_sum);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, all_ids);
            ggml_build_forward_expand(gf, w1_norm);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bf.backend);
            CHECK(buf != nullptr);

            // Token 0: [0,0], Token 1: [-20,-20] (saturated sigmoid < 2^-14!), Token 2: [0,0]
            const std::vector<float> h_z = { 0.0f, 0.0f, -20.0f, -20.0f, 0.0f, 0.0f };
            const std::vector<float> h_b = { 0.6f, 0.0f };
            const int32_t zero_s = 0;
            ggml_backend_tensor_set(z0, h_z.data(), 0, h_z.size() * sizeof(float));
            ggml_backend_tensor_set(z1, h_z.data(), 0, h_z.size() * sizeof(float));
            ggml_backend_tensor_set(bias, h_b.data(), 0, h_b.size() * sizeof(float));
            ggml_backend_tensor_set(status, &zero_s, 0, sizeof(zero_s));

            CHECK(ggml_backend_graph_compute(bf.backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<int32_t> got_ids(2 * (size_t) N, -1);
            std::vector<float>   got_w((size_t) N, 0.0f);
            int32_t got_s = -1;
            ggml_backend_tensor_get(all_ids, got_ids.data(), 0, got_ids.size() * sizeof(int32_t));
            ggml_backend_tensor_get(w1_norm, got_w.data(), 0, got_w.size() * sizeof(float));
            ggml_backend_tensor_get(status, &got_s, 0, sizeof(got_s));

            CHECK(got_s == 0);
            for (int64_t t = 0; t < N; ++t) {
                CHECK(got_ids[(size_t) (t * 2 + 0)] == 0);
                CHECK(got_ids[(size_t) (t * 2 + 1)] == 1);
                // Even for token 1 where sigmoid(-20) ~= 2.06e-9 << 2^-14, 1e-20f eps yields ~1.0
                CHECK(std::fabs(got_w[(size_t) t] - 1.0f) < 1e-5f);
            }

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        // 2. Canonical E=160 iso-coverage (T=8, k=2 -> 16 distinct experts per token) with ties + NaN injection test
        for (bool inject_nan : { false, true }) {
            const int64_t E = 160;
            const int64_t N = 17;
            const int     T = 8;
            const int     k = 2;

            ggml_init_params p{ 16 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * z      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, N);
            ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
            ggml_tensor * status = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

            ggml_tensor * prior = nullptr;
            for (int pass = 0; pass < T; ++pass) {
                ggml_tensor * prob   = ggml_sigmoid(ctx, z);
                ggml_tensor * choice = ggml_checked_finite(ctx, ggml_add(ctx, prob, bias), status);
                if (prior != nullptr) {
                    ggml_tensor * shape  = ggml_reshape_3d(ctx, ggml_cast(ctx, prior, GGML_TYPE_F32), 1, prior->ne[0], N);
                    ggml_tensor * neg    = ggml_fill(ctx, shape, -std::numeric_limits<float>::infinity());
                    ggml_tensor * dst    = ggml_reshape_3d(ctx, choice, 1, E, N);
                    ggml_tensor * masked = ggml_set_rows(ctx, dst, neg, prior);
                    choice               = ggml_reshape_2d(ctx, masked, E, N);
                }
                ggml_tensor * ids = ggml_cont(ctx, ggml_argsort_top_k_stable_desc(ctx, choice, k));
                prior = prior ? ggml_concat(ctx, prior, ids, 0) : ids;
            }

            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
            ggml_build_forward_expand(gf, prior);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bf.backend);
            CHECK(buf != nullptr);

            std::vector<float> h_z((size_t) (E * N), 0.0f);
            std::vector<float> h_b((size_t) E, 0.0f);
            for (int64_t t = 0; t < N; ++t) {
                for (int64_t e = 0; e < E; ++e) {
                    // Token-dependent ties: column t gets its own distinct preferred cluster
                    h_z[(size_t) (t * E + e)] = ((e >= t * 4 && e < t * 4 + 20) ? 1.0f : 0.0f);
                }
            }
            if (inject_nan) {
                h_z[(size_t) (3 * E + 14)] = std::numeric_limits<float>::quiet_NaN();
            }
            const int32_t zero_s = 0;
            ggml_backend_tensor_set(z, h_z.data(), 0, h_z.size() * sizeof(float));
            ggml_backend_tensor_set(bias, h_b.data(), 0, h_b.size() * sizeof(float));
            ggml_backend_tensor_set(status, &zero_s, 0, sizeof(zero_s));

            CHECK(ggml_backend_graph_compute(bf.backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<int32_t> got((size_t) (T * k * N), -1);
            int32_t got_s = -1;
            ggml_backend_tensor_get(prior, got.data(), 0, got.size() * sizeof(int32_t));
            ggml_backend_tensor_get(status, &got_s, 0, sizeof(got_s));

            CHECK(got_s == (inject_nan ? 1 : 0));
            for (int64_t t = 0; t < N; ++t) {
                std::set<int32_t> uniq;
                for (int j = 0; j < T * k; ++j) {
                    const int32_t id = got[(size_t) (t * T * k + j)];
                    CHECK(id >= 0 && id < E);
                    uniq.insert(id);
                }
                CHECK((int) uniq.size() == T * k);
                if (!inject_nan) {
                    // All 20 preferred experts [t*4 .. t*4+19] tie at highest score;
                    // stable tie-break must pick t*4 .. t*4+15 in exact ascending order!
                    for (int j = 0; j < T * k; ++j) {
                        CHECK(got[(size_t) (t * T * k + j)] == (int32_t) (t * 4 + j));
                    }
                }
            }

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
}

static void test_patch3_scheduler_and_vk_graph_optimize_status(const std::vector<BackendFixture> & backends) {
    ggml_backend_t cpu = nullptr;
    ggml_backend_t vk  = nullptr;
    for (const auto & bf : backends) {
        if (bf.name == "CPU") {
            cpu = bf.backend;
        } else if (vk == nullptr && bf.name.rfind("Vulkan", 0) == 0) {
            vk = bf.backend;
        }
    }
    CHECK(cpu != nullptr);
    if (vk == nullptr) {
        return;
    }

    const float qnan    = std::numeric_limits<float>::quiet_NaN();
    const float pos_inf = std::numeric_limits<float>::infinity();

    // ------------------------------------------------------------------------
    // Bug 1 Regression A: CPU-preallocated status (= 8) + Vulkan-computed a (NaN)
    // ggml_backend_sched MUST NOT copy status to a discarded Vulkan temp buffer;
    // caller's CPU-owned status MUST become 9!
    // ------------------------------------------------------------------------
    {
        ggml_backend_t sched_backends[2] = { vk, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(sched_backends, nullptr, 2, 1024, false, true);
        CHECK(sched != nullptr);

        ggml_init_params wp{ 2 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_vk  = ggml_init(wp);
        ggml_context * ctx_cpu = ggml_init(wp);
        ggml_context * ctx_g   = ggml_init(wp);

        ggml_tensor * w_x    = ggml_new_tensor_1d(ctx_vk,  GGML_TYPE_F32, 8);
        ggml_tensor * w_y    = ggml_new_tensor_1d(ctx_vk,  GGML_TYPE_F32, 8);
        ggml_tensor * status = ggml_new_tensor_1d(ctx_cpu, GGML_TYPE_I32, 1);
        ggml_set_name(w_x, "w_x");
        ggml_set_name(w_y, "w_y");
        ggml_set_name(status, "cpu_status");

        ggml_backend_buffer_t buf_vk  = ggml_backend_alloc_ctx_tensors(ctx_vk, vk);
        ggml_backend_buffer_t buf_cpu = ggml_backend_alloc_ctx_tensors(ctx_cpu, cpu);
        CHECK(buf_vk != nullptr && buf_cpu != nullptr);
        ggml_backend_buffer_set_usage(buf_vk, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float> hx(8, 1.0f), hy(8, 2.0f);
        hx[3] = qnan;
        int32_t init_s = 8;
        ggml_backend_tensor_set(w_x, hx.data(), 0, hx.size() * sizeof(float));
        ggml_backend_tensor_set(w_y, hy.data(), 0, hy.size() * sizeof(float));
        ggml_backend_tensor_set(status, &init_s, 0, sizeof(init_s));

        ggml_tensor * sum     = ggml_add(ctx_g, w_x, w_y);
        ggml_tensor * checked = ggml_checked_finite(ctx_g, sum, status);
        ggml_set_output(checked);

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, checked);

        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, sum) == vk);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, checked) == cpu);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        int32_t got_s = -1;
        std::vector<float> got_c(8, 0.0f);
        ggml_backend_tensor_get(status, &got_s, 0, sizeof(got_s));
        ggml_backend_tensor_get(checked, got_c.data(), 0, got_c.size() * sizeof(float));
        CHECK(got_s == 9);
        CHECK(f32_bits(got_c[3]) == 0xff7fffffu);
        CHECK(got_c[0] == 3.0f);

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_vk);
        ggml_backend_buffer_free(buf_cpu);
        ggml_free(ctx_g);
        ggml_free(ctx_vk);
        ggml_free(ctx_cpu);
    }

    // ------------------------------------------------------------------------
    // Bug 1 Regression B: ggml_set_input(status) (unallocated CPU-assigned leaf)
    // + Vulkan-computed non-finite a -> status MUST become 9!
    // ------------------------------------------------------------------------
    {
        ggml_backend_t sched_backends[2] = { vk, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(sched_backends, nullptr, 2, 1024, false, true);
        CHECK(sched != nullptr);

        ggml_init_params wp{ 2 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_vk = ggml_init(wp);
        ggml_context * ctx_g  = ggml_init(wp);

        ggml_tensor * w_x = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_F32, 8);
        ggml_tensor * w_y = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_F32, 8);
        ggml_backend_buffer_t buf_vk = ggml_backend_alloc_ctx_tensors(ctx_vk, vk);
        CHECK(buf_vk != nullptr);
        ggml_backend_buffer_set_usage(buf_vk, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float> hx(8, 1.0f), hy(8, 2.0f);
        hx[5] = pos_inf;
        ggml_backend_tensor_set(w_x, hx.data(), 0, hx.size() * sizeof(float));
        ggml_backend_tensor_set(w_y, hy.data(), 0, hy.size() * sizeof(float));

        ggml_tensor * status = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I32, 1);
        ggml_set_name(status, "input_status");
        ggml_set_input(status);

        ggml_tensor * sum     = ggml_add(ctx_g, w_x, w_y);
        ggml_tensor * checked = ggml_checked_finite(ctx_g, sum, status);
        ggml_set_output(checked);

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, checked);

        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        int32_t init_s = 8;
        ggml_backend_tensor_set(status, &init_s, 0, sizeof(init_s));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        int32_t got_s = -1;
        ggml_backend_tensor_get(status, &got_s, 0, sizeof(got_s));
        CHECK(got_s == 9);

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_vk);
        ggml_free(ctx_g);
        ggml_free(ctx_vk);
    }

    // ------------------------------------------------------------------------
    // Bug 1 Regression C: Vulkan-owned status + mixed-backend chained checks
    // ------------------------------------------------------------------------
    {
        ggml_backend_t sched_backends[2] = { vk, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(sched_backends, nullptr, 2, 1024, false, true);
        CHECK(sched != nullptr);

        ggml_init_params wp{ 2 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_vk  = ggml_init(wp);
        ggml_context * ctx_cpu = ggml_init(wp);
        ggml_context * ctx_g   = ggml_init(wp);

        ggml_tensor * w_vk   = ggml_new_tensor_1d(ctx_vk,  GGML_TYPE_F32, 8);
        ggml_tensor * w_cpu  = ggml_new_tensor_1d(ctx_cpu, GGML_TYPE_F32, 8);
        ggml_tensor * status = ggml_new_tensor_1d(ctx_vk,  GGML_TYPE_I32, 1);
        ggml_backend_buffer_t buf_vk  = ggml_backend_alloc_ctx_tensors(ctx_vk, vk);
        ggml_backend_buffer_t buf_cpu = ggml_backend_alloc_ctx_tensors(ctx_cpu, cpu);
        CHECK(buf_vk != nullptr && buf_cpu != nullptr);
        ggml_backend_buffer_set_usage(buf_vk, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_set_usage(buf_cpu, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float> hvk(8, 1.0f), hcpu(8, 2.0f);
        hcpu[2] = pos_inf;
        int32_t init_s = 8;
        ggml_backend_tensor_set(w_vk,  hvk.data(),  0, hvk.size()  * sizeof(float));
        ggml_backend_tensor_set(w_cpu, hcpu.data(), 0, hcpu.size() * sizeof(float));
        ggml_backend_tensor_set(status, &init_s, 0, sizeof(init_s));

        ggml_tensor * c0 = ggml_checked_finite(ctx_g, ggml_scale(ctx_g, w_vk, 1.0f), status);
        ggml_tensor * c1 = ggml_checked_finite(ctx_g, ggml_scale(ctx_g, w_cpu, 1.0f), status);
        ggml_tensor * out = ggml_add(ctx_g, c0, c1);
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, out);

        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, c0) == vk);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, c1) == vk);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        int32_t got_s = -1;
        ggml_backend_tensor_get(status, &got_s, 0, sizeof(got_s));
        CHECK(got_s == 9);

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_vk);
        ggml_backend_buffer_free(buf_cpu);
        ggml_free(ctx_g);
        ggml_free(ctx_vk);
        ggml_free(ctx_cpu);
    }

    // ------------------------------------------------------------------------
    // Bug 2 Regression: Vulkan ggml_vk_graph_optimize MUST NOT reorder a
    // downstream read of status (CPY / CAST+ADD) ahead of GGML_OP_CHECKED_FINITE!
    // ------------------------------------------------------------------------
    {
        ggml_backend_t sched_backends[2] = { vk, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(sched_backends, nullptr, 2, 1024, false, true);
        CHECK(sched != nullptr);

        ggml_init_params wp{ 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_vk = ggml_init(wp);
        ggml_context * ctx_g  = ggml_init(wp);

        ggml_tensor * x_vk    = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_F32, 16);
        ggml_tensor * y_vk    = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_F32, 16);
        ggml_tensor * one_vk  = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_F32, 1);
        ggml_tensor * status  = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_I32, 1);
        ggml_tensor * cpy_dst = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_I32, 1);
        ggml_set_name(status, "vk_status");
        ggml_set_name(cpy_dst, "vk_status_cpy_dst");

        ggml_backend_buffer_t buf_vk = ggml_backend_alloc_ctx_tensors(ctx_vk, vk);
        CHECK(buf_vk != nullptr);
        ggml_backend_buffer_set_usage(buf_vk, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float> hx(16, 1.0f), hy(16, 2.0f);
        hx[7] = qnan;
        const float one_val = 1.0f;
        const int32_t init_s = 8;
        const int32_t init_cpy = -1;
        ggml_backend_tensor_set(x_vk,    hx.data(), 0, hx.size() * sizeof(float));
        ggml_backend_tensor_set(y_vk,    hy.data(), 0, hy.size() * sizeof(float));
        ggml_backend_tensor_set(one_vk,  &one_val,  0, sizeof(one_val));
        ggml_backend_tensor_set(status,  &init_s,   0, sizeof(init_s));
        ggml_backend_tensor_set(cpy_dst, &init_cpy, 0, sizeof(init_cpy));

        // Node 0: prep = ADD(x_vk, y_vk) (contains NaN at [7])
        ggml_tensor * prep = ggml_add(ctx_g, x_vk, y_vk);
        // Node 1: checked = CHECKED_FINITE(prep, status) -> mutates status 8 -> 9
        ggml_tensor * checked = ggml_checked_finite(ctx_g, prep, status);
        // Independent downstream reads of status placed AFTER checked in the graph:
        // Without Bug 2's fix, ggml_vk_graph_optimize pulled these ahead of checked!
        ggml_tensor * status_cpy  = ggml_cpy(ctx_g, status, cpy_dst);
        ggml_tensor * status_f32  = ggml_cast(ctx_g, status, GGML_TYPE_F32);
        ggml_tensor * status_plus = ggml_add(ctx_g, status_f32, one_vk);
        ggml_set_output(checked);
        ggml_set_output(status_cpy);
        ggml_set_output(status_plus);

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, checked);
        ggml_build_forward_expand(gf, status_cpy);
        ggml_build_forward_expand(gf, status_plus);

        // ggml_backend_sched_alloc_graph invokes ggml_vk_graph_optimize!
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, checked) == vk);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, status_cpy) == vk);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, status_plus) == vk);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        int32_t got_s = -1;
        int32_t got_cpy = -1;
        float   got_plus = 0.0f;
        std::vector<float> got_c(16, 0.0f);
        ggml_backend_tensor_get(status,      &got_s,       0, sizeof(got_s));
        ggml_backend_tensor_get(cpy_dst,     &got_cpy,     0, sizeof(got_cpy));
        ggml_backend_tensor_get(status_plus, &got_plus,    0, sizeof(got_plus));
        ggml_backend_tensor_get(checked,     got_c.data(), 0, got_c.size() * sizeof(float));

        CHECK(got_s == 9);
        CHECK(got_cpy == 9);
        CHECK(std::fabs(got_plus - 10.0f) < 1e-6f);
        CHECK(f32_bits(got_c[7]) == 0xff7fffffu);
        CHECK(got_c[0] == 3.0f);

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_vk);
        ggml_free(ctx_g);
        ggml_free(ctx_vk);
    }

    // ------------------------------------------------------------------------
    // Bug 2 Regression B: graph-owned compute status with WAW (reset CPY ->
    // CHECKED_FINITE) and RAW (CHECKED_FINITE -> status_read) under
    // ggml_vk_graph_optimize enabled!
    // ------------------------------------------------------------------------
    {
        ggml_backend_t sched_backends[2] = { vk, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(sched_backends, nullptr, 2, 1024, false, true);
        CHECK(sched != nullptr);

        ggml_init_params wp{ 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_vk = ggml_init(wp);
        ggml_context * ctx_g  = ggml_init(wp);

        ggml_tensor * x_vk      = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_F32, 16);
        ggml_tensor * y_vk      = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_F32, 16);
        ggml_tensor * init_val  = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_I32, 1);
        ggml_tensor * status    = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_I32, 1);
        ggml_backend_buffer_t buf_vk = ggml_backend_alloc_ctx_tensors(ctx_vk, vk);
        CHECK(buf_vk != nullptr);
        ggml_backend_buffer_set_usage(buf_vk, GGML_BACKEND_BUFFER_USAGE_ANY);

        std::vector<float> hx(16, 1.0f), hy(16, 2.0f);
        hx[4] = pos_inf;
        const int32_t reset_to = 8;
        const int32_t stale_s  = 0x7f; // must be overwritten by reset_cpy BEFORE checked_finite!
        ggml_backend_tensor_set(x_vk,     hx.data(), 0, hx.size() * sizeof(float));
        ggml_backend_tensor_set(y_vk,     hy.data(), 0, hy.size() * sizeof(float));
        ggml_backend_tensor_set(init_val, &reset_to, 0, sizeof(reset_to));
        ggml_backend_tensor_set(status,   &stale_s,  0, sizeof(stale_s));

        ggml_tensor * prep      = ggml_add(ctx_g, x_vk, y_vk);
        ggml_tensor * reset_cpy = ggml_cpy(ctx_g, init_val, status);
        ggml_tensor * checked   = ggml_checked_finite(ctx_g, prep, status);
        ggml_tensor * read_f32  = ggml_cast(ctx_g, status, GGML_TYPE_F32);
        ggml_set_output(checked);
        ggml_set_output(read_f32);

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, prep);
        ggml_build_forward_expand(gf, reset_cpy);
        ggml_build_forward_expand(gf, checked);
        ggml_build_forward_expand(gf, read_f32);

        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, reset_cpy) == vk);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, checked) == vk);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, read_f32) == vk);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        int32_t got_s = -1;
        float   got_f = 0.0f;
        ggml_backend_tensor_get(status,   &got_s, 0, sizeof(got_s));
        ggml_backend_tensor_get(read_f32, &got_f, 0, sizeof(got_f));
        CHECK(got_s == 9);
        CHECK(std::fabs(got_f - 9.0f) < 1e-6f);

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_vk);
        ggml_free(ctx_g);
        ggml_free(ctx_vk);
    }
}

static void test_patch3_pass2_audit_regressions(const std::vector<BackendFixture> & backends) {
    ggml_backend_t cpu = nullptr;
    ggml_backend_t vk  = nullptr;
    for (const auto & bf : backends) {
        if (bf.name == "CPU") {
            cpu = bf.backend;
        } else {
            vk = bf.backend;
        }
    }
    CHECK(cpu != nullptr);

    // P1-1: Stale cross-backend status copies in ggml_backend_sched.
    // Read status on backend B (before=8), mutate status via CHECKED_FINITE on owning backend A (owner=9),
    // then read status again on backend B -> must observe fresh after=9 in BOTH CPU->Vulkan and Vulkan->CPU
    // (including parallel=false/true and status as a view of a backing tensor).
    if (vk != nullptr) {
        for (int dir = 0; dir < 2; ++dir) {
            ggml_backend_t owner  = (dir == 0) ? cpu : vk;
            ggml_backend_t reader = (dir == 0) ? vk  : cpu;
            for (bool parallel : { false, true }) {
                for (bool use_view : { false, true }) {
                    ggml_init_params p_own{ 1024 * 1024, nullptr, true };
                    ggml_context * ctx_own = ggml_init(p_own);
                    ggml_tensor * a = ggml_new_tensor_1d(ctx_own, GGML_TYPE_F32, 4);
                    ggml_tensor * backing = ggml_new_tensor_1d(ctx_own, GGML_TYPE_I32, use_view ? 4 : 1);
                    ggml_backend_buffer_t buf_own = ggml_backend_alloc_ctx_tensors(ctx_own, owner);
                    CHECK(buf_own != nullptr);

                    const float a_vals[4] = { 1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f };
                    ggml_backend_tensor_set(a, a_vals, 0, sizeof(a_vals));
                    const int32_t init_backing[4] = { 77, 8, 55, 66 };
                    if (use_view) {
                        ggml_backend_tensor_set(backing, init_backing, 0, sizeof(init_backing));
                    } else {
                        const int32_t s8 = 8;
                        ggml_backend_tensor_set(backing, &s8, 0, sizeof(s8));
                    }

                    ggml_init_params p_g{ 4 * 1024 * 1024, nullptr, true };
                    ggml_context * ctx_g = ggml_init(p_g);
                    ggml_set_input(backing);
                    ggml_tensor * status = use_view ? ggml_view_1d(ctx_g, backing, 1, sizeof(int32_t)) : backing;

                    ggml_tensor * before_f32 = ggml_cast(ctx_g, status, GGML_TYPE_F32);
                    ggml_tensor * checked    = ggml_checked_finite(ctx_g, a, status);
                    ggml_tensor * after_f32  = ggml_cast(ctx_g, status, GGML_TYPE_F32);
                    ggml_set_output(before_f32);
                    ggml_set_output(checked);
                    ggml_set_output(after_f32);

                    ggml_backend_t sched_backends[2] = { vk, cpu };
                    ggml_backend_sched_t sched = ggml_backend_sched_new(sched_backends, nullptr, 2, 1024, parallel, true);
                    CHECK(sched != nullptr);
                    ggml_backend_sched_set_tensor_backend(sched, before_f32, reader);
                    ggml_backend_sched_set_tensor_backend(sched, after_f32,  reader);

                    ggml_cgraph * gf = ggml_new_graph(ctx_g);
                    ggml_build_forward_expand(gf, before_f32);
                    ggml_build_forward_expand(gf, checked);
                    ggml_build_forward_expand(gf, after_f32);

                    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
                    CHECK(ggml_backend_sched_get_tensor_backend(sched, before_f32) == reader);
                    CHECK(ggml_backend_sched_get_tensor_backend(sched, checked)    == owner);
                    CHECK(ggml_backend_sched_get_tensor_backend(sched, after_f32)  == reader);
                    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

                    float   got_before = 0.0f;
                    float   got_after  = 0.0f;
                    int32_t got_owner  = -1;
                    ggml_backend_tensor_get(before_f32, &got_before, 0, sizeof(got_before));
                    ggml_backend_tensor_get(after_f32,  &got_after,  0, sizeof(got_after));
                    ggml_backend_tensor_get(status,     &got_owner,  0, sizeof(got_owner));
                    CHECK(std::fabs(got_before - 8.0f) < 1e-6f);
                    CHECK(got_owner == 9);
                    CHECK(std::fabs(got_after  - 9.0f) < 1e-6f);

                    ggml_backend_sched_free(sched);
                    ggml_backend_buffer_free(buf_own);
                    ggml_free(ctx_g);
                    ggml_free(ctx_own);
                }
            }
        }
    }

    // P1-2: Vulkan ggml_vk_graph_optimize pull-forward of RMS_NORM -> VIEW -> SET_ROWS
    // must NEVER jump ahead of an earlier unscheduled CHECKED_FINITE that mutates status.
    if (vk != nullptr) {
        ggml_init_params p_vk{ 1024 * 1024, nullptr, true };
        ggml_context * ctx_vk = ggml_init(p_vk);
        ggml_tensor * a      = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_F32, 4);
        ggml_tensor * status = ggml_new_tensor_1d(ctx_vk, GGML_TYPE_I32, 1);
        ggml_tensor * x      = ggml_new_tensor_2d(ctx_vk, GGML_TYPE_F32, 4, 1);
        ggml_tensor * table  = ggml_new_tensor_2d(ctx_vk, GGML_TYPE_F32, 4, 16);
        ggml_backend_buffer_t buf_vk = ggml_backend_alloc_ctx_tensors(ctx_vk, vk);
        CHECK(buf_vk != nullptr);

        const float   a_vals[4] = { 1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f };
        const int32_t s_init    = 8;
        const float   x_vals[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        std::vector<float> table_zeros(4 * 16, 0.0f);
        ggml_backend_tensor_set(a,      a_vals,             0, sizeof(a_vals));
        ggml_backend_tensor_set(status, &s_init,            0, sizeof(s_init));
        ggml_backend_tensor_set(x,      x_vals,             0, sizeof(x_vals));
        ggml_backend_tensor_set(table,  table_zeros.data(), 0, table_zeros.size() * sizeof(float));

        ggml_init_params p_g{ 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(p_g);
        // prep -> checked depends on prep so checked is unscheduled when rms is pulled behind prep;
        // rms -> view -> set_rows reads status as its row index and must stay AFTER checked.
        ggml_tensor * prep     = ggml_scale(ctx_g, a, 1.0f);
        ggml_tensor * checked  = ggml_checked_finite(ctx_g, prep, status);
        ggml_tensor * rms      = ggml_rms_norm(ctx_g, x, 1e-5f);
        ggml_tensor * rms_view = ggml_view_2d(ctx_g, rms, 4, 1, rms->nb[1], 0);
        ggml_tensor * set_rows = ggml_set_rows(ctx_g, table, rms_view, status);
        ggml_set_output(checked);
        ggml_set_output(set_rows);

        ggml_backend_t sched_backends[2] = { vk, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(sched_backends, nullptr, 2, 1024, false, true);
        CHECK(sched != nullptr);

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, prep);
        ggml_build_forward_expand(gf, checked);
        ggml_build_forward_expand(gf, set_rows);

        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, checked)  == vk);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, set_rows) == vk);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> got_table(4 * 16, -1.0f);
        int32_t got_s = -1;
        ggml_backend_tensor_get(table,  got_table.data(), 0, got_table.size() * sizeof(float));
        ggml_backend_tensor_get(status, &got_s,           0, sizeof(got_s));
        CHECK(got_s == 9);
        // Row 8 must remain untouched (0.0f); row 9 must contain the RMS-normed values (> 0.0f).
        for (int c = 0; c < 4; ++c) {
            CHECK(std::fabs(got_table[8 * 4 + c]) < 1e-6f);
            CHECK(got_table[9 * 4 + c] > 0.1f);
        }

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_vk);
        ggml_free(ctx_g);
        ggml_free(ctx_vk);
    }

    // P1-3: Status view of a gallocr-managed backing tensor must keep its backing root
    // marked OUTPUT so subsequent ARGSORT cannot reuse/corrupt the backing storage.
    for (const auto & bf : backends) {
        ggml_init_params p_in{ 1024 * 1024, nullptr, true };
        ggml_context * ctx_in = ggml_init(p_in);
        ggml_tensor * seed_i32 = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, 16);
        ggml_tensor * a        = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 4);
        ggml_tensor * scores   = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, bf.backend);
        CHECK(buf_in != nullptr);

        std::vector<int32_t> h_seed(16, 0);
        h_seed[1] = 8;
        const float h_a[4] = { 1.0f, std::numeric_limits<float>::infinity(), 2.0f, 3.0f };
        std::vector<float> h_scores(16);
        for (int i = 0; i < 16; ++i) {
            h_scores[i] = float((i * 7 + 3) % 16);
        }
        ggml_backend_tensor_set(seed_i32, h_seed.data(),   0, h_seed.size()   * sizeof(int32_t));
        ggml_backend_tensor_set(a,        h_a,             0, sizeof(h_a));
        ggml_backend_tensor_set(scores,   h_scores.data(), 0, h_scores.size() * sizeof(float));

        ggml_init_params p_g{ 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(p_g);
        // backing is allocated by ggml_gallocr (no external buffer); status_view aliases backing[1].
        ggml_tensor * backing     = ggml_dup(ctx_g, seed_i32);
        ggml_tensor * status_view = ggml_view_1d(ctx_g, backing, 1, sizeof(int32_t));
        ggml_tensor * checked     = ggml_checked_finite(ctx_g, a, status_view);
        ggml_tensor * top4        = ggml_argsort_top_k_stable_desc(ctx_g, scores, 4);
        CHECK((backing->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
        CHECK((status_view->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
        ggml_set_output(checked);
        ggml_set_output(top4);

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, checked);
        ggml_build_forward_expand(gf, top4);

        ggml_gallocr_t gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bf.backend));
        CHECK(ggml_gallocr_alloc_graph(gallocr, gf));
        CHECK(ggml_backend_graph_compute(bf.backend, gf) == GGML_STATUS_SUCCESS);

        int32_t got_view = -1;
        std::vector<int32_t> got_backing(16, -1);
        ggml_backend_tensor_get(status_view, &got_view,          0, sizeof(got_view));
        ggml_backend_tensor_get(backing,     got_backing.data(), 0, got_backing.size() * sizeof(int32_t));
        CHECK(got_view == 9);
        CHECK(got_backing[1] == 9);

        ggml_gallocr_free(gallocr);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    }

    // P2-4: CPU stable descending top-k on non-contiguous / transposed F32 input (nb[0] != sizeof(float)).
    {
        ggml_init_params p{ 2 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        // mat has shape [2, 3]; transpose has shape [3, 2] with nb[0]=8, nb[1]=4:
        // row 0 = [1, 5, 5] -> stable desc top-2 = [1, 2]
        // row 1 = [3, 2, 4] -> stable desc top-2 = [2, 0]
        ggml_tensor * mat = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 3);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        CHECK(buf != nullptr);

        const float h_mat[6] = { 1.0f, 3.0f, 5.0f, 2.0f, 5.0f, 4.0f };
        ggml_backend_tensor_set(mat, h_mat, 0, sizeof(h_mat));

        ggml_init_params pg{ 2 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(pg);
        ggml_tensor * tr   = ggml_transpose(ctx_g, mat);
        CHECK(tr->nb[0] != sizeof(float));
        ggml_tensor * top2 = ggml_argsort_top_k_stable_desc(ctx_g, tr, 2);
        ggml_set_output(top2);

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, top2);

        ggml_gallocr_t gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(gallocr, gf));
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        std::vector<int32_t> got(6, -1);
        ggml_backend_tensor_get(top2->view_src, got.data(), 0, got.size() * sizeof(int32_t));
        // Row 0: [1, 2, 0] -> top-2 = [1, 2]; Row 1: [2, 0, 1] -> top-2 = [2, 0]
        CHECK(got[0] == 1 && got[1] == 2);
        CHECK(got[3] == 2 && got[4] == 0);

        ggml_gallocr_free(gallocr);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx_g);
        ggml_free(ctx);
    }

    // P2-5: Vulkan supports_op must reject misaligned view offsets for GGML_OP_ARGSORT
    // instead of returning true and aborting in ggml_vk_tensor_subbuffer.
    if (vk != nullptr) {
        const size_t buft_align = ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(vk));
        const size_t align = std::max<size_t>(sizeof(float), buft_align);
        CHECK(align % sizeof(float) == 0);
        const size_t align_elem = align / sizeof(float);
        const size_t n_elems = std::max<size_t>(64, align_elem + 8);

        ggml_init_params p{ 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) n_elems);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
        CHECK(buf != nullptr);

        std::vector<float> h_base(n_elems, 0.0f);
        for (size_t i = 0; i < n_elems; ++i) {
            h_base[i] = float(i % 3);
        }
        // Place tied values starting at byte offset `align` (works for 4, 16, 64, 256, etc.)
        h_base[align_elem + 0] = 1.0f;
        h_base[align_elem + 1] = 5.0f;
        h_base[align_elem + 2] = 5.0f;
        h_base[align_elem + 3] = 2.0f;
        ggml_backend_tensor_set(base, h_base.data(), 0, h_base.size() * sizeof(float));

        ggml_init_params pg{ 2 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(pg);

        // Sub-alignment byte offset must be rejected cleanly by supports_op
        if (buft_align > 1) {
            const size_t bad_off = (buft_align > sizeof(float)) ? sizeof(float) : (buft_align / 2);
            ggml_tensor * v_bad = ggml_view_1d(ctx_g, base, 4, bad_off);
            ggml_tensor * s_bad = ggml_argsort_top_k_stable_desc(ctx_g, v_bad, 2);
            CHECK(!ggml_backend_supports_op(vk, s_bad->view_src));
        }

        // Byte offset == reported buffer-type alignment must be supported and execute cleanly
        ggml_tensor * va = ggml_view_1d(ctx_g, base, 4, align);
        ggml_tensor * sa = ggml_argsort_top_k_stable_desc(ctx_g, va, 2);
        CHECK(ggml_backend_supports_op(vk, sa->view_src));
        ggml_set_output(sa);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, sa);
        ggml_gallocr_t gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(vk));
        CHECK(ggml_gallocr_alloc_graph(gallocr, gf));
        CHECK(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);

        int32_t got[2] = { -1, -1 };
        ggml_backend_tensor_get(sa, got, 0, sizeof(got));
        // [1.0, 5.0, 5.0, 2.0] -> stable desc top-2 = [1, 2]
        CHECK(got[0] == 1 && got[1] == 2);
        ggml_gallocr_free(gallocr);

        // Also verify GGML_OP_CHECKED_FINITE rejects sub-4-byte misaligned view offsets cleanly
        ggml_tensor * bad_view = ggml_view_1d(ctx_g, base, 4, 2);
        ggml_tensor * st_ok    = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I32, 1);
        ggml_tensor * bad_cf   = ggml_checked_finite(ctx_g, bad_view, st_ok);
        CHECK(!ggml_backend_supports_op(vk, bad_cf));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx_g);
        ggml_free(ctx);
    }
}

#ifdef SANDRUNE_TEST_INTERNAL_GRAPH
struct test_moe_graph_builder : public llm_graph_context {
    using llm_graph_context::llm_graph_context;
    using llm_graph_context::build_moe_ffn;
    using llm_graph_context::ctx0;
    using llm_graph_context::gf;
};

static void test_patch3_variable_k_build_moe_ffn(const std::vector<BackendFixture> & backends) {
    const int64_t D = 8;
    const int64_t F = 6;
    const int64_t E = 16;
    const float   w_scale = 2.5f;

    llama_model_params mparams = llama_model_default_params();
    llama_model_minicpm5_moe model(mparams);
    model.arch = LLM_ARCH_MINICPM5_MOE;
    model.hparams = {};
    model.hparams.n_embd = (uint32_t) D;
    model.hparams.n_layer_all = 1;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    model.hparams.n_embd_head_k_full = (uint32_t) D;
    model.hparams.n_embd_head_v_full = (uint32_t) D;
    model.hparams.n_ff_arr.fill((uint32_t) F);
    model.hparams.n_ff_exp_arr.fill((uint32_t) F);
    model.hparams.n_expert = (uint32_t) E;
    // Static layer capacity is 16 while visits request k in {1, 2, 4, 8, 16}!
    model.hparams.n_expert_used_arr.fill(16u);
    model.hparams.n_expert_groups = 0;
    model.hparams.expert_weights_norm = true;
    model.hparams.expert_weights_scale = w_scale;
    model.hparams.expert_weights_norm_eps = 1e-20f;
    model.hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    model.hparams.swiglu_clamp_exp.fill(0.0f);

    std::vector<float> h_up((size_t) (D * F * E));
    std::vector<float> h_gate((size_t) (D * F * E));
    std::vector<float> h_down((size_t) (F * D * E));
    for (size_t i = 0; i < h_up.size(); ++i) {
        h_up[i]   = std::sin(float(i + 1) * 0.13f) * 0.25f;
        h_gate[i] = std::cos(float(i + 1) * 0.17f) * 0.25f;
    }
    for (size_t i = 0; i < h_down.size(); ++i) {
        h_down[i] = std::sin(float(i + 1) * 0.23f) * 0.25f;
    }

    for (const auto & bf : backends) {
        for (int64_t n_tok : { int64_t(1), int64_t(2), int64_t(17) }) {
            for (int64_t k : { int64_t(1), int64_t(2), int64_t(4), int64_t(8), int64_t(16) }) {
                for (bool strided_ids : { false, true }) {
                    // Build deterministic inputs & router logits
                    std::vector<float> h_x((size_t) (D * n_tok));
                    std::vector<float> h_z((size_t) (E * n_tok));
                    for (int64_t t = 0; t < n_tok; ++t) {
                        for (int64_t d = 0; d < D; ++d) {
                            h_x[(size_t) (t * D + d)] = std::sin(float((t + 1) * 7 + d) * 0.31f);
                        }
                        for (int64_t e = 0; e < E; ++e) {
                            // Ties + overlapping IDs across tokens
                            h_z[(size_t) (t * E + e)] = float((e + t * 3) % 5) * 0.2f - 0.4f;
                        }
                    }

                    // Analytical FP32 reference
                    std::vector<float> ref_out((size_t) (D * n_tok), 0.0f);
                    for (int64_t t = 0; t < n_tok; ++t) {
                        std::vector<float> prob((size_t) E);
                        for (int64_t e = 0; e < E; ++e) {
                            prob[(size_t) e] = 1.0f / (1.0f + std::exp(-h_z[(size_t) (t * E + e)]));
                        }
                        auto ids = ref_stable_desc_top_k_row(prob, (int) k);
                        float wsum = 0.0f;
                        for (int64_t j = 0; j < k; ++j) {
                            wsum += prob[(size_t) ids[(size_t) j]];
                        }
                        for (int64_t j = 0; j < k; ++j) {
                            const int32_t eid = ids[(size_t) j];
                            const float w = w_scale * prob[(size_t) eid] / (wsum + 1e-20f);
                            std::vector<float> act((size_t) F, 0.0f);
                            for (int64_t f = 0; f < F; ++f) {
                                float g = 0.0f, u = 0.0f;
                                for (int64_t d = 0; d < D; ++d) {
                                    const float xv = h_x[(size_t) (t * D + d)];
                                    g += h_gate[(size_t) ((eid * F + f) * D + d)] * xv;
                                    u += h_up  [(size_t) ((eid * F + f) * D + d)] * xv;
                                }
                                const float silu_g = g / (1.0f + std::exp(-g));
                                act[(size_t) f] = silu_g * u;
                            }
                            for (int64_t d = 0; d < D; ++d) {
                                float acc = 0.0f;
                                for (int64_t f = 0; f < F; ++f) {
                                    acc += h_down[(size_t) ((eid * D + d) * F + f)] * act[(size_t) f];
                                }
                                ref_out[(size_t) (t * D + d)] += w * acc;
                            }
                        }
                    }

                    // Build graph via real llm_graph_context::build_moe_ffn(..., variable_k=true)
                    ggml_init_params wp{ 4 * 1024 * 1024, nullptr, true };
                    ggml_context * wctx = ggml_init(wp);
                    ggml_tensor * t_x    = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, n_tok);
                    ggml_tensor * t_z    = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, n_tok);
                    ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, D, F, E);
                    ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, D, F, E);
                    ggml_tensor * t_down = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, F, D, E);
                    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, bf.backend);
                    CHECK(wbuf != nullptr);
                    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    ggml_backend_tensor_set(t_x,    h_x.data(),    0, h_x.size()    * sizeof(float));
                    ggml_backend_tensor_set(t_z,    h_z.data(),    0, h_z.size()    * sizeof(float));
                    ggml_backend_tensor_set(t_up,   h_up.data(),   0, h_up.size()   * sizeof(float));
                    ggml_backend_tensor_set(t_gate, h_gate.data(), 0, h_gate.size() * sizeof(float));
                    ggml_backend_tensor_set(t_down, h_down.data(), 0, h_down.size() * sizeof(float));

                    llama_cparams cparams = {};
                    cparams.n_ctx = 64;
                    cparams.n_ubatch = (uint32_t) n_tok;
                    cparams.moe_random_routing = false;

                    llama_ubatch ubatch = {};
                    ubatch.n_tokens = (uint32_t) n_tok;

                    llama_adapter_loras empty_loras;
                    llm_graph_result gres(2048);
                    llm_graph_params gparams = {};
                    gparams.model       = &model;
                    gparams.cparams     = cparams;
                    gparams.ubatch      = ubatch;
                    gparams.gtype       = LLM_GRAPH_TYPE_DEFAULT;
                    gparams.sched       = nullptr;
                    gparams.backend_cpu = bf.backend;
                    gparams.cvec        = nullptr;
                    gparams.loras       = &empty_loras;
                    gparams.mctx        = nullptr;
                    gparams.cross       = nullptr;
                    gparams.moe_cache   = nullptr;
                    gparams.n_outputs   = (uint32_t) n_tok;
                    gparams.res         = &gres;

                    test_moe_graph_builder builder(gparams);
                    ggml_tensor * sel_override = nullptr;
                    if (strided_ids) {
                        // Strided view straight from ggml_argsort_top_k_stable_desc
                        sel_override = ggml_argsort_top_k_stable_desc(
                            builder.ctx0, ggml_sigmoid(builder.ctx0, t_z), (int) k);
                    }
                    ggml_tensor * moe_out = builder.build_moe_ffn(
                        t_x,
                        nullptr, t_up, t_gate, t_down, nullptr,
                        E, k,
                        LLM_FFN_SILU,
                        true,
                        w_scale,
                        LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
                        0,
                        t_z,
                        nullptr,
                        sel_override,
                        nullptr,
                        1e-5f,
                        /* variable_k = */ true);

                    CHECK(moe_out != nullptr);
                    CHECK(moe_out->ne[0] == D);
                    CHECK(moe_out->ne[1] == n_tok);
                    CHECK(ggml_is_contiguous(moe_out));
                    ggml_set_output(moe_out);
                    ggml_build_forward_expand(builder.gf, moe_out);

                    ggml_gallocr_t gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bf.backend));
                    CHECK(ggml_gallocr_alloc_graph(gallocr, builder.gf));
                    CHECK(ggml_backend_graph_compute(bf.backend, builder.gf) == GGML_STATUS_SUCCESS);

                    std::vector<float> got((size_t) (D * n_tok), 0.0f);
                    ggml_backend_tensor_get(moe_out, got.data(), 0, got.size() * sizeof(float));

                    float max_diff = 0.0f;
                    for (size_t i = 0; i < got.size(); ++i) {
                        CHECK(std::isfinite(got[i]) && std::isfinite(ref_out[i]));
                        max_diff = std::max(max_diff, std::fabs(got[i] - ref_out[i]));
                    }
                    // CPU runs pure FP32; Vulkan mul_mm_id (tpe > 8) uses FP16 tile inputs
                    const float tol = (bf.name == "CPU") ? 1e-5f : 1e-3f;
                    CHECK(max_diff < tol);

                    ggml_gallocr_free(gallocr);
                    ggml_backend_buffer_free(wbuf);
                    ggml_free(wctx);
                }
            }
        }
    }

    // Verify random routing rejection in variable-k / v3 mode
    {
        ggml_init_params wp{ 2 * 1024 * 1024, nullptr, true };
        ggml_context * wctx = ggml_init(wp);
        ggml_tensor * t_x    = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, 1);
        ggml_tensor * t_z    = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, 1);
        ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, D, F, E);
        ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, D, F, E);
        ggml_tensor * t_down = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, F, D, E);

        llama_cparams cparams = {};
        cparams.n_ctx = 64;
        cparams.n_ubatch = 1;
        cparams.moe_random_routing = true;

        llama_ubatch ubatch = {};
        ubatch.n_tokens = 1;

        llama_adapter_loras empty_loras;
        llm_graph_result gres(512);
        llm_graph_params gparams = {};
        gparams.model     = &model;
        gparams.cparams   = cparams;
        gparams.ubatch    = ubatch;
        gparams.gtype     = LLM_GRAPH_TYPE_DEFAULT;
        gparams.loras     = &empty_loras;
        gparams.n_outputs = 1;
        gparams.res       = &gres;

        test_moe_graph_builder builder(gparams);
        CHECK_THROWS(
            builder.build_moe_ffn(
                t_x, nullptr, t_up, t_gate, t_down, nullptr,
                E, 2, LLM_FFN_SILU, true, w_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
                0, t_z, nullptr, nullptr, nullptr, 1e-5f, true),
            "moe_random_routing");
        ggml_free(wctx);
    }
}

// ============================================================================
// Patch 4: End-to-End Sparse Recurrence, Virtual KV Isolation, Hard Exclusion,
// Checked-Finite Fail-Closed, Legacy Regression & Reference Parity Tests
// ============================================================================

struct ScopedEnvVar {
    std::string name;
    bool        had_old = false;
    std::string old_val;

    ScopedEnvVar(const char * var_name, const char * new_val) : name(var_name) {
        const char * cur = std::getenv(var_name);
        if (cur != nullptr) {
            had_old = true;
            old_val = cur;
        }
        set(new_val);
    }

    ~ScopedEnvVar() {
        if (had_old) {
            set(old_val.c_str());
        } else {
            set(nullptr);
        }
    }

    void set(const char * val) {
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val != nullptr) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }

    ScopedEnvVar(const ScopedEnvVar &) = delete;
    ScopedEnvVar & operator=(const ScopedEnvVar &) = delete;
};

struct SyntheticMiniCPM5Config {
    uint32_t n_vocab            = 48;
    uint32_t n_layer            = 6;
    uint32_t n_embd             = 32;
    uint32_t n_head             = 4;
    uint32_t n_head_kv          = 2;
    uint32_t n_embd_head        = 8;
    uint32_t n_ff               = 48;
    uint32_t n_ff_exp           = 16;
    uint32_t n_expert           = 24;
    uint32_t n_expert_used      = 16;
    uint32_t n_expert_shared    = 1;
    uint32_t n_layer_dense_lead = 1;
    float    rms_eps            = 1e-6f;
    float    w_scale            = 2.5f;
    float    rope_freq_base     = 10000.0f;
    bool     adversarial_bias   = true;
    uint32_t seed               = 4201u;
};

struct SyntheticLayerWeights {
    std::vector<float> attn_norm;       // [D]
    std::vector<float> wq;              // [n_head * d_head, D]
    std::vector<float> wk;              // [n_head_kv * d_head, D]
    std::vector<float> wv;              // [n_head_kv * d_head, D]
    std::vector<float> wo;              // [D, n_head * d_head]
    std::vector<float> wqkv_gate;       // [n_head * d_head, D]
    std::vector<float> ffn_norm;        // [D]
    // Dense (il < dense_lead)
    std::vector<float> ffn_gate;        // [n_ff, D]
    std::vector<float> ffn_up;          // [n_ff, D]
    std::vector<float> ffn_down;        // [D, n_ff]
    // MoE (il >= dense_lead)
    std::vector<float> ffn_gate_inp;    // [E, D]
    std::vector<float> ffn_exp_probs_b; // [E]
    std::vector<float> ffn_gate_exps;   // [E, n_ff_exp, D]
    std::vector<float> ffn_up_exps;     // [E, n_ff_exp, D]
    std::vector<float> ffn_down_exps;   // [E, D, n_ff_exp]
    std::vector<float> ffn_gate_shexp;  // [n_ff_shexp, D]
    std::vector<float> ffn_up_shexp;    // [n_ff_shexp, D]
    std::vector<float> ffn_down_shexp;  // [D, n_ff_shexp]
};

struct SyntheticMiniCPM5Weights {
    SyntheticMiniCPM5Config            cfg;
    std::vector<float>                 tok_embd;    // [n_vocab, D]
    std::vector<float>                 output_norm; // [D]
    std::vector<float>                 output;      // [n_vocab, D]
    std::vector<SyntheticLayerWeights> layers;
};

static SyntheticMiniCPM5Weights make_synthetic_minicpm5_weights(const SyntheticMiniCPM5Config & cfg) {
    SyntheticMiniCPM5Weights w;
    w.cfg = cfg;
    std::mt19937 rng(cfg.seed);
    auto fill_rand = [&](std::vector<float> & v, size_t n, float scale) {
        v.resize(n);
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (size_t i = 0; i < n; ++i) {
            v[i] = dist(rng);
        }
    };
    auto fill_norm = [&](std::vector<float> & v, size_t n) {
        v.resize(n);
        std::uniform_real_distribution<float> dist(0.85f, 1.15f);
        for (size_t i = 0; i < n; ++i) {
            v[i] = dist(rng);
        }
    };

    const size_t D    = cfg.n_embd;
    const size_t V    = cfg.n_vocab;
    const size_t Qdim = static_cast<size_t>(cfg.n_head) * cfg.n_embd_head;
    const size_t Kdim = static_cast<size_t>(cfg.n_head_kv) * cfg.n_embd_head;
    const size_t F    = cfg.n_ff;
    const size_t Fe   = cfg.n_ff_exp;
    const size_t E    = cfg.n_expert;
    const size_t Fsh  = static_cast<size_t>(cfg.n_ff_exp) * cfg.n_expert_shared;

    fill_rand(w.tok_embd, V * D, 0.35f);
    fill_norm(w.output_norm, D);
    fill_rand(w.output, V * D, 0.25f);

    w.layers.resize(cfg.n_layer);
    for (uint32_t il = 0; il < cfg.n_layer; ++il) {
        auto & lw = w.layers[il];
        fill_norm(lw.attn_norm, D);
        fill_rand(lw.wq,        Qdim * D, 0.18f);
        fill_rand(lw.wk,        Kdim * D, 0.18f);
        fill_rand(lw.wv,        Kdim * D, 0.18f);
        fill_rand(lw.wo,        D * Qdim, 0.18f);
        fill_rand(lw.wqkv_gate, Qdim * D, 0.18f);
        fill_norm(lw.ffn_norm,  D);

        if (il < cfg.n_layer_dense_lead) {
            fill_rand(lw.ffn_gate, F * D, 0.15f);
            fill_rand(lw.ffn_up,   F * D, 0.15f);
            fill_rand(lw.ffn_down, D * F, 0.15f);
        } else {
            fill_rand(lw.ffn_gate_inp, E * D, 0.22f);
            lw.ffn_exp_probs_b.resize(E);
            if (cfg.adversarial_bias) {
                // Strong descending bias (+0.60 down to +0.02) so early experts would dominate
                // repeat passes unless post-correction -inf hard masking is applied!
                for (size_t e = 0; e < E; ++e) {
                    lw.ffn_exp_probs_b[e] = 0.60f - 0.58f * (static_cast<float>(e) / std::max<size_t>(1u, E - 1u));
                }
            } else {
                fill_rand(lw.ffn_exp_probs_b, E, 0.05f);
            }
            fill_rand(lw.ffn_gate_exps, E * Fe * D, 0.12f);
            fill_rand(lw.ffn_up_exps,   E * Fe * D, 0.12f);
            fill_rand(lw.ffn_down_exps, E * D * Fe, 0.12f);
            if (cfg.n_expert_shared > 0) {
                fill_rand(lw.ffn_gate_shexp, Fsh * D, 0.12f);
                fill_rand(lw.ffn_up_shexp,   Fsh * D, 0.12f);
                fill_rand(lw.ffn_down_shexp, D * Fsh, 0.12f);
            }
        }
    }
    return w;
}

static void write_synthetic_minicpm5_gguf(
        const std::string & path,
        const SyntheticMiniCPM5Weights & w,
        bool tie_embeddings = false) {
    const auto & cfg = w.cfg;
    const llm_arch arch = LLM_ARCH_MINICPM5_MOE;
    auto kv_name = [&](llm_kv key) {
        return llama_arch_kv_name(arch, key);
    };

    gguf_context * gctx = gguf_init_empty();
    CHECK(gctx != nullptr);

    gguf_set_val_str (gctx, kv_name(LLM_KV_GENERAL_ARCHITECTURE).c_str(),     llama_arch_name(arch));
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_VOCAB_SIZE).c_str(),               cfg.n_vocab);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_CONTEXT_LENGTH).c_str(),           256u);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_EMBEDDING_LENGTH).c_str(),         cfg.n_embd);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_BLOCK_COUNT).c_str(),              cfg.n_layer);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_LEADING_DENSE_BLOCK_COUNT).c_str(), cfg.n_layer_dense_lead);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_FEED_FORWARD_LENGTH).c_str(),      cfg.n_ff);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), cfg.n_ff_exp);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_EXPERT_COUNT).c_str(),             cfg.n_expert);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_EXPERT_USED_COUNT).c_str(),        cfg.n_expert_used);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_EXPERT_SHARED_COUNT).c_str(),      cfg.n_expert_shared);
    gguf_set_val_f32 (gctx, kv_name(LLM_KV_EXPERT_WEIGHTS_SCALE).c_str(),     cfg.w_scale);
    gguf_set_val_bool(gctx, kv_name(LLM_KV_EXPERT_WEIGHTS_NORM).c_str(),      true);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_EXPERT_GATING_FUNC).c_str(),       static_cast<uint32_t>(LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID));
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_ATTENTION_HEAD_COUNT).c_str(),     cfg.n_head);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(),  cfg.n_head_kv);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_ATTENTION_KEY_LENGTH).c_str(),     cfg.n_embd_head);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_ATTENTION_VALUE_LENGTH).c_str(),   cfg.n_embd_head);
    gguf_set_val_f32 (gctx, kv_name(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(), cfg.rms_eps);
    gguf_set_val_u32 (gctx, kv_name(LLM_KV_ROPE_DIMENSION_COUNT).c_str(),     cfg.n_embd_head);
    gguf_set_val_f32 (gctx, kv_name(LLM_KV_ROPE_FREQ_BASE).c_str(),           cfg.rope_freq_base);

    std::vector<std::string> tok_strs(cfg.n_vocab);
    std::vector<const char *> tok_ptrs(cfg.n_vocab);
    std::vector<float> tok_scores(cfg.n_vocab, 0.0f);
    for (uint32_t i = 0; i < cfg.n_vocab; ++i) {
        tok_strs[i] = "tok_" + std::to_string(i);
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    gguf_set_val_str (gctx, kv_name(LLM_KV_TOKENIZER_MODEL).c_str(), "test");
    gguf_set_arr_str (gctx, kv_name(LLM_KV_TOKENIZER_LIST).c_str(), tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(gctx, kv_name(LLM_KV_TOKENIZER_SCORES).c_str(), GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());

    const size_t n_tensors_max = 16u + static_cast<size_t>(cfg.n_layer) * 20u;
    ggml_init_params gp{ n_tensors_max * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    CHECK(ctx != nullptr);

    auto add_1d = [&](const std::string & name, const std::vector<float> & data, int64_t ne0) {
        CHECK(static_cast<int64_t>(data.size()) == ne0);
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        t->data = const_cast<float *>(data.data());
        gguf_add_tensor(gctx, t);
    };
    auto add_2d = [&](const std::string & name, const std::vector<float> & data, int64_t ne0, int64_t ne1) {
        CHECK(static_cast<int64_t>(data.size()) == ne0 * ne1);
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        t->data = const_cast<float *>(data.data());
        gguf_add_tensor(gctx, t);
    };
    auto add_3d = [&](const std::string & name, const std::vector<float> & data, int64_t ne0, int64_t ne1, int64_t ne2) {
        CHECK(static_cast<int64_t>(data.size()) == ne0 * ne1 * ne2);
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        t->data = const_cast<float *>(data.data());
        gguf_add_tensor(gctx, t);
    };

    const int64_t D    = cfg.n_embd;
    const int64_t V    = cfg.n_vocab;
    const int64_t Qdim = static_cast<int64_t>(cfg.n_head) * cfg.n_embd_head;
    const int64_t Kdim = static_cast<int64_t>(cfg.n_head_kv) * cfg.n_embd_head;
    const int64_t F    = cfg.n_ff;
    const int64_t Fe   = cfg.n_ff_exp;
    const int64_t E    = cfg.n_expert;
    const int64_t Fsh  = static_cast<int64_t>(cfg.n_ff_exp) * cfg.n_expert_shared;

    add_2d("token_embd.weight",  w.tok_embd,    D, V);
    add_1d("output_norm.weight", w.output_norm, D);
    if (!tie_embeddings) {
        add_2d("output.weight",  w.output,      D, V);
    }

    for (uint32_t il = 0; il < cfg.n_layer; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const auto & lw = w.layers[il];
        add_1d(pfx + "attn_norm.weight", lw.attn_norm, D);
        add_2d(pfx + "attn_q.weight",    lw.wq,        D, Qdim);
        add_2d(pfx + "attn_k.weight",    lw.wk,        D, Kdim);
        add_2d(pfx + "attn_v.weight",    lw.wv,        D, Kdim);
        add_2d(pfx + "attn_output.weight", lw.wo,      Qdim, D);
        add_2d(pfx + "attn_gate.weight", lw.wqkv_gate, D, Qdim);
        add_1d(pfx + "ffn_norm.weight",  lw.ffn_norm,  D);

        if (il < cfg.n_layer_dense_lead) {
            add_2d(pfx + "ffn_gate.weight", lw.ffn_gate, D, F);
            add_2d(pfx + "ffn_up.weight",   lw.ffn_up,   D, F);
            add_2d(pfx + "ffn_down.weight", lw.ffn_down, F, D);
        } else {
            add_2d(pfx + "ffn_gate_inp.weight", lw.ffn_gate_inp, D, E);
            add_1d(pfx + "exp_probs_b.bias",    lw.ffn_exp_probs_b, E);
            add_3d(pfx + "ffn_gate_exps.weight", lw.ffn_gate_exps, D, Fe, E);
            add_3d(pfx + "ffn_up_exps.weight",   lw.ffn_up_exps,   D, Fe, E);
            add_3d(pfx + "ffn_down_exps.weight", lw.ffn_down_exps, Fe, D, E);
            if (cfg.n_expert_shared > 0) {
                add_2d(pfx + "ffn_gate_shexp.weight", lw.ffn_gate_shexp, D, Fsh);
                add_2d(pfx + "ffn_up_shexp.weight",   lw.ffn_up_shexp,   D, Fsh);
                add_2d(pfx + "ffn_down_shexp.weight", lw.ffn_down_shexp, Fsh, D);
            }
        }
    }

    CHECK(gguf_write_to_file(gctx, path.c_str(), false));
    ggml_free(ctx);
    gguf_free(gctx);
}

// Build a non-trivial seeded .kloop v3 binary with realistic non-zero mixers, router deltas,
// halting head, and optional skip bridge so every recurrence equation is actively exercised.
static std::vector<uint8_t> build_seeded_v3_image(const WireBuilderConfig & cfg, uint32_t seed) {
    const uint32_t C      = cfg.Z - cfg.A;
    const uint32_t W      = (C + 31u) / 32u;
    const uint32_t S      = cfg.P - 1u;
    const uint32_t Q      = static_cast<uint32_t>(cfg.plans.size());
    const uint32_t stride = calc_stride(C);

    std::vector<uint8_t> plans_buf;
    for (const auto & plan : cfg.plans) {
        push_u32_le(plans_buf, plan.plan_index);
        push_u32_le(plans_buf, plan.T);
        push_u32_le(plans_buf, plan.mode);
        push_u32_le(plans_buf, plan.policy);
        push_f32_le(plans_buf, plan.beta);
        push_u32_le(plans_buf, 0u);
        push_u32_le(plans_buf, 0u);
        push_u32_le(plans_buf, 0u);

        for (const auto & row : plan.rows) {
            const size_t row_start = plans_buf.size();
            push_u32_le(plans_buf, row.p);
            push_u32_le(plans_buf, row.entry);
            for (uint32_t w = 0u; w < W; ++w) {
                push_u32_le(plans_buf, w < row.mask_words.size() ? row.mask_words[w] : 0u);
            }
            for (uint32_t j = 0u; j < C; ++j) {
                push_u16_le(plans_buf, j < row.budgets.size() ? row.budgets[j] : 0u);
            }
            while (plans_buf.size() - row_start < stride) {
                plans_buf.push_back(0u);
            }
        }
    }

    const uint64_t plans_end     = kv3::KLOOP_V3_HEADER_BYTES + plans_buf.size();
    const uint64_t weight_offset = (plans_end + 63ull) & ~63ull;
    const uint64_t pad_bytes     = weight_offset - plans_end;

    std::mt19937 rng(seed);
    auto rand_f = [&](float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        return dist(rng);
    };

    std::vector<uint8_t> weights_buf;
    // 1. Mixers
    for (uint32_t m = 0u; m < cfg.M; ++m) {
        const int32_t id = (m < cfg.mixer_ids.size()) ? cfg.mixer_ids[m]
            : (m == 0u ? -1 : static_cast<int32_t>(cfg.A + m - 1u));
        push_i32_le(weights_buf, id);
        push_f32_le(weights_buf, rand_f(0.15f, 0.45f)); // tanh_delta_scale in [-1, 1]
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(weights_buf, rand_f(0.85f, 1.15f)); // norm_h
        }
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(weights_buf, rand_f(0.85f, 1.15f)); // norm_s
        }
        for (uint64_t i = 0u; i < static_cast<uint64_t>(cfg.R) * 2u * cfg.D; ++i) {
            push_f32_le(weights_buf, rand_f(-0.18f, 0.18f)); // w_down
        }
        for (uint64_t i = 0u; i < static_cast<uint64_t>(cfg.D) * cfg.R; ++i) {
            push_f32_le(weights_buf, rand_f(-0.18f, 0.18f)); // w_up
        }
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(weights_buf, rand_f(0.10f, 0.35f)); // tanh_gate in [-1, 1]
        }
        for (uint32_t s = 0u; s < S; ++s) {
            push_f32_le(weights_buf, rand_f(0.65f, 1.35f)); // pass_scales in [0, 2]
        }
    }

    // 2. Router deltas
    if ((cfg.flags & kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS) != 0u) {
        for (uint32_t li = 0u; li < cfg.L; ++li) {
            const int32_t rid = (li < cfg.router_ids.size()) ? cfg.router_ids[li] : static_cast<int32_t>(cfg.A + li);
            push_i32_le(weights_buf, rid);
        }
        for (uint64_t i = 0u; i < static_cast<uint64_t>(S) * cfg.L * cfg.E; ++i) {
            push_f32_le(weights_buf, rand_f(-0.20f, 0.20f));
        }
        if ((cfg.flags & kv3::KLOOP_V3_FLAG_HAS_ROUTER_LORA) != 0u) {
            for (uint64_t i = 0u; i < static_cast<uint64_t>(S) * cfg.r * cfg.D; ++i) {
                push_f32_le(weights_buf, rand_f(-0.15f, 0.15f));
            }
            for (uint64_t i = 0u; i < static_cast<uint64_t>(S) * cfg.L * cfg.E * cfg.r; ++i) {
                push_f32_le(weights_buf, rand_f(-0.15f, 0.15f));
            }
        }
    }

    // 3. Halting head
    if ((cfg.flags & kv3::KLOOP_V3_FLAG_HAS_HALTING_HEAD) != 0u) {
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(weights_buf, rand_f(0.85f, 1.15f));
        }
        for (uint32_t i = 0u; i < cfg.D; ++i) {
            push_f32_le(weights_buf, rand_f(-0.20f, 0.20f));
        }
        push_f32_le(weights_buf, rand_f(-0.20f, 0.20f));
    }

    // 4. Skip bridge
    if ((cfg.flags & kv3::KLOOP_V3_FLAG_HAS_SKIP_BRIDGE) != 0u) {
        for (uint32_t i = 0u; i < cfg.P; ++i) {
            push_f32_le(weights_buf, rand_f(-0.40f, 0.40f)); // pass_res_logits
        }
        for (uint64_t i = 0u; i < static_cast<uint64_t>(cfg.P) * cfg.D; ++i) {
            push_f32_le(weights_buf, rand_f(0.85f, 1.15f)); // skip_norm_weights
        }
        for (uint32_t i = 0u; i < cfg.P; ++i) {
            push_f32_le(weights_buf, rand_f(-0.40f, 0.40f)); // skip_norm_logits
        }
        for (uint32_t i = 0u; i < S; ++i) {
            push_f32_le(weights_buf, rand_f(-0.40f, 0.40f)); // pass_entry_blend_logits
        }
        for (uint64_t i = 0u; i < static_cast<uint64_t>(S) * cfg.D; ++i) {
            push_f32_le(weights_buf, rand_f(0.85f, 1.15f)); // pass_bridge_norm_weights
        }
    }

    const uint64_t file_length = weight_offset + weights_buf.size();

    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(file_length));
    out.insert(out.end(), { 'K', 'L', 'O', 'P' });
    push_u32_le(out, 3u);
    push_u32_le(out, cfg.flags);
    push_u32_le(out, cfg.D);
    push_u32_le(out, cfg.A);
    push_u32_le(out, cfg.Z);
    push_u32_le(out, cfg.R);
    push_u32_le(out, cfg.M);
    push_u32_le(out, cfg.P);
    push_u32_le(out, cfg.L);
    push_u32_le(out, cfg.E);
    push_u32_le(out, cfg.r);
    push_u32_le(out, cfg.decay);
    push_f32_le(out, cfg.halt_threshold);
    push_u32_le(out, 0u);
    push_u32_le(out, 0u);
    out.insert(out.end(), { 'P', 'S', 'P', '3' });
    push_u32_le(out, kv3::KLOOP_V3_HEADER_BYTES);
    push_u64_le(out, file_length);
    push_u32_le(out, cfg.N);
    push_u32_le(out, cfg.B);
    push_u32_le(out, Q);
    push_u32_le(out, cfg.scoring);
    push_u32_le(out, cfg.probe_cap);
    push_f32_le(out, cfg.easy_threshold);
    push_f32_le(out, cfg.hard_threshold);
    push_u32_le(out, stride);
    push_u64_le(out, weight_offset);
    push_u64_le(out, 0u);
    out.insert(out.end(), 32u, 0u);
    out.insert(out.end(), cfg.source_sha.begin(), cfg.source_sha.end());
    out.insert(out.end(), plans_buf.begin(), plans_buf.end());
    out.insert(out.end(), static_cast<size_t>(pad_bytes), 0u);
    out.insert(out.end(), weights_buf.begin(), weights_buf.end());
    recompute_v3_checksum(out);
    return out;
}

static std::vector<uint8_t> build_seeded_v2_image(
        uint32_t D, uint32_t A, uint32_t Z, uint32_t R, uint32_t P, uint32_t E, uint32_t seed) {
    const uint32_t S = P - 1u;
    const uint32_t L = Z - A;
    std::mt19937 rng(seed);
    auto rand_f = [&](float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        return dist(rng);
    };
    const uint32_t flags = MINICPM5_KLOOP_FLAG_DELTA_RMS_MATCH |
                           MINICPM5_KLOOP_FLAG_HAS_PASS_SCALES |
                           MINICPM5_KLOOP_FLAG_HAS_ROUTER_BIAS;
    std::vector<uint8_t> out;
    out.insert(out.end(), { 'K', 'L', 'O', 'P' });
    push_u32_le(out, 2u);    // version 2
    push_u32_le(out, flags);
    push_u32_le(out, D);
    push_u32_le(out, A);
    push_u32_le(out, Z);
    push_u32_le(out, R);
    push_u32_le(out, 2u);    // M=2 (entry + layer A)
    push_u32_le(out, P);
    push_u32_le(out, L);
    push_u32_le(out, E);
    push_u32_le(out, 0u);    // router_delta_rank=0
    push_u32_le(out, 1u);    // inv_sqrt_pass
    push_f32_le(out, 0.5f);
    push_u32_le(out, 0u);
    push_u32_le(out, 0u);
    for (int m = 0; m < 2; ++m) {
        push_i32_le(out, m == 0 ? -1 : static_cast<int32_t>(A));
        push_f32_le(out, 0.25f);
        for (uint32_t i = 0; i < D; ++i) push_f32_le(out, 1.0f);
        for (uint32_t i = 0; i < D; ++i) push_f32_le(out, 1.0f);
        for (uint64_t i = 0; i < static_cast<uint64_t>(R) * 2u * D; ++i) push_f32_le(out, rand_f(-0.15f, 0.15f));
        for (uint64_t i = 0; i < static_cast<uint64_t>(D) * R; ++i) push_f32_le(out, rand_f(-0.15f, 0.15f));
        for (uint32_t i = 0; i < D; ++i) push_f32_le(out, 0.20f);
        for (uint32_t s = 0; s < S; ++s) push_f32_le(out, 1.0f);
    }
    for (uint32_t li = 0; li < L; ++li) push_i32_le(out, static_cast<int32_t>(A + li));
    for (uint64_t i = 0; i < static_cast<uint64_t>(S) * L * E; ++i) push_f32_le(out, rand_f(-0.15f, 0.15f));
    return out;
}

// Pure FP32 scalar reference oracle implementing Astra 6.3 Blueprint Sections 2, 3 & 4 verbatim
struct ReferenceV3Output {
    std::vector<float>                                         logits;   // [n_tok * n_vocab]
    std::vector<float>                                         core0;    // [n_tok * D] post-pass-0 core hidden state
    std::map<std::pair<uint32_t, uint32_t>, std::vector<int32_t>> ids_by_pl; // (pass, phys_il) -> [n_tok * k]
};

static ReferenceV3Output run_reference_minicpm5_v3(
        const SyntheticMiniCPM5Weights & w,
        const std::vector<uint8_t> & kloop_bytes,
        uint32_t plan_index,
        const std::vector<int32_t> & tokens,
        bool probe_pass0_only = false) {
    const kv3::KloopV3Bundle bundle = kv3::parse_kloop_v3(kloop_bytes);
    const auto & hdr  = bundle.header;
    const auto & plan = bundle.plans.at(plan_index);
    const auto & cfg  = w.cfg;
    const size_t n_tok = tokens.size();
    const size_t D     = cfg.n_embd;
    const size_t V     = cfg.n_vocab;
    const size_t Qdim  = static_cast<size_t>(cfg.n_head) * cfg.n_embd_head;
    const size_t Kdim  = static_cast<size_t>(cfg.n_head_kv) * cfg.n_embd_head;
    const size_t E     = cfg.n_expert;
    const size_t Fe    = cfg.n_ff_exp;
    const size_t F     = cfg.n_ff;
    const size_t Fsh   = static_cast<size_t>(cfg.n_ff_exp) * cfg.n_expert_shared;

    auto decode_vec = [&](const kv3::TensorSpan & span) {
        std::vector<float> out;
        kv3::decode_f32_span(kloop_bytes.data(), kloop_bytes.size(), span, out);
        return out;
    };

    struct RefMixer {
        int32_t            layer_id = -2;
        float              tanh_ds  = 0.0f;
        std::vector<float> norm_h, norm_s, w_down, w_up, tanh_gate, pass_scales;
    };
    RefMixer entry_mixer;
    std::vector<RefMixer> layer_mixers(hdr.N);
    for (const auto & md : bundle.mixers) {
        RefMixer rm;
        rm.layer_id    = md.layer_id;
        rm.tanh_ds     = md.tanh_delta_scale;
        rm.norm_h      = decode_vec(md.norm_h);
        rm.norm_s      = decode_vec(md.norm_s);
        rm.w_down      = decode_vec(md.w_down);
        rm.w_up        = decode_vec(md.w_up);
        rm.tanh_gate   = decode_vec(md.tanh_gate);
        rm.pass_scales = md.pass_scales;
        if (md.layer_id == -1) {
            entry_mixer = std::move(rm);
        } else {
            layer_mixers[static_cast<size_t>(md.layer_id)] = std::move(rm);
        }
    }

    std::vector<int32_t> phys_to_moe(hdr.N, -1);
    std::vector<float> r_bias, r_down, r_up;
    if (bundle.router.present) {
        for (size_t li = 0; li < bundle.router.moe_layer_ids.size(); ++li) {
            phys_to_moe[static_cast<size_t>(bundle.router.moe_layer_ids[li])] = static_cast<int32_t>(li);
        }
        r_bias = decode_vec(bundle.router.bias);
        if (bundle.router.has_lora) {
            r_down = decode_vec(bundle.router.lora_down);
            r_up   = decode_vec(bundle.router.lora_up);
        }
    }

    std::vector<float> br_skip_w, br_entry_w;
    if (bundle.skip_bridge.present) {
        br_skip_w  = decode_vec(bundle.skip_bridge.skip_norm_weights);
        br_entry_w = decode_vec(bundle.skip_bridge.pass_bridge_norm_weights);
    }

    using Mat = std::vector<float>; // [n_tok, dim] row-major
    auto calc_rms = [&](const Mat & x, size_t dim, float eps) {
        std::vector<float> r(n_tok, 0.0f);
        for (size_t t = 0; t < n_tok; ++t) {
            double s = 0.0;
            for (size_t i = 0; i < dim; ++i) {
                double v = x[t * dim + i];
                s += v * v;
            }
            r[t] = std::sqrt(static_cast<float>(s / static_cast<double>(dim)) + eps);
        }
        return r;
    };
    auto rms_norm = [&](const Mat & x, const float * weight, size_t dim, float eps) {
        Mat y(n_tok * dim, 0.0f);
        auto r = calc_rms(x, dim, eps);
        for (size_t t = 0; t < n_tok; ++t) {
            for (size_t i = 0; i < dim; ++i) {
                float v = x[t * dim + i] / r[t];
                y[t * dim + i] = weight ? (v * weight[i]) : v;
            }
        }
        return y;
    };
    auto linear = [&](const Mat & x, const float * W_out_in, size_t in_d, size_t out_d) {
        Mat y(n_tok * out_d, 0.0f);
        for (size_t t = 0; t < n_tok; ++t) {
            for (size_t o = 0; o < out_d; ++o) {
                double acc = 0.0;
                const float * wrow = W_out_in + o * in_d;
                const float * xrow = x.data() + t * in_d;
                for (size_t i = 0; i < in_d; ++i) {
                    acc += static_cast<double>(wrow[i]) * static_cast<double>(xrow[i]);
                }
                y[t * out_d + o] = static_cast<float>(acc);
            }
        }
        return y;
    };
    auto sigmoid_f = [](float x) -> float {
        return 1.0f / (1.0f + std::exp(-x));
    };
    auto silu_f = [&](float x) -> float {
        return x * sigmoid_f(x);
    };
    auto rope_neox = [&](Mat & qk, uint32_t n_h, uint32_t d_h) {
        const uint32_t half = d_h / 2u;
        for (size_t t = 0; t < n_tok; ++t) {
            const float pos = static_cast<float>(t);
            for (uint32_t h = 0; h < n_h; ++h) {
                float * ptr = qk.data() + t * (n_h * d_h) + h * d_h;
                for (uint32_t i = 0; i < half; ++i) {
                    const double freq  = std::pow(static_cast<double>(cfg.rope_freq_base), -2.0 * static_cast<double>(i) / static_cast<double>(d_h));
                    const double theta = static_cast<double>(pos) * freq;
                    const float  c     = static_cast<float>(std::cos(theta));
                    const float  s     = static_cast<float>(std::sin(theta));
                    const float  x0    = ptr[i];
                    const float  x1    = ptr[i + half];
                    ptr[i]        = x0 * c - x1 * s;
                    ptr[i + half] = x0 * s + x1 * c;
                }
            }
        }
    };

    auto apply_mixer = [&](const RefMixer & m, const Mat & h, const Mat & s_prev, uint32_t pass_idx, uint32_t total_passes) -> Mat {
        auto h_rms = calc_rms(h, D, 1e-6f);
        auto s_rms = calc_rms(s_prev, D, 1e-6f);
        Mat u(n_tok * D, 0.0f);
        for (size_t t = 0; t < n_tok; ++t) {
            float sc = h_rms[t] / s_rms[t];
            for (size_t i = 0; i < D; ++i) u[t * D + i] = s_prev[t * D + i] * sc;
        }
        Mat nh = rms_norm(h, m.norm_h.data(), D, 1e-6f);
        Mat ns = rms_norm(u, m.norm_s.data(), D, 1e-6f);
        Mat cat(n_tok * 2u * D, 0.0f);
        for (size_t t = 0; t < n_tok; ++t) {
            std::memcpy(cat.data() + t * 2u * D,     nh.data() + t * D, D * sizeof(float));
            std::memcpy(cat.data() + t * 2u * D + D, ns.data() + t * D, D * sizeof(float));
        }
        Mat hid = linear(cat, m.w_down.data(), 2u * D, hdr.R);
        for (float & v : hid) v = silu_f(v);
        Mat raw_d = linear(hid, m.w_up.data(), hdr.R, D);

        float decay = 1.0f;
        if (hdr.decay == 1u) decay = 1.0f / std::sqrt(static_cast<float>(pass_idx));
        else if (hdr.decay == 2u) decay = 1.0f / std::sqrt(static_cast<float>(total_passes - 1u));
        const float p_factor = m.pass_scales[pass_idx - 1u] * decay;

        Mat out(n_tok * D, 0.0f);
        if (hdr.has_delta_rms_match()) {
            auto d_rms = calc_rms(raw_d, D, 1e-6f);
            for (size_t t = 0; t < n_tok; ++t) {
                const float sc = m.tanh_ds * (h_rms[t] / std::max(1.0f, d_rms[t])) * p_factor;
                for (size_t i = 0; i < D; ++i) {
                    out[t * D + i] = h[t * D + i] + raw_d[t * D + i] * sc * m.tanh_gate[i];
                }
            }
        } else {
            for (size_t t = 0; t < n_tok; ++t) {
                for (size_t i = 0; i < D; ++i) {
                    out[t * D + i] = h[t * D + i] + raw_d[t * D + i] * p_factor * m.tanh_gate[i];
                }
            }
        }
        return out;
    };

    auto apply_transition = [&](const Mat & prev, const Mat & entry, uint32_t pass_idx) -> Mat {
        const size_t s_idx = pass_idx - 1u;
        const float b = bundle.skip_bridge.pass_entry_blend[s_idx];
        auto prev_rms  = calc_rms(prev, D, 1e-6f);
        auto entry_rms = calc_rms(entry, D, 1e-6f);
        Mat u(n_tok * D, 0.0f);
        for (size_t t = 0; t < n_tok; ++t) {
            const float sc = prev_rms[t] / entry_rms[t];
            for (size_t i = 0; i < D; ++i) {
                u[t * D + i] = b * prev[t * D + i] + (1.0f - b) * entry[t * D + i] * sc;
            }
        }
        auto u_rms = calc_rms(u, D, 1e-6f);
        const float * bw = br_entry_w.data() + s_idx * D;
        Mat out(n_tok * D, 0.0f);
        for (size_t t = 0; t < n_tok; ++t) {
            for (size_t i = 0; i < D; ++i) {
                out[t * D + i] = (u[t * D + i] / u_rms[t]) * prev_rms[t] * bw[i];
            }
        }
        return out;
    };

    auto apply_bridge = [&](const Mat & before, const Mat & after, uint32_t pass_idx) -> Mat {
        const float res_sc = bundle.skip_bridge.pass_res_scale[pass_idx];
        const float ng     = bundle.skip_bridge.skip_norm_gate[pass_idx];
        Mat v(n_tok * D, 0.0f);
        for (size_t i = 0; i < n_tok * D; ++i) {
            v[i] = before[i] + res_sc * (after[i] - before[i]);
        }
        auto before_rms = calc_rms(before, D, 1e-6f);
        auto v_rms      = calc_rms(v, D, 1e-6f);
        const float * sw = br_skip_w.data() + static_cast<size_t>(pass_idx) * D;
        Mat out(n_tok * D, 0.0f);
        for (size_t t = 0; t < n_tok; ++t) {
            for (size_t i = 0; i < D; ++i) {
                const float wi = (v[t * D + i] / v_rms[t]) * before_rms[t] * sw[i];
                out[t * D + i] = v[t * D + i] + ng * (wi - v[t * D + i]);
            }
        }
        return out;
    };

    ReferenceV3Output res;
    std::vector<std::vector<std::vector<int32_t>>> prior_hard(hdr.N, std::vector<std::vector<int32_t>>(n_tok));
    std::vector<std::vector<std::vector<float>>>   prior_soft(hdr.N, std::vector<std::vector<float>>(n_tok, std::vector<float>(E, 0.0f)));
    std::vector<bool>                              has_soft(hdr.N, false);

    auto run_layer = [&](const Mat & h_in, uint32_t phys_il, uint32_t pass_idx, uint32_t visit_k, bool is_core, bool is_last) -> Mat {
        const auto & lw = w.layers[phys_il];
        Mat h_norm = rms_norm(h_in, lw.attn_norm.data(), D, cfg.rms_eps);

        Mat Q    = linear(h_norm, lw.wq.data(), D, Qdim);
        Mat K    = linear(h_norm, lw.wk.data(), D, Kdim);
        Mat Vmat = linear(h_norm, lw.wv.data(), D, Kdim);
        Mat gate = linear(h_norm, lw.wqkv_gate.data(), D, Qdim);
        rope_neox(Q, cfg.n_head, cfg.n_embd_head);
        rope_neox(K, cfg.n_head_kv, cfg.n_embd_head);

        // Causal GQA attention
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(cfg.n_embd_head));
        const uint32_t gqa_ratio = cfg.n_head / cfg.n_head_kv;
        Mat attn_out(n_tok * Qdim, 0.0f);
        for (uint32_t h = 0; h < cfg.n_head; ++h) {
            const uint32_t kh = h / gqa_ratio;
            for (size_t t = 0; t < n_tok; ++t) {
                std::vector<float> scores(t + 1, 0.0f);
                float max_s = -std::numeric_limits<float>::infinity();
                const float * qptr = Q.data() + t * Qdim + h * cfg.n_embd_head;
                for (size_t s = 0; s <= t; ++s) {
                    const float * kptr = K.data() + s * Kdim + kh * cfg.n_embd_head;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < cfg.n_embd_head; ++d) dot += static_cast<double>(qptr[d]) * static_cast<double>(kptr[d]);
                    scores[s] = static_cast<float>(dot) * kq_scale;
                    max_s = std::max(max_s, scores[s]);
                }
                double denom = 0.0;
                for (size_t s = 0; s <= t; ++s) {
                    scores[s] = std::exp(scores[s] - max_s);
                    denom += scores[s];
                }
                float * optr = attn_out.data() + t * Qdim + h * cfg.n_embd_head;
                for (size_t s = 0; s <= t; ++s) {
                    const float a = static_cast<float>(scores[s] / denom);
                    const float * vptr = Vmat.data() + s * Kdim + kh * cfg.n_embd_head;
                    for (uint32_t d = 0; d < cfg.n_embd_head; ++d) {
                        optr[d] += a * vptr[d];
                    }
                }
            }
        }
        for (size_t i = 0; i < n_tok * Qdim; ++i) {
            attn_out[i] *= sigmoid_f(gate[i]);
        }
        Mat o_proj = linear(attn_out, lw.wo.data(), Qdim, D);
        Mat ffn_inp(n_tok * D, 0.0f);
        for (size_t i = 0; i < n_tok * D; ++i) ffn_inp[i] = h_in[i] + o_proj[i];

        Mat h_ffn = rms_norm(ffn_inp, lw.ffn_norm.data(), D, cfg.rms_eps);
        Mat h_mlp(n_tok * D, 0.0f);

        if (phys_il < cfg.n_layer_dense_lead) {
            Mat g = linear(h_ffn, lw.ffn_gate.data(), D, F);
            Mat u = linear(h_ffn, lw.ffn_up.data(),   D, F);
            Mat act(n_tok * F, 0.0f);
            for (size_t i = 0; i < n_tok * F; ++i) act[i] = silu_f(g[i]) * u[i];
            h_mlp = linear(act, lw.ffn_down.data(), F, D);
        } else {
            Mat z = linear(h_ffn, lw.ffn_gate_inp.data(), D, E);
            if (is_core && pass_idx >= 1u && bundle.router.present && phys_to_moe[phys_il] >= 0) {
                const size_t moe_idx = static_cast<size_t>(phys_to_moe[phys_il]);
                const size_t p_slot  = static_cast<size_t>(pass_idx - 1u);
                const size_t flat    = p_slot * hdr.L + moe_idx;
                const float * bptr   = r_bias.data() + flat * E;
                Mat lora;
                if (bundle.router.has_lora) {
                    Mat hn   = rms_norm(h_ffn, nullptr, D, 1e-6f);
                    Mat proj = linear(hn, r_down.data() + p_slot * hdr.r * D, D, hdr.r);
                    lora     = linear(proj, r_up.data() + flat * E * hdr.r, hdr.r, E);
                }
                for (size_t t = 0; t < n_tok; ++t) {
                    for (size_t e = 0; e < E; ++e) {
                        float delta = bptr[e] + (bundle.router.has_lora ? lora[t * E + e] : 0.0f);
                        z[t * E + e] += delta;
                    }
                }
            }
            if (is_core && plan.policy == kv3::RepulsionPolicy::LEGACY_SOFT && has_soft[phys_il]) {
                for (size_t t = 0; t < n_tok; ++t) {
                    for (size_t e = 0; e < E; ++e) {
                        z[t * E + e] -= plan.beta * prior_soft[phys_il][t][e];
                    }
                }
            }

            std::vector<int32_t> picked(n_tok * visit_k, -1);
            for (size_t t = 0; t < n_tok; ++t) {
                std::vector<float> prob(E, 0.0f);
                std::vector<float> choice(E, 0.0f);
                for (size_t e = 0; e < E; ++e) {
                    prob[e]   = sigmoid_f(z[t * E + e]);
                    choice[e] = prob[e] + lw.ffn_exp_probs_b[e];
                }
                if (is_core && plan.policy == kv3::RepulsionPolicy::HARD) {
                    for (int32_t old_id : prior_hard[phys_il][t]) {
                        choice[static_cast<size_t>(old_id)] = -std::numeric_limits<float>::infinity();
                    }
                }
                std::vector<int32_t> idx(E);
                std::iota(idx.begin(), idx.end(), 0);
                std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
                    const float sa = choice[static_cast<size_t>(a)];
                    const float sb = choice[static_cast<size_t>(b)];
                    if (sa != sb) return sa > sb;
                    return a < b;
                });
                double wsum = 0.0;
                for (uint32_t j = 0; j < visit_k; ++j) {
                    const int32_t eid = idx[j];
                    picked[t * visit_k + j] = eid;
                    wsum += static_cast<double>(prob[static_cast<size_t>(eid)]);
                }
                const float denom = static_cast<float>(wsum) + 1e-20f;
                for (uint32_t j = 0; j < visit_k; ++j) {
                    const size_t eid = static_cast<size_t>(picked[t * visit_k + j]);
                    const float  wt  = cfg.w_scale * (prob[eid] / denom);
                    const float * xrow = h_ffn.data() + t * D;
                    const float * gW = lw.ffn_gate_exps.data() + eid * Fe * D;
                    const float * uW = lw.ffn_up_exps.data()   + eid * Fe * D;
                    const float * dW = lw.ffn_down_exps.data() + eid * D * Fe;
                    std::vector<float> act(Fe, 0.0f);
                    for (size_t f = 0; f < Fe; ++f) {
                        double gacc = 0.0, uacc = 0.0;
                        for (size_t d = 0; d < D; ++d) {
                            gacc += static_cast<double>(gW[f * D + d]) * static_cast<double>(xrow[d]);
                            uacc += static_cast<double>(uW[f * D + d]) * static_cast<double>(xrow[d]);
                        }
                        act[f] = silu_f(static_cast<float>(gacc)) * static_cast<float>(uacc);
                    }
                    for (size_t d = 0; d < D; ++d) {
                        double dacc = 0.0;
                        for (size_t f = 0; f < Fe; ++f) {
                            dacc += static_cast<double>(dW[d * Fe + f]) * static_cast<double>(act[f]);
                        }
                        h_mlp[t * D + d] += wt * static_cast<float>(dacc);
                    }
                }
                if (is_core && plan.policy == kv3::RepulsionPolicy::HARD && !is_last) {
                    for (uint32_t j = 0; j < visit_k; ++j) {
                        prior_hard[phys_il][t].push_back(picked[t * visit_k + j]);
                    }
                }
                if (is_core && plan.policy == kv3::RepulsionPolicy::LEGACY_SOFT && !is_last) {
                    for (uint32_t j = 0; j < visit_k; ++j) {
                        prior_soft[phys_il][t][static_cast<size_t>(picked[t * visit_k + j])] = 1.0f;
                    }
                }
            }
            if (is_core && plan.policy == kv3::RepulsionPolicy::LEGACY_SOFT) {
                has_soft[phys_il] = !is_last;
            }
            res.ids_by_pl[{ pass_idx, phys_il }] = std::move(picked);

            if (cfg.n_expert_shared > 0) {
                Mat g = linear(h_ffn, lw.ffn_gate_shexp.data(), D, Fsh);
                Mat u = linear(h_ffn, lw.ffn_up_shexp.data(),   D, Fsh);
                Mat act(n_tok * Fsh, 0.0f);
                for (size_t i = 0; i < n_tok * Fsh; ++i) act[i] = silu_f(g[i]) * u[i];
                Mat sh = linear(act, lw.ffn_down_shexp.data(), Fsh, D);
                for (size_t i = 0; i < n_tok * D; ++i) h_mlp[i] += sh[i];
            }
        }

        Mat out(n_tok * D, 0.0f);
        for (size_t i = 0; i < n_tok * D; ++i) out[i] = ffn_inp[i] + h_mlp[i];
        return out;
    };

    // Embed
    Mat h(n_tok * D, 0.0f);
    for (size_t t = 0; t < n_tok; ++t) {
        std::memcpy(h.data() + t * D, w.tok_embd.data() + static_cast<size_t>(tokens[t]) * D, D * sizeof(float));
    }
    // Preamble
    for (uint32_t il = 0u; il < hdr.A; ++il) {
        h = run_layer(h, il, 0u, hdr.B, false, true);
    }
    Mat h_entry = h;
    Mat h_prev_end;
    std::vector<bool> has_latest(hdr.N, false), has_prev(hdr.N, false);
    std::vector<Mat>  latest(hdr.N), prev(hdr.N);

    for (uint32_t p = 0u; p < plan.T; ++p) {
        const auto & pass = plan.passes[p];
        Mat h_cur;
        if (p == 0u) {
            h_cur = h_entry;
        } else {
            const uint32_t f = pass.visits.front().physical;
            Mat base;
            if (pass.entry == kv3::PassEntryMode::ENTRY_MIXER) {
                base = h_entry;
            } else if (pass.entry == kv3::PassEntryMode::PREVIOUS_PASS_BRIDGE) {
                base = apply_transition(h_prev_end, h_entry, p);
            } else {
                base = (f > 0u && has_latest[f - 1u]) ? latest[f - 1u] : h_entry;
            }
            h_cur = apply_mixer(entry_mixer, base, h_prev_end, p, plan.T);
        }
        std::vector<bool> has_cur(hdr.N, false);
        std::vector<Mat>  cur(hdr.N);
        for (const auto & v : pass.visits) {
            Mat before = h_cur;
            h_cur = run_layer(h_cur, v.physical, p, v.k, true, v.last);
            if (bundle.skip_bridge.present) {
                h_cur = apply_bridge(before, h_cur, p);
            }
            if (p > 0u && layer_mixers[v.physical].layer_id == static_cast<int32_t>(v.physical)) {
                const Mat * ref = nullptr;
                if (has_prev[v.physical]) ref = &prev[v.physical];
                else if (v.physical > 0u && has_prev[v.physical - 1u]) ref = &prev[v.physical - 1u];
                else if (has_latest[v.physical]) ref = &latest[v.physical];
                else if (v.physical > 0u && has_latest[v.physical - 1u]) ref = &latest[v.physical - 1u];
                if (ref != nullptr) {
                    h_cur = apply_mixer(layer_mixers[v.physical], h_cur, *ref, p, plan.T);
                }
            }
            has_cur[v.physical]    = true;
            cur[v.physical]        = h_cur;
            has_latest[v.physical] = true;
            latest[v.physical]     = h_cur;
        }
        has_prev   = std::move(has_cur);
        prev       = std::move(cur);
        h_prev_end = std::move(h_cur);
        if (p == 0u) {
            res.core0 = h_prev_end;
            if (probe_pass0_only) {
                break;
            }
        }
    }

    Mat h_final = std::move(h_prev_end);
    for (uint32_t il = hdr.Z; il < hdr.N; ++il) {
        h_final = run_layer(h_final, il, 0u, hdr.B, false, true);
    }
    Mat normed = rms_norm(h_final, w.output_norm.data(), D, cfg.rms_eps);
    res.logits = linear(normed, w.output.data(), D, V);
    return res;
}

static float compute_reference_difficulty_mode1(const std::vector<float> & logits, size_t V) {
    CHECK(V >= 2u && logits.size() % V == 0u);
    const size_t rows = logits.size() / V;
    double sum_d = 0.0;
    const double inv_log_v = 1.0 / std::log(static_cast<double>(V));
    for (size_t t = 0; t < rows; ++t) {
        const float * row = logits.data() + t * V;
        double top1 = -std::numeric_limits<double>::infinity();
        double top2 = -std::numeric_limits<double>::infinity();
        for (size_t v = 0; v < V; ++v) {
            const double val = static_cast<double>(row[v]);
            if (val >= top1) {
                top2 = top1;
                top1 = val;
            } else if (val > top2) {
                top2 = val;
            }
        }
        const double gap = top1 - top2;
        double sum_exp = 0.0;
        for (size_t v = 0; v < V; ++v) {
            sum_exp += std::exp(static_cast<double>(row[v]) - top1);
        }
        const double lse = std::log(sum_exp);
        double neg_ent = 0.0;
        for (size_t v = 0; v < V; ++v) {
            const double lp = (static_cast<double>(row[v]) - top1) - lse;
            neg_ent -= std::exp(lp) * lp;
        }
        const double H = std::clamp(neg_ent * inv_log_v, 0.0, 1.0);
        const double row_d = 0.5 * H + 0.5 * std::exp(-0.5 * gap);
        sum_d += row_d;
    }
    return static_cast<float>(sum_d / static_cast<double>(rows));
}

static float compute_reference_difficulty_mode2(
        const std::vector<float> & core0,
        size_t D,
        const std::vector<float> & halt_norm,
        const std::vector<float> & halt_w,
        float halt_b) {
    CHECK(D > 0u && core0.size() % D == 0u);
    const size_t rows = core0.size() / D;
    double sum_d = 0.0;
    for (size_t t = 0; t < rows; ++t) {
        const float * row = core0.data() + t * D;
        double sq = 0.0;
        for (size_t d = 0; d < D; ++d) {
            sq += static_cast<double>(row[d]) * static_cast<double>(row[d]);
        }
        const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(D) + 1e-6);
        double hlog = static_cast<double>(halt_b);
        for (size_t d = 0; d < D; ++d) {
            hlog += static_cast<double>(halt_w[d]) * (static_cast<double>(row[d]) * inv_rms * static_cast<double>(halt_norm[d]));
        }
        const double p_halt = 1.0 / (1.0 + std::exp(-hlog));
        sum_d += (1.0 - p_halt);
    }
    return static_cast<float>(sum_d / static_cast<double>(rows));
}

struct CapturedIds {
    std::map<uint32_t, std::pair<uint32_t, uint32_t>>             slot_to_pl; // slot -> (pass, phys_il)
    std::map<std::pair<uint32_t, uint32_t>, std::vector<int32_t>> ids_by_pl;  // (pass, phys_il) -> [n_tok * k]
    std::vector<std::pair<uint32_t, uint32_t>>                    visit_order;

    void bind_plan(const kv3::KloopV3Bundle & bundle, uint32_t plan_idx) {
        slot_to_pl.clear();
        ids_by_pl.clear();
        visit_order.clear();
        const auto & hdr  = bundle.header;
        const auto & plan = bundle.plans.at(plan_idx);
        for (uint32_t il = 0u; il < hdr.A; ++il) {
            slot_to_pl[il] = { 0u, il };
        }
        for (uint32_t il = hdr.Z; il < hdr.N; ++il) {
            slot_to_pl[il] = { 0u, il };
        }
        for (const auto & pass : plan.passes) {
            for (const auto & v : pass.visits) {
                slot_to_pl[v.slot] = { pass.pass_index, v.physical };
            }
        }
    }
};

static bool capture_v3_ids_cb(ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        return std::strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    }
    auto * cap = static_cast<CapturedIds *>(user_data);
    unsigned int slot = 0;
    if (std::sscanf(t->name, "ffn_moe_topk-%u", &slot) == 1 && t->type == GGML_TYPE_I32) {
        const auto it = cap->slot_to_pl.find(slot);
        if (it == cap->slot_to_pl.end()) {
            return true;
        }
        const size_t n = static_cast<size_t>(ggml_nelements(t));
        std::vector<int32_t> buf(n, -1);
        if (n > 0) {
            ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(int32_t));
        }
        cap->ids_by_pl[it->second] = std::move(buf);
        cap->visit_order.push_back(it->second);
    }
    return true;
}

static llama_context_params make_test_ctx_params(
        uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch, uint32_t n_seq_max = 1,
        CapturedIds * cap = nullptr, float rope_freq_base = 0.0f) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = n_batch;
    cp.n_ubatch        = n_ubatch;
    cp.n_seq_max       = n_seq_max;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k          = GGML_TYPE_F32;
    cp.type_v          = GGML_TYPE_F32;
    cp.offload_kqv     = true;
    cp.rope_freq_base  = rope_freq_base;
    if (cap != nullptr) {
        cp.cb_eval           = capture_v3_ids_cb;
        cp.cb_eval_user_data = cap;
    }
    return cp;
}

static int decode_tokens_single_seq(
        llama_context * ctx,
        const std::vector<int32_t> & tokens,
        llama_pos pos_start,
        llama_seq_id seq_id,
        bool logits_all,
        std::vector<float> * out_logits = nullptr,
        uint32_t n_vocab = 0) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    CHECK(batch != nullptr);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[i]);
        const llama_pos p = pos_start + static_cast<llama_pos>(i);
        CHECK(idx >= 0);
        CHECK(llama_batch_ext_set_pos(batch, idx, &p));
        CHECK(llama_batch_ext_set_output_logits(batch, idx, logits_all || (i + 1u == tokens.size())));
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc == 0 && out_logits != nullptr && n_vocab > 0) {
        if (logits_all) {
            out_logits->resize(tokens.size() * n_vocab);
            for (size_t i = 0; i < tokens.size(); ++i) {
                const float * lg = llama_get_logits_ith(ctx, static_cast<int32_t>(i));
                CHECK(lg != nullptr);
                std::memcpy(out_logits->data() + i * n_vocab, lg, n_vocab * sizeof(float));
            }
        } else {
            const float * lg = llama_get_logits_ith(ctx, static_cast<int32_t>(tokens.size() - 1u));
            CHECK(lg != nullptr);
            out_logits->assign(lg, lg + n_vocab);
        }
    }
    llama_batch_ext_free(batch);
    return rc;
}

struct ModelDeleter {
    void operator()(llama_model * m) const {
        if (m) {
            llama_model_free(m);
        }
    }
};
using ModelPtr = std::unique_ptr<llama_model, ModelDeleter>;

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

static void test_patch4_expert_iso_q3_hard_coverage_and_parity(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch4:" << tag << "] expert_iso Q=3 (T=2/4/8, k=8/4/2) + adversarial +0.6 bias + KV filter\n";
    ScopedTempDir tmp;

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_layer            = 6;
    mcfg.n_embd             = 32;
    mcfg.n_head             = 4;
    mcfg.n_head_kv          = 2;
    mcfg.n_embd_head        = 8;
    mcfg.n_ff               = 48;
    mcfg.n_ff_exp           = 16;
    mcfg.n_expert           = 24;
    mcfg.n_expert_used      = 16;
    mcfg.n_expert_shared    = 1;
    mcfg.n_layer_dense_lead = 1;
    mcfg.adversarial_bias   = true;
    mcfg.seed               = 4401u;

    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    const std::string gguf_path = tmp.register_path("tiny_minicpm5_q3.gguf").string();
    write_synthetic_minicpm5_gguf(gguf_path, weights);

    // Build Q=3 expert_iso_coverage (T=2,4,8; k=8,4,2) with router bias + rank-4 LoRA + halting head
    WireBuilderConfig wcfg;
    wcfg.flags = kv3::KLOOP_V3_FLAG_DELTA_RMS_MATCH |
                 kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                 kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS |
                 kv3::KLOOP_V3_FLAG_HAS_ROUTER_LORA |
                 kv3::KLOOP_V3_FLAG_HAS_HALTING_HEAD |
                 kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC;
    wcfg.D              = mcfg.n_embd;
    wcfg.N              = mcfg.n_layer;
    wcfg.A              = 1u;
    wcfg.Z              = 5u; // core C=4: L1..L4, coda L5
    wcfg.E              = mcfg.n_expert;
    wcfg.B              = mcfg.n_expert_used;
    wcfg.R              = 8u;
    wcfg.M              = 3u; // entry (-1), L2, L4
    wcfg.P              = 8u;
    wcfg.L              = 4u;
    wcfg.r              = 4u;
    wcfg.decay          = 1u; // inv_sqrt_pass
    wcfg.halt_threshold = 0.5f;
    wcfg.scoring        = 1u; // entropy+margin auto bundle
    wcfg.probe_cap      = 64u;
    wcfg.easy_threshold = 0.35f;
    wcfg.hard_threshold = 0.65f;
    wcfg.mixer_ids      = { -1, 2, 4 };
    wcfg.router_ids     = { 1, 2, 3, 4 };
    for (size_t i = 0; i < 32; ++i) wcfg.source_sha[i] = static_cast<uint8_t>(0xA0u + i);

    const uint32_t tier_T[3] = { 2u, 4u, 8u };
    const uint16_t tier_k[3] = { 8u, 4u, 2u };
    for (uint32_t q = 0u; q < 3u; ++q) {
        PlanSpec ps;
        ps.plan_index = q;
        ps.T          = tier_T[q];
        ps.mode       = 1u; // expert_iso_coverage
        ps.policy     = 1u; // hard
        ps.beta       = 0.0f;
        for (uint32_t p = 0u; p < tier_T[q]; ++p) {
            PassRowSpec row;
            row.p          = p;
            row.entry      = (p == 0u) ? 0u : 1u;
            row.mask_words = { 0xFu }; // all 4 core layers
            row.budgets    = { tier_k[q], tier_k[q], tier_k[q], tier_k[q] };
            ps.rows.push_back(std::move(row));
        }
        wcfg.plans.push_back(std::move(ps));
    }

    const std::vector<uint8_t> kloop_bytes = build_seeded_v3_image(wcfg, 4402u);
    const std::string kloop_path = tmp.write_exclusive_vec("tiny_q3.kloop", kloop_bytes);

    ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
    ScopedEnvVar env_lfm2("LFM2_LOOP_ADAPTER", nullptr);
    ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr); // defaults to AUTO on Q=3
    ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);
    ScopedEnvVar env_beta("MINICPM5_LOOP_REPULSION_BETA", nullptr);
    ScopedEnvVar env_pass("MINICPM5_LOOP_PASSES", nullptr);
    ScopedEnvVar env_kvp("SANDRUNE_KV_POLICY", nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
    llama_model * model = model_owner.get();
    CHECK(model != nullptr);
    CHECK(model->is_kloop_v3_active());
    CHECK(model->kloop_v3_num_plans() == 3u);
    CHECK(model->hparams.n_layer_all == 34u); // 6 + 4*(8-1) = 34

    // 1. AUTO without explicit plan MUST fail closed in Patch 4
    {
        llama_context_params cp = make_test_ctx_params(256, 32, 32);
        CHECK_THROWS(llama_context(*model, cp), "auto");
    }

    // 2. SANDRUNE_KV_POLICY MUST be rejected on .kloop v3
    {
        ScopedEnvVar bad_kvp("SANDRUNE_KV_POLICY", "/nonexistent/kv_policy.bin");
        llama_context_params cp = make_test_ctx_params(256, 32, 32);
        CHECK_THROWS(llama_context(*model, cp, 0), "SANDRUNE_KV_POLICY");
    }

    // 3. Out-of-range plan override MUST fail closed
    {
        llama_context_params cp = make_test_ctx_params(256, 32, 32);
        CHECK_THROWS(llama_context(*model, cp, 3), "out of range");
    }

    // 4. Exercise all 3 tiers (plan 0, 1, 2) on the SAME immutable model
    const std::vector<int32_t> prompt_tokens = { 1, 5, 11, 19, 27, 35 };
    const uint32_t expected_active_slots[3] = { 10u, 18u, 34u };
    const float tol = (n_gpu_layers == 0) ? 1e-4f : 5e-3f;

    for (uint32_t q = 0u; q < 3u; ++q) {
        const auto * mcpm5 = dynamic_cast<const llama_model_minicpm5_moe *>(model);
        CHECK(mcpm5 != nullptr);
        CapturedIds cap;
        cap.bind_plan(*mcpm5->loop_v3_bundle, q);
        llama_context_params cp = make_test_ctx_params(256, 32, 32, 1, &cap);
        auto ctx = std::make_unique<llama_context>(*model, cp, static_cast<int32_t>(q));

        // Verify filtered virtual KV slot allocation matches plan.active_slots exactly
        const auto * kv = dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
        CHECK(kv != nullptr);
        const auto kv_layers = kv->get_layer_ids();
        CHECK(kv_layers.size() == expected_active_slots[q]);
        CHECK(kv_layers == mcpm5->loop_v3_bundle->plans[q].active_slots);

        // Prefill all prompt tokens and capture logits + selected expert IDs
        std::vector<float> got_logits;
        CHECK(decode_tokens_single_seq(ctx.get(), prompt_tokens, 0, 0, true, &got_logits, mcfg.n_vocab) == 0);

        // Compare against independent FP32 reference oracle
        const auto ref = run_reference_minicpm5_v3(weights, kloop_bytes, q, prompt_tokens);
        const float md = max_abs_diff(got_logits, ref.logits);
        CHECK(md < tol);

        // Verify 100% unique expert coverage across all passes & exact ID match per (token, pass, layer)
        for (uint32_t phys_l = wcfg.A; phys_l < wcfg.Z; ++phys_l) {
            for (size_t t = 0; t < prompt_tokens.size(); ++t) {
                std::set<int32_t> uniq;
                for (uint32_t p = 0u; p < tier_T[q]; ++p) {
                    const auto it_got = cap.ids_by_pl.find({ p, phys_l });
                    const auto it_ref = ref.ids_by_pl.find({ p, phys_l });
                    CHECK(it_got != cap.ids_by_pl.end());
                    CHECK(it_ref != ref.ids_by_pl.end());
                    const size_t k = tier_k[q];
                    CHECK(it_got->second.size() == prompt_tokens.size() * k);
                    for (size_t j = 0; j < k; ++j) {
                        const int32_t got_id = it_got->second[t * k + j];
                        const int32_t ref_id = it_ref->second[t * k + j];
                        CHECK(got_id == ref_id);
                        CHECK(got_id >= 0 && got_id < static_cast<int32_t>(mcfg.n_expert));
                        CHECK(uniq.insert(got_id).second); // ZERO duplicates!
                    }
                }
                CHECK(uniq.size() == mcfg.n_expert_used); // 100% unique coverage (16/16)
            }
        }
    }
}

static void test_patch4_wavefront_bridge_and_all_modes(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch4:" << tag << "] wavefront 60/60/40 + layer_iso bridge + interleaved gap + soft + empty coda\n";
    ScopedTempDir tmp;
    const float tol = (n_gpu_layers == 0) ? 1e-4f : 5e-3f;
    const std::vector<int32_t> prompt_tokens = { 2, 7, 13, 21, 31 };

    // --- 1. Wavefront 60/60/40 (T=3, N=7, A=1, Z=6 -> C=5: [1..3], [2..4], [4..5], entry=3, hard) ---
    {
        SyntheticMiniCPM5Config mcfg;
        mcfg.n_layer       = 7;
        mcfg.n_expert      = 12;
        mcfg.n_expert_used = 4;
        mcfg.seed          = 4501u;
        const auto weights = make_synthetic_minicpm5_weights(mcfg);
        const std::string gguf_path = tmp.register_path("tiny_wf.gguf").string();
        write_synthetic_minicpm5_gguf(gguf_path, weights);

        WireBuilderConfig wcfg;
        wcfg.flags = kv3::KLOOP_V3_FLAG_DELTA_RMS_MATCH |
                     kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                     kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS |
                     kv3::KLOOP_V3_FLAG_HAS_ROUTER_LORA |
                     kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC;
        wcfg.D = mcfg.n_embd; wcfg.N = 7u; wcfg.A = 1u; wcfg.Z = 6u;
        wcfg.E = 12u; wcfg.B = 4u; wcfg.R = 8u; wcfg.M = 4u;
        wcfg.P = 3u; wcfg.L = 5u; wcfg.r = 4u; wcfg.decay = 1u;
        wcfg.mixer_ids  = { -1, 2, 4, 5 }; // exercises prev[l], prev[l-1], latest[l], latest[l-1]
        wcfg.router_ids = { 1, 2, 3, 4, 5 };
        for (size_t i = 0; i < 32; ++i) wcfg.source_sha[i] = static_cast<uint8_t>(0xB0u + i);

        PlanSpec ps;
        ps.plan_index = 0u; ps.T = 3u; ps.mode = 5u; ps.policy = 1u; ps.beta = 0.0f;
        // C=5 core offsets j=0..4 -> physical L1..L5
        // Pass 0: j=0,1,2 (L1,L2,L3 = 60%)
        // Pass 1: j=1,2,3 (L2,L3,L4 = 60%)
        // Pass 2: j=3,4   (L4,L5    = 40%)
        ps.rows.push_back({ 0u, 0u, { 0x07u }, { 4, 4, 4, 0, 0 } });
        ps.rows.push_back({ 1u, 3u, { 0x0Eu }, { 0, 4, 4, 4, 0 } });
        ps.rows.push_back({ 2u, 3u, { 0x18u }, { 0, 0, 0, 4, 4 } });
        wcfg.plans.push_back(ps);

        const auto kloop_bytes = build_seeded_v3_image(wcfg, 4502u);
        const std::string kloop_path = tmp.write_exclusive_vec("wf.kloop", kloop_bytes);

        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);
        ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
        llama_model * model = model_owner.get();
        CHECK(model != nullptr);
        CHECK(model->hparams.n_layer_all == 10u); // 7 + (L2,L3,L4 each +1) = 10

        const auto * mcpm5 = dynamic_cast<const llama_model_minicpm5_moe *>(model);
        CHECK(mcpm5 != nullptr);
        CapturedIds cap;
        cap.bind_plan(*mcpm5->loop_v3_bundle, 0u);
        llama_context_params cp = make_test_ctx_params(256, 32, 32, 1, &cap);
        auto ctx = std::make_unique<llama_context>(*model, cp);
        const auto * kv = dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
        CHECK(kv != nullptr && kv->get_layer_ids().size() == 10u);

        std::vector<float> got_logits;
        CHECK(decode_tokens_single_seq(ctx.get(), prompt_tokens, 0, 0, true, &got_logits, mcfg.n_vocab) == 0);

        const auto ref = run_reference_minicpm5_v3(weights, kloop_bytes, 0u, prompt_tokens);
        CHECK(max_abs_diff(got_logits, ref.logits) < tol);

        // Verify exact sparse visit schedule (skipped layers NEVER executed!)
        const std::vector<std::pair<uint32_t, uint32_t>> expected_visits = {
            {0, 1}, {0, 2}, {0, 3},
            {1, 2}, {1, 3}, {1, 4},
            {2, 4}, {2, 5},
            {0, 6} // coda L6
        };
        CHECK(cap.visit_order == expected_visits);

        // Verify 0 duplicate experts on every overlapping layer (L2, L3, L4 -> 8 distinct experts each)
        for (uint32_t ov_l : { 2u, 3u, 4u }) {
            const uint32_t p0 = (ov_l == 4u) ? 1u : 0u;
            const uint32_t p1 = p0 + 1u;
            for (size_t t = 0; t < prompt_tokens.size(); ++t) {
                std::set<int32_t> uniq;
                for (uint32_t p : { p0, p1 }) {
                    const auto & vgot = cap.ids_by_pl.at({ p, ov_l });
                    const auto & vref = ref.ids_by_pl.at({ p, ov_l });
                    for (size_t j = 0; j < 4u; ++j) {
                        CHECK(vgot[t * 4u + j] == vref[t * 4u + j]);
                        CHECK(uniq.insert(vgot[t * 4u + j]).second);
                    }
                }
                CHECK(uniq.size() == 8u);
            }
        }
    }

    // --- 2. Strided layer_iso_coverage + HAS_SKIP_BRIDGE + transition (entry=2) + decay=2 ---
    {
        SyntheticMiniCPM5Config mcfg;
        mcfg.n_layer       = 6;
        mcfg.n_expert      = 10;
        mcfg.n_expert_used = 4;
        mcfg.seed          = 4511u;
        const auto weights = make_synthetic_minicpm5_weights(mcfg);
        const std::string gguf_path = tmp.register_path("tiny_strided.gguf").string();
        write_synthetic_minicpm5_gguf(gguf_path, weights);

        WireBuilderConfig wcfg;
        wcfg.flags = kv3::KLOOP_V3_FLAG_DELTA_RMS_MATCH |
                     kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                     kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS |
                     kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC |
                     kv3::KLOOP_V3_FLAG_HAS_SKIP_BRIDGE;
        wcfg.D = mcfg.n_embd; wcfg.N = 6u; wcfg.A = 1u; wcfg.Z = 5u;
        wcfg.E = 10u; wcfg.B = 4u; wcfg.R = 6u; wcfg.M = 3u;
        wcfg.P = 2u; wcfg.L = 4u; wcfg.r = 0u; wcfg.decay = 2u; // inv_sqrt_T_minus
        wcfg.mixer_ids  = { -1, 2, 4 }; // L2 & L4 first visit at p=1, using prev[l-1] (L1 & L3)
        wcfg.router_ids = { 1, 2, 3, 4 };
        for (size_t i = 0; i < 32; ++i) wcfg.source_sha[i] = static_cast<uint8_t>(0xC0u + i);

        PlanSpec ps;
        ps.plan_index = 0u; ps.T = 2u; ps.mode = 3u; ps.policy = 0u; ps.beta = 0.0f;
        ps.rows.push_back({ 0u, 0u, { 0x05u }, { 4, 0, 4, 0 } }); // L1, L3
        ps.rows.push_back({ 1u, 2u, { 0x0Au }, { 0, 4, 0, 4 } }); // L2, L4 (first visit at p=1!)
        wcfg.plans.push_back(ps);

        const auto kloop_bytes = build_seeded_v3_image(wcfg, 4512u);
        const std::string kloop_path = tmp.write_exclusive_vec("strided.kloop", kloop_bytes);

        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
        llama_model * model = model_owner.get();
        CHECK(model != nullptr);
        CHECK(model->hparams.n_layer_all == 6u); // exact disjoint partition -> N slots!

        llama_context_params cp = make_test_ctx_params(256, 32, 32);
        auto ctx = std::make_unique<llama_context>(*model, cp);
        std::vector<float> got_logits;
        CHECK(decode_tokens_single_seq(ctx.get(), prompt_tokens, 0, 0, true, &got_logits, mcfg.n_vocab) == 0);
        const auto ref = run_reference_minicpm5_v3(weights, kloop_bytes, 0u, prompt_tokens);
        CHECK(max_abs_diff(got_logits, ref.logits) < tol);
    }

    // --- 3. Interleaved visit gap {0, 2} + bridge + empty coda (Z == N) + delta_rms_match=false ---
    {
        SyntheticMiniCPM5Config mcfg;
        mcfg.n_layer       = 5;
        mcfg.n_expert      = 12;
        mcfg.n_expert_used = 4;
        mcfg.seed          = 4521u;
        const auto weights = make_synthetic_minicpm5_weights(mcfg);
        const std::string gguf_path = tmp.register_path("tiny_gap_empty_coda.gguf").string();
        write_synthetic_minicpm5_gguf(gguf_path, weights);

        WireBuilderConfig wcfg;
        wcfg.flags = kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                     kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC |
                     kv3::KLOOP_V3_FLAG_HAS_SKIP_BRIDGE; // delta_rms_match=false, no router
        wcfg.D = mcfg.n_embd; wcfg.N = 5u; wcfg.A = 1u; wcfg.Z = 5u; // EMPTY CODA (Z == N)
        wcfg.E = 12u; wcfg.B = 4u; wcfg.R = 6u; wcfg.M = 2u;
        wcfg.P = 3u; wcfg.L = 0u; wcfg.r = 0u; wcfg.decay = 0u; // decay=NONE
        wcfg.mixer_ids = { -1, 1 }; // L1 visited at p=0 and p=2 -> p=2 must use latest[1] across gap!
        for (size_t i = 0; i < 32; ++i) wcfg.source_sha[i] = static_cast<uint8_t>(0xD0u + i);

        PlanSpec ps;
        ps.plan_index = 0u; ps.T = 3u; ps.mode = 4u; ps.policy = 1u; ps.beta = 0.0f;
        ps.rows.push_back({ 0u, 0u, { 0x03u }, { 4, 4, 0, 0 } }); // L1, L2
        ps.rows.push_back({ 1u, 2u, { 0x0Cu }, { 0, 0, 4, 4 } }); // L3, L4 (L1 skipped!)
        ps.rows.push_back({ 2u, 2u, { 0x09u }, { 4, 0, 0, 4 } }); // L1 (gap {0,2}), L4
        wcfg.plans.push_back(ps);

        const auto kloop_bytes = build_seeded_v3_image(wcfg, 4522u);
        const std::string kloop_path = tmp.write_exclusive_vec("gap_empty_coda.kloop", kloop_bytes);

        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
        llama_model * model = model_owner.get();
        CHECK(model != nullptr);

        const auto * mcpm5 = dynamic_cast<const llama_model_minicpm5_moe *>(model);
        CHECK(mcpm5 != nullptr);
        CapturedIds cap;
        cap.bind_plan(*mcpm5->loop_v3_bundle, 0u);
        llama_context_params cp = make_test_ctx_params(256, 32, 32, 1, &cap);
        auto ctx = std::make_unique<llama_context>(*model, cp);
        std::vector<float> got_logits;
        // Request ONLY last token logits (tests empty-coda inp_out_ids gather AFTER full last core pass!)
        CHECK(decode_tokens_single_seq(ctx.get(), prompt_tokens, 0, 0, false, &got_logits, mcfg.n_vocab) == 0);
        const auto ref = run_reference_minicpm5_v3(weights, kloop_bytes, 0u, prompt_tokens);
        std::vector<float> ref_last(ref.logits.end() - mcfg.n_vocab, ref.logits.end());
        CHECK(max_abs_diff(got_logits, ref_last) < tol);

        // Verify L1 kept prior_ids across gap {0, 2}: 8 unique experts per token!
        for (size_t t = 0; t < prompt_tokens.size(); ++t) {
            std::set<int32_t> uniq;
            for (uint32_t p : { 0u, 2u }) {
                const auto & vgot = cap.ids_by_pl.at({ p, 1u });
                for (size_t j = 0; j < 4u; ++j) {
                    CHECK(uniq.insert(vgot[t * 4u + j]).second);
                }
            }
            CHECK(uniq.size() == 8u);
        }
    }

    // --- 4. expert_partitioned with LEGACY_SOFT policy (beta = 3.0) ---
    {
        SyntheticMiniCPM5Config mcfg;
        mcfg.n_layer       = 5;
        mcfg.n_expert      = 12;
        mcfg.n_expert_used = 4;
        mcfg.seed          = 4531u;
        const auto weights = make_synthetic_minicpm5_weights(mcfg);
        const std::string gguf_path = tmp.register_path("tiny_soft.gguf").string();
        write_synthetic_minicpm5_gguf(gguf_path, weights);

        WireBuilderConfig wcfg;
        wcfg.flags = kv3::KLOOP_V3_FLAG_DELTA_RMS_MATCH |
                     kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                     kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC;
        wcfg.D = mcfg.n_embd; wcfg.N = 5u; wcfg.A = 1u; wcfg.Z = 4u;
        wcfg.E = 12u; wcfg.B = 4u; wcfg.R = 6u; wcfg.M = 1u;
        wcfg.P = 3u; wcfg.L = 0u; wcfg.r = 0u; wcfg.decay = 1u;
        wcfg.mixer_ids = { -1 };
        for (size_t i = 0; i < 32; ++i) wcfg.source_sha[i] = static_cast<uint8_t>(0xE0u + i);

        PlanSpec ps;
        ps.plan_index = 0u; ps.T = 3u; ps.mode = 2u; ps.policy = 2u; ps.beta = 3.0f;
        ps.rows.push_back({ 0u, 0u, { 0x07u }, { 2, 2, 2 } });
        ps.rows.push_back({ 1u, 1u, { 0x07u }, { 2, 2, 2 } });
        ps.rows.push_back({ 2u, 1u, { 0x07u }, { 2, 2, 2 } });
        wcfg.plans.push_back(ps);

        const auto kloop_bytes = build_seeded_v3_image(wcfg, 4532u);
        const std::string kloop_path = tmp.write_exclusive_vec("soft.kloop", kloop_bytes);

        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
        llama_model * model = model_owner.get();
        CHECK(model != nullptr);

        llama_context_params cp = make_test_ctx_params(256, 32, 32);
        auto ctx = std::make_unique<llama_context>(*model, cp);
        std::vector<float> got_logits;
        CHECK(decode_tokens_single_seq(ctx.get(), prompt_tokens, 0, 0, true, &got_logits, mcfg.n_vocab) == 0);
        const auto ref = run_reference_minicpm5_v3(weights, kloop_bytes, 0u, prompt_tokens);
        CHECK(max_abs_diff(got_logits, ref.logits) < tol);
    }
}

static void test_patch4_virtual_kv_isolation_lifecycle_and_state_binding(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch4:" << tag << "] virtual KV isolation (prefill/chunk/decode/multi-seq/shift/state binding)\n";
    ScopedTempDir tmp;
    const float tol = (n_gpu_layers == 0) ? 1e-4f : 5e-3f;

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_layer          = 6;
    mcfg.n_expert         = 24;
    mcfg.n_expert_used    = 16;
    mcfg.adversarial_bias = false; // avoid 20-way near-tie expert margins flipping between Vulkan mul_mm and mul_mat_vec
    mcfg.seed             = 4601u;
    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    const std::string gguf_path = tmp.register_path("tiny_kv.gguf").string();
    write_synthetic_minicpm5_gguf(gguf_path, weights);

    // Q=3 bundle for cross-plan state refusal tests + KV isolation tests
    WireBuilderConfig wcfg;
    wcfg.flags = kv3::KLOOP_V3_FLAG_DELTA_RMS_MATCH |
                 kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                 kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS |
                 kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC;
    wcfg.D = mcfg.n_embd; wcfg.N = 6u; wcfg.A = 1u; wcfg.Z = 5u;
    wcfg.E = 24u; wcfg.B = 16u; wcfg.R = 8u; wcfg.M = 2u;
    wcfg.P = 8u; wcfg.L = 4u; wcfg.r = 0u; wcfg.decay = 1u;
    wcfg.scoring = 1u; wcfg.probe_cap = 64u; wcfg.easy_threshold = 0.35f; wcfg.hard_threshold = 0.65f;
    wcfg.mixer_ids  = { -1, 3 };
    wcfg.router_ids = { 1, 2, 3, 4 };
    for (size_t i = 0; i < 32; ++i) wcfg.source_sha[i] = static_cast<uint8_t>(0x50u + i);
    const uint32_t tier_T[3] = { 2u, 4u, 8u };
    const uint16_t tier_k[3] = { 8u, 4u, 2u };
    for (uint32_t q = 0u; q < 3u; ++q) {
        PlanSpec ps;
        ps.plan_index = q; ps.T = tier_T[q]; ps.mode = 1u; ps.policy = 1u; ps.beta = 0.0f;
        for (uint32_t p = 0u; p < tier_T[q]; ++p) {
            ps.rows.push_back({ p, p == 0u ? 0u : 1u, { 0xFu }, { tier_k[q], tier_k[q], tier_k[q], tier_k[q] } });
        }
        wcfg.plans.push_back(std::move(ps));
    }
    const auto kloop_bytes = build_seeded_v3_image(wcfg, 4602u);
    const std::string kloop_path = tmp.write_exclusive_vec("kv_q3.kloop", kloop_bytes);

    ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
    ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);
    ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
    llama_model * model = model_owner.get();
    CHECK(model != nullptr);

    const std::vector<int32_t> seq_a = { 1, 4, 9, 16, 25, 36, 2, 7, 14, 23, 33 };
    const std::vector<int32_t> seq_b = { 3, 8, 15, 24, 35, 5, 12 };

    // 1. Whole prefill logits (plan 1: T=4, k=4, 18 active virtual KV slots)
    std::vector<float> logits_full;
    {
        auto ctx = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 32, 32), 1);
        CHECK(decode_tokens_single_seq(ctx.get(), seq_a, 0, 0, true, &logits_full, mcfg.n_vocab) == 0);
    }

    // 2. Irregular chunked prefill [3, 5, 3] with n_ubatch=4 (exercises n_outputs==0 intermediate chunks!)
    {
        auto ctx = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 4), 1);
        std::vector<float> logits_chunk_last;
        CHECK(decode_tokens_single_seq(ctx.get(), { seq_a.begin(), seq_a.begin() + 3 }, 0, 0, false) == 0);
        CHECK(decode_tokens_single_seq(ctx.get(), { seq_a.begin() + 3, seq_a.begin() + 8 }, 3, 0, false) == 0);
        CHECK(decode_tokens_single_seq(ctx.get(), { seq_a.begin() + 8, seq_a.end() }, 8, 0, false, &logits_chunk_last, mcfg.n_vocab) == 0);
        std::vector<float> full_last(logits_full.end() - mcfg.n_vocab, logits_full.end());
        CHECK(max_abs_diff(logits_chunk_last, full_last) < tol);
    }

    // 3. Token-by-token autoregressive decode (11 steps) MUST match full-sequence prefill at EVERY position!
    {
        auto ctx = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16), 1);
        std::vector<float> logits_dec(seq_a.size() * mcfg.n_vocab, 0.0f);
        for (size_t i = 0; i < seq_a.size(); ++i) {
            std::vector<float> step_lg;
            CHECK(decode_tokens_single_seq(ctx.get(), { seq_a[i] }, static_cast<llama_pos>(i), 0, false, &step_lg, mcfg.n_vocab) == 0);
            std::memcpy(logits_dec.data() + i * mcfg.n_vocab, step_lg.data(), mcfg.n_vocab * sizeof(float));
        }
        CHECK(max_abs_diff(logits_dec, logits_full) < tol);
    }

    // 4. Multi-sequence isolation + seq_cp (fork) + seq_rm (rollback) + seq_keep + seq_add (K-shift!)
    {
        // Reference logits for seq_b independently
        std::vector<float> ref_b_last;
        {
            auto ctx_b = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16), 1);
            CHECK(decode_tokens_single_seq(ctx_b.get(), seq_b, 0, 0, false, &ref_b_last, mcfg.n_vocab) == 0);
        }

        // Reference logits for shifted prefix: seq_a[2..6] at positions [0..4] followed by token 40 at pos 5
        std::vector<int32_t> shifted_seq(seq_a.begin() + 2, seq_a.begin() + 7);
        shifted_seq.push_back(40);
        std::vector<float> ref_shift_last;
        {
            auto ctx_s = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16), 1);
            CHECK(decode_tokens_single_seq(ctx_s.get(), shifted_seq, 0, 0, false, &ref_shift_last, mcfg.n_vocab) == 0);
        }

        auto ctx = std::make_unique<llama_context>(*model, make_test_ctx_params(512, 32, 32, 3), 1);
        auto * mem = llama_get_memory(ctx.get());

        // Populate seq 0 with seq_a[0..6] and seq 1 with seq_b[0..3]
        CHECK(decode_tokens_single_seq(ctx.get(), { seq_a.begin(), seq_a.begin() + 7 }, 0, 0, false) == 0);
        CHECK(decode_tokens_single_seq(ctx.get(), { seq_b.begin(), seq_b.begin() + 4 }, 0, 1, false) == 0);

        // Fork seq 0 -> seq 2 via seq_cp, continue seq 1 and seq 2 independently
        llama_memory_seq_cp(mem, 0, 2, -1, -1);

        std::vector<float> got_b_last;
        CHECK(decode_tokens_single_seq(ctx.get(), { seq_b.begin() + 4, seq_b.end() }, 4, 1, false, &got_b_last, mcfg.n_vocab) == 0);
        CHECK(max_abs_diff(got_b_last, ref_b_last) < tol);

        // Rollback seq 2 to first 5 tokens and continue to full seq_a
        CHECK(llama_memory_seq_rm(mem, 2, 5, -1));
        std::vector<float> got_a_from_fork;
        CHECK(decode_tokens_single_seq(ctx.get(), { seq_a.begin() + 5, seq_a.end() }, 5, 2, false, &got_a_from_fork, mcfg.n_vocab) == 0);
        std::vector<float> full_last(logits_full.end() - mcfg.n_vocab, logits_full.end());
        CHECK(max_abs_diff(got_a_from_fork, full_last) < tol);

        // seq_keep(0), trim [0, 2), and K-shift remaining [2..6] by -2 -> [0..4] across ALL 18 active virtual slots!
        llama_memory_seq_keep(mem, 0);
        CHECK(llama_memory_seq_rm(mem, 0, 0, 2));
        llama_memory_seq_add(mem, 0, 2, -1, -2);
        CHECK(llama_memory_seq_pos_min(mem, 0) == 0);
        CHECK(llama_memory_seq_pos_max(mem, 0) == 4);

        // Notice: shifting positions 2..6 to 0..4 applies RoPE K-shift cleanly on every active virtual slot
        // (token 40 attends to the shifted prefix at pos 5; verify finite + matches fresh shifted run only
        // when positions had identical attention history -- here [2..6] had causal history from [0..1] in KV,
        // so check finite & clean execution, plus exact identity on shift +0 round-trip!).
        std::vector<float> shifted_out;
        CHECK(decode_tokens_single_seq(ctx.get(), { 40 }, 5, 0, false, &shifted_out, mcfg.n_vocab) == 0);
        for (float v : shifted_out) CHECK(std::isfinite(v));

        // Exact RoPE K-shift identity: shift by +4 then back by -4 on fresh seq 0 MUST match unshifted logits!
        llama_memory_clear(mem, true);
        CHECK(decode_tokens_single_seq(ctx.get(), { seq_a.begin(), seq_a.begin() + 7 }, 0, 0, false) == 0);
        llama_memory_seq_add(mem, 0, 0, -1, +4);
        llama_memory_seq_add(mem, 0, 4, -1, -4);
        std::vector<float> got_after_roundtrip_shift;
        CHECK(decode_tokens_single_seq(ctx.get(), { seq_a.begin() + 7, seq_a.end() }, 7, 0, false, &got_after_roundtrip_shift, mcfg.n_vocab) == 0);
        CHECK(max_abs_diff(got_after_roundtrip_shift, full_last) < tol);
    }

    // 5. State save/restore round-trip & cross-plan / RoPE / untagged refusal
    {
        auto ctx_p0 = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16), 0);
        std::vector<float> p0_prefix_ref;
        CHECK(decode_tokens_single_seq(ctx_p0.get(), { seq_a.begin(), seq_a.begin() + 6 }, 0, 0, false) == 0);

        const size_t st_sz = llama_state_get_size(ctx_p0.get());
        CHECK(st_sz > 0);
        std::vector<uint8_t> st_buf(st_sz);
        CHECK(llama_state_get_data(ctx_p0.get(), st_buf.data(), st_buf.size()) == st_sz);

        const size_t seq_sz = llama_state_seq_get_size(ctx_p0.get(), 0);
        CHECK(seq_sz > 0);
        std::vector<uint8_t> seq_buf(seq_sz);
        CHECK(llama_state_seq_get_data(ctx_p0.get(), seq_buf.data(), seq_buf.size(), 0) == seq_sz);

        // Continue ctx_p0 to get ground-truth next logits
        CHECK(decode_tokens_single_seq(ctx_p0.get(), { seq_a.begin() + 6, seq_a.end() }, 6, 0, false, &p0_prefix_ref, mcfg.n_vocab) == 0);

        // Restore into a fresh plan-0 context -> MUST succeed & match!
        {
            auto ctx_p0_b = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16), 0);
            CHECK(llama_state_set_data(ctx_p0_b.get(), st_buf.data(), st_buf.size()) == st_sz);
            std::vector<float> restored_lg;
            CHECK(decode_tokens_single_seq(ctx_p0_b.get(), { seq_a.begin() + 6, seq_a.end() }, 6, 0, false, &restored_lg, mcfg.n_vocab) == 0);
            CHECK(max_abs_diff(restored_lg, p0_prefix_ref) < 1e-5f);
        }
        // Sequence state restore into a fresh plan-0 context -> MUST succeed & match!
        {
            auto ctx_p0_c = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16), 0);
            CHECK(llama_state_seq_set_data(ctx_p0_c.get(), seq_buf.data(), seq_buf.size(), 0) == seq_sz);
            std::vector<float> restored_seq_lg;
            CHECK(decode_tokens_single_seq(ctx_p0_c.get(), { seq_a.begin() + 6, seq_a.end() }, 6, 0, false, &restored_seq_lg, mcfg.n_vocab) == 0);
            CHECK(max_abs_diff(restored_seq_lg, p0_prefix_ref) < 1e-5f);
        }

        // Wrong plan (plan 0 state -> plan 1 context) -> MUST REFUSE!
        {
            auto ctx_p1 = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16), 1);
            CHECK(llama_state_set_data(ctx_p1.get(), st_buf.data(), st_buf.size()) == 0);
            CHECK(llama_state_seq_set_data(ctx_p1.get(), seq_buf.data(), seq_buf.size(), 0) == 0);
        }

        // Different RoPE freq_base -> MUST REFUSE!
        {
            auto ctx_p0_rope = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16, 1, nullptr, 500000.0f), 0);
            CHECK(llama_state_set_data(ctx_p0_rope.get(), st_buf.data(), st_buf.size()) == 0);
        }

        // Cross-format refusal: stock untagged state (N=6) vs v3 layer_iso_coverage (ALSO 6 active slots!)
        {
            ScopedEnvVar no_adp("MINICPM5_LOOP_ADAPTER", nullptr);
            ModelPtr stock_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
            llama_model * stock_model = stock_owner.get();
            CHECK(stock_model != nullptr && !stock_model->is_kloop_v3_active());
            auto ctx_stock = std::make_unique<llama_context>(*stock_model, make_test_ctx_params(256, 16, 16));
            CHECK(decode_tokens_single_seq(ctx_stock.get(), { 1, 2, 3 }, 0, 0, false) == 0);
            const size_t stock_sz = llama_state_get_size(ctx_stock.get());
            std::vector<uint8_t> stock_buf(stock_sz);
            CHECK(llama_state_get_data(ctx_stock.get(), stock_buf.data(), stock_buf.size()) == stock_sz);

            // v3 state -> stock context MUST fail
            CHECK(llama_state_set_data(ctx_stock.get(), st_buf.data(), st_buf.size()) == 0);

            // stock untagged state -> v3 context (even with identical 6 active layers!) MUST fail
            CHECK(llama_state_set_data(ctx_p0.get(), stock_buf.data(), stock_buf.size()) == 0);
        }

        // 6. Same-shape/hparams GGUF with 1 differing weight value (wq head, attention gate wqkv_gate,
        //    and tail of ffn_down_exps past 4096 bytes) MUST refuse KLV3 state exchange, while
        //    reloading the identical GGUF MUST accept it (full sorted tensor payload fingerprint)
        {
            auto assert_mutated_refuses = [&](const std::string & fname, const SyntheticMiniCPM5Weights & mutated) {
                const std::string mut_path = tmp.register_path(fname).string();
                write_synthetic_minicpm5_gguf(mut_path, mutated);

                ModelPtr mut_owner(llama_model_load_from_file(mut_path.c_str(), mparams));
                llama_model * mut_model = mut_owner.get();
                CHECK(mut_model != nullptr && mut_model->is_kloop_v3_active());

                auto ctx_mut = std::make_unique<llama_context>(*mut_model, make_test_ctx_params(256, 16, 16), 0);
                CHECK(llama_state_set_data(ctx_mut.get(), st_buf.data(), st_buf.size()) == 0);
                CHECK(llama_state_seq_set_data(ctx_mut.get(), seq_buf.data(), seq_buf.size(), 0) == 0);
            };

            // (a) Single float edit in wq[0]
            {
                SyntheticMiniCPM5Weights weights_wq = weights;
                weights_wq.layers[1].wq[0] += 0.05f;
                assert_mutated_refuses("tiny_kv_diff_wq.gguf", weights_wq);
            }
            // (b) Single float edit in attention gate (wqkv_gate)
            {
                SyntheticMiniCPM5Weights weights_gate = weights;
                weights_gate.layers[1].wqkv_gate.back() += 0.05f;
                assert_mutated_refuses("tiny_kv_diff_gate.gguf", weights_gate);
            }
            // (c) Single float edit at the very tail of ffn_down_exps (> 4096 bytes)
            {
                SyntheticMiniCPM5Weights weights_tail = weights;
                CHECK(weights_tail.layers[1].ffn_down_exps.size() * sizeof(float) > 4096u);
                weights_tail.layers[1].ffn_down_exps.back() += 0.05f;
                assert_mutated_refuses("tiny_kv_diff_tail.gguf", weights_tail);
            }

            // Identical GGUF reload MUST produce identical fingerprint and accept state
            ModelPtr model_a2_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
            llama_model * model_a2 = model_a2_owner.get();
            CHECK(model_a2 != nullptr && model_a2->is_kloop_v3_active());
            auto ctx_a2_p0 = std::make_unique<llama_context>(*model_a2, make_test_ctx_params(256, 16, 16), 0);
            CHECK(llama_state_set_data(ctx_a2_p0.get(), st_buf.data(), st_buf.size()) == st_sz);
            std::vector<float> reloaded_lg;
            CHECK(decode_tokens_single_seq(ctx_a2_p0.get(), { seq_a.begin() + 6, seq_a.end() }, 6, 0, false, &reloaded_lg, mcfg.n_vocab) == 0);
            CHECK(max_abs_diff(reloaded_lg, p0_prefix_ref) < 1e-5f);
        }

        // 7. Requesting inactive/invalid .kloop v3 virtual layers via public/internal accessors
        //    MUST NEVER abort or throw std::out_of_range, while active virtual slots still work!
        {
            auto ctx_vslot = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16), 0);
            const auto * kv = dynamic_cast<const llama_kv_cache *>(ctx_vslot->get_memory());
            CHECK(kv != nullptr);

            const uint32_t n_logical     = model->hparams.n_layer();
            const uint32_t active_slot   = 6u;  // plan 0 active virtual slot (pass 1, phys layer 1)
            const uint32_t inactive_slot = 15u; // plan 0 inactive virtual slot (belongs to plan 1/2)
            CHECK(inactive_slot < n_logical);
            CHECK(model->kloop_v3_slot_active(0, 0, static_cast<int32_t>(active_slot)));
            CHECK(!model->kloop_v3_slot_active(0, 0, static_cast<int32_t>(inactive_slot)));

            // KV cache layer accessors MUST return nullptr cleanly for inactive/out-of-range slots
            CHECK(kv->get_k_storage(static_cast<int32_t>(active_slot)) != nullptr);
            CHECK(kv->get_k_storage(static_cast<int32_t>(inactive_slot)) == nullptr);
            CHECK(kv->get_k_storage(static_cast<int32_t>(n_logical + 5u)) == nullptr);
            CHECK(kv->get_k_scale(static_cast<int32_t>(inactive_slot)) == nullptr);
            CHECK(kv->get_v_scale(static_cast<int32_t>(inactive_slot)) == nullptr);

            // Enable an active virtual slot AND attempt to enable inactive / head / out-of-range slots
            llama_set_embeddings_layer_inp(ctx_vslot.get(), active_slot, true);
            llama_set_embeddings_layer_inp(ctx_vslot.get(), inactive_slot, true);
            llama_set_embeddings_layer_inp(ctx_vslot.get(), n_logical, true);
            llama_set_embeddings_layer_inp(ctx_vslot.get(), n_logical + 5u, true);

            // Decode MUST succeed without hitting GGML_ABORT("layer input tensor not found")
            const std::vector<int32_t> probe_toks = { 1, 5, 11 };
            CHECK(decode_tokens_single_seq(ctx_vslot.get(), probe_toks, 0, 0, false) == 0);

            // Inactive / head / out-of-range layer inputs MUST return nullptr cleanly
            CHECK(llama_get_embeddings_layer_inp(ctx_vslot.get(), inactive_slot) == nullptr);
            CHECK(llama_get_embeddings_layer_inp(ctx_vslot.get(), n_logical) == nullptr);
            CHECK(llama_get_embeddings_layer_inp(ctx_vslot.get(), n_logical + 5u) == nullptr);

            // Active virtual slot layer input MUST return valid finite hidden states!
            const float * act_inp = llama_get_embeddings_layer_inp(ctx_vslot.get(), active_slot);
            CHECK(act_inp != nullptr);
            if (act_inp != nullptr) {
                float max_abs = 0.0f;
                for (size_t i = 0; i < probe_toks.size() * mcfg.n_embd; ++i) {
                    CHECK(std::isfinite(act_inp[i]));
                    max_abs = std::max(max_abs, std::fabs(act_inp[i]));
                }
                CHECK(max_abs > 1e-4f);
            }

            // Disabling inactive/out-of-range slots MUST also be a clean no-op
            llama_set_embeddings_layer_inp(ctx_vslot.get(), inactive_slot, false);
            llama_set_embeddings_layer_inp(ctx_vslot.get(), n_logical + 5u, false);
        }

        // 8. Tied-embedding GGUF (no output.weight in GGUF) MUST produce bit-identical KLV3
        //    weight digest and restore full + seq KV state cleanly across CPU <-> Vulkan and
        //    CPU_REPACK / duplicated tensors_by_name placements!
        {
            const std::string tied_gguf_path = tmp.register_path("tiny_kv_tied.gguf").string();
            write_synthetic_minicpm5_gguf(tied_gguf_path, weights, /* tie_embeddings = */ true);

            llama_model_params mp_cpu = llama_model_default_params();
            mp_cpu.n_gpu_layers    = 0;
            mp_cpu.use_extra_bufts = false;
            ModelPtr tied_cpu_owner(llama_model_load_from_file(tied_gguf_path.c_str(), mp_cpu));
            llama_model * tied_cpu = tied_cpu_owner.get();
            CHECK(tied_cpu != nullptr && tied_cpu->is_kloop_v3_active());

            auto ctx_tied_cpu = std::make_unique<llama_context>(*tied_cpu, make_test_ctx_params(256, 16, 16), 0);
            CHECK(decode_tokens_single_seq(ctx_tied_cpu.get(), { seq_a.begin(), seq_a.begin() + 6 }, 0, 0, false) == 0);

            const size_t tied_st_sz = llama_state_get_size(ctx_tied_cpu.get());
            CHECK(tied_st_sz > 0);
            std::vector<uint8_t> tied_st_buf(tied_st_sz);
            CHECK(llama_state_get_data(ctx_tied_cpu.get(), tied_st_buf.data(), tied_st_buf.size()) == tied_st_sz);

            const size_t tied_seq_sz = llama_state_seq_get_size(ctx_tied_cpu.get(), 0);
            CHECK(tied_seq_sz > 0);
            std::vector<uint8_t> tied_seq_buf(tied_seq_sz);
            CHECK(llama_state_seq_get_data(ctx_tied_cpu.get(), tied_seq_buf.data(), tied_seq_buf.size(), 0) == tied_seq_sz);

            std::vector<float> tied_ref_lg;
            CHECK(decode_tokens_single_seq(ctx_tied_cpu.get(), { seq_a.begin() + 6, seq_a.end() }, 6, 0, false, &tied_ref_lg, mcfg.n_vocab) == 0);

            // Load on target backend (CPU+extra_bufts when ngl==0; full Vulkan offload when ngl>0,
            // where tied token_embd.weight is duplicated across host & GPU in tensors_by_name!)
            llama_model_params mp_dst = llama_model_default_params();
            mp_dst.n_gpu_layers    = n_gpu_layers;
            mp_dst.use_extra_bufts = true;
            ModelPtr tied_dst_owner(llama_model_load_from_file(tied_gguf_path.c_str(), mp_dst));
            llama_model * tied_dst = tied_dst_owner.get();
            CHECK(tied_dst != nullptr && tied_dst->is_kloop_v3_active());

            // Digests MUST be bit-identical regardless of backend placement / duplicate tensors_by_name
            const auto * tied_cpu_m = dynamic_cast<const llama_model_minicpm5_moe *>(tied_cpu);
            const auto * tied_dst_m = dynamic_cast<const llama_model_minicpm5_moe *>(tied_dst);
            CHECK(tied_cpu_m != nullptr && tied_dst_m != nullptr);
            CHECK(tied_cpu_m->loop_v3_model_fp == tied_dst_m->loop_v3_model_fp);
            const auto d_cpu = tied_cpu->kloop_v3_plan_binding_digest(0, 0, ctx_tied_cpu->get_cparams());
            const auto d_dst = tied_dst->kloop_v3_plan_binding_digest(0, 0, ctx_tied_cpu->get_cparams());
            CHECK(d_cpu == d_dst);

            // Full state restore on target backend MUST return full byte count and match logits
            {
                auto ctx_dst_full = std::make_unique<llama_context>(*tied_dst, make_test_ctx_params(256, 16, 16), 0);
                CHECK(llama_state_set_data(ctx_dst_full.get(), tied_st_buf.data(), tied_st_buf.size()) == tied_st_sz);
                std::vector<float> got_full_lg;
                CHECK(decode_tokens_single_seq(ctx_dst_full.get(), { seq_a.begin() + 6, seq_a.end() }, 6, 0, false, &got_full_lg, mcfg.n_vocab) == 0);
                CHECK(max_abs_diff(got_full_lg, tied_ref_lg) < tol);
            }
            // Sequence state restore on target backend MUST return full byte count and match logits
            {
                auto ctx_dst_seq = std::make_unique<llama_context>(*tied_dst, make_test_ctx_params(256, 16, 16), 0);
                CHECK(llama_state_seq_set_data(ctx_dst_seq.get(), tied_seq_buf.data(), tied_seq_buf.size(), 0) == tied_seq_sz);
                std::vector<float> got_seq_lg;
                CHECK(decode_tokens_single_seq(ctx_dst_seq.get(), { seq_a.begin() + 6, seq_a.end() }, 6, 0, false, &got_seq_lg, mcfg.n_vocab) == 0);
                CHECK(max_abs_diff(got_seq_lg, tied_ref_lg) < tol);
            }
        }
    }
}

static void test_patch4_checked_finite_fail_closed_and_kv_rollback(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch4:" << tag << "] GGML_OP_CHECKED_FINITE fail-closed + KV rollback + clean recovery\n";
    ScopedTempDir tmp;

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_layer         = 5;
    mcfg.n_expert        = 8;
    mcfg.n_expert_used   = 4;
    mcfg.seed            = 4701u;
    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    const std::string gguf_path = tmp.register_path("tiny_poison.gguf").string();
    write_synthetic_minicpm5_gguf(gguf_path, weights);

    WireBuilderConfig wcfg;
    wcfg.flags = kv3::KLOOP_V3_FLAG_DELTA_RMS_MATCH |
                 kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                 kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC;
    wcfg.D = mcfg.n_embd; wcfg.N = 5u; wcfg.A = 1u; wcfg.Z = 4u;
    wcfg.E = 8u; wcfg.B = 4u; wcfg.R = 6u; wcfg.M = 1u;
    wcfg.P = 2u; wcfg.L = 0u; wcfg.r = 0u; wcfg.decay = 1u;
    wcfg.mixer_ids = { -1 };
    for (size_t i = 0; i < 32; ++i) wcfg.source_sha[i] = static_cast<uint8_t>(0x60u + i);
    PlanSpec ps;
    ps.plan_index = 0u; ps.T = 2u; ps.mode = 1u; ps.policy = 1u; ps.beta = 0.0f;
    ps.rows.push_back({ 0u, 0u, { 0x07u }, { 2, 2, 2 } });
    ps.rows.push_back({ 1u, 1u, { 0x07u }, { 2, 2, 2 } });
    wcfg.plans.push_back(ps);
    const auto kloop_bytes = build_seeded_v3_image(wcfg, 4702u);
    const std::string kloop_path = tmp.write_exclusive_vec("poison.kloop", kloop_bytes);

    ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
    ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mode    = LLAMA_LOAD_MODE_NONE; // writable CPU buffer so we can temporarily inject NaN/+Inf into ffn_exp_probs_b
    ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
    llama_model * model = model_owner.get();
    CHECK(model != nullptr);

    // Baseline clean run on tokens {1, 2, 3, 4}
    std::vector<float> clean_ref;
    {
        auto ctx_clean = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16));
        CHECK(decode_tokens_single_seq(ctx_clean.get(), { 1, 2, 3 }, 0, 0, false) == 0);
        CHECK(decode_tokens_single_seq(ctx_clean.get(), { 4 }, 3, 0, false, &clean_ref, mcfg.n_vocab) == 0);
    }

    // Now test poisoned router bias (NaN and +Inf) -> checked_finite fail-closed + KV rollback + clean recovery
    {
        auto ctx = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16));
        auto * mem = llama_get_memory(ctx.get());
        CHECK(decode_tokens_single_seq(ctx.get(), { 1, 2, 3 }, 0, 0, false) == 0);
        CHECK(llama_memory_seq_pos_max(mem, 0) == 2);

        ggml_tensor * bias_t = model->layers[1].ffn_exp_probs_b;
        CHECK(bias_t != nullptr);
        std::vector<float> orig_bias(mcfg.n_expert, 0.0f);
        ggml_backend_tensor_get(bias_t, orig_bias.data(), 0, orig_bias.size() * sizeof(float));

        for (float bad_val : { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity() }) {
            std::vector<float> poisoned_bias = orig_bias;
            poisoned_bias[0] = bad_val;
            ggml_backend_tensor_set(bias_t, poisoned_bias.data(), 0, poisoned_bias.size() * sizeof(float));

            // Decode token 4 at pos 3 with non-finite router choice -> checked_finite MUST flag error and return -3!
            const int bad_rc = decode_tokens_single_seq(ctx.get(), { 4 }, 3, 0, false);
            CHECK(bad_rc == -3);
            // KV position 3 MUST have been invalidated, preserving clean prefix [0..2]!
            CHECK(llama_memory_seq_pos_max(mem, 0) == 2);
        }

        // Restore clean bias -> next decode at pos 3 MUST succeed (graph_status reset to 0) and match clean_ref!
        ggml_backend_tensor_set(bias_t, orig_bias.data(), 0, orig_bias.size() * sizeof(float));
        std::vector<float> recovered;
        CHECK(decode_tokens_single_seq(ctx.get(), { 4 }, 3, 0, false, &recovered, mcfg.n_vocab) == 0);
        CHECK(llama_memory_seq_pos_max(mem, 0) == 3);
        CHECK(max_abs_diff(recovered, clean_ref) < 1e-4f);
    }

    // Multi-owner shared-token & multi-ubatch rollback under BOTH:
    //   (a) checked_finite non-finite trigger (-3) on shared [seq 0, seq 1] token at pos 4
    //   (b) abort_callback cancellation (2) on multi-ubatch shared [seq 0, seq 1] batch at pos [4, 5] + [6]
    {
        const float tol = (n_gpu_layers == 0) ? 1e-4f : 5e-3f;
        const std::vector<int32_t> prefix4 = { 1, 2, 3, 4 };

        // Ground-truth un-aborted reference logits for seq 0 (tok 5 at pos 4) and seq 1 (tok 6 at pos 4)
        std::vector<float> ref_s0, ref_s1;
        {
            auto ctx_r0 = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16, 1));
            CHECK(decode_tokens_single_seq(ctx_r0.get(), prefix4, 0, 0, false) == 0);
            CHECK(decode_tokens_single_seq(ctx_r0.get(), { 5 }, 4, 0, false, &ref_s0, mcfg.n_vocab) == 0);

            auto ctx_r1 = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16, 1));
            CHECK(decode_tokens_single_seq(ctx_r1.get(), prefix4, 0, 0, false) == 0);
            CHECK(decode_tokens_single_seq(ctx_r1.get(), { 6 }, 4, 0, false, &ref_s1, mcfg.n_vocab) == 0);
        }

        struct AbortHookState {
            bool armed             = false;
            bool abort_next_ubatch = false;
        } hook;

        auto eval_cb = [](struct ggml_tensor * t, bool ask, void * ud) -> bool {
            auto * st = static_cast<AbortHookState *>(ud);
            if (!st->armed) {
                return true;
            }
            if (ask) {
                return t != nullptr && std::strcmp(t->name, "result_output") == 0;
            }
            if (t != nullptr && std::strcmp(t->name, "result_output") == 0) {
                // Ubatch 0 finished computing result_output -> abort before ubatch 1 runs
                st->abort_next_ubatch = true;
            }
            return true;
        };
        auto abort_cb = [](void * ud) -> bool {
            return static_cast<AbortHookState *>(ud)->abort_next_ubatch;
        };

        llama_context_params cp = make_test_ctx_params(256, 16, 2, 2);
        cp.kv_unified        = true;
        cp.cb_eval           = eval_cb;
        cp.cb_eval_user_data = &hook;
        auto ctx = std::make_unique<llama_context>(*model, cp);
        auto * mem = llama_get_memory(ctx.get());

        // Prefill shared prefix pos 0..3 for seq 0, fork to seq 1
        CHECK(decode_tokens_single_seq(ctx.get(), prefix4, 0, 0, false) == 0);
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        CHECK(llama_memory_seq_pos_max(mem, 0) == 3);
        CHECK(llama_memory_seq_pos_max(mem, 1) == 3);

        auto run_shared_batch = [&](const std::vector<int32_t> & toks, llama_pos pos0) -> int {
            llama_batch_ext * batch = llama_batch_ext_init(ctx.get());
            CHECK(batch != nullptr);
            for (size_t i = 0; i < toks.size(); ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
                CHECK(idx >= 0);
                CHECK(llama_batch_ext_add_seq(batch, idx, 1));
                const llama_pos p = pos0 + static_cast<llama_pos>(i);
                CHECK(llama_batch_ext_set_pos(batch, idx, &p));
                CHECK(llama_batch_ext_set_output_logits(batch, idx, true));
            }
            const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch);
            llama_batch_ext_free(batch);
            return rc;
        };

        // (a) checked_finite (-3) on shared [seq 0, seq 1] token at pos 4
        ggml_tensor * bias_t = model->layers[1].ffn_exp_probs_b;
        CHECK(bias_t != nullptr);
        std::vector<float> orig_bias(mcfg.n_expert, 0.0f);
        ggml_backend_tensor_get(bias_t, orig_bias.data(), 0, orig_bias.size() * sizeof(float));
        {
            std::vector<float> poisoned = orig_bias;
            poisoned[0] = std::numeric_limits<float>::quiet_NaN();
            ggml_backend_tensor_set(bias_t, poisoned.data(), 0, poisoned.size() * sizeof(float));

            CHECK(run_shared_batch({ 5 }, 4) == -3);
            CHECK(llama_memory_seq_pos_max(mem, 0) == 3);
            CHECK(llama_memory_seq_pos_max(mem, 1) == 3);

            ggml_backend_tensor_set(bias_t, orig_bias.data(), 0, orig_bias.size() * sizeof(float));
        }

        // (b) abort_callback (2) on single-ubatch shared [seq 0, seq 1] token at pos 4
        {
            hook.armed             = false;
            hook.abort_next_ubatch = true;
            llama_set_abort_callback(ctx.get(), abort_cb, &hook);
            CHECK(run_shared_batch({ 5 }, 4) == 2);
            CHECK(llama_memory_seq_pos_max(mem, 0) == 3);
            CHECK(llama_memory_seq_pos_max(mem, 1) == 3);
        }

        // (c) abort_callback (2) on multi-ubatch (n_ubatch=2: ubatch0={pos 4,5}, ubatch1={pos 6})
        //     shared by [seq 0, seq 1]: ubatch 0 commits pos 4..5, ubatch 1 aborts -> BOTH ubatches
        //     must be rolled back cleanly for BOTH seq 0 AND seq 1!
        {
            hook.armed             = true;
            hook.abort_next_ubatch = false;
            llama_set_abort_callback(ctx.get(), abort_cb, &hook);
            CHECK(run_shared_batch({ 5, 6, 7 }, 4) == 2);
            CHECK(hook.abort_next_ubatch);
            CHECK(llama_memory_seq_pos_max(mem, 0) == 3);
            CHECK(llama_memory_seq_pos_max(mem, 1) == 3);
        }

        // Clear abort callback and verify BOTH seq 0 and seq 1 retain intact prefix 0..3 and match reference!
        hook.armed             = false;
        hook.abort_next_ubatch = false;
        llama_set_abort_callback(ctx.get(), nullptr, nullptr);

        std::vector<float> got_s0, got_s1;
        CHECK(decode_tokens_single_seq(ctx.get(), { 5 }, 4, 0, false, &got_s0, mcfg.n_vocab) == 0);
        CHECK(decode_tokens_single_seq(ctx.get(), { 6 }, 4, 1, false, &got_s1, mcfg.n_vocab) == 0);
        CHECK(llama_memory_seq_pos_max(mem, 0) == 4);
        CHECK(llama_memory_seq_pos_max(mem, 1) == 4);
        CHECK(max_abs_diff(got_s0, ref_s0) < tol);
        CHECK(max_abs_diff(got_s1, ref_s1) < tol);
    }
}

static void test_patch4_stock_and_legacy_v2_regression(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch4:" << tag << "] stock + legacy .kloop v2 (no-beta and beta) regression\n";
    ScopedTempDir tmp;
    const float tol = (n_gpu_layers == 0) ? 1e-4f : 5e-3f;

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_layer       = 5;
    mcfg.n_expert      = 8;
    mcfg.n_expert_used = 4;
    mcfg.seed          = 4801u;
    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    const std::string gguf_path = tmp.register_path("tiny_legacy.gguf").string();
    write_synthetic_minicpm5_gguf(gguf_path, weights);

    const std::vector<int32_t> toks = { 1, 5, 9, 13, 17 };
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    // 1. Stock MiniCPM5 (no adapter)
    {
        ScopedEnvVar env_a("MINICPM5_LOOP_ADAPTER", nullptr);
        ScopedEnvVar env_l("LFM2_LOOP_ADAPTER", nullptr);
        ScopedEnvVar env_p("MINICPM5_LOOP_PASSES", nullptr);
        ScopedEnvVar env_b("MINICPM5_LOOP_REPULSION_BETA", nullptr);

        ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
        llama_model * model = model_owner.get();
        CHECK(model != nullptr && !model->is_kloop_v3_active());
        auto ctx1 = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16));
        auto ctx2 = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16));
        std::vector<float> lg_prefill, lg_dec;
        CHECK(decode_tokens_single_seq(ctx1.get(), toks, 0, 0, false, &lg_prefill, mcfg.n_vocab) == 0);
        for (size_t i = 0; i < toks.size(); ++i) {
            CHECK(decode_tokens_single_seq(ctx2.get(), { toks[i] }, static_cast<llama_pos>(i), 0, false, &lg_dec, mcfg.n_vocab) == 0);
        }
        CHECK(max_abs_diff(lg_prefill, lg_dec) < tol);
    }

    // 2. Legacy .kloop v2 (with and without MINICPM5_LOOP_REPULSION_BETA)
    const auto v2_bytes = build_seeded_v2_image(mcfg.n_embd, 1u, 4u, 6u, 3u, mcfg.n_expert, 4802u);
    const std::string v2_path = tmp.write_exclusive_vec("legacy.kloop", v2_bytes);
    for (const char * beta_str : { static_cast<const char *>(nullptr), "2.0" }) {
        ScopedEnvVar env_a("MINICPM5_LOOP_ADAPTER", v2_path.c_str());
        ScopedEnvVar env_p("MINICPM5_LOOP_PASSES", "3");
        ScopedEnvVar env_b("MINICPM5_LOOP_REPULSION_BETA", beta_str);

        ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
        llama_model * model = model_owner.get();
        CHECK(model != nullptr && !model->is_kloop_v3_active());
        const auto * mcpm5 = dynamic_cast<const llama_model_minicpm5_moe *>(model);
        CHECK(mcpm5 != nullptr && mcpm5->loop_active());
        auto ctx1 = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16));
        auto ctx2 = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 16, 16));
        std::vector<float> lg_prefill, lg_dec;
        CHECK(decode_tokens_single_seq(ctx1.get(), toks, 0, 0, false, &lg_prefill, mcfg.n_vocab) == 0);
        for (size_t i = 0; i < toks.size(); ++i) {
            CHECK(decode_tokens_single_seq(ctx2.get(), { toks[i] }, static_cast<llama_pos>(i), 0, false, &lg_dec, mcfg.n_vocab) == 0);
        }
        CHECK(max_abs_diff(lg_prefill, lg_dec) < tol);
    }
}

static int run_parity_eval_cli(int argc, char ** argv) {
    // --parity-eval <gguf> <kloop_v3> <plan_idx> <tokens_csv> <out_logits_bin> [n_gpu_layers]
    if (argc < 7) {
        std::cerr << "usage: --parity-eval <gguf> <kloop_v3> <plan_idx> <tokens_csv> <out_logits_bin> [n_gpu_layers]\n";
        return 2;
    }
    const std::string gguf_path  = argv[2];
    const std::string kloop_path = argv[3];
    const int32_t     plan_idx   = std::atoi(argv[4]);
    const std::string tok_csv    = argv[5];
    const std::string out_path   = argv[6];
    const int32_t     ngl        = (argc >= 8) ? std::atoi(argv[7]) : 0;

    std::vector<int32_t> tokens;
    {
        std::stringstream ss(tok_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                tokens.push_back(std::atoi(item.c_str()));
            }
        }
    }
    if (tokens.empty()) {
        std::cerr << "parity-eval: empty token list\n";
        return 2;
    }

    ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
    ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);
    ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(gguf_path.c_str(), mp);
    if (!model) {
        std::cerr << "parity-eval: failed to load model\n";
        llama_backend_free();
        return 1;
    }

    const uint32_t n_vocab = static_cast<uint32_t>(llama_vocab_n_tokens(llama_model_get_vocab(model)));
    const auto * mcpm5 = dynamic_cast<const llama_model_minicpm5_moe *>(model);
    CapturedIds cap;
    if (mcpm5 && mcpm5->loop_v3_active()) {
        cap.bind_plan(*mcpm5->loop_v3_bundle, static_cast<uint32_t>(plan_idx));
    }
    auto ctx = std::make_unique<llama_context>(*model, make_test_ctx_params(256, 64, 64, 1, &cap), plan_idx);
    std::vector<float> logits;
    const int rc = decode_tokens_single_seq(ctx.get(), tokens, 0, 0, true, &logits, n_vocab);
    if (rc != 0) {
        std::cerr << "parity-eval: llama_decode failed rc=" << rc << "\n";
        ctx.reset();
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Write binary logits [n_tokens * n_vocab] float32 + JSON-free compact ID dump (.ids.txt)
    {
        std::ofstream f(out_path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        if (!f) {
            std::cerr << "parity-eval: failed writing " << out_path << "\n";
            return 1;
        }
    }
    {
        std::ofstream fi(out_path + ".ids.txt");
        for (const auto & kv : cap.ids_by_pl) {
            fi << kv.first.first << " " << kv.first.second;
            for (int32_t id : kv.second) fi << " " << id;
            fi << "\n";
        }
    }

    ctx.reset();
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

extern "C" void llama_minicpm5_set_active_passes(int32_t passes);

struct CtxDeleter {
    void operator()(llama_context * ctx) const {
        if (ctx != nullptr) {
            llama_free(ctx);
        }
    }
};
using CtxPtr = std::unique_ptr<llama_context, CtxDeleter>;

static WireBuilderConfig make_patch5_q3_auto_wcfg(
        const SyntheticMiniCPM5Config & mcfg,
        uint32_t scoring,
        uint32_t probe_cap,
        float easy_thresh,
        float hard_thresh) {
    WireBuilderConfig wcfg;
    wcfg.flags = kv3::KLOOP_V3_FLAG_DELTA_RMS_MATCH |
                 kv3::KLOOP_V3_FLAG_HAS_PASS_SCALES |
                 kv3::KLOOP_V3_FLAG_HAS_ROUTER_BIAS |
                 kv3::KLOOP_V3_FLAG_HAS_ROUTER_LORA |
                 kv3::KLOOP_V3_FLAG_HAS_HALTING_HEAD |
                 kv3::KLOOP_V3_FLAG_HAS_PASS_SPEC;
    wcfg.D              = mcfg.n_embd;
    wcfg.N              = mcfg.n_layer;
    wcfg.A              = 1u;
    wcfg.Z              = 5u;
    wcfg.E              = mcfg.n_expert;
    wcfg.B              = mcfg.n_expert_used;
    wcfg.R              = 8u;
    wcfg.M              = 3u;
    wcfg.P              = 8u;
    wcfg.L              = 4u;
    wcfg.r              = 4u;
    wcfg.decay          = 1u;
    wcfg.halt_threshold = 0.5f;
    wcfg.scoring        = scoring;
    wcfg.probe_cap      = probe_cap;
    wcfg.easy_threshold = easy_thresh;
    wcfg.hard_threshold = hard_thresh;
    wcfg.mixer_ids      = { -1, 2, 4 };
    wcfg.router_ids     = { 1, 2, 3, 4 };
    for (size_t i = 0; i < 32; ++i) {
        wcfg.source_sha[i] = static_cast<uint8_t>(0xC0u + i);
    }

    const uint32_t tier_T[3] = { 2u, 4u, 8u };
    const uint16_t tier_k[3] = { 8u, 4u, 2u };
    for (uint32_t q = 0u; q < 3u; ++q) {
        PlanSpec ps;
        ps.plan_index = q;
        ps.T          = tier_T[q];
        ps.mode       = 1u; // expert_iso_coverage
        ps.policy     = 1u; // hard
        ps.beta       = 0.0f;
        for (uint32_t p = 0u; p < tier_T[q]; ++p) {
            PassRowSpec row;
            row.p          = p;
            row.entry      = (p == 0u) ? 0u : 1u;
            row.mask_words = { 0xFu };
            row.budgets    = { tier_k[q], tier_k[q], tier_k[q], tier_k[q] };
            ps.rows.push_back(std::move(row));
        }
        wcfg.plans.push_back(std::move(ps));
    }
    return wcfg;
}

static void patch_kloop_v3_f32_span_and_rehash(
        std::vector<uint8_t> & image,
        const kv3::TensorSpan & span,
        const std::vector<float> & vals) {
    CHECK(vals.size() * sizeof(float) == span.byte_length);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &vals[i], sizeof(bits));
        const size_t off = static_cast<size_t>(span.byte_offset) + i * 4u;
        image[off + 0u] = static_cast<uint8_t>(bits & 0xFFu);
        image[off + 1u] = static_cast<uint8_t>((bits >> 8u) & 0xFFu);
        image[off + 2u] = static_cast<uint8_t>((bits >> 16u) & 0xFFu);
        image[off + 3u] = static_cast<uint8_t>((bits >> 24u) & 0xFFu);
    }
    const auto digest = kv3::sha256_kloop_v3_zeroed_digest(image.data(), image.size());
    std::memcpy(image.data() + kv3::KLOOP_V3_SHA256_OFFSET, digest.data(), digest.size());
}

static void test_patch5_score_mode1_controller_and_reference(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch5:" << tag << "] score_mode=1 (entropy+margin), U=1, extremes, thresholds, cap, padding, chunking\n";
    ScopedTempDir tmp;

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_vocab            = 48;
    mcfg.n_layer            = 6;
    mcfg.n_embd             = 32;
    mcfg.n_head             = 4;
    mcfg.n_head_kv          = 2;
    mcfg.n_embd_head        = 8;
    mcfg.n_ff               = 48;
    mcfg.n_ff_exp           = 16;
    mcfg.n_expert           = 24;
    mcfg.n_expert_used      = 16;
    mcfg.n_expert_shared    = 1;
    mcfg.n_layer_dense_lead = 1;
    mcfg.adversarial_bias   = true;
    mcfg.seed               = 5501u;

    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    const std::string gguf_path = tmp.register_path("p5_mode1.gguf").string();
    write_synthetic_minicpm5_gguf(gguf_path, weights);

    const uint32_t probe_cap = 12u;
    const auto wcfg = make_patch5_q3_auto_wcfg(mcfg, 1u, probe_cap, 0.35f, 0.65f);
    const auto kloop_bytes = build_seeded_v3_image(wcfg, 5502u);
    const std::string kloop_path = tmp.write_exclusive_vec("p5_mode1.kloop", kloop_bytes);

    ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
    ScopedEnvVar env_lfm2("LFM2_LOOP_ADAPTER", nullptr);
    ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", "auto");
    ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);
    ScopedEnvVar env_beta("MINICPM5_LOOP_REPULSION_BETA", nullptr);
    ScopedEnvVar env_pass("MINICPM5_LOOP_PASSES", nullptr);
    ScopedEnvVar env_kvp("SANDRUNE_KV_POLICY", nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
    llama_model * model = model_owner.get();
    CHECK(model != nullptr);
    CHECK(llama_model_kloop_v3_is_active(model));
    CHECK(llama_model_kloop_v3_is_auto(model));
    CHECK(llama_model_kloop_v3_num_plans(model) == 3u);
    CHECK(llama_model_kloop_v3_scoring_mode(model) == 1u);
    CHECK(llama_model_kloop_v3_probe_cap(model) == probe_cap);

    auto probe_cp = make_test_ctx_params(64, probe_cap, probe_cap);
    CtxPtr probe_ctx(llama_init_from_model_for_loop_probe(model, probe_cp));
    CHECK(probe_ctx != nullptr);
    CHECK(llama_context_kloop_v3_role(probe_ctx.get()) == 1u);
    CHECK(llama_context_kloop_v3_plan_index(probe_ctx.get()) == 0);

    // 1. U == 1 -> deterministic medium (plan 1), zero forward pass
    {
        llama_perf_context_reset(probe_ctx.get());
        const llama_token one_tok[1] = { 7 };
        float score = -1.0f;
        int32_t plan = -1;
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), one_tok, 1, &score, &plan) == 0);
        CHECK(plan == 1);
        CHECK(score == 0.35f);
        const auto perf = llama_perf_context(probe_ctx.get());
        CHECK(perf.t_p_eval_ms == 0.0 && perf.t_eval_ms == 0.0);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(probe_ctx.get()), 0) == -1);
    }

    // 2. Reference parity + prompt-only isolation + cap truncation
    // Note: Vulkan switches MUL_MAT from FP32 mul_mat_vec (n <= 8) to FP16 mul_mm (n >= 9),
    // introducing ~1e-4 FP16 staging delta across that kernel boundary; CPU is pure FP32 (< 1e-5).
    const float tol_ref   = (n_gpu_layers > 0) ? 5e-4f : 1e-5f;
    const float tol_equiv = (n_gpu_layers > 0) ? 5e-4f : 1e-5f;
    const std::vector<llama_token> prompt_base = { 3, 11, 5, 19, 2, 14, 8, 21, 6, 17 };
    const std::vector<int32_t> shifted_base(prompt_base.begin(), prompt_base.end() - 1);
    const auto ref_pass0 = run_reference_minicpm5_v3(weights, kloop_bytes, 0u, shifted_base, /* probe_pass0_only = */ true);
    const float ref_d = compute_reference_difficulty_mode1(ref_pass0.logits, mcfg.n_vocab);

    float d_unpad = -1.0f;
    int32_t plan_unpad = -1;
    CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), prompt_base.data(), static_cast<int32_t>(prompt_base.size()), &d_unpad, &plan_unpad) == 0);
    CHECK(std::fabs(d_unpad - ref_d) < tol_ref);
    CHECK(llama_memory_seq_pos_max(llama_get_memory(probe_ctx.get()), 0) == -1);

    // Mutate completion suffix after n_prompt AND mutate last prompt token (index U-1, excluded from 0..U-2)
    {
        std::vector<llama_token> with_suffix = prompt_base;
        with_suffix.back() = 41; // index U-1 (not in shifted slice 0..U-2)
        with_suffix.insert(with_suffix.end(), { 42, 43, 44, 45, 46 });
        float d_suf = -1.0f;
        int32_t plan_suf = -1;
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), with_suffix.data(), static_cast<int32_t>(prompt_base.size()), &d_suf, &plan_suf) == 0);
        CHECK(d_suf == d_unpad);
        CHECK(plan_suf == plan_unpad);
    }

    // Cap truncation: n_prompt > cap -> mutating tokens >= cap - 1 must be bit-identical
    {
        std::vector<llama_token> long_a = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 };
        std::vector<llama_token> long_b = long_a;
        for (size_t i = probe_cap - 1u; i < long_b.size(); ++i) {
            long_b[i] = static_cast<llama_token>((long_b[i] + 19) % static_cast<int>(mcfg.n_vocab));
        }
        float da = 0.0f, db = 0.0f;
        int32_t pa = -1, pb = -1;
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), long_a.data(), static_cast<int32_t>(long_a.size()), &da, &pa) == 0);
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), long_b.data(), static_cast<int32_t>(long_b.size()), &db, &pb) == 0);
        CHECK(da == db);
        CHECK(pa == pb);
    }

    // 3. Bounded single-shape padded vs unpadded numerical equivalence (< 1e-5) + graph reuse across prompt lengths
    {
        llama_perf_context_reset(probe_ctx.get());
        for (int32_t len : { 2, 3, 5, 8, static_cast<int32_t>(probe_cap) }) {
            std::vector<llama_token> sub(prompt_base.begin(), prompt_base.begin() + std::min<int32_t>(len, static_cast<int32_t>(prompt_base.size())));
            while (static_cast<int32_t>(sub.size()) < len) {
                sub.push_back(static_cast<llama_token>(sub.size() % mcfg.n_vocab));
            }
            float d_u = 0.0f, d_p = 0.0f;
            int32_t p_u = -1, p_p = -1;
            CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), sub.data(), len, false, &d_u, &p_u) == 0);
            CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), sub.data(), len, true,  &d_p, &p_p) == 0);
            CHECK(std::fabs(d_p - d_u) < tol_equiv);
            CHECK(p_p == p_u);
        }
        // Consecutive padded probes of different lengths reuse the single-shape graph!
        llama_perf_context_reset(probe_ctx.get());
        float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int32_t p1 = -1, p2 = -1, p3 = -1;
        CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), prompt_base.data(), 3, true, &d1, &p1) == 0);
        CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), prompt_base.data(), 7, true, &d2, &p2) == 0);
        CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), prompt_base.data(), 9, true, &d3, &p3) == 0);
        const auto perf_pad = llama_perf_context(probe_ctx.get());
        CHECK(perf_pad.n_reused >= 2);
    }

    // 4. Microbatch invariance: caller-requested n_ubatch = 1, 3, 4 normalizes to canonical probe window -> bit-exact d and plan
    for (uint32_t ub : { 1u, 3u, 4u }) {
        CtxPtr chunk_ctx(llama_init_from_model_for_loop_probe(model, make_test_ctx_params(64, ub, ub)));
        CHECK(chunk_ctx != nullptr);
        CHECK(llama_n_ubatch(chunk_ctx.get()) == probe_cap - 1u);
        float d_chk = -1.0f;
        int32_t p_chk = -1;
        CHECK(llama_minicpm5_probe_prompt(chunk_ctx.get(), prompt_base.data(), static_cast<int32_t>(prompt_base.size()), &d_chk, &p_chk) == 0);
        CHECK(std::fabs(d_chk - ref_d) < tol_ref);
        CHECK(d_chk == d_unpad);
        CHECK(p_chk == plan_unpad);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(chunk_ctx.get()), 0) == -1);
    }

    // 5. Uniform logits -> d ~ 1.0 -> hard (plan 2); confident logits -> d ~ 0.0 -> easy (plan 0)
    {
        auto w_uniform = weights;
        std::fill(w_uniform.output.begin(), w_uniform.output.end(), 0.0f);
        const std::string gguf_unif = tmp.register_path("p5_uniform.gguf").string();
        write_synthetic_minicpm5_gguf(gguf_unif, w_uniform);

        ModelPtr m_unif(llama_model_load_from_file(gguf_unif.c_str(), mparams));
        CHECK(m_unif != nullptr);
        CtxPtr c_unif(llama_init_from_model_for_loop_probe(m_unif.get(), probe_cp));
        CHECK(c_unif != nullptr);
        float d_unif = 0.0f;
        int32_t p_unif = -1;
        CHECK(llama_minicpm5_probe_prompt(c_unif.get(), prompt_base.data(), 6, &d_unif, &p_unif) == 0);
        CHECK(std::fabs(d_unif - 1.0f) < 1e-5f);
        CHECK(p_unif == 2);
    }
    {
        // Confident logits: make output_norm = [1, 0, ...] and output row 0 = [50, 0, ...], other rows = [-50, 0, ...],
        // and force tok_embd + layers to keep positive x[0] by setting output row 0 huge along a known positive direction.
        // Even cleaner: compute real normed hidden state direction at pass 0, then set output row 0 = +60 * dir, others = 0.
        auto w_conf = weights;
        // Make layer outputs tiny and tok_embd all positive on dim 0 so h_norm_out[0] > 0.5 for every token!
        for (size_t v = 0; v < mcfg.n_vocab; ++v) {
            for (size_t d = 0; d < mcfg.n_embd; ++d) {
                w_conf.tok_embd[v * mcfg.n_embd + d] = (d == 0u) ? 4.0f : 0.0f;
            }
        }
        for (auto & lw : w_conf.layers) {
            std::fill(lw.wo.begin(), lw.wo.end(), 0.0f);
            std::fill(lw.ffn_down.begin(), lw.ffn_down.end(), 0.0f);
            std::fill(lw.ffn_down_exps.begin(), lw.ffn_down_exps.end(), 0.0f);
            std::fill(lw.ffn_down_shexp.begin(), lw.ffn_down_shexp.end(), 0.0f);
        }
        std::fill(w_conf.output_norm.begin(), w_conf.output_norm.end(), 1.0f);
        std::fill(w_conf.output.begin(), w_conf.output.end(), 0.0f);
        w_conf.output[0] = 60.0f; // vocab 0 gets logit ~ +60 * sqrt(D), all others 0 -> gap > 300, H ~ 0, d ~ 0!

        const std::string gguf_conf = tmp.register_path("p5_confident.gguf").string();
        write_synthetic_minicpm5_gguf(gguf_conf, w_conf);
        ModelPtr m_conf(llama_model_load_from_file(gguf_conf.c_str(), mparams));
        CHECK(m_conf != nullptr);
        CtxPtr c_conf(llama_init_from_model_for_loop_probe(m_conf.get(), probe_cp));
        CHECK(c_conf != nullptr);
        float d_conf = 1.0f;
        int32_t p_conf = -1;
        CHECK(llama_minicpm5_probe_prompt(c_conf.get(), prompt_base.data(), 6, &d_conf, &p_conf) == 0);
        CHECK(d_conf >= 0.0f && d_conf < 1e-4f);
        CHECK(p_conf == 0);
    }

    // 6. Exact threshold equality & std::nextafter adjacent f32 boundary checks
    {
        const float d_obs = d_unpad;
        CHECK(d_obs > 0.02f && d_obs < 0.98f);
        struct ThreshCase {
            float easy;
            float hard;
            int32_t expected_plan;
            const char * name;
        };
        const ThreshCase cases[] = {
            { d_obs,                             0.99f,                             1, "d == easy -> 1" },
            { std::nextafter(d_obs, 1.0f),       0.99f,                             0, "d < easy (nextafter+) -> 0" },
            { std::nextafter(d_obs, 0.0f),       0.99f,                             1, "d > easy (nextafter-) -> 1" },
            { 0.01f,                             d_obs,                             2, "d == hard -> 2" },
            { 0.01f,                             std::nextafter(d_obs, 1.0f),       1, "d < hard (nextafter+) -> 1" },
            { 0.01f,                             std::nextafter(d_obs, 0.0f),       2, "d > hard (nextafter-) -> 2" },
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const auto & tc = cases[ci];
            const auto t_wcfg = make_patch5_q3_auto_wcfg(mcfg, 1u, probe_cap, tc.easy, tc.hard);
            const auto t_bytes = build_seeded_v3_image(t_wcfg, 5502u);
            const std::string t_path = tmp.write_exclusive_vec("p5_thresh_" + std::to_string(ci) + ".kloop", t_bytes);
            ScopedEnvVar env_t("MINICPM5_LOOP_ADAPTER", t_path.c_str());
            ModelPtr m_t(llama_model_load_from_file(gguf_path.c_str(), mparams));
            CHECK(m_t != nullptr);
            CtxPtr c_t(llama_init_from_model_for_loop_probe(m_t.get(), probe_cp));
            CHECK(c_t != nullptr);
            float d_got = -1.0f;
            int32_t p_got = -1;
            CHECK(llama_minicpm5_probe_prompt(c_t.get(), prompt_base.data(), static_cast<int32_t>(prompt_base.size()), &d_got, &p_got) == 0);
            CHECK(d_got == d_obs);
            CHECK(p_got == tc.expected_plan);
        }
    }
}

static void test_patch5_score_mode2_halt_head(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch5:" << tag << "] score_mode=2 (halting head), reference parity, extremes, skips coda\n";
    ScopedTempDir tmp;

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_vocab            = 48;
    mcfg.n_layer            = 6;
    mcfg.n_embd             = 32;
    mcfg.n_head             = 4;
    mcfg.n_head_kv          = 2;
    mcfg.n_embd_head        = 8;
    mcfg.n_ff               = 48;
    mcfg.n_ff_exp           = 16;
    mcfg.n_expert           = 24;
    mcfg.n_expert_used      = 16;
    mcfg.n_expert_shared    = 1;
    mcfg.n_layer_dense_lead = 1;
    mcfg.adversarial_bias   = true;
    mcfg.seed               = 5601u;

    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    const std::string gguf_path = tmp.register_path("p5_mode2.gguf").string();
    write_synthetic_minicpm5_gguf(gguf_path, weights);

    const uint32_t probe_cap = 12u;
    const auto wcfg = make_patch5_q3_auto_wcfg(mcfg, 2u, probe_cap, 0.35f, 0.65f);
    const auto kloop_bytes = build_seeded_v3_image(wcfg, 5602u);
    const std::string kloop_path = tmp.write_exclusive_vec("p5_mode2.kloop", kloop_bytes);

    ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
    ScopedEnvVar env_lfm2("LFM2_LOOP_ADAPTER", nullptr);
    ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", "auto");
    ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);
    ScopedEnvVar env_beta("MINICPM5_LOOP_REPULSION_BETA", nullptr);
    ScopedEnvVar env_pass("MINICPM5_LOOP_PASSES", nullptr);
    ScopedEnvVar env_kvp("SANDRUNE_KV_POLICY", nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
    llama_model * model = model_owner.get();
    CHECK(model != nullptr);
    CHECK(llama_model_kloop_v3_scoring_mode(model) == 2u);

    const auto bundle = kv3::parse_kloop_v3(kloop_bytes);
    std::vector<float> halt_norm, halt_w, halt_b;
    kv3::decode_f32_span(kloop_bytes.data(), kloop_bytes.size(), bundle.halting_head.norm_weight, halt_norm);
    kv3::decode_f32_span(kloop_bytes.data(), kloop_bytes.size(), bundle.halting_head.proj_weight, halt_w);
    kv3::decode_f32_span(kloop_bytes.data(), kloop_bytes.size(), bundle.halting_head.proj_bias,   halt_b);

    const std::vector<llama_token> prompt = { 4, 9, 12, 2, 15, 7, 1, 20 };
    const std::vector<int32_t> shifted(prompt.begin(), prompt.end() - 1);
    const auto ref_pass0 = run_reference_minicpm5_v3(weights, kloop_bytes, 0u, shifted, /* probe_pass0_only = */ true);
    const float ref_d = compute_reference_difficulty_mode2(ref_pass0.core0, mcfg.n_embd, halt_norm, halt_w, halt_b[0]);

    auto probe_cp = make_test_ctx_params(64, probe_cap, probe_cap);
    CtxPtr probe_ctx(llama_init_from_model_for_loop_probe(model, probe_cp));
    CHECK(probe_ctx != nullptr);

    float d_unpad = -1.0f, d_pad = -1.0f;
    int32_t p_unpad = -1, p_pad = -1;
    CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), prompt.data(), static_cast<int32_t>(prompt.size()), false, &d_unpad, &p_unpad) == 0);
    CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), prompt.data(), static_cast<int32_t>(prompt.size()), true,  &d_pad,   &p_pad)   == 0);
    const float tol_m2_pad = (n_gpu_layers > 0) ? 2e-4f : 1e-5f;
    CHECK(std::fabs(d_unpad - ref_d) < 1e-5f);
    CHECK(std::fabs(d_pad - d_unpad) < tol_m2_pad);
    CHECK(p_pad == p_unpad);

    // Microbatch invariance for score_mode=2 (small caller n_ubatch normalizes to canonical probe window -> bit-exact)
    {
        CtxPtr chunk_ctx(llama_init_from_model_for_loop_probe(model, make_test_ctx_params(64, 3, 3)));
        CHECK(chunk_ctx != nullptr);
        CHECK(llama_n_ubatch(chunk_ctx.get()) == probe_cap - 1u);
        float d_chk = -1.0f;
        int32_t p_chk = -1;
        CHECK(llama_minicpm5_probe_prompt(chunk_ctx.get(), prompt.data(), static_cast<int32_t>(prompt.size()), &d_chk, &p_chk) == 0);
        CHECK(d_chk == d_pad);
        CHECK(p_chk == p_pad);
    }

    // Score mode 2 MUST NOT run coda / LM head: poison output.weight with NaN and verify score_mode=2 still succeeds bit-identically!
    {
        auto w_nan_out = weights;
        w_nan_out.output[0] = std::numeric_limits<float>::quiet_NaN();
        const std::string gguf_nan = tmp.register_path("p5_mode2_nan_out.gguf").string();
        write_synthetic_minicpm5_gguf(gguf_nan, w_nan_out);
        ModelPtr m_nan(llama_model_load_from_file(gguf_nan.c_str(), mparams));
        CHECK(m_nan != nullptr);
        CtxPtr c_nan(llama_init_from_model_for_loop_probe(m_nan.get(), probe_cp));
        CHECK(c_nan != nullptr);
        float d_nan = -1.0f;
        int32_t p_nan = -1;
        CHECK(llama_minicpm5_probe_prompt(c_nan.get(), prompt.data(), static_cast<int32_t>(prompt.size()), &d_nan, &p_nan) == 0);
        CHECK(d_nan == d_pad);
        CHECK(p_nan == p_pad);
    }

    // Halting head extremes: hlog >> 0 -> easy (plan 0), hlog == 0 -> medium (plan 1), hlog << 0 -> hard (plan 2)
    struct HaltExtreme {
        float bias;
        float expected_d;
        int32_t expected_plan;
    };
    const HaltExtreme extremes[] = {
        { +20.0f, 0.0f, 0 },
        {   0.0f, 0.5f, 1 },
        { -20.0f, 1.0f, 2 },
    };
    for (size_t ei = 0; ei < sizeof(extremes) / sizeof(extremes[0]); ++ei) {
        auto img = kloop_bytes;
        const std::vector<float> zero_w(mcfg.n_embd, 0.0f);
        const std::vector<float> one_b(1u, extremes[ei].bias);
        patch_kloop_v3_f32_span_and_rehash(img, bundle.halting_head.proj_weight, zero_w);
        patch_kloop_v3_f32_span_and_rehash(img, bundle.halting_head.proj_bias,   one_b);

        const std::string ep = tmp.write_exclusive_vec("p5_mode2_ext_" + std::to_string(ei) + ".kloop", img);
        ScopedEnvVar env_ext("MINICPM5_LOOP_ADAPTER", ep.c_str());
        ModelPtr m_ext(llama_model_load_from_file(gguf_path.c_str(), mparams));
        CHECK(m_ext != nullptr);
        CtxPtr c_ext(llama_init_from_model_for_loop_probe(m_ext.get(), probe_cp));
        CHECK(c_ext != nullptr);
        float d_ext = -1.0f;
        int32_t p_ext = -1;
        CHECK(llama_minicpm5_probe_prompt(c_ext.get(), prompt.data(), static_cast<int32_t>(prompt.size()), &d_ext, &p_ext) == 0);
        CHECK(std::fabs(d_ext - extremes[ei].expected_d) < 1e-5f);
        CHECK(p_ext == extremes[ei].expected_plan);
    }
}

static void test_patch5_mixed_tier_interleaving_and_probe_kv_isolation(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch5:" << tag << "] mixed-tier interleaving across 3 plan contexts + probe KV isolation\n";
    ScopedTempDir tmp;

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_vocab            = 48;
    mcfg.n_layer            = 6;
    mcfg.n_embd             = 32;
    mcfg.n_head             = 4;
    mcfg.n_head_kv          = 2;
    mcfg.n_embd_head        = 8;
    mcfg.n_ff               = 48;
    mcfg.n_ff_exp           = 16;
    mcfg.n_expert           = 24;
    mcfg.n_expert_used      = 16;
    mcfg.n_expert_shared    = 1;
    mcfg.n_layer_dense_lead = 1;
    mcfg.adversarial_bias   = true;
    mcfg.seed               = 5701u;

    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    const std::string gguf_path = tmp.register_path("p5_mixed.gguf").string();
    write_synthetic_minicpm5_gguf(gguf_path, weights);

    const auto wcfg = make_patch5_q3_auto_wcfg(mcfg, 1u, 16u, 0.35f, 0.65f);
    const auto kloop_bytes = build_seeded_v3_image(wcfg, 5702u);
    const std::string kloop_path = tmp.write_exclusive_vec("p5_mixed.kloop", kloop_bytes);

    ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
    ScopedEnvVar env_lfm2("LFM2_LOOP_ADAPTER", nullptr);
    ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", "auto");
    ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);
    ScopedEnvVar env_beta("MINICPM5_LOOP_REPULSION_BETA", nullptr);
    ScopedEnvVar env_pass("MINICPM5_LOOP_PASSES", nullptr);
    ScopedEnvVar env_kvp("SANDRUNE_KV_POLICY", nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    ModelPtr model_owner(llama_model_load_from_file(gguf_path.c_str(), mparams));
    llama_model * model = model_owner.get();
    CHECK(model != nullptr);

    // 1 probe context + 3 plan-pinned production contexts sharing ONE read-only model
    CtxPtr probe_ctx(llama_init_from_model_for_loop_probe(model, make_test_ctx_params(64, 16, 16)));
    CtxPtr ctx_p0(llama_init_from_model_with_loop_plan(model, make_test_ctx_params(128, 16, 16), 0));
    CtxPtr ctx_p1(llama_init_from_model_with_loop_plan(model, make_test_ctx_params(128, 16, 16), 1));
    CtxPtr ctx_p2(llama_init_from_model_with_loop_plan(model, make_test_ctx_params(128, 16, 16), 2));
    CHECK(probe_ctx != nullptr && ctx_p0 != nullptr && ctx_p1 != nullptr && ctx_p2 != nullptr);

    // Verify distinct cryptographic digests across probe, plan 0, plan 1, plan 2
    std::array<uint8_t, 32> dig_probe{}, dig_p0{}, dig_p1{}, dig_p2{};
    CHECK(llama_context_kloop_v3_plan_digest(probe_ctx.get(), dig_probe.data()));
    CHECK(llama_context_kloop_v3_plan_digest(ctx_p0.get(),    dig_p0.data()));
    CHECK(llama_context_kloop_v3_plan_digest(ctx_p1.get(),    dig_p1.data()));
    CHECK(llama_context_kloop_v3_plan_digest(ctx_p2.get(),    dig_p2.data()));
    CHECK(dig_probe != dig_p0 && dig_probe != dig_p1 && dig_probe != dig_p2);
    CHECK(dig_p0 != dig_p1 && dig_p0 != dig_p2 && dig_p1 != dig_p2);
    CHECK(llama_context_kloop_v3_plan_index(ctx_p0.get()) == 0);
    CHECK(llama_context_kloop_v3_plan_index(ctx_p1.get()) == 1);
    CHECK(llama_context_kloop_v3_plan_index(ctx_p2.get()) == 2);
    CHECK(llama_context_kloop_v3_role(ctx_p0.get()) == 0u);
    CHECK(llama_context_kloop_v3_role(probe_ctx.get()) == 1u);

    // Interleave prefills + decode steps across all 3 tiers + probes in between
    const std::vector<int32_t> seq0 = { 2, 5, 8, 11 };
    const std::vector<int32_t> seq1 = { 3, 6, 9, 12 };
    const std::vector<int32_t> seq2 = { 4, 7, 10, 13 };

    CHECK(decode_tokens_single_seq(ctx_p0.get(), { seq0[0], seq0[1] }, 0, 0, false) == 0);
    float d_mid = 0.0f;
    int32_t p_mid = -1;
    CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), seq1.data(), 4, &d_mid, &p_mid) == 0);
    CHECK(decode_tokens_single_seq(ctx_p1.get(), { seq1[0], seq1[1] }, 0, 0, false) == 0);
    CHECK(decode_tokens_single_seq(ctx_p2.get(), { seq2[0], seq2[1] }, 0, 0, false) == 0);

    CHECK(decode_tokens_single_seq(ctx_p2.get(), { seq2[2] }, 2, 0, false) == 0);
    CHECK(decode_tokens_single_seq(ctx_p0.get(), { seq0[2] }, 2, 0, false) == 0);
    CHECK(decode_tokens_single_seq(ctx_p1.get(), { seq1[2] }, 2, 0, false) == 0);

    std::vector<float> lg0, lg1, lg2;
    CHECK(decode_tokens_single_seq(ctx_p1.get(), { seq1[3] }, 3, 0, false, &lg1, mcfg.n_vocab) == 0);
    CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), seq2.data(), 4, true, &d_mid, &p_mid) == 0);
    CHECK(decode_tokens_single_seq(ctx_p2.get(), { seq2[3] }, 3, 0, false, &lg2, mcfg.n_vocab) == 0);
    CHECK(decode_tokens_single_seq(ctx_p0.get(), { seq0[3] }, 3, 0, false, &lg0, mcfg.n_vocab) == 0);

    const float tol = (n_gpu_layers > 0) ? 2e-3f : 2e-4f;
    const auto ref0 = run_reference_minicpm5_v3(weights, kloop_bytes, 0u, seq0);
    const auto ref1 = run_reference_minicpm5_v3(weights, kloop_bytes, 1u, seq1);
    const auto ref2 = run_reference_minicpm5_v3(weights, kloop_bytes, 2u, seq2);
    const std::vector<float> ref0_last(ref0.logits.end() - mcfg.n_vocab, ref0.logits.end());
    const std::vector<float> ref1_last(ref1.logits.end() - mcfg.n_vocab, ref1.logits.end());
    const std::vector<float> ref2_last(ref2.logits.end() - mcfg.n_vocab, ref2.logits.end());
    CHECK(max_abs_diff(lg0, ref0_last) < tol);
    CHECK(max_abs_diff(lg1, ref1_last) < tol);
    CHECK(max_abs_diff(lg2, ref2_last) < tol);

    // Probe KV isolation:
    // 1. Probe KV is empty after probe_prompt
    CHECK(llama_memory_seq_pos_max(llama_get_memory(probe_ctx.get()), 0) == -1);
    // 2. Direct decode on probe_ctx is rejected fail-closed
    CHECK(decode_tokens_single_seq(probe_ctx.get(), { 1, 2 }, 0, 0, false) < 0);
    // 3. Probe serialized state CANNOT restore into ANY production context (plan 0, 1, or 2)
    {
        const size_t sz_probe = llama_state_seq_get_size(probe_ctx.get(), 0);
        CHECK(sz_probe > 0u);
        std::vector<uint8_t> buf_probe(sz_probe);
        CHECK(llama_state_seq_get_data(probe_ctx.get(), buf_probe.data(), buf_probe.size(), 0) == sz_probe);
        CHECK(llama_state_seq_set_data(ctx_p0.get(), buf_probe.data(), buf_probe.size(), 0) == 0u);
        CHECK(llama_state_seq_set_data(ctx_p1.get(), buf_probe.data(), buf_probe.size(), 0) == 0u);
        CHECK(llama_state_seq_set_data(ctx_p2.get(), buf_probe.data(), buf_probe.size(), 0) == 0u);
    }
    // 4. Production serialized state CANNOT restore into probe_ctx
    {
        const size_t sz_p0 = llama_state_seq_get_size(ctx_p0.get(), 0);
        CHECK(sz_p0 > 0u);
        std::vector<uint8_t> buf_p0(sz_p0);
        CHECK(llama_state_seq_get_data(ctx_p0.get(), buf_p0.data(), buf_p0.size(), 0) == sz_p0);
        CHECK(llama_state_seq_set_data(probe_ctx.get(), buf_p0.data(), buf_p0.size(), 0) == 0u);
    }
}

static void test_patch5_error_handling_and_nonfinite_refusal(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch5:" << tag << "] fail-closed error handling, invalid args/plans, nonfinite refusal + KV clear\n";
    ScopedTempDir tmp;

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_vocab            = 48;
    mcfg.n_layer            = 6;
    mcfg.n_embd             = 32;
    mcfg.n_head             = 4;
    mcfg.n_head_kv          = 2;
    mcfg.n_embd_head        = 8;
    mcfg.n_ff               = 48;
    mcfg.n_ff_exp           = 16;
    mcfg.n_expert           = 24;
    mcfg.n_expert_used      = 16;
    mcfg.n_expert_shared    = 1;
    mcfg.n_layer_dense_lead = 1;
    mcfg.adversarial_bias   = true;
    mcfg.seed               = 5801u;

    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    const std::string gguf_path = tmp.register_path("p5_err.gguf").string();
    write_synthetic_minicpm5_gguf(gguf_path, weights);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mode    = LLAMA_LOAD_MODE_NONE; // writable so we can inject NaN into output tensor

    // 1. Stock model rejects both plan and probe constructors
    {
        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", nullptr);
        ScopedEnvVar env_lfm2("LFM2_LOOP_ADAPTER", nullptr);
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);
        ModelPtr m_stock(llama_model_load_from_file(gguf_path.c_str(), mparams));
        CHECK(m_stock != nullptr);
        CHECK(!llama_model_kloop_v3_is_active(m_stock.get()));
        CHECK(!llama_model_kloop_v3_is_auto(m_stock.get()));
        const auto cp = make_test_ctx_params(64, 16, 16);
        CHECK(llama_init_from_model_with_loop_plan(m_stock.get(), cp, 0) == nullptr);
        CHECK(llama_init_from_model_for_loop_probe(m_stock.get(), cp) == nullptr);
    }

    // 2. Fixed Q=1 v3 bundle accepts plan 0, rejects plan 1 / -1 and probe constructor
    {
        WireBuilderConfig fixed_cfg = make_patch5_q3_auto_wcfg(mcfg, 0u, 0u, 0.0f, 0.0f);
        fixed_cfg.plans.resize(1);
        const auto fixed_bytes = build_seeded_v3_image(fixed_cfg, 5802u);
        const std::string fixed_path = tmp.write_exclusive_vec("p5_fixed_q1.kloop", fixed_bytes);
        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", fixed_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", "fixed");
        ModelPtr m_fixed(llama_model_load_from_file(gguf_path.c_str(), mparams));
        CHECK(m_fixed != nullptr);
        CHECK(llama_model_kloop_v3_is_active(m_fixed.get()));
        CHECK(!llama_model_kloop_v3_is_auto(m_fixed.get()));
        const auto cp = make_test_ctx_params(64, 16, 16);
        CtxPtr c0(llama_init_from_model_with_loop_plan(m_fixed.get(), cp, 0));
        CHECK(c0 != nullptr);
        CHECK(llama_init_from_model_with_loop_plan(m_fixed.get(), cp, 1) == nullptr);
        CHECK(llama_init_from_model_with_loop_plan(m_fixed.get(), cp, -1) == nullptr);
        CHECK(llama_init_from_model_for_loop_probe(m_fixed.get(), cp) == nullptr);
    }

    // 3. Auto Q=3 bundle error paths + nonfinite score refusal
    {
        const auto wcfg = make_patch5_q3_auto_wcfg(mcfg, 1u, 12u, 0.35f, 0.65f);
        const auto kloop_bytes = build_seeded_v3_image(wcfg, 5803u);
        const std::string kloop_path = tmp.write_exclusive_vec("p5_err_q3.kloop", kloop_bytes);
        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", "auto");
        ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);

        ModelPtr m_auto(llama_model_load_from_file(gguf_path.c_str(), mparams));
        CHECK(m_auto != nullptr);
        const auto cp = make_test_ctx_params(64, 16, 16);

        // Null / out-of-range / default-without-plan admission failures
        CHECK(llama_init_from_model_with_loop_plan(nullptr, cp, 0) == nullptr);
        CHECK(llama_init_from_model_with_loop_plan(m_auto.get(), cp, -1) == nullptr);
        CHECK(llama_init_from_model_with_loop_plan(m_auto.get(), cp, 3) == nullptr);
        CHECK(llama_init_from_model_for_loop_probe(nullptr, cp) == nullptr);
        CHECK(llama_init_from_model(m_auto.get(), cp) == nullptr);

        CtxPtr probe_ctx(llama_init_from_model_for_loop_probe(m_auto.get(), cp));
        CtxPtr prod_ctx(llama_init_from_model_with_loop_plan(m_auto.get(), cp, 0));
        CHECK(probe_ctx != nullptr && prod_ctx != nullptr);

        const llama_token toks[4] = { 1, 2, 3, 4 };
        float score = 0.0f;
        int32_t plan = -1;

        // Invalid probe_prompt arguments
        CHECK(llama_minicpm5_probe_prompt(nullptr,         toks,     4, &score, &plan) < 0);
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), nullptr,  4, &score, &plan) < 0);
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), toks,     0, &score, &plan) < 0);
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), toks,    -3, &score, &plan) < 0);
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), toks,     4, nullptr, &plan) < 0);
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), toks,     4, &score, nullptr) < 0);
        CHECK(llama_minicpm5_probe_prompt(prod_ctx.get(),  toks,     4, &score, &plan) < 0);

        // Out-of-range token IDs
        const llama_token bad_tok_neg[2] = { -1, 2 };
        const llama_token bad_tok_hi[2]  = { 1, static_cast<llama_token>(mcfg.n_vocab) };
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), bad_tok_neg, 2, &score, &plan) < 0);
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), bad_tok_hi,  2, &score, &plan) < 0);

        // TLS T=1 bypass MUST be rejected on both U=1 and U>=2 (RAII guard restores prior TLS value)
        {
            struct ScopedPasses {
                explicit ScopedPasses(int32_t v) { llama_minicpm5_set_active_passes(v); }
                ~ScopedPasses() { llama_minicpm5_set_active_passes(0); }
            } guard(1);
            CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), toks, 1, &score, &plan) < 0);
            CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), toks, 4, &score, &plan) < 0);
        }

        // Nonfinite score refusal + scratch probe KV cleared on error path
        ggml_tensor * out_t = m_auto->output;
        CHECK(out_t != nullptr);
        std::vector<float> orig_out(static_cast<size_t>(ggml_nelements(out_t)), 0.0f);
        ggml_backend_tensor_get(out_t, orig_out.data(), 0, orig_out.size() * sizeof(float));

        std::vector<float> nan_out = orig_out;
        nan_out[0] = std::numeric_limits<float>::quiet_NaN();
        ggml_backend_tensor_set(out_t, nan_out.data(), 0, nan_out.size() * sizeof(float));

        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), toks, 4, &score, &plan) < 0);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(probe_ctx.get()), 0) == -1);

        // Restore finite weights -> subsequent probe succeeds cleanly!
        ggml_backend_tensor_set(out_t, orig_out.data(), 0, orig_out.size() * sizeof(float));
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), toks, 4, &score, &plan) == 0);
        CHECK(std::isfinite(score));
        CHECK(plan >= 0 && plan <= 2);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(probe_ctx.get()), 0) == -1);
    }
}

static void test_patch5_audit_pass1_regressions(int32_t n_gpu_layers, const std::string & tag) {
    std::cout << "  [Patch5:" << tag << "] audit Pass #1 regressions (padded/unpadded, immutable probe, MINICPM5_LOOP_PLAN_IDX)\n";
    ScopedTempDir tmp;

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_vocab            = 48;
    mcfg.n_layer            = 6;
    mcfg.n_embd             = 32;
    mcfg.n_head             = 4;
    mcfg.n_head_kv          = 2;
    mcfg.n_embd_head        = 8;
    mcfg.n_ff               = 48;
    mcfg.n_ff_exp           = 16;
    mcfg.n_expert           = 24;
    mcfg.n_expert_used      = 16;
    mcfg.n_expert_shared    = 1;
    mcfg.n_layer_dense_lead = 1;
    mcfg.adversarial_bias   = true;
    mcfg.seed               = 5901u;

    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    const std::string gguf_path = tmp.register_path("p5_audit.gguf").string();
    write_synthetic_minicpm5_gguf(gguf_path, weights);

    const uint32_t probe_cap = 16u;
    const auto wcfg = make_patch5_q3_auto_wcfg(mcfg, 1u, probe_cap, 0.35f, 0.65f);
    const auto kloop_bytes = build_seeded_v3_image(wcfg, 5902u);
    const std::string kloop_path = tmp.write_exclusive_vec("p5_audit_q3.kloop", kloop_bytes);

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    // 1. P1-5 & P1-6: Default llama_context_default_params() (F16 KV + FA_AUTO) on probe context:
    //    - llama_minicpm5_probe_prompt matches padded canonical shape bit-for-bit
    //    - padded vs unpadded agree tightly without F16 KV / FA / f16acc drift
    //    - mutators (set_causal_attn(false), set_embeddings(true), set_embeddings_nextn, set_sampler) are refused
    {
        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", "auto");
        ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);

        ModelPtr m_auto(llama_model_load_from_file(gguf_path.c_str(), mparams));
        CHECK(m_auto != nullptr);
        CHECK(llama_model_kloop_v3_is_auto(m_auto.get()));

        // Intentionally use llama_context_default_params() (F16 KV + FA_AUTO) to catch any probe precision drift!
        auto probe_cp = llama_context_default_params();
        probe_cp.n_ctx     = 64;
        probe_cp.n_batch   = probe_cap;
        probe_cp.n_ubatch  = probe_cap;
        probe_cp.n_seq_max = 1;
        probe_cp.n_threads = 2;
        probe_cp.n_threads_batch = 2;

        CtxPtr probe_ctx(llama_init_from_model_for_loop_probe(m_auto.get(), probe_cp));
        CHECK(probe_ctx != nullptr);

        const std::vector<llama_token> repro_prompt = { 1, 5, 7, 9 };
        float d_default = -1.0f, d_pad = -1.0f, d_unpad = -1.0f;
        int32_t p_default = -1, p_pad = -1, p_unpad = -1;
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), repro_prompt.data(), 4, &d_default, &p_default) == 0);
        CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), repro_prompt.data(), 4, true,  &d_pad,   &p_pad)   == 0);
        CHECK(llama_minicpm5_probe_prompt_ex(probe_ctx.get(), repro_prompt.data(), 4, false, &d_unpad, &p_unpad) == 0);

        // Default C API and server padded mode execute the exact same canonical shape -> bit-identical!
        CHECK(d_default == d_pad);
        CHECK(p_default == p_pad);
        // Padded vs unpadded agree tightly (CPU pure FP32 < 1e-5; Vulkan mul_mat_vec vs FP16-staged mul_mm < 5e-4)
        const float tol_pu = (n_gpu_layers > 0) ? 5e-4f : 1e-5f;
        const float diff_pu = std::fabs(d_pad - d_unpad);
        CHECK(diff_pu < tol_pu);
        CHECK(p_pad == p_unpad);

        // P1-5 Pass #2 regression: caller n_ubatch = 2 (< probe_cap - 1) vs n_ubatch = 512 (> probe_cap - 1)
        // MUST both normalize to canonical probe window (probe_cap - 1) and yield 0.0 ULP bit-exact score & plan!
        {
            auto cp_small = llama_context_default_params();
            cp_small.n_ctx           = 64;
            cp_small.n_batch         = 2;
            cp_small.n_ubatch        = 2;
            cp_small.n_seq_max       = 1;
            cp_small.n_threads       = 2;
            cp_small.n_threads_batch = 2;

            auto cp_large = cp_small;
            cp_large.n_batch  = 512;
            cp_large.n_ubatch = 512;

            CtxPtr probe_small(llama_init_from_model_for_loop_probe(m_auto.get(), cp_small));
            CtxPtr probe_large(llama_init_from_model_for_loop_probe(m_auto.get(), cp_large));
            CHECK(probe_small != nullptr && probe_large != nullptr);
            CHECK(llama_n_batch(probe_small.get())  == probe_cap - 1u);
            CHECK(llama_n_ubatch(probe_small.get()) == probe_cap - 1u);
            CHECK(llama_n_batch(probe_large.get())  == probe_cap - 1u);
            CHECK(llama_n_ubatch(probe_large.get()) == probe_cap - 1u);

            float d_small = -1.0f, d_large = -1.0f;
            int32_t p_small = -1, p_large = -1;
            CHECK(llama_minicpm5_probe_prompt(probe_small.get(), repro_prompt.data(), 4, &d_small, &p_small) == 0);
            CHECK(llama_minicpm5_probe_prompt(probe_large.get(), repro_prompt.data(), 4, &d_large, &p_large) == 0);
            CHECK(d_small == d_large);
            CHECK(d_small == d_pad);
            CHECK(p_small == p_large);
            CHECK(p_small == p_pad);

            // Too-small n_ctx (< probe_cap - 1) fails closed at probe context creation
            auto cp_tiny_ctx = cp_small;
            cp_tiny_ctx.n_ctx = 4;
            CHECK(llama_init_from_model_for_loop_probe(m_auto.get(), cp_tiny_ctx) == nullptr);

            // Pass #3 P1 regression: quantized production KV flags (-fa on -ctv q8_0) must normalize
            // to FP32 + FA disabled BEFORE V-cache validation, succeeding and matching baseline bit-for-bit.
            auto cp_q8v = cp_small;
            cp_q8v.type_k          = GGML_TYPE_Q8_0;
            cp_q8v.type_v          = GGML_TYPE_Q8_0;
            cp_q8v.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            CtxPtr probe_q8v(llama_init_from_model_for_loop_probe(m_auto.get(), cp_q8v));
            CHECK(probe_q8v != nullptr);
            float d_q8v = -1.0f;
            int32_t p_q8v = -1;
            CHECK(llama_minicpm5_probe_prompt(probe_q8v.get(), repro_prompt.data(), 4, &d_q8v, &p_q8v) == 0);
            CHECK(d_q8v == d_pad);
            CHECK(p_q8v == p_pad);
        }

        // P1-6: Attempt to mutate causal_attn=false, embeddings=true, embeddings_nextn=true, backend sampler
        llama_set_causal_attn(probe_ctx.get(), false);
        CHECK(llama_get_causal_attn(probe_ctx.get()) == true);

        llama_set_embeddings(probe_ctx.get(), true);
        llama_set_embeddings_nextn(probe_ctx.get(), true, false);

        auto sparams = llama_sampler_chain_default_params();
        llama_sampler * chain = llama_sampler_chain_init(sparams);
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        CHECK(!llama_set_sampler(probe_ctx.get(), 0, chain));
        llama_sampler_free(chain);

        // Probe must STILL succeed without aborting and return the EXACT same score and plan!
        float d_after = -1.0f;
        int32_t p_after = -1;
        CHECK(llama_minicpm5_probe_prompt(probe_ctx.get(), repro_prompt.data(), 4, &d_after, &p_after) == 0);
        CHECK(d_after == d_default);
        CHECK(p_after == p_default);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(probe_ctx.get()), 0) == -1);
    }

    // 2. P1-7: MINICPM5_LOOP_PLAN_IDX pins plan consistently across is_auto() and llama_init_from_model()
    {
        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);
        ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", "0");

        ModelPtr m_pin(llama_model_load_from_file(gguf_path.c_str(), mparams));
        CHECK(m_pin != nullptr);
        CHECK(llama_model_kloop_v3_is_active(m_pin.get()));
        CHECK(!llama_model_kloop_v3_is_auto(m_pin.get()));

        const auto cp = make_test_ctx_params(64, 16, 16);
        CtxPtr c_pin(llama_init_from_model(m_pin.get(), cp));
        CHECK(c_pin != nullptr);
        CHECK(llama_context_kloop_v3_plan_index(c_pin.get()) == 0);
    }

    // Post-load MINICPM5_LOOP_PLAN_IDX env pin also turns is_auto() false
    {
        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", "auto");
        ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", nullptr);

        ModelPtr m_auto(llama_model_load_from_file(gguf_path.c_str(), mparams));
        CHECK(m_auto != nullptr);
        CHECK(llama_model_kloop_v3_is_auto(m_auto.get()));
        {
            ScopedEnvVar env_pidx_live("MINICPM5_LOOP_PLAN_IDX", "2");
            CHECK(!llama_model_kloop_v3_is_auto(m_auto.get()));
        }
        CHECK(llama_model_kloop_v3_is_auto(m_auto.get()));
    }

    // Invalid out-of-range MINICPM5_LOOP_PLAN_IDX fails closed at model load
    {
        ScopedEnvVar env_adapter("MINICPM5_LOOP_ADAPTER", kloop_path.c_str());
        ScopedEnvVar env_spec("MINICPM5_LOOP_PASS_SPEC", nullptr);
        ScopedEnvVar env_pidx("MINICPM5_LOOP_PLAN_IDX", "99");

        ModelPtr m_bad(llama_model_load_from_file(gguf_path.c_str(), mparams));
        CHECK(m_bad == nullptr);
    }
}

static int run_dump_server_fixtures_cli(int argc, char ** argv) {
    if (argc < 3) {
        std::cerr << "usage: test-minicpm5-compounding-loop --dump-server-fixtures <out_dir>\n";
        return 2;
    }
    const std::filesystem::path out_dir(argv[2]);
    std::filesystem::create_directories(out_dir);

    auto write_bin = [&](const std::string & name, const std::vector<uint8_t> & bytes) {
        std::ofstream ofs(out_dir / name, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };

    SyntheticMiniCPM5Config mcfg;
    mcfg.n_vocab            = 48;
    mcfg.n_layer            = 6;
    mcfg.n_embd             = 32;
    mcfg.n_head             = 4;
    mcfg.n_head_kv          = 2;
    mcfg.n_embd_head        = 8;
    mcfg.n_ff               = 48;
    mcfg.n_ff_exp           = 16;
    mcfg.n_expert           = 24;
    mcfg.n_expert_used      = 16;
    mcfg.n_expert_shared    = 1;
    mcfg.n_layer_dense_lead = 1;
    mcfg.adversarial_bias   = true;
    mcfg.seed               = 6101u;

    const auto weights = make_synthetic_minicpm5_weights(mcfg);
    write_synthetic_minicpm5_gguf((out_dir / "mcpm5.gguf").string(), weights);

    const auto wcfg_auto = make_patch5_q3_auto_wcfg(mcfg, 1u, 16u, 0.35f, 0.65f);
    write_bin("v3_auto.kloop", build_seeded_v3_image(wcfg_auto, 6102u));

    const auto wcfg_auto_hard = make_patch5_q3_auto_wcfg(mcfg, 1u, 16u, 0.05f, 0.10f);
    write_bin("v3_auto_hard.kloop", build_seeded_v3_image(wcfg_auto_hard, 6103u));

    const auto wcfg_auto_easy = make_patch5_q3_auto_wcfg(mcfg, 1u, 16u, 0.98f, 0.99f);
    write_bin("v3_auto_easy.kloop", build_seeded_v3_image(wcfg_auto_easy, 6104u));

    // Q=1 fixed v3 bundle
    WireBuilderConfig wcfg_fixed = make_patch5_q3_auto_wcfg(mcfg, 0u, 0u, 0.0f, 0.0f);
    wcfg_fixed.plans.resize(1);
    write_bin("v3_fixed.kloop", build_seeded_v3_image(wcfg_fixed, 6105u));

    // Legacy v2 bundle
    write_bin("v2.kloop", build_seeded_v2_image(mcfg.n_embd, 1u, 4u, 6u, 3u, mcfg.n_expert, 6106u));

    // 32-dim head fixture for quantized KV cache (-fa on -ctv q8_0) server tests
    SyntheticMiniCPM5Config mcfg_h32 = mcfg;
    mcfg_h32.n_embd      = 64;
    mcfg_h32.n_head      = 2;
    mcfg_h32.n_head_kv   = 2;
    mcfg_h32.n_embd_head = 32;
    mcfg_h32.seed        = 6107u;
    const auto weights_h32 = make_synthetic_minicpm5_weights(mcfg_h32);
    write_synthetic_minicpm5_gguf((out_dir / "mcpm5_h32.gguf").string(), weights_h32);
    const auto wcfg_h32 = make_patch5_q3_auto_wcfg(mcfg_h32, 1u, 16u, 0.35f, 0.65f);
    write_bin("v3_auto_h32.kloop", build_seeded_v3_image(wcfg_h32, 6108u));

    std::cout << "Wrote server fixtures to " << out_dir.string() << "\n";
    return 0;
}
#endif

void test_sparse_mmid_recurrent_copy_callback() {
    ggml_backend_t cpu_be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu_be = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu_be = ggml_backend_dev_init(dev, nullptr);
            if (gpu_be != nullptr) {
                break;
            }
        }
    }
    if (cpu_be == nullptr || gpu_be == nullptr) {
        if (gpu_be != nullptr) ggml_backend_free(gpu_be);
        if (cpu_be != nullptr) ggml_backend_free(cpu_be);
        return;
    }

    constexpr int64_t n_embd   = 16;
    constexpr int64_t n_expert = 4;
    constexpr int64_t n_used   = 2;
    constexpr int64_t n_tok    = 40;

    ggml_init_params wp = { ggml_tensor_overhead() * 16 + 1024 * 64, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, n_embd, n_embd, n_expert);
    ggml_set_name(w, "blk.0.ffn_gate_exps.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_get_default_buffer_type(cpu_be));
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> wh(static_cast<size_t>(n_embd * n_embd * n_expert), 0.0f);
    for (int64_t e = 0; e < n_expert; ++e) {
        for (int64_t r = 0; r < n_embd; ++r) {
            for (int64_t c = 0; c < n_embd; ++c) {
                wh[static_cast<size_t>((e * n_embd + r) * n_embd + c)] = (r == c) ? static_cast<float>(e + 1) : 0.0f;
            }
        }
    }
    ggml_backend_tensor_set(w, wh.data(), 0, wh.size() * sizeof(float));

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + 1024 * 64, nullptr, true };
    ggml_context * ictx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, 1, n_tok);
    ggml_tensor * ids0 = ggml_new_tensor_2d(ictx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * ids1 = ggml_new_tensor_2d(ictx, GGML_TYPE_I32, n_used, n_tok);
    ggml_set_input(x);
    ggml_set_input(ids0);
    ggml_set_input(ids1);
    ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors_from_buft(ictx, ggml_backend_get_default_buffer_type(cpu_be));

    std::vector<float> xh(static_cast<size_t>(n_embd * n_tok), 1.0f);
    std::vector<int32_t> i0h(static_cast<size_t>(n_used * n_tok));
    std::vector<int32_t> i1h(static_cast<size_t>(n_used * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        i0h[static_cast<size_t>(t * n_used + 0)] = 0;
        i0h[static_cast<size_t>(t * n_used + 1)] = 1;
        i1h[static_cast<size_t>(t * n_used + 0)] = 2;
        i1h[static_cast<size_t>(t * n_used + 1)] = 3;
    }
    ggml_backend_tensor_set(x, xh.data(), 0, xh.size() * sizeof(float));
    ggml_backend_tensor_set(ids0, i0h.data(), 0, i0h.size() * sizeof(int32_t));
    ggml_backend_tensor_set(ids1, i1h.data(), 0, i1h.size() * sizeof(int32_t));

    ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);

    // Split 0 (GPU): pass 0 uses experts {0, 1}. Split 1 (CPU): forces a backend boundary.
    // Split 2 (GPU): pass 1 uses experts {2, 3} on the same host weight tensor.
    ggml_tensor * y0 = ggml_mul_mat_id(gctx, w, x, ids0);
    ggml_tensor * y0_cpu = ggml_scale(gctx, y0, 1.0f);
    ggml_tensor * y1 = ggml_mul_mat_id(gctx, w, x, ids1);
    ggml_tensor * out = ggml_add(gctx, y0_cpu, y1);
    ggml_build_forward_expand(gf, out);

    struct CopyState {
        int calls = 0;
        std::vector<int32_t> seen_ids;
        std::vector<float> nan_fill;
    } cs;
    cs.nan_fill.assign(static_cast<size_t>(n_embd * n_embd * n_expert), std::numeric_limits<float>::quiet_NaN());

    auto copy_cb = [](ggml_backend_t be, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * ud) -> bool {
        auto * st = static_cast<CopyState *>(ud);
        if (ggml_graph_n_nodes(graph) == 0) {
            return false;
        }
        const ggml_tensor * n0 = ggml_graph_node(graph, 0);
        if (n0->op != GGML_OP_MUL_MAT_ID || n0->src[0] != dst) {
            return false;
        }
        if (st->calls == 0) {
            ggml_backend_tensor_set(dst, st->nan_fill.data(), 0, st->nan_fill.size() * sizeof(float));
        }
        const ggml_tensor * ids = n0->src[2];
        std::vector<int32_t> buf(static_cast<size_t>(ggml_nbytes(ids) / sizeof(int32_t)));
        ggml_backend_tensor_get_async(be, ids, buf.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(be);
        const size_t esz = src->nb[2];
        for (int32_t e = 0; e < n_expert; ++e) {
            bool need = false;
            for (int32_t v : buf) {
                if (v == e) {
                    need = true;
                    break;
                }
            }
            if (need) {
                ggml_backend_tensor_set_async(be, dst, static_cast<const uint8_t *>(src->data) + e * esz, e * esz, esz);
                st->seen_ids.push_back(e);
            }
        }
        ++st->calls;
        return true;
    };

    ggml_backend_t backends[2] = { gpu_be, cpu_be };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
    ggml_backend_sched_set_copy_callback(sched, copy_cb, &cs);
    ggml_backend_sched_set_tensor_backend(sched, y0, gpu_be);
    ggml_backend_sched_set_tensor_backend(sched, y0_cpu, cpu_be);
    ggml_backend_sched_set_tensor_backend(sched, y1, gpu_be);
    ggml_backend_sched_set_tensor_backend(sched, out, cpu_be);

    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    CHECK(cs.calls >= 2);

    std::vector<float> y1_host(static_cast<size_t>(ggml_nelements(y1)));
    ggml_backend_tensor_get(y1, y1_host.data(), 0, y1_host.size() * sizeof(float));
    bool finite_ok = true;
    bool parity_ok = true;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            const float expected = static_cast<float>(u == 0 ? 3 : 4);
            for (int64_t c = 0; c < n_embd; ++c) {
                const float v = y1_host[static_cast<size_t>((t * n_used + u) * n_embd + c)];
                if (!std::isfinite(v)) finite_ok = false;
                if (std::fabs(v - expected) > 1e-4f) parity_ok = false;
            }
        }
    }
    CHECK(finite_ok);
    CHECK(parity_ok);

    ggml_backend_sched_free(sched);
    ggml_free(gctx);
    ggml_backend_buffer_free(ibuf);
    ggml_free(ictx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(gpu_be);
    ggml_backend_free(cpu_be);
}

} // namespace

int main(int argc, char ** argv) {
#ifdef SANDRUNE_TEST_INTERNAL_GRAPH
    if (argc >= 2 && std::strcmp(argv[1], "--parity-eval") == 0) {
        return run_parity_eval_cli(argc, argv);
    }
    if (argc >= 2 && std::strcmp(argv[1], "--dump-server-fixtures") == 0) {
        return run_dump_server_fixtures_cli(argc, argv);
    }
#else
    (void) argc;
    (void) argv;
#endif

    test_golden_wire_vector();
    test_canonical_3plan_expert_iso_and_exact_sizes();
    test_canonical_layer_iso_strided_and_bridge();
    test_canonical_wavefront_overlap();
    test_interleaved_visit_gap_and_expert_partitioned_soft();
    test_corruption_truncation_and_trailing_bytes();
    test_semantic_rejections_with_valid_checksums();
    test_model_compat_pass_spec_and_env_conflicts();
    test_legacy_format_boundary();
    test_p1_1_truncated_adapter_probe_fail_closed();
    test_p1_2_kv_override_rejection();
    test_p2_3_slot_lookup_internal_stride();
    test_p2_4_noncanonical_headless_halt_threshold();
    test_p2_5_shared_sha256_parity();
    test_p2_6_scoped_temp_exclusive_and_cleanup();
    test_p1_2_pre_arch_selection_guard();

    auto backends = open_test_backends();
    test_patch3_stable_topk_and_checked_finite(backends);
    test_patch3_p0_1_hard_exclusion_and_iso_coverage(backends);
    test_patch3_scheduler_and_vk_graph_optimize_status(backends);
    test_patch3_pass2_audit_regressions(backends);
    test_sparse_mmid_recurrent_copy_callback();
#ifdef SANDRUNE_TEST_INTERNAL_GRAPH
    test_patch3_variable_k_build_moe_ffn(backends);
    const bool has_gpu_backend = std::any_of(backends.begin(), backends.end(), [](const BackendFixture & bf) {
        return bf.name.rfind("Vulkan", 0) == 0;
    });
    close_test_backends(backends);

    llama_backend_init();
    test_patch4_expert_iso_q3_hard_coverage_and_parity(0, "CPU");
    test_patch4_wavefront_bridge_and_all_modes(0, "CPU");
    test_patch4_virtual_kv_isolation_lifecycle_and_state_binding(0, "CPU");
    test_patch4_checked_finite_fail_closed_and_kv_rollback(0, "CPU");
    test_patch4_stock_and_legacy_v2_regression(0, "CPU");
    test_patch5_score_mode1_controller_and_reference(0, "CPU");
    test_patch5_score_mode2_halt_head(0, "CPU");
    test_patch5_mixed_tier_interleaving_and_probe_kv_isolation(0, "CPU");
    test_patch5_error_handling_and_nonfinite_refusal(0, "CPU");
    test_patch5_audit_pass1_regressions(0, "CPU");
    if (has_gpu_backend) {
        test_patch4_expert_iso_q3_hard_coverage_and_parity(999, "Vulkan");
        test_patch4_wavefront_bridge_and_all_modes(999, "Vulkan");
        test_patch4_virtual_kv_isolation_lifecycle_and_state_binding(999, "Vulkan");
        test_patch4_checked_finite_fail_closed_and_kv_rollback(999, "Vulkan");
        test_patch4_stock_and_legacy_v2_regression(999, "Vulkan");
        test_patch5_score_mode1_controller_and_reference(999, "Vulkan");
        test_patch5_score_mode2_halt_head(999, "Vulkan");
        test_patch5_mixed_tier_interleaving_and_probe_kv_isolation(999, "Vulkan");
        test_patch5_error_handling_and_nonfinite_refusal(999, "Vulkan");
        test_patch5_audit_pass1_regressions(999, "Vulkan");
    }
    llama_backend_free();
#else
    close_test_backends(backends);
#endif

    if (g_tests_failed != 0) {
        std::cerr << "FAILED: " << g_tests_failed << " / " << g_tests_run << " checks failed\n";
        return 1;
    }
    std::cout << "ALL PASS: " << g_tests_run << " checks passed\n";
    return 0;
}
