// Unit tests for SandRunes .kloop v3 (KLOP v3 + PSP3) binary parser,
// fail-closed validator, and virtual KV-slot compiler (Astra 6.3 Patch 2).

#include "minicpm5-kloop-v3.h"
#include "kyanite_sha256.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef SANDRUNE_TEST_INTERNAL_GRAPH
#include "llama-graph.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "models.h"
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
#include <numeric>
#include <random>
#include <set>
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
#endif

} // namespace

int main() {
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
#ifdef SANDRUNE_TEST_INTERNAL_GRAPH
    test_patch3_variable_k_build_moe_ffn(backends);
#endif
    close_test_backends(backends);

    if (g_tests_failed != 0) {
        std::cerr << "FAILED: " << g_tests_failed << " / " << g_tests_run << " checks failed\n";
        return 1;
    }
    std::cout << "ALL PASS: " << g_tests_run << " checks passed\n";
    return 0;
}
