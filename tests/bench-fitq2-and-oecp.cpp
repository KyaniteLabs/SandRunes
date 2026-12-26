// Controlled paired ABBA benchmark harness for Axis 3 (FITQ 2.0 native A8 GEMM
// vs matched-BPW ggml quant matmul) and Axis 4 (OECP-1.0 KV-state splice,
// native AF_UNIX UDS ABI, and LayerSplice llama_ls_kv_* 2D DMA + split parity).
//
// Modes:
//   --self-test
//   --mode fitq2 --weights-bin <bundle.bin> [--m 1] [--blocks 10] [--json <out>]
//   --mode oecp  --model <model.gguf> [--ctx-list 1024,4096,8192] [--blocks 10]
//                [--threads 4] [--n-gpu-layers 99] [--tmp-dir /tmp] [--json <out>]

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-fitq2.h"
#include "llama.h"
#include "oecp.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/socket.h>
#include <unistd.h>
#endif

static uint64_t now_ns() {
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t).count();
}

static std::string g_cleanup_temp_path;

[[noreturn]] static void die_msg(const char * msg) {
    if (!g_cleanup_temp_path.empty()) {
        std::remove(g_cleanup_temp_path.c_str());
        g_cleanup_temp_path.clear();
    }
    std::fprintf(stderr, "bench-fitq2-and-oecp ERROR: %s\n", msg);
    std::exit(2);
}

static int parse_int_strict(const char * s, const char * flag, int min_v, int max_v) {
    if (!s || !*s) {
        std::fprintf(stderr, "invalid empty integer for %s\n", flag);
        std::exit(2);
    }
    char * end = nullptr;
    errno = 0;
    long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < min_v || v > max_v) {
        std::fprintf(stderr, "invalid integer '%s' for %s (expected [%d, %d])\n", s, flag, min_v, max_v);
        std::exit(2);
    }
    return (int) v;
}

static void write_json_checked(const std::string & path, const std::string & body) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        die_msg("failed to open output JSON path for writing");
    }
    out.write(body.data(), (std::streamsize) body.size());
    out.flush();
    if (!out.good()) {
        die_msg("failed while writing output JSON");
    }
    out.close();
    if (out.fail()) {
        die_msg("failed to close output JSON");
    }
}

static void put_u32_le(uint8_t * p, uint32_t v) {
    p[0] = (uint8_t) (v & 0xFFu);
    p[1] = (uint8_t) ((v >> 8) & 0xFFu);
    p[2] = (uint8_t) ((v >> 16) & 0xFFu);
    p[3] = (uint8_t) ((v >> 24) & 0xFFu);
}

static void put_u64_le(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = (uint8_t) ((v >> (i * 8)) & 0xFFu);
    }
}

static uint32_t get_u32_le(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) |
           ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static uint64_t get_u64_le(const uint8_t * p) {
    return (uint64_t) get_u32_le(p) | ((uint64_t) get_u32_le(p + 4) << 32);
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back((char) c);
        } else if (c == '\b') {
            out += "\\b";
        } else if (c == '\f') {
            out += "\\f";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned int) c);
            out += buf;
        } else {
            out.push_back((char) c);
        }
    }
    return out;
}

static void print_f64_vec(std::ostringstream & os, const std::vector<double> & v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6f", v[i]);
        os << buf;
    }
    os << "]";
}

struct error_metrics {
    double rel_rmse = 0.0;
    double cosine = 0.0;
    double top1_agree = 0.0;
    double kl_nats = 0.0;
    bool finite = true;
};

static error_metrics compute_output_metrics(const float * y_got, const float * y_ref, int m, int n) {
    error_metrics em;
    if (!y_got || !y_ref || m <= 0 || n <= 0) {
        em.finite = false;
        return em;
    }
    double sse = 0.0;
    double ssr = 0.0;
    double dot = 0.0;
    double norm_g = 0.0;
    double norm_r = 0.0;
    int top1_ok = 0;
    double kl_sum = 0.0;
    for (int r = 0; r < m; ++r) {
        const float * g = y_got + (size_t) r * (size_t) n;
        const float * ref = y_ref + (size_t) r * (size_t) n;
        int ag = 0, ar = 0;
        float mg = g[0], mr = ref[0];
        for (int j = 0; j < n; ++j) {
            if (!std::isfinite(g[j]) || !std::isfinite(ref[j])) {
                em.finite = false;
                return em;
            }
            double d = (double) g[j] - (double) ref[j];
            sse += d * d;
            ssr += (double) ref[j] * (double) ref[j];
            dot += (double) g[j] * (double) ref[j];
            norm_g += (double) g[j] * (double) g[j];
            norm_r += (double) ref[j] * (double) ref[j];
            if (g[j] > mg) {
                mg = g[j];
                ag = j;
            }
            if (ref[j] > mr) {
                mr = ref[j];
                ar = j;
            }
        }
        if (ag == ar) {
            top1_ok++;
        }
        // Softmax KL(P_ref || P_got) across row outputs.
        double zg = 0.0, zr = 0.0;
        for (int j = 0; j < n; ++j) {
            zg += std::exp((double) g[j] - (double) mg);
            zr += std::exp((double) ref[j] - (double) mr);
        }
        double log_zg = (double) mg + std::log(zg);
        double log_zr = (double) mr + std::log(zr);
        for (int j = 0; j < n; ++j) {
            double pr = std::exp((double) ref[j] - log_zr);
            if (pr > 1e-18) {
                double log_pr = (double) ref[j] - log_zr;
                double log_pg = (double) g[j] - log_zg;
                kl_sum += pr * (log_pr - log_pg);
            }
        }
    }
    em.rel_rmse = (ssr > 0.0) ? std::sqrt(sse / ssr) : 0.0;
    em.cosine = (norm_g > 0.0 && norm_r > 0.0) ? (dot / (std::sqrt(norm_g) * std::sqrt(norm_r))) : 0.0;
    em.top1_agree = (double) top1_ok / (double) m;
    em.kl_nats = kl_sum / (double) m;
    return em;
}

static ggml_type match_ggml_type(const char * code_name) {
    // Unmatched-BPW Q4_K floor for sub-2bpw codes; matched-BPW K/0-quant for >=2bpw codes.
    if (std::strcmp(code_name, "fq0p5") == 0)  { return GGML_TYPE_Q4_K; }
    if (std::strcmp(code_name, "fq0p75") == 0) { return GGML_TYPE_Q4_K; }
    if (std::strcmp(code_name, "fq1") == 0)    { return GGML_TYPE_Q4_K; }
    if (std::strcmp(code_name, "fq1p25") == 0) { return GGML_TYPE_Q4_K; }
    if (std::strcmp(code_name, "fq1p5") == 0)  { return GGML_TYPE_Q4_K; }
    if (std::strcmp(code_name, "fq1p75") == 0) { return GGML_TYPE_Q4_K; }
    if (std::strcmp(code_name, "fq2") == 0)    { return GGML_TYPE_Q2_K; }
    if (std::strcmp(code_name, "fq2p25") == 0) { return GGML_TYPE_Q2_K; }
    if (std::strcmp(code_name, "fq2p5") == 0)  { return GGML_TYPE_Q2_K; }
    if (std::strcmp(code_name, "fq3") == 0)    { return GGML_TYPE_Q3_K; }
    if (std::strcmp(code_name, "fq3p5") == 0)  { return GGML_TYPE_Q3_K; }
    if (std::strcmp(code_name, "fq4") == 0)    { return GGML_TYPE_Q4_K; }
    if (std::strcmp(code_name, "fq4p5") == 0)  { return GGML_TYPE_Q4_0; }
    if (std::strcmp(code_name, "fq5") == 0)    { return GGML_TYPE_Q5_K; }
    if (std::strcmp(code_name, "fq6") == 0)    { return GGML_TYPE_Q6_K; }
    die_msg("unmapped FITQ2 code for ggml baseline");
}

static bool read_exact(std::ifstream & in, void * dst, size_t n) {
    if (n == 0) {
        return true;
    }
    in.read(static_cast<char *>(dst), (std::streamsize) n);
    return (bool) in;
}

static void run_fitq2_bundle_mode(
    const std::string & bundle_path,
    int n_threads,
    int warmup,
    int blocks,
    const std::string & json_path
) {
    std::ifstream in(bundle_path, std::ios::binary);
    if (!in) {
        die_msg("cannot open --weights-bin bundle");
    }
    char magic[8] = {};
    if (!read_exact(in, magic, 8) || std::memcmp(magic, "FQ2BENC1", 8) != 0) {
        die_msg("invalid FITQ2 bundle magic (expected FQ2BENC1)");
    }
    uint8_t hdr[4] = {};
    if (!read_exact(in, hdr, 4)) {
        die_msg("truncated bundle count");
    }
    uint32_t n_entries = get_u32_le(hdr);
    std::ostringstream os;
    os << "{\"mode\":\"fitq2\",\"n_threads_requested\":" << n_threads
       << ",\"n_threads_effective\":1"
       << ",\"warmup\":" << warmup << ",\"blocks\":" << blocks << ",\"entries\":[";

    if (n_entries > 4096u) {
        die_msg("bundle entry count exceeds limit (4096)");
    }
    for (uint32_t ei = 0; ei < n_entries; ++ei) {
        uint8_t meta[48] = {};
        if (!read_exact(in, meta, 48)) {
            die_msg("truncated entry header");
        }
        uint32_t name_len = get_u32_le(meta + 0);
        uint32_t code_len = get_u32_le(meta + 4);
        int32_t  m        = (int32_t) get_u32_le(meta + 8);
        int32_t  n        = (int32_t) get_u32_le(meta + 12);
        int32_t  k        = (int32_t) get_u32_le(meta + 16);
        int32_t  rot_in   = (int32_t) get_u32_le(meta + 20);
        int32_t  rot_out  = (int32_t) get_u32_le(meta + 24);
        int32_t  bsz      = (int32_t) get_u32_le(meta + 28);
        uint32_t unit_u32 = get_u32_le(meta + 32);
        uint32_t n_words  = get_u32_le(meta + 36);
        uint32_t n_sin    = get_u32_le(meta + 40);
        uint32_t n_sout   = get_u32_le(meta + 44);
        float unit = 0.0f;
        std::memcpy(&unit, &unit_u32, 4);

        if (name_len > 1024u || code_len == 0u || code_len > 64u) {
            die_msg("invalid entry name/code length in bundle");
        }
        if (m < 1 || m > 16384 || n < 16 || n > 65536 || k < 16 || k > 65536 || (n % 16) != 0 || (k % 16) != 0) {
            die_msg("invalid matrix shape in bundle");
        }
        if (rot_in < 1 || rot_out < 1 || bsz <= 0 || !std::isfinite(unit) || unit <= 0.0f) {
            die_msg("invalid rot/bsz/unit parameter in bundle");
        }

        std::string name(name_len, '\0');
        std::string code_name(code_len, '\0');
        if (!read_exact(in, name.data(), name_len) || !read_exact(in, code_name.data(), code_len)) {
            die_msg("truncated entry strings");
        }
        const ggml_fitq2_code * code = ggml_fitq2_code_by_name(code_name.c_str());
        if (!code) {
            die_msg("unknown FITQ2 code in bundle");
        }
        int rwords = ggml_fitq2_row_words(code, k);
        if (rwords <= 0 || (uint64_t) n_words != (uint64_t) rwords * (uint64_t) n) {
            die_msg("invalid FITQ2 stream word count in bundle");
        }
        const uint32_t max_sin = (uint32_t) ((k + 31) / 32);
        const uint32_t max_sout = (uint32_t) ((n + 31) / 32);
        if (n_sin > max_sin || n_sout > max_sout) {
            die_msg("invalid sign word count in bundle");
        }
        const uint64_t wk_elems = (uint64_t) n * (uint64_t) k;
        const uint64_t xk_elems = (uint64_t) m * (uint64_t) k;
        if (wk_elems > (1ULL << 28) || xk_elems > (1ULL << 28)) {
            die_msg("bundle tensor exceeds safety cap");
        }

        std::vector<uint32_t> streams(n_words);
        std::vector<float> s_row((size_t) n);
        std::vector<uint32_t> sign_in(n_sin);
        std::vector<uint32_t> sign_out(n_sout);
        std::vector<float> w_f32((size_t) n * (size_t) k);
        std::vector<float> x_f32((size_t) m * (size_t) k);

        if (!read_exact(in, streams.data(), streams.size() * 4u) ||
            !read_exact(in, s_row.data(), s_row.size() * 4u) ||
            !read_exact(in, sign_in.data(), sign_in.size() * 4u) ||
            !read_exact(in, sign_out.data(), sign_out.size() * 4u) ||
            !read_exact(in, w_f32.data(), w_f32.size() * 4u) ||
            !read_exact(in, x_f32.data(), x_f32.size() * 4u)) {
            die_msg("truncated entry arrays");
        }

        // Exact F32 reference Y = X * W^T.
        std::vector<float> y_ref((size_t) m * (size_t) n, 0.0f);
        for (int ti = 0; ti < m; ++ti) {
            for (int r = 0; r < n; ++r) {
                double acc = 0.0;
                const float * xr = x_f32.data() + (size_t) ti * (size_t) k;
                const float * wr = w_f32.data() + (size_t) r * (size_t) k;
                for (int j = 0; j < k; ++j) {
                    acc += (double) xr[j] * (double) wr[j];
                }
                y_ref[(size_t) ti * (size_t) n + (size_t) r] = (float) acc;
            }
        }

        // FITQ 2.0 native A8 matmul (single-thread kernel API; matched vs ggml 1-thread).
        std::vector<float> y_fitq((size_t) m * (size_t) n, 0.0f);
        const uint32_t * sin_p = sign_in.empty() ? nullptr : sign_in.data();
        const uint32_t * sout_p = sign_out.empty() ? nullptr : sign_out.data();

        // Unmatched-BPW Q4_K floor for sub-2bpw codes; matched-BPW K/0-quant for >=2bpw codes.
        ggml_type gtype = match_ggml_type(code_name.c_str());
        const int64_t blk = ggml_blck_size(gtype);
        if (blk <= 0 || (k % (int) blk) != 0) {
            die_msg("matrix k is not divisible by baseline ggml block size");
        }
        size_t g_bytes = ggml_row_size(gtype, k) * (size_t) n;
        std::vector<uint8_t> w_ggml(g_bytes);
        size_t q_written = ggml_quantize_chunk(gtype, w_f32.data(), w_ggml.data(), 0, n, k, nullptr);
        if (q_written != g_bytes) {
            die_msg("ggml_quantize_chunk size mismatch");
        }
        std::vector<float> y_ggml((size_t) m * (size_t) n, 0.0f);

        // Prepare reusable ggml graph once for clean interleaved ABBA timing.
        const size_t ctx_size = 64u * 1024u * 1024u + g_bytes + (size_t) m * (size_t) (k + n) * 8u;
        struct ggml_init_params gparams = { ctx_size, nullptr, true };
        struct ggml_context * gctx = ggml_init(gparams);
        if (!gctx) {
            die_msg("ggml_init failed");
        }
        struct ggml_tensor * tw = ggml_new_tensor_2d(gctx, gtype, k, n);
        struct ggml_tensor * tx = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, k, m);
        if (!tw || !tx) {
            die_msg("ggml_new_tensor_2d failed");
        }
        struct ggml_tensor * ty = ggml_mul_mat(gctx, tw, tx);
        struct ggml_cgraph * gf = ggml_new_graph(gctx);
        if (!ty || !gf) {
            die_msg("ggml_mul_mat or ggml_new_graph failed");
        }
        ggml_build_forward_expand(gf, ty);
        ggml_backend_t backend = ggml_backend_cpu_init();
        if (!backend) {
            die_msg("ggml_backend_cpu_init failed");
        }
        ggml_backend_cpu_set_n_threads(backend, 1);
        ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        if (!gbuf) {
            die_msg("ggml_backend_alloc_ctx_tensors failed");
        }
        ggml_backend_tensor_set(tw, w_ggml.data(), 0, g_bytes);
        ggml_backend_tensor_set(tx, x_f32.data(), 0, x_f32.size() * sizeof(float));

        auto run_ggml = [&]() -> double {
            uint64_t t0 = now_ns();
            enum ggml_status st = ggml_backend_graph_compute(backend, gf);
            uint64_t t1 = now_ns();
            if (st != GGML_STATUS_SUCCESS) {
                die_msg("ggml_backend_graph_compute failed");
            }
            return (double) (t1 - t0) / 1000.0;
        };
        auto run_fitq = [&]() -> double {
            uint64_t t0 = now_ns();
            int rc = ggml_fitq2_mul_mat_a8(code, streams.data(), s_row.data(), unit, sin_p, sout_p, rot_in, rot_out, bsz, x_f32.data(), m, n, k, y_fitq.data());
            uint64_t t1 = now_ns();
            if (rc != 0) {
                die_msg("ggml_fitq2_mul_mat_a8 failed");
            }
            return (double) (t1 - t0) / 1000.0;
        };

        for (int w = 0; w < warmup; ++w) {
            run_ggml();
            run_fitq();
        }
        std::vector<double> raw_a, raw_b;
        for (int b = 0; b < blocks; ++b) {
            raw_a.push_back(run_ggml());
            raw_b.push_back(run_fitq());
            raw_b.push_back(run_fitq());
            raw_a.push_back(run_ggml());
        }
        ggml_backend_tensor_get(ty, y_ggml.data(), 0, y_ggml.size() * sizeof(float));
        ggml_backend_buffer_free(gbuf);
        ggml_backend_free(backend);
        ggml_free(gctx);

        error_metrics em_fitq = compute_output_metrics(y_fitq.data(), y_ref.data(), m, n);
        error_metrics em_ggml = compute_output_metrics(y_ggml.data(), y_ref.data(), m, n);
        if (!em_fitq.finite || !em_ggml.finite) {
            die_msg("non-finite output detected in FITQ2 or ggml comparison");
        }
        size_t fitq_bytes = streams.size() * 4u + s_row.size() * 4u + (sign_in.size() + sign_out.size()) * 4u;
        double fitq_bpw = (double) fitq_bytes * 8.0 / ((double) n * (double) k);
        double ggml_bpw = (double) g_bytes * 8.0 / ((double) n * (double) k);

        if (ei > 0) {
            os << ",";
        }
        os << "{\"name\":\"" << json_escape(name)
           << "\",\"fitq_code\":\"" << json_escape(code_name)
           << "\",\"ggml_type\":\"" << json_escape(ggml_type_name(gtype))
           << "\",\"m\":" << m << ",\"n\":" << n << ",\"k\":" << k
           << ",\"rot_in\":" << rot_in << ",\"rot_out\":" << rot_out
           << ",\"fitq_bytes\":" << fitq_bytes << ",\"fitq_bpw\":" << fitq_bpw
           << ",\"ggml_bytes\":" << g_bytes << ",\"ggml_bpw\":" << ggml_bpw
           << ",\"fitq_rel_rmse\":" << em_fitq.rel_rmse
           << ",\"fitq_cosine\":" << em_fitq.cosine
           << ",\"fitq_top1_agree\":" << em_fitq.top1_agree
           << ",\"fitq_kl_nats\":" << em_fitq.kl_nats
           << ",\"ggml_rel_rmse\":" << em_ggml.rel_rmse
           << ",\"ggml_cosine\":" << em_ggml.cosine
           << ",\"ggml_top1_agree\":" << em_ggml.top1_agree
           << ",\"ggml_kl_nats\":" << em_ggml.kl_nats
           << ",\"raw_a_ggml_us\":";
        print_f64_vec(os, raw_a);
        os << ",\"raw_b_fitq2_us\":";
        print_f64_vec(os, raw_b);
        os << "}";
    }
    os << "]}\n";
    if (!json_path.empty()) {
        write_json_checked(json_path, os.str());
    } else {
        std::cout << os.str();
    }
}

#ifndef _WIN32
static bool read_exact_fd(int fd, uint8_t * dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, dst + got, n - got);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            return false;
        }
        got += (size_t) r;
    }
    return true;
}

static bool write_exact_fd(int fd, const uint8_t * src, size_t n) {
    size_t put = 0;
    while (put < n) {
        ssize_t w = ::write(fd, src + put, n - put);
        if (w < 0 && errno == EINTR) {
            continue;
        }
        if (w <= 0) {
            return false;
        }
        put += (size_t) w;
    }
    return true;
}

static bool uds_rpc(
    int fd,
    uint16_t opcode,
    uint64_t req_id,
    uint32_t flags,
    const std::vector<uint8_t> & body,
    oecp_uds_frame_header_t * out_hdr,
    std::vector<uint8_t> & out_body
) {
    oecp_uds_frame_header_t hdr = {
        OECP_WIRE_MAGIC, OECP_ABI_VERSION, opcode, req_id, flags, (uint32_t) body.size()
    };
    uint8_t raw[OECP_UDS_HEADER_SIZE];
    if (oecp_uds_header_encode(&hdr, raw) != OECP_OK) {
        return false;
    }
    if (!write_exact_fd(fd, raw, sizeof(raw)) || (!body.empty() && !write_exact_fd(fd, body.data(), body.size()))) {
        return false;
    }
    uint8_t rraw[OECP_UDS_HEADER_SIZE];
    if (!read_exact_fd(fd, rraw, sizeof(rraw))) {
        return false;
    }
    if (oecp_uds_header_decode(rraw, OECP_UDS_MAX_PAYLOAD, out_hdr) != OECP_OK) {
        return false;
    }
    out_body.resize(out_hdr->payload_len);
    if (out_hdr->payload_len > 0 && !read_exact_fd(fd, out_body.data(), out_hdr->payload_len)) {
        return false;
    }
    return true;
}
#endif

static bool compute_max_abs_diff_finite(const float * got, const float * ref, int n, double * out_max) {
    if (!got || !ref || !out_max || n <= 0) {
        return false;
    }
    double max_d = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            return false;
        }
        double d = std::fabs((double) got[i] - (double) ref[i]);
        if (d > max_d) {
            max_d = d;
        }
    }
    *out_max = max_d;
    return true;
}

static double max_abs_diff_checked(const float * got, const float * ref, int n) {
    double max_d = 0.0;
    if (!compute_max_abs_diff_finite(got, ref, n, &max_d)) {
        die_msg("non-finite logit in OECP parity check");
    }
    return max_d;
}

static int argmax_f32(const float * v, int n) {
    if (!v || n <= 0 || !std::isfinite(v[0])) {
        die_msg("non-finite or empty logits in argmax_f32");
    }
    int best = 0;
    float best_v = v[0];
    for (int i = 1; i < n; ++i) {
        if (!std::isfinite(v[i])) {
            die_msg("non-finite logit in argmax_f32");
        }
        if (v[i] > best_v) {
            best_v = v[i];
            best = i;
        }
    }
    return best;
}

template <typename FnA, typename FnB, typename FnCap>
static void run_abba_capture_last_b(
    int blocks,
    FnA && run_a,
    FnB && run_b,
    FnCap && capture_last_b,
    std::vector<double> & raw_a,
    std::vector<double> & raw_b
) {
    for (int b = 0; b < blocks; ++b) {
        raw_a.push_back(run_a());
        raw_b.push_back(run_b());
        raw_b.push_back(run_b());
        if (b + 1 == blocks) {
            // Capture arm B state immediately after run_b(), before trailing run_a().
            capture_last_b();
        }
        raw_a.push_back(run_a());
    }
}

static void run_oecp_mode(
    const std::string & model_path,
    const std::vector<int> & ctx_list,
    int n_threads,
    int ngl,
    int warmup,
    int blocks,
    const std::string & tmp_dir,
    const std::string & json_path
) {
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        die_msg("llama_model_load_from_file failed");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!vocab) {
        llama_model_free(model);
        die_msg("llama_model_get_vocab returned null");
    }
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        llama_model_free(model);
        die_msg("invalid n_vocab <= 0");
    }
    int max_ctx = 2048;
    for (int c : ctx_list) {
        if (c + 64 > max_ctx) {
            max_ctx = c + 64;
        }
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) max_ctx;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        die_msg("llama_init_from_model failed");
    }
    llama_memory_t mem = llama_get_memory(ctx);

    auto decode_seq = [&](const std::vector<llama_token> & toks, int pos0) {
        const int n_batch = 512;
        for (int off = 0; off < (int) toks.size(); off += n_batch) {
            int chunk = std::min(n_batch, (int) toks.size() - off);
            llama_batch batch = llama_batch_init(chunk, 0, 1);
            batch.n_tokens = chunk;
            for (int i = 0; i < chunk; ++i) {
                batch.token[i] = toks[(size_t) (off + i)];
                batch.pos[i] = pos0 + off + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (off + i == (int) toks.size() - 1) ? 1 : 0;
            }
            int rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (rc != 0) {
                die_msg("llama_decode failed");
            }
        }
    };

    std::ostringstream os;
    os << "{\"mode\":\"oecp\",\"model\":\"" << json_escape(model_path)
       << "\",\"n_vocab\":" << n_vocab
       << ",\"n_threads\":" << n_threads
       << ",\"n_gpu_layers\":" << ngl
       << ",\"ls_arch_split_support\":" << llama_ls_arch_split_support(ctx)
       << ",\"kv_splice\":[";

    const llama_token bos = llama_vocab_bos(vocab);
    for (size_t ci = 0; ci < ctx_list.size(); ++ci) {
        int L = ctx_list[ci];
        std::vector<llama_token> prompt((size_t) L);
        prompt[0] = (bos >= 0 && bos < n_vocab) ? bos : 1;
        const int lo = std::min(std::max(0, n_vocab - 1), 2);
        const uint32_t span = (uint32_t) std::max(1, n_vocab - lo);
        for (int i = 1; i < L; ++i) {
            // Avoid special/EOS tokens while staying safe for any n_vocab >= 1.
            prompt[(size_t) i] = (llama_token) (lo + (((uint32_t) i * 2654435761u) % span));
        }
        std::vector<llama_token> cont = { (llama_token) (lo + (123u % span)) };

        // Baseline cold prefill + snapshot state once.
        llama_memory_clear(mem, true);
        decode_seq(prompt, 0);
        llama_synchronize(ctx);
        size_t state_sz = llama_state_seq_get_size(ctx, 0);
        std::vector<uint8_t> state_buf(state_sz);
        size_t got_sz = llama_state_seq_get_data(ctx, state_buf.data(), state_sz, 0);
        if (got_sz == 0) {
            die_msg("llama_state_seq_get_data returned 0");
        }
        state_buf.resize(got_sz);
        std::string state_file = tmp_dir + "/oecp_state_" + std::to_string(L) + "_XXXXXX";
#ifndef _WIN32
        int sfd = ::mkstemp(state_file.data());
        if (sfd < 0) {
            die_msg("mkstemp failed for OECP state file");
        }
        ::close(sfd);
#endif
        g_cleanup_temp_path = state_file;
        size_t saved_n = llama_state_seq_save_file(ctx, state_file.c_str(), 0, prompt.data(), prompt.size());
        if (saved_n == 0) {
            std::remove(state_file.c_str());
            g_cleanup_temp_path.clear();
            die_msg("llama_state_seq_save_file failed");
        }

        // Reference logits after cold prefill + 1 continuation token.
        decode_seq(cont, L);
        const float * logits_ref_p = llama_get_logits_ith(ctx, -1);
        if (!logits_ref_p) {
            die_msg("llama_get_logits_ith returned null for reference");
        }
        std::vector<float> logits_ref(logits_ref_p, logits_ref_p + n_vocab);
        int tok_ref = argmax_f32(logits_ref.data(), n_vocab);

        auto run_cold = [&]() -> double {
            llama_memory_clear(mem, true);
            uint64_t t0 = now_ns();
            decode_seq(prompt, 0);
            decode_seq(cont, L);
            llama_synchronize(ctx);
            uint64_t t1 = now_ns();
            return (double) (t1 - t0) / 1e6;
        };
        auto run_mem_splice = [&]() -> double {
            llama_memory_clear(mem, true);
            uint64_t t0 = now_ns();
            size_t r = llama_state_seq_set_data(ctx, state_buf.data(), state_buf.size(), 0);
            if (r == 0) {
                die_msg("llama_state_seq_set_data failed");
            }
            decode_seq(cont, L);
            llama_synchronize(ctx);
            uint64_t t1 = now_ns();
            return (double) (t1 - t0) / 1e6;
        };
        auto run_file_splice = [&]() -> double {
            llama_memory_clear(mem, true);
            std::vector<llama_token> tok_out(prompt.size() + 16);
            size_t n_out = 0;
            uint64_t t0 = now_ns();
            size_t r = llama_state_seq_load_file(ctx, state_file.c_str(), 0, tok_out.data(), tok_out.size(), &n_out);
            if (r == 0) {
                die_msg("llama_state_seq_load_file failed");
            }
            decode_seq(cont, L);
            llama_synchronize(ctx);
            uint64_t t1 = now_ns();
            return (double) (t1 - t0) / 1e6;
        };

        for (int w = 0; w < warmup; ++w) {
            run_cold();
            run_mem_splice();
        }
        std::vector<double> raw_cold, raw_mem, raw_file;
        std::vector<float> logits_mem;
        run_abba_capture_last_b(
            blocks,
            run_cold,
            run_mem_splice,
            [&]() {
                const float * logits_mem_p = llama_get_logits_ith(ctx, -1);
                if (!logits_mem_p) {
                    die_msg("llama_get_logits_ith returned null for mem splice");
                }
                logits_mem.assign(logits_mem_p, logits_mem_p + n_vocab);
            },
            raw_cold,
            raw_mem);
        if (logits_mem.size() != (size_t) n_vocab) {
            die_msg("mem splice logits were not captured during ABBA loop");
        }
        double max_d_mem = max_abs_diff_checked(logits_mem.data(), logits_ref.data(), n_vocab);
        int tok_mem = argmax_f32(logits_mem.data(), n_vocab);

        // File splice timed sequentially (unpaired warm OS page cache).
        for (int w = 0; w < warmup; ++w) {
            run_file_splice();
        }
        for (int b = 0; b < blocks * 2; ++b) {
            raw_file.push_back(run_file_splice());
        }
        const float * logits_file_p = llama_get_logits_ith(ctx, -1);
        if (!logits_file_p) {
            die_msg("llama_get_logits_ith returned null for file splice");
        }
        double max_d_file = max_abs_diff_checked(logits_file_p, logits_ref.data(), n_vocab);
        int tok_file = argmax_f32(logits_file_p, n_vocab);
        std::remove(state_file.c_str());
        g_cleanup_temp_path.clear();

        if (ci > 0) {
            os << ",";
        }
        os << "{\"ctx_len\":" << L
           << ",\"state_bytes\":" << state_buf.size()
           << ",\"tok_ref\":" << tok_ref
           << ",\"tok_mem\":" << tok_mem
           << ",\"tok_file\":" << tok_file
           << ",\"max_logit_diff_mem\":" << max_d_mem
           << ",\"max_logit_diff_file\":" << max_d_file
           << ",\"raw_a_cold_ms\":";
        print_f64_vec(os, raw_cold);
        os << ",\"raw_b_mem_splice_ms\":";
        print_f64_vec(os, raw_mem);
        os << ",\"raw_b_file_splice_ms\":";
        print_f64_vec(os, raw_file);
        os << "}";
    }
    os << "],";

    // Native C99 LayerSplice 2D DMA benchmark (where supported).
    int32_t ls_sup = llama_ls_arch_split_support(ctx);
    int32_t n_kh = 0, n_pos = 0, hd = 0;
    os << "\"layersplice\":";
    if (ls_sup > 0 && llama_ls_kv_shape(ctx, 0, &n_kh, &n_pos, &hd) == 0 && n_pos > 0) {
        int32_t n_layer = llama_model_n_layer(model);
        size_t kv_elems = (size_t) n_kh * (size_t) n_pos * (size_t) hd;
        std::vector<float> k_buf(kv_elems), v_buf(kv_elems);
        std::vector<float> k_ref(kv_elems), v_ref(kv_elems);
        int32_t il_ok = 0;
        for (int32_t il = 0; il < n_layer; ++il) {
            int32_t h2 = 0, p2 = 0, d2 = 0;
            if (llama_ls_kv_shape(ctx, il, &h2, &p2, &d2) == 0 && h2 == n_kh && p2 == n_pos && d2 == hd) {
                il_ok++;
            }
        }
        auto run_dma_rw = [&]() -> double {
            uint64_t t0 = now_ns();
            for (int32_t il = 0; il < il_ok; ++il) {
                if (llama_ls_kv_read(ctx, il, k_buf.data(), v_buf.data()) != 0) {
                    die_msg("llama_ls_kv_read failed during LayerSplice DMA benchmark");
                }
                if (llama_ls_kv_write(ctx, il, k_buf.data(), v_buf.data(), n_pos) != 0) {
                    die_msg("llama_ls_kv_write failed during LayerSplice DMA benchmark");
                }
            }
            uint64_t t1 = now_ns();
            return (double) (t1 - t0) / 1e6;
        };
        // Row-by-row uncoalesced CPU reference simulating pre-PR#401 memcpy loop.
        if (llama_ls_kv_read(ctx, 0, k_ref.data(), v_ref.data()) != 0) {
            die_msg("llama_ls_kv_read failed initializing LayerSplice reference buffer");
        }
        auto run_row_copy = [&]() -> double {
            uint64_t t0 = now_ns();
            for (int32_t il = 0; il < il_ok; ++il) {
                for (int32_t h = 0; h < n_kh; ++h) {
                    for (int32_t p = 0; p < n_pos; ++p) {
                        size_t off = ((size_t) h * (size_t) n_pos + (size_t) p) * (size_t) hd;
                        std::memcpy(k_buf.data() + off, k_ref.data() + off, (size_t) hd * sizeof(float));
                        std::memcpy(v_buf.data() + off, v_ref.data() + off, (size_t) hd * sizeof(float));
                    }
                }
            }
            uint64_t t1 = now_ns();
            return (double) (t1 - t0) / 1e6;
        };
        std::vector<double> dma_ms, row_ms;
        for (int w = 0; w < 2; ++w) {
            run_dma_rw();
            run_row_copy();
        }
        for (int b = 0; b < blocks; ++b) {
            row_ms.push_back(run_row_copy());
            dma_ms.push_back(run_dma_rw());
            dma_ms.push_back(run_dma_rw());
            row_ms.push_back(run_row_copy());
        }
        os << "{\"supported\":true,\"layers\":" << il_ok
           << ",\"n_kv_heads\":" << n_kh << ",\"n_pos\":" << n_pos << ",\"head_dim\":" << hd
           << ",\"bytes_per_layer_kv\":" << (kv_elems * sizeof(float) * 2u)
           << ",\"raw_a_row_copy_ref_ms\":";
        print_f64_vec(os, row_ms);
        os << ",\"raw_b_dma_rw_ms\":";
        print_f64_vec(os, dma_ms);
        os << "}";
    } else {
        os << "{\"supported\":false}";
    }

    // Native C99 AF_UNIX UDS OECP-1.0 ABI round latency.
    os << ",\"uds_oecp\":";
#ifndef _WIN32
    oecp_engine_t * eng = nullptr;
    if (llama_oecp_engine_create(model, ctx, 8u, &eng) == OECP_OK && eng) {
        int sv[2] = { -1, -1 };
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0) {
            std::thread srv([&]() {
                llama_oecp_uds_handle_client_fd(eng, sv[1]);
                ::close(sv[1]);
            });
            oecp_uds_frame_header_t rh = {};
            std::vector<uint8_t> rb;
            bool uds_ok = true;
            uds_ok = uds_ok && uds_rpc(sv[0], OECP_UDS_OP_PING, 1ULL, 0u, {}, &rh, rb);
            uds_ok = uds_ok && uds_rpc(sv[0], OECP_UDS_OP_GET_CAPABILITIES, 2ULL, 0u, {}, &rh, rb);
            std::string caps_json(rb.begin(), rb.end());
            std::vector<double> ping_us;
            for (int i = 0; uds_ok && i < 4; ++i) {
                uds_ok = uds_ok && uds_rpc(sv[0], OECP_UDS_OP_PING, (uint64_t) (10 + i), 0u, {}, &rh, rb);
            }
            for (int i = 0; uds_ok && i < blocks * 2; ++i) {
                uint64_t t0 = now_ns();
                uds_ok = uds_ok && uds_rpc(sv[0], OECP_UDS_OP_PING, (uint64_t) (100 + i), 0u, {}, &rh, rb);
                uint64_t t1 = now_ns();
                ping_us.push_back((double) (t1 - t0) / 1000.0);
            }
            ::close(sv[0]);
            if (srv.joinable()) {
                srv.join();
            }
            if (!uds_ok) {
                oecp_engine_destroy(eng);
                die_msg("UDS OECP RPC failed");
            }
            os << "{\"ok\":true,\"ping_us\":";
            print_f64_vec(os, ping_us);
            os << ",\"caps_len\":" << caps_json.size() << "}";
        } else {
            os << "{\"ok\":false}";
        }
        oecp_engine_destroy(eng);
    } else {
        os << "{\"ok\":false}";
    }
#else
    os << "{\"ok\":false,\"reason\":\"non-posix\"}";
#endif
    os << "}\n";

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (!json_path.empty()) {
        write_json_checked(json_path, os.str());
    } else {
        std::cout << os.str();
    }
}

static int run_self_test() {
    const ggml_fitq2_code * c = ggml_fitq2_code_by_name("fq4");
    if (!c) {
        die_msg("fq4 code lookup failed");
    }
    const int m = 2, n = 16, k = 128;
    int rwords = ggml_fitq2_row_words(c, k);
    std::vector<uint32_t> streams((size_t) n * (size_t) rwords, 0x12345678u);
    std::vector<float> s_row((size_t) n, 0.05f);
    std::vector<float> x((size_t) m * (size_t) k, 0.1f);
    std::vector<float> y((size_t) m * (size_t) n, 0.0f);
    if (ggml_fitq2_mul_mat_a8(c, streams.data(), s_row.data(), ggml_fitq2_code_default_unit(c), nullptr, nullptr, 1, 1, 128, x.data(), m, n, k, y.data()) != 0) {
        die_msg("self-test ggml_fitq2_mul_mat_a8 failed");
    }
    error_metrics em = compute_output_metrics(y.data(), y.data(), m, n);
    if (!em.finite || em.rel_rmse > 1e-9 || em.top1_agree != 1.0) {
        die_msg("self-test output metrics invalid");
    }
    // Verify production run_abba_capture_last_b captures arm B state (not trailing arm A) and catches NaN.
    int state_last_arm = 0;
    int captured_arm = 0;
    std::vector<double> mock_a, mock_b;
    run_abba_capture_last_b(
        3,
        [&]() -> double { state_last_arm = 1; return 1.0; },
        [&]() -> double { state_last_arm = 2; return 2.0; },
        [&]() { captured_arm = state_last_arm; },
        mock_a,
        mock_b);
    if (captured_arm != 2 || mock_a.size() != 6 || mock_b.size() != 6) {
        die_msg("self-test run_abba_capture_last_b mismatch");
    }
    const float ref_v[2] = { 1.0f, 2.0f };
    const float nan_v[2] = { 1.0f, std::numeric_limits<float>::quiet_NaN() };
    double max_d = -1.0;
    if (compute_max_abs_diff_finite(nan_v, ref_v, 2, &max_d)) {
        die_msg("self-test failed to reject NaN logit");
    }
    if (!compute_max_abs_diff_finite(ref_v, ref_v, 2, &max_d) || max_d != 0.0) {
        die_msg("self-test finite diff check failed");
    }
    std::printf("bench-fitq2-and-oecp: self-test PASS\n");
    return 0;
}

int main(int argc, char ** argv) {
    bool self_test = false;
    std::string mode;
    std::string model_path;
    std::string weights_bin;
    std::string tmp_dir = "/tmp";
    std::string json_path;
    std::vector<int> ctx_list = { 1024, 4096, 8192 };
    int n_threads = 4;
    int ngl = 99;
    int warmup = 2;
    int blocks = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--self-test") { self_test = true; }
        else if (a == "--mode") { mode = need_val("--mode"); }
        else if (a == "--model") { model_path = need_val("--model"); }
        else if (a == "--weights-bin") { weights_bin = need_val("--weights-bin"); }
        else if (a == "--tmp-dir") { tmp_dir = need_val("--tmp-dir"); }
        else if (a == "--json") { json_path = need_val("--json"); }
        else if (a == "--threads") { n_threads = parse_int_strict(need_val("--threads"), "--threads", 1, 1024); }
        else if (a == "--n-gpu-layers") { ngl = parse_int_strict(need_val("--n-gpu-layers"), "--n-gpu-layers", -1, 4096); }
        else if (a == "--warmup") { warmup = parse_int_strict(need_val("--warmup"), "--warmup", 0, 1000); }
        else if (a == "--blocks") { blocks = parse_int_strict(need_val("--blocks"), "--blocks", 1, 10000); }
        else if (a == "--ctx-list") {
            ctx_list.clear();
            std::stringstream ss(need_val("--ctx-list"));
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                int v = parse_int_strict(tok.c_str(), "--ctx-list", 1, 1048576);
                ctx_list.push_back(v);
            }
            if (ctx_list.empty()) {
                die_msg("--ctx-list must contain at least one positive integer");
            }
        } else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (self_test) {
        return run_self_test();
    }
    if (mode == "fitq2") {
        if (weights_bin.empty()) {
            die_msg("--weights-bin required for --mode fitq2");
        }
        run_fitq2_bundle_mode(weights_bin, n_threads, warmup, blocks, json_path);
        return 0;
    }
    if (mode == "oecp") {
        if (model_path.empty()) {
            die_msg("--model required for --mode oecp");
        }
        run_oecp_mode(model_path, ctx_list, n_threads, ngl, warmup, blocks, tmp_dir, json_path);
        return 0;
    }
    die_msg("specify --self-test or --mode fitq2|oecp");
    return 2;
}
