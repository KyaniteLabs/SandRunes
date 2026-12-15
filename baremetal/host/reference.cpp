#include "llama.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

static const uint32_t SHA256_K[64] = {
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

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static bool sha256_file(const char * path, uint8_t out[32]) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }

    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64];
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    auto transform = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)blk[i * 4 + 0] << 24) |
                   ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8)  |
                   ((uint32_t)blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    };

    uint8_t chunk[4096];
    while (ifs) {
        ifs.read(reinterpret_cast<char *>(chunk), sizeof(chunk));
        std::streamsize got = ifs.gcount();
        for (std::streamsize i = 0; i < got; ++i) {
            buf[buf_len++] = chunk[i];
            total_bits += 8;
            if (buf_len == 64) {
                transform(buf);
                buf_len = 0;
            }
        }
    }
    if (ifs.bad()) {
        return false;
    }

    buf[buf_len++] = 0x80;
    if (buf_len > 56) {
        while (buf_len < 64) buf[buf_len++] = 0;
        transform(buf);
        buf_len = 0;
    }
    while (buf_len < 56) buf[buf_len++] = 0;
    for (int i = 7; i >= 0; --i) {
        buf[buf_len++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffu);
    }
    transform(buf);

    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xffu);
    }
    return true;
}

static void write_u32(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xffu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
}

static void write_f32(std::vector<uint8_t> & out, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    write_u32(out, u);
}

static bool write_all(const char * path, const std::vector<uint8_t> & data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return false;
    }
    ofs.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    ofs.flush();
    return ofs.good();
}

static bool ends_with(const std::string & s, const char * suffix) {
    size_t sl = std::strlen(suffix);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suffix) == 0;
}

static int derive_mixed_gguf(const char * in_path, const char * out_path) {
    struct ggml_context * gctx = nullptr;
    struct gguf_init_params params = { false, &gctx };
    struct gguf_context * in_ctx = gguf_init_from_file(in_path, params);
    if (!in_ctx || !gctx) {
        std::fprintf(stderr, "ERROR: failed to open GGUF %s\n", in_path);
        if (in_ctx) gguf_free(in_ctx);
        if (gctx) ggml_free(gctx);
        return 1;
    }

    const int64_t n_tensors = gguf_get_n_tensors(in_ctx);
    struct ggml_init_params gp = {
        /*mem_size=*/ ggml_tensor_overhead() * static_cast<size_t>(n_tensors + 4),
        /*mem_buffer=*/ nullptr,
        /*no_alloc=*/ true,
    };
    struct ggml_context * out_gctx = ggml_init(gp);
    struct gguf_context * out_ctx = gguf_init_empty();
    if (!out_gctx || !out_ctx) {
        if (out_ctx) gguf_free(out_ctx);
        if (out_gctx) ggml_free(out_gctx);
        gguf_free(in_ctx);
        ggml_free(gctx);
        return 1;
    }

    gguf_set_kv(out_ctx, in_ctx);
    std::vector<std::vector<uint8_t>> qbufs(static_cast<size_t>(n_tensors));

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(in_ctx, i);
        std::string name(cname);
        struct ggml_tensor * t = ggml_get_tensor(gctx, cname);
        if (!t || !t->data) {
            std::fprintf(stderr, "ERROR: missing tensor %s\n", cname);
            gguf_free(out_ctx); ggml_free(out_gctx);
            gguf_free(in_ctx); ggml_free(gctx);
            return 1;
        }

        enum ggml_type target = t->type;
        if (ends_with(name, "attn_q.weight") ||
            ends_with(name, "attn_k.weight") ||
            ends_with(name, "attn_v.weight") ||
            ends_with(name, "ffn_gate.weight") ||
            ends_with(name, "ffn_up.weight")) {
            target = GGML_TYPE_Q4_0;
        } else if (ends_with(name, "attn_output.weight") ||
                   name == "output.weight") {
            target = GGML_TYPE_Q8_0;
        }

        struct ggml_tensor * nt = ggml_new_tensor(out_gctx, target, ggml_n_dims(t), t->ne);
        ggml_set_name(nt, cname);

        if (target != t->type) {
            if (t->type != GGML_TYPE_F32) {
                std::fprintf(stderr, "ERROR: expected F32 tensor %s\n", cname);
                gguf_free(out_ctx); ggml_free(out_gctx);
                gguf_free(in_ctx); ggml_free(gctx);
                return 1;
            }
            const int64_t ne0 = t->ne[0];
            const int64_t n_rows = ggml_nrows(t);
            if (ne0 % ggml_blck_size(target) != 0) {
                std::fprintf(stderr, "ERROR: %s ne0=%lld not divisible by block size\n",
                             cname, static_cast<long long>(ne0));
                gguf_free(out_ctx); ggml_free(out_gctx);
                gguf_free(in_ctx); ggml_free(gctx);
                return 1;
            }
            const size_t row_size = ggml_row_size(target, ne0);
            qbufs[static_cast<size_t>(i)].resize(row_size * static_cast<size_t>(n_rows));
            ggml_quantize_chunk(
                target,
                static_cast<const float *>(t->data),
                qbufs[static_cast<size_t>(i)].data(),
                0,
                n_rows,
                ne0,
                nullptr);
            nt->data = qbufs[static_cast<size_t>(i)].data();
        } else {
            nt->data = t->data;
        }
        gguf_add_tensor(out_ctx, nt);
    }

    gguf_set_val_u32(out_ctx, "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(out_ctx, "general.file_type", LLAMA_FTYPE_MOSTLY_Q4_0);
    if (gguf_find_key(out_ctx, "general.alignment") < 0) {
        gguf_set_val_u32(out_ctx, "general.alignment", static_cast<uint32_t>(gguf_get_alignment(in_ctx)));
    }

    bool ok = gguf_write_to_file(out_ctx, out_path, false);
    gguf_free(out_ctx);
    ggml_free(out_gctx);
    gguf_free(in_ctx);
    ggml_free(gctx);
    if (!ok) {
        std::fprintf(stderr, "ERROR: gguf_write_to_file failed for %s\n", out_path);
        return 1;
    }
    return 0;
}

static int derive_kquant_gguf(const char * template_path, const char * out_path, const std::string & quant_name) {
    enum ggml_type target = GGML_TYPE_Q4_K;
    uint32_t ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;
    if (quant_name == "q8_0") {
        target = GGML_TYPE_Q8_0;
        ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
    } else if (quant_name == "q4_k") {
        target = GGML_TYPE_Q4_K;
        ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;
    } else if (quant_name == "q6_k") {
        target = GGML_TYPE_Q6_K;
        ftype = LLAMA_FTYPE_MOSTLY_Q6_K;
    } else {
        std::fprintf(stderr, "ERROR: unsupported --kquant %s (expected q8_0, q4_k, q6_k)\n", quant_name.c_str());
        return 2;
    }

    struct ggml_context * in_gctx = nullptr;
    struct gguf_init_params in_params = { true, &in_gctx };
    struct gguf_context * in_ctx = gguf_init_from_file(template_path, in_params);
    if (!in_ctx) {
        std::fprintf(stderr, "ERROR: failed to open template GGUF %s\n", template_path);
        if (in_gctx) ggml_free(in_gctx);
        return 1;
    }

    const uint32_t n_embd = 256u;
    const uint32_t n_ff = 256u;
    const uint32_t n_head = 8u;
    const uint32_t n_head_kv = 4u;
    const uint32_t head_dim = n_embd / n_head;
    const uint32_t kv_dim = n_head_kv * head_dim;
    const uint32_t n_layer = 2u;
    const uint32_t n_ctx_train = 256u;

    int64_t tok_key = gguf_find_key(in_ctx, "tokenizer.ggml.tokens");
    if (tok_key < 0) {
        std::fprintf(stderr, "ERROR: template GGUF missing tokenizer.ggml.tokens\n");
        gguf_free(in_ctx);
        if (in_gctx) ggml_free(in_gctx);
        return 1;
    }
    const uint32_t n_vocab = static_cast<uint32_t>(gguf_get_arr_n(in_ctx, tok_key));

    const size_t total_tensors = 3u + static_cast<size_t>(n_layer) * 9u;
    struct ggml_init_params gp = {
        ggml_tensor_overhead() * (total_tensors + 8u),
        nullptr,
        true,
    };
    struct ggml_context * out_gctx = ggml_init(gp);
    struct gguf_context * out_ctx = gguf_init_empty();
    if (!out_gctx || !out_ctx) {
        if (out_ctx) gguf_free(out_ctx);
        if (out_gctx) ggml_free(out_gctx);
        gguf_free(in_ctx);
        if (in_gctx) ggml_free(in_gctx);
        return 1;
    }

    gguf_set_kv(out_ctx, in_ctx);
    gguf_set_val_str(out_ctx, "general.architecture", "llama");
    gguf_set_val_u32(out_ctx, "general.alignment", 32u);
    gguf_set_val_u32(out_ctx, "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(out_ctx, "general.file_type", ftype);
    gguf_set_val_u32(out_ctx, "llama.vocab_size", n_vocab);
    gguf_set_val_u32(out_ctx, "llama.context_length", n_ctx_train);
    gguf_set_val_u32(out_ctx, "llama.embedding_length", n_embd);
    gguf_set_val_u32(out_ctx, "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(out_ctx, "llama.attention.head_count", n_head);
    gguf_set_val_u32(out_ctx, "llama.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(out_ctx, "llama.block_count", n_layer);
    gguf_set_val_u32(out_ctx, "llama.rope.dimension_count", head_dim);
    gguf_set_val_f32(out_ctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(out_ctx, "llama.rope.freq_base", 10000.0f);

    std::vector<std::vector<uint8_t>> bufs;
    bufs.reserve(total_tensors);

    auto fill_det_f32 = [](std::vector<float> & v, uint32_t seed, float scale) {
        uint64_t st = 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ull);
        for (size_t i = 0; i < v.size(); ++i) {
            st += 0x9E3779B97F4A7C15ull;
            uint64_t z = st;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z = z ^ (z >> 31);
            float u = static_cast<float>(static_cast<int32_t>(z & 0xFFFFu) - 32768) / 32768.0f;
            v[i] = u * scale;
        }
    };

    uint32_t seed_counter = 1u;
    auto add_1d_norm = [&](const std::string & name, int64_t n0) {
        std::vector<float> w(static_cast<size_t>(n0), 1.0f);
        for (int64_t i = 0; i < n0; ++i) {
            w[static_cast<size_t>(i)] = 0.85f + 0.30f * std::sin(static_cast<float>(i + seed_counter) * 0.17f);
        }
        ++seed_counter;
        bufs.emplace_back(w.size() * sizeof(float));
        std::memcpy(bufs.back().data(), w.data(), bufs.back().size());
        int64_t ne[1] = { n0 };
        struct ggml_tensor * t = ggml_new_tensor(out_gctx, GGML_TYPE_F32, 1, ne);
        ggml_set_name(t, name.c_str());
        t->data = bufs.back().data();
        gguf_add_tensor(out_ctx, t);
    };

    auto add_2d_quant = [&](const std::string & name, int64_t ne0, int64_t ne1, enum ggml_type qtype, float scale) {
        std::vector<float> w(static_cast<size_t>(ne0) * static_cast<size_t>(ne1));
        fill_det_f32(w, seed_counter++, scale);
        int64_t ne[2] = { ne0, ne1 };
        struct ggml_tensor * t = ggml_new_tensor(out_gctx, qtype, 2, ne);
        ggml_set_name(t, name.c_str());
        if (qtype == GGML_TYPE_F32) {
            bufs.emplace_back(w.size() * sizeof(float));
            std::memcpy(bufs.back().data(), w.data(), bufs.back().size());
        } else {
            const size_t row_sz = ggml_row_size(qtype, ne0);
            bufs.emplace_back(row_sz * static_cast<size_t>(ne1));
            ggml_quantize_chunk(qtype, w.data(), bufs.back().data(), 0, ne1, ne0, nullptr);
        }
        t->data = bufs.back().data();
        gguf_add_tensor(out_ctx, t);
    };

    add_2d_quant("token_embd.weight", n_embd, n_vocab, target, 0.35f);
    add_1d_norm("output_norm.weight", n_embd);
    add_2d_quant("output.weight", n_embd, n_vocab, target, 0.25f);

    for (uint32_t l = 0; l < n_layer; ++l) {
        std::string pfx = "blk." + std::to_string(l) + ".";
        add_1d_norm(pfx + "attn_norm.weight", n_embd);
        add_2d_quant(pfx + "attn_q.weight", n_embd, n_embd, target, 0.15f);
        add_2d_quant(pfx + "attn_k.weight", n_embd, kv_dim, target, 0.15f);
        add_2d_quant(pfx + "attn_v.weight", n_embd, kv_dim, target, 0.15f);
        add_2d_quant(pfx + "attn_output.weight", n_embd, n_embd, target, 0.15f);
        add_1d_norm(pfx + "ffn_norm.weight", n_embd);
        add_2d_quant(pfx + "ffn_gate.weight", n_embd, n_ff, target, 0.15f);
        add_2d_quant(pfx + "ffn_up.weight", n_embd, n_ff, target, 0.15f);
        add_2d_quant(pfx + "ffn_down.weight", n_ff, n_embd, target, 0.15f);
    }

    bool ok = gguf_write_to_file(out_ctx, out_path, false);
    gguf_free(out_ctx);
    ggml_free(out_gctx);
    gguf_free(in_ctx);
    if (in_gctx) ggml_free(in_gctx);
    if (!ok) {
        std::fprintf(stderr, "ERROR: gguf_write_to_file failed for %s\n", out_path);
        return 1;
    }
    return 0;
}

static void quiet_log(enum ggml_log_level, const char *, void *) {}

static uint32_t argmax_f32(const float * v, uint32_t n) {
    uint32_t best_i = 0;
    float best_v = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > best_v) {
            best_v = v[i];
            best_i = i;
        }
    }
    return best_i;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string derive_mixed_path;
    std::string derive_kquant_path;
    std::string kquant_type = "q4_k";
    std::string prompt = "Once";
    std::string run_out;
    std::string ref_out;
    std::string json_out;
    uint32_t n_ctx = 64;
    uint32_t n_gen = 4;
    bool stop_on_eog = false;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = need("--model");
        else if (a == "--derive-mixed") derive_mixed_path = need("--derive-mixed");
        else if (a == "--derive-kquant") derive_kquant_path = need("--derive-kquant");
        else if (a == "--kquant") kquant_type = need("--kquant");
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--run-out") run_out = need("--run-out");
        else if (a == "--ref-out") ref_out = need("--ref-out");
        else if (a == "--json-out") json_out = need("--json-out");
        else if (a == "--ctx") n_ctx = static_cast<uint32_t>(std::strtoul(need("--ctx"), nullptr, 10));
        else if (a == "--tokens") n_gen = static_cast<uint32_t>(std::strtoul(need("--tokens"), nullptr, 10));
        else if (a == "--stop-on-eog") stop_on_eog = true;
        else if (a == "--quiet") quiet = true;
        else {
            std::fprintf(stderr, "ERROR: unknown argument %s\n", a.c_str());
            return 2;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --model is required\n");
        return 2;
    }

    if (quiet) {
        llama_log_set(quiet_log, nullptr);
    }
    llama_backend_init();

    if (!derive_mixed_path.empty()) {
        int rc = derive_mixed_gguf(model_path.c_str(), derive_mixed_path.c_str());
        llama_backend_free();
        return rc;
    }

    if (!derive_kquant_path.empty()) {
        int rc = derive_kquant_gguf(model_path.c_str(), derive_kquant_path.c_str(), kquant_type);
        llama_backend_free();
        return rc;
    }

    if (run_out.empty() && ref_out.empty()) {
        std::fprintf(stderr, "ERROR: specify --run-out and/or --ref-out (or --derive-mixed)\n");
        llama_backend_free();
        return 2;
    }

    uint8_t model_sha[32];
    if (!sha256_file(model_path.c_str(), model_sha)) {
        std::fprintf(stderr, "ERROR: cannot hash %s\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: llama_model_load_from_file failed\n");
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab_i = llama_vocab_n_tokens(vocab);
    if (n_vocab_i <= 0) {
        std::fprintf(stderr, "ERROR: invalid vocab size\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    const uint32_t n_vocab = static_cast<uint32_t>(n_vocab_i);

    int32_t n_prompt_req = -llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()), nullptr, 0, true, false);
    if (n_prompt_req <= 0) {
        std::fprintf(stderr, "ERROR: tokenization failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt_req));
    int32_t n_prompt_got = llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
        prompt_tokens.data(), n_prompt_req, true, false);
    if (n_prompt_got != n_prompt_req) {
        std::fprintf(stderr, "ERROR: tokenization mismatch\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const uint32_t n_prompt = static_cast<uint32_t>(n_prompt_got);
    if (n_gen == 0 || n_prompt + n_gen - 1 > n_ctx) {
        std::fprintf(stderr, "ERROR: n_prompt=%u + n_gen=%u exceeds n_ctx=%u\n", n_prompt, n_gen, n_ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::vector<uint8_t> eog_table(n_vocab, 0);
    std::vector<uint32_t> piece_offsets(n_vocab + 1, 0);
    std::vector<uint8_t> piece_bytes;
    piece_bytes.reserve(n_vocab * 8u);
    std::vector<char> piece_tmp(256);

    for (uint32_t tid = 0; tid < n_vocab; ++tid) {
        eog_table[tid] = llama_vocab_is_eog(vocab, static_cast<llama_token>(tid)) ? 1u : 0u;
        int32_t plen = llama_token_to_piece(
            vocab, static_cast<llama_token>(tid), piece_tmp.data(),
            static_cast<int32_t>(piece_tmp.size()), 0, true);
        if (plen < 0) {
            piece_tmp.resize(static_cast<size_t>(-plen) + 1u);
            plen = llama_token_to_piece(
                vocab, static_cast<llama_token>(tid), piece_tmp.data(),
                static_cast<int32_t>(piece_tmp.size()), 0, true);
        }
        if (plen < 0) {
            std::fprintf(stderr, "ERROR: llama_token_to_piece failed for %u\n", tid);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        for (int32_t k = 0; k < plen; ++k) {
            piece_bytes.push_back(static_cast<uint8_t>(piece_tmp[static_cast<size_t>(k)]));
        }
        piece_offsets[tid + 1] = static_cast<uint32_t>(piece_bytes.size());
    }

    if (!run_out.empty()) {
        std::vector<uint8_t> run_buf;
        run_buf.reserve(64 + n_prompt * 4 + n_vocab * 5 + piece_bytes.size());
        run_buf.insert(run_buf.end(), {'S', 'R', 'B', 'M'});
        write_u32(run_buf, 1u);
        run_buf.insert(run_buf.end(), model_sha, model_sha + 32);
        write_u32(run_buf, n_ctx);
        write_u32(run_buf, n_prompt);
        write_u32(run_buf, n_gen);
        write_u32(run_buf, n_vocab);
        for (uint32_t i = 0; i < n_prompt; ++i) {
            write_u32(run_buf, static_cast<uint32_t>(prompt_tokens[i]));
        }
        run_buf.insert(run_buf.end(), eog_table.begin(), eog_table.end());
        for (uint32_t off : piece_offsets) {
            write_u32(run_buf, off);
        }
        run_buf.insert(run_buf.end(), piece_bytes.begin(), piece_bytes.end());
        if (!write_all(run_out.c_str(), run_buf)) {
            std::fprintf(stderr, "ERROR: failed writing %s\n", run_out.c_str());
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }

    if (!ref_out.empty() || !json_out.empty()) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = n_ctx;
        cparams.n_batch = 1;
        cparams.n_ubatch = 1;
        cparams.n_threads = 1;
        cparams.n_threads_batch = 1;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cparams.type_k = GGML_TYPE_F32;
        cparams.type_v = GGML_TYPE_F32;

        llama_context * ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            std::fprintf(stderr, "ERROR: llama_init_from_model failed\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        if (!batch) {
            std::fprintf(stderr, "ERROR: llama_batch_ext_init failed\n");
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }

        struct StepRec {
            uint32_t pos;
            uint32_t token_in;
            std::vector<float> logits;
        };
        std::vector<StepRec> steps;
        std::vector<uint32_t> gen_ids;
        std::vector<uint8_t> gen_eog;

        uint32_t cur_pos = 0;
        uint32_t last_argmax = 0;

        auto run_step = [&](uint32_t tok) -> bool {
            llama_batch_ext_clear(batch);
            int32_t idx = llama_batch_ext_add_token(batch, 0, static_cast<llama_token>(tok));
            if (idx < 0) return false;
            llama_pos p = static_cast<llama_pos>(cur_pos);
            if (!llama_batch_ext_set_pos(batch, idx, &p)) return false;
            if (!llama_batch_ext_set_output_logits(batch, idx, true)) return false;
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
            const float * lg = llama_get_logits_ith(ctx, 0);
            if (!lg) return false;
            StepRec rec;
            rec.pos = cur_pos;
            rec.token_in = tok;
            rec.logits.assign(lg, lg + n_vocab);
            last_argmax = argmax_f32(lg, n_vocab);
            steps.push_back(std::move(rec));
            cur_pos += 1;
            return true;
        };

        for (uint32_t i = 0; i < n_prompt; ++i) {
            if (!run_step(static_cast<uint32_t>(prompt_tokens[i]))) {
                std::fprintf(stderr, "ERROR: prompt decode failed at %u\n", i);
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
        }

        gen_ids.push_back(last_argmax);
        gen_eog.push_back(eog_table[last_argmax]);

        for (uint32_t g = 1; g < n_gen; ++g) {
            if (stop_on_eog && gen_eog.back() != 0) {
                break;
            }
            if (!run_step(gen_ids.back())) {
                std::fprintf(stderr, "ERROR: decode failed at gen %u\n", g);
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
            gen_ids.push_back(last_argmax);
            gen_eog.push_back(eog_table[last_argmax]);
        }

        if (!ref_out.empty()) {
            std::vector<uint8_t> ref_buf;
            ref_buf.insert(ref_buf.end(), {'S', 'R', 'R', 'F'});
            write_u32(ref_buf, 1u);
            ref_buf.insert(ref_buf.end(), model_sha, model_sha + 32);
            write_u32(ref_buf, n_ctx);
            write_u32(ref_buf, n_prompt);
            write_u32(ref_buf, static_cast<uint32_t>(gen_ids.size()));
            write_u32(ref_buf, n_vocab);
            write_u32(ref_buf, static_cast<uint32_t>(steps.size()));
            for (uint32_t i = 0; i < n_prompt; ++i) {
                write_u32(ref_buf, static_cast<uint32_t>(prompt_tokens[i]));
            }
            for (uint32_t id : gen_ids) {
                write_u32(ref_buf, id);
            }
            ref_buf.insert(ref_buf.end(), gen_eog.begin(), gen_eog.end());
            for (const auto & s : steps) {
                write_u32(ref_buf, s.pos);
                write_u32(ref_buf, s.token_in);
                for (float f : s.logits) {
                    write_f32(ref_buf, f);
                }
            }
            if (!write_all(ref_out.c_str(), ref_buf)) {
                std::fprintf(stderr, "ERROR: failed writing %s\n", ref_out.c_str());
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
        }

        if (!json_out.empty()) {
            std::ofstream jfs(json_out, std::ios::trunc);
            char hex[65];
            for (int k = 0; k < 32; ++k) {
                std::snprintf(hex + k * 2, 3, "%02x", model_sha[k]);
            }
            jfs << "{\n";
            jfs << "  \"model_sha256\": \"" << hex << "\",\n";
            jfs << "  \"n_ctx\": " << n_ctx << ",\n";
            jfs << "  \"n_vocab\": " << n_vocab << ",\n";
            jfs << "  \"prompt_ids\": [";
            for (size_t i = 0; i < prompt_tokens.size(); ++i) {
                if (i) jfs << ", ";
                jfs << prompt_tokens[i];
            }
            jfs << "],\n";
            jfs << "  \"gen_ids\": [";
            for (size_t i = 0; i < gen_ids.size(); ++i) {
                if (i) jfs << ", ";
                jfs << gen_ids[i];
            }
            jfs << "],\n";
            jfs << "  \"gen_eog\": [";
            for (size_t i = 0; i < gen_eog.size(); ++i) {
                if (i) jfs << ", ";
                jfs << static_cast<int>(gen_eog[i]);
            }
            jfs << "],\n";
            jfs << "  \"n_steps\": " << steps.size() << "\n";
            jfs << "}\n";
        }

        llama_batch_ext_free(batch);
        llama_free(ctx);
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
