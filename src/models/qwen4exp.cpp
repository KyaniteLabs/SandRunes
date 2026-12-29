#include "models.h"
#include "sandrune_io.hpp"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-ple-cache.h"
#include "ggml-qsa.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4exp_mtp_vocab {

static constexpr char     kBinaryMagic[8] = { 'Q', 'M', 'T', 'P', 'V', 'O', 'C', '1' };
static constexpr uint32_t kBinaryVersion  = 1u;
static constexpr size_t   kBinaryHeaderSz = 56u;
static constexpr uint64_t kMaxFileBytes   = 64ULL * 1024ULL * 1024ULL;

static uint32_t read_u32_le(const uint8_t * p) {
    return (uint32_t(p[0]) << 0) |
           (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

static int32_t read_i32_le(const uint8_t * p) {
    const uint32_t u = read_u32_le(p);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

static std::array<uint8_t, 32> sha256_bytes(const uint8_t * data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t H[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto process_block = [&](const uint8_t * blk) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch    = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    };

    size_t off = 0;
    while (off + 64 <= len) {
        process_block(data + off);
        off += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - off;
    if (rem > 0) {
        std::memcpy(tail, data + off, rem);
    }
    tail[rem] = 0x80u;
    const size_t padded_len = (rem < 56) ? 64 : 128;
    const uint64_t bit_len = uint64_t(len) * 8u;
    for (int i = 0; i < 8; ++i) {
        tail[padded_len - 1 - i] = uint8_t((bit_len >> (8 * i)) & 0xFFu);
    }
    process_block(tail);
    if (padded_len == 128) {
        process_block(tail + 64);
    }

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = uint8_t((H[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = uint8_t((H[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = uint8_t((H[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = uint8_t(H[i] & 0xFFu);
    }
    return out;
}

static std::string sha256_hex(const std::array<uint8_t, 32> & digest) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[2 * i]     = hex[(digest[i] >> 4) & 0xFu];
        s[2 * i + 1] = hex[digest[i] & 0xFu];
    }
    return s;
}

static std::string sha256_hex_i32(const std::vector<int32_t> & ids) {
    std::vector<uint8_t> le_bytes(ids.size() * 4u);
    for (size_t i = 0; i < ids.size(); ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &ids[i], sizeof(u));
        le_bytes[i * 4u + 0u] = uint8_t((u >> 0) & 0xFFu);
        le_bytes[i * 4u + 1u] = uint8_t((u >> 8) & 0xFFu);
        le_bytes[i * 4u + 2u] = uint8_t((u >> 16) & 0xFFu);
        le_bytes[i * 4u + 3u] = uint8_t((u >> 24) & 0xFFu);
    }
    return sha256_hex(sha256_bytes(le_bytes.data(), le_bytes.size()));
}

static bool parse_u64_strict(const std::string & tok, uint64_t & out) {
    if (tok.empty()) {
        return false;
    }
    uint64_t acc = 0;
    for (unsigned char ch : tok) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        const uint64_t d = uint64_t(ch - '0');
        if (acc > (UINT64_MAX - d) / 10ULL) {
            return false;
        }
        acc = acc * 10ULL + d;
    }
    out = acc;
    return true;
}

static bool validate_and_push_id(int64_t val, int64_t n_vocab, std::vector<uint8_t> & seen,
        std::vector<int32_t> & out_ids, std::string & err) {
    if (val < 0 || val >= n_vocab || val > INT32_MAX) {
        err = format("token id %" PRId64 " out of bounds [0, %" PRId64 ")", val, n_vocab);
        return false;
    }
    if (seen[(size_t) val] != 0) {
        err = format("duplicate token id %" PRId64, val);
        return false;
    }
    seen[(size_t) val] = 1;
    out_ids.push_back((int32_t) val);
    return true;
}

static bool parse_vocab_ids_binary(const std::vector<uint8_t> & bytes, int64_t n_vocab,
        std::vector<int32_t> & out_ids, std::string & err) {
    if (bytes.size() < kBinaryHeaderSz) {
        err = "truncated QMTPVOC1 header";
        return false;
    }
    const uint32_t version    = read_u32_le(bytes.data() + 8);
    const uint32_t count      = read_u32_le(bytes.data() + 12);
    const uint32_t vocab_size = read_u32_le(bytes.data() + 16);
    const uint32_t flags      = read_u32_le(bytes.data() + 20);

    if (version != kBinaryVersion) {
        err = format("unsupported QMTPVOC1 version %u", version);
        return false;
    }
    if (flags != 0u) {
        err = format("unsupported QMTPVOC1 flags 0x%x", flags);
        return false;
    }
    if (count == 0u) {
        err = "empty QMTPVOC1 token id list";
        return false;
    }
    const uint64_t expected_size = uint64_t(kBinaryHeaderSz) + uint64_t(count) * 4ULL;
    if (uint64_t(bytes.size()) != expected_size) {
        err = format("QMTPVOC1 size mismatch (got %zu, expected %" PRIu64 ")", bytes.size(), expected_size);
        return false;
    }
    if (vocab_size != 0u && int64_t(vocab_size) != n_vocab) {
        err = format("QMTPVOC1 vocab_size %u != model n_vocab %" PRId64, vocab_size, n_vocab);
        return false;
    }

    const uint8_t * payload = bytes.data() + kBinaryHeaderSz;
    const auto digest = sha256_bytes(payload, size_t(count) * 4u);
    if (std::memcmp(digest.data(), bytes.data() + 24, 32) != 0) {
        err = "QMTPVOC1 payload SHA-256 mismatch";
        return false;
    }

    out_ids.clear();
    out_ids.reserve(count);
    std::vector<uint8_t> seen((size_t) n_vocab, 0);
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t id = read_i32_le(payload + size_t(i) * 4u);
        if (!validate_and_push_id((int64_t) id, n_vocab, seen, out_ids, err)) {
            return false;
        }
    }
    return true;
}

static bool parse_vocab_ids_text(const std::vector<uint8_t> & bytes, int64_t n_vocab,
        std::vector<int32_t> & out_ids, std::string & err) {
    for (uint8_t b : bytes) {
        if (b == 0u) {
            err = "unexpected NUL byte in text vocab map";
            return false;
        }
    }

    bool        has_meta_count  = false;
    uint64_t    meta_count      = 0;
    bool        has_meta_vocab  = false;
    uint64_t    meta_vocab      = 0;
    bool        has_meta_sha256 = false;
    std::string meta_sha256;

    out_ids.clear();
    std::vector<uint8_t> seen((size_t) n_vocab, 0);

    const std::string text(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) {
            nl = text.size();
        }
        std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;

        const size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) {
            const std::string comment = line.substr(hash_pos + 1);
            size_t cpos = 0;
            while (cpos < comment.size()) {
                while (cpos < comment.size() && std::isspace(static_cast<unsigned char>(comment[cpos]))) {
                    ++cpos;
                }
                if (cpos >= comment.size()) {
                    break;
                }
                size_t cend = cpos;
                while (cend < comment.size() && !std::isspace(static_cast<unsigned char>(comment[cend]))) {
                    ++cend;
                }
                const std::string kv = comment.substr(cpos, cend - cpos);
                cpos = cend;
                const size_t eq = kv.find('=');
                if (eq == std::string::npos) {
                    continue;
                }
                const std::string k = kv.substr(0, eq);
                const std::string v = kv.substr(eq + 1);
                if (k == "count") {
                    if (has_meta_count || !parse_u64_strict(v, meta_count)) {
                        err = "malformed or duplicate # count= metadata";
                        return false;
                    }
                    has_meta_count = true;
                } else if (k == "vocab_size") {
                    if (has_meta_vocab || !parse_u64_strict(v, meta_vocab)) {
                        err = "malformed or duplicate # vocab_size= metadata";
                        return false;
                    }
                    has_meta_vocab = true;
                } else if (k == "payload_sha256") {
                    if (has_meta_sha256 || v.size() != 64) {
                        err = "malformed or duplicate # payload_sha256= metadata";
                        return false;
                    }
                    std::string lower(64, '0');
                    for (size_t i = 0; i < 64; ++i) {
                        const unsigned char ch = static_cast<unsigned char>(v[i]);
                        if (!std::isxdigit(ch)) {
                            err = "non-hex character in # payload_sha256= metadata";
                            return false;
                        }
                        lower[i] = static_cast<char>(std::tolower(ch));
                    }
                    has_meta_sha256 = true;
                    meta_sha256 = std::move(lower);
                }
            }
            line = line.substr(0, hash_pos);
        }

        size_t lpos = 0;
        while (lpos < line.size()) {
            while (lpos < line.size() && std::isspace(static_cast<unsigned char>(line[lpos]))) {
                ++lpos;
            }
            if (lpos >= line.size()) {
                break;
            }
            size_t lend = lpos;
            while (lend < line.size() && !std::isspace(static_cast<unsigned char>(line[lend]))) {
                ++lend;
            }
            const std::string tok = line.substr(lpos, lend - lpos);
            lpos = lend;

            uint64_t val = 0;
            if (!parse_u64_strict(tok, val)) {
                err = format("malformed token id '%s'", tok.c_str());
                return false;
            }
            if (val > uint64_t(INT32_MAX)) {
                err = format("token id '%s' exceeds INT32_MAX", tok.c_str());
                return false;
            }
            if (!validate_and_push_id(int64_t(val), n_vocab, seen, out_ids, err)) {
                return false;
            }
        }
    }

    if (out_ids.empty()) {
        err = "empty token id list";
        return false;
    }
    if (has_meta_count && meta_count != uint64_t(out_ids.size())) {
        err = format("metadata count=%" PRIu64 " != parsed count %zu", meta_count, out_ids.size());
        return false;
    }
    if (has_meta_vocab && meta_vocab != 0ULL && int64_t(meta_vocab) != n_vocab) {
        err = format("metadata vocab_size=%" PRIu64 " != model n_vocab %" PRId64, meta_vocab, n_vocab);
        return false;
    }
    if (has_meta_sha256) {
        const std::string actual_hex = sha256_hex_i32(out_ids);
        if (actual_hex != meta_sha256) {
            err = "text vocab map payload_sha256 mismatch";
            return false;
        }
    }
    return true;
}

struct CachedVocabMap {
    bool                 valid = false;
    std::vector<int32_t> ids;
    std::string          ids_sha256;
};

static std::string make_cache_key(const std::string & path, int64_t n_vocab, int64_t vocab_limit) {
    return path + "|" + std::to_string(n_vocab) + "|" + std::to_string(vocab_limit);
}

static bool load_vocab_ids_cached(const char * path_cstr, int64_t n_vocab, int64_t vocab_limit,
        std::vector<int32_t> & out_ids, std::string * out_sha256 = nullptr) {
    if (!path_cstr || path_cstr[0] == '\0' || n_vocab <= 0) {
        return false;
    }

    static std::mutex cache_mu;
    static std::unordered_map<std::string, CachedVocabMap> cache;

    const std::string path(path_cstr);
    const std::string key = make_cache_key(path, n_vocab, vocab_limit);

    std::lock_guard<std::mutex> lock(cache_mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (it->second.valid) {
            out_ids = it->second.ids;
            if (out_sha256 != nullptr) {
                *out_sha256 = it->second.ids_sha256;
            }
            return true;
        }
        return false;
    }

    CachedVocabMap entry;
    std::string err;

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        err = "unable to open file";
    } else {
        const std::ifstream::pos_type fsize_pos = ifs.tellg();
        if (fsize_pos < 0) {
            err = "unable to determine file size";
        } else {
            const uint64_t fsize = uint64_t(fsize_pos);
            if (fsize == 0ULL) {
                err = "empty file";
            } else if (fsize > kMaxFileBytes) {
                err = "file exceeds 64 MiB safety cap";
            } else {
                ifs.seekg(0, std::ios::beg);
                std::vector<uint8_t> bytes((size_t) fsize);
                if (!ifs.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(fsize))) {
                    err = "file read failed";
                } else {
                    std::vector<int32_t> parsed;
                    const bool is_bin = bytes.size() >= sizeof(kBinaryMagic) &&
                                        std::memcmp(bytes.data(), kBinaryMagic, sizeof(kBinaryMagic)) == 0;
                    const bool ok = is_bin
                        ? parse_vocab_ids_binary(bytes, n_vocab, parsed, err)
                        : parse_vocab_ids_text(bytes, n_vocab, parsed, err);
                    if (ok) {
                        const size_t raw_count = parsed.size();
                        if (vocab_limit > 0 && vocab_limit < (int64_t) parsed.size()) {
                            parsed.resize((size_t) vocab_limit);
                        }
                        LLAMA_LOG_INFO("%s: loaded %zu/%zu frequency-sorted MTP vocab IDs from '%s' (n_vocab=%" PRId64 ")\n",
                                __func__, parsed.size(), raw_count, path_cstr, n_vocab);
                        entry.valid      = true;
                        entry.ids        = std::move(parsed);
                        entry.ids_sha256 = sha256_hex_i32(entry.ids);
                    }
                }
            }
        }
    }

    if (!entry.valid) {
        LLAMA_LOG_WARN("%s: invalid QWEN4_MTP_VOCAB_IDS_PATH '%s' (%s); falling back to full vocab\n",
                __func__, path_cstr, err.c_str());
    }

    cache.emplace(key, entry);
    if (entry.valid) {
        out_ids = entry.ids;
        if (out_sha256 != nullptr) {
            *out_sha256 = entry.ids_sha256;
        }
        return true;
    }
    return false;
}

} // namespace qwen4exp_mtp_vocab

class llm_graph_input_qwen4exp_vocab_ids : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_vocab_ids(std::vector<int32_t> vocab_ids, int64_t n_vocab, int64_t vocab_limit) :
        vocab_ids(std::move(vocab_ids)), n_vocab(n_vocab), vocab_limit(vocab_limit) {}
    virtual ~llm_graph_input_qwen4exp_vocab_ids() = default;

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        if (ids != nullptr && !vocab_ids.empty()) {
            ggml_backend_tensor_set(ids, vocab_ids.data(), 0, vocab_ids.size() * sizeof(int32_t));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        GGML_UNUSED(params);
        const char * env_path = std::getenv("QWEN4_MTP_VOCAB_IDS_PATH");
        if (!env_path || env_path[0] == '\0') {
            return false;
        }
        std::vector<int32_t> cur_ids;
        if (!qwen4exp_mtp_vocab::load_vocab_ids_cached(env_path, n_vocab, vocab_limit, cur_ids)) {
            return false;
        }
        return ids != nullptr && ids->ne[0] == (int64_t) vocab_ids.size() && cur_ids == vocab_ids;
    }

    ggml_tensor * ids = nullptr; // I32 [M]
    std::vector<int32_t> vocab_ids;
    int64_t n_vocab     = 0;
    int64_t vocab_limit = 0;
};

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    // Reduced draft vocab (optional): d2t maps draft rows to target token ids.
    int64_t n_vocab_out = n_vocab;
    const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t");
    if (ml.load_mtp && (trunk_flags & TENSOR_NOT_REQUIRED) && d2t_meta) {
        n_vocab_out = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
        LLAMA_LOG_INFO("%s: Qwen4 MTP using d2t draft-vocab trim (draft_vocab_size = %lld)\n",
                __func__, (long long) n_vocab_out);
    }

    if (const char * env_vocab_limit = std::getenv("QWEN4_MTP_VOCAB_LIMIT"); env_vocab_limit && env_vocab_limit[0] != '\0') {
        mtp_vocab_limit = kyanite::io::parse_strict_i64(env_vocab_limit, 0, n_vocab_out, "QWEN4_MTP_VOCAB_LIMIT");
    }

    // A standalone MTP draft may omit token_embd.weight (or opt into sharing via SANDRUNE_MTP_SHARE_EMBD=1
    // when an independent output head exists) and reuse the target's token_embd.weight through ctx_other.
    const bool is_mtp_only = ml.load_mtp && (trunk_flags & TENSOR_NOT_REQUIRED);
    const char * share_embd_env = std::getenv("SANDRUNE_MTP_SHARE_EMBD");
    const bool share_embd_opt = share_embd_env && share_embd_env[0] == '1' && share_embd_env[1] == '\0';
    const bool has_output_weight = ml.get_weight(tn(LLM_TENSOR_OUTPUT, "weight").str().c_str()) != nullptr;
    if (is_mtp_only && share_embd_opt && has_output_weight) {
        // Use TENSOR_SKIP so llama_model_loader updates n_created and size_data when token_embd.weight exists in the draft file
        create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED | TENSOR_SKIP);
        tok_embd = nullptr;
        LLAMA_LOG_INFO("%s: SANDRUNE_MTP_SHARE_EMBD=1 skipping draft token_embd.weight load\n", __func__);
    } else {
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab },
                (is_mtp_only && has_output_weight) ? TENSOR_NOT_REQUIRED : 0);
    }

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_NOT_REQUIRED);
    if (output == NULL && tok_embd != NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head; also support packed QK (with separate V) and full packed QKV
            const int64_t n_embd_q  = n_embd_head_k * n_head * 2;
            const int64_t n_embd_qk = n_embd_q + n_embd_k_gqa;
            const std::string qkv_name = tn(LLM_TENSOR_ATTN_QKV, "weight", il).str();
            const auto * qkv_w = ml.get_weight(qkv_name.c_str());
            if (qkv_w && qkv_w->tensor && qkv_w->tensor->ne[1] == n_embd_qk) {
                if (flags & TENSOR_SKIP) {
                    const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                    create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", il), { n_embd, n_embd_qk }, skip | TENSOR_SKIP_IF_VIRTUAL);
                    create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", il), { n_embd, n_embd_v_gqa }, skip);
                    create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   il), { n_embd_q }, skip);
                    create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   il), { n_embd_k_gqa }, skip);
                    create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   il), { n_embd_v_gqa }, skip);
                } else {
                    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", il), { n_embd, n_embd_qk }, flags | TENSOR_SKIP_IF_VIRTUAL);
                    layer.wv   = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", il), { n_embd, n_embd_v_gqa }, flags);
                    layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   il), { n_embd_q },     TENSOR_NOT_REQUIRED);
                    layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   il), { n_embd_k_gqa }, TENSOR_NOT_REQUIRED);
                    layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   il), { n_embd_v_gqa }, TENSOR_NOT_REQUIRED);
                }
            } else {
                create_tensor_qkv(layer, il, n_embd, n_embd_q, n_embd_k_gqa, n_embd_v_gqa, flags);
            }
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

struct llama_model_qwen4exp::mtp_vocab_cache {
    std::mutex              mu;
    bool                    attempted  = false;
    bool                    valid      = false;
    const ggml_tensor *     src_output = nullptr;
    int64_t                 m_vocab    = 0;
    std::string             ids_sha256;
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf; // declared after ctx so backend buffer frees before ggml_free(ctx)
    ggml_tensor *           sub_output = nullptr;
};

llama_model_qwen4exp::llama_model_qwen4exp(const struct llama_model_params & params) :
    llama_model_base(params),
    mtp_vocab_cache_ptr(std::make_unique<mtp_vocab_cache>()) {
}

llama_model_qwen4exp::~llama_model_qwen4exp() = default;

ggml_tensor * llama_model_qwen4exp::get_or_build_mtp_sub_output(
        const std::vector<int32_t> & ids,
        const std::string          & ids_sha256) const {
    if (!mtp_vocab_cache_ptr || ids.empty() || output == nullptr) {
        return nullptr;
    }
    if (no_alloc() || output->data == nullptr) {
        return nullptr;
    }
    if (ggml_n_dims(output) > 2 || output->ne[2] != 1 || output->ne[3] != 1 || !ggml_is_contiguous(output)) {
        return nullptr;
    }
    if (w_scales.get(output) != nullptr || w_scales.get_input(output) != nullptr ||
        hdmd.rot.count(output) > 0 || !loras.empty() ||
        prec_policy.prec_acc.count(output) > 0 || prec_policy.prec_src1.count(output) > 0) {
        return nullptr;
    }

    const int64_t n_embd  = output->ne[0];
    const int64_t n_vocab = output->ne[1];
    const int64_t m_vocab = (int64_t) ids.size();
    if (n_embd <= 0 || n_vocab <= 0 || m_vocab <= 0 || m_vocab >= n_vocab) {
        return nullptr;
    }

    const size_t row_bytes = ggml_row_size(output->type, n_embd);
    if (row_bytes == 0 || (size_t) output->nb[1] != row_bytes) {
        return nullptr;
    }
    if (size_t(m_vocab) > SIZE_MAX / row_bytes) {
        return nullptr;
    }

    ggml_backend_buffer_t src_buf = output->view_src ? output->view_src->buffer : output->buffer;
    if (src_buf == nullptr) {
        return nullptr;
    }

    auto & cache = *mtp_vocab_cache_ptr;
    std::lock_guard<std::mutex> lock(cache.mu);
    if (cache.attempted && cache.src_output == output && cache.m_vocab == m_vocab && cache.ids_sha256 == ids_sha256) {
        return cache.valid ? cache.sub_output : nullptr;
    }

    cache.sub_output = nullptr;
    cache.buf.reset();
    cache.ctx.reset();
    cache.attempted  = true;
    cache.valid      = false;
    cache.src_output = output;
    cache.m_vocab    = m_vocab;
    cache.ids_sha256 = ids_sha256;

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src_buf);
    if (!buft) {
        return nullptr;
    }
    if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft = ggml_backend_dev_buffer_type(dev);
        }
    }
    if (!buft) {
        return nullptr;
    }

    for (int64_t k = 0; k < m_vocab; ++k) {
        if (ids[(size_t) k] < 0 || int64_t(ids[(size_t) k]) >= n_vocab) {
            return nullptr;
        }
    }

    const size_t total_bytes = size_t(m_vocab) * row_bytes;
    std::vector<uint8_t> gathered(total_bytes);

    if (ggml_backend_buffer_is_host(src_buf)) {
        const uint8_t * base = static_cast<const uint8_t *>(output->data);
        for (int64_t k = 0; k < m_vocab; ++k) {
            const int64_t row_id = ids[(size_t) k];
            std::memcpy(gathered.data() + size_t(k) * row_bytes, base + size_t(row_id) * row_bytes, row_bytes);
        }
    } else {
        std::vector<std::pair<int64_t, int64_t>> sorted_rows((size_t) m_vocab);
        for (int64_t k = 0; k < m_vocab; ++k) {
            sorted_rows[(size_t) k] = { int64_t(ids[(size_t) k]), k };
        }
        std::sort(sorted_rows.begin(), sorted_rows.end());

        constexpr size_t kSlabMaxBytes = 64ULL * 1024ULL * 1024ULL;
        int64_t slab_rows = int64_t(kSlabMaxBytes / row_bytes);
        if (slab_rows >= 8) {
            slab_rows &= ~7LL;
        } else {
            slab_rows = std::max<int64_t>(1, slab_rows);
        }
        slab_rows = std::min(slab_rows, n_vocab);

        std::vector<uint8_t> slab(size_t(slab_rows) * row_bytes);
        int64_t slab_row0 = -1;
        int64_t slab_row1 = -1;

        for (const auto & [row_id, dst_idx] : sorted_rows) {
            if (row_id < slab_row0 || row_id >= slab_row1) {
                slab_row0 = (row_id / slab_rows) * slab_rows;
                const int64_t slab_n = std::min(slab_rows, n_vocab - slab_row0);
                slab_row1 = slab_row0 + slab_n;
                ggml_backend_tensor_get(output, slab.data(), size_t(slab_row0) * row_bytes, size_t(slab_n) * row_bytes);
            }
            std::memcpy(
                    gathered.data() + size_t(dst_idx) * row_bytes,
                    slab.data() + size_t(row_id - slab_row0) * row_bytes,
                    row_bytes);
        }
    }

    ggml_init_params init_params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr sub_ctx { ggml_init(init_params) };
    if (!sub_ctx) {
        LLAMA_LOG_WARN("%s: failed to allocate ggml context for cached MTP sub-output; falling back to ggml_get_rows\n", __func__);
        return nullptr;
    }

    ggml_tensor * sub_tensor = ggml_new_tensor_2d(sub_ctx.get(), output->type, n_embd, m_vocab);
    ggml_set_name(sub_tensor, "output_mtp_sfreq.weight");

    ggml_backend_buffer_ptr sub_buf { ggml_backend_alloc_ctx_tensors_from_buft(sub_ctx.get(), buft) };
    if (!sub_buf) {
        LLAMA_LOG_WARN("%s: failed to allocate %s buffer (%.2f MiB) for cached MTP sub-output; falling back to ggml_get_rows\n",
                __func__, ggml_backend_buft_name(buft), double(total_bytes) / (1024.0 * 1024.0));
        return nullptr;
    }

    ggml_backend_buffer_set_usage(sub_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(sub_tensor, gathered.data(), 0, total_bytes);

    cache.ctx        = std::move(sub_ctx);
    cache.buf        = std::move(sub_buf);
    cache.sub_output = sub_tensor;
    cache.valid      = true;

    LLAMA_LOG_INFO("%s: cached quantized MTP sub-output [%s, %" PRId64 " x %" PRId64 "] (%.2f MiB on %s)\n",
            __func__, ggml_type_name(output->type), n_embd, m_vocab,
            double(total_bytes) / (1024.0 * 1024.0), ggml_backend_buft_name(buft));
    return cache.sub_output;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    if (w_norm->type != GGML_TYPE_F32) {
        w_norm = ggml_cast(ctx0, w_norm, GGML_TYPE_F32);
    }
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // keep inject unscaled so build_hc_combine emits scale(1/hc)->sigmoid->scale(2)->dsv4_hc_post (fuses into HC_POST_GATE!)
        lo     = ggml_scale(ctx0, ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0), 1.0f / (float) hc);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = build_lora_mm(w_inject, xn);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid(inject/hc) fuses directly into Vulkan HC_POST_GATE (saves 160 dispatches/step!)
    ggml_tensor * w = ggml_scale(ctx0, inject, 1.0f / (float) hc);
    w = ggml_sigmoid(ctx0, w);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

static bool qwen4_mtp_cache_only(const llama_cparams & cparams, int64_t n_outputs) {
    return cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && n_outputs == 0 &&
           !cparams.training && !cparams.embeddings && !cparams.embeddings_nextn_dev &&
           (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) &&
           std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(),
                        [](bool enabled) { return enabled; });
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * weights = model.tok_embd;
        if (weights == nullptr) {
            GGML_ASSERT(cparams.ctx_other != nullptr);
            weights = llama_get_model(cparams.ctx_other)->tok_embd;
        }
        tok_embd = ggml_get_rows(ctx0, weights, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    const bool kv_only_mtp = qwen4_mtp_cache_only(cparams, n_outputs);
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb, !kv_only_mtp);
    }

    ggml_tensor * inp_pos     = build_inp_pos();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    if (!cur) {
        // KV-only MTP catch-up wrote attention KV + raw/pooled QSA indexer keys; skip attention/FFN/output.
        return;
    }
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    const char * env_vocab_ids_path = std::getenv("QWEN4_MTP_VOCAB_IDS_PATH");
    const int64_t n_vocab           = model.output->ne[1];
    const auto * qwen4_model_lim    = dynamic_cast<const llama_model_qwen4exp *>(&model);
    const int64_t mtp_vocab_limit   = qwen4_model_lim ? qwen4_model_lim->mtp_vocab_limit : 0;
    const bool skip_logits          = cparams.embeddings && pooling_type != LLAMA_POOLING_TYPE_NONE;

    std::vector<int32_t> mtp_vocab_ids;
    std::string          mtp_vocab_sha256;
    if (env_vocab_ids_path && env_vocab_ids_path[0] != '\0') {
        if (!skip_logits &&
            find_fitq2_weight(model.output) == nullptr &&
            qwen4exp_mtp_vocab::load_vocab_ids_cached(env_vocab_ids_path, n_vocab, mtp_vocab_limit, mtp_vocab_ids, &mtp_vocab_sha256) &&
            !mtp_vocab_ids.empty() && (int64_t) mtp_vocab_ids.size() < n_vocab) {
            const int64_t m_vocab = (int64_t) mtp_vocab_ids.size();

            const auto * qwen4_model = dynamic_cast<const llama_model_qwen4exp *>(&model);
            ggml_tensor * cached_sub_output = qwen4_model
                ? qwen4_model->get_or_build_mtp_sub_output(mtp_vocab_ids, mtp_vocab_sha256)
                : nullptr;

            auto vocab_inp = std::make_unique<llm_graph_input_qwen4exp_vocab_ids>(
                    std::move(mtp_vocab_ids), n_vocab, mtp_vocab_limit);
            vocab_inp->ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, m_vocab);
            ggml_set_input(vocab_inp->ids);
            ggml_tensor * ids_tensor = vocab_inp->ids;
            res->add_input(std::move(vocab_inp));

            // Project only the M selected rows of model.output (preferring the pre-gathered
            // quantized sub-matrix in model.output->type to avoid per-step F32 dequantization),
            // then scatter back into [n_vocab, n_outputs] with -INFINITY at excluded positions
            // so softmax, greedy argmax, and rejection sampling never select uncomputed tokens.
            if (cached_sub_output != nullptr) {
                cur = build_lora_mm(cached_sub_output, cur);
            } else {
                ggml_tensor * sub_output = ggml_get_rows(ctx0, model.output, ids_tensor);
                cur = build_lora_mm(sub_output, cur);
            }

            const int64_t n_outputs = cur->ne[1];
            ggml_tensor * logits_full = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
            cur = ggml_set_rows(ctx0, logits_full,
                    ggml_reshape_3d(ctx0, cur,        1,       m_vocab, n_outputs),
                    ggml_reshape_3d(ctx0, ids_tensor, m_vocab, 1,       1));
            cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_outputs);
        } else {
            // Fail closed on invalid QWEN4_MTP_VOCAB_IDS_PATH (or M == n_vocab): compute full vocab logits.
            cur = build_lora_mm(model.output, cur);
        }
    } else if (const int64_t vocab_cap = model.d2t ? 0 : (mtp_vocab_limit > 0 ? mtp_vocab_limit : draft_vocab_cap(n_vocab, 256, true));
               vocab_cap > 0 && vocab_cap < n_vocab) {
        // SP-09: QWEN4_MTP_VOCAB_LIMIT keeps precedence; SANDRUNE_DRAFT_VOCAB_LIMIT / SANDRUNE_VOCAB_SHORTLIST cap active rows.
        cur = build_draft_lm_head(model.output, cur, vocab_cap);
    } else {
        cur = build_lora_mm(model.output, cur);
        if (model.d2t) {
            const int64_t n_draft = cur->ne[0];
            const int64_t n_out   = cur->ne[1];
            const int64_t n_full  = model.vocab.n_tokens();
            GGML_ASSERT(model.d2t->ne[0] == n_draft);
            ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_full, n_out), -INFINITY);
            cur = ggml_set_rows(ctx0, logits,
                    ggml_reshape_3d(ctx0, cur, 1, n_draft, n_out),
                    ggml_reshape_3d(ctx0, model.d2t, n_draft, 1, 1));
            cur = ggml_reshape_2d(ctx0, cur, n_full, n_out);
        }
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        if (compact_desc) {
            mctx->set_compact_kpool(compact_desc, tail_idxs, new_pool_idxs, new_pool_rep, ubatch, new_pool_pos);
        } else {
            mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                                  ubatch, new_pool_pos);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= n_pool            == mctx->get_n_kpool();
        res &= (pool_cells != nullptr) == select_enabled;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= n_group           == (select_enabled ? sel_group(params.cparams, params.ubatch) : 0u);
        res &= (compact_desc != nullptr) == (compact_capable && mctx->can_compact_kpool(params.ubatch));

        return res;
    }

    // length of the cell lists in whole flash attention tiles: n_group times one token's selection, which bounds the
    // union of the group's picked blocks plus each token's own tail. a list then takes the same bytes at every group
    // size, so the prompt-size reserve graph covers them all
    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group) {
        return n_group*GGML_PAD(n_sel, 256);
    }

    // tokens per cell list, 0 for the n_kv-wide mask: flash attention reads only the listed rows, so the other
    // sequences of a unified cache cost nothing
    static uint32_t sel_group(const llama_cparams & cparams, const llama_ubatch & ubatch) {
        if (!cparams.flash_attn || !cparams.fused_kv_rows || !cparams.fused_top_k_mask) {
            return 0;
        }
        return ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : 8;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * compact_desc  = nullptr;
    bool compact_capable        = false;
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    bool     select_enabled = true;
    uint32_t n_pool         = 0;
    uint32_t n_new          = 0; // padded to a stable bound, never below 1
    uint32_t n_sel          = 0;
    uint32_t n_kv           = 0;
    uint32_t n_group        = 0; // see sel_group
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb, bool select) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);
    inp->select_enabled = select;
    inp->n_pool         = n_pool;

    inp->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    if (select) {
        const bool compact_enabled = ggml_qsa_compact_device_enabled();
        if (compact_enabled && kpool == qsa_compact_pools::width &&
                n_tokens <= qsa_compact_pools::token_limit && model.n_gpu_layers() > hparams.n_layer_all) {
            ggml_backend_dev_t dev = model.dev_layer(0);
            bool colocated = dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
            for (int il = 1; colocated && il < hparams.n_layer_all; ++il) {
                colocated = model.dev_layer(il) == dev;
            }
            if (colocated) {
                const auto compact = qsa_graph_expand(ctx0, n_pool, n_tokens);
                ggml_tensor * indices = compact.members->view_src;
                inp->compact_capable = ggml_backend_dev_supports_op(dev, indices) &&
                                       ggml_backend_dev_supports_op(dev, compact.mask);
                if (inp->compact_capable && mctx_hyb->can_compact_kpool(ubatch)) {
                    inp->compact_desc = compact.descriptor;
                    inp->pool_cells   = compact.representatives;
                    inp->pool_idxs    = compact.members;
                    inp->pool_mask    = compact.mask;
                    cb(indices, "qsa_compact_indices", 0);
                    cb(inp->pool_mask, "qsa_compact_mask", 0);
                }
            }
        }
        if (!inp->compact_desc) {
            inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
            inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
            inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
            ggml_set_input(inp->pool_cells);
            ggml_set_input(inp->pool_idxs);
            ggml_set_input(inp->pool_mask);
        }
        inp->tail_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
        ggml_set_input(inp->tail_idxs);

        // set_input fills them all, so keep them allocated even when no op reads them
        ggml_build_forward_expand(gf, inp->pool_cells);
        ggml_build_forward_expand(gf, inp->pool_idxs);
        ggml_build_forward_expand(gf, inp->pool_mask);
        ggml_build_forward_expand(gf, inp->tail_idxs);
    }

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel   = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;
    inp->n_group = select ? llm_graph_input_kpool::sel_group(cparams, ubatch) : 0;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// the cells that ggml_top_k_mask keeps, as one list per group of n_group rows for ggml_flash_attn_ext_rows
// internal op "ggml_internal_top_k_rows", implemented in CPU, CUDA, and Vulkan
static ggml_tensor * qsa_top_k_rows(
        ggml_context * ctx,
         ggml_tensor * top_k,
         ggml_tensor * score,
         ggml_tensor * blocks,
         ggml_tensor * extra,
             int64_t   n_kv,
             int64_t   n_res,
             int64_t   n_group,
           ggml_type   type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32);
    GGML_ASSERT(blocks->type == GGML_TYPE_I32 && extra->type == GGML_TYPE_I32);
    GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    GGML_ASSERT(blocks->ne[1] == score->ne[0] && blocks->ne[2] == 1 && blocks->ne[3] == 1);
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    // a group marks its rows in the bits of one 32-bit word per pick
    GGML_ASSERT(n_group >= 1 && n_group <= 32);
    GGML_ASSERT(n_res >= std::min(blocks->ne[1], n_group*top_k->ne[0])*blocks->ne[0] + n_group*extra->ne[0]);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));

    return res;
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
// returns the selection mask over the n_kv cells, or with row lists (inp_kpool->n_group > 0) the mask of each row
// over its group's list, and sets *sel_rows to the lists
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->n_pool;
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // Pooling precedes norm and rotation, so the raw key gets neither.
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * cache_row = k_raw;
    if (!mctx_hyb->uses_ordinal_pools()) {
        ggml_tensor * pzero = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        cache_row = ggml_concat(ctx0, k_raw, pzero, 0);
    }
    ggml_tensor * packed = ggml_reshape_3d(ctx0, cache_row, cache_row->ne[0], 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    static const bool fused_mean = ggml_qsa_env_flag("SANDRUNE_QSA_FUSED_POOL_MEAN", "QWEN4OP_QSA_FUSED_POOL_MEAN");
    ggml_tensor * pooled_new = fused_mean ?
        kpool_cache.mean_key_gate(inp_kpool->new_pool_idxs, model.dev_layer(il)) : nullptr;
    if (!pooled_new) {
        // pool only the blocks this ubatch completes or regroups
        ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
        rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

        // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
        for (int64_t i = 0; i < kpool; ++i) {
            ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
            pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
        }
        pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    }
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then score all n_pool of them
    ggml_tensor * stored = kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep);
    ggml_build_forward_expand(gf, stored);
    if (!sel_rows) {
        // KV-only draft catch-up: raw/pooled writes above are persistent; query scoring is transient.
        return nullptr;
    }

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = nullptr;
    static const bool direct       = ggml_qsa_env_flag("SANDRUNE_QSA_DIRECT",     "QWEN4OP_QSA_DIRECT");
    static const bool direct_shape = ggml_qsa_env_flag("SANDRUNE_QSA_SCAN_SHAPE", "QWEN4OP_QSA_SCAN_SHAPE");
    if (direct && direct_shape && inp_kpool->compact_desc && mctx_hyb->uses_ordinal_pools() &&
            n_tokens <= 4 && idx_dim == 128 && n_idx_h == 4) {
        ggml_tensor * args[] = { q, stored, weights, inp_kpool->compact_desc };
        ggml_tensor * candidate = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_pool, n_tokens, 1, 1,
                                                 args, 4, nullptr, GGML_N_TASKS_MAX, qsa_decode_scan_shape_op);
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (dev && ggml_backend_dev_supports_op(dev, candidate)) {
            score = candidate;
        }
    }
    if (!score && direct && n_tokens <= 4 && idx_dim == 128 && n_idx_h == 4) {
        ggml_tensor * args[] = { q, stored, weights, inp_kpool->pool_mask, inp_kpool->pool_cells };
        ggml_tensor * candidate = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_pool, n_tokens, 1, 1,
                                                 args, 5, nullptr, GGML_N_TASKS_MAX, qsa_decode_scan_op);
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (dev && ggml_backend_dev_supports_op(dev, candidate)) {
            score = candidate;
        }
    }
    if (!score) {
        ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
        cb(pooled, "indexer_k", il);
        score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    }
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

        *sel_rows = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32); // [n_res, n_groups]
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, type_mask); // [n_res, n_groups*n_group]
        cb(sel, "indexer_sel", il);

        // probed with the row-list attention: a backend without the op keeps the mask path
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});

        return sel;
    }

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps, or over the per-token lists of sel_rows.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = nullptr;
    if (sel_rows) {
        // one slice per group of tokens over the group's list of cells, K/V are shared by the slices
        const int64_t n_group  = sel->ne[1]/sel_rows->ne[1];
        const int64_t n_toks   = q->ne[2];
        GGML_ASSERT(k->ne[3] == 1 && sel->ne[1] == n_group*sel_rows->ne[1]);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_group, 1, sel_rows->ne[1]);
        cb(sel, "kq_mask_qsa", il);

        // pad the queries to whole groups, the padding rows see no cells and are dropped
        q = ggml_pad(ctx0, q, 0, 0, n_group*sel_rows->ne[1] - n_toks, 0);
        cb(q, "q_qsa", il);

        cur = build_attn_mha(q, k, v, sel, sel_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_toks, cur->nb[1], 0);
    } else {
        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa     = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;
    const bool kv_only = il == (int) hparams.n_layer() && qwen4_mtp_cache_only(cparams, n_outputs);

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, kv_only ? nullptr : &sel_rows, il) : nullptr;

    // Qwen3Next/Qwen4 full attention: supports separate wq/wk/wv, packed QK (wqkv + separate wv), or full packed QKV (wqkv only).
    // wq (or the leading n_embd_q columns of wqkv) outputs query + gate interleaved per head.
    const int64_t n_embd_q = n_embd_head * n_head * 2;
    const int64_t n_embd_k = n_embd_head * n_head_kv;
    const int64_t n_embd_v = n_embd_head * n_head_kv;

    ggml_tensor * Qcur_full = nullptr;
    ggml_tensor * Kcur      = nullptr;
    ggml_tensor * Vcur      = nullptr;
    if (model.layers[il].wqkv) {
        ggml_tensor * qkv_cur = build_lora_mm(model.layers[il].wqkv, cur);
        cb(qkv_cur, "QKVcur", il);
        const size_t elem_sz = ggml_element_size(qkv_cur);
        Qcur_full = ggml_view_2d(ctx0, qkv_cur, n_embd_q, n_tokens, qkv_cur->nb[1], 0);
        Kcur      = ggml_view_2d(ctx0, qkv_cur, n_embd_k, n_tokens, qkv_cur->nb[1], elem_sz * n_embd_q);
        if (model.layers[il].wv) {
            Vcur = build_lora_mm(model.layers[il].wv, cur);
        } else {
            GGML_ASSERT(qkv_cur->ne[0] == n_embd_q + n_embd_k + n_embd_v);
            Vcur = ggml_view_2d(ctx0, qkv_cur, n_embd_v, n_tokens, qkv_cur->nb[1], elem_sz * (n_embd_q + n_embd_k));
        }
        cb(Qcur_full, "Qcur_full", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    } else {
        Qcur_full = build_lora_mm(model.layers[il].wq, cur); // [ (n_embd_head * 2) * n_head, n_tokens ]
        cb(Qcur_full, "Qcur_full", il);
        Kcur = build_lora_mm(model.layers[il].wk, cur);
        cb(Kcur, "Kcur", il);
        Vcur = build_lora_mm(model.layers[il].wv, cur);
        cb(Vcur, "Vcur", il);
    }

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        Qcur_full->nb[1], 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_view_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens,
        ggml_element_size(Kcur) * n_embd_head,
        Kcur->nb[1], 0);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        Qcur_full->nb[1],
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_view_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens,
        ggml_element_size(Vcur) * n_embd_head,
        Vcur->nb[1], 0);
    if (!ggml_is_contiguous(Vcur)) {
        Vcur = ggml_cont(ctx0, Vcur);
    }

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    if (kv_only) {
        if (inp->self_k_rot[il]) {
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot[il]);
        }
        if (inp->self_v_rot[il]) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot[il]);
        }
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, inp->mctx->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, inp->mctx->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
        return nullptr;
    }

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    // sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens &&
               (model.ple_cache == nullptr || emb_buf != nullptr);
    }

    ggml_tensor * rows    = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * emb_buf = nullptr;   // [ple_head_dim, ple_n_heads * n_tokens] when model.ple_cache is active

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<int32_t>     seq_idx;
    std::vector<uint8_t>     gather_scratch;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    if (model.ple_cache != nullptr) {
        GGML_ASSERT(emb_buf != nullptr);
        const size_t row_bytes   = model.ple_cache->row_bytes();
        const size_t total_bytes = idx.size() * row_bytes;
        GGML_ASSERT(total_bytes == ggml_nbytes(emb_buf));
        gather_scratch.resize(total_bytes);
        if (!model.ple_cache->gather_rows(idx.data(), idx.size(), gather_scratch.data(), /*reject_out_of_range=*/ true)) {
            throw std::runtime_error("llama_ple_cache: failed to gather PLE rows");
        }
        ggml_backend_tensor_set(emb_buf, gather_scratch.data(), 0, total_bytes);

        seq_idx.resize(idx.size());
        for (size_t i = 0; i < seq_idx.size(); ++i) {
            seq_idx[i] = static_cast<int32_t>(i);
        }
        ggml_backend_tensor_set(rows, seq_idx.data(), 0, seq_idx.size() * ggml_element_size(rows));
        return;
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;

    ggml_tensor * emb_src = model.per_layer_tok_embd;
    if (model.ple_cache != nullptr) {
        ple_inp->emb_buf = ggml_new_tensor_2d(ctx0, model.per_layer_tok_embd->type,
                                              hparams.ple_head_dim, n_heads * n_tokens);
        ggml_set_input(ple_inp->emb_buf);
        emb_src = ple_inp->emb_buf;
    }

    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, emb_src, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        if (w->type != GGML_TYPE_F32) {
            w = ggml_cast(ctx0, w, GGML_TYPE_F32);
        }
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * conv_out;
    if (cparams.fused_conv_2d_dw) {
        // each channel is an image of one row, so the direct depthwise conv does the whole convolution in one op
        ggml_tensor * img = ggml_reshape_4d(ctx0, padded, padded->ne[0], 1, hc_dim, n_seqs);
        ggml_tensor * knl = ggml_reshape_4d(ctx0, w, kern, 1, 1, hc_dim);
        ggml_tensor * y   = ggml_conv_2d_dw_direct(ctx0, knl, img, 1, 1, 0, 0, dil, 1);
        res->add_fused_node({LLM_FUSED_OP_CONV_2D_DW, y, il});

        // [n_seq_tokens, hc_dim, n_seqs] -> [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, y, n_seq_tokens, hc_dim, n_seqs)));
    } else {
        // Keep the elementwise path on devices without support for this kernel type.
        if (w->type != GGML_TYPE_F32) {
            w = ggml_cast(ctx0, w, GGML_TYPE_F32);
        }

        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        // Elementwise mul + sum_rows along ne[0]=kern avoids 64x64 tiled GEMM overhead on m=1,k=4,batch=8192
        ggml_tensor * y = ggml_sum_rows(ctx0, ggml_mul(ctx0, x, w));
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
