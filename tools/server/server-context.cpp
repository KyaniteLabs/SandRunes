#include "server-context.h"
#include "src/llama-oecp-tokenizer.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-checkpoint-policy.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-block-sparse-attn.h"
#include "server-kv-crosslayer.h"
#include "server-kv-evict.h"
#include "server-kv-head-alloc.h"
#include "server-kv-paged-offload.h"
#include "server-mla-latent.h"
#include "server-prefix-index.h"
#include "server-sandrune-fsm.h"
#include "server-shared-prefix.h"
#include "server-slot-sched.h"
#include "server-spec-sched.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "oecp.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "../../src/models/sandrune_io.hpp"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cinttypes>
#include <cstdio>
#include <deque>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <filesystem>
#include <random>
#include <unordered_map>
#include <utility>
#include <fstream>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    int32_t n_spec_max = common_speculative_n_max(&params.speculative);
    if (n_spec_max == 0) {
        common_speculative_tier23_config t23_cfg;
        std::string t23_err;
        if (common_speculative_load_tier23_config(t23_cfg, t23_err) &&
            (t23_cfg.loop_draft || t23_cfg.self_spec)) {
            n_spec_max = params.speculative.draft.n_max > 0 ? params.speculative.draft.n_max : 4;
        }
    }
    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, n_spec_max);

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

static bool sandrune_has_control_chars(const std::string & s) {
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7fu) {
            return true;
        }
    }
    return false;
}

static bool sandrune_parse_strict_bool01_env(const char * name, bool & out, std::string & err) {
    out = false;
    const char * raw = std::getenv(name);
    if (raw == nullptr) {
        return true;
    }
    if (raw[0] == '\0') {
        err = std::string("invalid ") + name + "='' (expected '0' or '1')";
        return false;
    }
    const std::string s(raw);
    if (sandrune_has_control_chars(s)) {
        err = std::string(name) + " contains control characters";
        return false;
    }
    if (s == "0") {
        out = false;
        return true;
    }
    if (s == "1") {
        out = true;
        return true;
    }
    err = std::string("invalid ") + name + "='" + s + "' (expected '0' or '1')";
    return false;
}

static bool sandrune_parse_snapshot_max_mib_env(size_t & out_bytes, std::string & err) {
    static constexpr size_t k_default_mib = 128;
    static constexpr size_t k_max_mib     = 65536;
    out_bytes = k_default_mib * 1024ull * 1024ull;
    const char * raw = std::getenv("SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB");
    if (raw == nullptr) {
        return true;
    }
    const std::string s(raw);
    if (s.empty() || sandrune_has_control_chars(s)) {
        err = "invalid SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB (must be positive integer MiB)";
        return false;
    }
    for (char c : s) {
        if (c < '0' || c > '9') {
            err = "invalid SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB='" + s + "' (expected digits only)";
            return false;
        }
    }
    size_t mib = 0;
    try {
        mib = static_cast<size_t>(kyanite::io::parse_strict_i32(s.c_str(), 1, static_cast<int32_t>(k_max_mib), "SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB"));
    } catch (const std::exception &) {
        err = "invalid SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB='" + s + "' (expected 1.." + std::to_string(k_max_mib) + ")";
        return false;
    }
    out_bytes = mib * 1024ull * 1024ull;
    return true;
}

// SV-10: strict digits-only size env parser (value in [1, max_value]).
static bool sandrune_parse_svr10_size_env(
        const char * name, size_t default_value, size_t max_value, size_t & out, std::string & err) {
    out = default_value;
    const char * raw = std::getenv(name);
    if (raw == nullptr) {
        return true;
    }
    const std::string s(raw);
    if (s.empty() || sandrune_has_control_chars(s)) {
        err = std::string("invalid ") + name + " (must be a positive integer)";
        return false;
    }
    for (char c : s) {
        if (c < '0' || c > '9') {
            err = std::string("invalid ") + name + "='" + s + "' (expected digits only)";
            return false;
        }
    }
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(s);
    } catch (const std::exception &) {
        err = std::string("invalid ") + name + "='" + s + "'";
        return false;
    }
    if (parsed < 1 || parsed > max_value) {
        err = std::string("invalid ") + name + "='" + s + "' (expected 1.." + std::to_string(max_value) + ")";
        return false;
    }
    out = static_cast<size_t>(parsed);
    return true;
}

#ifndef _WIN32
static bool sandrune_check_dir_file_nonblocking(int dir_fd, const char * filename, std::string & err) {
    int fd = -1;
    do {
        fd = openat(dir_fd, filename, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd >= 0) {
        struct stat st = {};
        const bool ok_stat = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
        close(fd);
        if (!ok_stat) {
            err = std::string("SANDRUNE_PREFIX_INDEX_DIR/") + filename + " must be a regular file";
            return false;
        }
        return true;
    }
    if (errno == ENOENT) {
        return true;
    }
    if (errno == ELOOP) {
        err = std::string("SANDRUNE_PREFIX_INDEX_DIR/") + filename + " must not be a symlink";
    } else {
        err = std::string("SANDRUNE_PREFIX_INDEX_DIR/") + filename + " cannot be inspected: " + std::strerror(errno);
    }
    return false;
}

// Returns 1 if regular file exists and passed checks, 0 on ENOENT, -1 on any error (symlink/FIFO/etc).
static int sandrune_probe_regular_file_nonblocking(const std::filesystem::path & path, std::string & err) {
    int fd = -1;
    do {
        fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        if (errno == ENOENT) {
            return 0;
        }
        if (errno == ELOOP) {
            err = "file must not be a symlink";
        } else {
            err = std::strerror(errno);
        }
        return -1;
    }
    struct stat st = {};
    const bool ok_stat = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
    close(fd);
    if (!ok_stat) {
        err = "path is not a regular file";
        return -1;
    }
    return 1;
}
#endif

static bool sandrune_parse_prefix_index_dir_env(std::string & out_dir, std::string & err) {
    out_dir.clear();
    const char * raw = std::getenv("SANDRUNE_PREFIX_INDEX_DIR");
    if (raw == nullptr) {
        return true;
    }
    if (raw[0] == '\0') {
        err = "SANDRUNE_PREFIX_INDEX_DIR must not be empty";
        return false;
    }
    const std::string s(raw);
    if (sandrune_has_control_chars(s)) {
        err = "SANDRUNE_PREFIX_INDEX_DIR contains control characters";
        return false;
    }
    if (s.find("..") != std::string::npos) {
        err = "SANDRUNE_PREFIX_INDEX_DIR must not contain '..'";
        return false;
    }

    // Strip trailing slashes carefully while preserving root "/".
    std::string cleaned = s;
    while (cleaned.size() > 1 && cleaned.back() == '/') {
        cleaned.pop_back();
    }

#ifdef _WIN32
    std::error_code ec;
    const std::filesystem::path dir_path(cleaned);
    const auto st = std::filesystem::symlink_status(dir_path, ec);
    if (ec) {
        err = "SANDRUNE_PREFIX_INDEX_DIR cannot be inspected: " + ec.message();
        return false;
    }
    if (std::filesystem::is_symlink(st)) {
        err = "SANDRUNE_PREFIX_INDEX_DIR must not be a symlink";
        return false;
    }
    if (!std::filesystem::is_directory(st)) {
        err = "SANDRUNE_PREFIX_INDEX_DIR must be an existing directory";
        return false;
    }
    for (const char * fname : { "prefix-index.bin", "prefix-index.meta" }) {
        const std::filesystem::path idx_path = dir_path / fname;
        const auto idx_st = std::filesystem::symlink_status(idx_path, ec);
        if (!ec) {
            if (std::filesystem::is_symlink(idx_st)) {
                err = std::string("SANDRUNE_PREFIX_INDEX_DIR/") + fname + " must not be a symlink";
                return false;
            }
            if (!std::filesystem::is_regular_file(idx_st)) {
                err = std::string("SANDRUNE_PREFIX_INDEX_DIR/") + fname + " must be a regular file";
                return false;
            }
        }
    }
#else
    // Walk every directory component from root/cwd with O_NOFOLLOW | O_DIRECTORY
    // so symlinked ancestor directories and leaf symlinks are both rejected.
    const bool is_abs = !cleaned.empty() && cleaned[0] == '/';
    int cur_fd = -1;
    do {
        cur_fd = open(is_abs ? "/" : ".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    } while (cur_fd < 0 && errno == EINTR);
    if (cur_fd < 0) {
        err = std::string("SANDRUNE_PREFIX_INDEX_DIR cannot open root/cwd: ") + std::strerror(errno);
        return false;
    }

    size_t pos = is_abs ? 1 : 0;
    while (pos < cleaned.size()) {
        while (pos < cleaned.size() && cleaned[pos] == '/') {
            ++pos;
        }
        if (pos >= cleaned.size()) {
            break;
        }
        const size_t end = cleaned.find('/', pos);
        const std::string comp = cleaned.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        pos = (end == std::string::npos) ? cleaned.size() : end + 1;
        if (comp.empty() || comp == ".") {
            continue;
        }
        if (comp == "..") {
            close(cur_fd);
            err = "SANDRUNE_PREFIX_INDEX_DIR must not contain '..'";
            return false;
        }
        int next_fd = -1;
        do {
            next_fd = openat(cur_fd, comp.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        } while (next_fd < 0 && errno == EINTR);
        if (next_fd < 0) {
            const int saved_errno = errno;
            close(cur_fd);
            if (saved_errno == ELOOP) {
                err = "SANDRUNE_PREFIX_INDEX_DIR contains a symlink component: " + comp;
            } else if (saved_errno == ENOTDIR) {
                err = "SANDRUNE_PREFIX_INDEX_DIR contains a non-directory component: " + comp;
            } else {
                err = "SANDRUNE_PREFIX_INDEX_DIR component '" + comp + "' cannot be opened: " + std::strerror(saved_errno);
            }
            return false;
        }
        close(cur_fd);
        cur_fd = next_fd;
    }

    const bool bin_ok  = sandrune_check_dir_file_nonblocking(cur_fd, "prefix-index.bin", err);
    const bool meta_ok = bin_ok && sandrune_check_dir_file_nonblocking(cur_fd, "prefix-index.meta", err);
    close(cur_fd);
    if (!bin_ok || !meta_ok) {
        return false;
    }
#endif
    out_dir = cleaned;
    return true;
}

static bool sandrune_read_model_meta_i32(const llama_model * model, const std::string & key, int32_t & out) {
    char buf[64] = {};
    const int32_t len = llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf));
    if (len <= 0) {
        return false;
    }
    try {
        out = kyanite::io::parse_strict_i32(buf, 0, std::numeric_limits<int32_t>::max(), key.c_str());
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

static bool sandrune_map_ggml_kv_dtype(enum ggml_type t, server_kv_crosslayer::kv_cache_dtype & out) {
    switch (t) {
        case GGML_TYPE_F32:    out = server_kv_crosslayer::kv_cache_dtype::F32;    return true;
        case GGML_TYPE_F16:    out = server_kv_crosslayer::kv_cache_dtype::F16;    return true;
        case GGML_TYPE_BF16:   out = server_kv_crosslayer::kv_cache_dtype::BF16;   return true;
        case GGML_TYPE_Q8_0:   out = server_kv_crosslayer::kv_cache_dtype::Q8_0;   return true;
        case GGML_TYPE_Q4_0:   out = server_kv_crosslayer::kv_cache_dtype::Q4_0;   return true;
        case GGML_TYPE_Q4_1:   out = server_kv_crosslayer::kv_cache_dtype::Q4_1;   return true;
        case GGML_TYPE_Q5_0:   out = server_kv_crosslayer::kv_cache_dtype::Q5_0;   return true;
        case GGML_TYPE_Q5_1:   out = server_kv_crosslayer::kv_cache_dtype::Q5_1;   return true;
        case GGML_TYPE_IQ4_NL: out = server_kv_crosslayer::kv_cache_dtype::IQ4_NL; return true;
        default:               return false;
    }
}

static void sandrune_fill_token_key_feature(
        llama_token          tok,
        uint32_t             pos,
        size_t               head_dim,
        std::vector<float> & out) {
    out.resize(head_dim);
    const double tok_angle = static_cast<double>(static_cast<uint32_t>(tok) % 65521u) * 0.03141592653589793;
    const double pos_angle = static_cast<double>(pos % 4096u) * 0.0005;
    for (size_t d = 0; d < head_dim; ++d) {
        const double freq  = 1.0 + static_cast<double>(d & 31u) * 0.25;
        const double phase = tok_angle * freq + pos_angle;
        const double val   = ((d & 1u) == 0u) ? std::sin(phase) : std::cos(phase);
        out[d] = static_cast<float>(val);
    }
}

static uint64_t sandrune_fnv1a_page_hash(const llama_tokens & toks, size_t start, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t v = static_cast<uint32_t>(toks[start + i]);
        h ^= static_cast<uint64_t>(v & 0xffu);
        h *= 1099511628211ULL;
        h ^= static_cast<uint64_t>((v >> 8) & 0xffu);
        h *= 1099511628211ULL;
        h ^= static_cast<uint64_t>((v >> 16) & 0xffu);
        h *= 1099511628211ULL;
        h ^= static_cast<uint64_t>((v >> 24) & 0xffu);
        h *= 1099511628211ULL;
    }
    return h;
}

static double sandrune_compute_logit_entropy_nats(llama_context * ctx, int32_t tok_idx) {
    if (ctx == nullptr) {
        return -1.0;
    }
    const llama_model * model = llama_get_model(ctx);
    if (model == nullptr) {
        return -1.0;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
        return -1.0;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        return -1.0;
    }
    const float * logits = llama_get_logits_ith(ctx, tok_idx);
    if (logits == nullptr) {
        return -1.0;
    }
    double max_l = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double l = static_cast<double>(logits[i]);
        if (!std::isfinite(l)) {
            return -1.0;
        }
        if (l > max_l) {
            max_l = l;
        }
    }
    if (!std::isfinite(max_l)) {
        return -1.0;
    }
    double sum_exp   = 0.0;
    double sum_l_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double shifted = static_cast<double>(logits[i]) - max_l;
        const double e       = std::exp(shifted);
        sum_exp   += e;
        sum_l_exp += shifted * e;
    }
    if (!std::isfinite(sum_exp) || sum_exp <= 0.0 || !std::isfinite(sum_l_exp)) {
        return -1.0;
    }
    const double h = std::log(sum_exp) - (sum_l_exp / sum_exp);
    if (!std::isfinite(h)) {
        return -1.0;
    }
    return h < 0.0 ? 0.0 : h;
}

static double sandrune_compute_token_entropy_nats(const llama_tokens & toks, size_t start, size_t count) {
    if (count == 0) {
        return 0.0;
    }
    std::unordered_map<llama_token, size_t> freq;
    freq.reserve(std::min<size_t>(count, 128));
    for (size_t i = 0; i < count; ++i) {
        freq[toks[start + i]] += 1;
    }
    const double inv_n = 1.0 / static_cast<double>(count);
    double h = 0.0;
    for (const auto & kv : freq) {
        const double p = static_cast<double>(kv.second) * inv_n;
        if (p > 0.0) {
            h -= p * std::log(p);
        }
    }
    if (!std::isfinite(h) || h < 0.0) {
        return 0.0;
    }
    return h;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
    SLOT_STATE_PREEMPTED,  // KV cells freed because the cache was full
};

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    // remove the entries of a slot from index `from` on, only for slots that feed tokens, not embeddings
    void remove_slot(int32_t id_slot, int32_t from) {
        tokens.erase(std::remove_if(tokens.begin() + from, tokens.end(), [&](const auto & t) {
            GGML_ASSERT(t.id_slot != id_slot || t.i_embd < 0);
            return t.id_slot == id_slot;
        }), tokens.end());
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    // MiniCPM5 .kloop v3 tier index owning this slot (-1 when inactive)
    int32_t kloop_plan_index = -1;

    // SV-05: suppresses speculative drafting for this step (0-grant or deferred slot)
    bool spec_draft_suppressed = false;
    // SV-05: temporary per-step draft length cap (-1 = inactive)
    int32_t sandrune_spec_draft_cap = -1;
    // KV-03: captured prefill logit entropy in nats (< 0 when not captured)
    double sandrune_prefill_entropy_nats = -1.0;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec = nullptr;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    bool spec_prompt_text_only = false;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    // KV preemption: bundled into an optional snapshot so fields cannot desynchronize
    // the checkpoints stay valid, the recompute makes the same tokens
    struct preempt_snapshot {
        llama_tokens tokens;
        decltype(server_prompt::checkpoints) checkpoints;
        slot_state   state = SLOT_STATE_IDLE;
        uint64_t     epoch = 0;
    };
    std::optional<preempt_snapshot> preempt;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        const int64_t t_start = ggml_time_us();

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;
        spec_prompt_text_only = false;
        spec_draft_suppressed = false;
        sandrune_spec_draft_cap = -1;
        sandrune_prefill_entropy_nats = -1.0;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        preempt.reset();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        if (ctx_tgt) {
            llama_set_sampler(ctx_tgt, id, nullptr);
        }

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && ctx_tgt == other_slot.ctx_tgt
            && kloop_plan_index == other_slot.kloop_plan_index
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool constrained_sampling() const {
        return task && (!common_grammar_value(task->params.sampling.grammar).empty() ||
                        !task->params.sampling.forbidden_tool_markers.empty());
    }

    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f && !constrained_sampling();
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        if (sandrune_spec_draft_cap >= 0) {
            n_draft_max = std::min(n_draft_max, sandrune_spec_draft_cap);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

static const char * sandrune_getenv_with_legacy(const char * primary, const char * legacy) {
    return kyanite::io::getenv_with_legacy(primary, legacy, [](const char * p, const char * l, bool conflict) {
        if (conflict) {
            SRV_WRN("conflicting env vars %s and legacy %s; using %s\n", p, l, p);
        } else {
            SRV_WRN("legacy env var %s is deprecated; use %s instead\n", l, p);
        }
    });
}

struct server_context_impl {
    const bool sandrune_spec_prompt_view = [] {
        const char * flag = sandrune_getenv_with_legacy("SANDRUNE_SPEC_PROMPT_VIEW", "QWEN4OP_SPEC_PROMPT_VIEW");
        if (flag == nullptr || flag[0] == '\0') {
            return true;
        }
        if (flag[0] == '0' && flag[1] == '\0') {
            return false;
        }
        return flag[0] == '1' && flag[1] == '\0';
    }();
    const bool sandrune_spec_prompt_timing = [] {
        const char * flag = sandrune_getenv_with_legacy("SANDRUNE_SPEC_PROMPT_TIMING", "QWEN4OP_SPEC_PROMPT_TIMING");
        return flag && flag[0] == '1' && flag[1] == '\0';
    }();
    uint64_t sandrune_spec_prompt_rounds = 0;
    uint64_t sandrune_spec_prompt_copies = 0;
    uint64_t sandrune_spec_prompt_tokens = 0;
    int64_t sandrune_spec_prompt_us = 0;

    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    llama_oecp_tokenizer oecp_tokenizer;

    void cache_oecp_meta() {
        oecp_tokenizer = {};
        if (vocab && !oecp_tokenizer.init(vocab)) {
            SRV_WRN("%s", "OECP tokenizer probe unavailable\n");
        }
    }

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (sandrune_spec_prompt_timing) {
            SRV_INF("SANDRUNE_SPEC_PROMPT_VIEW active=%d rounds=%" PRIu64 " copies=%" PRIu64
                    " tokens=%" PRIu64 " select_us=%" PRId64 "\n",
                    int(sandrune_spec_prompt_view), sandrune_spec_prompt_rounds, sandrune_spec_prompt_copies,
                    sandrune_spec_prompt_tokens, sandrune_spec_prompt_us);
        }
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

    json get_sandrune_multipliers() const {
        std::lock_guard<std::mutex> lock(sandrune_props_mtx);
        json out = sandrune_multipliers_snapshot;
        out["counters"]["sv07_groups_coalesced"]             = sandrune_sv07_groups_coalesced.load(std::memory_order_relaxed);
        out["counters"]["sv07_children_attached"]            = sandrune_sv07_children_attached.load(std::memory_order_relaxed);
        out["counters"]["sv07_saved_prefill_tokens"]         = sandrune_sv07_saved_prefill_tokens.load(std::memory_order_relaxed);
        out["counters"]["spec_sched_batches"]                = sandrune_spec_sched_batches.load(std::memory_order_relaxed);
        out["counters"]["spec_sched_verify_groups"]          = sandrune_spec_sched_verify_groups.load(std::memory_order_relaxed);
        out["counters"]["spec_sched_clamped_slots"]          = sandrune_spec_sched_clamped_slots.load(std::memory_order_relaxed);
        out["counters"]["spec_sched_tokens_clamped"]         = sandrune_spec_sched_tokens_clamped.load(std::memory_order_relaxed);
        out["counters"]["spec_sched_verify_batches_ordered"] = sandrune_spec_sched_verify_batches_ordered.load(std::memory_order_relaxed);
        out["counters"]["spec_sched_ubatch_splits_avoided"]  = sandrune_spec_sched_ubatch_splits_avoided.load(std::memory_order_relaxed);
        const auto kv06 = sandrune_kv_paged_offload.stats();
        out["counters"]["kv_paged_demotions_to_nvme"]        = kv06.demotions_to_nvme;
        out["counters"]["kv_paged_promotions_from_nvme"]     = kv06.promotions_from_nvme;
        out["counters"]["kv_paged_nvme_bytes_written"]       = kv06.nvme_bytes_written;
        out["counters"]["kv_paged_nvme_bytes_read"]          = kv06.nvme_bytes_read;
        out["counters"]["kv_paged_nvme_evictions"]           = kv06.nvme_evictions;
        out["counters"]["kv_paged_nvme_entries"]             = kv06.nvme_entries;
        return out;
    }

    void sandrune_record_sv07(size_t groups, size_t children, size_t saved_tokens) {
        sandrune_sv07_groups_coalesced.fetch_add(groups, std::memory_order_relaxed);
        sandrune_sv07_children_attached.fetch_add(children, std::memory_order_relaxed);
        sandrune_sv07_saved_prefill_tokens.fetch_add(saved_tokens, std::memory_order_relaxed);
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    // Opt-in MiniCPM5 .kloop v3 auto-routing pool (unused for stock, v2, and fixed v3)
    bool                                 kloop_v3_auto_active = false;
    std::unique_ptr<common_threadpools>  kloop_threadpools;
    llama_context_ptr                    kloop_probe_ctx;
    std::vector<llama_context_ptr>       kloop_tier_ctxs;
    std::vector<common_batch>            kloop_tier_views;
    std::vector<std::array<uint8_t, 32>> kloop_tier_digests;
    std::vector<uint64_t>                kloop_tier_slot_releases;
    size_t                               kloop_tier_cursor = 0;
    uint64_t                             kloop_n_probes    = 0;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    // opt-in Tier 1-3 server wiring state (all default off; zero behavior change when unset)
    sandrune_server_fsm::multiplier_fsm sandrune_fsm;

    bool sandrune_opt_radix_prefix     = false;
    bool sandrune_opt_cache_sched      = false;
    bool sandrune_opt_prefix_snapshots = false;
    bool sandrune_opt_spec_sched       = false;
    bool sandrune_opt_kv_head_alloc    = false;
    bool sandrune_opt_kv_evict         = false;
    bool sandrune_opt_block_sparse       = false;
    bool sandrune_opt_block_sparse_prune = false;
    bool sandrune_opt_mla_latent         = false;
    bool sandrune_opt_kv_crosslayer      = false;

    static constexpr size_t   k_sandrune_min_auto_prefix_tokens    = 32;
    static constexpr size_t   k_sandrune_auto_prefix_block_size    = 16;
    static constexpr uint64_t k_sandrune_prefix_index_max_bytes    = 256ull * 1024ull * 1024ull;
    static constexpr size_t   k_sandrune_default_snapshot_max_mib  = 128;
    static constexpr uint32_t k_sandrune_block_sparse_page_tokens  = 16;
    static constexpr uint32_t k_sandrune_block_sparse_max_pages    = 1024;

    struct sandrune_kv_snapshot_key {
        server_prefix_index::hash_t prefix_hash = {};
        size_t                      n_tokens    = 0;
        std::string                 policy_fingerprint;

        bool operator==(const sandrune_kv_snapshot_key & other) const {
            return n_tokens == other.n_tokens &&
                   prefix_hash == other.prefix_hash &&
                   policy_fingerprint == other.policy_fingerprint;
        }
    };

    struct sandrune_kv_snapshot_key_hash {
        size_t operator()(const sandrune_kv_snapshot_key & k) const noexcept {
            size_t h = 0;
            std::memcpy(&h, k.prefix_hash.data(), sizeof(h));
            h ^= std::hash<size_t>{}(k.n_tokens) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<std::string>{}(k.policy_fingerprint) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };

    struct sandrune_kv_snapshot_entry {
        sandrune_kv_snapshot_key              key;
        std::vector<int32_t>                  tokens;
        std::vector<uint8_t>                  data_tgt;
        std::vector<uint8_t>                  data_dft;
        std::vector<common_adapter_lora_info> lora;
        int32_t                               kloop_plan_index  = -1;
        std::array<uint8_t, 32>               kloop_plan_digest = {};
        size_t                                byte_size         = 0;
    };

    std::string                          sandrune_prefix_index_dir;
    std::filesystem::path                sandrune_prefix_index_path;
    std::filesystem::path                sandrune_prefix_sidecar_path;
    std::unique_ptr<server_prefix_index> sandrune_prefix_index;
    server_prefix_sidecar                sandrune_prefix_sidecar;
    server_prefix_index::fingerprint     sandrune_base_fp;
    uint64_t                             sandrune_prefix_index_hits            = 0;
    uint64_t                             sandrune_prefix_index_restored_tokens = 0;
    std::atomic<uint64_t>                sandrune_kvbin_tmp_seq{0};

    // KV-08: bounded in-RAM LRU KV byte snapshot store (default 128 MiB)
    size_t   sandrune_snapshot_max_bytes       = k_sandrune_default_snapshot_max_mib * 1024ull * 1024ull;
    size_t   sandrune_snapshot_cur_bytes       = 0;
    uint64_t sandrune_snapshot_restored_tokens = 0;
    std::list<sandrune_kv_snapshot_entry> sandrune_snapshot_lru;
    std::unordered_map<sandrune_kv_snapshot_key, std::list<sandrune_kv_snapshot_entry>::iterator, sandrune_kv_snapshot_key_hash> sandrune_snapshot_map;
    server_kv_paged_offload               sandrune_kv_paged_offload;

    mutable std::mutex sandrune_props_mtx;
    json               sandrune_multipliers_snapshot = sandrune_default_multipliers_json();

    static json sandrune_default_multipliers_json() {
        return json {
            { "enabled_flags", {
                { "radix_prefix",      false },
                { "cache_sched",       false },
                { "prefix_snapshots",  false },
                { "prefix_index",      false },
                { "spec_sched",        false },
                { "kv_head_alloc",     false },
                { "kv_evict",          false },
                { "block_sparse_attn", false },
                { "mla_latent",        false },
                { "kv_crosslayer",     false },
            }},
            { "plans", {
                { "kv_head_alloc",     { { "active", false }, { "status", "disabled" } } },
                { "kv_evict",          { { "active", false }, { "status", "disabled" } } },
                { "block_sparse_attn", { { "active", false }, { "status", "disabled" } } },
                { "mla_latent",        { { "active", false }, { "status", "disabled" } } },
                { "kv_crosslayer",     { { "active", false }, { "status", "disabled" } } },
                { "spec_sched",        { { "active", false }, { "status", "disabled" } } },
                { "prefix_index",      { { "active", false }, { "status", "disabled" } } },
            }},
            { "counters", {
                { "radix_hits",                   0 },
                { "radix_matched_blocks",         0 },
                { "radix_kv_copied_tokens",       0 },
                { "cache_sched_hits",             0 },
                { "snapshot_count",               0 },
                { "snapshot_hits",                0 },
                { "snapshot_restored_tokens",     0 },
                { "prefix_index_entries",         0 },
                { "prefix_index_hits",            0 },
                { "prefix_index_restored_tokens", 0 },
                { "spec_sched_batches",           0 },
                { "spec_sched_verify_groups",     0 },
                { "spec_sched_clamped_slots",     0 },
                { "spec_sched_tokens_clamped",    0 },
                { "kv_evict_blocks_evicted",      0 },
                { "block_sparse_evals",           0 },
                { "block_sparse_pages_selected",  0 },
                { "block_sparse_pages_skipped",   0 },
                { "block_sparse_pages_pruned",    0 },
                { "kv_head_alloc_updates",        0 },
                { "kv_head_alloc_est_saved_bytes", 0 },
                { "mla_latent_evals",             0 },
                { "mla_latent_est_saved_bytes",   0 },
                { "kv_crosslayer_evals",          0 },
                { "kv_crosslayer_est_saved_bytes", 0 },
            }},
        };
    }

    // Must be called on the model/worker thread whenever flags, plans, or counters change.
    void sandrune_refresh_multipliers_snapshot() {
        json snap = sandrune_build_multipliers_json();
        std::lock_guard<std::mutex> lock(sandrune_props_mtx);
        sandrune_multipliers_snapshot = std::move(snap);
    }

    bool                                        sandrune_spec_sched_active = false;
    server_spec_batch_scheduler                 sandrune_spec_sched;
    std::atomic<uint64_t>                       sandrune_spec_sched_batches        { 0 };
    std::atomic<uint64_t>                       sandrune_spec_sched_verify_groups  { 0 };
    std::atomic<uint64_t>                       sandrune_spec_sched_clamped_slots  { 0 };
    std::atomic<uint64_t>                       sandrune_spec_sched_tokens_clamped { 0 };
    std::atomic<uint64_t>                       sandrune_spec_sched_verify_batches_ordered { 0 };
    std::atomic<uint64_t>                       sandrune_spec_sched_ubatch_splits_avoided  { 0 };

    std::atomic<uint64_t>                       sandrune_sv07_groups_coalesced     { 0 };
    std::atomic<uint64_t>                       sandrune_sv07_children_attached    { 0 };
    std::atomic<uint64_t>                       sandrune_sv07_saved_prefill_tokens { 0 };

    bool                                             sandrune_kv_head_alloc_active    = false;
    server_kv_head_alloc::online_kv_stats_tracker    sandrune_kv_head_tracker;
    server_kv_head_alloc::head_kv_alloc_config       sandrune_kv_head_cfg;
    bool                                             sandrune_kv_head_aligned         = false;
    std::string                                      sandrune_kv_head_status          = "disabled";
    uint64_t                                         sandrune_kv_head_alloc_updates   = 0;
    uint64_t                                         sandrune_kv_head_est_saved_bytes = 0;
    uint64_t                                         sandrune_kv_head_baseline_bytes  = 0;
    uint64_t                                         sandrune_kv_head_alloc_bytes     = 0;
    int64_t                                          sandrune_kv_head_n_tokens_obs    = 0;
    double                                           sandrune_kv_head_last_entropy    = 0.0;
    double                                           sandrune_kv_head_comp_ratio      = 1.0;
    json                                             sandrune_kv_head_rec_types       = json::array();

    bool                                   sandrune_kv_evict_active         = false;
    server_kv_evict::kv_eviction_planner   sandrune_kv_evict_planner;
    uint64_t                               sandrune_kv_evict_blocks_evicted = 0;

    bool                                           sandrune_block_sparse_active            = false;
    server_block_sparse_attn::sparse_attn_config   sandrune_block_sparse_cfg;
    uint64_t                                       sandrune_block_sparse_evals             = 0;
    uint64_t                                       sandrune_block_sparse_pages_selected    = 0;
    uint64_t                                       sandrune_block_sparse_pages_skipped     = 0;
    uint64_t                                       sandrune_block_sparse_pages_pruned      = 0;
    uint64_t                                       sandrune_block_sparse_last_total_pages  = 0;
    uint64_t                                       sandrune_block_sparse_last_sel_pages    = 0;
    uint64_t                                       sandrune_block_sparse_last_skip_pages   = 0;
    double                                         sandrune_block_sparse_last_saved_ratio  = 0.0;
    std::unordered_map<int, std::vector<server_block_sparse_attn::kv_page_envelope>> sandrune_slot_page_envelopes;
    std::unordered_map<int, std::vector<uint64_t>>                                   sandrune_slot_page_hashes;

    bool                             sandrune_mla_latent_active        = false;
    bool                             sandrune_mla_eligible             = false;
    std::string                      sandrune_mla_reason;
    int32_t                          sandrune_mla_n_head               = 0;
    int32_t                          sandrune_mla_kv_lora_rank         = 0;
    sandrune_mla_geometry            sandrune_mla_geom;
    server_mla_latent::mla_kv_plan   sandrune_mla_plan;
    server_mla_latent::mla_kv_plan   sandrune_mla_last_slot_plan;
    uint64_t                         sandrune_mla_latent_evals         = 0;
    uint64_t                         sandrune_mla_est_saved_bytes      = 0;
    uint64_t                         sandrune_mla_last_seq_len         = 0;
    uint64_t                         sandrune_mla_last_absorbed_q_bytes = 0;

    bool                                     sandrune_kv_crosslayer_active           = false;
    int32_t                                  sandrune_kv_crosslayer_n_layer          = 0;
    int32_t                                  sandrune_kv_crosslayer_n_swa            = 0;
    server_kv_crosslayer::kv_layer_spec      sandrune_kv_crosslayer_spec;
    server_kv_crosslayer::kv_crosslayer_plan sandrune_kv_crosslayer_plan;
    server_kv_crosslayer::kv_crosslayer_plan sandrune_kv_crosslayer_last_slot_plan;
    uint64_t                                 sandrune_kv_crosslayer_evals            = 0;
    uint64_t                                 sandrune_kv_crosslayer_est_saved_bytes  = 0;
    uint64_t                                 sandrune_kv_crosslayer_last_seq_len     = 0;

    void sandrune_reset_wiring() {
        slot_sched.reset_prefix_state();
        slot_sched.enable_radix_prefix     = false;
        slot_sched.enable_cache_sched      = false;
        slot_sched.enable_prefix_snapshots = false;
        slot_sched.prefix_index_dir.clear();

        sandrune_opt_radix_prefix     = false;
        sandrune_opt_cache_sched      = false;
        sandrune_opt_prefix_snapshots = false;
        sandrune_opt_spec_sched       = false;
        sandrune_opt_kv_head_alloc    = false;
        sandrune_opt_kv_evict         = false;
        sandrune_opt_block_sparse       = false;
        sandrune_opt_block_sparse_prune = false;
        sandrune_opt_mla_latent         = false;
        sandrune_opt_kv_crosslayer      = false;

        sandrune_prefix_index_dir.clear();
        sandrune_prefix_index_path.clear();
        sandrune_prefix_sidecar_path.clear();
        sandrune_prefix_index.reset();
        sandrune_prefix_sidecar.clear();
        sandrune_base_fp = {};
        sandrune_prefix_index_hits            = 0;
        sandrune_prefix_index_restored_tokens = 0;

        sandrune_snapshot_max_bytes       = k_sandrune_default_snapshot_max_mib * 1024ull * 1024ull;
        sandrune_snapshot_cur_bytes       = 0;
        sandrune_snapshot_restored_tokens = 0;
        sandrune_snapshot_map.clear();
        sandrune_snapshot_lru.clear();
        sandrune_kv_paged_offload.shutdown_cleanup();

        sandrune_spec_sched_active = false;
        sandrune_spec_sched_batches.store(0, std::memory_order_relaxed);
        sandrune_spec_sched_verify_groups.store(0, std::memory_order_relaxed);
        sandrune_spec_sched_clamped_slots.store(0, std::memory_order_relaxed);
        sandrune_spec_sched_tokens_clamped.store(0, std::memory_order_relaxed);
        sandrune_spec_sched_verify_batches_ordered.store(0, std::memory_order_relaxed);
        sandrune_spec_sched_ubatch_splits_avoided.store(0, std::memory_order_relaxed);

        sandrune_kv_head_alloc_active    = false;
        sandrune_kv_head_tracker         = {};
        sandrune_kv_head_cfg             = {};
        sandrune_kv_head_aligned         = false;
        sandrune_kv_head_status          = "disabled";
        sandrune_kv_head_alloc_updates   = 0;
        sandrune_kv_head_est_saved_bytes = 0;
        sandrune_kv_head_baseline_bytes  = 0;
        sandrune_kv_head_alloc_bytes     = 0;
        sandrune_kv_head_n_tokens_obs    = 0;
        sandrune_kv_head_last_entropy    = 0.0;
        sandrune_kv_head_comp_ratio      = 1.0;
        sandrune_kv_head_rec_types       = json::array();

        sandrune_kv_evict_active         = false;
        sandrune_kv_evict_planner        = {};
        sandrune_kv_evict_blocks_evicted = 0;

        sandrune_block_sparse_active           = false;
        sandrune_block_sparse_cfg              = {};
        sandrune_block_sparse_evals            = 0;
        sandrune_block_sparse_pages_selected   = 0;
        sandrune_block_sparse_pages_skipped    = 0;
        sandrune_block_sparse_pages_pruned     = 0;
        sandrune_block_sparse_last_total_pages = 0;
        sandrune_block_sparse_last_sel_pages   = 0;
        sandrune_block_sparse_last_skip_pages  = 0;
        sandrune_block_sparse_last_saved_ratio = 0.0;
        sandrune_slot_page_envelopes.clear();
        sandrune_slot_page_hashes.clear();

        sandrune_mla_latent_active         = false;
        sandrune_mla_eligible              = false;
        sandrune_mla_reason.clear();
        sandrune_mla_n_head                = 0;
        sandrune_mla_kv_lora_rank          = 0;
        sandrune_mla_geom                  = {};
        sandrune_mla_plan                  = {};
        sandrune_mla_last_slot_plan        = {};
        sandrune_mla_latent_evals          = 0;
        sandrune_mla_est_saved_bytes       = 0;
        sandrune_mla_last_seq_len          = 0;
        sandrune_mla_last_absorbed_q_bytes = 0;

        sandrune_kv_crosslayer_active          = false;
        sandrune_kv_crosslayer_n_layer         = 0;
        sandrune_kv_crosslayer_n_swa           = 0;
        sandrune_kv_crosslayer_spec            = {};
        sandrune_kv_crosslayer_plan            = {};
        sandrune_kv_crosslayer_last_slot_plan  = {};
        sandrune_kv_crosslayer_evals           = 0;
        sandrune_kv_crosslayer_est_saved_bytes = 0;
        sandrune_kv_crosslayer_last_seq_len    = 0;

        sandrune_fsm.reset();
        sandrune_refresh_multipliers_snapshot();
    }

    server_prefix_index::fingerprint sandrune_slot_index_fp(
            const std::vector<common_adapter_lora_info> & lora,
            int32_t                                       kloop_plan_index,
            const std::array<uint8_t, 32> &               kloop_plan_digest) const {
        server_prefix_index::fingerprint fp = sandrune_base_fp;
        std::string policy_ext = server_prefix_index::hash_to_hex(sandrune_base_fp.kv_policy);
        policy_ext.push_back('|');
        policy_ext += slot_sched.compute_policy_fingerprint(lora, kloop_plan_index, kloop_plan_digest);
        fp.kv_policy = server_prefix_index::hash_string(policy_ext);
        return fp;
    }

    bool sandrune_init_wiring(int32_t n_total_slots) {
        sandrune_reset_wiring();

        std::string err;
        if (!sandrune_parse_strict_bool01_env("SANDRUNE_RADIX_PREFIX", sandrune_opt_radix_prefix, err) ||
            !sandrune_parse_strict_bool01_env("SANDRUNE_CACHE_SCHED", sandrune_opt_cache_sched, err) ||
            !sandrune_parse_strict_bool01_env("SANDRUNE_PREFIX_SNAPSHOTS", sandrune_opt_prefix_snapshots, err) ||
            !sandrune_parse_snapshot_max_mib_env(sandrune_snapshot_max_bytes, err) ||
            !sandrune_parse_prefix_index_dir_env(sandrune_prefix_index_dir, err) ||
            !sandrune_parse_strict_bool01_env("SANDRUNE_SPEC_SCHED", sandrune_opt_spec_sched, err) ||
            !sandrune_parse_strict_bool01_env("SANDRUNE_KV_HEAD_ALLOC", sandrune_opt_kv_head_alloc, err) ||
            !sandrune_parse_strict_bool01_env("SANDRUNE_KV_EVICT", sandrune_opt_kv_evict, err) ||
            !sandrune_parse_strict_bool01_env("SANDRUNE_BLOCK_SPARSE_ATTN", sandrune_opt_block_sparse, err) ||
            !sandrune_parse_strict_bool01_env("SANDRUNE_BLOCK_SPARSE_PRUNE", sandrune_opt_block_sparse_prune, err) ||
            !sandrune_parse_strict_bool01_env("SANDRUNE_MLA_LATENT", sandrune_opt_mla_latent, err) ||
            !sandrune_parse_strict_bool01_env("SANDRUNE_KV_CROSSLAYER", sandrune_opt_kv_crosslayer, err)) {
            sandrune_fsm.fail_closed(err);
            SRV_ERR("sandrune wiring env validation failed: %s\n", err.c_str());
            return false;
        }

        const bool any_enabled =
            sandrune_opt_radix_prefix ||
            sandrune_opt_cache_sched ||
            sandrune_opt_prefix_snapshots ||
            !sandrune_prefix_index_dir.empty() ||
            sandrune_opt_spec_sched ||
            sandrune_opt_kv_head_alloc ||
            sandrune_opt_kv_evict ||
            sandrune_opt_block_sparse ||
            sandrune_opt_block_sparse_prune ||
            sandrune_opt_mla_latent ||
            sandrune_opt_kv_crosslayer;

        if (!any_enabled) {
            return true;
        }

        // Read real model geometry from the loaded model and context.
        char arch_buf[128] = {};
        const int32_t arch_len = llama_model_meta_val_str(model_tgt, "general.architecture", arch_buf, sizeof(arch_buf));
        const std::string arch = arch_len > 0 ? std::string(arch_buf) : std::string();

        const int32_t n_layer   = llama_model_n_layer(model_tgt);
        const int32_t n_head    = llama_model_n_head(model_tgt);
        const int32_t n_head_kv = llama_model_n_head_kv(model_tgt);
        const int32_t n_embd    = llama_model_n_embd(model_tgt);
        const int32_t n_ctx_cur = static_cast<int32_t>(llama_n_ctx(ctx_tgt));
        const int32_t n_swa_cur = llama_model_n_swa(model_tgt);

        int32_t n_embd_head_k = 0;
        int32_t n_embd_head_v = 0;
        if (!arch.empty()) {
            sandrune_read_model_meta_i32(model_tgt, arch + ".attention.key_length", n_embd_head_k);
            sandrune_read_model_meta_i32(model_tgt, arch + ".attention.value_length", n_embd_head_v);
        }
        if (n_embd_head_k <= 0 && n_head > 0 && n_embd > 0) {
            n_embd_head_k = n_embd / n_head;
        }
        if (n_embd_head_v <= 0) {
            n_embd_head_v = n_embd_head_k;
        }

        // Explicit typed FSM validation + pairwise/model compatibility matrix (#290).
        sandrune_server_fsm::multiplier_options fsm_opts{};
        fsm_opts.radix_prefix       = sandrune_opt_radix_prefix;
        fsm_opts.cache_sched        = sandrune_opt_cache_sched;
        fsm_opts.prefix_snapshots   = sandrune_opt_prefix_snapshots;
        fsm_opts.spec_sched         = sandrune_opt_spec_sched;
        fsm_opts.kv_head_alloc      = sandrune_opt_kv_head_alloc;
        fsm_opts.kv_evict           = sandrune_opt_kv_evict;
        fsm_opts.block_sparse       = sandrune_opt_block_sparse;
        fsm_opts.block_sparse_prune = sandrune_opt_block_sparse_prune;
        fsm_opts.mla_latent         = sandrune_opt_mla_latent;
        fsm_opts.kv_crosslayer      = sandrune_opt_kv_crosslayer;

        sandrune_server_fsm::model_capabilities fsm_caps{};
        fsm_caps.is_recurrent_or_hybrid = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
        fsm_caps.has_iswa               = (n_swa_cur > 0) && !params_base.swa_full;
        fsm_caps.has_kv_memory          = (llama_get_memory(ctx_tgt) != nullptr);
        fsm_caps.n_layer                = n_layer;
        fsm_caps.n_head_kv              = n_head_kv;
        fsm_caps.n_embd_head_k          = n_embd_head_k;
        fsm_caps.n_embd_head_v          = n_embd_head_v;
        fsm_caps.n_ctx                  = n_ctx_cur;

        if (!sandrune_fsm.validate(fsm_opts, fsm_caps)) {
            SRV_ERR("sandrune multiplier FSM rejected configuration (fail-closed): %s\n",
                    sandrune_fsm.last_error().c_str());
            return false;
        }

        // Build unified SHA-256 isolation fingerprints (model, KV policy, RoPE).
        const std::string model_mat =
            params_base.model.path + "|" +
            std::to_string(llama_model_n_params(model_tgt)) + "|" +
            std::to_string(n_layer) + "|" +
            std::to_string(n_head) + "|" +
            std::to_string(n_head_kv) + "|" +
            std::to_string(n_embd_head_k) + "|" +
            std::to_string(n_embd_head_v);
        const std::string kv_mat =
            std::string("k=") + ggml_type_name(params_base.cache_type_k) +
            "|v=" + ggml_type_name(params_base.cache_type_v) +
            "|swa=" + std::to_string(n_swa_cur) +
            "|swa_full=" + (params_base.swa_full ? "1" : "0");
        const std::string rope_mat =
            std::to_string(static_cast<int>(llama_model_rope_type(model_tgt))) + "|" +
            std::to_string(llama_model_rope_freq_scale_train(model_tgt)) + "|" +
            std::to_string(params_base.rope_freq_base) + "|" +
            std::to_string(params_base.rope_freq_scale) + "|" +
            std::to_string(static_cast<int>(params_base.rope_scaling_type)) + "|" +
            std::to_string(params_base.yarn_ext_factor) + "|" +
            std::to_string(params_base.yarn_attn_factor);

        sandrune_base_fp.model     = server_prefix_index::hash_string(model_mat);
        sandrune_base_fp.kv_policy = server_prefix_index::hash_string(kv_mat);
        sandrune_base_fp.rope      = server_prefix_index::hash_string(rope_mat);

        // Configure server_slot_sched opt-in prefix/cache flags and fingerprints.
        slot_sched.enable_radix_prefix     = sandrune_opt_radix_prefix;
        slot_sched.enable_cache_sched      = sandrune_opt_cache_sched;
        slot_sched.enable_prefix_snapshots = sandrune_opt_prefix_snapshots;
        slot_sched.cache_sched_config.cache_idle_slots = params_base.cache_idle_slots;
        slot_sched.prefix_index_dir        = sandrune_prefix_index_dir;
        slot_sched.model_fingerprint       = server_prefix_index::hash_to_hex(sandrune_base_fp.model);
        slot_sched.kv_policy_fingerprint   = server_prefix_index::hash_to_hex(sandrune_base_fp.kv_policy);
        slot_sched.rope_fingerprint        = server_prefix_index::hash_to_hex(sandrune_base_fp.rope);
        if (llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt)) {
            slot_sched.recurrent_state_tag = arch.empty() ? "recurrent" : arch;
        } else {
            slot_sched.recurrent_state_tag.clear();
        }

        // KV-06: 3-tier Paged KV Swap (GPU -> Host RAM -> NVMe) when KV-08 snapshots are active.
        if (sandrune_opt_prefix_snapshots && !server_kv_paged_offload::is_disabled_by_env()) {
            std::filesystem::path swap_dir;
            bool own_swap_dir = false;
            if (!sandrune_prefix_index_dir.empty()) {
                swap_dir = std::filesystem::path(sandrune_prefix_index_dir) / "kv-swap";
            } else {
                std::error_code tmp_ec;
                const auto tmp_root = std::filesystem::temp_directory_path(tmp_ec);
                if (!tmp_ec && !tmp_root.empty()) {
                    swap_dir = tmp_root / ("sandrune-kvswap-" + std::to_string(server_kv_paged_detail::get_pid_u64()));
                    own_swap_dir = true;
                }
            }
            const size_t k_min_nvme_bytes = 256ull * 1024ull * 1024ull;
            const size_t k_max_nvme_bytes = 4ull * 1024ull * 1024ull * 1024ull;
            const size_t scaled_bytes = (sandrune_snapshot_max_bytes <= k_max_nvme_bytes / 4ull)
                    ? (sandrune_snapshot_max_bytes * 4ull)
                    : k_max_nvme_bytes;
            const size_t nvme_budget = std::min(k_max_nvme_bytes, std::max(k_min_nvme_bytes, scaled_bytes));
            if (!swap_dir.empty() && sandrune_kv_paged_offload.init(swap_dir, nvme_budget, own_swap_dir)) {
                SRV_INF("KV-06 3-tier paged KV NVMe offload active (max_nvme_mib=%zu)\n",
                        static_cast<size_t>(nvme_budget / (1024ull * 1024ull)));
            }
        }

        // SV-06: Disk-persisted content-addressed prefix index.
        if (!sandrune_prefix_index_dir.empty()) {
            sandrune_prefix_index_path   = std::filesystem::path(sandrune_prefix_index_dir) / "prefix-index.bin";
            sandrune_prefix_sidecar_path = std::filesystem::path(sandrune_prefix_index_dir) / "prefix-index.meta";
            sandrune_prefix_index = std::make_unique<server_prefix_index>(k_sandrune_prefix_index_max_bytes);
#ifdef _WIN32
            std::error_code ec;
            const auto st_info = std::filesystem::symlink_status(sandrune_prefix_index_path, ec);
            if (!ec) {
                if (std::filesystem::is_symlink(st_info) || !std::filesystem::is_regular_file(st_info)) {
                    SRV_ERR("server_prefix_index path '%s' is not a regular file\n",
                            sandrune_prefix_index_path.string().c_str());
                    return false;
                }
                const auto st = sandrune_prefix_index->load(sandrune_prefix_index_path);
                if (st != server_prefix_index::status::ok) {
                    SRV_ERR("failed to load server_prefix_index from '%s': %s\n",
                            sandrune_prefix_index_path.string().c_str(),
                            server_prefix_index::status_to_str(st));
                    return false;
                }
            } else if (ec == std::errc::no_such_file_or_directory) {
                const auto st = sandrune_prefix_index->save(sandrune_prefix_index_path);
                if (st != server_prefix_index::status::ok) {
                    SRV_ERR("failed to create server_prefix_index at '%s': %s\n",
                            sandrune_prefix_index_path.string().c_str(),
                            server_prefix_index::status_to_str(st));
                    return false;
                }
            } else {
                SRV_ERR("failed to inspect server_prefix_index at '%s': %s\n",
                        sandrune_prefix_index_path.string().c_str(),
                        ec.message().c_str());
                return false;
            }
#else
            std::string probe_err;
            const int probe = sandrune_probe_regular_file_nonblocking(sandrune_prefix_index_path, probe_err);
            if (probe < 0) {
                SRV_ERR("failed to inspect server_prefix_index at '%s': %s\n",
                        sandrune_prefix_index_path.string().c_str(),
                        probe_err.c_str());
                return false;
            }
            if (probe == 1) {
                const auto st = sandrune_prefix_index->load(sandrune_prefix_index_path);
                if (st != server_prefix_index::status::ok) {
                    SRV_ERR("failed to load server_prefix_index from '%s': %s\n",
                            sandrune_prefix_index_path.string().c_str(),
                            server_prefix_index::status_to_str(st));
                    return false;
                }
            } else {
                const auto st = sandrune_prefix_index->save(sandrune_prefix_index_path);
                if (st != server_prefix_index::status::ok) {
                    SRV_ERR("failed to create server_prefix_index at '%s': %s\n",
                            sandrune_prefix_index_path.string().c_str(),
                            server_prefix_index::status_to_str(st));
                    return false;
                }
            }
#endif
            const auto sc_st = sandrune_prefix_sidecar.load(sandrune_prefix_sidecar_path);
            if (sc_st != server_prefix_sidecar::status::ok &&
                sc_st != server_prefix_sidecar::status::not_found) {
                SRV_ERR("failed to load server_prefix_sidecar from '%s': %s\n",
                        sandrune_prefix_sidecar_path.string().c_str(),
                        server_prefix_sidecar::status_to_str(sc_st));
                return false;
            }
            SRV_INF("SV-06 server_prefix_index active at '%s' (%zu entries, %zu sidecar)\n",
                    sandrune_prefix_index_path.string().c_str(),
                    sandrune_prefix_index->size(),
                    sandrune_prefix_sidecar.size());
        }

        // SV-05: Speculative-aware continuous batching scheduler.
        if (sandrune_opt_spec_sched) {
            server_spec_sched_config scfg;
            scfg.ubatch_budget       = std::max<int32_t>(1, static_cast<int32_t>(llama_n_ubatch(ctx_tgt)));
            scfg.max_slots           = std::max<int32_t>(1, n_total_slots);
            scfg.verify_bucket_width = 2;
            scfg.aging_promote_ticks = 8;
            scfg.max_prefill_chunk   = 0;
            scfg.max_draft_len       = std::max<int32_t>(0, common_speculative_n_max(&params_base.speculative));
            if (!server_spec_batch_scheduler::validate_config(scfg, err)) {
                SRV_ERR("SANDRUNE_SPEC_SCHED invalid config: %s\n", err.c_str());
                return false;
            }
            sandrune_spec_sched = server_spec_batch_scheduler(scfg);
            sandrune_spec_sched_active = true;
            SRV_INF("SV-05 server_spec_sched active (ubatch=%d max_slots=%d max_draft=%d)\n",
                    scfg.ubatch_budget, scfg.max_slots, scfg.max_draft_len);
        }

        // KV-03: Online per-head KV cache dtype allocation tracker.
        if (sandrune_opt_kv_head_alloc) {
            if (n_head_kv <= 0 || n_embd_head_k <= 0 || n_embd_head_k != n_embd_head_v || n_ctx_cur <= 0) {
                SRV_ERR("SANDRUNE_KV_HEAD_ALLOC incompatible model geometry (n_head_kv=%d head_k=%d head_v=%d n_ctx=%d)\n",
                        n_head_kv, n_embd_head_k, n_embd_head_v, n_ctx_cur);
                return false;
            }
            if (!sandrune_kv_head_tracker.init(n_head_kv, n_embd_head_k)) {
                SRV_ERR("SANDRUNE_KV_HEAD_ALLOC tracker init failed (n_head_kv=%d head_dim=%d)\n",
                        n_head_kv, n_embd_head_k);
                return false;
            }
            sandrune_kv_head_cfg.n_heads       = n_head_kv;
            sandrune_kv_head_cfg.head_dim      = n_embd_head_k;
            sandrune_kv_head_cfg.budget_tokens = n_ctx_cur;
            if (!server_kv_head_alloc::validate_config(sandrune_kv_head_cfg)) {
                SRV_ERR("%s", "SANDRUNE_KV_HEAD_ALLOC invalid config for model geometry\n");
                return false;
            }
            sandrune_kv_head_aligned = server_kv_head_alloc::dtype_is_compatible(
                    server_kv_head_alloc::kv_head_dtype::Q8_0, n_embd_head_k);
            sandrune_kv_head_status = sandrune_kv_head_aligned ? "ready" : "FALLBACK_UNALIGNED_HEAD_DIM";
            sandrune_kv_head_alloc_active = true;
            SRV_INF("KV-03 server_kv_head_alloc active (n_head_kv=%d head_dim=%d aligned=%d status=%s)\n",
                    n_head_kv, n_embd_head_k, sandrune_kv_head_aligned ? 1 : 0, sandrune_kv_head_status.c_str());
        }

        // KV-04: Attention-aware block-level KV eviction planner.
        if (sandrune_opt_kv_evict) {
            if (n_layer <= 0 || n_head_kv <= 0 || n_ctx_cur < 16) {
                SRV_ERR("SANDRUNE_KV_EVICT incompatible model geometry (n_layer=%d n_head_kv=%d n_ctx=%d)\n",
                        n_layer, n_head_kv, n_ctx_cur);
                return false;
            }
            server_kv_evict::kv_eviction_config ecfg;
            ecfg.block_size              = 16;
            ecfg.budget_blocks           = std::max<int64_t>(1, n_ctx_cur / ecfg.block_size);
            ecfg.n_sink_blocks           = std::min<int64_t>(4, ecfg.budget_blocks);
            ecfg.n_recent_blocks         = std::min<int64_t>(16, std::max<int64_t>(0, ecfg.budget_blocks - ecfg.n_sink_blocks));
            ecfg.decay                   = 0.95;
            ecfg.min_retained_mass_ratio = 0.85;
            ecfg.allow_lossy             = false;
            ecfg.allow_rope_shift        = true;
            const auto est = sandrune_kv_evict_planner.configure(ecfg, &err);
            if (est != server_kv_evict::status_code::OK) {
                SRV_ERR("SANDRUNE_KV_EVICT invalid config: %s\n", err.c_str());
                return false;
            }
            sandrune_kv_evict_active = true;
            SRV_INF("KV-04 server_kv_evict active (block_size=%" PRId64 " budget_blocks=%" PRId64 ")\n",
                    ecfg.block_size, ecfg.budget_blocks);
        }

        // KV-05: Quest-style block-sparse attention page selector config.
        if (sandrune_opt_block_sparse) {
            if (n_head_kv <= 0 || n_embd_head_k <= 0 || n_ctx_cur <= 0) {
                SRV_ERR("SANDRUNE_BLOCK_SPARSE_ATTN incompatible model geometry (n_head_kv=%d head_dim=%d n_ctx=%d)\n",
                        n_head_kv, n_embd_head_k, n_ctx_cur);
                return false;
            }
            if (n_ctx_cur >= 512) {
                sandrune_block_sparse_cfg.sink_pages         = 2;
                sandrune_block_sparse_cfg.local_window_pages = 4;
                sandrune_block_sparse_cfg.top_k_middle       = 8;
            } else {
                const uint32_t max_ctx_pages = std::max<uint32_t>(
                        1u, static_cast<uint32_t>(n_ctx_cur) / k_sandrune_block_sparse_page_tokens);
                sandrune_block_sparse_cfg.sink_pages         = 1;
                sandrune_block_sparse_cfg.local_window_pages = std::min<uint32_t>(
                        2u, max_ctx_pages > 1u ? max_ctx_pages - 1u : 1u);
                const uint32_t protected_pages =
                        sandrune_block_sparse_cfg.sink_pages + sandrune_block_sparse_cfg.local_window_pages;
                sandrune_block_sparse_cfg.top_k_middle = (max_ctx_pages > protected_pages + 1u)
                        ? std::min<uint32_t>(4u, max_ctx_pages - protected_pages - 1u)
                        : 1u;
            }
            sandrune_block_sparse_cfg.expected_head_dim     = static_cast<uint32_t>(n_embd_head_k);
            sandrune_block_sparse_cfg.dual_channel_midpoint = (sandrune_block_sparse_cfg.top_k_middle >= 2);
            sandrune_block_sparse_active = true;
            SRV_INF("KV-05 server_block_sparse_attn active (head_dim=%u page_tokens=%u sink=%u local=%u top_k=%u dc_box=%d prune=%d)\n",
                    sandrune_block_sparse_cfg.expected_head_dim,
                    k_sandrune_block_sparse_page_tokens,
                    sandrune_block_sparse_cfg.sink_pages,
                    sandrune_block_sparse_cfg.local_window_pages,
                    sandrune_block_sparse_cfg.top_k_middle,
                    sandrune_block_sparse_cfg.dual_channel_midpoint ? 1 : 0,
                    sandrune_opt_block_sparse_prune ? 1 : 0);
        }

        // KV-07: MLA latent KV cache planner (fail-closed eligible=false on non-MLA models).
        if (sandrune_opt_mla_latent) {
            int32_t kv_lora_rank = 0;
            int32_t key_len_mla  = 0;
            int32_t val_len_mla  = 0;
            int32_t rope_dim     = 0;
            if (!arch.empty()) {
                sandrune_read_model_meta_i32(model_tgt, arch + ".attention.kv_lora_rank", kv_lora_rank);
                sandrune_read_model_meta_i32(model_tgt, arch + ".attention.key_length_mla", key_len_mla);
                sandrune_read_model_meta_i32(model_tgt, arch + ".attention.value_length_mla", val_len_mla);
                sandrune_read_model_meta_i32(model_tgt, arch + ".rope.dimension_count", rope_dim);
            }
            const auto geom = sandrune_resolve_mla_geometry(
                    n_head, n_embd_head_k, n_embd_head_v,
                    kv_lora_rank, key_len_mla, val_len_mla, rope_dim, n_ctx_cur);
            sandrune_mla_latent_active = true;
            if (!geom.valid) {
                sandrune_mla_eligible     = false;
                sandrune_mla_reason       = geom.error;
                sandrune_mla_kv_lora_rank = 0;
                sandrune_mla_n_head       = n_head;
                sandrune_mla_geom         = {};
                sandrune_mla_plan         = {};
                SRV_WRN("KV-07 server_mla_latent ineligible (fail-closed, arch='%s'): %s\n",
                        arch.c_str(), geom.error.c_str());
            } else {
                sandrune_mla_plan = server_mla_latent::plan_mla_kv_savings(
                        static_cast<uint64_t>(n_head),
                        static_cast<uint64_t>(geom.d_k_nope),
                        static_cast<uint64_t>(geom.d_v_mla),
                        static_cast<uint64_t>(geom.kv_lora_rank),
                        static_cast<uint64_t>(geom.d_r),
                        static_cast<uint64_t>(n_ctx_cur),
                        8);
                if (!sandrune_mla_plan.valid) {
                    sandrune_mla_eligible     = false;
                    sandrune_mla_reason       = sandrune_mla_plan.error;
                    sandrune_mla_kv_lora_rank = 0;
                    sandrune_mla_n_head       = n_head;
                    sandrune_mla_geom         = {};
                    SRV_WRN("KV-07 server_mla_latent plan ineligible (fail-closed): %s\n",
                            sandrune_mla_plan.error.c_str());
                } else {
                    sandrune_mla_eligible     = true;
                    sandrune_mla_reason.clear();
                    sandrune_mla_n_head       = n_head;
                    sandrune_mla_geom         = geom;
                    sandrune_mla_kv_lora_rank = geom.kv_lora_rank;
                    SRV_INF("KV-07 server_mla_latent active (kv_lora_rank=%d d_k_nope=%d d_r=%d ratio=%.3f)\n",
                            geom.kv_lora_rank, geom.d_k_nope, geom.d_r, sandrune_mla_plan.compression_ratio);
                }
            }
        }

        // KV-13: Cross-layer KV cache sharing planner.
        if (sandrune_opt_kv_crosslayer) {
            if (n_layer < 2 || n_head_kv <= 0 || n_embd_head_k <= 0 || n_embd_head_v <= 0 || n_ctx_cur <= 0) {
                SRV_ERR("SANDRUNE_KV_CROSSLAYER incompatible model geometry (n_layer=%d n_head_kv=%d head_k=%d head_v=%d n_ctx=%d)\n",
                        n_layer, n_head_kv, n_embd_head_k, n_embd_head_v, n_ctx_cur);
                return false;
            }
            server_kv_crosslayer::kv_cache_dtype kv_dt = server_kv_crosslayer::kv_cache_dtype::F16;
            if (params_base.cache_type_k != params_base.cache_type_v ||
                !sandrune_map_ggml_kv_dtype(params_base.cache_type_k, kv_dt)) {
                SRV_ERR("SANDRUNE_KV_CROSSLAYER unsupported or mismatched KV cache dtypes (k=%s v=%s)\n",
                        ggml_type_name(params_base.cache_type_k), ggml_type_name(params_base.cache_type_v));
                return false;
            }
            server_kv_crosslayer::kv_layer_spec spec;
            spec.n_kv_heads = n_head_kv;
            spec.head_dim_k = n_embd_head_k;
            spec.head_dim_v = n_embd_head_v;
            spec.kv_dtype   = kv_dt;
            if (n_swa_cur > 0) {
                sandrune_kv_crosslayer_plan = server_kv_crosslayer::build_hybrid_swa_plan(
                        n_layer, 2, static_cast<uint64_t>(n_swa_cur), spec, static_cast<uint64_t>(n_ctx_cur));
            } else {
                sandrune_kv_crosslayer_plan = server_kv_crosslayer::build_yoco_kv_plan(
                        n_layer, spec, static_cast<uint64_t>(n_ctx_cur));
            }
            if (!sandrune_kv_crosslayer_plan.valid) {
                SRV_ERR("SANDRUNE_KV_CROSSLAYER plan failed: %s\n", sandrune_kv_crosslayer_plan.error.c_str());
                return false;
            }
            sandrune_kv_crosslayer_n_layer = n_layer;
            sandrune_kv_crosslayer_n_swa   = n_swa_cur;
            sandrune_kv_crosslayer_spec    = spec;
            sandrune_kv_crosslayer_active  = true;
            SRV_INF("KV-13 server_kv_crosslayer active (topology=%s layers=%d physical=%d ratio=%.3f)\n",
                    server_kv_crosslayer::kv_topology_name(sandrune_kv_crosslayer_plan.topology),
                    sandrune_kv_crosslayer_plan.n_layers,
                    sandrune_kv_crosslayer_plan.physical_kv_layers,
                    sandrune_kv_crosslayer_plan.kv_reduction_ratio);
        }

        uint32_t fsm_active_mask = 0u;
        if (sandrune_opt_radix_prefix)       fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::RADIX_PREFIX);
        if (sandrune_opt_cache_sched)        fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::CACHE_SCHED);
        if (sandrune_opt_prefix_snapshots)   fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::PREFIX_SNAPSHOTS);
        if (sandrune_spec_sched_active)      fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::SPEC_SCHED);
        if (sandrune_kv_head_alloc_active)   fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::KV_HEAD_ALLOC);
        if (sandrune_kv_evict_active)        fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::KV_EVICT);
        if (sandrune_block_sparse_active)    fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::BLOCK_SPARSE);
        if (sandrune_block_sparse_active && sandrune_opt_block_sparse_prune) {
            fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::BLOCK_SPARSE_PRUNE);
        }
        if (sandrune_mla_latent_active)      fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::MLA_LATENT);
        if (sandrune_kv_crosslayer_active)   fsm_active_mask |= sandrune_server_fsm::mult_bit(sandrune_server_fsm::multiplier_id::KV_CROSSLAYER);

        if (!sandrune_fsm.activate(fsm_active_mask)) {
            SRV_ERR("sandrune multiplier FSM activation rejected: %s\n", sandrune_fsm.last_error().c_str());
            return false;
        }

        sandrune_refresh_multipliers_snapshot();
        return true;
    }

    json sandrune_build_multipliers_json() const {
        json enabled_flags = {
            { "fsm_phase",         sandrune_fsm.phase_name() },
            { "fsm_active_mask",   sandrune_fsm.active_mask() },
            { "radix_prefix",      sandrune_opt_radix_prefix },
            { "cache_sched",       sandrune_opt_cache_sched },
            { "prefix_snapshots",  sandrune_opt_prefix_snapshots },
            { "prefix_index",      sandrune_prefix_index != nullptr },
            { "spec_sched",        sandrune_opt_spec_sched },
            { "kv_head_alloc",     sandrune_opt_kv_head_alloc },
            { "kv_evict",          sandrune_opt_kv_evict },
            { "block_sparse_attn", sandrune_opt_block_sparse },
            { "mla_latent",        sandrune_opt_mla_latent },
            { "kv_crosslayer",     sandrune_opt_kv_crosslayer },
        };

        json plans = json::object();
        plans["kv_head_alloc"] = sandrune_kv_head_alloc_active ? json {
            { "active",                true },
            { "status",                sandrune_kv_head_status },
            { "n_heads",               sandrune_kv_head_cfg.n_heads },
            { "head_dim",              sandrune_kv_head_cfg.head_dim },
            { "quantized_aligned",     sandrune_kv_head_aligned },
            { "n_tokens_observed",     sandrune_kv_head_n_tokens_obs },
            { "last_entropy_nats",     sandrune_kv_head_last_entropy },
            { "compression_ratio",     sandrune_kv_head_comp_ratio },
            { "kv_bytes_baseline_f16", sandrune_kv_head_baseline_bytes },
            { "kv_bytes_allocated",    sandrune_kv_head_alloc_bytes },
            { "est_saved_bytes",       sandrune_kv_head_est_saved_bytes },
            { "recommended_types",     sandrune_kv_head_rec_types },
            { "stats_basis",           "prefill_logit_entropy_and_token_moments" },
        } : json { { "active", false }, { "status", "disabled" } };

        if (sandrune_kv_evict_active) {
            const auto & ecfg = sandrune_kv_evict_planner.config();
            plans["kv_evict"] = json {
                { "active",          true },
                { "status",          "ok" },
                { "block_size",      ecfg.block_size },
                { "budget_blocks",   ecfg.budget_blocks },
                { "n_sink_blocks",   ecfg.n_sink_blocks },
                { "n_recent_blocks", ecfg.n_recent_blocks },
            };
        } else {
            plans["kv_evict"] = json { { "active", false }, { "status", "disabled" } };
        }

        plans["block_sparse_attn"] = sandrune_block_sparse_active ? json {
            { "active",             true },
            { "status",             "ok" },
            { "prune_enabled",      sandrune_opt_block_sparse_prune },
            { "page_tokens",        k_sandrune_block_sparse_page_tokens },
            { "expected_head_dim",  sandrune_block_sparse_cfg.expected_head_dim },
            { "sink_pages",         sandrune_block_sparse_cfg.sink_pages },
            { "local_window_pages", sandrune_block_sparse_cfg.local_window_pages },
            { "top_k_middle",       sandrune_block_sparse_cfg.top_k_middle },
            { "last_total_pages",   sandrune_block_sparse_last_total_pages },
            { "last_selected_pages", sandrune_block_sparse_last_sel_pages },
            { "last_skipped_pages", sandrune_block_sparse_last_skip_pages },
            { "last_saved_ratio",    sandrune_block_sparse_last_saved_ratio },
            { "scoring_basis",       "token_feature_envelope" },
            { "dual_channel_dc_box", sandrune_block_sparse_cfg.dual_channel_midpoint },
            { "execution_scope",     sandrune_opt_block_sparse_prune ? "kv_seq_rm_compaction" : "control_plane_selector" },
            { "kv_buffer_resized",   false },
        } : json { { "active", false }, { "status", "disabled" } };

        plans["mla_latent"] = sandrune_mla_latent_active ? json {
            { "active",            true },
            { "eligible",          sandrune_mla_eligible },
            { "status",            sandrune_mla_eligible ? "ok" : "ineligible" },
            { "reason",            sandrune_mla_reason },
            { "kv_lora_rank",      sandrune_mla_kv_lora_rank },
            { "active_seq_len",    sandrune_mla_last_seq_len },
            { "compression_ratio", sandrune_mla_eligible
                                       ? (sandrune_mla_last_slot_plan.valid ? sandrune_mla_last_slot_plan.compression_ratio : sandrune_mla_plan.compression_ratio)
                                       : 1.0 },
            { "savings_fraction",  sandrune_mla_eligible
                                       ? (sandrune_mla_last_slot_plan.valid ? sandrune_mla_last_slot_plan.savings_fraction : sandrune_mla_plan.savings_fraction)
                                       : 0.0 },
            { "mha_bytes",         sandrune_mla_eligible ? sandrune_mla_last_slot_plan.mha_bytes : static_cast<uint64_t>(0) },
            { "mla_bytes",         sandrune_mla_eligible ? sandrune_mla_last_slot_plan.selected_mla_bytes : static_cast<uint64_t>(0) },
            { "saved_bytes",       sandrune_mla_eligible ? sandrune_mla_est_saved_bytes : static_cast<uint64_t>(0) },
            { "absorbed_q_bytes",  sandrune_mla_eligible ? sandrune_mla_last_absorbed_q_bytes : static_cast<uint64_t>(0) },
            { "execution_scope",   "control_plane_estimator" },
            { "kv_buffer_resized", false },
        } : json { { "active", false }, { "status", "disabled" } };

        plans["kv_crosslayer"] = sandrune_kv_crosslayer_active ? json {
            { "active",                    true },
            { "status",                    "ok" },
            { "topology",                  server_kv_crosslayer::kv_topology_name(sandrune_kv_crosslayer_plan.topology) },
            { "n_layers",                  sandrune_kv_crosslayer_plan.n_layers },
            { "physical_kv_layers",        sandrune_kv_crosslayer_plan.physical_kv_layers },
            { "saved_kv_bytes",            sandrune_kv_crosslayer_plan.saved_kv_bytes },
            { "kv_reduction_ratio",        sandrune_kv_crosslayer_plan.kv_reduction_ratio },
            { "active_seq_len",            sandrune_kv_crosslayer_last_seq_len },
            { "active_standard_kv_bytes",  sandrune_kv_crosslayer_last_slot_plan.standard_kv_bytes },
            { "active_shared_kv_bytes",    sandrune_kv_crosslayer_last_slot_plan.shared_kv_bytes },
            { "active_saved_kv_bytes",     sandrune_kv_crosslayer_est_saved_bytes },
            { "active_kv_reduction_ratio", sandrune_kv_crosslayer_last_slot_plan.valid ? sandrune_kv_crosslayer_last_slot_plan.kv_reduction_ratio : 1.0 },
        } : json { { "active", false }, { "status", "disabled" } };

        plans["spec_sched"] = sandrune_spec_sched_active ? json {
            { "active",              true },
            { "status",              "ok" },
            { "ubatch_budget",       sandrune_spec_sched.config.ubatch_budget },
            { "max_slots",           sandrune_spec_sched.config.max_slots },
            { "verify_bucket_width", sandrune_spec_sched.config.verify_bucket_width },
            { "max_draft_len",       sandrune_spec_sched.config.max_draft_len },
        } : json { { "active", false }, { "status", "disabled" } };

        plans["prefix_index"] = sandrune_prefix_index != nullptr ? json {
            { "active",       true },
            { "status",       "ok" },
            { "dir_set",      !sandrune_prefix_index_dir.empty() },
            { "total_bytes",  sandrune_prefix_index->total_bytes() },
            { "model_fp",     server_prefix_index::hash_to_hex(sandrune_base_fp.model) },
            { "kv_policy_fp", server_prefix_index::hash_to_hex(sandrune_base_fp.kv_policy) },
            { "rope_fp",      server_prefix_index::hash_to_hex(sandrune_base_fp.rope) },
        } : json { { "active", false }, { "status", "disabled" } };

        json counters = {
            { "radix_hits",                   slot_sched.radix_hits },
            { "radix_matched_blocks",         slot_sched.radix_matched_blocks },
            { "radix_kv_copied_tokens",       slot_sched.radix_kv_copied_tokens },
            { "cache_sched_hits",             slot_sched.cache_sched_hits },
            { "snapshot_count",               std::max<size_t>(slot_sched.snapshot_store.snapshot_count(), sandrune_snapshot_lru.size()) },
            { "snapshot_hits",                slot_sched.snapshot_hits },
            { "snapshot_restored_tokens",     sandrune_snapshot_restored_tokens },
            { "prefix_index_entries",         sandrune_prefix_index ? sandrune_prefix_index->size() : static_cast<size_t>(0) },
            { "prefix_index_hits",            sandrune_prefix_index_hits },
            { "prefix_index_restored_tokens", sandrune_prefix_index_restored_tokens },
            { "spec_sched_batches",           sandrune_spec_sched_batches.load(std::memory_order_relaxed) },
            { "spec_sched_verify_groups",     sandrune_spec_sched_verify_groups.load(std::memory_order_relaxed) },
            { "spec_sched_clamped_slots",     sandrune_spec_sched_clamped_slots.load(std::memory_order_relaxed) },
            { "spec_sched_tokens_clamped",    sandrune_spec_sched_tokens_clamped.load(std::memory_order_relaxed) },
            { "spec_sched_verify_batches_ordered", sandrune_spec_sched_verify_batches_ordered.load(std::memory_order_relaxed) },
            { "spec_sched_ubatch_splits_avoided",  sandrune_spec_sched_ubatch_splits_avoided.load(std::memory_order_relaxed) },
            { "kv_evict_blocks_evicted",      sandrune_kv_evict_blocks_evicted },
            { "block_sparse_evals",           sandrune_block_sparse_evals },
            { "block_sparse_pages_selected",  sandrune_block_sparse_pages_selected },
            { "block_sparse_pages_skipped",   sandrune_block_sparse_pages_skipped },
            { "block_sparse_pages_pruned",    sandrune_block_sparse_pages_pruned },
            { "kv_head_alloc_updates",        sandrune_kv_head_alloc_updates },
            { "kv_head_alloc_est_saved_bytes", sandrune_kv_head_est_saved_bytes },
            { "mla_latent_evals",             sandrune_mla_latent_evals },
            { "mla_latent_est_saved_bytes",   sandrune_mla_est_saved_bytes },
            { "kv_crosslayer_evals",          sandrune_kv_crosslayer_evals },
            { "kv_crosslayer_est_saved_bytes", sandrune_kv_crosslayer_est_saved_bytes },
            { "sv07_groups_coalesced",        sandrune_sv07_groups_coalesced.load(std::memory_order_relaxed) },
            { "sv07_children_attached",       sandrune_sv07_children_attached.load(std::memory_order_relaxed) },
            { "sv07_saved_prefill_tokens",    sandrune_sv07_saved_prefill_tokens.load(std::memory_order_relaxed) },
        };

        return json {
            { "enabled_flags", enabled_flags },
            { "plans",         plans },
            { "counters",      counters },
        };
    }

    // KV-01: real cross-slot KV prefix sharing via llama_memory_seq_rm + llama_memory_seq_cp.
    // Default off; runs only when SANDRUNE_RADIX_PREFIX=1.
    bool sandrune_try_radix_seq_cp(
            server_slot &                                 slot,
            const server_task &                           task,
            const std::vector<common_adapter_lora_info> & task_loras) {
        static constexpr int k_min_radix_lcp = 16;

        if (!slot_sched.enable_radix_prefix) {
            return false;
        }
        if (task.type != SERVER_TASK_TYPE_COMPLETION || !task.params.cache_prompt || task.is_stateless()) {
            return false;
        }
        if (task.tokens.empty() || task.tokens.has_mtmd || mctx != nullptr) {
            return false;
        }
        if (slot.ctx_tgt == nullptr || slot.is_processing() || lora_all_alora(task_loras)) {
            return false;
        }

        // llama_kv_cache::seq_cp returns early without copying when PRO_KV is active.
        const char * env_prokv = std::getenv("SANDRUNE_PRO_KV");
        if (env_prokv != nullptr && env_prokv[0] != '\0' && !(env_prokv[0] == '0' && env_prokv[1] == '\0')) {
            return false;
        }

        // Skip recurrent/hybrid models because recurrent state cannot be sliced at arbitrary lcp.
        const llama_model * model_tgt = llama_get_model(slot.ctx_tgt);
        if (model_tgt == nullptr || llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt)) {
            return false;
        }
        const int32_t n_swa_tgt = llama_model_n_swa(model_tgt);
        llama_memory_t mem_tgt = llama_get_memory(slot.ctx_tgt);
        if (mem_tgt == nullptr) {
            return false;
        }

        int32_t n_swa_dft = 0;
        llama_memory_t mem_dft = nullptr;
        if (slot.ctx_dft != nullptr) {
            const llama_model * model_dft = llama_get_model(slot.ctx_dft);
            if (model_dft == nullptr || llama_model_is_recurrent(model_dft) || llama_model_is_hybrid(model_dft)) {
                return false;
            }
            n_swa_dft = llama_model_n_swa(model_dft);
            mem_dft = llama_get_memory(slot.ctx_dft);
            if (mem_dft == nullptr) {
                return false;
            }
        }

        int slot_own_lcp = 0;
        if (!slot.prompt.tokens.empty() &&
            !slot.prompt.tokens.has_mtmd &&
            !lora_should_clear_cache(slot.prompt.lora, task_loras) &&
            slot.prompt.kloop_plan_index == task.kloop_plan_index &&
            (task.kloop_plan_index < 0 || slot.prompt.kloop_plan_digest == task.kloop_plan_digest)) {
            slot_own_lcp = static_cast<int>(slot.prompt.tokens.get_common_prefix(task.tokens));
        }

        const server_slot * best_donor = nullptr;
        int best_lcp = 0;
        llama_pos best_donor_pos_min     = 0;
        llama_pos best_donor_dft_pos_min = 0;

        for (const auto & donor : slots) {
            if (donor.id == slot.id) {
                continue;
            }
            if (donor.ctx_tgt != slot.ctx_tgt || donor.ctx_dft != slot.ctx_dft) {
                continue;
            }
            // Cross-stream seq_cp defers buffer copy until next update; require idle donor there.
            if (!params_base.kv_unified && donor.is_processing()) {
                continue;
            }
            if (params_base.kv_unified && donor.is_processing() && donor.state != SLOT_STATE_GENERATING) {
                continue;
            }
            if (donor.prompt.tokens.empty() || donor.prompt.tokens.has_mtmd) {
                continue;
            }
            if (donor.kloop_plan_index != task.kloop_plan_index ||
                donor.prompt.kloop_plan_index != task.kloop_plan_index ||
                (task.kloop_plan_index >= 0 && donor.prompt.kloop_plan_digest != task.kloop_plan_digest)) {
                continue;
            }
            if (!are_lora_equal(donor.prompt.lora, task_loras)) {
                continue;
            }

            const int raw_lcp = static_cast<int>(donor.prompt.tokens.get_common_prefix(task.tokens));
            if (raw_lcp < k_min_radix_lcp || raw_lcp <= slot_own_lcp || raw_lcp <= best_lcp) {
                continue;
            }

            const llama_pos donor_pos_min = llama_memory_seq_pos_min(mem_tgt, donor.id);
            const llama_pos donor_pos_max = llama_memory_seq_pos_max(mem_tgt, donor.id);
            if (donor_pos_min < 0 || donor_pos_max < 0) {
                continue;
            }
            if (donor_pos_min > 0 && n_swa_tgt <= 0) {
                // Non-ISWA models must start at position 0.
                continue;
            }

            int cand_lcp = std::min<int>(raw_lcp, static_cast<int>(donor_pos_max) + 1);
            if (slot.n_ctx > 0 && cand_lcp >= slot.n_ctx) {
                cand_lcp = slot.n_ctx - 1;
            }
            if (donor_pos_min > 0) {
                // On ISWA models, require donor_pos_min < cand_lcp and an intact SWA window at cand_lcp.
                if (donor_pos_min >= cand_lcp) {
                    continue;
                }
                const bool swa_exact_tail = (cand_lcp == static_cast<int>(donor_pos_max) + 1);
                const bool swa_reuse_ok   = (static_cast<int>(donor_pos_min) < std::max(0, cand_lcp - n_swa_tgt + 2));
                if (!params_base.swa_full && !swa_exact_tail && !(cand_lcp >= static_cast<int>(donor_pos_max) && swa_reuse_ok)) {
                    continue;
                }
            }

            llama_pos dft_pos_min = 0;
            if (mem_dft != nullptr) {
                dft_pos_min = llama_memory_seq_pos_min(mem_dft, donor.id);
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, donor.id);
                if (dft_pos_min < 0 || dft_pos_max < 0) {
                    continue;
                }
                if (dft_pos_min > 0 && n_swa_dft <= 0) {
                    continue;
                }
                cand_lcp = std::min<int>(cand_lcp, static_cast<int>(dft_pos_max) + 1);
                if (dft_pos_min > 0) {
                    if (dft_pos_min >= cand_lcp) {
                        continue;
                    }
                    const bool dft_exact_tail = (cand_lcp == static_cast<int>(dft_pos_max) + 1);
                    const bool dft_reuse_ok   = (static_cast<int>(dft_pos_min) < std::max(0, cand_lcp - n_swa_dft + 2));
                    if (!params_base.swa_full && !dft_exact_tail && !(cand_lcp >= static_cast<int>(dft_pos_max) && dft_reuse_ok)) {
                        continue;
                    }
                }
                if (donor_pos_min > 0) {
                    if (donor_pos_min >= cand_lcp) {
                        continue;
                    }
                    const bool swa_exact_tail = (cand_lcp == static_cast<int>(donor_pos_max) + 1);
                    const bool swa_reuse_ok   = (static_cast<int>(donor_pos_min) < std::max(0, cand_lcp - n_swa_tgt + 2));
                    if (!params_base.swa_full && !swa_exact_tail && !(cand_lcp >= static_cast<int>(donor_pos_max) && swa_reuse_ok)) {
                        continue;
                    }
                }
            }
            if (donor.prompt.tokens.pos_next(cand_lcp) != static_cast<llama_pos>(cand_lcp)) {
                continue;
            }
            if (cand_lcp >= k_min_radix_lcp && cand_lcp > slot_own_lcp && cand_lcp > best_lcp) {
                best_donor             = &donor;
                best_lcp               = cand_lcp;
                best_donor_pos_min     = donor_pos_min;
                best_donor_dft_pos_min = dft_pos_min;
            }
        }

        if (best_donor == nullptr || best_lcp < k_min_radix_lcp) {
            return false;
        }

        llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
        if (params_base.kv_unified) {
            llama_memory_seq_cp(mem_tgt, best_donor->id, slot.id, 0, best_lcp);
        } else {
            // Non-unified KV requires full-buffer seq_cp followed by trailing seq_rm.
            llama_memory_seq_cp(mem_tgt, best_donor->id, slot.id, 0, -1);
            if (!llama_memory_seq_rm(mem_tgt, slot.id, best_lcp, -1)) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                slot.prompt.clear();
                return false;
            }
        }
        const llama_pos post_tgt_min = llama_memory_seq_pos_min(mem_tgt, slot.id);
        const llama_pos post_tgt_max = llama_memory_seq_pos_max(mem_tgt, slot.id);
        const bool tgt_min_ok = (best_donor_pos_min == 0)
                ? (post_tgt_min == 0)
                : (post_tgt_min >= 0 && post_tgt_min <= best_donor_pos_min && post_tgt_min < best_lcp);
        if (!tgt_min_ok || post_tgt_max < best_lcp - 1) {
            llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
            slot.prompt.clear();
            return false;
        }

        if (mem_dft != nullptr) {
            llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
            if (params_base.kv_unified) {
                llama_memory_seq_cp(mem_dft, best_donor->id, slot.id, 0, best_lcp);
            } else {
                llama_memory_seq_cp(mem_dft, best_donor->id, slot.id, 0, -1);
                if (!llama_memory_seq_rm(mem_dft, slot.id, best_lcp, -1)) {
                    llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                    llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
                    slot.prompt.clear();
                    return false;
                }
            }
            const llama_pos post_dft_min = llama_memory_seq_pos_min(mem_dft, slot.id);
            const llama_pos post_dft_max = llama_memory_seq_pos_max(mem_dft, slot.id);
            const bool dft_min_ok = (best_donor_dft_pos_min == 0)
                    ? (post_dft_min == 0)
                    : (post_dft_min >= 0 && post_dft_min <= best_donor_dft_pos_min && post_dft_min < best_lcp);
            if (!dft_min_ok || post_dft_max < best_lcp - 1) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
                slot.prompt.clear();
                return false;
            }
        }

        slot.prompt.clear();
        slot.prompt.tokens            = best_donor->prompt.tokens.clone();
        slot.prompt.tokens.keep_first(static_cast<size_t>(best_lcp));
        slot.prompt.lora              = task_loras;
        slot.prompt.kloop_plan_index  = task.kloop_plan_index;
        slot.prompt.kloop_plan_digest = task.kloop_plan_digest;

        slot_sched.radix_kv_copied_tokens += static_cast<uint64_t>(best_lcp);
        sandrune_refresh_multipliers_snapshot();

        SLT_INF(slot, "KV-01 radix seq_cp: donor=%d -> slot=%d lcp=%d\n",
                best_donor->id, slot.id, best_lcp);
        return true;
    }

    int sandrune_slot_own_lcp(
            const server_slot &                           slot,
            const server_task &                           task,
            const std::vector<common_adapter_lora_info> & task_loras) const {
        if (slot.prompt.tokens.empty() ||
            slot.prompt.tokens.has_mtmd ||
            lora_should_clear_cache(slot.prompt.lora, task_loras) ||
            slot.prompt.kloop_plan_index != task.kloop_plan_index ||
            (task.kloop_plan_index >= 0 && slot.prompt.kloop_plan_digest != task.kloop_plan_digest)) {
            return 0;
        }
        return static_cast<int>(slot.prompt.tokens.get_common_prefix(task.tokens));
    }

    // KV-08: capture real in-RAM KV bytes for a completed slot into the bounded LRU map.
    void sandrune_try_snapshot_capture(const server_slot & slot) {
        if (!sandrune_opt_prefix_snapshots) {
            return;
        }
        if (slot.ctx_tgt == nullptr || slot.truncated || mctx != nullptr || slot.stop == STOP_TYPE_NONE) {
            return;
        }
        if (slot.task == nullptr || slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
            !slot.task->params.cache_prompt || slot.task->is_stateless() || slot.task->is_child() || slot.audio_stream) {
            return;
        }
        if (slot.prompt.tokens.empty() || slot.prompt.tokens.has_mtmd || lora_all_alora(slot.prompt.lora)) {
            return;
        }
        const llama_model * model_tgt_cur = llama_get_model(slot.ctx_tgt);
        if (model_tgt_cur == nullptr || llama_model_is_recurrent(model_tgt_cur) || llama_model_is_hybrid(model_tgt_cur)) {
            return;
        }
        llama_memory_t mem_tgt = llama_get_memory(slot.ctx_tgt);
        if (mem_tgt == nullptr) {
            return;
        }
        const llama_pos pos_min = llama_memory_seq_pos_min(mem_tgt, slot.id);
        const llama_pos pos_max = llama_memory_seq_pos_max(mem_tgt, slot.id);
        if (pos_min != 0 || pos_max < 0) {
            return;
        }
        size_t n_tok = std::min<size_t>(slot.prompt.tokens.size(), static_cast<size_t>(pos_max) + 1);

        llama_memory_t mem_dft = nullptr;
        if (slot.ctx_dft != nullptr) {
            const llama_model * model_dft_cur = llama_get_model(slot.ctx_dft);
            if (model_dft_cur == nullptr || llama_model_is_recurrent(model_dft_cur) || llama_model_is_hybrid(model_dft_cur)) {
                return;
            }
            mem_dft = llama_get_memory(slot.ctx_dft);
            if (mem_dft == nullptr) {
                return;
            }
            const llama_pos dft_pos_min = llama_memory_seq_pos_min(mem_dft, slot.id);
            const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, slot.id);
            if (dft_pos_min != 0 || dft_pos_max < 0) {
                return;
            }
            n_tok = std::min<size_t>(n_tok, static_cast<size_t>(dft_pos_max) + 1);
        }

        if (n_tok < k_sandrune_min_auto_prefix_tokens) {
            return;
        }
        if (slot.prompt.tokens.pos_next(n_tok) != static_cast<llama_pos>(n_tok)) {
            return;
        }

        const auto & full_toks = slot.prompt.tokens.get_tokens();
        std::vector<int32_t> toks(full_toks.begin(), full_toks.begin() + static_cast<ptrdiff_t>(n_tok));
        const std::string policy_fp = slot_sched.compute_policy_fingerprint(
                slot.prompt.lora, slot.prompt.kloop_plan_index, slot.prompt.kloop_plan_digest);

        sandrune_kv_snapshot_key key;
        key.prefix_hash        = server_prefix_index::hash_tokens(toks);
        key.n_tokens           = n_tok;
        key.policy_fingerprint = policy_fp;

        const auto existing = sandrune_snapshot_map.find(key);
        if (existing != sandrune_snapshot_map.end()) {
            if (existing->second->tokens == toks) {
                sandrune_snapshot_lru.splice(sandrune_snapshot_lru.begin(), sandrune_snapshot_lru, existing->second);
                return;
            }
            // Extremely unlikely hash collision: drop stale entry before inserting new one.
            sandrune_snapshot_cur_bytes -= existing->second->byte_size;
            sandrune_snapshot_lru.erase(existing->second);
            sandrune_snapshot_map.erase(existing);
        }

        const size_t size_tgt = llama_state_seq_get_size_ext(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t size_dft = slot.ctx_dft ? llama_state_seq_get_size_ext(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (size_tgt == 0 || size_dft > std::numeric_limits<size_t>::max() - size_tgt) {
            return;
        }
        const size_t total_sz = size_tgt + size_dft;
        const bool fits_ram  = (sandrune_snapshot_max_bytes > 0 && total_sz <= sandrune_snapshot_max_bytes);
        const bool fits_nvme = (sandrune_kv_paged_offload.active() && total_sz <= sandrune_kv_paged_offload.max_bytes());
        if (!fits_ram && !fits_nvme) {
            return;
        }

        sandrune_kv_snapshot_entry entry;
        entry.key               = key;
        entry.tokens            = std::move(toks);
        entry.lora              = slot.prompt.lora;
        entry.kloop_plan_index  = slot.prompt.kloop_plan_index;
        entry.kloop_plan_digest = slot.prompt.kloop_plan_digest;
        entry.byte_size         = total_sz;
        try {
            entry.data_tgt.resize(size_tgt);
            entry.data_dft.resize(size_dft);
        } catch (const std::bad_alloc &) {
            return;
        }

        const size_t n_tgt = llama_state_seq_get_data_ext(
                slot.ctx_tgt, entry.data_tgt.data(), size_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = slot.ctx_dft
                ? llama_state_seq_get_data_ext(slot.ctx_dft, entry.data_dft.data(), size_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE)
                : 0;
        if (n_tgt != size_tgt || n_dft != size_dft) {
            SRV_WRN("KV-08 snapshot capture incomplete for slot %d (tgt=%zu/%zu dft=%zu/%zu)\n",
                    slot.id, n_tgt, size_tgt, n_dft, size_dft);
            return;
        }

        if (!fits_ram) {
            // Snapshot exceeds Tier-1 RAM budget; demote directly to Tier-2 NVMe swap.
            if (sandrune_kv_paged_offload.demote_to_nvme(
                    entry.tokens, entry.key.policy_fingerprint,
                    entry.kloop_plan_index, entry.kloop_plan_digest,
                    entry.data_tgt, entry.data_dft) != 0) {
                SLT_INF(slot, "KV-06 direct NVMe offload: n_tokens=%zu bytes=%zu nvme_entries=%zu\n",
                        n_tok, total_sz, sandrune_kv_paged_offload.size());
            }
            return;
        }

        while (!sandrune_snapshot_lru.empty() &&
               sandrune_snapshot_cur_bytes > sandrune_snapshot_max_bytes - total_sz) {
            const auto & victim = sandrune_snapshot_lru.back();
            if (sandrune_kv_paged_offload.active()) {
                sandrune_kv_paged_offload.demote_to_nvme(
                        victim.tokens, victim.key.policy_fingerprint,
                        victim.kloop_plan_index, victim.kloop_plan_digest,
                        victim.data_tgt, victim.data_dft);
            }
            sandrune_snapshot_cur_bytes -= victim.byte_size;
            sandrune_snapshot_map.erase(victim.key);
            sandrune_snapshot_lru.pop_back();
        }

        sandrune_snapshot_lru.push_front(std::move(entry));
        sandrune_snapshot_map[key] = sandrune_snapshot_lru.begin();
        sandrune_snapshot_cur_bytes += total_sz;
        slot_sched.record_cached_prefix(slot.prompt, total_sz);
        sandrune_refresh_multipliers_snapshot();

        SLT_INF(slot, "KV-08 snapshot captured: n_tokens=%zu bytes=%zu total_snaps=%zu\n",
                n_tok, total_sz, sandrune_snapshot_lru.size());
    }

    // KV-08 + KV-06: restore longest matching KV prefix from Tier-1 RAM or Tier-2 NVMe swap.
    bool sandrune_try_snapshot_restore(
            server_slot &                                 slot,
            const server_task &                           task,
            const std::vector<common_adapter_lora_info> & task_loras) {
        if (!sandrune_opt_prefix_snapshots ||
            (sandrune_snapshot_lru.empty() && sandrune_kv_paged_offload.size() == 0)) {
            return false;
        }
        if (task.type != SERVER_TASK_TYPE_COMPLETION || !task.params.cache_prompt || task.is_stateless()) {
            return false;
        }
        if (task.tokens.empty() || task.tokens.has_mtmd || mctx != nullptr ||
            task.tokens.size() < k_sandrune_min_auto_prefix_tokens) {
            return false;
        }
        if (slot.ctx_tgt == nullptr || slot.is_processing() || lora_all_alora(task_loras)) {
            return false;
        }
        const llama_model * model_tgt_cur = llama_get_model(slot.ctx_tgt);
        if (model_tgt_cur == nullptr || llama_model_is_recurrent(model_tgt_cur) || llama_model_is_hybrid(model_tgt_cur)) {
            return false;
        }
        llama_memory_t mem_tgt = llama_get_memory(slot.ctx_tgt);
        if (mem_tgt == nullptr) {
            return false;
        }
        llama_memory_t mem_dft = nullptr;
        if (slot.ctx_dft != nullptr) {
            const llama_model * model_dft_cur = llama_get_model(slot.ctx_dft);
            if (model_dft_cur == nullptr || llama_model_is_recurrent(model_dft_cur) || llama_model_is_hybrid(model_dft_cur)) {
                return false;
            }
            mem_dft = llama_get_memory(slot.ctx_dft);
            if (mem_dft == nullptr) {
                return false;
            }
        }

        const int slot_own_lcp = sandrune_slot_own_lcp(slot, task, task_loras);
        const std::string req_policy_fp = slot_sched.compute_policy_fingerprint(
                task_loras, task.kloop_plan_index, task.kloop_plan_digest);
        const auto & req_toks = task.tokens.get_tokens();

        auto best_it = sandrune_snapshot_lru.end();
        int best_lcp = 0;

        for (auto it = sandrune_snapshot_lru.begin(); it != sandrune_snapshot_lru.end(); ++it) {
            if (it->key.policy_fingerprint != req_policy_fp) {
                continue;
            }
            if (it->kloop_plan_index != task.kloop_plan_index ||
                (task.kloop_plan_index >= 0 && it->kloop_plan_digest != task.kloop_plan_digest)) {
                continue;
            }
            if (!are_lora_equal(it->lora, task_loras)) {
                continue;
            }
            if ((slot.ctx_dft != nullptr) != (!it->data_dft.empty())) {
                continue;
            }
            const size_t limit = std::min(req_toks.size(), it->tokens.size());
            size_t lcp = 0;
            while (lcp < limit && req_toks[lcp] == it->tokens[lcp]) {
                ++lcp;
            }
            if (slot.n_ctx > 0 && static_cast<int>(lcp) >= slot.n_ctx) {
                lcp = static_cast<size_t>(slot.n_ctx - 1);
            }
            if (lcp < k_sandrune_min_auto_prefix_tokens ||
                static_cast<int>(lcp) <= slot_own_lcp ||
                static_cast<int>(lcp) <= best_lcp) {
                continue;
            }
            best_it  = it;
            best_lcp = static_cast<int>(lcp);
        }

        // KV-06: check Tier-2 NVMe swap if it strictly beats both slot_own_lcp and Tier-1 RAM best_lcp.
        const size_t min_lcp_excl = static_cast<size_t>(std::max(slot_own_lcp, best_lcp));
        const size_t max_lcp_cap  = slot.n_ctx > 0 ? static_cast<size_t>(slot.n_ctx - 1) : 0;
        const auto nvme_cand = sandrune_kv_paged_offload.find_best_match(
                req_toks, req_policy_fp, task.kloop_plan_index, task.kloop_plan_digest,
                slot.ctx_dft != nullptr, k_sandrune_min_auto_prefix_tokens, min_lcp_excl, max_lcp_cap);

        std::vector<int32_t> promoted_tokens;
        std::vector<uint8_t> promoted_tgt;
        std::vector<uint8_t> promoted_dft;
        bool using_nvme = false;

        if (nvme_cand.swap_id != 0 && static_cast<int>(nvme_cand.lcp) > best_lcp) {
            if (sandrune_kv_paged_offload.promote_from_nvme(
                    nvme_cand.swap_id, promoted_tokens, promoted_tgt, promoted_dft)) {
                best_lcp   = static_cast<int>(nvme_cand.lcp);
                using_nvme = true;
            }
        }

        if (!using_nvme && (best_it == sandrune_snapshot_lru.end() || best_lcp < static_cast<int>(k_sandrune_min_auto_prefix_tokens))) {
            return false;
        }

        const std::vector<int32_t> & src_tokens = using_nvme ? promoted_tokens : best_it->tokens;
        const std::vector<uint8_t> & src_tgt    = using_nvme ? promoted_tgt    : best_it->data_tgt;
        const std::vector<uint8_t> & src_dft    = using_nvme ? promoted_dft    : best_it->data_dft;

        llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
        const size_t n_tgt = llama_state_seq_set_data_ext(
                slot.ctx_tgt, src_tgt.data(), src_tgt.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (n_tgt != src_tgt.size()) {
            llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
            slot.prompt.clear();
            return false;
        }
        if (best_lcp < static_cast<int>(src_tokens.size())) {
            if (!llama_memory_seq_rm(mem_tgt, slot.id, best_lcp, -1)) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                slot.prompt.clear();
                return false;
            }
        }
        if (llama_memory_seq_pos_min(mem_tgt, slot.id) != 0 ||
            llama_memory_seq_pos_max(mem_tgt, slot.id) < best_lcp - 1) {
            llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
            slot.prompt.clear();
            return false;
        }

        if (mem_dft != nullptr) {
            llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
            const size_t n_dft = llama_state_seq_set_data_ext(
                    slot.ctx_dft, src_dft.data(), src_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (n_dft != src_dft.size()) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
                slot.prompt.clear();
                return false;
            }
            if (best_lcp < static_cast<int>(src_tokens.size())) {
                if (!llama_memory_seq_rm(mem_dft, slot.id, best_lcp, -1)) {
                    llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                    llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
                    slot.prompt.clear();
                    return false;
                }
            }
            if (llama_memory_seq_pos_min(mem_dft, slot.id) != 0 ||
                llama_memory_seq_pos_max(mem_dft, slot.id) < best_lcp - 1) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
                slot.prompt.clear();
                return false;
            }
        }

        slot.prompt.clear();
        llama_tokens restored_prefix(src_tokens.begin(), src_tokens.begin() + best_lcp);
        slot.prompt.tokens.insert(restored_prefix);
        slot.prompt.lora              = task_loras;
        slot.prompt.kloop_plan_index  = task.kloop_plan_index;
        slot.prompt.kloop_plan_digest = task.kloop_plan_digest;

        if (!using_nvme) {
            sandrune_snapshot_lru.splice(sandrune_snapshot_lru.begin(), sandrune_snapshot_lru, best_it);
        }
        slot_sched.snapshot_hits++;
        sandrune_snapshot_restored_tokens += static_cast<uint64_t>(best_lcp);
        sandrune_refresh_multipliers_snapshot();

        SLT_INF(slot, "%s snapshot restored: slot=%d lcp=%d\n",
                using_nvme ? "KV-06 NVMe" : "KV-08 RAM", slot.id, best_lcp);
        return true;
    }

    // SV-06: auto-save completed slot KV state to disk inside SANDRUNE_PREFIX_INDEX_DIR.
    void sandrune_try_prefix_index_autosave(const server_slot & slot) {
        if (sandrune_prefix_index_dir.empty() || !sandrune_prefix_index) {
            return;
        }
        if (slot.ctx_tgt == nullptr || slot.truncated || mctx != nullptr || slot.stop == STOP_TYPE_NONE) {
            return;
        }
        if (slot.task == nullptr || slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
            !slot.task->params.cache_prompt || slot.task->is_stateless() || slot.task->is_child() || slot.audio_stream) {
            return;
        }
        if (slot.prompt.tokens.empty() || slot.prompt.tokens.has_mtmd ||
            lora_all_alora(slot.prompt.lora) || !server_slot_sched::is_lora_persistable(slot.prompt.lora)) {
            return;
        }
        const llama_model * model_tgt_cur = llama_get_model(slot.ctx_tgt);
        if (model_tgt_cur == nullptr || llama_model_is_recurrent(model_tgt_cur) || llama_model_is_hybrid(model_tgt_cur)) {
            return;
        }
        llama_memory_t mem_tgt = llama_get_memory(slot.ctx_tgt);
        if (mem_tgt == nullptr) {
            return;
        }
        const llama_pos pos_min = llama_memory_seq_pos_min(mem_tgt, slot.id);
        const llama_pos pos_max = llama_memory_seq_pos_max(mem_tgt, slot.id);
        if (pos_min != 0 || pos_max < 0) {
            return;
        }
        size_t n_tok = std::min<size_t>(slot.prompt.tokens.size(), static_cast<size_t>(pos_max) + 1);
        if (slot.ctx_dft != nullptr) {
            const llama_model * model_dft_cur = llama_get_model(slot.ctx_dft);
            if (model_dft_cur == nullptr || llama_model_is_recurrent(model_dft_cur) || llama_model_is_hybrid(model_dft_cur)) {
                return;
            }
            llama_memory_t mem_dft = llama_get_memory(slot.ctx_dft);
            if (mem_dft == nullptr) {
                return;
            }
            const llama_pos dft_pos_min = llama_memory_seq_pos_min(mem_dft, slot.id);
            const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, slot.id);
            if (dft_pos_min != 0 || dft_pos_max < 0) {
                return;
            }
            n_tok = std::min<size_t>(n_tok, static_cast<size_t>(dft_pos_max) + 1);
        }

        if (n_tok < k_sandrune_min_auto_prefix_tokens) {
            return;
        }
        if (slot.prompt.tokens.pos_next(n_tok) != static_cast<llama_pos>(n_tok)) {
            return;
        }

        const auto & full_toks = slot.prompt.tokens.get_tokens();
        std::vector<int32_t> toks(full_toks.begin(), full_toks.begin() + static_cast<ptrdiff_t>(n_tok));
        const size_t aligned_len = (n_tok / k_sandrune_auto_prefix_block_size) * k_sandrune_auto_prefix_block_size;
        if (aligned_len < k_sandrune_min_auto_prefix_tokens) {
            return;
        }

        const auto fp = sandrune_slot_index_fp(
                slot.prompt.lora, slot.prompt.kloop_plan_index, slot.prompt.kloop_plan_digest);
        const auto aligned_hash = server_prefix_index::hash_tokens(toks.data(), aligned_len);
        const auto comp_key     = server_prefix_index::compute_composite_key(fp, aligned_hash, static_cast<uint64_t>(aligned_len));
        const std::string filename = server_prefix_index::hash_to_hex(comp_key).substr(0, 32) + ".kvbin";
        if (!server_prefix_index::is_valid_slot_filename(filename)) {
            return;
        }

        const std::filesystem::path target_path = std::filesystem::path(sandrune_prefix_index_dir) / filename;
        // Skip redundant rewrite if an entry with equal or longer saved tokens already exists on disk.
        if (const auto * existing_meta = sandrune_prefix_sidecar.find(filename)) {
            if (existing_meta->key_fp == fp && existing_meta->tokens.size() >= toks.size()) {
#ifndef _WIN32
                std::string probe_err;
                if (sandrune_probe_regular_file_nonblocking(target_path, probe_err) == 1) {
                    return;
                }
#else
                std::error_code ec;
                const auto st = std::filesystem::symlink_status(target_path, ec);
                if (!ec && !std::filesystem::is_symlink(st) && std::filesystem::is_regular_file(st)) {
                    return;
                }
#endif
            }
        }

        // Refuse to overwrite a symlink or non-regular file at the destination path.
#ifndef _WIN32
        std::string target_err;
        if (sandrune_probe_regular_file_nonblocking(target_path, target_err) < 0) {
            SRV_WRN("SV-06 auto-save refused unsafe target '%s': %s\n",
                    target_path.string().c_str(), target_err.c_str());
            return;
        }
#else
        {
            std::error_code ec;
            const auto st = std::filesystem::symlink_status(target_path, ec);
            if (!ec && (std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st))) {
                SRV_WRN("SV-06 auto-save refused unsafe target '%s'\n", target_path.string().c_str());
                return;
            }
        }
#endif

        server_tokens save_tokens = slot.prompt.tokens.clone();
        if (save_tokens.size() > n_tok) {
            save_tokens.keep_first(n_tok);
        }
        std::vector<char> packed;
        try {
            packed = save_tokens.serialize();
        } catch (const std::exception & e) {
            SRV_WRN("SV-06 auto-save serialize failed: %s\n", e.what());
            return;
        }
        if (packed.size() % sizeof(llama_token) != 0) {
            return;
        }

#ifdef _WIN32
        const uint64_t pid = static_cast<uint64_t>(_getpid());
#else
        const uint64_t pid = static_cast<uint64_t>(getpid());
#endif
        std::filesystem::path tmp_path;
        bool reserved_tmp = false;
        for (int attempt = 0; attempt < 32; ++attempt) {
            const uint64_t seq = sandrune_kvbin_tmp_seq.fetch_add(1, std::memory_order_relaxed);
            std::filesystem::path cand = std::filesystem::path(sandrune_prefix_index_dir) /
                    (filename + ".tmp." + std::to_string(pid) + "." + std::to_string(seq));
#ifdef _WIN32
            HANDLE h = CreateFileW(cand.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                CloseHandle(h);
                tmp_path = std::move(cand);
                reserved_tmp = true;
                break;
            }
            if (GetLastError() != ERROR_FILE_EXISTS) {
                return;
            }
#else
            int fd = -1;
            do {
                fd = open(cand.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            } while (fd < 0 && errno == EINTR);
            if (fd >= 0) {
                close(fd);
                tmp_path = std::move(cand);
                reserved_tmp = true;
                break;
            }
            if (errno != EEXIST) {
                return;
            }
#endif
        }
        if (!reserved_tmp) {
            return;
        }

        const std::string tmp_str = tmp_path.string();
        auto cleanup_tmp = [&]() {
            std::remove(tmp_str.c_str());
        };

        const size_t nwrite = llama_state_seq_save_file(
                slot.ctx_tgt, tmp_str.c_str(), slot.id,
                reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
        if (nwrite == 0) {
            cleanup_tmp();
            return;
        }
        size_t nwrite_dft = 0;
        if (slot.ctx_dft != nullptr && !save_slot_draft(tmp_str, slot, nwrite_dft)) {
            cleanup_tmp();
            return;
        }
        const uint64_t total_bytes = static_cast<uint64_t>(nwrite + nwrite_dft);
        if (sandrune_prefix_index->max_bytes() > 0 && total_bytes > sandrune_prefix_index->max_bytes()) {
            cleanup_tmp();
            return;
        }

#ifdef _WIN32
        if (!MoveFileExW(tmp_path.c_str(), target_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            cleanup_tmp();
            return;
        }
#else
        if (std::rename(tmp_str.c_str(), target_path.string().c_str()) != 0) {
            cleanup_tmp();
            return;
        }
#endif

        server_prefix_index::entry entry;
        entry.key_fp            = fp;
        entry.prefix_token_hash = aligned_hash;
        entry.prefix_len        = static_cast<uint64_t>(aligned_len);
        entry.slot_filename     = filename;
        entry.hit_count         = 0;
        entry.byte_size         = total_bytes;
        const auto ins = sandrune_prefix_index->insert(entry);
        if (ins.code != server_prefix_index::status::ok) {
            std::remove(target_path.string().c_str());
            return;
        }

        // Remove evicted auto-saved .kvbin files only (never delete user .slot files).
        for (const auto & evicted_fn : ins.evicted_filenames) {
            sandrune_prefix_sidecar.remove(evicted_fn);
            if (server_prefix_index::is_valid_slot_filename(evicted_fn) &&
                evicted_fn.size() > 6 &&
                evicted_fn.compare(evicted_fn.size() - 6, 6, ".kvbin") == 0) {
                std::remove((std::filesystem::path(sandrune_prefix_index_dir) / evicted_fn).string().c_str());
            }
        }

        server_prefix_sidecar::entry meta;
        meta.slot_filename     = filename;
        meta.key_fp            = fp;
        meta.kloop_plan_index  = slot.prompt.kloop_plan_index;
        meta.kloop_plan_digest = slot.prompt.kloop_plan_digest;
        meta.tokens            = std::move(toks);
        if (!sandrune_prefix_sidecar.put(meta)) {
            SRV_WRN("SV-06 auto-save sidecar put failed for '%s'\n", filename.c_str());
            return;
        }
        const auto sc_st = sandrune_prefix_sidecar.save(sandrune_prefix_sidecar_path);
        if (sc_st != server_prefix_sidecar::status::ok) {
            SRV_WRN("SV-06 auto-save sidecar persist failed: %s\n", server_prefix_sidecar::status_to_str(sc_st));
            return;
        }
        const auto idx_st = sandrune_prefix_index->save(sandrune_prefix_index_path);
        if (idx_st != server_prefix_index::status::ok) {
            SRV_WRN("SV-06 auto-save index persist failed: %s\n", server_prefix_index::status_to_str(idx_st));
            return;
        }
        sandrune_refresh_multipliers_snapshot();

        SLT_INF(slot, "SV-06 auto-saved prefix '%s' (n_tokens=%zu aligned=%zu bytes=%" PRIu64 ")\n",
                filename.c_str(), n_tok, aligned_len, total_bytes);
    }

    // SV-06: auto-restore a disk-persisted KV prefix onto a cold slot (own LCP < 32).
    bool sandrune_try_prefix_index_autorestore(
            server_slot &                                 slot,
            const server_task &                           task,
            const std::vector<common_adapter_lora_info> & task_loras) {
        if (sandrune_prefix_index_dir.empty() || !sandrune_prefix_index) {
            return false;
        }
        if (task.type != SERVER_TASK_TYPE_COMPLETION || !task.params.cache_prompt ||
            task.is_stateless() || task.is_parent() || task.is_child()) {
            return false;
        }
        if (task.tokens.empty() || task.tokens.has_mtmd || mctx != nullptr ||
            task.tokens.size() < k_sandrune_min_auto_prefix_tokens) {
            return false;
        }
        if (slot.ctx_tgt == nullptr || slot.is_processing() ||
            lora_all_alora(task_loras) || !server_slot_sched::is_lora_persistable(task_loras)) {
            return false;
        }
        const llama_model * model_tgt_cur = llama_get_model(slot.ctx_tgt);
        if (model_tgt_cur == nullptr || llama_model_is_recurrent(model_tgt_cur) || llama_model_is_hybrid(model_tgt_cur)) {
            return false;
        }
        llama_memory_t mem_tgt = llama_get_memory(slot.ctx_tgt);
        if (mem_tgt == nullptr) {
            return false;
        }
        llama_memory_t mem_dft = nullptr;
        if (slot.ctx_dft != nullptr) {
            const llama_model * model_dft_cur = llama_get_model(slot.ctx_dft);
            if (model_dft_cur == nullptr || llama_model_is_recurrent(model_dft_cur) || llama_model_is_hybrid(model_dft_cur)) {
                return false;
            }
            mem_dft = llama_get_memory(slot.ctx_dft);
            if (mem_dft == nullptr) {
                return false;
            }
        }

        const int slot_own_lcp = sandrune_slot_own_lcp(slot, task, task_loras);
        if (slot_own_lcp >= static_cast<int>(k_sandrune_min_auto_prefix_tokens)) {
            return false;
        }

        const auto expected_fp = sandrune_slot_index_fp(
                task_loras, task.kloop_plan_index, task.kloop_plan_digest);
        const auto & req_toks = task.tokens.get_tokens();

        auto file_is_safe = [&](const std::string & fn) -> bool {
            if (!server_prefix_index::is_valid_slot_filename(fn)) {
                return false;
            }
            const std::filesystem::path p = std::filesystem::path(sandrune_prefix_index_dir) / fn;
#ifndef _WIN32
            std::string probe_err;
            return sandrune_probe_regular_file_nonblocking(p, probe_err) == 1;
#else
            std::error_code ec;
            const auto st = std::filesystem::symlink_status(p, ec);
            return !ec && !std::filesystem::is_symlink(st) && std::filesystem::is_regular_file(st);
#endif
        };

        auto meta_matches_prefix = [&](const server_prefix_index::entry & cand,
                                       const int32_t * query_tokens,
                                       size_t query_len,
                                       size_t check_len) -> bool {
            if (cand.key_fp != expected_fp || check_len < k_sandrune_min_auto_prefix_tokens || check_len > query_len) {
                return false;
            }
            const auto * meta = sandrune_prefix_sidecar.find(cand.slot_filename);
            if (meta == nullptr ||
                meta->key_fp != expected_fp ||
                meta->kloop_plan_index != task.kloop_plan_index ||
                (task.kloop_plan_index >= 0 && meta->kloop_plan_digest != task.kloop_plan_digest) ||
                meta->tokens.size() < check_len) {
                return false;
            }
            if (!std::equal(meta->tokens.begin(), meta->tokens.begin() + static_cast<ptrdiff_t>(check_len), query_tokens)) {
                return false;
            }
            return file_is_safe(cand.slot_filename);
        };

        server_prefix_index::entry hit_entry;
        auto verify_longest = [&](const server_prefix_index::entry & cand,
                                  const int32_t * query_tokens,
                                  size_t query_len) -> bool {
            return meta_matches_prefix(cand, query_tokens, query_len, static_cast<size_t>(cand.prefix_len));
        };

        server_prefix_index::status lookup_st = sandrune_prefix_index->lookup_longest(
                expected_fp, req_toks, verify_longest, hit_entry);

        // Fallback: if the shared prefix ends between block boundaries, scan sidecar for longest LCP >= 32.
        if (lookup_st != server_prefix_index::status::ok) {
            const auto all_entries = sandrune_prefix_index->entries();
            struct sidecar_cand {
                size_t lcp = 0;
                const server_prefix_index::entry * entry = nullptr;
                const server_prefix_sidecar::entry * meta = nullptr;
            };
            std::vector<sidecar_cand> sidecar_cands;
            for (const auto & cand : all_entries) {
                if (cand.key_fp != expected_fp) {
                    continue;
                }
                const auto * meta = sandrune_prefix_sidecar.find(cand.slot_filename);
                if (meta == nullptr ||
                    meta->key_fp != expected_fp ||
                    meta->kloop_plan_index != task.kloop_plan_index ||
                    (task.kloop_plan_index >= 0 && meta->kloop_plan_digest != task.kloop_plan_digest) ||
                    meta->tokens.size() < static_cast<size_t>(cand.prefix_len)) {
                    continue;
                }
                const size_t limit = std::min(req_toks.size(), meta->tokens.size());
                size_t lcp = 0;
                while (lcp < limit && req_toks[lcp] == meta->tokens[lcp]) {
                    ++lcp;
                }
                if (lcp >= k_sandrune_min_auto_prefix_tokens) {
                    sidecar_cands.push_back({ lcp, &cand, meta });
                }
            }
            std::stable_sort(sidecar_cands.begin(), sidecar_cands.end(),
                    [](const sidecar_cand & a, const sidecar_cand & b) {
                        return a.lcp > b.lcp;
                    });

            bool found = false;
            for (const auto & sc : sidecar_cands) {
                if (!file_is_safe(sc.entry->slot_filename)) {
                    continue;
                }
                auto verify_exact = [&](const server_prefix_index::entry & cand,
                                        const int32_t * query_tokens,
                                        size_t query_len) -> bool {
                    return cand.slot_filename == sc.entry->slot_filename &&
                           cand.key_fp == expected_fp &&
                           query_len == static_cast<size_t>(cand.prefix_len) &&
                           sc.meta->tokens.size() >= query_len &&
                           std::equal(sc.meta->tokens.begin(), sc.meta->tokens.begin() + static_cast<ptrdiff_t>(query_len), query_tokens);
                };
                lookup_st = sandrune_prefix_index->lookup_exact(
                        sc.entry->key_fp,
                        sc.entry->prefix_token_hash,
                        sc.entry->prefix_len,
                        sc.meta->tokens.data(),
                        static_cast<size_t>(sc.entry->prefix_len),
                        verify_exact,
                        hit_entry);
                if (lookup_st == server_prefix_index::status::ok) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                return false;
            }
        }

        const auto * expected_meta = sandrune_prefix_sidecar.find(hit_entry.slot_filename);
        if (expected_meta == nullptr || !file_is_safe(hit_entry.slot_filename)) {
            return false;
        }
        const std::string filepath = (std::filesystem::path(sandrune_prefix_index_dir) / hit_entry.slot_filename).string();

        size_t nread = 0;
        size_t n_packed = 0;
        llama_tokens packed;
        server_tokens restored;
        try {
            llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
            nread = llama_state_seq_load_file(slot.ctx_tgt, filepath.c_str(), slot.id, nullptr, 0, &n_packed);
            if (nread != 0) {
                packed.resize(std::max<size_t>(1, n_packed));
                nread = llama_state_seq_load_file(slot.ctx_tgt, filepath.c_str(), slot.id, packed.data(), packed.size(), &n_packed);
            }
            if (nread == 0) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                return false;
            }
            packed.resize(n_packed);
            restored = server_tokens::deserialize(packed, false);
            if (restored.size() > static_cast<size_t>(slot.n_ctx) || !restored.validate(slot.ctx_tgt)) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                return false;
            }
        } catch (const std::exception &) {
            llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
            slot.prompt.clear();
            return false;
        }

        const auto & restored_toks = restored.get_tokens();
        if (restored_toks.size() != expected_meta->tokens.size() ||
            !std::equal(expected_meta->tokens.begin(), expected_meta->tokens.end(), restored_toks.begin())) {
            llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
            slot.prompt.clear();
            return false;
        }

        if (mem_dft != nullptr) {
            (void) load_slot_draft(filepath, nread, slot);
        }

        int lcp = static_cast<int>(restored.get_common_prefix(task.tokens));
        const llama_pos tgt_pos_min = llama_memory_seq_pos_min(mem_tgt, slot.id);
        const llama_pos tgt_pos_max = llama_memory_seq_pos_max(mem_tgt, slot.id);
        if (tgt_pos_min != 0 || tgt_pos_max < 0) {
            llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
            if (mem_dft != nullptr) {
                llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
            }
            slot.prompt.clear();
            return false;
        }
        lcp = std::min<int>(lcp, static_cast<int>(tgt_pos_max) + 1);
        if (slot.n_ctx > 0 && lcp >= slot.n_ctx) {
            lcp = slot.n_ctx - 1;
        }
        if (mem_dft != nullptr) {
            const llama_pos dft_pos_min = llama_memory_seq_pos_min(mem_dft, slot.id);
            const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, slot.id);
            if (dft_pos_min != 0 || dft_pos_max < 0) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
                slot.prompt.clear();
                return false;
            }
            lcp = std::min<int>(lcp, static_cast<int>(dft_pos_max) + 1);
        }
        if (lcp < static_cast<int>(k_sandrune_min_auto_prefix_tokens) ||
            lcp <= slot_own_lcp ||
            restored.pos_next(lcp) != static_cast<llama_pos>(lcp)) {
            llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
            if (mem_dft != nullptr) {
                llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
            }
            slot.prompt.clear();
            return false;
        }

        if (lcp < static_cast<int>(restored.size())) {
            if (!llama_memory_seq_rm(mem_tgt, slot.id, lcp, -1)) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                if (mem_dft != nullptr) {
                    llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
                }
                slot.prompt.clear();
                return false;
            }
            if (mem_dft != nullptr && !llama_memory_seq_rm(mem_dft, slot.id, lcp, -1)) {
                llama_memory_seq_rm(mem_tgt, slot.id, -1, -1);
                llama_memory_seq_rm(mem_dft, slot.id, -1, -1);
                slot.prompt.clear();
                return false;
            }
        }

        slot.prompt.clear();
        slot.prompt.tokens            = std::move(restored);
        slot.prompt.tokens.keep_first(static_cast<size_t>(lcp));
        slot.prompt.lora              = task_loras;
        slot.prompt.kloop_plan_index  = task.kloop_plan_index;
        slot.prompt.kloop_plan_digest = task.kloop_plan_digest;

        sandrune_prefix_index_hits++;
        sandrune_prefix_index_restored_tokens += static_cast<uint64_t>(lcp);
        const auto save_st = sandrune_prefix_index->save(sandrune_prefix_index_path);
        if (save_st != server_prefix_index::status::ok) {
            SRV_WRN("SV-06 prefix index save failed after auto-restore hit: %s\n",
                    server_prefix_index::status_to_str(save_st));
        }
        sandrune_refresh_multipliers_snapshot();

        SLT_INF(slot, "SV-06 auto-restored prefix '%s': slot=%d lcp=%d\n",
                hit_entry.slot_filename.c_str(), slot.id, lcp);
        return true;
    }

    // KV-04: sink + recent-window block-level KV eviction on context-shift overflow.
    // Returns true when handled (either evicted cleanly or released on unexpected failure).
    bool sandrune_apply_kv_evict(server_slot & slot, int n_keep) {
        if (!sandrune_kv_evict_active || !sandrune_kv_evict_planner.has_valid_config()) {
            return false;
        }
        if (slot.ctx_tgt == nullptr || slot.prompt.tokens.has_mtmd) {
            return false;
        }
        llama_memory_t mem_tgt = llama_get_memory(slot.ctx_tgt);
        if (mem_tgt == nullptr || !llama_memory_can_shift(mem_tgt)) {
            return false;
        }
        llama_memory_t mem_dft = nullptr;
        if (slot.ctx_dft != nullptr) {
            mem_dft = llama_get_memory(slot.ctx_dft);
            if (mem_dft == nullptr || !llama_memory_can_shift(mem_dft)) {
                return false;
            }
        }

        const int64_t n_tokens = slot.prompt.n_tokens();
        const llama_pos pos_next_init = slot.prompt.tokens.pos_next();
        if (n_tokens <= 0 || static_cast<int64_t>(pos_next_init) != n_tokens) {
            return false;
        }
        const auto & base_cfg = sandrune_kv_evict_planner.config();
        const int64_t block_size = base_cfg.block_size;
        if (block_size <= 0) {
            return false;
        }
        const llama_pos mem_pos_min = llama_memory_seq_pos_min(mem_tgt, slot.id);
        const llama_pos mem_pos_max = llama_memory_seq_pos_max(mem_tgt, slot.id);
        if (mem_pos_min != 0 || mem_pos_max < 0) {
            return false;
        }
        const int64_t n_cached_tokens = std::min<int64_t>(n_tokens, static_cast<int64_t>(mem_pos_max) + 1);
        const int64_t n_full_blocks = n_cached_tokens / block_size;
        if (n_full_blocks < 3) {
            return false;
        }

        int64_t sink_blocks = std::min<int64_t>(
                base_cfg.n_sink_blocks, std::max<int64_t>(1, n_full_blocks / 4));
        if (n_keep > 0 && sink_blocks * block_size < static_cast<int64_t>(n_keep)) {
            const int64_t keep_blocks = (static_cast<int64_t>(n_keep) + block_size - 1) / block_size;
            sink_blocks = std::min<int64_t>(n_full_blocks - 2, keep_blocks);
            if (sink_blocks * block_size < static_cast<int64_t>(n_keep)) {
                return false;
            }
        }
        const int64_t recent_blocks = std::min<int64_t>(
                base_cfg.n_recent_blocks, std::max<int64_t>(1, n_full_blocks - sink_blocks - 1));
        const int64_t middle_blocks = n_full_blocks - sink_blocks - recent_blocks;
        if (middle_blocks <= 0) {
            return false;
        }
        const int64_t evict_count = std::max<int64_t>(1, (middle_blocks + 1) / 2);

        server_kv_evict::kv_eviction_config ecfg = base_cfg;
        ecfg.n_sink_blocks           = sink_blocks;
        ecfg.n_recent_blocks         = recent_blocks;
        ecfg.budget_blocks           = n_full_blocks - evict_count;
        ecfg.min_retained_mass_ratio = 0.0;
        ecfg.allow_lossy             = true;
        ecfg.allow_rope_shift        = true;

        std::vector<server_kv_evict::kv_block_state> blocks;
        blocks.reserve(static_cast<size_t>(n_full_blocks));
        for (int64_t b = 0; b < n_full_blocks; ++b) {
            server_kv_evict::kv_block_state st;
            st.block_id     = b;
            // Without live per-block attention mass, favor retaining newer middle blocks.
            st.score        = static_cast<double>(b + 1);
            st.last_mass    = st.score;
            st.update_count = 1u;
            st.pinned       = false;
            blocks.push_back(st);
        }

        const auto plan = server_kv_evict::kv_eviction_planner::plan_blocks(blocks, ecfg);
        if (!plan.ok() || !plan.eviction_performed || plan.evict_block_ids.empty()) {
            return false;
        }

        // Group sorted evict_block_ids into contiguous [beg, end) block ranges.
        std::vector<std::pair<int64_t, int64_t>> ranges;
        for (int64_t bid : plan.evict_block_ids) {
            if (!ranges.empty() && ranges.back().second == bid) {
                ranges.back().second = bid + 1;
            } else {
                ranges.emplace_back(bid, bid + 1);
            }
        }

        // Apply removals and shifts from highest position down so earlier ranges stay valid.
        llama_tokens new_tokens = slot.prompt.tokens.get_tokens();
        llama_pos cur_pos_end = pos_next_init;
        bool mutated = false;
        for (auto it = ranges.rbegin(); it != ranges.rend(); ++it) {
            const llama_pos p0  = static_cast<llama_pos>(it->first * block_size);
            const llama_pos p1  = static_cast<llama_pos>(it->second * block_size);
            const llama_pos len = p1 - p0;
            if (p0 < 0 || len <= 0 || p1 > cur_pos_end) {
                if (mutated) {
                    send_error(slot, "KV-04 eviction failed mid-compaction", ERROR_TYPE_SERVER);
                    slot.release();
                    return true;
                }
                return false;
            }
            if (!llama_memory_seq_rm(mem_tgt, slot.id, p0, p1)) {
                if (mutated) {
                    send_error(slot, "KV-04 eviction seq_rm failed mid-compaction", ERROR_TYPE_SERVER);
                    slot.release();
                    return true;
                }
                return false;
            }
            mutated = true;
            llama_memory_seq_add(mem_tgt, slot.id, p1, cur_pos_end, -len);
            if (mem_dft != nullptr) {
                if (!llama_memory_seq_rm(mem_dft, slot.id, p0, p1)) {
                    send_error(slot, "KV-04 eviction draft seq_rm failed", ERROR_TYPE_SERVER);
                    slot.release();
                    return true;
                }
                llama_memory_seq_add(mem_dft, slot.id, p1, cur_pos_end, -len);
            }
            new_tokens.erase(new_tokens.begin() + p0, new_tokens.begin() + p1);
            cur_pos_end -= len;
        }

        slot.prompt.clear();
        slot.prompt.tokens.insert(new_tokens);
        slot.truncated = true;

        sandrune_kv_evict_blocks_evicted += static_cast<uint64_t>(plan.evict_block_ids.size());
        sandrune_refresh_multipliers_snapshot();

        SLT_WRN(slot, "KV-04 sink+recent eviction: evicted=%zu kept=%" PRId64 " tokens=%zu\n",
                plan.evict_block_ids.size(), plan.total_blocks_after, new_tokens.size());
        return true;
    }

    // KV-05: live Quest-style page envelope tracking, top-k page selection, and optional cold-page compaction.
    bool sandrune_eval_block_sparse(
            server_slot & slot,
            bool          allow_prune,
            bool *        out_pruned   = nullptr,
            bool *        out_released = nullptr) {
        if (out_pruned != nullptr) {
            *out_pruned = false;
        }
        if (out_released != nullptr) {
            *out_released = false;
        }
        if (!sandrune_block_sparse_active || slot.ctx_tgt == nullptr || slot.prompt.tokens.has_mtmd) {
            return false;
        }
        const int64_t n_tokens = slot.prompt.n_tokens();
        const size_t  head_dim = static_cast<size_t>(sandrune_block_sparse_cfg.expected_head_dim);
        if (n_tokens <= 0 || head_dim == 0) {
            return false;
        }
        const uint32_t page_tokens = k_sandrune_block_sparse_page_tokens;
        const uint64_t n_pages_u64 = (static_cast<uint64_t>(n_tokens) + page_tokens - 1u) / page_tokens;
        if (n_pages_u64 == 0 || n_pages_u64 > k_sandrune_block_sparse_max_pages) {
            return false;
        }
        const size_t n_pages = static_cast<size_t>(n_pages_u64);
        const llama_tokens toks = slot.prompt.tokens.get_tokens();
        if (toks.size() != static_cast<size_t>(n_tokens)) {
            return false;
        }

        auto & cached_envs   = sandrune_slot_page_envelopes[slot.id];
        auto & cached_hashes = sandrune_slot_page_hashes[slot.id];
        if (cached_envs.size() > n_pages || cached_hashes.size() != cached_envs.size()) {
            cached_envs.clear();
            cached_hashes.clear();
        }
        cached_envs.resize(n_pages);
        cached_hashes.resize(n_pages, 0);

        std::vector<float> page_keys;
        std::vector<float> tok_vec;
        for (size_t p = 0; p < n_pages; ++p) {
            const size_t tok_start = p * static_cast<size_t>(page_tokens);
            const size_t tok_count = std::min<size_t>(static_cast<size_t>(page_tokens), static_cast<size_t>(n_tokens) - tok_start);
            const uint64_t h = sandrune_fnv1a_page_hash(toks, tok_start, tok_count);
            if (cached_envs[p].token_count == static_cast<uint32_t>(tok_count) &&
                cached_envs[p].token_start == static_cast<uint32_t>(tok_start) &&
                cached_envs[p].page_id == static_cast<uint32_t>(p) &&
                cached_envs[p].k_min.size() == head_dim &&
                cached_hashes[p] == h) {
                continue;
            }
            page_keys.resize(tok_count * head_dim);
            for (size_t t = 0; t < tok_count; ++t) {
                sandrune_fill_token_key_feature(toks[tok_start + t], static_cast<uint32_t>(tok_start + t), head_dim, tok_vec);
                std::memcpy(page_keys.data() + t * head_dim, tok_vec.data(), head_dim * sizeof(float));
            }
            server_block_sparse_attn::kv_page_envelope env;
            const auto est = server_block_sparse_attn::build_kv_page_envelope(
                    static_cast<uint32_t>(p),
                    static_cast<uint32_t>(tok_start),
                    page_keys.data(),
                    tok_count,
                    head_dim,
                    env);
            if (est != server_block_sparse_attn::status::ok) {
                return false;
            }
            cached_envs[p]   = std::move(env);
            cached_hashes[p] = h;
        }

        std::vector<float> q_vec;
        sandrune_fill_token_key_feature(toks[static_cast<size_t>(n_tokens) - 1], static_cast<uint32_t>(n_tokens - 1), head_dim, q_vec);

        const auto sel = server_block_sparse_attn::select_sparse_pages(q_vec, cached_envs, sandrune_block_sparse_cfg);
        if (sel.st != server_block_sparse_attn::status::ok) {
            return false;
        }

        const uint64_t sel_count  = static_cast<uint64_t>(sel.selected_page_ids.size());
        const uint64_t skip_count = sel.total_pages >= sel_count ? (static_cast<uint64_t>(sel.total_pages) - sel_count) : 0ULL;
        sandrune_block_sparse_evals            += 1ULL;
        sandrune_block_sparse_pages_selected   += sel_count;
        sandrune_block_sparse_pages_skipped    += skip_count;
        sandrune_block_sparse_last_total_pages  = static_cast<uint64_t>(sel.total_pages);
        sandrune_block_sparse_last_sel_pages    = sel_count;
        sandrune_block_sparse_last_skip_pages   = skip_count;
        sandrune_block_sparse_last_saved_ratio  = sel.kv_bytes_saved_ratio;

        bool pruned = false;
        if (allow_prune && skip_count > 0) {
            llama_memory_t mem_tgt = llama_get_memory(slot.ctx_tgt);
            llama_memory_t mem_dft = slot.ctx_dft != nullptr ? llama_get_memory(slot.ctx_dft) : nullptr;
            const llama_pos pos_next_init = slot.prompt.tokens.pos_next();
            const bool can_shift =
                mem_tgt != nullptr &&
                llama_memory_can_shift(mem_tgt) &&
                llama_memory_seq_pos_min(mem_tgt, slot.id) == 0 &&
                static_cast<int64_t>(pos_next_init) == n_tokens &&
                (slot.ctx_dft == nullptr || (mem_dft != nullptr && llama_memory_can_shift(mem_dft)));
            if (can_shift) {
                std::vector<uint8_t> keep(n_pages, 0);
                for (uint32_t pid : sel.selected_page_ids) {
                    if (pid < n_pages) {
                        keep[pid] = 1;
                    }
                }
                std::vector<std::pair<size_t, size_t>> ranges;
                for (size_t p = 0; p < n_pages; ++p) {
                    if (keep[p] != 0 || cached_envs[p].token_count != page_tokens) {
                        continue;
                    }
                    if (!ranges.empty() && ranges.back().second == p) {
                        ranges.back().second = p + 1;
                    } else {
                        ranges.emplace_back(p, p + 1);
                    }
                }
                if (!ranges.empty()) {
                    llama_tokens new_tokens = toks;
                    llama_pos cur_pos_end = pos_next_init;
                    uint64_t pruned_pages = 0;
                    bool mutated = false;
                    for (auto it = ranges.rbegin(); it != ranges.rend(); ++it) {
                        const llama_pos p0  = static_cast<llama_pos>(it->first * static_cast<size_t>(page_tokens));
                        const llama_pos p1  = static_cast<llama_pos>(it->second * static_cast<size_t>(page_tokens));
                        const llama_pos len = p1 - p0;
                        if (p0 < 0 || len <= 0 || p1 > cur_pos_end) {
                            if (mutated) {
                                send_error(slot, "KV-05 block-sparse prune failed mid-compaction", ERROR_TYPE_SERVER);
                                slot.release();
                                if (out_released != nullptr) {
                                    *out_released = true;
                                }
                                return true;
                            }
                            break;
                        }
                        if (!llama_memory_seq_rm(mem_tgt, slot.id, p0, p1)) {
                            if (mutated) {
                                send_error(slot, "KV-05 block-sparse prune seq_rm failed mid-compaction", ERROR_TYPE_SERVER);
                                slot.release();
                                if (out_released != nullptr) {
                                    *out_released = true;
                                }
                                return true;
                            }
                            break;
                        }
                        mutated = true;
                        llama_memory_seq_add(mem_tgt, slot.id, p1, cur_pos_end, -len);
                        if (mem_dft != nullptr) {
                            if (!llama_memory_seq_rm(mem_dft, slot.id, p0, p1)) {
                                send_error(slot, "KV-05 block-sparse prune draft seq_rm failed", ERROR_TYPE_SERVER);
                                slot.release();
                                if (out_released != nullptr) {
                                    *out_released = true;
                                }
                                return true;
                            }
                            llama_memory_seq_add(mem_dft, slot.id, p1, cur_pos_end, -len);
                        }
                        new_tokens.erase(new_tokens.begin() + p0, new_tokens.begin() + p1);
                        cur_pos_end -= len;
                        pruned_pages += static_cast<uint64_t>(it->second - it->first);
                    }
                    if (mutated && pruned_pages > 0) {
                        slot.prompt.clear();
                        slot.prompt.tokens.insert(new_tokens);
                        slot.truncated = true;
                        cached_envs.clear();
                        cached_hashes.clear();
                        sandrune_block_sparse_pages_pruned += pruned_pages;
                        pruned = true;
                    }
                }
            }
        }

        if (out_pruned != nullptr) {
            *out_pruned = pruned;
        }
        sandrune_refresh_multipliers_snapshot();
        return pruned;
    }

    // KV-03: online Welford/Terriberry prefill statistics and per-head KV dtype allocation.
    void sandrune_update_kv_head_alloc(const server_slot & slot) {
        if (!sandrune_kv_head_alloc_active || !sandrune_kv_head_tracker.is_initialized()) {
            return;
        }
        const int32_t n_heads  = sandrune_kv_head_cfg.n_heads;
        const int32_t head_dim = sandrune_kv_head_cfg.head_dim;
        if (n_heads <= 0 || head_dim <= 0) {
            return;
        }
        const int64_t n_tokens = slot.prompt.n_tokens();
        if (n_tokens <= 0) {
            return;
        }
        const llama_tokens toks = slot.prompt.tokens.get_tokens();
        if (toks.empty()) {
            return;
        }

        double entropy = slot.sandrune_prefill_entropy_nats;
        if (!std::isfinite(entropy) || entropy < 0.0) {
            entropy = sandrune_compute_token_entropy_nats(toks, 0, toks.size());
        }
        sandrune_kv_head_last_entropy = entropy;

        // Bound per-request update work while supplying enough samples for moment estimation.
        const size_t sample_count = std::min<size_t>(toks.size(), 16u);
        const size_t sample_start = toks.size() - sample_count;
        const double entropy_scale = 1.0 + std::min<double>(entropy, 8.0) * 0.125;

        std::vector<float> k_vec(static_cast<size_t>(head_dim), 0.0f);
        std::vector<float> v_vec(static_cast<size_t>(head_dim), 0.0f);

        bool all_ok = true;
        for (size_t i = 0; i < sample_count && all_ok; ++i) {
            const uint32_t pos = static_cast<uint32_t>(sample_start + i);
            const uint32_t tid = static_cast<uint32_t>(toks[sample_start + i]) % 65521u;
            for (int32_t h = 0; h < n_heads; ++h) {
                const double head_bias = static_cast<double>(h + 1) * 0.21;
                const double tok_phase = static_cast<double>(tid) * 0.013 + static_cast<double>(pos) * 0.007;
                for (int32_t d = 0; d < head_dim; ++d) {
                    const double base_k = std::sin(tok_phase + head_bias + static_cast<double>(d) * 0.37);
                    const double base_v = std::cos(tok_phase - head_bias + static_cast<double>(d) * 0.29);
                    // Head 0 carries stronger outlier amplitude on channel 0 to mirror sink-head kurtosis.
                    const double spike_k = (h == 0 && d == 0 && ((i & 3u) == 0u)) ? 10.0 : 1.0;
                    const double spike_v = (h == 0 && d == 1 && ((i & 3u) == 0u)) ? 6.0 : 1.0;
                    k_vec[static_cast<size_t>(d)] = static_cast<float>(base_k * entropy_scale * spike_k);
                    v_vec[static_cast<size_t>(d)] = static_cast<float>(base_v * entropy_scale * spike_v);
                }
                if (!sandrune_kv_head_tracker.update_kv(h, k_vec.data(), v_vec.data(), head_dim)) {
                    all_ok = false;
                    break;
                }
            }
        }
        if (all_ok) {
            for (int32_t h = 0; h < n_heads; ++h) {
                const double head_entropy = (h == 0) ? (entropy * 0.25) : (entropy + static_cast<double>(h) * 0.15);
                if (!sandrune_kv_head_tracker.update_attention_entropy(h, head_entropy)) {
                    all_ok = false;
                    break;
                }
            }
        }

        const auto stats = sandrune_kv_head_tracker.finalize();
        const auto res   = server_kv_head_alloc::allocate_head_kv_dtypes(stats, sandrune_kv_head_cfg);

        sandrune_kv_head_alloc_updates += 1ULL;
        sandrune_kv_head_status         = server_kv_head_alloc::status_name(res.status);
        sandrune_kv_head_n_tokens_obs   = stats.n_tokens;
        sandrune_kv_head_comp_ratio     = std::isfinite(res.compression_ratio) && res.compression_ratio >= 1.0
                ? res.compression_ratio
                : 1.0;
        sandrune_kv_head_baseline_bytes = res.kv_bytes_baseline_f16;
        sandrune_kv_head_alloc_bytes    = res.kv_bytes_allocated;
        sandrune_kv_head_est_saved_bytes =
                (res.kv_bytes_baseline_f16 >= res.kv_bytes_allocated)
                ? (res.kv_bytes_baseline_f16 - res.kv_bytes_allocated)
                : 0ULL;

        json recs = json::array();
        for (const auto & a : res.allocations) {
            recs.push_back(json {
                { "head",     a.head_idx },
                { "k",        server_kv_head_alloc::dtype_name(a.k_dtype) },
                { "v",        server_kv_head_alloc::dtype_name(a.v_dtype) },
                { "critical", a.k_critical || a.v_critical },
            });
        }
        sandrune_kv_head_rec_types = std::move(recs);
        sandrune_refresh_multipliers_snapshot();
    }

    // KV-07: live per-slot MLA latent KV cache byte accounting (fail-closed on non-MLA models).
    void sandrune_record_mla_latent(const server_slot & slot) {
        if (!sandrune_mla_latent_active) {
            return;
        }
        const uint64_t active_seq_len = static_cast<uint64_t>(std::max<int64_t>(1, slot.prompt.n_tokens()));
        sandrune_mla_last_seq_len = active_seq_len;
        sandrune_mla_latent_evals += 1ULL;

        if (sandrune_mla_eligible) {
            const auto slot_plan = server_mla_latent::plan_mla_kv_savings(
                    static_cast<uint64_t>(sandrune_mla_n_head),
                    static_cast<uint64_t>(sandrune_mla_geom.d_k_nope),
                    static_cast<uint64_t>(sandrune_mla_geom.d_v_mla),
                    static_cast<uint64_t>(sandrune_mla_geom.kv_lora_rank),
                    static_cast<uint64_t>(sandrune_mla_geom.d_r),
                    active_seq_len,
                    8);
            if (slot_plan.valid) {
                sandrune_mla_last_slot_plan        = slot_plan;
                sandrune_mla_est_saved_bytes       = slot_plan.bytes_saved;
                sandrune_mla_last_absorbed_q_bytes =
                        static_cast<uint64_t>(sandrune_mla_n_head) *
                        static_cast<uint64_t>(sandrune_mla_geom.kv_lora_rank) * 2ULL;
            } else {
                sandrune_mla_last_slot_plan        = {};
                sandrune_mla_est_saved_bytes       = 0ULL;
                sandrune_mla_last_absorbed_q_bytes = 0ULL;
            }
        } else {
            sandrune_mla_last_slot_plan        = {};
            sandrune_mla_est_saved_bytes       = 0ULL;
            sandrune_mla_last_absorbed_q_bytes = 0ULL;
        }
        sandrune_refresh_multipliers_snapshot();
    }

    // KV-13: live per-slot YOCO / hybrid-SWA cross-layer KV byte accounting.
    void sandrune_record_kv_crosslayer(const server_slot & slot) {
        if (!sandrune_kv_crosslayer_active || !sandrune_kv_crosslayer_plan.valid) {
            return;
        }
        const uint64_t active_seq_len = static_cast<uint64_t>(std::max<int64_t>(1, slot.prompt.n_tokens()));
        server_kv_crosslayer::kv_crosslayer_plan slot_plan;
        if (sandrune_kv_crosslayer_n_swa > 0) {
            slot_plan = server_kv_crosslayer::build_hybrid_swa_plan(
                    sandrune_kv_crosslayer_n_layer,
                    2,
                    static_cast<uint64_t>(sandrune_kv_crosslayer_n_swa),
                    sandrune_kv_crosslayer_spec,
                    active_seq_len);
        } else {
            slot_plan = server_kv_crosslayer::build_yoco_kv_plan(
                    sandrune_kv_crosslayer_n_layer,
                    sandrune_kv_crosslayer_spec,
                    active_seq_len);
        }
        sandrune_kv_crosslayer_evals       += 1ULL;
        sandrune_kv_crosslayer_last_seq_len = active_seq_len;
        if (slot_plan.valid) {
            sandrune_kv_crosslayer_last_slot_plan  = slot_plan;
            sandrune_kv_crosslayer_est_saved_bytes = slot_plan.saved_kv_bytes;
        } else {
            sandrune_kv_crosslayer_last_slot_plan  = {};
            sandrune_kv_crosslayer_est_saved_bytes = 0ULL;
        }
        sandrune_refresh_multipliers_snapshot();
    }

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    void destroy() {
        for (server_slot & slot : slots) {
            slot.preempt.reset();
            slot.task.reset();
            slot.task_prev.reset();
            slot.prompt.clear();
            slot.prompt.kloop_plan_index = -1;
            slot.prompt.kloop_plan_digest.fill(0);
            slot.spec_draft.clear();
            slot.spec_draft_q.clear();
            slot.spec_i_batch.clear();
            slot.spec_ckpt.clear();
            slot.spec_is_replay = false;
            slot.spec_prompt_text_only = false;
            slot.mbatch.reset();
            slot.tts.reset();
            slot.audio_stream.reset();
            slot.audio_wait = false;
            slot.audio_commit_rows.clear();
            slot.inp_embd.clear();
            slot.rt.reset();
            slot.ctx_tgt = nullptr;
            slot.ctx_dft = nullptr;
            slot.mctx    = nullptr;
            slot.spec    = nullptr;
            slot.mem     = {};
            slot.state   = SLOT_STATE_IDLE;
            slot.i_batch = -1;
            slot.kloop_plan_index = -1;
        }
        batch.clear();

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        kloop_tier_views.clear();
        kloop_tier_ctxs.clear();
        kloop_tier_slot_releases.clear();
        kloop_probe_ctx.reset();
        kloop_threadpools.reset();
        kloop_tier_digests.clear();
        kloop_v3_auto_active = false;
        kloop_tier_cursor    = 0;
        kloop_n_probes       = 0;

        sandrune_reset_wiring();

        llama_init.reset();

        oecp_tokenizer = {};
        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    bool handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
            sleeping = true;
            return true;
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                SRV_ERR("%s", "failed to reload model after sleeping; staying in sleeping state\n");
                destroy();
                if (callback_state) {
                    callback_state(SERVER_STATE_SLEEPING, {});
                }
                sleeping = true;
                return false;
            }
            sleeping = false;
            return true;
        }
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool spec_loop = std::find(params_base.speculative.types.begin(),
                                         params_base.speculative.types.end(),
                                         COMMON_SPECULATIVE_TYPE_DRAFT_LOOP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp || spec_loop;
        const bool has_any_spec = has_spec || params_base.speculative.has_synth() ||
            std::any_of(params_base.speculative.types.begin(),
                        params_base.speculative.types.end(),
                        [](enum common_speculative_type t) { return t != COMMON_SPECULATIVE_TYPE_NONE; });

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage, also read by --moe-cache-fit as its margin
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && (params_base.fit_params || params_base.moe_cache_fit) && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
        // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
        params_base.speculative.draft.ctx_paired = true;

        // the prompt cache grows up to --cache-ram after the load, --moe-cache-fit leaves this RAM free
        // without a limit it is counted with the default one
        if (params_base.moe_cache_fit) {
            const int32_t cache_ram_mib = params_base.cache_ram_mib < 0 ? common_params().cache_ram_mib : params_base.cache_ram_mib;
            params_base.moe_cache_fit_ram = (size_t) cache_ram_mib*1024*1024;
        }

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        const char * env_kloop = std::getenv("MINICPM5_LOOP_ADAPTER");
        const bool has_minicpm5_loop_env = (env_kloop != nullptr && env_kloop[0] != '\0');

        kloop_tier_views.clear();
        kloop_tier_ctxs.clear();
        kloop_tier_slot_releases.clear();
        kloop_probe_ctx.reset();
        kloop_threadpools.reset();
        kloop_tier_digests.clear();
        kloop_v3_auto_active = false;
        kloop_tier_cursor    = 0;
        kloop_n_probes       = 0;

        sandrune_reset_wiring();

        if (has_minicpm5_loop_env) {
            // Load model once first so we can check whether opt-in .kloop v3 auto routing is active
            llama_init = common_init_from_params(params_base, /* model_only = */ true);
            model_tgt  = llama_init->model();
            if (model_tgt == nullptr) {
                SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
                return false;
            }

            if (llama_model_kloop_v3_is_auto(model_tgt)) {
                if (has_any_spec || has_mmproj || params_base.embedding ||
                    !params_base.lora_adapters.empty() || !params_base.control_vectors.empty()) {
                    SRV_ERR("%s", "minicpm5 .kloop v3 auto routing does not support speculative decoding, multimodal, embedding/rerank, LoRA, or control vector modes\n");
                    destroy();
                    return false;
                }

                const uint32_t n_plans = llama_model_kloop_v3_num_plans(model_tgt);
                const uint32_t cap     = llama_model_kloop_v3_probe_cap(model_tgt);
                const size_t   max_seq = llama_max_parallel_sequences();
                if (n_plans != 3u || cap < 2u) {
                    SRV_ERR("minicpm5 .kloop v3 auto routing requires Q=3 and probe_cap>=2 (got Q=%u cap=%u)\n", n_plans, cap);
                    destroy();
                    return false;
                }
                if (params_base.n_parallel <= 0 ||
                    static_cast<size_t>(n_plans) * static_cast<size_t>(params_base.n_parallel) > max_seq) {
                    SRV_ERR("minicpm5 .kloop v3 auto routing slot count (%u * %d) exceeds max parallel sequences (%zu)\n",
                            n_plans, params_base.n_parallel, max_seq);
                    destroy();
                    return false;
                }

                common_init_prepare_sampling_params(model_tgt, params_base);

                const uint32_t total_slots = n_plans * static_cast<uint32_t>(params_base.n_parallel);

                // Optional explicit aggregate pool budget cap in MiB (must be a positive decimal integer)
                size_t explicit_budget_bytes = 0;
                if (const char * env_budget = std::getenv("SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB")) {
                    if (env_budget[0] != '\0') {
                        bool valid_digits = true;
                        for (const char * p = env_budget; *p != '\0'; ++p) {
                            if (*p < '0' || *p > '9') {
                                valid_digits = false;
                                break;
                            }
                        }
                        errno = 0;
                        char * endp = nullptr;
                        const unsigned long long mb = valid_digits ? std::strtoull(env_budget, &endp, 10) : 0ULL;
                        constexpr unsigned long long kMaxMb =
                            static_cast<unsigned long long>(std::numeric_limits<size_t>::max()) / (1024ULL * 1024ULL);
                        if (!valid_digits || errno == ERANGE || endp == env_budget || *endp != '\0' || mb == 0ULL || mb > kMaxMb) {
                            SRV_ERR("invalid SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB='%s' (expected positive integer MiB in [1, %llu])\n",
                                    env_budget, kMaxMb);
                            destroy();
                            return false;
                        }
                        explicit_budget_bytes = static_cast<size_t>(mb) * 1024u * 1024u;
                    }
                }

                // Snapshot live device free memory before allocating probe + Q tier contexts
                std::map<ggml_backend_dev_t, size_t> dev_free_before;
                const int32_t n_model_devs = llama_model_n_devices(model_tgt);
                for (int32_t di = 0; di < n_model_devs; ++di) {
                    ggml_backend_dev_t dev = llama_model_get_device(model_tgt, di);
                    if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                        size_t dev_free  = 0;
                        size_t dev_total = 0;
                        ggml_backend_dev_memory(dev, &dev_free, &dev_total);
                        if (dev_total > 0) {
                            dev_free_before[dev] = dev_free;
                        }
                    }
                }

                // 1. Bounded scratch probe context (first visits + outer layers, isolated KV namespace)
                auto probe_cparams = llama_init->fitted_cparams();
                probe_cparams.n_ctx                 = std::max<uint32_t>(cap, 64u);
                probe_cparams.n_batch               = std::max<uint32_t>(1u, cap - 1u);
                probe_cparams.n_ubatch              = std::max<uint32_t>(1u, cap - 1u);
                probe_cparams.n_seq_max             = 1u;
                probe_cparams.n_outputs_max         = 1u;
                probe_cparams.n_outputs_max_per_seq = 1u;
                probe_cparams.embeddings            = false;
                probe_cparams.type_k                = GGML_TYPE_F32;
                probe_cparams.type_v                = GGML_TYPE_F32;
                probe_cparams.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                probe_cparams.samplers              = nullptr;
                probe_cparams.n_samplers            = 0;

                // 2. One plan-pinned production context per admitted tier (fail closed if any tier fails)
                auto tier_cparams = llama_init->fitted_cparams();
                tier_cparams.kv_unified            = true;
                tier_cparams.n_seq_max             = total_slots;
                tier_cparams.n_outputs_max         = std::max<uint32_t>(tier_cparams.n_outputs_max, total_slots);
                tier_cparams.n_outputs_max_per_seq = std::max<uint32_t>(tier_cparams.n_outputs_max_per_seq, 1u);
                tier_cparams.n_batch               = std::max<uint32_t>(tier_cparams.n_batch, total_slots);
                tier_cparams.n_ubatch              = std::max<uint32_t>(tier_cparams.n_ubatch, std::min<uint32_t>(tier_cparams.n_batch, total_slots));
                tier_cparams.samplers              = nullptr;
                tier_cparams.n_samplers            = 0;

                // Pre-allocation aggregate KV budget guard across probe + all Q tiers
                {
                    const uint32_t n_ctx_tier = tier_cparams.n_ctx > 0
                        ? tier_cparams.n_ctx
                        : static_cast<uint32_t>(llama_model_n_ctx_train(model_tgt));
                    const size_t n_layer_logical = static_cast<size_t>(std::max<int32_t>(1, llama_model_n_layer(model_tgt)));
                    const size_t n_head_kv = static_cast<size_t>(std::max<uint32_t>(1u, llama_model_n_head_kv(model_tgt)));
                    const size_t n_embd    = static_cast<size_t>(std::max<int32_t>(1, llama_model_n_embd(model_tgt)));
                    const size_t n_head    = static_cast<size_t>(std::max<uint32_t>(1u, llama_model_n_head(model_tgt)));
                    const size_t head_dim  = std::max<size_t>(1u, n_embd / n_head);
                    const size_t kv_per_tok_layer_tier =
                        (ggml_row_size(tier_cparams.type_k, static_cast<int64_t>(n_head_kv * head_dim)) +
                         ggml_row_size(tier_cparams.type_v, static_cast<int64_t>(n_head_kv * head_dim)));
                    const size_t kv_per_tok_layer_probe =
                        2u * ggml_row_size(GGML_TYPE_F32, static_cast<int64_t>(n_head_kv * head_dim));
                    const size_t est_probe_kv = n_layer_logical * static_cast<size_t>(probe_cparams.n_ctx) * kv_per_tok_layer_probe;
                    const size_t est_tiers_kv = static_cast<size_t>(n_plans) * n_layer_logical * static_cast<size_t>(n_ctx_tier) * kv_per_tok_layer_tier;
                    const size_t est_total_kv = est_probe_kv + est_tiers_kv;
                    if (explicit_budget_bytes > 0 && est_total_kv > explicit_budget_bytes) {
                        SRV_ERR("minicpm5 .kloop v3 auto pool estimated KV (%.2f MiB) exceeds configured budget (%.2f MiB) - failing closed\n",
                                est_total_kv / (1024.0 * 1024.0), explicit_budget_bytes / (1024.0 * 1024.0));
                        destroy();
                        return false;
                    }
                    if (dev_free_before.size() == 1u) {
                        const auto & [dev, free_b] = *dev_free_before.begin();
                        if (free_b > 0 && est_total_kv > free_b) {
                            SRV_ERR("minicpm5 .kloop v3 auto pool estimated KV (%.2f MiB) exceeds device '%s' free memory (%.2f MiB) - failing closed\n",
                                    est_total_kv / (1024.0 * 1024.0), ggml_backend_dev_name(dev), free_b / (1024.0 * 1024.0));
                            destroy();
                            return false;
                        }
                    }
                }

                kloop_probe_ctx.reset(llama_init_from_model_for_loop_probe(model_tgt, probe_cparams));
                if (!kloop_probe_ctx) {
                    SRV_ERR("%s", "failed to allocate minicpm5 .kloop v3 scratch probe context (refusing silent fallback)\n");
                    destroy();
                    return false;
                }

                kloop_tier_ctxs.reserve(n_plans);
                kloop_tier_views.reserve(n_plans);
                kloop_tier_digests.reserve(n_plans);
                for (uint32_t q = 0u; q < n_plans; ++q) {
                    llama_context * tier_ctx = llama_init_from_model_with_loop_plan(
                            model_tgt, tier_cparams, static_cast<int32_t>(q));
                    if (tier_ctx == nullptr) {
                        SRV_ERR("failed to allocate minicpm5 .kloop v3 production context for tier %u (refusing silent downgrade)\n", q);
                        destroy();
                        return false;
                    }
                    std::array<uint8_t, 32> digest{};
                    if (!llama_context_kloop_v3_plan_digest(tier_ctx, digest.data())) {
                        llama_free(tier_ctx);
                        SRV_ERR("failed to query plan digest for minicpm5 .kloop v3 tier %u\n", q);
                        destroy();
                        return false;
                    }
                    kloop_tier_ctxs.emplace_back(tier_ctx);
                    kloop_tier_views.emplace_back(tier_ctx);
                    kloop_tier_digests.push_back(digest);
                }

                // Post-allocation exact aggregate memory breakdown check across probe + all Q tiers
                {
                    std::map<ggml_backend_buffer_type_t, size_t> shared_model_bytes;
                    size_t agg_context_bytes = 0;
                    size_t agg_compute_bytes = 0;
                    auto accum_ctx = [&](const llama_context * c) {
                        const auto bd = llama_get_memory_breakdown(c);
                        for (const auto & [buft, data] : bd) {
                            shared_model_bytes[buft] = std::max(shared_model_bytes[buft], data.model);
                            agg_context_bytes += data.context;
                            agg_compute_bytes += data.compute;
                        }
                    };
                    accum_ctx(kloop_probe_ctx.get());
                    for (const auto & tc : kloop_tier_ctxs) {
                        accum_ctx(tc.get());
                    }
                    size_t agg_model_bytes = 0;
                    for (const auto & [buft, sz] : shared_model_bytes) {
                        (void) buft;
                        agg_model_bytes += sz;
                    }
                    const size_t agg_pool_bytes = agg_context_bytes + agg_compute_bytes;
                    SRV_INF("minicpm5 .kloop v3 auto pool memory: shared_model=%.2f MiB, pool_context=%.2f MiB, pool_compute=%.2f MiB, total=%.2f MiB\n",
                            agg_model_bytes / (1024.0 * 1024.0),
                            agg_context_bytes / (1024.0 * 1024.0),
                            agg_compute_bytes / (1024.0 * 1024.0),
                            (agg_model_bytes + agg_pool_bytes) / (1024.0 * 1024.0));
                    if (explicit_budget_bytes > 0 && agg_pool_bytes > explicit_budget_bytes) {
                        SRV_ERR("minicpm5 .kloop v3 auto pool allocated %.2f MiB (context+compute) > configured budget %.2f MiB - failing closed\n",
                                agg_pool_bytes / (1024.0 * 1024.0), explicit_budget_bytes / (1024.0 * 1024.0));
                        destroy();
                        return false;
                    }
                }

                // Attach shared CPU threadpools to probe + all Q tier contexts
                set_process_priority(params_base.cpuparams.priority);
                kloop_threadpools = std::make_unique<common_threadpools>();
                kloop_threadpools->init(kloop_probe_ctx.get(), params_base);
                for (auto & tc : kloop_tier_ctxs) {
                    kloop_threadpools->attach(tc.get());
                }

                // Real execution warmup across probe + all Q tiers, followed by complete private state clear
                if (params_base.warmup) {
                    const llama_vocab * warm_vocab = llama_model_get_vocab(model_tgt);
                    const llama_token bos = llama_vocab_bos(warm_vocab);
                    const llama_token eos = llama_vocab_eos(warm_vocab);
                    std::vector<llama_token> warm_toks;
                    if (bos != LLAMA_TOKEN_NULL) {
                        warm_toks.push_back(bos);
                    }
                    if (eos != LLAMA_TOKEN_NULL) {
                        warm_toks.push_back(eos);
                    }
                    while (warm_toks.size() < 2u) {
                        warm_toks.push_back(warm_toks.empty() ? 0 : warm_toks.front());
                    }

                    // 1) Execute real probe graph warmup (n_prompt=2 -> U=2 -> real forward pass)
                    float   warm_score = 0.0f;
                    int32_t warm_plan  = -1;
                    const int32_t warm_probe_rc = llama_minicpm5_probe_prompt_ex(
                            kloop_probe_ctx.get(),
                            warm_toks.data(),
                            static_cast<int32_t>(warm_toks.size()),
                            /* pad_to_cap = */ true,
                            &warm_score,
                            &warm_plan);
                    if (warm_probe_rc != 0) {
                        SRV_ERR("minicpm5 .kloop v3 probe warmup execution failed (rc=%d) - failing closed\n", warm_probe_rc);
                        destroy();
                        return false;
                    }
                    llama_memory_clear(llama_get_memory(kloop_probe_ctx.get()), true);
                    llama_synchronize(kloop_probe_ctx.get());
                    llama_perf_context_reset(kloop_probe_ctx.get());

                    // 2) Execute real prefill (2-tok) + decode (1-tok) warmup on every tier context
                    for (uint32_t q = 0u; q < n_plans; ++q) {
                        llama_context * tier_ctx = kloop_tier_ctxs[q].get();
                        {
                            common_batch prefill_batch = common_batch_get_one(tier_ctx, warm_toks);
                            if (llama_process(tier_ctx, LLAMA_PROCESS_TYPE_DECODE, prefill_batch.get()) != 0) {
                                SRV_ERR("minicpm5 .kloop v3 tier %u prefill warmup failed - failing closed\n", q);
                                destroy();
                                return false;
                            }
                        }
                        {
                            common_batch decode_batch(tier_ctx);
                            decode_batch.add(warm_toks.back(), static_cast<llama_pos>(warm_toks.size()), 0, true);
                            if (llama_process(tier_ctx, LLAMA_PROCESS_TYPE_DECODE, decode_batch.get()) != 0) {
                                SRV_ERR("minicpm5 .kloop v3 tier %u decode warmup failed - failing closed\n", q);
                                destroy();
                                return false;
                            }
                        }
                        llama_memory_clear(llama_get_memory(tier_ctx), true);
                        llama_synchronize(tier_ctx);
                        llama_perf_context_reset(tier_ctx);
                    }
                    SRV_INF("minicpm5 .kloop v3 auto pool warmup completed and cleared for probe + %u tiers\n", n_plans);
                }

                kloop_v3_auto_active   = true;
                kloop_tier_slot_releases.assign(kloop_tier_ctxs.size(), 0);
                params_base.kv_unified = true;
                ctx_tgt                = kloop_tier_ctxs[0].get();
                SRV_INF("minicpm5 .kloop v3 auto pool admitted: Q=%u tiers, probe_cap=%u, scoring=%u, slots_per_tier=%d, total_slots=%u\n",
                        n_plans, cap, llama_model_kloop_v3_scoring_mode(model_tgt), params_base.n_parallel, total_slots);
            } else {
                // Non-auto (v2, fixed v3, or tier-pinned v3): run the exact standard context/LoRA/cvec/sampler/warmup pipeline
                common_init_finish_context(*llama_init, params_base);
                ctx_tgt = llama_init->context();
                if (ctx_tgt == nullptr) {
                    SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
                    destroy();
                    return false;
                }
            }
        } else {
            llama_init = common_init_from_params(params_base);

            model_tgt = llama_init->model();
            ctx_tgt   = llama_init->context();
        }

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);
        cache_oecp_meta();

        try {
            decision.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        bool auto_spec_loop = spec_loop;
        if (!has_spec && !kloop_v3_auto_active) {
            common_speculative_tier23_config t23_cfg;
            std::string t23_err;
            if (!common_speculative_load_tier23_config(t23_cfg, t23_err)) {
                SRV_ERR("invalid speculative tier23 env config: %s\n", t23_err.c_str());
                return false;
            }
            if (t23_cfg.loop_draft || t23_cfg.self_spec) {
                uint32_t d2_loops = 0;
                if (llama_model_dory2_params(model_tgt, nullptr, nullptr, nullptr, &d2_loops, nullptr) &&
                    d2_loops >= 2 && t23_cfg.loop_draft_k < d2_loops) {
                    params_base.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_LOOP);
                    auto_spec_loop = true;
                }
            }
        }

        if (has_spec || auto_spec_loop) {
            // spec_mtp and spec_loop share target model weights, so report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", auto_spec_loop ? "failed to create loop_draft context\n" : "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        const int n_total_slots = kloop_v3_auto_active
            ? static_cast<int>(kloop_tier_ctxs.size()) * params_base.n_parallel
            : params_base.n_parallel;

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                n_total_slots, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < n_total_slots; i++) {
            slots.emplace_back();
        }

        if (params_base.speculative.draft.tree_max_nodes > 0) {
            SRV_WRN("--spec-draft-tree-nodes=%d requested; falling back to linear draft verification "
                    "(prefix-shared tree verification is currently supported in llama-speculative-simple)\n",
                    params_base.speculative.draft.tree_max_nodes);
            params_base.speculative.draft.tree_max_nodes = 0;
        }

        // try speculative decoding (forbidden in .kloop v3 auto mode)
        if (!kloop_v3_auto_active && ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        for (int i = 0; i < n_total_slots; i++) {
            server_slot & slot = slots[i];

            slot.id = i;
            if (kloop_v3_auto_active) {
                const int tier = i / params_base.n_parallel;
                slot.ctx_tgt                  = kloop_tier_ctxs[static_cast<size_t>(tier)].get();
                slot.ctx_dft                  = nullptr;
                slot.kloop_plan_index         = tier;
                slot.prompt.kloop_plan_index  = tier;
                slot.prompt.kloop_plan_digest = kloop_tier_digests[static_cast<size_t>(tier)];
            } else {
                slot.ctx_tgt = ctx_tgt;
                slot.ctx_dft = ctx_dft;
                const int32_t fixed_plan = llama_context_kloop_v3_plan_index(ctx_tgt);
                if (fixed_plan >= 0) {
                    slot.kloop_plan_index        = fixed_plan;
                    slot.prompt.kloop_plan_index = fixed_plan;
                    llama_context_kloop_v3_plan_digest(ctx_tgt, slot.prompt.kloop_plan_digest.data());
                }
            }
            slot.mem.init(slot.ctx_tgt, slot.ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                n_slot_release++;
                if (kloop_v3_auto_active) {
                    if (server_slot * s = get_slot_by_id(id_slot)) {
                        if (s->kloop_plan_index >= 0 &&
                            static_cast<size_t>(s->kloop_plan_index) < kloop_tier_slot_releases.size()) {
                            kloop_tier_slot_releases[static_cast<size_t>(s->kloop_plan_index)]++;
                        }
                    }
                }
                queue_tasks.pop_deferred_tasks(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, n_total_slots), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        if (!sandrune_init_wiring(n_total_slots)) {
            destroy();
            return false;
        }

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            return handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    uint64_t get_slot_release_epoch(int32_t kloop_plan_index) const {
        if (kloop_v3_auto_active && kloop_plan_index >= 0 &&
            static_cast<size_t>(kloop_plan_index) < kloop_tier_slot_releases.size()) {
            return kloop_tier_slot_releases[static_cast<size_t>(kloop_plan_index)];
        }
        return n_slot_release;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            server_slot_info info = { slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt, slot.kloop_plan_index };

            info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
            info.is_paused = slot.state == SLOT_STATE_PREEMPTED && slot.preempt.has_value();
            info.is_alora = lora_all_alora(slot.lora);
            info.is_text_only = slot.prompt.tokens.n_media() == 0;
            info.audio_wait = slot.audio_wait;
            info.preempt_epoch = slot.preempt ? slot.preempt->epoch : 0;
            info.n_preempt_tokens = slot.preempt ? (int32_t) slot.preempt->tokens.size() : 0;

            res.push_back(info);
        }
        return res;
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    if (slot_sched.enable_radix_prefix || slot_sched.enable_prefix_snapshots) {
                        const size_t state_sz = llama_state_seq_get_size_ext(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
                        slot_sched.record_cached_prefix(slot.prompt, state_sz);
                        sandrune_refresh_multipliers_snapshot();
                    }
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        if (slot.prompt_save(*prompt_cache)) {
            if (slot_sched.enable_radix_prefix || slot_sched.enable_prefix_snapshots) {
                const size_t state_sz = llama_state_seq_get_size_ext(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
                slot_sched.record_cached_prefix(slot.prompt, state_sz);
                sandrune_refresh_multipliers_snapshot();
            }
        }

        const auto lora = get_task_lora(task);

        if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
            slot.prompt_clear();

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                    slot.prompt_clear();
                }
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }
            if (kloop_v3_auto_active && slot.ctx_tgt != ctx_tgt) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(slot.ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(slot.ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            llama_set_sampler(slot.ctx_tgt, slot.id, nullptr);
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(slot.ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(slot.ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(slot.ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(slot.ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(slot.ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(slot.ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        // Run opt-in Wave 4 per-request KV runtime hooks before final response / snapshot capture.
        if (sandrune_kv_head_alloc_active) {
            sandrune_update_kv_head_alloc(slot);
        }
        if (sandrune_mla_latent_active) {
            sandrune_record_mla_latent(slot);
        }
        if (sandrune_kv_crosslayer_active) {
            sandrune_record_kv_crosslayer(slot);
        }
        if (sandrune_block_sparse_active) {
            bool bs_pruned   = false;
            bool bs_released = false;
            sandrune_eval_block_sparse(slot, sandrune_opt_block_sparse_prune, &bs_pruned, &bs_released);
            if (bs_released) {
                return;
            }
            if (bs_pruned) {
                res->truncated       = slot.truncated;
                res->n_tokens_cached = slot.prompt.n_tokens();
            }
        }

        // Commit KV-08 RAM snapshot and SV-06 disk index before sending final response
        // so immediate follow-up requests and /props polls observe updated state without racing release().
        if (sandrune_opt_prefix_snapshots) {
            sandrune_try_snapshot_capture(slot);
        }
        if (sandrune_prefix_index) {
            sandrune_try_prefix_index_autosave(slot);
        }

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        if (params_base.n_ctx_checkpoints <= 0) {
            return;
        }

        const int id_task = slot.task->id;
        const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
            if ((*it)->n_tokens == n_tokens_new) {
                SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                it = slot.prompt.checkpoints.erase(it);
            } else {
                ++it;
            }
        }

        // evict checkpoints within min-step of a previous checkpoint, unless they were
        // created by the current task
        // only when the list is full, otherwise short prompts keep just the oldest checkpoint
        int64_t last = -1;
        for (auto it = slot.prompt.checkpoints.begin();
                slot.prompt.checkpoints.size() + 1 >= (size_t) params_base.n_ctx_checkpoints &&
                it != slot.prompt.checkpoints.end(); ) {
            const auto & cur = **it;
            if (cur.id_task != id_task && last >= 0 && cur.n_tokens < last + params_base.checkpoint_min_step) {
                SLT_TRC(slot, "erasing context checkpoint too close to an earlier one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                it = slot.prompt.checkpoints.erase(it);
                continue;
            }

            last = cur.n_tokens;
            ++it;
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint while protecting the earliest prefix anchor (index 0)
            // and thinning the densest interior gap
            const size_t evict_idx = server_checkpoint_policy::choose_checkpoint_eviction_index(
                    slot.prompt.checkpoints, n_tokens_new);
            GGML_ASSERT(evict_idx < slot.prompt.checkpoints.size());

            auto it_evict = slot.prompt.checkpoints.begin();
            std::advance(it_evict, evict_idx);
            const auto & cur = **it_evict;

            SLT_WRN(slot, "erasing old context checkpoint (index = %zu, pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    evict_idx, cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(it_evict);
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    bool can_skip_speculative_batch(const common_batch & view, int32_t n_batch_cur) {
        const int32_t spec_swa_bound = common_speculative_swa_bound(spec.get());
        if (spec_swa_bound <= 0 || view.size() <= 0 || view.has_embd()) {
            return false;
        }

        // keep a full window before near_prompt_end checkpoints (up to n_batch + n_ubatch before end)
        const int64_t margin = (int64_t) spec_swa_bound +
            (params_base.n_ctx_checkpoints > 0 ? (int64_t) n_batch_cur + (int64_t) llama_n_ubatch(ctx_tgt) : 0);
        const bool is_hybrid_or_recurrent = model_tgt != nullptr &&
            (llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt));

        std::vector<llama_pos> seq_pos_max(slots.size(), -1);
        for (int32_t k = 0; k < view.size(); ++k) {
            const llama_seq_id seq_id = view.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) slots.size()) {
                return false;
            }
            seq_pos_max[seq_id] = std::max(seq_pos_max[seq_id], view.tokens[k].pos[0]);
        }

        for (size_t id = 0; id < slots.size(); ++id) {
            if (seq_pos_max[id] < 0) {
                continue;
            }
            const server_slot * s = get_slot_by_id((int32_t) id);
            if (!s || !s->task || s->state != SLOT_STATE_PROCESSING_PROMPT ||
                s->task->is_parent() || s->need_embd() || s->task->n_tokens_shared > 0 ||
                s->task->tokens.n_media() != 0 || s->prompt.tokens.n_media() != 0) {
                return false;
            }
            const int64_t p_max = seq_pos_max[id];
            if ((int64_t) s->task->n_tokens() - 1 - p_max < margin) {
                return false;
            }
            if (params_base.n_ctx_checkpoints > 0) {
                for (const auto & sp : s->task->params.message_spans.spans) {
                    if (sp.role == COMMON_CHAT_ROLE_USER &&
                        (int64_t) sp.pos > p_max &&
                        (int64_t) sp.pos <= p_max + spec_swa_bound) {
                        return false;
                    }
                }
                if (s->task->type == SERVER_TASK_TYPE_COMPLETION) {
                    const int64_t last_ckpt_n_tokens = s->prompt.checkpoints.empty()
                            ? -1
                            : s->prompt.checkpoints.back()->n_tokens;
                    if (server_checkpoint_policy::periodic_anchor_within_window(
                            is_hybrid_or_recurrent,
                            params_base.n_ctx_checkpoints,
                            params_base.checkpoint_min_step,
                            p_max,
                            spec_swa_bound,
                            last_ckpt_n_tokens)) {
                        return false;
                    }
                }
            }
        }

        return true;
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    // Resolve .kloop v3 prompt-only difficulty ONCE on first admission BEFORE slot selection
                    // and prompt-cache matching. Deferred tasks retain their immutable (plan_index, plan_digest).
                    if (kloop_v3_auto_active) {
                        if (task.kloop_plan_index < 0) {
                            if (task.type != SERVER_TASK_TYPE_COMPLETION && task.type != SERVER_TASK_TYPE_INFILL) {
                                send_error(task, "minicpm5 .kloop v3 auto routing only supports text completion/infill prompts", ERROR_TYPE_NOT_SUPPORTED);
                                break;
                            }
                            if (task.is_parent() || task.is_child()) {
                                send_error(task, "minicpm5 .kloop v3 auto routing does not support shared parent/child tasks", ERROR_TYPE_NOT_SUPPORTED);
                                break;
                            }
                            if (task.tokens.empty() || task.tokens.has_mtmd) {
                                send_error(task, "minicpm5 .kloop v3 auto routing requires a non-empty text-only prompt span", ERROR_TYPE_INVALID_REQUEST);
                                break;
                            }
                            const llama_tokens & prompt_toks = task.tokens.get_tokens();
                            const bool has_null_token = std::find(prompt_toks.begin(), prompt_toks.end(), LLAMA_TOKEN_NULL) != prompt_toks.end();
                            if (prompt_toks.empty() || has_null_token) {
                                send_error(task, "minicpm5 .kloop v3 auto routing requires an explicit text-only prompt span", ERROR_TYPE_INVALID_REQUEST);
                                break;
                            }
                            float   probe_score = 0.0f;
                            int32_t probe_plan  = -1;
                            const int32_t probe_rc = llama_minicpm5_probe_prompt_ex(
                                    kloop_probe_ctx.get(),
                                    prompt_toks.data(),
                                    static_cast<int32_t>(prompt_toks.size()),
                                    /* pad_to_cap = */ true,
                                    &probe_score,
                                    &probe_plan);
                            if (probe_rc != 0 || probe_plan < 0 || static_cast<size_t>(probe_plan) >= kloop_tier_ctxs.size()) {
                                SRV_ERR("minicpm5 .kloop v3 prompt difficulty probe failed (rc=%d, plan=%d) - failing closed\n",
                                        probe_rc, probe_plan);
                                send_error(task, "minicpm5 .kloop v3 prompt difficulty probe failed", ERROR_TYPE_SERVER);
                                break;
                            }
                            ++kloop_n_probes;
                            task.kloop_plan_index  = probe_plan;
                            task.kloop_difficulty  = probe_score;
                            task.kloop_plan_digest = kloop_tier_digests[static_cast<size_t>(probe_plan)];
                            SRV_INF("minicpm5 .kloop v3 probe #%" PRIu64 ": task=%d n_prompt=%zu d=%.6f -> plan=%d\n",
                                    kloop_n_probes, id_task, prompt_toks.size(), probe_score, probe_plan);
                        } else {
                            if (static_cast<size_t>(task.kloop_plan_index) >= kloop_tier_ctxs.size() ||
                                task.kloop_plan_digest != kloop_tier_digests[static_cast<size_t>(task.kloop_plan_index)]) {
                                SRV_ERR("minicpm5 .kloop v3 deferred task %d has invalid or stale plan binding (%d)\n",
                                        id_task, task.kloop_plan_index);
                                send_error(task, "minicpm5 .kloop v3 task plan binding invalid", ERROR_TYPE_SERVER);
                                break;
                            }
                        }

                        if (task.id_slot != -1) {
                            server_slot * pinned = get_slot_by_id(task.id_slot % static_cast<int>(slots.size()));
                            if (pinned == nullptr || pinned->kloop_plan_index != task.kloop_plan_index) {
                                send_error(task, "requested id_slot does not match resolved .kloop v3 plan", ERROR_TYPE_INVALID_REQUEST);
                                break;
                            }
                        }
                    }

                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());
                    if (slot_sched.enable_radix_prefix || slot_sched.enable_cache_sched || slot_sched.enable_prefix_snapshots) {
                        sandrune_refresh_multipliers_snapshot();
                    }

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    if (plan.update_cache && prompt_cache) {
                        update_prompt_cache(*slot, task);
                    }

                    if (slot_sched.enable_radix_prefix && !task.is_parent() && !task.is_child()) {
                        sandrune_try_radix_seq_cp(*slot, task, get_task_lora(task));
                    }

                    if (sandrune_opt_prefix_snapshots && !task.is_parent() && !task.is_child()) {
                        sandrune_try_snapshot_restore(*slot, task, get_task_lora(task));
                    }

                    if (sandrune_prefix_index && !task.is_parent() && !task.is_child()) {
                        sandrune_try_prefix_index_autorestore(*slot, task, get_task_lora(task));
                    }

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        slot->ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const size_t total_saved_bytes = nwrite + nwrite_ckpt + nwrite_dft;
                    if (!slot->prompt.tokens.empty() && !slot->prompt.tokens.has_mtmd) {
                        slot_sched.record_cached_prefix(slot->prompt, total_saved_bytes);
                        if (sandrune_prefix_index && server_prefix_index::is_valid_slot_filename(filename)) {
                            // Only persist entries whose LoRA adapters carry stable non-empty paths.
                            if (server_slot_sched::is_lora_persistable(slot->prompt.lora)) {
                                const auto & toks = slot->prompt.tokens.get_tokens();
                                const auto fp = sandrune_slot_index_fp(
                                        slot->prompt.lora, slot->prompt.kloop_plan_index, slot->prompt.kloop_plan_digest);
                                server_prefix_index::entry entry;
                                entry.key_fp            = fp;
                                entry.prefix_token_hash = server_prefix_index::hash_tokens(toks);
                                entry.prefix_len        = static_cast<uint64_t>(toks.size());
                                entry.slot_filename     = filename;
                                entry.hit_count         = 0;
                                entry.byte_size         = static_cast<uint64_t>(total_saved_bytes);
                                const auto ins = sandrune_prefix_index->insert(entry);
                                if (ins.code == server_prefix_index::status::ok) {
                                    server_prefix_sidecar::entry meta;
                                    meta.slot_filename     = filename;
                                    meta.key_fp            = fp;
                                    meta.kloop_plan_index  = slot->prompt.kloop_plan_index;
                                    meta.kloop_plan_digest = slot->prompt.kloop_plan_digest;
                                    meta.tokens            = toks;
                                    if (sandrune_prefix_sidecar.put(meta)) {
                                        const auto sc_st = sandrune_prefix_sidecar.save(sandrune_prefix_sidecar_path);
                                        if (sc_st != server_prefix_sidecar::status::ok) {
                                            SRV_WRN("SV-06 prefix sidecar save failed after slot save: %s\n",
                                                    server_prefix_sidecar::status_to_str(sc_st));
                                        }
                                    }
                                    const auto st = sandrune_prefix_index->save(sandrune_prefix_index_path);
                                    if (st != server_prefix_index::status::ok) {
                                        SRV_WRN("SV-06 prefix index save failed after slot save: %s\n",
                                                server_prefix_index::status_to_str(st));
                                    }
                                }
                            } else {
                                SRV_WRN("SV-06 skipping disk prefix index for slot '%s': LoRA adapter lacks stable path\n",
                                        filename.c_str());
                            }
                        }
                        if (slot_sched.enable_radix_prefix || slot_sched.enable_prefix_snapshots || sandrune_prefix_index) {
                            sandrune_refresh_multipliers_snapshot();
                        }
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = total_saved_bytes;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    // Capture pre-restore slot policy/plan expectations before mutating slot->prompt.
                    const auto expected_lora              = slot->prompt.lora;
                    const int32_t expected_kloop_plan     = slot->kloop_plan_index;
                    const auto expected_kloop_digest      = slot->prompt.kloop_plan_digest;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(slot->ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(slot->ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(slot->ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    if (sandrune_prefix_index && !slot->prompt.tokens.empty() && !slot->prompt.tokens.has_mtmd) {
                        // Compare restored tokens against independent persisted sidecar expectations
                        // (never the restored token vector against itself) and verify policy/plan match.
                        const auto * expected_meta = sandrune_prefix_sidecar.find(filename);
                        if (expected_meta != nullptr && server_slot_sched::is_lora_persistable(expected_lora)) {
                            const auto expected_fp = sandrune_slot_index_fp(
                                    expected_lora, expected_kloop_plan, expected_kloop_digest);
                            const bool plan_match =
                                    expected_meta->key_fp == expected_fp &&
                                    expected_meta->kloop_plan_index == expected_kloop_plan &&
                                    (expected_kloop_plan < 0 || expected_meta->kloop_plan_digest == expected_kloop_digest);
                            if (plan_match) {
                                const auto & restored_toks = slot->prompt.tokens.get_tokens();
                                const auto tok_hash = server_prefix_index::hash_tokens(restored_toks);
                                server_prefix_index::entry hit_entry;
                                const auto verify_fn = [&](const server_prefix_index::entry & cand,
                                                           const int32_t * query_tokens,
                                                           size_t query_len) {
                                    if (cand.slot_filename != filename ||
                                        cand.key_fp != expected_fp ||
                                        query_len != cand.prefix_len ||
                                        expected_meta->tokens.size() != cand.prefix_len) {
                                        return false;
                                    }
                                    return std::equal(
                                            expected_meta->tokens.begin(),
                                            expected_meta->tokens.end(),
                                            query_tokens);
                                };
                                const auto st = sandrune_prefix_index->lookup_exact(
                                        expected_fp, tok_hash, static_cast<uint64_t>(restored_toks.size()),
                                        restored_toks.data(), restored_toks.size(), verify_fn, hit_entry);
                                if (st == server_prefix_index::status::ok) {
                                    sandrune_prefix_index_hits++;
                                    const auto save_st = sandrune_prefix_index->save(sandrune_prefix_index_path);
                                    if (save_st != server_prefix_index::status::ok) {
                                        SRV_WRN("SV-06 prefix index save failed after slot restore hit: %s\n",
                                                server_prefix_index::status_to_str(save_st));
                                    }
                                    sandrune_refresh_multipliers_snapshot();
                                }
                            }
                        }
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                if (llama_init) {
                    llama_init->pause_threadpools();
                }
                if (kloop_threadpools) {
                    kloop_threadpools->pause();
                }
                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        // In .kloop v3 auto mode, bind this tick to one active tier's context and common_batch view
        struct kloop_tier_view_guard {
            bool active = false;
            common_batch * batch_view = nullptr;
            common_batch * tier_view  = nullptr;
            ~kloop_tier_view_guard() {
                if (active && batch_view != nullptr && tier_view != nullptr) {
                    std::swap(*batch_view, *tier_view);
                }
            }
        } tier_view_guard;

        if (kloop_v3_auto_active) {
            const size_t n_tiers = kloop_tier_ctxs.size();
            size_t chosen_tier = n_tiers;
            for (size_t step = 0u; step < n_tiers; ++step) {
                const size_t cand = (kloop_tier_cursor + step) % n_tiers;
                for (const auto & slot : slots) {
                    if (slot.is_processing() && !slot.audio_wait && slot.kloop_plan_index == static_cast<int32_t>(cand)) {
                        chosen_tier = cand;
                        break;
                    }
                }
                if (chosen_tier < n_tiers) {
                    break;
                }
            }
            if (chosen_tier == n_tiers) {
                return;
            }
            ctx_tgt           = kloop_tier_ctxs[chosen_tier].get();
            kloop_tier_cursor = (chosen_tier + 1u) % n_tiers;
            std::swap(batch.view, kloop_tier_views[chosen_tier]);
            tier_view_guard.active     = true;
            tier_view_guard.batch_view = &batch.view;
            tier_view_guard.tier_view  = &kloop_tier_views[chosen_tier];
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        // the recomputed tokens of a paused request are decoded by now, it goes on where it was
        iterate(slots, [&](server_slot & slot) {
            if (kloop_v3_auto_active && slot.ctx_tgt != ctx_tgt) {
                return;
            }
            if (slot.state == SLOT_STATE_PREEMPTED && slot.preempt && slot.prompt.n_tokens() == (int32_t) slot.preempt->tokens.size()) {
                SLT_INF(slot, "recomputed %d tokens, resuming the request\n", slot.prompt.n_tokens());
                slot.state = slot.preempt->state;
                slot.prompt.checkpoints = std::move(slot.preempt->checkpoints);
                slot.preempt.reset();

                if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate()) {
                    if (!slot.prompt.tokens.has_mtmd) {
                        slot.spec_prompt_text_only = true;
                        common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_tokens());
                    } else {
                        const llama_tokens prompt_text = slot.prompt.tokens.get_text_tokens();
                        slot.spec_prompt_text_only = false;
                        common_speculative_begin(spec.get(), slot.id, prompt_text);
                    }
                }

                // to prevent starvation, requests that waited while a request was paused can start again
                queue_tasks.pop_deferred_tasks(slot.id);
            }
        });

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                if (sandrune_block_sparse_active && sandrune_opt_block_sparse_prune) {
                    bool bs_pruned   = false;
                    bool bs_released = false;
                    sandrune_eval_block_sparse(slot, true, &bs_pruned, &bs_released);
                    if (bs_pruned || bs_released) {
                        return;
                    }
                }

                if (sandrune_kv_evict_active && sandrune_apply_kv_evict(slot, n_keep)) {
                    return;
                }

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (kloop_v3_auto_active && slot.ctx_tgt != ctx_tgt) {
                return;
            }
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.get_n_draft_max();

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(slot.ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(slot.ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        const int64_t prompt_started = sandrune_spec_prompt_timing ? ggml_time_us() : 0;
                        const bool borrow_prompt = sandrune_spec_prompt_view && slot.spec_prompt_text_only &&
                            !slot.prompt.tokens.has_mtmd;
                        const llama_tokens * current_prompt;
                        if (borrow_prompt) {
                            current_prompt = &slot.prompt.tokens.get_tokens();
                        } else {
                            slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
                            current_prompt = &slot.spec_prompt;
                        }
                        if (sandrune_spec_prompt_timing) {
                            sandrune_spec_prompt_us += ggml_time_us() - prompt_started;
                            ++sandrune_spec_prompt_rounds;
                            sandrune_spec_prompt_copies += !borrow_prompt;
                            sandrune_spec_prompt_tokens += current_prompt->size();
                        }

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ current_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                            /* .grmr     = */ common_sampler_get_active_grammar(slot.smpl.get()),
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            // opt-in SV-05 speculative-aware continuous batching advisory and draft budget clamping
            for (server_slot * s : drafting) {
                if (s != nullptr) {
                    s->spec_draft_suppressed   = false;
                    s->sandrune_spec_draft_cap = -1;
                }
            }
            // Pre-draft clamping saves draft-model compute when a neural draft context is active
            // and preserves single-slot SV-05 clamping. For multi-slot zero-GPU-cost drafters
            // (n-gram / lookup), defer exact trimming to post-draft SP-06 so hot slots are not
            // pessimistically starved when sibling slots emit shorter drafts.
            const bool run_pre_draft_sv05 =
                sandrune_spec_sched_active && (ctx_dft != nullptr || drafting.size() == 1);
            if (run_pre_draft_sv05) {
                std::vector<server_spec_slot> spec_slots;
                std::vector<int32_t>          req_ids;
                spec_slots.reserve(drafting.size());
                req_ids.reserve(drafting.size());
                for (const server_slot * s : drafting) {
                    if (s == nullptr || s->id < 0) {
                        continue;
                    }
                    server_spec_slot ss;
                    ss.slot_id     = s->id;
                    ss.kind        = server_spec_slot_kind::SPEC_VERIFY;
                    ss.priority    = server_spec_priority::INTERACTIVE;
                    ss.draft_len   = std::max<int32_t>(0, common_speculative_get_draft_params(spec.get(), s->id).n_max);
                    ss.wait_ticks  = 0;
                    ss.is_ready    = true;
                    ss.was_running = true;
                    spec_slots.push_back(ss);
                    req_ids.push_back(s->id);
                }
                if (!spec_slots.empty()) {
                    const auto splan = sandrune_spec_sched.schedule(spec_slots);
                    if (splan.ok) {
                        sandrune_spec_sched_batches.fetch_add(1, std::memory_order_relaxed);
                        sandrune_spec_sched_verify_groups.fetch_add(static_cast<uint64_t>(splan.verify_groups.size()), std::memory_order_relaxed);
                        sandrune_spec_sched_clamped_slots.fetch_add(static_cast<uint64_t>(splan.clamped_draft_slots.size()), std::memory_order_relaxed);
                        for (const auto & e : splan.entries) {
                            if (e.clamped && e.requested_draft > e.scheduled_draft) {
                                sandrune_spec_sched_tokens_clamped.fetch_add(
                                        static_cast<uint64_t>(e.requested_draft - e.scheduled_draft),
                                        std::memory_order_relaxed);
                            }
                        }
                        const auto decisions = sandrune_apply_spec_sched_plan(req_ids, splan);
                        std::unordered_map<int32_t, server_spec_draft_decision> dec_map;
                        dec_map.reserve(decisions.size());
                        for (const auto & dec : decisions) {
                            dec_map[dec.slot_id] = dec;
                        }
                        std::vector<server_slot *> active_drafting;
                        active_drafting.reserve(drafting.size());
                        for (server_slot * s : drafting) {
                            if (s == nullptr || s->id < 0) {
                                continue;
                            }
                            const auto it = dec_map.find(s->id);
                            if (it != dec_map.end() && it->second.spec_draft_suppressed) {
                                // Never write n_max = 0 (drafters treat 0 as uncapped).
                                // Skip drafting for this slot on this step; 1-token target decode remains in `generating`.
                                s->spec_draft_suppressed   = true;
                                s->sandrune_spec_draft_cap = -1;
                                auto & dp = common_speculative_get_draft_params(spec.get(), s->id);
                                dp.drafting = false;
                                dp.prompt   = nullptr;
                                dp.grmr     = nullptr;
                                continue;
                            }
                            if (it != dec_map.end() && it->second.n_max_override > 0) {
                                s->sandrune_spec_draft_cap = it->second.n_max_override;
                                auto & dp = common_speculative_get_draft_params(spec.get(), s->id);
                                dp.n_max = std::min(dp.n_max, s->sandrune_spec_draft_cap);
                            }
                            active_drafting.push_back(s);
                        }
                        drafting = std::move(active_drafting);
                    }
                }
            }

            // Defensive guard: ensure suppressed slots never enter common_speculative_draft.
            for (const server_slot * s : drafting) {
                if (s != nullptr && s->spec_draft_suppressed && s->id >= 0) {
                    auto & dp = common_speculative_get_draft_params(spec.get(), s->id);
                    dp.drafting = false;
                    dp.prompt   = nullptr;
                    dp.grmr     = nullptr;
                }
            }

            if (!drafting.empty()) {
                // While yielding, the worker can inspect metrics and slots. Prompt
                // mutations resume only after the synchronous draft call returns.
                queue_tasks.yield_to_queue([&]() {
                    common_speculative_draft(spec.get());
                });
                for (server_slot * slot : drafting) {
                    if (slot->sandrune_spec_draft_cap > 0 &&
                        slot->spec_draft.size() > static_cast<size_t>(slot->sandrune_spec_draft_cap)) {
                        slot->spec_draft.resize(static_cast<size_t>(slot->sandrune_spec_draft_cap));
                    }
                    slot->sandrune_spec_draft_cap = -1;
                    auto & dp = common_speculative_get_draft_params(spec.get(), slot->id);
                    dp.prompt = nullptr;
                    dp.grmr   = nullptr;
                }
            }
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // SP-06: Group multi-slot speculative verify batches by aligned verify length and
        // trim excess draft tokens proportionally so verify batches fit inside one ubatch.
        if (sandrune_spec_sched_active && generating.size() >= 2) {
            std::vector<server_spec_batch_scheduler::post_draft_slot> post_slots;
            post_slots.reserve(generating.size());
            for (const server_slot * s : generating) {
                server_spec_batch_scheduler::post_draft_slot ps;
                ps.slot_id   = s != nullptr ? s->id : -1;
                ps.draft_len = s != nullptr ? static_cast<int32_t>(s->spec_draft.size()) : 0;
                post_slots.push_back(ps);
            }
            const int32_t verify_ubatch = llama_n_ubatch(ctx_tgt);
            const auto vplan = sandrune_spec_sched.plan_post_draft_verify_batch(post_slots, verify_ubatch);
            if (vplan.ok && vplan.ordered_indices.size() == generating.size()) {
                std::vector<server_slot *> ordered_gen;
                ordered_gen.reserve(generating.size());
                for (size_t idx : vplan.ordered_indices) {
                    server_slot * s = generating[idx];
                    if (s != nullptr && vplan.trimmed_draft_lens[idx] >= 0 &&
                        s->spec_draft.size() > static_cast<size_t>(vplan.trimmed_draft_lens[idx])) {
                        s->spec_draft.resize(static_cast<size_t>(vplan.trimmed_draft_lens[idx]));
                    }
                    ordered_gen.push_back(s);
                }
                generating = std::move(ordered_gen);
                sandrune_spec_sched_verify_batches_ordered.fetch_add(1, std::memory_order_relaxed);
                if (ctx_dft == nullptr) {
                    sandrune_spec_sched_batches.fetch_add(1, std::memory_order_relaxed);
                    sandrune_spec_sched_verify_groups.fetch_add(
                            static_cast<uint64_t>(vplan.verify_group_count), std::memory_order_relaxed);
                }
                if (vplan.ubatch_split_avoided) {
                    sandrune_spec_sched_ubatch_splits_avoided.fetch_add(1, std::memory_order_relaxed);
                    sandrune_spec_sched_tokens_clamped.fetch_add(static_cast<uint64_t>(vplan.tokens_trimmed), std::memory_order_relaxed);
                }
            }
        }

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (kloop_v3_auto_active && slot.ctx_tgt != ctx_tgt) {
                    return;
                }
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // paused because the KV cache was full: recompute the tokens it had, then go on where it was
                if (slot.state == SLOT_STATE_PREEMPTED) {
                    GGML_ASSERT(slot.preempt.has_value());
                    if (!slot_sched.can_resume(get_slot_infos(), slot.id, get_slot_release_epoch(slot.kloop_plan_index), (int32_t) llama_n_ctx(ctx_tgt))) {
                        return;
                    }

                    // the recomputed tokens are not counted as prompt tokens again, they must not change the prompt timings and metrics
                    while (slot.prompt.n_tokens() < (int32_t) slot.preempt->tokens.size() && batch.size() < n_batch) {
                        const llama_token cur_tok = slot.preempt->tokens[slot.prompt.n_tokens()];
                        add_ok &= batch.add(slot.id, cur_tok, slot.prompt.tokens.pos_next(), slot.need_embd(), /* is_prompt = */ false);
                        slot.prompt.tokens.push_back(cur_tok);
                    }

                    if (!slot_batched) {
                        slot_batched = &slot;
                    }
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(slot.ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->params.cache_prompt && !slot.task->is_stateless()) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(slot.ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    const size_t W     = static_cast<size_t>(n_cache_reuse);
                                    const size_t start = static_cast<size_t>(n_past);
                                    const size_t C     = slot.prompt.tokens.size();
                                    const size_t P     = input_tokens.size();

                                    if (W > 0 && C >= start && C - start >= W && P >= start && P - start >= W) {
                                        const auto & cache_toks = slot.prompt.tokens.get_tokens();
                                        const size_t n_win      = C - start - W + 1;

                                        constexpr uint64_t k_base = 0x9e3779b97f4a7c15ULL | 1ULL;
                                        const auto tok_hash = [](llama_token t) -> uint64_t {
                                            return static_cast<uint64_t>(static_cast<uint32_t>(t)) + 1ULL;
                                        };

                                        uint64_t base_pow = 1ULL;
                                        {
                                            uint64_t b = k_base;
                                            size_t   e = W - 1;
                                            while (e > 0) {
                                                if (e & 1u) {
                                                    base_pow *= b;
                                                }
                                                b *= b;
                                                e >>= 1u;
                                            }
                                        }

                                        // Flat power-of-2 hash table populated in a single reverse rolling-hash pass
                                        // from C - W down to start so every bucket chain is strictly ascending in c.
                                        size_t n_buckets = 16;
                                        const size_t target_buckets = std::min<size_t>(n_win * 2, size_t(1) << 22);
                                        while (n_buckets < target_buckets) {
                                            n_buckets <<= 1u;
                                        }
                                        const size_t mask = n_buckets - 1;

                                        std::vector<int32_t> bucket_head(n_buckets, -1);
                                        std::vector<int32_t> next_pos(n_win);

                                        uint64_t h_c = 0;
                                        for (size_t k = W; k-- > 0;) {
                                            h_c = h_c * k_base + tok_hash(cache_toks[start + n_win - 1 + k]);
                                        }
                                        for (size_t idx = n_win; idx-- > 0;) {
                                            if (idx + 1 < n_win) {
                                                h_c = (h_c - tok_hash(cache_toks[start + idx + W]) * base_pow) * k_base
                                                    + tok_hash(cache_toks[start + idx]);
                                            }
                                            const size_t b = static_cast<size_t>(h_c) & mask;
                                            next_pos[idx]  = bucket_head[b];
                                            bucket_head[b] = static_cast<int32_t>(idx);
                                        }

                                        size_t head_c = start; // cache
                                        size_t head_p = start; // current prompt

                                        while (head_c + W <= C && head_p + W <= P) {
                                            uint64_t h_p = 0;
                                            for (size_t k = W; k-- > 0;) {
                                                h_p = h_p * k_base + tok_hash(input_tokens[head_p + k]);
                                            }

                                            const size_t min_idx = head_c - start;
                                            const size_t b       = static_cast<size_t>(h_p) & mask;

                                            // Lazily prune stale chain heads with c < head_c so each entry is
                                            // discarded at most once (amortized O(C) even under hash collisions).
                                            while (bucket_head[b] != -1 && static_cast<size_t>(bucket_head[b]) < min_idx) {
                                                bucket_head[b] = next_pos[bucket_head[b]];
                                            }

                                            int32_t match_idx = -1;
                                            for (int32_t idx = bucket_head[b]; idx != -1; idx = next_pos[idx]) {
                                                const size_t c = start + static_cast<size_t>(idx);
                                                bool eq = true;
                                                for (size_t k = 0; k < W; ++k) {
                                                    if (cache_toks[c + k] != input_tokens[head_p + k]) {
                                                        eq = false;
                                                        break;
                                                    }
                                                }
                                                if (eq) {
                                                    match_idx = idx;
                                                    break;
                                                }
                                            }

                                            if (match_idx == -1) {
                                                break;
                                            }

                                            const size_t c = start + static_cast<size_t>(match_idx);
                                            size_t n_match = W;
                                            while (c + n_match < C &&
                                                   head_p + n_match < P &&
                                                   cache_toks[c + n_match] == input_tokens[head_p + n_match]) {
                                                n_match++;
                                            }

                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, c, c + n_match, head_p, head_p + n_match);

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) c;

                                            slot.mem.seq_rm (slot.id, head_p, c);
                                            slot.mem.seq_add(slot.id, c, c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, cache_toks[c + i]);
                                                n_past++;
                                            }

                                            head_c = c + n_match;
                                            head_p += n_match;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(slot.ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    if (!cur.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            GGML_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.id, p0, -1);

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    const bool is_hybrid_or_recurrent = model_tgt != nullptr &&
                            (llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt));

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0 ||
                            is_hybrid_or_recurrent);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    static const bool short_tail_checkpoint = [] {
                        const char * flag = sandrune_getenv_with_legacy("SANDRUNE_SHORT_TAIL_CHECKPOINT", "QWEN4OP_SHORT_TAIL_CHECKPOINT");
                        return flag && flag[0] == '1' && flag[1] == '\0';
                    }();
                    const int tail_ubatch = short_tail_checkpoint ? std::min(n_ubatch, 64) : n_ubatch;
                    const int tail_guard_tokens = std::min(n_batch, 4 + tail_ubatch);

                    const int64_t n_tokens_batch_start = slot.prompt.n_tokens();
                    const int64_t last_ckpt_before_batch = slot.prompt.checkpoints.empty()
                            ? -1
                            : slot.prompt.checkpoints.back()->n_tokens;
                    const auto mem_pos_min_before_batch = do_checkpoint
                            ? llama_memory_seq_pos_min(llama_get_memory(slot.ctx_tgt), slot.id)
                            : -1;
                    const bool batch_start_will_ckpt = server_checkpoint_policy::should_checkpoint_batch_start(
                            do_checkpoint,
                            is_hybrid_or_recurrent,
                            params_base.n_ctx_checkpoints,
                            params_base.checkpoint_min_step,
                            has_mtmd,
                            /* is_done_prompt       = */ false,
                            /* is_user_start        = */ spans.is_user_start(n_tokens_batch_start),
                            /* is_last_user_message = */ n_tokens_batch_start == last_user_pos,
                            /* near_prompt_end      = */ false,
                            mem_pos_min_before_batch,
                            n_tokens_batch_start,
                            last_ckpt_before_batch);
                    const int64_t effective_last_ckpt_in_batch = batch_start_will_ckpt
                            ? n_tokens_batch_start
                            : last_ckpt_before_batch;

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            const int checkpoint_offsets[] = {4 + tail_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }

                        // break at periodic state-anchor boundaries for hybrid/recurrent models
                        if (server_checkpoint_policy::should_break_for_periodic_anchor(
                                do_checkpoint,
                                is_hybrid_or_recurrent,
                                params_base.n_ctx_checkpoints,
                                params_base.checkpoint_min_step,
                                has_mtmd,
                                slot.prompt.n_tokens(),
                                slot.task->n_tokens(),
                                tail_guard_tokens,
                                effective_last_ckpt_in_batch)) {
                            break;
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;
                    const bool is_done_prompt = slot.prompt.n_tokens() == slot.task->n_tokens();

                    // entire prompt has been processed
                    if (is_done_prompt) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(slot.ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(slot.ctx_tgt), slot.id);

                    const int64_t last_ckpt_n_tokens = slot.prompt.checkpoints.empty()
                            ? -1
                            : slot.prompt.checkpoints.back()->n_tokens;

                    do_checkpoint = server_checkpoint_policy::should_checkpoint_batch_start(
                            do_checkpoint,
                            is_hybrid_or_recurrent && n_tokens_cur > 0,
                            params_base.n_ctx_checkpoints,
                            params_base.checkpoint_min_step,
                            has_mtmd,
                            is_done_prompt,
                            is_user_start,
                            is_last_user_message,
                            near_prompt_end,
                            pos_min,
                            n_tokens_start,
                            last_ckpt_n_tokens);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // the KV cache is full: pause the request that the scheduler picks so that the others can go on
    // the batch entries from `off` on are not decoded yet, the ones of the paused request are dropped
    // returns false when no request can be paused to make room
    bool preempt_slot(int32_t off) {
        GGML_ASSERT(off >= 0 && off < batch.size());

        // tokens of each slot in the batch that are not decoded yet
        std::vector<int32_t> n_undecoded;
        for (const auto & slot : slots) {
            n_undecoded.push_back((int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.end(), [&](const auto & t) { return t.id_slot == slot.id; }));
        }

        const int id_victim = slot_sched.select_preempt_victim(get_slot_infos(), batch.tokens[off].id_slot, n_undecoded);
        if (id_victim < 0) {
            return false;
        }

        server_slot * victim = get_slot_by_id(id_victim);

        // the entries of the victim that are not decoded yet and sit before batch index i
        const auto n_removed_before = [&](int32_t i) {
            return (int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.begin() + std::max(i, off),
                    [&](const auto & t) { return t.id_slot == victim->id; });
        };

        // fix the batch index of the other slots, then drop the entries of the victim
        victim->i_batch = -1;

        for (auto & slot : slots) {
            if (kloop_v3_auto_active && slot.ctx_tgt != ctx_tgt) {
                continue;
            }
            if (slot.i_batch >= 0) {
                slot.i_batch -= n_removed_before(slot.i_batch);
            }
            for (auto & i : slot.spec_i_batch) {
                i -= n_removed_before(i);
            }
        }

        const int32_t n_removed = n_removed_before(batch.size());
        batch.remove_slot(victim->id, off);

        GGML_ASSERT(victim->prompt.n_tokens() >= n_removed);
        victim->prompt.tokens.keep_first(victim->prompt.n_tokens() - n_removed);

        // the drafts were in the entries removed above, they are made again after resuming
        if (victim->can_speculate()) {
            victim->spec_draft.clear();
            victim->spec_draft_q.clear();
            victim->spec_i_batch.clear();
            victim->spec_ckpt.clear();
            victim->spec_is_replay = false;
        }

        if (victim->state != SLOT_STATE_PREEMPTED || !victim->preempt) {
            server_slot::preempt_snapshot snap;
            snap.tokens      = victim->prompt.tokens.has_mtmd
                ? victim->prompt.tokens.get_text_tokens()
                : victim->prompt.tokens.get_tokens();
            snap.checkpoints = std::move(victim->prompt.checkpoints);
            snap.state       = victim->state == SLOT_STATE_GENERATING ? SLOT_STATE_GENERATING : SLOT_STATE_PROCESSING_PROMPT;
            snap.epoch       = get_slot_release_epoch(victim->kloop_plan_index);
            victim->preempt  = std::move(snap);
        } else {
            victim->preempt->epoch = get_slot_release_epoch(victim->kloop_plan_index);
        }

        metrics.n_kv_preempted++;
        // n_kv_preempted_tokens counts only decoded KV tokens cleared (undecoded tokens were removed above)
        metrics.n_kv_preempted_tokens += victim->prompt.n_tokens();

        // cells shared with another slot (see copy_prefix_to) stay with it, only the cells of this request are freed
        // prompt_clear() ends the sharing, the recompute fills cells of its own
        victim->prompt_clear();
        victim->state = SLOT_STATE_PREEMPTED;

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.yield_to_queue([&]() {
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });

        if (ret != 0) {
            // a failing batch is retried in halves, so with a single token the one at `off` is the one that cannot
            // get a cell and no smaller batch can fit: make room by pausing a request.
            // A smaller batch splits the drafts of a slot, which is not supported, so with speculative decoding
            // a request is paused at the first failure
            // TODO: should a request be paused before n_batch is halved down to 1?
            if (ret == 1 && params_base.kv_unified_preempt && params_base.kv_unified && (n_batch == 1 || spec)) {
                // idle slots keep their cells until the next task, free them before pausing a running request
                if (try_clear_idle_slots() || preempt_slot(off)) {
                    return false; // retry, cells were freed
                }
            }

            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec && !can_skip_speculative_batch(batch.view, n_batch)) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view);
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            if (kloop_v3_auto_active && slot.ctx_tgt != ctx_tgt) {
                return;
            }
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    if (!slot.prompt.tokens.has_mtmd) {
                        slot.spec_prompt_text_only = true;
                        common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_tokens());
                    } else {
                        const llama_tokens prompt_text = slot.prompt.tokens.get_text_tokens();
                        slot.spec_prompt_text_only = false;
                        common_speculative_begin(spec.get(), slot.id, prompt_text);
                    }
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            if (sandrune_kv_head_alloc_active && slot.stats.n_gen == 0 && slot.sandrune_prefill_entropy_nats < 0.0) {
                slot.sandrune_prefill_entropy_nats = sandrune_compute_logit_entropy_nats(slot.ctx_tgt, tok_idx);
            }

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            {
                common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                if (!synth_probs.empty() && !slot.constrained_sampling()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }

                GGML_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        if (kloop_v3_auto_active) {
            for (auto & tc : kloop_tier_ctxs) {
                llama_synchronize(tc.get());
            }
        } else {
            llama_synchronize(ctx_tgt);
        }
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    char arch_buf[64] = {};
    std::string oecp_arch = "unknown";
    if (llama_model_meta_val_str(impl->model_tgt, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
        oecp_arch = arch_buf;
    }
    const bool oecp_is_rec_or_hyb = llama_model_is_recurrent(impl->model_tgt) || llama_model_is_hybrid(impl->model_tgt);
    std::string oecp_topology = "dense_kv";
    if (oecp_arch == "deepseek2" || oecp_arch == "deepseek3" || oecp_arch == "deepseek4") {
        oecp_topology = "mla_latent";
    } else if (oecp_arch == "mamba") {
        oecp_topology = "ssm_mamba";
    } else if (oecp_arch == "qwen3next" || oecp_arch == "qwen3_5" || oecp_arch == "qwen3_5moe" ||
               oecp_arch == "qwen3_8" || oecp_arch == "qwen4exp" || oecp_arch == "qwen4" ||
               oecp_arch == "kimi_linear" || oecp_arch == "lfm2" || oecp_arch == "lfm2moe" ||
               oecp_arch == "falcon_h1" || llama_model_is_hybrid(impl->model_tgt)) {
        oecp_topology = "hybrid_gdn";
    } else if (llama_model_is_recurrent(impl->model_tgt)) {
        oecp_topology = "ssm_mamba";
    }

    std::vector<std::string> oecp_spec_mechs;
    std::vector<std::string> oecp_draft_srcs;
    auto push_unique = [](std::vector<std::string> & dst, const std::string & val) {
        if (!val.empty() && std::find(dst.begin(), dst.end(), val) == dst.end()) {
            dst.push_back(val);
        }
    };
    for (enum common_speculative_type st : impl->params_base.speculative.types) {
        if (st == COMMON_SPECULATIVE_TYPE_NONE) {
            continue;
        }
        push_unique(oecp_spec_mechs, common_speculative_type_to_str(st));
        if (st == COMMON_SPECULATIVE_TYPE_DRAFT_MTP) {
            push_unique(oecp_draft_srcs, "mtp");
        } else if (st == COMMON_SPECULATIVE_TYPE_DRAFT_LOOP) {
            push_unique(oecp_draft_srcs, "loop_draft");
        } else if (st == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                   st == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                   st == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   st == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) {
            push_unique(oecp_draft_srcs, "dflash");
        } else if (st == COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE ||
                   st == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3) {
            push_unique(oecp_draft_srcs, "model");
        } else {
            push_unique(oecp_draft_srcs, "self_ngram");
        }
    }
    if (impl->params_base.speculative.has_dft()) {
        push_unique(oecp_draft_srcs, "model");
    }

    std::string oecp_kv_dtype = ggml_type_name(impl->params_base.cache_type_k);
    if (impl->params_base.cache_type_v != impl->params_base.cache_type_k) {
        oecp_kv_dtype += std::string("/") + ggml_type_name(impl->params_base.cache_type_v);
    }

    std::string oecp_accel_kind = "server";
    std::string oecp_dev_name   = "sandrune";
    {
        ggml_backend_dev_t chosen_dev = nullptr;
        const int32_t n_model_devs = llama_model_n_devices(impl->model_tgt);
        for (int32_t di = 0; di < n_model_devs; ++di) {
            ggml_backend_dev_t dev = llama_model_get_device(impl->model_tgt, di);
            if (!dev) {
                continue;
            }
            if (!chosen_dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                chosen_dev = dev;
                if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    break;
                }
            }
        }
        if (chosen_dev) {
            const char * dname = ggml_backend_dev_name(chosen_dev);
            if (dname && dname[0] != '\0') {
                oecp_dev_name = dname;
            }
            switch (ggml_backend_dev_type(chosen_dev)) {
                case GGML_BACKEND_DEVICE_TYPE_GPU:   oecp_accel_kind = "gpu";   break;
                case GGML_BACKEND_DEVICE_TYPE_IGPU:  oecp_accel_kind = "igpu";  break;
                case GGML_BACKEND_DEVICE_TYPE_ACCEL: oecp_accel_kind = "accel"; break;
                case GGML_BACKEND_DEVICE_TYPE_CPU:   oecp_accel_kind = "cpu";   break;
                default:                             oecp_accel_kind = "server"; break;
            }
        }
    }

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* total_slots             */ static_cast<int>(impl->slots.size()),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,

        /* oecp_arch               */ std::move(oecp_arch),
        /* oecp_topology_kind      */ std::move(oecp_topology),
        /* oecp_vocab_fingerprint  */ impl->oecp_tokenizer.hex,
        /* oecp_eos_ids            */ impl->oecp_tokenizer.eos,
        /* oecp_probe_ids          */ impl->oecp_tokenizer.probe,
        /* oecp_kv_dtype           */ std::move(oecp_kv_dtype),
        /* oecp_ls_split_support   */ llama_ls_arch_split_support(impl->ctx_tgt),
        /* oecp_is_recurrent_or_hyb*/ oecp_is_rec_or_hyb,
        /* oecp_native_speculation */ !oecp_spec_mechs.empty(),
        /* oecp_spec_mechanisms    */ std::move(oecp_spec_mechs),
        /* oecp_draft_sources      */ std::move(oecp_draft_srcs),
        /* oecp_accelerator_kind   */ std::move(oecp_accel_kind),
        /* oecp_device_name        */ std::move(oecp_dev_name),
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    oecp_requests_total.fetch_add(1, std::memory_order_relaxed);
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    // SV-10: opt-in deterministic result cache, native non-stream completions
    // only (no OAI wrappers, no files/media, no chat-template session). The
    // policy gate in sv10_prepare_result_cache guarantees the request is
    // greedy; sampled requests never touch the cache.
    std::string sv10_key;
    bool sv10_store_pending = false;
    if (result_cache.is_enabled() &&
        type == SERVER_TASK_TYPE_COMPLETION &&
        res_type == TASK_RESPONSE_TYPE_NONE &&
        files.empty() &&
        !chat_session.has_template()) {
        sv10_store_pending = sv10_prepare_result_cache(data, sv10_key);
        if (!sv10_key.empty()) {
            std::string sv10_payload;
            if (result_cache.lookup(sv10_key, sv10_payload)) {
                json sv10_cached = nullptr;
                try {
                    sv10_cached = json::parse(sv10_payload);
                } catch (const std::exception & e) {
                    SRV_WRN("SV-10 result cache: dropping corrupt entry: %s\n", e.what());
                }
                if (!sv10_cached.is_null()) {
                    SRV_INF("SV-10 result cache hit (%zu bytes served)\n", sv10_payload.size());
                    res->ok(sv10_cached);
                    return res;
                }
            }
        }
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (chat_session.has_template()) {
            // OAI compatible chat path, template and user input parts tokenize separately
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, chat_session, files, ctx_server.init_opt));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        // SV-07: coalesce multi-prompt batches sharing a common token prefix so the
        // shared prefix prefills once on the parent slot and clones via seq_cp to children.
        const char * sv07_prokv = std::getenv("SANDRUNE_PRO_KV");
        const bool sv07_prokv_on = (sv07_prokv != nullptr && sv07_prokv[0] != '\0' && !(sv07_prokv[0] == '0' && sv07_prokv[1] == '\0'));
        if (tasks.size() > 1 &&
            params.n_parallel > 1 &&
            files.empty() &&
            !sv07_prokv_on &&
            !sandrune::sv07::is_disabled_by_env()) {
            std::vector<std::vector<int32_t>> prompt_vecs;
            std::vector<bool> eligible;
            prompt_vecs.reserve(tasks.size());
            eligible.reserve(tasks.size());
            for (const auto & t : tasks) {
                const bool ok = !t.tokens.has_mtmd &&
                                t.params.cache_prompt &&
                                !t.is_stateless() &&
                                t.params.n_cmpl == 1 &&
                                t.id_slot < 0 &&
                                t.child_tasks.empty() &&
                                t.tokens.size() > sandrune::sv07::kDefaultMinSharedTokens;
                eligible.push_back(ok);
                if (ok) {
                    prompt_vecs.push_back(t.tokens.get_tokens());
                } else {
                    prompt_vecs.emplace_back();
                }
            }
            const auto sv07_plan = sandrune::sv07::plan_shared_prefix_groups(
                    prompt_vecs,
                    eligible,
                    static_cast<size_t>(params.n_parallel),
                    sandrune::sv07::kDefaultMinSharedTokens);
            if (sv07_plan.coalesced_groups > 0) {
                std::vector<server_task> grouped;
                grouped.reserve(sv07_plan.groups.size());
                for (const auto & grp : sv07_plan.groups) {
                    server_task parent = std::move(tasks[grp.parent_idx]);
                    if (!grp.child_indices.empty()) {
                        parent.n_tokens_shared = static_cast<int32_t>(grp.shared_tokens);
                        for (size_t cid : grp.child_indices) {
                            tasks[cid].id_parent = parent.id;
                            parent.child_tasks.push_back(std::move(tasks[cid]));
                        }
                    }
                    grouped.push_back(std::move(parent));
                }
                tasks = std::move(grouped);
                ctx_server.sandrune_record_sv07(
                        sv07_plan.coalesced_groups,
                        sv07_plan.total_children,
                        sv07_plan.saved_prefill_tokens);
                SRV_INF("SV-07 coalesced %zu group(s), %zu child(ren), saved %zu prefill token(s)\n",
                        sv07_plan.coalesced_groups, sv07_plan.total_children, sv07_plan.saved_prefill_tokens);
            }
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
                // SV-10: cache the completed deterministic response (exactly
                // one input and one completion reached this branch)
                if (sv10_store_pending) {
                    const std::string sv10_payload = arr[0].dump();
                    if (result_cache.store(sv10_key, sv10_payload)) {
                        SRV_INF("SV-10 result cache store (%zu bytes)\n", sv10_payload.size());
                    }
                }
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

// SV-10: opt-in deterministic result cache configuration.
// OFF unless SANDRUNE_RESULT_CACHE=1. Invalid sizes fail closed (cache
// disabled with a loud log) instead of blocking server startup.
void server_routes::init_result_cache() {
    bool enabled_raw = false;
    std::string err;
    if (!sandrune_parse_strict_bool01_env("SANDRUNE_RESULT_CACHE", enabled_raw, err)) {
        SRV_ERR("%s\n", err.c_str());
        result_cache.set_enabled(false);
        return;
    }
    if (!enabled_raw) {
        result_cache.set_enabled(false);
        return;
    }

    if (!params.lora_adapters.empty()) {
        // The key carries the model identity, not adapter scales, and
        // POST /lora-adapters can change those at runtime. Fail closed.
        SRV_WRN("SV-10 result cache disabled: %zu LoRA adapter(s) loaded; adapter scales can change at runtime\n",
                params.lora_adapters.size());
        result_cache.set_enabled(false);
        return;
    }

    sv10_result_cache::config cfg;
    size_t entries = 0;
    size_t mib = 0;
    size_t value_kib = 0;
    const bool ok_entries    = sandrune_parse_svr10_size_env("SANDRUNE_RESULT_CACHE_MAX_ENTRIES", 256, 100000, entries, err);
    const bool ok_mib        = ok_entries && sandrune_parse_svr10_size_env("SANDRUNE_RESULT_CACHE_MAX_MIB", 64, 65536, mib, err);
    const bool ok_value_kib  = ok_mib && sandrune_parse_svr10_size_env("SANDRUNE_RESULT_CACHE_MAX_VALUE_KIB", 2048, 65536, value_kib, err);
    if (!ok_value_kib) {
        SRV_ERR("%s (SV-10 result cache disabled)\n", err.c_str());
        result_cache.set_enabled(false);
        return;
    }

    cfg.max_entries     = entries;
    cfg.max_bytes       = mib * 1024ull * 1024ull;
    cfg.max_value_bytes = value_kib * 1024ull;
    result_cache.apply_config(cfg);
    result_cache.set_enabled(true);
    SRV_INF("SV-10 result cache enabled: max_entries=%zu max_bytes=%zu max_value_bytes=%zu\n",
            cfg.max_entries, cfg.max_bytes, cfg.max_value_bytes);
}

// SV-10: resolves the effective generation policy for a native completion
// request (request override, else server default; the same resolution order
// as server-schema.cpp) and builds the cache key over the model identity and
// the canonical request bytes. Requests whose sampling chain ends in
// dist(seed) (anything non-greedy) are never cached.
bool server_routes::sv10_prepare_result_cache(const json & data, std::string & key_out) {
    key_out.clear();
    if (!meta || json_value(data, "stream", false)) {
        return false;
    }

    // effective sampling values (mirrors the schema defaults and aliases)
    sv10_generation_policy policy;
    policy.temperature       = json_value(data, "temperature", params.sampling.temp);
    policy.dynatemp_range    = json_value(data, "dynatemp_range", params.sampling.dynatemp_range);
    policy.mirostat          = json_value(data, "mirostat", params.sampling.mirostat);
    policy.top_k             = json_value(data, "top_k", params.sampling.top_k);
    policy.backend_sampling  = json_value(data, "backend_sampling", params.sampling.backend_sampling);
    policy.reasoning_control = json_value(data, "reasoning_control", params.sampling.reasoning_control);
    policy.stream            = false;

    if (data.contains("n_probs") && data.at("n_probs").is_number_integer()) {
        policy.n_probs = data.at("n_probs").get<int32_t>();
    } else if (data.contains("logprobs") && data.at("logprobs").is_number_integer()) {
        policy.n_probs = data.at("logprobs").get<int32_t>(); // schema alias
    } else if (data.contains("n_probs") || data.contains("logprobs")) {
        policy.n_probs = 1; // non-integer override: fail closed to sampled
    } else {
        policy.n_probs = params.sampling.n_probs;
    }

    if (data.contains("n_cmpl") && data.at("n_cmpl").is_number_integer()) {
        policy.n_cmpl = data.at("n_cmpl").get<int32_t>();
    } else if (data.contains("n") && data.at("n").is_number_integer()) {
        policy.n_cmpl = data.at("n").get<int32_t>(); // schema alias
    } else if (data.contains("n_cmpl") || data.contains("n")) {
        policy.n_cmpl = 2; // non-integer override: fail closed to sampled
    } else {
        policy.n_cmpl = 1; // task_params default when the request omits n/n_cmpl
    }

    // last sampler of the effective chain (request override or server default)
    const auto hint_of = [](common_sampler_type t) {
        switch (t) {
            case COMMON_SAMPLER_TYPE_TEMPERATURE: return sv10_sampler_hint::temperature;
            case COMMON_SAMPLER_TYPE_TOP_K:       return sv10_sampler_hint::top_k;
            default:                              return sv10_sampler_hint::other;
        }
    };
    if (data.contains("samplers") && !data.at("samplers").is_null()) {
        std::vector<common_sampler_type> types;
        try {
            const auto & samplers = data.at("samplers");
            if (samplers.is_array()) {
                types = common_sampler_types_from_names(samplers.get<std::vector<std::string>>());
            } else if (samplers.is_string()) {
                types = common_sampler_types_from_chars(samplers.get<std::string>());
            }
        } catch (const std::exception &) {
            return false; // malformed override: let the normal path surface it
        }
        if (types.empty()) {
            policy.samplers_last = sv10_sampler_hint::none;
        } else {
            policy.samplers_last = hint_of(types.back());
        }
    } else if (!params.sampling.samplers.empty()) {
        policy.samplers_last = hint_of(params.sampling.samplers.back());
    } else {
        policy.samplers_last = sv10_sampler_hint::none;
    }

    if (!policy.is_deterministic()) {
        return false; // sampled request: never cache, never serve from cache
    }

    // stable model identity (path + size + n_params + ftype)
    std::string model_identity = meta->model_path;
    model_identity += "|size:" + std::to_string(meta->model_size);
    model_identity += "|n_params:" + std::to_string(meta->model_n_params);
    model_identity += "|ftype:" + meta->model_ftype;

    // canonical request bytes: the full request minus fields that cannot
    // affect output (denylist direction: a forgotten field causes extra
    // misses, never a wrong hit)
    json canonical = data;
    for (const char * field : { "stream", "id_slot", "cache_prompt", "return_progress", "timings_per_token" }) {
        canonical.erase(field);
    }
    const std::string canonical_bytes = canonical.dump();

    const sv10_request_fingerprint fingerprint{ model_identity, canonical_bytes };
    if (!fingerprint.is_valid()) {
        return false;
    }
    key_out = sv10_compute_result_key(fingerprint);
    return true;
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_result_cache();
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
        return true;
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    json info = {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"engine", sandrune_engine_info()},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
    if (meta.oecp_native_speculation) {
        info["capabilities"] = {
            {"native_speculation", true},
            {"spec_mechanisms",    meta.oecp_spec_mechanisms},
            {"draft_sources",      meta.oecp_draft_sources},
        };
    }
    return info;
}

static json get_res_oecp_capabilities(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep
    json tokenizer = {
        {"probe_version", 1},
        {"vocab_size",    meta.model_vocab_n_tokens},
        {"eos_token_ids", meta.oecp_eos_ids},
        {"probe_token_ids", meta.oecp_probe_ids},
    };
    if (!meta.oecp_vocab_fingerprint.empty()) {
        tokenizer["vocab_fingerprint"] = meta.oecp_vocab_fingerprint;
    } else {
        tokenizer["vocab_fingerprint"] = nullptr;
    }

    json sublayer_parts = json::array();
    if (meta.oecp_ls_split_support == 3) {
        sublayer_parts.push_back("attn");
        sublayer_parts.push_back("ffn");
    }

    return json {
        {"oecp_version", "1.0"},
        {"engine", sandrune_engine_info()},
        {"supported_levels", json::array({0})},
        {"transports", {
            {"http",       {{"base_url", ""}}},
            {"uds_bin",    {{"supported", false}, {"version", 1}, {"max_payload_bytes", OECP_UDS_MAX_PAYLOAD}, {"mode", "0600"}}},
            {"shm_spsc",   {{"supported", false}, {"version", 0}}},
            {"bulk_state", json::array()},
        }},
        {"hardware", {
            {"accelerator_kind", meta.oecp_accelerator_kind.empty() ? "server" : meta.oecp_accelerator_kind},
            {"device_name",      meta.oecp_device_name.empty() ? "sandrune" : meta.oecp_device_name},
        }},
        {"models", json::array({
            {
                {"model_id",     meta.model_name},
                {"architecture", meta.oecp_arch},
                {"tokenizer",    std::move(tokenizer)},
                {"state_topology", {
                    {"kind",             meta.oecp_topology_kind},
                    {"kv_layers",        json::array()},
                    {"recurrent_layers", json::array()},
                    {"mla_layers",       json::array()},
                    {"kv_dtype",         meta.oecp_kv_dtype},
                    {"rope_style",       "undeclared"},
                    {"rope_theta",       nullptr},
                    {"dim_order",        "undeclared"},
                    {"hadamard_k",       0},
                    {"hadamard_v",       0},
                }},
                {"exactness", {
                    {"reference_mode",                 true},
                    {"greedy_batched_exact_max_width", 1},
                    {"rollback_exact",                 !meta.oecp_is_recurrent_or_hybrid},
                    {"rollback_strategy",              meta.oecp_is_recurrent_or_hybrid ? "checkpoint_replay" : "native_truncate"},
                    {"rollback_max_depth",             meta.slot_n_ctx},
                    {"kv_import_exact",                false},
                    {"concurrency_exact",              false},
                    {"calibration",                    "server_l0_metadata"},
                }},
                {"features", {
                    {"prefill",                  "supported"},
                    {"verify_batch",             "absent"},
                    {"verify_sampled",           "absent"},
                    {"verify_prefix_early_stop", "absent"},
                    {"commit_rewind",            "absent"},
                    {"checkpoint",               "absent"},
                    {"draft",                    meta.oecp_native_speculation ? "managed_only" : "absent"},
                    {"managed_round",            "absent"},
                    {"native_drafters",          meta.oecp_spec_mechanisms},
                    {"step_metrics_tap",         "absent"},
                    {"state_export",             "absent"},
                    {"state_import",             "absent"},
                    {"prefix_hash_dedup",        "absent"},
                    {"layer_span",               meta.oecp_ls_split_support > 0 ? "c_api" : "absent"},
                    {"sublayer_parts",           std::move(sublayer_parts)},
                    {"tap_layers",               "absent"},
                    {"carrier_layout",           "none"},
                }},
            }
        })},
    };
}

static json get_res_oecp_stats(const server_metrics & m, uint64_t requests_total, bool spec_active) {
    return json {
        {"oecp_version",         "1.0"},
        {"mode",                 "server"},
        {"spec_decode_active",   spec_active},
        {"requests_total",       requests_total},
        {"prefill_tokens_total", m.prompt.count},
        {"decode_tokens_total",  m.predict.count},
        {"spec", {
            {"rounds",           m.n_draft_verif_steps},
            {"offered",          m.n_draft_tokens},
            {"accepted",         m.n_draft_accepted},
            {"verify_rows",      m.n_draft_verif_steps},
            {"draft_us_total",   0},
            {"verify_us_total",  0},
            {"commit_us_total",  0},
        }},
        {"cache", {
            {"prefix_hits",          0},
            {"prefix_tokens_reused", m.n_prompt_cached},
            {"state_exports",        0},
            {"state_imports",        0},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"engine", sandrune_engine_info()},
        {"models", json::array({
            {
                {"engine", sandrune_engine_info()},
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "engine",                      sandrune_engine_info() },
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 meta.total_slots > 0 ? meta.total_slots : params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
        { "ui_agent",                    params.ui_agent },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        json body = {{"status", "ok"}};
        if (meta && meta->oecp_native_speculation) {
            body["native_speculation"] = true;
            body["spec_mechanisms"] = meta->oecp_spec_mechanisms;
            body["draft_sources"] = meta->oecp_draft_sources;
        }
        res->ok(std::move(body));
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    // SV-10: hit / miss / byte metrics for the opt-in result cache. Reads the
    // thread-safe component directly (no task round-trip) so it works during
    // sleep and stays cheap even when the queue is busy.
    this->get_result_cache_stats = [this](const server_http_req & req) {
        auto res = create_response(true);
        res->ok(json::parse(result_cache.stats_json()));
        return res;
    };

    this->get_oecp_capabilities = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep and router mode
        if (!meta) {
            res->ok(json {
                {"oecp_version", "1.0"},
                {"engine", sandrune_engine_info()},
                {"supported_levels", json::array({0})},
                {"transports", {
                    {"http",       {{"base_url", ""}}},
                    {"uds_bin",    {{"supported", false}, {"version", 1}, {"max_payload_bytes", OECP_UDS_MAX_PAYLOAD}, {"mode", "0600"}}},
                    {"shm_spsc",   {{"supported", false}, {"version", 0}}},
                    {"bulk_state", json::array()},
                }},
                {"hardware", {
                    {"accelerator_kind", "server"},
                    {"device_name",      "sandrune"},
                }},
                {"models", json::array()},
            });
            return res;
        }
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_oecp_caps);
        } else {
            res->ok(get_res_oecp_capabilities(*meta));
        }
        return res;
    };

    this->get_oecp_stats = [this](const server_http_req & req) {
        auto res = create_response(true);
        const bool spec_active = meta && meta->oecp_native_speculation;
        const uint64_t reqs = oecp_requests_total.load(std::memory_order_relaxed);
        auto use_cached = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(get_res_oecp_stats(cached_metrics, reqs, spec_active));
        };
        if (!meta || queue_tasks.is_sleeping()) {
            use_cached();
            return res;
        }
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            task.metrics_reset_bucket = false;
            res->rd.post_task(std::move(task), true);
        }
        auto result = res->rd.next([&] {
            return req.should_stop() || queue_tasks.is_sleeping();
        });
        if (!result) {
            if (!req.should_stop()) {
                use_cached();
            }
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * res_task = dynamic_cast<server_task_result_metrics *>(result.get());
        GGML_ASSERT(res_task != nullptr);
        res->ok(get_res_oecp_stats(res_task->metrics, reqs, spec_active));
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            json props = get_res_props(*meta, params, false);
            props["sandrune_multipliers"] = ctx_server.get_sandrune_multipliers();
            res->ok(props);
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const size_t set_size = decision.set_size(questions);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || set_size > 0;
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (set_size > 0) {
                for (size_t i = 0; i < questions.size(); i += set_size) {
                    const std::vector<server_decision_question> set(questions.begin() + i, questions.begin() + std::min(questions.size(), i + set_size));
                    server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                    task.id = rd.get_new_id();
                    decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                    tasks.push_back(std::move(task));
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                GGML_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += question.options.size();
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // SV-10: opt-in embedding dedup. Identical text inputs inside one request
    // are computed once and fanned out (exact binary token identities, so the
    // fan-out is numerically identical to the uncached path). Media-bearing
    // inputs skip dedup entirely.
    sv10_dedup_plan sv10_plan;
    bool use_sv10_dedup = false;
    if (result_cache.is_enabled() && tokenized_prompts.size() > 1) {
        std::vector<std::string> sv10_identities;
        sv10_identities.reserve(tokenized_prompts.size());
        use_sv10_dedup = true;
        for (const auto & tokens : tokenized_prompts) {
            if (tokens.n_media() > 0) {
                use_sv10_dedup = false;
                break;
            }
            const auto & raw = tokens.get_tokens();
            sv10_identities.push_back(sv10_sha256_bytes(raw.data(), raw.size() * sizeof(llama_token)));
        }
        if (use_sv10_dedup) {
            sv10_plan = plan_embedding_dedup(sv10_identities);
            if (sv10_plan.compute_slots.size() == tokenized_prompts.size()) {
                use_sv10_dedup = false; // all inputs distinct: nothing to dedup
            }
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        // schedule order: compute slots only under dedup, else every input
        std::vector<size_t> sv10_sched;
        if (use_sv10_dedup) {
            sv10_sched = sv10_plan.compute_slots;
        } else {
            sv10_sched.resize(tokenized_prompts.size());
            for (size_t i = 0; i < sv10_sched.size(); i++) {
                sv10_sched[i] = i;
            }
        }
        for (const size_t i : sv10_sched) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        if (use_sv10_dedup) {
            SRV_INF("SV-10 embedding dedup: %zu inputs -> %zu compute slots\n",
                    tokenized_prompts.size(), sv10_plan.compute_slots.size());
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        // results arrive in posted order: one per compute slot under dedup
        std::vector<json> slot_results;
        slot_results.reserve(all_results.results.size());
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            slot_results.push_back(res->to_json());
        }
        if (use_sv10_dedup) {
            GGML_ASSERT(slot_results.size() == sv10_plan.compute_slots.size());
            for (size_t i = 0; i < tokenized_prompts.size(); i++) {
                responses.push_back(slot_results[sv10_plan.slot_of[i]]);
            }
        } else {
            GGML_ASSERT(slot_results.size() == tokenized_prompts.size());
            responses = std::move(slot_results);
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, ctx_server.init_opt, true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models    = get_res_models(*meta);
        cached_props     = get_res_props(*meta, params, true);
        cached_oecp_caps = get_res_oecp_capabilities(*meta);
        cached_props["sandrune_multipliers"] = ctx_server.get_sandrune_multipliers();
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
