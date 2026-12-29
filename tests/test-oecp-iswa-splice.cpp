#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

void check_true(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

struct GgufDeleter {
    void operator()(gguf_context * ctx) const {
        if (ctx) {
            gguf_free(ctx);
        }
    }
};

using GgufPtr = std::unique_ptr<gguf_context, GgufDeleter>;

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

constexpr uint32_t k_n_layer          = 3;
constexpr uint32_t k_n_ctx            = 4608;
constexpr uint32_t k_n_batch          = 512;
constexpr uint32_t k_n_embd           = 64;
constexpr uint32_t k_n_head           = 4;
constexpr uint32_t k_n_head_kv_attn   = 2;
constexpr uint32_t k_head_dim         = k_n_embd / k_n_head;
constexpr uint32_t k_n_ff             = 96;
constexpr uint32_t k_n_vocab          = 64;
constexpr uint32_t k_n_swa            = 256;
constexpr uint32_t k_shortconv_lcache = 3;

void add_tensor_spec(gguf_context * ctx, const std::string & name, std::initializer_list<int64_t> dims) {
    ggml_tensor t;
    std::memset(&t, 0, sizeof(t));
    t.type = GGML_TYPE_F32;
    int64_t i = 0;
    for (int64_t d : dims) {
        t.ne[i++] = d;
    }
    for (; i < GGML_MAX_DIMS; ++i) {
        t.ne[i] = 1;
    }
    ggml_set_name(&t, name.c_str());
    gguf_add_tensor(ctx, &t);
}

// Synthetic 3-layer LFM3 GGUF:
//   layer 0: shortconv (recurrent)
//   layer 1: sliding-window attention (n_swa = 256)
//   layer 2: full attention (non-SWA)
GgufPtr build_lfm3_gguf() {
    GgufPtr ctx(gguf_init_empty());
    if (!ctx) {
        return nullptr;
    }

    const uint32_t head_count_kv[k_n_layer] = { 0, k_n_head_kv_attn, k_n_head_kv_attn };
    const uint32_t swa_pattern[k_n_layer]   = { 0, 1, 0 };

    gguf_set_val_str(ctx.get(), "general.architecture", "lfm3");
    gguf_set_val_str(ctx.get(), "general.name", "test-oecp-iswa-splice");
    gguf_set_val_u32(ctx.get(), "lfm3.block_count", k_n_layer);
    gguf_set_val_u32(ctx.get(), "lfm3.context_length", k_n_ctx);
    gguf_set_val_u32(ctx.get(), "lfm3.embedding_length", k_n_embd);
    gguf_set_val_u32(ctx.get(), "lfm3.feed_forward_length", k_n_ff);
    gguf_set_val_u32(ctx.get(), "lfm3.attention.head_count", k_n_head);
    gguf_set_arr_data(ctx.get(), "lfm3.attention.head_count_kv", GGUF_TYPE_UINT32, head_count_kv, k_n_layer);
    gguf_set_arr_data(ctx.get(), "lfm3.attention.sliding_window_pattern", GGUF_TYPE_UINT32, swa_pattern, k_n_layer);
    gguf_set_val_u32(ctx.get(), "lfm3.attention.sliding_window", k_n_swa);
    gguf_set_val_f32(ctx.get(), "lfm3.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(ctx.get(), "lfm3.shortconv.l_cache", k_shortconv_lcache);
    gguf_set_val_f32(ctx.get(), "lfm3.rope.freq_base", 1000000.0f);
    gguf_set_val_f32(ctx.get(), "lfm3.rope.freq_base_swa", 10000.0f);

    std::vector<std::string> tok_strs;
    std::vector<const char *> tok_ptrs;
    std::vector<float> scores(k_n_vocab, 0.0f);
    std::vector<int32_t> tok_types(k_n_vocab, 1);
    tok_strs.reserve(k_n_vocab);
    tok_ptrs.reserve(k_n_vocab);
    for (uint32_t i = 0; i < k_n_vocab; ++i) {
        tok_strs.push_back("t" + std::to_string(i));
        tok_ptrs.push_back(tok_strs.back().c_str());
    }
    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "test");
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 1);

    add_tensor_spec(ctx.get(), "token_embd.weight", { k_n_embd, k_n_vocab });
    add_tensor_spec(ctx.get(), "output_norm.weight", { k_n_embd });
    add_tensor_spec(ctx.get(), "output.weight", { k_n_embd, k_n_vocab });

    for (uint32_t il = 0; il < k_n_layer; ++il) {
        const std::string pfx = "blk." + std::to_string(il);
        add_tensor_spec(ctx.get(), pfx + ".attn_norm.weight", { k_n_embd });
        add_tensor_spec(ctx.get(), pfx + ".ffn_norm.weight", { k_n_embd });
        add_tensor_spec(ctx.get(), pfx + ".ffn_gate.weight", { k_n_embd, k_n_ff });
        add_tensor_spec(ctx.get(), pfx + ".ffn_down.weight", { k_n_ff, k_n_embd });
        add_tensor_spec(ctx.get(), pfx + ".ffn_up.weight", { k_n_embd, k_n_ff });

        if (head_count_kv[il] == 0) {
            add_tensor_spec(ctx.get(), pfx + ".shortconv.conv.weight", { k_shortconv_lcache, k_n_embd });
            add_tensor_spec(ctx.get(), pfx + ".shortconv.in_proj.weight", { k_n_embd, 3 * k_n_embd });
            add_tensor_spec(ctx.get(), pfx + ".shortconv.out_proj.weight", { k_n_embd, k_n_embd });
        } else {
            const int64_t n_q = static_cast<int64_t>(k_n_head) * k_head_dim;
            const int64_t n_kv = static_cast<int64_t>(head_count_kv[il]) * k_head_dim;
            add_tensor_spec(ctx.get(), pfx + ".attn_q_norm.weight", { k_head_dim });
            add_tensor_spec(ctx.get(), pfx + ".attn_k_norm.weight", { k_head_dim });
            add_tensor_spec(ctx.get(), pfx + ".attn_q.weight", { k_n_embd, n_q });
            add_tensor_spec(ctx.get(), pfx + ".attn_k.weight", { k_n_embd, n_kv });
            add_tensor_spec(ctx.get(), pfx + ".attn_v.weight", { k_n_embd, n_kv });
            add_tensor_spec(ctx.get(), pfx + ".attn_output.weight", { n_q, k_n_embd });
            add_tensor_spec(ctx.get(), pfx + ".attn_gate.weight", { k_n_embd, k_n_head });
            if (swa_pattern[il] == 0) {
                add_tensor_spec(ctx.get(), pfx + ".rope_freqs.weight", { k_head_dim / 2 });
            }
        }
    }

    return ctx;
}

void fill_tensor_data(ggml_tensor * t, void * user_data) {
    const uint32_t seed_base = *static_cast<const uint32_t *>(user_data);
    const std::string name(ggml_get_name(t));
    std::mt19937 rng(seed_base ^ static_cast<uint32_t>(std::hash<std::string>{}(name)));
    std::normal_distribution<float> dist(0.0f, 0.08f);
    const int64_t n = ggml_nelements(t);
    std::vector<float> buf(static_cast<size_t>(n));
    const bool is_norm = name.find("_norm.weight") != std::string::npos;
    const bool is_rope_freqs = name.find("rope_freqs.weight") != std::string::npos;
    for (int64_t i = 0; i < n; ++i) {
        float v = dist(rng);
        if (is_norm) {
            v = 1.0f + 0.05f * v;
        } else if (is_rope_freqs) {
            v = 1.0f + 0.01f * v;
        }
        buf[static_cast<size_t>(i)] = v;
    }
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(float));
}

llama_model_ptr make_cpu_model(gguf_context * gguf_ctx, uint32_t seed) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[1] = { nullptr };
    mp.devices = devs;
    mp.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_init_from_user(gguf_ctx, fill_tensor_data, &seed, mp));
}

llama_context_ptr make_ctx(llama_model * model, bool swa_full, uint32_t n_seq_max = 1) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = k_n_ctx;
    cp.n_batch = k_n_batch;
    cp.n_ubatch = k_n_batch;
    cp.n_seq_max = n_seq_max;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.swa_full = swa_full;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

llama_kv_cache * get_swa_cache(llama_context * ctx) {
    auto * mem_hi = dynamic_cast<llama_memory_hybrid_iswa *>(llama_get_memory(ctx));
    if (!mem_hi || !mem_hi->get_mem_attn()) {
        return nullptr;
    }
    return mem_hi->get_mem_attn()->get_swa();
}

uint32_t get_n_kv_stream0(const llama_kv_cache * kv) {
    llama_kv_cache::slot_info sinfo;
    sinfo.strm.push_back(0);
    return kv->get_n_kv(sinfo);
}

bool decode_chunked_seq(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos pos0, llama_seq_id seq_id, bool logits_last) {
    size_t off = 0;
    while (off < tokens.size()) {
        const size_t n = std::min<size_t>(k_n_batch, tokens.size() - off);
        common_batch b(ctx);
        for (size_t i = 0; i < n; ++i) {
            const bool want_logits = logits_last && (off + i + 1 == tokens.size());
            b.add(tokens[off + i], pos0 + static_cast<llama_pos>(off + i), seq_id, want_logits);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            return false;
        }
        off += n;
    }
    return true;
}

bool decode_chunked(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos pos0, bool logits_last) {
    return decode_chunked_seq(ctx, tokens, pos0, 0, logits_last);
}

std::vector<float> capture_logits(llama_context * ctx, int32_t idx) {
    const float * p = llama_get_logits_ith(ctx, idx);
    if (!p) {
        return {};
    }
    return std::vector<float>(p, p + k_n_vocab);
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return std::numeric_limits<float>::infinity();
    }
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    return worst;
}

std::string make_temp_state_path(uint32_t len) {
#ifdef _WIN32
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    const auto p = std::filesystem::temp_directory_path() /
        ("sandrune-test-oecp-iswa-" + std::to_string(pid) + "-" + std::to_string(len) + ".bin");
    return p.string();
}

std::vector<llama_token> make_prompt(uint32_t len) {
    std::vector<llama_token> prompt(len);
    for (uint32_t i = 0; i < len; ++i) {
        prompt[i] = static_cast<llama_token>((i * 13u + 7u) % (k_n_vocab - 2u) + 2u);
    }
    return prompt;
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    // Negative control: comparator must reject non-finite logits.
    {
        const std::vector<float> nan_v = { std::numeric_limits<float>::quiet_NaN(), 0.0f };
        const std::vector<float> ok_v  = { 0.0f, 0.0f };
        check_true(!std::isfinite(max_abs_diff(nan_v, ok_v)), "max_abs_diff fails closed on NaN");
    }

    auto gguf = build_lfm3_gguf();
    check_true(gguf != nullptr, "build synthetic lfm3 gguf");
    auto model = gguf ? make_cpu_model(gguf.get(), 1337u) : llama_model_ptr(nullptr);
    check_true(model != nullptr, "load synthetic lfm3 model");
    if (!model) {
        llama_backend_free();
        std::printf("test-oecp-iswa-splice: %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }

    const uint32_t lengths[] = { 512, 1024, 1536, 1537, 2048, 4096 };
    const llama_token probe_tok = 11;
    size_t full_blob_size_2048 = 0;

    auto ctx_full = make_ctx(model.get(), true);
    check_true(ctx_full != nullptr, "init swa_full=true context");
    if (ctx_full) {
        llama_kv_cache * kv_swa = get_swa_cache(ctx_full.get());
        check_true(kv_swa != nullptr, "locate kv_swa cache (swa_full=true)");

        for (uint32_t len : lengths) {
            const std::string tag = "L=" + std::to_string(len);
            const auto prompt = make_prompt(len);
            const uint32_t expected_n_kv = std::min<uint32_t>(k_n_ctx, GGML_PAD(len + 1u, 256u));

            // 1. Cold prefill + save mem and file state at len.
            llama_memory_clear(llama_get_memory(ctx_full.get()), true);
            check_true(decode_chunked(ctx_full.get(), prompt, 0, false), ("cold prefill " + tag).c_str());
            check_true(kv_swa && kv_swa->seq_pos_min(0) == 0, ("cold pos_min == 0 " + tag).c_str());
            check_true(kv_swa && kv_swa->get_cells(0).used_max_p1() == len, ("cold used_max_p1 == L " + tag).c_str());

            const size_t blob_sz = llama_state_seq_get_size(ctx_full.get(), 0);
            std::vector<uint8_t> mem_blob(blob_sz);
            const size_t got_sz = llama_state_seq_get_data(ctx_full.get(), mem_blob.data(), mem_blob.size(), 0);
            check_true(got_sz == blob_sz && blob_sz > 0, ("mem state save " + tag).c_str());
            if (len == 2048) {
                full_blob_size_2048 = blob_sz;
            }

            TempFileGuard tmp { make_temp_state_path(len) };
            const size_t saved_file = llama_state_seq_save_file(
                    ctx_full.get(), tmp.path.c_str(), 0, prompt.data(), prompt.size());
            check_true(saved_file > 0, ("file state save " + tag).c_str());

            // Advance cold context by 1 probe token.
            check_true(decode_chunked(ctx_full.get(), { probe_tok }, static_cast<llama_pos>(len), true),
                    ("cold probe " + tag).c_str());
            const uint32_t cold_n_kv = kv_swa ? get_n_kv_stream0(kv_swa) : 0;
            check_true(cold_n_kv == expected_n_kv, ("cold n_kv_swa == GGML_PAD(L+1, 256) " + tag).c_str());
            const auto cold_logits = capture_logits(ctx_full.get(), 0);
            check_true(cold_logits.size() == k_n_vocab, ("cold logits valid " + tag).c_str());

            // 2. Mem splice restore + probe token.
            llama_memory_clear(llama_get_memory(ctx_full.get()), true);
            const size_t used_mem = llama_state_seq_set_data(ctx_full.get(), mem_blob.data(), mem_blob.size(), 0);
            check_true(used_mem == mem_blob.size(), ("mem state restore " + tag).c_str());
            check_true(kv_swa && kv_swa->seq_pos_min(0) == 0, ("mem restored pos_min == 0 " + tag).c_str());
            check_true(kv_swa && kv_swa->get_cells(0).used_max_p1() == len, ("mem restored used_max_p1 == L " + tag).c_str());
            check_true(decode_chunked(ctx_full.get(), { probe_tok }, static_cast<llama_pos>(len), true),
                    ("mem probe " + tag).c_str());
            const uint32_t mem_n_kv = kv_swa ? get_n_kv_stream0(kv_swa) : 0;
            check_true(mem_n_kv == expected_n_kv && mem_n_kv == cold_n_kv,
                    ("mem n_kv_swa == GGML_PAD(L+1, 256) " + tag).c_str());
            const auto mem_logits = capture_logits(ctx_full.get(), 0);
            const float d_mem = max_abs_diff(cold_logits, mem_logits);
            check_true(d_mem == 0.0f, ("mem splice max_abs_diff == 0.0f " + tag).c_str());

            // 3. File splice restore + probe token.
            llama_memory_clear(llama_get_memory(ctx_full.get()), true);
            std::vector<llama_token> loaded_tokens(prompt.size() + 16, 0);
            size_t n_loaded = 0;
            const size_t used_file = llama_state_seq_load_file(
                    ctx_full.get(), tmp.path.c_str(), 0, loaded_tokens.data(), loaded_tokens.size(), &n_loaded);
            check_true(used_file > 0 && n_loaded == prompt.size(), ("file state restore " + tag).c_str());
            check_true(kv_swa && kv_swa->seq_pos_min(0) == 0, ("file restored pos_min == 0 " + tag).c_str());
            check_true(kv_swa && kv_swa->get_cells(0).used_max_p1() == len, ("file restored used_max_p1 == L " + tag).c_str());
            check_true(decode_chunked(ctx_full.get(), { probe_tok }, static_cast<llama_pos>(len), true),
                    ("file probe " + tag).c_str());
            const uint32_t file_n_kv = kv_swa ? get_n_kv_stream0(kv_swa) : 0;
            check_true(file_n_kv == expected_n_kv && file_n_kv == cold_n_kv,
                    ("file n_kv_swa == GGML_PAD(L+1, 256) " + tag).c_str());
            const auto file_logits = capture_logits(ctx_full.get(), 0);
            const float d_file = max_abs_diff(cold_logits, file_logits);
            check_true(d_file == 0.0f, ("file splice max_abs_diff == 0.0f " + tag).c_str());

            std::fprintf(stderr, "  [%s] cold_n_kv=%u mem_n_kv=%u file_n_kv=%u d_mem=%.6f d_file=%.6f\n",
                    tag.c_str(), cold_n_kv, mem_n_kv, file_n_kv, d_mem, d_file);
        }

        // 4. Regression: find_slot must not recycle SWA-masked cells under swa_full=true
        //    even after another sequence finishes and resets head_cur back to 0.
        {
            auto ctx_multi = make_ctx(model.get(), true, 2);
            check_true(ctx_multi != nullptr, "init multi-seq swa_full=true context");
            if (ctx_multi) {
                llama_kv_cache * kv_swa_m = get_swa_cache(ctx_multi.get());
                check_true(kv_swa_m != nullptr, "locate kv_swa cache (multi-seq)");
                const auto prompt0 = make_prompt(1537);
                const auto prompt1 = make_prompt(1024);
                check_true(decode_chunked_seq(ctx_multi.get(), prompt0, 0, 0, false), "multi-seq prefill seq0 L=1537");
                check_true(decode_chunked_seq(ctx_multi.get(), prompt1, 0, 1, false), "multi-seq prefill seq1 L=1024");
                // Dropping seq1 leaves head=2561 > used=1537 + 2*64, forcing find_slot to scan from 0.
                check_true(llama_memory_seq_rm(llama_get_memory(ctx_multi.get()), 1, -1, -1),
                        "multi-seq drop seq1");
                const auto cont0 = make_prompt(64);
                check_true(decode_chunked_seq(ctx_multi.get(), cont0, 1537, 0, true), "multi-seq decode 64 on seq0");
                check_true(kv_swa_m && kv_swa_m->seq_pos_min(0) == 0,
                        "swa_full=true find_slot preserves SWA-masked cells [0..255] after head reset");
                check_true(kv_swa_m && kv_swa_m->seq_pos_max(0) == 1600,
                        "swa_full=true find_slot advances seq0 pos_max to 1600");
            }
        }

        // 5. Regression: llama_memory_hybrid_iswa::state_read must roll back mem_attn
        //    if mem_recr::state_read throws on a truncated recurrent payload.
        {
            const auto prompt = make_prompt(512);
            llama_memory_clear(llama_get_memory(ctx_full.get()), true);
            check_true(decode_chunked(ctx_full.get(), prompt, 0, false), "rollback prefill L=512");
            const size_t full_sz = llama_state_seq_get_size(ctx_full.get(), 0);
            std::vector<uint8_t> trunc_blob(full_sz);
            const size_t got_sz = llama_state_seq_get_data(ctx_full.get(), trunc_blob.data(), trunc_blob.size(), 0);
            check_true(got_sz == full_sz && full_sz > 16, "rollback capture full state");
            // Truncate the last 16 bytes (inside mem_recr payload) after mem_attn succeeds.
            trunc_blob.resize(full_sz - 16);
            llama_memory_clear(llama_get_memory(ctx_full.get()), true);
            const size_t used_trunc = llama_state_seq_set_data(ctx_full.get(), trunc_blob.data(), trunc_blob.size(), 0);
            check_true(used_trunc == 0, "truncated hybrid_iswa state fails closed");
            auto * mem_hi = dynamic_cast<llama_memory_hybrid_iswa *>(llama_get_memory(ctx_full.get()));
            check_true(mem_hi && mem_hi->get_mem_attn()->get_base()->seq_pos_max(0) == -1,
                    "rollback clears kv_base on mem_recr restore failure");
            check_true(mem_hi && mem_hi->get_mem_attn()->get_swa()->seq_pos_max(0) == -1,
                    "rollback clears kv_swa on mem_recr restore failure");
        }
    }

    // Negative check: swa_full=false must still prune SWA-masked cells on state_write
    // and round-trip cleanly across the 2 * size_swa ring-wrap boundary (L=1536 -> 1537).
    {
        auto ctx_compact = make_ctx(model.get(), false);
        check_true(ctx_compact != nullptr, "init swa_full=false context");
        if (ctx_compact) {
            llama_kv_cache * kv_swa = get_swa_cache(ctx_compact.get());
            check_true(kv_swa != nullptr, "locate kv_swa cache (swa_full=false)");

            for (uint32_t ring_len : { 1536u, 1537u }) {
                const std::string tag = "compact L=" + std::to_string(ring_len);
                const auto prompt = make_prompt(ring_len);
                llama_memory_clear(llama_get_memory(ctx_compact.get()), true);
                check_true(decode_chunked(ctx_compact.get(), prompt, 0, false), ("prefill " + tag).c_str());

                const size_t csz = llama_state_seq_get_size(ctx_compact.get(), 0);
                std::vector<uint8_t> cblob(csz);
                check_true(llama_state_seq_get_data(ctx_compact.get(), cblob.data(), cblob.size(), 0) == csz && csz > 0,
                        ("mem save " + tag).c_str());

                TempFileGuard tmp { make_temp_state_path(10000u + ring_len) };
                check_true(llama_state_seq_save_file(ctx_compact.get(), tmp.path.c_str(), 0, prompt.data(), prompt.size()) > 0,
                        ("file save " + tag).c_str());

                llama_memory_clear(llama_get_memory(ctx_compact.get()), true);
                check_true(llama_state_seq_set_data(ctx_compact.get(), cblob.data(), cblob.size(), 0) == cblob.size(),
                        ("mem restore " + tag).c_str());
                check_true(decode_chunked(ctx_compact.get(), { probe_tok }, static_cast<llama_pos>(ring_len), true),
                        ("mem probe " + tag).c_str());
                const auto mem_logits = capture_logits(ctx_compact.get(), 0);

                llama_memory_clear(llama_get_memory(ctx_compact.get()), true);
                std::vector<llama_token> loaded(prompt.size() + 16, 0);
                size_t n_loaded = 0;
                check_true(llama_state_seq_load_file(ctx_compact.get(), tmp.path.c_str(), 0, loaded.data(), loaded.size(), &n_loaded) > 0
                        && n_loaded == prompt.size(), ("file restore " + tag).c_str());
                check_true(decode_chunked(ctx_compact.get(), { probe_tok }, static_cast<llama_pos>(ring_len), true),
                        ("file probe " + tag).c_str());
                const auto file_logits = capture_logits(ctx_compact.get(), 0);
                const float d_mem_file = max_abs_diff(mem_logits, file_logits);
                check_true(d_mem_file == 0.0f, ("compact mem vs file exact parity " + tag).c_str());
            }

            const uint32_t len = 2048;
            const auto prompt = make_prompt(len);
            llama_memory_clear(llama_get_memory(ctx_compact.get()), true);
            check_true(decode_chunked(ctx_compact.get(), prompt, 0, false), "compact prefill L=2048");

            const size_t compact_sz = llama_state_seq_get_size(ctx_compact.get(), 0);
            std::vector<uint8_t> compact_blob(compact_sz);
            const size_t got_sz = llama_state_seq_get_data(ctx_compact.get(), compact_blob.data(), compact_blob.size(), 0);
            check_true(got_sz == compact_sz && compact_sz > 0, "compact mem state save");
            check_true(full_blob_size_2048 > 0 && compact_sz < full_blob_size_2048,
                    "swa_full=false state size < swa_full=true state size");

            llama_memory_clear(llama_get_memory(ctx_compact.get()), true);
            const size_t used = llama_state_seq_set_data(ctx_compact.get(), compact_blob.data(), compact_blob.size(), 0);
            check_true(used == compact_blob.size(), "compact mem state restore");
            const llama_pos min_pos = kv_swa ? kv_swa->seq_pos_min(0) : -1;
            const uint32_t used_p1 = kv_swa ? kv_swa->get_cells(0).used_max_p1() : len;
            check_true(min_pos > 0, "swa_full=false prunes SWA-masked prefix cells");
            check_true(used_p1 < len, "swa_full=false compacts cell count below L");
            std::fprintf(stderr, "  [swa_full=false L=2048] blob=%zu (vs full=%zu), min_pos=%d, used_max_p1=%u\n",
                    compact_sz, full_blob_size_2048, static_cast<int>(min_pos), used_p1);
        }
    }

    llama_backend_free();
    std::printf("test-oecp-iswa-splice: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
