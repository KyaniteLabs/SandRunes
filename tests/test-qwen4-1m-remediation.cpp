// Regression tests for Qwen4-1M audit remediations:
//   - P1-4: Qwen4 full-attention packed QK (with separate V) and packed QKV layouts
//   - P1-5: SANDRUNE_MTP_SHARE_EMBD=1 strict tensor-count accounting via TENSOR_SKIP
//   - P1-6 / P1-9: Exported LLAMA_API memory helpers (distinct attn, window trim headroom)
//   - P2-13: Invalid embedded MTP/DFlash container RAII cleanup and error handling

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "common.h"
#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

struct gguf_builder {
    gguf_context * gctx = nullptr;
    ggml_context * ctx  = nullptr;
    std::vector<std::vector<float>> storage;

    gguf_builder() {
        gctx = gguf_init_empty();
        ggml_init_params p{};
        p.mem_size = 128 * ggml_tensor_overhead() + 65536;
        p.no_alloc = true;
        ctx = ggml_init(p);
    }
    ~gguf_builder() {
        if (gctx) gguf_free(gctx);
        if (ctx)  ggml_free(ctx);
    }

    void add_f32(const char * name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, float val = 0.01f) {
        ggml_tensor * t = nullptr;
        if (ne2 > 1)      t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        else if (ne1 > 1) t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        else              t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        storage.emplace_back((size_t) ggml_nelements(t), val);
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    }

    void add_qwen4_base_kv(uint32_t n_layer, uint32_t n_nextn, uint32_t n_vocab, uint32_t n_embd,
                           uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_ff) {
        gguf_set_val_str(gctx, "general.architecture", "qwen4exp");
        gguf_set_val_str(gctx, "general.name", "qwen4exp-test");
        gguf_set_val_u32(gctx, "qwen4exp.context_length", 512);
        gguf_set_val_u32(gctx, "qwen4exp.embedding_length", n_embd);
        gguf_set_val_u32(gctx, "qwen4exp.block_count", n_layer + n_nextn);
        gguf_set_val_u32(gctx, "qwen4exp.feed_forward_length", n_ff);
        gguf_set_val_u32(gctx, "qwen4exp.attention.head_count", n_head);
        gguf_set_val_u32(gctx, "qwen4exp.attention.head_count_kv", n_head_kv);
        gguf_set_val_u32(gctx, "qwen4exp.attention.key_length", head_dim);
        gguf_set_val_u32(gctx, "qwen4exp.attention.value_length", head_dim);
        gguf_set_val_f32(gctx, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_u32(gctx, "qwen4exp.rope.dimension_count", head_dim);
        int32_t rope_sections[4] = { (int32_t) (head_dim / 4), (int32_t) (head_dim / 4), (int32_t) (head_dim / 2), 0 };
        gguf_set_arr_data(gctx, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
        gguf_set_val_f32(gctx, "qwen4exp.rope.freq_base", 10000.0f);
        gguf_set_val_u32(gctx, "qwen4exp.full_attention_interval", 2);
        gguf_set_val_u32(gctx, "qwen4exp.ssm.conv_kernel", 4);
        gguf_set_val_u32(gctx, "qwen4exp.ssm.inner_size", n_embd);
        gguf_set_val_u32(gctx, "qwen4exp.ssm.state_size", head_dim);
        gguf_set_val_u32(gctx, "qwen4exp.ssm.time_step_rank", n_head);
        gguf_set_val_u32(gctx, "qwen4exp.ssm.group_count", n_head_kv);
        gguf_set_val_u32(gctx, "qwen4exp.hyper_connection.count", 2);
        gguf_set_val_u32(gctx, "qwen4exp.hyper_connection.low_rank", 16);
        gguf_set_val_u32(gctx, "qwen4exp.attention.indexer.head_count", 4);
        gguf_set_val_u32(gctx, "qwen4exp.attention.indexer.key_length", head_dim);
        gguf_set_val_u32(gctx, "qwen4exp.attention.indexer.top_k", 16);
        if (n_nextn > 0) {
            gguf_set_val_u32(gctx, "qwen4exp.nextn_predict_layers", n_nextn);
        }
        std::vector<uint32_t> comp(n_layer + n_nextn, 0);
        for (uint32_t i = 0; i < n_layer + n_nextn; ++i) {
            if (i >= n_layer || ((i + 1) % 2 == 0)) {
                comp[i] = 4;
            }
        }
        gguf_set_arr_data(gctx, "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32, comp.data(), comp.size());

        // Minimal tokenizer metadata
        std::vector<std::string> toks;
        std::vector<const char *> tok_ptrs;
        std::vector<float> scores(n_vocab, 0.0f);
        std::vector<int32_t> ttypes(n_vocab, 1);
        toks.reserve(n_vocab);
        tok_ptrs.reserve(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            toks.push_back("t" + std::to_string(i));
            tok_ptrs.push_back(toks.back().c_str());
        }
        gguf_set_val_str(gctx, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(gctx, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
        gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
    }

    void add_full_attn_block(int il, uint32_t n_embd, uint32_t n_head, uint32_t n_head_kv,
                             uint32_t head_dim, uint32_t n_ff, int qkv_mode) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t hc = 2, hc_dim = hc * n_embd, hc_lr = 16;
        add_f32((p + "hc_attn_norm.weight").c_str(), n_embd, hc, 1, 1.0f);
        add_f32((p + "hc_attn_up.weight").c_str(), hc_lr, hc_dim);
        add_f32((p + "hc_attn_down.weight").c_str(), hc_dim, hc_lr);
        add_f32((p + "hc_attn_inject.weight").c_str(), hc_dim, hc);
        add_f32((p + "hc_ffn_norm.weight").c_str(), n_embd, hc, 1, 1.0f);
        add_f32((p + "hc_ffn_up.weight").c_str(), hc_lr, hc_dim);
        add_f32((p + "hc_ffn_down.weight").c_str(), hc_dim, hc_lr);
        add_f32((p + "hc_ffn_inject.weight").c_str(), hc_dim, hc);

        const uint32_t n_q = head_dim * n_head * 2;
        const uint32_t n_k = head_dim * n_head_kv;
        const uint32_t n_v = head_dim * n_head_kv;
        if (qkv_mode == 0) {
            add_f32((p + "attn_q.weight").c_str(), n_embd, n_q);
            add_f32((p + "attn_k.weight").c_str(), n_embd, n_k);
            add_f32((p + "attn_v.weight").c_str(), n_embd, n_v);
        } else if (qkv_mode == 1) {
            // Packed QK + separate V (mirrors 8704 + 512 layout)
            add_f32((p + "attn_qkv.weight").c_str(), n_embd, n_q + n_k);
            add_f32((p + "attn_v.weight").c_str(),   n_embd, n_v);
        } else {
            // Full packed QKV (mirrors 9216 layout)
            add_f32((p + "attn_qkv.weight").c_str(), n_embd, n_q + n_k + n_v);
        }
        add_f32((p + "attn_output.weight").c_str(), head_dim * n_head, n_embd);
        add_f32((p + "attn_q_norm.weight").c_str(), head_dim, 1, 1, 1.0f);
        add_f32((p + "attn_k_norm.weight").c_str(), head_dim, 1, 1, 1.0f);
        add_f32((p + "indexer.q_proj.weight").c_str(), n_embd, 4 * head_dim);
        add_f32((p + "indexer.k_proj.weight").c_str(), n_embd, head_dim);
        add_f32((p + "indexer.q_norm.weight").c_str(), head_dim, 1, 1, 1.0f);
        add_f32((p + "indexer.k_norm.weight").c_str(), head_dim, 1, 1, 1.0f);
        add_f32((p + "ffn_gate.weight").c_str(), n_embd, n_ff);
        add_f32((p + "ffn_up.weight").c_str(),   n_embd, n_ff);
        add_f32((p + "ffn_down.weight").c_str(), n_ff, n_embd);
    }

    void add_recr_block(int il, uint32_t n_embd, uint32_t n_head, uint32_t n_head_kv,
                        uint32_t head_dim, uint32_t n_ff) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t hc = 2, hc_dim = hc * n_embd, hc_lr = 16;
        add_f32((p + "hc_attn_norm.weight").c_str(), n_embd, hc, 1, 1.0f);
        add_f32((p + "hc_attn_up.weight").c_str(), hc_lr, hc_dim);
        add_f32((p + "hc_attn_down.weight").c_str(), hc_dim, hc_lr);
        add_f32((p + "hc_attn_inject.weight").c_str(), hc_dim, hc);
        add_f32((p + "hc_ffn_norm.weight").c_str(), n_embd, hc, 1, 1.0f);
        add_f32((p + "hc_ffn_up.weight").c_str(), hc_lr, hc_dim);
        add_f32((p + "hc_ffn_down.weight").c_str(), hc_dim, hc_lr);
        add_f32((p + "hc_ffn_inject.weight").c_str(), hc_dim, hc);

        const uint32_t key_dim   = head_dim * n_head_kv;
        const uint32_t value_dim = head_dim * n_head;
        const uint32_t conv_dim  = key_dim * 2 + value_dim;
        add_f32((p + "attn_qkv.weight").c_str(),  n_embd, conv_dim);
        add_f32((p + "attn_gate.weight").c_str(), n_embd, value_dim);
        add_f32((p + "ssm_conv1d.weight").c_str(), 4, conv_dim);
        add_f32((p + "ssm_dt.bias").c_str(),      n_head);
        add_f32((p + "ssm_a").c_str(),            n_head);
        add_f32((p + "ssm_beta.weight").c_str(),  n_embd, n_head);
        add_f32((p + "ssm_alpha.weight").c_str(), n_embd, n_head);
        add_f32((p + "ssm_norm.weight").c_str(),  head_dim, 1, 1, 1.0f);
        add_f32((p + "ssm_out.weight").c_str(),   value_dim, n_embd);

        add_f32((p + "ffn_gate.weight").c_str(), n_embd, n_ff);
        add_f32((p + "ffn_up.weight").c_str(),   n_embd, n_ff);
        add_f32((p + "ffn_down.weight").c_str(), n_ff, n_embd);
    }

    bool write(const fs::path & path) {
        return gguf_write_to_file(gctx, path.string().c_str(), false);
    }
};

// P1-4 + P1-6 + P1-9: Load and decode Qwen4 full-attention with separate Q/K/V, packed QK+V, and packed QKV
static void test_qwen4_qkv_layouts_and_memory_api(const fs::path & dir) {
    const uint32_t n_vocab = 64, n_embd = 64, n_head = 2, n_head_kv = 1, head_dim = 32, n_ff = 128;

    for (int mode = 0; mode < 3; ++mode) {
        fs::path path = dir / ("qwen4_qkv_mode_" + std::to_string(mode) + ".gguf");
        gguf_builder b;
        b.add_qwen4_base_kv(2, 0, n_vocab, n_embd, n_head, n_head_kv, head_dim, n_ff);
        b.add_f32("token_embd.weight", n_embd, n_vocab);
        b.add_f32("output_hc_norm.weight", n_embd, 2, 1, 1.0f);
        b.add_f32("output_hc_down.weight", 2 * n_embd, 16);
        b.add_f32("output_hc_up.weight",   16, 2 * n_embd);
        b.add_f32("output.weight", n_embd, n_vocab);
        b.add_recr_block(0, n_embd, n_head, n_head_kv, head_dim, n_ff);
        b.add_full_attn_block(1, n_embd, n_head, n_head_kv, head_dim, n_ff, mode);
        GGML_ASSERT(b.write(path));

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t cpu_devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
        mp.devices = cpu_devs;
        mp.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(path.string().c_str(), mp);
        GGML_ASSERT(model != nullptr);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx   = 256;
        cp.n_batch = 16;
        cp.offload_kqv = false;
        llama_context * ctx = llama_init_from_model(model, cp);
        GGML_ASSERT(ctx != nullptr);

        llama_token toks[2] = { 1, 2 };
        llama_batch batch = llama_batch_get_one(toks, 2);
        GGML_ASSERT(llama_decode(ctx, batch) == 0);

        if (mode == 0) {
            // Exercise exported LLAMA_API memory helpers (P1-6 / P1-9)
            llama_context * ctx2 = llama_init_from_model(model, cp);
            GGML_ASSERT(ctx2 != nullptr);
            llama_memory_t m1 = llama_get_memory(ctx);
            llama_memory_t m2 = llama_get_memory(ctx2);
            GGML_ASSERT(llama_memory_can_trim_window(m1));
            GGML_ASSERT(!llama_memory_has_distinct_attn(m1, m1));
            GGML_ASSERT(llama_memory_has_distinct_attn(m1, m2));
            llama_pos cut = 0;
            // Zero headroom (stride + n_max >= cap) must return false cleanly without aborting
            GGML_ASSERT(!llama_memory_trim_window(m1, 0, 0, 1, 4096, 4096, 2, &cut));
            // Valid trim with no excess returns true and cut == 0
            GGML_ASSERT(llama_memory_trim_window(m1, 0, 2, 1, 256, 16, 4, &cut));
            GGML_ASSERT(cut == 0);
            llama_free(ctx2);

            // P1-6: 4096 cells / 2048 batch / 4 proposals full-eviction trim must succeed cleanly (seq_pos_min == -1)
            llama_context_params cp_trim = llama_context_default_params();
            cp_trim.n_ctx       = 4096;
            cp_trim.n_batch     = 2048;
            cp_trim.n_ubatch    = 2048;
            cp_trim.offload_kqv = false;
            llama_context * ctx_trim = llama_init_from_model(model, cp_trim);
            GGML_ASSERT(ctx_trim != nullptr);
            llama_memory_t m_trim = llama_get_memory(ctx_trim);
            std::vector<llama_token> batch_toks(2048, 1);
            llama_batch b1 = llama_batch_get_one(batch_toks.data(), 2048);
            GGML_ASSERT(llama_decode(ctx_trim, b1) == 0);
            GGML_ASSERT(llama_memory_seq_pos_max(m_trim, 0) == 2047);

            llama_pos full_cut = 0;
            GGML_ASSERT(llama_memory_trim_window(m_trim, 0, 2048, 2048, 4096, 2048, 4, &full_cut));
            GGML_ASSERT(full_cut == 2048);
            GGML_ASSERT(llama_memory_seq_pos_min(m_trim, 0) == -1);
            GGML_ASSERT(llama_memory_seq_pos_max(m_trim, 0) == -1);
            // Decode second full batch at absolute positions [2048..4095] after full eviction
            llama_batch b2 = llama_batch_init(2048, 0, 1);
            b2.n_tokens = 2048;
            for (int i = 0; i < 2048; ++i) {
                b2.token[i]     = 1;
                b2.pos[i]       = 2048 + i;
                b2.n_seq_id[i]  = 1;
                b2.seq_id[i][0] = 0;
                b2.logits[i]    = (i == 2047) ? 1 : 0;
            }
            GGML_ASSERT(llama_decode(ctx_trim, b2) == 0);
            llama_batch_free(b2);
            GGML_ASSERT(llama_memory_seq_pos_max(m_trim, 0) == 4095);
            // Proposal step fits without extra trim
            llama_pos prop_cut = -1;
            GGML_ASSERT(llama_memory_trim_window(m_trim, 0, 4096, 4, 4096, 2048, 4, &prop_cut));
            GGML_ASSERT(prop_cut == 0);
            llama_free(ctx_trim);
        }

        llama_free(ctx);
        llama_model_free(model);
        fs::remove(path);
    }
    std::printf("[PASS] test_qwen4_qkv_layouts_and_memory_api (modes 0/1/2 + LLAMA_API memory helpers)\n");
}

// P1-5: Standalone MTP draft carrying both token_embd.weight and output.weight with SANDRUNE_MTP_SHARE_EMBD=1
static void test_mtp_share_embd_tensor_count(const fs::path & dir) {
    const uint32_t n_vocab = 64, n_embd = 64, n_head = 2, n_head_kv = 1, head_dim = 32, n_ff = 128;
    fs::path path = dir / "qwen4_mtp_share_embd.gguf";

    gguf_builder b;
    b.add_qwen4_base_kv(2, 1, n_vocab, n_embd, n_head, n_head_kv, head_dim, n_ff);
    // Standalone MTP-only file (no blk.0..1 trunk) WITH both token_embd.weight and output.weight
    b.add_f32("token_embd.weight", n_embd, n_vocab);
    b.add_f32("output.weight",     n_embd, n_vocab);
    b.add_full_attn_block(2, n_embd, n_head, n_head_kv, head_dim, n_ff, 0);
    b.add_f32("blk.2.nextn.eh_proj.weight",      2 * n_embd, n_embd);
    b.add_f32("blk.2.nextn.enorm.weight",        n_embd, 1, 1, 1.0f);
    b.add_f32("blk.2.nextn.hnorm.weight",        2 * n_embd, 1, 1, 1.0f);
    b.add_f32("blk.2.nextn.hc_head_norm.weight", n_embd, 2, 1, 1.0f);
    b.add_f32("blk.2.nextn.hc_head_down.weight", 2 * n_embd, 16);
    b.add_f32("blk.2.nextn.hc_head_up.weight",   16, 2 * n_embd);
    GGML_ASSERT(b.write(path));

    set_env_var("SANDRUNE_MTP_SHARE_EMBD", "1");
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu_devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    mp.devices = cpu_devs;
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    llama_model * model = llama_model_load_from_file(path.string().c_str(), mp);
    set_env_var("SANDRUNE_MTP_SHARE_EMBD", nullptr);

    GGML_ASSERT(model != nullptr);
    llama_model_free(model);
    fs::remove(path);
    std::printf("[PASS] test_mtp_share_embd_tensor_count (SANDRUNE_MTP_SHARE_EMBD=1 + TENSOR_SKIP)\n");
}

// P2-13: Invalid embedded MTP/DFlash containers must fail cleanly without leaking ggml_context
static void test_invalid_embedded_container_cleanup(const fs::path & dir) {
    fs::path path = dir / "invalid_embedded.gguf";
    {
        gguf_builder b;
        gguf_set_val_str(b.gctx, "general.architecture", "qwen4exp");
        uint8_t bad_hdr[4] = { 0, 1, 2, 3 };
        gguf_set_arr_data(b.gctx, "qwen4op.mtp.header", GGUF_TYPE_UINT8, bad_hdr, sizeof(bad_hdr));
        GGML_ASSERT(b.write(path));
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;

    // Missing dflash header
    std::string dflash_path = path.string() + "::dflash";
    GGML_ASSERT(llama_model_load_from_file(dflash_path.c_str(), mp) == nullptr);

    // Invalid mtp header blob
    std::string mtp_path = path.string() + "::mtp";
    GGML_ASSERT(llama_model_load_from_file(mtp_path.c_str(), mp) == nullptr);

    fs::remove(path);
    std::printf("[PASS] test_invalid_embedded_container_cleanup (::mtp and ::dflash RAII cleanup)\n");
}

// P1-6: Mismatched draft architecture (mellum MTP draft paired with qwen4exp target) must NOT shrink draft KV window,
//       while a matching qwen4exp MTP draft DOES accept the compact 4096-cell window.
static void test_compact_mtp_mismatched_draft_arch_rejected(const fs::path & dir) {
    const uint32_t n_vocab = 64, n_embd = 64, n_head = 2, n_head_kv = 1, head_dim = 32, n_ff = 128;
    fs::path tgt_path      = dir / "qwen4_tgt_for_arch_check.gguf";
    fs::path dft_match     = dir / "qwen4_dft_match.gguf";
    fs::path dft_mismatch  = dir / "mellum_dft_mismatch.gguf";

    {
        gguf_builder b;
        b.add_qwen4_base_kv(2, 0, n_vocab, n_embd, n_head, n_head_kv, head_dim, n_ff);
        b.add_f32("token_embd.weight", n_embd, n_vocab);
        b.add_f32("output_hc_norm.weight", n_embd, 2, 1, 1.0f);
        b.add_f32("output_hc_down.weight", 2 * n_embd, 16);
        b.add_f32("output_hc_up.weight",   16, 2 * n_embd);
        b.add_f32("output.weight", n_embd, n_vocab);
        b.add_recr_block(0, n_embd, n_head, n_head_kv, head_dim, n_ff);
        b.add_full_attn_block(1, n_embd, n_head, n_head_kv, head_dim, n_ff, 0);
        GGML_ASSERT(b.write(tgt_path));
    }
    {
        gguf_builder b;
        b.add_qwen4_base_kv(2, 1, n_vocab, n_embd, n_head, n_head_kv, head_dim, n_ff);
        b.add_f32("token_embd.weight", n_embd, n_vocab);
        b.add_f32("output.weight",     n_embd, n_vocab);
        b.add_full_attn_block(2, n_embd, n_head, n_head_kv, head_dim, n_ff, 0);
        b.add_f32("blk.2.nextn.eh_proj.weight",      2 * n_embd, n_embd);
        b.add_f32("blk.2.nextn.enorm.weight",        n_embd, 1, 1, 1.0f);
        b.add_f32("blk.2.nextn.hnorm.weight",        2 * n_embd, 1, 1, 1.0f);
        b.add_f32("blk.2.nextn.hc_head_norm.weight", n_embd, 2, 1, 1.0f);
        b.add_f32("blk.2.nextn.hc_head_down.weight", 2 * n_embd, 16);
        b.add_f32("blk.2.nextn.hc_head_up.weight",   16, 2 * n_embd);
        GGML_ASSERT(b.write(dft_match));
    }
    {
        // Real non-qwen4exp MTP architecture (mellum with 1 trunk + 1 nextn layer)
        const uint32_t n_expert = 2, n_expert_used = 1, n_ff_exp = 32;
        gguf_builder b;
        gguf_set_val_str(b.gctx, "general.architecture", "mellum");
        gguf_set_val_str(b.gctx, "general.name", "mellum-mismatch-draft");
        gguf_set_val_u32(b.gctx, "mellum.context_length", 8192);
        gguf_set_val_u32(b.gctx, "mellum.embedding_length", n_embd);
        gguf_set_val_u32(b.gctx, "mellum.block_count", 2);
        gguf_set_val_u32(b.gctx, "mellum.nextn_predict_layers", 1);
        gguf_set_val_u32(b.gctx, "mellum.feed_forward_length", n_ff);
        gguf_set_val_u32(b.gctx, "mellum.expert_count", n_expert);
        gguf_set_val_u32(b.gctx, "mellum.expert_used_count", n_expert_used);
        gguf_set_val_u32(b.gctx, "mellum.expert_feed_forward_length", n_ff_exp);
        gguf_set_val_u32(b.gctx, "mellum.attention.head_count", n_head);
        gguf_set_val_u32(b.gctx, "mellum.attention.head_count_kv", n_head_kv);
        gguf_set_val_f32(b.gctx, "mellum.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_u32(b.gctx, "mellum.rope.dimension_count", head_dim);
        gguf_set_val_f32(b.gctx, "mellum.rope.freq_base", 10000.0f);
        std::vector<std::string> toks;
        std::vector<const char *> tok_ptrs;
        std::vector<float> scores(n_vocab, 0.0f);
        std::vector<int32_t> ttypes(n_vocab, 1);
        toks.reserve(n_vocab);
        tok_ptrs.reserve(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            toks.push_back("t" + std::to_string(i));
            tok_ptrs.push_back(toks.back().c_str());
        }
        gguf_set_val_str(b.gctx, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(b.gctx, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
        gguf_set_arr_data(b.gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        gguf_set_arr_data(b.gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
        b.add_f32("token_embd.weight", n_embd, n_vocab);
        b.add_f32("output_norm.weight", n_embd, 1, 1, 1.0f);
        b.add_f32("output.weight", n_embd, n_vocab);
        for (int il = 0; il < 2; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            b.add_f32((p + "attn_norm.weight").c_str(),     n_embd, 1, 1, 1.0f);
            b.add_f32((p + "attn_q.weight").c_str(),        n_embd, head_dim * n_head);
            b.add_f32((p + "attn_k.weight").c_str(),        n_embd, head_dim * n_head_kv);
            b.add_f32((p + "attn_v.weight").c_str(),        n_embd, head_dim * n_head_kv);
            b.add_f32((p + "attn_output.weight").c_str(),   head_dim * n_head, n_embd);
            b.add_f32((p + "attn_k_norm.weight").c_str(),   head_dim, 1, 1, 1.0f);
            b.add_f32((p + "attn_q_norm.weight").c_str(),   head_dim, 1, 1, 1.0f);
            b.add_f32((p + "ffn_norm.weight").c_str(),      n_embd, 1, 1, 1.0f);
            b.add_f32((p + "ffn_gate_inp.weight").c_str(),  n_embd, n_expert);
            b.add_f32((p + "ffn_gate_exps.weight").c_str(), n_embd, n_ff_exp, n_expert);
            b.add_f32((p + "ffn_down_exps.weight").c_str(), n_ff_exp, n_embd, n_expert);
            b.add_f32((p + "ffn_up_exps.weight").c_str(),   n_embd, n_ff_exp, n_expert);
        }
        b.add_f32("blk.1.nextn.eh_proj.weight",          2 * n_embd, n_embd);
        b.add_f32("blk.1.nextn.enorm.weight",            n_embd, 1, 1, 1.0f);
        b.add_f32("blk.1.nextn.hnorm.weight",            n_embd, 1, 1, 1.0f);
        b.add_f32("blk.1.nextn.shared_head_norm.weight", n_embd, 1, 1, 1.0f);
        GGML_ASSERT(b.write(dft_mismatch));
    }

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu_devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    mp.devices = cpu_devs;
    mp.n_gpu_layers = 0;
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.string().c_str(), mp);
    GGML_ASSERT(model_tgt != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx       = 8192;
    cp.n_batch     = 512;
    cp.n_ubatch    = 512;
    cp.offload_kqv = false;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cp);
    GGML_ASSERT(ctx_tgt != nullptr);

    common_params params;
    params.n_ctx                 = 8192;
    params.n_batch               = 512;
    params.n_ubatch              = 512;
    params.n_parallel            = 1;
    params.n_gpu_layers          = 0;
    params.no_kv_offload         = true;
    params.devices               = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    params.speculative.types     = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max        = 4;
    params.speculative.draft.n_gpu_layers = 0;
    params.speculative.draft.devices      = params.devices;

    // Negative control: mismatched draft architecture ('mellum' != 'qwen4exp') MUST keep full 8192 window
    params.speculative.draft.mparams.path = dft_mismatch.string();
    set_env_var("SANDRUNE_MTP_CELLS", "4096");
    {
        common_speculative_init_result init_mismatch(params, model_tgt, ctx_tgt);
        GGML_ASSERT(init_mismatch.context() != nullptr);
        GGML_ASSERT(llama_n_ctx(init_mismatch.context()) == 8192);
    }

    // Positive control: matching 'qwen4exp' MTP draft MUST accept compact 4096-cell window
    params.speculative.draft.mparams.path = dft_match.string();
    {
        common_speculative_init_result init_match(params, model_tgt, ctx_tgt);
        GGML_ASSERT(init_match.context() != nullptr);
        GGML_ASSERT(llama_n_ctx(init_match.context()) == 4096);
    }
    set_env_var("SANDRUNE_MTP_CELLS", nullptr);

    llama_free(ctx_tgt);
    llama_model_free(model_tgt);
    fs::remove(tgt_path);
    fs::remove(dft_match);
    fs::remove(dft_mismatch);
    std::printf("[PASS] test_compact_mtp_mismatched_draft_arch_rejected (mellum kept 8192; qwen4exp accepted 4096)\n");
}

int main() {
    llama_backend_init();

    GGML_ASSERT(!llama_memory_has_distinct_attn(nullptr, nullptr));
    GGML_ASSERT(!llama_memory_can_trim_window(nullptr));
    llama_pos cut = -1;
    GGML_ASSERT(!llama_memory_trim_window(nullptr, 0, 0, 1, 4096, 256, 4, &cut));

    fs::path dir = fs::temp_directory_path() / "sandrune_qwen4_1m_remediation_test";
    fs::create_directories(dir);

    test_qwen4_qkv_layouts_and_memory_api(dir);
    test_mtp_share_embd_tensor_count(dir);
    test_invalid_embedded_container_cleanup(dir);
    test_compact_mtp_mismatched_draft_arch_rejected(dir);

    fs::remove_all(dir);
    llama_backend_free();
    std::printf("ALL QWEN4-1M REMEDIATION TESTS PASSED\n");
    return 0;
}
