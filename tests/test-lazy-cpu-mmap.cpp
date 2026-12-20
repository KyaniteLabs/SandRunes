// Regression tests for CPU-resident lazy tensor mmap under LLAMA_LOAD_MODE_AUTO
// when GPU devices report !props.caps.mmap_support (e.g. Vulkan iGPUs on Apple Silicon).
//
// Verifies:
//   1. Under -lm auto + --lazy-mode auto with a GPU reporting mmap_support == false,
//      ml.use_mmap resolves to false (non-lazy CPU tensors are not mmap'd, GPU never calls
//      buffer_from_host_ptr), while > 4 GiB TENSOR_READ_LAZY CPU tensors remain lazy-mapped
//      (CPU_Mapped, can_prefetch enabled, zero eager page-in / OOM) and return exact rows.
//   2. A GPU reporting mmap_support == false NEVER receives buffer_from_host_ptr calls even
//      if it advertises buffer_from_host_ptr == true, under both -lm auto and -lm mmap.
//   3. Explicit LLAMA_LOAD_MODE_NONE, LLAMA_LOAD_MODE_MMAP, and LLAMA_LOAD_MODE_DIRECT_IO
//      all keep lazy CPU tensors lazy-mapped without calling buffer_from_host_ptr on GPU.
//   4. The memory-fit pass (no_alloc = true, load_mode = LLAMA_LOAD_MODE_NONE) agrees with
//      the real load and maps no files.
//   5. Threshold / explicit lazy modes (AUTO <= 4 GiB, ON, OFF) behave as documented.
//   6. Real Vulkan backend (if available, e.g. Lavapipe / Honeykrisp) loads the split
//      qwen4exp model cleanly under -lm auto + --lazy-mode auto with CPU_Mapped PLE.

#include "testing.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "gguf.h"
#include "llama.h"
#include "llama-model.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#elif !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Mock GPU device (host-RAM backed, reports GGML_BACKEND_DEVICE_TYPE_IGPU and
// configurable mmap_support / buffer_from_host_ptr caps, counting calls).
// -----------------------------------------------------------------------------

struct mock_gpu_state {
    std::string name;
    bool mmap_support         = false;
    bool buffer_from_host_ptr = false;

    std::atomic<int> alloc_buffer_calls{0};
    std::atomic<int> buffer_from_host_ptr_calls{0};
    std::atomic<size_t> total_alloc_bytes{0};
};

struct mock_gpu_buf_ctx {
    void * owned_ptr    = nullptr;
    void * external_ptr = nullptr;

    ~mock_gpu_buf_ctx() {
        if (owned_ptr) {
#if defined(_WIN32)
            _aligned_free(owned_ptr);
#else
            std::free(owned_ptr);
#endif
        }
    }
};

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    delete static_cast<mock_gpu_buf_ctx *>(buffer->context);
}

static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<mock_gpu_buf_ctx *>(buffer->context);
    if (ctx->external_ptr) {
        return ctx->external_ptr;
    }
    return ctx->owned_ptr;
}

static void mock_buf_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    if (size > 0 && tensor->data) {
        std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
    }
}

static void mock_buf_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    if (size > 0 && tensor->data) {
        std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
    }
}

static void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<mock_gpu_buf_ctx *>(buffer->context);
    if (ctx->owned_ptr && buffer->size > 0) {
        std::memset(ctx->owned_ptr, value, buffer->size);
    }
}

static ggml_backend_buffer_i make_mock_buf_iface() {
    ggml_backend_buffer_i iface = {};
    iface.free_buffer = mock_buf_free;
    iface.get_base    = mock_buf_get_base;
    iface.set_tensor  = mock_buf_set_tensor;
    iface.get_tensor  = mock_buf_get_tensor;
    iface.clear       = mock_buf_clear;
    return iface;
}

static const char * mock_buft_get_name(ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<mock_gpu_state *>(buft->context);
    return st->name.c_str();
}

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * st = static_cast<mock_gpu_state *>(buft->context);
    st->alloc_buffer_calls.fetch_add(1);
    st->total_alloc_bytes.fetch_add(size);

    auto * bctx = new mock_gpu_buf_ctx();
    if (size > 0) {
        const size_t align = 64;
#if defined(_WIN32)
        bctx->owned_ptr = _aligned_malloc(size, align);
#else
        if (posix_memalign(&bctx->owned_ptr, align, size) != 0) {
            bctx->owned_ptr = nullptr;
        }
#endif
        if (!bctx->owned_ptr) {
            delete bctx;
            return nullptr;
        }
        std::memset(bctx->owned_ptr, 0, size);
    }
    return ggml_backend_buffer_init(buft, make_mock_buf_iface(), bctx, size);
}

static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 32;
}

static bool mock_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

struct mock_gpu_device {
    mock_gpu_state state;
    ggml_backend_buffer_type buft = {};
    ggml_backend_device dev       = {};

    mock_gpu_device(const char * name, bool mmap_support, bool buffer_from_host_ptr) {
        state.name                 = name;
        state.mmap_support         = mmap_support;
        state.buffer_from_host_ptr = buffer_from_host_ptr;

        buft.iface.get_name      = mock_buft_get_name;
        buft.iface.alloc_buffer  = mock_buft_alloc_buffer;
        buft.iface.get_alignment = mock_buft_get_alignment;
        buft.iface.is_host       = mock_buft_is_host;
        buft.device              = &dev;
        buft.context             = &state;

        dev.iface.get_name = [](ggml_backend_dev_t d) -> const char * {
            return static_cast<mock_gpu_device *>(d->context)->state.name.c_str();
        };
        dev.iface.get_description = [](ggml_backend_dev_t d) -> const char * {
            return static_cast<mock_gpu_device *>(d->context)->state.name.c_str();
        };
        dev.iface.get_memory = [](ggml_backend_dev_t, size_t * free_mem, size_t * total_mem) {
            *free_mem  = 16ULL * 1024 * 1024 * 1024;
            *total_mem = 24ULL * 1024 * 1024 * 1024;
        };
        dev.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_IGPU;
        };
        dev.iface.get_props = [](ggml_backend_dev_t d, ggml_backend_dev_props * props) {
            auto * self = static_cast<mock_gpu_device *>(d->context);
            *props = {};
            props->name        = self->state.name.c_str();
            props->description = self->state.name.c_str();
            props->type        = GGML_BACKEND_DEVICE_TYPE_IGPU;
            self->dev.iface.get_memory(d, &props->memory_free, &props->memory_total);
            props->caps.async                 = false;
            props->caps.host_buffer           = false;
            props->caps.buffer_from_host_ptr  = self->state.buffer_from_host_ptr;
            props->caps.events                = false;
            props->caps.mmap_support          = self->state.mmap_support;
            props->caps.fast_async_host_input = false;
        };
        dev.iface.get_buffer_type = [](ggml_backend_dev_t d) -> ggml_backend_buffer_type_t {
            return &static_cast<mock_gpu_device *>(d->context)->buft;
        };
        dev.iface.buffer_from_host_ptr = [](ggml_backend_dev_t d, void * ptr, size_t size, size_t max_tensor_size) -> ggml_backend_buffer_t {
            GGML_UNUSED(max_tensor_size);
            auto * self = static_cast<mock_gpu_device *>(d->context);
            self->state.buffer_from_host_ptr_calls.fetch_add(1);
            auto * bctx = new mock_gpu_buf_ctx();
            bctx->external_ptr = ptr;
            return ggml_backend_buffer_init(&self->buft, make_mock_buf_iface(), bctx, size);
        };
        dev.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor *) {
            return true;
        };
        dev.iface.supports_buft = [](ggml_backend_dev_t d, ggml_backend_buffer_type_t b) {
            return b == &static_cast<mock_gpu_device *>(d->context)->buft;
        };
        dev.reg     = nullptr;
        dev.context = this;
    }

    void reset_counters() {
        state.alloc_buffer_calls.store(0);
        state.buffer_from_host_ptr_calls.store(0);
        state.total_alloc_bytes.store(0);
    }
};

// -----------------------------------------------------------------------------
// Synthetic split qwen4exp GGUF builder with optional > 4 GiB sparse PLE shard.
// -----------------------------------------------------------------------------

struct temp_dir_guard {
    fs::path path;

    temp_dir_guard() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("test-lazy-cpu-mmap-" + std::to_string(now));
        fs::create_directories(path);
    }

    ~temp_dir_guard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct gguf_meta_builder {
    gguf_context * gctx = nullptr;
    ggml_context * ctx  = nullptr;
    std::vector<std::vector<float>> storage;

    gguf_meta_builder() {
        gctx = gguf_init_empty();
        ggml_init_params p = {};
        p.mem_size = 128 * ggml_tensor_overhead() + 65536;
        p.no_alloc = true;
        ctx = ggml_init(p);
    }

    ~gguf_meta_builder() {
        if (gctx) {
            gguf_free(gctx);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }

    void add_f32(const char * name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, float val = 0.01f) {
        ggml_tensor * t = nullptr;
        if (ne2 > 1) {
            t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        } else if (ne1 > 1) {
            t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        } else {
            t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        }
        ggml_set_name(t, name);
        storage.emplace_back((size_t) ggml_nelements(t), val);
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    }

    void add_f32_meta_only(const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        gguf_add_tensor(gctx, t);
    }

    void add_qwen4_ple_kv(uint32_t n_vocab, uint32_t n_embd, uint32_t n_head, uint32_t n_head_kv,
                          uint32_t head_dim, uint32_t n_ff, uint64_t ple_rows) {
        const uint32_t n_layer = 2;
        gguf_set_val_str(gctx, "general.architecture", "qwen4exp");
        gguf_set_val_str(gctx, "general.name", "qwen4exp-lazy-test");
        gguf_set_val_u32(gctx, "qwen4exp.context_length", 512);
        gguf_set_val_u32(gctx, "qwen4exp.embedding_length", n_embd);
        gguf_set_val_u32(gctx, "qwen4exp.block_count", n_layer);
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

        uint32_t comp[2] = { 0, 4 };
        gguf_set_arr_data(gctx, "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32, comp, 2);

        // PLE / n-gram table config on recurrent layer 0
        uint32_t ple_layers[1] = { 0 };
        uint64_t ple_mults[2]  = { 1315423911ULL, 2654435761ULL };
        uint64_t ple_offs[1]   = { 0 };
        uint64_t ple_vocabs[1] = { ple_rows };
        gguf_set_arr_data(gctx, "qwen4exp.ple.layers",            GGUF_TYPE_UINT32, ple_layers, 1);
        gguf_set_val_u32 (gctx, "qwen4exp.ple.ngram_size",        2);
        gguf_set_val_u32 (gctx, "qwen4exp.ple.heads_per_ngram",   1);
        gguf_set_val_u32 (gctx, "qwen4exp.ple.conv_kernel",       4);
        gguf_set_val_u32 (gctx, "qwen4exp.ple.eos_token_id",      0);
        gguf_set_val_u32 (gctx, "qwen4exp.embedding_length_per_layer_input", n_embd);
        gguf_set_arr_data(gctx, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64, ple_mults,  2);
        gguf_set_arr_data(gctx, "qwen4exp.ple.head_offsets",      GGUF_TYPE_UINT64, ple_offs,   1);
        gguf_set_arr_data(gctx, "qwen4exp.ple.head_vocab_sizes",  GGUF_TYPE_UINT64, ple_vocabs, 1);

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
        gguf_set_val_str (gctx, "tokenizer.ggml.model",      "llama");
        gguf_set_arr_str (gctx, "tokenizer.ggml.tokens",     tok_ptrs.data(), tok_ptrs.size());
        gguf_set_arr_data(gctx, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   ttypes.data(), ttypes.size());
    }

    void add_backbone_tensors(uint32_t n_vocab, uint32_t n_embd, uint32_t n_head, uint32_t n_head_kv,
                              uint32_t head_dim, uint32_t n_ff, bool tied_output = false) {
        const uint32_t hc = 2, hc_dim = hc * n_embd, hc_lr = 16;

        add_f32("token_embd.weight",     n_embd, n_vocab, 1, 0.25f);
        add_f32("output_hc_norm.weight", n_embd, hc,      1, 1.0f);
        add_f32("output_hc_down.weight", hc_dim, hc_lr);
        add_f32("output_hc_up.weight",   hc_lr,  hc_dim);
        if (!tied_output) {
            add_f32("output.weight",     n_embd, n_vocab, 1, 0.5f);
        }

        // Layer 0: recurrent + PLE
        {
            const std::string p = "blk.0.";
            add_f32((p + "hc_attn_norm.weight").c_str(),   n_embd, hc, 1, 1.0f);
            add_f32((p + "hc_attn_up.weight").c_str(),     hc_lr,  hc_dim);
            add_f32((p + "hc_attn_down.weight").c_str(),   hc_dim, hc_lr);
            add_f32((p + "hc_attn_inject.weight").c_str(), hc_dim, hc);
            add_f32((p + "hc_ffn_norm.weight").c_str(),    n_embd, hc, 1, 1.0f);
            add_f32((p + "hc_ffn_up.weight").c_str(),      hc_lr,  hc_dim);
            add_f32((p + "hc_ffn_down.weight").c_str(),    hc_dim, hc_lr);
            add_f32((p + "hc_ffn_inject.weight").c_str(),  hc_dim, hc);

            const uint32_t key_dim   = head_dim * n_head_kv;
            const uint32_t value_dim = head_dim * n_head;
            const uint32_t conv_dim  = key_dim * 2 + value_dim;
            add_f32((p + "attn_qkv.weight").c_str(),   n_embd, conv_dim);
            add_f32((p + "attn_gate.weight").c_str(),  n_embd, value_dim);
            add_f32((p + "ssm_conv1d.weight").c_str(), 4,      conv_dim);
            add_f32((p + "ssm_dt.bias").c_str(),       n_head);
            add_f32((p + "ssm_a").c_str(),             n_head);
            add_f32((p + "ssm_beta.weight").c_str(),   n_embd, n_head);
            add_f32((p + "ssm_alpha.weight").c_str(),  n_embd, n_head);
            add_f32((p + "ssm_norm.weight").c_str(),   head_dim, 1, 1, 1.0f);
            add_f32((p + "ssm_out.weight").c_str(),    value_dim, n_embd);

            // PLE tensors for layer 0
            add_f32((p + "ple_key.weight").c_str(),        n_embd, hc_dim);
            add_f32((p + "ple_value.weight").c_str(),      n_embd, n_embd);
            add_f32((p + "ple_norm_key.weight").c_str(),   n_embd, hc, 1, 1.0f);
            add_f32((p + "ple_norm_query.weight").c_str(), n_embd, hc, 1, 1.0f);
            add_f32((p + "ple_norm_conv.weight").c_str(),  n_embd, hc, 1, 1.0f);
            add_f32((p + "ple_conv1d.weight").c_str(),     4, 1, hc_dim);

            add_f32((p + "ffn_gate.weight").c_str(), n_embd, n_ff);
            add_f32((p + "ffn_up.weight").c_str(),   n_embd, n_ff);
            add_f32((p + "ffn_down.weight").c_str(), n_ff,   n_embd);
        }

        // Layer 1: full attention
        {
            const std::string p = "blk.1.";
            add_f32((p + "hc_attn_norm.weight").c_str(),   n_embd, hc, 1, 1.0f);
            add_f32((p + "hc_attn_up.weight").c_str(),     hc_lr,  hc_dim);
            add_f32((p + "hc_attn_down.weight").c_str(),   hc_dim, hc_lr);
            add_f32((p + "hc_attn_inject.weight").c_str(), hc_dim, hc);
            add_f32((p + "hc_ffn_norm.weight").c_str(),    n_embd, hc, 1, 1.0f);
            add_f32((p + "hc_ffn_up.weight").c_str(),      hc_lr,  hc_dim);
            add_f32((p + "hc_ffn_down.weight").c_str(),    hc_dim, hc_lr);
            add_f32((p + "hc_ffn_inject.weight").c_str(),  hc_dim, hc);

            const uint32_t n_q = head_dim * n_head * 2;
            const uint32_t n_k = head_dim * n_head_kv;
            const uint32_t n_v = head_dim * n_head_kv;
            add_f32((p + "attn_q.weight").c_str(),      n_embd, n_q);
            add_f32((p + "attn_k.weight").c_str(),      n_embd, n_k);
            add_f32((p + "attn_v.weight").c_str(),      n_embd, n_v);
            add_f32((p + "attn_output.weight").c_str(), head_dim * n_head, n_embd);
            add_f32((p + "attn_q_norm.weight").c_str(), head_dim, 1, 1, 1.0f);
            add_f32((p + "attn_k_norm.weight").c_str(), head_dim, 1, 1, 1.0f);
            add_f32((p + "indexer.q_proj.weight").c_str(), n_embd, 4 * head_dim);
            add_f32((p + "indexer.k_proj.weight").c_str(), n_embd, head_dim);
            add_f32((p + "indexer.q_norm.weight").c_str(), head_dim, 1, 1, 1.0f);
            add_f32((p + "indexer.k_norm.weight").c_str(), head_dim, 1, 1, 1.0f);
            add_f32((p + "ffn_gate.weight").c_str(), n_embd, n_ff);
            add_f32((p + "ffn_up.weight").c_str(),   n_embd, n_ff);
            add_f32((p + "ffn_down.weight").c_str(), n_ff,   n_embd);
        }
    }
};

struct split_model_files {
    fs::path split0;
    fs::path split1;
    uint32_t ple_dim   = 64;
    uint64_t ple_rows  = 0;
    float    row0_val  = 3.25f;
    float    last_val  = -7.5f;
};

static bool write_sparse_ple_shard(const fs::path & path, uint32_t ple_dim, uint64_t ple_rows,
                                   float row0_val, float last_val, uint16_t split_no, uint16_t split_count) {
    gguf_meta_builder b;
    gguf_set_val_u16(b.gctx, "split.no",    split_no);
    gguf_set_val_u16(b.gctx, "split.count", split_count);
    b.add_f32_meta_only("per_layer_token_embd.weight", (int64_t) ple_dim, (int64_t) ple_rows);

    if (!gguf_write_to_file(b.gctx, path.string().c_str(), /*only_meta =*/ true)) {
        return false;
    }

    const size_t data_offs = gguf_get_meta_size(b.gctx);
    const size_t row_bytes = (size_t) ple_dim * sizeof(float);
    const uint64_t total_bytes = (uint64_t) ple_rows * row_bytes;
    const uint64_t last_offs = data_offs + (ple_rows - 1) * row_bytes;

    FILE * f = std::fopen(path.string().c_str(), "r+b");
    if (!f) {
        return false;
    }

    std::vector<float> row0(ple_dim, row0_val);
    std::vector<float> row_last(ple_dim, last_val);

#if defined(_WIN32)
    if (_fseeki64(f, (int64_t) data_offs, SEEK_SET) != 0) { std::fclose(f); return false; }
#else
    if (fseeko(f, (off_t) data_offs, SEEK_SET) != 0) { std::fclose(f); return false; }
#endif
    if (std::fwrite(row0.data(), 1, row_bytes, f) != row_bytes) {
        std::fclose(f);
        return false;
    }

    if (ple_rows > 1) {
#if defined(_WIN32)
        if (_fseeki64(f, (int64_t) last_offs, SEEK_SET) != 0) { std::fclose(f); return false; }
#else
        if (fseeko(f, (off_t) last_offs, SEEK_SET) != 0) { std::fclose(f); return false; }
#endif
        if (std::fwrite(row_last.data(), 1, row_bytes, f) != row_bytes) {
            std::fclose(f);
            return false;
        }
    }
    std::fclose(f);

    // Confirm file length matches header + full tensor bytes
    std::error_code ec;
    const uint64_t fsize = fs::file_size(path, ec);
    return !ec && fsize == data_offs + total_bytes;
}

static bool fs_supports_sparse_4gib(const fs::path & dir) {
#if defined(_WIN32)
    GGML_UNUSED(dir);
    return false;
#else
    const fs::path probe = dir / "sparse-probe.bin";
    FILE * f = std::fopen(probe.string().c_str(), "wb");
    if (!f) {
        return false;
    }
    const off_t probe_off = (off_t) (4ULL * 1024 * 1024 * 1024 + 4096);
    uint8_t byte = 0x5A;
    bool ok = (fseeko(f, probe_off, SEEK_SET) == 0 && std::fwrite(&byte, 1, 1, f) == 1);
    std::fclose(f);

    bool is_sparse = false;
    if (ok) {
        struct stat st = {};
        if (stat(probe.string().c_str(), &st) == 0) {
            const uint64_t allocated_bytes = (uint64_t) st.st_blocks * 512ULL;
            is_sparse = allocated_bytes < (64ULL * 1024 * 1024);
        }
    }
    std::error_code ec;
    fs::remove(probe, ec);
    return is_sparse;
#endif
}

static split_model_files create_split_qwen4_model(const fs::path & dir, const std::string & prefix, uint64_t ple_rows, bool tied_output = false) {
    const uint32_t n_vocab = 64, n_embd = 64, n_head = 2, n_head_kv = 1, head_dim = 32, n_ff = 128;

    split_model_files out;
    out.split0   = dir / (prefix + "-00001-of-00002.gguf");
    out.split1   = dir / (prefix + "-00002-of-00002.gguf");
    out.ple_dim  = n_embd;
    out.ple_rows = ple_rows;

    gguf_meta_builder b0;
    b0.add_qwen4_ple_kv(n_vocab, n_embd, n_head, n_head_kv, head_dim, n_ff, ple_rows);
    b0.add_backbone_tensors(n_vocab, n_embd, n_head, n_head_kv, head_dim, n_ff, tied_output);
    const int32_t total_tensors = (int32_t) gguf_get_n_tensors(b0.gctx) + 1;
    gguf_set_val_u16(b0.gctx, "split.no",            0);
    gguf_set_val_u16(b0.gctx, "split.count",         2);
    gguf_set_val_i32(b0.gctx, "split.tensors.count", total_tensors);

    GGML_ASSERT(gguf_write_to_file(b0.gctx, out.split0.string().c_str(), /*only_meta =*/ false));
    GGML_ASSERT(write_sparse_ple_shard(out.split1, n_embd, ple_rows, out.row0_val, out.last_val, 1, 2));

    return out;
}

static void check_ple_sentinels(testing & t, const llama_model * model, const split_model_files & files) {
    const ggml_tensor * ple = model->per_layer_tok_embd;
    t.assert_true("per_layer_tok_embd exists", ple != nullptr && ple->data != nullptr);
    if (!ple || !ple->data) {
        return;
    }

    std::vector<float> row0(files.ple_dim, 0.0f);
    std::vector<float> row_last(files.ple_dim, 0.0f);
    const size_t row_bytes = (size_t) files.ple_dim * sizeof(float);
    ggml_backend_tensor_get(ple, row0.data(), 0, row_bytes);
    ggml_backend_tensor_get(ple, row_last.data(), (files.ple_rows - 1) * row_bytes, row_bytes);

    t.assert_true("row 0 sentinel matches", std::fabs(row0[0] - files.row0_val) < 1e-6f && std::fabs(row0.back() - files.row0_val) < 1e-6f);
    t.assert_true("last row sentinel matches", std::fabs(row_last[0] - files.last_val) < 1e-6f && std::fabs(row_last.back() - files.last_val) < 1e-6f);
}

#if defined(__linux__)
static size_t count_resident_sample_pages(const void * ptr, size_t nbytes) {
    const long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0 || !ptr || nbytes < (size_t) page_sz * 4) {
        return 0;
    }
    const size_t ps = (size_t) page_sz;
    // Sample 64 interior pages spread across the 4 GiB range (skipping first/last page)
    size_t resident = 0;
    const uintptr_t base = (reinterpret_cast<uintptr_t>(ptr) + ps - 1) & ~(ps - 1);
    const uintptr_t end  = (reinterpret_cast<uintptr_t>(ptr) + nbytes) & ~(ps - 1);
    if (end <= base + 2 * ps) {
        return 0;
    }
    const size_t span_pages = (end - base) / ps;
    const size_t n_samples = 64;
    for (size_t i = 1; i <= n_samples; ++i) {
        const size_t pg = (span_pages * i) / (n_samples + 1);
        unsigned char vec = 0;
        if (mincore(reinterpret_cast<void *>(base + pg * ps), ps, &vec) == 0 && (vec & 1u)) {
            resident++;
        }
    }
    return resident;
}
#endif

static void test_auto_lazy_with_no_mmap_gpu(testing & t, const split_model_files & large_files) {
    mock_gpu_device gpu("MockVulkanIGPU", /*mmap_support=*/ false, /*buffer_from_host_ptr=*/ false);
    ggml_backend_dev_t devs[2] = { &gpu.dev, nullptr };

    llama_model_params mp = llama_model_default_params();
    mp.devices          = devs;
    mp.n_gpu_layers     = 99;
    mp.load_mode        = LLAMA_LOAD_MODE_AUTO;
    mp.lazy_mode        = LLAMA_LAZY_MODE_AUTO;
    mp.ple_memory_bytes = 0;

    llama_model * model = llama_model_load_from_file(large_files.split0.string().c_str(), mp);
    t.assert_true("model loads under -lm auto with !mmap_support GPU", model != nullptr);
    if (!model) {
        return;
    }

    const ggml_tensor * ple = model->per_layer_tok_embd;
    const ggml_tensor * emb = model->tok_embd;
    const ggml_tensor * out = model->output;

    t.assert_true("per_layer_tok_embd allocated", ple != nullptr && ple->buffer != nullptr);
    t.assert_true("per_layer_tok_embd is CPU_Mapped (lazy)",
        ple && ple->buffer && std::strcmp(ggml_backend_buffer_name(ple->buffer), "CPU_Mapped") == 0);
    t.assert_true("can_prefetch enabled for lazy per_layer_tok_embd",
        ple && model->can_prefetch.count(ple) == 1);

    // ml.use_mmap must have been resolved to false by -lm auto, so non-lazy CPU tensors are regular CPU (not CPU_Mapped)
    t.assert_true("non-lazy tok_embd uses regular CPU buffer (not CPU_Mapped)",
        emb && emb->buffer && std::strcmp(ggml_backend_buffer_name(emb->buffer), "CPU") == 0);

    // GPU tensors must be placed on MockVulkanIGPU via alloc_buffer, never buffer_from_host_ptr
    t.assert_true("output weight offloaded to MockVulkanIGPU",
        out && out->buffer && std::strcmp(ggml_backend_buffer_name(out->buffer), "MockVulkanIGPU") == 0);
    t.assert_true("MockVulkanIGPU alloc_buffer called", gpu.state.alloc_buffer_calls.load() > 0);
    t.assert_equal("MockVulkanIGPU buffer_from_host_ptr never called", 0, gpu.state.buffer_from_host_ptr_calls.load());

#if defined(__linux__)
    if (ple && ple->data) {
        const size_t resident = count_resident_sample_pages(ple->data, ggml_nbytes(ple));
        t.assert_equal("4 GiB lazy PLE interior pages not faulted in during load", size_t(0), resident);
    }
#endif

    check_ple_sentinels(t, model, large_files);

    llama_model_free(model);
}

static void test_gpu_never_hostptr_when_no_mmap_support(testing & t, const split_model_files & large_files) {
    // Adversarial mock GPU: advertises buffer_from_host_ptr = true, mmap_support = false.
    // Must NEVER receive buffer_from_host_ptr calls under either -lm auto or -lm mmap.
    mock_gpu_device gpu("MockNoMmapHostPtrGPU", /*mmap_support=*/ false, /*buffer_from_host_ptr=*/ true);
    ggml_backend_dev_t devs[2] = { &gpu.dev, nullptr };

    for (llama_load_mode lm : { LLAMA_LOAD_MODE_AUTO, LLAMA_LOAD_MODE_MMAP }) {
        gpu.reset_counters();
        llama_model_params mp = llama_model_default_params();
        mp.devices          = devs;
        mp.n_gpu_layers     = 99;
        mp.load_mode        = lm;
        mp.lazy_mode        = LLAMA_LAZY_MODE_AUTO;
        mp.ple_memory_bytes = 0;

        llama_model * model = llama_model_load_from_file(large_files.split0.string().c_str(), mp);
        t.assert_true("model loads with MockNoMmapHostPtrGPU", model != nullptr);
        if (!model) {
            continue;
        }
        t.assert_equal("GPU buffer_from_host_ptr never called when !mmap_support",
            0, gpu.state.buffer_from_host_ptr_calls.load());
        t.assert_true("GPU alloc_buffer used instead", gpu.state.alloc_buffer_calls.load() > 0);
        t.assert_true("per_layer_tok_embd stays CPU_Mapped",
            model->per_layer_tok_embd && model->per_layer_tok_embd->buffer &&
            std::strcmp(ggml_backend_buffer_name(model->per_layer_tok_embd->buffer), "CPU_Mapped") == 0);

        const char * expected_emb_buf = (lm == LLAMA_LOAD_MODE_MMAP) ? "CPU_Mapped" : "CPU";
        t.assert_true("non-lazy tok_embd matches expected load_mode",
            model->tok_embd && model->tok_embd->buffer &&
            std::strcmp(ggml_backend_buffer_name(model->tok_embd->buffer), expected_emb_buf) == 0);

        check_ple_sentinels(t, model, large_files);
        llama_model_free(model);
    }
}

static void test_explicit_load_modes_keep_lazy_cpu(testing & t, const split_model_files & large_files) {
    mock_gpu_device gpu("MockVulkanIGPU", /*mmap_support=*/ false, /*buffer_from_host_ptr=*/ false);
    ggml_backend_dev_t devs[2] = { &gpu.dev, nullptr };

    for (llama_load_mode lm : { LLAMA_LOAD_MODE_NONE, LLAMA_LOAD_MODE_DIRECT_IO }) {
        gpu.reset_counters();
        llama_model_params mp = llama_model_default_params();
        mp.devices          = devs;
        mp.n_gpu_layers     = 99;
        mp.load_mode        = lm;
        mp.lazy_mode        = LLAMA_LAZY_MODE_AUTO;
        mp.ple_memory_bytes = 0;

        llama_model * model = llama_model_load_from_file(large_files.split0.string().c_str(), mp);
        t.assert_true("model loads under explicit non-mmap load_mode", model != nullptr);
        if (!model) {
            continue;
        }
        t.assert_true("per_layer_tok_embd stays CPU_Mapped under NONE/DIRECT_IO",
            model->per_layer_tok_embd && model->per_layer_tok_embd->buffer &&
            std::strcmp(ggml_backend_buffer_name(model->per_layer_tok_embd->buffer), "CPU_Mapped") == 0);
        t.assert_true("non-lazy tok_embd uses regular CPU buffer",
            model->tok_embd && model->tok_embd->buffer &&
            std::strcmp(ggml_backend_buffer_name(model->tok_embd->buffer), "CPU") == 0);
        t.assert_equal("GPU buffer_from_host_ptr never called", 0, gpu.state.buffer_from_host_ptr_calls.load());
        check_ple_sentinels(t, model, large_files);
        llama_model_free(model);
    }
}

static void test_fit_no_alloc_pass_consistent(testing & t, const split_model_files & large_files) {
    mock_gpu_device gpu("MockVulkanIGPU", /*mmap_support=*/ false, /*buffer_from_host_ptr=*/ false);
    ggml_backend_dev_t devs[2] = { &gpu.dev, nullptr };

    // Mirror common/fit.cpp: no_alloc = true, load_mode = LLAMA_LOAD_MODE_NONE, lazy_mode = AUTO
    llama_model_params mp = llama_model_default_params();
    mp.devices          = devs;
    mp.n_gpu_layers     = 99;
    mp.no_alloc         = true;
    mp.load_mode        = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode        = LLAMA_LAZY_MODE_AUTO;
    mp.ple_memory_bytes = 0;

    llama_model * model = llama_model_load_from_file(large_files.split0.string().c_str(), mp);
    t.assert_true("no_alloc fit pass succeeds", model != nullptr);
    if (!model) {
        return;
    }

    t.assert_true("per_layer_tok_embd uses CPU buffer type in no_alloc fit pass",
        model->per_layer_tok_embd && model->per_layer_tok_embd->buffer &&
        std::strcmp(ggml_backend_buffer_name(model->per_layer_tok_embd->buffer), "CPU") == 0);
    t.assert_equal("no_alloc pass does not call GPU buffer_from_host_ptr",
        0, gpu.state.buffer_from_host_ptr_calls.load());

    llama_model_free(model);
}

static void test_small_ple_modes(testing & t, const split_model_files & small_files) {
    mock_gpu_device gpu("MockVulkanIGPU", /*mmap_support=*/ false, /*buffer_from_host_ptr=*/ false);
    ggml_backend_dev_t devs[2] = { &gpu.dev, nullptr };

    struct mode_case {
        llama_lazy_mode mode;
        bool expect_lazy;
    };
    const mode_case cases[] = {
        { LLAMA_LAZY_MODE_AUTO, false }, // <= 4 GiB must NOT be lazy under AUTO
        { LLAMA_LAZY_MODE_ON,   true  }, // explicit ON forces lazy even <= 4 GiB
        { LLAMA_LAZY_MODE_OFF,  false }, // explicit OFF disables lazy
    };

    for (const auto & tc : cases) {
        gpu.reset_counters();
        llama_model_params mp = llama_model_default_params();
        mp.devices          = devs;
        mp.n_gpu_layers     = 99;
        mp.load_mode        = LLAMA_LOAD_MODE_AUTO;
        mp.lazy_mode        = tc.mode;
        mp.ple_memory_bytes = 0;

        llama_model * model = llama_model_load_from_file(small_files.split0.string().c_str(), mp);
        t.assert_true("small model loads", model != nullptr);
        if (!model) {
            continue;
        }

        const char * expected_buf = tc.expect_lazy ? "CPU_Mapped" : "CPU";
        t.assert_true("small PLE buffer type matches lazy_mode",
            model->per_layer_tok_embd && model->per_layer_tok_embd->buffer &&
            std::strcmp(ggml_backend_buffer_name(model->per_layer_tok_embd->buffer), expected_buf) == 0);
        t.assert_equal("small PLE can_prefetch matches lazy_mode",
            size_t(tc.expect_lazy ? 1 : 0), model->can_prefetch.count(model->per_layer_tok_embd));
        check_ple_sentinels(t, model, small_files);
        llama_model_free(model);
    }
}

static void test_real_vulkan_device_if_available(testing & t, const split_model_files & large_files) {
    ggml_backend_dev_t vk_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(d);
        if (name && std::strncmp(name, "Vulkan", 6) == 0) {
            vk_dev = d;
            break;
        }
    }
    if (!vk_dev) {
        t.skip("no Vulkan device available in this environment");
        return;
    }

    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(vk_dev, &props);
    std::fprintf(stderr, "[test-lazy-cpu-mmap] testing real device %s (%s): mmap_support=%d buffer_from_host_ptr=%d\n",
        props.name ? props.name : "?",
        props.description ? props.description : "?",
        (int) props.caps.mmap_support,
        (int) props.caps.buffer_from_host_ptr);

    for (llama_load_mode lm : { LLAMA_LOAD_MODE_AUTO, LLAMA_LOAD_MODE_NONE }) {
        ggml_backend_dev_t devs[2] = { vk_dev, nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices          = devs;
        mp.n_gpu_layers     = 99;
        mp.load_mode        = lm;
        mp.lazy_mode        = LLAMA_LAZY_MODE_AUTO;
        mp.ple_memory_bytes = 0;

        llama_model * model = llama_model_load_from_file(large_files.split0.string().c_str(), mp);
        t.assert_true("real Vulkan device loads split 4 GiB PLE model", model != nullptr);
        if (!model) {
            continue;
        }

        t.assert_true("real Vulkan: per_layer_tok_embd is CPU_Mapped",
            model->per_layer_tok_embd && model->per_layer_tok_embd->buffer &&
            std::strcmp(ggml_backend_buffer_name(model->per_layer_tok_embd->buffer), "CPU_Mapped") == 0);
        t.assert_equal("real Vulkan: can_prefetch enabled",
            size_t(1), model->can_prefetch.count(model->per_layer_tok_embd));
        t.assert_true("real Vulkan: output weight offloaded to Vulkan",
            model->output && model->output->buffer &&
            std::strncmp(ggml_backend_buffer_name(model->output->buffer), "Vulkan", 6) == 0);

        check_ple_sentinels(t, model, large_files);
        llama_model_free(model);
    }
}

static void test_tied_embd_lazy_not_unmapped_early(testing & t, const split_model_files & tied_files) {
    mock_gpu_device gpu("MockVulkanIGPU", /*mmap_support=*/ false, /*buffer_from_host_ptr=*/ false);
    ggml_backend_dev_t devs[2] = { &gpu.dev, nullptr };

    llama_model_params mp = llama_model_default_params();
    mp.devices          = devs;
    mp.n_gpu_layers     = 99;
    mp.load_mode        = LLAMA_LOAD_MODE_AUTO;
    mp.lazy_mode        = LLAMA_LAZY_MODE_AUTO;
    mp.ple_memory_bytes = 0;

    llama_model * model = llama_model_load_from_file(tied_files.split0.string().c_str(), mp);
    t.assert_true("tied-embedding split 4 GiB PLE model loads under -lm auto", model != nullptr);
    if (!model) {
        return;
    }

    t.assert_true("tied-embedding: per_layer_tok_embd is CPU_Mapped",
        model->per_layer_tok_embd && model->per_layer_tok_embd->buffer &&
        std::strcmp(ggml_backend_buffer_name(model->per_layer_tok_embd->buffer), "CPU_Mapped") == 0);
    t.assert_true("tied-embedding: output duplicated onto MockVulkanIGPU",
        model->output && model->output->buffer &&
        std::strcmp(ggml_backend_buffer_name(model->output->buffer), "MockVulkanIGPU") == 0);
    t.assert_true("tied-embedding: tok_embd on regular CPU",
        model->tok_embd && model->tok_embd->buffer &&
        std::strcmp(ggml_backend_buffer_name(model->tok_embd->buffer), "CPU") == 0);
    t.assert_equal("tied-embedding: GPU buffer_from_host_ptr never called",
        0, gpu.state.buffer_from_host_ptr_calls.load());

    // Must not have unmapped the lazy shard prematurely during GPU/CPU ctx passes
    check_ple_sentinels(t, model, tied_files);
    llama_model_free(model);
}

int main() {
    llama_backend_init();

    testing t;
    temp_dir_guard tmp;

    if (!llama_supports_mmap()) {
        t.test("mmap_unsupported_skip", [](testing & t) {
            t.skip("OS mmap not supported on this platform");
        });
        llama_backend_free();
        return t.summary();
    }

    // Small split model (256 KiB PLE) always works on every filesystem.
    const split_model_files small_files = create_split_qwen4_model(tmp.path, "qwen4_small", 1024);
    t.test("small_ple_lazy_modes", [&](testing & t) {
        test_small_ple_modes(t, small_files);
    });
    t.test("direct_ple_shard_mmap_no_null_deref", [&](testing & t) {
        // Regression for real 2-shard Qwen4 models with default --ple-memory 64M and mmap enabled:
        // shard 2 only holds per_layer_tok_embd so init_mappings() pushes nullptr for shard 2;
        // load_tensors() must skip nullptr mappings when wrapping host_ptr mmap buffers.
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers       = 99;
        mp.load_mode          = LLAMA_LOAD_MODE_MMAP;
        mp.use_mmap           = true;
        mp.lazy_mode          = LLAMA_LAZY_MODE_AUTO;
        mp.ple_memory_bytes   = 64ULL * 1024ULL * 1024ULL;

        llama_model * model = llama_model_load_from_file(small_files.split0.string().c_str(), mp);
        t.assert_true("2-shard Qwen4 loads with direct PLE cache + mmap", model != nullptr);
        if (!model) {
            return;
        }
        t.assert_true("ple_cache initialized", model->ple_cache != nullptr);
        t.assert_true("per_layer_tok_embd uses 0-byte placeholder (data == nullptr)",
            model->per_layer_tok_embd != nullptr && model->per_layer_tok_embd->data == nullptr);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 64;
        cp.n_batch = 8;
        llama_context * ctx = llama_init_from_model(model, cp);
        t.assert_true("context initializes with direct PLE cache", ctx != nullptr);
        if (ctx) {
            llama_token toks[2] = { 1, 2 };
            llama_batch batch = llama_batch_get_one(toks, 2);
            const int rc = llama_decode(ctx, batch);
            t.assert_equal("real llama_decode succeeds with direct PLE cache", 0, rc);
            llama_free(ctx);
        }
        llama_model_free(model);
    });

    if (!fs_supports_sparse_4gib(tmp.path)) {
        t.test("large_sparse_ple_skip", [](testing & t) {
            t.skip("filesystem does not support 4 GiB sparse files");
        });
        llama_backend_free();
        return t.summary();
    }

    // > 4 GiB sparse PLE table: 16,777,217 rows * 64 floats * 4 B = 4 GiB + 256 B
    const uint64_t large_rows = (1ULL << 24) + 1ULL;
    const split_model_files large_files = create_split_qwen4_model(tmp.path, "qwen4_large", large_rows);
    const split_model_files tied_files  = create_split_qwen4_model(tmp.path, "qwen4_tied",  large_rows, /*tied_output=*/ true);

    t.test("auto_lazy_with_no_mmap_gpu", [&](testing & t) {
        test_auto_lazy_with_no_mmap_gpu(t, large_files);
    });
    t.test("tied_embd_lazy_not_unmapped_early", [&](testing & t) {
        test_tied_embd_lazy_not_unmapped_early(t, tied_files);
    });
    t.test("gpu_never_hostptr_when_no_mmap_support", [&](testing & t) {
        test_gpu_never_hostptr_when_no_mmap_support(t, large_files);
    });
    t.test("explicit_load_modes_keep_lazy_cpu", [&](testing & t) {
        test_explicit_load_modes_keep_lazy_cpu(t, large_files);
    });
    t.test("fit_no_alloc_pass_consistent", [&](testing & t) {
        test_fit_no_alloc_pass_consistent(t, large_files);
    });
    t.test("real_vulkan_device", [&](testing & t) {
        test_real_vulkan_device_if_available(t, large_files);
    });

    llama_backend_free();
    return t.summary();
}
