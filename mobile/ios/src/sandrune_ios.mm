#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <TargetConditionals.h>

#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
#include <os/proc.h>
#endif

#include "sandrune_ios.h"
#include "llama.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <sys/stat.h>
#include <vector>

struct sandrune_ios_ctx {
    llama_model   * model   = nullptr;
    llama_context * lctx    = nullptr;
    uint32_t        n_ctx   = 0;
    uint32_t        n_batch = 0;
    std::mutex      mu;
};

namespace {

std::once_flag g_llama_backend_once;
std::mutex     g_engram_env_mutex;

static uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
}

static uint64_t sat_mul_u64(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    return (a > UINT64_MAX / b) ? UINT64_MAX : (a * b);
}

static uint64_t compute_effective_limit(
    uint64_t physical_bytes,
    uint64_t jetsam_avail_bytes,
    uint64_t metal_working_set_bytes) {
    if (jetsam_avail_bytes > 0ULL && metal_working_set_bytes > 0ULL) {
        return std::min(jetsam_avail_bytes, metal_working_set_bytes);
    }
    if (jetsam_avail_bytes > 0ULL) {
        return jetsam_avail_bytes;
    }
    if (metal_working_set_bytes > 0ULL) {
        return metal_working_set_bytes;
    }
    /* Conservative fallback when neither Jetsam nor Metal reports a cap: 60% of physical RAM. */
    return (physical_bytes / 10ULL) * 6ULL;
}

static sandrune_ios_status_t stat_regular_file_size(const char * path, uint64_t * out_size) {
    if (!path || path[0] == '\0' || !out_size) {
        return SANDRUNE_IOS_ERR_INVALID_ARG;
    }
    struct stat st;
    std::memset(&st, 0, sizeof(st));
    if (stat(path, &st) != 0) {
        return SANDRUNE_IOS_ERR_FILE_NOT_FOUND;
    }
    if (!S_ISREG(st.st_mode) || st.st_size <= 0) {
        return SANDRUNE_IOS_ERR_FILE_NOT_FOUND;
    }
    *out_size = static_cast<uint64_t>(st.st_size);
    return SANDRUNE_IOS_OK;
}

static void query_platform_memory(
    uint64_t * out_physical,
    uint64_t * out_jetsam_avail,
    uint64_t * out_metal_max_working_set) {
    uint64_t physical   = 0ULL;
    uint64_t jetsam     = 0ULL;
    uint64_t metal_ws   = 0ULL;

    @autoreleasepool {
        physical = static_cast<uint64_t>([NSProcessInfo processInfo].physicalMemory);

#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        if (@available(iOS 13.0, *)) {
            jetsam = static_cast<uint64_t>(os_proc_available_memory());
        }
#endif

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device != nil) {
            if (@available(iOS 16.0, *)) {
                metal_ws = static_cast<uint64_t>(device.recommendedMaxWorkingSetSize);
            }
        }
    }

    if (out_physical) {
        *out_physical = physical;
    }
    if (out_jetsam_avail) {
        *out_jetsam_avail = jetsam;
    }
    if (out_metal_max_working_set) {
        *out_metal_max_working_set = metal_ws;
    }
}

class ScopedEnvVar {
public:
    ScopedEnvVar(const char * name, const char * value)
        : name_(name ? name : ""), active_(false), had_previous_(false) {
        if (name_.empty()) {
            return;
        }
        const char * prev = std::getenv(name_.c_str());
        if (prev != nullptr) {
            had_previous_ = true;
            previous_     = prev;
        }
        if (value != nullptr && value[0] != '\0') {
            if (setenv(name_.c_str(), value, 1) == 0) {
                active_ = true;
            }
        } else if (had_previous_) {
            if (unsetenv(name_.c_str()) == 0) {
                active_ = true;
            }
        }
    }

    ~ScopedEnvVar() {
        if (!active_) {
            return;
        }
        if (had_previous_) {
            setenv(name_.c_str(), previous_.c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar &) = delete;
    ScopedEnvVar & operator=(const ScopedEnvVar &) = delete;

private:
    std::string name_;
    std::string previous_;
    bool        active_;
    bool        had_previous_;
};

struct ScopedBatchExt {
    llama_batch_ext * ptr = nullptr;
    explicit ScopedBatchExt(llama_batch_ext * p) : ptr(p) {}
    ~ScopedBatchExt() {
        if (ptr) {
            llama_batch_ext_free(ptr);
        }
    }
    ScopedBatchExt(const ScopedBatchExt &) = delete;
    ScopedBatchExt & operator=(const ScopedBatchExt &) = delete;
};

struct ScopedSampler {
    llama_sampler * ptr = nullptr;
    explicit ScopedSampler(llama_sampler * p) : ptr(p) {}
    ~ScopedSampler() {
        if (ptr) {
            llama_sampler_free(ptr);
        }
    }
    ScopedSampler(const ScopedSampler &) = delete;
    ScopedSampler & operator=(const ScopedSampler &) = delete;
};

static bool fill_batch_tokens(
    llama_batch_ext   * batch,
    const llama_token * tokens,
    int32_t             n_tokens,
    llama_pos           pos_start,
    bool                output_last_logits) {
    if (!batch || !tokens || n_tokens <= 0) {
        return false;
    }
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            return false;
        }
        const llama_pos pos = pos_start + i;
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            return false;
        }
    }
    if (output_last_logits) {
        if (!llama_batch_ext_set_output_logits(batch, n_tokens - 1, true)) {
            return false;
        }
    }
    return true;
}

static bool append_token_piece(const llama_vocab * vocab, llama_token token, std::string & out) {
    char stack_buf[256];
    const int32_t n = llama_token_to_piece(vocab, token, stack_buf, static_cast<int32_t>(sizeof(stack_buf)), 0, true);
    if (n >= 0) {
        out.append(stack_buf, static_cast<size_t>(n));
        return true;
    }
    if (n == INT32_MIN) {
        return false;
    }
    const int32_t needed = -n;
    if (needed <= 0) {
        return false;
    }
    std::vector<char> dyn_buf(static_cast<size_t>(needed));
    const int32_t n2 = llama_token_to_piece(vocab, token, dyn_buf.data(), needed, 0, true);
    if (n2 < 0) {
        return false;
    }
    out.append(dyn_buf.data(), static_cast<size_t>(n2));
    return true;
}

} // namespace

extern "C" {

SANDRUNE_IOS_API sandrune_ios_config_t sandrune_ios_default_config(void) {
    sandrune_ios_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.model_path            = nullptr;
    cfg.engram_path           = nullptr;
    cfg.context_size          = SANDRUNE_IOS_DEFAULT_CONTEXT_SIZE;
    cfg.n_batch               = 512U;
    cfg.n_gpu_layers          = -1;
    cfg.n_threads             = 0;
    cfg.safety_headroom_bytes = SANDRUNE_IOS_DEFAULT_SAFETY_HEADROOM_BYTES;
    cfg.kv_bytes_per_token    = SANDRUNE_IOS_DEFAULT_KV_BYTES_PER_TOKEN;
    return cfg;
}

SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_memory_budget(
    const char                   * model_path,
    uint32_t                       context_size,
    uint64_t                       safety_headroom_bytes,
    uint64_t                       kv_bytes_per_token,
    sandrune_ios_memory_budget_t * out_budget) {
    try {
        if (!out_budget) {
            return SANDRUNE_IOS_ERR_INVALID_ARG;
        }
        std::memset(out_budget, 0, sizeof(*out_budget));

        const uint32_t eff_ctx = (context_size == 0U)
            ? SANDRUNE_IOS_DEFAULT_CONTEXT_SIZE
            : context_size;
        const uint64_t eff_headroom = (safety_headroom_bytes == 0ULL)
            ? SANDRUNE_IOS_DEFAULT_SAFETY_HEADROOM_BYTES
            : safety_headroom_bytes;
        const uint64_t eff_kv_per_tok = (kv_bytes_per_token == 0ULL)
            ? SANDRUNE_IOS_DEFAULT_KV_BYTES_PER_TOKEN
            : kv_bytes_per_token;

        uint64_t model_bytes = 0ULL;
        if (model_path != nullptr && model_path[0] != '\0') {
            const sandrune_ios_status_t st = stat_regular_file_size(model_path, &model_bytes);
            if (st != SANDRUNE_IOS_OK) {
                return st;
            }
        }

        uint64_t physical_bytes = 0ULL;
        uint64_t jetsam_bytes   = 0ULL;
        uint64_t metal_ws_bytes = 0ULL;
        query_platform_memory(&physical_bytes, &jetsam_bytes, &metal_ws_bytes);

        const uint64_t effective_limit = compute_effective_limit(physical_bytes, jetsam_bytes, metal_ws_bytes);
        const uint64_t est_kv_bytes    = sat_mul_u64(static_cast<uint64_t>(eff_ctx), eff_kv_per_tok);
        const uint64_t est_total       = sat_add_u64(sat_add_u64(model_bytes, est_kv_bytes), eff_headroom);

        out_budget->physical_memory_bytes                   = physical_bytes;
        out_budget->jetsam_available_bytes                  = jetsam_bytes;
        out_budget->metal_recommended_max_working_set_bytes = metal_ws_bytes;
        out_budget->effective_limit_bytes                   = effective_limit;
        out_budget->safety_headroom_bytes                   = eff_headroom;
        out_budget->estimated_kv_cache_bytes                = est_kv_bytes;
        out_budget->estimated_model_bytes                   = model_bytes;
        out_budget->estimated_total_bytes                   = est_total;
        out_budget->fits_in_budget                          = (effective_limit > 0ULL && est_total <= effective_limit) ? 1 : 0;

        return SANDRUNE_IOS_OK;
    } catch (...) {
        return SANDRUNE_IOS_ERR_INTERNAL;
    }
}

SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_init(
    const sandrune_ios_config_t  * config,
    sandrune_ios_ctx_t          ** out_ctx,
    sandrune_ios_memory_budget_t * out_budget) {
    llama_model        * model   = nullptr;
    llama_context      * lctx    = nullptr;
    sandrune_ios_ctx_t * wrapper = nullptr;

    try {
        if (!config || !out_ctx || !config->model_path || config->model_path[0] == '\0') {
            return SANDRUNE_IOS_ERR_INVALID_ARG;
        }
        *out_ctx = nullptr;

        const uint32_t eff_ctx = (config->context_size == 0U)
            ? SANDRUNE_IOS_DEFAULT_CONTEXT_SIZE
            : config->context_size;
        const uint32_t eff_batch = (config->n_batch == 0U)
            ? std::min<uint32_t>(eff_ctx, 512U)
            : std::min<uint32_t>(config->n_batch, eff_ctx);

        /* Validate optional zero-VRAM CPU Engram v2 file before loading weights. */
        if (config->engram_path != nullptr && config->engram_path[0] != '\0') {
            uint64_t engram_size = 0ULL;
            const sandrune_ios_status_t est = stat_regular_file_size(config->engram_path, &engram_size);
            if (est != SANDRUNE_IOS_OK) {
                return est;
            }
        }

        /* Enforce live iOS Jetsam headroom check BEFORE calling llama_model_load_from_file. */
        sandrune_ios_memory_budget_t budget;
        const sandrune_ios_status_t bst = sandrune_ios_memory_budget(
            config->model_path,
            eff_ctx,
            config->safety_headroom_bytes,
            config->kv_bytes_per_token,
            &budget);
        if (out_budget) {
            *out_budget = budget;
        }
        if (bst != SANDRUNE_IOS_OK) {
            return bst;
        }
        if (budget.fits_in_budget == 0) {
            return SANDRUNE_IOS_ERR_OOM_HEADROOM;
        }

        std::call_once(g_llama_backend_once, []() {
            llama_backend_init();
        });

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers       = (config->n_gpu_layers < 0) ? 999 : config->n_gpu_layers;
        mparams.load_mode          = LLAMA_LOAD_MODE_MMAP;

        {
            std::lock_guard<std::mutex> env_lock(g_engram_env_mutex);
            ScopedEnvVar engram_env("KYANITE_ENGRAM_PATH", config->engram_path);
            ScopedEnvVar legacy_engram_env("LFM2_ENGRAM_ADAPTER", nullptr);
            model = llama_model_load_from_file(config->model_path, mparams);
        }
        if (!model) {
            return SANDRUNE_IOS_ERR_MODEL_LOAD;
        }

        int32_t n_threads = config->n_threads;
        if (n_threads <= 0) {
            NSUInteger procs = 2;
            @autoreleasepool {
                procs = [NSProcessInfo processInfo].activeProcessorCount;
            }
            n_threads = static_cast<int32_t>(std::max<NSUInteger>(1, std::min<NSUInteger>(procs, 4)));
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx                = eff_ctx;
        cparams.n_batch              = eff_batch;
        cparams.n_ubatch             = eff_batch;
        cparams.n_threads            = n_threads;
        cparams.n_threads_batch      = n_threads;
        cparams.offload_kqv          = true;
        cparams.no_perf              = true;

        lctx = llama_init_from_model(model, cparams);
        if (!lctx) {
            llama_model_free(model);
            model = nullptr;
            return SANDRUNE_IOS_ERR_CONTEXT_INIT;
        }

        wrapper = new (std::nothrow) sandrune_ios_ctx_t();
        if (!wrapper) {
            llama_free(lctx);
            lctx = nullptr;
            llama_model_free(model);
            model = nullptr;
            return SANDRUNE_IOS_ERR_INTERNAL;
        }

        wrapper->model   = model;
        wrapper->lctx    = lctx;
        wrapper->n_ctx   = llama_n_ctx(lctx);
        wrapper->n_batch = llama_n_batch(lctx);

        *out_ctx = wrapper;
        return SANDRUNE_IOS_OK;
    } catch (...) {
        if (wrapper) {
            wrapper->lctx  = nullptr;
            wrapper->model = nullptr;
            delete wrapper;
        }
        if (lctx) {
            llama_free(lctx);
        }
        if (model) {
            llama_model_free(model);
        }
        if (out_ctx) {
            *out_ctx = nullptr;
        }
        return SANDRUNE_IOS_ERR_INTERNAL;
    }
}

SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_generate(
    sandrune_ios_ctx_t * ctx,
    const char         * prompt,
    int32_t              max_tokens,
    float                temperature,
    float                top_p,
    char               * out_buffer,
    size_t               out_buffer_size,
    size_t             * out_bytes_written) {
    try {
        if (!ctx || !ctx->model || !ctx->lctx || !prompt || !out_buffer || out_buffer_size == 0 || max_tokens <= 0) {
            return SANDRUNE_IOS_ERR_INVALID_ARG;
        }
        if (out_bytes_written) {
            *out_bytes_written = 0;
        }
        out_buffer[0] = '\0';

        const size_t prompt_size = std::strlen(prompt);
        if (prompt_size == 0 || prompt_size > static_cast<size_t>(INT32_MAX)) {
            return SANDRUNE_IOS_ERR_INVALID_ARG;
        }

        std::lock_guard<std::mutex> lock(ctx->mu);

        const llama_vocab * vocab = llama_model_get_vocab(ctx->model);
        if (!vocab) {
            return SANDRUNE_IOS_ERR_INTERNAL;
        }

        /* Reset KV cache for each standalone generation request. */
        llama_memory_t mem = llama_get_memory(ctx->lctx);
        if (mem) {
            llama_memory_clear(mem, true);
        }

        const int32_t prompt_len = static_cast<int32_t>(prompt_size);
        const int32_t probe = llama_tokenize(vocab, prompt, prompt_len, nullptr, 0, true, true);
        if (probe == INT32_MIN || probe >= 0) {
            return SANDRUNE_IOS_ERR_TOKENIZE;
        }
        const int32_t n_prompt = -probe;
        if (n_prompt <= 0 || static_cast<uint32_t>(n_prompt) >= ctx->n_ctx) {
            return SANDRUNE_IOS_ERR_TOKENIZE;
        }

        std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt));
        const int32_t tokenized = llama_tokenize(
            vocab,
            prompt,
            prompt_len,
            prompt_tokens.data(),
            n_prompt,
            true,
            true);
        if (tokenized < 0) {
            return SANDRUNE_IOS_ERR_TOKENIZE;
        }

        ScopedBatchExt batch(llama_batch_ext_init(ctx->lctx));
        if (!batch.ptr) {
            return SANDRUNE_IOS_ERR_INTERNAL;
        }

        const int32_t step_limit = static_cast<int32_t>(std::max<uint32_t>(1U, ctx->n_batch));
        llama_pos n_pos = 0;
        for (int32_t offset = 0; offset < tokenized; offset += step_limit) {
            const int32_t chunk   = std::min<int32_t>(step_limit, tokenized - offset);
            const bool    is_last = (offset + chunk >= tokenized);
            if (!fill_batch_tokens(batch.ptr, prompt_tokens.data() + offset, chunk, n_pos, is_last)) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            if (llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, batch.ptr) != 0) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            n_pos += chunk;
        }

        llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        sparams.no_perf                    = true;
        ScopedSampler sampler(llama_sampler_chain_init(sparams));
        if (!sampler.ptr) {
            return SANDRUNE_IOS_ERR_INTERNAL;
        }

        if (!std::isfinite(temperature) || temperature <= 0.0f) {
            llama_sampler_chain_add(sampler.ptr, llama_sampler_init_greedy());
        } else {
            const float clamped_top_p = (std::isfinite(top_p) && top_p > 0.0f && top_p <= 1.0f) ? top_p : 0.9f;
            llama_sampler_chain_add(sampler.ptr, llama_sampler_init_top_p(clamped_top_p, 1));
            llama_sampler_chain_add(sampler.ptr, llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(sampler.ptr, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        }

        std::string generated;
        generated.reserve(std::min<size_t>(static_cast<size_t>(max_tokens) * 4U, 65536U));

        for (int32_t gen = 0; gen < max_tokens; ++gen) {
            const llama_token next_tok = llama_sampler_sample(sampler.ptr, ctx->lctx, -1);
            if (llama_vocab_is_eog(vocab, next_tok)) {
                break;
            }
            if (!append_token_piece(vocab, next_tok, generated)) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            if (static_cast<uint32_t>(n_pos + 1) >= ctx->n_ctx || gen + 1 >= max_tokens) {
                break;
            }
            if (!fill_batch_tokens(batch.ptr, &next_tok, 1, n_pos, true)) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            if (llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, batch.ptr) != 0) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            n_pos += 1;
        }

        if (out_bytes_written) {
            *out_bytes_written = generated.size();
        }

        if (generated.size() >= out_buffer_size) {
            const size_t copy_len = out_buffer_size - 1;
            if (copy_len > 0) {
                std::memcpy(out_buffer, generated.data(), copy_len);
            }
            out_buffer[copy_len] = '\0';
            return SANDRUNE_IOS_ERR_BUFFER_TOO_SMALL;
        }

        if (!generated.empty()) {
            std::memcpy(out_buffer, generated.data(), generated.size());
        }
        out_buffer[generated.size()] = '\0';
        return SANDRUNE_IOS_OK;
    } catch (...) {
        if (out_bytes_written) {
            *out_bytes_written = 0;
        }
        if (out_buffer && out_buffer_size > 0) {
            out_buffer[0] = '\0';
        }
        return SANDRUNE_IOS_ERR_INTERNAL;
    }
}

SANDRUNE_IOS_API void sandrune_ios_free(sandrune_ios_ctx_t * ctx) {
    if (!ctx) {
        return;
    }
    try {
        {
            std::lock_guard<std::mutex> lock(ctx->mu);
            if (ctx->lctx) {
                llama_free(ctx->lctx);
                ctx->lctx = nullptr;
            }
            if (ctx->model) {
                llama_model_free(ctx->model);
                ctx->model = nullptr;
            }
        }
        delete ctx;
    } catch (...) {
        /* Never allow C++ exceptions to cross the extern "C" ABI boundary. */
    }
}

SANDRUNE_IOS_API const char * sandrune_ios_status_string(sandrune_ios_status_t status) {
    switch (status) {
        case SANDRUNE_IOS_OK:                   return "OK";
        case SANDRUNE_IOS_ERR_INVALID_ARG:      return "Invalid argument";
        case SANDRUNE_IOS_ERR_FILE_NOT_FOUND:   return "Model or Engram file not found";
        case SANDRUNE_IOS_ERR_OOM_HEADROOM:     return "Insufficient iOS Jetsam memory headroom";
        case SANDRUNE_IOS_ERR_MODEL_LOAD:       return "Failed to load GGUF model";
        case SANDRUNE_IOS_ERR_CONTEXT_INIT:     return "Failed to initialize llama context";
        case SANDRUNE_IOS_ERR_TOKENIZE:         return "Failed to tokenize prompt";
        case SANDRUNE_IOS_ERR_DECODE:           return "Failed during Metal decode";
        case SANDRUNE_IOS_ERR_BUFFER_TOO_SMALL: return "Output buffer too small";
        case SANDRUNE_IOS_ERR_INTERNAL:         return "Internal error";
        default:                                return "Unknown status";
    }
}

} // extern "C"
