#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <TargetConditionals.h>

#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
#include <os/proc.h>
#endif

#include "sandrune_ios.h"
#include "../../common/sandrune_mobile_autotune.h"
#include "llama.h"
#include "llama-ext.h"
#include "../../common/sandrune_mobile_sampler.h"
#include "ThermalGate.hpp"
#include <chrono>
#include <cstdio>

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

namespace {
double ticks() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int heat_check(int override_state = -2) {
    static std::mutex mutex;
    static ThermalGate gate;
    std::lock_guard<std::mutex> lock(mutex);
    const int state = (override_state == -2) ? int(NSProcessInfo.processInfo.thermalState) : override_state;
    return gate.check(state, ticks());
}

bool probe_apple_gpu_family7_plus() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return false;
        }
        if (@available(iOS 16.0, *)) {
            return [device supportsFamily:MTLGPUFamilyApple7] ? true : false;
        }
    }
    return false;
}

ggml_type map_mobile_kv_type(int32_t kv_mode) {
    switch (kv_mode) {
        case SANDRUNE_MOBILE_KV_Q4_0: return GGML_TYPE_Q4_0;
        case SANDRUNE_MOBILE_KV_Q8_0: return GGML_TYPE_Q8_0;
        default:                      return GGML_TYPE_F16;
    }
}

std::mutex g_runtime_overrides_mutex;
sandrune_mobile_tune_overrides_t g_runtime_overrides{};

sandrune_mobile_tune_overrides_t snapshot_runtime_overrides() {
    std::lock_guard<std::mutex> lock(g_runtime_overrides_mutex);
    return g_runtime_overrides;
}

std::mutex g_sampler_config_mutex;
sandrune_mobile_sampler_params_t g_sampler_config = sandrune_mobile_default_sampler_params();

sandrune_mobile_sampler_params_t snapshot_sampler_config() {
    std::lock_guard<std::mutex> lock(g_sampler_config_mutex);
    return g_sampler_config;
}

std::string format_chatml_fallback(
    const sandrune_ios_chat_message_t * messages,
    size_t                              n_messages,
    bool                                add_assistant_prefix) {
    std::string out;
    for (size_t i = 0; i < n_messages; ++i) {
        const char * role = (messages[i].role && messages[i].role[0] != '\0') ? messages[i].role : "user";
        const char * body = messages[i].content ? messages[i].content : "";
        out += "<|im_start|>";
        out += role;
        out += "\n";
        out += body;
        out += "<|im_end|>\n";
    }
    if (add_assistant_prefix) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

// Only the synchronous single-encoder branch consults this per-thread flag.
// Queued workers keep their normal schedule; they never inherit another request.
extern "C" int sandrune_ios_set_decode_scope(int enabled);
struct DecodeSubmission {
    int previous;
    explicit DecodeSubmission(bool enabled) : previous(sandrune_ios_set_decode_scope(enabled)) {}
    ~DecodeSubmission() { sandrune_ios_set_decode_scope(previous); }
};
} // namespace

extern "C" SANDRUNE_IOS_API int32_t sandrune_ios_heat_wait(void) {
    try {
        static std::once_flag once;
        static id thermal_observer = nil;
        static NSOperationQueue * thermal_queue = nil;
        std::call_once(once, [] {
            (void) NSProcessInfo.processInfo.thermalState;
            thermal_queue = [[NSOperationQueue alloc] init];
            thermal_queue.maxConcurrentOperationCount = 1;
            thermal_observer = [NSNotificationCenter.defaultCenter
                addObserverForName:NSProcessInfoThermalStateDidChangeNotification
                object:nil
                queue:thermal_queue
                usingBlock:^(NSNotification *) {
                    try {
                        (void) heat_check();
                    } catch (...) {
                        // Fail closed: force thermal gate into hot/backoff state on observer failure.
                        try {
                            (void) heat_check(-1);
                        } catch (...) {
                        }
                    }
                }];
        });
        return heat_check();
    } catch (...) {
        return SANDRUNE_IOS_ERR_HEAT;
    }
}

struct sandrune_ios_ctx {
    std::vector<llama_token> committed;
    sandrune_ios_timing_t timing{};
    sandrune_mobile_tune_plan_t tune_plan{};
    std::string tune_summary;
    bool lfm_chat = false;
    bool reuse_history = false;
    bool early_submit = false;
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
    uint64_t metal_working_set_bytes,
    bool     jetsam_queried) {
    // A real zero is a refusal. A simulator without this API has no reading.
    if (jetsam_queried && jetsam_avail_bytes == 0ULL) {
        return 0ULL;
    }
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

static bool query_platform_memory(
    uint64_t * out_physical,
    uint64_t * out_jetsam_avail,
    uint64_t * out_metal_max_working_set) {
    bool jetsam_queried = false;
    uint64_t physical   = 0ULL;
    uint64_t jetsam     = 0ULL;
    uint64_t metal_ws   = 0ULL;

    @autoreleasepool {
        physical = static_cast<uint64_t>([NSProcessInfo processInfo].physicalMemory);

#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        if (@available(iOS 13.0, *)) {
            jetsam = static_cast<uint64_t>(os_proc_available_memory());
            jetsam_queried = true;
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
    return jetsam_queried;
}

// Process-wide env vars are never mutated during model load; engram_path is passed via llama_model_params.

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
        const bool jetsam_queried = query_platform_memory(&physical_bytes, &jetsam_bytes, &metal_ws_bytes);

        const uint64_t effective_limit = compute_effective_limit(physical_bytes, jetsam_bytes, metal_ws_bytes, jetsam_queried);
        const uint64_t est_kv_bytes = sat_mul_u64(static_cast<uint64_t>(eff_ctx), eff_kv_per_tok);
        const uint64_t est_total = sat_add_u64(sat_add_u64(model_bytes, est_kv_bytes), eff_headroom);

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
        if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;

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

        const sandrune_mobile_tune_overrides_t rt_overrides = snapshot_runtime_overrides();
        if (budget.fits_in_budget == 0) {
            /* Before refusing OOM, check if capability auto-fit (Q4_0 KV / downshifted ctx) fits safely. */
            sandrune_mobile_hw_probe_t pre_probe{};
            pre_probe.effective_mem_limit_bytes = budget.effective_limit_bytes;
            pre_probe.physical_mem_bytes        = budget.physical_memory_bytes;
            pre_probe.safety_headroom_bytes     = budget.safety_headroom_bytes;
            pre_probe.model_file_bytes          = budget.estimated_model_bytes;
            const sandrune_mobile_tune_plan_t pre_plan = sandrune_mobile_autotune(pre_probe, rt_overrides);
            if (!pre_plan.fits_in_budget) {
                return SANDRUNE_IOS_ERR_OOM_HEADROOM;
            }
        }

        if (sandrune_ios_heat_wait()) {
            return SANDRUNE_IOS_ERR_HEAT;
        }

        std::call_once(g_llama_backend_once, []() {
            llama_backend_init();
        });

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers       = (config->n_gpu_layers < 0) ? 999 : config->n_gpu_layers;
        mparams.load_mode          = LLAMA_LOAD_MODE_MMAP;
        if (config->engram_path != nullptr && config->engram_path[0] != '\0') {
            mparams.engram_path = config->engram_path;
        }

        {
            std::lock_guard<std::mutex> env_lock(g_engram_env_mutex);
            if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
            model = llama_model_load_from_file(config->model_path, mparams);
        }
        if (!model) {
            return SANDRUNE_IOS_ERR_MODEL_LOAD;
        }

        NSUInteger procs = 2;
        uint32_t thermal_lvl = 0;
        @autoreleasepool {
            procs = [NSProcessInfo processInfo].activeProcessorCount;
            const NSProcessInfoThermalState ts = [NSProcessInfo processInfo].thermalState;
            thermal_lvl = (ts > NSProcessInfoThermalStateNominal) ? static_cast<uint32_t>(ts) : 0U;
        }

        const int32_t n_layer   = llama_model_n_layer(model);
        const int32_t n_head    = llama_model_n_head(model);
        const int32_t n_head_kv = llama_model_n_head_kv(model);
        const int32_t n_embd    = llama_model_n_embd(model);
        const int32_t head_dim  = (n_head > 0 && n_embd > 0) ? (n_embd / n_head) : 128;

        sandrune_mobile_hw_probe_t probe{};
        probe.effective_mem_limit_bytes  = budget.effective_limit_bytes;
        probe.physical_mem_bytes         = budget.physical_memory_bytes;
        probe.safety_headroom_bytes      = budget.safety_headroom_bytes;
        probe.cpu_cores                  = static_cast<uint32_t>(std::max<NSUInteger>(1, procs));
        probe.has_apple_gpu_family7_plus = probe_apple_gpu_family7_plus();
        probe.has_gpu_offload            = (mparams.n_gpu_layers > 0);
        probe.thermal_state              = thermal_lvl;
        probe.model_file_bytes           = budget.estimated_model_bytes;
        probe.model_n_layer              = (n_layer > 0) ? static_cast<uint32_t>(n_layer) : 0U;
        probe.model_n_head_kv            = (n_head_kv > 0) ? static_cast<uint32_t>(n_head_kv) : 0U;
        probe.model_head_dim_k           = (head_dim > 0) ? static_cast<uint32_t>(head_dim) : 128U;
        probe.model_head_dim_v           = probe.model_head_dim_k;
        probe.model_n_ctx_train          = (llama_model_n_ctx_train(model) > 0)
            ? static_cast<uint32_t>(llama_model_n_ctx_train(model))
            : 0U;
        probe.model_n_swa                = (llama_model_n_swa(model) > 0)
            ? static_cast<uint32_t>(llama_model_n_swa(model))
            : 0U;
        probe.is_recurrent_or_hybrid     = llama_model_is_recurrent(model) || llama_model_is_hybrid(model);

        sandrune_mobile_tune_overrides_t eff_overrides = rt_overrides;
        if (eff_overrides.requested_ctx == 0U && config->context_size > 0U) {
            eff_overrides.requested_ctx = eff_ctx;
        }
        if (eff_overrides.requested_batch == 0U && config->n_batch > 0U) {
            eff_overrides.requested_batch = eff_batch;
        }
        if (eff_overrides.requested_threads == 0U && config->n_threads > 0) {
            eff_overrides.requested_threads = static_cast<uint32_t>(config->n_threads);
        }

        const sandrune_mobile_tune_plan_t plan = sandrune_mobile_autotune(probe, eff_overrides);
        budget.estimated_kv_cache_bytes = plan.estimated_kv_bytes;
        budget.estimated_total_bytes    = plan.estimated_total_bytes;
        budget.fits_in_budget           = plan.fits_in_budget ? 1 : 0;
        if (out_budget) {
            *out_budget = budget;
        }
        if (!plan.fits_in_budget) {
            llama_model_free(model);
            model = nullptr;
            return SANDRUNE_IOS_ERR_OOM_HEADROOM;
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx                = plan.n_ctx;
        cparams.n_batch              = plan.n_batch;
        cparams.n_ubatch             = plan.n_ubatch;
        cparams.n_threads            = static_cast<int32_t>(plan.n_threads);
        cparams.n_threads_batch      = static_cast<int32_t>(plan.n_threads);
        cparams.offload_kqv          = true;
        cparams.no_perf              = true;
        cparams.flash_attn_type      = plan.flash_attn
            ? LLAMA_FLASH_ATTN_TYPE_ENABLED
            : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cparams.type_k               = map_mobile_kv_type(plan.kv_type_k);
        cparams.type_v               = map_mobile_kv_type(plan.kv_type_v);
        cparams.swa_full             = plan.swa_full;

        const bool single_seq_chat = (cparams.n_seq_max == 1 && !cparams.embeddings);
        if (single_seq_chat) {
            cparams.n_outputs_max = plan.n_outputs_max;
        }

        if (sandrune_ios_heat_wait()) {
            llama_model_free(model);
            return SANDRUNE_IOS_ERR_HEAT;
        }
        lctx = llama_init_from_model(model, cparams);
        if (!lctx) {
            llama_model_free(model);
            model = nullptr;
            return SANDRUNE_IOS_ERR_CONTEXT_INIT;
        }

        if (sandrune_ios_heat_wait()) {
            llama_free(lctx);
            llama_model_free(model);
            return SANDRUNE_IOS_ERR_HEAT;
        }
        wrapper = new (std::nothrow) sandrune_ios_ctx_t();
        if (!wrapper) {
            llama_free(lctx);
            lctx = nullptr;
            llama_model_free(model);
            model = nullptr;
            return SANDRUNE_IOS_ERR_INTERNAL;
        }

        char summary_buf[256];
        sandrune_mobile_format_plan_summary(plan, summary_buf, sizeof(summary_buf));
        wrapper->tune_plan     = plan;
        wrapper->tune_summary  = summary_buf;
        wrapper->lfm_chat      = (llama_model_chat_template(model, nullptr) != nullptr);
        wrapper->reuse_history = single_seq_chat && plan.reuse_history;
        wrapper->early_submit  = single_seq_chat && plan.early_submit;
        wrapper->model         = model;
        wrapper->lctx          = lctx;
        wrapper->n_ctx         = llama_n_ctx(lctx);
        wrapper->n_batch       = llama_n_batch(lctx);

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

        if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
        ctx->timing = {};
        ctx->timing.start = ticks();
        const llama_vocab * vocab = llama_model_get_vocab(ctx->model);
        if (!vocab) {
            return SANDRUNE_IOS_ERR_INTERNAL;
        }

        llama_memory_t mem = llama_get_memory(ctx->lctx);
        // Swapping invalidates the previous prefix on every early return.
        std::vector<llama_token> previous;
        previous.swap(ctx->committed);
        const bool reuse = ctx->reuse_history && mem;
        int reused = 0;
        if (!reuse && mem) llama_memory_clear(mem, true);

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
        if (reuse) {
            if (!previous.empty() && previous.size() < size_t(tokenized) &&
                std::equal(previous.begin(),previous.end(),prompt_tokens.begin()) &&
                llama_memory_seq_pos_max(mem, 0) == llama_pos(previous.size() - 1)) {
                reused = int(previous.size());
            } else {
                llama_memory_clear(mem, true);
            }
        }
        ctx->timing.prompt = tokenized;
        ctx->timing.skipped = reused;
        llama_pos n_pos = reused;
        for (int32_t offset = reused; offset < tokenized; offset += step_limit) {
            if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
            const int32_t chunk   = std::min<int32_t>(step_limit, tokenized - offset);
            const bool    is_last = (offset + chunk >= tokenized);
            if (!fill_batch_tokens(batch.ptr, prompt_tokens.data() + offset, chunk, n_pos, is_last)) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            if (llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, batch.ptr) != 0) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            n_pos += chunk;
            if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
        }

        sandrune_mobile_sampler_params_t mobile_sparams = snapshot_sampler_config();
        mobile_sparams.temperature = temperature;
        mobile_sparams.top_p       = top_p;
        mobile_sparams.seed        = LLAMA_DEFAULT_SEED;
        mobile_sparams             = sandrune_mobile_sanitize_sampler_params(mobile_sparams);

        ScopedSampler sampler(sandrune_mobile_build_sampler_chain(
            llama_vocab_n_tokens(vocab),
            mobile_sparams));
        if (!sampler.ptr) {
            return SANDRUNE_IOS_ERR_INTERNAL;
        }
        /* Seed prompt window into penalty sampler via llama_sampler_accept();
         * llama_sampler_sample() accepts each generated token once internally. */
        sandrune_mobile_accept_prompt_tokens(
            sampler.ptr,
            prompt_tokens.data(),
            tokenized,
            mobile_sparams.penalty_last_n);

        std::string generated;
        generated.reserve(std::min<size_t>(static_cast<size_t>(max_tokens) * 4U, 65536U));

        for (int32_t gen = 0; gen < max_tokens; ++gen) {
            if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
            const llama_token next_tok = llama_sampler_sample(sampler.ptr, ctx->lctx, -1);
            if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
            if (llama_vocab_is_eog(vocab, next_tok)) {
                break;
            }
            ctx->timing.last = ticks();
            if (ctx->timing.count++ == 0) {
                ctx->timing.first = ctx->timing.last;
            }
            if (!append_token_piece(vocab, next_tok, generated)) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            if (static_cast<uint32_t>(n_pos + 1) >= ctx->n_ctx || gen + 1 >= max_tokens) {
                break;
            }
            DecodeSubmission submission(ctx->early_submit);
            if (!fill_batch_tokens(batch.ptr, &next_tok, 1, n_pos, true)) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            if (llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, batch.ptr) != 0) {
                return SANDRUNE_IOS_ERR_DECODE;
            }
            if (reuse) prompt_tokens.push_back(next_tok);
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
        if (reuse) ctx->committed.swap(prompt_tokens);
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
        case SANDRUNE_IOS_ERR_HEAT:             return "Waiting for the device to cool";
        case SANDRUNE_IOS_ERR_INTERNAL:         return "Internal error";
        default:                                return "Unknown status";
    }
}

SANDRUNE_IOS_API sandrune_ios_timing_t sandrune_ios_last_timing(sandrune_ios_ctx_t * ctx) {
    try {
        if (!ctx) return {};
        std::lock_guard<std::mutex> lock(ctx->mu);
        return ctx->timing;
    } catch (...) {
        return {};
    }
}

SANDRUNE_IOS_API int32_t sandrune_ios_lfm_chat(const sandrune_ios_ctx_t * ctx) {
    try {
        return ctx && ctx->lfm_chat;
    } catch (...) {
        return 0;
    }
}

SANDRUNE_IOS_API void sandrune_ios_reset_history(sandrune_ios_ctx_t * ctx) {
    try {
        if (!ctx) return;
        std::lock_guard<std::mutex> lock(ctx->mu);
        ctx->committed.clear();
    } catch (...) {
    }
}

SANDRUNE_IOS_API void sandrune_ios_set_runtime_overrides(const sandrune_ios_tune_overrides_t * overrides) {
    try {
        std::lock_guard<std::mutex> lock(g_runtime_overrides_mutex);
        g_runtime_overrides = sandrune_mobile_tune_overrides_t{};
        if (overrides) {
            g_runtime_overrides.kv_mode            = overrides->kv_mode;
            g_runtime_overrides.requested_ctx      = overrides->requested_ctx;
            g_runtime_overrides.requested_batch    = overrides->requested_batch;
            g_runtime_overrides.requested_threads  = overrides->requested_threads;
            g_runtime_overrides.early_submit_mode  = overrides->early_submit_mode;
            g_runtime_overrides.reuse_history_mode = overrides->reuse_history_mode;
        }
    } catch (...) {
    }
}

SANDRUNE_IOS_API sandrune_ios_sampler_config_t sandrune_ios_default_sampler_config(void) {
    const sandrune_mobile_sampler_params_t d = sandrune_mobile_default_sampler_params();
    sandrune_ios_sampler_config_t cfg{};
    cfg.top_k             = d.top_k;
    cfg.min_p             = d.min_p;
    cfg.penalty_last_n    = d.penalty_last_n;
    cfg.repeat_penalty    = d.repeat_penalty;
    cfg.frequency_penalty = d.frequency_penalty;
    cfg.presence_penalty  = d.presence_penalty;
    return cfg;
}

SANDRUNE_IOS_API void sandrune_ios_set_sampler_config(const sandrune_ios_sampler_config_t * config) {
    try {
        std::lock_guard<std::mutex> lock(g_sampler_config_mutex);
        sandrune_mobile_sampler_params_t next = sandrune_mobile_default_sampler_params();
        if (config) {
            next.top_k             = config->top_k;
            next.min_p             = config->min_p;
            next.penalty_last_n    = config->penalty_last_n;
            next.repeat_penalty    = config->repeat_penalty;
            next.frequency_penalty = config->frequency_penalty;
            next.presence_penalty  = config->presence_penalty;
        }
        g_sampler_config = sandrune_mobile_sanitize_sampler_params(next);
    } catch (...) {
    }
}

SANDRUNE_IOS_API size_t sandrune_ios_last_tune_summary(
    const sandrune_ios_ctx_t * ctx,
    char                     * out_buffer,
    size_t                     out_buffer_size) {
    try {
        if (!out_buffer || out_buffer_size == 0U) {
            return 0U;
        }
        out_buffer[0] = '\0';
        if (!ctx) {
            return 0U;
        }
        const size_t n = std::min<size_t>(ctx->tune_summary.size(), out_buffer_size - 1U);
        if (n > 0U) {
            std::memcpy(out_buffer, ctx->tune_summary.data(), n);
        }
        out_buffer[n] = '\0';
        return ctx->tune_summary.size();
    } catch (...) {
        return 0U;
    }
}

SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_format_chat(
    const sandrune_ios_ctx_t          * ctx,
    const sandrune_ios_chat_message_t * messages,
    size_t                              n_messages,
    int32_t                             add_assistant_prefix,
    char                              * out_buffer,
    size_t                              out_buffer_size,
    size_t                            * out_bytes_written) {
    try {
        if (!ctx || !ctx->model || !messages || n_messages == 0U || !out_buffer || out_buffer_size == 0U) {
            return SANDRUNE_IOS_ERR_INVALID_ARG;
        }
        if (out_bytes_written) {
            *out_bytes_written = 0U;
        }
        out_buffer[0] = '\0';

        std::vector<llama_chat_message> llama_msgs;
        llama_msgs.reserve(n_messages);
        for (size_t i = 0; i < n_messages; ++i) {
            llama_chat_message m{};
            m.role    = (messages[i].role && messages[i].role[0] != '\0') ? messages[i].role : "user";
            m.content = messages[i].content ? messages[i].content : "";
            llama_msgs.push_back(m);
        }

        std::string formatted;
        const char * tmpl = llama_model_chat_template(ctx->model, nullptr);
        if (tmpl != nullptr && tmpl[0] != '\0') {
            const int32_t need = llama_chat_apply_template(
                tmpl,
                llama_msgs.data(),
                llama_msgs.size(),
                add_assistant_prefix != 0,
                nullptr,
                0);
            if (need > 0 && need < 4 * 1024 * 1024) {
                std::vector<char> buf(static_cast<size_t>(need) + 1U, '\0');
                const int32_t got = llama_chat_apply_template(
                    tmpl,
                    llama_msgs.data(),
                    llama_msgs.size(),
                    add_assistant_prefix != 0,
                    buf.data(),
                    static_cast<int32_t>(buf.size()));
                if (got > 0 && static_cast<size_t>(got) <= buf.size()) {
                    formatted.assign(buf.data(), static_cast<size_t>(got));
                }
            }
        }
        if (formatted.empty()) {
            formatted = format_chatml_fallback(messages, n_messages, add_assistant_prefix != 0);
        }

        if (out_bytes_written) {
            *out_bytes_written = formatted.size();
        }
        if (formatted.size() >= out_buffer_size) {
            const size_t copy_len = out_buffer_size - 1U;
            if (copy_len > 0U) {
                std::memcpy(out_buffer, formatted.data(), copy_len);
            }
            out_buffer[copy_len] = '\0';
            return SANDRUNE_IOS_ERR_BUFFER_TOO_SMALL;
        }
        if (!formatted.empty()) {
            std::memcpy(out_buffer, formatted.data(), formatted.size());
        }
        out_buffer[formatted.size()] = '\0';
        return SANDRUNE_IOS_OK;
    } catch (...) {
        if (out_buffer && out_buffer_size > 0U) {
            out_buffer[0] = '\0';
        }
        return SANDRUNE_IOS_ERR_INTERNAL;
    }
}

} // extern "C"
