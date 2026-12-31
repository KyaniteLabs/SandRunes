#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <TargetConditionals.h>

#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
#include <os/proc.h>
#endif

#include "sandrune_ios.h"
#include "llama.h"
#include "llama-ext.h"
#include "../../common/sandrune_mobile_autotune.h"
#include "../../common/sandrune_mobile_reasoning_budget.h"
#include "../../common/sandrune_mobile_sampler.h"
#include "ThermalGate.hpp"

#if defined(SANDRUNE_IOS_HAS_JINJA)
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "json.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <sys/stat.h>
#include <vector>

struct sandrune_ios_ctx {
    std::vector<llama_token> committed;
    sandrune_ios_timing_t timing{};
    sandrune_mobile_tune_plan_t tune_plan{};
    std::string tune_summary;
    bool lfm_chat = false;
    bool reuse_history = false;
    bool early_submit = false;
    llama_model * model = nullptr;
    llama_context * lctx = nullptr;
    uint32_t n_ctx = 0;
    uint32_t n_batch = 0;
    std::mutex mu;
};

namespace {

double ticks() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::atomic<int> g_cached_thermal_state{-1};
static std::atomic<bool> g_gate_cooling{false};

int heat_check(int override_state = -2) {
    static std::mutex mutex;
    static ThermalGate gate;
    std::lock_guard<std::mutex> lock(mutex);
    const int state = (override_state == -2) ? int(NSProcessInfo.processInfo.thermalState) : override_state;
    g_cached_thermal_state.store(state, std::memory_order_release);
    const int wait_s = gate.check(state, ticks());
    g_gate_cooling.store(wait_s != 0, std::memory_order_release);
    return wait_s;
}

bool probe_apple_gpu_family7_plus() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device != nil) {
            if (@available(iOS 16.0, *)) return [device supportsFamily:MTLGPUFamilyApple7] ? true : false;
        }
    }
    return false;
}

ggml_type map_mobile_kv_type(int32_t kv_mode) {
    if (kv_mode == SANDRUNE_MOBILE_KV_Q4_0) return GGML_TYPE_Q4_0;
    if (kv_mode == SANDRUNE_MOBILE_KV_Q8_0) return GGML_TYPE_Q8_0;
    return GGML_TYPE_F16;
}

struct GlobalState {
    std::once_flag backend_once;
    std::mutex init_mu;
    std::mutex cfg_mu;
    sandrune_mobile_tune_overrides_t overrides{};
    sandrune_mobile_sampler_params_t sampler = sandrune_mobile_default_sampler_params();
    int32_t reasoning_budget = -1;
};

GlobalState & global_state() {
    static GlobalState s;
    return s;
}

extern "C" int sandrune_ios_set_decode_scope(int enabled);
struct DecodeSubmission {
    int previous;
    explicit DecodeSubmission(bool enabled) : previous(sandrune_ios_set_decode_scope(enabled)) {}
    ~DecodeSubmission() { sandrune_ios_set_decode_scope(previous); }
};

template <typename T, void (*FreeFn)(T *)>
struct ScopedPtr {
    T * ptr = nullptr;
    explicit ScopedPtr(T * p) : ptr(p) {}
    ~ScopedPtr() { if (ptr) FreeFn(ptr); }
    ScopedPtr(const ScopedPtr &) = delete;
    ScopedPtr & operator=(const ScopedPtr &) = delete;
};

uint64_t sat_add(uint64_t a, uint64_t b) { return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b); }
uint64_t sat_mul(uint64_t a, uint64_t b) { return (!a || !b) ? 0ULL : ((a > UINT64_MAX / b) ? UINT64_MAX : (a * b)); }

uint64_t compute_effective_limit(uint64_t physical, uint64_t jetsam, uint64_t metal_ws, bool jetsam_queried) {
    if (jetsam_queried && jetsam == 0ULL) return 0ULL;
    if (jetsam > 0ULL && metal_ws > 0ULL) return std::min(jetsam, metal_ws);
    if (jetsam > 0ULL) return jetsam;
    if (metal_ws > 0ULL) return metal_ws;
    return (physical / 10ULL) * 6ULL;
}

sandrune_ios_status_t stat_regular_file_size(const char * path, uint64_t * out_size) {
    if (!path || !*path || !out_size) return SANDRUNE_IOS_ERR_INVALID_ARG;
    struct stat st{};
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return SANDRUNE_IOS_ERR_FILE_NOT_FOUND;
    *out_size = static_cast<uint64_t>(st.st_size);
    return SANDRUNE_IOS_OK;
}

bool query_platform_memory(uint64_t * out_physical, uint64_t * out_jetsam, uint64_t * out_metal_ws) {
    bool jetsam_queried = false;
    uint64_t physical = 0, jetsam = 0, metal_ws = 0;
    @autoreleasepool {
        physical = static_cast<uint64_t>([NSProcessInfo processInfo].physicalMemory);
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        if (@available(iOS 13.0, *)) {
            jetsam = static_cast<uint64_t>(os_proc_available_memory());
            jetsam_queried = true;
        }
#endif
        if (id<MTLDevice> device = MTLCreateSystemDefaultDevice()) {
            if (@available(iOS 16.0, *)) metal_ws = static_cast<uint64_t>(device.recommendedMaxWorkingSetSize);
        }
    }
    if (out_physical) *out_physical = physical;
    if (out_jetsam) *out_jetsam = jetsam;
    if (out_metal_ws) *out_metal_ws = metal_ws;
    return jetsam_queried;
}

bool fill_batch_tokens(llama_batch_ext * batch, const llama_token * toks, int32_t n, llama_pos pos0, bool emit_last) {
    if (!batch || !toks || n <= 0) return false;
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
        const llama_pos pos = pos0 + i;
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) return false;
    }
    return !emit_last || llama_batch_ext_set_output_logits(batch, n - 1, true);
}

bool append_token_piece(const llama_vocab * vocab, llama_token token, std::string & out) {
    char stack_buf[256];
    const int32_t n = llama_token_to_piece(vocab, token, stack_buf, static_cast<int32_t>(sizeof(stack_buf)), 0, true);
    if (n >= 0) {
        out.append(stack_buf, static_cast<size_t>(n));
        return true;
    }
    if (n == INT32_MIN || -n <= 0) return false;
    std::vector<char> dyn(static_cast<size_t>(-n));
    const int32_t n2 = llama_token_to_piece(vocab, token, dyn.data(), -n, 0, true);
    if (n2 < 0) return false;
    out.append(dyn.data(), static_cast<size_t>(n2));
    return true;
}

sandrune_ios_status_t copy_out_string(const std::string & src, char * buf, size_t buf_size, size_t * out_written) {
    if (out_written) *out_written = src.size();
    if (src.size() >= buf_size) {
        const size_t n = buf_size - 1U;
        if (n > 0U) std::memcpy(buf, src.data(), n);
        buf[n] = '\0';
        return SANDRUNE_IOS_ERR_BUFFER_TOO_SMALL;
    }
    if (!src.empty()) std::memcpy(buf, src.data(), src.size());
    buf[src.size()] = '\0';
    return SANDRUNE_IOS_OK;
}

std::string format_chatml_fallback(const sandrune_ios_chat_message_t * msgs, size_t n, bool add_prefix) {
    std::string out;
    for (size_t i = 0; i < n; ++i) {
        out += "<|im_start|>";
        out += (msgs[i].role && msgs[i].role[0]) ? msgs[i].role : "user";
        out += "\n";
        out += msgs[i].content ? msgs[i].content : "";
        out += "<|im_end|>\n";
    }
    if (add_prefix) out += "<|im_start|>assistant\n";
    return out;
}

std::vector<int32_t> tokenize_literal(const llama_vocab * vocab, const char * text) {
    if (!vocab || !text || !*text) return {};
    const size_t len = std::strlen(text);
    if (len > static_cast<size_t>(INT32_MAX)) return {};
    const int32_t probe = llama_tokenize(vocab, text, static_cast<int32_t>(len), nullptr, 0, false, true);
    if (probe == INT32_MIN || probe >= 0) return {};
    const int32_t n = -probe;
    if (n <= 0) return {};
    std::vector<llama_token> toks(static_cast<size_t>(n));
    const int32_t got = llama_tokenize(vocab, text, static_cast<int32_t>(len), toks.data(), n, false, true);
    if (got <= 0) return {};
    toks.resize(static_cast<size_t>(got));
    return std::vector<int32_t>(toks.begin(), toks.end());
}

std::string token_special_piece(const llama_vocab * vocab, llama_token tok) {
    if (!vocab || tok == LLAMA_TOKEN_NULL) return {};
    std::string out;
    if (!append_token_piece(vocab, tok, out)) return {};
    return out;
}

#if defined(SANDRUNE_IOS_HAS_JINJA)
std::string format_chat_jinja(
    const llama_model * model,
    const char * tmpl,
    const sandrune_ios_chat_message_t * msgs,
    size_t n_messages,
    bool add_prefix,
    bool enable_thinking) {
    try {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const std::string bos_tok = vocab ? token_special_piece(vocab, llama_vocab_bos(vocab)) : std::string();
        const std::string eos_tok = vocab ? token_special_piece(vocab, llama_vocab_eos(vocab)) : std::string();

        common_json vars = common_json::object();
        common_json arr = common_json::array();
        for (size_t i = 0; i < n_messages; ++i) {
            common_json m = common_json::object();
            m["role"] = (msgs[i].role && *msgs[i].role) ? msgs[i].role : "user";
            m["content"] = msgs[i].content ? msgs[i].content : "";
            arr.push_back(std::move(m));
        }
        vars["messages"] = std::move(arr);
        vars["add_generation_prompt"] = add_prefix;
        vars["enable_thinking"] = enable_thinking;

        jinja::lexer lexer;
        auto lexer_res = lexer.tokenize(tmpl);
        auto prog = jinja::parse_from_tokens(lexer_res);
        jinja::context jctx(lexer_res.source);
        jinja::global_from_json(jctx, vars, 0);
        jctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(bos_tok));
        jctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(eos_tok));
        jinja::runtime runtime(jctx);
        return jinja::runtime::gather_string_parts(runtime.execute(prog))->as_string().str();
    } catch (...) {
        return {};
    }
}
#endif

} // namespace

extern "C" {

SANDRUNE_IOS_API int32_t sandrune_ios_heat_wait(void) {
    try {
        static std::once_flag once;
        static id observer = nil;
        static NSOperationQueue * queue = nil;
        std::call_once(once, [] {
            g_cached_thermal_state.store(int(NSProcessInfo.processInfo.thermalState), std::memory_order_release);
            queue = [[NSOperationQueue alloc] init];
            queue.maxConcurrentOperationCount = 1;
            observer = [NSNotificationCenter.defaultCenter
                addObserverForName:NSProcessInfoThermalStateDidChangeNotification
                object:nil queue:queue
                usingBlock:^(NSNotification *) {
                    try { (void) heat_check(); }
                    catch (...) { try { (void) heat_check(-1); } catch (...) {} }
                }];
            (void) observer;
        });
        const bool cooling = g_gate_cooling.load(std::memory_order_acquire);
        const int cached = g_cached_thermal_state.load(std::memory_order_acquire);
        if (cached >= 0 && cached <= 1 && !cooling) return 0;
        return heat_check();
    } catch (...) {
        return SANDRUNE_IOS_ERR_HEAT;
    }
}

SANDRUNE_IOS_API sandrune_ios_config_t sandrune_ios_default_config(void) {
    sandrune_ios_config_t cfg{};
    cfg.context_size = SANDRUNE_IOS_DEFAULT_CONTEXT_SIZE;
    cfg.n_batch = 512U;
    cfg.n_gpu_layers = -1;
    cfg.safety_headroom_bytes = SANDRUNE_IOS_DEFAULT_SAFETY_HEADROOM_BYTES;
    cfg.kv_bytes_per_token = SANDRUNE_IOS_DEFAULT_KV_BYTES_PER_TOKEN;
    return cfg;
}

SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_memory_budget(
    const char * model_path, uint32_t context_size, uint64_t safety_headroom_bytes,
    uint64_t kv_bytes_per_token, sandrune_ios_memory_budget_t * out_budget) {
    try {
        if (!out_budget) return SANDRUNE_IOS_ERR_INVALID_ARG;
        *out_budget = {};
        const uint32_t eff_ctx = context_size ? context_size : SANDRUNE_IOS_DEFAULT_CONTEXT_SIZE;
        const uint64_t eff_hr = safety_headroom_bytes ? safety_headroom_bytes : SANDRUNE_IOS_DEFAULT_SAFETY_HEADROOM_BYTES;
        const uint64_t eff_kv = kv_bytes_per_token ? kv_bytes_per_token : SANDRUNE_IOS_DEFAULT_KV_BYTES_PER_TOKEN;
        uint64_t model_bytes = 0;
        if (model_path && *model_path) {
            const auto st = stat_regular_file_size(model_path, &model_bytes);
            if (st != SANDRUNE_IOS_OK) return st;
        }
        uint64_t phys = 0, jetsam = 0, metal_ws = 0;
        const bool queried = query_platform_memory(&phys, &jetsam, &metal_ws);
        const uint64_t limit = compute_effective_limit(phys, jetsam, metal_ws, queried);
        const uint64_t est_kv = sat_mul(eff_ctx, eff_kv);
        const uint64_t est_total = sat_add(sat_add(model_bytes, est_kv), eff_hr);
        *out_budget = {phys, jetsam, metal_ws, limit, eff_hr, est_kv, model_bytes, est_total, (limit > 0 && est_total <= limit) ? 1 : 0};
        return SANDRUNE_IOS_OK;
    } catch (...) {
        return SANDRUNE_IOS_ERR_INTERNAL;
    }
}

SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_init(
    const sandrune_ios_config_t * config, sandrune_ios_ctx_t ** out_ctx, sandrune_ios_memory_budget_t * out_budget) {
    llama_model * model = nullptr;
    llama_context * lctx = nullptr;
    sandrune_ios_ctx_t * wrapper = nullptr;
    try {
        if (!config || !out_ctx || !config->model_path || !*config->model_path) return SANDRUNE_IOS_ERR_INVALID_ARG;
        *out_ctx = nullptr;
        if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
        const uint32_t eff_ctx = config->context_size ? config->context_size : SANDRUNE_IOS_DEFAULT_CONTEXT_SIZE;
        const uint32_t eff_batch = config->n_batch ? std::min(config->n_batch, eff_ctx) : std::min(eff_ctx, 512U);
        if (config->engram_path && *config->engram_path) {
            uint64_t sz = 0;
            if (auto st = stat_regular_file_size(config->engram_path, &sz); st != SANDRUNE_IOS_OK) return st;
        }
        sandrune_ios_memory_budget_t budget{};
        const auto bst = sandrune_ios_memory_budget(config->model_path, eff_ctx, config->safety_headroom_bytes, config->kv_bytes_per_token, &budget);
        if (out_budget) *out_budget = budget;
        if (bst != SANDRUNE_IOS_OK) return bst;

        sandrune_mobile_tune_overrides_t rt_ov{};
        {
            std::lock_guard<std::mutex> lock(global_state().cfg_mu);
            rt_ov = global_state().overrides;
        }
        if (!budget.fits_in_budget) {
            sandrune_mobile_hw_probe_t pre{};
            pre.effective_mem_limit_bytes = budget.effective_limit_bytes;
            pre.physical_mem_bytes = budget.physical_memory_bytes;
            pre.safety_headroom_bytes = budget.safety_headroom_bytes;
            pre.model_file_bytes = budget.estimated_model_bytes;
            if (!sandrune_mobile_autotune(pre, rt_ov).fits_in_budget) return SANDRUNE_IOS_ERR_OOM_HEADROOM;
        }
        if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
        std::call_once(global_state().backend_once, [] { llama_backend_init(); });

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = (config->n_gpu_layers < 0) ? 999 : config->n_gpu_layers;
        mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
        if (config->engram_path && *config->engram_path) mparams.engram_path = config->engram_path;
        {
            std::lock_guard<std::mutex> init_lock(global_state().init_mu);
            if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
            model = llama_model_load_from_file(config->model_path, mparams);
        }
        if (!model) return SANDRUNE_IOS_ERR_MODEL_LOAD;

        NSUInteger procs = 2;
        uint32_t thermal_lvl = 0;
        @autoreleasepool {
            procs = [NSProcessInfo processInfo].activeProcessorCount;
            const auto ts = [NSProcessInfo processInfo].thermalState;
            thermal_lvl = (ts > NSProcessInfoThermalStateNominal) ? static_cast<uint32_t>(ts) : 0U;
        }
        const int32_t n_head = llama_model_n_head(model);
        const int32_t n_embd = llama_model_n_embd(model);
        const int32_t head_dim = (n_head > 0 && n_embd > 0) ? (n_embd / n_head) : 128;
        sandrune_mobile_hw_probe_t probe{};
        probe.effective_mem_limit_bytes = budget.effective_limit_bytes;
        probe.physical_mem_bytes = budget.physical_memory_bytes;
        probe.safety_headroom_bytes = budget.safety_headroom_bytes;
        probe.cpu_cores = static_cast<uint32_t>(std::max<NSUInteger>(1, procs));
        probe.has_apple_gpu_family7_plus = probe_apple_gpu_family7_plus();
        probe.has_gpu_offload = (mparams.n_gpu_layers > 0);
        probe.thermal_state = thermal_lvl;
        probe.model_file_bytes = budget.estimated_model_bytes;
        probe.model_n_layer = std::max(0, llama_model_n_layer(model));
        probe.model_n_head_kv = std::max(0, llama_model_n_head_kv(model));
        probe.model_head_dim_k = (head_dim > 0) ? static_cast<uint32_t>(head_dim) : 128U;
        probe.model_head_dim_v = probe.model_head_dim_k;
        probe.model_n_ctx_train = std::max(0, llama_model_n_ctx_train(model));
        probe.model_n_swa = std::max(0, llama_model_n_swa(model));
        probe.is_recurrent_or_hybrid = llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
        probe.has_exact_kv_elems = true;
        probe.model_kv_elems_per_tok = llama_model_kv_elems_per_tok(model);
        probe.model_kv_elems_per_tok_swa = llama_model_kv_elems_per_tok_swa(model);

        if (!rt_ov.requested_ctx && config->context_size) rt_ov.requested_ctx = eff_ctx;
        if (!rt_ov.requested_batch && config->n_batch) rt_ov.requested_batch = eff_batch;
        if (!rt_ov.requested_threads && config->n_threads > 0) rt_ov.requested_threads = static_cast<uint32_t>(config->n_threads);
        const auto plan = sandrune_mobile_autotune(probe, rt_ov);
        budget.estimated_kv_cache_bytes = plan.estimated_kv_bytes;
        budget.estimated_total_bytes = plan.estimated_total_bytes;
        budget.fits_in_budget = plan.fits_in_budget ? 1 : 0;
        if (out_budget) *out_budget = budget;
        if (!plan.fits_in_budget) {
            llama_model_free(model);
            return SANDRUNE_IOS_ERR_OOM_HEADROOM;
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = plan.n_ctx;
        cparams.n_batch = plan.n_batch;
        cparams.n_ubatch = plan.n_ubatch;
        cparams.n_threads = static_cast<int32_t>(plan.n_threads);
        cparams.n_threads_batch = static_cast<int32_t>(plan.n_threads);
        cparams.offload_kqv = true;
        cparams.no_perf = true;
        cparams.flash_attn_type = plan.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cparams.type_k = map_mobile_kv_type(plan.kv_type_k);
        cparams.type_v = map_mobile_kv_type(plan.kv_type_v);
        cparams.swa_full = plan.swa_full;
        const bool single_seq_chat = (cparams.n_seq_max == 1 && !cparams.embeddings);
        if (single_seq_chat) cparams.n_outputs_max = plan.n_outputs_max;
        if (sandrune_ios_heat_wait()) { llama_model_free(model); return SANDRUNE_IOS_ERR_HEAT; }
        lctx = llama_init_from_model(model, cparams);
        if (!lctx) { llama_model_free(model); return SANDRUNE_IOS_ERR_CONTEXT_INIT; }
        if (sandrune_ios_heat_wait()) { llama_free(lctx); llama_model_free(model); return SANDRUNE_IOS_ERR_HEAT; }
        wrapper = new (std::nothrow) sandrune_ios_ctx_t();
        if (!wrapper) { llama_free(lctx); llama_model_free(model); return SANDRUNE_IOS_ERR_INTERNAL; }

        char summary[256];
        sandrune_mobile_format_plan_summary(plan, summary, sizeof(summary));
        wrapper->tune_plan = plan;
        wrapper->tune_summary = summary;
        wrapper->lfm_chat = (llama_model_chat_template(model, nullptr) != nullptr);
        wrapper->reuse_history = single_seq_chat && plan.reuse_history;
        wrapper->early_submit = single_seq_chat && plan.early_submit;
        wrapper->model = model;
        wrapper->lctx = lctx;
        wrapper->n_ctx = llama_n_ctx(lctx);
        wrapper->n_batch = llama_n_batch(lctx);
        *out_ctx = wrapper;
        return SANDRUNE_IOS_OK;
    } catch (...) {
        if (wrapper) { wrapper->lctx = nullptr; wrapper->model = nullptr; delete wrapper; }
        if (lctx) llama_free(lctx);
        if (model) llama_model_free(model);
        if (out_ctx) *out_ctx = nullptr;
        return SANDRUNE_IOS_ERR_INTERNAL;
    }
}

SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_generate(
    sandrune_ios_ctx_t * ctx, const char * prompt, int32_t max_tokens, float temperature,
    float top_p, char * out_buffer, size_t out_buffer_size, size_t * out_bytes_written) {
    try {
        if (!ctx || !ctx->model || !ctx->lctx || !prompt || !out_buffer || !out_buffer_size || max_tokens <= 0) return SANDRUNE_IOS_ERR_INVALID_ARG;
        if (out_bytes_written) *out_bytes_written = 0;
        out_buffer[0] = '\0';
        const size_t plen = std::strlen(prompt);
        if (!plen || plen > static_cast<size_t>(INT32_MAX)) return SANDRUNE_IOS_ERR_INVALID_ARG;

        std::lock_guard<std::mutex> lock(ctx->mu);
        if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
        ctx->timing = {};
        ctx->timing.start = ticks();
        const llama_vocab * vocab = llama_model_get_vocab(ctx->model);
        if (!vocab) return SANDRUNE_IOS_ERR_INTERNAL;

        llama_memory_t mem = llama_get_memory(ctx->lctx);
        std::vector<llama_token> previous;
        previous.swap(ctx->committed);
        const bool reuse = ctx->reuse_history && mem;
        if (!reuse && mem) llama_memory_clear(mem, true);

        const int32_t probe = llama_tokenize(vocab, prompt, static_cast<int32_t>(plen), nullptr, 0, true, true);
        if (probe == INT32_MIN || probe >= 0) return SANDRUNE_IOS_ERR_TOKENIZE;
        const int32_t n_prompt = -probe;
        if (n_prompt <= 0 || static_cast<uint32_t>(n_prompt) >= ctx->n_ctx) return SANDRUNE_IOS_ERR_TOKENIZE;
        std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt));
        const int32_t tokenized = llama_tokenize(vocab, prompt, static_cast<int32_t>(plen), prompt_tokens.data(), n_prompt, true, true);
        if (tokenized < 0) return SANDRUNE_IOS_ERR_TOKENIZE;

        ScopedPtr<llama_batch_ext, llama_batch_ext_free> batch(llama_batch_ext_init(ctx->lctx));
        if (!batch.ptr) return SANDRUNE_IOS_ERR_INTERNAL;
        int reused = 0;
        if (reuse) {
            const size_t lcp = sandrune_mobile_lcp_reuse(previous.data(), previous.size(), prompt_tokens.data(), size_t(tokenized));
            const llama_pos pmin = (lcp > 0U) ? llama_memory_seq_pos_min(mem, 0) : -1;
            const llama_pos pmax = (lcp > 0U) ? llama_memory_seq_pos_max(mem, 0) : -1;
            if (lcp > 0U && pmin == 0 && pmax >= llama_pos(lcp - 1U) &&
                (pmax == llama_pos(lcp - 1U) || llama_memory_seq_rm(mem, 0, llama_pos(lcp), -1))) {
                reused = int(lcp);
            } else {
                llama_memory_clear(mem, true);
            }
        }
        ctx->timing.prompt = tokenized;
        ctx->timing.skipped = reused;
        const int32_t step_limit = static_cast<int32_t>(std::max<uint32_t>(1U, ctx->n_batch));
        llama_pos n_pos = reused;
        for (int32_t off = reused; off < tokenized; off += step_limit) {
            if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
            const int32_t chunk = std::min(step_limit, tokenized - off);
            if (!fill_batch_tokens(batch.ptr, prompt_tokens.data() + off, chunk, n_pos, off + chunk >= tokenized) ||
                llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, batch.ptr) != 0) return SANDRUNE_IOS_ERR_DECODE;
            n_pos += chunk;
        }

        sandrune_mobile_sampler_params_t sparams{};
        int32_t reasoning_budget = -1;
        {
            std::lock_guard<std::mutex> cfg_lock(global_state().cfg_mu);
            sparams = global_state().sampler;
            reasoning_budget = global_state().reasoning_budget;
        }
        sparams.temperature = temperature;
        sparams.top_p = top_p;
        sparams.seed = LLAMA_DEFAULT_SEED;
        sparams = sandrune_mobile_sanitize_sampler_params(sparams);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        ScopedPtr<llama_sampler, llama_sampler_free> sampler(sandrune_mobile_build_sampler_chain(n_vocab, sparams));
        if (!sampler.ptr) return SANDRUNE_IOS_ERR_INTERNAL;
        sandrune_mobile_accept_prompt_tokens(sampler.ptr, prompt_tokens.data(), tokenized, sparams.penalty_last_n);

        sandrune_mobile_reasoning_budget_t rb;
        if (reasoning_budget >= 0) {
            const auto start_think = tokenize_literal(vocab, "<think>");
            const auto end_think = tokenize_literal(vocab, "</think>");
            auto close_seq = tokenize_literal(vocab, "\n</think>\n");
            if (close_seq.empty()) close_seq = end_think;
            rb.init(reasoning_budget, {start_think}, {end_think}, close_seq);
            for (int32_t i = 0; i < tokenized; ++i) {
                rb.accept_prompt_token(prompt_tokens[static_cast<size_t>(i)]);
            }
        }

        std::string generated;
        generated.reserve(std::min<size_t>(static_cast<size_t>(max_tokens) * 4U, 65536U));
        for (int32_t gen = 0; gen < max_tokens; ++gen) {
            if (sandrune_ios_heat_wait()) return SANDRUNE_IOS_ERR_HEAT;
            llama_token tok = LLAMA_TOKEN_NULL;
            if (rb.is_forcing()) {
                const llama_token forced = rb.next_forced_token();
                if (forced >= 0 && forced < n_vocab) {
                    tok = forced;
                    llama_sampler_accept(sampler.ptr, tok);
                }
            }
            if (tok == LLAMA_TOKEN_NULL) {
                tok = llama_sampler_sample(sampler.ptr, ctx->lctx, -1);
            }
            if (llama_vocab_is_eog(vocab, tok)) break;
            ctx->timing.last = ticks();
            if (ctx->timing.count++ == 0) ctx->timing.first = ctx->timing.last;
            if (!append_token_piece(vocab, tok, generated)) return SANDRUNE_IOS_ERR_DECODE;
            rb.accept_generated_token(tok, sandrune_mobile_utf8_tail_is_complete(generated.data(), generated.size()));
            if (static_cast<uint32_t>(n_pos + 1) >= ctx->n_ctx || gen + 1 >= max_tokens) break;
            DecodeSubmission sub(ctx->early_submit);
            if (!fill_batch_tokens(batch.ptr, &tok, 1, n_pos, true) ||
                llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, batch.ptr) != 0) return SANDRUNE_IOS_ERR_DECODE;
            if (reuse) prompt_tokens.push_back(tok);
            ++n_pos;
        }
        const auto st = copy_out_string(generated, out_buffer, out_buffer_size, out_bytes_written);
        if (st == SANDRUNE_IOS_OK && reuse) ctx->committed.swap(prompt_tokens);
        return st;
    } catch (...) {
        if (out_bytes_written) *out_bytes_written = 0;
        if (out_buffer && out_buffer_size > 0) out_buffer[0] = '\0';
        return SANDRUNE_IOS_ERR_INTERNAL;
    }
}

SANDRUNE_IOS_API void sandrune_ios_free(sandrune_ios_ctx_t * ctx) {
    if (!ctx) return;
    try {
        {
            std::lock_guard<std::mutex> lock(ctx->mu);
            if (ctx->lctx) { llama_free(ctx->lctx); ctx->lctx = nullptr; }
            if (ctx->model) { llama_model_free(ctx->model); ctx->model = nullptr; }
        }
        delete ctx;
    } catch (...) {}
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
    } catch (...) { return {}; }
}

SANDRUNE_IOS_API int32_t sandrune_ios_lfm_chat(const sandrune_ios_ctx_t * ctx) {
    try { return ctx && ctx->lfm_chat; } catch (...) { return 0; }
}

SANDRUNE_IOS_API void sandrune_ios_reset_history(sandrune_ios_ctx_t * ctx) {
    try {
        if (!ctx) return;
        std::lock_guard<std::mutex> lock(ctx->mu);
        ctx->committed.clear();
    } catch (...) {}
}

SANDRUNE_IOS_API void sandrune_ios_set_runtime_overrides(const sandrune_ios_tune_overrides_t * ov) {
    try {
        std::lock_guard<std::mutex> lock(global_state().cfg_mu);
        global_state().overrides = ov
            ? sandrune_mobile_tune_overrides_t{ov->kv_mode, ov->requested_ctx, ov->requested_batch, ov->requested_threads, ov->early_submit_mode, ov->reuse_history_mode}
            : sandrune_mobile_tune_overrides_t{};
    } catch (...) {}
}

SANDRUNE_IOS_API sandrune_ios_sampler_config_t sandrune_ios_default_sampler_config(void) {
    const auto d = sandrune_mobile_default_sampler_params();
    return {d.top_k, d.min_p, d.penalty_last_n, d.repeat_penalty, d.frequency_penalty, d.presence_penalty};
}

SANDRUNE_IOS_API void sandrune_ios_set_sampler_config(const sandrune_ios_sampler_config_t * cfg) {
    try {
        std::lock_guard<std::mutex> lock(global_state().cfg_mu);
        auto next = sandrune_mobile_default_sampler_params();
        if (cfg) {
            next.top_k = cfg->top_k;
            next.min_p = cfg->min_p;
            next.penalty_last_n = cfg->penalty_last_n;
            next.repeat_penalty = cfg->repeat_penalty;
            next.frequency_penalty = cfg->frequency_penalty;
            next.presence_penalty = cfg->presence_penalty;
        }
        global_state().sampler = sandrune_mobile_sanitize_sampler_params(next);
    } catch (...) {}
}

SANDRUNE_IOS_API int32_t sandrune_ios_default_reasoning_budget(void) {
    return -1;
}

SANDRUNE_IOS_API void sandrune_ios_set_reasoning_budget(int32_t max_reasoning_tokens) {
    try {
        std::lock_guard<std::mutex> lock(global_state().cfg_mu);
        global_state().reasoning_budget = (max_reasoning_tokens < 0) ? -1 : max_reasoning_tokens;
    } catch (...) {}
}

SANDRUNE_IOS_API size_t sandrune_ios_last_tune_summary(const sandrune_ios_ctx_t * ctx, char * buf, size_t buf_size) {
    try {
        if (!buf || !buf_size) return 0U;
        buf[0] = '\0';
        if (!ctx) return 0U;
        const size_t n = std::min(ctx->tune_summary.size(), buf_size - 1U);
        if (n > 0U) std::memcpy(buf, ctx->tune_summary.data(), n);
        buf[n] = '\0';
        return ctx->tune_summary.size();
    } catch (...) { return 0U; }
}

SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_format_chat(
    const sandrune_ios_ctx_t * ctx, const sandrune_ios_chat_message_t * messages, size_t n_messages,
    int32_t add_assistant_prefix, char * out_buffer, size_t out_buffer_size, size_t * out_bytes_written) {
    try {
        if (!ctx || !ctx->model || !messages || !n_messages || !out_buffer || !out_buffer_size) return SANDRUNE_IOS_ERR_INVALID_ARG;
        if (out_bytes_written) *out_bytes_written = 0U;
        out_buffer[0] = '\0';
        int32_t reasoning_budget = -1;
        {
            std::lock_guard<std::mutex> lock(global_state().cfg_mu);
            reasoning_budget = global_state().reasoning_budget;
        }
        std::vector<llama_chat_message> msgs;
        msgs.reserve(n_messages);
        for (size_t i = 0; i < n_messages; ++i) {
            msgs.push_back({(messages[i].role && *messages[i].role) ? messages[i].role : "user", messages[i].content ? messages[i].content : ""});
        }
        std::string formatted;
        if (const char * tmpl = llama_model_chat_template(ctx->model, nullptr); tmpl && *tmpl) {
#if defined(SANDRUNE_IOS_HAS_JINJA)
            formatted = format_chat_jinja(
                ctx->model, tmpl, messages, n_messages,
                add_assistant_prefix != 0, reasoning_budget != 0);
#endif
            if (formatted.empty()) {
                const int32_t need = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), add_assistant_prefix != 0, nullptr, 0);
                if (need > 0 && need < 4 * 1024 * 1024) {
                    std::vector<char> buf(static_cast<size_t>(need) + 1U, '\0');
                    const int32_t got = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), add_assistant_prefix != 0, buf.data(), static_cast<int32_t>(buf.size()));
                    if (got > 0 && static_cast<size_t>(got) <= buf.size()) formatted.assign(buf.data(), static_cast<size_t>(got));
                }
            }
        }
        if (formatted.empty()) formatted = format_chatml_fallback(messages, n_messages, add_assistant_prefix != 0);
        return copy_out_string(formatted, out_buffer, out_buffer_size, out_bytes_written);
    } catch (...) {
        if (out_buffer && out_buffer_size > 0U) out_buffer[0] = '\0';
        return SANDRUNE_IOS_ERR_INTERNAL;
    }
}

} // extern "C"
