// Sandrune Android JNI bridge (C++17, RAII lifetime safety, bounds-checked, low-memory guarded).
#include <jni.h>
#include "llama.h"
#include "../../common/sandrune_mobile_autotune.h"
#include "../../common/sandrune_mobile_sampler.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef __ANDROID__
#include <android/log.h>
#endif

namespace {

constexpr int32_t kMinCtxSize = 64;
constexpr int32_t kMaxCtxSize = 131072;
constexpr int32_t kMinGpuLayers = 0;
constexpr int32_t kMaxGpuLayers = 1024;
constexpr int32_t kMinMaxTokens = 1;
constexpr int32_t kMaxMaxTokens = 16384;
constexpr size_t kMaxPromptBytes = 1024u * 1024u;
constexpr size_t kMaxPathBytes = 4096u;
constexpr uint64_t kDefaultMinHeadroomMiB = 512u;
constexpr uint64_t kMinHeadroomFloorMiB = 128u;
constexpr uint64_t kMaxHeadroomCeilMiB = 4096u;

void log_error(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
#ifdef __ANDROID__
    __android_log_vprint(ANDROID_LOG_ERROR, "SandruneJNI", fmt, args);
#else
    std::vfprintf(stderr, fmt, args);
    std::fputc('\n', stderr);
#endif
    va_end(args);
}

bool has_control_chars(const std::string& s) {
    return std::any_of(s.begin(), s.end(), [](unsigned char c) { return c < 0x20u || c == 0x7Fu; });
}

void throw_java(JNIEnv* env, const char* cls, const char* msg) noexcept {
    if (!env || env->ExceptionCheck()) return;
    if (jclass ex = env->FindClass(cls)) {
        env->ThrowNew(ex, msg ? msg : "Native exception");
        env->DeleteLocalRef(ex);
    }
}

void throw_java(JNIEnv* env, const char* cls, const std::string& msg) noexcept {
    throw_java(env, cls, msg.c_str());
}

jlong fail_long(JNIEnv* env, const char* cls, const char* msg) noexcept {
    throw_java(env, cls, msg);
    return 0;
}

jstring fail_str(JNIEnv* env, const char* cls, const char* msg) noexcept {
    throw_java(env, cls, msg);
    return nullptr;
}

std::vector<jchar> utf8_to_utf16(const char* data, size_t len) {
    std::vector<jchar> out;
    out.reserve(len);
    constexpr jchar kRepl = static_cast<jchar>(0xFFFDu);
    auto is_cont = [&](size_t idx) { return idx < len && (static_cast<unsigned char>(data[idx]) & 0xC0u) == 0x80u; };
    for (size_t i = 0; i < len;) {
        const unsigned char b0 = static_cast<unsigned char>(data[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<jchar>(b0));
            ++i;
            continue;
        }
        if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u && is_cont(i + 1)) {
            const uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(data[i + 1]) & 0x3Fu);
            out.push_back(static_cast<jchar>(cp));
            i += 2;
            continue;
        }
        if ((b0 & 0xF0u) == 0xE0u && is_cont(i + 1) && is_cont(i + 2)) {
            const uint32_t cp = ((b0 & 0x0Fu) << 12) |
                                ((static_cast<unsigned char>(data[i + 1]) & 0x3Fu) << 6) |
                                (static_cast<unsigned char>(data[i + 2]) & 0x3Fu);
            if (cp >= 0x0800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                out.push_back(static_cast<jchar>(cp));
                i += 3;
                continue;
            }
        }
        if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u && is_cont(i + 1) && is_cont(i + 2) && is_cont(i + 3)) {
            const uint32_t cp = ((b0 & 0x07u) << 18) |
                                ((static_cast<unsigned char>(data[i + 1]) & 0x3Fu) << 12) |
                                ((static_cast<unsigned char>(data[i + 2]) & 0x3Fu) << 6) |
                                (static_cast<unsigned char>(data[i + 3]) & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                const uint32_t adj = cp - 0x10000u;
                out.push_back(static_cast<jchar>(0xD800u + (adj >> 10)));
                out.push_back(static_cast<jchar>(0xDC00u + (adj & 0x3FFu)));
                i += 4;
                continue;
            }
        }
        out.push_back(kRepl);
        ++i;
    }
    return out;
}

jstring make_jstring(JNIEnv* env, const std::string& utf8) {
    if (!env) return nullptr;
    if (utf8.empty()) {
        const jchar empty = 0;
        return env->NewString(&empty, 0);
    }
    const auto utf16 = utf8_to_utf16(utf8.data(), utf8.size());
    if (utf16.size() > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        throw_java(env, "java/lang/RuntimeException", "Generated UTF-16 string exceeds JNI jsize limit");
        return nullptr;
    }
    return env->NewString(utf16.data(), static_cast<jsize>(utf16.size()));
}

class ScopedJniUtfChars {
public:
    ScopedJniUtfChars(JNIEnv* env, jstring s) : env_(env), s_(s) {
        if (env_ && s_) {
            chars_ = env_->GetStringUTFChars(s_, nullptr);
            if (chars_) {
                const jsize n = env_->GetStringUTFLength(s_);
                if (n >= 0) {
                    len_ = static_cast<size_t>(n);
                    ok_ = true;
                }
            }
        }
    }
    ScopedJniUtfChars(const ScopedJniUtfChars&) = delete;
    ScopedJniUtfChars& operator=(const ScopedJniUtfChars&) = delete;
    ~ScopedJniUtfChars() { if (env_ && s_ && chars_) env_->ReleaseStringUTFChars(s_, chars_); }
    bool valid() const { return ok_; }
    std::string str() const { return ok_ ? std::string(chars_, len_) : std::string(); }

private:
    JNIEnv* env_ = nullptr;
    jstring s_ = nullptr;
    const char* chars_ = nullptr;
    size_t len_ = 0;
    bool ok_ = false;
};

struct MemInfoSnapshot {
    bool ok = false;
    bool has_mem_available = false;
    uint64_t mem_total_kib = 0;
    uint64_t mem_available_kib = 0;
    uint64_t mem_free_kib = 0;
    uint64_t swap_total_kib = 0;
    uint64_t swap_free_kib = 0;
    uint64_t total_mib() const { return mem_total_kib / 1024u; }
    uint64_t avail_mib() const { return mem_available_kib / 1024u; }
};

bool parse_meminfo_kib(const char* line, size_t line_len, const char* key, uint64_t& out) {
    const size_t klen = std::strlen(key);
    if (line_len <= klen || std::memcmp(line, key, klen) != 0) return false;
    const char* p = line + klen;
    const char* end_line = line + line_len;
    while (p < end_line && (*p == ' ' || *p == '\t')) ++p;
    if (p >= end_line || !std::isdigit(static_cast<unsigned char>(*p))) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(p, &end, 10);
    if (errno == ERANGE || end == p) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

MemInfoSnapshot read_proc_meminfo() {
    static std::mutex cache_mu;
    static std::chrono::steady_clock::time_point cache_ts{};
    static MemInfoSnapshot cache_val{};
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (cache_val.ok && (now - cache_ts) < std::chrono::milliseconds(250)) return cache_val;
    }
    MemInfoSnapshot s;
    const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return s;
    char buf[4096];
    size_t total = 0;
    while (total < sizeof(buf) - 1U) {
        const ssize_t n = ::read(fd, buf + total, sizeof(buf) - 1U - total);
        if (n > 0) {
            total += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    ::close(fd);
    buf[total] = '\0';
    static const struct {
        const char* key;
        uint64_t MemInfoSnapshot::* field;
        bool MemInfoSnapshot::* flag;
    } fields[] = {
        { "MemTotal:", &MemInfoSnapshot::mem_total_kib, &MemInfoSnapshot::ok },
        { "MemAvailable:", &MemInfoSnapshot::mem_available_kib, &MemInfoSnapshot::has_mem_available },
        { "MemFree:", &MemInfoSnapshot::mem_free_kib, nullptr },
        { "SwapTotal:", &MemInfoSnapshot::swap_total_kib, nullptr },
        { "SwapFree:", &MemInfoSnapshot::swap_free_kib, nullptr },
    };
    unsigned found_mask = 0U;
    for (size_t pos = 0; pos < total && found_mask != 0x1FU;) {
        const char* line = buf + pos;
        const char* nl = static_cast<const char*>(std::memchr(line, '\n', total - pos));
        const size_t line_len = nl ? static_cast<size_t>(nl - line) : (total - pos);
        pos += line_len + (nl ? 1U : 0U);
        uint64_t v = 0;
        for (size_t i = 0; i < 5U; ++i) {
            if ((found_mask & (1U << i)) != 0U) continue;
            if (parse_meminfo_kib(line, line_len, fields[i].key, v)) {
                s.*(fields[i].field) = v;
                if (fields[i].flag) s.*(fields[i].flag) = true;
                found_mask |= (1U << i);
                break;
            }
        }
    }
    if (!s.has_mem_available && s.mem_free_kib > 0) s.mem_available_kib = s.mem_free_kib;
    if (s.ok) {
        std::lock_guard<std::mutex> lock(cache_mu);
        cache_val = s;
        cache_ts = now;
    }
    return s;
}

uint64_t get_min_headroom_mib() {
    const char* env_val = std::getenv("SANDRUNE_ANDROID_MIN_MEM_MIB");
    if (!env_val) return kDefaultMinHeadroomMiB;
    if (!*env_val || !std::isdigit(static_cast<unsigned char>(env_val[0]))) {
        log_error("get_min_headroom_mib: ignoring invalid SANDRUNE_ANDROID_MIN_MEM_MIB='%s' (using default %llu MiB)",
                  env_val, static_cast<unsigned long long>(kDefaultMinHeadroomMiB));
        return kDefaultMinHeadroomMiB;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env_val, &end, 10);
    if (errno != 0 || end == env_val || *end != '\0') {
        log_error("get_min_headroom_mib: ignoring malformed SANDRUNE_ANDROID_MIN_MEM_MIB='%s' (using default %llu MiB)",
                  env_val, static_cast<unsigned long long>(kDefaultMinHeadroomMiB));
        return kDefaultMinHeadroomMiB;
    }
    const uint64_t clamped = std::clamp<uint64_t>(parsed, kMinHeadroomFloorMiB, kMaxHeadroomCeilMiB);
    if (clamped != static_cast<uint64_t>(parsed)) {
        log_error("get_min_headroom_mib: clamping SANDRUNE_ANDROID_MIN_MEM_MIB=%llu to %llu MiB",
                  parsed, static_cast<unsigned long long>(clamped));
    }
    return clamped;
}

template <typename T, void (*FreeFn)(T*)>
struct LlamaDeleter {
    void operator()(T* p) const noexcept { if (p) FreeFn(p); }
};

using LlamaModelDeleter = LlamaDeleter<llama_model, llama_model_free>;
using LlamaContextDeleter = LlamaDeleter<llama_context, llama_free>;
using ModelPtr = std::unique_ptr<llama_model, LlamaModelDeleter>;
using CtxPtr = std::unique_ptr<llama_context, LlamaContextDeleter>;
using SamplerPtr = std::unique_ptr<llama_sampler, LlamaDeleter<llama_sampler, llama_sampler_free>>;
using BatchPtr = std::unique_ptr<llama_batch_ext, LlamaDeleter<llama_batch_ext, llama_batch_ext_free>>;

struct SandruneSession {
    std::mutex mu;
    ModelPtr model;
    CtxPtr ctx;
    SamplerPtr sampler;
    BatchPtr batch;
    std::vector<llama_token> committed;
    sandrune_mobile_tune_plan_t tune_plan{};
    std::string tune_summary;
    sandrune_mobile_sampler_params_t last_sparams{};
    bool has_last_sparams = false;
    bool reuse_history = true;
    int32_t n_ctx = 0;
    int32_t n_batch = 0;
};

bool sampler_params_equal(
    const sandrune_mobile_sampler_params_t& a,
    const sandrune_mobile_sampler_params_t& b) {
    return a.temperature == b.temperature &&
           a.top_k == b.top_k &&
           a.top_p == b.top_p &&
           a.min_p == b.min_p &&
           a.penalty_last_n == b.penalty_last_n &&
           a.repeat_penalty == b.repeat_penalty &&
           a.frequency_penalty == b.frequency_penalty &&
           a.presence_penalty == b.presence_penalty &&
           a.seed == b.seed;
}

struct RuntimeConfig {
    std::mutex mu;
    std::recursive_mutex init_mu;
    sandrune_mobile_tune_overrides_t overrides{};
    sandrune_mobile_sampler_params_t sampler = sandrune_mobile_default_sampler_params();
};

RuntimeConfig& runtime_cfg() {
    static RuntimeConfig cfg;
    return cfg;
}

std::recursive_mutex& env_init_mutex() {
    return runtime_cfg().init_mu;
}

struct SessionRegistry {
    std::mutex mu;
    int64_t next_handle = 1;
    std::unordered_map<jlong, std::shared_ptr<SandruneSession>> sessions;
};

SessionRegistry& session_registry() {
    static SessionRegistry reg;
    return reg;
}

std::shared_ptr<SandruneSession> find_session(jlong handle) {
    if (handle <= 0) return nullptr;
    auto& reg = session_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    auto it = reg.sessions.find(handle);
    return (it == reg.sessions.end()) ? nullptr : it->second;
}

std::once_flag g_backend_init_once;

ggml_type map_kv_type(int32_t kv_mode) {
    if (kv_mode == SANDRUNE_MOBILE_KV_Q4_0) return GGML_TYPE_Q4_0;
    if (kv_mode == SANDRUNE_MOBILE_KV_Q8_0) return GGML_TYPE_Q8_0;
    return GGML_TYPE_F16;
}

uint64_t stat_file_bytes(const std::string& path) {
    struct stat st{};
    return (stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0)
        ? static_cast<uint64_t>(st.st_size) : 0ULL;
}

bool check_headroom(JNIEnv* env, const MemInfoSnapshot& mem, uint64_t min_headroom, const char* phase) {
    if (mem.ok && mem.avail_mib() < min_headroom) {
        std::ostringstream oss;
        oss << "Android low-memory headroom guard triggered " << phase << ": MemAvailable="
            << mem.avail_mib() << " MiB < floor " << min_headroom << " MiB";
        throw_java(env, "java/lang/RuntimeException", oss.str());
        return false;
    }
    return true;
}

bool batch_fill(llama_batch_ext* batch, const llama_token* toks, int32_t n, llama_pos pos0, bool emit_last) {
    if (!batch || !toks || n <= 0) return false;
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
        const llama_pos pos = pos0 + i;
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) return false;
    }
    return !emit_last || llama_batch_ext_set_output_logits(batch, n - 1, true);
}

void log_and_throw_unknown(JNIEnv* env, const char* fn) noexcept {
    log_error("%s: unknown C++ exception", fn);
    throw_java(env, "java/lang/RuntimeException", std::string("Unknown native exception in ") + fn);
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeInit(
    JNIEnv* env, jobject, jstring jModelPath, jint nCtx, jint nGpuLayers, jstring jEngramPath) {
    if (!env) return 0;
    try {
        if (!jModelPath) return fail_long(env, "java/lang/IllegalArgumentException", "modelPath must not be null");
        if (nCtx < kMinCtxSize || nCtx > kMaxCtxSize) return fail_long(env, "java/lang/IllegalArgumentException", "nCtx out of supported bounds [64, 131072]");
        if (nGpuLayers < kMinGpuLayers || nGpuLayers > kMaxGpuLayers) return fail_long(env, "java/lang/IllegalArgumentException", "nGpuLayers out of supported bounds [0, 1024]");

        std::string model_path;
        {
            ScopedJniUtfChars u(env, jModelPath);
            if (!u.valid()) return fail_long(env, "java/lang/RuntimeException", "Failed to read modelPath UTF-8 bytes");
            model_path = u.str();
        }
        if (model_path.empty() || model_path.size() > kMaxPathBytes || has_control_chars(model_path)) {
            return fail_long(env, "java/lang/IllegalArgumentException", "Invalid modelPath");
        }

        std::string engram_path;
        if (jEngramPath) {
            ScopedJniUtfChars u(env, jEngramPath);
            if (!u.valid()) return fail_long(env, "java/lang/RuntimeException", "Failed to read engramPath UTF-8 bytes");
            engram_path = u.str();
            if (engram_path.size() > kMaxPathBytes || has_control_chars(engram_path)) {
                return fail_long(env, "java/lang/IllegalArgumentException", "Invalid engramPath");
            }
        }

        const MemInfoSnapshot mem = read_proc_meminfo();
        const uint64_t min_headroom = get_min_headroom_mib();
        if (!check_headroom(env, mem, min_headroom, "at init")) return 0;

        std::call_once(g_backend_init_once, []() { llama_backend_init(); });
        auto session = std::make_shared<SandruneSession>();
        sandrune_mobile_sampler_params_t init_sparams{};
        {
            std::lock_guard<std::recursive_mutex> init_lock(env_init_mutex());
            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers = static_cast<int32_t>(nGpuLayers);
            if (!engram_path.empty()) mparams.engram_path = engram_path.c_str();
            session->model.reset(llama_model_load_from_file(model_path.c_str(), mparams));
            if (!session->model) {
                log_error("nativeInit: llama_model_load_from_file failed for %s", model_path.c_str());
                throw_java(env, "java/lang/RuntimeException", "Failed to load GGUF model");
                return 0;
            }

            const int32_t n_layer = llama_model_n_layer(session->model.get());
            const int32_t n_head = llama_model_n_head(session->model.get());
            const int32_t n_head_kv = llama_model_n_head_kv(session->model.get());
            const int32_t n_embd = llama_model_n_embd(session->model.get());
            const int32_t head_dim = (n_head > 0 && n_embd > 0) ? (n_embd / n_head) : 128;

            sandrune_mobile_hw_probe_t probe{};
            probe.physical_mem_bytes = mem.ok ? (mem.mem_total_kib * 1024ULL) : 0ULL;
            probe.effective_mem_limit_bytes = mem.ok ? (mem.mem_available_kib * 1024ULL) : 0ULL;
            probe.safety_headroom_bytes = min_headroom * 1024ULL * 1024ULL;
            probe.cpu_cores = std::max<uint32_t>(1U, std::thread::hardware_concurrency());
            probe.has_gpu_offload = (mparams.n_gpu_layers > 0);
            probe.model_file_bytes = stat_file_bytes(model_path);
            probe.model_n_layer = (n_layer > 0) ? static_cast<uint32_t>(n_layer) : 0U;
            probe.model_n_head_kv = (n_head_kv > 0) ? static_cast<uint32_t>(n_head_kv) : 0U;
            probe.model_head_dim_k = (head_dim > 0) ? static_cast<uint32_t>(head_dim) : 128U;
            probe.model_head_dim_v = probe.model_head_dim_k;
            probe.model_n_ctx_train = std::max(0, llama_model_n_ctx_train(session->model.get()));
            probe.model_n_swa = std::max(0, llama_model_n_swa(session->model.get()));
            probe.is_recurrent_or_hybrid = llama_model_is_recurrent(session->model.get()) || llama_model_is_hybrid(session->model.get());

            sandrune_mobile_tune_overrides_t ov{};
            {
                std::lock_guard<std::mutex> lock(runtime_cfg().mu);
                ov = runtime_cfg().overrides;
                init_sparams = runtime_cfg().sampler;
            }
            if (ov.requested_ctx == 0U && nCtx > 0) ov.requested_ctx = static_cast<uint32_t>(nCtx);
            const sandrune_mobile_tune_plan_t plan = sandrune_mobile_autotune(probe, ov);
            char summary[256];
            sandrune_mobile_format_plan_summary(plan, summary, sizeof(summary));
            session->tune_plan = plan;
            session->tune_summary = summary;
            session->reuse_history = plan.reuse_history;

            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx = plan.n_ctx;
            cparams.n_batch = plan.n_batch;
            cparams.n_ubatch = plan.n_ubatch;
            cparams.n_threads = static_cast<int32_t>(plan.n_threads);
            cparams.n_threads_batch = static_cast<int32_t>(plan.n_threads);
            cparams.offload_kqv = (mparams.n_gpu_layers > 0);
            cparams.flash_attn_type = plan.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
            cparams.type_k = map_kv_type(plan.kv_type_k);
            cparams.type_v = map_kv_type(plan.kv_type_v);
            cparams.swa_full = plan.swa_full;
            cparams.n_outputs_max = plan.n_outputs_max;
            cparams.no_perf = true;
            session->ctx.reset(llama_init_from_model(session->model.get(), cparams));
            if (!session->ctx) {
                log_error("nativeInit: llama_init_from_model failed");
                throw_java(env, "java/lang/RuntimeException", "Failed to create llama context");
                return 0;
            }
        }

        const llama_vocab* vocab = llama_model_get_vocab(session->model.get());
        const sandrune_mobile_sampler_params_t sanitized_init = sandrune_mobile_sanitize_sampler_params(init_sparams);
        session->sampler.reset(sandrune_mobile_build_sampler_chain(vocab ? llama_vocab_n_tokens(vocab) : 0, sanitized_init));
        if (!session->sampler) return fail_long(env, "java/lang/RuntimeException", "Failed to create llama sampler");
        session->last_sparams = sanitized_init;
        session->has_last_sparams = true;
        session->batch.reset(llama_batch_ext_init(session->ctx.get()));
        if (!session->batch) return fail_long(env, "java/lang/RuntimeException", "Failed to create llama batch");
        session->n_ctx = static_cast<int32_t>(llama_n_ctx(session->ctx.get()));
        session->n_batch = static_cast<int32_t>(llama_n_batch(session->ctx.get()));
        if (session->n_ctx <= 0 || session->n_batch <= 0) {
            throw_java(env, "java/lang/RuntimeException", "Invalid initialized context dimensions");
            return 0;
        }
        auto& reg = session_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        if (reg.next_handle == std::numeric_limits<int64_t>::max()) {
            throw_java(env, "java/lang/RuntimeException", "Session handle space exhausted");
            return 0;
        }
        const jlong handle = static_cast<jlong>(reg.next_handle++);
        reg.sessions.emplace(handle, std::move(session));
        return handle;
    } catch (const std::exception& e) {
        log_error("nativeInit: C++ exception: %s", e.what());
        throw_java(env, "java/lang/RuntimeException", e.what());
        return 0;
    } catch (...) {
        log_and_throw_unknown(env, "nativeInit");
        return 0;
    }
}

JNIEXPORT jstring JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeGenerate(
    JNIEnv* env, jobject, jlong handle, jstring jPrompt, jint maxTokens) {
    if (!env) return nullptr;
    try {
        if (handle <= 0) return fail_str(env, "java/lang/IllegalArgumentException", "Invalid null or non-positive handle");
        if (!jPrompt) return fail_str(env, "java/lang/IllegalArgumentException", "prompt must not be null");
        if (maxTokens < kMinMaxTokens || maxTokens > kMaxMaxTokens) return fail_str(env, "java/lang/IllegalArgumentException", "maxTokens out of supported bounds [1, 16384]");

        auto session = find_session(handle);
        if (!session) return fail_str(env, "java/lang/IllegalStateException", "Engine handle is closed or unknown");
        std::string prompt;
        {
            ScopedJniUtfChars u(env, jPrompt);
            if (!u.valid()) return fail_str(env, "java/lang/RuntimeException", "Failed to read prompt UTF-8 bytes");
            prompt = u.str();
        }
        if (prompt.size() > kMaxPromptBytes) return fail_str(env, "java/lang/IllegalArgumentException", "Prompt exceeds maximum 1 MiB byte limit");
        if (!check_headroom(env, read_proc_meminfo(), get_min_headroom_mib(), "before generate")) return nullptr;

        std::lock_guard<std::mutex> session_lock(session->mu);
        llama_context* ctx = session->ctx.get();
        const llama_vocab* vocab = llama_model_get_vocab(session->model.get());
        if (!ctx || !vocab || !session->batch || !session->sampler) {
            throw_java(env, "java/lang/IllegalStateException", "Engine session state is uninitialized");
            return nullptr;
        }
        llama_memory_t kv_mem = llama_get_memory(ctx);
        std::vector<llama_token> previous;
        previous.swap(session->committed);
        const bool reuse = session->reuse_history && (kv_mem != nullptr);
        if (!reuse && kv_mem) llama_memory_clear(kv_mem, true);

        const int32_t plen = static_cast<int32_t>(prompt.size());
        const int32_t n_raw = llama_tokenize(vocab, prompt.c_str(), plen, nullptr, 0, true, true);
        if (n_raw == 0) return make_jstring(env, std::string());
        if (n_raw > 0) return fail_str(env, "java/lang/RuntimeException", "Unexpected positive return from token count probe");
        const int64_t n_req = -static_cast<int64_t>(n_raw);
        if (n_req <= 0 || n_req >= static_cast<int64_t>(session->n_ctx)) {
            return fail_str(env, "java/lang/IllegalArgumentException", "Prompt token count exceeds context window");
        }
        std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_req));
        const int32_t n_tok = llama_tokenize(vocab, prompt.c_str(), plen, prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()), true, true);
        if (n_tok < 0) return fail_str(env, "java/lang/RuntimeException", "Failed to tokenize prompt");
        prompt_tokens.resize(static_cast<size_t>(n_tok));
        if (prompt_tokens.empty()) return make_jstring(env, std::string());

        int32_t n_pos = 0;
        const int32_t total_prompt = static_cast<int32_t>(prompt_tokens.size());
        if (reuse) {
            const size_t lcp = sandrune_mobile_lcp_reuse(previous.data(), previous.size(), prompt_tokens.data(), prompt_tokens.size());
            const llama_pos pmin = (lcp > 0U) ? llama_memory_seq_pos_min(kv_mem, 0) : -1;
            const llama_pos pmax = (lcp > 0U) ? llama_memory_seq_pos_max(kv_mem, 0) : -1;
            if (lcp > 0U && pmin == 0 && pmax >= static_cast<llama_pos>(lcp - 1U) &&
                (pmax == static_cast<llama_pos>(lcp - 1U) || llama_memory_seq_rm(kv_mem, 0, static_cast<llama_pos>(lcp), -1))) {
                n_pos = static_cast<int32_t>(lcp);
            } else {
                llama_memory_clear(kv_mem, true);
            }
        }
        while (n_pos < total_prompt) {
            const int32_t chunk = std::min<int32_t>(session->n_batch, total_prompt - n_pos);
            if (!batch_fill(session->batch.get(), prompt_tokens.data() + n_pos, chunk, n_pos, n_pos + chunk == total_prompt)) {
                throw_java(env, "java/lang/RuntimeException", "Failed populating prompt batch");
                return nullptr;
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, session->batch.get()) != 0) {
                throw_java(env, "java/lang/RuntimeException", "Prompt decode failed");
                return nullptr;
            }
            n_pos += chunk;
        }

        sandrune_mobile_sampler_params_t sparams{};
        {
            std::lock_guard<std::mutex> lock(runtime_cfg().mu);
            sparams = sandrune_mobile_sanitize_sampler_params(runtime_cfg().sampler);
        }
        sparams.seed = LLAMA_DEFAULT_SEED;
        if (!session->has_last_sparams || !sampler_params_equal(session->last_sparams, sparams)) {
            SamplerPtr rebuilt(sandrune_mobile_build_sampler_chain(llama_vocab_n_tokens(vocab), sparams));
            if (!rebuilt) return fail_str(env, "java/lang/RuntimeException", "Failed to build per-turn anti-loop sampler");
            session->sampler = std::move(rebuilt);
            session->last_sparams = sparams;
            session->has_last_sparams = true;
        } else {
            llama_sampler_reset(session->sampler.get());
        }
        sandrune_mobile_accept_prompt_tokens(session->sampler.get(), prompt_tokens.data(), total_prompt, sparams.penalty_last_n);

        std::string generated;
        const int32_t max_steps = std::min<int32_t>(static_cast<int32_t>(maxTokens), session->n_ctx - n_pos);
        generated.reserve(std::min<size_t>(static_cast<size_t>(max_steps) * 4U, 65536U));
        for (int32_t step = 0; step < max_steps; ++step) {
            const llama_token tok = llama_sampler_sample(session->sampler.get(), ctx, -1);
            if (llama_vocab_is_eog(vocab, tok)) break;
            char buf[256];
            const int32_t n = llama_token_to_piece(vocab, tok, buf, static_cast<int32_t>(sizeof(buf)), 0, true);
            if (n >= 0) {
                generated.append(buf, static_cast<size_t>(n));
            } else {
                const int64_t need = -static_cast<int64_t>(n);
                if (need > 0 && need <= 4096) {
                    std::string big(static_cast<size_t>(need), '\0');
                    const int32_t got = llama_token_to_piece(vocab, tok, big.data(), static_cast<int32_t>(need), 0, true);
                    if (got > 0) generated.append(big.data(), static_cast<size_t>(got));
                }
            }
            if (step + 1 >= max_steps) break;
            if (!batch_fill(session->batch.get(), &tok, 1, n_pos, true)) return fail_str(env, "java/lang/RuntimeException", "Failed populating decode batch");
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, session->batch.get()) != 0) return fail_str(env, "java/lang/RuntimeException", "Token decode failed");
            if (reuse) prompt_tokens.push_back(tok);
            ++n_pos;
        }
        if (reuse) session->committed.swap(prompt_tokens);
        return make_jstring(env, generated);
    } catch (const std::exception& e) {
        log_error("nativeGenerate: C++ exception: %s", e.what());
        throw_java(env, "java/lang/RuntimeException", e.what());
        return nullptr;
    } catch (...) {
        log_and_throw_unknown(env, "nativeGenerate");
        return nullptr;
    }
}

JNIEXPORT jstring JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeGetMemoryInfo(JNIEnv* env, jobject) {
    if (!env) return nullptr;
    try {
        const MemInfoSnapshot mem = read_proc_meminfo();
        const uint64_t min_headroom = get_min_headroom_mib();
        const bool low_memory = (!mem.ok) || (mem.avail_mib() < min_headroom);
        std::ostringstream oss;
        oss << "{\"ok\":" << (mem.ok ? "true" : "false")
            << ",\"mem_total_kib\":" << mem.mem_total_kib
            << ",\"mem_available_kib\":" << mem.mem_available_kib
            << ",\"mem_free_kib\":" << mem.mem_free_kib
            << ",\"swap_total_kib\":" << mem.swap_total_kib
            << ",\"swap_free_kib\":" << mem.swap_free_kib
            << ",\"mem_total_mib\":" << mem.total_mib()
            << ",\"mem_available_mib\":" << mem.avail_mib()
            << ",\"min_headroom_mib\":" << min_headroom
            << ",\"low_memory\":" << (low_memory ? "true" : "false") << "}";
        return make_jstring(env, oss.str());
    } catch (const std::exception& e) {
        log_error("nativeGetMemoryInfo: C++ exception: %s", e.what());
        throw_java(env, "java/lang/RuntimeException", e.what());
        return nullptr;
    } catch (...) {
        log_and_throw_unknown(env, "nativeGetMemoryInfo");
        return nullptr;
    }
}

JNIEXPORT void JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeSetTuneOverrides(
    JNIEnv*, jobject, jint kvMode, jint requestedCtx, jint requestedBatch, jint requestedThreads, jint reuseHistoryMode) {
    try {
        std::lock_guard<std::mutex> lock(runtime_cfg().mu);
        runtime_cfg().overrides = sandrune_mobile_tune_overrides_t{
            static_cast<int32_t>(kvMode),
            (requestedCtx > 0) ? static_cast<uint32_t>(requestedCtx) : 0U,
            (requestedBatch > 0) ? static_cast<uint32_t>(requestedBatch) : 0U,
            (requestedThreads > 0) ? static_cast<uint32_t>(requestedThreads) : 0U,
            0,
            static_cast<int32_t>(reuseHistoryMode)
        };
    } catch (...) {}
}

JNIEXPORT void JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeSetSamplerConfig(
    JNIEnv*, jobject, jfloat temperature, jint topK, jfloat topP, jfloat minP, jint penaltyLastN, jfloat repeatPenalty, jfloat presencePenalty) {
    try {
        std::lock_guard<std::mutex> lock(runtime_cfg().mu);
        auto next = sandrune_mobile_default_sampler_params();
        next.temperature = temperature;
        next.top_k = topK;
        next.top_p = topP;
        next.min_p = minP;
        next.penalty_last_n = penaltyLastN;
        next.repeat_penalty = repeatPenalty;
        next.presence_penalty = presencePenalty;
        runtime_cfg().sampler = sandrune_mobile_sanitize_sampler_params(next);
    } catch (...) {}
}

JNIEXPORT jstring JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeGetTuneSummary(JNIEnv* env, jobject, jlong handle) {
    if (!env) return nullptr;
    try {
        auto session = find_session(handle);
        return make_jstring(env, session ? session->tune_summary : std::string());
    } catch (...) {
        return make_jstring(env, std::string());
    }
}

JNIEXPORT jstring JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeFormatChat(JNIEnv* env, jobject, jlong handle, jstring jUserMessage) {
    if (!env) return nullptr;
    try {
        auto session = find_session(handle);
        if (!session || !session->model || !jUserMessage) return make_jstring(env, std::string());
        ScopedJniUtfChars u(env, jUserMessage);
        if (!u.valid()) return make_jstring(env, std::string());
        const std::string body = u.str();
        llama_chat_message msg{"user", body.c_str()};
        std::string formatted;
        if (const char* tmpl = llama_model_chat_template(session->model.get(), nullptr); tmpl && *tmpl) {
            const int32_t need = llama_chat_apply_template(tmpl, &msg, 1, true, nullptr, 0);
            if (need > 0 && need < 4 * 1024 * 1024) {
                std::vector<char> buf(static_cast<size_t>(need) + 1U, '\0');
                const int32_t got = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), static_cast<int32_t>(buf.size()));
                if (got > 0 && static_cast<size_t>(got) <= buf.size()) formatted.assign(buf.data(), static_cast<size_t>(got));
            }
        }
        if (formatted.empty()) formatted = "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n";
        return make_jstring(env, formatted);
    } catch (...) {
        return make_jstring(env, std::string());
    }
}

JNIEXPORT void JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeResetHistory(JNIEnv*, jobject, jlong handle) {
    try {
        if (auto session = find_session(handle)) {
            std::lock_guard<std::mutex> lock(session->mu);
            session->committed.clear();
        }
    } catch (...) {}
}

JNIEXPORT void JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeFree(JNIEnv* env, jobject, jlong handle) {
    try {
        if (handle <= 0) return;
        std::shared_ptr<SandruneSession> removed;
        {
            auto& reg = session_registry();
            std::lock_guard<std::mutex> lock(reg.mu);
            if (auto it = reg.sessions.find(handle); it != reg.sessions.end()) {
                removed = std::move(it->second);
                reg.sessions.erase(it);
            }
        }
        removed.reset();
    } catch (const std::exception& e) {
        log_error("nativeFree: C++ exception: %s", e.what());
        throw_java(env, "java/lang/RuntimeException", e.what());
    } catch (...) {
        log_and_throw_unknown(env, "nativeFree");
    }
}

}  // extern "C"
