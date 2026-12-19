// Sandrune Android JNI bridge (C++17, RAII lifetime safety, bounds-checked, low-memory guarded).
// Exposes nativeInit, nativeGenerate, nativeGetMemoryInfo, and nativeFree for
// tech.kyanitelabs.sandrune.SandruneEngine.

#include <jni.h>
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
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
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7Fu) {
            return true;
        }
    }
    return false;
}

void throw_java_exception(JNIEnv* env, const char* class_name, const char* msg) noexcept {
    if (!env || env->ExceptionCheck()) {
        return;
    }
    jclass ex_cls = env->FindClass(class_name);
    if (ex_cls) {
        env->ThrowNew(ex_cls, msg ? msg : "Native exception");
        env->DeleteLocalRef(ex_cls);
    }
}

void throw_java_exception(JNIEnv* env, const char* class_name, const std::string& msg) noexcept {
    throw_java_exception(env, class_name, msg.c_str());
}

std::vector<jchar> utf8_to_utf16(const char* data, size_t len) {
    std::vector<jchar> out;
    out.reserve(len);
    size_t i = 0;
    constexpr jchar kReplacement = static_cast<jchar>(0xFFFDu);
    while (i < len) {
        const unsigned char b0 = static_cast<unsigned char>(data[i]);
        if (b0 < 0x80u) {
            // 1-byte ASCII (including embedded NUL 0x00).
            out.push_back(static_cast<jchar>(b0));
            ++i;
            continue;
        }
        if ((b0 & 0xE0u) == 0xC0u) {
            // 2-byte sequence: U+0080..U+07FF (reject overlong 0xC0..0xC1).
            if (b0 >= 0xC2u && i + 1 < len) {
                const unsigned char b1 = static_cast<unsigned char>(data[i + 1]);
                if ((b1 & 0xC0u) == 0x80u) {
                    const uint32_t cp =
                        (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                        static_cast<uint32_t>(b1 & 0x3Fu);
                    out.push_back(static_cast<jchar>(cp));
                    i += 2;
                    continue;
                }
            }
            out.push_back(kReplacement);
            ++i;
            continue;
        }
        if ((b0 & 0xF0u) == 0xE0u) {
            // 3-byte sequence: U+0800..U+FFFF excluding UTF-16 surrogates U+D800..U+DFFF.
            if (i + 2 < len) {
                const unsigned char b1 = static_cast<unsigned char>(data[i + 1]);
                const unsigned char b2 = static_cast<unsigned char>(data[i + 2]);
                if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                    const uint32_t cp =
                        (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                        (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                        static_cast<uint32_t>(b2 & 0x3Fu);
                    if (cp >= 0x0800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                        out.push_back(static_cast<jchar>(cp));
                        i += 3;
                        continue;
                    }
                }
            }
            out.push_back(kReplacement);
            ++i;
            continue;
        }
        if ((b0 & 0xF8u) == 0xF0u) {
            // 4-byte sequence: U+10000..U+10FFFF encoded as UTF-16 surrogate pair.
            if (b0 <= 0xF4u && i + 3 < len) {
                const unsigned char b1 = static_cast<unsigned char>(data[i + 1]);
                const unsigned char b2 = static_cast<unsigned char>(data[i + 2]);
                const unsigned char b3 = static_cast<unsigned char>(data[i + 3]);
                if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                    const uint32_t cp =
                        (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                        (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                        (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                        static_cast<uint32_t>(b3 & 0x3Fu);
                    if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                        const uint32_t adj = cp - 0x10000u;
                        out.push_back(static_cast<jchar>(0xD800u + (adj >> 10)));
                        out.push_back(static_cast<jchar>(0xDC00u + (adj & 0x3FFu)));
                        i += 4;
                        continue;
                    }
                }
            }
            out.push_back(kReplacement);
            ++i;
            continue;
        }
        out.push_back(kReplacement);
        ++i;
    }
    return out;
}

jstring make_jstring_from_utf8(JNIEnv* env, const std::string& utf8) {
    if (!env) {
        return nullptr;
    }
    if (utf8.empty()) {
        const jchar empty_buf = 0;
        return env->NewString(&empty_buf, 0);
    }
    const std::vector<jchar> utf16 = utf8_to_utf16(utf8.data(), utf8.size());
    if (utf16.size() > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        throw_java_exception(env, "java/lang/RuntimeException", "Generated UTF-16 string exceeds JNI jsize limit");
        return nullptr;
    }
    return env->NewString(utf16.data(), static_cast<jsize>(utf16.size()));
}

std::recursive_mutex& env_init_mutex();

class ScopedEnvVar {
public:
    explicit ScopedEnvVar(const char* name) : name_(name ? name : "") {
        if (!name_.empty()) {
            std::lock_guard<std::recursive_mutex> lock(env_init_mutex());
            const char* cur = std::getenv(name_.c_str());
            if (cur != nullptr) {
                had_prev_ = true;
                prev_val_ = cur;
            }
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

    void set(const std::string& value) {
        if (!name_.empty()) {
            std::lock_guard<std::recursive_mutex> lock(env_init_mutex());
            setenv(name_.c_str(), value.c_str(), 1);
        }
    }

    void unset() {
        if (!name_.empty()) {
            std::lock_guard<std::recursive_mutex> lock(env_init_mutex());
            unsetenv(name_.c_str());
        }
    }

    ~ScopedEnvVar() noexcept {
        if (name_.empty()) {
            return;
        }
        std::lock_guard<std::recursive_mutex> lock(env_init_mutex());
        if (had_prev_) {
            setenv(name_.c_str(), prev_val_.c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }

private:
    std::string name_;
    bool had_prev_ = false;
    std::string prev_val_;
};

class ScopedJniUtfChars {
public:
    ScopedJniUtfChars(JNIEnv* env, jstring jstr) : env_(env), jstr_(jstr) {
        if (env_ && jstr_) {
            chars_ = env_->GetStringUTFChars(jstr_, nullptr);
            if (chars_) {
                const jsize len = env_->GetStringUTFLength(jstr_);
                if (len >= 0) {
                    len_ = static_cast<size_t>(len);
                    valid_ = true;
                }
            }
        }
    }

    ScopedJniUtfChars(const ScopedJniUtfChars&) = delete;
    ScopedJniUtfChars& operator=(const ScopedJniUtfChars&) = delete;

    ~ScopedJniUtfChars() {
        if (env_ && jstr_ && chars_) {
            env_->ReleaseStringUTFChars(jstr_, chars_);
        }
    }

    bool valid() const { return valid_; }
    std::string str() const { return valid_ ? std::string(chars_, len_) : std::string(); }

private:
    JNIEnv* env_ = nullptr;
    jstring jstr_ = nullptr;
    const char* chars_ = nullptr;
    size_t len_ = 0;
    bool valid_ = false;
};

struct MemInfoSnapshot {
    bool ok = false;
    bool has_mem_available = false;
    uint64_t mem_total_kib = 0;
    uint64_t mem_available_kib = 0;
    uint64_t mem_free_kib = 0;
    uint64_t swap_total_kib = 0;
    uint64_t swap_free_kib = 0;

    uint64_t mem_total_mib() const { return mem_total_kib / 1024u; }
    uint64_t mem_available_mib() const { return mem_available_kib / 1024u; }
    uint64_t mem_free_mib() const { return mem_free_kib / 1024u; }
    uint64_t swap_total_mib() const { return swap_total_kib / 1024u; }
    uint64_t swap_free_mib() const { return swap_free_kib / 1024u; }
};

bool parse_meminfo_kib(const std::string& line, const char* key, uint64_t& out_kib) {
    const size_t key_len = std::strlen(key);
    if (line.size() <= key_len || line.compare(0, key_len, key) != 0) {
        return false;
    }
    const char* p = line.c_str() + key_len;
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) {
        ++p;
    }
    if (*p == '\0' || !std::isdigit(static_cast<unsigned char>(*p))) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(p, &end, 10);
    if (errno == ERANGE || end == p) {
        return false;
    }
    out_kib = static_cast<uint64_t>(val);
    return true;
}

MemInfoSnapshot read_proc_meminfo() {
    MemInfoSnapshot snap;
    std::ifstream ifs("/proc/meminfo");
    if (!ifs.is_open()) {
        return snap;
    }
    std::string line;
    bool saw_total = false;
    while (std::getline(ifs, line)) {
        uint64_t v = 0;
        if (parse_meminfo_kib(line, "MemTotal:", v)) {
            snap.mem_total_kib = v;
            saw_total = true;
        } else if (parse_meminfo_kib(line, "MemAvailable:", v)) {
            snap.mem_available_kib = v;
            snap.has_mem_available = true;
        } else if (parse_meminfo_kib(line, "MemFree:", v)) {
            snap.mem_free_kib = v;
        } else if (parse_meminfo_kib(line, "SwapTotal:", v)) {
            snap.swap_total_kib = v;
        } else if (parse_meminfo_kib(line, "SwapFree:", v)) {
            snap.swap_free_kib = v;
        }
    }
    if (!snap.has_mem_available && snap.mem_free_kib > 0) {
        snap.mem_available_kib = snap.mem_free_kib;
    }
    snap.ok = saw_total;
    return snap;
}

uint64_t get_min_headroom_mib() {
    const char* env_val = std::getenv("SANDRUNE_ANDROID_MIN_MEM_MIB");
    if (!env_val) {
        return kDefaultMinHeadroomMiB;
    }
    if (env_val[0] == '\0' || !std::isdigit(static_cast<unsigned char>(env_val[0]))) {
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
    const uint64_t clamped = std::max<uint64_t>(
        kMinHeadroomFloorMiB,
        std::min<uint64_t>(kMaxHeadroomCeilMiB, static_cast<uint64_t>(parsed)));
    if (clamped != static_cast<uint64_t>(parsed)) {
        log_error("get_min_headroom_mib: clamping SANDRUNE_ANDROID_MIN_MEM_MIB=%llu to %llu MiB",
                  parsed, static_cast<unsigned long long>(clamped));
    }
    return clamped;
}

struct LlamaModelDeleter {
    void operator()(llama_model* m) const noexcept {
        if (m) {
            llama_model_free(m);
        }
    }
};

struct LlamaContextDeleter {
    void operator()(llama_context* c) const noexcept {
        if (c) {
            llama_free(c);
        }
    }
};

struct LlamaSamplerDeleter {
    void operator()(llama_sampler* s) const noexcept {
        if (s) {
            llama_sampler_free(s);
        }
    }
};

struct LlamaBatchDeleter {
    void operator()(llama_batch_ext* b) const noexcept {
        if (b) {
            llama_batch_ext_free(b);
        }
    }
};

struct SandruneSession {
    std::mutex mu;
    // Declaration order guarantees reverse destruction: batch -> sampler -> ctx -> model.
    std::unique_ptr<llama_model, LlamaModelDeleter> model;
    std::unique_ptr<llama_context, LlamaContextDeleter> ctx;
    std::unique_ptr<llama_sampler, LlamaSamplerDeleter> sampler;
    std::unique_ptr<llama_batch_ext, LlamaBatchDeleter> batch;
    int32_t n_ctx = 0;
    int32_t n_batch = 0;
};

struct SessionRegistry {
    std::mutex mu;
    int64_t next_handle = 1;
    std::unordered_map<jlong, std::shared_ptr<SandruneSession>> sessions;
};

SessionRegistry& session_registry() {
    static SessionRegistry reg;
    return reg;
}

std::recursive_mutex& env_init_mutex() {
    static std::recursive_mutex mu;
    return mu;
}

std::once_flag g_backend_init_once;

bool batch_fill_tokens(
    llama_batch_ext* batch,
    const llama_token* tokens,
    int32_t n_tokens,
    llama_pos pos_0,
    bool emit_last_logits) {
    if (!batch || !tokens || n_tokens <= 0) {
        return false;
    }
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            return false;
        }
        const llama_pos pos = pos_0 + i;
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            return false;
        }
    }
    if (emit_last_logits) {
        if (!llama_batch_ext_set_output_logits(batch, n_tokens - 1, true)) {
            return false;
        }
    }
    return true;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeInit(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring jModelPath,
    jint nCtx,
    jint nGpuLayers,
    jstring jEngramPath) {
    if (!env) {
        return 0;
    }
    try {
        if (!jModelPath) {
            throw_java_exception(env, "java/lang/IllegalArgumentException", "modelPath must not be null");
            return 0;
        }
        if (nCtx < kMinCtxSize || nCtx > kMaxCtxSize) {
            throw_java_exception(
                env,
                "java/lang/IllegalArgumentException",
                "nCtx out of supported bounds [64, 131072]");
            return 0;
        }
        if (nGpuLayers < kMinGpuLayers || nGpuLayers > kMaxGpuLayers) {
            throw_java_exception(
                env,
                "java/lang/IllegalArgumentException",
                "nGpuLayers out of supported bounds [0, 1024]");
            return 0;
        }

        std::string model_path;
        {
            ScopedJniUtfChars model_utf(env, jModelPath);
            if (!model_utf.valid()) {
                throw_java_exception(env, "java/lang/RuntimeException", "Failed to read modelPath UTF-8 bytes");
                return 0;
            }
            model_path = model_utf.str();
        }
        if (model_path.empty() || model_path.size() > kMaxPathBytes || has_control_chars(model_path)) {
            throw_java_exception(env, "java/lang/IllegalArgumentException", "Invalid modelPath");
            return 0;
        }

        std::string engram_path;
        if (jEngramPath != nullptr) {
            {
                ScopedJniUtfChars engram_utf(env, jEngramPath);
                if (!engram_utf.valid()) {
                    throw_java_exception(env, "java/lang/RuntimeException", "Failed to read engramPath UTF-8 bytes");
                    return 0;
                }
                engram_path = engram_utf.str();
            }
            if (engram_path.size() > kMaxPathBytes || has_control_chars(engram_path)) {
                throw_java_exception(env, "java/lang/IllegalArgumentException", "Invalid engramPath");
                return 0;
            }
        }

        const MemInfoSnapshot mem = read_proc_meminfo();
        const uint64_t min_headroom = get_min_headroom_mib();
        if (mem.ok && mem.mem_available_mib() < min_headroom) {
            std::ostringstream oss;
            oss << "Android low-memory headroom guard triggered: MemAvailable="
                << mem.mem_available_mib() << " MiB < floor " << min_headroom << " MiB";
            throw_java_exception(env, "java/lang/RuntimeException", oss.str());
            return 0;
        }

        std::call_once(g_backend_init_once, []() { llama_backend_init(); });

        auto session = std::make_shared<SandruneSession>();
        {
            std::lock_guard<std::recursive_mutex> env_lock(env_init_mutex());
            ScopedEnvVar guard_kyanite_engram("KYANITE_ENGRAM_PATH");
            ScopedEnvVar guard_lfm2_engram("LFM2_ENGRAM_ADAPTER");
            if (!engram_path.empty()) {
                guard_kyanite_engram.set(engram_path);
                guard_lfm2_engram.unset();
            } else {
                guard_kyanite_engram.unset();
                guard_lfm2_engram.unset();
            }

            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers = static_cast<int32_t>(nGpuLayers);

            session->model.reset(llama_model_load_from_file(model_path.c_str(), mparams));
            if (!session->model) {
                log_error("nativeInit: llama_model_load_from_file failed for %s", model_path.c_str());
                throw_java_exception(env, "java/lang/RuntimeException", "Failed to load GGUF model");
                return 0;
            }

            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx = static_cast<uint32_t>(nCtx);
            cparams.n_batch = std::min<uint32_t>(static_cast<uint32_t>(nCtx), 512u);
            cparams.no_perf = true;

            session->ctx.reset(llama_init_from_model(session->model.get(), cparams));
            if (!session->ctx) {
                log_error("nativeInit: llama_init_from_model failed");
                throw_java_exception(env, "java/lang/RuntimeException", "Failed to create llama context");
                return 0;
            }
        }

        llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        sparams.no_perf = true;
        session->sampler.reset(llama_sampler_chain_init(sparams));
        if (!session->sampler) {
            throw_java_exception(env, "java/lang/RuntimeException", "Failed to create llama sampler");
            return 0;
        }
        llama_sampler_chain_add(session->sampler.get(), llama_sampler_init_greedy());

        session->batch.reset(llama_batch_ext_init(session->ctx.get()));
        if (!session->batch) {
            throw_java_exception(env, "java/lang/RuntimeException", "Failed to create llama batch");
            return 0;
        }

        session->n_ctx = static_cast<int32_t>(llama_n_ctx(session->ctx.get()));
        session->n_batch = static_cast<int32_t>(llama_n_batch(session->ctx.get()));
        if (session->n_ctx <= 0 || session->n_batch <= 0) {
            throw_java_exception(env, "java/lang/RuntimeException", "Invalid initialized context dimensions");
            return 0;
        }

        jlong handle = 0;
        {
            auto& reg = session_registry();
            std::lock_guard<std::mutex> lock(reg.mu);
            if (reg.next_handle == std::numeric_limits<int64_t>::max()) {
                throw_java_exception(env, "java/lang/RuntimeException", "Session handle space exhausted");
                return 0;
            }
            handle = static_cast<jlong>(reg.next_handle++);
            reg.sessions.emplace(handle, std::move(session));
        }
        return handle;
    } catch (const std::exception& e) {
        log_error("nativeInit: C++ exception: %s", e.what());
        throw_java_exception(env, "java/lang/RuntimeException", e.what());
        return 0;
    } catch (...) {
        log_error("nativeInit: unknown C++ exception");
        throw_java_exception(env, "java/lang/RuntimeException", "Unknown native exception in nativeInit");
        return 0;
    }
}

JNIEXPORT jstring JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeGenerate(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jstring jPrompt,
    jint maxTokens) {
    if (!env) {
        return nullptr;
    }
    try {
        if (handle <= 0) {
            throw_java_exception(env, "java/lang/IllegalArgumentException", "Invalid null or non-positive handle");
            return nullptr;
        }
        if (!jPrompt) {
            throw_java_exception(env, "java/lang/IllegalArgumentException", "prompt must not be null");
            return nullptr;
        }
        if (maxTokens < kMinMaxTokens || maxTokens > kMaxMaxTokens) {
            throw_java_exception(
                env,
                "java/lang/IllegalArgumentException",
                "maxTokens out of supported bounds [1, 16384]");
            return nullptr;
        }

        std::shared_ptr<SandruneSession> session;
        {
            auto& reg = session_registry();
            std::lock_guard<std::mutex> lock(reg.mu);
            auto it = reg.sessions.find(handle);
            if (it == reg.sessions.end()) {
                throw_java_exception(env, "java/lang/IllegalStateException", "Engine handle is closed or unknown");
                return nullptr;
            }
            session = it->second;
        }

        std::string prompt;
        {
            ScopedJniUtfChars prompt_utf(env, jPrompt);
            if (!prompt_utf.valid()) {
                throw_java_exception(env, "java/lang/RuntimeException", "Failed to read prompt UTF-8 bytes");
                return nullptr;
            }
            prompt = prompt_utf.str();
        }
        if (prompt.size() > kMaxPromptBytes) {
            throw_java_exception(env, "java/lang/IllegalArgumentException", "Prompt exceeds maximum 1 MiB byte limit");
            return nullptr;
        }

        const MemInfoSnapshot mem = read_proc_meminfo();
        const uint64_t min_headroom = get_min_headroom_mib();
        if (mem.ok && mem.mem_available_mib() < min_headroom) {
            std::ostringstream oss;
            oss << "Android low-memory headroom guard triggered before generate: MemAvailable="
                << mem.mem_available_mib() << " MiB < floor " << min_headroom << " MiB";
            throw_java_exception(env, "java/lang/RuntimeException", oss.str());
            return nullptr;
        }

        std::lock_guard<std::mutex> session_lock(session->mu);
        llama_context* ctx = session->ctx.get();
        const llama_vocab* vocab = llama_model_get_vocab(session->model.get());
        if (!ctx || !vocab || !session->batch || !session->sampler) {
            throw_java_exception(env, "java/lang/IllegalStateException", "Engine session state is uninitialized");
            return nullptr;
        }

        llama_memory_clear(llama_get_memory(ctx), true);

        const int32_t prompt_len_i32 = static_cast<int32_t>(prompt.size());
        const int32_t n_prompt_raw = llama_tokenize(vocab, prompt.c_str(), prompt_len_i32, nullptr, 0, true, true);
        if (n_prompt_raw == 0) {
            return make_jstring_from_utf8(env, std::string());
        }
        if (n_prompt_raw > 0) {
            throw_java_exception(env, "java/lang/RuntimeException", "Unexpected positive return from token count probe");
            return nullptr;
        }
        const int64_t n_prompt_req = -static_cast<int64_t>(n_prompt_raw);
        if (n_prompt_req <= 0 || n_prompt_req >= static_cast<int64_t>(session->n_ctx)) {
            throw_java_exception(env, "java/lang/IllegalArgumentException", "Prompt token count exceeds context window");
            return nullptr;
        }

        std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt_req));
        const int32_t n_tokenized = llama_tokenize(
            vocab,
            prompt.c_str(),
            prompt_len_i32,
            prompt_tokens.data(),
            static_cast<int32_t>(prompt_tokens.size()),
            true,
            true);
        if (n_tokenized < 0) {
            throw_java_exception(env, "java/lang/RuntimeException", "Failed to tokenize prompt");
            return nullptr;
        }
        prompt_tokens.resize(static_cast<size_t>(n_tokenized));
        if (prompt_tokens.empty()) {
            return make_jstring_from_utf8(env, std::string());
        }

        int32_t n_pos = 0;
        const int32_t total_prompt = static_cast<int32_t>(prompt_tokens.size());
        while (n_pos < total_prompt) {
            const int32_t chunk = std::min<int32_t>(session->n_batch, total_prompt - n_pos);
            const bool is_last_chunk = (n_pos + chunk == total_prompt);
            if (!batch_fill_tokens(session->batch.get(), prompt_tokens.data() + n_pos, chunk, n_pos, is_last_chunk)) {
                throw_java_exception(env, "java/lang/RuntimeException", "Failed populating prompt batch");
                return nullptr;
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, session->batch.get()) != 0) {
                throw_java_exception(env, "java/lang/RuntimeException", "Prompt decode failed");
                return nullptr;
            }
            n_pos += chunk;
        }

        std::string generated;
        const int32_t max_steps = std::min<int32_t>(static_cast<int32_t>(maxTokens), session->n_ctx - n_pos);
        for (int32_t step = 0; step < max_steps; ++step) {
            const llama_token tok = llama_sampler_sample(session->sampler.get(), ctx, -1);
            if (llama_vocab_is_eog(vocab, tok)) {
                break;
            }

            char piece_buf[256];
            int32_t piece_len = llama_token_to_piece(vocab, tok, piece_buf, static_cast<int32_t>(sizeof(piece_buf)), 0, true);
            if (piece_len >= 0) {
                generated.append(piece_buf, static_cast<size_t>(piece_len));
            } else {
                const int64_t needed = -static_cast<int64_t>(piece_len);
                if (needed > 0 && needed <= 4096) {
                    std::string big_piece(static_cast<size_t>(needed), '\0');
                    const int32_t got = llama_token_to_piece(
                        vocab, tok, big_piece.data(), static_cast<int32_t>(needed), 0, true);
                    if (got > 0) {
                        generated.append(big_piece.data(), static_cast<size_t>(got));
                    }
                }
            }

            if (step + 1 >= max_steps) {
                break;
            }
            if (!batch_fill_tokens(session->batch.get(), &tok, 1, n_pos, true)) {
                throw_java_exception(env, "java/lang/RuntimeException", "Failed populating decode batch");
                return nullptr;
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, session->batch.get()) != 0) {
                throw_java_exception(env, "java/lang/RuntimeException", "Token decode failed");
                return nullptr;
            }
            ++n_pos;
        }

        return make_jstring_from_utf8(env, generated);
    } catch (const std::exception& e) {
        log_error("nativeGenerate: C++ exception: %s", e.what());
        throw_java_exception(env, "java/lang/RuntimeException", e.what());
        return nullptr;
    } catch (...) {
        log_error("nativeGenerate: unknown C++ exception");
        throw_java_exception(env, "java/lang/RuntimeException", "Unknown native exception in nativeGenerate");
        return nullptr;
    }
}

JNIEXPORT jstring JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeGetMemoryInfo(
    JNIEnv* env,
    jobject /*thiz*/) {
    if (!env) {
        return nullptr;
    }
    try {
        const MemInfoSnapshot mem = read_proc_meminfo();
        const uint64_t min_headroom = get_min_headroom_mib();
        const bool low_memory = (!mem.ok) || (mem.mem_available_mib() < min_headroom);

        std::ostringstream oss;
        oss << "{"
            << "\"ok\":" << (mem.ok ? "true" : "false") << ","
            << "\"mem_total_kib\":" << mem.mem_total_kib << ","
            << "\"mem_available_kib\":" << mem.mem_available_kib << ","
            << "\"mem_free_kib\":" << mem.mem_free_kib << ","
            << "\"swap_total_kib\":" << mem.swap_total_kib << ","
            << "\"swap_free_kib\":" << mem.swap_free_kib << ","
            << "\"mem_total_mib\":" << mem.mem_total_mib() << ","
            << "\"mem_available_mib\":" << mem.mem_available_mib() << ","
            << "\"min_headroom_mib\":" << min_headroom << ","
            << "\"low_memory\":" << (low_memory ? "true" : "false")
            << "}";
        return make_jstring_from_utf8(env, oss.str());
    } catch (const std::exception& e) {
        log_error("nativeGetMemoryInfo: C++ exception: %s", e.what());
        throw_java_exception(env, "java/lang/RuntimeException", e.what());
        return nullptr;
    } catch (...) {
        log_error("nativeGetMemoryInfo: unknown C++ exception");
        throw_java_exception(env, "java/lang/RuntimeException", "Unknown native exception in nativeGetMemoryInfo");
        return nullptr;
    }
}

JNIEXPORT void JNICALL
Java_tech_kyanitelabs_sandrune_SandruneEngine_nativeFree(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle) {
    try {
        if (handle <= 0) {
            return;
        }
        std::shared_ptr<SandruneSession> removed;
        {
            auto& reg = session_registry();
            std::lock_guard<std::mutex> lock(reg.mu);
            auto it = reg.sessions.find(handle);
            if (it != reg.sessions.end()) {
                removed = std::move(it->second);
                reg.sessions.erase(it);
            }
        }
        // Destroy removed session outside the global registry mutex.
        removed.reset();
    } catch (const std::exception& e) {
        log_error("nativeFree: C++ exception: %s", e.what());
        throw_java_exception(env, "java/lang/RuntimeException", e.what());
    } catch (...) {
        log_error("nativeFree: unknown C++ exception");
        throw_java_exception(env, "java/lang/RuntimeException", "Unknown native exception in nativeFree");
    }
}

}  // extern "C"
