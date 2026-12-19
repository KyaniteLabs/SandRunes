#include "models.h"
#include "kyanite_sha256.hpp"
#define KYANITE_ENGRAM_V2_WITH_GGML
#include "kyanite_engram_v2.hpp"

#include "../llama-cparams.h"
#include "../llama-impl.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(kyanite::minicpm5_kloop_v3::KLOOP_V3_MAX_LAYERS  == LLAMA_MAX_LAYERS,
              "KLOOP_V3_MAX_LAYERS must match LLAMA_MAX_LAYERS");
static_assert(kyanite::minicpm5_kloop_v3::KLOOP_V3_MAX_EXPERTS == LLAMA_MAX_EXPERTS,
              "KLOOP_V3_MAX_EXPERTS must match LLAMA_MAX_EXPERTS");

static thread_local int32_t g_minicpm5_active_passes_override = 0;

extern "C" {
void llama_minicpm5_set_active_passes(int32_t passes) {
    g_minicpm5_active_passes_override = passes;
}
int32_t llama_minicpm5_get_active_passes(void) {
    return g_minicpm5_active_passes_override;
}
}

namespace {

static const char * getenv_minicpm5_or_lfm2(const char * primary, const char * fallback) {
    const char * v = std::getenv(primary);
    if (v && v[0] != '\0') {
        return v;
    }
    v = std::getenv(fallback);
    if (v && v[0] != '\0') {
        return v;
    }
    return nullptr;
}

static bool env_is_nonblank(const char * name) {
    const char * v = std::getenv(name);
    if (!v) {
        return false;
    }
    while (*v != '\0') {
        if (!std::isspace(static_cast<unsigned char>(*v))) {
            return true;
        }
        ++v;
    }
    return false;
}

static bool env_either_nonblank(const char * primary, const char * fallback) {
    return env_is_nonblank(primary) || env_is_nonblank(fallback);
}

// Legacy 40-byte KLOOP4 (v4) header: struct.pack("<8sIIIIIIII", ...)
struct kloop_legacy_v4_header {
    char     magic[8];
    uint32_t version;
    uint32_t hidden_size;
    uint32_t core_start;
    uint32_t core_end;
    uint32_t mixer_rank;
    uint32_t delta_rms_match;
    uint32_t n_mixers;
    uint32_t reserved;
};
static_assert(sizeof(kloop_legacy_v4_header) == 40, "kloop_legacy_v4_header must be 40 bytes");

// Canonical 64-byte KLOP v1/v2 header: exact bit-for-bit match with
// v5/convert_loop_to_kloop_v2.py HEADER_FMT = "<4sIIIIIIIIIIIIfII"
struct kloop_v2_header {
    char     magic[4];          // "KLOP"
    uint32_t version;           // 1 or 2 (or 4 when normalized from legacy KLOOP4)
    uint32_t flags;             // bitmask of minicpm5_kloop_flags
    uint32_t hidden_size;       // e.g. 2048
    uint32_t core_start;        // e.g. 3 (MiniCPM5-15B-A2.5B)
    uint32_t core_end;          // e.g. 23 (half-open [3, 23) = 20 core MoE layers)
    uint32_t mixer_rank;        // e.g. 128
    uint32_t n_mixers;          // e.g. 6: entry + sparse mixers (6, 10, 14, 18, 22)
    uint32_t max_passes;        // e.g. 6 -> n_pass_slots = max_passes - 1
    uint32_t num_moe_layers;    // e.g. 20 (or 0 if no router deltas)
    uint32_t num_experts;       // e.g. 160 (or 0 if no router deltas)
    uint32_t router_delta_rank; // e.g. 0 (bias-only) or 8 (bias + rank-8 gate delta)
    uint32_t depth_scale_mode;  // 0=none, 1=inv_sqrt_pass, 2=inv_sqrt_T
    float    halt_threshold;    // default 0.5f
    uint32_t reserved0;         // 0
    uint32_t reserved1;         // 0
};
static_assert(sizeof(kloop_v2_header) == 64, "kloop_v2_header must be 64 bytes");
static_assert(offsetof(kloop_v2_header, flags) == 8, "flags offset mismatch");
static_assert(offsetof(kloop_v2_header, max_passes) == 32, "max_passes offset mismatch");
static_assert(offsetof(kloop_v2_header, depth_scale_mode) == 48, "depth_scale_mode offset mismatch");
static_assert(offsetof(kloop_v2_header, halt_threshold) == 52, "halt_threshold offset mismatch");
static_assert(offsetof(kloop_v2_header, reserved1) == 60, "reserved1 offset mismatch");

static kloop_v2_header read_kloop_header_stream(std::istream & in, const std::string & path, bool & is_legacy_v4) {
    char peek[8] = {};
    if (!in.read(peek, sizeof(peek))) {
        throw std::runtime_error("MINICPM5_LOOP_ADAPTER: truncated magic in " + path);
    }

    if (std::memcmp(peek, "KLOOP4\0\0", 8) == 0) {
        kloop_legacy_v4_header leg{};
        std::memcpy(leg.magic, peek, 8);
        if (!in.read(reinterpret_cast<char *>(&leg) + 8, sizeof(leg) - 8)) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: truncated KLOOP4 header in " + path);
        }
        if (leg.version != 4) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: unsupported KLOOP4 version in " + path);
        }
        kloop_v2_header hdr{};
        std::memcpy(hdr.magic, "KLOP", 4);
        hdr.version           = 4;
        hdr.flags             = leg.delta_rms_match ? MINICPM5_KLOOP_FLAG_DELTA_RMS_MATCH : 0u;
        hdr.hidden_size       = leg.hidden_size;
        hdr.core_start        = leg.core_start;
        hdr.core_end          = leg.core_end;
        hdr.mixer_rank        = leg.mixer_rank;
        hdr.n_mixers          = leg.n_mixers;
        hdr.max_passes        = 2;
        hdr.num_moe_layers    = 0;
        hdr.num_experts       = 0;
        hdr.router_delta_rank = 0;
        hdr.depth_scale_mode  = 0;
        hdr.halt_threshold    = 0.5f;
        hdr.reserved0         = 0;
        hdr.reserved1         = 0;
        is_legacy_v4          = true;
        return hdr;
    }

    if (std::memcmp(peek, "KLOP", 4) == 0) {
        kloop_v2_header hdr{};
        std::memcpy(&hdr, peek, 8);
        if (!in.read(reinterpret_cast<char *>(&hdr) + 8, sizeof(hdr) - 8)) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: truncated KLOP header in " + path);
        }
        if (hdr.version != 1 && hdr.version != 2) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: unsupported KLOP version in " + path);
        }
        is_legacy_v4 = false;
        return hdr;
    }

    throw std::runtime_error("MINICPM5_LOOP_ADAPTER: unrecognized magic in " + path);
}

static void validate_kloop_v2_header_bounds(
    const kloop_v2_header & hdr,
    bool is_legacy_v4,
    int64_t expected_embd,
    int loop_n_phys,
    uint32_t expected_experts,
    size_t snapshot_bytes,
    const char * env_label) {
    if ((int64_t) hdr.hidden_size != expected_embd || expected_embd <= 0) {
        throw std::runtime_error(std::string(env_label) + ": hidden_size mismatch");
    }
    if (!(0 < (int) hdr.core_start && (int) hdr.core_start < (int) hdr.core_end && (int) hdr.core_end <= loop_n_phys)) {
        throw std::runtime_error(std::string(env_label) + ": invalid core range for model n_layer");
    }
    if (hdr.mixer_rank == 0 || hdr.mixer_rank > 4096u) {
        throw std::runtime_error(std::string(env_label) + ": mixer_rank out of bounds (1..4096)");
    }
    if (hdr.n_mixers == 0 || hdr.n_mixers > 4096u) {
        throw std::runtime_error(std::string(env_label) + ": n_mixers out of bounds (1..4096)");
    }
    const uint32_t eff_max_passes = std::max(2u, hdr.max_passes);
    if (eff_max_passes > 16u) {
        throw std::runtime_error(std::string(env_label) + ": max_passes out of bounds (2..16)");
    }
    const uint64_t D = hdr.hidden_size;
    const uint64_t R = hdr.mixer_rank;
    const uint64_t n_pass_slots = eff_max_passes - 1u;
    const bool has_pass_scales = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & MINICPM5_KLOOP_FLAG_HAS_PASS_SCALES) != 0);
    const bool has_router_bias = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & MINICPM5_KLOOP_FLAG_HAS_ROUTER_BIAS) != 0)
                                 && hdr.num_moe_layers > 0 && hdr.num_experts > 0;
    const bool has_router_lora = has_router_bias && ((hdr.flags & MINICPM5_KLOOP_FLAG_HAS_ROUTER_LORA) != 0)
                                 && hdr.router_delta_rank > 0;
    const bool has_halting_head = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & MINICPM5_KLOOP_FLAG_HAS_HALTING_HEAD) != 0);

    uint64_t required_bytes = is_legacy_v4 ? sizeof(kloop_legacy_v4_header) : sizeof(kloop_v2_header);
    const uint64_t per_mixer_floats = 3u * D + 3u * D * R + (has_pass_scales ? n_pass_slots : 0u);
    const uint64_t per_mixer_bytes  = sizeof(int32_t) + sizeof(float) + per_mixer_floats * sizeof(float);
    if (per_mixer_bytes > (uint64_t) snapshot_bytes || (uint64_t) hdr.n_mixers > ((uint64_t) snapshot_bytes - required_bytes) / per_mixer_bytes) {
        throw std::runtime_error(std::string(env_label) + ": mixer payload exceeds adapter file size");
    }
    required_bytes += (uint64_t) hdr.n_mixers * per_mixer_bytes;
    if (has_router_bias) {
        if (hdr.num_moe_layers > (uint32_t) loop_n_phys || hdr.num_experts != expected_experts) {
            throw std::runtime_error(std::string(env_label) + ": invalid router delta layer/expert count");
        }
        if (hdr.router_delta_rank > 1024u) {
            throw std::runtime_error(std::string(env_label) + ": router_delta_rank out of bounds");
        }
        const uint64_t n_ml = hdr.num_moe_layers;
        const uint64_t n_ex = hdr.num_experts;
        const uint64_t rr   = hdr.router_delta_rank;
        uint64_t r_bytes = n_ml * sizeof(int32_t) + (n_pass_slots * n_ml * n_ex) * sizeof(float);
        if (has_router_lora) {
            r_bytes += (n_pass_slots * rr * D + n_pass_slots * n_ml * n_ex * rr) * sizeof(float);
        }
        if (r_bytes > (uint64_t) snapshot_bytes - required_bytes) {
            throw std::runtime_error(std::string(env_label) + ": router delta payload exceeds adapter file size");
        }
        required_bytes += r_bytes;
    }
    if (has_halting_head) {
        const uint64_t h_bytes = (2u * D + 1u) * sizeof(float);
        if (h_bytes > (uint64_t) snapshot_bytes - required_bytes) {
            throw std::runtime_error(std::string(env_label) + ": halting head payload exceeds adapter file size");
        }
    }
}

static kloop_v2_header read_kloop_header_snapshot(const std::vector<uint8_t> & snap, const std::string & path, bool & is_legacy_v4) {
    std::istringstream in(std::string(reinterpret_cast<const char *>(snap.data()), snap.size()), std::ios::binary);
    return read_kloop_header_stream(in, path, is_legacy_v4);
}

} // namespace

llama_model_minicpm5_moe::~llama_model_minicpm5_moe() {
    if (loop_buf) {
        ggml_backend_buffer_free(loop_buf);
        loop_buf = nullptr;
    }
    if (loop_ctx) {
        ggml_free(loop_ctx);
        loop_ctx = nullptr;
    }
}

namespace kyanite_minicpm5_layer_k {

struct layer_k_parse_result {
    std::vector<uint32_t> values;
    int                   clamped_count = 0;
    uint32_t              min_k         = 0;
    uint32_t              max_k         = 0;
    uint64_t              sum_k         = 0;
    double                mean_k        = 0.0;
};

static bool is_blank_env(const char * v) {
    if (!v) {
        return true;
    }
    while (*v != '\0') {
        if (!std::isspace(static_cast<unsigned char>(*v))) {
            return false;
        }
        ++v;
    }
    return true;
}

static layer_k_parse_result parse_schedule(const char * raw, uint32_t expected_len, uint32_t n_expert) {
    if (expected_len == 0) {
        throw std::runtime_error("MINICPM5_LAYER_K_SCHEDULE: model has 0 MoE layers");
    }
    if (n_expert == 0) {
        throw std::runtime_error("MINICPM5_LAYER_K_SCHEDULE: model has n_expert == 0");
    }

    const std::string s(raw ? raw : "");
    size_t pos = 0;
    const size_t n = s.size();
    layer_k_parse_result out;
    out.values.reserve(expected_len);

    while (true) {
        const size_t comma = s.find(',', pos);
        const size_t end   = (comma == std::string::npos) ? n : comma;

        size_t a = pos;
        while (a < end && std::isspace(static_cast<unsigned char>(s[a]))) {
            ++a;
        }
        size_t b = end;
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
            --b;
        }
        if (a == b) {
            throw std::runtime_error("MINICPM5_LAYER_K_SCHEDULE: empty entry in schedule \"" + s + "\"");
        }

        const std::string tok = s.substr(a, b - a);
        char * endptr = nullptr;
        errno = 0;
        const long long parsed = std::strtoll(tok.c_str(), &endptr, 10);
        if (errno == ERANGE || endptr == tok.c_str() || *endptr != '\0') {
            throw std::runtime_error("MINICPM5_LAYER_K_SCHEDULE: invalid integer token \"" + tok + "\"");
        }
        if (parsed <= 0) {
            throw std::runtime_error("MINICPM5_LAYER_K_SCHEDULE: non-positive k=" + tok + " (must be >= 1)");
        }

        uint32_t k = 0;
        if (parsed > static_cast<long long>(n_expert)) {
            k = n_expert;
            ++out.clamped_count;
        } else {
            k = std::clamp<uint32_t>(static_cast<uint32_t>(parsed), 1u, n_expert);
        }
        out.values.push_back(k);

        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }

    if (out.values.size() != static_cast<size_t>(expected_len)) {
        throw std::runtime_error(
            "MINICPM5_LAYER_K_SCHEDULE: expected " + std::to_string(expected_len) +
            " comma-separated MoE layer values, got " + std::to_string(out.values.size()));
    }

    out.min_k = out.values[0];
    out.max_k = out.values[0];
    out.sum_k = 0;
    for (uint32_t k : out.values) {
        out.min_k = std::min(out.min_k, k);
        out.max_k = std::max(out.max_k, k);
        out.sum_k += k;
    }
    out.mean_k = static_cast<double>(out.sum_k) / static_cast<double>(out.values.size());
    return out;
}

static void apply_if_configured(llama_hparams & hparams, const char * caller_func) {
    const char * env_sched = std::getenv("MINICPM5_LAYER_K_SCHEDULE");
    if (is_blank_env(env_sched)) {
        return; // 100% zero-overhead no-op when unset or blank
    }

    const uint32_t n_phys       = hparams.n_layer();
    const uint32_t n_dense_lead = hparams.n_layer_dense_lead;
    if (n_dense_lead >= n_phys) {
        throw std::runtime_error("MINICPM5_LAYER_K_SCHEDULE: n_layer_dense_lead >= n_layer");
    }
    const uint32_t n_moe = n_phys - n_dense_lead;

    const layer_k_parse_result parsed = parse_schedule(env_sched, n_moe, hparams.n_expert);

    // Keep dense lead layers within the schedule range so hparams.n_expert_used_max()
    // matches the true maximum across MoE layers (never inflated by GGUF default k).
    for (uint32_t il = 0; il < n_dense_lead; ++il) {
        hparams.n_expert_used_arr[il] = parsed.values[0];
    }
    for (uint32_t i = 0; i < n_moe; ++i) {
        hparams.n_expert_used_arr[n_dense_lead + i] = parsed.values[i];
    }

    std::string sched_str;
    sched_str.reserve(parsed.values.size() * 4);
    for (size_t i = 0; i < parsed.values.size(); ++i) {
        if (i > 0) {
            sched_str.push_back(',');
        }
        sched_str += std::to_string(parsed.values[i]);
    }

    LLAMA_LOG_INFO(
        "%s: MINICPM5_LAYER_K_SCHEDULE active: moe_layers=[L%u..L%u] (n_moe=%u) "
        "sum_k=%llu mean_k=%.3f min_k=%u max_k=%u n_expert=%u clamped=%d schedule=[%s]\n",
        caller_func,
        n_dense_lead,
        n_phys - 1,
        n_moe,
        static_cast<unsigned long long>(parsed.sum_k),
        parsed.mean_k,
        parsed.min_k,
        parsed.max_k,
        hparams.n_expert,
        parsed.clamped_count,
        sched_str.c_str());
}

} // namespace kyanite_minicpm5_layer_k

namespace kyanite_minicpm5_repulsion {

static float parse_beta_env() {
    const char * raw = std::getenv("MINICPM5_LOOP_REPULSION_BETA");
    if (!raw) {
        return 0.0f;
    }
    std::string s(raw);
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    if (a == b) {
        return 0.0f;
    }
    const std::string tok = s.substr(a, b - a);
    char * endptr = nullptr;
    errno = 0;
    const float val = std::strtof(tok.c_str(), &endptr);
    if (errno == ERANGE || endptr == tok.c_str() || *endptr != '\0' || !std::isfinite(val)) {
        throw std::runtime_error("MINICPM5_LOOP_REPULSION_BETA: invalid float value \"" + tok + "\"");
    }
    if (val < 0.0f) {
        throw std::runtime_error("MINICPM5_LOOP_REPULSION_BETA: negative beta=" + tok + " (must be >= 0.0)");
    }
    return val;
}

static void log_if_configured(const char * caller_func, bool loop_enabled, int passes) {
    const float beta = parse_beta_env();
    if (beta > 0.0f) {
        LLAMA_LOG_INFO(
            "%s: MINICPM5_LOOP_REPULSION_BETA active: beta=%.4f loop_active=%d passes=%d "
            "(cumulative GPU cross-pass expert repulsion across passes 0..p-1)\n",
            caller_func, beta, loop_enabled ? 1 : 0, passes);
    }
}

} // namespace kyanite_minicpm5_repulsion

void llama_model_minicpm5_moe::load_arch_hparams(llama_model_loader & ml) {
    if (hparams.n_embd_head_k_full != hparams.n_embd_head_v_full) {
        throw std::runtime_error("MiniCPM5 MoE requires equal key and value head sizes");
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,         hparams.expert_gating_func, false);

    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    }

    // Dynamic physical layer count (28L on MiniCPM5-15B-A2.5B, or any N-layer MiniCPM5-MoE)
    loop_n_phys = (int) hparams.n_layer();
    type = LLM_TYPE_UNKNOWN;

    const char * env_adapter = getenv_minicpm5_or_lfm2("MINICPM5_LOOP_ADAPTER", "LFM2_LOOP_ADAPTER");

    // Probe adapter header magic before any legacy pass-count branching:
    // unreadable, truncated (< 8 B), unrecognized, or unsupported adapter files fail closed
    // immediately and NEVER silently fall through to stock execution (even if LOOP_PASSES=1).
    bool is_kloop_v3 = false;
    if (env_adapter != nullptr) {
        const auto adapter_fmt = kyanite::minicpm5_kloop_v3::probe_kloop_adapter_file(env_adapter);
        is_kloop_v3 = (adapter_fmt == kyanite::minicpm5_kloop_v3::KloopFormat::KLOP_V3);
    }

    if (is_kloop_v3) {
        namespace kv3 = kyanite::minicpm5_kloop_v3;

        kv3::EnvOverrides env_ov;
        env_ov.has_layer_k_schedule = env_is_nonblank("MINICPM5_LAYER_K_SCHEDULE");
        env_ov.has_loop_passes      = env_either_nonblank("MINICPM5_LOOP_PASSES", "LFM2_LOOP_PASSES");
        env_ov.has_repulsion_beta   = env_is_nonblank("MINICPM5_LOOP_REPULSION_BETA");
        env_ov.has_loop_cd_omega    = env_either_nonblank("MINICPM5_LOOP_CD_OMEGA", "LFM2_LOOP_CD_OMEGA");
        env_ov.has_router_deltas    = env_either_nonblank("MINICPM5_LOOP_ROUTER_DELTAS", "LFM2_LOOP_ROUTER_DELTAS");
        env_ov.has_early_exit       = env_either_nonblank("MINICPM5_LOOP_EARLY_EXIT", "LFM2_LOOP_EARLY_EXIT");
        env_ov.has_halt_thresh      = env_either_nonblank("MINICPM5_LOOP_HALT_THRESH", "LFM2_LOOP_HALT_THRESH");
        env_ov.tls_passes_override  = g_minicpm5_active_passes_override;
        kv3::reject_conflicting_v3_env(env_ov);

        // Reject explicit --override-kv mutations of physical GGUF hyperparameters validated by v3.
        if (!ml.kv_overrides.empty()) {
            std::vector<std::string> override_keys;
            override_keys.reserve(ml.kv_overrides.size());
            for (const auto & kv : ml.kv_overrides) {
                override_keys.push_back(kv.first);
            }
            kv3::reject_conflicting_v3_kv_overrides(override_keys);
        }

        // Single private snapshot retained through load_arch_tensors (no reopen).
        std::vector<uint8_t> snapshot = kv3::read_file_snapshot(env_adapter);
        auto parsed_bundle = std::make_shared<kv3::KloopV3Bundle>(kv3::parse_kloop_v3(snapshot));

        // Verify physical GGUF uniformity & full-GQA compatibility before mutating hparams
        if (hparams.n_layer_nextn != 0u) {
            throw std::runtime_error(
                "MINICPM5_LOOP_ADAPTER: .kloop v3 forbids nextn_predict_layers > 0");
        }
        const uint32_t n_phys = hparams.n_layer();
        bool full_gqa = true;
        for (uint32_t il = 0u; il < n_phys; ++il) {
            if (hparams.is_swa(il) || hparams.is_recr(il) ||
                hparams.n_head_kv(il) == 0u || hparams.kv_source_impl[il] != il) {
                full_gqa = false;
                break;
            }
        }
        uint32_t baseline_k = 0u;
        if (hparams.n_layer_dense_lead < n_phys) {
            baseline_k = hparams.n_expert_used(hparams.n_layer_dense_lead);
            for (uint32_t il = hparams.n_layer_dense_lead; il < n_phys; ++il) {
                if (hparams.n_expert_used(il) != baseline_k) {
                    throw std::runtime_error(
                        "MINICPM5_LOOP_ADAPTER: .kloop v3 requires uniform physical baseline n_expert_used across MoE layers");
                }
            }
        }

        // Defense-in-depth: also verify baseline_k directly against un-overridden GGUF metadata.
        if (ml.metadata != nullptr) {
            const std::string exp_used_key = ml.llm_kv(LLM_KV_EXPERT_USED_COUNT);
            const int exp_used_kid = gguf_find_key(ml.metadata, exp_used_key.c_str());
            if (exp_used_kid >= 0) {
                const enum gguf_type kv_t = gguf_get_kv_type(ml.metadata, exp_used_kid);
                if (kv_t == GGUF_TYPE_UINT32) {
                    const uint32_t raw_k = gguf_get_val_u32(ml.metadata, exp_used_kid);
                    if (raw_k != baseline_k) {
                        throw std::runtime_error(
                            "MINICPM5_LOOP_ADAPTER: physical GGUF expert_used_count mismatch against overridden hparams");
                    }
                } else if (kv_t == GGUF_TYPE_INT32) {
                    const int32_t raw_k = gguf_get_val_i32(ml.metadata, exp_used_kid);
                    if (raw_k <= 0 || static_cast<uint32_t>(raw_k) != baseline_k) {
                        throw std::runtime_error(
                            "MINICPM5_LOOP_ADAPTER: physical GGUF expert_used_count mismatch against overridden hparams");
                    }
                } else if (kv_t == GGUF_TYPE_ARRAY &&
                           gguf_get_arr_type(ml.metadata, exp_used_kid) == GGUF_TYPE_UINT32 &&
                           gguf_get_arr_n(ml.metadata, exp_used_kid) == n_phys) {
                    const auto * raw_arr = static_cast<const uint32_t *>(gguf_get_arr_data(ml.metadata, exp_used_kid));
                    for (uint32_t il = hparams.n_layer_dense_lead; il < n_phys; ++il) {
                        if (raw_arr[il] != baseline_k) {
                            throw std::runtime_error(
                                "MINICPM5_LOOP_ADAPTER: physical GGUF expert_used_count array mismatch against overridden hparams");
                        }
                    }
                }
            }
        }

        kv3::ModelCompatibility compat;
        compat.n_layer              = n_phys;
        compat.n_embd               = hparams.n_embd;
        compat.n_expert             = hparams.n_expert;
        compat.n_expert_used        = baseline_k;
        compat.n_layer_dense_lead   = hparams.n_layer_dense_lead;
        compat.n_expert_groups      = hparams.n_expert_groups;
        compat.is_sigmoid_gating    = (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID);
        compat.expert_weights_norm  = hparams.expert_weights_norm;
        compat.expert_weights_scale = hparams.expert_weights_scale;
        compat.is_full_gqa          = full_gqa;
        kv3::validate_against_model(*parsed_bundle, compat);

        kv3::PassSpecSelection pass_spec = kv3::parse_pass_spec(
            std::getenv("MINICPM5_LOOP_PASS_SPEC"),
            parsed_bundle->header.Q,
            parsed_bundle->header.scoring);

        // Respect explicit MINICPM5_LOOP_PLAN_IDX pin consistently across model queries,
        // llama_init_from_model, and llama-server (never treat a pinned model as auto).
        {
            const char * env_idx = std::getenv("MINICPM5_LOOP_PLAN_IDX");
            if (env_idx != nullptr) {
                std::string s(env_idx);
                size_t a = 0;
                while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
                    ++a;
                }
                size_t b = s.size();
                while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
                    --b;
                }
                if (a < b) {
                    const std::string tok = s.substr(a, b - a);
                    uint64_t parsed = 0u;
                    for (char ch : tok) {
                        if (ch < '0' || ch > '9') {
                            throw std::runtime_error("MINICPM5_LOOP_PLAN_IDX: invalid integer '" + tok + "'");
                        }
                        parsed = parsed * 10u + static_cast<uint64_t>(ch - '0');
                        if (parsed >= parsed_bundle->header.Q) {
                            throw std::runtime_error(
                                "MINICPM5_LOOP_PLAN_IDX: plan index " + tok + " out of range for Q=" +
                                std::to_string(parsed_bundle->header.Q));
                        }
                    }
                    if (pass_spec.kind == kv3::PassSpecKind::TIER &&
                        static_cast<uint32_t>(parsed) != pass_spec.plan_index) {
                        throw std::runtime_error(
                            "MINICPM5_LOOP_PLAN_IDX conflicts with MINICPM5_LOOP_PASS_SPEC=tier=" +
                            std::to_string(pass_spec.plan_index));
                    }
                    if (pass_spec.kind == kv3::PassSpecKind::AUTO) {
                        pass_spec.kind       = kv3::PassSpecKind::TIER;
                        pass_spec.plan_index = static_cast<uint32_t>(parsed);
                    }
                }
            }
        }

        // Take physical snapshot before mutating hparams arrays
        const auto phys_n_head        = hparams.n_head_arr;
        const auto phys_n_head_kv     = hparams.n_head_kv_arr;
        const auto phys_n_ff          = hparams.n_ff_arr;
        const auto phys_n_ff_exp      = hparams.n_ff_exp_arr;
        const auto phys_rope_pattern  = hparams.rope_pattern;
        const auto phys_is_swa        = hparams.is_swa_impl;
        const auto phys_is_recr       = hparams.is_recr_impl;

        const uint32_t logical_count = parsed_bundle->logical_count;
        GGML_ASSERT(logical_count <= LLAMA_MAX_LAYERS);

        for (uint32_t slot = n_phys; slot < logical_count; ++slot) {
            const uint32_t phys = parsed_bundle->slot_to_physical[slot];
            hparams.n_head_arr[slot]       = phys_n_head[phys];
            hparams.n_head_kv_arr[slot]    = phys_n_head_kv[phys];
            hparams.n_ff_arr[slot]         = phys_n_ff[phys];
            hparams.n_ff_exp_arr[slot]     = phys_n_ff_exp[phys];
            hparams.rope_pattern[slot]     = phys_rope_pattern[phys];
            hparams.is_swa_impl[slot]      = phys_is_swa[phys];
            hparams.is_recr_impl[slot]     = phys_is_recr[phys];
            hparams.kv_source_impl[slot]   = slot;
        }
        for (uint32_t slot = 0u; slot < logical_count; ++slot) {
            const uint32_t phys = parsed_bundle->slot_to_physical[slot];
            if (phys >= parsed_bundle->header.A && phys < parsed_bundle->header.Z) {
                hparams.n_expert_used_arr[slot] = parsed_bundle->slot_max_k[slot];
            } else {
                hparams.n_expert_used_arr[slot] = parsed_bundle->header.B;
            }
        }
        hparams.n_layer_all             = logical_count;
        hparams.expert_weights_norm_eps = 1e-20f;

        // Compute stable physical model fingerprint for KV state & graph binding
        {
            kyanite::sha256::Sha256 hasher;
            auto put_u32 = [&](uint32_t v) {
                const uint8_t b[4] = {
                    static_cast<uint8_t>(v & 0xFFu),
                    static_cast<uint8_t>((v >> 8u) & 0xFFu),
                    static_cast<uint8_t>((v >> 16u) & 0xFFu),
                    static_cast<uint8_t>((v >> 24u) & 0xFFu),
                };
                hasher.update(b, sizeof(b));
            };
            auto put_f32 = [&](float f) {
                uint32_t bits = 0u;
                std::memcpy(&bits, &f, sizeof(bits));
                put_u32(bits);
            };
            static constexpr char kModelDomain[] = "SANDRUNE_MINICPM5_PHYS_MODEL_V1";
            hasher.update(reinterpret_cast<const uint8_t *>(kModelDomain), sizeof(kModelDomain));
            put_u32(static_cast<uint32_t>(arch));
            put_u32(n_phys);
            put_u32(hparams.n_embd);
            put_u32(hparams.n_expert);
            put_u32(baseline_k);
            put_u32(hparams.n_layer_dense_lead);
            put_u32(hparams.n_expert_shared);
            put_u32(hparams.n_embd_head_k_full);
            put_u32(hparams.n_embd_head_v_full);
            put_u32(hparams.n_rot());
            put_u32(static_cast<uint32_t>(hparams.rope_type));
            put_f32(hparams.f_norm_rms_eps);
            put_f32(hparams.expert_weights_scale);
            for (uint32_t il = 0u; il < n_phys; ++il) {
                put_u32(phys_n_head[il]);
                put_u32(phys_n_head_kv[il]);
                put_u32(phys_n_ff[il]);
                put_u32(phys_n_ff_exp[il]);
                put_u32(phys_rope_pattern[il] ? 1u : 0u);
            }
            loop_v3_model_fp = hasher.finalize();
        }

        // Publish validated immutable metadata & retained snapshot
        loop_adapter_path     = env_adapter;
        loop_core_start       = (int) parsed_bundle->header.A;
        loop_core_end         = (int) parsed_bundle->header.Z;
        loop_mixer_rank       = (int) parsed_bundle->header.R;
        loop_max_passes       = (int) parsed_bundle->header.P;
        loop_depth_scale_mode = parsed_bundle->header.decay;
        loop_flags            = parsed_bundle->header.flags;
        loop_format_version   = parsed_bundle->header.version;
        loop_is_legacy_v4     = false;
        loop_delta_rms_match  = parsed_bundle->header.has_delta_rms_match();
        loop_v3_pass_spec     = pass_spec;
        loop_v3_snapshot      = std::move(snapshot);
        loop_v3_bundle        = std::move(parsed_bundle);

        LLAMA_LOG_INFO(
            "%s: .kloop v3 parsed & compiled: adapter=%s flags=0x%x Q=%u scoring=%u P=%u "
            "core=[%u,%u) phys=%u -> logical=%u sha256=%s\n",
            __func__,
            loop_adapter_path.c_str(),
            loop_v3_bundle->header.flags,
            loop_v3_bundle->header.Q,
            loop_v3_bundle->header.scoring,
            loop_v3_bundle->header.P,
            loop_v3_bundle->header.A,
            loop_v3_bundle->header.Z,
            loop_v3_bundle->header.N,
            loop_v3_bundle->logical_count,
            kv3::sha256_hex(loop_v3_bundle->header.full_file_sha256).c_str());
        return;
    }

    if (env_is_nonblank("MINICPM5_LOOP_PASS_SPEC")) {
        throw std::runtime_error("MINICPM5_LOOP_PASS_SPEC requires a .kloop v3 adapter");
    }

    kyanite_minicpm5_layer_k::apply_if_configured(hparams, __func__);

    if (env_adapter != nullptr) {
        int passes = 2;
        if (const char * env_p = getenv_minicpm5_or_lfm2("MINICPM5_LOOP_PASSES", "LFM2_LOOP_PASSES")) {
            passes = std::atoi(env_p);
        }
        float omega = 0.0f;
        if (const char * env_o = getenv_minicpm5_or_lfm2("MINICPM5_LOOP_CD_OMEGA", "LFM2_LOOP_CD_OMEGA")) {
            omega = std::strtof(env_o, nullptr);
        }
        bool use_router_deltas = true;
        if (const char * env_rd = getenv_minicpm5_or_lfm2("MINICPM5_LOOP_ROUTER_DELTAS", "LFM2_LOOP_ROUTER_DELTAS")) {
            use_router_deltas = std::atoi(env_rd) != 0;
        }
        // Ouro halting head is OFF by default; enabled explicitly via
        // MINICPM5_LOOP_HALT_THRESH (> 0) or MINICPM5_LOOP_EARLY_EXIT=1 (or LFM2_* aliases).
        bool  halt_requested  = false;
        float halt_thresh_env = -1.0f;
        if (const char * env_ee = getenv_minicpm5_or_lfm2("MINICPM5_LOOP_EARLY_EXIT", "LFM2_LOOP_EARLY_EXIT")) {
            if (std::atoi(env_ee) != 0) {
                halt_requested = true;
            }
        }
        if (const char * env_ht = getenv_minicpm5_or_lfm2("MINICPM5_LOOP_HALT_THRESH", "LFM2_LOOP_HALT_THRESH")) {
            const float val = std::strtof(env_ht, nullptr);
            if (val > 0.0f) {
                halt_thresh_env = val;
                halt_requested  = true;
            } else {
                halt_requested = false;
            }
        }

        if (passes >= 2) {
            // Single-open TOCTOU-safe snapshot (O_NOFOLLOW + S_ISREG + <= 512 MiB)
            loop_v2_snapshot = kyanite::minicpm5_kloop_v3::read_file_snapshot(env_adapter);
            bool is_legacy_v4 = false;
            const kloop_v2_header hdr = read_kloop_header_snapshot(loop_v2_snapshot, env_adapter, is_legacy_v4);
            validate_kloop_v2_header_bounds(
                hdr, is_legacy_v4, (int64_t) hparams.n_embd, loop_n_phys,
                hparams.n_expert, loop_v2_snapshot.size(), "MINICPM5_LOOP_ADAPTER");

            loop_adapter_path      = env_adapter;
            loop_passes            = passes;
            loop_cd_omega          = omega;
            loop_core_start        = (int) hdr.core_start;
            loop_core_end          = (int) hdr.core_end;
            loop_mixer_rank        = (int) hdr.mixer_rank;
            loop_max_passes        = std::max(2, (int) hdr.max_passes);
            loop_depth_scale_mode  = hdr.depth_scale_mode;
            loop_flags             = hdr.flags;
            loop_format_version    = hdr.version;
            loop_is_legacy_v4      = is_legacy_v4;
            loop_delta_rms_match   = (hdr.flags & MINICPM5_KLOOP_FLAG_DELTA_RMS_MATCH) != 0;
            loop_use_cd            = std::fabs(omega) > 1e-6f;
            loop_use_router_deltas = use_router_deltas;
            loop_halt_requested    = halt_requested;
            loop_halt_thresh_env   = halt_thresh_env;

            // Pure KV-cache virtual layer expansion (MiniCPM5 has ZERO ShortConv / recurrent layers)
            const int n_core  = loop_core_end - loop_core_start;
            const int n_coda  = loop_n_phys - loop_core_end;
            const int n_total = loop_n_phys + (loop_passes - 1) * n_core + (loop_use_cd ? n_coda : 0);
            GGML_ASSERT(n_total <= (int) LLAMA_MAX_LAYERS);

            auto copy_layer_hparams = [&](int dst, int src) {
                hparams.n_head_arr[dst]        = hparams.n_head_arr[src];
                hparams.n_head_kv_arr[dst]     = hparams.n_head_kv_arr[src];
                hparams.n_ff_arr[dst]          = hparams.n_ff_arr[src];
                hparams.n_ff_exp_arr[dst]      = hparams.n_ff_exp_arr[src];
                hparams.n_expert_used_arr[dst] = hparams.n_expert_used_arr[src];
                hparams.is_swa_impl[dst]       = hparams.is_swa_impl[src];
                hparams.is_recr_impl[dst]      = hparams.is_recr_impl[src];
            };

            for (int p = 1; p < loop_passes; ++p) {
                for (int il = loop_core_start; il < loop_core_end; ++il) {
                    copy_layer_hparams(loop_core_slot(p, il), il);
                }
            }
            if (loop_use_cd) {
                for (int il = loop_core_end; il < loop_n_phys; ++il) {
                    copy_layer_hparams(loop_cd_coda_slot(il), il);
                }
            }
            hparams.n_layer_all = (uint32_t) n_total;

            LLAMA_LOG_INFO("%s: Open-Channel v5 MiniCPM5 loop enabled: fmt=%s v%u flags=0x%x adapter=%s T=%d omega=%.3f core=[%d,%d) phys=%d -> logical=%d depth_mode=%u router_deltas=%d halt_req=%d\n",
                __func__, loop_is_legacy_v4 ? "KLOOP4" : "KLOP", loop_format_version, loop_flags,
                loop_adapter_path.c_str(), loop_passes, loop_cd_omega,
                loop_core_start, loop_core_end, loop_n_phys, n_total,
                loop_depth_scale_mode, loop_use_router_deltas ? 1 : 0, loop_halt_requested ? 1 : 0);
        }
    }
}

void llama_model_minicpm5_moe::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    kyanite_minicpm5_repulsion::log_if_configured(__func__, loop_active(), loop_passes);
    const int64_t n_expert_shared = hparams.n_expert_shared;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    const int64_t n_ff_exp = hparams.n_ff_exp();

    const int n_phys = loop_n_phys > 0 ? loop_n_phys : n_layer;
    for (int i = 0; i < n_phys; ++i) {
        auto & layer = layers[i];

        // attention pre-normalization
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);

        // attention projections
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // attention gating
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // FFN pre-normalization
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);

        if (static_cast<uint32_t>(i) >= hparams.n_layer_dense_lead) {
            // MoE layers
            layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, 0);

            // grouped expert weights
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);

            // shared expert
            if (n_expert_shared > 0) {
                const int64_t n_ff_shexp = n_ff_exp * n_expert_shared;
                layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, 0);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);
                layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, 0);
            }
        } else {
            // Dense layers
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        }
    }

    // Share physical weights across virtual loop/LoopCD slots; each slot keeps isolated full-attention KV cache.
    if (loop_v3_active()) {
        namespace kv3 = kyanite::minicpm5_kloop_v3;
        const auto & bundle = *loop_v3_bundle;
        const auto & hdr    = bundle.header;

        if (loop_v3_snapshot.size() != hdr.file_length) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: missing retained v3 snapshot during tensor upload");
        }

        for (uint32_t slot = static_cast<uint32_t>(n_phys); slot < bundle.logical_count; ++slot) {
            const uint32_t phys = bundle.slot_to_physical[slot];
            layers[slot] = layers[phys];
        }

        const int64_t D = static_cast<int64_t>(hdr.D);
        const int64_t R = static_cast<int64_t>(hdr.R);
        const int64_t P = static_cast<int64_t>(hdr.P);
        const int64_t S = static_cast<int64_t>(hdr.pass_slots());
        const int64_t L = static_cast<int64_t>(hdr.L);
        const int64_t E = static_cast<int64_t>(hdr.E);
        const int64_t r = static_cast<int64_t>(hdr.r);

        const size_t n_mix = bundle.mixers.size();
        const size_t n_tensors =
            n_mix * 5u
            + (bundle.router.present ? static_cast<size_t>(S * L) : 0u)
            + (bundle.router.has_lora ? static_cast<size_t>(S + S * L) : 0u)
            + (bundle.halting_head.present ? 3u : 0u)
            + (bundle.skip_bridge.present ? static_cast<size_t>(P + S) : 0u)
            + 16u;

        ggml_init_params gp = {
            /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_guard(ggml_init(gp), &ggml_free);
        if (!ctx_guard) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: ggml_init failed for .kloop v3");
        }

        minicpm5_v5_mixer              new_entry_mixer{};
        std::vector<minicpm5_v5_mixer> new_layer_mixers(static_cast<size_t>(n_phys), minicpm5_v5_mixer{});
        std::vector<minicpm5_v5_mixer *> targets;
        targets.reserve(n_mix);

        for (size_t m = 0u; m < n_mix; ++m) {
            const auto & md = bundle.mixers[m];
            minicpm5_v5_mixer * dst = (md.layer_id == -1)
                ? &new_entry_mixer
                : &new_layer_mixers[static_cast<size_t>(md.layer_id)];
            dst->layer_id         = md.layer_id;
            dst->tanh_delta_scale = md.tanh_delta_scale;
            dst->pass_scales      = md.pass_scales;
            dst->norm_h           = ggml_new_tensor_1d(ctx_guard.get(), GGML_TYPE_F32, D);
            dst->norm_s           = ggml_new_tensor_1d(ctx_guard.get(), GGML_TYPE_F32, D);
            dst->w_down           = ggml_new_tensor_2d(ctx_guard.get(), GGML_TYPE_F32, 2 * D, R);
            dst->w_up             = ggml_new_tensor_2d(ctx_guard.get(), GGML_TYPE_F32, R, D);
            dst->tanh_gate        = ggml_new_tensor_1d(ctx_guard.get(), GGML_TYPE_F32, D);
            ggml_format_name(dst->norm_h,    "kloop.v3.m%d.norm_h",    md.layer_id);
            ggml_format_name(dst->norm_s,    "kloop.v3.m%d.norm_s",    md.layer_id);
            ggml_format_name(dst->w_down,    "kloop.v3.m%d.w_down",    md.layer_id);
            ggml_format_name(dst->w_up,      "kloop.v3.m%d.w_up",      md.layer_id);
            ggml_format_name(dst->tanh_gate, "kloop.v3.m%d.tanh_gate", md.layer_id);
            targets.push_back(dst);
        }

        minicpm5_router_deltas new_router{};
        if (bundle.router.present) {
            new_router.max_pass_slots    = static_cast<int32_t>(S);
            new_router.num_moe_layers    = static_cast<int32_t>(L);
            new_router.num_experts       = static_cast<int32_t>(E);
            new_router.router_delta_rank = bundle.router.has_lora ? static_cast<int32_t>(r) : 0;
            new_router.phys_to_moe_idx.assign(static_cast<size_t>(n_phys), -1);
            for (int64_t li = 0; li < L; ++li) {
                const int32_t lid = bundle.router.moe_layer_ids[static_cast<size_t>(li)];
                new_router.phys_to_moe_idx[static_cast<size_t>(lid)] = static_cast<int32_t>(li);
            }
            new_router.bias.resize(static_cast<size_t>(S * L), nullptr);
            for (int64_t p = 0; p < S; ++p) {
                for (int64_t li = 0; li < L; ++li) {
                    const size_t flat = static_cast<size_t>(p * L + li);
                    ggml_tensor * tb = ggml_new_tensor_1d(ctx_guard.get(), GGML_TYPE_F32, E);
                    ggml_format_name(tb, "kloop.v3.r_bias.p%lld.l%d",
                        (long long) (p + 1), bundle.router.moe_layer_ids[static_cast<size_t>(li)]);
                    new_router.bias[flat] = tb;
                }
            }
            if (bundle.router.has_lora) {
                new_router.lora_down.resize(static_cast<size_t>(S), nullptr);
                new_router.lora_up.resize(static_cast<size_t>(S * L), nullptr);
                for (int64_t p = 0; p < S; ++p) {
                    ggml_tensor * td = ggml_new_tensor_2d(ctx_guard.get(), GGML_TYPE_F32, D, r);
                    ggml_format_name(td, "kloop.v3.r_lora_down.p%lld", (long long) (p + 1));
                    new_router.lora_down[static_cast<size_t>(p)] = td;
                    for (int64_t li = 0; li < L; ++li) {
                        const size_t flat = static_cast<size_t>(p * L + li);
                        ggml_tensor * tu = ggml_new_tensor_2d(ctx_guard.get(), GGML_TYPE_F32, r, E);
                        ggml_format_name(tu, "kloop.v3.r_lora_up.p%lld.l%d",
                            (long long) (p + 1), bundle.router.moe_layer_ids[static_cast<size_t>(li)]);
                        new_router.lora_up[flat] = tu;
                    }
                }
            }
        }

        minicpm5_halting_head new_halt{};
        if (bundle.halting_head.present) {
            new_halt.loaded         = true;
            new_halt.enabled        = false;
            new_halt.halt_threshold = hdr.halt_threshold;
            new_halt.norm_weight    = ggml_new_tensor_1d(ctx_guard.get(), GGML_TYPE_F32, D);
            new_halt.proj_weight    = ggml_new_tensor_2d(ctx_guard.get(), GGML_TYPE_F32, D, 1);
            new_halt.proj_bias      = ggml_new_tensor_1d(ctx_guard.get(), GGML_TYPE_F32, 1);
            ggml_set_name(new_halt.norm_weight, "kloop.v3.halt.norm_weight");
            ggml_set_name(new_halt.proj_weight, "kloop.v3.halt.proj_weight");
            ggml_set_name(new_halt.proj_bias,   "kloop.v3.halt.proj_bias");
        }

        minicpm5_skip_bridge new_bridge{};
        if (bundle.skip_bridge.present) {
            new_bridge.loaded           = true;
            new_bridge.max_passes       = hdr.P;
            new_bridge.pass_res_scale   = bundle.skip_bridge.pass_res_scale;
            new_bridge.skip_norm_gate   = bundle.skip_bridge.skip_norm_gate;
            new_bridge.pass_entry_blend = bundle.skip_bridge.pass_entry_blend;
            new_bridge.skip_norm_weights.resize(static_cast<size_t>(P), nullptr);
            for (int64_t p = 0; p < P; ++p) {
                ggml_tensor * tw = ggml_new_tensor_1d(ctx_guard.get(), GGML_TYPE_F32, D);
                ggml_format_name(tw, "kloop.v3.bridge.skip_norm.p%lld", (long long) p);
                new_bridge.skip_norm_weights[static_cast<size_t>(p)] = tw;
            }
            new_bridge.pass_bridge_norm_weights.resize(static_cast<size_t>(S), nullptr);
            for (int64_t s = 0; s < S; ++s) {
                ggml_tensor * tw = ggml_new_tensor_1d(ctx_guard.get(), GGML_TYPE_F32, D);
                ggml_format_name(tw, "kloop.v3.bridge.entry_norm.p%lld", (long long) (s + 1));
                new_bridge.pass_bridge_norm_weights[static_cast<size_t>(s)] = tw;
            }
        }

        auto * dev  = dev_layer(loop_core_start);
        auto * buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf_guard(
            ggml_backend_alloc_ctx_tensors_from_buft(ctx_guard.get(), buft),
            &ggml_backend_buffer_free);
        if (!buf_guard) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: backend tensor alloc failed for .kloop v3");
        }
        ggml_backend_buffer_set_usage(buf_guard.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float> tmp;
        const uint8_t * snap_ptr = loop_v3_snapshot.data();
        const size_t    snap_len = loop_v3_snapshot.size();
        auto upload_span = [&](ggml_tensor * t, const kv3::TensorSpan & span) {
            kv3::decode_f32_span(snap_ptr, snap_len, span, tmp);
            ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size() * sizeof(float));
        };
        auto upload_slice = [&](ggml_tensor * t, const kv3::TensorSpan & base, uint64_t elem_off, uint64_t elem_cnt) {
            kv3::TensorSpan sub;
            sub.byte_offset = base.byte_offset + elem_off * 4u;
            sub.byte_length = elem_cnt * 4u;
            sub.n_elements  = elem_cnt;
            upload_span(t, sub);
        };

        for (size_t m = 0u; m < n_mix; ++m) {
            const auto & md = bundle.mixers[m];
            minicpm5_v5_mixer * dst = targets[m];
            upload_span(dst->norm_h,    md.norm_h);
            upload_span(dst->norm_s,    md.norm_s);
            upload_span(dst->w_down,    md.w_down);
            upload_span(dst->w_up,      md.w_up);
            upload_span(dst->tanh_gate, md.tanh_gate);
        }

        if (bundle.router.present) {
            for (int64_t p = 0; p < S; ++p) {
                for (int64_t li = 0; li < L; ++li) {
                    const size_t flat = static_cast<size_t>(p * L + li);
                    upload_slice(new_router.bias[flat], bundle.router.bias,
                        static_cast<uint64_t>(flat) * static_cast<uint64_t>(E), static_cast<uint64_t>(E));
                }
            }
            if (bundle.router.has_lora) {
                for (int64_t p = 0; p < S; ++p) {
                    upload_slice(new_router.lora_down[static_cast<size_t>(p)], bundle.router.lora_down,
                        static_cast<uint64_t>(p) * static_cast<uint64_t>(r * D), static_cast<uint64_t>(r * D));
                    for (int64_t li = 0; li < L; ++li) {
                        const size_t flat = static_cast<size_t>(p * L + li);
                        upload_slice(new_router.lora_up[flat], bundle.router.lora_up,
                            static_cast<uint64_t>(flat) * static_cast<uint64_t>(E * r), static_cast<uint64_t>(E * r));
                    }
                }
            }
        }

        if (bundle.halting_head.present) {
            upload_span(new_halt.norm_weight, bundle.halting_head.norm_weight);
            upload_span(new_halt.proj_weight, bundle.halting_head.proj_weight);
            upload_span(new_halt.proj_bias,   bundle.halting_head.proj_bias);
        }

        if (bundle.skip_bridge.present) {
            for (int64_t p = 0; p < P; ++p) {
                upload_slice(new_bridge.skip_norm_weights[static_cast<size_t>(p)],
                    bundle.skip_bridge.skip_norm_weights,
                    static_cast<uint64_t>(p) * static_cast<uint64_t>(D), static_cast<uint64_t>(D));
            }
            for (int64_t s = 0; s < S; ++s) {
                upload_slice(new_bridge.pass_bridge_norm_weights[static_cast<size_t>(s)],
                    bundle.skip_bridge.pass_bridge_norm_weights,
                    static_cast<uint64_t>(s) * static_cast<uint64_t>(D), static_cast<uint64_t>(D));
            }
        }

        // Atomic publication after full upload succeeds
        loop_entry_mixer  = std::move(new_entry_mixer);
        loop_layer_mixers = std::move(new_layer_mixers);
        loop_router       = std::move(new_router);
        loop_halt         = std::move(new_halt);
        loop_v3_bridge    = std::move(new_bridge);
        loop_ctx          = ctx_guard.release();
        loop_buf          = buf_guard.release();

        loop_v3_snapshot.clear();
        loop_v3_snapshot.shrink_to_fit();

        LLAMA_LOG_INFO(
            "%s: uploaded .kloop v3 tensors: mixers=%zu router=%d (lora_r=%lld) halt=%d bridge=%d total=%.2f MiB on %s\n",
            __func__, n_mix, bundle.router.present ? 1 : 0,
            (long long) (bundle.router.has_lora ? r : 0),
            bundle.halting_head.present ? 1 : 0,
            bundle.skip_bridge.present ? 1 : 0,
            ggml_backend_buffer_get_size(loop_buf) / (1024.0 * 1024.0),
            ggml_backend_buffer_name(loop_buf));
    } else if (loop_active()) {
        for (int p = 1; p < loop_passes; ++p) {
            for (int il = loop_core_start; il < loop_core_end; ++il) {
                layers[loop_core_slot(p, il)] = layers[il];
            }
        }
        if (loop_use_cd) {
            for (int il = loop_core_end; il < n_phys; ++il) {
                layers[loop_cd_coda_slot(il)] = layers[il];
            }
        }

        // Load .kloop (legacy KLOOP4 v4 or KLOP v1/v2) tensors strictly from the validated single-open snapshot
        if (loop_v2_snapshot.empty()) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: missing validated adapter snapshot for " + loop_adapter_path);
        }
        std::istringstream in(
            std::string(reinterpret_cast<const char *>(loop_v2_snapshot.data()), loop_v2_snapshot.size()),
            std::ios::binary);
        bool is_legacy_v4 = false;
        const kloop_v2_header hdr = read_kloop_header_stream(in, loop_adapter_path, is_legacy_v4);
        validate_kloop_v2_header_bounds(
            hdr, is_legacy_v4, (int64_t) hparams.n_embd, loop_n_phys,
            hparams.n_expert, loop_v2_snapshot.size(), "MINICPM5_LOOP_ADAPTER");
        // Release raw snapshot bytes once parsed into stream
        loop_v2_snapshot.clear();
        loop_v2_snapshot.shrink_to_fit();

        const int64_t D            = (int64_t) hdr.hidden_size;
        const int64_t R            = (int64_t) hdr.mixer_rank;
        const size_t  n_mix        = (size_t) hdr.n_mixers;
        const int     n_pass_slots = std::max(1, (int) hdr.max_passes - 1);

        const bool has_pass_scales  = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & MINICPM5_KLOOP_FLAG_HAS_PASS_SCALES) != 0);
        const bool has_router_bias  = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & MINICPM5_KLOOP_FLAG_HAS_ROUTER_BIAS) != 0)
                                      && hdr.num_moe_layers > 0 && hdr.num_experts > 0;
        const bool has_router_lora  = has_router_bias && ((hdr.flags & MINICPM5_KLOOP_FLAG_HAS_ROUTER_LORA) != 0)
                                      && hdr.router_delta_rank > 0;
        const bool has_halting_head = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & MINICPM5_KLOOP_FLAG_HAS_HALTING_HEAD) != 0);

        // Section 1: Open-Channel mixers (+ optional per-pass scales)
        struct raw_mixer_blob {
            int32_t            layer_id;
            float              tanh_ds;
            std::vector<float> norm_h;
            std::vector<float> norm_s;
            std::vector<float> w_down;
            std::vector<float> w_up;
            std::vector<float> tanh_gate;
            std::vector<float> pass_scales;
        };
        std::vector<raw_mixer_blob> blobs(n_mix);
        for (size_t m = 0; m < n_mix; ++m) {
            auto & b = blobs[m];
            in.read(reinterpret_cast<char *>(&b.layer_id), sizeof(b.layer_id));
            in.read(reinterpret_cast<char *>(&b.tanh_ds),  sizeof(b.tanh_ds));
            b.norm_h.resize((size_t) D);
            b.norm_s.resize((size_t) D);
            b.w_down.resize((size_t) (R * 2 * D));
            b.w_up.resize((size_t) (D * R));
            b.tanh_gate.resize((size_t) D);
            in.read(reinterpret_cast<char *>(b.norm_h.data()),    (std::streamsize) (b.norm_h.size()    * sizeof(float)));
            in.read(reinterpret_cast<char *>(b.norm_s.data()),    (std::streamsize) (b.norm_s.size()    * sizeof(float)));
            in.read(reinterpret_cast<char *>(b.w_down.data()),    (std::streamsize) (b.w_down.size()    * sizeof(float)));
            in.read(reinterpret_cast<char *>(b.w_up.data()),      (std::streamsize) (b.w_up.size()      * sizeof(float)));
            in.read(reinterpret_cast<char *>(b.tanh_gate.data()), (std::streamsize) (b.tanh_gate.size() * sizeof(float)));
            if (has_pass_scales) {
                b.pass_scales.resize((size_t) n_pass_slots);
                in.read(reinterpret_cast<char *>(b.pass_scales.data()), (std::streamsize) (b.pass_scales.size() * sizeof(float)));
            }
            if (!in) {
                throw std::runtime_error("MINICPM5_LOOP_ADAPTER: truncated mixer data in " + loop_adapter_path);
            }
        }

        // Section 2: Pass-Conditioned MoE Router Deltas (bias + optional rank-r LoRA)
        std::vector<int32_t> raw_moe_layer_ids;
        std::vector<float>   raw_router_bias;
        std::vector<float>   raw_router_lora_down;
        std::vector<float>   raw_router_lora_up;
        const int64_t n_moe_l  = (int64_t) hdr.num_moe_layers;
        const int64_t n_exp    = (int64_t) hdr.num_experts;
        const int64_t r_rank   = (int64_t) hdr.router_delta_rank;
        if (has_router_bias) {
            if (n_exp != (int64_t) hparams.n_expert) {
                throw std::runtime_error("MINICPM5_LOOP_ADAPTER: router num_experts mismatch");
            }
            raw_moe_layer_ids.resize((size_t) n_moe_l);
            raw_router_bias.resize((size_t) (n_pass_slots * n_moe_l * n_exp));
            in.read(reinterpret_cast<char *>(raw_moe_layer_ids.data()), (std::streamsize) (raw_moe_layer_ids.size() * sizeof(int32_t)));
            in.read(reinterpret_cast<char *>(raw_router_bias.data()),   (std::streamsize) (raw_router_bias.size()   * sizeof(float)));
            if (has_router_lora) {
                raw_router_lora_down.resize((size_t) (n_pass_slots * r_rank * D));
                raw_router_lora_up.resize((size_t) (n_pass_slots * n_moe_l * n_exp * r_rank));
                in.read(reinterpret_cast<char *>(raw_router_lora_down.data()), (std::streamsize) (raw_router_lora_down.size() * sizeof(float)));
                in.read(reinterpret_cast<char *>(raw_router_lora_up.data()),   (std::streamsize) (raw_router_lora_up.size()   * sizeof(float)));
            }
            if (!in) {
                throw std::runtime_error("MINICPM5_LOOP_ADAPTER: truncated router delta data in " + loop_adapter_path);
            }
        }

        // Section 3: Optional Ouro Halting Head
        std::vector<float> raw_halt_norm;
        std::vector<float> raw_halt_proj_w;
        std::vector<float> raw_halt_proj_b;
        if (has_halting_head) {
            raw_halt_norm.resize((size_t) D);
            raw_halt_proj_w.resize((size_t) D);
            raw_halt_proj_b.resize(1);
            in.read(reinterpret_cast<char *>(raw_halt_norm.data()),   (std::streamsize) (raw_halt_norm.size()   * sizeof(float)));
            in.read(reinterpret_cast<char *>(raw_halt_proj_w.data()), (std::streamsize) (raw_halt_proj_w.size() * sizeof(float)));
            in.read(reinterpret_cast<char *>(raw_halt_proj_b.data()), (std::streamsize) (raw_halt_proj_b.size() * sizeof(float)));
            if (!in) {
                throw std::runtime_error("MINICPM5_LOOP_ADAPTER: truncated halting head data in " + loop_adapter_path);
            }
        }

        const size_t n_tensors =
            n_mix * 5
            + (has_router_bias ? (size_t) (n_pass_slots * n_moe_l) : 0)
            + (has_router_lora ? (size_t) (n_pass_slots + n_pass_slots * n_moe_l) : 0)
            + (has_halting_head ? 3 : 0)
            + 16;

        ggml_init_params gp = {
            /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        loop_ctx = ggml_init(gp);
        if (!loop_ctx) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: ggml_init failed");
        }

        loop_layer_mixers.assign((size_t) n_phys, minicpm5_v5_mixer{});
        std::vector<minicpm5_v5_mixer *> targets;
        targets.reserve(n_mix);

        for (size_t m = 0; m < n_mix; ++m) {
            const auto & b = blobs[m];
            minicpm5_v5_mixer * dst = nullptr;
            if (b.layer_id == -1) {
                dst = &loop_entry_mixer;
            } else if (b.layer_id >= 0 && b.layer_id < n_phys) {
                dst = &loop_layer_mixers[(size_t) b.layer_id];
            } else {
                throw std::runtime_error("MINICPM5_LOOP_ADAPTER: mixer layer_id out of range");
            }
            dst->layer_id         = b.layer_id;
            dst->tanh_delta_scale = b.tanh_ds;
            dst->pass_scales      = b.pass_scales;
            dst->norm_h           = ggml_new_tensor_1d(loop_ctx, GGML_TYPE_F32, D);
            dst->norm_s           = ggml_new_tensor_1d(loop_ctx, GGML_TYPE_F32, D);
            dst->w_down           = ggml_new_tensor_2d(loop_ctx, GGML_TYPE_F32, 2 * D, R);
            dst->w_up             = ggml_new_tensor_2d(loop_ctx, GGML_TYPE_F32, R, D);
            dst->tanh_gate        = ggml_new_tensor_1d(loop_ctx, GGML_TYPE_F32, D);
            ggml_format_name(dst->norm_h,    "kloop.m%d.norm_h",    b.layer_id);
            ggml_format_name(dst->norm_s,    "kloop.m%d.norm_s",    b.layer_id);
            ggml_format_name(dst->w_down,    "kloop.m%d.w_down",    b.layer_id);
            ggml_format_name(dst->w_up,      "kloop.m%d.w_up",      b.layer_id);
            ggml_format_name(dst->tanh_gate, "kloop.m%d.tanh_gate", b.layer_id);
            targets.push_back(dst);
        }

        loop_router = minicpm5_router_deltas{};
        if (has_router_bias) {
            loop_router.max_pass_slots    = n_pass_slots;
            loop_router.num_moe_layers    = (int32_t) n_moe_l;
            loop_router.num_experts       = (int32_t) n_exp;
            loop_router.router_delta_rank = has_router_lora ? (int32_t) r_rank : 0;
            loop_router.phys_to_moe_idx.assign((size_t) n_phys, -1);
            for (int64_t l = 0; l < n_moe_l; ++l) {
                const int32_t lid = raw_moe_layer_ids[(size_t) l];
                if (lid < 0 || lid >= n_phys) {
                    throw std::runtime_error("MINICPM5_LOOP_ADAPTER: moe_layer_id out of range");
                }
                loop_router.phys_to_moe_idx[(size_t) lid] = (int32_t) l;
            }
            loop_router.bias.resize((size_t) (n_pass_slots * n_moe_l), nullptr);
            for (int p = 0; p < n_pass_slots; ++p) {
                for (int64_t l = 0; l < n_moe_l; ++l) {
                    const size_t flat = (size_t) (p * n_moe_l + l);
                    ggml_tensor * tb = ggml_new_tensor_1d(loop_ctx, GGML_TYPE_F32, n_exp);
                    ggml_format_name(tb, "kloop.r_bias.p%d.l%d", p + 1, raw_moe_layer_ids[(size_t) l]);
                    loop_router.bias[flat] = tb;
                }
            }
            if (has_router_lora) {
                loop_router.lora_down.resize((size_t) n_pass_slots, nullptr);
                loop_router.lora_up.resize((size_t) (n_pass_slots * n_moe_l), nullptr);
                for (int p = 0; p < n_pass_slots; ++p) {
                    ggml_tensor * td = ggml_new_tensor_2d(loop_ctx, GGML_TYPE_F32, D, r_rank);
                    ggml_format_name(td, "kloop.r_lora_down.p%d", p + 1);
                    loop_router.lora_down[(size_t) p] = td;
                    for (int64_t l = 0; l < n_moe_l; ++l) {
                        const size_t flat = (size_t) (p * n_moe_l + l);
                        ggml_tensor * tu = ggml_new_tensor_2d(loop_ctx, GGML_TYPE_F32, r_rank, n_exp);
                        ggml_format_name(tu, "kloop.r_lora_up.p%d.l%d", p + 1, raw_moe_layer_ids[(size_t) l]);
                        loop_router.lora_up[flat] = tu;
                    }
                }
            }
        }

        loop_halt = minicpm5_halting_head{};
        if (has_halting_head) {
            loop_halt.loaded         = true;
            loop_halt.halt_threshold = (loop_halt_thresh_env > 0.0f) ? loop_halt_thresh_env : hdr.halt_threshold;
            loop_halt.enabled        = loop_halt_requested;
            loop_halt.norm_weight    = ggml_new_tensor_1d(loop_ctx, GGML_TYPE_F32, D);
            loop_halt.proj_weight    = ggml_new_tensor_2d(loop_ctx, GGML_TYPE_F32, D, 1);
            loop_halt.proj_bias      = ggml_new_tensor_1d(loop_ctx, GGML_TYPE_F32, 1);
            ggml_set_name(loop_halt.norm_weight, "kloop.halt.norm_weight");
            ggml_set_name(loop_halt.proj_weight, "kloop.halt.proj_weight");
            ggml_set_name(loop_halt.proj_bias,   "kloop.halt.proj_bias");
        }

        auto * dev  = dev_layer(loop_core_start);
        auto * buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
        loop_buf    = ggml_backend_alloc_ctx_tensors_from_buft(loop_ctx, buft);
        if (!loop_buf) {
            throw std::runtime_error("MINICPM5_LOOP_ADAPTER: backend tensor alloc failed");
        }
        ggml_backend_buffer_set_usage(loop_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t m = 0; m < n_mix; ++m) {
            const auto & b = blobs[m];
            minicpm5_v5_mixer * dst = targets[m];
            ggml_backend_tensor_set(dst->norm_h,    b.norm_h.data(),    0, b.norm_h.size()    * sizeof(float));
            ggml_backend_tensor_set(dst->norm_s,    b.norm_s.data(),    0, b.norm_s.size()    * sizeof(float));
            ggml_backend_tensor_set(dst->w_down,    b.w_down.data(),    0, b.w_down.size()    * sizeof(float));
            ggml_backend_tensor_set(dst->w_up,      b.w_up.data(),      0, b.w_up.size()      * sizeof(float));
            ggml_backend_tensor_set(dst->tanh_gate, b.tanh_gate.data(), 0, b.tanh_gate.size() * sizeof(float));
        }

        if (has_router_bias) {
            for (int p = 0; p < n_pass_slots; ++p) {
                for (int64_t l = 0; l < n_moe_l; ++l) {
                    const size_t flat   = (size_t) (p * n_moe_l + l);
                    const size_t offset = flat * (size_t) n_exp;
                    ggml_backend_tensor_set(loop_router.bias[flat], raw_router_bias.data() + offset, 0, (size_t) n_exp * sizeof(float));
                }
            }
            if (has_router_lora) {
                for (int p = 0; p < n_pass_slots; ++p) {
                    const size_t down_off = (size_t) p * (size_t) (r_rank * D);
                    ggml_backend_tensor_set(loop_router.lora_down[(size_t) p], raw_router_lora_down.data() + down_off, 0, (size_t) (r_rank * D) * sizeof(float));
                    for (int64_t l = 0; l < n_moe_l; ++l) {
                        const size_t flat   = (size_t) (p * n_moe_l + l);
                        const size_t up_off = flat * (size_t) (n_exp * r_rank);
                        ggml_backend_tensor_set(loop_router.lora_up[flat], raw_router_lora_up.data() + up_off, 0, (size_t) (n_exp * r_rank) * sizeof(float));
                    }
                }
            }
        }

        if (has_halting_head) {
            ggml_backend_tensor_set(loop_halt.norm_weight, raw_halt_norm.data(),   0, raw_halt_norm.size()   * sizeof(float));
            ggml_backend_tensor_set(loop_halt.proj_weight, raw_halt_proj_w.data(), 0, raw_halt_proj_w.size() * sizeof(float));
            ggml_backend_tensor_set(loop_halt.proj_bias,   raw_halt_proj_b.data(), 0, raw_halt_proj_b.size() * sizeof(float));
        }

        LLAMA_LOG_INFO("%s: loaded %zu MiniCPM5 mixers (pass_scales=%d), router_bias=%d (lora_r=%lld, moe_layers=%lld, experts=%lld), halt_head=%d (enabled=%d, thresh=%.3f), total=%.2f MiB on %s\n",
            __func__, n_mix, has_pass_scales ? 1 : 0,
            has_router_bias ? 1 : 0, (long long) (has_router_lora ? r_rank : 0), (long long) n_moe_l, (long long) n_exp,
            has_halting_head ? 1 : 0, loop_halt.enabled ? 1 : 0, loop_halt.halt_threshold,
            ggml_backend_buffer_get_size(loop_buf) / (1024.0 * 1024.0),
            ggml_backend_buffer_name(loop_buf));
    }
    // Kyanite Engram v2 (qwen4_ple Q8_0) — 100% no-op unless KYANITE_ENGRAM_PATH is set
    kyanite::engram_v2::Registry::attach(this, n_embd, n_vocab);
}

void llama_model_minicpm5_moe::post_arch_tensors(llama_model_loader &) {
    if (loop_v3_active()) {
        const auto & bundle = *loop_v3_bundle;
        const uint32_t n_phys = bundle.header.N;
        for (uint32_t slot = n_phys; slot < bundle.logical_count; ++slot) {
            const uint32_t phys = bundle.slot_to_physical[slot];
            layers[slot].k_cache_s = layers[phys].k_cache_s;
            layers[slot].v_cache_s = layers[phys].v_cache_s;
        }
    }
}

void llama_model_minicpm5_moe::post_load_tensors_data(llama_model_loader & ml) {
    if (!loop_v3_active()) {
        return;
    }

    // Bind EVERY physical tensor in tensors_by_name (sorted lexicographically by name)
    // plus its payload bytes into loop_v3_model_fp so any quantization or single-weight
    // change (including attention gates, norms, routers, or tail weights) prevents
    // incompatible KLV3 KV cache state exchange.
    kyanite::sha256::Sha256 hasher;
    auto put_u32 = [&](uint32_t v) {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8u) & 0xFFu),
            static_cast<uint8_t>((v >> 16u) & 0xFFu),
            static_cast<uint8_t>((v >> 24u) & 0xFFu),
        };
        hasher.update(b, sizeof(b));
    };
    auto put_u64 = [&](uint64_t v) {
        put_u32(static_cast<uint32_t>(v & 0xFFFFFFFFull));
        put_u32(static_cast<uint32_t>(v >> 32u));
    };

    static constexpr char kWeightDomain[] = "SANDRUNE_MINICPM5_PHYS_MODEL_WEIGHTS_V4";
    hasher.update(reinterpret_cast<const uint8_t *>(kWeightDomain), sizeof(kWeightDomain));
    hasher.update(loop_v3_model_fp.data(), loop_v3_model_fp.size());

    // Collect unique canonical physical tensors sorted lexicographically by name so
    // backend buffer duplication (e.g., tied token_embd.weight / output.weight split
    // across host and GPU, or CPU_REPACK copies) never alters the fingerprint.
    struct tensor_entry {
        std::string                                     name;
        const ggml_tensor *                             tensor;
        const llama_model_loader::llama_tensor_weight * weight;
    };
    std::vector<tensor_entry> entries;
    if (!ml.weights_map.empty()) {
        entries.reserve(ml.weights_map.size());
        for (const auto & kv : ml.weights_map) {
            if (kv.second.tensor != nullptr) {
                entries.push_back({ kv.first, kv.second.tensor, &kv.second });
            }
        }
    } else {
        entries.reserve(tensors_by_name.size());
        for (const auto & kv : tensors_by_name) {
            if (kv.second != nullptr) {
                entries.push_back({ kv.first, kv.second, ml.get_weight(kv.first.c_str()) });
            }
        }
    }
    std::sort(entries.begin(), entries.end(), [](const tensor_entry & a, const tensor_entry & b) {
        return a.name < b.name;
    });
    entries.erase(
        std::unique(entries.begin(), entries.end(), [](const tensor_entry & a, const tensor_entry & b) {
            return a.name == b.name;
        }),
        entries.end());

    constexpr size_t kFullHashThreshold = 256u * 1024u;
    constexpr size_t kChunkBytes        = 64u  * 1024u;
    std::vector<uint8_t> scratch;
    scratch.reserve(kChunkBytes);

    put_u32(static_cast<uint32_t>(entries.size()));
    for (const auto & e : entries) {
        const ggml_tensor * t           = e.tensor;
        const size_t        total_bytes = ggml_nbytes(t);

        put_u32(static_cast<uint32_t>(e.name.size()));
        if (!e.name.empty()) {
            hasher.update(reinterpret_cast<const uint8_t *>(e.name.data()), e.name.size());
        }
        put_u32(static_cast<uint32_t>(t->type));
        for (int d = 0; d < 4; ++d) {
            put_u64(static_cast<uint64_t>(t->ne[d]));
        }
        put_u64(static_cast<uint64_t>(total_bytes));

        if (total_bytes == 0u) {
            put_u32(0u);
            continue;
        }

        // Prefer reading canonical on-disk GGUF bytes via ml.files (works identically across
        // CPU, Vulkan, Metal, CUDA, DirectIO, and repacked extra_bufts where get_tensor is null).
        // Fall back to ggml_backend_tensor_get for user-supplied in-memory models.
        const auto * w = e.weight;
        const bool can_read_file =
            (w != nullptr && w->idx < ml.files.size() && ml.files[w->idx] != nullptr);
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        const char * buf_name = (buf != nullptr) ? ggml_backend_buffer_name(buf) : nullptr;
        const bool is_repacked_buf = (buf_name != nullptr && std::strstr(buf_name, "REPACK") != nullptr);
        const bool can_read_buf =
            (!can_read_file && buf != nullptr && !is_repacked_buf && t->data != nullptr);

        if (!can_read_file && !can_read_buf) {
            put_u32(0u);
            continue;
        }

        put_u32(1u);
        auto hash_slice = [&](size_t off, size_t len) {
            if (len == 0u) {
                return;
            }
            put_u64(static_cast<uint64_t>(off));
            put_u64(static_cast<uint64_t>(len));
            if (scratch.size() < len) {
                scratch.resize(len);
            }
            if (can_read_file) {
                auto * file = ml.files[w->idx].get();
                file->seek(w->offs + off, SEEK_SET);
                file->read_raw(scratch.data(), len);
            } else {
                ggml_backend_tensor_get(t, scratch.data(), off, len);
            }
            hasher.update(scratch.data(), len);
        };

        if (total_bytes <= kFullHashThreshold) {
            // Hash 100% of every byte in bounded 64 KiB chunks.
            for (size_t off = 0u; off < total_bytes; off += kChunkBytes) {
                hash_slice(off, std::min<size_t>(kChunkBytes, total_bytes - off));
            }
        } else {
            // Bounded O(192 KiB) head + middle + tail slices for huge tensors (> 256 KiB).
            const size_t mid_off  = (total_bytes - kChunkBytes) / 2u;
            const size_t tail_off = total_bytes - kChunkBytes;
            hash_slice(0u,       kChunkBytes);
            hash_slice(mid_off,  kChunkBytes);
            hash_slice(tail_off, kChunkBytes);
        }
    }

    loop_v3_model_fp = hasher.finalize();
}

bool llama_model_minicpm5_moe::kloop_v3_is_auto() const {
    if (!kloop_v3_can_probe()) {
        return false;
    }
    if (env_is_nonblank("MINICPM5_LOOP_PLAN_IDX")) {
        return false;
    }
    return loop_v3_pass_spec.kind == kyanite::minicpm5_kloop_v3::PassSpecKind::AUTO;
}

bool llama_model_minicpm5_moe::kloop_v3_can_probe() const {
    if (!loop_v3_active()) {
        return false;
    }
    namespace kv3 = kyanite::minicpm5_kloop_v3;
    const auto & hdr = loop_v3_bundle->header;
    if (hdr.Q != 3u) {
        return false;
    }
    if (hdr.scoring != static_cast<uint32_t>(kv3::ScoringMode::ENTROPY_MARGIN) &&
        hdr.scoring != static_cast<uint32_t>(kv3::ScoringMode::HALT_HEAD)) {
        return false;
    }
    if (hdr.probe_cap < kv3::KLOOP_V3_MIN_PROBE_CAP || hdr.probe_cap > kv3::KLOOP_V3_MAX_PROBE_CAP) {
        return false;
    }
    if (!std::isfinite(hdr.easy_threshold) || !std::isfinite(hdr.hard_threshold) ||
        hdr.easy_threshold < 0.0f || hdr.easy_threshold >= hdr.hard_threshold || hdr.hard_threshold > 1.0f) {
        return false;
    }
    if (hdr.scoring == static_cast<uint32_t>(kv3::ScoringMode::ENTROPY_MARGIN) && vocab.n_tokens() < 2) {
        return false;
    }
    if (hdr.scoring == static_cast<uint32_t>(kv3::ScoringMode::HALT_HEAD) && !loop_halt.loaded) {
        return false;
    }
    return true;
}

uint32_t llama_model_minicpm5_moe::kloop_v3_scoring_mode() const {
    return loop_v3_active() ? loop_v3_bundle->header.scoring : 0u;
}

uint32_t llama_model_minicpm5_moe::kloop_v3_probe_cap() const {
    return loop_v3_active() ? loop_v3_bundle->header.probe_cap : 0u;
}

bool llama_model_minicpm5_moe::kloop_v3_thresholds(float & out_easy, float & out_hard) const {
    if (!kloop_v3_can_probe()) {
        return false;
    }
    out_easy = loop_v3_bundle->header.easy_threshold;
    out_hard = loop_v3_bundle->header.hard_threshold;
    return true;
}

int32_t llama_model_minicpm5_moe::kloop_v3_physical_layer(int32_t slot) const {
    if (!loop_v3_active()) {
        return slot;
    }
    if (slot < 0 || static_cast<uint32_t>(slot) >= loop_v3_bundle->logical_count) {
        return -1;
    }
    return static_cast<int32_t>(loop_v3_bundle->slot_to_physical[static_cast<size_t>(slot)]);
}

uint32_t llama_model_minicpm5_moe::kloop_v3_num_plans() const {
    return loop_v3_active() ? loop_v3_bundle->header.Q : 0u;
}

int32_t llama_model_minicpm5_moe::kloop_v3_resolve_plan_index(int32_t requested_plan) const {
    if (!loop_v3_active()) {
        return -1;
    }
    const uint32_t Q = loop_v3_bundle->header.Q;
    if (requested_plan >= 0) {
        if (static_cast<uint32_t>(requested_plan) >= Q) {
            throw std::runtime_error(
                "MINICPM5_LOOP_ADAPTER: requested .kloop v3 plan_index=" + std::to_string(requested_plan) +
                " out of range [0, " + std::to_string(Q) + ")");
        }
        return requested_plan;
    }

    // Optional explicit fixed-plan env selector (MINICPM5_LOOP_PLAN_IDX) for Patch 4 / testing
    const char * env_idx = std::getenv("MINICPM5_LOOP_PLAN_IDX");
    if (env_idx != nullptr) {
        std::string s(env_idx);
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
            ++a;
        }
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
            --b;
        }
        if (a < b) {
            const std::string tok = s.substr(a, b - a);
            uint64_t parsed = 0u;
            for (char ch : tok) {
                if (ch < '0' || ch > '9') {
                    throw std::runtime_error("MINICPM5_LOOP_PLAN_IDX: invalid integer '" + tok + "'");
                }
                parsed = parsed * 10u + static_cast<uint64_t>(ch - '0');
                if (parsed >= Q) {
                    throw std::runtime_error(
                        "MINICPM5_LOOP_PLAN_IDX: plan index " + tok + " out of range for Q=" + std::to_string(Q));
                }
            }
            if (loop_v3_pass_spec.kind == kyanite::minicpm5_kloop_v3::PassSpecKind::TIER &&
                static_cast<uint32_t>(parsed) != loop_v3_pass_spec.plan_index) {
                throw std::runtime_error(
                    "MINICPM5_LOOP_PLAN_IDX conflicts with MINICPM5_LOOP_PASS_SPEC=tier=" +
                    std::to_string(loop_v3_pass_spec.plan_index));
            }
            return static_cast<int32_t>(parsed);
        }
    }

    namespace kv3 = kyanite::minicpm5_kloop_v3;
    switch (loop_v3_pass_spec.kind) {
        case kv3::PassSpecKind::FIXED:
            return 0;
        case kv3::PassSpecKind::TIER:
            return static_cast<int32_t>(loop_v3_pass_spec.plan_index);
        case kv3::PassSpecKind::AUTO:
            throw std::runtime_error(
                "MINICPM5_LOOP_PASS_SPEC=auto requires an explicit plan (tier=<0..Q-1>, MINICPM5_LOOP_PLAN_IDX, "
                "or Patch 5 prompt-only difficulty controller)");
    }
    throw std::runtime_error("MINICPM5_LOOP_ADAPTER: unknown PassSpecKind");
}

bool llama_model_minicpm5_moe::kloop_v3_slot_active(int32_t plan_index, uint8_t role, uint32_t slot) const {
    if (!loop_v3_active()) {
        return true;
    }
    const auto & bundle = *loop_v3_bundle;
    if (slot >= bundle.logical_count) {
        return false;
    }
    if (role == 1u) {
        // Scratch probe (Patch 5): first visits and outer layers only
        return slot < bundle.header.N;
    }
    if (plan_index < 0 || static_cast<uint32_t>(plan_index) >= bundle.header.Q) {
        return false;
    }
    return bundle.plans[static_cast<size_t>(plan_index)].active_slot_mask[slot] != 0u;
}

std::array<uint8_t, 32> llama_model_minicpm5_moe::kloop_v3_plan_binding_digest(
        int32_t plan_index,
        uint8_t role,
        const llama_cparams & cparams) const {
    if (!loop_v3_active()) {
        return {};
    }
    const auto & bundle = *loop_v3_bundle;
    if (plan_index < 0 || static_cast<uint32_t>(plan_index) >= bundle.header.Q) {
        throw std::runtime_error("MINICPM5_LOOP_ADAPTER: invalid plan_index for binding digest");
    }
    const auto & plan = bundle.plans[static_cast<size_t>(plan_index)];

    kyanite::sha256::Sha256 hasher;
    auto put_u32 = [&](uint32_t v) {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8u) & 0xFFu),
            static_cast<uint8_t>((v >> 16u) & 0xFFu),
            static_cast<uint8_t>((v >> 24u) & 0xFFu),
        };
        hasher.update(b, sizeof(b));
    };
    auto put_f32 = [&](float f) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        put_u32(bits);
    };

    static constexpr char kBindingDomain[] = "SANDRUNE_KLOOP_V3_PLAN_BINDING_V1";
    hasher.update(reinterpret_cast<const uint8_t *>(kBindingDomain), sizeof(kBindingDomain));
    hasher.update(bundle.header.full_file_sha256.data(), bundle.header.full_file_sha256.size());
    hasher.update(bundle.header.source_sha256.data(), bundle.header.source_sha256.size());
    hasher.update(loop_v3_model_fp.data(), loop_v3_model_fp.size());
    put_u32(static_cast<uint32_t>(vocab.n_tokens()));
    put_u32(1u); // slot_map_revision
    put_u32(static_cast<uint32_t>(plan_index));
    put_u32(static_cast<uint32_t>(role));
    put_u32(bundle.header.scoring);
    put_u32(bundle.header.probe_cap);
    put_f32(bundle.header.easy_threshold);
    put_f32(bundle.header.hard_threshold);
    put_u32(plan.T);
    put_u32(static_cast<uint32_t>(plan.mode));
    put_u32(static_cast<uint32_t>(plan.policy));
    put_f32(plan.beta);
    put_u32(static_cast<uint32_t>(plan.active_slots.size()));
    for (uint32_t s : plan.active_slots) {
        put_u32(s);
    }
    for (const auto & pass : plan.passes) {
        put_u32(pass.pass_index);
        put_u32(static_cast<uint32_t>(pass.entry));
        put_u32(static_cast<uint32_t>(pass.visits.size()));
        for (const auto & v : pass.visits) {
            put_u32(v.physical);
            put_u32(v.slot);
            put_u32(v.k);
        }
    }
    // Bind RoPE configuration
    put_f32(cparams.rope_freq_base);
    put_f32(cparams.rope_freq_scale);
    put_u32(static_cast<uint32_t>(cparams.rope_scaling_type));
    put_u32(cparams.n_ctx_orig_yarn);
    put_f32(cparams.yarn_ext_factor);
    put_f32(cparams.yarn_attn_factor);
    put_f32(cparams.yarn_beta_fast);
    put_f32(cparams.yarn_beta_slow);

    return hasher.finalize();
}

std::unique_ptr<llm_graph_context> llama_model_minicpm5_moe::build_arch_graph(const llm_graph_params & params) const {
    if (loop_v3_active()) {
        if (g_minicpm5_active_passes_override != 0) {
            throw std::runtime_error(
                "MINICPM5_LOOP_ADAPTER: non-zero TLS active passes override is forbidden with .kloop v3");
        }
        const int32_t pidx = params.cparams.kloop_v3_plan_index;
        if (pidx < 0 || static_cast<uint32_t>(pidx) >= loop_v3_bundle->header.Q) {
            throw std::runtime_error(
                "MINICPM5_LOOP_ADAPTER: invalid context plan_index=" + std::to_string(pidx) +
                " for .kloop v3 graph execution");
        }
        if (params.cparams.kloop_v3_role == 1u) {
            if (!kloop_v3_can_probe()) {
                throw std::runtime_error(
                    "MINICPM5_LOOP_ADAPTER: probe graph requested on non-probe-capable .kloop v3 adapter");
            }
            if (pidx != 0) {
                throw std::runtime_error(
                    "MINICPM5_LOOP_ADAPTER: probe graph requires plan_index=0, got " + std::to_string(pidx));
            }
            if (params.cparams.kloop_v3_score_mode != loop_v3_bundle->header.scoring) {
                throw std::runtime_error(
                    "MINICPM5_LOOP_ADAPTER: probe graph score_mode mismatch");
            }
        } else if (params.cparams.kloop_v3_role != 0u) {
            throw std::runtime_error(
                "MINICPM5_LOOP_ADAPTER: unsupported .kloop v3 context role=" +
                std::to_string(static_cast<unsigned>(params.cparams.kloop_v3_role)));
        }
    }
    return std::make_unique<graph>(params);
}

llama_model_minicpm5_moe::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    const auto * mcpm5 = dynamic_cast<const llama_model_minicpm5_moe *>(&model);
    const bool is_v3_probe = (mcpm5 != nullptr && mcpm5->loop_v3_active() && cparams.kloop_v3_role == 1u);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = is_v3_probe ? nullptr : build_inp_out_ids();
    // Kyanite Engram v2 (qwen4_ple Q8_0) - nullptr & zero overhead unless KYANITE_ENGRAM_PATH is set
    auto * keng_inp = kyanite::engram_v2::attach_graph_input(ctx0, res, &model, ubatch, n_tokens);

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    if (mcpm5 && mcpm5->loop_v3_active()) {
        namespace kv3 = kyanite::minicpm5_kloop_v3;
        const auto & bundle = *mcpm5->loop_v3_bundle;
        const auto & hdr    = bundle.header;
        const int32_t pidx  = cparams.kloop_v3_plan_index;
        GGML_ASSERT(pidx >= 0 && static_cast<uint32_t>(pidx) < hdr.Q);
        const auto & plan   = bundle.plans[static_cast<size_t>(pidx)];

        const uint32_t n_phys     = hdr.N;
        const uint32_t core_start = hdr.A;
        const uint32_t core_end   = hdr.Z;
        const uint32_t baseline_k = hdr.B;
        const uint32_t n_exp      = hdr.E;

        // Per-in-flight graph-owned status word reset to 0 on the core device before any checked_finite
        GGML_ASSERT(mcpm5->loop_entry_mixer.norm_h != nullptr);
        ggml_tensor * status_seed     = ggml_view_1d(ctx0, mcpm5->loop_entry_mixer.norm_h, 1, 0);
        ggml_tensor * status_zero_f32 = ggml_fill(ctx0, status_seed, 0.0f);
        ggml_tensor * graph_status    = ggml_cast(ctx0, status_zero_f32, GGML_TYPE_I32);
        ggml_set_name(graph_status, "kloop.v3.status");
        ggml_build_forward_expand(gf, graph_status);
        res->t_kloop_status = graph_status;

        auto calc_rms_v3 = [&](ggml_tensor * x) -> ggml_tensor * {
            // rms(x) = sqrt(mean_D(x*x) + 1e-6) in FP32, shape [1, n]
            return ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, x)), 1.0f, 1e-6f));
        };

        auto build_v3_mixer = [&](
                const minicpm5_v5_mixer & m,
                ggml_tensor * h,
                ggml_tensor * s_prev,
                uint32_t pass_idx,
                uint32_t total_passes) -> ggml_tensor * {
            GGML_ASSERT(pass_idx >= 1u && static_cast<size_t>(pass_idx - 1u) < m.pass_scales.size());
            ggml_tensor * h_rms = calc_rms_v3(h);
            ggml_tensor * s_rms = calc_rms_v3(s_prev);
            ggml_tensor * u     = ggml_mul(ctx0, s_prev, ggml_div(ctx0, h_rms, s_rms));

            ggml_tensor * nh    = ggml_mul(ctx0, ggml_rms_norm(ctx0, h, 1e-6f), m.norm_h);
            ggml_tensor * ns    = ggml_mul(ctx0, ggml_rms_norm(ctx0, u, 1e-6f), m.norm_s);
            ggml_tensor * cat   = ggml_concat(ctx0, nh, ns, 0); // [2*D, n]

            ggml_tensor * hid   = ggml_silu(ctx0, ggml_mul_mat(ctx0, m.w_down, cat)); // [R, n]
            ggml_tensor * raw_d = ggml_mul_mat(ctx0, m.w_up, hid);                    // [D, n]

            const float learned_scale = m.pass_scales[static_cast<size_t>(pass_idx - 1u)];
            float decay = 1.0f;
            if (hdr.decay == static_cast<uint32_t>(kv3::MixerDecayMode::INV_SQRT_PASS)) {
                decay = 1.0f / std::sqrt(static_cast<float>(pass_idx));
            } else if (hdr.decay == static_cast<uint32_t>(kv3::MixerDecayMode::INV_SQRT_T_MINUS)) {
                GGML_ASSERT(total_passes >= 2u);
                decay = 1.0f / std::sqrt(static_cast<float>(total_passes - 1u));
            }
            const float p_factor = learned_scale * decay;

            ggml_tensor * delta = nullptr;
            if (hdr.has_delta_rms_match()) {
                ggml_tensor * d_rms         = calc_rms_v3(raw_d);
                ggml_tensor * d_rms_clamped = ggml_clamp(ctx0, d_rms, 1.0f, std::numeric_limits<float>::max());
                const float   eff_scale     = m.tanh_delta_scale * p_factor;
                ggml_tensor * scale         = ggml_scale(ctx0, ggml_div(ctx0, h_rms, d_rms_clamped), eff_scale);
                delta = ggml_mul(ctx0, ggml_mul(ctx0, raw_d, scale), m.tanh_gate);
            } else {
                delta = ggml_mul(ctx0, ggml_scale(ctx0, raw_d, p_factor), m.tanh_gate);
            }
            return ggml_add(ctx0, h, delta);
        };

        auto build_v3_transition = [&](ggml_tensor * prev, ggml_tensor * entry, uint32_t pass_idx) -> ggml_tensor * {
            GGML_ASSERT(mcpm5->loop_v3_bridge.loaded);
            GGML_ASSERT(pass_idx >= 1u);
            const size_t s_idx = static_cast<size_t>(pass_idx - 1u);
            GGML_ASSERT(s_idx < mcpm5->loop_v3_bridge.pass_entry_blend.size());
            GGML_ASSERT(s_idx < mcpm5->loop_v3_bridge.pass_bridge_norm_weights.size());

            const float   b             = mcpm5->loop_v3_bridge.pass_entry_blend[s_idx];
            ggml_tensor * prev_rms      = calc_rms_v3(prev);
            ggml_tensor * entry_rms     = calc_rms_v3(entry);
            ggml_tensor * entry_matched = ggml_mul(ctx0, entry, ggml_div(ctx0, prev_rms, entry_rms));
            ggml_tensor * u             = ggml_add(ctx0,
                                              ggml_scale(ctx0, prev, b),
                                              ggml_scale(ctx0, entry_matched, 1.0f - b));
            ggml_tensor * u_norm        = ggml_rms_norm(ctx0, u, 1e-6f);
            return ggml_mul(ctx0,
                ggml_mul(ctx0, u_norm, prev_rms),
                mcpm5->loop_v3_bridge.pass_bridge_norm_weights[s_idx]);
        };

        auto build_v3_bridge = [&](ggml_tensor * before, ggml_tensor * after, uint32_t pass_idx) -> ggml_tensor * {
            GGML_ASSERT(mcpm5->loop_v3_bridge.loaded);
            GGML_ASSERT(static_cast<size_t>(pass_idx) < mcpm5->loop_v3_bridge.pass_res_scale.size());
            GGML_ASSERT(static_cast<size_t>(pass_idx) < mcpm5->loop_v3_bridge.skip_norm_gate.size());
            GGML_ASSERT(static_cast<size_t>(pass_idx) < mcpm5->loop_v3_bridge.skip_norm_weights.size());

            const float   res_scale  = mcpm5->loop_v3_bridge.pass_res_scale[pass_idx];
            const float   norm_gate  = mcpm5->loop_v3_bridge.skip_norm_gate[pass_idx];
            ggml_tensor * v          = ggml_add(ctx0, before, ggml_scale(ctx0, ggml_sub(ctx0, after, before), res_scale));
            ggml_tensor * before_rms = calc_rms_v3(before);
            ggml_tensor * v_norm     = ggml_rms_norm(ctx0, v, 1e-6f);
            ggml_tensor * w          = ggml_mul(ctx0,
                                           ggml_mul(ctx0, v_norm, before_rms),
                                           mcpm5->loop_v3_bridge.skip_norm_weights[pass_idx]);
            return ggml_add(ctx0, v, ggml_scale(ctx0, ggml_sub(ctx0, w, v), norm_gate));
        };

        // Per-physical-layer expert history edges (graph-local for current microbatch)
        std::vector<ggml_tensor *> prior_ids(n_phys, nullptr);
        std::vector<ggml_tensor *> prior_soft_mask(n_phys, nullptr);

        auto run_v3_layer = [&](
                ggml_tensor * h_in,
                uint32_t phys_il,
                uint32_t slot,
                uint32_t pass_idx,
                uint32_t visit_k,
                bool is_core,
                bool is_last_visit,
                bool apply_out_ids) -> ggml_tensor * {
            GGML_ASSERT(phys_il < n_phys);
            GGML_ASSERT(slot < hparams.n_layer_all);
            const int islot = static_cast<int>(slot);
            res->t_layer_inp[slot] = h_in;

            ggml_tensor * inpSA = h_in;

            // Attention pre-norm
            ggml_tensor * h_norm = build_norm(h_in, model.layers[slot].attn_norm, NULL, LLM_NORM_RMS, islot);
            cb(h_norm, "attn_norm", islot);

            // Full gated-GQA attention routed to virtual KV slot
            ggml_tensor * h_attn = nullptr;
            {
                ggml_tensor * attn_inp = h_norm;
                auto [Qcur, Kcur, Vcur] = build_qkv(
                    model.layers[slot], h_norm, n_embd_head,
                    hparams.n_head(slot), hparams.n_head_kv(slot), islot);

                ggml_tensor * gate = build_lora_mm(model.layers[slot].wqkv_gate, attn_inp);
                cb(gate, "attn_gate_proj", islot);

                Qcur = build_rope(Qcur, inp_pos, islot);
                cb(Qcur, "Qcur_rope", islot);

                Kcur = build_prokv_center_k(inp_attn, Kcur, islot);
                Kcur = build_rope(Kcur, inp_pos, islot);
                cb(Kcur, "Kcur_rope", islot);

                h_attn = build_attn(inp_attn,
                    NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, islot);
                cb(h_attn, "attn_out", islot);

                gate = ggml_sigmoid(ctx0, gate);
                cb(gate, "attn_gate_sig", islot);
                h_attn = ggml_mul(ctx0, h_attn, gate);
                cb(h_attn, "attn_gated", islot);

                h_attn = build_lora_mm(model.layers[slot].wo, h_attn);
                cb(h_attn, "attn_o_proj", islot);
            }

            if (apply_out_ids && inp_out_ids) {
                h_attn = ggml_get_rows(ctx0, h_attn, inp_out_ids);
                inpSA  = ggml_get_rows(ctx0, inpSA,  inp_out_ids);
            }

            ggml_tensor * ffn_inp = ggml_add(ctx0, h_attn, inpSA);
            cb(ffn_inp, "ffn_inp", islot);

            ggml_tensor * h_ffn = build_norm(ffn_inp, model.layers[slot].ffn_norm, NULL, LLM_NORM_RMS, islot);
            cb(h_ffn, "ffn_norm", islot);

            ggml_tensor * h_mlp = nullptr;
            if (phys_il >= hparams.n_layer_dense_lead) {
                // Base router projection [E, n_tok]
                ggml_tensor * z = build_lora_mm(model.layers[slot].ffn_gate_inp, h_ffn);
                cb(z, "ffn_moe_logits", islot);

                // Pass-conditioned router deltas (p > 0, indexed by absolute pass p - 1)
                if (is_core && pass_idx >= 1u &&
                    mcpm5->loop_router.num_moe_layers > 0 &&
                    phys_il < mcpm5->loop_router.phys_to_moe_idx.size()) {
                    const int32_t moe_idx = mcpm5->loop_router.phys_to_moe_idx[phys_il];
                    if (moe_idx >= 0) {
                        const int64_t p_slot = static_cast<int64_t>(pass_idx - 1u);
                        GGML_ASSERT(p_slot >= 0 && p_slot < mcpm5->loop_router.max_pass_slots);
                        const size_t flat = static_cast<size_t>(p_slot * mcpm5->loop_router.num_moe_layers + moe_idx);

                        // Exact addition order: delta = bias[p-1,l] + up[p-1,l] @ (down[p-1] @ rms_norm(x, 1e-6))
                        ggml_tensor * delta = mcpm5->loop_router.bias[flat];
                        if (mcpm5->loop_router.router_delta_rank > 0) {
                            ggml_tensor * h_ffn_norm = ggml_rms_norm(ctx0, h_ffn, 1e-6f);
                            ggml_tensor * proj       = ggml_mul_mat(ctx0, mcpm5->loop_router.lora_down[static_cast<size_t>(p_slot)], h_ffn_norm);
                            ggml_tensor * lora       = ggml_mul_mat(ctx0, mcpm5->loop_router.lora_up[flat], proj);
                            delta = ggml_add(ctx0, lora, delta);
                        }
                        z = ggml_add(ctx0, z, delta);
                        cb(z, "ffn_moe_logits_kloop_v3", islot);
                    }
                }

                const int64_t n_tok = z->ne[1];

                // Legacy soft penalty (only for policy == LEGACY_SOFT on repeat core visits)
                if (is_core && plan.policy == kv3::RepulsionPolicy::LEGACY_SOFT &&
                    prior_soft_mask[phys_il] != nullptr) {
                    ggml_tensor * rep_pen = ggml_scale(ctx0, prior_soft_mask[phys_il], plan.beta);
                    z = ggml_sub(ctx0, z, rep_pen);
                    cb(z, "ffn_moe_logits_repulsed", islot);
                }

                // Unbiased sigmoid -> correction bias -> checked_finite -> optional hard -inf mask -> stable_desc_k
                ggml_tensor * prob = ggml_sigmoid(ctx0, z);
                ggml_tensor * raw_choice = (model.layers[slot].ffn_exp_probs_b != nullptr)
                    ? ggml_add(ctx0, prob, model.layers[slot].ffn_exp_probs_b)
                    : prob;
                ggml_tensor * choice = ggml_checked_finite(ctx0, raw_choice, graph_status);

                if (is_core && plan.policy == kv3::RepulsionPolicy::HARD && prior_ids[phys_il] != nullptr) {
                    ggml_tensor * old    = prior_ids[phys_il]; // I32 [m, n_tok]
                    const int64_t m      = old->ne[0];
                    ggml_tensor * shape  = ggml_reshape_3d(ctx0, ggml_cast(ctx0, old, GGML_TYPE_F32), 1, m, n_tok);
                    ggml_tensor * neg    = ggml_fill(ctx0, shape, -std::numeric_limits<float>::infinity());
                    ggml_tensor * dst    = ggml_reshape_3d(ctx0, choice, 1, static_cast<int64_t>(n_exp), n_tok);
                    ggml_tensor * masked = ggml_set_rows(ctx0, dst, neg, old);
                    choice = ggml_reshape_2d(ctx0, masked, static_cast<int64_t>(n_exp), n_tok);
                    cb(choice, "ffn_moe_choice_masked", islot);
                }

                ggml_tensor * ids = ggml_cont(ctx0, ggml_argsort_top_k_stable_desc(ctx0, choice, static_cast<int>(visit_k)));
                ggml_format_name(ids, "kloop.v3.ids.p%u.l%u", pass_idx, phys_il);
                cb(ids, "ffn_moe_ids_v3", islot);

                if (is_core && plan.policy == kv3::RepulsionPolicy::HARD) {
                    if (!is_last_visit) {
                        prior_ids[phys_il] = (prior_ids[phys_il] != nullptr)
                            ? ggml_concat(ctx0, prior_ids[phys_il], ids, 0)
                            : ids;
                    } else {
                        prior_ids[phys_il] = nullptr;
                    }
                } else if (is_core && plan.policy == kv3::RepulsionPolicy::LEGACY_SOFT) {
                    if (!is_last_visit) {
                        ggml_tensor * zeros_3d = ggml_fill(
                            ctx0, ggml_reshape_3d(ctx0, z, 1, static_cast<int64_t>(n_exp), n_tok), 0.0f);
                        ggml_tensor * ones_3d = ggml_fill(
                            ctx0,
                            ggml_cast(ctx0, ggml_reshape_3d(ctx0, ids, 1, static_cast<int64_t>(visit_k), n_tok), GGML_TYPE_F32),
                            1.0f);
                        ggml_tensor * cur_mask = ggml_reshape_2d(
                            ctx0, ggml_set_rows(ctx0, zeros_3d, ones_3d, ids), static_cast<int64_t>(n_exp), n_tok);
                        prior_soft_mask[phys_il] = (prior_soft_mask[phys_il] == nullptr)
                            ? cur_mask
                            : ggml_clamp(ctx0, ggml_add(ctx0, prior_soft_mask[phys_il], cur_mask), 0.0f, 1.0f);
                        cb(prior_soft_mask[phys_il], "ffn_moe_repulsion_mask", islot);
                    } else {
                        prior_soft_mask[phys_il] = nullptr;
                    }
                }

                // Dynamic-width MoE reduction using unbiased sigmoid(z) + pre-selected deterministic IDs
                ggml_tensor * moe_out = build_moe_ffn(
                    h_ffn,
                    model.layers[slot].ffn_gate_inp,
                    model.layers[slot].ffn_up_exps,
                    model.layers[slot].ffn_gate_exps,
                    model.layers[slot].ffn_down_exps,
                    /* exp_probs_b = */ nullptr,
                    static_cast<int64_t>(n_exp),
                    static_cast<int64_t>(visit_k),
                    LLM_FFN_SILU,
                    /* norm_w = */ true,
                    hparams.expert_weights_scale,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
                    islot,
                    /* probs_in = */ z,
                    /* gate_up_exps = */ nullptr,
                    /* selected_experts_in = */ ids,
                    /* post_exp_norm = */ nullptr,
                    /* post_exp_norm_eps = */ 1e-5f,
                    /* variable_k = */ true);
                cb(moe_out, "ffn_moe_out", islot);

                if (hparams.n_expert_shared > 0) {
                    ggml_tensor * ffn_shexp = build_ffn(h_ffn,
                        model.layers[slot].ffn_up_shexp,   NULL,
                        model.layers[slot].ffn_gate_shexp, NULL,
                        model.layers[slot].ffn_down_shexp, NULL,
                        NULL,
                        LLM_FFN_SILU, LLM_FFN_PAR, islot);
                    cb(ffn_shexp, "ffn_shexp", islot);
                    h_mlp = ggml_add(ctx0, moe_out, ffn_shexp);
                    cb(h_mlp, "ffn_out", islot);
                } else {
                    h_mlp = moe_out;
                }
            } else {
                // Dense preamble layer
                h_mlp = build_ffn(h_ffn,
                    model.layers[slot].ffn_up,   NULL,
                    model.layers[slot].ffn_gate, NULL,
                    model.layers[slot].ffn_down, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, islot);
                cb(h_mlp, "ffn_out", islot);
            }

            ggml_tensor * h_out = ggml_add(ctx0, h_mlp, ffn_inp);
            h_out = build_cvec(h_out, static_cast<int>(phys_il));
            if (keng_inp) {
                h_out = keng_inp->build_apply(
                    ctx0, h_out, static_cast<int>(phys_il), static_cast<int>(pass_idx),
                    apply_out_ids ? inp_out_ids : nullptr);
            }
            cb(h_out, "l_out", islot);
            return h_out;
        };

        // 1. Preamble [0, A) once at baseline width B
        for (uint32_t il = 0u; il < core_start; ++il) {
            inpL = run_v3_layer(inpL, il, il, 0u, baseline_k, /* is_core = */ false, /* is_last = */ true, /* apply_out_ids = */ false);
        }

        // Dedicated device-native prompt-only difficulty probe graph (role == 1).
        // Evaluates plan 0's real p=0 semantics (never stock T=1 TLS bypass), exposes ONLY
        // kloop.difficulty (+ kloop.v3.status), and bypasses vocab-sized logits export & sampling.
        if (is_v3_probe) {
            GGML_ASSERT(pidx == 0);
            GGML_ASSERT(!plan.passes.empty());
            const auto & pass0 = plan.passes[0];
            GGML_ASSERT(pass0.entry == kv3::PassEntryMode::PREAMBLE);
            GGML_ASSERT(!pass0.visits.empty());

            ggml_tensor * h_cur = inpL;
            for (const auto & visit : pass0.visits) {
                const uint32_t phys_il = visit.physical;
                const uint32_t slot    = visit.slot;
                GGML_ASSERT(plan.slot_for(0u, phys_il) == static_cast<int32_t>(slot));
                GGML_ASSERT(slot < n_phys);

                ggml_tensor * h_before = h_cur;
                h_cur = run_v3_layer(
                    h_cur, phys_il, slot, 0u, visit.k,
                    /* is_core = */ true,
                    /* is_last_visit = */ true,
                    /* apply_out_ids = */ false);
                if (mcpm5->loop_v3_bridge.loaded) {
                    h_cur = build_v3_bridge(h_before, h_cur, 0u);
                }
            }

            ggml_tensor * core0 = ggml_checked_finite(ctx0, h_cur, graph_status);
            ggml_tensor * row_d = nullptr;

            if (cparams.kloop_v3_score_mode == static_cast<uint32_t>(kv3::ScoringMode::ENTROPY_MARGIN)) {
                ggml_tensor * h_probe = core0;
                for (uint32_t il = core_end; il < n_phys; ++il) {
                    h_probe = run_v3_layer(
                        h_probe, il, il, 0u, baseline_k,
                        /* is_core = */ false,
                        /* is_last_visit = */ true,
                        /* apply_out_ids = */ false);
                }
                h_probe = ggml_checked_finite(ctx0, h_probe, graph_status);

                ggml_tensor * h_norm_out = build_norm(h_probe, model.output_norm, NULL, LLM_NORM_RMS, -1);
                cb(h_norm_out, "probe_result_norm", -1);

                ggml_tensor * z = build_lora_mm(model.output, h_norm_out); // F32 [V, rows]
                cb(z, "probe_logits", -1);
                z = ggml_checked_finite(ctx0, z, graph_status);

                const int64_t V    = z->ne[0];
                const int64_t rows = z->ne[1];
                GGML_ASSERT(V >= 2);
                GGML_ASSERT(rows == n_tokens);

                ggml_tensor * top2_idx  = ggml_top_k(ctx0, z, 2); // I32 [2, rows]
                ggml_tensor * z_3d      = ggml_reshape_3d(ctx0, z, 1, V, rows);
                ggml_tensor * top2_vals = ggml_get_rows(ctx0, z_3d, top2_idx); // F32 [1, 2, rows]
                ggml_tensor * top2_2d   = ggml_reshape_2d(ctx0, top2_vals, 2, rows); // F32 [2, rows]

                ggml_tensor * a = ggml_cont(ctx0, ggml_view_2d(ctx0, top2_2d, 1, rows, top2_2d->nb[1], 0));
                ggml_tensor * b = ggml_cont(ctx0, ggml_view_2d(ctx0, top2_2d, 1, rows, top2_2d->nb[1], sizeof(float)));

                ggml_tensor * gap = ggml_abs(ctx0, ggml_sub(ctx0, a, b)); // [1, rows]
                ggml_tensor * m   = ggml_add(ctx0, a, ggml_relu(ctx0, ggml_sub(ctx0, b, a))); // max(a, b)

                ggml_tensor * u         = ggml_sub(ctx0, z, m); // [V, rows]
                ggml_tensor * sum_exp_u = ggml_sum_rows(ctx0, ggml_exp(ctx0, u)); // [1, rows]
                ggml_tensor * lse       = ggml_log(ctx0, sum_exp_u); // [1, rows]
                ggml_tensor * lp        = ggml_sub(ctx0, u, lse); // [V, rows]
                ggml_tensor * p_prob    = ggml_exp(ctx0, lp); // [V, rows]
                ggml_tensor * sum_plp   = ggml_sum_rows(ctx0, ggml_mul(ctx0, p_prob, lp)); // [1, rows], <= 0

                // Negate and normalize by log(V) BEFORE clamping to [0, 1].
                const float inv_neg_log_v = -1.0f / std::log(static_cast<float>(V));
                ggml_tensor * H = ggml_clamp(ctx0, ggml_scale(ctx0, sum_plp, inv_neg_log_v), 0.0f, 1.0f);

                ggml_tensor * margin_term = ggml_exp(ctx0, ggml_scale(ctx0, gap, -0.5f));
                row_d = ggml_add(ctx0, ggml_scale(ctx0, H, 0.5f), ggml_scale(ctx0, margin_term, 0.5f)); // [1, rows]
            } else if (cparams.kloop_v3_score_mode == static_cast<uint32_t>(kv3::ScoringMode::HALT_HEAD)) {
                GGML_ASSERT(mcpm5->loop_halt.loaded);
                ggml_tensor * hn    = ggml_mul(ctx0, ggml_rms_norm(ctx0, core0, 1e-6f), mcpm5->loop_halt.norm_weight);
                ggml_tensor * hlog  = ggml_add(ctx0, ggml_mul_mat(ctx0, mcpm5->loop_halt.proj_weight, hn), mcpm5->loop_halt.proj_bias);
                hlog                = ggml_checked_finite(ctx0, hlog, graph_status);
                ggml_tensor * phalt = ggml_sigmoid(ctx0, hlog); // [1, rows]
                row_d               = ggml_scale_bias(ctx0, phalt, -1.0f, 1.0f); // 1.0 - p_halt, [1, rows]
            } else {
                GGML_ABORT("unsupported .kloop v3 probe scoring mode");
            }

            ggml_tensor * row_d_1d = ggml_reshape_1d(ctx0, row_d, n_tokens);
            ggml_tensor * diff_out = nullptr;
            if (kloop_probe_masked) {
                ggml_tensor * row_mask = build_inp_kloop_probe_mask(); // F32 [n_tokens]
                ggml_tensor * masked   = ggml_mul(ctx0, row_d_1d, row_mask);
                ggml_tensor * sum_m    = ggml_sum_rows(ctx0, masked);   // [1]
                ggml_tensor * sum_w    = ggml_sum_rows(ctx0, row_mask); // [1]
                diff_out               = ggml_div(ctx0, sum_m, sum_w);  // [1]
            } else {
                diff_out = ggml_mean(ctx0, row_d_1d); // [1]
            }
            ggml_set_name(diff_out, "kloop.difficulty");
            ggml_build_forward_expand(gf, diff_out);
            // Force FP32 accumulation on every matmul/MoE/FA node in the probe graph so
            // padded single-shape and unpadded execution agree without FP16 acc drift.
            const int n_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes; ++i) {
                ggml_prec_set_acc(ggml_graph_node(gf, i), GGML_PREC_F32);
            }
            cb(diff_out, "kloop.difficulty", -1);
            res->t_kloop_difficulty = diff_out;
            res->t_embd             = nullptr;
            res->t_logits           = nullptr;
            return;
        }

        // 2. Sparse recurrent core across T passes
        ggml_tensor * h_entry    = inpL;
        ggml_tensor * h_prev_end = nullptr;
        std::vector<ggml_tensor *> latest_states(n_phys, nullptr);
        std::vector<ggml_tensor *> prev_states(n_phys, nullptr);

        for (uint32_t p = 0u; p < plan.T; ++p) {
            const auto & pass = plan.passes[p];
            GGML_ASSERT(!pass.visits.empty());

            ggml_tensor * h_cur = nullptr;
            if (p == 0u) {
                GGML_ASSERT(pass.entry == kv3::PassEntryMode::PREAMBLE);
                h_cur = h_entry;
            } else {
                GGML_ASSERT(h_prev_end != nullptr);
                const uint32_t first_layer = pass.visits.front().physical;
                ggml_tensor * base = nullptr;
                switch (pass.entry) {
                    case kv3::PassEntryMode::ENTRY_MIXER:
                        base = h_entry;
                        break;
                    case kv3::PassEntryMode::PREVIOUS_PASS_BRIDGE:
                        base = build_v3_transition(h_prev_end, h_entry, p);
                        break;
                    case kv3::PassEntryMode::DEPTH_MATCHED:
                        base = (first_layer > 0u && latest_states[first_layer - 1u] != nullptr)
                            ? latest_states[first_layer - 1u]
                            : h_entry;
                        break;
                    case kv3::PassEntryMode::PREAMBLE:
                        GGML_ABORT("invalid PREAMBLE entry on pass p > 0");
                }
                h_cur = build_v3_mixer(mcpm5->loop_entry_mixer, base, h_prev_end, p, plan.T);
            }

            std::vector<ggml_tensor *> cur_states(n_phys, nullptr);
            for (const auto & visit : pass.visits) {
                const uint32_t phys_il = visit.physical;
                const uint32_t slot    = visit.slot;
                GGML_ASSERT(plan.slot_for(p, phys_il) == static_cast<int32_t>(slot));

                ggml_tensor * h_before = h_cur;
                h_cur = run_v3_layer(
                    h_cur, phys_il, slot, p, visit.k,
                    /* is_core = */ true,
                    /* is_last_visit = */ visit.last,
                    /* apply_out_ids = */ false);

                // Layer skip bridge whenever present (including p == 0)
                if (mcpm5->loop_v3_bridge.loaded) {
                    h_cur = build_v3_bridge(h_before, h_cur, p);
                }

                // Per-layer mixer for p > 0 using 4-way reference precedence
                if (p > 0u &&
                    phys_il < mcpm5->loop_layer_mixers.size() &&
                    mcpm5->loop_layer_mixers[phys_il].layer_id == static_cast<int32_t>(phys_il)) {
                    ggml_tensor * ref_state = nullptr;
                    if (prev_states[phys_il] != nullptr) {
                        ref_state = prev_states[phys_il];
                    } else if (phys_il > 0u && prev_states[phys_il - 1u] != nullptr) {
                        ref_state = prev_states[phys_il - 1u];
                    } else if (latest_states[phys_il] != nullptr) {
                        ref_state = latest_states[phys_il];
                    } else if (phys_il > 0u && latest_states[phys_il - 1u] != nullptr) {
                        ref_state = latest_states[phys_il - 1u];
                    }
                    if (ref_state != nullptr) {
                        h_cur = build_v3_mixer(mcpm5->loop_layer_mixers[phys_il], h_cur, ref_state, p, plan.T);
                    }
                }

                // Update both current and latest AFTER mixing (including layers without mixers)
                cur_states[phys_il]    = h_cur;
                latest_states[phys_il] = h_cur;
            }

            prev_states = std::move(cur_states);
            h_prev_end  = h_cur;
        }

        // Guard full post-core hidden state (always n_tokens >= 1)
        GGML_ASSERT(h_prev_end != nullptr);
        ggml_tensor * h_final = ggml_checked_finite(ctx0, h_prev_end, graph_status);

        // 3. Final Coda [Z, N) once at baseline width B (or post-core row gather if coda is empty)
        if (core_end < n_phys) {
            for (uint32_t il = core_end; il < n_phys; ++il) {
                h_final = run_v3_layer(
                    h_final, il, il, 0u, baseline_k,
                    /* is_core = */ false,
                    /* is_last_visit = */ true,
                    /* apply_out_ids = */ (il == n_phys - 1u));
            }
        } else if (inp_out_ids != nullptr) {
            h_final = ggml_get_rows(ctx0, h_final, inp_out_ids);
        }

        if (h_final->ne[1] > 0) {
            h_final = ggml_checked_finite(ctx0, h_final, graph_status);
        }

        inpL = h_final;
    } else {
    // Cumulative GPU-native cross-pass MoE expert repulsion (100% zero-overhead no-op when beta <= 0 or T <= 1)
    const float repulsion_beta = kyanite_minicpm5_repulsion::parse_beta_env();
    const int32_t repulsion_eff_passes = (mcpm5 && mcpm5->loop_active())
        ? (g_minicpm5_active_passes_override > 0
            ? std::min<int32_t>(g_minicpm5_active_passes_override, mcpm5->loop_passes)
            : mcpm5->loop_passes)
        : 1;
    const bool repulsion_enabled = (repulsion_beta > 0.0f) && (repulsion_eff_passes >= 2);
    std::vector<ggml_tensor *> prev_repulsion_mask(
        repulsion_enabled ? (size_t) mcpm5->loop_n_phys : 0u, nullptr);

    auto run_minicpm5_layer = [&](ggml_tensor * h_in, int phys_il, int slot, int pass_idx, bool apply_out_ids) -> ggml_tensor * {
        res->t_layer_inp[slot] = h_in;

        ggml_tensor * inpSA = h_in;

        // attention pre-normalization (pre)
        ggml_tensor * h_norm = build_norm(h_in,
                model.layers[slot].attn_norm, NULL,
                LLM_NORM_RMS, slot);
        cb(h_norm, "attn_norm", slot);

        // self-attention (100% full gated-GQA attention, pure KV-cache slot remapping)
        ggml_tensor * h_attn = nullptr;
        {
            ggml_tensor * attn_inp = h_norm;  // save input for gate computation

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[slot], h_norm,
                    n_embd_head, n_head, n_head_kv, slot);

            // compute gate from input
            ggml_tensor * gate = build_lora_mm(model.layers[slot].wqkv_gate, attn_inp);
            cb(gate, "attn_gate_proj", slot);

            Qcur = build_rope(Qcur, inp_pos, slot);
            cb(Qcur, "Qcur_rope", slot);

            Kcur = build_prokv_center_k(inp_attn, Kcur, slot);
            Kcur = build_rope(Kcur, inp_pos, slot);
            cb(Kcur, "Kcur_rope", slot);

            h_attn = build_attn(inp_attn,
                    NULL, NULL,  // wo will be applied after gating
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, slot);
            cb(h_attn, "attn_out", slot);

            // attention gating: attn_out * sigmoid(gate) BEFORE o_proj
            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", slot);
            h_attn = ggml_mul(ctx0, h_attn, gate);
            cb(h_attn, "attn_gated", slot);

            // now apply output projection
            h_attn = build_lora_mm(model.layers[slot].wo, h_attn);
            cb(h_attn, "attn_o_proj", slot);
        }

        if (apply_out_ids && inp_out_ids) {
            h_attn = ggml_get_rows(ctx0, h_attn, inp_out_ids);
            inpSA  = ggml_get_rows(ctx0, inpSA,  inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, h_attn, inpSA);
        cb(ffn_inp, "ffn_inp", slot);

        // FFN pre-normalization (pre)
        ggml_tensor * h_ffn = build_norm(ffn_inp,
                model.layers[slot].ffn_norm, NULL,
                LLM_NORM_RMS, slot);
        cb(h_ffn, "ffn_norm", slot);

        // MoE or dense FFN
        ggml_tensor * h_mlp = nullptr;
        if (static_cast<uint32_t>(phys_il) >= hparams.n_layer_dense_lead) {
            // Pass 1 (pass_idx == 0) is STRICTLY bypassed — zero extra graph nodes, bitwise identical to stock.
            ggml_tensor * router_logits_in = nullptr;
            if (pass_idx >= 1 && mcpm5 && mcpm5->loop_use_router_deltas &&
                mcpm5->loop_router.num_moe_layers > 0 &&
                phys_il >= 0 && phys_il < (int) mcpm5->loop_router.phys_to_moe_idx.size()) {
                const int moe_idx = mcpm5->loop_router.phys_to_moe_idx[(size_t) phys_il];
                if (moe_idx >= 0) {
                    const int p_slot = std::min(pass_idx - 1, mcpm5->loop_router.max_pass_slots - 1);
                    const int flat   = p_slot * mcpm5->loop_router.num_moe_layers + moe_idx;

                    // Standard router projection: [n_expert, n_tokens]
                    ggml_tensor * r_logits = build_lora_mm(model.layers[slot].ffn_gate_inp, h_ffn);
                    cb(r_logits, "ffn_moe_logits", slot);

                    // 1. Additive per-pass router bias: [E] broadcast over [E, N]
                    r_logits = ggml_add(ctx0, r_logits, mcpm5->loop_router.bias[(size_t) flat]);

                    // 2. Optional rank-r input-dependent gate delta (matches PassConditionedRouterDeltas)
                    if (mcpm5->loop_router.router_delta_rank > 0 &&
                        !mcpm5->loop_router.lora_down.empty() &&
                        !mcpm5->loop_router.lora_up.empty()) {
                        ggml_tensor * h_ffn_norm = ggml_rms_norm(ctx0, h_ffn, 1e-6f);
                        ggml_tensor * proj       = ggml_mul_mat(ctx0, mcpm5->loop_router.lora_down[(size_t) p_slot], h_ffn_norm);
                        ggml_tensor * lora_delta = ggml_mul_mat(ctx0, mcpm5->loop_router.lora_up[(size_t) flat], proj);
                        r_logits = ggml_add(ctx0, r_logits, lora_delta);
                    }
                    cb(r_logits, "ffn_moe_logits_kloop_v5", slot);
                    router_logits_in = r_logits;
                }
            }

            // Cumulative cross-pass expert repulsion across passes 0..pass_idx-1 (100% GPU GGML ops, zero CPU sync)
            ggml_tensor * selected_experts_override = nullptr;
            if (repulsion_enabled && mcpm5 &&
                phys_il >= mcpm5->loop_core_start && phys_il < mcpm5->loop_core_end) {
                const int64_t k_il = static_cast<int64_t>(hparams.n_expert_used(slot));
                if (router_logits_in == nullptr) {
                    router_logits_in = build_lora_mm(model.layers[slot].ffn_gate_inp, h_ffn);
                    cb(router_logits_in, "ffn_moe_logits", slot);
                }
                if (pass_idx >= 1 && prev_repulsion_mask[(size_t) phys_il] != nullptr) {
                    ggml_tensor * rep_pen = ggml_scale(ctx0, prev_repulsion_mask[(size_t) phys_il], repulsion_beta);
                    router_logits_in = ggml_sub(ctx0, router_logits_in, rep_pen);
                    cb(router_logits_in, "ffn_moe_logits_repulsed", slot);
                }
                // Accumulate binary union mask of experts chosen in passes 0..pass_idx (skipped on final pass,
                // allowing build_moe_ffn to run fused topk_moe directly on repulsed router_logits_in).
                if (pass_idx + 1 < repulsion_eff_passes) {
                    ggml_tensor * sel_probs = nullptr;
                    switch ((llama_expert_gating_func_type) hparams.expert_gating_func) {
                        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
                            sel_probs = ggml_soft_max(ctx0, router_logits_in);
                            break;
                        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
                            sel_probs = ggml_sigmoid(ctx0, router_logits_in);
                            break;
                        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
                            sel_probs = router_logits_in;
                            break;
                        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
                            sel_probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, router_logits_in));
                            break;
                        default:
                            GGML_ABORT("unsupported expert_gating_func in minicpm5 repulsion");
                    }
                    if (model.layers[slot].ffn_exp_probs_b != nullptr) {
                        sel_probs = ggml_add(ctx0, sel_probs, model.layers[slot].ffn_exp_probs_b);
                    }
                    selected_experts_override = ggml_argsort_top_k(ctx0, sel_probs, (int32_t) k_il);

                    const int64_t n_tok = router_logits_in->ne[1];
                    ggml_tensor * zeros_3d = ggml_fill(
                        ctx0, ggml_reshape_3d(ctx0, router_logits_in, 1, n_expert, n_tok), 0.0f);
                    ggml_tensor * sel_cont = ggml_is_contiguous(selected_experts_override)
                        ? selected_experts_override
                        : ggml_cont(ctx0, selected_experts_override);
                    ggml_tensor * ones_3d = ggml_fill(
                        ctx0,
                        ggml_cast(ctx0, ggml_reshape_3d(ctx0, sel_cont, 1, k_il, n_tok), GGML_TYPE_F32),
                        1.0f);
                    ggml_tensor * mask_3d  = ggml_set_rows(ctx0, zeros_3d, ones_3d, sel_cont);
                    ggml_tensor * cur_mask = ggml_reshape_2d(ctx0, mask_3d, n_expert, n_tok);
                    if (prev_repulsion_mask[(size_t) phys_il] == nullptr) {
                        prev_repulsion_mask[(size_t) phys_il] = cur_mask;
                    } else {
                        prev_repulsion_mask[(size_t) phys_il] = ggml_clamp(
                            ctx0,
                            ggml_add(ctx0, prev_repulsion_mask[(size_t) phys_il], cur_mask),
                            0.0f, 1.0f);
                    }
                    cb(prev_repulsion_mask[(size_t) phys_il], "ffn_moe_repulsion_mask", slot);
                }
            }

            // Inject modified logits via probs_in so build_moe_ffn runs:
            //   sigmoid(logits_eff) + ffn_exp_probs_b -> top-k -> norm -> * routed_scaling_factor -> expert FFN
            ggml_tensor * moe_out = build_moe_ffn(h_ffn,
                    model.layers[slot].ffn_gate_inp,
                    model.layers[slot].ffn_up_exps,
                    model.layers[slot].ffn_gate_exps,
                    model.layers[slot].ffn_down_exps,
                    model.layers[slot].ffn_exp_probs_b,
                    n_expert, static_cast<int64_t>(hparams.n_expert_used(slot)),
                    LLM_FFN_SILU,
                    hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    slot,
                    router_logits_in,
                    nullptr,
                    selected_experts_override);
            cb(moe_out, "ffn_moe_out", slot);

            // shared expert
            if (hparams.n_expert_shared > 0) {
                ggml_tensor * ffn_shexp = build_ffn(h_ffn,
                        model.layers[slot].ffn_up_shexp,   NULL,
                        model.layers[slot].ffn_gate_shexp, NULL,
                        model.layers[slot].ffn_down_shexp, NULL,
                        NULL,
                        LLM_FFN_SILU, LLM_FFN_PAR, slot);
                cb(ffn_shexp, "ffn_shexp", slot);

                h_mlp = ggml_add(ctx0, moe_out, ffn_shexp);
                cb(h_mlp, "ffn_out", slot);
            } else {
                h_mlp = moe_out;
            }
        } else {
            // dense layer
            h_mlp = build_ffn(h_ffn,
                    model.layers[slot].ffn_up,   NULL,
                    model.layers[slot].ffn_gate, NULL,
                    model.layers[slot].ffn_down, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, slot);
            cb(h_mlp, "ffn_out", slot);
        }

        ggml_tensor * h_out = ggml_add(ctx0, h_mlp, ffn_inp);
        h_out = build_cvec(h_out, phys_il);
        if (keng_inp) {
            h_out = keng_inp->build_apply(ctx0, h_out, phys_il, pass_idx, apply_out_ids ? inp_out_ids : nullptr);
        }
        cb(h_out, "l_out", slot);
        return h_out;
    };

    const int32_t minicpm5_eff_passes = (mcpm5 && mcpm5->loop_active())
        ? (g_minicpm5_active_passes_override > 0
            ? std::min<int32_t>(g_minicpm5_active_passes_override, mcpm5->loop_passes)
            : mcpm5->loop_passes)
        : 1;

    if (!mcpm5 || !mcpm5->loop_active() || minicpm5_eff_passes <= 1) {
        const int n_run = (mcpm5 && mcpm5->loop_n_phys > 0) ? mcpm5->loop_n_phys : (int) n_layer;
        for (int il = 0; il < n_run; ++il) {
            inpL = run_minicpm5_layer(inpL, il, il, 0, il == n_run - 1);
        }
    } else {
        auto build_v5_mixer = [&](const minicpm5_v5_mixer & m, ggml_tensor * h, ggml_tensor * s_prev, int pass_idx, int total_passes) -> ggml_tensor * {
            // h, s_prev: [D, N] F32
            ggml_tensor * h_rms = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, h)), 1.0f, 1e-6f));
            ggml_tensor * s_rms = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, s_prev)), 1.0f, 1e-6f));
            ggml_tensor * sf_matched = ggml_mul(ctx0, s_prev, ggml_div(ctx0, h_rms, s_rms));

            ggml_tensor * nh  = ggml_mul(ctx0, ggml_rms_norm(ctx0, h, 1e-6f),          m.norm_h);
            ggml_tensor * ns  = ggml_mul(ctx0, ggml_rms_norm(ctx0, sf_matched, 1e-6f), m.norm_s);
            ggml_tensor * cat = ggml_concat(ctx0, nh, ns, 0); // [2*D, N]

            ggml_tensor * hid       = ggml_silu(ctx0, ggml_mul_mat(ctx0, m.w_down, cat)); // [R, N]
            ggml_tensor * raw_delta = ggml_mul_mat(ctx0, m.w_up, hid);                    // [D, N]

            // Depth-safe v5 scaling: learned pass_scales[p-1] * causal 1/sqrt(pass_idx) (or 1/sqrt(T-1))
            float learned_scale = 1.0f;
            if (!m.pass_scales.empty()) {
                const int p_slot = std::min(std::max(pass_idx - 1, 0), (int) m.pass_scales.size() - 1);
                learned_scale = m.pass_scales[(size_t) p_slot];
            }
            float decay = 1.0f;
            if (mcpm5->loop_depth_scale_mode == 1) {
                decay = 1.0f / std::sqrt((float) std::max(1, pass_idx));
            } else if (mcpm5->loop_depth_scale_mode == 2) {
                decay = 1.0f / std::sqrt((float) std::max(1, total_passes - 1));
            }
            const float p_factor = learned_scale * decay;

            ggml_tensor * delta = nullptr;
            if (mcpm5->loop_delta_rms_match) {
                ggml_tensor * d_rms         = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, raw_delta)), 1.0f, 1e-6f));
                ggml_tensor * d_rms_clamped = ggml_clamp(ctx0, d_rms, 1.0f, 1e30f);
                const float   eff_scale     = m.tanh_delta_scale * p_factor;
                ggml_tensor * scale         = ggml_scale(ctx0, ggml_div(ctx0, h_rms, d_rms_clamped), eff_scale);
                delta = ggml_mul(ctx0, ggml_mul(ctx0, raw_delta, scale), m.tanh_gate);
            } else {
                delta = ggml_mul(ctx0, ggml_scale(ctx0, raw_delta, p_factor), m.tanh_gate);
            }
            return ggml_add(ctx0, h, delta);
        };

        const int n_phys     = mcpm5->loop_n_phys;
        const int core_start = mcpm5->loop_core_start;
        const int core_end   = mcpm5->loop_core_end;
        const int passes     = minicpm5_eff_passes;

        // 1. Preamble (L0 .. core_start - 1) — pass_idx = 0 (stock identity)
        for (int il = 0; il < core_start; ++il) {
            inpL = run_minicpm5_layer(inpL, il, il, 0, false);
        }

        // 2. Recurrent Core (core_start .. core_end - 1) x T passes with strict per-pass KV isolation
        ggml_tensor * h_entry = inpL;
        std::vector<ggml_tensor *> prev_pass_states((size_t) n_phys, nullptr);
        ggml_tensor * h_prev_end         = nullptr;
        ggml_tensor * h_pass1_core       = nullptr;
        ggml_tensor * h_before_last_pass = nullptr;

        for (int p = 0; p < passes; ++p) {
            ggml_tensor * h_cur = (p == 0)
                ? h_entry
                : build_v5_mixer(mcpm5->loop_entry_mixer, h_entry, h_prev_end, p, passes);
            std::vector<ggml_tensor *> cur_pass_states((size_t) n_phys, nullptr);

            for (int il = core_start; il < core_end; ++il) {
                const int slot = mcpm5->loop_core_slot(p, il);
                h_cur = run_minicpm5_layer(h_cur, il, slot, p, false);
                if (il < (int) mcpm5->loop_layer_mixers.size() && mcpm5->loop_layer_mixers[(size_t) il].layer_id == il) {
                    if (p > 0 && prev_pass_states[(size_t) il] != nullptr) {
                        h_cur = build_v5_mixer(mcpm5->loop_layer_mixers[(size_t) il], h_cur, prev_pass_states[(size_t) il], p, passes);
                    }
                    cur_pass_states[(size_t) il] = h_cur;
                }
            }

            if (p == 0) {
                h_pass1_core = h_cur;
            }
            if (p == passes - 2) {
                h_before_last_pass = h_cur;
            }
            prev_pass_states = std::move(cur_pass_states);
            h_prev_end       = h_cur;
        }

        // Optional Ouro halting head evaluated on post-Pass-1 core state (env-gated via MINICPM5_LOOP_HALT_THRESH)
        if (mcpm5->loop_halt.loaded && mcpm5->loop_halt.enabled && h_pass1_core != nullptr) {
            ggml_tensor * hn    = ggml_mul(ctx0, ggml_rms_norm(ctx0, h_pass1_core, 1e-6f), mcpm5->loop_halt.norm_weight);
            ggml_tensor * hlog  = ggml_add(ctx0, ggml_mul_mat(ctx0, mcpm5->loop_halt.proj_weight, hn), mcpm5->loop_halt.proj_bias);
            ggml_tensor * phalt = ggml_sigmoid(ctx0, hlog); // [1, n_tokens]
            ggml_set_name(phalt, "kloop.p_halt");
            ggml_set_output(phalt);
            ggml_build_forward_expand(gf, phalt);
            cb(phalt, "kloop.p_halt", -1);
        }

        // 3. Final Coda (core_end .. n_phys - 1) — pass_idx = 0
        ggml_tensor * h_final = h_prev_end;
        for (int il = core_end; il < n_phys; ++il) {
            h_final = run_minicpm5_layer(h_final, il, il, 0, il == n_phys - 1);
        }

        // 4. Optional LoopCD-Hidden contrastive decoding (h_final + omega * (h_final - h_prev_coda))
        if (mcpm5->loop_use_cd && h_before_last_pass != nullptr) {
            ggml_tensor * h_prev_coda = h_before_last_pass;
            for (int il = core_end; il < n_phys; ++il) {
                const int slot = mcpm5->loop_cd_coda_slot(il);
                h_prev_coda = run_minicpm5_layer(h_prev_coda, il, slot, 0, il == n_phys - 1);
            }
            h_final = ggml_add(ctx0, h_final, ggml_scale(ctx0, ggml_sub(ctx0, h_final, h_prev_coda), mcpm5->loop_cd_omega));
        }

        inpL = h_final;
    }
    } // end else (stock / legacy v1/v2)

    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
