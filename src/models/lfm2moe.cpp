#include "models.h"
#define KYANITE_ENGRAM_V2_WITH_GGML
#include "kyanite_engram_v2.hpp"
#include "../llama-impl.h"
#include "../llama-memory-hybrid-iswa.h"
#include "../llama-memory-hybrid.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include "minicpm5-kloop-v3.h"
#include "sandrune_io.hpp"
#include <unordered_set>

namespace {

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
    uint32_t flags;             // bitmask of kloop_flags
    uint32_t hidden_size;       // e.g. 2048
    uint32_t core_start;        // e.g. 3 (8B) or 5 (24B)
    uint32_t core_end;          // e.g. 19 (8B) or 35 (24B)
    uint32_t mixer_rank;        // e.g. 128
    uint32_t n_mixers;          // entry + sparse layer mixers
    uint32_t max_passes;        // e.g. 6 -> n_pass_slots = max_passes - 1
    uint32_t num_moe_layers;    // e.g. 16 (or 0 if no router deltas)
    uint32_t num_experts;       // e.g. 32 (or 0 if no router deltas)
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

static kloop_v2_header read_kloop_header_cursor(kyanite::io::SpanCursor & cur, const std::string & path, bool & is_legacy_v4) {
    static constexpr const char * TAG = "LFM2_LOOP_ADAPTER";
    char peek[8] = {};
    if (cur.remaining() < sizeof(peek)) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: truncated magic in " + path);
    }
    cur.read_bytes(peek, sizeof(peek), TAG, "magic");

    if (std::memcmp(peek, "KLOOP4\0\0", 8) == 0) {
        const uint32_t leg_version         = cur.read_u32_le(TAG, "legacy version");
        const uint32_t leg_hidden_size     = cur.read_u32_le(TAG, "legacy hidden_size");
        const uint32_t leg_core_start      = cur.read_u32_le(TAG, "legacy core_start");
        const uint32_t leg_core_end        = cur.read_u32_le(TAG, "legacy core_end");
        const uint32_t leg_mixer_rank      = cur.read_u32_le(TAG, "legacy mixer_rank");
        const uint32_t leg_delta_rms_match = cur.read_u32_le(TAG, "legacy delta_rms_match");
        const uint32_t leg_n_mixers        = cur.read_u32_le(TAG, "legacy n_mixers");
        (void) cur.read_u32_le(TAG, "legacy reserved");
        if (leg_version != 4) {
            throw std::runtime_error("LFM2_LOOP_ADAPTER: unsupported KLOOP4 version in " + path);
        }
        kloop_v2_header hdr{};
        std::memcpy(hdr.magic, "KLOP", 4);
        hdr.version           = 4;
        hdr.flags             = leg_delta_rms_match ? KLOOP_FLAG_DELTA_RMS_MATCH : 0u;
        hdr.hidden_size       = leg_hidden_size;
        hdr.core_start        = leg_core_start;
        hdr.core_end          = leg_core_end;
        hdr.mixer_rank        = leg_mixer_rank;
        hdr.n_mixers          = leg_n_mixers;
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
        std::memcpy(hdr.magic, peek, 4);
        std::memcpy(&hdr.version, peek + 4, 4); // LE normalized below
        {
            const uint8_t * vb = reinterpret_cast<const uint8_t *>(peek + 4);
            hdr.version = static_cast<uint32_t>(vb[0]) |
                          (static_cast<uint32_t>(vb[1]) << 8) |
                          (static_cast<uint32_t>(vb[2]) << 16) |
                          (static_cast<uint32_t>(vb[3]) << 24);
        }
        if (hdr.version != 1 && hdr.version != 2) {
            throw std::runtime_error("LFM2_LOOP_ADAPTER: unsupported KLOP version in " + path);
        }
        hdr.flags             = cur.read_u32_le(TAG, "flags");
        hdr.hidden_size       = cur.read_u32_le(TAG, "hidden_size");
        hdr.core_start        = cur.read_u32_le(TAG, "core_start");
        hdr.core_end          = cur.read_u32_le(TAG, "core_end");
        hdr.mixer_rank        = cur.read_u32_le(TAG, "mixer_rank");
        hdr.n_mixers          = cur.read_u32_le(TAG, "n_mixers");
        hdr.max_passes        = cur.read_u32_le(TAG, "max_passes");
        hdr.num_moe_layers    = cur.read_u32_le(TAG, "num_moe_layers");
        hdr.num_experts       = cur.read_u32_le(TAG, "num_experts");
        hdr.router_delta_rank = cur.read_u32_le(TAG, "router_delta_rank");
        hdr.depth_scale_mode  = cur.read_u32_le(TAG, "depth_scale_mode");
        hdr.halt_threshold    = cur.read_f32_le(TAG, "halt_threshold");
        hdr.reserved0         = cur.read_u32_le(TAG, "reserved0");
        hdr.reserved1         = cur.read_u32_le(TAG, "reserved1");
        is_legacy_v4          = false;
        return hdr;
    }

    throw std::runtime_error("LFM2_LOOP_ADAPTER: unrecognized magic in " + path);
}

static void validate_lfm2_kloop_v2_header_bounds(
    const kloop_v2_header & hdr,
    bool is_legacy_v4,
    int64_t expected_embd,
    int loop_n_phys,
    uint32_t expected_experts,
    size_t snapshot_bytes) {
    static constexpr const char * TAG = "LFM2_LOOP_ADAPTER";
    static constexpr uint32_t KLOOP_V2_VALID_FLAGS_MASK =
        KLOOP_FLAG_DELTA_RMS_MATCH |
        KLOOP_FLAG_HAS_PASS_SCALES |
        KLOOP_FLAG_HAS_ROUTER_BIAS |
        KLOOP_FLAG_HAS_ROUTER_LORA |
        KLOOP_FLAG_HAS_HALTING_HEAD;
    if ((hdr.flags & ~KLOOP_V2_VALID_FLAGS_MASK) != 0u) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: unknown header flags bits set");
    }
    if (hdr.depth_scale_mode > 2u) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: invalid depth_scale_mode (expected 0..2)");
    }
    if (!std::isfinite(hdr.halt_threshold)) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: non-finite halt_threshold");
    }
    if ((int64_t) hdr.hidden_size != expected_embd || expected_embd <= 0) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: hidden_size mismatch");
    }
    if (!(0 < (int) hdr.core_start && (int) hdr.core_start < (int) hdr.core_end && (int) hdr.core_end <= loop_n_phys)) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: invalid core range for model n_layer");
    }
    if (hdr.mixer_rank == 0 || hdr.mixer_rank > 4096u) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: mixer_rank out of bounds (1..4096)");
    }
    if (hdr.n_mixers == 0 || hdr.n_mixers > 4096u) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: n_mixers out of bounds (1..4096)");
    }
    const uint32_t eff_max_passes = std::max(2u, hdr.max_passes);
    if (eff_max_passes > 16u) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: max_passes out of bounds (2..16)");
    }
    const uint64_t D = hdr.hidden_size;
    const uint64_t R = hdr.mixer_rank;
    const uint64_t n_pass_slots = eff_max_passes - 1u;
    const bool has_pass_scales = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & KLOOP_FLAG_HAS_PASS_SCALES) != 0);
    const bool has_router_bias = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & KLOOP_FLAG_HAS_ROUTER_BIAS) != 0)
                                 && hdr.num_moe_layers > 0 && hdr.num_experts > 0;
    const bool has_router_lora = has_router_bias && ((hdr.flags & KLOOP_FLAG_HAS_ROUTER_LORA) != 0)
                                 && hdr.router_delta_rank > 0;
    const bool has_halting_head = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & KLOOP_FLAG_HAS_HALTING_HEAD) != 0);

    uint64_t required_bytes = is_legacy_v4 ? sizeof(kloop_legacy_v4_header) : sizeof(kloop_v2_header);
    const uint64_t d_times_r = kyanite::io::checked_mul_u64(D, R, TAG, "D*R");
    const uint64_t per_mixer_floats = kyanite::io::checked_add_u64(
        kyanite::io::checked_add_u64(
            kyanite::io::checked_mul_u64(3u, D, TAG, "3*D"),
            kyanite::io::checked_mul_u64(3u, d_times_r, TAG, "3*D*R"),
            TAG, "mixer floats"),
        has_pass_scales ? n_pass_slots : 0u, TAG, "mixer pass_scales");
    const uint64_t per_mixer_bytes = kyanite::io::checked_add_u64(
        sizeof(int32_t) + sizeof(float),
        kyanite::io::checked_mul_u64(per_mixer_floats, sizeof(float), TAG, "per_mixer_bytes"),
        TAG, "per_mixer_total");
    if (per_mixer_bytes > (uint64_t) snapshot_bytes ||
        (uint64_t) hdr.n_mixers > ((uint64_t) snapshot_bytes - required_bytes) / per_mixer_bytes) {
        throw std::runtime_error("LFM2_LOOP_ADAPTER: mixer payload exceeds adapter file size");
    }
    required_bytes = kyanite::io::checked_add_u64(
        required_bytes,
        kyanite::io::checked_mul_u64(hdr.n_mixers, per_mixer_bytes, TAG, "all_mixers_bytes"),
        TAG, "required_after_mixers");
    if (has_router_bias) {
        if (hdr.num_moe_layers > (uint32_t) loop_n_phys || hdr.num_experts != expected_experts) {
            throw std::runtime_error("LFM2_LOOP_ADAPTER: invalid router delta layer/expert count");
        }
        if (hdr.router_delta_rank > 1024u) {
            throw std::runtime_error("LFM2_LOOP_ADAPTER: router_delta_rank out of bounds");
        }
        const uint64_t n_ml = hdr.num_moe_layers;
        const uint64_t n_ex = hdr.num_experts;
        const uint64_t rr   = hdr.router_delta_rank;
        uint64_t r_bytes = kyanite::io::checked_add_u64(
            kyanite::io::checked_mul_u64(n_ml, sizeof(int32_t), TAG, "moe_layer_ids"),
            kyanite::io::checked_mul_u64(
                kyanite::io::checked_mul_u64(kyanite::io::checked_mul_u64(n_pass_slots, n_ml, TAG, "p*ml"), n_ex, TAG, "p*ml*ex"),
                sizeof(float), TAG, "router_bias_bytes"),
            TAG, "r_bytes");
        if (has_router_lora) {
            const uint64_t lora_d = kyanite::io::checked_mul_u64(
                kyanite::io::checked_mul_u64(kyanite::io::checked_mul_u64(n_pass_slots, rr, TAG, "p*rr"), D, TAG, "p*rr*D"),
                sizeof(float), TAG, "lora_down");
            const uint64_t lora_u = kyanite::io::checked_mul_u64(
                kyanite::io::checked_mul_u64(
                    kyanite::io::checked_mul_u64(kyanite::io::checked_mul_u64(n_pass_slots, n_ml, TAG, "p*ml"), n_ex, TAG, "p*ml*ex"),
                    rr, TAG, "p*ml*ex*rr"),
                sizeof(float), TAG, "lora_up");
            r_bytes = kyanite::io::checked_add_u64(
                r_bytes,
                kyanite::io::checked_add_u64(lora_d, lora_u, TAG, "lora_total"),
                TAG, "r_bytes_lora");
        }
        if (r_bytes > (uint64_t) snapshot_bytes - required_bytes) {
            throw std::runtime_error("LFM2_LOOP_ADAPTER: router delta payload exceeds adapter file size");
        }
        required_bytes = kyanite::io::checked_add_u64(required_bytes, r_bytes, TAG, "required_after_router");
    }
    if (has_halting_head) {
        const uint64_t h_bytes = kyanite::io::checked_mul_u64(
            kyanite::io::checked_add_u64(kyanite::io::checked_mul_u64(2u, D, TAG, "2*D"), 1u, TAG, "2*D+1"),
            sizeof(float), TAG, "halt_bytes");
        if (h_bytes > (uint64_t) snapshot_bytes - required_bytes) {
            throw std::runtime_error("LFM2_LOOP_ADAPTER: halting head payload exceeds adapter file size");
        }
    }
}

static kloop_v2_header read_kloop_header_snapshot(const std::vector<uint8_t> & snap, const std::string & path, bool & is_legacy_v4) {
    kyanite::io::SpanCursor cur{ snap.data(), snap.size(), 0u };
    return read_kloop_header_cursor(cur, path, is_legacy_v4);
}

} // namespace

llama_model_lfm2moe::~llama_model_lfm2moe() {
    if (loop_buf) {
        ggml_backend_buffer_free(loop_buf);
        loop_buf = nullptr;
    }
    if (loop_ctx) {
        ggml_free(loop_ctx);
        loop_ctx = nullptr;
    }
}

void llama_model_lfm2moe::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func);

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.is_recr_impl[il] = hparams.n_head_kv(il) == 0;
    }

    // Dynamic physical layer count: supports 24L LFM2.5-8B, 40L LFM2.5-24B, and any N-layer LFM2-MoE
    loop_n_phys = (int) hparams.n_layer();

    switch (loop_n_phys) {
        case 24: type = LLM_TYPE_8B_A1B;  break;
        case 40: type = LLM_TYPE_24B_A2B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    const char * env_adapter = (params.loop_adapter_path != nullptr && params.loop_adapter_path[0] != '\0')
        ? params.loop_adapter_path
        : std::getenv("LFM2_LOOP_ADAPTER");
    if (env_adapter && env_adapter[0] != '\0') {
        int passes = 2;
        if (const char * env_p = std::getenv("LFM2_LOOP_PASSES"); env_p && env_p[0] != '\0') {
            passes = kyanite::io::parse_strict_i32(env_p, 2, 16, "LFM2_LOOP_PASSES");
        }
        float omega = 0.0f;
        if (const char * env_o = std::getenv("LFM2_LOOP_CD_OMEGA"); env_o && env_o[0] != '\0') {
            omega = kyanite::io::parse_strict_f32(env_o, -100.0f, 100.0f, "LFM2_LOOP_CD_OMEGA");
        }
        bool use_router_deltas = true;
        if (const char * env_rd = std::getenv("LFM2_LOOP_ROUTER_DELTAS"); env_rd && env_rd[0] != '\0') {
            use_router_deltas = kyanite::io::parse_strict_bool01(env_rd, "LFM2_LOOP_ROUTER_DELTAS");
        }
        // Ouro halting head is OFF by default until parity-verified; enabled explicitly via
        // LFM2_LOOP_HALT_THRESH (> 0) or LFM2_LOOP_EARLY_EXIT=1.
        bool  halt_requested  = false;
        float halt_thresh_env = -1.0f;
        if (const char * env_ee = std::getenv("LFM2_LOOP_EARLY_EXIT"); env_ee && env_ee[0] != '\0') {
            halt_requested = kyanite::io::parse_strict_bool01(env_ee, "LFM2_LOOP_EARLY_EXIT");
        }
        if (const char * env_ht = std::getenv("LFM2_LOOP_HALT_THRESH"); env_ht && env_ht[0] != '\0') {
            const float val = kyanite::io::parse_strict_f32(env_ht, 0.0f, 1.0f, "LFM2_LOOP_HALT_THRESH");
            if (val > 0.0f) {
                halt_thresh_env = val;
                halt_requested  = true;
            }
        }

        if (passes >= 2) {
            loop_v2_snapshot = kyanite::minicpm5_kloop_v3::read_file_snapshot(env_adapter);
            bool is_legacy_v4 = false;
            const kloop_v2_header hdr = read_kloop_header_snapshot(loop_v2_snapshot, env_adapter, is_legacy_v4);
            validate_lfm2_kloop_v2_header_bounds(
                hdr, is_legacy_v4, (int64_t) hparams.n_embd, loop_n_phys,
                hparams.n_expert, loop_v2_snapshot.size());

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
            loop_delta_rms_match   = (hdr.flags & KLOOP_FLAG_DELTA_RMS_MATCH) != 0;
            loop_use_cd            = std::fabs(omega) > 1e-6f;
            loop_use_router_deltas = use_router_deltas;
            loop_halt_requested    = halt_requested;
            loop_halt_thresh_env   = halt_thresh_env;

            const int n_core  = loop_core_end - loop_core_start;
            const int n_coda  = loop_n_phys - loop_core_end;
            const int n_total = loop_n_phys + (loop_passes - 1) * n_core + (loop_use_cd ? n_coda : 0);
            if (n_total > (int) LLAMA_MAX_LAYERS) {
                throw std::runtime_error(
                    "LFM2_LOOP_ADAPTER: expanded layer count (" + std::to_string(n_total) +
                    ") exceeds LLAMA_MAX_LAYERS (" + std::to_string(LLAMA_MAX_LAYERS) + ")");
            }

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

            LLAMA_LOG_INFO("%s: Open-Channel v5 loop enabled: fmt=%s v%u flags=0x%x adapter=%s T=%d omega=%.3f core=[%d,%d) phys=%d -> logical=%d depth_mode=%u router_deltas=%d halt_req=%d\n",
                __func__, loop_is_legacy_v4 ? "KLOOP4" : "KLOP", loop_format_version, loop_flags,
                loop_adapter_path.c_str(), loop_passes, loop_cd_omega,
                loop_core_start, loop_core_end, loop_n_phys, n_total,
                loop_depth_scale_mode, loop_use_router_deltas ? 1 : 0, loop_halt_requested ? 1 : 0);
        }
    }
}

void llama_model_lfm2moe::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM_LFM2, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);

    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    const int n_phys = loop_n_phys > 0 ? loop_n_phys : n_layer;
    for (int i = 0; i < n_phys; ++i) {
        auto & layer = layers[i];

        const bool is_moe_layer = i >= static_cast<int>(hparams.n_layer_dense_lead);

        // ffn/moe is same for transformer and conv layers
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        if (is_moe_layer) {
            GGML_ASSERT(n_expert && n_expert_used);
            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i),  {n_embd, n_expert}, 0);
            layer.ffn_gate_exps   = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, hparams.n_ff_exp(), n_expert}, 0);
            layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {hparams.n_ff_exp(),   n_embd, n_expert}, 0);
            layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", i),   {n_embd, hparams.n_ff_exp(), n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, 0);
        } else {  // dense
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
        }

        // for operator_norm
        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        if (!hparams.is_recr(i)) {
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
            GGML_ASSERT(n_embd_v_gqa == n_embd_k_gqa);

            create_tensor_qkv(layer, i, n_embd, n_embd, hparams.n_embd_k_gqa(i), hparams.n_embd_v_gqa(i), 0);

            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
        } else {
            layer.shortconv.conv     = create_tensor(tn(LLM_TENSOR_SHORTCONV_CONV,    "weight", i), {hparams.n_shortconv_l_cache, n_embd}, 0);
            layer.shortconv.in_proj  = create_tensor(tn(LLM_TENSOR_SHORTCONV_INPROJ,  "weight", i), {n_embd, 3 * n_embd}, 0);
            layer.shortconv.out_proj = create_tensor(tn(LLM_TENSOR_SHORTCONV_OUTPROJ, "weight", i), {n_embd, n_embd}, 0);
        }
    }

    // Share physical weights across virtual loop/LoopCD slots; each slot keeps isolated KV/ShortConv state.
    if (loop_active()) {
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
            throw std::runtime_error("LFM2_LOOP_ADAPTER: missing validated adapter snapshot for " + loop_adapter_path);
        }
        static constexpr const char * TAG = "LFM2_LOOP_ADAPTER";
        kyanite::io::SpanCursor cur{ loop_v2_snapshot.data(), loop_v2_snapshot.size(), 0u };
        bool is_legacy_v4 = false;
        const kloop_v2_header hdr = read_kloop_header_cursor(cur, loop_adapter_path, is_legacy_v4);
        validate_lfm2_kloop_v2_header_bounds(
            hdr, is_legacy_v4, (int64_t) hparams.n_embd, loop_n_phys,
            hparams.n_expert, loop_v2_snapshot.size());

        const int64_t D            = (int64_t) hdr.hidden_size;
        const int64_t R            = (int64_t) hdr.mixer_rank;
        const size_t  n_mix        = (size_t) hdr.n_mixers;
        const int     n_pass_slots = std::max(1, (int) hdr.max_passes - 1);

        const bool has_pass_scales  = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & KLOOP_FLAG_HAS_PASS_SCALES) != 0);
        const bool has_router_bias  = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & KLOOP_FLAG_HAS_ROUTER_BIAS) != 0)
                                      && hdr.num_moe_layers > 0 && hdr.num_experts > 0;
        const bool has_router_lora  = has_router_bias && ((hdr.flags & KLOOP_FLAG_HAS_ROUTER_LORA) != 0)
                                      && hdr.router_delta_rank > 0;
        const bool has_halting_head = !is_legacy_v4 && hdr.version >= 2 && ((hdr.flags & KLOOP_FLAG_HAS_HALTING_HEAD) != 0);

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
        std::unordered_set<int32_t> seen_mixer_layers;
        for (size_t m = 0; m < n_mix; ++m) {
            auto & b = blobs[m];
            b.layer_id = cur.read_i32_le(TAG, "mixer layer_id");
            b.tanh_ds  = cur.read_f32_le(TAG, "mixer tanh_ds");
            if (b.layer_id < 0 || b.layer_id >= loop_n_phys) {
                throw std::runtime_error("LFM2_LOOP_ADAPTER: mixer layer_id out of range: " + std::to_string(b.layer_id));
            }
            if (!seen_mixer_layers.insert(b.layer_id).second) {
                throw std::runtime_error("LFM2_LOOP_ADAPTER: duplicate mixer layer_id: " + std::to_string(b.layer_id));
            }
            if (!std::isfinite(b.tanh_ds)) {
                throw std::runtime_error("LFM2_LOOP_ADAPTER: non-finite mixer tanh_ds");
            }
            cur.read_f32_vec(b.norm_h,    (size_t) D,           TAG, "mixer norm_h");
            cur.read_f32_vec(b.norm_s,    (size_t) D,           TAG, "mixer norm_s");
            cur.read_f32_vec(b.w_down,    (size_t) (R * 2 * D), TAG, "mixer w_down");
            cur.read_f32_vec(b.w_up,      (size_t) (D * R),     TAG, "mixer w_up");
            cur.read_f32_vec(b.tanh_gate, (size_t) D,           TAG, "mixer tanh_gate");
            kyanite::io::validate_all_finite(b.norm_h,    TAG, "mixer norm_h");
            kyanite::io::validate_all_finite(b.norm_s,    TAG, "mixer norm_s");
            kyanite::io::validate_all_finite(b.w_down,    TAG, "mixer w_down");
            kyanite::io::validate_all_finite(b.w_up,      TAG, "mixer w_up");
            kyanite::io::validate_all_finite(b.tanh_gate, TAG, "mixer tanh_gate");
            if (has_pass_scales) {
                cur.read_f32_vec(b.pass_scales, (size_t) n_pass_slots, TAG, "mixer pass_scales");
                kyanite::io::validate_all_finite(b.pass_scales, TAG, "mixer pass_scales");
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
                throw std::runtime_error("LFM2_LOOP_ADAPTER: router num_experts mismatch");
            }
            cur.read_i32_vec(raw_moe_layer_ids, (size_t) n_moe_l, TAG, "moe_layer_ids");
            std::unordered_set<int32_t> seen_moe_layers;
            for (int32_t ml_id : raw_moe_layer_ids) {
                if (ml_id < (int32_t) hparams.n_layer_dense_lead || ml_id >= loop_n_phys) {
                    throw std::runtime_error("LFM2_LOOP_ADAPTER: moe_layer_id out of range: " + std::to_string(ml_id));
                }
                if (!seen_moe_layers.insert(ml_id).second) {
                    throw std::runtime_error("LFM2_LOOP_ADAPTER: duplicate moe_layer_id: " + std::to_string(ml_id));
                }
            }
            cur.read_f32_vec(raw_router_bias, (size_t) (n_pass_slots * n_moe_l * n_exp), TAG, "router_bias");
            kyanite::io::validate_all_finite(raw_router_bias, TAG, "router_bias");
            if (has_router_lora) {
                cur.read_f32_vec(raw_router_lora_down, (size_t) (n_pass_slots * r_rank * D), TAG, "router_lora_down");
                cur.read_f32_vec(raw_router_lora_up,   (size_t) (n_pass_slots * n_moe_l * n_exp * r_rank), TAG, "router_lora_up");
                kyanite::io::validate_all_finite(raw_router_lora_down, TAG, "router_lora_down");
                kyanite::io::validate_all_finite(raw_router_lora_up,   TAG, "router_lora_up");
            }
        }

        // Section 3: Optional Ouro Halting Head
        std::vector<float> raw_halt_norm;
        std::vector<float> raw_halt_proj_w;
        std::vector<float> raw_halt_proj_b;
        if (has_halting_head) {
            cur.read_f32_vec(raw_halt_norm,   (size_t) D, TAG, "halt_norm");
            cur.read_f32_vec(raw_halt_proj_w, (size_t) D, TAG, "halt_proj_w");
            cur.read_f32_vec(raw_halt_proj_b, 1u,         TAG, "halt_proj_b");
            kyanite::io::validate_all_finite(raw_halt_norm,   TAG, "halt_norm");
            kyanite::io::validate_all_finite(raw_halt_proj_w, TAG, "halt_proj_w");
            kyanite::io::validate_all_finite(raw_halt_proj_b, TAG, "halt_proj_b");
        }

        // Release snapshot only after all sections are fully deserialized and validated.
        loop_v2_snapshot.clear();
        loop_v2_snapshot.shrink_to_fit();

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
            throw std::runtime_error("LFM2_LOOP_ADAPTER: ggml_init failed");
        }

        loop_layer_mixers.assign((size_t) n_phys, lfm2_v5_mixer{});
        std::vector<lfm2_v5_mixer *> targets;
        targets.reserve(n_mix);

        for (size_t m = 0; m < n_mix; ++m) {
            const auto & b = blobs[m];
            lfm2_v5_mixer * dst = nullptr;
            if (b.layer_id == -1) {
                dst = &loop_entry_mixer;
            } else if (b.layer_id >= 0 && b.layer_id < n_phys) {
                dst = &loop_layer_mixers[(size_t) b.layer_id];
            } else {
                throw std::runtime_error("LFM2_LOOP_ADAPTER: mixer layer_id out of range");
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

        loop_router = lfm2_router_deltas{};
        if (has_router_bias) {
            loop_router.max_pass_slots    = n_pass_slots;
            loop_router.num_moe_layers    = (int32_t) n_moe_l;
            loop_router.num_experts       = (int32_t) n_exp;
            loop_router.router_delta_rank = has_router_lora ? (int32_t) r_rank : 0;
            loop_router.phys_to_moe_idx.assign((size_t) n_phys, -1);
            for (int64_t l = 0; l < n_moe_l; ++l) {
                const int32_t lid = raw_moe_layer_ids[(size_t) l];
                if (lid < 0 || lid >= n_phys) {
                    throw std::runtime_error("LFM2_LOOP_ADAPTER: moe_layer_id out of range");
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

        loop_halt = lfm2_halting_head{};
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
            throw std::runtime_error("LFM2_LOOP_ADAPTER: backend tensor alloc failed");
        }
        ggml_backend_buffer_set_usage(loop_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t m = 0; m < n_mix; ++m) {
            const auto & b = blobs[m];
            lfm2_v5_mixer * dst = targets[m];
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

        LLAMA_LOG_INFO("%s: loaded %zu mixers (pass_scales=%d), router_bias=%d (lora_r=%lld, moe_layers=%lld), halt_head=%d (enabled=%d, thresh=%.3f), total=%.2f MiB on %s\n",
            __func__, n_mix, has_pass_scales ? 1 : 0,
            has_router_bias ? 1 : 0, (long long) (has_router_lora ? r_rank : 0), (long long) n_moe_l,
            has_halting_head ? 1 : 0, loop_halt.enabled ? 1 : 0, loop_halt.halt_threshold,
            ggml_backend_buffer_get_size(loop_buf) / (1024.0 * 1024.0),
            ggml_backend_buffer_name(loop_buf));
    }

    // for LFM2-ColBert-350M
    dense_2_out_layers   = create_tensor(tn(LLM_TENSOR_DENSE_2_OUT, "weight"), {n_embd, hparams.n_embd_out()}, TENSOR_NOT_REQUIRED);
    dense_2_out_layers_b = create_tensor(tn(LLM_TENSOR_DENSE_2_OUT, "bias"),   {hparams.n_embd_out()        }, TENSOR_NOT_REQUIRED);

    // Kyanite Engram v2 (qwen4_ple Q8_0) - 100% no-op unless engram_path or KYANITE_ENGRAM_PATH is set
    engram_v2_rt = kyanite::engram_v2::EngramV2Runtime::load_from_params(params.engram_path, n_embd, n_vocab);
}

std::unique_ptr<llm_graph_context> llama_model_lfm2moe::build_arch_graph(const llm_graph_params & params) const {
    if (hparams.swa_type == LLAMA_SWA_TYPE_STANDARD) {
        return std::make_unique<graph<true>>(params);
    } else {
        return std::make_unique<graph<false>>(params);
    }
}

