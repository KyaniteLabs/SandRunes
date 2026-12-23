#pragma once

// Canonical shared loader & validator for SandRunes .kloop v1/v2/v4 and legacy KLOOP4 adapters.
// Used by both lfm2moe.cpp and minicpm5-moe.cpp to eliminate duplicate parsing logic,
// endian/bounds drift, premature snapshot clearing, and unguarded env parsing.

#include "sandrune_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace kyanite {
namespace kloop_v2 {

enum KloopV2Flag : uint32_t {
    FLAG_DELTA_RMS_MATCH      = 1u << 0,
    FLAG_HAS_PASS_SCALES      = 1u << 1,
    FLAG_HAS_ROUTER_BIAS      = 1u << 2,
    FLAG_HAS_ROUTER_LORA      = 1u << 3,
    FLAG_HAS_HALTING_HEAD     = 1u << 4,
    FLAG_HAS_SINUSOIDAL_ADALN = 1u << 5,
    FLAG_HAS_ADAPTIVE_DELTA   = 1u << 6,
    FLAG_LAST_LOOP_KV_ALIAS   = 1u << 7,
};

static constexpr uint32_t V4_FLAGS_MASK =
    FLAG_HAS_SINUSOIDAL_ADALN |
    FLAG_HAS_ADAPTIVE_DELTA |
    FLAG_LAST_LOOP_KV_ALIAS;

static constexpr uint32_t VALID_FLAGS_MASK =
    FLAG_DELTA_RMS_MATCH |
    FLAG_HAS_PASS_SCALES |
    FLAG_HAS_ROUTER_BIAS |
    FLAG_HAS_ROUTER_LORA |
    FLAG_HAS_HALTING_HEAD |
    V4_FLAGS_MASK;

// Default sinusoidal (progress, budget) embedding width for v4 AdaLN projections.
// 4 floats = (sin(pi*progress), cos(pi*progress), sin(pi*budget), cos(pi*budget)).
static constexpr uint32_t ADALN_EMBED_DIM = 4u;

static constexpr double KLOOP_PI = 3.14159265358979323846;

// Legacy 40-byte KLOOP4 (v4) header: struct.pack("<8sIIIIIIII", ...)
struct HeaderLegacyV4 {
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
static_assert(sizeof(HeaderLegacyV4) == 40, "HeaderLegacyV4 must be 40 bytes");

// Canonical 64-byte KLOP v1/v2/v4 header: exact bit-for-bit match with
// v5/convert_loop_to_kloop_v2.py HEADER_FMT = "<4sIIIIIIIIIIIIfII"
struct HeaderV2 {
    char     magic[4];          // "KLOP"
    uint32_t version;           // 1, 2, or 4 (is_legacy_v4 distinguishes 40-byte KLOOP4 from 64-byte KLOP v4)
    uint32_t flags;             // bitmask of KloopV2Flag
    uint32_t hidden_size;
    uint32_t core_start;
    uint32_t core_end;
    uint32_t mixer_rank;
    uint32_t n_mixers;
    uint32_t max_passes;
    uint32_t num_moe_layers;
    uint32_t num_experts;
    uint32_t router_delta_rank;
    uint32_t depth_scale_mode;  // 0=none, 1=inv_sqrt_pass, 2=inv_sqrt_T
    float    halt_threshold;    // default 0.5f
    uint32_t reserved0;         // 0
    uint32_t reserved1;         // 0
};
static_assert(sizeof(HeaderV2) == 64, "HeaderV2 must be 64 bytes");
static_assert(offsetof(HeaderV2, flags) == 8, "flags offset mismatch");
static_assert(offsetof(HeaderV2, max_passes) == 32, "max_passes offset mismatch");
static_assert(offsetof(HeaderV2, depth_scale_mode) == 48, "depth_scale_mode offset mismatch");
static_assert(offsetof(HeaderV2, halt_threshold) == 52, "halt_threshold offset mismatch");
static_assert(offsetof(HeaderV2, reserved1) == 60, "reserved1 offset mismatch");

struct MixerBlob {
    int32_t            layer_id = 0;
    float              tanh_ds  = 0.0f;
    std::vector<float> norm_h;
    std::vector<float> norm_s;
    std::vector<float> w_down;
    std::vector<float> w_up;
    std::vector<float> tanh_gate;
    std::vector<float> pass_scales;
    // v4 FLAG_HAS_SINUSOIDAL_ADALN: [hidden_size * ADALN_EMBED_DIM] each (zero-init = exact identity)
    std::vector<float> adaln_gamma;
    std::vector<float> adaln_beta;
    // v4 FLAG_HAS_ADAPTIVE_DELTA: w_beta[hidden_size], scalar b_beta, scalar gamma_step
    std::vector<float> delta_w_beta;
    float              delta_b_beta     = 0.0f;
    float              delta_gamma_step = 0.0f;
};

struct ParsedAdapter {
    HeaderV2             hdr{};
    bool                 is_legacy_v4         = false;
    bool                 has_pass_scales      = false;
    bool                 has_router_bias      = false;
    bool                 has_router_lora      = false;
    bool                 has_halting_head     = false;
    bool                 has_sinusoidal_adaln = false;
    bool                 has_adaptive_delta   = false;
    bool                 last_loop_kv_alias   = false;
    int                  n_pass_slots         = 1;
    std::vector<MixerBlob> mixers;
    std::vector<int32_t> moe_layer_ids;
    std::vector<float>   router_bias;
    std::vector<float>   router_lora_down;
    std::vector<float>   router_lora_up;
    std::vector<float>   halt_norm;
    std::vector<float>   halt_proj_w;
    std::vector<float>   halt_proj_b;
};

inline void resolve_halt_env(
    const char * env_ee,
    const char * env_ht,
    const char * ee_name,
    const char * ht_name,
    bool &       halt_requested,
    float &      halt_thresh_env
) {
    halt_requested  = false;
    halt_thresh_env = -1.0f;
    if (env_ee && env_ee[0] != '\0') {
        halt_requested = io::parse_strict_bool01(env_ee, ee_name);
    }
    if (env_ht && env_ht[0] != '\0') {
        const float val = io::parse_strict_f32(env_ht, 0.0f, 1.0f, ht_name);
        if (val > 0.0f) {
            halt_thresh_env = val;
            halt_requested  = true;
        } else {
            // Explicit HALT_THRESH=0 disables halting even if EARLY_EXIT=1 was set.
            halt_requested  = false;
            halt_thresh_env = -1.0f;
        }
    }
}

inline HeaderV2 read_header_cursor(
    io::SpanCursor &    cur,
    const std::string & path,
    const char *        tag,
    bool &              is_legacy_v4
) {
    char peek[8] = {};
    if (cur.remaining() < sizeof(peek)) {
        throw std::runtime_error(std::string(tag) + ": truncated magic in " + path);
    }
    cur.read_bytes(peek, sizeof(peek), tag, "magic");

    if (std::memcmp(peek, "KLOOP4\0\0", 8) == 0) {
        const uint32_t leg_version         = cur.read_u32_le(tag, "legacy version");
        const uint32_t leg_hidden_size     = cur.read_u32_le(tag, "legacy hidden_size");
        const uint32_t leg_core_start      = cur.read_u32_le(tag, "legacy core_start");
        const uint32_t leg_core_end        = cur.read_u32_le(tag, "legacy core_end");
        const uint32_t leg_mixer_rank      = cur.read_u32_le(tag, "legacy mixer_rank");
        const uint32_t leg_delta_rms_match = cur.read_u32_le(tag, "legacy delta_rms_match");
        const uint32_t leg_n_mixers        = cur.read_u32_le(tag, "legacy n_mixers");
        (void) cur.read_u32_le(tag, "legacy reserved");
        if (leg_version != 4u) {
            throw std::runtime_error(std::string(tag) + ": unsupported KLOOP4 version in " + path);
        }
        HeaderV2 hdr{};
        std::memcpy(hdr.magic, "KLOP", 4);
        hdr.version           = 4u;
        hdr.flags             = leg_delta_rms_match ? FLAG_DELTA_RMS_MATCH : 0u;
        hdr.hidden_size       = leg_hidden_size;
        hdr.core_start        = leg_core_start;
        hdr.core_end          = leg_core_end;
        hdr.mixer_rank        = leg_mixer_rank;
        hdr.n_mixers          = leg_n_mixers;
        hdr.max_passes        = 2u;
        hdr.num_moe_layers    = 0u;
        hdr.num_experts       = 0u;
        hdr.router_delta_rank = 0u;
        hdr.depth_scale_mode  = 0u;
        hdr.halt_threshold    = 0.5f;
        hdr.reserved0         = 0u;
        hdr.reserved1         = 0u;
        is_legacy_v4          = true;
        return hdr;
    }

    if (std::memcmp(peek, "KLOP", 4) == 0) {
        HeaderV2 hdr{};
        std::memcpy(hdr.magic, peek, 4);
        const uint8_t * vb = reinterpret_cast<const uint8_t *>(peek + 4);
        hdr.version = static_cast<uint32_t>(vb[0]) |
                      (static_cast<uint32_t>(vb[1]) << 8) |
                      (static_cast<uint32_t>(vb[2]) << 16) |
                      (static_cast<uint32_t>(vb[3]) << 24);
        if (hdr.version != 1u && hdr.version != 2u && hdr.version != 4u) {
            throw std::runtime_error(std::string(tag) + ": unsupported KLOP version in " + path);
        }
        hdr.flags             = cur.read_u32_le(tag, "flags");
        hdr.hidden_size       = cur.read_u32_le(tag, "hidden_size");
        hdr.core_start        = cur.read_u32_le(tag, "core_start");
        hdr.core_end          = cur.read_u32_le(tag, "core_end");
        hdr.mixer_rank        = cur.read_u32_le(tag, "mixer_rank");
        hdr.n_mixers          = cur.read_u32_le(tag, "n_mixers");
        hdr.max_passes        = cur.read_u32_le(tag, "max_passes");
        hdr.num_moe_layers    = cur.read_u32_le(tag, "num_moe_layers");
        hdr.num_experts       = cur.read_u32_le(tag, "num_experts");
        hdr.router_delta_rank = cur.read_u32_le(tag, "router_delta_rank");
        hdr.depth_scale_mode  = cur.read_u32_le(tag, "depth_scale_mode");
        hdr.halt_threshold    = cur.read_f32_le(tag, "halt_threshold");
        hdr.reserved0         = cur.read_u32_le(tag, "reserved0");
        hdr.reserved1         = cur.read_u32_le(tag, "reserved1");
        is_legacy_v4          = false;
        return hdr;
    }

    throw std::runtime_error(std::string(tag) + ": unrecognized magic in " + path);
}

inline void validate_header_bounds(
    const HeaderV2 & hdr,
    bool             is_legacy_v4,
    int64_t          expected_embd,
    int              loop_n_phys,
    uint32_t         expected_experts,
    size_t           snapshot_bytes,
    const char *     tag
) {
    if ((hdr.flags & ~VALID_FLAGS_MASK) != 0u) {
        throw std::runtime_error(std::string(tag) + ": unknown header flags bits set");
    }
    if ((is_legacy_v4 || hdr.version < 4u) && (hdr.flags & V4_FLAGS_MASK) != 0u) {
        throw std::runtime_error(std::string(tag) + ": kloop v4 flags require KLOP version 4");
    }
    if (!is_legacy_v4 && hdr.version == 4u) {
        if (hdr.reserved0 != 0u || hdr.reserved1 != 0u) {
            throw std::runtime_error(std::string(tag) + ": non-zero reserved header fields in KLOP v4");
        }
        if ((snapshot_bytes % sizeof(uint32_t)) != 0u) {
            throw std::runtime_error(std::string(tag) + ": unaligned KLOP v4 adapter size");
        }
    }
    if (hdr.depth_scale_mode > 2u) {
        throw std::runtime_error(std::string(tag) + ": invalid depth_scale_mode (expected 0..2)");
    }
    if (!std::isfinite(hdr.halt_threshold)) {
        throw std::runtime_error(std::string(tag) + ": non-finite halt_threshold");
    }
    if ((int64_t) hdr.hidden_size != expected_embd || expected_embd <= 0) {
        throw std::runtime_error(std::string(tag) + ": hidden_size mismatch");
    }
    if (!(0 < (int) hdr.core_start && (int) hdr.core_start < (int) hdr.core_end && (int) hdr.core_end <= loop_n_phys)) {
        throw std::runtime_error(std::string(tag) + ": invalid core range for model n_layer");
    }
    if (hdr.mixer_rank == 0u || hdr.mixer_rank > 4096u) {
        throw std::runtime_error(std::string(tag) + ": mixer_rank out of bounds (1..4096)");
    }
    if (hdr.n_mixers == 0u || hdr.n_mixers > 4096u) {
        throw std::runtime_error(std::string(tag) + ": n_mixers out of bounds (1..4096)");
    }
    const uint32_t eff_max_passes = std::max(2u, hdr.max_passes);
    if (eff_max_passes > 16u) {
        throw std::runtime_error(std::string(tag) + ": max_passes out of bounds (2..16)");
    }

    const uint64_t D = hdr.hidden_size;
    const uint64_t R = hdr.mixer_rank;
    const uint64_t n_pass_slots = eff_max_passes - 1u;
    const bool has_pass_scales      = !is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_PASS_SCALES) != 0u);
    const bool has_router_bias      = !is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_ROUTER_BIAS) != 0u)
                                      && hdr.num_moe_layers > 0u && hdr.num_experts > 0u;
    const bool has_router_lora      = has_router_bias && ((hdr.flags & FLAG_HAS_ROUTER_LORA) != 0u)
                                      && hdr.router_delta_rank > 0u;
    const bool has_halting_head     = !is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_HALTING_HEAD) != 0u);
    const bool has_sinusoidal_adaln = !is_legacy_v4 && hdr.version >= 4u && ((hdr.flags & FLAG_HAS_SINUSOIDAL_ADALN) != 0u);
    const bool has_adaptive_delta   = !is_legacy_v4 && hdr.version >= 4u && ((hdr.flags & FLAG_HAS_ADAPTIVE_DELTA) != 0u);

    uint64_t required_bytes = is_legacy_v4 ? sizeof(HeaderLegacyV4) : sizeof(HeaderV2);
    const uint64_t d_times_r = io::checked_mul_u64(D, R, tag, "D*R");
    const uint64_t adaln_floats = has_sinusoidal_adaln
        ? io::checked_mul_u64(io::checked_mul_u64(2u, D, tag, "2*D"), ADALN_EMBED_DIM, tag, "adaln_floats")
        : 0u;
    const uint64_t adaptive_delta_floats = has_adaptive_delta
        ? io::checked_add_u64(D, 2u, tag, "adaptive_delta_floats")
        : 0u;
    const uint64_t per_mixer_floats = io::checked_add_u64(
        io::checked_add_u64(
            io::checked_add_u64(
                io::checked_add_u64(
                    io::checked_mul_u64(3u, D, tag, "3*D"),
                    io::checked_mul_u64(3u, d_times_r, tag, "3*D*R"),
                    tag, "mixer floats"),
                has_pass_scales ? n_pass_slots : 0u, tag, "mixer pass_scales"),
            adaln_floats, tag, "mixer adaln"),
        adaptive_delta_floats, tag, "mixer adaptive_delta");
    const uint64_t per_mixer_bytes = io::checked_add_u64(
        sizeof(int32_t) + sizeof(float),
        io::checked_mul_u64(per_mixer_floats, sizeof(float), tag, "per_mixer_bytes"),
        tag, "per_mixer_total");
    if (required_bytes > (uint64_t) snapshot_bytes ||
        per_mixer_bytes > (uint64_t) snapshot_bytes ||
        (uint64_t) hdr.n_mixers > ((uint64_t) snapshot_bytes - required_bytes) / per_mixer_bytes) {
        throw std::runtime_error(std::string(tag) + ": mixer payload exceeds adapter file size");
    }
    required_bytes = io::checked_add_u64(
        required_bytes,
        io::checked_mul_u64(hdr.n_mixers, per_mixer_bytes, tag, "all_mixers_bytes"),
        tag, "required_after_mixers");

    if (has_router_bias) {
        if (hdr.num_moe_layers > (uint32_t) loop_n_phys || hdr.num_experts != expected_experts) {
            throw std::runtime_error(std::string(tag) + ": invalid router delta layer/expert count");
        }
        if (hdr.router_delta_rank > 1024u) {
            throw std::runtime_error(std::string(tag) + ": router_delta_rank out of bounds");
        }
        const uint64_t n_ml = hdr.num_moe_layers;
        const uint64_t n_ex = hdr.num_experts;
        const uint64_t rr   = hdr.router_delta_rank;
        uint64_t r_bytes = io::checked_add_u64(
            io::checked_mul_u64(n_ml, sizeof(int32_t), tag, "moe_layer_ids"),
            io::checked_mul_u64(
                io::checked_mul_u64(io::checked_mul_u64(n_pass_slots, n_ml, tag, "p*ml"), n_ex, tag, "p*ml*ex"),
                sizeof(float), tag, "router_bias_bytes"),
            tag, "r_bytes");
        if (has_router_lora) {
            const uint64_t lora_d = io::checked_mul_u64(
                io::checked_mul_u64(io::checked_mul_u64(n_pass_slots, rr, tag, "p*rr"), D, tag, "p*rr*D"),
                sizeof(float), tag, "lora_down");
            const uint64_t lora_u = io::checked_mul_u64(
                io::checked_mul_u64(
                    io::checked_mul_u64(io::checked_mul_u64(n_pass_slots, n_ml, tag, "p*ml"), n_ex, tag, "p*ml*ex"),
                    rr, tag, "p*ml*ex*rr"),
                sizeof(float), tag, "lora_up");
            r_bytes = io::checked_add_u64(
                r_bytes,
                io::checked_add_u64(lora_d, lora_u, tag, "lora_total"),
                tag, "r_bytes_lora");
        }
        if (r_bytes > (uint64_t) snapshot_bytes - required_bytes) {
            throw std::runtime_error(std::string(tag) + ": router delta payload exceeds adapter file size");
        }
        required_bytes = io::checked_add_u64(required_bytes, r_bytes, tag, "required_after_router");
    }

    if (has_halting_head) {
        const uint64_t h_bytes = io::checked_mul_u64(
            io::checked_add_u64(io::checked_mul_u64(2u, D, tag, "2*D"), 1u, tag, "2*D+1"),
            sizeof(float), tag, "halt_bytes");
        if (h_bytes > (uint64_t) snapshot_bytes - required_bytes) {
            throw std::runtime_error(std::string(tag) + ": halting head payload exceeds adapter file size");
        }
    }
}

inline HeaderV2 read_header_snapshot(
    const std::vector<uint8_t> & snap,
    const std::string &          path,
    const char *                 tag,
    bool &                       is_legacy_v4
) {
    io::SpanCursor cur{ snap.data(), snap.size(), 0u };
    return read_header_cursor(cur, path, tag, is_legacy_v4);
}

inline ParsedAdapter parse_snapshot(
    const std::vector<uint8_t> & snap,
    const std::string &          path,
    int64_t                      expected_embd,
    int                          loop_n_phys,
    uint32_t                     n_layer_dense_lead,
    uint32_t                     expected_experts,
    const char *                 tag
) {
    if (snap.empty()) {
        throw std::runtime_error(std::string(tag) + ": missing validated adapter snapshot for " + path);
    }

    ParsedAdapter out;
    io::SpanCursor cur{ snap.data(), snap.size(), 0u };
    out.hdr = read_header_cursor(cur, path, tag, out.is_legacy_v4);
    validate_header_bounds(out.hdr, out.is_legacy_v4, expected_embd, loop_n_phys, expected_experts, snap.size(), tag);

    const HeaderV2 & hdr = out.hdr;
    const int64_t D = (int64_t) hdr.hidden_size;
    const int64_t R = (int64_t) hdr.mixer_rank;
    const size_t  n_mix = (size_t) hdr.n_mixers;
    out.n_pass_slots = std::max(1, (int) hdr.max_passes - 1);

    out.has_pass_scales      = !out.is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_PASS_SCALES) != 0u);
    out.has_router_bias      = !out.is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_ROUTER_BIAS) != 0u)
                               && hdr.num_moe_layers > 0u && hdr.num_experts > 0u;
    out.has_router_lora      = out.has_router_bias && ((hdr.flags & FLAG_HAS_ROUTER_LORA) != 0u)
                               && hdr.router_delta_rank > 0u;
    out.has_halting_head     = !out.is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_HALTING_HEAD) != 0u);
    out.has_sinusoidal_adaln = !out.is_legacy_v4 && hdr.version >= 4u && ((hdr.flags & FLAG_HAS_SINUSOIDAL_ADALN) != 0u);
    out.has_adaptive_delta   = !out.is_legacy_v4 && hdr.version >= 4u && ((hdr.flags & FLAG_HAS_ADAPTIVE_DELTA) != 0u);
    out.last_loop_kv_alias   = !out.is_legacy_v4 && hdr.version >= 4u && ((hdr.flags & FLAG_LAST_LOOP_KV_ALIAS) != 0u);

    out.mixers.resize(n_mix);
    std::unordered_set<int32_t> seen_mixer_layers;
    for (size_t m = 0; m < n_mix; ++m) {
        auto & b = out.mixers[m];
        b.layer_id = cur.read_i32_le(tag, "mixer layer_id");
        b.tanh_ds  = cur.read_f32_le(tag, "mixer tanh_ds");
        // layer_id == -1 denotes the entry mixer; [0, loop_n_phys) are physical layer mixers.
        if (b.layer_id < -1 || b.layer_id >= loop_n_phys) {
            throw std::runtime_error(std::string(tag) + ": mixer layer_id out of range: " + std::to_string(b.layer_id));
        }
        if (!seen_mixer_layers.insert(b.layer_id).second) {
            throw std::runtime_error(std::string(tag) + ": duplicate mixer layer_id: " + std::to_string(b.layer_id));
        }
        if (!std::isfinite(b.tanh_ds)) {
            throw std::runtime_error(std::string(tag) + ": non-finite mixer tanh_ds");
        }
        cur.read_f32_vec(b.norm_h,    (size_t) D,           tag, "mixer norm_h");
        cur.read_f32_vec(b.norm_s,    (size_t) D,           tag, "mixer norm_s");
        cur.read_f32_vec(b.w_down,    (size_t) (R * 2 * D), tag, "mixer w_down");
        cur.read_f32_vec(b.w_up,      (size_t) (D * R),     tag, "mixer w_up");
        cur.read_f32_vec(b.tanh_gate, (size_t) D,           tag, "mixer tanh_gate");
        io::validate_all_finite(b.norm_h,    tag, "mixer norm_h");
        io::validate_all_finite(b.norm_s,    tag, "mixer norm_s");
        io::validate_all_finite(b.w_down,    tag, "mixer w_down");
        io::validate_all_finite(b.w_up,      tag, "mixer w_up");
        io::validate_all_finite(b.tanh_gate, tag, "mixer tanh_gate");
        if (out.has_pass_scales) {
            cur.read_f32_vec(b.pass_scales, (size_t) out.n_pass_slots, tag, "mixer pass_scales");
            io::validate_all_finite(b.pass_scales, tag, "mixer pass_scales");
        }
        if (out.has_sinusoidal_adaln) {
            const size_t adaln_elems = static_cast<size_t>(
                io::checked_mul_u64((uint64_t) D, ADALN_EMBED_DIM, tag, "adaln_elems"));
            cur.read_f32_vec(b.adaln_gamma, adaln_elems, tag, "mixer adaln_gamma");
            cur.read_f32_vec(b.adaln_beta,  adaln_elems, tag, "mixer adaln_beta");
            io::validate_all_finite(b.adaln_gamma, tag, "mixer adaln_gamma");
            io::validate_all_finite(b.adaln_beta,  tag, "mixer adaln_beta");
        }
        if (out.has_adaptive_delta) {
            cur.read_f32_vec(b.delta_w_beta, (size_t) D, tag, "mixer delta_w_beta");
            b.delta_b_beta     = cur.read_f32_le(tag, "mixer delta_b_beta");
            b.delta_gamma_step = cur.read_f32_le(tag, "mixer delta_gamma_step");
            io::validate_all_finite(b.delta_w_beta, tag, "mixer delta_w_beta");
            if (!std::isfinite(b.delta_b_beta)) {
                throw std::runtime_error(std::string(tag) + ": non-finite mixer delta_b_beta");
            }
            if (!std::isfinite(b.delta_gamma_step)) {
                throw std::runtime_error(std::string(tag) + ": non-finite mixer delta_gamma_step");
            }
        }
    }

    if (out.has_router_bias) {
        const int64_t n_moe_l = (int64_t) hdr.num_moe_layers;
        const int64_t n_exp   = (int64_t) hdr.num_experts;
        const int64_t r_rank  = (int64_t) hdr.router_delta_rank;
        if (n_exp != (int64_t) expected_experts) {
            throw std::runtime_error(std::string(tag) + ": router num_experts mismatch");
        }
        cur.read_i32_vec(out.moe_layer_ids, (size_t) n_moe_l, tag, "moe_layer_ids");
        std::unordered_set<int32_t> seen_moe_layers;
        for (int32_t ml_id : out.moe_layer_ids) {
            if (ml_id < (int32_t) n_layer_dense_lead || ml_id >= loop_n_phys) {
                throw std::runtime_error(std::string(tag) + ": moe_layer_id out of range: " + std::to_string(ml_id));
            }
            if (!seen_moe_layers.insert(ml_id).second) {
                throw std::runtime_error(std::string(tag) + ": duplicate moe_layer_id: " + std::to_string(ml_id));
            }
        }
        cur.read_f32_vec(out.router_bias, (size_t) (out.n_pass_slots * n_moe_l * n_exp), tag, "router_bias");
        io::validate_all_finite(out.router_bias, tag, "router_bias");
        if (out.has_router_lora) {
            cur.read_f32_vec(out.router_lora_down, (size_t) (out.n_pass_slots * r_rank * D), tag, "router_lora_down");
            cur.read_f32_vec(out.router_lora_up,   (size_t) (out.n_pass_slots * n_moe_l * n_exp * r_rank), tag, "router_lora_up");
            io::validate_all_finite(out.router_lora_down, tag, "router_lora_down");
            io::validate_all_finite(out.router_lora_up,   tag, "router_lora_up");
        }
    }

    if (out.has_halting_head) {
        cur.read_f32_vec(out.halt_norm,   (size_t) D, tag, "halt_norm");
        cur.read_f32_vec(out.halt_proj_w, (size_t) D, tag, "halt_proj_w");
        cur.read_f32_vec(out.halt_proj_b, 1u,         tag, "halt_proj_b");
        io::validate_all_finite(out.halt_norm,   tag, "halt_norm");
        io::validate_all_finite(out.halt_proj_w, tag, "halt_proj_w");
        io::validate_all_finite(out.halt_proj_b, tag, "halt_proj_b");
    }

    if (!out.is_legacy_v4 && hdr.version == 4u && cur.remaining() != 0u) {
        throw std::runtime_error(
            std::string(tag) + ": unexpected trailing bytes in KLOP v4 adapter: " +
            std::to_string(cur.remaining()));
    }

    return out;
}

// --- .kloop v4 primitives ---

// Sinusoidal embedding of (progress, budget) where:
//   progress = (pass_idx + 1) / total_passes  in (0, 1]
//   budget   = total_passes / max_passes      in (0, 1]
// Returns embed_dim floats (must be a positive multiple of 4).
// Uses sin/cos at frequencies (k + 1) * pi; cos(pi * x) is strictly injective on (0, 1].
inline std::vector<float> sinusoidal_progress_budget_embedding(
    int          pass_idx,
    int          total_passes,
    int          max_passes,
    size_t       embed_dim = ADALN_EMBED_DIM,
    const char * tag       = "kloop_v4"
) {
    if (total_passes < 1) {
        throw std::runtime_error(std::string(tag) + ": total_passes must be >= 1");
    }
    if (max_passes < total_passes) {
        throw std::runtime_error(std::string(tag) + ": max_passes must be >= total_passes");
    }
    if (pass_idx < 0 || pass_idx >= total_passes) {
        throw std::runtime_error(std::string(tag) + ": pass_idx out of range [0, total_passes)");
    }
    if (embed_dim < 4u || (embed_dim % 4u) != 0u) {
        throw std::runtime_error(std::string(tag) + ": embed_dim must be a positive multiple of 4");
    }

    const double progress = static_cast<double>(pass_idx + 1) / static_cast<double>(total_passes);
    const double budget   = static_cast<double>(total_passes) / static_cast<double>(max_passes);
    const size_t n_freq   = embed_dim / 4u;

    std::vector<float> out(embed_dim, 0.0f);
    for (size_t k = 0u; k < n_freq; ++k) {
        const double freq = static_cast<double>(k + 1u) * KLOOP_PI;
        out[2u * k]               = static_cast<float>(std::sin(freq * progress));
        out[2u * k + 1u]          = static_cast<float>(std::cos(freq * progress));
        out[2u * n_freq + 2u * k] = static_cast<float>(std::sin(freq * budget));
        out[2u * n_freq + 2u * k + 1u] = static_cast<float>(std::cos(freq * budget));
    }
    return out;
}

struct AdaLNModulation {
    std::vector<float> scale; // 1.0f + gamma_proj
    std::vector<float> shift; // beta_proj
};

inline void init_mixer_adaln_zero(
    MixerBlob & mixer,
    size_t      hidden_size,
    size_t      embed_dim = ADALN_EMBED_DIM,
    const char * tag      = "kloop_v4"
) {
    if (hidden_size == 0u || embed_dim == 0u) {
        throw std::runtime_error(std::string(tag) + ": invalid zero dimension for AdaLN init");
    }
    const size_t elems = static_cast<size_t>(
        io::checked_mul_u64(hidden_size, embed_dim, tag, "adaln_init_elems"));
    mixer.adaln_gamma.assign(elems, 0.0f);
    mixer.adaln_beta.assign(elems, 0.0f);
}

// Computes AdaLN modulation (scale = 1 + W_gamma * embed, shift = W_beta * embed).
// Zero-initialized weights yield exact identity (scale = 1, shift = 0) for any embed.
// total_passes == 1 (k=1) also forces exact identity even with non-zero projections.
inline AdaLNModulation compute_adaln_modulation(
    const std::vector<float> & adaln_gamma,
    const std::vector<float> & adaln_beta,
    const std::vector<float> & embed,
    size_t                     hidden_size,
    int                        total_passes,
    const char *               tag = "kloop_v4"
) {
    if (hidden_size == 0u || embed.empty()) {
        throw std::runtime_error(std::string(tag) + ": hidden_size and embed must be non-empty");
    }
    if (total_passes < 1) {
        throw std::runtime_error(std::string(tag) + ": total_passes must be >= 1");
    }
    const size_t embed_dim = embed.size();
    const size_t expected  = static_cast<size_t>(
        io::checked_mul_u64(hidden_size, embed_dim, tag, "adaln_proj_elems"));
    if (adaln_gamma.size() != expected || adaln_beta.size() != expected) {
        throw std::runtime_error(std::string(tag) + ": AdaLN projection size mismatch");
    }
    io::validate_all_finite(embed, tag, "adaln embed");
    io::validate_all_finite(adaln_gamma, tag, "adaln_gamma");
    io::validate_all_finite(adaln_beta, tag, "adaln_beta");

    AdaLNModulation mod;
    mod.scale.assign(hidden_size, 1.0f);
    mod.shift.assign(hidden_size, 0.0f);
    if (total_passes == 1) {
        return mod;
    }

    for (size_t d = 0u; d < hidden_size; ++d) {
        double g = 0.0;
        double b = 0.0;
        const size_t row = d * embed_dim;
        for (size_t j = 0u; j < embed_dim; ++j) {
            const double ej = static_cast<double>(embed[j]);
            g += static_cast<double>(adaln_gamma[row + j]) * ej;
            b += static_cast<double>(adaln_beta[row + j]) * ej;
        }
        const float sc = static_cast<float>(1.0 + g);
        const float sh = static_cast<float>(b);
        if (!std::isfinite(sc) || !std::isfinite(sh)) {
            throw std::runtime_error(std::string(tag) + ": non-finite AdaLN modulation output");
        }
        mod.scale[d] = sc;
        mod.shift[d] = sh;
    }
    return mod;
}

inline std::vector<float> apply_adaln_modulation(
    const std::vector<float> & x,
    const AdaLNModulation &    mod,
    const char *               tag = "kloop_v4"
) {
    if (x.size() != mod.scale.size() || x.size() != mod.shift.size()) {
        throw std::runtime_error(std::string(tag) + ": AdaLN input/modulation size mismatch");
    }
    io::validate_all_finite(x, tag, "adaln x");
    io::validate_all_finite(mod.scale, tag, "adaln scale");
    io::validate_all_finite(mod.shift, tag, "adaln shift");

    std::vector<float> out(x.size(), 0.0f);
    for (size_t d = 0u; d < x.size(); ++d) {
        const float v = x[d] * mod.scale[d] + mod.shift[d];
        if (!std::isfinite(v)) {
            throw std::runtime_error(std::string(tag) + ": non-finite AdaLN output");
        }
        out[d] = v;
    }
    return out;
}

inline double stable_sigmoid(double x) {
    if (x >= 0.0) {
        const double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    const double z = std::exp(x);
    return z / (1.0 + z);
}

inline double stable_softplus(double x) {
    if (x > 0.0) {
        return x + std::log1p(std::exp(-x));
    }
    return std::log1p(std::exp(x));
}

// beta_i = sigmoid(W_beta * s_tilde_i + b_beta) * softplus(gamma_step)
// At W_beta=0, b_beta=0, gamma_step=0: beta_i = 0.5 * ln(2) ~= 0.346574.
inline float compute_adaptive_delta_beta(
    const std::vector<float> & w_beta,
    const std::vector<float> & s_tilde,
    float                      b_beta,
    float                      gamma_step,
    const char *               tag = "kloop_v4"
) {
    if (w_beta.empty() || w_beta.size() != s_tilde.size()) {
        throw std::runtime_error(std::string(tag) + ": adaptive delta vector size mismatch");
    }
    if (!std::isfinite(b_beta) || !std::isfinite(gamma_step)) {
        throw std::runtime_error(std::string(tag) + ": non-finite adaptive delta scalar");
    }
    io::validate_all_finite(w_beta, tag, "adaptive delta w_beta");
    io::validate_all_finite(s_tilde, tag, "adaptive delta s_tilde");

    double dot = 0.0;
    for (size_t d = 0u; d < w_beta.size(); ++d) {
        dot += static_cast<double>(w_beta[d]) * static_cast<double>(s_tilde[d]);
    }
    const double beta = stable_sigmoid(dot + static_cast<double>(b_beta)) *
                        stable_softplus(static_cast<double>(gamma_step));
    const float out = static_cast<float>(beta);
    if (!std::isfinite(out)) {
        throw std::runtime_error(std::string(tag) + ": non-finite adaptive delta beta");
    }
    return out;
}

// s_i = s_{i-1} + (pi_i + g_exit(c_i)) * beta_i * (r_i - s_{i-1})
// where pi_1 = 1 (pass_idx == 0) and pi_{i>1} = 0 (pass_idx >= 1).
inline std::vector<float> apply_adaptive_delta_step(
    const std::vector<float> & s_prev,
    const std::vector<float> & r_curr,
    int                        pass_idx,
    float                      beta_i,
    float                      g_exit,
    const char *               tag = "kloop_v4"
) {
    if (s_prev.empty() || s_prev.size() != r_curr.size()) {
        throw std::runtime_error(std::string(tag) + ": adaptive delta state size mismatch");
    }
    if (pass_idx < 0) {
        throw std::runtime_error(std::string(tag) + ": negative pass_idx in adaptive delta step");
    }
    if (!std::isfinite(beta_i) || !std::isfinite(g_exit)) {
        throw std::runtime_error(std::string(tag) + ": non-finite adaptive delta gate scalar");
    }
    io::validate_all_finite(s_prev, tag, "adaptive delta s_prev");
    io::validate_all_finite(r_curr, tag, "adaptive delta r_curr");

    const double pi_i = (pass_idx == 0) ? 1.0 : 0.0;
    const double gate = (pi_i + static_cast<double>(g_exit)) * static_cast<double>(beta_i);
    std::vector<float> out(s_prev.size(), 0.0f);
    for (size_t d = 0u; d < s_prev.size(); ++d) {
        const double sp = static_cast<double>(s_prev[d]);
        const double rc = static_cast<double>(r_curr[d]);
        const float v = static_cast<float>(sp + gate * (rc - sp));
        if (!std::isfinite(v)) {
            throw std::runtime_error(std::string(tag) + ": non-finite adaptive delta state output");
        }
        out[d] = v;
    }
    return out;
}

// Maps a physical (layer_id, pass_idx) KV cache write to a cache slot index.
// When last_loop_kv == true: all recurrent passes alias onto layer_id (1.0x KV footprint).
// When last_loop_kv == false:
//   - if n_phys_layers > 0: pass_idx * n_phys_layers + layer_id (virtual layer layout)
//   - if n_phys_layers == 0: layer_id * total_passes + pass_idx (bijective T x per-layer layout)
inline int cache_layer_for_pass(
    int  layer_id,
    int  pass_idx,
    int  total_passes,
    bool last_loop_kv,
    int  n_phys_layers = 0
) {
    if (layer_id < 0) {
        throw std::runtime_error("kloop_v4: negative layer_id in cache_layer_for_pass");
    }
    if (total_passes < 1) {
        throw std::runtime_error("kloop_v4: total_passes must be >= 1 in cache_layer_for_pass");
    }
    if (pass_idx < 0 || pass_idx >= total_passes) {
        throw std::runtime_error("kloop_v4: pass_idx out of range in cache_layer_for_pass");
    }
    if (n_phys_layers < 0) {
        throw std::runtime_error("kloop_v4: negative n_phys_layers in cache_layer_for_pass");
    }
    if (n_phys_layers > 0 && layer_id >= n_phys_layers) {
        throw std::runtime_error("kloop_v4: layer_id out of range for n_phys_layers");
    }
    if (last_loop_kv) {
        return layer_id;
    }
    const int64_t slot = (n_phys_layers > 0)
        ? static_cast<int64_t>(pass_idx) * static_cast<int64_t>(n_phys_layers) + static_cast<int64_t>(layer_id)
        : static_cast<int64_t>(layer_id) * static_cast<int64_t>(total_passes) + static_cast<int64_t>(pass_idx);
    if (slot < 0 || slot > std::numeric_limits<int>::max()) {
        throw std::runtime_error("kloop_v4: cache slot index overflow");
    }
    return static_cast<int>(slot);
}

} // namespace kloop_v2
} // namespace kyanite
