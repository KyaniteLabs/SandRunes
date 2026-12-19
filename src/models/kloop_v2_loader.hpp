#pragma once

// Canonical shared loader & validator for SandRunes .kloop v1/v2 and legacy KLOOP4 adapters.
// Used by both lfm2moe.cpp and minicpm5-moe.cpp to eliminate duplicate parsing logic,
// endian/bounds drift, premature snapshot clearing, and unguarded env parsing.

#include "sandrune_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace kyanite {
namespace kloop_v2 {

enum KloopV2Flag : uint32_t {
    FLAG_DELTA_RMS_MATCH  = 1u << 0,
    FLAG_HAS_PASS_SCALES  = 1u << 1,
    FLAG_HAS_ROUTER_BIAS  = 1u << 2,
    FLAG_HAS_ROUTER_LORA  = 1u << 3,
    FLAG_HAS_HALTING_HEAD = 1u << 4,
};

static constexpr uint32_t VALID_FLAGS_MASK =
    FLAG_DELTA_RMS_MATCH |
    FLAG_HAS_PASS_SCALES |
    FLAG_HAS_ROUTER_BIAS |
    FLAG_HAS_ROUTER_LORA |
    FLAG_HAS_HALTING_HEAD;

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

// Canonical 64-byte KLOP v1/v2 header: exact bit-for-bit match with
// v5/convert_loop_to_kloop_v2.py HEADER_FMT = "<4sIIIIIIIIIIIIfII"
struct HeaderV2 {
    char     magic[4];          // "KLOP"
    uint32_t version;           // 1 or 2 (or 4 when normalized from legacy KLOOP4)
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
};

struct ParsedAdapter {
    HeaderV2             hdr{};
    bool                 is_legacy_v4     = false;
    bool                 has_pass_scales  = false;
    bool                 has_router_bias  = false;
    bool                 has_router_lora  = false;
    bool                 has_halting_head = false;
    int                  n_pass_slots     = 1;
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
        if (hdr.version != 1u && hdr.version != 2u) {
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
    const bool has_pass_scales  = !is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_PASS_SCALES) != 0u);
    const bool has_router_bias  = !is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_ROUTER_BIAS) != 0u)
                                  && hdr.num_moe_layers > 0u && hdr.num_experts > 0u;
    const bool has_router_lora  = has_router_bias && ((hdr.flags & FLAG_HAS_ROUTER_LORA) != 0u)
                                  && hdr.router_delta_rank > 0u;
    const bool has_halting_head = !is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_HALTING_HEAD) != 0u);

    uint64_t required_bytes = is_legacy_v4 ? sizeof(HeaderLegacyV4) : sizeof(HeaderV2);
    const uint64_t d_times_r = io::checked_mul_u64(D, R, tag, "D*R");
    const uint64_t per_mixer_floats = io::checked_add_u64(
        io::checked_add_u64(
            io::checked_mul_u64(3u, D, tag, "3*D"),
            io::checked_mul_u64(3u, d_times_r, tag, "3*D*R"),
            tag, "mixer floats"),
        has_pass_scales ? n_pass_slots : 0u, tag, "mixer pass_scales");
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

    out.has_pass_scales  = !out.is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_PASS_SCALES) != 0u);
    out.has_router_bias  = !out.is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_ROUTER_BIAS) != 0u)
                           && hdr.num_moe_layers > 0u && hdr.num_experts > 0u;
    out.has_router_lora  = out.has_router_bias && ((hdr.flags & FLAG_HAS_ROUTER_LORA) != 0u)
                           && hdr.router_delta_rank > 0u;
    out.has_halting_head = !out.is_legacy_v4 && hdr.version >= 2u && ((hdr.flags & FLAG_HAS_HALTING_HEAD) != 0u);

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

    return out;
}

} // namespace kloop_v2
} // namespace kyanite
