#pragma once

// ============================================================================
// SandRunes .kloop v3 (KLOP v3 + PSP3) Binary Parser, Validator & Slot Compiler
// ============================================================================
// Pure C++17 standalone module (zero GGML/llama header dependencies).
// Implements Astra 6.3's byte-exact wire contract, fail-closed validation for
// all 5 sparse-loop modes, whole-file SHA-256 verification, and immutable
// visit / virtual KV-slot table compilation.
// ============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kyanite {
namespace minicpm5_kloop_v3 {

static constexpr uint32_t KLOOP_V3_VERSION         = 3u;
static constexpr uint32_t KLOOP_V3_HEADER_BYTES    = 192u;
static constexpr uint32_t KLOOP_V3_PLAN_HDR_BYTES  = 32u;
static constexpr uint32_t KLOOP_V3_MAX_LAYERS      = 512u;
static constexpr uint32_t KLOOP_V3_MAX_EXPERTS     = 1024u;
static constexpr uint32_t KLOOP_V3_MAX_PASSES      = 16u;
static constexpr uint32_t KLOOP_V3_MIN_PASSES      = 2u;
static constexpr uint32_t KLOOP_V3_MIN_PROBE_CAP   = 2u;
static constexpr uint32_t KLOOP_V3_MAX_PROBE_CAP   = 512u;
static constexpr uint64_t KLOOP_V3_MAX_FILE_BYTES  = 512ull * 1024ull * 1024ull;
static constexpr uint32_t KLOOP_V3_SHA256_OFFSET   = 128u;
static constexpr uint32_t KLOOP_V3_SRC_SHA_OFFSET  = 160u;

static constexpr uint32_t KLOOP_V3_FLAG_DELTA_RMS_MATCH  = 1u << 0;
static constexpr uint32_t KLOOP_V3_FLAG_HAS_PASS_SCALES  = 1u << 1;
static constexpr uint32_t KLOOP_V3_FLAG_HAS_ROUTER_BIAS  = 1u << 2;
static constexpr uint32_t KLOOP_V3_FLAG_HAS_ROUTER_LORA  = 1u << 3;
static constexpr uint32_t KLOOP_V3_FLAG_HAS_HALTING_HEAD = 1u << 4;
static constexpr uint32_t KLOOP_V3_FLAG_HAS_PASS_SPEC    = 1u << 5;
static constexpr uint32_t KLOOP_V3_FLAG_HAS_SKIP_BRIDGE  = 1u << 6;
static constexpr uint32_t KLOOP_V3_VALID_FLAGS_MASK      = 0x7Fu;
static constexpr uint32_t KLOOP_V3_REQUIRED_FLAGS_MASK   =
    KLOOP_V3_FLAG_HAS_PASS_SCALES | KLOOP_V3_FLAG_HAS_PASS_SPEC;

enum class KloopFormat : uint8_t {
    UNKNOWN    = 0,
    LEGACY_V4  = 1, // "KLOOP4\0\0"
    KLOP_V1    = 2, // "KLOP" + LE u32 1
    KLOP_V2    = 3, // "KLOP" + LE u32 2
    KLOP_V3    = 4, // "KLOP" + LE u32 3
    KLOP_OTHER = 5, // "KLOP" + other version
    KLOP_V4    = 6, // "KLOP" + LE u32 4 (handled by kloop_v2_loader.hpp)
};

enum class MixerDecayMode : uint32_t {
    NONE             = 0,
    INV_SQRT_PASS    = 1,
    INV_SQRT_T_MINUS = 2,
};

enum class ScoringMode : uint32_t {
    FIXED          = 0,
    ENTROPY_MARGIN = 1,
    HALT_HEAD      = 2,
};

enum class LoopPlanMode : uint32_t {
    EXPERT_ISO_COVERAGE       = 1,
    EXPERT_PARTITIONED        = 2,
    LAYER_ISO_COVERAGE        = 3,
    INTERLEAVED_COMPLEMENTARY = 4,
    WAVEFRONT_OVERLAP         = 5,
};

enum class RepulsionPolicy : uint32_t {
    NONE        = 0,
    HARD        = 1,
    LEGACY_SOFT = 2,
};

enum class PassEntryMode : uint32_t {
    PREAMBLE             = 0,
    ENTRY_MIXER          = 1,
    PREVIOUS_PASS_BRIDGE = 2,
    DEPTH_MATCHED        = 3,
};

enum class PassSpecKind : uint8_t {
    AUTO  = 0,
    FIXED = 1,
    TIER  = 2,
};

struct PassSpecSelection {
    PassSpecKind kind       = PassSpecKind::FIXED;
    uint32_t     plan_index = 0;
};

struct EnvOverrides {
    bool    has_layer_k_schedule = false;
    bool    has_loop_passes      = false;
    bool    has_repulsion_beta   = false;
    bool    has_loop_cd_omega    = false;
    bool    has_router_deltas    = false;
    bool    has_early_exit       = false;
    bool    has_halt_thresh      = false;
    int32_t tls_passes_override  = 0;
};

struct TensorSpan {
    uint64_t byte_offset = 0;
    uint64_t byte_length = 0;
    uint64_t n_elements  = 0;
};

struct KloopV3Header {
    uint32_t version        = 0;
    uint32_t flags          = 0;
    uint32_t D              = 0; // hidden_size
    uint32_t A              = 0; // core_start
    uint32_t Z              = 0; // core_end
    uint32_t R              = 0; // mixer_rank
    uint32_t M              = 0; // mixer_count
    uint32_t P              = 0; // trained pass capacity
    uint32_t L              = 0; // router layer count
    uint32_t E              = 0; // routed expert count
    uint32_t r              = 0; // router LoRA rank
    uint32_t decay          = 0; // MixerDecayMode
    float    halt_threshold = 0.5f;
    uint32_t header_size    = 0;
    uint64_t file_length    = 0;
    uint32_t N              = 0; // physical layer count
    uint32_t B              = 0; // baseline k
    uint32_t Q              = 0; // plan count
    uint32_t scoring        = 0; // ScoringMode
    uint32_t probe_cap      = 0;
    float    easy_threshold = 0.0f;
    float    hard_threshold = 0.0f;
    uint32_t pass_stride    = 0;
    uint64_t weight_offset  = 0;

    std::array<uint8_t, 32> file_sha256{};      // stored at offset 128 (computed with 128..159 zeroed)
    std::array<uint8_t, 32> full_file_sha256{}; // SHA-256 of final file bytes (after insertion)
    std::array<uint8_t, 32> source_sha256{};    // stored at offset 160

    uint32_t core_count() const { return Z - A; }
    uint32_t pass_slots() const { return P - 1u; }
    bool has_delta_rms_match() const { return (flags & KLOOP_V3_FLAG_DELTA_RMS_MATCH) != 0u; }
    bool has_pass_scales() const     { return (flags & KLOOP_V3_FLAG_HAS_PASS_SCALES) != 0u; }
    bool has_router_bias() const     { return (flags & KLOOP_V3_FLAG_HAS_ROUTER_BIAS) != 0u; }
    bool has_router_lora() const     { return (flags & KLOOP_V3_FLAG_HAS_ROUTER_LORA) != 0u; }
    bool has_halting_head() const    { return (flags & KLOOP_V3_FLAG_HAS_HALTING_HEAD) != 0u; }
    bool has_pass_spec() const       { return (flags & KLOOP_V3_FLAG_HAS_PASS_SPEC) != 0u; }
    bool has_skip_bridge() const     { return (flags & KLOOP_V3_FLAG_HAS_SKIP_BRIDGE) != 0u; }
};

struct KloopV3Visit {
    uint32_t physical = 0; // physical layer index l in [A, Z)
    uint32_t slot     = 0; // logical KV slot index in [0, logical_count)
    uint16_t k        = 0; // expert budget for this visit
    bool     first    = false;
    bool     last     = false;
};

struct KloopV3Pass {
    uint32_t                  pass_index = 0;
    PassEntryMode             entry      = PassEntryMode::PREAMBLE;
    std::vector<uint32_t>     mask_words; // W = ceil(C / 32)
    std::vector<uint16_t>     budgets;    // C entries indexed by core offset j = l - A
    std::vector<KloopV3Visit> visits;     // ascending mask order
};

struct KloopV3Plan {
    uint32_t        plan_index = 0;
    uint32_t        T          = 0;
    uint32_t        n_phys     = 0; // stored physical layer stride (N)
    LoopPlanMode    mode       = LoopPlanMode::EXPERT_ISO_COVERAGE;
    RepulsionPolicy policy     = RepulsionPolicy::HARD;
    float           beta       = 0.0f;

    std::vector<KloopV3Pass>           passes;          // [T]
    std::vector<std::vector<uint32_t>> active_passes;   // [N], pass indices for each physical layer
    std::vector<int32_t>               pass_layer_slot; // [T * N], -1 if inactive
    std::vector<uint32_t>              active_slots;    // sorted ascending unique active slot IDs
    std::vector<uint8_t>               active_slot_mask; // [logical_count], 1 if active
    uint32_t                           total_core_visits = 0;

    int32_t slot_for(uint32_t pass_idx, uint32_t phys_layer) const {
        if (n_phys == 0u || pass_idx >= T || phys_layer >= n_phys) {
            return -1;
        }
        const size_t idx = static_cast<size_t>(pass_idx) * static_cast<size_t>(n_phys) +
                           static_cast<size_t>(phys_layer);
        if (idx >= pass_layer_slot.size()) {
            return -1;
        }
        return pass_layer_slot[idx];
    }

    int32_t slot_for(uint32_t pass_idx, uint32_t phys_layer, uint32_t expected_n_phys) const {
        if (expected_n_phys != n_phys) {
            return -1;
        }
        return slot_for(pass_idx, phys_layer);
    }
};

struct KloopV3MixerDesc {
    int32_t            layer_id         = -2; // -1 for entry, [A, Z) for layer mixers
    float              tanh_delta_scale = 0.0f;
    TensorSpan         norm_h;      // [D]
    TensorSpan         norm_s;      // [D]
    TensorSpan         w_down;      // PyTorch [R, 2D] -> GGML ne=[2D, R]
    TensorSpan         w_up;        // PyTorch [D, R]  -> GGML ne=[R, D]
    TensorSpan         tanh_gate;   // [D]
    std::vector<float> pass_scales; // [S], domain [0, 2]
};

struct KloopV3RouterDesc {
    bool                 present = false;
    bool                 has_lora = false;
    std::vector<int32_t> moe_layer_ids; // [L], strictly increasing in [A, Z)
    TensorSpan           bias;          // [S, L, E]
    TensorSpan           lora_down;     // [S, r, D] (empty if !has_lora)
    TensorSpan           lora_up;       // [S, L, E, r] (empty if !has_lora)
};

struct KloopV3HaltingHeadDesc {
    bool       present = false;
    TensorSpan norm_weight; // [D]
    TensorSpan proj_weight; // PyTorch [1, D] -> GGML ne=[D, 1]
    TensorSpan proj_bias;   // [1]
};

struct KloopV3SkipBridgeDesc {
    bool               present = false;
    TensorSpan         pass_res_logits;          // [P]
    TensorSpan         skip_norm_weights;        // [P, D]
    TensorSpan         skip_norm_logits;         // [P]
    TensorSpan         pass_entry_blend_logits;  // [S]
    TensorSpan         pass_bridge_norm_weights; // [S, D]

    // Precomputed sigmoid-derived scalars (factor of 2 only on pass_res_scale)
    std::vector<float> pass_res_scale;   // [P] = 2 * sigmoid(pass_res_logits)
    std::vector<float> skip_norm_gate;   // [P] = sigmoid(skip_norm_logits)
    std::vector<float> pass_entry_blend; // [S] = sigmoid(pass_entry_blend_logits)
};

struct KloopV3Bundle {
    KloopV3Header            header;
    std::vector<KloopV3Plan> plans; // [Q]

    // Compiled virtual KV slot layout (Section 3)
    uint32_t              logical_count = 0; // N + sum_{i in [A,Z)} (capacity(i) - 1)
    std::vector<uint32_t> capacity;          // [N], max_q a_q(l) (1 for preamble/coda)
    std::vector<uint32_t> virtual_base;      // [N], base virtual slot for core layer l
    std::vector<uint32_t> slot_to_physical;  // [logical_count] -> physical layer index
    std::vector<uint32_t> slot_max_k;        // [logical_count] -> max k across all plans (B for outer)

    // Validated tensor stream descriptors
    std::vector<KloopV3MixerDesc> mixers; // [M], mixers[0].layer_id == -1
    KloopV3RouterDesc             router;
    KloopV3HaltingHeadDesc        halting_head;
    KloopV3SkipBridgeDesc         skip_bridge;

    uint32_t max_plan_passes() const {
        uint32_t m = 0;
        for (const auto & plan : plans) {
            if (plan.T > m) {
                m = plan.T;
            }
        }
        return m;
    }
};

struct ModelCompatibility {
    uint32_t n_layer              = 0;
    uint32_t n_embd               = 0;
    uint32_t n_expert             = 0;
    uint32_t n_expert_used        = 0;
    uint32_t n_layer_dense_lead   = 0;
    uint32_t n_expert_groups      = 0;
    bool     is_sigmoid_gating    = true;
    bool     expert_weights_norm  = true;
    float    expert_weights_scale = 1.0f;
    bool     is_full_gqa          = true;
};

// Standalone FIPS 180-4 SHA-256 helpers
std::array<uint8_t, 32> sha256_bytes(const uint8_t * data, size_t len);
std::array<uint8_t, 32> sha256_kloop_v3_zeroed_digest(const uint8_t * data, size_t len);
std::string             sha256_hex(const std::array<uint8_t, 32> & digest);

// Format detection (peeks first 8 bytes; never misroutes v3 to v1/v2 or KLOOP4)
KloopFormat detect_kloop_format(const uint8_t * data, size_t len, uint32_t * out_version = nullptr);
KloopFormat detect_kloop_format_file(const std::string & path, uint32_t * out_version = nullptr);

// Fail-closed adapter header probe used before any legacy pass-count branching:
// rejects unreadable files, < 8 B truncations, unrecognized magics, and unsupported versions.
KloopFormat probe_kloop_adapter_header(const uint8_t * data, size_t len, const std::string & source_desc);
KloopFormat probe_kloop_adapter_file(const std::string & path);

// Single private snapshot reader bounded to KLOOP_V3_MAX_FILE_BYTES (512 MiB)
std::vector<uint8_t> read_file_snapshot(const std::string & path);

// Full fail-closed parser, validator, and virtual KV-slot compiler
KloopV3Bundle parse_kloop_v3(const uint8_t * data, size_t len);
KloopV3Bundle parse_kloop_v3(const std::vector<uint8_t> & snapshot);

// Decode a validated F32 tensor span from the private snapshot (little-endian safe)
void decode_f32_span(const uint8_t * data, size_t len, const TensorSpan & span, std::vector<float> & out);

// Validate bundle compatibility against physical GGUF hyperparameters
void validate_against_model(const KloopV3Bundle & bundle, const ModelCompatibility & model);

// Validate MINICPM5_LOOP_PASS_SPEC and reject conflicting legacy env / TLS / KV overrides
PassSpecSelection parse_pass_spec(const char * raw_spec, uint32_t num_plans, uint32_t scoring);
void              reject_conflicting_v3_env(const EnvOverrides & env);
void              reject_conflicting_v3_kv_overrides(const std::vector<std::string> & override_keys);

// Pre-selection admission guard invoked in llama_model_create() BEFORE model-class selection:
// rejects general.architecture KV overrides when MINICPM5_LOOP_ADAPTER (or a v3 LFM2 alias)
// is configured, rejects .kloop v3 adapters on non-MiniCPM5 architectures, and rejects
// MINICPM5_LOOP_PASS_SPEC on non-MiniCPM5 architectures.
void guard_pre_arch_selection(
    const char *                     env_minicpm5_adapter,
    const char *                     env_lfm2_adapter,
    const char *                     env_pass_spec,
    const std::string &              resolved_arch_name,
    const std::vector<std::string> & override_keys);

} // namespace minicpm5_kloop_v3
} // namespace kyanite
