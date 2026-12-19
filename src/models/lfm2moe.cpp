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
#include "kloop_v2_loader.hpp"
#include "sandrune_io.hpp"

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
        kyanite::kloop_v2::resolve_halt_env(
            std::getenv("LFM2_LOOP_EARLY_EXIT"),
            std::getenv("LFM2_LOOP_HALT_THRESH"),
            "LFM2_LOOP_EARLY_EXIT",
            "LFM2_LOOP_HALT_THRESH",
            halt_requested,
            halt_thresh_env);

        if (passes >= 2) {
            loop_v2_snapshot = kyanite::minicpm5_kloop_v3::read_file_snapshot(env_adapter);
            bool is_legacy_v4 = false;
            const auto hdr = kyanite::kloop_v2::read_header_snapshot(
                loop_v2_snapshot, env_adapter, "LFM2_LOOP_ADAPTER", is_legacy_v4);
            kyanite::kloop_v2::validate_header_bounds(
                hdr, is_legacy_v4, (int64_t) hparams.n_embd, loop_n_phys,
                hparams.n_expert, loop_v2_snapshot.size(), "LFM2_LOOP_ADAPTER");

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

        // Release validated snapshot via RAII on all exits (success or throw) after section 3 parsing.
        struct ScopedSnapshotClear {
            std::vector<uint8_t> & buf;
            ~ScopedSnapshotClear() {
                buf.clear();
                buf.shrink_to_fit();
            }
        } snapshot_guard{ loop_v2_snapshot };

        // Load .kloop (legacy KLOOP4 v4 or KLOP v1/v2) tensors strictly from the validated single-open snapshot
        const auto parsed = kyanite::kloop_v2::parse_snapshot(
            loop_v2_snapshot, loop_adapter_path, (int64_t) hparams.n_embd, loop_n_phys,
            hparams.n_layer_dense_lead, hparams.n_expert, "LFM2_LOOP_ADAPTER");
        const auto & hdr              = parsed.hdr;
        const int64_t D               = (int64_t) hdr.hidden_size;
        const int64_t R               = (int64_t) hdr.mixer_rank;
        const size_t  n_mix           = parsed.mixers.size();
        const int     n_pass_slots    = parsed.n_pass_slots;
        const bool    has_pass_scales = parsed.has_pass_scales;
        const bool    has_router_bias = parsed.has_router_bias;
        const bool    has_router_lora = parsed.has_router_lora;
        const bool    has_halting_head = parsed.has_halting_head;
        const auto &  blobs           = parsed.mixers;
        const auto &  raw_moe_layer_ids    = parsed.moe_layer_ids;
        const auto &  raw_router_bias      = parsed.router_bias;
        const auto &  raw_router_lora_down = parsed.router_lora_down;
        const auto &  raw_router_lora_up   = parsed.router_lora_up;
        const auto &  raw_halt_norm        = parsed.halt_norm;
        const auto &  raw_halt_proj_w      = parsed.halt_proj_w;
        const auto &  raw_halt_proj_b      = parsed.halt_proj_b;
        const int64_t n_moe_l         = (int64_t) hdr.num_moe_layers;
        const int64_t n_exp           = (int64_t) hdr.num_experts;
        const int64_t r_rank          = (int64_t) hdr.router_delta_rank;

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

