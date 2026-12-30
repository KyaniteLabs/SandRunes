#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-context.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"

#include <cstdio>
#include <filesystem>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        GGML_ASSERT(cells.seq_n_cells_union({ 0, 1 }, -1) == 5);
        GGML_ASSERT(cells.seq_n_cells_union({ 0, 1 }, 11) == 3);
        GGML_ASSERT(cells.seq_n_cells_union({ 0, 1 }, 12) == 2);
        GGML_ASSERT(cells.seq_n_cells_union({ 2 }, -1)    == 0);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    // ROLM loop KV reuse: an explicit per-mask STANDARD window with attention sinks must be position-exact on a
    // non-SWA cache: scattered cells, the base mask untouched, short sequences equal to full attention, and
    // multi-token ubatches that copy the previous mask row for cells outside the window bookkeeping (the sinks)
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size   = 64;
        const uint32_t n_window  = 4;
        const uint32_t n_sink    = 2;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        struct Batch {
            std::vector<llama_token>    token;
            std::vector<llama_pos>      pos;
            std::vector<int32_t>        n_seq_id;
            std::vector<llama_seq_id *> seq_id;
            llama_seq_id                seq_ids[1] = { 0 };
            llama_ubatch                ub = {};

            Batch(std::vector<llama_pos> positions) : token(positions.size(), 1), pos(std::move(positions)),
                    n_seq_id(this->pos.size(), 1), seq_id(this->pos.size(), seq_ids) {
                ub.n_tokens     = (uint32_t) this->pos.size();
                ub.n_seq_tokens = ub.n_tokens;
                ub.n_seqs       = 1;
                ub.n_seqs_unq   = 1;
                ub.n_pos        = 1;
                ub.token        = token.data();
                ub.pos          = pos.data();
                ub.n_seq_id     = n_seq_id.data();
                ub.seq_id       = seq_id.data();
                ub.seq_id_unq   = seq_ids;
            }
        };

        // fill the cache with the ubatch (no attention), returning the first cell it took
        auto fill = [&](Batch & batch) {
            const auto sinfo = kv.find_slot(batch.ub, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, batch.ub);
            return sinfo.head();
        };

        std::vector<llama_pos> first(20);
        std::iota(first.begin(), first.end(), 0);
        Batch prefill(first);
        GGML_ASSERT(fill(prefill) == 0);

        // free positions [10, 15) and reuse their cells for [20, 25): cell index != position
        GGML_ASSERT(kv.seq_rm(0, 10, 15));
        std::vector<llama_pos> scattered(5);
        std::iota(scattered.begin(), scattered.end(), 20);
        Batch reuse(scattered);
        GGML_ASSERT(fill(reuse) == 10);

        // positions [25, 45) land in cells [20, 40)
        std::vector<llama_pos> tail(20);
        std::iota(tail.begin(), tail.end(), 25);
        Batch next(tail);
        GGML_ASSERT(fill(next) == 20);

        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        GGML_ASSERT(cpu != nullptr);

        // apply the ubatch through a cache context like a decode graph would, then build the base mask plus two
        // explicit window masks and verify every column; cells [20, static_end) hold positions [25, static_end + 5)
        auto check_masks = [&](Batch & batch, uint32_t static_end, uint32_t expected_head) {
            const uint32_t n_tokens = batch.ub.n_tokens;
            const auto sinfo = kv.find_slot(batch.ub, false);
            GGML_ASSERT(!sinfo.empty() && sinfo.head() == expected_head && sinfo.idxs[0].size() == n_tokens);

            llama_kv_cache_context mctx(&kv, { sinfo }, { batch.ub });
            GGML_ASSERT(mctx.apply());
            const uint32_t n_kv = mctx.get_n_kv();
            GGML_ASSERT(n_kv == kv_size);

            // position stored in a cell after the ubatch is applied, -1 when the cell is empty
            auto position_of = [&](uint32_t cell) -> llama_pos {
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    if (sinfo.idxs[0][i] == cell) {
                        return batch.pos[i];
                    }
                }
                if (cell < 10) {
                    return llama_pos(cell);          // positions [0, 10)
                }
                if (cell < 15) {
                    return llama_pos(cell + 10);     // reused cells: positions [20, 25)
                }
                if (cell < 20) {
                    return llama_pos(cell);          // positions [15, 20)
                }
                if (cell < static_end) {
                    return llama_pos(cell + 5);      // positions [25, static_end + 5)
                }
                return -1;
            };

            for (const ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
                ggml_context_ptr gctx(ggml_init({ 16 + 3*(ggml_tensor_overhead() + GGML_MAX_NAME), nullptr, true }));
                llm_attn_mask base;
                base.n_kv = n_kv;
                base.raw = ggml_new_tensor_4d(gctx.get(), type, n_kv, n_tokens, 1, 1);
                ggml_set_input(base.raw);

                llm_attn_mask win = base;
                win.n_swa = n_window;
                win.swa_explicit = true;
                win.n_sink = n_sink;
                win.raw = ggml_new_tensor_4d(gctx.get(), type, n_kv, n_tokens, 1, 1);
                ggml_set_input(win.raw);

                // a window that covers the whole cache must reproduce the base mask exactly
                llm_attn_mask wide = base;
                wide.n_swa = kv_size;
                wide.swa_explicit = true;
                wide.raw = ggml_new_tensor_4d(gctx.get(), type, n_kv, n_tokens, 1, 1);
                ggml_set_input(wide.raw);

                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(gctx.get(), cpu));
                GGML_ASSERT(buf && ggml_backend_buffer_is_host(buf.get()));

                mctx.set_input_attn_mask(base, &batch.ub, true);
                mctx.set_input_attn_mask(win, &batch.ub, true);
                mctx.set_input_attn_mask(wide, &batch.ub, true);

                auto kept = [&](const llm_attn_mask & m, uint32_t row, uint32_t cell) {
                    const size_t i = size_t(row) * n_kv + cell;
                    if (type == GGML_TYPE_F16) {
                        return std::isfinite(ggml_fp16_to_fp32(((const ggml_fp16_t *) m.raw->data)[i]));
                    }
                    return std::isfinite(((const float *) m.raw->data)[i]);
                };

                for (uint32_t row = 0; row < n_tokens; ++row) {
                    const llama_pos p1 = batch.pos[row];
                    uint32_t n_finite = 0;
                    for (uint32_t cell = 0; cell < n_kv; ++cell) {
                        const llama_pos p0 = position_of(cell);
                        const bool visible = p0 >= 0 && p0 <= p1;

                        // the base mask is untouched: same sequence, no future positions, no empty cells
                        GGML_ASSERT(kept(base, row, cell) == visible);

                        // explicit window: sinks [0, n_sink) plus the n_window positions ending at p1
                        const bool in_window = visible && (p0 < llama_pos(n_sink) || p1 - p0 < llama_pos(n_window));
                        GGML_ASSERT(kept(win, row, cell) == in_window);
                        n_finite += in_window;

                        GGML_ASSERT(kept(wide, row, cell) == visible);
                    }
                    // flash attention gathers at most n_sink + n_window cells per row
                    GGML_ASSERT(n_finite <= n_sink + n_window);
                }
            }
        };

        // decode: one token at 45 (cell 40)
        {
            Batch decode(std::vector<llama_pos>{ 45 });
            check_masks(decode, 40, 40);
        }

        // chunk at [46, 49): seq_pos_min > n_sink + n_window + 32, so the sink cells are copied from the first
        // mask row instead of being re-examined
        {
            std::vector<llama_pos> chunk(3);
            std::iota(chunk.begin(), chunk.end(), 46);
            Batch multi(chunk);
            check_masks(multi, 41, 41);
        }

        ggml_backend_free(cpu);
    }

    // M3.5: enforce per-head quantized K divisibility even with -fa off (head_k=64, n_head_kv=2 -> 128 total)
    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.n_embd_head_k_full = 64;
        model->hparams.n_embd_head_v_full = 64;
        model->hparams.n_head_arr.fill(2);
        model->hparams.n_head_kv_arr.fill(2);

        for (ggml_type type_k : { GGML_TYPE_SPH3_PAIR64, GGML_TYPE_SPH2_PAIR16 }) {
            auto params = llama_context_default_params();
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            params.type_k = type_k;
            params.type_v = GGML_TYPE_F16;
            errors.clear();
            llama_context * ctx = llama_init_from_model(model.get(), params);
            GGML_ASSERT(ctx == nullptr);
            GGML_ASSERT(errors.find("does not divide n_embd_head_k=64") != std::string::npos);
        }

        llama_log_set(nullptr, nullptr);
    }

    // M3.5 pair codec boundary invariants: FP16 finite saturation, FLT_MAX safety, exact binary64->binary16 rounding, NaN/Inf zeroing
    {
        std::vector<float> blk_6000(128, 6000.0f);
        std::vector<float> blk_1e20(128, 1e20f);
        std::vector<float> blk_fltmax(128, FLT_MAX);
        std::vector<float> blk_truemin(128, FLT_TRUE_MIN);
        std::vector<float> blk_00481(128, 0.0481f);
        std::vector<float> blk_tie(128, 0.0f);
        blk_tie[0] = 1.0f + std::ldexp(1.0f, -11);
        blk_tie[1] = std::ldexp(1.0f, -13);
        std::vector<float> blk_nan(128, 1.0f);
        blk_nan[17] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> blk_inf(128, 1.0f);
        blk_inf[63] = std::numeric_limits<float>::infinity();
        std::vector<float> blk_ninf(128, 1.0f);
        blk_ninf[127] = -std::numeric_limits<float>::infinity();

        for (ggml_type t : { GGML_TYPE_SPH3_PAIR64, GGML_TYPE_SPH2_PAIR16 }) {
            const auto * tt = ggml_get_type_traits(t);
            const size_t bbytes = ggml_type_size(t);
            std::vector<uint8_t> q_6000(bbytes), q_1e20(bbytes), q_fltmax(bbytes), q_truemin(bbytes), q_00481(bbytes), q_tie(bbytes);
            std::vector<uint8_t> q_nan(bbytes), q_inf(bbytes), q_ninf(bbytes);
            std::vector<float> dq(128);

            tt->from_float_ref(blk_6000.data(), q_6000.data(), 128);
            tt->from_float_ref(blk_1e20.data(), q_1e20.data(), 128);
            tt->from_float_ref(blk_fltmax.data(), q_fltmax.data(), 128);
            tt->from_float_ref(blk_truemin.data(), q_truemin.data(), 128);
            tt->from_float_ref(blk_00481.data(), q_00481.data(), 128);
            tt->from_float_ref(blk_tie.data(), q_tie.data(), 128);
            tt->from_float_ref(blk_nan.data(), q_nan.data(), 128);
            tt->from_float_ref(blk_inf.data(), q_inf.data(), 128);
            tt->from_float_ref(blk_ninf.data(), q_ninf.data(), 128);

            uint16_t d_6000 = 0, d_1e20 = 0, d_fltmax = 0, d_00481 = 0, d_tie = 0;
            std::memcpy(&d_6000, q_6000.data(), sizeof(d_6000));
            std::memcpy(&d_1e20, q_1e20.data(), sizeof(d_1e20));
            std::memcpy(&d_fltmax, q_fltmax.data(), sizeof(d_fltmax));
            std::memcpy(&d_00481, q_00481.data(), sizeof(d_00481));
            std::memcpy(&d_tie, q_tie.data(), sizeof(d_tie));
            GGML_ASSERT(d_6000 == 0x7bff);
            GGML_ASSERT(d_1e20 == 0x7bff);
            GGML_ASSERT(d_fltmax == 0x7bff);
            GGML_ASSERT(q_6000 == q_1e20);
            GGML_ASSERT(q_6000 == q_fltmax);
            GGML_ASSERT(d_00481 == 0x385a);
            GGML_ASSERT(d_tie == 0x3c01);

            tt->to_float(q_fltmax.data(), dq.data(), 128);
            for (float v : dq) {
                GGML_ASSERT(std::isfinite(v));
            }

            std::vector<uint8_t> zero_blk(bbytes, 0);
            GGML_ASSERT(q_truemin == zero_blk);
            GGML_ASSERT(q_nan == zero_blk);
            GGML_ASSERT(q_inf == zero_blk);
            GGML_ASSERT(q_ninf == zero_blk);
            tt->to_float(q_nan.data(), dq.data(), 128);
            for (float v : dq) {
                GGML_ASSERT(v == 0.0f);
            }
        }
    }

    // PR #134 (#26460): direct end-to-end regression test exercising fa_auto_disabled == true KV recreation.
    // Wraps the CPU device as a mock GPU device whose supports_op() returns false for FLASH_ATTN_EXT:
    // resolve_fused_ops() detects the device mismatch, disables FA, and sched_reserve() recreates the
    // empty F16 KV cache with transposed V (matching -fa off numerically) while skipping recreation for quantized V.
    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        GGML_ASSERT(cpu_dev != nullptr);

        struct mock_nofa_ctx {
            ggml_backend_dev_t base;
            ggml_backend_buffer_type mock_buft;
            ggml_backend_device mock_dev;
        };
        auto * mctx_wrap = new mock_nofa_ctx{};
        mctx_wrap->base = cpu_dev;

        ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
        mctx_wrap->mock_buft = *cpu_buft;
        mctx_wrap->mock_buft.device = &mctx_wrap->mock_dev;
        mctx_wrap->mock_buft.iface.get_name = [](ggml_backend_buffer_type_t) -> const char * { return "MockNoFA_Buf"; };

        mctx_wrap->mock_dev.reg = cpu_dev->reg;
        mctx_wrap->mock_dev.context = mctx_wrap;
        mctx_wrap->mock_dev.iface = cpu_dev->iface;
        mctx_wrap->mock_dev.iface.get_name = [](ggml_backend_dev_t) -> const char * { return "MockNoFA"; };
        mctx_wrap->mock_dev.iface.get_description = [](ggml_backend_dev_t) -> const char * { return "Mock No-FA GPU"; };
        mctx_wrap->mock_dev.iface.get_memory = [](ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
            *free_b = 1ULL << 30;
            *total_b = 1ULL << 30;
        };
        mctx_wrap->mock_dev.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        mctx_wrap->mock_dev.iface.get_props = [](ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
            std::memset(props, 0, sizeof(*props));
            props->name = "MockNoFA";
            props->description = "Mock No-FA GPU";
            props->memory_free = 1ULL << 30;
            props->memory_total = 1ULL << 30;
            props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
            (void) dev;
        };
        mctx_wrap->mock_dev.iface.get_buffer_type = [](ggml_backend_dev_t dev) -> ggml_backend_buffer_type_t {
            return &static_cast<mock_nofa_ctx *>(dev->context)->mock_buft;
        };
        mctx_wrap->mock_dev.iface.get_host_buffer_type = nullptr;
        mctx_wrap->mock_dev.iface.buffer_from_host_ptr = nullptr;
        mctx_wrap->mock_dev.iface.init_backend = [](ggml_backend_dev_t dev, const char * params) -> ggml_backend_t {
            auto * w = static_cast<mock_nofa_ctx *>(dev->context);
            ggml_backend_t bk = w->base->iface.init_backend(w->base, params);
            if (bk) {
                bk->device = dev;
            }
            return bk;
        };
        mctx_wrap->mock_dev.iface.supports_op = [](ggml_backend_dev_t dev, const struct ggml_tensor * op) -> bool {
            if (op->op == GGML_OP_FLASH_ATTN_EXT) {
                return false;
            }
            auto * w = static_cast<mock_nofa_ctx *>(dev->context);
            return w->base->iface.supports_op(w->base, op);
        };
        mctx_wrap->mock_dev.iface.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) -> bool {
            auto * w = static_cast<mock_nofa_ctx *>(dev->context);
            return buft == &w->mock_buft || w->base->iface.supports_buft(w->base, buft);
        };
        mctx_wrap->mock_dev.iface.offload_op = [](ggml_backend_dev_t, const struct ggml_tensor * op) -> bool {
            return op->op != GGML_OP_FLASH_ATTN_EXT;
        };

        const auto unique_tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(reinterpret_cast<uintptr_t>(mctx_wrap));
        const std::string tmp_path = (std::filesystem::temp_directory_path() / ("sandrune-test-fa-auto-llama-" + unique_tag + ".gguf")).string();
        struct tmp_unlink_guard {
            std::string p;
            ~tmp_unlink_guard() { std::remove(p.c_str()); }
        } unlink_guard{tmp_path};
        std::remove(tmp_path.c_str());

        gguf_context * gctx = gguf_init_empty();
        gguf_set_val_str(gctx, "general.architecture", "llama");
        gguf_set_val_u32(gctx, "llama.context_length", 32);
        gguf_set_val_u32(gctx, "llama.embedding_length", 32);
        gguf_set_val_u32(gctx, "llama.feed_forward_length", 32);
        gguf_set_val_u32(gctx, "llama.block_count", 1);
        gguf_set_val_u32(gctx, "llama.attention.head_count", 1);
        gguf_set_val_u32(gctx, "llama.attention.head_count_kv", 1);
        gguf_set_val_f32(gctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_str(gctx, "tokenizer.ggml.model", "llama");
        const char * toks[8] = { "<unk>", "<s>", "</s>", "a", "b", "c", "d", "e" };
        gguf_set_arr_str(gctx, "tokenizer.ggml.tokens", toks, 8);
        const float scores[8] = { 0, 0, 0, -1, -2, -3, -4, -5 };
        gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, 8);
        const int32_t ttypes[8] = { 2, 3, 3, 1, 1, 1, 1, 1 };
        gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes, 8);
        gguf_set_val_u32(gctx, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(gctx, "tokenizer.ggml.eos_token_id", 2);

        ggml_context_ptr wctx(ggml_init({ 4 * 1024 * 1024, nullptr, false }));
        auto add_t = [&](const char * name, int64_t n0, int64_t n1, float seed) {
            ggml_tensor * t = n1 > 0
                ? ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, n0, n1)
                : ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, n0);
            ggml_set_name(t, name);
            float * d = static_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                d[i] = seed + 0.03f * float((i % 7) - 3);
            }
            gguf_add_tensor(gctx, t);
        };
        add_t("token_embd.weight", 32, 8, 0.25f);
        add_t("output_norm.weight", 32, 0, 1.0f);
        add_t("output.weight", 32, 8, 0.15f);
        add_t("blk.0.attn_norm.weight", 32, 0, 1.0f);
        add_t("blk.0.attn_q.weight", 32, 32, 0.2f);
        add_t("blk.0.attn_k.weight", 32, 32, 0.2f);
        add_t("blk.0.attn_v.weight", 32, 32, 0.2f);
        add_t("blk.0.attn_output.weight", 32, 32, 0.2f);
        add_t("blk.0.ffn_norm.weight", 32, 0, 1.0f);
        add_t("blk.0.ffn_gate.weight", 32, 32, 0.2f);
        add_t("blk.0.ffn_up.weight", 32, 32, 0.2f);
        add_t("blk.0.ffn_down.weight", 32, 32, 0.2f);

        GGML_ASSERT(gguf_write_to_file(gctx, tmp_path.c_str(), false));
        gguf_free(gctx);

        std::string logs;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_INFO || level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &logs);

        ggml_backend_dev_t devs[2] = { &mctx_wrap->mock_dev, nullptr };
        auto mparams = llama_model_default_params();
        mparams.devices = devs;
        mparams.n_gpu_layers = 99;
        llama_model * m = llama_model_load_from_file(tmp_path.c_str(), mparams);
        GGML_ASSERT(m != nullptr);

        auto run_eval = [&](llama_flash_attn_type fa_type, std::vector<float> & out_logits) {
            logs.clear();
            auto cp = llama_context_default_params();
            cp.n_ctx = 32;
            cp.n_batch = 8;
            cp.n_ubatch = 8;
            cp.flash_attn_type = fa_type;
            cp.type_k = GGML_TYPE_F16;
            cp.type_v = GGML_TYPE_F16;
            llama_context * c = llama_init_from_model(m, cp);
            GGML_ASSERT(c != nullptr);
            GGML_ASSERT(!c->get_cparams().flash_attn);
            GGML_ASSERT(!c->get_cparams().auto_fa);
            llama_batch_ext * batch = llama_batch_ext_init(c);
            llama_batch_ext_add_token(batch, 0, 1);
            const int32_t idx = llama_batch_ext_add_token(batch, 0, 3);
            GGML_ASSERT(llama_batch_ext_set_output_logits(batch, idx, true));
            GGML_ASSERT(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
            const float * lg = llama_get_logits_ith(c, idx);
            GGML_ASSERT(lg != nullptr);
            out_logits.assign(lg, lg + 8);
            llama_batch_ext_free(batch);
            llama_free(c);
        };

        std::vector<float> logits_auto, logits_off;
        run_eval(LLAMA_FLASH_ATTN_TYPE_AUTO, logits_auto);
        GGML_ASSERT(logs.find("flash attention disabled, recreating the memory with transposed V") != std::string::npos);

        run_eval(LLAMA_FLASH_ATTN_TYPE_DISABLED, logits_off);
        GGML_ASSERT(logs.find("recreating the memory with transposed V") == std::string::npos);
        for (size_t i = 0; i < 8; ++i) {
            GGML_ASSERT(std::isfinite(logits_auto[i]));
            GGML_ASSERT(std::fabs(logits_auto[i] - logits_off[i]) < 1e-5f);
        }

        // Quantized V with -fa auto must NOT recreate memory with transposed V
        logs.clear();
        auto cp_qv = llama_context_default_params();
        cp_qv.n_ctx = 32;
        cp_qv.n_batch = 8;
        cp_qv.n_ubatch = 8;
        cp_qv.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        cp_qv.type_k = GGML_TYPE_F16;
        cp_qv.type_v = GGML_TYPE_Q8_0;
        llama_context * c_qv = llama_init_from_model(m, cp_qv);
        GGML_ASSERT(logs.find("recreating the memory with transposed V") == std::string::npos);
        if (c_qv) {
            llama_free(c_qv);
        }

        llama_model_free(m);
        llama_log_set(nullptr, nullptr);
        std::remove(tmp_path.c_str());
        delete mctx_wrap;
    }

    // Recurrent state dtype (--state-type f32|bf16|f16): validation, 2x size halving, and state round-trip
    {
        struct vec_writer : llama_io_write_i {
            std::vector<uint8_t> buf;
            void write(const void * src, size_t size) override {
                const uint8_t * p = static_cast<const uint8_t *>(src);
                buf.insert(buf.end(), p, p + size);
            }
            void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                std::vector<uint8_t> tmp(size);
                ggml_backend_tensor_get(tensor, tmp.data(), offset, size);
                buf.insert(buf.end(), tmp.begin(), tmp.end());
            }
            size_t n_bytes() override { return buf.size(); }
        };
        struct vec_reader : llama_io_read_i {
            const std::vector<uint8_t> & buf;
            size_t pos = 0;
            explicit vec_reader(const std::vector<uint8_t> & b) : buf(b) {}
            void read(void * dst, size_t size) override {
                GGML_ASSERT(pos + size <= buf.size());
                std::memcpy(dst, buf.data() + pos, size);
                pos += size;
            }
            void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                GGML_ASSERT(pos + size <= buf.size());
                ggml_backend_tensor_set(tensor, buf.data() + pos, offset, size);
                pos += size;
            }
            size_t n_bytes() override { return pos; }
        };

        std::string logs;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &logs);

        // 1. Strict dtype rejection for invalid type_r / type_s
        for (ggml_type bad_type : { GGML_TYPE_Q4_0, GGML_TYPE_I32 }) {
            std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
            init_model(*model, 1);

            auto params = llama_context_default_params();
            GGML_ASSERT(params.type_r == GGML_TYPE_F32);
            GGML_ASSERT(params.type_s == GGML_TYPE_F32);
            params.type_r = bad_type;
            logs.clear();
            GGML_ASSERT(llama_init_from_model(model.get(), params) == nullptr);
            GGML_ASSERT(logs.find("unsupported recurrent state type") != std::string::npos);

            params.type_r = GGML_TYPE_F32;
            params.type_s = bad_type;
            logs.clear();
            GGML_ASSERT(llama_init_from_model(model.get(), params) == nullptr);
            GGML_ASSERT(logs.find("unsupported recurrent state type") != std::string::npos);
        }

        // 2. Direct ssm_scan arch emits warning and falls back S to f32
        {
            std::unique_ptr<llama_model> mamba(llama_model_create(LLM_ARCH_MAMBA2, llama_model_default_params()));
            init_model(*mamba, 1);
            auto params = llama_context_default_params();
            params.offload_kqv = false;
            params.type_s = GGML_TYPE_BF16;
            logs.clear();
            llama_context * ctx = llama_init_from_model(mamba.get(), params);
            GGML_ASSERT(logs.find("uses direct ssm_scan cache reads") != std::string::npos);
            if (ctx) {
                llama_free(ctx);
            }
        }

        // 3. Exact 2x size halving + state_write/state_read round-trip for BF16 and F16
        {
            std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
            init_model(*model, 1);
            model->hparams.ssm_d_conv  = 4;
            model->hparams.ssm_d_state = 8;
            model->hparams.ssm_d_inner = 16;
            model->hparams.ssm_n_group = 1;

            llama_memory_recurrent mem_f32(*model, false, GGML_TYPE_F32,  GGML_TYPE_F32,  false, 2, 2, 0, false, nullptr);
            llama_memory_recurrent mem_bf16(*model, false, GGML_TYPE_BF16, GGML_TYPE_BF16, false, 2, 2, 0, false, nullptr);
            llama_memory_recurrent mem_f16(*model, false, GGML_TYPE_F16,  GGML_TYPE_F16,  false, 2, 2, 0, false, nullptr);

            GGML_ASSERT(mem_f32.r_l[0]->type  == GGML_TYPE_F32  && mem_f32.s_l[0]->type  == GGML_TYPE_F32);
            GGML_ASSERT(mem_bf16.r_l[0]->type == GGML_TYPE_BF16 && mem_bf16.s_l[0]->type == GGML_TYPE_BF16);
            GGML_ASSERT(mem_f16.r_l[0]->type  == GGML_TYPE_F16  && mem_f16.s_l[0]->type  == GGML_TYPE_F16);

            GGML_ASSERT(ggml_nbytes(mem_bf16.r_l[0]) * 2 == ggml_nbytes(mem_f32.r_l[0]));
            GGML_ASSERT(ggml_nbytes(mem_bf16.s_l[0]) * 2 == ggml_nbytes(mem_f32.s_l[0]));
            GGML_ASSERT(ggml_nbytes(mem_f16.r_l[0])  * 2 == ggml_nbytes(mem_f32.r_l[0]));
            GGML_ASSERT(ggml_nbytes(mem_f16.s_l[0])  * 2 == ggml_nbytes(mem_f32.s_l[0]));

            auto sum_breakdown = [](const llama_memory_recurrent & mem) {
                size_t total = 0;
                for (const auto & kv : mem.memory_breakdown()) {
                    total += kv.second;
                }
                return total;
            };
            GGML_ASSERT(sum_breakdown(mem_bf16) * 2 == sum_breakdown(mem_f32));
            GGML_ASSERT(sum_breakdown(mem_f16)  * 2 == sum_breakdown(mem_f32));

            // Round-trip BF16 and F16 state buffers verbatim
            auto check_roundtrip = [](llama_memory_recurrent & mem) {
                mem.cells[0].pos = 0;
                mem.cells[0].seq_id.insert(0);
                mem.used = 1;

                const size_t r_row = ggml_row_size(mem.r_l[0]->type, mem.r_l[0]->ne[0]);
                const size_t s_row = ggml_row_size(mem.s_l[0]->type, mem.s_l[0]->ne[0]);
                std::vector<uint8_t> r_pat(r_row, 0x3C);
                std::vector<uint8_t> s_pat(s_row, 0x5A);
                ggml_backend_tensor_set(mem.r_l[0], r_pat.data(), 0, r_row);
                ggml_backend_tensor_set(mem.s_l[0], s_pat.data(), 0, s_row);

                vec_writer w;
                mem.state_write(w, 0);
                mem.clear(true);

                vec_reader r(w.buf);
                mem.state_read(r, 0);
                GGML_ASSERT(r.pos == w.buf.size());

                std::vector<uint8_t> r_got(r_row, 0);
                std::vector<uint8_t> s_got(s_row, 0);
                ggml_backend_tensor_get(mem.r_l[0], r_got.data(), 0, r_row);
                ggml_backend_tensor_get(mem.s_l[0], s_got.data(), 0, s_row);
                GGML_ASSERT(r_got == r_pat);
                GGML_ASSERT(s_got == s_pat);
            };
            check_roundtrip(mem_bf16);
            check_roundtrip(mem_f16);
        }

        // 4. NemoChonk rs_replay sizes spv to padded value width (ssm_d_state * ssm_n_group)
        {
            std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_NEMOCHONK, llama_model_default_params()));
            init_model(*model, 1);
            model->hparams.ssm_d_conv            = 4;
            model->hparams.ssm_d_state           = 128;
            model->hparams.ssm_n_group           = 4;
            model->hparams.ssm_d_inner           = 256;
            model->hparams.ssm_dt_rank           = 4;
            model->hparams.ssm_householder_count = 3;

            llama_memory_recurrent mem_nc(*model, true, GGML_TYPE_F32, GGML_TYPE_F32, false, 2, 2, 2, true, nullptr);
            const int64_t n_pend_gdn = (2 + 1) * 3;
            GGML_ASSERT(mem_nc.spk_l[0]->ne[0]  == (128 * 4) * n_pend_gdn);
            GGML_ASSERT(mem_nc.spv_l[0]->ne[0]  == (128 * 4) * n_pend_gdn);
            GGML_ASSERT(mem_nc.spgb_l[0]->ne[0] == 4 * 2 * n_pend_gdn);

            ggml_init_params gp = { 4 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            GGML_ASSERT(gctx != nullptr);
            ggml_tensor * spv_4d = ggml_reshape_4d(gctx, mem_nc.spv_l[0], 128, 4, n_pend_gdn, mem_nc.spv_l[0]->ne[1]);
            GGML_ASSERT(spv_4d != nullptr && spv_4d->ne[0] == 128 && spv_4d->ne[1] == 4 && spv_4d->ne[2] == n_pend_gdn && spv_4d->ne[3] == 2);
            ggml_free(gctx);
        }

        llama_log_set(nullptr, nullptr);
    }

    llama_backend_free();
    return 0;
}
