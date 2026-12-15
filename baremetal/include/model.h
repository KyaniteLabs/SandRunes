#ifndef SANDRUNE_MODEL_H
#define SANDRUNE_MODEL_H

#include "bm.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BM_RUN_MAGIC 0x4d425253u /* "SRBM" little-endian */
#define BM_RUN_VERSION 1u
#define BM_QK_32 32u
#define BM_QK_K  256u
#define BM_K_SCALE_SIZE 12u

enum bm_dtype {
    BM_TYPE_F32  = 0,
    BM_TYPE_F16  = 1,
    BM_TYPE_Q4_0 = 2,
    BM_TYPE_Q8_0 = 8,
    BM_TYPE_Q4_K = 12,
    BM_TYPE_Q6_K = 14
};

struct bm_block_q4_0 {
    uint16_t d;
    uint8_t qs[16];
};

struct bm_block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};

struct bm_block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[BM_K_SCALE_SIZE];
    uint8_t qs[BM_QK_K / 2u];
};

struct bm_block_q6_K {
    uint8_t ql[BM_QK_K / 2u];
    uint8_t qh[BM_QK_K / 4u];
    int8_t  scales[BM_QK_K / 16u];
    uint16_t d;
};

struct bm_block_q8_K {
    float   d;
    int8_t  qs[BM_QK_K];
    int16_t bsums[BM_QK_K / 16u];
};

_Static_assert(sizeof(struct bm_block_q4_0) == 18, "q4_0 block size");
_Static_assert(sizeof(struct bm_block_q8_0) == 34, "q8_0 block size");
_Static_assert(sizeof(struct bm_block_q4_K) == 144, "q4_K block size");
_Static_assert(sizeof(struct bm_block_q6_K) == 210, "q6_K block size");
_Static_assert(sizeof(struct bm_block_q8_K) == 292, "q8_K block size");

struct bm_matrix {
    const void * data;
    uint32_t dtype;
    uint32_t rows;
    uint32_t cols;
    size_t row_bytes;
};

struct bm_tensor_view {
    const void * data;
    uint32_t dtype;
    uint32_t n_dims;
    uint64_t ne[4];
    size_t nbytes;
};

struct bm_layer {
    struct bm_tensor_view attn_norm;
    struct bm_tensor_view wq;
    struct bm_tensor_view wk;
    struct bm_tensor_view wv;
    struct bm_tensor_view wo;
    struct bm_tensor_view ffn_norm;
    struct bm_tensor_view w_gate;
    struct bm_tensor_view w_up;
    struct bm_tensor_view w_down;
};

struct bm_model {
    uint32_t n_vocab;
    uint32_t n_ctx_train;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_layer;
    uint32_t n_rot;
    uint32_t head_dim;
    uint32_t tied_embeddings;
    uint32_t max_cols;
    float rms_eps;
    float rope_freq_base;
    struct bm_tensor_view tok_embd;
    struct bm_tensor_view output_norm;
    struct bm_tensor_view output;
    struct bm_layer * layers;
};

struct bm_run {
    uint8_t model_sha256[32];
    uint32_t n_ctx;
    uint32_t n_prompt;
    uint32_t n_gen;
    uint32_t n_vocab;
    const uint8_t * prompt_ids;
    const uint8_t * eog_table;
    const uint8_t * piece_offsets;
    const uint8_t * piece_bytes;
    uint32_t piece_bytes_len;
};

struct bm_ctx {
    const struct bm_model * model;
    uint32_t n_ctx;
    uint32_t use_avx2;
    float * kv_cache;
    float * x;
    float * xb;
    float * xb2;
    float * q;
    float * k;
    float * v;
    float * att_out;
    float * hb;
    float * hb2;
    float * att_scores;
    float * rope_cos;
    float * rope_sin;
    struct bm_block_q8_0 * q8_act;
    struct bm_block_q8_K * q8_k_act;
};

int bm_gguf_open(struct bm_span file, struct bm_model * m, struct bm_arena * a);
int bm_run_parse(
    struct bm_span file,
    const uint8_t expected_sha[32],
    uint32_t max_ctx,
    uint32_t expected_vocab,
    struct bm_run * out);

size_t bm_ctx_scratch_bytes(const struct bm_model * m, uint32_t n_ctx);
int bm_ctx_init(struct bm_ctx * ctx, const struct bm_model * m, uint32_t n_ctx, uint32_t use_avx2, struct bm_arena * a);
int bm_forward(struct bm_ctx * ctx, uint32_t token, uint32_t pos, float * logits);

typedef void (*bm_logits_cb)(void * user, uint32_t pos, uint32_t n_vocab, const float * logits);
typedef void (*bm_token_cb)(void * user, uint32_t pos, uint32_t tok_id);

struct bm_gen_stats {
    uint32_t steps_done;
    uint32_t tokens_gen;
    uint32_t last_tok;
    const char * fail_stage;
};

uint32_t bm_argmax_f32(const float * v, uint32_t n);
int bm_generate(
    struct bm_ctx * ctx,
    const struct bm_run * run,
    float * logits,
    uint32_t stop_on_eog,
    bm_logits_cb on_logits,
    bm_token_cb on_token,
    void * cb_user,
    struct bm_gen_stats * out_stats);

/* Quantization & dot product kernels */
float bm_fp16_to_f32(uint16_t h);
uint16_t bm_f32_to_fp16(float f);
void bm_quantize_row_q8_0(const float * x, struct bm_block_q8_0 * y, uint32_t k);
void bm_quantize_row_q8_K(const float * x, struct bm_block_q8_K * y, uint32_t k);
void bm_dequant_q8_0(const struct bm_block_q8_0 * src, float * dst, uint32_t k);
void bm_dequant_q4_K(const struct bm_block_q4_K * src, float * dst, uint32_t k);
void bm_dequant_q6_K(const struct bm_block_q6_K * src, float * dst, uint32_t k);

float bm_dot_f32_scalar(const float * a, const float * b, uint32_t n);
float bm_dot_f16_scalar(const uint16_t * a, const float * b, uint32_t n);
float bm_dot_q4_0_q8_0_scalar(const struct bm_block_q4_0 * w, const struct bm_block_q8_0 * x, uint32_t k);
float bm_dot_q8_0_q8_0_scalar(const struct bm_block_q8_0 * w, const struct bm_block_q8_0 * x, uint32_t k);
float bm_dot_q4_K_q8_K_scalar(const struct bm_block_q4_K * w, const struct bm_block_q8_K * x, uint32_t k);
float bm_dot_q6_K_q8_K_scalar(const struct bm_block_q6_K * w, const struct bm_block_q8_K * x, uint32_t k);

#if defined(__x86_64__) || defined(_M_X64)
float bm_dot_f32_avx2(const float * a, const float * b, uint32_t n);
float bm_dot_f16_avx2(const uint16_t * a, const float * b, uint32_t n);
float bm_dot_q4_0_q8_0_avx2(const struct bm_block_q4_0 * w, const struct bm_block_q8_0 * x, uint32_t k);
float bm_dot_q8_0_q8_0_avx2(const struct bm_block_q8_0 * w, const struct bm_block_q8_0 * x, uint32_t k);
float bm_dot_q4_K_q8_K_avx2(const struct bm_block_q4_K * w, const struct bm_block_q8_K * x, uint32_t k);
float bm_dot_q6_K_q8_K_avx2(const struct bm_block_q6_K * w, const struct bm_block_q8_K * x, uint32_t k);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
float bm_dot_f32_neon(const float * a, const float * b, uint32_t n);
float bm_dot_f16_neon(const uint16_t * a, const float * b, uint32_t n);
float bm_dot_q4_0_q8_0_neon(const struct bm_block_q4_0 * w, const struct bm_block_q8_0 * x, uint32_t k);
float bm_dot_q8_0_q8_0_neon(const struct bm_block_q8_0 * w, const struct bm_block_q8_0 * x, uint32_t k);
float bm_dot_q4_K_q8_K_neon(const struct bm_block_q4_K * w, const struct bm_block_q8_K * x, uint32_t k);
float bm_dot_q6_K_q8_K_neon(const struct bm_block_q6_K * w, const struct bm_block_q8_K * x, uint32_t k);
#endif

void bm_gemv(const struct bm_matrix * w, const float * x, float * y, uint32_t lo, uint32_t hi);
void bm_gemv_dispatch(
    const struct bm_tensor_view * w,
    const float * x,
    const struct bm_block_q8_0 * x_q8,
    const struct bm_block_q8_K * x_q8_k,
    float * y,
    uint32_t lo,
    uint32_t hi,
    uint32_t use_simd);

#ifdef __cplusplus
}
#endif

#endif
