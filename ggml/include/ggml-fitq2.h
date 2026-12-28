#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_FITQ2_NUM_CODES 15

enum ggml_fitq2_family {
    GGML_FITQ2_FAM_Q2       = 1,
    GGML_FITQ2_FAM_Q3       = 2,
    GGML_FITQ2_FAM_Q4       = 3,
    GGML_FITQ2_FAM_U4_V8    = 16,
    GGML_FITQ2_FAM_V16_TERN = 17,
    GGML_FITQ2_FAM_V16_LIN  = 19,
};

struct ggml_fitq2_code {
    const char * name;
    int          family;
    int          V;
    int          L;
    int          kS_c;
    int          f_bits;
    int          sc;
    int          delta;
    int          W;
    float        centre;
    uint32_t     unit_u32;
};

/* Immutable 15-code FITQ 2.0 ladder (fq0p5..fq6). */
GGML_API const struct ggml_fitq2_code * ggml_fitq2_codes(void);
GGML_API const struct ggml_fitq2_code * ggml_fitq2_code_by_name(const char * name);
GGML_API float                          ggml_fitq2_code_default_unit(const struct ggml_fitq2_code * c);

/* Ring geometry, pad-bit validation, and stream decoders. */
GGML_API void ggml_fitq2_ring_word_counts(const struct ggml_fitq2_code * c, int n_steps, int * w_c, int * w_f);
GGML_API int  ggml_fitq2_row_words(const struct ggml_fitq2_code * c, int d_cols);
GGML_API int  ggml_fitq2_check_pad_bits(const struct ggml_fitq2_code * c, const uint32_t * w, int ring_vals);
GGML_API int  ggml_fitq2_decode_ring_u8(const struct ggml_fitq2_code * c, const uint32_t * w, int ring_vals, uint8_t * out_q);
GGML_API int  ggml_fitq2_decode_packed_u8(const struct ggml_fitq2_code * c, const uint32_t * streams, int n_rows, int k_cols, uint8_t * out_q);
GGML_API int  ggml_fitq2_decode_packedrow_f32(const struct ggml_fitq2_code * c, const uint32_t * streams, const uint16_t * scales_f16, float unit, int n_rows, int d_cols, float * out_w);

/* Hadamard rotation (Sylvester FWHT normalized by 1/sqrt(block)) and LSB-first sign flips. */
GGML_API int ggml_fitq2_apply_signs_f32(float * x, int n, const uint32_t * sign_bits);
GGML_API int ggml_fitq2_apply_signs_f64(double * x, int n, const uint32_t * sign_bits);
GGML_API int ggml_fitq2_fwht_f32(float * x, int n, int block);
GGML_API int ggml_fitq2_fwht_f64(double * x, int n, int block);

/* Normative block dynamic INT8 activation quantizer (FP32 ties-to-even, 1e-8 zero floor). */
GGML_API int ggml_fitq2_quantize_a8_block(const float * x_rot, int m, int k, int block_size, int8_t * out_q, float * out_scale, int32_t * out_block_sum);

/* Direct-INT8 factored-centre block dot products and full matmul (no FP weight materialization). */
GGML_API int ggml_fitq2_dot_packed_a8_blocks(const struct ggml_fitq2_code * c, const uint32_t * streams, const int8_t * a_q, int m, int n, int k, int block_size, int32_t * out_dot, bool signed_i8);
GGML_API int ggml_fitq2_prepare_a8(const float * x, int m, int k, const uint32_t * sign_in, int rot_in, int a8_block_size, float * x_rot_scratch, int8_t * out_aq, float * out_ascale, int32_t * out_absum);
GGML_API int ggml_fitq2_mul_mat_a8_prepared_ith(const struct ggml_fitq2_code * c, const uint32_t * streams, const float * s_row, float unit, const int8_t * a_q, const float * a_scale, const int32_t * a_bsum, int m, int n, int k, int a8_block_size, double * out_w_acc, int ith, int nth);
GGML_API int ggml_fitq2_mul_mat_plain8_a8_prepared_ith(const uint8_t * q_u8, const float * s_row, const int8_t * a_q, const float * a_scale, const int32_t * a_bsum, int m, int n, int k, int a8_block_size, double * out_w_acc, int ith, int nth);
GGML_API int ggml_fitq2_mul_mat_plain8_i8_a8_prepared_ith(const int8_t * q_i8, const float * s_row, const int8_t * a_q, const float * a_scale, const int32_t * a_bsum, int m, int n, int k, int a8_block_size, double * out_w_acc, int ith, int nth);
GGML_API int ggml_fitq2_finalize_output_ith(double * w_acc, const float * s_row, double unit, double eff_centre, const float * a_scale, const int32_t * a_bsum, int m, int n, int nb, const uint32_t * out_signs, int rot_out, float * out_y, int ith, int nth);
GGML_API int ggml_fitq2_mul_mat_a8(const struct ggml_fitq2_code * c, const uint32_t * streams, const float * s_row, float unit, const uint32_t * sign_in, const uint32_t * out_signs, int rot_in, int rot_out, int a8_block_size, const float * x, int m, int n, int k, float * out_y);
GGML_API int ggml_fitq2_mul_mat_plain8_a8(const uint8_t * q_u8, const float * s_row, const uint32_t * sign_in, const uint32_t * out_signs, int rot_in, int rot_out, int a8_block_size, const float * x, int m, int n, int k, float * out_y);

/* SHA-256, float-free big-endian FP32 unit hex, and safetensors 256B/16KiB alignment verifier. */
GGML_API void ggml_fitq2_sha256(const void * data, size_t len, uint8_t out32[32]);
GGML_API void ggml_fitq2_sha256_hex(const void * data, size_t len, char out65[65]);
GGML_API void ggml_fitq2_unit_to_be_hex(float unit, char out9[9]);
GGML_API bool ggml_fitq2_check_safetensors_alignment(uint64_t header_len, uint64_t file_size, uint64_t data_offset, uint64_t data_len, bool require_256);

#ifdef __cplusplus
}
#endif
