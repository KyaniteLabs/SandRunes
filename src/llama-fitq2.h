#pragma once

#include "ggml.h"

#include <cstdint>

struct llama_fitq2_weight {
    int32_t  code_idx      = 0; // -1 = plain8 (I8 = u8 ^ 0x80), 0..14 = fq0p5..fq6
    int32_t  rot_in        = 1;
    int32_t  rot_out       = 1;
    int32_t  a8_block_size = 128;
    uint32_t unit_u32      = 0;
    ggml_tensor * streams   = nullptr;
    ggml_tensor * s_row     = nullptr;
    ggml_tensor * sign_in   = nullptr;
    ggml_tensor * out_signs = nullptr;
};
