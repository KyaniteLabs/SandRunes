#pragma once

#include "common-context.cuh"

// Internal ops for native compressed FITQ 2.0 inference (2D dense and 3D MoE).
bool ggml_cuda_internal_fitq2_mul_mat_supported(const ggml_tensor * op);
bool ggml_cuda_internal_fitq2_mul_mat_id_supported(const ggml_tensor * op);

void ggml_cuda_internal_fitq2_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_internal_fitq2_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
