#include "internal-ops.cuh"
#include "top-k-mask.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(int /*device*/, const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(int device, const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(int device, const ggml_tensor * op) {
    if (op->src[0] == nullptr || op->src[0]->type != GGML_TYPE_I32 ||
            (op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32)) {
        return false;
    }
    if (op->nb[0] != ggml_type_size(op->type)) {
        return false;
    }
    const int32_t group = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
    if (group <= 1) {
        if ((op->ne[0] + 255) / 256 > 65535) {
            return false;
        }
        const size_t smem = (size_t) op->src[0]->ne[0] * sizeof(int32_t);
        if (device < 0 || device >= ggml_cuda_info().device_count || smem > ggml_cuda_info().devices[device].smpb) {
            return false;
        }
    } else {
        const int64_t n_grp1   = (op->src[0]->ne[1] + group - 1) / group;
        const int64_t n_groups = n_grp1 * op->src[0]->ne[2] * op->src[0]->ne[3];
        if (n_groups > INT_MAX) {
            return false;
        }
    }
    return true;
}

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",      ggml_cuda_internal_saxpy_supported,      ggml_cuda_internal_saxpy },
    { "ggml_internal_top_k_rows", ggml_cuda_internal_top_k_rows_supported, ggml_cuda_op_top_k_rows  },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(int device, const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(device, op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
