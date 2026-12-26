#include "runtime.h"

#include <cstring>

static float value(const ggml_tensor & t, int64_t offset) {
    if (t.type == GGML_TYPE_F32) {
        return static_cast<const float *>(t.data)[offset];
    }
    return ggml_fp16_to_fp32(static_cast<const ggml_fp16_t *>(t.data)[offset]);
}

static float dot(const ggml_tensor & a, int64_t ai, const ggml_tensor & b, int64_t bi, int64_t n) {
    float x = 0;
    for (int64_t j = 0; j < n; ++j) {
        x += value(a, ai + j) * value(b, bi + j);
    }
    return x;
}

static void mul_mat(const ggml_tensor & a, const ggml_tensor & b, float * out) {
    const int64_t ab2 = b.ne[2] / a.ne[2];
    const int64_t ab3 = b.ne[3] / a.ne[3];
    for (int64_t batch = 0; batch < b.ne[2] * b.ne[3]; ++batch) {
        const int64_t ab = batch % b.ne[2] / ab2 + (batch / b.ne[2] / ab3) * a.ne[2];
        for (int64_t n = 0; n < b.ne[1]; ++n) {
            for (int64_t m = 0; m < a.ne[1]; ++m) {
                *out++ = dot(a, (ab * a.ne[1] + m) * a.ne[0], b, (batch * b.ne[1] + n) * b.ne[0], a.ne[0]);
            }
        }
    }
}

static void ssm_conv(const ggml_tensor & x, const ggml_tensor & w, int64_t tokens, float * out) {
    for (int64_t seq = 0; seq < x.ne[2]; ++seq) {
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t c = 0; c < x.ne[1]; ++c) {
                *out++ = dot(x, (seq * x.ne[1] + c) * x.ne[0] + t, w, c * w.ne[0], w.ne[0]);
            }
        }
    }
}

static void get_rows(const ggml_tensor & a, const ggml_tensor & b, float * out) {
    const auto * ids = static_cast<const int32_t *>(b.data);
    for (int64_t i = 0; i < b.ne[0]; ++i, out += a.ne[0]) {
        const int64_t offset = ids[i] * a.ne[0];
        if (a.type == GGML_TYPE_F32) {
            std::memcpy(out, static_cast<const float *>(a.data) + offset, a.nb[1]);
        } else {
            ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(a.data) + offset, out, a.ne[0]);
        }
    }
}

struct ane_mock final : ane_runtime {
    bool supports(const ggml_tensor &) const override { return true; }

    ggml_status compute(ggml_tensor & op) override {
        const auto & a = *op.src[0];
        const auto & b = *op.src[1];
        auto * out = static_cast<float *>(op.data);
        switch (op.op) {
            case GGML_OP_MUL_MAT:  mul_mat(a, b, out); break;
            case GGML_OP_SSM_CONV: ssm_conv(a, b, op.ne[1], out); break;
            case GGML_OP_GET_ROWS: get_rows(a, b, out); break;
            default:              return GGML_STATUS_FAILED;
        }
        return GGML_STATUS_SUCCESS;
    }
};

std::unique_ptr<ane_runtime> ane_make_mock() {
    return std::make_unique<ane_mock>();
}
