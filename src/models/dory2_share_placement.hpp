#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <map>
#include <utility>

// Dory's persistent input-share state follows the actual backing cache, not
// the model's output device. Following view_src is important for recurrent
// destination and KV views that do not yet have their own buffer metadata.
namespace dory2_share {

inline ggml_backend_buffer_type_t buffer_type(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t && t->buffer ? ggml_backend_buffer_get_type(t->buffer) : nullptr;
}

struct buffers {
    struct storage {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
    };

    std::map<ggml_backend_buffer_type_t, storage> groups;

    // Tensor headers only; buffers are allocated transactionally by caller,
    // after *all* required placement has been resolved.
    ggml_tensor * make(ggml_backend_buffer_type_t buft, size_t max_tensors,
                      ggml_type type, int64_t ne0, int64_t ne1) {
        if (!buft) {
            return nullptr;
        }
        auto & group = groups[buft];
        if (!group.ctx) {
            group.ctx.reset(ggml_init({max_tensors * ggml_tensor_overhead(), nullptr, true}));
        }
        return group.ctx ? ggml_new_tensor_2d(group.ctx.get(), type, ne0, ne1) : nullptr;
    }

    ggml_tensor * make_like(const ggml_tensor * backing, size_t max_tensors,
                           ggml_type type, int64_t ne0, int64_t ne1) {
        return make(buffer_type(backing), max_tensors, type, ne0, ne1);
    }

    bool allocate() {
        for (auto & entry : groups) {
            auto & group = entry.second;
            group.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(group.ctx.get(), entry.first));
            if (!group.buf) {
                return false;
            }
        }
        return true;
    }
};

// A direct CPY with a foreign preallocated source and preallocated destination
// fails CUDA supports_op *before* the scheduler can insert its normal copy.
// Materialize a local, graph-owned tensor on the source backend only for this
// case. The destination operation then receives an unallocated graph tensor;
// its normal scheduler edge copies the value to the destination backend.
// Same-owner and graph-owned inputs keep their original zero-extra-copy path.
inline ggml_tensor * stage_source(ggml_context * ctx, ggml_backend_sched_t sched,
                                  ggml_tensor * src, const ggml_tensor * dst) {
    auto * src_buft = buffer_type(src);
    auto * dst_buft = buffer_type(dst);
    if (!src_buft || !dst_buft || src_buft == dst_buft) {
        return src;
    }
    auto * src_dev = ggml_backend_buft_get_device(src_buft);
    auto * dst_dev = ggml_backend_buft_get_device(dst_buft);
    if (src_dev && src_dev == dst_dev) {
        return src;
    }

    auto * staged = ggml_cont(ctx, src);
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        auto * backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_supports_buft(backend, src_buft) &&
            ggml_backend_supports_op(backend, staged)) {
            ggml_backend_sched_set_tensor_backend(sched, staged, backend);
            return staged;
        }
    }
    GGML_ABORT("Dory input-share source (%s) has no scheduler backend for its buffer (%s)",
               src->name, ggml_backend_buft_name(src_buft));
}

inline ggml_tensor * copy(ggml_context * ctx, ggml_backend_sched_t sched,
                          ggml_tensor * src, ggml_tensor * dst) {
    return ggml_cpy(ctx, stage_source(ctx, sched, src, dst), dst);
}

} // namespace dory2_share
