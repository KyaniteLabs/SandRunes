#include "ggml-ane.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "runtime.h"

#include <new>

static ane_runtime * runtime() {
    static auto instance = ane_make_runtime();
    return instance.get();
}

static bool metadata(ggml_op op) {
    switch (op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

static bool floating(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16;
}

static bool plain(const ggml_tensor * t) {
    return t && !ggml_is_empty(t) && ggml_is_contiguous(t);
}

static bool mul_mat_shape(const ggml_tensor & op, const ggml_tensor & a, const ggml_tensor & b) {
    return floating(b.type) && a.ne[0] == b.ne[0] && b.ne[2] % a.ne[2] == 0 && b.ne[3] % a.ne[3] == 0 &&
           op.ne[0] == a.ne[1] && op.ne[1] == b.ne[1] && op.ne[2] == b.ne[2] && op.ne[3] == b.ne[3] &&
           !op.src[2] && !op.src[3] && ggml_get_op_params_i32(&op, 0) == GGML_PREC_UNDEFINED;
}

static bool ssm_conv_shape(const ggml_tensor & op, const ggml_tensor & a, const ggml_tensor & b) {
    return floating(b.type) && a.ne[3] == 1 && ggml_is_matrix(&b) && op.ne[3] == 1 &&
           a.ne[0] >= b.ne[0] && a.ne[1] == b.ne[1] && op.ne[0] == a.ne[1] &&
           op.ne[1] == a.ne[0] - b.ne[0] + 1 && op.ne[2] == a.ne[2];
}

static bool get_rows_shape(const ggml_tensor & op, const ggml_tensor & a, const ggml_tensor & b) {
    return b.type == GGML_TYPE_I32 && ggml_is_matrix(&a) && ggml_is_vector(&b) && ggml_is_matrix(&op) &&
           op.ne[0] == a.ne[0] && op.ne[1] == b.ne[0];
}

static bool kernel_shape(const ggml_tensor & op) {
    const auto * a = op.src[0];
    const auto * b = op.src[1];
    if (!plain(&op) || op.type != GGML_TYPE_F32 || !plain(a) || !plain(b) || !floating(a->type)) {
        return false;
    }
    switch (op.op) {
        case GGML_OP_MUL_MAT:  return mul_mat_shape(op, *a, *b);
        case GGML_OP_SSM_CONV: return ssm_conv_shape(op, *a, *b);
        case GGML_OP_GET_ROWS: return get_rows_shape(op, *a, *b);
        default:              return false;
    }
}

static bool supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return metadata(op->op) || (kernel_shape(*op) && runtime() && runtime()->supports(*op));
}

static bool offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    return !metadata(op->op) && supports_op(dev, op);
}

bool ane_has_host_data(const ggml_tensor & t) {
    return t.data && reinterpret_cast<uintptr_t>(t.data) % ggml_type_size(t.type) == 0 &&
           (!t.buffer || ggml_backend_buffer_is_host(t.buffer));
}

static bool valid_indices(const ggml_tensor & op) {
    const auto & ids = *op.src[1];
    const int64_t rows = op.src[0]->ne[1];
    const auto * data = static_cast<const int32_t *>(ids.data);
    for (int64_t i = 0; i < ids.ne[0]; ++i) {
        if (data[i] < 0 || data[i] >= rows) {
            return false;
        }
    }
    return true;
}

static ggml_status compute_node(ggml_tensor & op) {
    if (!kernel_shape(op) || !ane_has_host_data(op) || !ane_has_host_data(*op.src[0]) || !ane_has_host_data(*op.src[1])) {
        return GGML_STATUS_FAILED;
    }
    if (op.op == GGML_OP_GET_ROWS && !valid_indices(op)) {
        return GGML_STATUS_FAILED;
    }
    return runtime()->compute(op);
}

static ggml_status graph_compute(ggml_backend_t, ggml_cgraph * graph) {
    try {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * op = ggml_graph_node(graph, i);
            if (metadata(op->op)) {
                continue;
            }
            const ggml_status status = compute_node(*op);
            if (status != GGML_STATUS_SUCCESS) {
                GGML_LOG_ERROR("%s: %s failed for '%s'\n", __func__, ggml_op_name(op->op), op->name);
                return status;
            }
        }
        return GGML_STATUS_SUCCESS;
    } catch (const std::bad_alloc &) {
        return GGML_STATUS_ALLOC_FAILED;
    }
}

static ggml_backend_t init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = {0x84, 0x8d, 0x43, 0x75, 0xc2, 0x88, 0x49, 0xe4, 0x90, 0xc7, 0x34, 0xe9, 0xce, 0x22, 0x0e, 0x96};
    static const auto iface = [] {
        ggml_backend_i i{};
        i.get_name = [](ggml_backend_t b) { return ggml_backend_dev_name(b->device); };
        i.free = [](ggml_backend_t b) { delete b; };
        i.graph_compute = graph_compute;
        return i;
    }();
    return new (std::nothrow) ggml_backend{&guid, iface, dev, nullptr};
}

static ggml_backend_dev_t get_device(ggml_backend_reg_t reg, size_t index) {
    static auto device = [reg] {
        ggml_backend_device_i i{};
        i.get_name = [](ggml_backend_dev_t) { return "ANE"; };
        i.get_description = [](ggml_backend_dev_t) { return "Linux Apple Neural Engine bridge"; };
        i.get_memory = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = 0; };
        i.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; };
        i.get_props = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
            *props = {};
            props->name = dev->iface.get_name(dev);
            props->description = dev->iface.get_description(dev);
            props->type = dev->iface.get_type(dev);
        };
        i.init_backend = init_backend;
        i.get_buffer_type = [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); };
        i.supports_op = supports_op;
        i.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return ggml_backend_buft_is_host(buft); };
        i.offload_op = offload_op;
        return ggml_backend_device{i, reg, nullptr};
    }();
    return index == 0 && runtime() ? &device : nullptr;
}

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_ane_reg() {
    static ggml_backend_reg reg{
        GGML_BACKEND_API_VERSION,
        {
            [](ggml_backend_reg_t) { return "ANE"; },
            [](ggml_backend_reg_t) -> size_t { return runtime() ? 1 : 0; },
            get_device,
            nullptr,
        },
        nullptr,
    };
    return &reg;
}

GGML_BACKEND_API ggml_backend_t ggml_backend_ane_init() {
    auto * dev = get_device(ggml_backend_ane_reg(), 0);
    return dev ? init_backend(dev, nullptr) : nullptr;
}

GGML_BACKEND_DL_IMPL(ggml_backend_ane_reg)
