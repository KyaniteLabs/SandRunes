// checks the MUL_MAT+ADD packs of the Metal graph reorder (devices, pack readers, src1 rows), and that the encoder fuses
// no MUL_MAT+ADD the reorder leaves unpacked
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-metal.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static constexpr int     n_tensors = 64;
static constexpr float   scale     = 2.0f;
static constexpr float   norm_eps  = 1e-6f;
// a mat-mul the few-row MMA kernels take: K a multiple of their 64-weight step, 2..16 src1 rows
static constexpr int64_t n_k       = 64;
static constexpr int64_t n_m       = 16;
static constexpr int64_t n_rows    = 8;
// src1 row counts below, inside and above the 2..16 rows of the few-row MMA kernels
static const std::vector<int64_t> batch_rows = { 1, 4, 9, 64, 512 };

struct device_case {
    const char * name;

    bool has_native_simdgroup_mm;
    bool packed;
};

// a device with probed simdgroup matrices that are native (MTLGPUFamilyApple7+) only if has_native_simdgroup_mm
static ggml_metal_device_props device_props(bool has_native_simdgroup_mm) {
    ggml_metal_device_props props = {};
    props.has_simdgroup_mm = has_native_simdgroup_mm;
    return props;
}

// the index of t in the nodes of graph, -1 if absent
static int node_index(ggml_cgraph * graph, const ggml_tensor * t) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i) == t) {
            return i;
        }
    }
    return -1;
}

// the reordered positions of the tracked nodes
static std::vector<int> node_positions(ggml_cgraph * graph, const std::vector<ggml_tensor *> & tracked) {
    std::vector<int> res;
    for (const ggml_tensor * t : tracked) {
        res.push_back(node_index(graph, t));
    }
    return res;
}

// allocates the tensors of ctx in a CPU buffer marked as weights, as the model loader does
static ggml_backend_buffer_t alloc_weights(ggml_context * ctx) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

// what the add sums with the mat-mul
enum add_operand_kind {
    ADD_RESIDUAL,  // a same-shape activation
    ADD_BIAS,      // a one-row bias weight
    ADD_BIAS_VIEW, // a view of a bias weight
};

static const char * add_operand_name(add_operand_kind kind) {
    switch (kind) {
        case ADD_RESIDUAL:  return "residual";
        case ADD_BIAS:      return "bias";
        case ADD_BIAS_VIEW: return "bias view";
    }
    return "?";
}

static ggml_tensor * new_add_operand(ggml_context * ctx, ggml_context * ctx_w, add_operand_kind kind, int64_t rows) {
    switch (kind) {
        case ADD_RESIDUAL:  return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_m, rows);
        case ADD_BIAS:      return ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_m, 1);
        case ADD_BIAS_VIEW: return ggml_reshape_2d(ctx, ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, n_m), n_m, 1);
    }
    return nullptr;
}

// the reordered positions of a mat-mul with rows src1 rows, the add of an operand of kind to it and an independent
// mat-mul, which the reorder runs between the first mat-mul and the add unless the pair is packed
static std::vector<int> reorder_mul_mat_add(int64_t rows, add_operand_kind kind) {
    ggml_init_params params = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(params);
    ggml_context * ctx_w = ggml_init(params);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, rows);
    ggml_tensor * mm    = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * add   = ggml_add(ctx, mm, new_add_operand(ctx, ctx_w, kind, rows));
    ggml_tensor * other = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_backend_buffer_t weights = alloc_weights(ctx_w);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, add);
    ggml_build_forward_expand(graph, other);
    ggml_graph_optimize(graph);
    const std::vector<int> res = node_positions(graph, { mm, add, other });

    ggml_backend_buffer_free(weights);
    ggml_free(ctx_w);
    ggml_free(ctx);
    return res;
}

// true if the independent mat-mul of reorder_mul_mat_add does not run between the mat-mul and the add
static bool add_packed(const std::vector<int> & pos) {
    return !(pos[0] < pos[2] && pos[2] < pos[1]);
}

static bool check_pack(const device_case & c) {
    const std::vector<int> pos = reorder_mul_mat_add(n_rows, ADD_RESIDUAL);
    const bool packed = add_packed(pos);

    const bool ok = packed == c.packed;
    std::printf("%s: mat-mul and add packed %d (expected %d): %s\n", c.name, packed, c.packed, ok ? "OK" : "FAIL");
    return ok;
}

static int run_pack_cases(const std::vector<device_case> & cases) {
    int failures = 0;
    for (const device_case & c : cases) {
        failures += check_pack(c) ? 0 : 1;
    }
    return failures;
}

// true if every row count in rows gives the reorder of the first one, on a device that fuses MUL_MAT+ADD
static bool same_reorder_for_rows(const std::vector<int64_t> & rows, add_operand_kind kind) {
    const std::vector<int> first = reorder_mul_mat_add(rows.front(), kind);
    for (auto r = rows.begin() + 1; r != rows.end(); ++r) {
        if (reorder_mul_mat_add(*r, kind) != first) {
            return false;
        }
    }
    return true;
}

// the pack must not depend on the batch size, or graphs with the same nodes get another allocation per ubatch size,
// and a bias add, which the encoder never fuses, must stay free to run next to independent nodes
static bool check_row_independent_pack(add_operand_kind kind) {
    const bool same = same_reorder_for_rows(batch_rows, kind);
    const bool packed = add_packed(reorder_mul_mat_add(batch_rows.front(), kind));
    const bool expected = kind == ADD_RESIDUAL;
    const bool ok = same && packed == expected;
    std::printf("MUL_MAT+ADD of a %s, reorder independent of src1 rows %d, packed %d (expected %d): %s\n",
        add_operand_name(kind), same, packed, expected, ok ? "OK" : "FAIL");
    return ok;
}

static int run_row_independent_pack_cases() {
    int failures = 0;
    for (add_operand_kind kind : { ADD_RESIDUAL, ADD_BIAS, ADD_BIAS_VIEW }) {
        failures += check_row_independent_pack(kind) ? 0 : 1;
    }
    return failures;
}

// true if the encoder's check fuses a few-row MUL_MAT with a same-shape residual, which is a weight if weight_res;
// the check compares Metal buffer ranges, so the tensors live in Metal buffers
static bool encoder_fuses_mul_mat_add(bool weight_res) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU));
    ggml_init_params params = { n_tensors*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(params);
    ggml_context * ctx_w = ggml_init(params);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_rows);
    ggml_tensor * mm  = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * add = ggml_add(ctx, mm, ggml_new_tensor_2d(weight_res ? ctx_w : ctx, GGML_TYPE_F32, n_m, n_rows));
    ggml_backend_buffer_t buffer  = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_t weights = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_init_params params_gf = { ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_gf = ggml_init(params_gf);
    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
    ggml_build_forward_expand(gf, add);

    const int idxs[] = { 0, 1 };
    int n_fused = 1;
    const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, 2, 0, GGML_METAL_FUSION_FULL, &n_fused);
    const bool fused = fusion != nullptr && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MAT_ADD;
    ggml_free(ctx_gf);

    ggml_backend_buffer_free(weights);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx_w);
    ggml_free(ctx);
    return fused;
}

// the encoder may fuse only what the reorder packs, so it must leave a same-shape residual alone when it is a weight
static bool check_encoder_skips_weight_residual() {
    const bool fuses_residual = encoder_fuses_mul_mat_add(false);
    const bool fuses_weight   = encoder_fuses_mul_mat_add(true);
    const bool ok = fuses_residual && !fuses_weight;
    std::printf("encoder fuses MUL_MAT+ADD of a residual %d (expected 1), of a weight %d (expected 0): %s\n",
        fuses_residual, fuses_weight, ok ? "OK" : "FAIL");
    return ok;
}

static ggml_context * graph_ctx() {
    ggml_init_params params = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    return ggml_init(params);
}

static void expand_all(ggml_cgraph * graph, const std::vector<ggml_tensor *> & outputs) {
    for (ggml_tensor * t : outputs) {
        ggml_build_forward_expand(graph, t);
    }
}

// the graph of outputs in build order, reordered for a device that fuses MUL_MAT+ADD
static ggml_cgraph * optimized_graph(ggml_context * ctx, const std::vector<ggml_tensor *> & outputs) {
    ggml_cgraph * graph = ggml_new_graph(ctx);
    expand_all(graph, outputs);
    ggml_graph_optimize(graph);
    return graph;
}

// the position of t among the nodes the encoder runs (views are skipped), -1 if absent
static int encoded_index(ggml_cgraph * graph, const ggml_tensor * t) {
    int res = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == t) {
            return res;
        }
        res += ggml_op_is_empty(node->op) ? 0 : 1;
    }
    return -1;
}

// true if the encoder runs the nodes back to back in this order, so they fuse
static bool encoded_in_a_row(ggml_cgraph * graph, const std::vector<ggml_tensor *> & nodes) {
    const int first = encoded_index(graph, nodes[0]);
    for (size_t j = 1; j < nodes.size(); ++j) {
        if (encoded_index(graph, nodes[j]) != first + (int) j) {
            return false;
        }
    }
    return true;
}

static bool report_reader(const char * name, bool packed, bool reader_after) {
    const bool ok = packed && reader_after;
    std::printf("%s: packed %d, reader after the write %d (expected 1, 1): %s\n", name, packed, reader_after, ok ? "OK" : "FAIL");
    return ok;
}

// x feeds a MUL_MAT+ADD pack chained with RMS_NORM+MUL, and c reads the residual sum h, an output inside the pack
static bool check_chained_pack_reader() {
    ggml_context * ctx = graph_ctx();
    ggml_tensor * x  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_rows), scale);
    ggml_tensor * mm = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * h  = ggml_add(ctx, mm, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_m, n_rows));
    ggml_tensor * n  = ggml_rms_norm(ctx, h, norm_eps);
    ggml_tensor * m  = ggml_mul(ctx, n, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_m));
    ggml_tensor * c  = ggml_scale(ctx, h, scale);

    ggml_cgraph * graph = optimized_graph(ctx, { m, c });
    const bool packed = encoded_in_a_row(graph, { mm, h, n, m });
    const bool after  = encoded_index(graph, c) > encoded_index(graph, h);
    ggml_free(ctx);

    return report_reader("reader of a chained MUL_MAT+ADD sum", packed, after);
}

static void fill_f32_tensor(ggml_tensor * t, float val) {
    std::vector<float> buf(ggml_nelements(t), val);
    ggml_backend_tensor_set(t, buf.data(), 0, sizeof(float) * buf.size());
}

static bool device_supports_graph(ggml_backend_dev_t bdev, ggml_cgraph * gf) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (!ggml_op_is_empty(node->op) && !ggml_backend_dev_supports_op(bdev, node)) {
            return false;
        }
    }
    return true;
}

static bool graph_has_fusion(ggml_cgraph * gf, ggml_metal_fusion_id want) {
    std::vector<int> idxs;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_op_is_empty(ggml_graph_node(gf, i)->op)) {
            idxs.push_back(i);
        }
    }
    for (size_t i = 0; i < idxs.size(); ++i) {
        int n_fused = 1;
        const ggml_metal_fusion * fusion =
            ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), (int) i, GGML_METAL_FUSION_FULL, &n_fused);
        if (fusion != nullptr && ggml_metal_fusion_get_id(fusion) == want) {
            return true;
        }
    }
    return false;
}

static int run_adversarial_inkling_fusion_cases() {
    ggml_backend_t dev = ggml_backend_metal_init();
    if (!dev) {
        std::printf("adversarial_inkling_fusion: Metal device unavailable, skipping runtime checks\n");
        return 0;
    }
    ggml_backend_dev_t bdev = ggml_backend_get_device(dev);

    int failures = 0;

    // 1. Eliminated-operand reuse probes across ADD+SCALE(+ADD), LOOP_CTRL_TANH, and SiTU
    for (int which = 0; which < 7; ++which) {
        ggml_context * c = ggml_init({ 1024 * 1024, nullptr, true });
        ggml_cgraph  * gf = ggml_new_graph(c);
        auto mk = [&]() { return ggml_new_tensor_1d(c, GGML_TYPE_F32, 128); };
        ggml_tensor * a = mk();
        ggml_tensor * b = mk();
        ggml_tensor * g = mk();
        ggml_tensor * m = mk();
        ggml_tensor * y = nullptr;
        float ref = 0.0f;

        if (which < 3) {
            ggml_tensor * s = ggml_add(c, a, b);
            ggml_tensor * p = ggml_scale(c, s, 2.0f);
            y = ggml_add(c, p, which == 0 ? g : (which == 1 ? s : p));
            ref = 10.0f + (which == 0 ? 1.0f : (which == 1 ? 5.0f : 10.0f));
        } else if (which == 3 || which == 4) {
            // which==3 reuses eliminated r as msg; which==4 uses independent external m
            ggml_tensor * f    = ggml_tanh(c, b);
            ggml_tensor * r    = ggml_sub(c, a, ggml_mul(c, f, a));
            ggml_tensor * gain = ggml_tanh(c, g);
            ggml_tensor * msg  = (which == 3) ? r : m;
            y = ggml_add(c, r, ggml_mul(c, gain, msg));
            const float rv = 2.0f - 2.0f * tanhf(3.0f);
            ref = rv + tanhf(1.0f) * (which == 3 ? rv : 4.0f);
        } else {
            // which==5 reuses eliminated h as up; which==6 uses independent external b
            ggml_tensor * h   = ggml_scale(c, ggml_tanh(c, ggml_scale(c, a, 0.5f)), 2.0f);
            ggml_tensor * z   = ggml_mul(c, h, ggml_sigmoid(c, a));
            ggml_tensor * src = (which == 5) ? h : b;
            ggml_tensor * u   = ggml_scale(c, ggml_tanh(c, ggml_scale(c, src, 0.25f)), 4.0f);
            y = ggml_mul(c, z, u);
            const float hv = tanhf(1.0f) * 2.0f;
            const float uv = 4.0f * tanhf(0.25f * (which == 5 ? hv : 3.0f));
            ref = (hv / (1.0f + expf(-2.0f))) * uv;
        }

        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        if (!device_supports_graph(bdev, gf)) {
            std::printf("adversarial_probe[%d]: unsupported op on Metal device, skipping compute\n", which);
            ggml_free(c);
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, dev);
        ggml_backend_buffer_clear(buf, 0);
        fill_f32_tensor(a, 2.0f);
        fill_f32_tensor(b, 3.0f);
        fill_f32_tensor(g, 1.0f);
        fill_f32_tensor(m, 4.0f);

        const ggml_status rc = ggml_backend_graph_compute(dev, gf);
        float actual = 0.0f;
        ggml_backend_tensor_get(y, &actual, 0, sizeof(float));
        const bool ok = (rc == GGML_STATUS_SUCCESS) && std::isfinite(actual) && std::fabs(actual - ref) < 1e-4f;
        std::printf("adversarial_probe[%d]: got=%.8f ref=%.8f %s\n", which, actual, ref, ok ? "OK" : "FAIL");
        if (!ok) {
            ++failures;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }

    // 2. SHORTCONV_RES stride validation, ATTN_RES reshaping CONT validation, and L2_NORM+SCALE 1e38f boundary
    for (int mode = 0; mode < 6; ++mode) {
        ggml_context * c  = ggml_init({ 2 << 20, nullptr, true });
        ggml_cgraph  * gf = ggml_new_graph(c);
        auto mat = [&](int64_t n0, int64_t n1, int64_t n2 = 1) {
            return ggml_new_tensor_3d(c, GGML_TYPE_F32, n0, n1, n2);
        };
        const int C = 128;
        ggml_tensor * y     = nullptr;
        ggml_tensor * a     = nullptr;
        ggml_tensor * b     = nullptr;
        ggml_tensor * cur   = nullptr;
        ggml_tensor * w     = nullptr;
        ggml_tensor * state = nullptr;

        if (mode <= 1) {
            a     = mat(3, C);
            b     = mat(1, C);
            cur   = mat(C, 1);
            w     = mat(4, C);
            state = mat(3 * C, 1);
            ggml_tensor * x    = ggml_concat(c, a, b, 0);
            ggml_tensor * last = ggml_view_3d(c, x, 3, C, 1, (mode ? 3 : 4) * sizeof(float), x->nb[2], sizeof(float));
            ggml_tensor * cell = ggml_view_2d(c, state, 3 * C, 1, state->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_cpy(c, last, cell));
            ggml_tensor * conv = ggml_reshape_2d(c, ggml_ssm_conv(c, x, w), C, 1);
            y = ggml_scale(c, ggml_add(c, cur, conv), 0.5f);
        } else if (mode <= 3) {
            a = mat(64, 4, 2);
            b = mat(64, 3, 2);
            ggml_tensor * scores = ggml_soft_max(c, ggml_mul_mat(c, a, b));
            ggml_build_forward_expand(gf, scores);
            ggml_tensor * tr   = ggml_transpose(c, a);
            ggml_tensor * cont = (mode == 2) ? ggml_cont(c, tr) : ggml_cont_3d(c, tr, 4, 128, 1);
            y = ggml_mul_mat(c, cont, scores);
        } else {
            a = mat(C, 1);
            y = ggml_scale(c, ggml_l2_norm(c, a, 1e-6f), mode == 4 ? 2.0f : 1e38f);
        }

        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, dev);
        ggml_backend_buffer_clear(buf, 0);
        bool pred_ok = true;
        if (mode <= 3) {
            const ggml_metal_fusion_id want = mode <= 1 ? GGML_METAL_FUSION_SHORTCONV_RES : GGML_METAL_FUSION_ATTN_RES;
            const bool expect_fused = (mode == 0 || mode == 2);
            const bool got_fused = graph_has_fusion(gf, want);
            pred_ok = (got_fused == expect_fused);
            if (!pred_ok) {
                std::printf("adversarial_state[%d]: fusion predicate got=%d expected=%d FAIL\n",
                    mode, got_fused, expect_fused);
                ++failures;
            }
        }
        if (!device_supports_graph(bdev, gf)) {
            std::printf("adversarial_state[%d]: predicate=%s (skipping simdgroup compute on paravirtual GPU)\n",
                mode, pred_ok ? "OK" : "FAIL");
            ggml_backend_buffer_free(buf);
            ggml_free(c);
            continue;
        }
        if (mode <= 1) {
            fill_f32_tensor(a, 1.0f);
            fill_f32_tensor(b, 2.0f);
            fill_f32_tensor(cur, 3.0f);
            fill_f32_tensor(w, 1.0f);
        } else if (mode <= 3) {
            fill_f32_tensor(a, 1.0f);
            fill_f32_tensor(b, 0.0f);
        } else {
            const float s = 0.25f;
            ggml_backend_tensor_set(a, &s, 0, sizeof(float));
        }

        const ggml_status rc = ggml_backend_graph_compute(dev, gf);
        ggml_tensor * target = state ? state : y;
        std::vector<float> data(ggml_nelements(target));
        ggml_backend_tensor_get(target, data.data(), 0, sizeof(float) * data.size());

        int bad = 0;
        for (size_t i = 0; i < data.size(); ++i) {
            float ref = 0.0f;
            if (mode <= 1) {
                ref = (((i / 3 * (mode ? 3 : 4) + i % 3 + 1) % 4) == 3) ? 2.0f : 1.0f;
            } else if (mode <= 3) {
                ref = 1.0f;
            } else {
                ref = (i > 0) ? 0.0f : (mode == 4 ? 2.0f : 1e38f);
            }
            if (!std::isfinite(data[i]) || std::fabs(data[i] - ref) > 1e-4f * std::max(1.0f, ref)) {
                ++bad;
            }
        }
        const bool ok = (rc == GGML_STATUS_SUCCESS) && (bad == 0);
        std::printf("adversarial_state[%d]: bad=%d/%zu %s\n", mode, bad, data.size(), ok ? "OK" : "FAIL");
        if (!ok) {
            ++failures;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }

    // 3. In-place intermediate view_src mutation, chained views, and L2_NORM+SCALE 1e-30f underflow (vec4 + scalar)
    for (int mode = 0; mode < 12; ++mode) {
        ggml_context * c  = ggml_init({ 2 << 20, nullptr, true });
        ggml_cgraph  * gf = ggml_new_graph(c);
        auto mat = [&](int64_t n0, int64_t n1, int64_t n2 = 1) {
            return ggml_new_tensor_3d(c, GGML_TYPE_F32, n0, n1, n2);
        };
        const int C = 128;
        ggml_tensor * y     = nullptr;
        ggml_tensor * a     = nullptr;
        ggml_tensor * b     = nullptr;
        ggml_tensor * cur   = nullptr;
        ggml_tensor * w     = nullptr;
        ggml_tensor * state = nullptr;
        ggml_tensor * cell  = nullptr;

        if (mode < 6 || mode == 11) {
            state = mat(4 * C + 4, 1);
            a     = (mode < 2) ? mat(3, C) : ggml_view_2d(c, state, 3, C, (mode == 4 ? 4 : 3) * sizeof(float), sizeof(float));
            b     = mat(1, C);
            cur   = mat(C, 1);
            w     = mat(4, C);
            ggml_tensor * x    = ggml_concat(c, a, b, 0);
            ggml_tensor * last = ggml_view_3d(c, x, 3, C, 1, 16, x->nb[2], sizeof(float));
            cell = ggml_view_2d(c, state, 3 * C, 1, state->nb[1], (mode == 3 ? 8 : 4));
            ggml_build_forward_expand(gf, ggml_cpy(c, last, cell));
            ggml_tensor * conv   = ggml_reshape_2d(c, ggml_ssm_conv(c, x, w), C, 1);
            ggml_tensor * sum    = (mode == 1 || mode == 5 || mode == 11) ? ggml_add_inplace(c, cur, conv) : ggml_add(c, cur, conv);
            ggml_tensor * scaled = ggml_scale(c, sum, 0.5f);
            y = (mode == 11) ? scaled : ggml_add(c, scaled, cur);
            if (mode == 11) {
                ggml_set_output(cur);
            }
        } else if (mode < 9) {
            a = mat(mode == 7 ? 127 : C, 1);
            y = ggml_scale(c, ggml_l2_norm(c, a, 1e-6f), mode == 8 ? 1e38f : 1e-30f);
        } else {
            a = mat(C, 1);
            b = mat(C, 1);
            ggml_tensor * s  = ggml_add(c, a, b);
            ggml_tensor * p  = ggml_scale(c, s, 2.0f);
            ggml_tensor * v  = ggml_view_1d(c, mode == 9 ? s : p, C, 0);
            ggml_tensor * vv = ggml_view_1d(c, v, C, 0);
            y = ggml_add(c, p, vv);
        }

        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, dev);
        ggml_backend_buffer_clear(buf, 0);
        bool pred_ok = true;
        if (mode < 6 || mode == 11) {
            const bool expect_fused = (mode == 0 || mode == 2);
            const bool got_fused = graph_has_fusion(gf, GGML_METAL_FUSION_SHORTCONV_RES);
            pred_ok = (got_fused == expect_fused);
            if (!pred_ok) {
                std::printf("adversarial_edge[%d]: fusion predicate got=%d expected=%d FAIL\n",
                    mode, got_fused, expect_fused);
                ++failures;
            }
        }
        if (!device_supports_graph(bdev, gf)) {
            std::printf("adversarial_edge[%d]: predicate=%s (skipping simdgroup compute on paravirtual GPU)\n",
                mode, pred_ok ? "OK" : "FAIL");
            ggml_backend_buffer_free(buf);
            ggml_free(c);
            continue;
        }
        if (mode < 6 || mode == 11) {
            if (mode < 2) {
                fill_f32_tensor(a, 1.0f);
            } else {
                fill_f32_tensor(state, 1.0f);
            }
            fill_f32_tensor(b, 2.0f);
            fill_f32_tensor(cur, 3.0f);
            fill_f32_tensor(w, 1.0f);
        } else if (mode < 9) {
            const float s = (mode == 8) ? 0.25f : 1e18f;
            ggml_backend_tensor_set(a, &s, 0, sizeof(float));
        } else {
            fill_f32_tensor(a, 2.0f);
            fill_f32_tensor(b, 3.0f);
        }

        const ggml_status rc = ggml_backend_graph_compute(dev, gf);
        std::vector<float> data(ggml_nelements(y));
        ggml_backend_tensor_get(mode == 11 ? cur : y, data.data(), 0, sizeof(float) * data.size());

        const float ref = (mode == 11) ? 8.0f :
            (mode < 6) ? ((mode == 1 || mode == 5) ? 12.0f : 7.0f) :
            (mode < 8) ? 1e-30f :
            (mode == 8) ? 1e38f :
            (mode == 9) ? 15.0f : 20.0f;
        int bad = 0;
        for (size_t i = 0; i < data.size(); ++i) {
            const float goal = (mode >= 6 && mode < 9 && i > 0) ? 0.0f : ref;
            if (!std::isfinite(data[i]) || std::fabs(data[i] - goal) > 1e-5f * std::fabs(goal)) {
                ++bad;
            }
        }
        int cell_bad = 0;
        if (cell) {
            std::vector<float> mem(3 * C);
            ggml_backend_tensor_get(cell, mem.data(), 0, sizeof(float) * mem.size());
            for (size_t j = 0; j < mem.size(); ++j) {
                cell_bad += (mem[j] != ((j % 3 == 2) ? 2.0f : 1.0f)) ? 1 : 0;
            }
        }
        const bool ok = (rc == GGML_STATUS_SUCCESS) && (bad == 0) && (cell_bad == 0);
        std::printf("adversarial_edge[%d]: bad=%d/%zu cell_bad=%d %s\n", mode, bad, data.size(), cell_bad, ok ? "OK" : "FAIL");
        if (!ok) {
            ++failures;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }

    ggml_backend_free(dev);
    return failures;
}

int main() {
    const std::vector<device_case> devices = {
        { "native simdgroup matrices",       true,  true },
        { "probed or no simdgroup matrices", false, true },
    };
    const int failures = run_pack_cases(devices) + (check_chained_pack_reader() ? 0 : 1) + run_row_independent_pack_cases() +
        (check_encoder_skips_weight_residual() ? 0 : 1) + run_adversarial_inkling_fusion_cases();

    return failures == 0 ? 0 : 1;
}
