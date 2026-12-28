#include "../src/llama-graph.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <string>

// Host-memory fake devices deliberately mirror CUDA's foreign preallocated
// source refusal. No CUDA, model loading or inference is involved. The real
// ggml scheduler distributes the graph and copies between these mock buffers.
struct mock_block { void * raw; void * aligned; };

struct device {
    ggml_backend_device dev{};
    ggml_backend_buffer_type buft{};
    ggml_backend backend{};
    const char * name;
    bool cpu;
    bool fail = false;
    int buffers = 0;
    int computes = 0;
    device(const char * name_, bool cpu_) : name(name_), cpu(cpu_) {
        dev.context = this;
        dev.iface.get_name = [](ggml_backend_dev_t d) { return static_cast<device *>(d->context)->name; };
        dev.iface.get_type = [](ggml_backend_dev_t d) {
            return static_cast<device *>(d->context)->cpu ? GGML_BACKEND_DEVICE_TYPE_CPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        dev.iface.get_props = [](ggml_backend_dev_t, ggml_backend_dev_props * p) { *p = {}; };
        dev.iface.get_buffer_type = [](ggml_backend_dev_t d) { return &static_cast<device *>(d->context)->buft; };
        dev.iface.supports_buft = [](ggml_backend_dev_t d, ggml_backend_buffer_type_t b) { return d == b->device; };
        // Same safety shape as CUDA; stricter about CPU foreign buffers for the test.
        dev.iface.supports_op = [](ggml_backend_dev_t d, const ggml_tensor * op) {
            for (auto * src : op->src) {
                if (src && src->buffer && ggml_backend_buffer_get_type(src->buffer)->device != d) {
                    return false;
                }
            }
            return true;
        };
        buft.device = &dev;
        buft.context = this;
        buft.iface.get_name = [](ggml_backend_buffer_type_t b) { return static_cast<device *>(b->context)->name; };
        buft.iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 64; };
        buft.iface.is_host = [](ggml_backend_buffer_type_t b) { return static_cast<device *>(b->context)->cpu; };
        buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t b, size_t n) -> ggml_backend_buffer_t {
            auto * d = static_cast<device *>(b->context);
            if (d->fail) return nullptr;
            const size_t size = std::max<size_t>(64, n);
            auto * raw = std::malloc(size + 63);
            if (!raw) return nullptr;
            auto * block = new (std::nothrow) mock_block{raw, reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(raw) + 63) & ~uintptr_t(63))};
            if (!block) { std::free(raw); return nullptr; }
            std::memset(block->aligned, 0, size);
            ++d->buffers;
            ggml_backend_buffer_i iface{};
            iface.free_buffer = [](ggml_backend_buffer_t buf) {
                --static_cast<device *>(buf->buft->context)->buffers;
                auto * block = static_cast<mock_block *>(buf->context);
                std::free(block->raw);
                delete block;
            };
            iface.get_base = [](ggml_backend_buffer_t buf) { return static_cast<mock_block *>(buf->context)->aligned; };
            iface.set_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t off, size_t n) {
                std::memcpy(static_cast<char *>(t->data) + off, data, n);
            };
            iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t n) {
                std::memcpy(data, static_cast<const char *>(t->data) + off, n);
            };
            iface.clear = [](ggml_backend_buffer_t buf, uint8_t x) { std::memset(static_cast<mock_block *>(buf->context)->aligned, x, buf->size); };
            return ggml_backend_buffer_init(b, iface, block, n);
        };
        backend.device = &dev;
        backend.context = this;
        backend.iface.get_name = [](ggml_backend_t b) { return static_cast<device *>(b->context)->name; };
        backend.iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * g) {
            auto * d = static_cast<device *>(b->context);
            ++d->computes;
            for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
                auto * n = ggml_graph_node(g, i);
                if (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_NONE) continue;
                // Scheduler must have moved all actual inputs before dispatch.
                GGML_ASSERT(d->dev.iface.supports_op(&d->dev, n));
                if (n->op == GGML_OP_SET_ROWS) {
                    auto * src = n->src[0]; auto * idx = n->src[1];
                    GGML_ASSERT(idx->type == GGML_TYPE_I64 && src->type == n->type && src->ne[1] == 1);
                    int64_t row; std::memcpy(&row, idx->data, sizeof(row));
                    GGML_ASSERT(row >= 0 && row < n->ne[1]);
                    std::memcpy(static_cast<char *>(n->data) + row*n->nb[1], src->data, src->nb[1]);
                    continue;
                }
                GGML_ASSERT(n->op == GGML_OP_CPY || n->op == GGML_OP_CONT);
                auto * src = n->src[0];
                GGML_ASSERT(n->type == src->type && ggml_nelements(n) == ggml_nelements(src));
                const size_t sz = ggml_element_size(n);
                auto offset = [](const ggml_tensor * t, int64_t flat) {
                    size_t off = 0;
                    for (int i = 0; i < GGML_MAX_DIMS; ++i) { off += (flat % t->ne[i])*t->nb[i]; flat /= t->ne[i]; }
                    return off;
                };
                for (int64_t j = 0; j < ggml_nelements(n); ++j) {
                    std::memmove(static_cast<char *>(n->data) + offset(n, j), static_cast<const char *>(src->data) + offset(src, j), sz);
                }
            }
            return GGML_STATUS_SUCCESS;
        };
    }
};

static ggml_context_ptr make_ctx() {
    return ggml_context_ptr(ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true}));
}

static void transfer(device & a, device & b, device & host, bool reverse, int from, int to, ggml_type type, bool legacy) {
    std::array<device *, 3> devices{&a, &b, &host};
    auto * src_dev = devices[from];
    auto * dst_dev = devices[to];
    dory2_share::buffers owners;
    auto * src_owner = owners.make(&src_dev->buft, 4, type, 4, 1);
    auto * dst_owner = owners.make(&dst_dev->buft, 4, type, 8, 1);
    GGML_ASSERT(owners.allocate());
    GGML_ASSERT(dory2_share::buffer_type(src_owner) == &src_dev->buft);
    GGML_ASSERT(dory2_share::buffer_type(dst_owner) == &dst_dev->buft);
    ggml_set_name(src_owner, "dory2_share_r_1");
    ggml_set_name(dst_owner, "cache_r_l1");
    const size_t n = ggml_nbytes(src_owner);
    std::array<uint8_t, 32> bytes{}, original{}, after{};
    for (size_t i = 0; i < n; ++i) bytes[i] = uint8_t(i + 7);
    std::fill(original.begin(), original.end(), 0xA5);
    ggml_backend_tensor_set(src_owner, bytes.data(), 0, n);
    ggml_backend_tensor_set(dst_owner, original.data(), 0, 2*n);
    auto ctx = make_ctx();
    auto * dst_view = ggml_view_1d(ctx.get(), dst_owner, 4, n);
    GGML_ASSERT(dory2_share::buffer_type(dst_view) == &dst_dev->buft);
    ggml_backend_t backs[] = { &devices[reverse ? 1 : 0]->backend, &devices[reverse ? 0 : 1]->backend, &host.backend };
    ggml_backend_buffer_type_t bufts[] = { &devices[reverse ? 1 : 0]->buft, &devices[reverse ? 0 : 1]->buft, &host.buft };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backs, bufts, 3, 64, false, false));
    auto * copy = legacy ? ggml_cpy(ctx.get(), src_owner, dst_view) : dory2_share::copy(ctx.get(), sched.get(), src_owner, dst_view);
    if (from == to) {
        GGML_ASSERT(copy->src[0] == src_owner);
    } else if (!legacy) {
        GGML_ASSERT(copy->src[0]->op == GGML_OP_CONT && copy->src[0]->buffer == nullptr);
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), copy->src[0]) == &src_dev->backend);
    }
    auto * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    ggml_build_forward_expand(graph, copy);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), copy) == &dst_dev->backend);
    ggml_backend_tensor_get(dst_owner, after.data(), 0, 2*n);
    GGML_ASSERT(std::memcmp(after.data(), original.data(), n) == 0);
    GGML_ASSERT(std::memcmp(after.data()+n, bytes.data(), n) == 0);
}

static void strided_import(device & a, device & b, device & host, bool reverse) {
    // Simulate imported recurrent state with offset/strided padded views, both
    // transfer directions and a cancellation after the copy. No model.
    llama_dory2_input_share_cache cache;
    auto * src = cache.storage.make(&a.buft, 4, GGML_TYPE_F32, 4, 3);
    auto * dst = cache.storage.make(&b.buft, 4, GGML_TYPE_F32, 4, 3);
    GGML_ASSERT(cache.storage.allocate());
    cache.input_r = {src}; cache.input_s = {dst}; cache.allocated = true;
    cache.recording = true; cache.armed = true; cache.n_cached = 2;
    cache.seq_id = 7; cache.base_pos = 11; cache.tokens = {1, 2};
    std::array<float, 12> input{}, initial{}, actual{};
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(i+1);
    initial.fill(-7.f);
    ggml_backend_tensor_set(src, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set(dst, initial.data(), 0, sizeof(initial));
    auto ctx = make_ctx();
    auto * view_src = ggml_view_2d(ctx.get(), src, 2, 2, src->nb[1], sizeof(float));
    auto * view_dst = ggml_view_2d(ctx.get(), dst, 2, 2, dst->nb[1], 2*sizeof(float));
    ggml_backend_t backs[] = { &a.backend, &b.backend, &host.backend };
    ggml_backend_buffer_type_t bufts[] = { &a.buft, &b.buft, &host.buft };
    if (reverse) { std::swap(backs[0], backs[1]); std::swap(bufts[0], bufts[1]); }
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backs, bufts, 3, 64, false, false));
    auto * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    auto * copy = dory2_share::copy(ctx.get(), sched.get(), view_src, view_dst);
    ggml_build_forward_expand(graph, copy);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(dst, actual.data(), 0, sizeof(actual));
    initial[2]=input[1]; initial[3]=input[2]; initial[6]=input[5]; initial[7]=input[6];
    GGML_ASSERT(actual == initial);
    // Production cancellation/reset calls disarm(). It must clear sequence state
    // without replacing share buffers, preserving their owners for the next begin.
    cache.disarm();
    GGML_ASSERT(cache.allocated && !cache.recording && !cache.armed && cache.seq_id == -1 && cache.base_pos == -1 && cache.n_cached == 0 && cache.tokens.empty());
    GGML_ASSERT(cache.input_r[0] == src && cache.input_s[0] == dst && dory2_share::buffer_type(src) == &a.buft && dory2_share::buffer_type(dst) == &b.buft);
    // Reuse the same storage after cancellation; reset scheduler then grow the
    // transferred view to a full tensor. The completed prior graph is not reused.
    cache.recording = true; cache.seq_id = 9; cache.base_pos = 21;
    ggml_backend_sched_reset(sched.get());
    auto next_ctx = make_ctx();
    auto * next = ggml_new_graph_custom(next_ctx.get(), 64, false);
    auto * next_copy = dory2_share::copy(next_ctx.get(), sched.get(), src, dst);
    ggml_build_forward_expand(next, next_copy);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), next) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(dst, actual.data(), 0, sizeof(actual));
    GGML_ASSERT(actual == input);
    cache.disarm();
}

static void record_rows(device & a, device & b, device & host, bool reverse) {
    dory2_share::buffers storage;
    auto * src = storage.make(&a.buft, 4, GGML_TYPE_F32, 4, 1);
    auto * dst = storage.make(&b.buft, 4, GGML_TYPE_F32, 4, 3);
    GGML_ASSERT(storage.allocate());
    std::array<float,4> input{{1,2,3,4}}; std::array<float,12> store{}, out{}; store.fill(-8.f);
    ggml_backend_tensor_set(src,input.data(),0,sizeof(input));
    ggml_backend_tensor_set(dst,store.data(),0,sizeof(store));
    auto ctx=make_ctx();
    auto * col=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I64,1); ggml_set_input(col);
    ggml_backend_t backs[] = { &a.backend, &b.backend, &host.backend };
    ggml_backend_buffer_type_t bufts[] = { &a.buft, &b.buft, &host.buft };
    if (reverse) { std::swap(backs[0], backs[1]); std::swap(bufts[0], bufts[1]); }
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backs,bufts,3,64,false,false));
    auto * source = dory2_share::stage_source(ctx.get(),sched.get(),src,dst);
    auto * op=ggml_set_rows(ctx.get(),dst,source,col);
    auto * graph=ggml_new_graph_custom(ctx.get(),64,false);ggml_build_forward_expand(graph,op);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(),graph));
    const int64_t row=1;ggml_backend_tensor_set(col,&row,0,sizeof(row));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(),graph)==GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(dst,out.data(),0,sizeof(out));
    std::copy(input.begin(),input.end(),store.begin()+4);GGML_ASSERT(store==out);
}

int main(int argc, char ** argv) {
    device a("mock-CUDA0", false), b("mock-CUDA1", false), host("mock-CPU", true);
    if (argc == 2 && std::string(argv[1]) == "--red") {
        // Exact old layout: output-owned share on device1, recurrent view on device0.
        transfer(a, b, host, false, 1, 0, GGML_TYPE_F32, true);
        std::fprintf(stderr, "old direct cross-device CPY unexpectedly accepted\n");
        return 1;
    }
    // Both orderings, both directions, host offload disabled (CPU cache) and
    // enabled (device cache), same-owner paths and three raw state types.
    for (bool reverse : {false, true}) {
        for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
            for (int src = 0; src < 3; ++src) {
                for (int dst = 0; dst < 3; ++dst) transfer(a, b, host, reverse, src, dst, type, false);
            }
        }
    }
    strided_import(a, b, host, false);
    strided_import(b, a, host, true);
    record_rows(a, b, host, false);
    record_rows(b, a, host, true);
    GGML_ASSERT(a.buffers == 0 && b.buffers == 0 && host.buffers == 0);
    // Role allocation follows actual backed cache views, including different K/V
    // devices and a CPU fallback, rather than a guessed model output device.
    {
        dory2_share::buffers backing, share;
        auto * r = backing.make(&a.buft, 8, GGML_TYPE_F32, 4, 1);
        auto * k = backing.make(&b.buft, 8, GGML_TYPE_F32, 4, 1);
        auto * s = backing.make(&a.buft, 8, GGML_TYPE_F32, 4, 1);
        auto * v = backing.make(&host.buft, 8, GGML_TYPE_F32, 4, 1);
        GGML_ASSERT(backing.allocate());
        auto ctx = make_ctx();
        auto * r_view = ggml_view_1d(ctx.get(), r, 4, 0);
        auto * k_view = ggml_view_1d(ctx.get(), k, 4, 0);
        auto * v_view = ggml_view_1d(ctx.get(), v, 4, 0);
        auto * rr = share.make_like(r_view, 8, GGML_TYPE_F32, 4, 1);
        auto * ss = share.make_like(s, 8, GGML_TYPE_F32, 4, 1);
        auto * kk = share.make_like(k_view, 8, GGML_TYPE_F32, 4, 1);
        auto * vv = share.make_like(v_view, 8, GGML_TYPE_F32, 4, 1);
        GGML_ASSERT(!share.make_like(nullptr, 8, GGML_TYPE_F32, 4, 1));
        GGML_ASSERT(share.allocate());
        GGML_ASSERT(dory2_share::buffer_type(rr) == &a.buft && dory2_share::buffer_type(ss) == &a.buft);
        GGML_ASSERT(dory2_share::buffer_type(kk) == &b.buft && dory2_share::buffer_type(vv) == &host.buft);
        GGML_ASSERT(share.groups.size() == 3);
    }
    GGML_ASSERT(a.buffers == 0 && b.buffers == 0 && host.buffers == 0);
    // Partial allocation cleanup is transactional at storage lifetime; no
    // tensor pointers are published by production allocator before allocate().
    {
        dory2_share::buffers owners;
        GGML_ASSERT(owners.make(&a.buft, 4, GGML_TYPE_F32, 4, 1));
        GGML_ASSERT(owners.make(&b.buft, 4, GGML_TYPE_F32, 4, 1));
        const bool a_first = std::less<ggml_backend_buffer_type_t>{}(&a.buft, &b.buft);
        auto & first = a_first ? a : b;
        auto & second = a_first ? b : a;
        second.fail = true;
        GGML_ASSERT(!owners.allocate());
        GGML_ASSERT(first.buffers == 1 && second.buffers == 0);
        second.fail = false;
    }
    GGML_ASSERT(a.buffers == 0 && b.buffers == 0 && host.buffers == 0);
    std::printf("Dory share placement PASS 54 synthetic scheduler transfers, three owners, three types, two orders; plus two strided import/cancel/reuse and two SET_ROWS fixtures and allocation rollback; no model/GPU\n");
}
