#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static size_t align_up(size_t x, size_t align) {
    return (x + align - 1) / align * align;
}

// allocate 1D F32 tensors of the given sizes into a buffer of the given buft
static ggml_backend_buffer_ptr alloc_tensors(ggml_context * ctx, ggml_backend_buffer_type_t buft, const std::vector<size_t> & ne, std::vector<ggml_tensor *> & tensors) {
    const size_t align = ggml_backend_buft_get_alignment(buft);

    tensors.clear();
    std::vector<size_t> sizes(ne.size());
    std::vector<size_t> offsets(ne.size());

    size_t total = 0;
    for (size_t i = 0; i < ne.size(); i++) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[i]);
        tensors.push_back(t);
        sizes[i]    = ggml_backend_buft_get_alloc_size(buft, t);
        offsets[i]  = align_up(total, align);
        total       = offsets[i] + sizes[i];
    }

    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, total));
    if (!buf) {
        return nullptr;
    }

    char * base = (char *) ggml_backend_buffer_get_base(buf.get());
    for (size_t i = 0; i < tensors.size(); i++) {
        if (ggml_backend_tensor_alloc(buf.get(), tensors[i], base + offsets[i]) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }
    }

    return buf;
}

static bool run_tensor_n_case(
        std::vector<ggml_tensor *> & tensors,
        const std::vector<size_t> & offsets,
        const std::vector<size_t> & sizes,
        const std::vector<size_t> & data_offsets) {
    const size_t n = tensors.size();

    std::vector<uint8_t> data(256, 0);
    std::vector<uint8_t> out(256, 0);

    for (size_t i = 0; i < n; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        memset(data.data() + data_offsets[i], (int) (0x40 + i*0x10), sizes[i]);
    }

    ggml_backend_tensor_set_n(tensors.data(), data.data(), offsets.data(), sizes.data(), data_offsets.data(), n);

    ggml_backend_tensor_get_n(tensors.data(), out.data(), offsets.data(), sizes.data(), data_offsets.data(), n);

    for (size_t i = 0; i < n; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        if (memcmp(data.data() + data_offsets[i], out.data() + data_offsets[i], sizes[i]) != 0) {
            return false;
        }
    }

    std::vector<uint8_t> slice(256, 0);
    for (size_t i = 0; i < n; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        memset(slice.data(), 0, slice.size());
        ggml_backend_tensor_get(tensors[i], slice.data(), offsets[i], sizes[i]);
        if (memcmp(slice.data(), data.data() + data_offsets[i], sizes[i]) != 0) {
            return false;
        }
    }

    return true;
}

// verify batched tensor set/get on a single buffer type
static bool test_tensor_n(ggml_backend_buffer_type_t buft) {
    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*32 + 1024;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    std::vector<ggml_tensor *> tensors;
    ggml_backend_buffer_ptr buf = alloc_tensors(ctx.get(), buft, { 3, 2, 4, 3, 6 }, tensors);
    if (!buf) {
        return false;
    }

    ggml_tensor * t0    = tensors[0];
    ggml_tensor * t1    = tensors[1];
    ggml_tensor * t2    = tensors[2];
    ggml_tensor * t3    = tensors[3];
    ggml_tensor * t_big = tensors[4];

    {
        std::vector<ggml_tensor *> batch = { t0, t1, t2, t0 };
        std::vector<size_t> offsets = { 0, 0, 0, 0 };
        std::vector<size_t> sizes = { 3*4, 2*4, 4*4, 0 };
        std::vector<size_t> data_offsets = { 0, 3*4, 5*4, 64 };

        if (!run_tensor_n_case(batch, offsets, sizes, data_offsets)) {
            return false;
        }
    }

    {
        std::vector<ggml_tensor *> batch = { t_big, t_big, t_big };
        std::vector<size_t> offsets = { 0, 8, 16 };
        std::vector<size_t> sizes = { 8, 8, 8 };
        std::vector<size_t> data_offsets = { 0, 8, 16 };

        if (!run_tensor_n_case(batch, offsets, sizes, data_offsets)) {
            return false;
        }
    }

    {
        std::vector<ggml_tensor *> batch = { t0, t3 };
        std::vector<size_t> offsets = { 0, 0 };
        std::vector<size_t> sizes = { 3*4, 3*4 };
        std::vector<size_t> data_offsets = { 0, 3*4 };

        if (!run_tensor_n_case(batch, offsets, sizes, data_offsets)) {
            return false;
        }
    }

    {
        uint8_t input[24], expected[128], out[128] = {};
        for (size_t i = 0; i < sizeof(input); i++) {
            input[i] = (uint8_t) (i + 1);
        }
        ggml_backend_tensor_set(t_big, input, 0, sizeof(input));

        // Verify scattered byte reads, including repeated source offsets.
        std::vector<ggml_tensor *> tensors(128, t_big);
        std::vector<size_t> offsets(128), sizes(128, 1), data_offsets(128);
        for (size_t i = 0; i < tensors.size(); i++) {
            offsets[i] = (i * 5) % sizeof(input);
            data_offsets[i] = i;
            expected[i] = input[offsets[i]];
        }

        ggml_backend_tensor_get_n(tensors.data(), out, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        if (memcmp(out, expected, sizeof(out)) != 0) {
            return false;
        }
    }

    {
        uint8_t expected[24], out[24] = {};
        memset(expected, 0x11, sizeof(expected));
        ggml_backend_tensor_set(t_big, expected, 0, sizeof(expected));

        // Verify memset of unaligned ranges, such as single F16 elements.
        const size_t ranges[][2] = { { 2, 2 }, { 1, 1 }, { 5, 2 }, { 9, 13 }, { 22, 2 } };
        for (const auto & range : ranges) {
            const uint8_t value = (uint8_t) (0xA0 + range[0]);
            memset(expected + range[0], value, range[1]);
            ggml_backend_tensor_memset(t_big, value, range[0], range[1]);
        }

        ggml_backend_tensor_get(t_big, out, 0, sizeof(out));
        if (memcmp(out, expected, sizeof(out)) != 0) {
            return false;
        }
    }

    {
        std::vector<ggml_tensor *> batch;
        ggml_backend_buffer_ptr scatter_buf = alloc_tensors(ctx.get(), buft, { 64 }, batch);
        if (!scatter_buf) {
            return false;
        }
        batch.resize(128, batch[0]);
        uint8_t input[32], expected[256], out[256];
        for (size_t i = 0; i < sizeof(input); i++) {
            input[i] = (uint8_t) (i + 1);
        }
        std::vector<size_t> offsets(batch.size()), sizes(batch.size(), 1), data_offsets(batch.size());
        for (bool overlap : { false, true }) {
            memset(expected, 0, sizeof(expected));
            ggml_backend_tensor_set(batch[0], expected, 0, sizeof(expected));
            for (size_t i = 0; i < batch.size(); i++) {
                offsets[i] = 2*((i*5) % batch.size()) + 1;
                data_offsets[i] = i % sizeof(input);
            }
            // Repeated sources are valid; overlapping destinations must retain copy order.
            if (overlap) {
                offsets.back() = offsets.front();
            }
            for (size_t i = 0; i < batch.size(); i++) {
                expected[offsets[i]] = input[data_offsets[i]];
            }
            ggml_backend_tensor_set_n(batch.data(), input, offsets.data(), sizes.data(), data_offsets.data(), batch.size());
            ggml_backend_tensor_get(batch[0], out, 0, sizeof(out));
            if (memcmp(out, expected, sizeof(out)) != 0) {
                return false;
            }
        }
    }

    {
        uint8_t expected[24], out[24] = {};
        memset(expected, 0x5A, sizeof(expected));

        // Verify that clear fills every byte with a nonzero value.
        ggml_backend_buffer_clear(buf.get(), 0x5A);

        ggml_backend_tensor_get(t_big, out, 0, sizeof(out));
        if (memcmp(out, expected, sizeof(out)) != 0) {
            return false;
        }
    }

    return true;
}

// verify batched tensor set/get and copy across two buffer types
static bool test_tensor_n_mixed_buft(ggml_backend_buffer_type_t buft) {
    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*16 + 2048;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * t0 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 3);
    ggml_tensor * t1 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
    ggml_tensor * t2 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    ggml_tensor * s0 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 3);
    ggml_tensor * s1 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
    ggml_tensor * s2 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);

    const size_t align0 = ggml_backend_buft_get_alignment(buft);
    const size_t sz_t0 = ggml_backend_buft_get_alloc_size(buft, t0);
    const size_t sz_t2 = ggml_backend_buft_get_alloc_size(buft, t2);
    const size_t buf0_size = align_up(sz_t0, align0) + sz_t2;

    ggml_backend_buffer_ptr buf0(ggml_backend_buft_alloc_buffer(buft, buf0_size));
    if (!buf0) {
        return false;
    }

    char * base0 = (char *) ggml_backend_buffer_get_base(buf0.get());
    if (ggml_backend_tensor_alloc(buf0.get(), t0, base0) != GGML_STATUS_SUCCESS) {
        return false;
    }
    char * p2 = base0 + align_up(sz_t0, align0);
    if (ggml_backend_tensor_alloc(buf0.get(), t2, p2) != GGML_STATUS_SUCCESS) {
        return false;
    }

    const size_t host_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
    std::vector<uint8_t> host(1024 + host_align, 0);
    uint8_t * host_ptr = (uint8_t *)(((uintptr_t)host.data() + host_align - 1) / host_align * host_align);
    ggml_backend_buffer_ptr buf1(ggml_backend_cpu_buffer_from_ptr(host_ptr, 1024));
    if (!buf1) {
        return false;
    }

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_buffer_get_type(buf1.get());
    const size_t align1 = ggml_backend_buft_get_alignment(cpu_buft);
    const size_t sz_t1 = ggml_backend_buft_get_alloc_size(cpu_buft, t1);
    const size_t sz_s0 = ggml_backend_buft_get_alloc_size(cpu_buft, s0);
    const size_t sz_s1 = ggml_backend_buft_get_alloc_size(cpu_buft, s1);

    char * base1 = (char *) ggml_backend_buffer_get_base(buf1.get());
    char * p = base1;
    if (ggml_backend_tensor_alloc(buf1.get(), t1, p) != GGML_STATUS_SUCCESS) {
        return false;
    }
    p += align_up(sz_t1, align1);
    if (ggml_backend_tensor_alloc(buf1.get(), s0, p) != GGML_STATUS_SUCCESS) {
        return false;
    }
    p += align_up(sz_s0, align1);
    if (ggml_backend_tensor_alloc(buf1.get(), s1, p) != GGML_STATUS_SUCCESS) {
        return false;
    }
    p += align_up(sz_s1, align1);
    if (ggml_backend_tensor_alloc(buf1.get(), s2, p) != GGML_STATUS_SUCCESS) {
        return false;
    }

    uint8_t src0[12], src1[8], src2[16];
    memset(src0, 0xA1, sizeof(src0));
    memset(src1, 0xB2, sizeof(src1));
    memset(src2, 0xC3, sizeof(src2));

    ggml_backend_tensor_set(s0, src0, 0, sizeof(src0));
    ggml_backend_tensor_set(s1, src1, 0, sizeof(src1));
    ggml_backend_tensor_set(s2, src2, 0, sizeof(src2));

    {
        std::vector<ggml_tensor *> batch = { t0, t1, t2 };
        std::vector<size_t> offsets = { 0, 0, 0 };
        std::vector<size_t> sizes = { sizeof(src0), sizeof(src1), sizeof(src2) };
        std::vector<size_t> data_offsets = { 0, sizeof(src0), sizeof(src0) + sizeof(src1) };

        if (!run_tensor_n_case(batch, offsets, sizes, data_offsets)) {
            return false;
        }
    }

    {
        std::vector<const ggml_tensor *> srcs = { s0, s1, s2 };
        std::vector<ggml_tensor *> dsts = { t0, t1, t2 };
        ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), srcs.size());

        const uint8_t * expected[3] = { src0, src1, src2 };
        const size_t sizes[3] = { sizeof(src0), sizeof(src1), sizeof(src2) };
        std::vector<uint8_t> out(64, 0);
        for (size_t i = 0; i < 3; i++) {
            memset(out.data(), 0, out.size());
            ggml_backend_tensor_get(dsts[i], out.data(), 0, sizes[i]);
            if (memcmp(out.data(), expected[i], sizes[i]) != 0) {
                return false;
            }
        }
    }

    return true;
}

// unified test set run on a single buffer type
static bool test_buft(ggml_backend_buffer_type_t buft) {
    return test_tensor_n(buft) && test_tensor_n_mixed_buft(buft);
}

//
// Mock buffer type
//
// Ad-hoc host-backed buffer type used to exercise the dispatch logic in
// ggml_backend_tensor_{set,get,copy}_n and ggml_backend_tensor_memset
// without relying on real backend hooks.
//

struct mock_config {
    bool memset;
    bool set_n;
    bool get_n;
    bool cpy_n;
    bool cpy_n_result;
    int  set_calls;
    int  set_n_calls;
    int  get_n_calls;
    int  cpy_n_calls;
};

static mock_config g_mock = {};

static void mock_config_reset(bool set_n, bool get_n, bool cpy_n, bool cpy_n_result) {
    g_mock.memset = true;
    g_mock.set_n = set_n;
    g_mock.get_n = get_n;
    g_mock.cpy_n = cpy_n;
    g_mock.cpy_n_result = cpy_n_result;
    g_mock.set_calls = 0;
    g_mock.set_n_calls = 0;
    g_mock.get_n_calls = 0;
    g_mock.cpy_n_calls = 0;
}

static void mock_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    free(buffer->context);
}

static void * mock_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static void mock_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    memset((char *) tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void mock_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    g_mock.set_calls++;
    memcpy((char *) tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void mock_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *) tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool mock_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;

    GGML_UNUSED(buffer);
}

static void mock_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static void mock_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    g_mock.set_n_calls++;
    for (size_t i = 0; i < n_tensors; i++) {
        memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
    }

    GGML_UNUSED(buffer);
}

static void mock_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    g_mock.get_n_calls++;
    for (size_t i = 0; i < n_tensors; i++) {
        memcpy(data[i], (const char *) tensors[i]->data + offsets[i], sizes[i]);
    }

    GGML_UNUSED(buffer);
}

static bool mock_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    g_mock.cpy_n_calls++;
    if (!g_mock.cpy_n_result) {
        return false;
    }
    for (size_t i = 0; i < n_tensors; i++) {
        memcpy(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]));
    }
    return true;

    GGML_UNUSED(buffer);
}

static const char * mock_buft_get_name(ggml_backend_buffer_type_t buft) {
    return "MOCK";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = malloc(size);
    if (data == NULL) {
        return NULL;
    }

    struct ggml_backend_buffer_i iface = {
        /* .free_buffer     = */ mock_buffer_free_buffer,
        /* .get_base        = */ mock_buffer_get_base,
        /* .init_tensor     = */ NULL,
        /* .memset_tensor   = */ NULL,
        /* .set_tensor      = */ mock_buffer_set_tensor,
        /* .get_tensor      = */ mock_buffer_get_tensor,
        /* .set_tensor_2d   = */ NULL,
        /* .get_tensor_2d   = */ NULL,
        /* .cpy_tensor      = */ mock_buffer_cpy_tensor,
        /* .clear           = */ mock_buffer_clear,
        /* .reset           = */ NULL,
        /* .set_tensor_n    = */ NULL,
        /* .get_tensor_n    = */ NULL,
        /* .cpy_tensor_n    = */ NULL,
    };
    if (g_mock.memset) iface.memset_tensor = mock_buffer_memset_tensor;
    if (g_mock.set_n) iface.set_tensor_n = mock_buffer_set_tensor_n;
    if (g_mock.get_n) iface.get_tensor_n = mock_buffer_get_tensor_n;
    if (g_mock.cpy_n) iface.cpy_tensor_n = mock_buffer_cpy_tensor_n;

    return ggml_backend_buffer_init(buft, iface, data, size);
}

static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    return 32;

    GGML_UNUSED(buft);
}

static bool mock_buft_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t mock_buft(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ mock_buft_get_name,
            /* .alloc_buffer     = */ mock_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ NULL,
            /* .get_alignment    = */ mock_buft_get_alignment,
            /* .get_max_size     = */ NULL,
            /* .get_alloc_size   = */ NULL,
            /* .get_alloc_size_n = */ NULL,
            /* .is_host          = */ mock_buft_is_host,
        },
        /* .device  = */ NULL,
        /* .context = */ NULL,
    };
    return &buft;
}

// verify that set_n/get_n route to the _n hook when installed and to the fallback otherwise
static bool test_mock_set_get_n(bool with_hooks) {
    mock_config_reset(with_hooks, with_hooks, false, true);

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*32 + 2048;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    std::vector<ggml_tensor *> tensors;
    ggml_backend_buffer_ptr buf = alloc_tensors(ctx.get(), mock_buft(), { 3, 2, 4 }, tensors);
    if (!buf) {
        return false;
    }

    const size_t sizes[3]     = { 3*4, 2*4, 4*4 };
    const size_t data_offs[3] = { 0, 3*4, 5*4 };
    size_t offsets[3]         = { 0, 0, 0 };
    std::vector<uint8_t> data(64, 0), out(64, 0);

    for (size_t i = 0; i < 3; i++) {
        memset(data.data() + data_offs[i], (int) (0x40 + i*0x10), sizes[i]);
    }

    ggml_backend_tensor_set_n(tensors.data(), data.data(), offsets, sizes, data_offs, 3);
    ggml_backend_tensor_get_n(tensors.data(), out.data(), offsets, sizes, data_offs, 3);

    for (size_t i = 0; i < 3; i++) {
        if (memcmp(data.data() + data_offs[i], out.data() + data_offs[i], sizes[i]) != 0) {
            return false;
        }
    }

    const int expected_calls = with_hooks ? 1 : 0;
    if (g_mock.set_n_calls != expected_calls || g_mock.get_n_calls != expected_calls) {
        return false;
    }

    return true;
}

// verify that copy_n respects the all-or-nothing contract of cpy_tensor_n
static bool test_mock_copy_n(bool hook_result) {
    mock_config_reset(false, false, true, hook_result);

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*32 + 2048;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    std::vector<ggml_tensor *> src_tensors;
    std::vector<ggml_tensor *> dst_tensors;
    ggml_backend_buffer_ptr sbuf = alloc_tensors(ctx.get(), ggml_backend_cpu_buffer_type(), { 3, 2, 4 }, src_tensors);
    ggml_backend_buffer_ptr dbuf = alloc_tensors(ctx.get(), mock_buft(), { 3, 2, 4 }, dst_tensors);
    if (!sbuf || !dbuf) {
        return false;
    }

    uint8_t sdata[3][16] = {};
    memset(sdata[0], 0xA1, 3*4);
    memset(sdata[1], 0xB2, 2*4);
    memset(sdata[2], 0xC3, 4*4);

    uint8_t junk[16];
    memset(junk, 0xEE, sizeof(junk));

    for (size_t i = 0; i < 3; i++) {
        ggml_backend_tensor_set(src_tensors[i], sdata[i], 0, ggml_nbytes(src_tensors[i]));
        ggml_backend_tensor_set(dst_tensors[i], junk, 0, ggml_nbytes(dst_tensors[i]));
    }

    std::vector<const ggml_tensor *> srcs;
    for (const auto & t : src_tensors) {
        srcs.push_back(t);
    }

    ggml_backend_tensor_copy_n(srcs.data(), dst_tensors.data(), 3);

    for (size_t i = 0; i < 3; i++) {
        std::vector<uint8_t> out(16, 0);
        ggml_backend_tensor_get(dst_tensors[i], out.data(), 0, ggml_nbytes(dst_tensors[i]));
        if (memcmp(out.data(), sdata[i], ggml_nbytes(dst_tensors[i])) != 0) {
            return false;
        }
    }

    if (g_mock.cpy_n_calls != 1) {
        return false;
    }

    return true;
}

// verify that a batch spanning multiple buffer types is grouped by buft
static bool test_mock_grouping() {
    mock_config_reset(true, true, false, true);

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*32 + 2048;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    std::vector<ggml_tensor *> mock_tensors;
    std::vector<ggml_tensor *> cpu_tensors;
    ggml_backend_buffer_ptr mbuf = alloc_tensors(ctx.get(), mock_buft(), { 3, 4 }, mock_tensors);
    ggml_backend_buffer_ptr cbuf = alloc_tensors(ctx.get(), ggml_backend_cpu_buffer_type(), { 2 }, cpu_tensors);
    if (!mbuf || !cbuf) {
        return false;
    }

    // interleave mock/cpu/mock to exercise grouping
    std::vector<ggml_tensor *> tensors = { mock_tensors[0], cpu_tensors[0], mock_tensors[1] };
    std::vector<size_t> sizes       = { 3*4, 2*4, 4*4 };
    std::vector<size_t> data_offs   = { 0, 3*4, 5*4 };
    std::vector<size_t> offsets     = { 0, 0, 0 };
    std::vector<uint8_t> data(64, 0), out(64, 0);

    for (size_t i = 0; i < tensors.size(); i++) {
        memset(data.data() + data_offs[i], (int) (0x40 + i*0x10), sizes[i]);
    }

    ggml_backend_tensor_set_n(tensors.data(), data.data(), offsets.data(), sizes.data(), data_offs.data(), tensors.size());
    ggml_backend_tensor_get_n(tensors.data(), out.data(), offsets.data(), sizes.data(), data_offs.data(), tensors.size());

    for (size_t i = 0; i < tensors.size(); i++) {
        if (memcmp(data.data() + data_offs[i], out.data() + data_offs[i], sizes[i]) != 0) {
            return false;
        }
    }

    // mock group used the hook once, the cpu group did not
    if (g_mock.set_n_calls != 1 || g_mock.get_n_calls != 1) {
        return false;
    }

    return true;
}

// verify that memset routes to memset_tensor when the buffer has it and to set_tensor otherwise
static bool test_mock_memset(bool with_hook) {
    mock_config_reset(false, false, false, true);
    g_mock.memset = with_hook;

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead();
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    // the fallback writes in chunks of this size, see ggml_backend_tensor_memset
    const size_t chunk_size = 1024*1024;
    const int n_chunks = 2;

    std::vector<ggml_tensor *> tensors;
    ggml_backend_buffer_ptr buf = alloc_tensors(ctx.get(), mock_buft(), { n_chunks*chunk_size/sizeof(float) }, tensors);
    if (!buf) {
        return false;
    }

    const size_t n_bytes = ggml_nbytes(tensors[0]);

    // leaves untouched bytes at both ends
    const size_t offset  = 3;
    const size_t size    = n_bytes - 2*offset;

    std::vector<uint8_t> expected(n_bytes, 0), out(n_bytes, 0);
    memset(expected.data() + offset, 0xA5, size);

    ggml_backend_tensor_set(tensors[0], out.data(), 0, n_bytes);

    g_mock.set_calls = 0;
    ggml_backend_tensor_memset(tensors[0], 0xA5, offset, size);
    ggml_backend_tensor_get(tensors[0], out.data(), 0, n_bytes);

    if (out != expected) {
        return false;
    }

    // the hook writes without set_tensor, the fallback with one set_tensor call per chunk
    const int expected_calls = with_hook ? 0 : n_chunks;
    if (g_mock.set_calls != expected_calls) {
        return false;
    }

    return true;
}

static bool test_mock() {
    return
        test_mock_set_get_n(true)  &&
        test_mock_set_get_n(false) &&
        test_mock_copy_n(true)     &&
        test_mock_copy_n(false)    &&
        test_mock_grouping()       &&
        test_mock_memset(true)     &&
        test_mock_memset(false);
}

static bool test_async_copy(ggml_backend_dev_t dev) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return false;
    }
    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*8 + ggml_graph_overhead() + 1024;
    params.no_alloc = true;
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    const int64_t n = 1024*1024;
    ggml_tensor * src = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    ggml_tensor * dst = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    ggml_tensor * out = ggml_scale(ctx.get(), dst, 2.0f);
    if (!ggml_backend_supports_op(backend.get(), out)) {
        return true;
    }
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buffer) {
        return false;
    }

    // Unpinned uploads can synchronize internally and hide missing queue dependencies.
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_ptr host_buffer(host_buft ? ggml_backend_buft_alloc_buffer(host_buft, n*sizeof(float)) : nullptr);
    if (host_buft && !host_buffer) {
        return false;
    }
    std::vector<float> input_storage(host_buft ? 0 : n), output(n);
    float * input = host_buffer ? (float *) ggml_backend_buffer_get_base(host_buffer.get()) : input_storage.data();
    for (bool compute : {false, true}) {
        for (int run = 0; run < 8; ++run) {
            for (int64_t i = 0; i < n; ++i) {
                input[i] = float(1 + run + i % 127);
            }
            // The upload uses the transfer queue on some backends, while the copy uses the compute queue.
            ggml_backend_tensor_set_async(backend.get(), src, input, 0, ggml_nbytes(src));
            ggml_backend_tensor_copy_async(backend.get(), backend.get(), src, dst);
            if (compute && ggml_backend_graph_compute_async(backend.get(), graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_synchronize(backend.get());
            ggml_backend_tensor_get(compute ? out : dst, output.data(), 0, ggml_nbytes(dst));
            const float scale = compute ? 2.0f : 1.0f;
            for (int64_t i = 0; i < n; ++i) {
                if (output[i] != scale*input[i]) {
                    fprintf(stderr, "async copy: compute=%d run=%d index=%lld got=%g expected=%g\n", compute, run, (long long) i, output[i], scale*input[i]);
                    return false;
                }
            }
        }
    }

    // Reverse order: device-to-device copy followed by a pinned upload to the same destination.
    // On dedicated-transfer-queue devices, the upload must execute after the earlier copy.
    for (int run = 0; run < 4; ++run) {
        for (int64_t i = 0; i < n; ++i) {
            input[i] = float(100 + run + i % 97);
        }
        ggml_backend_tensor_set(src, input, 0, ggml_nbytes(src));
        for (int64_t i = 0; i < n; ++i) {
            input[i] = float(500 + run + i % 83);
        }
        ggml_backend_tensor_copy_async(backend.get(), backend.get(), src, dst);
        ggml_backend_tensor_set_async(backend.get(), dst, input, 0, ggml_nbytes(dst));
        ggml_backend_synchronize(backend.get());
        ggml_backend_tensor_get(dst, output.data(), 0, ggml_nbytes(dst));
        for (int64_t i = 0; i < n; ++i) {
            if (output[i] != input[i]) {
                fprintf(stderr, "async reverse order: run=%d index=%lld got=%g expected=%g\n", run, (long long) i, output[i], input[i]);
                return false;
            }
        }
    }

    // Two distinct backend contexts on the same device: copy must observe pending async uploads on backend_src.
    ggml_backend_ptr backend2(ggml_backend_dev_init(dev, nullptr));
    if (backend2) {
        for (int run = 0; run < 4; ++run) {
            for (int64_t i = 0; i < n; ++i) {
                input[i] = float(900 + run + i % 71);
            }
            ggml_backend_tensor_set_async(backend.get(), src, input, 0, ggml_nbytes(src));
            ggml_backend_tensor_copy_async(backend.get(), backend2.get(), src, dst);
            ggml_backend_synchronize(backend2.get());
            ggml_backend_tensor_get(dst, output.data(), 0, ggml_nbytes(dst));
            for (int64_t i = 0; i < n; ++i) {
                if (output[i] != input[i]) {
                    fprintf(stderr, "async two-context copy: run=%d index=%lld got=%g expected=%g\n", run, (long long) i, output[i], input[i]);
                    return false;
                }
            }
            ggml_backend_synchronize(backend.get());
        }

        // Cross-context pinned readback -> upload: copy_async(backend, backend2, pinned, dst)
        // must observe pending get_async on backend before backend2 uploads from pinned host memory.
        if (host_buffer) {
            ggml_init_params hp {};
            hp.mem_size = ggml_tensor_overhead() * 4;
            hp.no_alloc = true;
            ggml_context_ptr hctx(ggml_init(hp));
            if (!hctx) {
                return false;
            }
            ggml_tensor * pinned_t = ggml_new_tensor_1d(hctx.get(), GGML_TYPE_F32, n);
            if (ggml_backend_tensor_alloc(host_buffer.get(), pinned_t, ggml_backend_buffer_get_base(host_buffer.get())) != GGML_STATUS_SUCCESS) {
                return false;
            }
            std::vector<float> expected(n);
            for (int run = 0; run < 4; ++run) {
                for (int64_t i = 0; i < n; ++i) {
                    expected[i] = float(1300 + run + i % 67);
                }
                ggml_backend_tensor_set(src, expected.data(), 0, ggml_nbytes(src));
                ggml_backend_tensor_get_async(backend.get(), src, pinned_t->data, 0, ggml_nbytes(pinned_t));
                ggml_backend_tensor_copy_async(backend.get(), backend2.get(), pinned_t, dst);
                ggml_backend_synchronize(backend2.get());
                ggml_backend_tensor_get(dst, output.data(), 0, ggml_nbytes(dst));
                for (int64_t i = 0; i < n; ++i) {
                    if (output[i] != expected[i]) {
                        fprintf(stderr, "async cross-context pinned readback->copy: run=%d index=%lld got=%g expected=%g\n",
                                run, (long long) i, output[i], expected[i]);
                        return false;
                    }
                }
                ggml_backend_synchronize(backend.get());
            }

            // Direct async set/get on a tensor allocated in Vulkan's pinned host buffer
            // (gated to Vulkan because other backends such as CUDA require device-buffer tensors).
            if (strncmp(ggml_backend_dev_name(dev), "Vulkan", 6) == 0 &&
                ggml_backend_buffer_get_type(host_buffer.get()) == host_buft) {
                std::vector<float> host_in(n), host_out(n);
                for (int64_t i = 0; i < n; ++i) {
                    host_in[i] = float(1700 + i % 59);
                }
                ggml_backend_tensor_set_async(backend.get(), pinned_t, host_in.data(), 0, ggml_nbytes(pinned_t));
                ggml_backend_tensor_get_async(backend.get(), pinned_t, host_out.data(), 0, ggml_nbytes(pinned_t));
                ggml_backend_synchronize(backend.get());
                for (int64_t i = 0; i < n; ++i) {
                    if (host_out[i] != host_in[i]) {
                        fprintf(stderr, "async pinned host set/get mismatch: index=%lld got=%g expected=%g\n",
                                (long long) i, host_out[i], host_in[i]);
                        return false;
                    }
                }
            }
        }
    }

    // Packed SoA Q4_0 full-copy and aligned subview async copy regression.
    // Must use WEIGHTS buffer usage so eligible Vulkan devices actually pack into Q4_0_SB8.
    {
        ggml_init_params qp {};
        qp.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        qp.no_alloc = true;
        ggml_context_ptr qctx(ggml_init(qp));
        if (!qctx) {
            return false;
        }
        ggml_tensor * q_src = ggml_new_tensor_2d(qctx.get(), GGML_TYPE_Q4_0, 1024, 8);
        ggml_tensor * q_dst = ggml_new_tensor_2d(qctx.get(), GGML_TYPE_Q4_0, 1024, 8);
        const size_t half_bytes = 4 * q_src->nb[1];
        ggml_tensor * q_src_sub = ggml_view_2d(qctx.get(), q_src, 1024, 4, q_src->nb[1], half_bytes);
        ggml_tensor * q_dst_sub = ggml_view_2d(qctx.get(), q_dst, 1024, 4, q_dst->nb[1], 0);
        ggml_backend_buffer_ptr qbuf(ggml_backend_alloc_ctx_tensors(qctx.get(), backend.get()));
        if (!qbuf) {
            return false;
        }
        ggml_backend_buffer_set_usage(qbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t qbytes = ggml_nbytes(q_src);
        std::vector<uint8_t> src_bytes(qbytes), init_dst(qbytes), got_bytes(qbytes);
        for (size_t i = 0; i < qbytes; ++i) {
            src_bytes[i] = (uint8_t) ((i * 37u + 11u) & 0xffu);
            init_dst[i]  = (uint8_t) ((i * 53u + 7u) & 0xffu);
        }
        // Keep every Q4_0 block's 2-byte FP16 scale finite and non-NaN (0x3400..0x3bff).
        for (size_t off = 0; off + 18 <= qbytes; off += 18) {
            uint16_t d_src = (uint16_t) (0x3400u + ((off / 18u) & 0x3ffu));
            uint16_t d_dst = (uint16_t) (0x3600u + ((off / 18u) & 0x3ffu));
            memcpy(src_bytes.data() + off, &d_src, sizeof(d_src));
            memcpy(init_dst.data() + off, &d_dst, sizeof(d_dst));
        }
        ggml_backend_tensor_set(q_src, src_bytes.data(), 0, qbytes);
        ggml_backend_tensor_set(q_dst, init_dst.data(), 0, qbytes);
        ggml_backend_tensor_copy_async(backend.get(), backend.get(), q_src, q_dst);
        ggml_backend_synchronize(backend.get());
        ggml_backend_tensor_get(q_dst, got_bytes.data(), 0, qbytes);
        if (memcmp(got_bytes.data(), src_bytes.data(), qbytes) != 0) {
            fprintf(stderr, "async Q4_0 full packed copy mismatch\n");
            return false;
        }

        // Also execute a MUL_MAT on q_dst vs q_src to verify GPU packed layout matches provenance.
        ggml_init_params mp {};
        mp.mem_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
        mp.no_alloc = true;
        ggml_context_ptr mctx(ggml_init(mp));
        if (!mctx) {
            return false;
        }
        ggml_tensor * vec = ggml_new_tensor_1d(mctx.get(), GGML_TYPE_F32, 1024);
        ggml_tensor * mm_src = ggml_mul_mat(mctx.get(), q_src, vec);
        ggml_tensor * mm_dst = ggml_mul_mat(mctx.get(), q_dst, vec);
        if (ggml_backend_supports_op(backend.get(), mm_src)) {
            ggml_backend_buffer_ptr mbuf(ggml_backend_alloc_ctx_tensors(mctx.get(), backend.get()));
            if (!mbuf) {
                return false;
            }
            std::vector<float> v_in(1024, 0.125f), r_src(8), r_dst(8);
            ggml_backend_tensor_set(vec, v_in.data(), 0, ggml_nbytes(vec));
            ggml_cgraph * mg = ggml_new_graph(mctx.get());
            ggml_build_forward_expand(mg, mm_src);
            ggml_build_forward_expand(mg, mm_dst);
            if (ggml_backend_graph_compute(backend.get(), mg) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_tensor_get(mm_src, r_src.data(), 0, ggml_nbytes(mm_src));
            ggml_backend_tensor_get(mm_dst, r_dst.data(), 0, ggml_nbytes(mm_dst));
            if (memcmp(r_src.data(), r_dst.data(), ggml_nbytes(mm_src)) != 0) {
                fprintf(stderr, "async Q4_0 packed MUL_MAT mismatch after full copy\n");
                return false;
            }
        }

        // Aligned subview copy: copy rows [4..8) of q_src into rows [0..4) of q_dst.
        ggml_backend_tensor_set(q_dst, init_dst.data(), 0, qbytes);
        ggml_backend_tensor_copy_async(backend.get(), backend.get(), q_src_sub, q_dst_sub);
        ggml_backend_synchronize(backend.get());
        ggml_backend_tensor_get(q_dst, got_bytes.data(), 0, qbytes);
        if (memcmp(got_bytes.data(), src_bytes.data() + half_bytes, half_bytes) != 0 ||
            memcmp(got_bytes.data() + half_bytes, init_dst.data() + half_bytes, half_bytes) != 0) {
            fprintf(stderr, "async Q4_0 aligned subview packed copy mismatch\n");
            return false;
        }
    }

    // Nonzero-UID scheduler graph replay must observe in-place op_params mutations (e.g. ggml_rope_set_offset)
    // while executing explicitly on Vulkan (gated to Vulkan because CUDA Graphs skip comparison on equal UIDs).
    if (strncmp(ggml_backend_dev_name(dev), "Vulkan", 6) == 0) {
        ggml_init_params rp {};
        rp.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        rp.no_alloc = true;
        ggml_context_ptr rctx(ggml_init(rp));
        if (!rctx) {
            return false;
        }
        ggml_tensor * x   = ggml_new_tensor_3d(rctx.get(), GGML_TYPE_F32, 64, 2, 1);
        ggml_tensor * pos = ggml_new_tensor_1d(rctx.get(), GGML_TYPE_I32, 1);
        ggml_set_input(x);
        ggml_set_input(pos);
        ggml_tensor * rop = ggml_rope_ext(rctx.get(), x, pos, nullptr, 32, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_set_output(rop);
        if (ggml_backend_supports_op(backend.get(), rop)) {
            ggml_backend_ptr cpu_backend;
            std::vector<ggml_backend_t> backends;
            backends.push_back(backend.get());
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    return false;
                }
                cpu_backend.reset(ggml_backend_dev_init(cpu_dev, nullptr));
                if (!cpu_backend) {
                    return false;
                }
                backends.push_back(cpu_backend.get());
            }
            ggml_backend_sched_t sched = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);
            if (!sched) {
                return false;
            }
            ggml_cgraph * rgraph = ggml_new_graph(rctx.get());
            ggml_build_forward_expand(rgraph, rop);
            ggml_backend_sched_set_tensor_backend(sched, x, backend.get());
            ggml_backend_sched_set_tensor_backend(sched, pos, backend.get());
            ggml_backend_sched_set_tensor_backend(sched, rop, backend.get());
            if (!ggml_backend_sched_alloc_graph(sched, rgraph)) {
                ggml_backend_sched_free(sched);
                return false;
            }
            if (ggml_backend_sched_get_tensor_backend(sched, rop) != backend.get()) {
                fprintf(stderr, "nonzero-UID replay test failed to schedule ROPE on target backend\n");
                ggml_backend_sched_free(sched);
                return false;
            }
            std::vector<float> x_in(128), out0(128), out16(128), out16_ref(128);
            for (size_t i = 0; i < x_in.size(); ++i) {
                x_in[i] = float(1 + (i % 13)) * 0.25f;
            }
            int32_t p_in = 3;
            ggml_backend_tensor_set(x, x_in.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(pos, &p_in, 0, ggml_nbytes(pos));

            // Run 3 times (warmup, capture, replay) with offset 0 via nonzero-UID scheduler split.
            ggml_rope_set_offset(rop, 0);
            for (int iter = 0; iter < 3; ++iter) {
                ggml_backend_tensor_set(x, x_in.data(), 0, ggml_nbytes(x));
                ggml_backend_tensor_set(pos, &p_in, 0, ggml_nbytes(pos));
                if (ggml_backend_sched_graph_compute(sched, rgraph) != GGML_STATUS_SUCCESS) {
                    ggml_backend_sched_free(sched);
                    return false;
                }
            }
            ggml_backend_tensor_get(rop, out0.data(), 0, ggml_nbytes(rop));

            // Mutate op_params in place without reallocating or changing split UID.
            ggml_rope_set_offset(rop, 16);
            ggml_backend_tensor_set(x, x_in.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(pos, &p_in, 0, ggml_nbytes(pos));
            if (ggml_backend_sched_graph_compute(sched, rgraph) != GGML_STATUS_SUCCESS) {
                ggml_backend_sched_free(sched);
                return false;
            }
            ggml_backend_tensor_get(rop, out16.data(), 0, ggml_nbytes(rop));
            ggml_backend_sched_free(sched);

            // Compute fresh single-run reference with offset 16 directly on backend.
            ggml_context_ptr ref_ctx(ggml_init(rp));
            if (!ref_ctx) {
                return false;
            }
            ggml_tensor * rx   = ggml_new_tensor_3d(ref_ctx.get(), GGML_TYPE_F32, 64, 2, 1);
            ggml_tensor * rpos = ggml_new_tensor_1d(ref_ctx.get(), GGML_TYPE_I32, 1);
            ggml_tensor * rrop = ggml_rope_ext(ref_ctx.get(), rx, rpos, nullptr, 32, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_rope_set_offset(rrop, 16);
            ggml_backend_buffer_ptr ref_buf(ggml_backend_alloc_ctx_tensors(ref_ctx.get(), backend.get()));
            if (!ref_buf) {
                return false;
            }
            ggml_backend_tensor_set(rx, x_in.data(), 0, ggml_nbytes(rx));
            ggml_backend_tensor_set(rpos, &p_in, 0, ggml_nbytes(rpos));
            ggml_cgraph * ref_graph = ggml_new_graph(ref_ctx.get());
            ggml_build_forward_expand(ref_graph, rrop);
            if (ggml_backend_graph_compute(backend.get(), ref_graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_tensor_get(rrop, out16_ref.data(), 0, ggml_nbytes(rrop));

            bool diff = false;
            for (size_t i = 0; i < out0.size(); ++i) {
                if (out0[i] != out16[i]) {
                    diff = true;
                }
                if (out16[i] != out16_ref[i]) {
                    fprintf(stderr, "nonzero-UID replay offset-16 mismatch vs ref: index=%zu got=%g expected=%g\n",
                            i, out16[i], out16_ref[i]);
                    return false;
                }
            }
            if (!diff) {
                fprintf(stderr, "nonzero-UID replay ignored ggml_rope_set_offset mutation\n");
                return false;
            }
        }
    }

    return true;
}

#ifdef TEST_METAL_ASYNC_COPY
extern "C" bool test_metal_async_copy(ggml_backend_t backend, ggml_tensor * base, ggml_tensor * low,
                                      ggml_tensor * high, ggml_tensor * dst);

static bool test_metal_transfers(ggml_backend_dev_t dev) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 8, nullptr, true}));
    if (!backend || !ctx) {
        return false;
    }

    constexpr size_t count = 4096;
    constexpr size_t shift = count / 4;
    ggml_tensor * base = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, count);
    ggml_tensor * dst  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, count);
    ggml_tensor * low  = ggml_view_1d(ctx.get(), base, count - shift, 0);
    ggml_tensor * high = ggml_view_1d(ctx.get(), base, count - shift, shift * sizeof(float));
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buf || !test_metal_async_copy(backend.get(), base, low, high, dst)) {
        return false;
    }

    const size_t bytes = ggml_nbytes(base);
    std::vector<float> input(count), got(count);
    for (size_t i = 0; i < count; ++i) {
        input[i] = float(i + 1);
    }
    ggml_backend_tensor_set_async(backend.get(), base, input.data(), bytes, 0);
    ggml_backend_tensor_get_async(backend.get(), base, got.data(), bytes, 0);
    ggml_backend_buffer_clear(buf.get(), 0);
    ggml_backend_tensor_set_async(backend.get(), base, input.data(), sizeof(float), bytes - sizeof(float));
    ggml_backend_tensor_get_async(backend.get(), base, got.data(), 0, bytes);
    ggml_backend_synchronize(backend.get());
    if (got[0] != 0 || memcmp(got.data() + 1, input.data(), bytes - sizeof(float)) != 0) {
        fprintf(stderr, "Metal partial upload overwrote guard or payload\n");
        return false;
    }

    // An unbound view can still resolve its storage through the underlying tensor.
    ggml_tensor view = *low;
    view.buffer = nullptr;
    if (!buf->iface.cpy_tensor(buf.get(), &view, high)) {
        fprintf(stderr, "Metal copy failed to resolve view source\n");
        return false;
    }
    ggml_tensor unbound = view;
    unbound.view_src = nullptr;
    const ggml_tensor * bad_srcs[] = {high, &unbound};
    ggml_tensor * bad_dsts[] = {low, high};
    ggml_backend_tensor_set(base, input.data(), 0, bytes);
    if (buf->iface.cpy_tensor(buf.get(), &unbound, high) || buf->iface.cpy_tensor_n(buf.get(), bad_srcs, bad_dsts, 2)) {
        fprintf(stderr, "Metal accepted an unbound source\n");
        return false;
    }
    ggml_backend_tensor_get(base, got.data(), 0, bytes);
    if (got != input) {
        fprintf(stderr, "Metal partially applied a rejected batch\n");
        return false;
    }

    for (bool reverse : {false, true}) {
        ggml_tensor * from = reverse ? high : low;
        ggml_tensor * to   = reverse ? low : high;
        auto expected = input;
        memmove(expected.data() + (reverse ? 0 : shift), expected.data() + (reverse ? shift : 0), ggml_nbytes(low));
        for (int mode = 0; mode < 3; ++mode) {
            ggml_backend_tensor_set(base, input.data(), 0, bytes);
            if (mode == 0) {
                ggml_backend_tensor_copy_async(backend.get(), backend.get(), from, to);
                ggml_backend_synchronize(backend.get());
            } else if (mode == 1) {
                ggml_backend_tensor_copy(from, to);
            } else {
                const ggml_tensor * srcs[] = {from, base};
                ggml_tensor * dsts[] = {to, dst};
                ggml_backend_tensor_copy_n(srcs, dsts, 2);
            }
            ggml_backend_tensor_get(mode == 2 ? dst : base, got.data(), 0, bytes);
            if (got != expected) {
                fprintf(stderr, "Metal overlapping views failed: reverse=%d mode=%d\n", reverse, mode);
                return false;
            }
        }
    }
    return true;
}
#endif

int main() {
    ggml_backend_load_all();

    // run the unified test set on each backend buffer type
    const size_t n_devs = ggml_backend_dev_count();
    size_t n_ok = 0;

    for (size_t i = 0; i < n_devs; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

        bool ok = test_buft(buft) && test_async_copy(dev);
#ifdef TEST_METAL_ASYNC_COPY
        if (ok && strncmp(name, "MTL", 3) == 0) {
            ok = test_metal_transfers(dev);
        }
#endif
        printf("%s %s\n", name, ok ? "PASSED" : "FAILED");
        if (ok) {
            n_ok++;
        }
    }

    printf("%zu/%zu backends passed\n", n_ok, n_devs);

    // run the unified test set and the dispatch tests on the mock buffer type
    mock_config_reset(true, true, true, true);
    const bool mock_ok = test_buft(mock_buft()) && test_mock();
    printf("MOCK %s\n", mock_ok ? "PASSED" : "FAILED");

    return n_ok == n_devs && mock_ok ? 0 : 1;
}
