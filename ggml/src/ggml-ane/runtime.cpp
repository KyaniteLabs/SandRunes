#include "runtime.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

// omarchy-ane/libane/ane.h. ane_nn is opaque; do not depend on driver structs.
struct ane_nn;
struct ane_dev_info { int abi_major; uint32_t chip_family; int fd; };

static constexpr size_t max_surface_bytes = 256 * 1024 * 1024;

static size_t wire_width(const ggml_tensor & t) {
    return t.type == GGML_TYPE_I32 ? sizeof(int32_t) : sizeof(ggml_fp16_t);
}

static bool fits_surface(const ggml_tensor & t, size_t pitch, size_t bytes) {
    const size_t width = wire_width(t);
    return bytes <= max_surface_bytes && pitch >= width && pitch % width == 0 &&
           uint64_t(t.ne[0]) <= pitch / width && uint64_t(ggml_nrows(&t)) <= bytes / pitch;
}

using surface = std::vector<ggml_fp16_t>;

static surface pack(const ggml_tensor & t, size_t pitch, size_t bytes) {
    surface result((bytes + sizeof(ggml_fp16_t) - 1) / sizeof(ggml_fp16_t));
    const auto * src = static_cast<const uint8_t *>(t.data);
    const size_t step = pitch / sizeof(ggml_fp16_t);
    for (int64_t row = 0; row < ggml_nrows(&t); ++row) {
        auto * dst = result.data() + row * step;
        const auto * in = src + row * t.nb[1];
        if (t.type == GGML_TYPE_F32) {
            ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(in), dst, t.ne[0]);
        } else {
            std::memcpy(dst, in, t.ne[0] * wire_width(t));
        }
    }
    return result;
}

static void unpack(const surface & from, size_t pitch, ggml_tensor & t) {
    const size_t step = pitch / sizeof(ggml_fp16_t);
    auto * dst = static_cast<float *>(t.data);
    for (int64_t row = 0; row < ggml_nrows(&t); ++row) {
        ggml_fp16_to_fp32_row(from.data() + row * step, dst + row * t.ne[0], t.ne[0]);
    }
}

struct program {
    fs::path path;
    std::array<size_t, 3> pitch{};
    std::array<uint32_t, 2> input_port{0, 1};
};

static std::string program_key(const ggml_tensor & op) {
    std::string key = ggml_op_name(op.op);
    for (const auto * t : {op.src[0], op.src[1]}) {
        key += '-';
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (i) {
                key += 'x';
            }
            key += std::to_string(t->ne[i]);
        }
    }
    return key;
}

static bool regular_file(const fs::path & path) {
    std::error_code ec;
    return fs::is_regular_file(path, ec);
}

static bool matches_weights(const fs::path & path, const ggml_tensor & t) {
    if (!t.buffer || ggml_backend_buffer_get_usage(t.buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            t.op != GGML_OP_NONE || !ane_has_host_data(t) || !regular_file(path)) {
        return false;
    }
    const size_t row_bytes = size_t(t.ne[0]) * sizeof(ggml_fp16_t);
    std::error_code ec;
    if (!fits_surface(t, row_bytes, max_surface_bytes) || fs::file_size(path, ec) != row_bytes * ggml_nrows(&t) || ec) {
        return false;
    }
    std::ifstream file(path, std::ios::binary);
    surface expected(t.ne[0]);
    surface converted(t.type == GGML_TYPE_F32 ? t.ne[0] : 0);
    const auto * data = static_cast<const uint8_t *>(t.data);
    for (int64_t row = 0; row < ggml_nrows(&t); ++row, data += t.nb[1]) {
        if (!file.read(reinterpret_cast<char *>(expected.data()), row_bytes)) {
            return false;
        }
        const void * actual = data;
        if (t.type == GGML_TYPE_F32) {
            ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(data), converted.data(), t.ne[0]);
            actual = converted.data();
        }
        if (std::memcmp(actual, expected.data(), row_bytes) != 0) {
            return false;
        }
    }
    return true;
}

static bool parse_layout(std::istream & file, const ggml_tensor & op, const std::string & base, program & p) {
    if (!(file >> p.pitch[0] >> p.pitch[1] >> p.pitch[2]) || !fits_surface(op, p.pitch[2], max_surface_bytes)) {
        return false;
    }
    const uint32_t weight = op.op == GGML_OP_SSM_CONV ? 1 : 0;
    const uint32_t input = 1 - weight;
    if (!p.pitch[weight]) {
        // A compiled-in weight must never be submitted as a runtime libane surface.
        if (!(file >> p.input_port[input]) || p.input_port[input] > 1 ||
                !matches_weights(base + ".weights.f16", *op.src[weight])) {
            return false;
        }
    } else if (!fits_surface(*op.src[weight], p.pitch[weight], max_surface_bytes)) {
        return false;
    }
    return fits_surface(*op.src[input], p.pitch[input], max_surface_bytes) && (file >> std::ws).eof();
}

static bool load_entry(const std::string & base, const ggml_tensor & op, program & p) {
    p.path = base + ".program";
    const auto layout = base + ".layout";
    if (!regular_file(p.path) || !regular_file(layout)) {
        return false;
    }
    std::ifstream file(layout);
    return parse_layout(file, op, base, p);
}

static bool load_program(const fs::path & dir, const ggml_tensor & op, program & p) {
    const auto base = (dir / program_key(op)).string();
    const auto * weight = op.src[op.op == GGML_OP_SSM_CONV ? 1 : 0];
    const std::string_view name = ggml_get_name(weight);
    if (!name.empty() && name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") ==
            std::string_view::npos && load_entry(base + "-w-" + std::string(name), op, p)) {
        return true;
    }
    p = {};
    return load_entry(base, op, p);
}

struct libane_runtime final : ane_runtime {
    fs::path dir;
    void * lib = nullptr;
    int fd = -1;
    std::mutex submit_mutex;

    int (*probe)(int, ane_dev_info *) = nullptr;
    ane_nn * (*open_program)(const char *, int) = nullptr;
    void (*free_program)(ane_nn *) = nullptr;
    int (*exec)(ane_nn *) = nullptr;
    uint64_t (*src_size)(ane_nn *, uint32_t) = nullptr;
    uint64_t (*dst_size)(ane_nn *, uint32_t) = nullptr;
    void (*send)(ane_nn *, void *, uint32_t) = nullptr;
    void (*read)(ane_nn *, void *, uint32_t) = nullptr;

    ~libane_runtime() override {
        if (fd >= 0) {
            close(fd);
        }
        if (lib) {
            dlclose(lib);
        }
    }

    template <typename Fn>
    bool symbol(Fn & fn, const char * name) {
        fn = reinterpret_cast<Fn>(dlsym(lib, name));
        if (!fn) {
            GGML_LOG_WARN("ANE: libane does not export %s\n", name);
        }
        return fn != nullptr;
    }

    bool bind() {
        return symbol(probe, "ane_device_info") && symbol(open_program, "__ane_init_on") &&
               symbol(free_program, "__ane_free") && symbol(exec, "ane_exec") &&
               symbol(src_size, "__ane_src_size") && symbol(dst_size, "__ane_dst_size") &&
               symbol(send, "__ane_send") && symbol(read, "__ane_read");
    }

    bool supports(const ggml_tensor & op) const override {
        program p;
        return load_program(dir, op, p);
    }

    ggml_status compute(ggml_tensor & op) override {
        program p;
        if (!load_program(dir, op, p)) {
            return GGML_STATUS_FAILED;
        }
        std::lock_guard<std::mutex> lock(submit_mutex);
        // shortcut: open per dispatch, cache only after program identity and device lifetime are tracked.
        std::unique_ptr<ane_nn, decltype(free_program)> nn(open_program(p.path.c_str(), fd), free_program);
        return nn ? transfer(nn.get(), p, op) : GGML_STATUS_FAILED;
    }

    ggml_status transfer(ane_nn * nn, const program & p, ggml_tensor & op) {
        const uint64_t out_bytes = dst_size(nn, 0);
        if (out_bytes > max_surface_bytes || !fits_surface(op, p.pitch[2], out_bytes)) {
            return GGML_STATUS_FAILED;
        }
        for (uint32_t i = 0; i < 2; ++i) {
            if (!p.pitch[i]) {
                continue;
            }
            const uint32_t port = p.input_port[i];
            const uint64_t bytes = src_size(nn, port);
            if (bytes > max_surface_bytes || !fits_surface(*op.src[i], p.pitch[i], bytes)) {
                return GGML_STATUS_FAILED;
            }
            auto input = pack(*op.src[i], p.pitch[i], bytes);
            send(nn, input.data(), port);
        }
        if (exec(nn) != 0) {
            return GGML_STATUS_FAILED;
        }
        surface output((out_bytes + sizeof(ggml_fp16_t) - 1) / sizeof(ggml_fp16_t));
        read(nn, output.data(), 0);
        unpack(output, p.pitch[2], op);
        return GGML_STATUS_SUCCESS;
    }
};

static std::unique_ptr<ane_runtime> open_libane(const char * library, const char * dir) {
    std::error_code ec;
    if (!library || !dir || !fs::path(library).is_absolute() || !fs::path(dir).is_absolute() || !fs::is_directory(dir, ec)) {
        GGML_LOG_WARN("ANE: set GGML_ANE_LIBRARY and GGML_ANE_PROGRAM_DIR to trusted absolute paths\n");
        return nullptr;
    }
    auto runtime = std::make_unique<libane_runtime>();
    runtime->dir = dir;
    runtime->lib = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    if (!runtime->lib) {
        GGML_LOG_WARN("ANE: loading libane failed: %s\n", dlerror());
        return nullptr;
    }
    if (!runtime->bind()) {
        return nullptr;
    }
    // shortcut: use accelerator index 0, add device selection when multi-node scheduling is supported.
    ane_dev_info info{};
    info.fd = -1;
    if (runtime->probe(0, &info) != 0 || info.fd < 0) {
        GGML_LOG_WARN("ANE: no usable accelerator node\n");
        return nullptr;
    }
    runtime->fd = info.fd;
    return runtime;
}

std::unique_ptr<ane_runtime> ane_make_runtime() {
    if (const char * mock = std::getenv("GGML_ANE_MOCK"); mock && std::strcmp(mock, "1") == 0) {
        return ane_make_mock();
    }
    const char * library = std::getenv("GGML_ANE_LIBRARY");
    const char * dir = std::getenv("GGML_ANE_PROGRAM_DIR");
    return (library && *library) || (dir && *dir) ? open_libane(library, dir) : nullptr;
}
