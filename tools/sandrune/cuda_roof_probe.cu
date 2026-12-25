// Compile with -DSANDRUNE_DISCOVERY to query the runtime without device code.
#include "cuda_bench.cuh"
using namespace cuda_bench;

#ifndef SANDRUNE_DISCOVERY
#include <cuda_fp16.h>
#include <cstring>

template <unsigned Planes>
__global__ void xor_planes_kernel(const uint4 *src, uint4 *dst, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint4 v{};
    #pragma unroll
    for (unsigned j = 0; j < Planes; ++j) {
        uint4 x = src[i + j * count];
        v.x ^= x.x; v.y ^= x.y; v.z ^= x.z; v.w ^= x.w;
    }
    if (Planes == 9) reinterpret_cast<uint32_t *>(dst)[i] = v.x ^ v.y ^ v.z ^ v.w;
    else dst[i] = v;
}

__global__ void copy_uvec4_kernel(const uint4 *src, uint4 *dst, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void strided_kernel(const uint16_t *src, uint32_t *dst, unsigned count, unsigned words) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t sum = 0;
    for (unsigned j = 0; j < words; ++j) sum += src[i * words + j];
    dst[i] = sum;
}

__global__ void fp32_fma_kernel(const uint4 *src, float4 *dst, unsigned n, unsigned steps) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 x = src[i];
    float4 a = make_float4(x.x & 31, x.y & 31, x.z & 31, x.w & 31);
    #pragma unroll 8
    for (unsigned j = 0; j < steps; ++j) {
        a.x = fmaf(a.x, 0.999f, 0.25f); a.y = fmaf(a.y, 0.999f, 0.25f);
        a.z = fmaf(a.z, 0.999f, 0.25f); a.w = fmaf(a.w, 0.999f, 0.25f);
    }
    dst[i] = a;
}

__global__ void fp16_fma_kernel(const uint4 *src, uint4 *dst, unsigned n, unsigned steps) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 x = src[i];
    unsigned v[] = {x.x, x.y, x.z, x.w};
    half2 a[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) a[j] = __floats2half2_rn(v[j] & 31, (v[j] >> 5) & 31);
    const half2 kMul = __float2half2_rn(0.998046875f), kAdd = __float2half2_rn(0.25f);
    #pragma unroll 8
    for (unsigned j = 0; j < steps; ++j)
        #pragma unroll
        for (unsigned l = 0; l < 4; ++l) a[l] = __hfma2(a[l], kMul, kAdd);
    half2 *out = reinterpret_cast<half2 *>(dst + i);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) out[j] = a[j];
}

static uint32_t fnv(const void *data, size_t bytes) {
    auto p = static_cast<const unsigned char *>(data);
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < bytes; ++i) hash = (hash ^ p[i]) * 16777619u;
    return hash;
}

static void measure(Device &dev, size_t bytes, size_t cap, int reps, int iters, const std::string &invocation) {
    dev.guard(2 * bytes, cap, 3 * bytes);
    Buffer<uint4> src(bytes / 16), dst(bytes / 16);
    std::vector<uint32_t> input(bytes / 4), output(bytes / 4), expected(bytes / 4);
    for (size_t i = 0; i < input.size(); ++i) {
        uint32_t w = uint32_t(i) + 42u;
        w = (w ^ (w >> 16)) * 0x7feb352du;
        w = (w ^ (w >> 15)) * 0x846ca68bu;
        input[i] = w ^ (w >> 16);
    }
    check(cudaMemcpy(src.ptr, input.data(), bytes, cudaMemcpyHostToDevice));
    Timer timer;
    unsigned width = std::min(256, dev.prop.maxThreadsPerBlock);
    auto grid = [&](unsigned n) { return (n + width - 1) / width; };
    std::cout << "{\"device\":";
    dev.describe();
    std::cout << ",\"invocation_id\":" << quoted(invocation) << ",\"size_bytes\":" << bytes
              << ",\"fill_entropy\":" << fnv(input.data(), 64) << ",\"reps\":" << reps
              << ",\"iters\":" << iters << ",\"alloc_limit_bytes\":" << cap << ",\"measurements\":{";
    bool first = true;
    auto run = [&](const std::string &name, size_t out_bytes, auto launch) {
        check(cudaMemset(dst.ptr, 0xa5, out_bytes));
        launch();
        check(cudaGetLastError());
        check(cudaMemcpy(output.data(), dst.ptr, out_bytes, cudaMemcpyDeviceToHost));
        auto actual = fnv(output.data(), out_bytes), ref = fnv(expected.data(), out_bytes);
        require(actual && actual == ref, "CUDA roof CPU checksum mismatch");
        dev.sample(cap);
        std::vector<double> times;
        for (int rep = 0; rep < reps; ++rep) {
            times.push_back(timer.us([&] {
                for (int i = 0; i < iters; ++i) { launch(); check(cudaGetLastError()); }
            }) / iters);
            dev.sample(cap);
        }
        const auto prefix = fnv(output.data(), 64);
        std::cout << (first ? "" : ",") << '"' << name << "\":{\"checksum\":" << prefix
                  << ",\"expected_checksum\":" << fnv(expected.data(), 64)
                  << ",\"audit_checksum\":" << prefix << ",\"samples_us\":";
        samples(times);
        std::cout << '}';
        first = false;
    };

    const unsigned n = unsigned(bytes / 16);
    for (unsigned i = 0; i < n / 4; ++i) {
        expected[i] = 0;
        for (unsigned j = 0; j < 16; ++j) expected[i] ^= input[i + j * (n / 4)];
    }
    run("stream_read_uvec4", bytes / 16, [&] { xor_planes_kernel<16><<<grid(n / 16), width>>>(src.ptr, dst.ptr, n / 16); });
    expected = input;
    run("stream_copy_uvec4", bytes, [&] { copy_uvec4_kernel<<<grid(n), width>>>(src.ptr, dst.ptr, n); });

    const unsigned sb8_count = unsigned(bytes / 144);
    for (unsigned i = 0; i < sb8_count; ++i) {
        expected[i] = 0;
        for (unsigned p = 0; p < 9; ++p)
            for (unsigned w = 0; w < 4; ++w) expected[i] ^= input[4 * (i + p * sb8_count) + w];
    }
    run("sb8_144b", sb8_count * 4ull, [&] { xor_planes_kernel<9><<<grid(sb8_count), width>>>(src.ptr, dst.ptr, sb8_count); });

    struct StridedCfg { const char *name; unsigned words; };
    for (const StridedCfg &cfg : {StridedCfg{"aos_18b", 9}, {"aos_34b", 17}, {"aos_144b", 72}}) {
        unsigned count = unsigned(bytes / (2 * cfg.words));
        for (unsigned i = 0; i < count; ++i) {
            expected[i] = 0;
            for (unsigned j = 0; j < cfg.words; ++j) {
                size_t idx = size_t(i) * cfg.words + j;
                expected[i] += (input[idx / 2] >> (16 * (idx % 2))) & 65535u;
            }
        }
        run(cfg.name, count * 4ull, [&] {
            strided_kernel<<<grid(count), width>>>(reinterpret_cast<uint16_t *>(src.ptr),
                reinterpret_cast<uint32_t *>(dst.ptr), count, cfg.words);
        });
    }

    for (unsigned fpb = 1; fpb <= 64; fpb *= 2) {
        unsigned steps = 4 * fpb;
        uint32_t lut[32];
        for (unsigned i = 0; i < 32; ++i) {
            float v = float(i);
            for (unsigned j = 0; j < steps; ++j) v = std::fma(v, 0.999f, 0.25f);
            std::memcpy(&lut[i], &v, sizeof(v));
        }
        for (size_t i = 0; i < input.size(); ++i) expected[i] = lut[input[i] & 31];
        run("fp32_" + std::to_string(fpb), bytes, [&] {
            fp32_fma_kernel<<<grid(n), width>>>(src.ptr, reinterpret_cast<float4 *>(dst.ptr), n, steps);
        });
    }

    constexpr unsigned half_steps = 512;
    unsigned h_lut[32];
    for (unsigned i = 0; i < 32; ++i) {
        half v = __float2half_rn(i);
        for (unsigned j = 0; j < half_steps; ++j)
            v = __float2half_rn(std::fma(__half2float(v), 0.998046875f, 0.25f));
        h_lut[i] = __half_as_ushort(v);
    }
    for (size_t i = 0; i < input.size(); ++i)
        expected[i] = h_lut[input[i] & 31] | (h_lut[(input[i] >> 5) & 31] << 16);
    run("peak_half", bytes, [&] { fp16_fma_kernel<<<grid(n), width>>>(src.ptr, dst.ptr, n, half_steps); });

    std::cout << "},\"vram_peak_bytes\":" << std::max(dev.peak_delta, (dev.prop.integrated ? 5 : 2) * bytes + dev.context_bytes)
              << ",\"generated_at\":\"" << timestamp() << "\",\"validation_ok\":true}\n";
}
#endif

int main(int argc, char **argv) try {
    std::cout << std::setprecision(17);
#ifdef SANDRUNE_DISCOVERY
    require(argc == 2, "usage: cuda_discover DEVICE");
    Device dev(number(argv[1], 0, 65535));
    dev.describe();
    std::cout << '\n';
#else
    require(argc == 7, "usage: cuda_roof_probe DEVICE SIZE_MIB CAP_MIB REPS ITERS INVOCATION_ID");
    Device dev(number(argv[1], 0, 65535));
    measure(dev, number(argv[2], 4, 2048) * MiB, number(argv[3], 1, 149) * MiB,
            number(argv[4], 3, 1000), number(argv[5], 1, 1000), argv[6]);
#endif
    return 0;
} catch (const DeviceUnavailable &e) {
    std::cerr << e.what() << '\n';
    return 2;
} catch (const BudgetExceeded &e) {
    std::cerr << e.what() << '\n';
    return 3;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
