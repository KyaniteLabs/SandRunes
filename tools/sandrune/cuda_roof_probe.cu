// Compile with -DSANDRUNE_DISCOVERY to query the runtime without device code.
#include "cuda_bench.cuh"
using namespace cuda_bench;

#ifndef SANDRUNE_DISCOVERY
#include <cuda_fp16.h>
#include <cstring>

__global__ void stream(const uint4 *src, uint4 *dst, unsigned n, bool copy) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (copy) {
        dst[i] = src[i];
        return;
    }
    uint4 v{};
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        uint4 x = src[i + j * n];
        v.x ^= x.x; v.y ^= x.y; v.z ^= x.z; v.w ^= x.w;
    }
    dst[i] = v;
}

__global__ void sb8(const uint4 *src, uint32_t *dst, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint4 v{};
    #pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        uint4 x = src[i + j * count];
        v.x ^= x.x; v.y ^= x.y; v.z ^= x.z; v.w ^= x.w;
    }
    dst[i] = v.x ^ v.y ^ v.z ^ v.w;
}

__global__ void strided(const uint16_t *src, uint32_t *dst, unsigned count, unsigned words) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t sum = 0;
    for (unsigned j = 0; j < words; ++j) sum += src[i * words + j];
    dst[i] = sum;
}

__global__ void fp32_fma(const uint4 *src, float4 *dst, unsigned n, unsigned steps) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 x = src[i];
    float4 a = make_float4(x.x & 31, x.y & 31, x.z & 31, x.w & 31);
    #pragma unroll 8
    for (unsigned j = 0; j < steps; ++j) {
        a.x = fmaf(a.x, 0.999f, 0.25f);
        a.y = fmaf(a.y, 0.999f, 0.25f);
        a.z = fmaf(a.z, 0.999f, 0.25f);
        a.w = fmaf(a.w, 0.999f, 0.25f);
    }
    dst[i] = a;
}

__global__ void fp16_fma(const uint4 *src, uint4 *dst, unsigned n, unsigned steps) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 x = src[i];
    unsigned v[] = {x.x, x.y, x.z, x.w};
    half2 a[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        a[j] = __floats2half2_rn(v[j] & 31, (v[j] >> 5) & 31);
    #pragma unroll 8
    for (unsigned j = 0; j < steps; ++j) {
        #pragma unroll
        for (unsigned l = 0; l < 4; ++l)
            a[l] = __hfma2(a[l], __float2half2_rn(0.998046875f), __float2half2_rn(0.25f));
    }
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
        uint32_t word = uint32_t(i) + 42u;
        word = (word ^ (word >> 16)) * 0x7feb352du;
        word = (word ^ (word >> 15)) * 0x846ca68bu;
        input[i] = word ^ (word >> 16);
    }
    check(cudaMemcpy(src.ptr, input.data(), bytes, cudaMemcpyHostToDevice));
    Timer timer;
    unsigned width = std::min(256, dev.prop.maxThreadsPerBlock);
    std::cout << "{\"device\":";
    dev.describe();
    std::cout << ",\"invocation_id\":" << quoted(invocation) << ",\"size_bytes\":" << bytes << ",\"fill_entropy\":" << fnv(input.data(), 64)
              << ",\"reps\":" << reps << ",\"iters\":" << iters
              << ",\"alloc_limit_bytes\":" << cap << ",\"measurements\":{";
    bool first = true;
    auto run = [&](const std::string &name, size_t output_bytes, auto launch) {
        check(cudaMemset(dst.ptr, 0xa5, output_bytes));
        launch();
        check(cudaGetLastError());
        check(cudaMemcpy(output.data(), dst.ptr, output_bytes, cudaMemcpyDeviceToHost));
        auto actual = fnv(output.data(), output_bytes);
        auto reference = fnv(expected.data(), output_bytes);
        require(actual && actual == reference, "CUDA roof CPU checksum mismatch");
        dev.sample(cap);
        std::vector<double> times;
        for (int rep = 0; rep < reps; ++rep) {
            times.push_back(timer.us([&] {
                for (int i = 0; i < iters; ++i) {
                    launch();
                    check(cudaGetLastError());
                }
            }) / iters);
            dev.sample(cap);
        }
        // Publish the deterministic prefix that the receipt validator independently rebuilds.
        const auto prefix = fnv(output.data(), 64);
        std::cout << (first ? "" : ",") << '"' << name << "\":{\"checksum\":" << prefix
                  << ",\"expected_checksum\":" << fnv(expected.data(), 64)
                  << ",\"audit_checksum\":" << prefix
                  << ",\"samples_us\":";
        samples(times);
        std::cout << '}';
        first = false;
    };
    auto grid = [&](unsigned n) { return (n + width - 1) / width; };
    unsigned n = bytes / 16;
    for (unsigned i = 0; i < n / 4; ++i) {
        expected[i] = 0;
        for (unsigned j = 0; j < 16; ++j) expected[i] ^= input[i + j * (n / 4)];
    }
    run("stream_read_uvec4", bytes / 16, [&] {
        stream<<<grid(n / 16), width>>>(src.ptr, dst.ptr, n / 16, false);
    });
    expected = input;
    run("stream_copy_uvec4", bytes, [&] { stream<<<grid(n), width>>>(src.ptr, dst.ptr, n, true); });

    unsigned sb8_count = bytes / 144;
    for (unsigned i = 0; i < sb8_count; ++i) {
        expected[i] = 0;
        for (unsigned plane = 0; plane < 9; ++plane)
            for (unsigned word = 0; word < 4; ++word)
                expected[i] ^= input[4 * (i + plane * sb8_count) + word];
    }
    run("sb8_144b", sb8_count * 4ull, [&] {
        sb8<<<grid(sb8_count), width>>>(src.ptr, reinterpret_cast<uint32_t *>(dst.ptr), sb8_count);
    });
    const char *names[] = {"aos_18b", "aos_34b", "aos_144b"};
    unsigned words[] = {9, 17, 72};
    for (unsigned mode = 0; mode < 3; ++mode) {
        unsigned count = bytes / (2 * words[mode]);
        auto at = [&](size_t i) { return (input[i / 2] >> (16 * (i % 2))) & 65535; };
        for (unsigned i = 0; i < count; ++i) {
            expected[i] = 0;
            for (unsigned j = 0; j < words[mode]; ++j)
                expected[i] += at(i * words[mode] + j);
        }
        run(names[mode], count * 4ull, [&] {
            strided<<<grid(count), width>>>(reinterpret_cast<uint16_t *>(src.ptr),
                reinterpret_cast<uint32_t *>(dst.ptr), count, words[mode]);
        });
    }
    for (unsigned fpb = 1; fpb <= 64; fpb *= 2) {
        unsigned steps = 4 * fpb;
        uint32_t lookup[32];
        for (unsigned i = 0; i < 32; ++i) {
            float value = i;
            for (unsigned j = 0; j < steps; ++j) value = std::fma(value, 0.999f, 0.25f);
            std::memcpy(&lookup[i], &value, sizeof(value));
        }
        for (size_t i = 0; i < input.size(); ++i) expected[i] = lookup[input[i] & 31];
        run("fp32_" + std::to_string(fpb), bytes, [&] {
            fp32_fma<<<grid(n), width>>>(src.ptr, reinterpret_cast<float4 *>(dst.ptr), n, steps);
        });
    }
    constexpr unsigned half_steps = 512;
    unsigned half_lookup[32];
    for (unsigned i = 0; i < 32; ++i) {
        half value = __float2half_rn(i);
        for (unsigned j = 0; j < half_steps; ++j)
            value = __float2half_rn(std::fma(__half2float(value), 0.998046875f, 0.25f));
        half_lookup[i] = __half_as_ushort(value);
    }
    for (size_t i = 0; i < input.size(); ++i)
        expected[i] = half_lookup[input[i] & 31] | (half_lookup[(input[i] >> 5) & 31] << 16);
    run("peak_half", bytes, [&] { fp16_fma<<<grid(n), width>>>(src.ptr, dst.ptr, n, half_steps); });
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
