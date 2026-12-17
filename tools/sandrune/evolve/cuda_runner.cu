#include "../cuda_bench.cuh"
#include <cuda_fp16.h>
#include <cstring>
#include <random>
using namespace cuda_bench;

__device__ float cuda_load_half(const unsigned char *p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

#include "candidate_a.cuh"
#include "candidate_b.cuh"
#include "invocation.cuh"

namespace {
using Byte = unsigned char;

void put_half(Byte *p, float v) {
    uint16_t bits = __half_as_ushort(__float2half_rn(v));
    p[0] = bits & 255;
    p[1] = bits >> 8;
}

std::vector<float> initialize(std::vector<Byte> &a, std::vector<half> &b, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<float> weights(size_t(M) * K);
    if (QUANT == 0) {
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = (int(rng() % 127) - 63) / 64.0f;
            put_half(&a[2 * i], weights[i]);
        }
    } else if (QUANT == 1) {
        for (size_t i = 0; i < weights.size(); i += 256) {
            Byte *p = a.data() + i / 256 * 144;
            const float d = 1.0f / 1024, dmin = 1.0f / 512;
            put_half(p, d);
            put_half(p + 2, dmin);
            unsigned scales[8], minima[8];
            for (unsigned group = 0; group < 8; ++group) {
                scales[group] = rng() & 63;
                minima[group] = rng() & 63;
            }
            for (unsigned group = 0; group < 4; ++group) {
                p[4 + group] = scales[group] | ((scales[group + 4] >> 4) << 6);
                p[8 + group] = minima[group] | ((minima[group + 4] >> 4) << 6);
                p[12 + group] = (scales[group + 4] & 15) | ((minima[group + 4] & 15) << 4);
            }
            for (unsigned j = 0; j < 256; ++j) {
                unsigned q = rng() & 15;
                p[16 + (j / 64) * 32 + j % 32] |= q << ((j % 64) / 32 * 4);
                weights[i + j] = d * scales[j / 32] * q - dmin * minima[j / 32];
            }
        }
    } else {
        for (size_t i = 0; i < weights.size(); i += 32) {
            Byte *p = a.data() + i / 32 * 34;
            float d = (1 + rng() % 4) / 512.0f;
            put_half(p, d);
            for (unsigned j = 0; j < 32; ++j) {
                int q = int(rng() % 256) - 128;
                p[2 + j] = static_cast<Byte>(q);
                weights[i + j] = d * q;
            }
        }
    }
    for (auto &x : b) x = __float2half_rn((int(rng() % 127) - 63) / 64.0f);
    return weights;
}

template<class Kernel>
void check_kernel(Kernel kernel, const Device &dev, unsigned width, int regs, size_t grid) {
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr, kernel));
    require(attr.numRegs == regs && attr.localSizeBytes == 0 &&
            width <= unsigned(attr.maxThreadsPerBlock) &&
            grid <= unsigned(dev.prop.maxGridSize[0]), "CUDA kernel resource limits or ptxas mismatch");
    require(size_t(regs) * width <= unsigned(dev.prop.regsPerBlock) &&
            attr.sharedSizeBytes <= dev.prop.sharedMemPerBlock, "CUDA block exceeds register or shared memory limit");
}

template<class Kernel>
void launch(Kernel kernel, unsigned grid, unsigned width, const Byte *a, const half *b, float *out) {
    unsigned m = M, n = N, k = K;
    void *params[] = {&a, &b, &out, &m, &n, &k};
    check(cudaLaunchKernel(reinterpret_cast<const void *>(kernel), dim3(grid), dim3(width),
                           params, 0, nullptr));
    check(cudaGetLastError());
}
}

int main(int argc, char **argv) try {
    require(argc == 4, "usage: cuda_runner DEVICE REGS_A REGS_B");
    std::cout << std::setprecision(17);
    Device dev(number(argv[1], 0, 65535));
    require(uuid(dev.prop) == EXPECTED_UUID, "CUDA runner bound to a different GPU");
    constexpr size_t a_bytes = size_t(M) * K / WEIGHT_ELEMENTS * WEIGHT_BYTES;
    constexpr size_t b_count = size_t(N) * K, out_count = size_t(M) * N;
    constexpr size_t grid_a = size_t((M + BM_A - 1) / BM_A) * ((N + BN_A - 1) / BN_A);
    constexpr size_t grid_b = size_t((M + BM_B - 1) / BM_B) * ((N + BN_B - 1) / BN_B);
    constexpr size_t requested = a_bytes * SLOTS + b_count * sizeof(half) + out_count * sizeof(float);
    constexpr size_t host_staging = a_bytes + size_t(M) * K * sizeof(float)
        + b_count * (sizeof(half) + sizeof(float)) + 3 * out_count * sizeof(float);
    static_assert(SLOTS <= 4096 && (4 * ROUNDS + 4) * EFFECTIVE_ITERS <= 200000);
    static_assert(host_staging <= 128 * MiB);
    dev.guard(requested, CAP_BYTES, host_staging);
    check_kernel(candidate_a, dev, BLOCK_A, number(argv[2], 1, 65535), grid_a);
    check_kernel(candidate_b, dev, BLOCK_B, number(argv[3], 1, 65535), grid_b);

    Buffer<Byte> a(a_bytes * SLOTS);
    Buffer<half> b(b_count);
    Buffer<float> out(out_count);
    Timer timer;
    dev.sample(CAP_BYTES);
    std::vector<Byte> host_a(a_bytes);
    std::vector<half> host_b(b_count);
    auto weights = initialize(host_a, host_b, SEED);
    for (unsigned slot = 0; slot < SLOTS; ++slot)
        check(cudaMemcpy(a.ptr + slot * a_bytes, host_a.data(), a_bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(b.ptr, host_b.data(), b_count * sizeof(half), cudaMemcpyHostToDevice));
    std::vector<float> activation(b_count);
    std::transform(host_b.begin(), host_b.end(), activation.begin(), [](half x) { return __half2float(x); });
    std::vector<float> reference(out_count);
    for (unsigned col = 0; col < N; ++col) {
        for (unsigned row = 0; row < M; ++row) {
            double sum = 0;
            for (unsigned j = 0; j < K; ++j)
                sum += double(weights[size_t(row) * K + j]) * activation[size_t(col) * K + j];
            reference[size_t(col) * M + row] = sum;
        }
    }

    std::vector<float> observed(out_count), baseline(out_count);
    std::vector<double> times[2];
    double worst_nmse[2] = {}, max_ab_diff = 0;
    size_t visited = 0, candidate_visited = 0;
    std::vector<bool> candidate_slots(SLOTS, false);
    uint32_t output_checksums[2] = {};
    auto leg = [&](bool is_b, bool timed) {
        double duration = 0;
        const size_t grid = is_b ? grid_b : grid_a;
        const unsigned width = is_b ? BLOCK_B : BLOCK_A;
        auto kernel = is_b ? candidate_b : candidate_a;
        for (unsigned i = 0; i < EFFECTIVE_ITERS; ++i) {
            const size_t slot = visited++ % SLOTS;
            const Byte *src = a.ptr + slot * a_bytes;
            // All-bits-one is a quiet NaN for IEEE float.
            check(cudaMemset(out.ptr, 0xff, out_count * sizeof(float)));
            auto execute = [&] { launch(kernel, grid, width, src, b.ptr, out.ptr); };
            if (timed) duration += timer.us(execute);
            else execute();
            if (timed && is_b && !candidate_slots[slot]) {
                candidate_slots[slot] = true;
                ++candidate_visited;
            }
            check(cudaMemcpy(observed.data(), out.ptr, out_count * sizeof(float), cudaMemcpyDeviceToHost));
            double error = 0, energy = 0;
            for (size_t j = 0; j < out_count; ++j) {
                const double ref = reference[j], value = observed[j];
                require(std::isfinite(value) && std::abs(value - ref) <= 0.001 + 0.0005 * std::abs(ref),
                        "CUDA candidate failed CPU parity");
                if constexpr (QUANT == 0 && K == 33)
                    require(value == ref, "CUDA F16 K=33 tail failed exact CPU parity");
                if (is_b) {
                    double diff = std::abs(value - baseline[j]);
                    max_ab_diff = std::max(max_ab_diff, diff);
                    require(diff <= 0.002 + 0.001 * std::abs(ref), "CUDA candidate failed AB parity");
                }
                error += (ref - value) * (ref - value);
                energy += ref * ref;
            }
            worst_nmse[is_b] = std::max(worst_nmse[is_b], error / std::max(energy, 1e-30));
            if constexpr (QUANT == 0 && K == 33) {
                uint32_t hash = 2166136261u;
                const auto *bytes = reinterpret_cast<const Byte *>(observed.data());
                for (size_t i = 0; i < std::min<size_t>(M, 16) * sizeof(float); ++i)
                    hash = (hash ^ bytes[i]) * 16777619u;
                output_checksums[is_b] = hash;
            }
            if (!is_b) baseline.swap(observed);
        }
        dev.sample(CAP_BYTES);
        return duration / EFFECTIVE_ITERS;
    };
    leg(false, false);
    leg(true, false);
    for (unsigned r = 0; r < ROUNDS; ++r) {
        bool start_b = r % 2;
        double first = leg(start_b, true);
        double second = leg(!start_b, true);
        double third = leg(!start_b, true);
        double fourth = leg(start_b, true);
        times[start_b].push_back((first + fourth) / 2);
        times[!start_b].push_back((second + third) / 2);
    }
    std::cout << "{\"device\":";
    dev.describe();
    std::cout << ",\"generated_at\":\"" << timestamp() << "\",\"invocation_id\":\"" << INVOCATION_ID
              << "\",\"source_a_sha256\":\"" << SOURCE_A_SHA256
              << "\",\"source_b_sha256\":\"" << SOURCE_B_SHA256
              << "\",\"timing_source\":\"gpu_timestamp\",\"baab_alternation\":true"
              << ",\"a_parity_ok\":true,\"b_parity_ok\":true,\"ab_parity_ok\":true"
              << ",\"a_nmse\":" << worst_nmse[0] << ",\"b_nmse\":" << worst_nmse[1]
              << ",\"exact_f16_k33_parity\":" << (QUANT == 0 && K == 33 ? "true" : "false")
              << ",\"a_output_checksum\":" << output_checksums[0]
              << ",\"b_output_checksum\":" << output_checksums[1]
              << ",\"max_ab_diff\":" << max_ab_diff << ",\"cold_pool_slots\":" << SLOTS
              << ",\"cold_pool_visited_slots\":" << candidate_visited
              << ",\"cold_pool_visited_bytes\":" << a_bytes * candidate_visited
              << ",\"cold_pool_bytes\":" << a_bytes * SLOTS << ",\"requested_device_bytes\":" << requested
              << ",\"effective_iters\":" << EFFECTIVE_ITERS
              << ",\"vram_peak_bytes\":" << std::max(dev.peak_delta, requested + (dev.prop.integrated ? host_staging : 0) + dev.context_bytes) << ",\"samples_a_us\":";
    samples(times[0]);
    std::cout << ",\"samples_b_us\":";
    samples(times[1]);
    std::cout << "}\n";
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
