// For a signed iOS host define SANDRUNE_EMBEDDED and call sandrune_metal_roof on a worker thread.
#include "metal_bench.h"
using namespace bench;
static const char *source = R"msl(
#include <metal_stdlib>
using namespace metal;
struct Params { uint offset, count, step, rounds; };
#define INPUTS device const uint4 *src [[buffer(0)]], device uint4 *dst [[buffer(1)]], constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]
kernel void stream_read_uvec4(INPUTS) {
    uint4 v=0;
    for(uint j=0;j<16;j++) {
        uint idx=i+j*(p.count/16)+p.offset;
        v ^= src[idx>=p.count ? idx-p.count : idx];
    }
    dst[i]=v;
}
kernel void stream_read_contig(INPUTS, uint lane [[thread_index_in_threadgroup]],
                               uint width [[threads_per_threadgroup]]) {
    uint4 v=0;
    uint base=(i-lane)*16+lane+p.offset;
    for(uint j=0;j<16;j++) {
        uint idx=base+j*width;
        v ^= src[idx>=p.count ? idx-p.count : idx];
    }
    dst[i]=v;
}
kernel void stream_copy_uvec4(INPUTS) {
    uint idx=i+p.offset;
    dst[i]=src[idx>=p.count ? idx-p.count : idx];
}
kernel void strided_qblock_read(INPUTS) {
    if (p.rounds != 0) {
        uint4 packed=0;
        for(uint j=0;j<9;j++) packed ^= src[i+j*p.count];
        reinterpret_cast<device uint *>(dst)[i]=packed.x^packed.y^packed.z^packed.w;
        return;
    }
    device const ushort *words=reinterpret_cast<device const ushort *>(src);
    uint sum=0;
    for(uint j=0;j<p.step;j++) sum+=words[i*p.step+j];
    reinterpret_cast<device uint *>(dst)[i]=sum;
}
kernel void fma_intensity_sweep(INPUTS) {
    float4 v=float4(src[i]&uint4(1023u));
    for(uint j=0;j<p.rounds;j++) v=fma(v,float4(0.999f),float4(0.25f));
    dst[i]=as_type<uint4>(v);
}
kernel void peak_half(INPUTS) {
    half4 a=half4(src[i]&uint4(31u)), b=a+32.0h, c=a+64.0h, d=a+96.0h;
    half4 factor=half4(half(p.step));
    for(uint j=0;j<p.rounds;j++) {
        a=fma(a,factor,half4(1.0h)); b=fma(b,factor,half4(1.0h));
        c=fma(c,factor,half4(1.0h)); d=fma(d,factor,half4(1.0h));
    }
    dst[i]=uint4(as_type<uint2>(a),as_type<uint2>(b));
    dst[i+p.count]=uint4(as_type<uint2>(c),as_type<uint2>(d));
}
)msl";
static uint32_t fnv(const void *data, size_t bytes) {
    uint32_t h = 2166136261u;
    auto p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < bytes; i++)
        h = (h ^ p[i]) * 16777619u;
    check(h != 0, "zero FNV-1a");
    return h;
}
extern "C" int sandrune_metal_roof(int argc, char **argv) {
    @autoreleasepool {
        try {
            Args args(argc, argv, {"--device", "--cold-pool-mib", "--iters", "--reps", "--json-out"});
            unsigned index = args.number("--device", 0, 0, 31),
                     mib = args.number("--cold-pool-mib", 128, 65, 256);
            unsigned reps = args.number("--reps", 11, 7, 1000), iters = args.number("--iters", 3, 1, 1000);
            size_t bytes = mib * MiB, requested = 2 * bytes;
            GPU gpu(index, requested);
            NSDictionary *powerBefore = powerState();
            Buffer src = gpu.buffer(bytes), dst = gpu.buffer(bytes);
            auto words = static_cast<uint32_t *>(src.contents);
            mt19937 rng(42);
            for (size_t i = 0; i < bytes / 4; i++)
                words[i] = rng();
            auto lib = gpu.library([NSString stringWithUTF8String:source]);
            NSMutableDictionary *checks = [@{@"fill_entropy" : @(fnv(words, bytes))} mutableCopy];
            NSMutableDictionary *root = [NSMutableDictionary new];
            struct Params {
                unsigned offset, count, step, rounds;
            };
            auto measure = [&](NSString *name, unsigned threads, Params p,
                               size_t work) -> NSMutableDictionary * {
                auto pipeline = gpu.pipeline(lib, name);
                unsigned width = min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup);
                auto run = [&](unsigned count) {
                    return gpu.time([&](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pipeline];
                        [enc setBuffer:src offset:0 atIndex:0];
                        [enc setBuffer:dst offset:0 atIndex:1];
                        for (unsigned j = 0; j < count; j++) {
                            [enc setBytes:&p length:sizeof p atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(threads, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                            p.offset = (p.offset + p.count / 8) % p.count;
                        }
                    }) / count;
                };
                memset(dst.contents, 0xa5, bytes);
                run(1);
                size_t len = threads * 16ull;
                if ([name isEqualToString:@"strided_qblock_read"])
                    len = threads * 4ull;
                if ([name isEqualToString:@"peak_half"])
                    len *= 2;
                uint32_t actual = fnv(dst.contents, len);
                uint32_t expected = 2166136261u;
                auto append = [&](auto value) {
                    const auto *raw = reinterpret_cast<const uint8_t *>(&value);
                    for (size_t j = 0; j < sizeof(value); ++j)
                        expected = (expected ^ raw[j]) * 16777619u;
                };
                if ([name isEqualToString:@"stream_copy_uvec4"]) {
                    expected = [checks[@"fill_entropy"] unsignedIntValue];
                } else if ([name isEqualToString:@"stream_read_uvec4"]) {
                    for (size_t i = 0; i < len / 4; i++) {
                        uint32_t v = 0;
                        for (unsigned j = 0; j < 16; j++) v ^= words[j * len / 4 + i];
                        append(v);
                    }
                } else if ([name isEqualToString:@"stream_read_contig"]) {
                    check(threads % width == 0, "partial Metal contiguous workgroup");
                    for (size_t i = 0; i < threads; i++)
                        for (unsigned k = 0; k < 4; k++) {
                            uint32_t v = 0;
                            for (unsigned j = 0; j < 16; j++)
                                v ^= words[4 * ((i / width) * width * 16 + j * width + i % width) + k];
                            append(v);
                        }
                } else if ([name isEqualToString:@"strided_qblock_read"]) {
                    for (unsigned i = 0; i < threads; i++) {
                        uint32_t v = 0;
                        if (p.rounds) {
                            for (unsigned j = 0; j < 9; j++)
                                for (unsigned k = 0; k < 4; k++) v ^= words[4 * (i + j * threads) + k];
                        } else {
                            for (unsigned j = 0; j < p.step; j++) {
                                unsigned idx = i * p.step + j;
                                v += (words[idx / 2] >> (16 * (idx % 2))) & 0xffffu;
                            }
                        }
                        append(v);
                    }
                } else if ([name isEqualToString:@"fma_intensity_sweep"]) {
                    float lut[1024];
                    for (unsigned i = 0; i < 1024; i++) {
                        float value = float(i);
                        for (unsigned j = 0; j < p.rounds; j++) value = fmaf(value, 0.999f, 0.25f);
                        lut[i] = value;
                    }
                    for (unsigned i = 0; i < threads * 4; i++) append(lut[words[i] & 1023u]);
                } else if ([name isEqualToString:@"peak_half"]) {
                    // All increments are exact integers below 2048, in two output planes.
                    for (unsigned plane = 0; plane < 2; plane++)
                        for (unsigned i = 0; i < threads; i++)
                            for (unsigned j = 0; j < 8; j++)
                                append(_Float16((words[4 * i + j % 4] & 31u) + 64 * plane + 32 * (j / 4) + p.rounds));
                } else {
                    throw runtime_error("missing CPU reference");
                }
                check(actual == expected, "Metal FNV-1a checksum mismatch");
                NSString *key = name;
                if ([name isEqualToString:@"strided_qblock_read"])
                    key = p.rounds ? @"sb8_144b" : [NSString stringWithFormat:@"aos_%ub", p.step * 2];
                if ([name isEqualToString:@"fma_intensity_sweep"])
                    key = [NSString stringWithFormat:@"fp32_%u", p.rounds / 4];
                checks[key] = @(actual);
                run(1);
                NSMutableArray *samples = [NSMutableArray new];
                for (unsigned r = 0; r < reps; r++)
                    [samples addObject:@(run(iters))];
                return [@{
                    @"samples_us" : samples,
                    @"median_us" : @(percentile(samples, .5)),
                    @"iqr_us" : @(percentile(samples, .75) - percentile(samples, .25)),
                    @"p95_us" : @(percentile(samples, .95)),
                    @"bytes" : @(work),
                    @"expected_checksum" : @(expected),
                    @"checksum" : @(actual)
                } mutableCopy];
            };
            unsigned count = bytes / 16;
            double roof = 0, lower = 0;
            for (NSString *name in @[ @"stream_read_uvec4", @"stream_read_contig", @"stream_copy_uvec4" ]) {
                bool copy = [name isEqualToString:@"stream_copy_uvec4"];
                size_t work = bytes * (copy ? 2 : 1);
                NSMutableDictionary *s = measure(name, copy ? count : count / 16, {0, count, 0, 0}, work);
                double rate = work / [s[@"median_us"] doubleValue] / 1e3;
                s[@"gbs"] = @(rate);
                s[@"ci95_low_gbps"] = @(work / percentile(s[@"samples_us"], 1) / 1e3);
                root[name] = s;
                if (![name isEqualToString:@"stream_read_contig"])
                    root[copy ? @"stream_copy_gbs" : @"stream_read_gbs"] = @(rate);
                roof = max(roof, rate);
                lower = max(lower, [s[@"ci95_low_gbps"] doubleValue]);
            }
            NSMutableDictionary *modes = [NSMutableDictionary new], *eff = [NSMutableDictionary new];
            for (NSString *mode in @[ @"sb8_144b", @"aos_18b", @"aos_34b", @"aos_144b" ]) {
                unsigned block = [mode isEqualToString:@"aos_18b"]   ? 18
                                 : [mode isEqualToString:@"aos_34b"] ? 34
                                                                     : 144;
                unsigned rows = bytes / (256 * block), n = rows * 256;
                unsigned logical = n * block;
                NSMutableDictionary *s =
                    measure(@"strided_qblock_read", n,
                            {0, n, block / 2, unsigned([mode isEqualToString:@"sb8_144b"])}, logical);
                double rate = logical / [s[@"median_us"] doubleValue] / 1e3;
                eff[mode] = @(100 * rate / roof);
                [s addEntriesFromDictionary:@{
                    @"block_bytes" : @(block),
                    @"num_rows" : @(rows),
                    @"blocks_per_row" : @256,
                    @"logical_bytes" : @(logical),
                    @"effective_gbs" : @(rate),
                    @"layout_efficiency_pct" : eff[mode]
                }];
                modes[mode] = s;
            }
            NSMutableArray *sweep = [NSMutableArray new];
            double peak = 0;
            for (unsigned fpb = 1; fpb <= 64; fpb *= 2) {
                NSMutableDictionary *s =
                    measure(@"fma_intensity_sweep", count, {0, count, 0, 4 * fpb}, 2 * bytes);
                double rate = 2 * bytes / [s[@"median_us"] doubleValue] / 1e3;
                [s addEntriesFromDictionary:@{
                    @"flops_per_byte" : @(fpb),
                    @"flops" : @(2 * bytes * fpb),
                    @"achieved_gbs" : @(rate),
                    @"achieved_gflops" : @(rate * fpb)
                }];
                peak = max(peak, rate * fpb);
                [sweep addObject:s];
            }
            constexpr unsigned lanes = 65536, rounds = 1024;
            constexpr uint64_t ops = uint64_t(lanes) * rounds * 32;
            NSMutableDictionary *halfStats = measure(@"peak_half", lanes, {0, lanes, 1, rounds}, lanes * 48);
            halfStats[@"flops"] = @(ops);
            NSString *uuid =
                [NSString stringWithFormat:@"%032llx", (unsigned long long)gpu.device.registryID];
            auto threads = gpu.device.maxThreadsPerThreadgroup;
            auto pipeline = gpu.pipeline(lib, @"stream_read_uvec4");
            NSUInteger recommended = 0;
            if (@available(macOS 10.12, iOS 16.0, *))
                recommended = gpu.device.recommendedMaxWorkingSetSize;
            root[@"device"] = @{
                @"index" : @(index),
                @"name" : gpu.device.name,
                @"vendor_id" : @0x106b,
                @"vendor" : @"Apple",
                @"device_id" : @0,
                @"device_type" : @"integrated_gpu",
                @"api_version" : @"Metal",
                @"driver_version" : NSProcessInfo.processInfo.operatingSystemVersionString,
                @"driver_name" : @"apple_metal",
                @"driver_info" : @"registryID padded to 128 bits",
                @"device_uuid" : uuid,
                @"max_workgroup_size" : @(min(threads.width, pipeline.maxTotalThreadsPerThreadgroup)),
                @"subgroup_size" : @(pipeline.threadExecutionWidth),
                @"max_shmem_bytes" : @(gpu.device.maxThreadgroupMemoryLength),
                @"recommended_working_set_bytes" : @(recommended),
                @"timing_source" : @"gpu_timestamp",
                @"timestamp_period_ns" : @1,
                @"timestamp_valid_bits" : @64,
                @"device_local_total_bytes" : @(NSProcessInfo.processInfo.physicalMemory),
                @"device_local_available_bytes" : @0,
                @"memory_budget_supported" : @NO
            };
            root[@"config"] = @{
                @"size_mib" : @(mib),
                @"size_bytes" : @(bytes),
                @"reps" : @(reps),
                @"warmup" : @1,
                @"iters" : @(iters),
                @"alloc_limit_bytes" : @(gpu.limit),
                @"requested_device_bytes" : @(requested)
            };
            NSDictionary *powerAfter = powerState();
            NSInteger thermalBefore = [powerBefore[@"thermal_state"] integerValue];
            NSInteger thermalAfter = [powerAfter[@"thermal_state"] integerValue];
            [root addEntriesFromDictionary:@{
                @"power_before": powerBefore,
                @"power_after": powerAfter,
                @"throttled": @(thermalBefore < 0 || thermalAfter < 0 || thermalBefore >= 2 || thermalAfter >= 2),
                @"low_power": @([powerBefore[@"low_power"] boolValue] || [powerAfter[@"low_power"] boolValue]),
                @"schema_version" : @"sandrunes.silicon_roof.v1",
                @"units" : @"GB/s (decimal), us, TFLOPS",
                @"backend" : @"metal",
                @"checksums" : checks,
                @"validation_ok" : @YES,
                @"generated_at": generatedAt(),
                @"working_set_bytes": @(requested),
                @"slc_bytes": @(slcBytes(gpu.device.name)),
                @"cache_assisted" : @(requested <= slcBytes(gpu.device.name)),
                @"checksum_algorithm" : @"FNV-1a-32",
                @"empirical_dram_roof_gbps" : @(roof),
                @"ci95_low_gbps" : @(lower),
                @"fp16_fma" : halfStats,
                @"measured_peak_tflops" : @(ops / [halfStats[@"median_us"] doubleValue] / 1e6),
                @"ci95_low_tflops" : @(ops / percentile(halfStats[@"samples_us"], 1) / 1e6),
                @"strided_modes" : modes,
                @"layout_efficiency_pct" : eff,
                @"sb8_vs_aos18_ratio" : @([eff[@"sb8_144b"] doubleValue] / [eff[@"aos_18b"] doubleValue]),
                @"sb8_vs_aos34_ratio" : @([eff[@"sb8_144b"] doubleValue] / [eff[@"aos_34b"] doubleValue]),
                @"fma_sweep" : sweep,
                @"peak_fp32_gflops" : @(peak),
                @"ridge_flop_per_byte" : @(peak / roof)
            }];
            args.write(root);
            return 0;
        } catch (const exception &e) {
            fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
#ifndef SANDRUNE_EMBEDDED
int main(int argc, char **argv) { return sandrune_metal_roof(argc, argv); }
#endif
