// Define SANDRUNE_EMBEDDED for an iOS app and call sandrune_metal_abba off the UI thread.
#include "../metal_bench.h"
#import <CommonCrypto/CommonDigest.h>
using namespace bench;
struct Shape {
    unsigned m, n, k, pad;
};
static NSDictionary *powerState() {
    NSProcessInfo *info = NSProcessInfo.processInfo;
    bool low = false;
    if (@available(macOS 12.0, iOS 9.0, *)) low = info.isLowPowerModeEnabled;
    return @{@"thermal_state": @(info.thermalState), @"low_power": @(low)};
}
struct Variant {
    NSString *sha256;
    NSDictionary *geometry() const {
        return @{@"tg": @(tg), @"bm": @(bm), @"bn": @(bn)};
    }
    Pipeline p;
    unsigned tg, bm, bn;
    Variant(GPU &gpu, const Args &args, string suffix) {
        NSString *path = [NSString stringWithUTF8String:args.args.at("--source" + suffix).c_str()];
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSASCIIStringEncoding
                                                        error:&error];
        check(source != nil, error.localizedDescription.UTF8String);
        NSData *data = [source dataUsingEncoding:NSASCIIStringEncoding];
        check(data && data.length <= UINT32_MAX, "invalid source length");
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(data.bytes, CC_LONG(data.length), digest);
        NSMutableString *hex = [NSMutableString new];
        for (auto byte : digest) [hex appendFormat:@"%02x", unsigned(byte)];
        sha256 = hex;
        p = gpu.pipeline(gpu.library(source), @"candidate");
        check(p.threadExecutionWidth == 32, "unexpected SIMD width");
        tg = args.number("--tg" + suffix, 128, 32, p.maxTotalThreadsPerThreadgroup);
        check(tg % 32 == 0 && tg <= p.maxTotalThreadsPerThreadgroup, "invalid threads");
        bm = args.number("--bm" + suffix, 4, 1, 256);
        bn = args.number("--bn" + suffix, 1, 1, 256);
    }
};
template <typename T> static void evaluate(const Args &args) {
    Shape s = {args.number("--m", 4096, 1, 65536), args.number("--n", 1, 1, 65536),
               args.number("--k", 4096, 1, 65536), 0};
    size_t na = size_t(s.m) * s.k, nb = size_t(s.n) * s.k, nd = size_t(s.m) * s.n;
    size_t payload = na * sizeof(T), stride = (payload + 255) & ~size_t(255);
    size_t target = args.number("--cold-pool-mib", 128, 0, 512) * MiB;
    size_t slots = max<size_t>(1, (target + payload - 1) / payload);
    unsigned rounds = args.number("--rounds", 11, 2, 1000), iters = args.number("--iters", 10, 1, 10000);
    check(slots <= 10000, "too many cold slots for shape");
    iters = unsigned(((iters + slots - 1) / slots) * slots);
    size_t bytes = stride * slots + nb * sizeof(T) + nd * 4 * 4;
    GPU gpu(args.number("--device", 0, 0, 31), bytes);
    Variant a(gpu, args, ""), b(gpu, args, "-b");
    Buffer A = gpu.buffer(stride * slots), B = gpu.buffer(nb * sizeof(T)), D = gpu.buffer(nd * 4);
    unsigned seed = args.number("--seed", 42, 0, 0xffffffffu);
    mt19937 rng(seed);
    const string &op = args.args.at("--op");
    check(op == "mul_mm_scalar" || op == "mul_mat_vec_fp", "invalid operation");
    size_t workingSet = payload * slots + nb * sizeof(T) + nd * sizeof(float);
    size_t slc = slcBytes(gpu.device.name);
    auto initData = [&](Buffer buf, size_t n) {
        auto values = static_cast<T *>(buf.contents);
        for (size_t i = 0; i < n; i++)
            values[i] = T((int(rng() % 200001) - 100000) / 400003.f);
    };
    initData(A, stride * slots / sizeof(T));
    initData(B, nb);
    auto run = [&](const Variant &v, unsigned repeats) {
        return gpu.time([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:v.p];
            [enc setBuffer:B offset:0 atIndex:1];
            [enc setBuffer:D offset:0 atIndex:2];
            [enc setBytes:&s length:sizeof s atIndex:3];
            for (unsigned i = 0; i < repeats; i++) {
                [enc setBuffer:A offset:(i % slots) * stride atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((s.m + v.bm - 1) / v.bm, (s.n + v.bn - 1) / v.bn, 1)
                    threadsPerThreadgroup:MTLSizeMake(v.tg, 1, 1)];
            }
        }) / repeats;
    };
    vector<float> ref(nd), first(nd);
    auto x = static_cast<T *>(A.contents), y = static_cast<T *>(B.contents);
    for (unsigned col = 0; col < s.n; col++)
        for (unsigned row = 0; row < s.m; row++) {
            double sum = 0;
            for (unsigned j = 0; j < s.k; j++)
                sum += double(x[row * s.k + j]) * double(y[col * s.k + j]);
            ref[col * s.m + row] = float(sum);
        }
    // Detect accidental half rounding on f32 kernels, including reductions.
    constexpr double nmseLimit = sizeof(T) == 4 ? 1e-9 : 1e-5;
    double diff = 0;
    auto validate = [&](const Variant &v, bool baseline) -> NSMutableDictionary * {
        float *out = static_cast<float *>(D.contents);
        fill_n(out, nd, numeric_limits<float>::quiet_NaN());
        run(v, 1);
        double maxAbs = 0, error = 0, norm = 0;
        for (size_t i = 0; i < nd; i++) {
            check(isfinite(out[i]), "nonfinite or unwritten output");
            double delta = double(out[i]) - ref[i];
            maxAbs = max(maxAbs, abs(delta));
            error += delta * delta;
            norm += double(ref[i]) * ref[i];
            if (baseline)
                first[i] = out[i];
            else
                diff = max(diff, abs(double(first[i]) - out[i]));
        }
        double nmse = error / max(norm, 1e-30);
        return [@{
            @"nmse" : @(nmse),
            @"max_abs_diff" : @(maxAbs),
            @"parity_ok" : @(maxAbs <= 0.01 && nmse <= nmseLimit),
            @"nan_inf" : @0,
            @"shmem_bytes" : @(v.p.staticThreadgroupMemoryLength),
            @"dispatch_width" : @(v.p.threadExecutionWidth)
        } mutableCopy];
    };
    NSMutableDictionary *ra = validate(a, true), *rb = validate(b, false);
    NSMutableArray *sa = [NSMutableArray new], *sb = [NSMutableArray new];
    run(a, iters);
    run(b, iters);
    NSDictionary *before = powerState();
    for (unsigned i = 0; i < rounds; i++) {
        bool reverse = i % 2;
        double t1 = run(reverse ? b : a, iters), t2 = run(reverse ? a : b, iters);
        double t3 = run(reverse ? a : b, iters), t4 = run(reverse ? b : a, iters);
        [(reverse ? sb : sa) addObject:@((t1 + t4) / 2)];
        [(reverse ? sa : sb) addObject:@((t2 + t3) / 2)];
    }
    NSDictionary *after = powerState();
    bool throttled = [before[@"thermal_state"] integerValue] >= NSProcessInfoThermalStateSerious ||
                     [after[@"thermal_state"] integerValue] >= NSProcessInfoThermalStateSerious;
    auto finish = [&](NSMutableDictionary *result, NSArray *samples) {
        double us = percentile(samples, .5);
        result[@"median_us"] = @(us);
        result[@"gflops"] = @(2. * s.m * s.n * s.k / us / 1000.);
        return us;
    };
    double ta = finish(ra, sa), tb = finish(rb, sb);
    // Resample whole ABBA round pairs, preserving within-round drift.
    vector<double> speedups, aa(rounds), bb(rounds);
    auto median = [](vector<double> &v) {
        sort(v.begin(), v.end());
        return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2;
    };
    mt19937 bootstrap(1234);
    uniform_int_distribution<unsigned> pick(0, rounds - 1);
    for (unsigned rep = 0; rep < 1000; ++rep) {
        for (unsigned j = 0; j < rounds; ++j) {
            unsigned r = pick(bootstrap);
            aa[j] = [sa[r] doubleValue];
            bb[j] = [sb[r] doubleValue];
        }
        speedups.push_back((median(aa) / median(bb) - 1) * 100);
    }
    sort(speedups.begin(), speedups.end());
    args.write(@{
        @"generated_at": generatedAt(),
        @"invocation_id": [NSString stringWithUTF8String:args.args.at("--invocation-id").c_str()],
        @"op": [NSString stringWithUTF8String:op.c_str()],
        @"m": @(s.m), @"n": @(s.n), @"k": @(s.k),
        @"dtype": sizeof(T) == 2 ? @"f16" : @"f32",
        @"seed": @(seed), @"device_index": @(args.number("--device", 0, 0, 31)),
        @"source_a_sha256": a.sha256, @"source_b_sha256": b.sha256,
        @"dispatch_geometry": @{@"a": a.geometry(), @"b": b.geometry()},
        @"power_before": before, @"power_after": after,
        @"throttled": @(throttled),
        @"low_power": @([before[@"low_power"] boolValue] || [after[@"low_power"] boolValue]),
        @"working_set_bytes": @(workingSet), @"slc_bytes": @(slc),
        @"ci95_low_pct" : @(speedups[25]),
        @"ci95_high_pct" : @(speedups[975]),
        @"ci95_width_pct" : @(speedups[975] - speedups[25]),
        @"device_name" : gpu.device.name,
        @"device_uuid" : [NSString stringWithFormat:@"%032llx", (unsigned long long)gpu.device.registryID],
        @"mode" : @"abba",
        @"timing_source" : @"gpu_timestamp",
        @"a" : ra,
        @"b" : rb,
        @"ab_parity_ok" : @(diff <= 0.01),
        @"max_ab_diff" : @(diff),
        @"samples_a_us" : sa,
        @"samples_b_us" : sb,
        @"speedup_pct" : @((ta / tb - 1) * 100),
        @"effective_iters" : @(iters),
        @"baab_alternation" : @YES,
        @"cold_pool_mib" : @(target / MiB),
        @"cold_pool_bytes" : @(payload * slots),
        @"cold_pool_visited_slots" : @(slots),
        @"cold_pool_allocated_bytes" : @(stride * slots),
        @"cold_pool_slots" : @(slots),
        @"cache_assisted" : @(workingSet <= slc),
        @"vram_peak_mib" : @(double(bytes) / MiB)
    });
}
extern "C" int sandrune_metal_abba(int argc, char **argv) {
    @autoreleasepool {
        try {
            Args args(argc, argv,
                      {"--invocation-id", "--op", "--device", "--source", "--source-b", "--tg", "--tg-b", "--bm", "--bm-b", "--bn",
                       "--bn-b", "--m", "--n", "--k", "--quant", "--seed", "--cold-pool-mib", "--rounds",
                       "--iters", "--json-out"});
            string quant = args.args.at("--quant");
            if (quant == "f16")
                evaluate<_Float16>(args);
            else if (quant == "f32")
                evaluate<float>(args);
            else
                throw runtime_error("expected f16 or f32");
            return 0;
        } catch (const exception &e) {
            fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
#ifndef SANDRUNE_EMBEDDED
int main(int argc, char **argv) { return sandrune_metal_abba(argc, argv); }
#endif
