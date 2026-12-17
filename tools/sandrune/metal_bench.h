// Shared macOS/iOS Metal benchmark primitives. Build with -fobjc-arc -std=c++17.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <TargetConditionals.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace bench {
using namespace std;
constexpr size_t MiB = 1 << 20;
inline void check(bool ok, const char *msg) {
    if (!ok)
        throw runtime_error(msg ?: "Metal operation failed");
}
inline NSString *generatedAt() {
    return [[NSISO8601DateFormatter new] stringFromDate:[NSDate date]];
}
inline size_t slcBytes(NSString *name) {
    if ([name hasSuffix:@" GPU"]) name = [name substringToIndex:name.length - 4];
    if ([name isEqualToString:@"Apple M1"]) return 8 * MiB;
    if ([name isEqualToString:@"Apple M4"]) return 16 * MiB;
    if ([name isEqualToString:@"Apple A17 Pro"] || [name isEqualToString:@"Apple A18 Pro"]) return 24 * MiB;
    return 64 * MiB;
}
inline NSDictionary *powerState() {
    NSProcessInfo *info = NSProcessInfo.processInfo;
    NSInteger thermal = -1;
    bool low = false;
    if (@available(macOS 10.15, iOS 13.0, *)) {
        thermal = info.thermalState;
#if TARGET_OS_OSX
        if (@available(macOS 12.0, *)) low = info.lowPowerModeEnabled;
#else
        low = info.lowPowerModeEnabled;
#endif
    }
    return @{@"thermal_state": @(thermal), @"low_power": @(low)};
}
struct Args {
    map<string, string> args;
    Args(int argc, char **argv, initializer_list<string> allowed) {
        for (int i = 1; i < argc; i += 2) {
            check(i + 1 < argc && find(allowed.begin(), allowed.end(), argv[i]) != allowed.end() &&
                      args.emplace(argv[i], argv[i + 1]).second,
                  "unknown, duplicate or incomplete option");
        }
    }
    unsigned number(string key, unsigned fallback, unsigned lo, unsigned hi) const {
        if (!args.count(key))
            return fallback;
        auto s = args.at(key);
        check(s.find_first_not_of("0123456789") == string::npos, "invalid unsigned integer");
        auto n = stoul(s);
        check(n >= lo && n <= hi, "argument outside safe range");
        return unsigned(n);
    }
    void write(NSDictionary *data) const {
        NSError *err = nil;
        NSData *json = [NSJSONSerialization dataWithJSONObject:data options:0 error:&err];
        check(json != nil, err.localizedDescription.UTF8String);
        if (args.count("--json-out")) {
            NSString *path = [NSString stringWithUTF8String:args.at("--json-out").c_str()];
            check([json writeToFile:path options:NSDataWritingAtomic error:&err], "cannot save receipt");
        }
        check(fwrite(json.bytes, 1, json.length, stdout) == json.length, "stdout write failed");
        puts("");
    }
};
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
struct GPU {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    size_t limit;
    GPU(unsigned index, size_t bytes) {
#if TARGET_OS_OSX
        NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
        check(index < devices.count, "invalid Metal device");
        device = devices[index];
#else
        check(index == 0, "iOS supports only device 0");
        device = MTLCreateSystemDefaultDevice();
#endif
        check(device && [device.name hasPrefix:@"Apple "], "Apple GPU required");
        check(device.registryID != 0, "missing Metal device identity");
        limit = min<size_t>(512 * MiB, NSProcessInfo.processInfo.physicalMemory / 8);
        if (@available(macOS 10.12, iOS 16.0, *)) {
            auto recommended = device.recommendedMaxWorkingSetSize;
            if (recommended)
                limit = min<size_t>(limit, recommended / 2);
        }
        check(bytes <= limit && device.currentAllocatedSize <= limit - bytes,
              "Metal working set guard exceeded");
        queue = [device newCommandQueue];
        check(queue != nil, "no command queue");
    }
    Buffer buffer(size_t n) {
        check(n <= device.maxBufferLength, "buffer too large");
        Buffer b = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
        check(b != nil, "Metal allocation failed");
        return b;
    }
    id<MTLLibrary> library(NSString *source) {
        MTLCompileOptions *options = [MTLCompileOptions new];
#if (TARGET_OS_OSX && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || (__IPHONE_OS_VERSION_MAX_ALLOWED >= 180000)
        if (@available(macOS 15.0, iOS 18.0, *)) {
            options.mathMode = MTLMathModeSafe;
        } else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:source options:options error:&err];
        check(lib != nil, err.localizedDescription.UTF8String);
        return lib;
    }
    Pipeline pipeline(id<MTLLibrary> lib, NSString *name) {
        auto fn = [lib newFunctionWithName:name];
        check(fn != nil, "missing kernel");
        NSError *err = nil;
        auto p = [device newComputePipelineStateWithFunction:fn error:&err];
        check(p != nil, err.localizedDescription.UTF8String);
        return p;
    }
    template <class Encode> double time(Encode encode) {
        @autoreleasepool {
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            check(enc != nil, "command encoder unavailable");
            encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            check(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription.UTF8String);
            double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
            check(isfinite(us) && us > 0, "invalid GPU timestamps");
            return us;
        }
    }
};
inline double percentile(NSArray<NSNumber *> *values, double p) {
    NSArray *sorted = [values sortedArrayUsingSelector:@selector(compare:)];
    double pos = p * (sorted.count - 1);
    double a = [sorted[size_t(pos)] doubleValue], b = [sorted[size_t(ceil(pos))] doubleValue];
    return a + (b - a) * (pos - floor(pos));
}
} // namespace bench
