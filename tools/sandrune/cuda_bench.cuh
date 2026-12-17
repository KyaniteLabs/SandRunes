#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cuda_bench {
constexpr size_t MiB = 1 << 20;

inline void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

inline void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

inline int number(const char *arg, int low, int high) {
    size_t pos;
    int value = std::stoi(arg, &pos);
    require(!arg[pos] && value >= low && value <= high, "argument out of range");
    return value;
}

inline std::string uuid(const cudaDeviceProp &p) {
    std::ostringstream out;
    for (unsigned char c : p.uuid.bytes)
        out << std::hex << std::setw(2) << std::setfill('0') << unsigned(c);
    return out.str();
}

inline std::string quoted(const char *s) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c; (c = *s++);) {
        if (c == '"' || c == '\\') out << '\\' << char(c);
        else if (c < 32 || c >= 127)
            out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << unsigned(c);
        else out << char(c);
    }
    out << '"';
    return out.str();
}

inline std::string timestamp() {
    auto now = std::time(nullptr);
    char time[32];
    require(std::strftime(time, sizeof(time), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now)) > 0,
            "cannot format UTC timestamp");
    return time;
}

// cudaMemGetInfo requires a context. Sample the device before creating one so
// the memory guard includes the CUDA context on discrete devices.
class NvmlMemory {
    struct Memory {
        unsigned long long total, free, used;
    };
#ifdef _WIN32
    HMODULE library = nullptr;
    void *symbol(const char *name) const {
        return reinterpret_cast<void *>(GetProcAddress(library, name));
    }
#else
    void *library = nullptr;
    void *symbol(const char *name) const { return dlsym(library, name); }
#endif
    void *handle = nullptr;
    int (*memory)(void *, Memory *) = nullptr;

public:
    ~NvmlMemory() {
        if (!library) return;
        auto shutdown = reinterpret_cast<int (*)()>(symbol("nvmlShutdown"));
        if (shutdown) shutdown();
#ifdef _WIN32
        FreeLibrary(library);
#else
        dlclose(library);
#endif
    }

    void open(const std::string &hex) {
#ifdef _WIN32
        library = LoadLibraryA("nvml.dll");
#else
        library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
        require(library != nullptr, "NVML is required to account for the discrete CUDA context");
        auto init = reinterpret_cast<int (*)()>(symbol("nvmlInit_v2"));
        auto device = reinterpret_cast<int (*)(const char *, void **)>(symbol("nvmlDeviceGetHandleByUUID"));
        memory = reinterpret_cast<int (*)(void *, Memory *)>(symbol("nvmlDeviceGetMemoryInfo"));
        require(init && device && memory && init() == 0, "NVML memory accounting unavailable");
        std::string id = hex;
        for (unsigned pos : {20, 16, 12, 8}) id.insert(pos, "-");
        require(device(("GPU-" + id).c_str(), &handle) == 0 ||
                device(("MIG-" + id).c_str(), &handle) == 0, "CUDA device UUID unavailable in NVML");
    }

    size_t free_bytes() const {
        Memory snapshot{};
        require(memory && memory(handle, &snapshot) == 0 && snapshot.total > 0,
                "NVML could not measure free CUDA memory");
        return snapshot.free;
    }
};

inline size_t host_available_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    require(GlobalMemoryStatusEx(&memory) != 0, "cannot measure UMA host memory");
    return memory.ullAvailPhys;
#else
    std::ifstream meminfo("/proc/meminfo");
    std::string name, line;
    size_t kib;
    while (meminfo >> name) {
        if (name == "MemAvailable:" && meminfo >> kib) return kib * 1024;
        std::getline(meminfo, line);
    }
    throw std::runtime_error("cannot measure UMA host memory");
#endif
}

class DeviceUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class BudgetExceeded : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct Device {
    int index;
    cudaDeviceProp prop{};
    size_t free_bytes, total_bytes, context_bytes, peak_delta = 0;
    NvmlMemory nvml;
    size_t initial_free;

    explicit Device(int idx) : index(idx) {
        int count;
        cudaError_t result = cudaGetDeviceCount(&count);
        if (result == cudaErrorNoDevice || result == cudaErrorInsufficientDriver)
            throw DeviceUnavailable(cudaGetErrorString(result));
        check(result);
        if (index < 0 || index >= count) throw DeviceUnavailable("CUDA device index unavailable");
        check(cudaGetDeviceProperties(&prop, index));
        if (!prop.integrated) nvml.open(uuid(prop));
        initial_free = prop.integrated ? host_available_bytes() : nvml.free_bytes();
        check(cudaSetDevice(index));
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        size_t after_context = prop.integrated ? host_available_bytes() : nvml.free_bytes();
        context_bytes = initial_free - std::min(initial_free, after_context);
    }

    size_t available_budget() const {
        return prop.integrated ? std::min(free_bytes, host_available_bytes()) / 2 : free_bytes / 2;
    }

    void guard(size_t bytes, size_t cap, size_t host_staging = 0) const {
        const size_t required = bytes + (prop.integrated ? host_staging : 0);
        if (!(context_bytes <= cap && required <= cap - context_bytes && required <= available_budget()))
            throw BudgetExceeded("CUDA context and buffers exceed live memory budget");
    }

    void sample(size_t cap) {
        size_t available, total;
        check(cudaMemGetInfo(&available, &total));
        require(total == total_bytes, "CUDA memory capacity changed");
        size_t delta = context_bytes + free_bytes - std::min(available, free_bytes);
        if (!prop.integrated) delta = std::max(delta, initial_free - std::min(initial_free, nvml.free_bytes()));
        peak_delta = std::max(peak_delta, delta);
        if (peak_delta > cap) throw BudgetExceeded("CUDA live memory delta exceeds cap");
    }

    void describe() const {
        int driver, runtime, max_blocks, shared_optin;
        check(cudaDriverGetVersion(&driver));
        check(cudaRuntimeGetVersion(&runtime));
        check(cudaDeviceGetAttribute(&max_blocks, cudaDevAttrMaxBlocksPerMultiprocessor, index));
        check(cudaDeviceGetAttribute(&shared_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, index));
        std::cout << "{\"index\":" << index << ",\"name\":" << quoted(prop.name)
                  << ",\"device_uuid\":\"" << uuid(prop) << "\",\"major\":" << prop.major
                  << ",\"minor\":" << prop.minor << ",\"arch\":\"sm_" << prop.major << prop.minor
                  << "\",\"integrated\":" << (prop.integrated ? "true" : "false")
                  << ",\"context_bytes\":" << context_bytes
                  << ",\"total_global_mem\":" << prop.totalGlobalMem
                  << ",\"device_local_available_bytes\":" << free_bytes
                  << ",\"available_budget_bytes\":" << available_budget()
                  << ",\"device_local_total_bytes\":" << total_bytes
                  << ",\"multi_processor_count\":" << prop.multiProcessorCount
                  << ",\"warp_size\":" << prop.warpSize
                  << ",\"regs_per_block\":" << prop.regsPerBlock
                  << ",\"regs_per_multiprocessor\":" << prop.regsPerMultiprocessor
                  << ",\"shared_mem_per_block_optin\":" << shared_optin
                  << ",\"shared_mem_per_block\":" << prop.sharedMemPerBlock
                  << ",\"max_threads_per_multiprocessor\":" << prop.maxThreadsPerMultiProcessor
                  << ",\"max_threads_per_block\":" << prop.maxThreadsPerBlock
                  << ",\"max_blocks_per_multiprocessor\":" << max_blocks
                  << ",\"l2_cache_size\":" << prop.l2CacheSize
                  << ",\"driver_version\":\"" << driver << "\",\"api_version\":\"" << runtime << "\"}";
    }
};

inline void cleanup(cudaError_t status) noexcept {
    if (status != cudaSuccess) {
        std::cerr << "CUDA cleanup failed: " << cudaGetErrorString(status) << '\n';
        std::terminate();
    }
}

template<class T> struct Buffer {
    T *ptr = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Buffer() { cleanup(cudaFree(ptr)); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

struct Timer {
    cudaEvent_t start, stop;
    Timer() {
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
    }
    ~Timer() { cleanup(cudaEventDestroy(start)); cleanup(cudaEventDestroy(stop)); }

    template<class Launch> double us(Launch launch) {
        check(cudaEventRecord(start));
        launch();
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        require(std::isfinite(ms) && ms > 0, "invalid CUDA event duration");
        return ms * 1000.0;
    }
};

inline void samples(const std::vector<double> &values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i)
        std::cout << (i ? "," : "") << values[i];
    std::cout << ']';
}
}
