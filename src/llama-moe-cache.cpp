#include "llama-moe-cache.h"

#include "llama-moe-cache-policy.h"

#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    // on XNU, both vm.free_count and vm.external_page_count include vm.speculative_count;
    // subtract it from vm.free_count so speculative pages are only counted once
    const size_t free_pages = vm.free_count > vm.speculative_count ? (size_t) (vm.free_count - vm.speculative_count) : 0;
    const size_t pages = free_pages + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs;               // in dst
        const uint8_t * src;                // in a mapping
        size_t          size;
        uint8_t       * dst_host = nullptr; // optional host-tier slot to mirror read bytes into
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so reads run ahead of uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O so worker reads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;     // aligned
        size_t          size;     // aligned
        size_t          n_need;   // bytes that must be read, less than size at EOF
        size_t          align;
        uint8_t       * buf;      // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        uint8_t       * dst_host; // optional host-tier destination slice
        const uint8_t * src;
        size_t          skew;     // of src in buf
        size_t          n;        // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // workers read pieces[n_taken, n_ready), calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align = f->read_alignment();
            if (!f->has_direct_io() || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base == nullptr || reinterpret_cast<uintptr_t>(base) % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        if (stages.empty()) {
            return;
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // backends may already be freed; events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        const uintptr_t pv = reinterpret_cast<uintptr_t>(p);
        for (const file & f : files) {
            const uintptr_t fv = reinterpret_cast<uintptr_t>(f.addr);
            if (pv >= fv && pv - fv <= f.size && size <= f.size - (pv - fv)) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    static void upload_fallback(ggml_backend_t backend, ggml_tensor * dst, size_t dst_offs, const uint8_t * src, uint8_t * dst_host, size_t size) {
        if (dst_host != nullptr) {
            memcpy(dst_host, src, size);
            ggml_backend_tensor_set_async(backend, dst, dst_host, dst_offs, size);
        } else {
            ggml_backend_tensor_set_async(backend, dst, src, dst_offs, size);
        }
    }

    // ranges outside mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                upload_fallback(backend, r.dst, r.offs, r.src, r.dst_host, r.size);
            }
            return;
        }
        stage & st = it->second;

        // workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                upload_fallback(backend, r.dst, r.offs, r.src, r.dst_host, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                uint8_t * host_dst  = r.dst_host != nullptr ? r.dst_host + done : nullptr;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, host_dst, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight; a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                if (p.dst_host != nullptr) {
                    memcpy(p.dst_host, p.buf + p.skew, p.n);
                }
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                upload_fallback(backend, p.dst, p.dst_offs, p.src, p.dst_host, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

}

template <typename F>
static void llama_moe_cache_for_each_fill_run(const std::vector<moe_cache_lru::fill> & fills, F && fn) {
    for (size_t i = 0; i < fills.size();) {
        size_t n = 1;
        while (i + n < fills.size() &&
                fills[i + n].expert == fills[i].expert + (int32_t) n &&
                fills[i + n].slot == fills[i].slot + (int32_t) n) {
            n++;
        }
        fn(fills[i], n);
        i += n;
    }
}

// the runs of the device fills that the host tier serves (select_miss false) or that it reads from the model files (select_miss true)
// a run of served experts stays within one chunk of the tier, its slots are consecutive there
template <typename F>
static void llama_moe_cache_for_each_host_fill_run(
        const std::vector<moe_cache_lru::fill> & fills,
        const std::vector<uint8_t> & host_miss,
        const int32_t * host_slots,
        int32_t chunk_slots,
        bool select_miss,
        F && fn) {
    GGML_ASSERT(fills.size() == host_miss.size());
    for (size_t i = 0; i < fills.size();) {
        if ((host_miss[i] != 0) != select_miss) {
            i++;
            continue;
        }
        const int32_t host_slot = host_slots[fills[i].expert];
        size_t n = 1;
        while (i + n < fills.size() &&
                (host_miss[i + n] != 0) == select_miss &&
                fills[i + n].expert == fills[i].expert + (int32_t) n &&
                fills[i + n].slot == fills[i].slot + (int32_t) n &&
                host_slots[fills[i + n].expert] == host_slot + (int32_t) n &&
                (host_slot + (int32_t) n) % chunk_slots != 0) {
            n++;
        }
        fn(fills[i], host_slot, n);
        i += n;
    }
}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        ggml_backend_buffer_type_t host_buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        size_t host_buf_size = 0; // host tier of its groups
        size_t host_pageable = 0; // of which not pinned
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        // the host tier is allocated in chunks of up to 512 MiB, a large pinned allocation can fail where smaller ones succeed
        struct host_chunk {
            ggml_backend_buffer_ptr buf;
            size_t size = 0;
            std::vector<uint8_t *> data; // of each expert tensor
        };
        std::vector<host_chunk> host_chunks;
        int32_t host_chunk_slots = 0;
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        int32_t n_host_slots = 0;
        moe_cache_lru lru;
        moe_cache_lru host_lru;
        std::vector<uint32_t> host_valid; // of each slot of the host tier: bit ip is set if it has the data of expert tensor ip
        // MO-03 opt-in cross-layer routing predictor (only initialized when SANDRUNE_MOE_PREFETCH=1)
        moe_cache_predictor predictor;
        int32_t prev_layer = -1;
        std::vector<int32_t> prev_ids;

        uint32_t host_valid_all() const {
            return (uint32_t) ((1ull << ref.size()) - 1);
        }

        uint8_t * host_slot(size_t ip, int32_t slot) const {
            return host_chunks[slot/host_chunk_slots].data[ip] + (size_t) (slot % host_chunk_slots)*ref[ip]->nb[2];
        }
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        std::vector<int32_t> host_slot_map; // the slot map of the layer in the host tier of its group
    };

    struct binding {
        int32_t id;           // device
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    struct host_stats {
        size_t hits             = 0;
        size_t misses           = 0;
        size_t reads            = 0;
        size_t fallback_experts = 0;
        size_t bytes            = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches
    host_stats stats_host;
    stats stats_tier;  // expert tensors uploaded for large batches: hits are in the host tier, misses are read from the model files

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // host experts -> cached experts, one binding for each device that caches them
    // the layers that share their experts (e.g. the loop passes of inkling2_loop) can be on different devices with a layer split
    std::unordered_map<const ggml_tensor *, std::vector<binding>> bindings;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    std::vector<int32_t> prefetch_cands;
    std::vector<moe_cache_lru::fill> prefetch_fills;
    std::vector<moe_cache_lru::fill> host_fills;
    std::vector<int32_t> host_ids;
    std::vector<uint8_t> host_miss;

    bool   prefetch_enabled  = false;
    size_t prefetch_admitted = 0;
    size_t prefetch_bytes    = 0;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    size_t host_size = 0; // host tier between the device cache and the model files

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // Opt-in Tier-2 host-RAM block cache (SANDRUNE_MOE_RAM_CACHE_MIB / LLAMA_MOE_RAM_CACHE_MIB)
    ggml_backend_buffer_ptr tier2_pinned_buf;
    moe_tier2_ram_cache     tier2_ram;
    std::unordered_map<const ggml_tensor *, uint32_t> tensor_t2_id;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, size_t host_size) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)), host_size(host_size) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend   = backends[i];
                d.buft      = bufts[i];
                d.host_buft = model.no_host() ? nullptr : ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends[i]));
                if (d.host_buft == nullptr) {
                    d.host_buft = ggml_backend_cpu_buffer_type();
                }
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight) ||
                    std::any_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) { return model.fitq2_weights.count(t) != 0; })) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };
        static constexpr size_t host_chunk_size = 512ull*1024*1024;
        auto chunk_size_host = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].host_buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*n_slots, alignment);
            }
            return res;
        };
        auto alloc_size_host = [&](const group & g, int32_t n_slots) {
            const int32_t n_full = n_slots/g.host_chunk_slots;
            const int32_t n_tail = n_slots%g.host_chunk_slots;
            return n_full*chunk_size_host(g, g.host_chunk_slots) + (n_tail > 0 ? chunk_size_host(g, n_tail) : 0);
        };
        bool host_fallback = false;

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * v = std::getenv("SANDRUNE_MOE_PREFETCH"); v != nullptr && std::strcmp(v, "1") == 0) {
            prefetch_enabled = true;
        }
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const double  budget_fraction = d.split/split_sum*g.host_bytes/d.host_bytes;
            const int32_t n_expert        = g.ref[0]->ne[2];
            const size_t  budget          = (size_t) (size*budget_fraction);
            const size_t  budget_host     = (size_t) (host_size*budget_fraction);
            const int32_t max_slots       = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            if (prefetch_enabled) {
                g.predictor.init((int32_t) model.layers.size(), n_expert);
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            // the experts already in the pinned host memory of the device need no host tier
            ggml_backend_buffer_type_t dev_host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            const bool pinned = dev_host_buft != nullptr && std::all_of(g.layers.begin(), g.layers.end(), [&](int32_t il) {
                const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
                return std::all_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) {
                    return t->buffer != nullptr && ggml_backend_buffer_get_type(t->buffer) == dev_host_buft;
                });
            });
            // nor a group whose experts all fit in the device cache, they are read once
            if (budget_host > 0 && g.n_slots < max_slots && !pinned) {
                g.host_chunk_slots = 1;
                while (g.host_chunk_slots < max_slots && chunk_size_host(g, g.host_chunk_slots + 1) <= host_chunk_size) {
                    g.host_chunk_slots++;
                }
                while (g.n_host_slots < max_slots && alloc_size_host(g, g.n_host_slots + 1) <= budget_host) {
                    g.n_host_slots++;
                }
                // pinned memory first, then pageable memory, the tier is cut to the chunks that could be allocated
                device & dh = devices[g.id];
                ggml_backend_buffer_type_t buft_cpu = ggml_backend_cpu_buffer_type();
                for (int32_t s = 0; s < g.n_host_slots; s += g.host_chunk_slots) {
                    const int32_t n = std::min(g.host_chunk_slots, g.n_host_slots - s);
                    group::host_chunk c;
                    c.size = chunk_size_host(g, n);
                    if (!no_alloc) {
                        c.buf.reset(ggml_backend_buft_alloc_buffer(host_fallback ? buft_cpu : dh.host_buft, c.size));
                        if (c.buf == nullptr && dh.host_buft != buft_cpu && !host_fallback) {
                            c.buf.reset(ggml_backend_buft_alloc_buffer(buft_cpu, c.size));
                        }
                        if (c.buf == nullptr) {
                            LLAMA_LOG_WARN("%s: failed to allocate %.2f MiB for the MoE host cache, %d of %d slots of %zu layers\n", __func__,
                                c.size/1024.0/1024.0, s, g.n_host_slots, g.layers.size());
                            g.n_host_slots = s;
                            break;
                        }
                        // the pinned buffer types fall back to CPU memory, the next chunks skip the pinned allocation
                        if (ggml_backend_buffer_get_type(c.buf.get()) != dh.host_buft) {
                            if (!host_fallback) {
                                LLAMA_LOG_WARN("%s: failed to pin the MoE host cache, the rest of it is in pageable memory\n", __func__);
                            }
                            host_fallback = true;
                            dh.host_pageable += c.size;
                        }
                        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(c.buf.get());
                        const size_t alignment = ggml_backend_buft_get_alignment(dh.host_buft);
                        for (const ggml_tensor * t : g.ref) {
                            c.data.push_back(base);
                            base += GGML_PAD(t->nb[2]*n, alignment);
                        }
                    }
                    dh.host_buf_size += c.size;
                    g.host_chunks.push_back(std::move(c));
                }
                if (g.n_host_slots > 0) {
                    GGML_ASSERT(g.ref.size() <= 32);
                    g.host_lru.init(model.layers.size(), n_expert, g.n_host_slots);
                    g.host_valid.assign(g.n_host_slots, 0);
                }
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                if (g.n_host_slots > 0) {
                    l.host_slot_map.assign(g.ref[0]->ne[2], g.host_lru.empty);
                    g.host_lru.slot_map[il] = l.host_slot_map.data();
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    set_binding(l.experts[ip], { g.id, il, (int32_t) ip, cached, bound });
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            if (d.host_buf_size > 0) {
                LLAMA_LOG_INFO("%s: %10s MoE host cache size = %8.2f MiB, %.2f MiB of it pageable\n", __func__,
                    ggml_backend_buft_name(d.host_buft), d.host_buf_size/1024.0/1024.0, d.host_pageable/1024.0/1024.0);
            }
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                    if (g.n_host_slots > 0) {
                        LLAMA_LOG_INFO("%s: %2zu layers, host: %5d slots (%.1f%%)\n", __func__,
                            g.layers.size(), g.n_host_slots, 100.0*g.n_host_slots/(g.layers.size()*g.ref[0]->ne[2]));
                    }
                }
            }
        }

        if (!no_alloc) {
            const char * env_ram = std::getenv("SANDRUNE_MOE_RAM_CACHE_MIB");
            if (env_ram == nullptr || *env_ram == '\0') {
                env_ram = std::getenv("LLAMA_MOE_RAM_CACHE_MIB");
            }
            long long mib = 0;
            if (moe_tier2_ram_cache::parse_env_i64(env_ram, mib) && mib > 0) {
                const size_t max_mib = std::numeric_limits<size_t>::max() / (1024ull * 1024ull);
                if ((unsigned long long) mib <= max_mib) {
                    size_t b_shift = (mib >= 16384) ? 21 : moe_tier2_ram_cache::DEFAULT_BLOCK_SHIFT;
                    long long kib = 0;
                    if (moe_tier2_ram_cache::parse_env_i64(std::getenv("LLAMA_MOE_RAM_CACHE_BLOCK_KIB"), kib)) {
                        if (kib == 256)       b_shift = 18;
                        else if (kib == 512)  b_shift = 19;
                        else if (kib == 1024) b_shift = 20;
                        else if (kib == 2048) b_shift = 21;
                    }
                    bool try_pinned = true;
                    long long pin_val = 1;
                    if (moe_tier2_ram_cache::parse_env_i64(std::getenv("LLAMA_MOE_RAM_CACHE_PINNED"), pin_val)) {
                        try_pinned = pin_val != 0;
                    }
                    auto pol = moe_tier2_ram_cache::eviction_policy::CRF_ADMIT;
                    if (const char * env_pol = std::getenv("LLAMA_MOE_RAM_CACHE_POLICY")) {
                        if (std::strcmp(env_pol, "lru") == 0) {
                            pol = moe_tier2_ram_cache::eviction_policy::LRU;
                        } else if (std::strcmp(env_pol, "crf_admit") == 0) {
                            pol = moe_tier2_ram_cache::eviction_policy::CRF_ADMIT;
                        } else if (std::strcmp(env_pol, "crf") == 0) {
                            pol = moe_tier2_ram_cache::eviction_policy::CRF;
                        }
                    }
                    float hl = 512.0f;
                    float hl_env = 0.0f;
                    if (moe_tier2_ram_cache::parse_env_f32(std::getenv("LLAMA_MOE_RAM_CACHE_HALFLIFE"), hl_env) &&
                            hl_env >= 8.0f && hl_env <= 1e7f) {
                        hl = hl_env;
                    }
                    const size_t want_bytes = (size_t) mib * 1024ull * 1024ull;
                    const size_t b_size     = 1ull << b_shift;
                    const size_t slots      = want_bytes / b_size;
                    if (slots >= (size_t) moe_tier2_ram_cache::MIN_SLOTS) {
                        const size_t cap_bytes = slots * b_size;
                        bool t2_ok = false;
                        if (try_pinned) {
                            for (const device & d : devices) {
                                ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                                ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
                                if (buft != nullptr) {
                                    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, cap_bytes));
                                    if (buf) {
                                        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf.get());
                                        if (tier2_ram.init_with_pool(base, cap_bytes, b_shift, pol, hl)) {
                                            tier2_pinned_buf = std::move(buf);
                                            t2_ok = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (!t2_ok) {
                            t2_ok = tier2_ram.init_owned(cap_bytes, b_shift, pol, hl);
                        }
                        if (t2_ok) {
                            uint32_t next_id = 0;
                            for (const layer & l : layers) {
                                if (l.ig < 0) {
                                    continue;
                                }
                                for (const ggml_tensor * w : l.experts) {
                                    if (w != nullptr && tensor_t2_id.find(w) == tensor_t2_id.end()) {
                                        tensor_t2_id[w] = next_id++;
                                    }
                                }
                            }
                            LLAMA_LOG_INFO("llama_moe_cache: initialized Tier-2 host-RAM cache: %.2f GiB (%d x %zu KiB %s slots, policy=%s, half_life=%.1f)\n",
                                tier2_ram.cap_bytes / 1024.0 / 1024.0 / 1024.0,
                                tier2_ram.n_slots,
                                tier2_ram.block_size / 1024,
                                tier2_ram.is_pinned ? "pinned-zero-copy" : "hugepage-prefaulted",
                                tier2_ram.policy_name(),
                                tier2_ram.half_life);
                        } else {
                            LLAMA_LOG_WARN("llama_moe_cache: failed to allocate %lld MiB Tier-2 host-RAM cache\n", mib);
                        }
                    }
                }
            }

            // when the mmap'd experts do not fit in the page cache, read uploaded experts with direct I/O
            // close to the limit the page cache still serves most misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            {
                const auto mappings = model.get_mappings();
                std::unordered_set<const ggml_tensor *> seen_mapped;
                for (const layer & l : layers) {
                    for (const ggml_tensor * t : l.experts) {
                        if (t == nullptr || !seen_mapped.insert(t).second) {
                            continue;
                        }
                        const uintptr_t data = reinterpret_cast<uintptr_t>(t->data);
                        const size_t nbytes = ggml_nbytes(t);
                        for (const auto & m : mappings) {
                            const uintptr_t base = reinterpret_cast<uintptr_t>(m.addr);
                            if (data >= base && data - base <= m.size && nbytes <= m.size - (data - base)) {
                                mapped += nbytes;
                                break;
                            }
                        }
                    }
                }
            }
            const char * env_direct_io = std::getenv("LLAMA_MOE_CACHE_DIRECT_IO");
            const size_t mem_avail     = mapped > 0 ? llama_moe_cache_mem_available() : 0;
            bool direct_io = mem_avail > 0 && (double) mapped > 1.2*(double) mem_avail;
            if (env_direct_io != nullptr && *env_direct_io != '\0') {
                direct_io = std::atoi(env_direct_io) != 0;
            }
            if (mapped > 0) {
                LLAMA_LOG_INFO("%s: %.2f GiB of mmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
            }
            if (direct_io && mapped > 0) {
                std::vector<ggml_backend_t> cache_backends;
                for (const device & d : devices) {
                    if (d.host_bytes > 0) {
                        cache_backends.push_back(d.backend);
                    }
                }
                reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                if (reader->stages.empty()) {
                    reader.reset();
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    void set_binding(const ggml_tensor * w, const binding & b) {
        std::vector<binding> & bs = bindings[w];
        const auto it = std::find_if(bs.begin(), bs.end(), [&](const binding & o) { return o.id == b.id; });
        if (it != bs.end()) {
            *it = b;
        } else {
            bs.push_back(b);
        }
    }

    const binding * find_binding_dev(const ggml_tensor * w, int32_t id) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return nullptr;
        }
        const auto ib = std::find_if(it->second.begin(), it->second.end(), [&](const binding & b) { return b.id == id; });
        return ib != it->second.end() ? &*ib : nullptr;
    }

    const binding * find_binding_backend(const ggml_tensor * w, ggml_backend_t backend) const {
        const auto it = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        return it != devices.end() ? find_binding_dev(w, (int32_t) (it - devices.begin())) : nullptr;
    }

    // the binding of w on the device of layer il
    const binding * find_binding(const ggml_tensor * w, int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return find_binding_dev(w, groups[layers[il].ig].id);
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const {
        const binding * pb = find_binding(w, il);
        return pb != nullptr ? pb->cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
        const binding * pb = find_binding(w, il);
        return pb != nullptr ? pb->scales[kind] : nullptr;
    }

    // expert e of layer il can be copied from the device cache for large batches (see copy_experts)
    bool in_device_cache(int32_t il, int32_t e) const {
        const group & g = groups[layers[il].ig];
        if (g.lru.slot_map[il] == nullptr) {
            return false;
        }
        return g.lru.slot_map[il][e] < g.n_slots;
    }

    // looks up the misses of the device in the host tier of g, host_miss tells which of them are read from the model files
    bool prepare_host_cache(int32_t il, group & g, const std::vector<moe_cache_lru::fill> & device_fills) {
        if (g.n_host_slots == 0) {
            return false;
        }

        host_ids.clear();
        host_ids.reserve(device_fills.size());
        for (const auto & fill : device_fills) {
            host_ids.push_back(fill.expert);
        }

        // one lookup of the misses: each expert is demanded once, none is left to a CPU share of the tier
        std::vector<moe_cache_lru::fill> no_cpu;
        size_t n_hit = 0;
        if (!g.host_lru.plan(il, host_ids.data(), host_ids.size(), 1, (int32_t) host_ids.size(), 0,
                [](size_t) { return (size_t) 0; }, host_fills, no_cpu, n_hit)) {
            stats_host.fallback_experts += device_fills.size();
            return false;
        }
        stats_host.hits   += n_hit;
        stats_host.misses += host_fills.size();
        for (const auto & fill : host_fills) {
            g.host_valid[fill.slot] = 0;
        }
        host_miss.resize(device_fills.size());
        for (size_t i = 0; i < device_fills.size(); ++i) {
            uint32_t & valid = g.host_valid[g.host_lru.slot_map[il][device_fills[i].expert]];
            host_miss[i] = valid != g.host_valid_all();
            valid = g.host_valid_all(); // copy() reads the misses of all the expert tensors
        }
        return true;
    }

    // large batches fill the unused slots of the host tier, then the slots of the experts that are in the device cache too
    // they evict nothing else, so a large batch does not remove the experts used in generation from both caches
    // a replaced slot has no upload pending: large batches copy its expert on the device
    void fill_host_slots(group & tier, int32_t il, int64_t first, int64_t end) {
        moe_cache_lru & lru   = tier.host_lru;
        const int32_t * slots = lru.slot_map[il];
        int32_t scan = 0;
        for (int32_t e = (int32_t) first; e < end; ++e) {
            if (slots[e] < lru.n_slots) {
                continue;
            }
            int32_t slot = lru.unused();
            if (slot < 0) {
                while (scan < lru.n_slots && !in_device_cache(lru.key_layer(lru.key_of[scan]), lru.key_expert(lru.key_of[scan]))) {
                    scan++;
                }
                if (scan == lru.n_slots) {
                    return;
                }
                slot = scan++;
            }
            lru.use(il, lru.make_key(il, e));
            lru.assign(slot, il, e);
            tier.host_valid[slot] = 0;
        }
    }

    void flush_uploads(ggml_backend_t backend) {
        if (!uploads.empty()) {
            GGML_ASSERT(reader != nullptr);
            reader->upload(backend, uploads);
            uploads.clear();
        }
    }

    // for large batches: upload size bytes at offset of the host experts w to dst, from the host tier (which this also fills) or queued via direct I/O
    // offset is the start of an expert, size can end with a part of the next expert, or be only that part: it pads the last expert
    // returns false if neither the host tier nor direct I/O handles the upload
    bool upload_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
        const binding * b = find_binding_backend(w, backend);
        if (b == nullptr) {
            if (reader) {
                uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size, nullptr });
                return true;
            }
            return false;
        }
        group & tier = groups[layers[b->il].ig];
        if (tier.n_host_slots == 0) {
            if (reader) {
                uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size, nullptr });
                return true;
            }
            return false;
        }

        const int32_t  il          = b->il;
        const size_t   expert_size = w->nb[2];
        const int64_t  first       = offset/expert_size;
        const int64_t  end         = first + size/expert_size;
        const size_t   padding     = size%expert_size;
        const uint32_t bit         = 1u << b->ip;
        GGML_ASSERT(offset%expert_size == 0);

        fill_host_slots(tier, il, first, end);
        const int32_t * slots = tier.host_lru.slot_map[il];
        auto has_slot = [&](int64_t e) { return slots[e] < tier.n_host_slots; };
        auto is_valid = [&](int64_t e) { return has_slot(e) && (tier.host_valid[slots[e]] & bit) != 0; };

        // consecutive experts are uploaded together, those with a slot only when their slots are consecutive in the same chunk
        for (int64_t e = first; e < end; ) {
            const int32_t slot    = slots[e];
            const bool    in_tier = has_slot(e);
            const bool    valid   = is_valid(e);
            int64_t n = 1;
            while (e + n < end && has_slot(e + n) == in_tier && is_valid(e + n) == valid &&
                    (!in_tier || (slots[e + n] == slot + n && (slot + n) % tier.host_chunk_slots != 0))) {
                n++;
            }
            const size_t offs     = e*expert_size;
            const size_t run_size = n*expert_size;
            uint8_t    * host     = in_tier ? tier.host_slot(b->ip, slot) : nullptr;
            if (valid) {
                ggml_backend_tensor_set_async(backend, dst, host, offs, run_size);
                stats_tier.hits  += n;
                stats_tier.bytes += run_size;
            } else {
                // the miss is read into its slot of the tier and uploaded from there, or from the model files without a slot
                const uint8_t * src = (const uint8_t *) w->data + offs;
                if (reader) {
                    uploads.push_back({ dst, offs, src, run_size, host });
                } else {
                    if (host != nullptr) {
                        memcpy(host, src, run_size);
                        src = host;
                    }
                    ggml_backend_tensor_set_async(backend, dst, src, offs, run_size);
                }
                stats_tier.misses += n;
            }
            if (in_tier) {
                for (int64_t i = 0; i < n; ++i) {
                    tier.host_valid[slot + i] |= bit;
                }
            }
            e += n;
        }
        if (padding > 0) {
            // the padding only has to be valid data
            static const uint8_t zeros[512] = {};
            GGML_ASSERT(padding <= sizeof(zeros));
            ggml_backend_tensor_set_async(backend, dst, zeros, end*expert_size, padding);
        }
        return true;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const binding * pb = find_binding_backend(w, backend);
        if (pb == nullptr) {
            return 0;
        }
        const binding & b = *pb;
        const group & g = groups[layers[b.il].ig];

        // large batches only read the cache, so the experts used in generation stay in it
        if (!in_device_cache(b.il, (int32_t) e)) {
            return 0;
        }
        const int32_t * slots = g.lru.slot_map[b.il];
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        // with a host tier: a miss that the tier holds is uploaded from it, one that it lacks is read into a slot of the tier and
        // uploaded from there; the prefetch of the next layer bypasses the tier, it admits guesses into the device cache
        const bool use_host_cache = !fills.empty() && prepare_host_cache(il, g, fills);
        auto upload_fills = [&](const layer & target_l, const std::vector<moe_cache_lru::fill> & target_fills, bool host_cache) -> size_t {
            size_t uploaded = 0;
            const bool use_t2 = !host_cache && tier2_ram.enabled() && !target_fills.empty();
            bool admit_t2 = false;
            if (use_t2) {
                size_t total_req = 0;
                for (size_t ip = 0; ip < target_l.experts.size(); ++ip) {
                    total_req += target_l.experts[ip]->nb[2] * target_fills.size();
                }
                admit_t2 = tier2_ram.begin_step(total_req);
            }
            for (size_t ip = 0; ip < target_l.experts.size(); ++ip) {
                const ggml_tensor * w    = target_l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                const size_t w_nbytes    = ggml_nbytes(w);
                const auto   it_t2       = use_t2 ? tensor_t2_id.find(w) : tensor_t2_id.end();

                // the data of a run of consecutive experts going to consecutive slots, from the model files or the Tier-2 block cache
                auto upload_run = [&](const moe_cache_lru::fill & fill, size_t n) {
                    const size_t src_off   = (size_t) fill.expert * expert_size;
                    const size_t dst_off   = (size_t) fill.slot   * expert_size;
                    const size_t run_bytes = n * expert_size;
                    if (!use_t2 || it_t2 == tensor_t2_id.end()) {
                        const uint8_t * src = (const uint8_t *) w->data + src_off;
                        if (reader && !use_t2) {
                            uploads.push_back({ bank, dst_off, src, run_bytes, nullptr });
                        } else {
                            ggml_backend_tensor_set_async(backend, bank, src, dst_off, run_bytes);
                        }
                    } else {
                        const uint32_t t2_id   = it_t2->second;
                        const size_t   B       = tier2_ram.block_size;
                        const size_t   B_SHIFT = tier2_ram.block_shift;
                        size_t done = 0;
                        while (done < run_bytes) {
                            const size_t   offs    = src_off + done;
                            const uint64_t blk     = offs >> B_SHIFT;
                            const size_t   blk_off = offs & (B - 1);
                            const size_t   chunk   = std::min(run_bytes - done, B - blk_off);
                            const uint64_t key     = moe_tier2_ram_cache::make_key(t2_id, blk);
                            if (uint8_t * hit = tier2_ram.lookup(key)) {
                                tier2_ram.hits++;
                                tier2_ram.hit_bytes += chunk;
                                ggml_backend_tensor_set_async(backend, bank, hit + blk_off, dst_off + done, chunk);
                            } else {
                                tier2_ram.misses++;
                                tier2_ram.miss_bytes += chunk;
                                const size_t blk_base = (size_t) (blk << B_SHIFT);
                                const size_t n_valid  = blk_base < w_nbytes ? std::min(B, w_nbytes - blk_base) : 0;
                                if (admit_t2 && n_valid > 0 && tier2_ram.insert(key, (const uint8_t *) w->data + blk_base, n_valid)) {
                                    uint8_t * slot_ptr = tier2_ram.peek(key);
                                    if (slot_ptr != nullptr) {
                                        ggml_backend_tensor_set_async(backend, bank, slot_ptr + blk_off, dst_off + done, chunk);
                                    } else {
                                        ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + offs, dst_off + done, chunk);
                                    }
                                } else {
                                    ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + offs, dst_off + done, chunk);
                                }
                            }
                            done += chunk;
                        }
                    }
                    uploaded += run_bytes;
                };
                // the scales of such a run, read from the model either way
                auto upload_scales = [&](const moe_cache_lru::fill & fill, size_t n) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows*sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank, target_l.scales[ip][k].data() + fill.expert*rows, fill.slot*scale_size, n*scale_size);
                            uploaded += n*scale_size;
                        }
                    }
                };

                if (host_cache) {
                    const int32_t * slots_host = g.host_lru.slot_map[il];
                    // a miss of the tier is read into its slot from the model files, then uploaded from there
                    llama_moe_cache_for_each_host_fill_run(target_fills, host_miss, slots_host, g.host_chunk_slots, true,
                        [&](const moe_cache_lru::fill & fill, int32_t host_slot, size_t n) {
                            const size_t run_bytes = n*expert_size;
                            uint8_t    * host      = g.host_slot(ip, host_slot);
                            const uint8_t * src    = (const uint8_t *) w->data + (size_t) fill.expert*expert_size;
                            if (reader) {
                                uploads.push_back({ bank, (size_t) fill.slot*expert_size, src, run_bytes, host });
                            } else {
                                memcpy(host, src, run_bytes);
                                ggml_backend_tensor_set_async(backend, bank, host, (size_t) fill.slot*expert_size, run_bytes);
                            }
                            stats_host.reads++;
                            stats_host.bytes += run_bytes;
                        });
                    // a hit of the tier is uploaded from it
                    llama_moe_cache_for_each_host_fill_run(target_fills, host_miss, slots_host, g.host_chunk_slots, false,
                        [&](const moe_cache_lru::fill & fill, int32_t host_slot, size_t n) {
                            ggml_backend_tensor_set_async(backend, bank, g.host_slot(ip, host_slot), (size_t) fill.slot*expert_size, n*expert_size);
                        });
                    uploaded += target_fills.size()*expert_size;
                    llama_moe_cache_for_each_fill_run(target_fills, [&](const moe_cache_lru::fill & fill, size_t n) {
                        upload_scales(fill, n);
                    });
                } else {
                    llama_moe_cache_for_each_fill_run(target_fills, [&](const moe_cache_lru::fill & fill, size_t n) {
                        upload_run(fill, n);
                        upload_scales(fill, n);
                    });
                }
            }
            flush_uploads(backend);
            return uploaded;
        };
        const size_t bytes = upload_fills(l, fills, use_host_cache);

        // MO-03 opt-in cross-layer predictive prefetch (strictly behind SANDRUNE_MOE_PREFETCH=1)
        if (prefetch_enabled) {
            if (n_tokens >= moe_cache_lru::wide_prefill_min_tokens) {
                g.prev_layer = -1;
                g.prev_ids.clear();
            } else {
                if (g.prev_layer >= 0 && g.prev_layer + 1 == il && !g.prev_ids.empty()) {
                    for (int32_t src_e : g.prev_ids) {
                        g.predictor.observe(g.prev_layer, src_e, g.lru.uniq);
                    }
                }
                g.prev_layer = il;
                g.prev_ids   = g.lru.uniq;

                const int32_t next_il = il + 1;
                if (next_il < (int32_t) layers.size() && layers[next_il].ig == l.ig && g.lru.slot_map[next_il] != nullptr) {
                    const size_t max_prefetch = (size_t) std::min<int32_t>(n_used, std::max<int32_t>(1, g.n_slots / 4));
                    g.predictor.predict_next_layer(il, g.lru.uniq, max_prefetch, prefetch_cands);
                    if (!prefetch_cands.empty() && g.lru.plan_prefetch(next_il, prefetch_cands, il, prefetch_fills) && !prefetch_fills.empty()) {
                        prefetch_bytes    += upload_fills(layers[next_il], prefetch_fills, false);
                        prefetch_admitted += prefetch_fills.size();
                    }
                }
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
        if (stats_tier.hits + stats_tier.misses > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu expert tensors uploaded from the host cache, %.2f MiB, %zu from the model files\n",
                stats_tier.hits, stats_tier.bytes/1024.0/1024.0, stats_tier.misses);
        }
        const size_t n_host = stats_host.hits + stats_host.misses;
        if (n_host > 0 || stats_host.fallback_experts > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: device misses: host hits = %zu, host misses = %zu, fallback experts = %zu, host hit rate = %.2f%%; disk: reads = %zu, read = %.2f MiB\n",
                stats_host.hits, stats_host.misses, stats_host.fallback_experts,
                n_host > 0 ? 100.0*stats_host.hits/n_host : 0.0, stats_host.reads, stats_host.bytes/1024.0/1024.0);
        }
        if (prefetch_enabled && prefetch_admitted > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: prefetch: %zu experts prefetched, %.2f MiB\n", prefetch_admitted, prefetch_bytes/1024.0/1024.0);
        }
        if (tier2_ram.enabled()) {
            const size_t tot = tier2_ram.hits + tier2_ram.misses;
            if (tot > 0) {
                const double hr = 100.0 * tier2_ram.hits / tot;
                LLAMA_LOG_INFO("llama_moe_cache: tier-2 RAM cache (%.2f GiB, policy=%s): hits = %zu, misses = %zu, hit rate = %.2f%%, bypasses = %zu, ram_served = %.2f MiB, cold_miss = %.2f MiB\n",
                    tier2_ram.cap_bytes / 1024.0 / 1024.0 / 1024.0,
                    tier2_ram.policy_name(),
                    tier2_ram.hits, tier2_ram.misses, hr,
                    tier2_ram.bypasses,
                    tier2_ram.hit_bytes / 1024.0 / 1024.0,
                    tier2_ram.miss_bytes / 1024.0 / 1024.0);
            }
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, size_t host_size) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, host_size)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, int32_t il) const {
    return pimpl->get_experts(w, il);
}

std::vector<ggml_tensor *> llama_moe_cache::get_experts_all(const ggml_tensor * w) const {
    std::vector<ggml_tensor *> res;
    const auto it = pimpl->bindings.find(w);
    if (it != pimpl->bindings.end()) {
        for (const auto & b : it->second) {
            res.push_back(b.cached);
        }
    }
    return res;
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w, il);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT, il) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT, il)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // Visit both cached weight views first to keep the gate and up matmuls adjacent for fusion.
    if (layer.gate_exps && layer.up_exps) {
        ggml_tensor * gate = pimpl->get_experts(layer.gate_exps, il);
        ggml_tensor * up   = pimpl->get_experts(layer.up_exps, il);
        if (gate && up) {
            ggml_build_forward_order(g.gf, gate);
            ggml_build_forward_order(g.gf, up);
        }
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
    return pimpl->get_scales(w, kind, il);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    return pimpl->upload_experts(backend, w, dst, offset, size);
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    pimpl->flush_uploads(backend);
}

size_t llama_moe_cache::host_experts_size(const llama_model & model) {
    if (model.hparams.n_expert == 0) {
        return 0;
    }
    // as the constructor selects the layers: all experts in host memory, the layer on a GPU, shared experts once
    std::unordered_set<const ggml_tensor *> seen;
    size_t res = 0;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        std::vector<llama_moe_cache_scales> scales;
        // as the constructor selects the layers: all experts in host memory, none of them a FitQ2 weight
        const auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
        if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight) ||
                std::any_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) { return model.fitq2_weights.count(t) != 0; })) {
            continue;
        }
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        if (!seen.insert(experts[0]).second) {
            continue;
        }
        for (size_t ip = 0; ip < experts.size(); ++ip) {
            res += ggml_nbytes(experts[ip]);
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                const ggml_tensor * scale = scales[ip][k];
                if (scale != nullptr && ggml_nelements(scale) > 1) {
                    res += ggml_nbytes(scale);
                }
            }
        }
    }
    return res;
}

llama_test_moe_cache_host_info llama_moe_cache::host_info() const {
    llama_test_moe_cache_host_info res = {};
    for (const auto & g : pimpl->groups) {
        res.n_slots += g.n_host_slots;
    }
    res.device_misses = pimpl->stats_small.misses + pimpl->stats_large.misses - pimpl->stats_small.cpu - pimpl->stats_large.cpu;
    res.hits          = pimpl->stats_host.hits;
    res.misses        = pimpl->stats_host.misses;
    res.fallback      = pimpl->stats_host.fallback_experts;
    res.large_hits    = pimpl->stats_tier.hits;
    res.large_misses  = pimpl->stats_tier.misses;
    return res;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
        if (d.host_buf_size > 0) {
            res[d.host_buft] += d.host_buf_size - d.host_pageable;
            if (d.host_pageable > 0) {
                res[ggml_backend_cpu_buffer_type()] += d.host_pageable;
            }
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->tier2_pinned_buf) {
        res[ggml_backend_buffer_get_type(pimpl->tier2_pinned_buf.get())] += ggml_backend_buffer_get_size(pimpl->tier2_pinned_buf.get());
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

size_t llama_get_memory_available() {
    return llama_moe_cache_mem_available();
}

size_t llama_model_moe_cache_host_experts_size(const llama_model * model) {
    return llama_moe_cache::host_experts_size(*model);
}

uint32_t llama_model_moe_cache_borrow_n_tokens(const llama_model *, ggml_backend_dev_t) {
    // the MoE cache keeps no experts in the compute buffers: no device lends them
    return 0;
}
