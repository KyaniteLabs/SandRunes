#pragma once

// TP-07 Plan B: zero-copy host memory via memfd + udmabuf -> Vulkan dma-buf import.
// Only compiled in on Linux with the udmabuf/memfd headers and the Vulkan
// external memory fd + dma-buf device extensions.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/memfd.h>) && __has_include(<linux/udmabuf.h>) && __has_include(<sys/syscall.h>)
#define GGML_VK_DMABUF_SYSCALLS 1
#endif
#endif

#if defined(GGML_VK_DMABUF_SYSCALLS)
#include <fcntl.h>
#include <linux/memfd.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace ggml_vk_dmabuf {

struct host_export {
    int memfd = -1;
    int dmabuf_fd = -1;
    void * ptr = nullptr;
    size_t mapped_size = 0;
};

inline bool import_usable(bool linux_host, bool has_dma_buf_ext, bool has_external_fd_ext,
                          bool has_udmabuf_device, bool disabled) {
    return linux_host && has_dma_buf_ext && has_external_fd_ext && has_udmabuf_device && !disabled;
}

inline size_t align_up(size_t value, size_t align) {
    if (align == 0) {
        return value;
    }
    const size_t rem = value % align;
    if (rem == 0) {
        return value;
    }
    const size_t pad = align - rem;
    if (value > std::numeric_limits<size_t>::max() - pad) {
        return 0;
    }
    return value + pad;
}

inline bool env_disabled() {
#ifdef GGML_VK_DMABUF_SYSCALLS
    static const bool disabled = []() {
        const char * env = std::getenv("GGML_VK_DISABLE_DMABUF_IMPORT");
        return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
    }();
    return disabled;
#else
    return true;
#endif
}

#if defined(GGML_VK_DMABUF_SYSCALLS)
inline bool udmabuf_device_openable(const char * path = "/dev/udmabuf") {
    const int fd = ::open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    ::close(fd);
    return true;
}

inline void close_export(host_export & exp) {
    if (exp.ptr != nullptr && exp.mapped_size > 0) {
        ::munmap(exp.ptr, exp.mapped_size);
    }
    if (exp.dmabuf_fd >= 0) {
        ::close(exp.dmabuf_fd);
    }
    if (exp.memfd >= 0) {
        ::close(exp.memfd);
    }
    exp = host_export{};
}

inline void unmap_host(void * ptr, size_t size) {
    if (ptr != nullptr && size > 0) {
        ::munmap(ptr, size);
    }
}

inline void close_fd(int fd) {
    if (fd >= 0) {
        ::close(fd);
    }
}

// Seals for the exported memfd, applied after the final ftruncate: the size is
// final at that point, so growth and resealing are frozen from there on, before
// the udmabuf export pins the pages. F_SEAL_WRITE stays off on purpose: the
// udmabuf driver rejects write-class seals, and the host maps the memfd
// PROT_READ | PROT_WRITE after export.
inline constexpr int k_host_seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;

// Create a sealed page-aligned memfd, export it as a udmabuf dma-buf, and map it.
inline bool create_host_export(size_t size, host_export & out) {
    out = host_export{};
    if (size == 0) {
        return false;
    }
    const long page = ::sysconf(_SC_PAGESIZE);
    const size_t page_size = page > 0 ? static_cast<size_t>(page) : 4096u;
    const size_t alloc_size = align_up(size, page_size);
    if (alloc_size < size || alloc_size > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
        return false;
    }

    const int memfd = static_cast<int>(::syscall(SYS_memfd_create, "sandrune-host", MFD_CLOEXEC | MFD_ALLOW_SEALING));
    if (memfd < 0) {
        return false;
    }
    out.memfd = memfd;
    if (::ftruncate(memfd, static_cast<off_t>(alloc_size)) != 0) {
        close_export(out);
        return false;
    }
    if (::fcntl(memfd, F_ADD_SEALS, k_host_seals) != 0) {
        close_export(out);
        return false;
    }

    const int udev = ::open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    if (udev < 0) {
        close_export(out);
        return false;
    }
    struct udmabuf_create create {};
    create.memfd = static_cast<uint32_t>(memfd);
    // Request CLOEXEC at fd creation; a later fcntl cannot close a concurrent fork/exec race.
    create.flags = UDMABUF_FLAGS_CLOEXEC;
    create.offset = 0;
    create.size = alloc_size;
    const int dmabuf_fd = static_cast<int>(::ioctl(udev, UDMABUF_CREATE, &create));
    ::close(udev);
    if (dmabuf_fd < 0) {
        close_export(out);
        return false;
    }
    out.dmabuf_fd = dmabuf_fd;

    void * ptr = ::mmap(nullptr, alloc_size, PROT_READ | PROT_WRITE, MAP_SHARED, memfd, 0);
    if (ptr == MAP_FAILED) {
        close_export(out);
        return false;
    }
    out.ptr = ptr;
    out.mapped_size = alloc_size;
    return true;
}
#else
inline bool udmabuf_device_openable(const char * = "/dev/udmabuf") { return false; }
inline void close_export(host_export & exp) { exp = host_export{}; }
inline void unmap_host(void *, size_t) {}
inline void close_fd(int) {}
inline bool create_host_export(size_t, host_export &) { return false; }
#endif

} // namespace ggml_vk_dmabuf
