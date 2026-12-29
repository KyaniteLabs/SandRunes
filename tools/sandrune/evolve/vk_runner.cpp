// Standalone zero-header Vulkan 1.3 compute runner & ABBA hardware bench for Sandrune-Evolve.
// Loads Vulkan dynamically via dlopen() (POSIX) or LoadLibraryA() (Windows) and enforces strict VRAM allocation guards.

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX 1
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(_WIN32) && !defined(_WIN64)
#define VKAPI_PTR __stdcall
#else
#define VKAPI_PTR
#endif
static_assert(sizeof(void*) == 8, "64-bit pointer size required for minimal Vulkan C ABI");
using VkBool32 = uint32_t;
using VkFlags = uint32_t;
using VkDeviceSize = uint64_t;
using VkResult = int32_t;
using VkStructureType = uint32_t;
using VkSampleCountFlags = VkFlags;

#define VK_H(name) typedef struct name##_T* name
VK_H(VkInstance); VK_H(VkPhysicalDevice); VK_H(VkDevice); VK_H(VkQueue); VK_H(VkCommandPool);
VK_H(VkCommandBuffer); VK_H(VkBuffer); VK_H(VkDeviceMemory); VK_H(VkShaderModule); VK_H(VkDescriptorSetLayout);
VK_H(VkPipelineLayout); VK_H(VkPipeline); VK_H(VkDescriptorPool); VK_H(VkDescriptorSet); VK_H(VkQueryPool); VK_H(VkFence);

enum : uint32_t {
    VK_SUCCESS = 0, VK_API_VERSION_1_1 = (1u << 22) | (1u << 12), VK_API_VERSION_1_2 = (1u << 22) | (2u << 12), VK_API_VERSION_1_3 = (1u << 22) | (3u << 12),
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8, VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO = 11,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16, VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29, VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES = 49, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES = 51,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = 53, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES = 1000225000, VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = 1000225001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR = 1000269000, VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR = 1000269001,
    VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR = 1000269002, VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR = 1000269003,
    VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR = 1000269004, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000,
    VK_QUEUE_COMPUTE_BIT = 0x2, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1, VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7, VK_SHADER_STAGE_COMPUTE_BIT = 0x20, VK_PIPELINE_BIND_POINT_COMPUTE = 1,
    VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR = 0x40, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT = 0x2,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x2, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x1, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT = 0x4,
    VK_QUERY_TYPE_TIMESTAMP = 2, VK_QUERY_RESULT_64_BIT = 0x1, VK_QUERY_RESULT_WAIT_BIT = 0x2,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800, VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000,
    VK_ACCESS_SHADER_READ_BIT = 0x20, VK_ACCESS_SHADER_WRITE_BIT = 0x40, VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000
};

struct VkExtensionProperties { char extensionName[256]; uint32_t specVersion; };
struct VkApplicationInfo { VkStructureType sType; const void* pNext; const char* pApplicationName; uint32_t applicationVersion; const char* pEngineName; uint32_t engineVersion, apiVersion; };
struct VkInstanceCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; const VkApplicationInfo* pApplicationInfo; uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames; uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames; };
struct VkPhysicalDeviceLimits {
    uint32_t u0[11]; VkDeviceSize bufferImageGranularity, sparseAddressSpaceSize;
    uint32_t u1[33], maxComputeSharedMemorySize, maxComputeWorkGroupCount[3], maxComputeWorkGroupInvocations, maxComputeWorkGroupSize[3], u2[5];
    float f0[2]; uint32_t maxViewports, maxViewportDimensions[2]; float viewportBoundsRange[2]; uint32_t viewportSubPixelBits; size_t minMemoryMapAlignment;
    VkDeviceSize minTexelBufferOffsetAlignment, minUniformBufferOffsetAlignment, minStorageBufferOffsetAlignment;
    int32_t minTexelOffset; uint32_t maxTexelOffset; int32_t minTexelGatherOffset; uint32_t maxTexelGatherOffset;
    float minInterpolationOffset, maxInterpolationOffset; uint32_t u3[15]; VkBool32 timestampComputeAndGraphics; float timestampPeriod;
    uint32_t u4[4]; float f1[6]; VkBool32 b0[2]; VkDeviceSize optimalBufferCopyOffsetAlignment, optimalBufferCopyRowPitchAlignment, nonCoherentAtomSize;
};
struct VkPhysicalDeviceSparseProperties { VkBool32 b[5]; };
struct VkPhysicalDeviceProperties { uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType; char deviceName[256]; uint8_t pipelineCacheUUID[16]; VkPhysicalDeviceLimits limits; VkPhysicalDeviceSparseProperties sparseProperties; };
struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties { uint32_t memoryTypeCount; VkMemoryType memoryTypes[32]; uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16]; };
struct VkQueueFamilyProperties { VkFlags queueFlags; uint32_t queueCount, timestampValidBits, minImageTransferGranularity[3]; };
struct VkPhysicalDeviceFeatures { VkBool32 f[55]; };
struct VkPhysicalDeviceFeatures2 { VkStructureType sType; void* pNext; VkPhysicalDeviceFeatures features; };
struct VkPhysicalDeviceVulkan11Features { VkStructureType sType; void* pNext; VkBool32 f[12]; };
struct VkPhysicalDeviceVulkan12Features { VkStructureType sType; void* pNext; VkBool32 f[47]; };
struct VkPhysicalDeviceVulkan13Features { VkStructureType sType; void* pNext; VkBool32 pre[7], subgroupSizeControl, post[7]; };
struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR { VkStructureType sType; void* pNext; VkBool32 cooperativeMatrix, cooperativeMatrixRobustBufferAccess; };
struct VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR { VkStructureType sType; void* pNext; VkBool32 pipelineExecutableInfo; };
struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo { VkStructureType sType; void* pNext; uint32_t requiredSubgroupSize; };
struct VkDeviceQueueCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex, queueCount; const float* pQueuePriorities; };
struct VkDeviceCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo* pQueueCreateInfos; uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames; uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames; const VkPhysicalDeviceFeatures* pEnabledFeatures; };
struct VkBufferCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; VkDeviceSize size; VkFlags usage; uint32_t sharingMode, queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices; };
struct VkMemoryRequirements { VkDeviceSize size, alignment; uint32_t memoryTypeBits; };
struct VkMemoryAllocateInfo { VkStructureType sType; const void* pNext; VkDeviceSize allocationSize; uint32_t memoryTypeIndex; };
struct VkDescriptorSetLayoutBinding { uint32_t binding, descriptorType, descriptorCount; VkFlags stageFlags; const void* pImmutableSamplers; };
struct VkDescriptorSetLayoutCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t bindingCount; const VkDescriptorSetLayoutBinding* pBindings; };
struct VkPushConstantRange { VkFlags stageFlags; uint32_t offset, size; };
struct VkPipelineLayoutCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts; uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges; };
struct VkShaderModuleCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; size_t codeSize; const uint32_t* pCode; };
struct VkSpecializationMapEntry { uint32_t constantID, offset; size_t size; };
struct VkSpecializationInfo { uint32_t mapEntryCount; const VkSpecializationMapEntry* pMapEntries; size_t dataSize; const void* pData; };
struct VkPipelineShaderStageCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t stage; VkShaderModule module; const char* pName; const VkSpecializationInfo* pSpecializationInfo; };
struct VkComputePipelineCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout; VkPipeline basePipelineHandle; int32_t basePipelineIndex; };
struct VkPipelineInfoKHR { VkStructureType sType; const void* pNext; VkPipeline pipeline; };
struct VkPipelineExecutablePropertiesKHR { VkStructureType sType; void* pNext; VkFlags stages; char name[256], description[256]; uint32_t subgroupSize; };
struct VkPipelineExecutableInfoKHR { VkStructureType sType; const void* pNext; VkPipeline pipeline; uint32_t executableIndex; };
union VkPipelineExecutableStatisticValueKHR { VkBool32 b32; int64_t i64; uint64_t u64; double f64; };
struct VkPipelineExecutableStatisticKHR { VkStructureType sType; void* pNext; char name[256], description[256]; uint32_t format; VkPipelineExecutableStatisticValueKHR value; };
struct VkDescriptorPoolSize { uint32_t type, descriptorCount; };
struct VkDescriptorPoolCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t maxSets, poolSizeCount; const VkDescriptorPoolSize* pPoolSizes; };
struct VkDescriptorSetAllocateInfo { VkStructureType sType; const void* pNext; VkDescriptorPool descriptorPool; uint32_t descriptorSetCount; const VkDescriptorSetLayout* pSetLayouts; };
struct VkDescriptorBufferInfo { VkBuffer buffer; VkDeviceSize offset, range; };
struct VkWriteDescriptorSet { VkStructureType sType; const void* pNext; VkDescriptorSet dstSet; uint32_t dstBinding, dstArrayElement, descriptorCount, descriptorType; const void* pImageInfo; const VkDescriptorBufferInfo* pBufferInfo; const void* pTexelBufferView; };
struct VkCommandPoolCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex; };
struct VkCommandBufferAllocateInfo { VkStructureType sType; const void* pNext; VkCommandPool commandPool; uint32_t level, commandBufferCount; };
struct VkCommandBufferBeginInfo { VkStructureType sType; const void* pNext; VkFlags flags; const void* pInheritanceInfo; };
struct VkBufferCopy { VkDeviceSize srcOffset, dstOffset, size; };
struct VkMemoryBarrier { VkStructureType sType; const void* pNext; VkFlags srcAccessMask, dstAccessMask; };
struct VkSubmitInfo { VkStructureType sType; const void* pNext; uint32_t waitSemaphoreCount; const void* pWaitSemaphores; const VkFlags* pWaitDstStageMask; uint32_t commandBufferCount; const VkCommandBuffer* pCommandBuffers; uint32_t signalSemaphoreCount; const void* pSignalSemaphores; };
struct VkFenceCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; };
struct VkQueryPoolCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queryType, queryCount; VkFlags pipelineStatistics; };

static std::string safe_getenv(const char* name) {
#if defined(_WIN32)
    DWORD len = GetEnvironmentVariableA(name, nullptr, 0);
    if (!len) return {};
    std::string val(size_t(len), '\0');
    DWORD n = GetEnvironmentVariableA(name, val.data(), len);
    if (!n || n >= len) return {};
    val.resize(size_t(n));
    return val;
#else
    const char* v = std::getenv(name);
    return (v && v[0]) ? std::string(v) : std::string();
#endif
}

#define VK_REST_FUNCS(X) \
    X(void, vkDestroyInstance, (VkInstance, const void*)) X(void*, vkGetInstanceProcAddr, (VkInstance, const char*)) \
    X(VkResult, vkEnumerateInstanceExtensionProperties, (const char*, uint32_t*, VkExtensionProperties*)) \
    X(VkResult, vkEnumeratePhysicalDevices, (VkInstance, uint32_t*, VkPhysicalDevice*)) \
    X(void, vkGetPhysicalDeviceProperties, (VkPhysicalDevice, VkPhysicalDeviceProperties*)) \
    X(void, vkGetPhysicalDeviceFeatures2, (VkPhysicalDevice, VkPhysicalDeviceFeatures2*)) \
    X(void, vkGetPhysicalDeviceMemoryProperties, (VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)) \
    X(void, vkGetPhysicalDeviceQueueFamilyProperties, (VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*)) \
    X(VkResult, vkEnumerateDeviceExtensionProperties, (VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*)) \
    X(VkResult, vkCreateDevice, (VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)) \
    X(void, vkDestroyDevice, (VkDevice, const void*)) X(void, vkGetDeviceQueue, (VkDevice, uint32_t, uint32_t, VkQueue*)) \
    X(VkResult, vkCreateBuffer, (VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*)) X(void, vkDestroyBuffer, (VkDevice, VkBuffer, const void*)) \
    X(void, vkGetBufferMemoryRequirements, (VkDevice, VkBuffer, VkMemoryRequirements*)) X(void, vkFreeMemory, (VkDevice, VkDeviceMemory, const void*)) \
    X(VkResult, vkAllocateMemory, (VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*)) \
    X(VkResult, vkBindBufferMemory, (VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize)) X(void, vkUnmapMemory, (VkDevice, VkDeviceMemory)) \
    X(VkResult, vkMapMemory, (VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**)) \
    X(VkResult, vkCreateShaderModule, (VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*)) X(void, vkDestroyShaderModule, (VkDevice, VkShaderModule, const void*)) \
    X(VkResult, vkCreateDescriptorSetLayout, (VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*)) X(void, vkDestroyDescriptorSetLayout, (VkDevice, VkDescriptorSetLayout, const void*)) \
    X(VkResult, vkCreatePipelineLayout, (VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*)) X(void, vkDestroyPipelineLayout, (VkDevice, VkPipelineLayout, const void*)) \
    X(VkResult, vkCreateComputePipelines, (VkDevice, void*, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*)) X(void, vkDestroyPipeline, (VkDevice, VkPipeline, const void*)) \
    X(VkResult, vkCreateDescriptorPool, (VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*)) X(void, vkDestroyDescriptorPool, (VkDevice, VkDescriptorPool, const void*)) \
    X(VkResult, vkAllocateDescriptorSets, (VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*)) X(void, vkUpdateDescriptorSets, (VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*)) \
    X(VkResult, vkCreateCommandPool, (VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*)) X(void, vkDestroyCommandPool, (VkDevice, VkCommandPool, const void*)) \
    X(VkResult, vkAllocateCommandBuffers, (VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*)) X(VkResult, vkBeginCommandBuffer, (VkCommandBuffer, const VkCommandBufferBeginInfo*)) \
    X(VkResult, vkEndCommandBuffer, (VkCommandBuffer)) X(void, vkCmdBindPipeline, (VkCommandBuffer, uint32_t, VkPipeline)) \
    X(void, vkCmdBindDescriptorSets, (VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*)) \
    X(void, vkCmdPushConstants, (VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*)) X(void, vkCmdDispatch, (VkCommandBuffer, uint32_t, uint32_t, uint32_t)) \
    X(void, vkCmdCopyBuffer, (VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*)) X(void, vkCmdFillBuffer, (VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t)) \
    X(void, vkCmdPipelineBarrier, (VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*)) \
    X(void, vkCmdResetQueryPool, (VkCommandBuffer, VkQueryPool, uint32_t, uint32_t)) X(void, vkCmdWriteTimestamp, (VkCommandBuffer, VkFlags, VkQueryPool, uint32_t)) \
    X(VkResult, vkCreateQueryPool, (VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*)) X(void, vkDestroyQueryPool, (VkDevice, VkQueryPool, const void*)) \
    X(VkResult, vkGetQueryPoolResults, (VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkFlags)) \
    X(VkResult, vkCreateFence, (VkDevice, const VkFenceCreateInfo*, const void*, VkFence*)) X(void, vkDestroyFence, (VkDevice, VkFence, const void*)) \
    X(VkResult, vkWaitForFences, (VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t)) X(VkResult, vkResetFences, (VkDevice, uint32_t, const VkFence*)) \
    X(VkResult, vkQueueSubmit, (VkQueue, uint32_t, const VkSubmitInfo*, VkFence)) X(VkResult, vkQueueWaitIdle, (VkQueue))

struct VkApi {
#if defined(_WIN32)
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    VkApi() = default;
    VkApi(const VkApi&) = delete;
    VkApi& operator=(const VkApi&) = delete;
    ~VkApi() {
        if (!lib) return;
#if defined(_WIN32)
        FreeLibrary(lib);
#else
        dlclose(lib);
#endif
    }
    VkResult (VKAPI_PTR *vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;
#define VK_DECL_FN(ret, name, args) ret (VKAPI_PTR *name) args = nullptr;
    VK_REST_FUNCS(VK_DECL_FN)
#undef VK_DECL_FN
    VkResult (VKAPI_PTR *vkGetPipelineExecutablePropertiesKHR)(VkDevice, const VkPipelineInfoKHR*, uint32_t*, VkPipelineExecutablePropertiesKHR*) = nullptr;
    VkResult (VKAPI_PTR *vkGetPipelineExecutableStatisticsKHR)(VkDevice, const VkPipelineExecutableInfoKHR*, uint32_t*, VkPipelineExecutableStatisticKHR*) = nullptr;

    template <typename Fn> void load(Fn& out, const char* sym) {
#if defined(_WIN32)
        FARPROC p = GetProcAddress(lib, sym);
        if (!p) throw std::runtime_error(std::string("GetProcAddress failed for ") + sym);
        out = reinterpret_cast<Fn>(p);
#else
        out = reinterpret_cast<Fn>(dlsym(lib, sym));
        if (!out) throw std::runtime_error(std::string("dlsym failed for ") + sym);
#endif
    }
    void init_global() {
        const std::string env_lib = safe_getenv("SANDRUNE_VULKAN_LIB");
#if defined(_WIN32)
        std::vector<std::string> cands;
        if (!env_lib.empty()) cands.push_back(env_lib);
        else {
            cands.emplace_back("vulkan-1.dll");
            if (auto sdk = safe_getenv("VULKAN_SDK"); !sdk.empty()) cands.push_back(sdk + "\\Bin\\vulkan-1.dll");
        }
        DWORD last_err = 0;
        for (const auto& n : cands) { if ((lib = LoadLibraryA(n.c_str()))) break; last_err = GetLastError(); }
        if (!lib) throw std::runtime_error("LoadLibraryA Vulkan loader failed (Win32 error " + std::to_string(last_err) + ")");
#else
        std::vector<std::string> cands;
        if (!env_lib.empty()) cands.push_back(env_lib);
        else {
#ifdef __ANDROID__
            cands.emplace_back("libvulkan.so");
#endif
            if (auto sdk = safe_getenv("VULKAN_SDK"); !sdk.empty()) { cands.push_back(sdk + "/lib/libvulkan.1.dylib"); cands.push_back(sdk + "/lib/libvulkan.so.1"); }
            for (const char* n : {"libvulkan.so.1", "libvulkan.so", "libvulkan.1.dylib", "libvulkan.dylib", "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib", "libMoltenVK.dylib", "/opt/homebrew/lib/libMoltenVK.dylib", "/usr/local/lib/libMoltenVK.dylib"}) cands.emplace_back(n);
        }
        std::string last_err;
        for (const auto& n : cands) { if ((lib = dlopen(n.c_str(), RTLD_NOW | RTLD_LOCAL))) break; if (const char* e = dlerror()) last_err = e; }
        if (!lib) throw std::runtime_error("dlopen Vulkan loader failed: " + last_err);
#endif
        load(vkCreateInstance, "vkCreateInstance");
#define VK_LOAD_FN(ret, name, args) load(name, #name);
        VK_REST_FUNCS(VK_LOAD_FN)
#undef VK_LOAD_FN
    }
    void init_instance_ext(VkInstance inst) {
        vkGetPipelineExecutablePropertiesKHR = reinterpret_cast<decltype(vkGetPipelineExecutablePropertiesKHR)>(vkGetInstanceProcAddr(inst, "vkGetPipelineExecutablePropertiesKHR"));
        vkGetPipelineExecutableStatisticsKHR = reinterpret_cast<decltype(vkGetPipelineExecutableStatisticsKHR)>(vkGetInstanceProcAddr(inst, "vkGetPipelineExecutableStatisticsKHR"));
    }
};

#define VK_TRY(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) throw std::runtime_error("Vulkan error " + std::to_string(_r) + " at line " + std::to_string(__LINE__)); } while (0)

template <typename H, typename Fn> struct VkTopGuard {
    H h = nullptr; Fn fn{};
    explicit VkTopGuard(Fn f) : fn(f) {}
    VkTopGuard(const VkTopGuard&) = delete;
    ~VkTopGuard() { if (h && fn) fn(h, nullptr); }
};
template <typename H, typename Fn> struct VkChildGuard {
    VkDevice dev = nullptr; H h = nullptr; Fn fn{};
    VkChildGuard(VkDevice d, Fn f) : dev(d), fn(f) {}
    VkChildGuard(const VkChildGuard&) = delete;
    ~VkChildGuard() { if (dev && h && fn) fn(dev, h, nullptr); }
};
template <typename H, typename Fn> static VkChildGuard<H, Fn> make_child_guard(VkDevice dev, Fn fn) { return {dev, fn}; }

static uint16_t f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7fffffu; int32_t exp = ((x >> 23) & 0xff) - 112;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u; uint32_t sh = uint32_t(14 - exp), rb = 1u << (sh - 1);
        return uint16_t(sign | ((mant >> sh) + ((mant & rb) && ((mant & (rb - 1)) || ((mant >> sh) & 1)))));
    }
    if (exp >= 31) return uint16_t(sign | 0x7bffu);
    uint32_t m = mant >> 13;
    if ((mant & 0x1000u) && ((mant & 0x0fffu) || (m & 1)) && ++m == 0x400u) { m = 0; if (++exp >= 31) return uint16_t(sign | 0x7bffu); }
    return uint16_t(sign | (uint32_t(exp) << 10) | (m & 0x3ffu));
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
    if (exp == 0 && mant != 0) { float v = std::ldexp(float(mant), -24); return sign ? -v : v; }
    uint32_t out = exp == 0 ? sign : (exp == 31 ? (sign | 0x7f800000u | (mant << 13)) : (sign | ((exp + 112) << 23) | (mant << 13)));
    float f; std::memcpy(&f, &out, 4); return f;
}
#pragma pack(push, 1)
struct BlockQ4_0 { uint16_t d; uint8_t qs[16]; };
struct BlockQ8_0 { uint16_t d; int8_t qs[32]; };
struct BlockQ2_K { uint8_t scales[16]; uint8_t qs[64]; uint16_t d, dmin; };
struct BlockQ3_K { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct BlockQ4_K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct BlockQ5_K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct BlockQ6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct BlockIQ4_XS { uint16_t d, scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct BlockQ8_1x4 { uint16_t ds[8]; int8_t qs[128]; };
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18); static_assert(sizeof(BlockQ8_0) == 34); static_assert(sizeof(BlockQ2_K) == 84);
static_assert(sizeof(BlockQ3_K) == 110); static_assert(sizeof(BlockQ4_K) == 144); static_assert(sizeof(BlockQ5_K) == 176);
static_assert(sizeof(BlockQ6_K) == 210); static_assert(sizeof(BlockIQ4_XS) == 136); static_assert(sizeof(BlockQ8_1x4) == 144);
static constexpr int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; } else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void dequant_row(const std::string& qtype, const uint8_t* row_ptr, int K, std::vector<double>& out) {
    if (K <= 0) throw std::runtime_error("Invalid K <= 0 in dequant_row");
    out.resize(size_t(K));
    if (qtype == "f32") {
        for (int i = 0; i < K; ++i) { float v; std::memcpy(&v, row_ptr + size_t(i) * 4, 4); out[i] = double(v); }
    } else if (qtype == "f16") {
        const auto* p = reinterpret_cast<const uint16_t*>(row_ptr);
        for (int i = 0; i < K; ++i) out[i] = double(f16_to_f32(p[i]));
    } else if (qtype == "q4_0") {
        const auto* b = reinterpret_cast<const BlockQ4_0*>(row_ptr);
        for (int ib = 0; ib < K / 32; ++ib) {
            double d = double(f16_to_f32(b[ib].d));
            for (int j = 0; j < 16; ++j) { out[ib * 32 + j] = (double(b[ib].qs[j] & 0xF) - 8.0) * d; out[ib * 32 + j + 16] = (double(b[ib].qs[j] >> 4) - 8.0) * d; }
        }
    } else if (qtype == "q8_0") {
        const auto* b = reinterpret_cast<const BlockQ8_0*>(row_ptr);
        for (int ib = 0; ib < K / 32; ++ib) { double d = double(f16_to_f32(b[ib].d)); for (int j = 0; j < 32; ++j) out[ib * 32 + j] = double(b[ib].qs[j]) * d; }
    } else if (qtype == "q2_K") {
        if (K % 256) throw std::runtime_error("K must be positive and divisible by 256 for q2_K");
        const auto* b = reinterpret_cast<const BlockQ2_K*>(row_ptr);
        for (int ib = 0; ib < K / 256; ++ib) {
            double d = double(f16_to_f32(b[ib].d)), dmin = double(f16_to_f32(b[ib].dmin));
            const uint8_t* q = b[ib].qs;
            for (int n = 0, is = 0, idx = ib * 256; n < 256; n += 128, q += 32)
                for (int j = 0, sh = 0; j < 4; ++j, sh += 2)
                    for (int h = 0; h < 2; ++h) {
                        uint8_t sc = b[ib].scales[is++]; double dl = d * (sc & 0xFu), ml = dmin * (sc >> 4u);
                        for (int l = 0; l < 16; ++l) out[idx++] = dl * double((q[l + h * 16] >> sh) & 3u) - ml;
                    }
        }
    } else if (qtype == "q3_K") {
        if (K % 256) throw std::runtime_error("K must be positive and divisible by 256 for q3_K");
        const auto* b = reinterpret_cast<const BlockQ3_K*>(row_ptr);
        for (int ib = 0; ib < K / 256; ++ib) {
            double da = double(f16_to_f32(b[ib].d));
            uint32_t aux[4] = {}; std::memcpy(aux, b[ib].scales, 12); uint32_t t = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((t >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((t >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0fu) | ((t & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0fu) | (((t >> 2) & 0x03030303u) << 4);
            const auto* sc = reinterpret_cast<const int8_t*>(aux);
            const uint8_t *q = b[ib].qs, *hm = b[ib].hmask; uint8_t m = 1u;
            for (int n = 0, is = 0, idx = ib * 256; n < 256; n += 128, q += 32)
                for (int j = 0, sh = 0; j < 4; ++j, sh += 2, m = uint8_t(m << 1))
                    for (int h = 0; h < 2; ++h) {
                        double dl = da * double(int(sc[is++]) - 32);
                        for (int l = 0; l < 16; ++l) out[idx++] = dl * double(int((q[l + h * 16] >> sh) & 3u) - ((hm[l + h * 16] & m) ? 0 : 4));
                    }
        }
    } else if (qtype == "q4_K" || qtype == "q5_K") {
        bool is_q5 = qtype == "q5_K";
        size_t bsz = is_q5 ? sizeof(BlockQ5_K) : sizeof(BlockQ4_K);
        for (int ib = 0; ib < K / 256; ++ib) {
            const uint8_t* bp = row_ptr + size_t(ib) * bsz;
            uint16_t dh, dmh; std::memcpy(&dh, bp, 2); std::memcpy(&dmh, bp + 2, 2);
            double d = double(f16_to_f32(dh)), dmin = double(f16_to_f32(dmh));
            const uint8_t *sc = bp + 4, *qh = is_q5 ? bp + 16 : nullptr, *qs = bp + (is_q5 ? 48 : 16);
            uint8_t u1 = 1, u2 = 2;
            for (int n = 0, is = 0; n < 4; ++n, u1 <<= 2, u2 <<= 2) {
                uint8_t s1, m1, s2, m2; get_scale_min_k4(is++, sc, &s1, &m1); get_scale_min_k4(is++, sc, &s2, &m2);
                const uint8_t* q = qs + n * 32;
                for (int l = 0; l < 32; ++l) {
                    out[ib * 256 + n * 64 + l] = d * s1 * double((q[l] & 0xF) + ((is_q5 && (qh[l] & u1)) ? 16 : 0)) - dmin * m1;
                    out[ib * 256 + n * 64 + l + 32] = d * s2 * double((q[l] >> 4) + ((is_q5 && (qh[l] & u2)) ? 16 : 0)) - dmin * m2;
                }
            }
        }
    } else if (qtype == "q6_K") {
        if (K % 256) throw std::runtime_error("K must be positive and divisible by 256 for q6_K");
        const auto* b = reinterpret_cast<const BlockQ6_K*>(row_ptr);
        for (int ib = 0; ib < K / 256; ++ib) {
            double d = double(f16_to_f32(b[ib].d));
            const uint8_t *ql = b[ib].ql, *qh = b[ib].qh; const int8_t* sc = b[ib].scales;
            for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8)
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    out[ib * 256 + n + l +  0] = d * sc[is + 0] * (int((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
                    out[ib * 256 + n + l + 32] = d * sc[is + 2] * (int((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                    out[ib * 256 + n + l + 64] = d * sc[is + 4] * (int((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32);
                    out[ib * 256 + n + l + 96] = d * sc[is + 6] * (int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32);
                }
        }
    } else if (qtype == "iq4_xs") {
        if (K % 256) throw std::runtime_error("K must be positive and divisible by 256 for iq4_xs");
        const auto* b = reinterpret_cast<const BlockIQ4_XS*>(row_ptr);
        for (int ib = 0; ib < K / 256; ++ib) {
            double d = double(f16_to_f32(b[ib].d)); const uint8_t* qs = b[ib].qs;
            for (int sb = 0, idx = ib * 256; sb < 8; ++sb, idx += 32, qs += 16) {
                double dl = d * double((int((b[ib].scales_l[sb / 2] >> (4 * (sb % 2))) & 0xFu) | int(((b[ib].scales_h >> (2 * sb)) & 3u) << 4u)) - 32);
                for (int j = 0; j < 16; ++j) { out[idx + j] = dl * kvalues_iq4nl[qs[j] & 0xFu]; out[idx + j + 16] = dl * kvalues_iq4nl[qs[j] >> 4u]; }
            }
        }
    } else throw std::runtime_error("Unsupported quant_type for host dequant: " + qtype);
}
static size_t quant_row_bytes(const std::string& qtype, int K) {
    if (qtype == "f16") return size_t(K) * 2;
    if (qtype == "f32") return size_t(K) * 4;
    if (qtype == "q4_0") return size_t(K / 32) * sizeof(BlockQ4_0);
    if (qtype == "q8_0") return size_t(K / 32) * sizeof(BlockQ8_0);
    if (qtype == "q6_K") {
        if (K <= 0 || K % 256) throw std::runtime_error("K must be positive and divisible by 256 for q6_K");
        return size_t(K / 256) * sizeof(BlockQ6_K);
    }
    for (auto s : std::array<std::pair<const char*, size_t>, 5>{{{"q2_K", sizeof(BlockQ2_K)}, {"q3_K", sizeof(BlockQ3_K)}, {"q4_K", sizeof(BlockQ4_K)}, {"q5_K", sizeof(BlockQ5_K)}, {"iq4_xs", sizeof(BlockIQ4_XS)}}})
        if (qtype == s.first) { if (K <= 0 || K % 256) throw std::runtime_error("K must be positive and divisible by 256 for " + qtype); return size_t(K / 256) * s.second; }
    throw std::runtime_error("Unsupported quant_type: " + qtype);
}
static void generate_a_host(const std::string& qtype, int M, int K, uint32_t seed, std::vector<uint8_t>& out) {
    if (M <= 0 || K <= 0) throw std::runtime_error("M and K must be > 0");
    if ((qtype == "q4_0" || qtype == "q8_0") && K % 32) throw std::runtime_error("K must be divisible by 32 for " + qtype);
    out.resize(size_t(M) * quant_row_bytes(qtype, K));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> db(0, 255), du16(0, 65535);
    std::uniform_int_distribution<int> dsc(0, 15), dq6(-16, 15);
    std::uniform_real_distribution<float> dd(0.005f, 0.035f);
    auto u8 = [&](uint8_t* p, size_t n) { for (size_t j = 0; j < n; ++j) p[j] = uint8_t(db(rng)); };
    auto sc = [&](uint8_t* p, size_t n) { for (size_t j = 0; j < n; ++j) p[j] = uint8_t(dsc(rng) | (dsc(rng) << 4)); };
    size_t n32 = size_t(M) * (K / 32), n256 = size_t(M) * (K / 256);
    if (qtype == "f32") { for (size_t i = 0; i < size_t(M) * K; ++i) { float v = (int(db(rng)) - 128) / 128.0f; std::memcpy(out.data() + i * 4, &v, 4); } }
    else if (qtype == "f16") { auto* p = reinterpret_cast<uint16_t*>(out.data()); for (size_t i = 0; i < size_t(M) * K; ++i) p[i] = f32_to_f16((int(db(rng)) - 128) / 128.0f); }
    else if (qtype == "q4_0") { auto* b = reinterpret_cast<BlockQ4_0*>(out.data()); for (size_t i = 0; i < n32; ++i) { b[i].d = f32_to_f16((i % 7 ? 1.f : -1.f) * dd(rng)); u8(b[i].qs, 16); } }
    else if (qtype == "q8_0") { auto* b = reinterpret_cast<BlockQ8_0*>(out.data()); for (size_t i = 0; i < n32; ++i) { b[i].d = f32_to_f16((i % 5 ? 1.f : -1.f) * dd(rng) * 0.5f); for (int j = 0; j < 32; ++j) b[i].qs[j] = int8_t(int(db(rng)) - 128); } }
    else if (qtype == "q2_K") { auto* b = reinterpret_cast<BlockQ2_K*>(out.data()); for (size_t i = 0; i < n256; ++i) { sc(b[i].scales, 16); u8(b[i].qs, 64); b[i].d = f32_to_f16(dd(rng) * 0.25f); b[i].dmin = f32_to_f16(dd(rng) * 0.2f); } }
    else if (qtype == "q3_K") { auto* b = reinterpret_cast<BlockQ3_K*>(out.data()); for (size_t i = 0; i < n256; ++i) { u8(b[i].hmask, 32); u8(b[i].qs, 64); u8(b[i].scales, 12); b[i].d = f32_to_f16(dd(rng) * 0.1f); } }
    else if (qtype == "q4_K") { auto* b = reinterpret_cast<BlockQ4_K*>(out.data()); for (size_t i = 0; i < n256; ++i) { b[i].d = f32_to_f16(dd(rng) * 0.25f); b[i].dmin = f32_to_f16(dd(rng) * 0.2f); sc(b[i].scales, 12); u8(b[i].qs, 128); } }
    else if (qtype == "q5_K") { auto* b = reinterpret_cast<BlockQ5_K*>(out.data()); for (size_t i = 0; i < n256; ++i) { b[i].d = f32_to_f16(dd(rng) * 0.2f); b[i].dmin = f32_to_f16(dd(rng) * 0.15f); sc(b[i].scales, 12); u8(b[i].qh, 32); u8(b[i].qs, 128); } }
    else if (qtype == "q6_K") { auto* b = reinterpret_cast<BlockQ6_K*>(out.data()); for (size_t i = 0; i < n256; ++i) { u8(b[i].ql, 128); u8(b[i].qh, 64); for (int s = 0; s < 16; ++s) b[i].scales[s] = int8_t(dq6(rng)); b[i].d = f32_to_f16(dd(rng) * 0.1f); } }
    else if (qtype == "iq4_xs") { auto* b = reinterpret_cast<BlockIQ4_XS*>(out.data()); for (size_t i = 0; i < n256; ++i) { b[i].d = f32_to_f16(dd(rng) * 0.005f); b[i].scales_h = uint16_t(du16(rng)); u8(b[i].scales_l, 4); u8(b[i].qs, 128); } }
}
static void generate_b_host(const std::string& bt, int N, int padN, int K, uint32_t seed, std::vector<uint8_t>& out, std::vector<double>& f64) {
    std::mt19937 rng(seed ^ 0x9e3779b9u); std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    f64.assign(size_t(N) * K, 0.0);
    if (bt == "f16" || bt == "f32") {
        bool f16 = bt == "f16"; out.assign(size_t(padN) * K * (f16 ? 2 : 4), 0);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                float v = (n == 0 && k == 17) ? std::ldexp(1.0f, -12) : dist(rng); size_t idx = size_t(n) * K + k;
                if (f16) { uint16_t h = f32_to_f16(v); reinterpret_cast<uint16_t*>(out.data())[idx] = h; f64[idx] = double(f16_to_f32(h)); }
                else { reinterpret_cast<float*>(out.data())[idx] = v; f64[idx] = double(v); }
            }
    } else if (bt == "q8_1_x4") {
        if (K % 128) throw std::runtime_error("q8_1_x4 requires K divisible by 128, got K=" + std::to_string(K));
        int nb = K / 128; out.assign(size_t(padN) * nb * sizeof(BlockQ8_1x4), 0);
        for (int n = 0; n < N; ++n) {
            auto* bx = reinterpret_cast<BlockQ8_1x4*>(out.data() + size_t(n) * nb * sizeof(BlockQ8_1x4));
            for (int o = 0; o < nb; ++o)
                for (int in = 0; in < 4; ++in) {
                    float vals[32], amax = 0.0f;
                    for (int j = 0; j < 32; ++j) { vals[j] = dist(rng); amax = std::max(amax, std::abs(vals[j])); }
                    float d = amax / 127.0f, inv = d ? 1.0f / d : 0.0f; int sq = 0;
                    for (int j = 0; j < 32; ++j) { int q = std::max(-127, std::min(127, int(std::lround(vals[j] * inv)))); bx[o].qs[in * 32 + j] = int8_t(q); sq += q; }
                    uint16_t dh = f32_to_f16(d); bx[o].ds[in * 2] = dh; bx[o].ds[in * 2 + 1] = f32_to_f16(float(sq) * d);
                    double dd = double(f16_to_f32(dh));
                    for (int j = 0; j < 32; ++j) f64[size_t(n) * K + o * 128 + in * 32 + j] = double(bx[o].qs[in * 32 + j]) * dd;
                }
        }
    } else throw std::runtime_error("Unsupported btype: " + bt);
}
struct VkMatMatPushConstants {
    uint32_t M, N, K, stride_a, stride_b, stride_d, batch_stride_a, batch_stride_b, batch_stride_d, base_work_group_z, num_batches, k_split, ne02, ne12, broadcast2, broadcast3, padded_N;
    uint32_t k_units_per_tile, work_units_per_group, groups_with_extra_unit, k_units_mp, blocks_m_mp, blocks_n_mp, ne12_mp, broadcast2_mp, broadcast3_mp, div_Ls0, div_Ls1;
};
static_assert(sizeof(VkMatMatPushConstants) == 112);
struct VkMatVecPushConstants { uint32_t ncols, stride_a, stride_b, stride_d, batch_stride_a, batch_stride_b, batch_stride_d, fusion_flags, base_work_group_y, ne02, ne12, broadcast2, broadcast3; };
static_assert(sizeof(VkMatVecPushConstants) == 52);
static void init_fastdiv_values(uint32_t d, uint32_t& mp, uint32_t& L) { L = 0; while (L < 32 && (1u << L) < d) L++; mp = uint32_t((1ULL << 32) * ((1ULL << L) - d) / d + 1); }
struct PipelineSpec {
    std::string spv_path; std::vector<uint32_t> specs; std::vector<std::pair<uint32_t, uint32_t>> spec_map;
    uint32_t wg_denom_0 = 32, wg_denom_1 = 32, wg_denom_2 = 1, required_subgroup_size = 0; bool require_full_subgroups = false;
};

struct BuiltPipeline {
    VkShaderModule module = nullptr;
    VkPipelineLayout layout = nullptr;
    VkPipeline pipeline = nullptr;
    VkDescriptorSetLayout dsl = nullptr;
    uint32_t reg_count = 0; bool has_reg_count = false;
    uint32_t shmem_bytes = 0; bool has_shmem_bytes = false;
    uint32_t stack_bytes = 0; bool has_stack_bytes = false;
    uint32_t spill_count = 0; bool has_spill_count = false;
    uint32_t fill_count = 0; bool has_fill_count = false;
    uint32_t dispatch_width = 0; bool has_dispatch_width = false;
    uint64_t local_mem_bytes = 0; bool has_local_mem_bytes = false;
    uint64_t binary_size = 0; bool has_binary_size = false;
    uint32_t subgroup_size = 0;
};

struct ParityStats { bool ok = false; double nmse = 1.0, max_abs = 0.0, max_rel = 0.0; int nan_inf = 0, checked_elems = 0; };
struct VramTracker {
    VkApi* vk = nullptr; VkDevice dev = nullptr; uint64_t max_bytes = 0, cur_bytes = 0, peak_bytes = 0;
    VkDeviceMemory alloc_guarded(VkDeviceSize sz, uint32_t mt) {
        if (cur_bytes >= max_bytes || sz > max_bytes - cur_bytes) {
            std::ostringstream o;
            o << "VRAM guard triggered: requested=" << (sz / 1048576.0) << " MiB + current=" << (cur_bytes / 1048576.0) << " MiB > max=" << (max_bytes / 1048576.0) << " MiB";
            throw std::runtime_error(o.str());
        }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sz, mt}; VkDeviceMemory mem = nullptr;
        VK_TRY(vk->vkAllocateMemory(dev, &ai, nullptr, &mem)); cur_bytes += sz; peak_bytes = std::max(peak_bytes, cur_bytes); return mem;
    }
    void free_tracked(VkDeviceMemory mem, VkDeviceSize sz) { if (mem) { vk->vkFreeMemory(dev, mem, nullptr); cur_bytes = cur_bytes >= sz ? cur_bytes - sz : 0; } }
};
struct GpuBuf { VkBuffer buf = nullptr; VkDeviceMemory mem = nullptr; VkDeviceSize alloc_size = 0, logical_size = 0; };
struct ScopedGpuBuf {
    VkApi* vk = nullptr; VkDevice dev = nullptr; VramTracker* vt = nullptr; GpuBuf data{};
    ScopedGpuBuf(VkApi& v, VkDevice d, VramTracker& t) : vk(&v), dev(d), vt(&t) {}
    ScopedGpuBuf(const ScopedGpuBuf&) = delete;
    ScopedGpuBuf(ScopedGpuBuf&& o) noexcept : vk(o.vk), dev(o.dev), vt(o.vt), data(o.data) { o.vk = nullptr; o.dev = nullptr; o.vt = nullptr; o.data = {}; }
    ~ScopedGpuBuf() { if (vk && dev && vt) { if (data.buf) vk->vkDestroyBuffer(dev, data.buf, nullptr); if (data.mem) vt->free_tracked(data.mem, data.alloc_size); } }
};
static ScopedGpuBuf create_buf(VkApi& vk, VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, VramTracker& vt, VkDeviceSize sz, VkFlags usage, VkFlags mflags) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, 0, 0, nullptr};
    ScopedGpuBuf out(vk, dev, vt); out.data.logical_size = sz; VK_TRY(vk.vkCreateBuffer(dev, &bi, nullptr, &out.data.buf));
    VkMemoryRequirements mr{}; vk.vkGetBufferMemoryRequirements(dev, out.data.buf, &mr); out.data.alloc_size = mr.size;
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & mflags) == mflags) { mt = i; break; }
    if (mt == UINT32_MAX) throw std::runtime_error("No suitable Vulkan memoryType found");
    out.data.mem = vt.alloc_guarded(mr.size, mt); VK_TRY(vk.vkBindBufferMemory(dev, out.data.buf, out.data.mem, 0)); return out;
}
template <typename Fn> static void submit_oneshot(VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence, Fn&& rec) {
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi)); rec(); VK_TRY(vk.vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence)); VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
}
static void upload_device_buf_replicated(VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence, const VkPhysicalDeviceMemoryProperties& mp, VramTracker& vt, GpuBuf& dst, const void* src, size_t bytes, size_t slots, VkDeviceSize stride) {
    auto stg = create_buf(vk, dev, mp, vt, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* ptr = nullptr; VK_TRY(vk.vkMapMemory(dev, stg.data.mem, 0, bytes, 0, &ptr)); std::memcpy(ptr, src, bytes); vk.vkUnmapMemory(dev, stg.data.mem);
    std::vector<VkBufferCopy> cp(slots); for (size_t s = 0; s < slots; ++s) cp[s] = {0, VkDeviceSize(s) * stride, bytes};
    submit_oneshot(vk, dev, q, cmd, fence, [&] { vk.vkCmdCopyBuffer(cmd, stg.data.buf, dst.buf, uint32_t(cp.size()), cp.data()); });
}
static void download_device_buf(VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence, const VkPhysicalDeviceMemoryProperties& mp, VramTracker& vt, GpuBuf& src, void* dst, size_t bytes) {
    auto stg = create_buf(vk, dev, mp, vt, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkBufferCopy cp{0, 0, bytes}; submit_oneshot(vk, dev, q, cmd, fence, [&] { vk.vkCmdCopyBuffer(cmd, src.buf, stg.data.buf, 1, &cp); });
    void* ptr = nullptr; VK_TRY(vk.vkMapMemory(dev, stg.data.mem, 0, bytes, 0, &ptr)); std::memcpy(dst, ptr, bytes); vk.vkUnmapMemory(dev, stg.data.mem);
}
struct ScopedPipeline : BuiltPipeline {
    VkApi* vk = nullptr; VkDevice dev = nullptr;
    ScopedPipeline(VkApi& v, VkDevice d) : vk(&v), dev(d) {}
    ScopedPipeline(const ScopedPipeline&) = delete;
    ScopedPipeline(ScopedPipeline&& o) noexcept : BuiltPipeline(o), vk(o.vk), dev(o.dev) { static_cast<BuiltPipeline&>(o) = {}; o.vk = nullptr; o.dev = nullptr; }
    ~ScopedPipeline() { if (vk && dev) { if (pipeline) vk->vkDestroyPipeline(dev, pipeline, nullptr); if (layout) vk->vkDestroyPipelineLayout(dev, layout, nullptr); if (dsl) vk->vkDestroyDescriptorSetLayout(dev, dsl, nullptr); if (module) vk->vkDestroyShaderModule(dev, module, nullptr); } }
};

static ScopedPipeline build_pipeline(
    VkApi& vk, VkDevice dev, const PipelineSpec& ps, uint32_t nbind, uint32_t pc_sz,
    bool has_exec, bool has_sg, uint32_t sg_min, uint32_t sg_max,
    const std::vector<GpuBuf*>& bufs, std::vector<VkDescriptorSet>& out_ds, VkDescriptorPool dpool,
    size_t slots, VkDeviceSize aligned_a, VkDeviceSize logical_a
) {
    std::ifstream ifs(ps.spv_path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open SPV: " + ps.spv_path);
    size_t sz = size_t(ifs.tellg()); ifs.seekg(0);
    std::vector<uint32_t> code((sz + 3) / 4); ifs.read(reinterpret_cast<char*>(code.data()), sz);
    ScopedPipeline bp(vk, dev);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, code.data()};
    VK_TRY(vk.vkCreateShaderModule(dev, &smci, nullptr, &bp.module));
    std::vector<VkDescriptorSetLayoutBinding> binds(nbind);
    for (uint32_t i = 0; i < nbind; ++i) binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, nbind, binds.data()};
    VK_TRY(vk.vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &bp.dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &bp.dsl, 1, &pcr};
    VK_TRY(vk.vkCreatePipelineLayout(dev, &plci, nullptr, &bp.layout));

    std::vector<VkSpecializationMapEntry> ent;
    std::vector<uint32_t> vals;
    if (!ps.spec_map.empty()) {
        for (size_t i = 0; i < ps.spec_map.size(); ++i) { ent.push_back({ps.spec_map[i].first, uint32_t(i * 4), 4}); vals.push_back(ps.spec_map[i].second); }
    } else {
        vals = ps.specs;
        for (size_t i = 0; i < ps.specs.size(); ++i) ent.push_back({uint32_t(i), uint32_t(i * 4), 4});
    }
    VkSpecializationInfo si{uint32_t(ent.size()), ent.data(), vals.size() * 4, vals.data()};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, ps.required_subgroup_size};
    const void* spnext = (has_sg && ps.required_subgroup_size > 0 && ps.required_subgroup_size >= sg_min && ps.required_subgroup_size <= sg_max) ? &rsg : nullptr;
    VkPipelineShaderStageCreateInfo ssci{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, spnext, (has_sg && ps.require_full_subgroups) ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u, VK_SHADER_STAGE_COMPUTE_BIT, bp.module, "main", &si};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, has_exec ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u, ssci, bp.layout, nullptr, -1};
    VK_TRY(vk.vkCreateComputePipelines(dev, nullptr, 1, &cpci, nullptr, &bp.pipeline));

    out_ds.assign(slots, nullptr);
    std::vector<VkDescriptorSetLayout> dsls(slots, bp.dsl);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, uint32_t(slots), dsls.data()};
    VK_TRY(vk.vkAllocateDescriptorSets(dev, &dsai, out_ds.data()));
    std::vector<VkDescriptorBufferInfo> dbi(slots * nbind);
    std::vector<VkWriteDescriptorSet> writes(slots * nbind);
    for (size_t s = 0; s < slots; ++s)
        for (uint32_t i = 0; i < nbind; ++i) {
            size_t idx = s * nbind + i;
            dbi[idx] = i == 0u ? VkDescriptorBufferInfo{bufs[0]->buf, VkDeviceSize(s) * aligned_a, logical_a} : VkDescriptorBufferInfo{bufs[i]->buf, 0, bufs[i]->logical_size};
            writes[idx] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, out_ds[s], i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi[idx], nullptr};
        }
    vk.vkUpdateDescriptorSets(dev, uint32_t(writes.size()), writes.data(), 0, nullptr);

    if (has_exec && vk.vkGetPipelineExecutablePropertiesKHR && vk.vkGetPipelineExecutableStatisticsKHR) {
        VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, bp.pipeline};
        uint32_t ec = 0;
        if (vk.vkGetPipelineExecutablePropertiesKHR(dev, &pinfo, &ec, nullptr) == VK_SUCCESS && ec > 0) {
            std::vector<VkPipelineExecutablePropertiesKHR> props(ec);
            for (auto& p : props) p.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
            vk.vkGetPipelineExecutablePropertiesKHR(dev, &pinfo, &ec, props.data());
            bp.subgroup_size = props[0].subgroupSize;
            for (uint32_t ei = 0; ei < ec; ++ei) {
                VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, bp.pipeline, ei};
                uint32_t sc = 0;
                if (vk.vkGetPipelineExecutableStatisticsKHR(dev, &einfo, &sc, nullptr) == VK_SUCCESS && sc > 0) {
                    std::vector<VkPipelineExecutableStatisticKHR> stats(sc);
                    for (auto& s : stats) s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
                    vk.vkGetPipelineExecutableStatisticsKHR(dev, &einfo, &sc, stats.data());
                    auto stat_to_u64 = [](const VkPipelineExecutableStatisticKHR& st, uint64_t& out) -> bool {
                        if (st.format == 0) { out = uint64_t(st.value.b32); return true; }
                        if (st.format == 1) { if (st.value.i64 < 0) return false; out = uint64_t(st.value.i64); return true; }
                        if (st.format == 3) { if (!(st.value.f64 >= 0.0) || !(st.value.f64 < 1.8446744073709552e19)) return false; out = uint64_t(st.value.f64); return true; }
                        out = st.value.u64;
                        return true;
                    };
                    auto is_any = [](const char* n, std::initializer_list<const char*> xs) { for (const char* x : xs) if (std::strcmp(n, x) == 0) return true; return false; };
                    for (const auto& s : stats) {
                        uint64_t v = 0;
                        if (!stat_to_u64(s, v)) continue;
                        if (is_any(s.name, {"Register Count", "GPRs", "VGPRs", "GRF count", "Max live registers"})) { bp.reg_count = (bp.has_reg_count && bp.reg_count > uint32_t(v)) ? bp.reg_count : uint32_t(v); bp.has_reg_count = true; }
                        else if (is_any(s.name, {"Shared Memory Size", "LDS Size", "Workgroup Memory Size"})) { bp.shmem_bytes = (bp.has_shmem_bytes && bp.shmem_bytes > uint32_t(v)) ? bp.shmem_bytes : uint32_t(v); bp.has_shmem_bytes = true; }
                        else if (is_any(s.name, {"Stack Size", "Scratch Memory Size", "Scratch Size"})) { bp.stack_bytes = (bp.has_stack_bytes && bp.stack_bytes > uint32_t(v)) ? bp.stack_bytes : uint32_t(v); bp.has_stack_bytes = true; }
                        else if (is_any(s.name, {"Spill Count", "Spills", "Spilled VGPRs"})) { bp.spill_count = (bp.has_spill_count && bp.spill_count > uint32_t(v)) ? bp.spill_count : uint32_t(v); bp.has_spill_count = true; }
                        else if (std::strcmp(s.name, "Fill Count") == 0) { bp.fill_count = (bp.has_fill_count && bp.fill_count > uint32_t(v)) ? bp.fill_count : uint32_t(v); bp.has_fill_count = true; }
                        else if (std::strcmp(s.name, "Max dispatch width") == 0) { bp.dispatch_width = (bp.has_dispatch_width && bp.dispatch_width < uint32_t(v)) ? bp.dispatch_width : uint32_t(v); bp.has_dispatch_width = true; }
                        else if (std::strcmp(s.name, "Local Memory Size") == 0) { bp.local_mem_bytes = (bp.has_local_mem_bytes && bp.local_mem_bytes > v) ? bp.local_mem_bytes : v; bp.has_local_mem_bytes = true; }
                        else if (is_any(s.name, {"Binary Size", "Code size", "Code Size", "Shader Size"})) { bp.binary_size = (bp.has_binary_size && bp.binary_size > v) ? bp.binary_size : v; bp.has_binary_size = true; }
                    }
                }
            }
        }
    }
    return bp;
}
static ParityStats verify_parity(const std::string& qtype, const std::vector<uint8_t>& a_bytes, const std::vector<double>& b_f64, const std::vector<float>& gpu_out, int M, int N, int K) {
    ParityStats ps;
    for (float v : gpu_out) if (!std::isfinite(v)) ps.nan_inf++;
    if (ps.nan_inf > 0) return ps;
    auto pick = [](int tot, int e, int mc, bool all) {
        std::vector<int> r;
        if (all) { for (int i = 0; i < tot; ++i) r.push_back(i); return r; }
        for (int i = 0; i < e; ++i) r.push_back(i);
        for (int i = e, st = std::max(1, (tot - 2 * e) / mc); i < tot - e; i += st) r.push_back(i);
        for (int i = tot - e; i < tot; ++i) r.push_back(i);
        return r;
    };
    auto rows = pick(M, 64, 96, M <= 256 || N <= 8 || size_t(M) * N <= 65536), cols = pick(N, 16, 16, N <= 64 || size_t(M) * N <= 65536);
    size_t rbytes = quant_row_bytes(qtype, K); std::vector<double> a_row; double err_sq = 0, ref_sq = 0;
    for (int r : rows) {
        dequant_row(qtype, a_bytes.data() + size_t(r) * rbytes, K, a_row);
        for (int c : cols) {
            const double* br = b_f64.data() + size_t(c) * K; double acc = 0, sabs = 0;
            for (int k = 0; k < K; ++k) { double p = a_row[k] * br[k]; acc += p; sabs += std::abs(p); }
            double diff = std::abs(double(gpu_out[size_t(c) * M + r]) - acc);
            err_sq += diff * diff; ref_sq += acc * acc; ps.max_abs = std::max(ps.max_abs, diff);
            ps.max_rel = std::max(ps.max_rel, diff / std::max({1e-6, std::abs(acc), std::ldexp(sabs, -8)})); ps.checked_elems++;
        }
    }
    ps.nmse = ref_sq > 0 ? err_sq / ref_sq : err_sq; ps.ok = (ps.nan_inf == 0) && (ps.nmse < 5e-4) && (ps.max_rel < 0.05); return ps;
}
static bool is_implausible_gpu_timestamp(uint64_t diff, double gpu_us, double wall_us) {
    return diff == 0 || !std::isfinite(gpu_us) || gpu_us <= 0.0 || (wall_us > 150.0 && gpu_us < 0.25 * wall_us);
}
static void record_persistent_batch_cmd(VkApi& vk, VkCommandBuffer cmd, VkQueryPool qp, bool use_ts, const BuiltPipeline& bp, const std::vector<VkDescriptorSet>& ds, const void* pc, uint32_t pc_sz, uint32_t w0, uint32_t w1, uint32_t w2, int iters, size_t off = 0) {
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    if (use_ts) vk.vkCmdResetQueryPool(cmd, qp, 0, 2);
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bp.pipeline);
    vk.vkCmdPushConstants(cmd, bp.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc);
    if (ds.size() == 1u) vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bp.layout, 0, 1, &ds[0], 0, nullptr);
    if (use_ts) vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
    for (int it = 0; it < iters; ++it) {
        if (ds.size() > 1u) { VkDescriptorSet s = ds[(off + size_t(it)) % ds.size()]; vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bp.layout, 0, 1, &s, 0, nullptr); }
        vk.vkCmdDispatch(cmd, w0, w1, w2);
    }
    if (use_ts) vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
    VK_TRY(vk.vkEndCommandBuffer(cmd));
}
static double run_recorded_batch_us(VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence, VkQueryPool qp, float ts_per, bool use_ts, uint64_t ts_mask, int iters, bool check_plaus = false) {
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    auto t0 = std::chrono::steady_clock::now();
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence)); VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
    double wall_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (!use_ts) return wall_us / double(iters);
    uint64_t ts[2] = {}; VK_TRY(vk.vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    uint64_t diff = (ts[1] - ts[0]) & ts_mask; double gpu_us = double(diff) * double(ts_per) / 1000.0;
    if (check_plaus ? is_implausible_gpu_timestamp(diff, gpu_us, wall_us) : (diff == 0 || !std::isfinite(gpu_us) || gpu_us <= 0.0))
        throw std::runtime_error("GPU timestamp delta was zero or implausible");
    return gpu_us / double(iters);
}
static int parse_strict_int(const std::string& s, const char* f) {
    auto bad = [&] { throw std::runtime_error(std::string("Invalid integer for ") + f + ": " + s); };
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) bad();
    size_t pos = 0; long long v = 0;
    try { v = std::stoll(s, &pos, 10); } catch (const std::exception&) { bad(); }
    if (pos != s.size() || v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) bad();
    return int(v);
}
static uint32_t parse_strict_u32(const std::string& s, const char* f) {
    auto bad = [&] { throw std::runtime_error(std::string("Invalid uint32 for ") + f + ": " + s); };
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0])) || s[0] == '-') bad();
    size_t pos = 0; unsigned long long v = 0;
    try { v = std::stoull(s, &pos, 10); } catch (const std::exception&) { bad(); }
    if (pos != s.size() || v > std::numeric_limits<uint32_t>::max()) bad();
    return uint32_t(v);
}
static double parse_strict_double(const std::string& s, const char* f) {
    auto bad = [&] { throw std::runtime_error(std::string("Invalid float for ") + f + ": " + s); };
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) bad();
    size_t pos = 0; double v = 0.0;
    try { v = std::stod(s, &pos); } catch (const std::exception&) { bad(); }
    if (pos != s.size() || !std::isfinite(v)) bad();
    return v;
}
static std::vector<std::pair<uint32_t, uint32_t>> parse_spec_map(const std::string& raw, const char* f) {
    if (raw.empty() || raw.back() == ',') throw std::runtime_error(std::string("Empty token in ") + f + ": " + raw);
    std::vector<std::pair<uint32_t, uint32_t>> out; std::unordered_set<uint32_t> seen; std::stringstream ss(raw); std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t eq = tok.find('=');
        if (tok.empty()) throw std::runtime_error(std::string("Empty token in ") + f + ": " + raw);
        if (eq == std::string::npos || eq == 0 || eq + 1 >= tok.size()) throw std::runtime_error(std::string("Invalid ") + f + " token (expected id=val): " + tok);
        uint32_t sid = parse_strict_u32(tok.substr(0, eq), (std::string(f) + " id").c_str()), sval = parse_strict_u32(tok.substr(eq + 1), (std::string(f) + " val").c_str());
        if (!seen.insert(sid).second) throw std::runtime_error(std::string("Duplicate constant ID in ") + f + ": " + std::to_string(sid));
        out.push_back({sid, sval});
    }
    return out;
}
static std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out; std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(parse_strict_u32(tok, "csv"));
    return out;
}
static void parse_wg3(const std::string& s, uint32_t& x, uint32_t& y, uint32_t& z) {
    auto v = parse_csv_u32(s);
    if (v.size() != 3 || !v[0] || !v[1] || !v[2]) throw std::runtime_error("Expected 3 positive comma-separated ints, got: " + s);
    x = v[0]; y = v[1]; z = v[2];
}
static std::string json_escape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += char(c); }
        else if (c == '\n') out += "\\n"; else if (c == '\r') out += "\\r"; else if (c == '\t') out += "\\t";
        else out += c < 0x20u ? ' ' : char(c);
    }
    return out;
}
static double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size(); return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static std::pair<double, double> bootstrap_ci95_speedup(const std::vector<double>& sa, const std::vector<double>& sb) {
    if (sa.empty() || sa.size() != sb.size()) return {0.0, 0.0};
    std::mt19937 rng(1234u); std::uniform_int_distribution<size_t> dist(0, sa.size() - 1);
    const size_t n = sa.size(); std::vector<double> spds, ba(n), bb(n); spds.reserve(1000);
    for (int b = 0; b < 1000; ++b) {
        for (size_t i = 0; i < n; ++i) { size_t p = dist(rng); ba[i] = sa[p]; bb[i] = sb[p]; }
        double ma = median_vec(ba), mb = median_vec(bb);
        spds.push_back((ma > 0.0 && mb > 0.0) ? ((ma - mb) / mb * 100.0) : 0.0);
    }
    std::sort(spds.begin(), spds.end());
    return {spds[25], spds[975]};
}
static std::string generated_at_utc() {
    const std::time_t now = std::time(nullptr); std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &now)) throw std::runtime_error("UTC clock unavailable");
#else
    if (!gmtime_r(&now, &utc)) throw std::runtime_error("UTC clock unavailable");
#endif
    char stamp[32];
    if (!std::strftime(stamp, sizeof stamp, "%Y-%m-%dT%H:%M:%SZ", &utc)) throw std::runtime_error("invalid UTC time");
    return stamp;
}
static void print_json_array(const std::vector<double>& xs) {
    std::cout << "["; for (size_t i = 0; i < xs.size(); ++i) std::cout << (i ? "," : "") << xs[i]; std::cout << "]";
}

int main(int argc, char** argv) {
    std::string mode = "eval", op = "mul_mm", quant_type = "q4_K", b_type_arg, device_match, expected_device_uuid;
    int M = 4096, N = 512, K = 14336, device_index = 0, warmup = 3, iters = 10, rounds = 6, cold_pool_mib = 0;
    double max_vram_mib = 150.0, auto_min_leg_ms = 0.0;
    uint32_t seed = 42;
    PipelineSpec spec_a, spec_b;
    bool has_b = false, has_b_ov = false;

    try {
        auto try_spec_flag = [&](const std::string& a, const char* sfx, PipelineSpec& sp, bool& touched, auto&& need) {
            if (a == std::string("--spec") + sfx) { sp.specs = parse_csv_u32(need(a.c_str())); touched = true; return true; }
            if (a == std::string("--spec-map") + sfx) { sp.spec_map = parse_spec_map(need(a.c_str()), a.c_str()); touched = true; return true; }
            if (a == std::string("--wg-denoms") + sfx) { parse_wg3(need(a.c_str()), sp.wg_denom_0, sp.wg_denom_1, sp.wg_denom_2); touched = true; return true; }
            if (a == std::string("--req-sg") + sfx) { sp.required_subgroup_size = parse_strict_u32(need(a.c_str()), a.c_str()); touched = true; return true; }
            if (a == std::string("--full-sg") + sfx) { sp.require_full_subgroups = parse_strict_int(need(a.c_str()), a.c_str()) != 0; touched = true; return true; }
            return false;
        };
        bool dummy_a = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](const char* f) -> std::string { if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + f); return argv[++i]; };
            if (a == "--mode") mode = need("--mode"); else if (a == "--op") op = need("--op");
            else if (a == "--quant") quant_type = need("--quant"); else if (a == "--b-type") b_type_arg = need("--b-type");
            else if (a == "--m") M = parse_strict_int(need("--m"), "--m"); else if (a == "--n") N = parse_strict_int(need("--n"), "--n");
            else if (a == "--k") K = parse_strict_int(need("--k"), "--k"); else if (a == "--max-vram-mib") max_vram_mib = parse_strict_double(need("--max-vram-mib"), "--max-vram-mib");
            else if (a == "--device-index") device_index = parse_strict_int(need("--device-index"), "--device-index");
            else if (a == "--device-match") device_match = need("--device-match"); else if (a == "--device-uuid") expected_device_uuid = need("--device-uuid");
            else if (a == "--warmup") warmup = parse_strict_int(need("--warmup"), "--warmup"); else if (a == "--iters") iters = parse_strict_int(need("--iters"), "--iters");
            else if (a == "--rounds") rounds = parse_strict_int(need("--rounds"), "--rounds");
            else if (a == "--auto-min-leg-ms") auto_min_leg_ms = parse_strict_double(need("--auto-min-leg-ms"), "--auto-min-leg-ms");
            else if (a == "--cold-pool-mib") cold_pool_mib = parse_strict_int(need("--cold-pool-mib"), "--cold-pool-mib");
            else if (a == "--seed") seed = parse_strict_u32(need("--seed"), "--seed");
            else if (a == "--spv" || a == "--spv-a") spec_a.spv_path = need(a.c_str());
            else if (a == "--spv-b") { spec_b.spv_path = need("--spv-b"); has_b = true; }
            else if (!try_spec_flag(a, "", spec_a, dummy_a, need) && !try_spec_flag(a, "-b", spec_b, has_b_ov, need))
                throw std::runtime_error("Unknown arg: " + a);
        }
    } catch (const std::exception& e) { std::cerr << "{\"error\":\"" << json_escape(e.what()) << "\"}\n"; return 2; }

    auto cli_err = [](const char* msg) { std::cerr << "{\"error\":\"" << msg << "\"}\n"; return 2; };
    if (mode != "eval" && mode != "abba" && mode != "aa") return cli_err("--mode must be eval, abba, or aa");
    if (warmup < 0 || iters < 1 || rounds < 1 || !std::isfinite(auto_min_leg_ms) || auto_min_leg_ms < 0.0) return cli_err("Invalid warmup/iters/rounds/auto-min-leg-ms");
    if (!std::isfinite(max_vram_mib) || max_vram_mib < 0.0 || max_vram_mib >= 1048576.0) return cli_err("Invalid --max-vram-mib (expected finite value in [0, 1048576))");
    if (cold_pool_mib < 0 || cold_pool_mib > 16384) return cli_err("Invalid --cold-pool-mib (expected 0..16384)");
    if (spec_a.spv_path.empty()) return cli_err("--spv required");
    if (mode == "abba" && !has_b) return cli_err("--spv-b required in abba mode");
    if (mode == "aa") {
        if (has_b || has_b_ov) {
            bool same = has_b && spec_b.spv_path == spec_a.spv_path && spec_b.specs == spec_a.specs && spec_b.spec_map == spec_a.spec_map &&
                        spec_b.wg_denom_0 == spec_a.wg_denom_0 && spec_b.wg_denom_1 == spec_a.wg_denom_1 && spec_b.wg_denom_2 == spec_a.wg_denom_2 &&
                        spec_b.required_subgroup_size == spec_a.required_subgroup_size && spec_b.require_full_subgroups == spec_a.require_full_subgroups;
            if (!same) return cli_err("--mode aa requires identical A and B pipeline specs (or omit --spv-b)");
        } else { spec_b = spec_a; has_b = true; }
    }

    try {
        VkApi vk; vk.init_global();
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "sandrune-evolve-runner", 1, "sandrune", 1, VK_API_VERSION_1_3};
        bool has_p2 = false, has_port = false;
        uint32_t n_ie = 0;
        if (vk.vkEnumerateInstanceExtensionProperties(nullptr, &n_ie, nullptr) == VK_SUCCESS && n_ie > 0) {
            std::vector<VkExtensionProperties> ie(n_ie);
            if (vk.vkEnumerateInstanceExtensionProperties(nullptr, &n_ie, ie.data()) == VK_SUCCESS)
                for (const auto& ep : ie) {
                    if (std::strcmp(ep.extensionName, "VK_KHR_get_physical_device_properties2") == 0) has_p2 = true;
                    if (std::strcmp(ep.extensionName, "VK_KHR_portability_enumeration") == 0) has_port = true;
                }
        }
        std::vector<const char*> iexts;
        if (has_p2) iexts.push_back("VK_KHR_get_physical_device_properties2");
        if (has_port) iexts.push_back("VK_KHR_portability_enumeration");
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, has_port ? 1u : 0u, &app, 0, nullptr, uint32_t(iexts.size()), iexts.empty() ? nullptr : iexts.data()};
        VkTopGuard<VkInstance, decltype(vk.vkDestroyInstance)> inst_g(vk.vkDestroyInstance);
        if (vk.vkCreateInstance(&ici, nullptr, &inst_g.h) != VK_SUCCESS) {
            app.apiVersion = VK_API_VERSION_1_2; iexts.clear();
            if (has_port) iexts.push_back("VK_KHR_portability_enumeration");
            ici.enabledExtensionCount = uint32_t(iexts.size()); ici.ppEnabledExtensionNames = iexts.empty() ? nullptr : iexts.data();
            VK_TRY(vk.vkCreateInstance(&ici, nullptr, &inst_g.h));
        }
        VkInstance inst = inst_g.h; vk.init_instance_ext(inst);

        uint32_t pd_n = 0; VK_TRY(vk.vkEnumeratePhysicalDevices(inst, &pd_n, nullptr));
        if (!pd_n) throw std::runtime_error("No Vulkan physical devices found");
        std::vector<VkPhysicalDevice> pds(pd_n); VK_TRY(vk.vkEnumeratePhysicalDevices(inst, &pd_n, pds.data()));
        VkPhysicalDevice pd = nullptr; VkPhysicalDeviceProperties pd_props{};
        if (!device_match.empty()) {
            for (auto c : pds) { vk.vkGetPhysicalDeviceProperties(c, &pd_props); if (std::string(pd_props.deviceName).find(device_match) != std::string::npos) { pd = c; break; } }
            if (!pd) throw std::runtime_error("No device matching: " + device_match);
        } else {
            if (device_index < 0 || uint32_t(device_index) >= pd_n) throw std::runtime_error("device_index out of range");
            pd = pds[device_index]; vk.vkGetPhysicalDeviceProperties(pd, &pd_props);
        }

        struct DeviceID { VkStructureType sType; void* pNext; uint8_t uuid[16], driver[16], luid[8]; uint32_t mask, valid; } id{};
        id.sType = 1000071004;
        struct Props2 { VkStructureType sType; void* pNext; VkPhysicalDeviceProperties properties; };
        using GetProps2 = void (VKAPI_PTR *)(VkPhysicalDevice, Props2*);
        auto get_props = reinterpret_cast<GetProps2>(vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
        if (!get_props) get_props = reinterpret_cast<GetProps2>(vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2KHR"));
        const uint8_t* uuid = pd_props.pipelineCacheUUID;
        if (get_props && pd_props.apiVersion >= VK_API_VERSION_1_1) {
            Props2 p2{1000059001, &id, {}}; get_props(pd, &p2);
            if (std::any_of(id.uuid, id.uuid + 16, [](uint8_t b) { return b != 0; })) uuid = id.uuid;
        }
        std::string device_uuid;
        for (int i = 0; i < 16; ++i) { device_uuid += "0123456789abcdef"[uuid[i] >> 4]; device_uuid += "0123456789abcdef"[uuid[i] & 15]; }
        if (!expected_device_uuid.empty() && expected_device_uuid != device_uuid) throw std::runtime_error("selected Vulkan device UUID differs from the probed profile");

        uint32_t ec = 0; vk.vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> eprops(ec); vk.vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, eprops.data());
        auto has_ext = [&](const char* n) { for (const auto& e : eprops) if (std::strcmp(e.extensionName, n) == 0) return true; return false; };

        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, nullptr, 0};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, nullptr, 0, 0};
        VkPhysicalDeviceVulkan13Features v13{}; v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceVulkan12Features v12{}; v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features v11{}; v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f2{}; f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        uint32_t eff_api = std::min(app.apiVersion, pd_props.apiVersion);
        void* nx = nullptr;
        if (has_ext("VK_KHR_pipeline_executable_properties")) { exec_f.pNext = nx; nx = &exec_f; }
        if (has_ext("VK_KHR_cooperative_matrix")) { cm_f.pNext = nx; nx = &cm_f; }
        if (eff_api >= VK_API_VERSION_1_3) { v13.pNext = nx; nx = &v13; }
        if (eff_api >= VK_API_VERSION_1_2) { v12.pNext = nx; v11.pNext = &v12; nx = &v11; }
        f2.pNext = nx;
        vk.vkGetPhysicalDeviceFeatures2(pd, &f2);
        f2.features.f[0] = 0;
        cm_f.cooperativeMatrixRobustBufferAccess = 0;

        uint32_t qfn = 0; vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfn, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfn); vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfn, qfs.data());
        uint32_t cqf = UINT32_MAX;
        for (uint32_t i = 0; i < qfn; ++i)
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (cqf == UINT32_MAX || (!qfs[cqf].timestampValidBits && qfs[i].timestampValidBits))) cqf = i;
        if (cqf == UINT32_MAX) throw std::runtime_error("No compute queue family");
        uint32_t tsb = qfs[cqf].timestampValidBits;
        bool use_gpu_ts = tsb > 0 && std::isfinite(pd_props.limits.timestampPeriod) && pd_props.limits.timestampPeriod > 0.0f;
        uint64_t ts_mask = tsb >= 64 ? ~0ULL : (tsb ? ((1ULL << tsb) - 1ULL) : 0ULL);

        std::vector<const char*> dexts;
        for (const char* c : {"VK_KHR_portability_subset", "VK_KHR_16bit_storage", "VK_KHR_8bit_storage", "VK_KHR_shader_float16_int8", "VK_KHR_vulkan_memory_model", "VK_KHR_cooperative_matrix", "VK_KHR_shader_integer_dot_product", "VK_EXT_subgroup_size_control", "VK_KHR_pipeline_executable_properties"})
            if (has_ext(c)) dexts.push_back(c);
        float qprio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, cqf, 1, &qprio};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &dqci, 0, nullptr, uint32_t(dexts.size()), dexts.data(), nullptr};
        VkTopGuard<VkDevice, decltype(vk.vkDestroyDevice)> dev_g(vk.vkDestroyDevice);
        VK_TRY(vk.vkCreateDevice(pd, &dci, nullptr, &dev_g.h));
        VkDevice dev = dev_g.h; VkQueue q = nullptr; vk.vkGetDeviceQueue(dev, cqf, 0, &q);
        VkPhysicalDeviceMemoryProperties mp{}; vk.vkGetPhysicalDeviceMemoryProperties(pd, &mp);

        VramTracker vt{&vk, dev, uint64_t(max_vram_mib * 1048576.0), 0, 0};
        auto cpool_g = make_child_guard<VkCommandPool>(dev, vk.vkDestroyCommandPool);
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, cqf};
        VK_TRY(vk.vkCreateCommandPool(dev, &cpci, nullptr, &cpool_g.h));
        VkCommandBuffer cmds[3] = {};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool_g.h, 0, 3};
        VK_TRY(vk.vkAllocateCommandBuffers(dev, &cbai, cmds));
        VkCommandBuffer cmd = cmds[0], cmd_a = cmds[1], cmd_b = cmds[2];
        auto fence_g = make_child_guard<VkFence>(dev, vk.vkDestroyFence);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        VK_TRY(vk.vkCreateFence(dev, &fci, nullptr, &fence_g.h));
        auto qp_g = make_child_guard<VkQueryPool>(dev, vk.vkDestroyQueryPool);
        if (use_gpu_ts) { VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0}; VK_TRY(vk.vkCreateQueryPool(dev, &qpci, nullptr, &qp_g.h)); }

        std::vector<uint8_t> a_host, b_host; std::vector<double> b_f64;
        generate_a_host(quant_type, M, K, seed, a_host);
        uint32_t align_n = std::max(spec_a.wg_denom_1, spec_b.wg_denom_1);
        uint32_t padded_n = op == "mul_mm" ? std::max(uint32_t(N), align_n) : uint32_t(N);
        if (op == "mul_mm" && (N % padded_n)) padded_n = ((uint32_t(N) + align_n - 1) / align_n) * align_n;
        generate_b_host(b_type_arg.empty() ? (op == "mul_mat_vecq" ? "q8_1_x4" : (op == "mul_mat_vec_fp" ? "f32" : "f16")) : b_type_arg, N, int(padded_n), K, seed, b_host, b_f64);

        const size_t a_bytes = a_host.size(), b_bytes = b_host.size(), d_bytes = size_t(M) * N * 4;
        const VkDeviceSize salign = std::max<VkDeviceSize>(16ULL, pd_props.limits.minStorageBufferOffsetAlignment);
        const VkDeviceSize aligned_a = ((VkDeviceSize(a_bytes) + salign - 1ULL) / salign) * salign;
        size_t pool_slots = 1;
        if (cold_pool_mib > 0) {
            constexpr size_t kMaxS = 2048;
            size_t wanted = size_t(std::min<uint64_t>(kMaxS, (uint64_t(cold_pool_mib) * 1048576ULL + a_bytes - 1ULL) / a_bytes));
            uint64_t resv = uint64_t(b_bytes) + d_bytes + std::max({a_bytes, b_bytes, d_bytes}) + (4ULL << 20);
            size_t fit = (vt.max_bytes > resv && aligned_a > 0) ? size_t(std::min<uint64_t>(kMaxS, (vt.max_bytes - resv) / aligned_a)) : 1;
            pool_slots = std::max<size_t>(1, std::min(std::max<size_t>(1, fit), wanted));
        }
        const uint64_t cold_alloc = uint64_t(a_bytes) * pool_slots;
        constexpr uint64_t kColdDram = 256ULL << 20;

        auto buf_a = create_buf(vk, dev, mp, vt, pool_slots > 1 ? VkDeviceSize(pool_slots) * aligned_a : VkDeviceSize(a_bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto buf_b = create_buf(vk, dev, mp, vt, b_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto buf_d = create_buf(vk, dev, mp, vt, d_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto buf_aux = create_buf(vk, dev, mp, vt, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        upload_device_buf_replicated(vk, dev, q, cmd, fence_g.h, mp, vt, buf_a.data, a_host.data(), a_bytes, pool_slots, aligned_a);
        upload_device_buf_replicated(vk, dev, q, cmd, fence_g.h, mp, vt, buf_b.data, b_host.data(), b_bytes, 1, 0);

        uint32_t max_ds = uint32_t(2u * pool_slots + 4u);
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_ds * 5u};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, max_ds, 1, &dps};
        auto dpool_g = make_child_guard<VkDescriptorPool>(dev, vk.vkDestroyDescriptorPool);
        VK_TRY(vk.vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool_g.h));

        bool has_exec = exec_f.pipelineExecutableInfo != 0, has_sg = v13.subgroupSizeControl != 0;
        uint32_t sg_min = 32, sg_max = 32;
        if (has_sg && get_props) {
            struct SgP { VkStructureType sType; void* pNext; uint32_t minS, maxS, maxW; VkFlags stg; } sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, nullptr, 32, 32, 0, 0};
            Props2 p2{1000059001, &sgp, {}}; get_props(pd, &p2);
            if (sgp.minS > 0 && sgp.maxS >= sgp.minS) { sg_min = sgp.minS; sg_max = sgp.maxS; }
        }

        std::vector<GpuBuf*> bind_bufs; uint32_t nbind = 0, pc_sz = 0;
        VkMatMatPushConstants pc_mm{}; VkMatVecPushConstants pc_mv{}; const void* pc_ptr = nullptr;
        if (op == "mul_mm") {
            nbind = 4; bind_bufs = {&buf_a.data, &buf_b.data, &buf_d.data, &buf_aux.data}; pc_sz = sizeof(pc_mm);
            pc_mm = {uint32_t(M), uint32_t(N), uint32_t(K), uint32_t(K), uint32_t(K), uint32_t(M), uint32_t(M) * uint32_t(K), uint32_t(N) * uint32_t(K), uint32_t(M) * uint32_t(N), 0, 1, uint32_t(K), 1, 1, 1, 1, padded_n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t l0 = 0, l1 = 0, l2 = 0;
            init_fastdiv_values(1, pc_mm.ne12_mp, l0); init_fastdiv_values(1, pc_mm.broadcast2_mp, l1); init_fastdiv_values(1, pc_mm.broadcast3_mp, l2);
            pc_mm.div_Ls1 = l0 | (l1 << 8) | (l2 << 16); pc_ptr = &pc_mm;
        } else {
            nbind = 5; bind_bufs = {&buf_a.data, &buf_b.data, &buf_d.data, &buf_aux.data, &buf_aux.data}; pc_sz = sizeof(pc_mv);
            pc_mv = {uint32_t(K), uint32_t(K), uint32_t(K), uint32_t(M), uint32_t(M) * uint32_t(K), uint32_t(K), uint32_t(M), 0, 0, 1, 1, 1, 1}; pc_ptr = &pc_mv;
        }
        auto calc_wgs = [&](const PipelineSpec& ps) { return std::array<uint32_t, 3>{(uint32_t(M) + ps.wg_denom_0 - 1) / ps.wg_denom_0, ((op == "mul_mm" ? uint32_t(N) : 1u) + ps.wg_denom_1 - 1) / ps.wg_denom_1, 1u}; };
        auto run_parity = [&](const BuiltPipeline& bp, const std::vector<VkDescriptorSet>& ds, const std::array<uint32_t, 3>& wgs, std::vector<float>& out) {
            submit_oneshot(vk, dev, q, cmd, fence_g.h, [&] {
                vk.vkCmdFillBuffer(cmd, buf_d.data.buf, 0, (d_bytes + 3) & ~size_t(3), 0x7fc00000u);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT};
                vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            });
            record_persistent_batch_cmd(vk, cmd, qp_g.h, use_gpu_ts, bp, {ds[0]}, pc_ptr, pc_sz, wgs[0], wgs[1], wgs[2], 1);
            try { run_recorded_batch_us(vk, dev, q, cmd, fence_g.h, qp_g.h, pd_props.limits.timestampPeriod, use_gpu_ts, ts_mask, 1, true); }
            catch (const std::runtime_error& e) { if (use_gpu_ts && std::string(e.what()).find("GPU timestamp") != std::string::npos) use_gpu_ts = false; else throw; }
            out.assign(size_t(M) * N, 0.0f);
            download_device_buf(vk, dev, q, cmd, fence_g.h, mp, vt, buf_d.data, out.data(), d_bytes);
            return verify_parity(quant_type, a_host, b_f64, out, M, N, K);
        };
        auto opt_u32_json = [](bool present, uint64_t val) -> std::string { return present ? std::to_string(val) : "null"; };
        auto calibrate_iters = [&](auto&& rec_fn) -> int {
            int eff = int(((size_t(iters) + pool_slots - 1) / pool_slots) * pool_slots);
            rec_fn(eff);
            if (use_gpu_ts) {
                try { run_recorded_batch_us(vk, dev, q, cmd_a, fence_g.h, qp_g.h, pd_props.limits.timestampPeriod, true, ts_mask, eff, true); }
                catch (const std::runtime_error& e) { if (std::string(e.what()).find("GPU timestamp") != std::string::npos) { use_gpu_ts = false; rec_fn(eff); } else throw; }
            }
            if (auto_min_leg_ms > 0.0 && eff < 512) {
                double pus = run_recorded_batch_us(vk, dev, q, cmd_a, fence_g.h, qp_g.h, pd_props.limits.timestampPeriod, use_gpu_ts, ts_mask, eff);
                if (pus > 0.0 && (pus * eff) / 1000.0 < auto_min_leg_ms) {
                    int tgt = std::min(512, std::max(eff, int(std::min(512.0, std::ceil((auto_min_leg_ms * 1000.0) / pus)))));
                    int sc = int(((size_t(tgt) + pool_slots - 1) / pool_slots) * pool_slots);
                    if (sc != eff) { eff = sc; rec_fn(eff); }
                }
            }
            return eff;
        };
        auto emit_common = [&](size_t visited, uint64_t cold_bytes, bool include_hw_limits) {
            std::cout << ",\"generated_at\":\"" << generated_at_utc() << "\",\"device_uuid\":\"" << device_uuid
                      << "\",\"device_name\":\"" << json_escape(pd_props.deviceName) << "\",\"vendor_id\":" << pd_props.vendorID;
            if (include_hw_limits) std::cout << ",\"max_shmem_bytes\":" << pd_props.limits.maxComputeSharedMemorySize << ",\"timestamp_period\":" << pd_props.limits.timestampPeriod;
            std::cout << ",\"timing_source\":\"" << (use_gpu_ts ? "gpu_timestamp" : "host_wall_clock")
                      << "\",\"vram_peak_mib\":" << (double(vt.peak_bytes) / 1048576.0)
                      << ",\"cold_pool_mib\":" << cold_pool_mib << ",\"cold_pool_slots\":" << pool_slots
                      << ",\"cold_pool_visited_slots\":" << visited << ",\"cold_pool_allocated_bytes\":" << cold_alloc
                      << ",\"cold_pool_bytes\":" << cold_bytes;
        };

        std::vector<VkDescriptorSet> ds_a, ds_b;
        auto pipe_a = build_pipeline(vk, dev, spec_a, nbind, pc_sz, has_exec, has_sg, sg_min, sg_max, bind_bufs, ds_a, dpool_g.h, pool_slots, aligned_a, VkDeviceSize(a_bytes));
        auto wgs_a = calc_wgs(spec_a);
        std::vector<float> out_a;
        ParityStats par_a = run_parity(pipe_a, ds_a, wgs_a, out_a);
        double gflops_work = 2.0 * double(M) * double(N) * double(K);

        if (mode == "eval") {
            int eff_iters = calibrate_iters([&](int ei) { record_persistent_batch_cmd(vk, cmd_a, qp_g.h, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_sz, wgs_a[0], wgs_a[1], wgs_a[2], ei); });
            size_t cur = 0;
            auto step_a = [&] {
                if (pool_slots > 1) { record_persistent_batch_cmd(vk, cmd_a, qp_g.h, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_sz, wgs_a[0], wgs_a[1], wgs_a[2], eff_iters, cur); cur = (cur + size_t(eff_iters)) % pool_slots; }
                return run_recorded_batch_us(vk, dev, q, cmd_a, fence_g.h, qp_g.h, pd_props.limits.timestampPeriod, use_gpu_ts, ts_mask, eff_iters);
            };
            for (int w = 0; w < warmup; ++w) step_a();
            std::vector<double> samples;
            for (int r = 0; r < rounds; ++r) samples.push_back(step_a());
            size_t visited = std::min<size_t>(pool_slots, size_t(rounds) * size_t(eff_iters));
            uint64_t cold_bytes = uint64_t(a_bytes) * visited;
            double med = median_vec(samples);
            std::cout << "{\"mode\":\"eval\",\"effective_iters\":" << eff_iters;
            emit_common(visited, cold_bytes, true);
            std::cout << ",\"cache_assisted\":" << (cold_bytes < kColdDram ? "true" : "false")
                      << ",\"parity_ok\":" << (par_a.ok ? "true" : "false") << ",\"nmse\":" << par_a.nmse
                      << ",\"max_abs\":" << par_a.max_abs << ",\"max_rel\":" << par_a.max_rel << ",\"nan_inf\":" << par_a.nan_inf << ",\"checked_elems\":" << par_a.checked_elems
                      << ",\"reg_count\":" << opt_u32_json(pipe_a.has_reg_count, pipe_a.reg_count) << ",\"shmem_bytes\":" << opt_u32_json(pipe_a.has_shmem_bytes, pipe_a.shmem_bytes)
                      << ",\"stack_bytes\":" << opt_u32_json(pipe_a.has_stack_bytes, pipe_a.stack_bytes) << ",\"spill_count\":" << opt_u32_json(pipe_a.has_spill_count, pipe_a.spill_count)
                      << ",\"fill_count\":" << opt_u32_json(pipe_a.has_fill_count, pipe_a.fill_count) << ",\"dispatch_width\":" << opt_u32_json(pipe_a.has_dispatch_width, pipe_a.dispatch_width)
                      << ",\"local_mem_bytes\":" << opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes) << ",\"binary_size\":" << opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size)
                      << ",\"median_us\":" << med << ",\"gflops\":" << (med > 0 ? gflops_work / (med * 1e3) : 0.0) << ",\"samples_us\":";
            print_json_array(samples); std::cout << "}\n";
        } else {
            auto pipe_b = build_pipeline(vk, dev, spec_b, nbind, pc_sz, has_exec, has_sg, sg_min, sg_max, bind_bufs, ds_b, dpool_g.h, pool_slots, aligned_a, VkDeviceSize(a_bytes));
            auto wgs_b = calc_wgs(spec_b);
            std::vector<float> out_b;
            ParityStats par_b = run_parity(pipe_b, ds_b, wgs_b, out_b);
            double max_ab = 0, max_abs = 0;
            for (size_t i = 0; i < out_a.size(); ++i) {
                double da = out_a[i], db = out_b[i];
                max_abs = std::max(max_abs, std::max(std::abs(da), std::abs(db)));
                max_ab = (!std::isfinite(da) || !std::isfinite(db)) ? std::numeric_limits<double>::infinity() : std::max(max_ab, std::abs(da - db));
            }
            double tol = (op == "mul_mat_vecq" || op == "mul_mat_vec_fp") ? std::max(1e-3, 1e-4 * max_abs) : std::max(0.05, 5e-3 * max_abs);
            bool ab_ok = par_a.ok && par_b.ok && std::isfinite(max_ab) && max_ab <= tol;
            int eff_iters = calibrate_iters([&](int ei) {
                record_persistent_batch_cmd(vk, cmd_a, qp_g.h, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_sz, wgs_a[0], wgs_a[1], wgs_a[2], ei);
                record_persistent_batch_cmd(vk, cmd_b, qp_g.h, use_gpu_ts, pipe_b, ds_b, pc_ptr, pc_sz, wgs_b[0], wgs_b[1], wgs_b[2], ei);
            });
            size_t cur = 0, visited_b = 0; std::vector<bool> seen_b(pool_slots, false); bool measuring = false;
            auto run_leg = [&](bool is_b) {
                size_t s0 = cur;
                if (pool_slots > 1) {
                    if (is_b) record_persistent_batch_cmd(vk, cmd_b, qp_g.h, use_gpu_ts, pipe_b, ds_b, pc_ptr, pc_sz, wgs_b[0], wgs_b[1], wgs_b[2], eff_iters, cur);
                    else record_persistent_batch_cmd(vk, cmd_a, qp_g.h, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_sz, wgs_a[0], wgs_a[1], wgs_a[2], eff_iters, cur);
                    cur = (cur + size_t(eff_iters)) % pool_slots;
                }
                double s = run_recorded_batch_us(vk, dev, q, is_b ? cmd_b : cmd_a, fence_g.h, qp_g.h, pd_props.limits.timestampPeriod, use_gpu_ts, ts_mask, eff_iters);
                if (is_b && measuring) for (size_t i = 0; i < size_t(eff_iters) && i < pool_slots && visited_b < pool_slots; ++i) { size_t sl = (s0 + i) % pool_slots; visited_b += !seen_b[sl]; seen_b[sl] = true; }
                return s;
            };
            for (int w = 0; w < warmup; ++w) { run_leg(false); run_leg(true); }
            measuring = true;
            std::vector<double> sa, sb;
            for (int r = 0; r < rounds; ++r) {
                double ta1, tb1, tb2, ta2;
                if ((r % 2) == 0) { ta1 = run_leg(false); tb1 = run_leg(true); tb2 = run_leg(true); ta2 = run_leg(false); }
                else { tb1 = run_leg(true); ta1 = run_leg(false); ta2 = run_leg(false); tb2 = run_leg(true); }
                sa.push_back(0.5 * (ta1 + ta2)); sb.push_back(0.5 * (tb1 + tb2));
            }
            uint64_t cold_bytes = uint64_t(a_bytes) * visited_b;
            double ma = median_vec(sa), mb = median_vec(sb), spd = (ma > 0 && mb > 0) ? ((ma - mb) / mb * 100.0) : 0.0;
            auto [ci_lo, ci_hi] = bootstrap_ci95_speedup(sa, sb);
            double aa_noise = mode == "aa" ? std::max({std::abs(spd), std::abs(ci_lo), std::abs(ci_hi)}) : 0.0;
            std::cout << "{\"mode\":\"" << mode << "\",\"effective_iters\":" << eff_iters << ",\"baab_alternation\":true,\"aa_noise_floor_pct\":" << aa_noise
                      << ",\"ci95_low_pct\":" << ci_lo << ",\"ci95_high_pct\":" << ci_hi << ",\"ci95_width_pct\":" << (ci_hi - ci_lo);
            emit_common(visited_b, cold_bytes, false);
            std::cout << ",\"candidate_cold_pool_bytes\":" << cold_bytes << ",\"cache_assisted\":" << (cold_bytes < kColdDram ? "true" : "false")
                      << ",\"ab_parity_ok\":" << (ab_ok ? "true" : "false") << ",\"max_ab_diff\":" << (std::isfinite(max_ab) ? max_ab : 1e30) << ",\"speedup_pct\":" << spd
                      << ",\"a\":{\"parity_ok\":" << (par_a.ok ? "true" : "false") << ",\"nmse\":" << par_a.nmse
                      << ",\"reg_count\":" << opt_u32_json(pipe_a.has_reg_count, pipe_a.reg_count) << ",\"shmem_bytes\":" << opt_u32_json(pipe_a.has_shmem_bytes, pipe_a.shmem_bytes)
                      << ",\"stack_bytes\":" << opt_u32_json(pipe_a.has_stack_bytes, pipe_a.stack_bytes) << ",\"spill_count\":" << opt_u32_json(pipe_a.has_spill_count, pipe_a.spill_count)
                      << ",\"fill_count\":" << opt_u32_json(pipe_a.has_fill_count, pipe_a.fill_count) << ",\"dispatch_width\":" << opt_u32_json(pipe_a.has_dispatch_width, pipe_a.dispatch_width)
                      << ",\"local_mem_bytes\":" << opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes) << ",\"binary_size\":" << opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size)
                      << ",\"median_us\":" << ma << ",\"gflops\":" << (ma > 0 ? gflops_work / (ma * 1e3) : 0.0) << "}"
                      << ",\"b\":{\"parity_ok\":" << (par_b.ok ? "true" : "false") << ",\"nmse\":" << par_b.nmse
                      << ",\"reg_count\":" << opt_u32_json(pipe_b.has_reg_count, pipe_b.reg_count) << ",\"shmem_bytes\":" << opt_u32_json(pipe_b.has_shmem_bytes, pipe_b.shmem_bytes)
                      << ",\"stack_bytes\":" << opt_u32_json(pipe_b.has_stack_bytes, pipe_b.stack_bytes) << ",\"spill_count\":" << opt_u32_json(pipe_b.has_spill_count, pipe_b.spill_count)
                      << ",\"fill_count\":" << opt_u32_json(pipe_b.has_fill_count, pipe_b.fill_count) << ",\"dispatch_width\":" << opt_u32_json(pipe_b.has_dispatch_width, pipe_b.dispatch_width)
                      << ",\"local_mem_bytes\":" << opt_u32_json(pipe_b.has_local_mem_bytes, pipe_b.local_mem_bytes) << ",\"binary_size\":" << opt_u32_json(pipe_b.has_binary_size, pipe_b.binary_size)
                      << ",\"median_us\":" << mb << ",\"gflops\":" << (mb > 0 ? gflops_work / (mb * 1e3) : 0.0) << "},\"samples_a_us\":";
            print_json_array(sa); std::cout << ",\"samples_b_us\":"; print_json_array(sb); std::cout << "}\n";
        }
        return 0;
    } catch (const std::exception& e) { std::cerr << "{\"error\":\"" << json_escape(e.what()) << "\"}\n"; return 1; }
}
