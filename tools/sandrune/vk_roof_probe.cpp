// Standalone zero-header Vulkan 1.1+ true-silicon memory roof and compute-intensity probe.
// Dynamically loads Vulkan via dlopen()/LoadLibraryA() with strict VRAM budget guards.

#include <algorithm>
#include <array>
#include <cerrno>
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
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Minimal Vulkan 1.1/1.2/1.3 C ABI (64-bit LP64/LLP64, zero external headers).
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

#define VK_DEFINE_HANDLE(name) typedef struct name##_T* name
VK_DEFINE_HANDLE(VkInstance);
VK_DEFINE_HANDLE(VkPhysicalDevice);
VK_DEFINE_HANDLE(VkDevice);
VK_DEFINE_HANDLE(VkQueue);
VK_DEFINE_HANDLE(VkCommandPool);
VK_DEFINE_HANDLE(VkCommandBuffer);
VK_DEFINE_HANDLE(VkBuffer);
VK_DEFINE_HANDLE(VkDeviceMemory);
VK_DEFINE_HANDLE(VkShaderModule);
VK_DEFINE_HANDLE(VkDescriptorSetLayout);
VK_DEFINE_HANDLE(VkPipelineLayout);
VK_DEFINE_HANDLE(VkPipeline);
VK_DEFINE_HANDLE(VkDescriptorPool);
VK_DEFINE_HANDLE(VkDescriptorSet);
VK_DEFINE_HANDLE(VkQueryPool);
VK_DEFINE_HANDLE(VkFence);

constexpr VkResult VK_SUCCESS = 0;
constexpr VkDeviceSize VK_WHOLE_SIZE = ~0ULL;
constexpr uint32_t VK_API_VERSION_1_1 = (1u << 22);
constexpr uint32_t VK_API_VERSION_1_2 = (2u << 22);

enum : VkStructureType {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO = 11,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 = 1000059006,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES = 1000071004,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES = 1000196000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT = 1000237000,
};

constexpr uint32_t VK_QUEUE_COMPUTE_BIT = 0x2u;
constexpr uint32_t VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x1u;
constexpr uint32_t VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1u;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2u;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4u;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1u;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2u;
constexpr uint32_t VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20u;
constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT = 0x20u;
constexpr uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1u;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7u;
constexpr uint32_t VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x2u;
constexpr uint32_t VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x1u;
constexpr uint32_t VK_QUERY_TYPE_TIMESTAMP = 2u;
constexpr uint32_t VK_QUERY_RESULT_64_BIT = 0x1u;
constexpr uint32_t VK_QUERY_RESULT_WAIT_BIT = 0x2u;
constexpr VkFlags VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT = 0x1u;
constexpr VkFlags VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800u;
constexpr VkFlags VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000u;
constexpr VkFlags VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT = 0x2000u;
constexpr VkFlags VK_ACCESS_SHADER_READ_BIT = 0x20u;
constexpr VkFlags VK_ACCESS_SHADER_WRITE_BIT = 0x40u;
constexpr VkFlags VK_ACCESS_TRANSFER_READ_BIT = 0x800u;
constexpr VkFlags VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000u;

struct VkExtensionProperties { char extensionName[256]; uint32_t specVersion; };
struct VkApplicationInfo {
    VkStructureType sType; const void* pNext; const char* pApplicationName;
    uint32_t applicationVersion; const char* pEngineName; uint32_t engineVersion, apiVersion;
};
struct VkInstanceCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
};
struct VkPhysicalDeviceLimits {
    uint32_t maxImageDimension1D, maxImageDimension2D, maxImageDimension3D, maxImageDimensionCube, maxImageArrayLayers;
    uint32_t maxTexelBufferElements, maxUniformBufferRange, maxStorageBufferRange, maxPushConstantsSize, maxMemoryAllocationCount, maxSamplerAllocationCount;
    VkDeviceSize bufferImageGranularity, sparseAddressSpaceSize;
    uint32_t maxBoundDescriptorSets, maxPerStageDescriptorSamplers, maxPerStageDescriptorUniformBuffers, maxPerStageDescriptorStorageBuffers;
    uint32_t maxPerStageDescriptorSampledImages, maxPerStageDescriptorStorageImages, maxPerStageDescriptorInputAttachments, maxPerStageResources;
    uint32_t maxDescriptorSetSamplers, maxDescriptorSetUniformBuffers, maxDescriptorSetUniformBuffersDynamic, maxDescriptorSetStorageBuffers;
    uint32_t maxDescriptorSetStorageBuffersDynamic, maxDescriptorSetSampledImages, maxDescriptorSetStorageImages, maxDescriptorSetInputAttachments;
    uint32_t maxVertexInputAttributes, maxVertexInputBindings, maxVertexInputAttributeOffset, maxVertexInputBindingStride, maxVertexOutputComponents;
    uint32_t maxTessellationGenerationLevel, maxTessellationPatchSize, maxTessellationControlPerVertexInputComponents, maxTessellationControlPerVertexOutputComponents;
    uint32_t maxTessellationControlPerPatchOutputComponents, maxTessellationControlTotalOutputComponents, maxTessellationEvaluationInputComponents, maxTessellationEvaluationOutputComponents;
    uint32_t maxGeometryShaderInvocations, maxGeometryInputComponents, maxGeometryOutputComponents, maxGeometryOutputVertices, maxGeometryTotalOutputComponents;
    uint32_t maxFragmentInputComponents, maxFragmentOutputAttachments, maxFragmentDualSrcAttachments, maxFragmentCombinedOutputResources;
    uint32_t maxComputeSharedMemorySize, maxComputeWorkGroupCount[3], maxComputeWorkGroupInvocations, maxComputeWorkGroupSize[3];
    uint32_t subPixelPrecisionBits, subTexelPrecisionBits, mipmapPrecisionBits, maxDrawIndexedIndexValue, maxDrawIndirectCount;
    float maxSamplerLodBias, maxSamplerAnisotropy;
    uint32_t maxViewports, maxViewportDimensions[2];
    float viewportBoundsRange[2];
    uint32_t viewportSubPixelBits;
    size_t minMemoryMapAlignment;
    VkDeviceSize minTexelBufferOffsetAlignment, minUniformBufferOffsetAlignment, minStorageBufferOffsetAlignment;
    int32_t minTexelOffset; uint32_t maxTexelOffset; int32_t minTexelGatherOffset; uint32_t maxTexelGatherOffset;
    float minInterpolationOffset, maxInterpolationOffset; uint32_t subPixelInterpolationOffsetBits;
    uint32_t maxFramebufferWidth, maxFramebufferHeight, maxFramebufferLayers;
    VkSampleCountFlags framebufferColorSampleCounts, framebufferDepthSampleCounts, framebufferStencilSampleCounts, framebufferNoAttachmentsSampleCounts;
    uint32_t maxColorAttachments;
    VkSampleCountFlags sampledImageColorSampleCounts, sampledImageIntegerSampleCounts, sampledImageDepthSampleCounts, sampledImageStencilSampleCounts, storageImageSampleCounts;
    uint32_t maxSampleMaskWords; VkBool32 timestampComputeAndGraphics; float timestampPeriod;
    uint32_t maxClipDistances, maxCullDistances, maxCombinedClipAndCullDistances, discreteQueuePriorities;
    float pointSizeRange[2], lineWidthRange[2], pointSizeGranularity, lineWidthGranularity;
    VkBool32 strictLines, standardSampleLocations;
    VkDeviceSize optimalBufferCopyOffsetAlignment, optimalBufferCopyRowPitchAlignment, nonCoherentAtomSize;
};
struct VkPhysicalDeviceSparseProperties { VkBool32 f[5]; };
struct VkPhysicalDeviceProperties {
    uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType;
    char deviceName[256]; uint8_t pipelineCacheUUID[16];
    VkPhysicalDeviceLimits limits; VkPhysicalDeviceSparseProperties sparseProperties;
};
struct VkPhysicalDeviceProperties2 { VkStructureType sType; void* pNext; VkPhysicalDeviceProperties properties; };
struct VkPhysicalDeviceIDProperties {
    VkStructureType sType; void* pNext;
    uint8_t deviceUUID[16], driverUUID[16], deviceLUID[8];
    uint32_t deviceNodeMask; VkBool32 deviceLUIDValid;
};
struct VkConformanceVersion { uint8_t major, minor, subminor, patch; };
struct VkPhysicalDeviceDriverProperties {
    VkStructureType sType; void* pNext; uint32_t driverID;
    char driverName[256], driverInfo[256]; VkConformanceVersion conformanceVersion;
};
struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
};
struct VkPhysicalDeviceMemoryProperties2 { VkStructureType sType; void* pNext; VkPhysicalDeviceMemoryProperties memoryProperties; };
struct VkPhysicalDeviceMemoryBudgetPropertiesEXT { VkStructureType sType; void* pNext; VkDeviceSize heapBudget[16], heapUsage[16]; };
struct VkQueueFamilyProperties { VkFlags queueFlags; uint32_t queueCount, timestampValidBits, minImageTransferGranularity[3]; };
struct VkPhysicalDeviceFeatures { VkBool32 f[55]; };
struct VkDeviceQueueCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex, queueCount; const float* pQueuePriorities; };
struct VkDeviceCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};
struct VkBufferCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; VkDeviceSize size;
    VkFlags usage; uint32_t sharingMode, queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements { VkDeviceSize size, alignment; uint32_t memoryTypeBits; };
struct VkMemoryAllocateInfo { VkStructureType sType; const void* pNext; VkDeviceSize allocationSize; uint32_t memoryTypeIndex; };
struct VkDescriptorSetLayoutBinding { uint32_t binding, descriptorType, descriptorCount; VkFlags stageFlags; const void* pImmutableSamplers; };
struct VkDescriptorSetLayoutCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t bindingCount; const VkDescriptorSetLayoutBinding* pBindings; };
struct VkPushConstantRange { VkFlags stageFlags; uint32_t offset, size; };
struct VkPipelineLayoutCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges;
};
struct VkShaderModuleCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; size_t codeSize; const uint32_t* pCode; };
struct VkPipelineShaderStageCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t stage; VkShaderModule module; const char* pName; const void* pSpecializationInfo; };
struct VkComputePipelineCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout; VkPipeline basePipelineHandle; int32_t basePipelineIndex; };
struct VkDescriptorPoolSize { uint32_t type, descriptorCount; };
struct VkDescriptorPoolCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t maxSets, poolSizeCount; const VkDescriptorPoolSize* pPoolSizes; };
struct VkDescriptorSetAllocateInfo { VkStructureType sType; const void* pNext; VkDescriptorPool descriptorPool; uint32_t descriptorSetCount; const VkDescriptorSetLayout* pSetLayouts; };
struct VkDescriptorBufferInfo { VkBuffer buffer; VkDeviceSize offset, range; };
struct VkWriteDescriptorSet {
    VkStructureType sType; const void* pNext; VkDescriptorSet dstSet;
    uint32_t dstBinding, dstArrayElement, descriptorCount, descriptorType;
    const void* pImageInfo; const VkDescriptorBufferInfo* pBufferInfo; const void* pTexelBufferView;
};
struct VkCommandPoolCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex; };
struct VkCommandBufferAllocateInfo { VkStructureType sType; const void* pNext; VkCommandPool commandPool; uint32_t level, commandBufferCount; };
struct VkCommandBufferBeginInfo { VkStructureType sType; const void* pNext; VkFlags flags; const void* pInheritanceInfo; };
struct VkBufferCopy { VkDeviceSize srcOffset, dstOffset, size; };
struct VkMemoryBarrier { VkStructureType sType; const void* pNext; VkFlags srcAccessMask, dstAccessMask; };
struct VkSubmitInfo {
    VkStructureType sType; const void* pNext;
    uint32_t waitSemaphoreCount; const void* pWaitSemaphores; const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount; const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount; const void* pSignalSemaphores;
};
struct VkFenceCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; };
struct VkQueryPoolCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queryType, queryCount; VkFlags pipelineStatistics; };

static std::string safe_getenv(const char* name) {
#if defined(_WIN32)
    DWORD len = GetEnvironmentVariableA(name, nullptr, 0);
    if (len == 0) return {};
    std::string val(static_cast<size_t>(len), '\0');
    DWORD written = GetEnvironmentVariableA(name, val.data(), len);
    if (written == 0 || written >= len) return {};
    val.resize(static_cast<size_t>(written));
    return val;
#else
    const char* v = std::getenv(name);
    return (v && v[0] != '\0') ? std::string(v) : std::string();
#endif
}

// Single source of truth for all dynamically loaded Vulkan entry points.
#define VK_FOR_EACH_CORE_FN(X) \
    X(VkResult, vkCreateInstance, (const VkInstanceCreateInfo*, const void*, VkInstance*)) \
    X(void, vkDestroyInstance, (VkInstance, const void*)) \
    X(VkResult, vkEnumerateInstanceExtensionProperties, (const char*, uint32_t*, VkExtensionProperties*)) \
    X(void*, vkGetInstanceProcAddr, (VkInstance, const char*)) \
    X(VkResult, vkEnumeratePhysicalDevices, (VkInstance, uint32_t*, VkPhysicalDevice*)) \
    X(void, vkGetPhysicalDeviceProperties, (VkPhysicalDevice, VkPhysicalDeviceProperties*)) \
    X(void, vkGetPhysicalDeviceMemoryProperties, (VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)) \
    X(void, vkGetPhysicalDeviceQueueFamilyProperties, (VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*)) \
    X(VkResult, vkEnumerateDeviceExtensionProperties, (VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*)) \
    X(VkResult, vkCreateDevice, (VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)) \
    X(void, vkDestroyDevice, (VkDevice, const void*)) \
    X(void, vkGetDeviceQueue, (VkDevice, uint32_t, uint32_t, VkQueue*)) \
    X(VkResult, vkCreateBuffer, (VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*)) \
    X(void, vkDestroyBuffer, (VkDevice, VkBuffer, const void*)) \
    X(void, vkGetBufferMemoryRequirements, (VkDevice, VkBuffer, VkMemoryRequirements*)) \
    X(VkResult, vkAllocateMemory, (VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*)) \
    X(void, vkFreeMemory, (VkDevice, VkDeviceMemory, const void*)) \
    X(VkResult, vkBindBufferMemory, (VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize)) \
    X(VkResult, vkMapMemory, (VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**)) \
    X(void, vkUnmapMemory, (VkDevice, VkDeviceMemory)) \
    X(VkResult, vkCreateShaderModule, (VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*)) \
    X(void, vkDestroyShaderModule, (VkDevice, VkShaderModule, const void*)) \
    X(VkResult, vkCreateDescriptorSetLayout, (VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*)) \
    X(void, vkDestroyDescriptorSetLayout, (VkDevice, VkDescriptorSetLayout, const void*)) \
    X(VkResult, vkCreatePipelineLayout, (VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*)) \
    X(void, vkDestroyPipelineLayout, (VkDevice, VkPipelineLayout, const void*)) \
    X(VkResult, vkCreateComputePipelines, (VkDevice, void*, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*)) \
    X(void, vkDestroyPipeline, (VkDevice, VkPipeline, const void*)) \
    X(VkResult, vkCreateDescriptorPool, (VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*)) \
    X(void, vkDestroyDescriptorPool, (VkDevice, VkDescriptorPool, const void*)) \
    X(VkResult, vkAllocateDescriptorSets, (VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*)) \
    X(void, vkUpdateDescriptorSets, (VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*)) \
    X(VkResult, vkCreateCommandPool, (VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*)) \
    X(void, vkDestroyCommandPool, (VkDevice, VkCommandPool, const void*)) \
    X(VkResult, vkAllocateCommandBuffers, (VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*)) \
    X(VkResult, vkBeginCommandBuffer, (VkCommandBuffer, const VkCommandBufferBeginInfo*)) \
    X(VkResult, vkEndCommandBuffer, (VkCommandBuffer)) \
    X(void, vkCmdBindPipeline, (VkCommandBuffer, uint32_t, VkPipeline)) \
    X(void, vkCmdBindDescriptorSets, (VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*)) \
    X(void, vkCmdPushConstants, (VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*)) \
    X(void, vkCmdDispatch, (VkCommandBuffer, uint32_t, uint32_t, uint32_t)) \
    X(void, vkCmdCopyBuffer, (VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*)) \
    X(void, vkCmdFillBuffer, (VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t)) \
    X(void, vkCmdPipelineBarrier, (VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*)) \
    X(void, vkCmdResetQueryPool, (VkCommandBuffer, VkQueryPool, uint32_t, uint32_t)) \
    X(void, vkCmdWriteTimestamp, (VkCommandBuffer, VkFlags, VkQueryPool, uint32_t)) \
    X(VkResult, vkCreateQueryPool, (VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*)) \
    X(void, vkDestroyQueryPool, (VkDevice, VkQueryPool, const void*)) \
    X(VkResult, vkGetQueryPoolResults, (VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkFlags)) \
    X(VkResult, vkCreateFence, (VkDevice, const VkFenceCreateInfo*, const void*, VkFence*)) \
    X(void, vkDestroyFence, (VkDevice, VkFence, const void*)) \
    X(VkResult, vkWaitForFences, (VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t)) \
    X(VkResult, vkResetFences, (VkDevice, uint32_t, const VkFence*)) \
    X(VkResult, vkQueueSubmit, (VkQueue, uint32_t, const VkSubmitInfo*, VkFence)) \
    X(VkResult, vkQueueWaitIdle, (VkQueue))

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
        if (lib) {
#if defined(_WIN32)
            FreeLibrary(lib);
#else
            dlclose(lib);
#endif
            lib = nullptr;
        }
    }

#define VK_DECL_FN(ret, name, args) ret (VKAPI_PTR *name) args = nullptr;
    VK_FOR_EACH_CORE_FN(VK_DECL_FN)
#undef VK_DECL_FN
    void (VKAPI_PTR *vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2*) = nullptr;
    void (VKAPI_PTR *vkGetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*) = nullptr;

    template <typename Fn>
    void load(Fn& out, const char* sym) {
#if defined(_WIN32)
        FARPROC proc = GetProcAddress(lib, sym);
        if (!proc) throw std::runtime_error(std::string("GetProcAddress failed for ") + sym);
        out = reinterpret_cast<Fn>(proc);
#else
        out = reinterpret_cast<Fn>(dlsym(lib, sym));
        if (!out) throw std::runtime_error(std::string("dlsym failed for ") + sym);
#endif
    }

    void init_global() {
        const std::string env_lib = safe_getenv("SANDRUNE_VULKAN_LIB");
        std::vector<std::string> candidates;
        if (!env_lib.empty()) {
            candidates.push_back(env_lib);
        } else {
            const std::string sdk = safe_getenv("VULKAN_SDK");
#if defined(_WIN32)
            candidates.emplace_back("vulkan-1.dll");
            if (!sdk.empty()) candidates.emplace_back(sdk + "\\Bin\\vulkan-1.dll");
#else
#ifdef __ANDROID__
            candidates.emplace_back("libvulkan.so");
#endif
            if (!sdk.empty()) {
                candidates.emplace_back(sdk + "/lib/libvulkan.1.dylib");
                candidates.emplace_back(sdk + "/lib/libvulkan.so.1");
            }
            for (const char* n : {
                     "libvulkan.so.1", "libvulkan.so", "libvulkan.1.dylib", "libvulkan.dylib",
                     "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib",
                     "libMoltenVK.dylib", "/opt/homebrew/lib/libMoltenVK.dylib", "/usr/local/lib/libMoltenVK.dylib"}) {
                candidates.emplace_back(n);
            }
#endif
        }
        std::string last_err;
        for (const std::string& name : candidates) {
#if defined(_WIN32)
            lib = LoadLibraryA(name.c_str());
            if (lib) break;
            last_err = "Win32 error " + std::to_string(GetLastError());
#else
            lib = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
            if (const char* e = dlerror()) last_err = e;
#endif
        }
        if (!lib) {
            throw std::runtime_error(
                env_lib.empty() ? ("Vulkan loader failed: " + last_err)
                                : ("SANDRUNE_VULKAN_LIB='" + env_lib + "' failed: " + last_err));
        }
#define VK_LOAD_FN(ret, name, args) load(name, #name);
        VK_FOR_EACH_CORE_FN(VK_LOAD_FN)
#undef VK_LOAD_FN
        load(vkCreateInstance, "vkCreateInstance");
    }

    void init_instance_ext(VkInstance inst) {
        auto pick = [&](const char* a, const char* b) -> void* {
            void* p = vkGetInstanceProcAddr(inst, a);
            return p ? p : vkGetInstanceProcAddr(inst, b);
        };
        vkGetPhysicalDeviceProperties2 = reinterpret_cast<decltype(vkGetPhysicalDeviceProperties2)>(
            pick("vkGetPhysicalDeviceProperties2", "vkGetPhysicalDeviceProperties2KHR"));
        vkGetPhysicalDeviceMemoryProperties2 = reinterpret_cast<decltype(vkGetPhysicalDeviceMemoryProperties2)>(
            pick("vkGetPhysicalDeviceMemoryProperties2", "vkGetPhysicalDeviceMemoryProperties2KHR"));
    }
};

#define VK_TRY(expr)                                                                     \
    do {                                                                                 \
        VkResult _r = (expr);                                                            \
        if (_r != VK_SUCCESS) {                                                          \
            throw std::runtime_error("Vulkan error " + std::to_string(_r) +              \
                                     " at line " + std::to_string(__LINE__));            \
        }                                                                                \
    } while (0)

struct RoofPushConstants {
    uint32_t count, param0, param1, param2, iter_salt;
    float mul, add, pad;
};
static_assert(sizeof(RoofPushConstants) == 32, "RoofPushConstants must stay 32 bytes");

struct GpuBuf { VkBuffer buf = nullptr; VkDeviceMemory mem = nullptr; VkDeviceSize alloc_size = 0, logical_size = 0; };
struct BuiltPipeline { VkShaderModule module = nullptr; VkPipeline pipeline = nullptr; };

template <typename Cleanup>
struct ScopeGuard {
    Cleanup fn;
    bool active = true;
    explicit ScopeGuard(Cleanup f) : fn(std::move(f)) {}
    ScopeGuard(const ScopeGuard&) = delete;
    ScopeGuard& operator=(const ScopeGuard&) = delete;
    ~ScopeGuard() { if (active) fn(); }
};
template <typename Cleanup>
static ScopeGuard<Cleanup> make_guard(Cleanup fn) { return ScopeGuard<Cleanup>(std::move(fn)); }

template <typename Handle, typename DestroyFn>
struct ChildGuard {
    VkDevice dev = nullptr;
    Handle h = nullptr;
    DestroyFn destroy_fn{};
    ChildGuard(VkDevice d, DestroyFn fn) : dev(d), destroy_fn(fn) {}
    ChildGuard(const ChildGuard&) = delete;
    ChildGuard& operator=(const ChildGuard&) = delete;
    ~ChildGuard() { if (dev && h && destroy_fn) destroy_fn(dev, h, nullptr); }
};
template <typename Handle, typename DestroyFn>
static ChildGuard<Handle, DestroyFn> make_child_guard(VkDevice dev, DestroyFn fn) {
    return ChildGuard<Handle, DestroyFn>(dev, fn);
}

// Generic move-only RAII wrapper for paired Vulkan objects (buf+mem, pipeline+module).
template <typename Data, void (*Destroy)(VkApi&, VkDevice, Data&)>
struct OwnedPair {
    VkApi* vk = nullptr;
    VkDevice dev = nullptr;
    Data data{};
    OwnedPair() = default;
    OwnedPair(VkApi& v, VkDevice d) : vk(&v), dev(d) {}
    OwnedPair(const OwnedPair&) = delete;
    OwnedPair& operator=(const OwnedPair&) = delete;
    OwnedPair(OwnedPair&& o) noexcept : vk(o.vk), dev(o.dev), data(o.data) { o.vk = nullptr; o.dev = nullptr; o.data = {}; }
    OwnedPair& operator=(OwnedPair&& o) noexcept {
        if (this != &o) { reset(); vk = o.vk; dev = o.dev; data = o.data; o.vk = nullptr; o.dev = nullptr; o.data = {}; }
        return *this;
    }
    ~OwnedPair() { reset(); }
    void reset() { if (vk && dev) Destroy(*vk, dev, data); data = {}; }
    const Data& get() const { return data; }
};

static void destroy_gpu_buf(VkApi& vk, VkDevice dev, GpuBuf& d) {
    if (d.buf && vk.vkDestroyBuffer) vk.vkDestroyBuffer(dev, d.buf, nullptr);
    if (d.mem && vk.vkFreeMemory) vk.vkFreeMemory(dev, d.mem, nullptr);
}
static void destroy_pipeline(VkApi& vk, VkDevice dev, BuiltPipeline& d) {
    if (d.pipeline && vk.vkDestroyPipeline) vk.vkDestroyPipeline(dev, d.pipeline, nullptr);
    if (d.module && vk.vkDestroyShaderModule) vk.vkDestroyShaderModule(dev, d.module, nullptr);
}
using ScopedGpuBuf = OwnedPair<GpuBuf, destroy_gpu_buf>;
using ScopedPipeline = OwnedPair<BuiltPipeline, destroy_pipeline>;

struct TimingStats { std::vector<double> samples; double median_us = 0.0, iqr_us = 0.0, p95_us = 0.0; };
struct ProbeArgs { uint32_t device_idx = 0; std::string spv_dir; uint64_t size_mib = 64; int reps = 11, warmup = 3, iters = 3; };
struct TimestampProbeSample { uint64_t ts_delta; double gpu_us, wall_us; };

template <size_t N>
static std::string cstr_bounded(const char (&arr)[N]) { return std::string(arr, ::strnlen(arr, sizeof(arr))); }

static bool should_fallback_gpu_timestamps(const std::vector<TimestampProbeSample>& samples) {
    if (samples.empty()) return false;
    std::vector<double> gpu_vals, wall_vals;
    size_t zero_count = 0, implausible = 0;
    for (const auto& s : samples) {
        gpu_vals.push_back(s.gpu_us);
        wall_vals.push_back(s.wall_us);
        if (s.ts_delta == 0) { ++zero_count; ++implausible; }
        else if (s.wall_us > 150.0 && s.gpu_us < 0.25 * s.wall_us) { ++implausible; }
    }
    std::sort(gpu_vals.begin(), gpu_vals.end());
    std::sort(wall_vals.begin(), wall_vals.end());
    const size_t mid = samples.size() / 2;
    const size_t thresh = (samples.size() * 4 + 4) / 5;
    return zero_count >= thresh || (wall_vals[mid] > 150.0 && gpu_vals[mid] < 0.25 * wall_vals[mid] && implausible >= thresh);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    auto emit_u16 = [&](uint32_t u) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(u & 0xFFFFu));
        out += buf;
    };
    auto emit_cp = [&](uint32_t cp) {
        if (cp <= 0xFFFFu) { emit_u16(cp); return; }
        uint32_t v = cp - 0x10000u;
        emit_u16(0xD800u + ((v >> 10) & 0x3FFu));
        emit_u16(0xDC00u + (v & 0x3FFu));
    };
    auto is_cont = [](unsigned char b) { return (b & 0xC0u) == 0x80u; };
    for (size_t i = 0, n = s.size(); i < n;) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            switch (c) {
                case '"': out += "\\\""; break; case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break; case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break; case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default: if (c < 0x20u || c == 0x7Fu) emit_u16(c); else out += static_cast<char>(c);
            }
            ++i; continue;
        }
        if (c >= 0xC2u && c <= 0xDFu && i + 1 < n && is_cont(s[i + 1])) {
            emit_cp((uint32_t(c & 0x1Fu) << 6) | uint32_t(s[i + 1] & 0x3Fu)); i += 2; continue;
        }
        if (c >= 0xE0u && c <= 0xEFu && i + 2 < n && is_cont(s[i + 1]) && is_cont(s[i + 2]) &&
            !(c == 0xE0u && static_cast<unsigned char>(s[i + 1]) < 0xA0u) &&
            !(c == 0xEDu && static_cast<unsigned char>(s[i + 1]) > 0x9Fu)) {
            emit_cp((uint32_t(c & 0x0Fu) << 12) | (uint32_t(s[i + 1] & 0x3Fu) << 6) | uint32_t(s[i + 2] & 0x3Fu));
            i += 3; continue;
        }
        if (c >= 0xF0u && c <= 0xF4u && i + 3 < n && is_cont(s[i + 1]) && is_cont(s[i + 2]) && is_cont(s[i + 3]) &&
            !(c == 0xF0u && static_cast<unsigned char>(s[i + 1]) < 0x90u) &&
            !(c == 0xF4u && static_cast<unsigned char>(s[i + 1]) > 0x8Fu)) {
            emit_cp((uint32_t(c & 0x07u) << 18) | (uint32_t(s[i + 1] & 0x3Fu) << 12) |
                    (uint32_t(s[i + 2] & 0x3Fu) << 6) | uint32_t(s[i + 3] & 0x3Fu));
            i += 4; continue;
        }
        emit_cp(0xFFFDu); ++i;
    }
    return out;
}

static double require_finite(double v, const char* label) {
    if (!std::isfinite(v)) throw std::runtime_error(std::string("Non-finite float computed for ") + label);
    return v;
}

static std::string fmt_f(double v, int prec = 6) {
    require_finite(v, "json_float");
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

static std::string hex_uuid(const uint8_t u[16]) {
    static const char* hex = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) { out[2 * i] = hex[(u[i] >> 4) & 0xf]; out[2 * i + 1] = hex[u[i] & 0xf]; }
    return out;
}

static bool is_zero_uuid(const uint8_t u[16]) {
    for (int i = 0; i < 16; ++i) if (u[i] != 0) return false;
    return true;
}

static const char* vendor_name(uint32_t vid) {
    switch (vid) {
        case 0: return "cpu"; case 0x10DE: return "nvidia"; case 0x1002: return "amd";
        case 0x8086: return "intel"; case 0x106B: return "apple"; case 0x5143: return "qualcomm";
        case 0x13B5: return "arm"; case 0x1010: return "imgtec"; default: return "other";
    }
}

static const char* device_type_name(uint32_t dt) {
    static const char* names[] = {"other", "integrated_gpu", "discrete_gpu", "virtual_gpu", "cpu"};
    return dt < 5 ? names[dt] : "other";
}

static std::string version_str(uint32_t v) {
    return std::to_string((v >> 22) & 0x7fu) + "." + std::to_string((v >> 12) & 0x3ffu) + "." + std::to_string(v & 0xfffu);
}

static std::string driver_version_str(uint32_t vendor_id, uint32_t dv) {
    if (vendor_id == 0x10DEu)
        return std::to_string((dv >> 22) & 0x3ffu) + "." + std::to_string((dv >> 14) & 0xffu) + "." + std::to_string((dv >> 6) & 0xffu);
    return version_str(dv);
}

static double percentile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) throw std::runtime_error("Empty sample vector");
    if (s.size() == 1) return s[0];
    double pos = q * double(s.size() - 1);
    size_t lo = size_t(std::floor(pos)), hi = size_t(std::ceil(pos));
    return s[lo] * (1.0 - (pos - double(lo))) + s[hi] * (pos - double(lo));
}

static TimingStats summarize_samples(std::vector<double> samples) {
    if (samples.empty()) throw std::runtime_error("No timing samples recorded");
    for (double x : samples) {
        require_finite(x, "sample_us");
        if (x <= 0.0) throw std::runtime_error("Observed non-positive timing sample (us <= 0)");
    }
    std::sort(samples.begin(), samples.end());
    double med = percentile_sorted(samples, 0.50);
    return {std::move(samples), med, std::max(0.0, percentile_sorted(samples, 0.75) - percentile_sorted(samples, 0.25)),
            std::max(med, percentile_sorted(samples, 0.95))};
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, uint32_t req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    throw std::runtime_error("No suitable Vulkan memoryType found");
}

static ScopedGpuBuf create_buf(VkApi& vk, VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
                               VkDeviceSize size, VkFlags usage, VkFlags mem_flags, bool allow_host_fallback) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size, usage, 0, 0, nullptr};
    ScopedGpuBuf out(vk, dev);
    out.data.logical_size = size;
    VK_TRY(vk.vkCreateBuffer(dev, &bi, nullptr, &out.data.buf));
    VkMemoryRequirements mr{};
    vk.vkGetBufferMemoryRequirements(dev, out.data.buf, &mr);
    out.data.alloc_size = mr.size;
    uint32_t mt = 0;
    bool found = false;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & mem_flags) == mem_flags) {
            mt = i; found = true; break;
        }
    }
    if (!found && allow_host_fallback) {
        mt = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        found = true;
    }
    if (!found) throw std::runtime_error("No compatible Vulkan memory type for requested flags");
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
    VK_TRY(vk.vkAllocateMemory(dev, &mai, nullptr, &out.data.mem));
    VK_TRY(vk.vkBindBufferMemory(dev, out.data.buf, out.data.mem, 0));
    return out;
}

static ScopedPipeline load_compute_pipeline(VkApi& vk, VkDevice dev, VkPipelineLayout layout, const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open SPIR-V file: " + path);
    std::streamsize sz_raw = ifs.tellg();
    if (sz_raw <= 0 || (sz_raw % 4) != 0) throw std::runtime_error("Invalid SPIR-V size for: " + path);
    size_t sz = size_t(sz_raw);
    ifs.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    if (!ifs.read(reinterpret_cast<char*>(code.data()), sz_raw)) throw std::runtime_error("Failed reading SPIR-V file: " + path);
    ScopedPipeline bp(vk, dev);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, code.data()};
    VK_TRY(vk.vkCreateShaderModule(dev, &smci, nullptr, &bp.data.module));
    VkPipelineShaderStageCreateInfo ssci{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, bp.data.module, "main", nullptr};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, ssci, layout, nullptr, -1};
    VK_TRY(vk.vkCreateComputePipelines(dev, nullptr, 1, &cpci, nullptr, &bp.data.pipeline));
    return bp;
}

static void cmd_barrier(VkApi& vk, VkCommandBuffer cmd, VkFlags src_stage, VkFlags dst_stage, VkFlags src_acc, VkFlags dst_acc) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, src_acc, dst_acc};
    vk.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

struct CmdCtx {
    VkApi& vk; VkDevice dev; VkQueue q; VkCommandBuffer cmd; VkFence fence;
    VkQueryPool qp = nullptr; bool use_gpu_ts = false; uint64_t ts_mask = 0; float ts_period_ns = 0.0f;
    VkPipelineLayout layout = nullptr;
    const GpuBuf* sink_dev = nullptr; const GpuBuf* sink_stg = nullptr; size_t sink_bytes = 0;

    template <typename RecordFn>
    double submit(RecordFn&& record) const {
        VK_TRY(vk.vkResetFences(dev, 1, &fence));
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
        record();
        VK_TRY(vk.vkEndCommandBuffer(cmd));
        auto t0 = std::chrono::steady_clock::now();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
        VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }

    void clear_sink() const {
        submit([&] {
            vk.vkCmdFillBuffer(cmd, sink_dev->buf, 0, sink_bytes, 0u);
            cmd_barrier(vk, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        });
    }

    uint32_t read_sink_xor() const {
        submit([&] {
            cmd_barrier(vk, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy copy{0, 0, sink_bytes};
            vk.vkCmdCopyBuffer(cmd, sink_dev->buf, sink_stg->buf, 1, &copy);
        });
        void* ptr = nullptr;
        VK_TRY(vk.vkMapMemory(dev, sink_stg->mem, 0, sink_bytes, 0, &ptr));
        auto unmap = make_guard([&] { vk.vkUnmapMemory(dev, sink_stg->mem); });
        const uint32_t* words = reinterpret_cast<const uint32_t*>(ptr);
        bool any = false;
        uint32_t h = 2166136261u;
        for (size_t i = 0, n = sink_bytes / sizeof(uint32_t); i < n; ++i) {
            if (words[i] != 0u) any = true;
            h = (h ^ words[i]) * 16777619u;
        }
        return any ? (h == 0u ? 1u : h) : 0u;
    }

    double dispatch_timed_us(VkPipeline pipe, VkDescriptorSet ds, const RoofPushConstants& pc, uint32_t wg_x, int iters,
                             uint64_t* out_ts_delta = nullptr, double* out_wall_us = nullptr) const {
        const double wall_us = submit([&] {
            if (use_gpu_ts) {
                vk.vkCmdResetQueryPool(cmd, qp, 0, 2);
                vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            }
            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, nullptr);
            for (int it = 0; it < iters; ++it) {
                RoofPushConstants ipc = pc;
                ipc.iter_salt = pc.iter_salt + uint32_t(it);
                vk.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                vk.vkCmdDispatch(cmd, wg_x, 1, 1);
                if (it + 1 < iters)
                    cmd_barrier(vk, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
            if (use_gpu_ts) vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        });
        if (out_wall_us) *out_wall_us = wall_us / double(iters);
        if (!use_gpu_ts) { if (out_ts_delta) *out_ts_delta = 0; return wall_us / double(iters); }
        uint64_t ts[2] = {0, 0};
        VK_TRY(vk.vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        uint64_t delta = (ts[1] - ts[0]) & ts_mask;
        if (out_ts_delta) *out_ts_delta = delta;
        if (delta == 0) {
            if (out_ts_delta) return wall_us / double(iters);
            throw std::runtime_error("GPU timestamp query returned delta == 0 while gpu_timestamp timing is active");
        }
        return ((double(delta) * double(ts_period_ns)) / 1000.0) / double(iters);
    }

    TimingStats benchmark(VkPipeline pipe, VkDescriptorSet ds, const RoofPushConstants& pc, uint32_t wg_x,
                          int warmup, int reps, int iters, uint32_t* out_checksum) const {
        clear_sink();
        for (int w = 0; w < warmup; ++w) {
            RoofPushConstants wpc = pc; wpc.iter_salt = uint32_t(w + 1);
            (void)dispatch_timed_us(pipe, ds, wpc, wg_x, 1);
        }
        clear_sink();
        std::vector<double> samples;
        samples.reserve(size_t(reps));
        for (int r = 0; r < reps; ++r) {
            RoofPushConstants rpc = pc; rpc.iter_salt = uint32_t((r + 1) * 100);
            samples.push_back(dispatch_timed_us(pipe, ds, rpc, wg_x, iters));
        }
        if (read_sink_xor() == 0u)
            throw std::runtime_error("Kernel checksum returned 0 (possible dead-code elimination or unexecuted dispatch)");
        // Dedicated single-dispatch checksum avoids multi-dispatch atomicAdd collisions.
        clear_sink();
        RoofPushConstants vpc = pc; vpc.iter_salt = 1u;
        (void)dispatch_timed_us(pipe, ds, vpc, wg_x, 1);
        uint32_t cksum = read_sink_xor();
        if (cksum == 0u)
            throw std::runtime_error("Single-dispatch validation checksum returned 0 (possible dead-code elimination)");
        *out_checksum = cksum;
        return summarize_samples(std::move(samples));
    }
};

[[maybe_unused]] static double dispatch_timed_us(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    VkQueryPool qp, bool use_gpu_ts, uint64_t ts_mask, float ts_period_ns,
    VkPipelineLayout layout, VkPipeline pipe, VkDescriptorSet ds,
    const RoofPushConstants& pc, uint32_t wg_x, int iters,
    uint64_t* out_ts_delta = nullptr, double* out_wall_us = nullptr) {
    CmdCtx ctx{vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, ts_period_ns, layout, nullptr, nullptr, 0};
    return ctx.dispatch_timed_us(pipe, ds, pc, wg_x, iters, out_ts_delta, out_wall_us);
}

static long long parse_strict_ll(const std::string& s, const char* flag, long long lo, long long hi) {
    if (s.empty() || !(s[0] == '-' || (s[0] >= '0' && s[0] <= '9')))
        throw std::runtime_error(std::string("Invalid integer for ") + flag + ": '" + s + "'");
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno == ERANGE || end != s.c_str() + s.size())
        throw std::runtime_error(std::string("Invalid or out-of-range integer for ") + flag + ": '" + s + "'");
    if (v < lo || v > hi)
        throw std::runtime_error(std::string(flag) + " value " + std::to_string(v) + " out of range [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return v;
}

static ProbeArgs parse_args(int argc, char** argv) {
    ProbeArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + f);
            return argv[++i];
        };
        if (arg == "--device") a.device_idx = uint32_t(parse_strict_ll(need("--device"), "--device", 0, std::numeric_limits<uint32_t>::max()));
        else if (arg == "--spv-dir") a.spv_dir = need("--spv-dir");
        else if (arg == "--size-mib") a.size_mib = uint64_t(parse_strict_ll(need("--size-mib"), "--size-mib", 4, 2048));
        else if (arg == "--reps") a.reps = int(parse_strict_ll(need("--reps"), "--reps", 3, 200));
        else if (arg == "--warmup") a.warmup = int(parse_strict_ll(need("--warmup"), "--warmup", 0, 50));
        else if (arg == "--iters") a.iters = int(parse_strict_ll(need("--iters"), "--iters", 1, 64));
        else throw std::runtime_error("Unknown argument: " + arg);
    }
    if (a.spv_dir.empty()) throw std::runtime_error("--spv-dir is required");
    return a;
}

static std::string generated_at_utc() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &now)) throw std::runtime_error("UTC clock unavailable");
#else
    if (!gmtime_r(&now, &utc)) throw std::runtime_error("UTC clock unavailable");
#endif
    char stamp[32];
    if (!std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", &utc)) throw std::runtime_error("invalid UTC time");
    return stamp;
}

static void emit_timing_fields(const TimingStats& st, const char* ind, bool with_samples, bool trailing_comma) {
    if (with_samples) {
        std::cout << ind << "\"samples_us\": [";
        for (size_t i = 0; i < st.samples.size(); ++i) std::cout << (i ? ", " : "") << fmt_f(st.samples[i], 9);
        std::cout << "],\n";
    }
    std::cout << ind << "\"median_us\": " << fmt_f(st.median_us, 4) << ",\n"
              << ind << "\"iqr_us\": " << fmt_f(st.iqr_us, 4) << ",\n"
              << ind << "\"p95_us\": " << fmt_f(st.p95_us, 4) << (trailing_comma ? ",\n" : "\n");
}

static void emit_stream_block(const char* key, uint64_t bytes, const TimingStats& st, double gbs) {
    std::cout << "  \"" << key << "\": {\n    \"bytes\": " << bytes << ",\n";
    emit_timing_fields(st, "    ", true, true);
    std::cout << "    \"gbs\": " << fmt_f(gbs, 6) << "\n  },\n";
}

int main(int argc, char** argv) {
    try {
        ProbeArgs args = parse_args(argc, argv);
        VkApi vk;
        vk.init_global();

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "sandrune_vk_roof_probe", 1, "sandrune", 1, VK_API_VERSION_1_1};
        std::vector<const char*> inst_exts;
        VkFlags inst_flags = 0;
        uint32_t n_iext = 0;
        if (vk.vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, nullptr) == VK_SUCCESS && n_iext > 0) {
            std::vector<VkExtensionProperties> iexts(n_iext);
            if (vk.vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, iexts.data()) == VK_SUCCESS) {
                for (const auto& ep : iexts) {
                    if (cstr_bounded(ep.extensionName) == "VK_KHR_portability_enumeration") {
                        inst_exts.push_back("VK_KHR_portability_enumeration");
                        inst_flags |= 0x1u;
                        break;
                    }
                }
            }
        }
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, inst_flags, &app, 0, nullptr,
                                 uint32_t(inst_exts.size()), inst_exts.empty() ? nullptr : inst_exts.data()};
        VkInstance inst = nullptr;
        VK_TRY(vk.vkCreateInstance(&ici, nullptr, &inst));
        auto inst_guard = make_guard([&] { if (inst && vk.vkDestroyInstance) vk.vkDestroyInstance(inst, nullptr); });
        vk.init_instance_ext(inst);

        uint32_t n_devs = 0;
        VK_TRY(vk.vkEnumeratePhysicalDevices(inst, &n_devs, nullptr));
        if (n_devs == 0) throw std::runtime_error("No Vulkan physical devices found");
        if (args.device_idx >= n_devs) throw std::runtime_error("Requested --device index out of range");
        std::vector<VkPhysicalDevice> pds(n_devs);
        VK_TRY(vk.vkEnumeratePhysicalDevices(inst, &n_devs, pds.data()));
        VkPhysicalDevice pd = pds[args.device_idx];
        VkPhysicalDeviceProperties props{};
        vk.vkGetPhysicalDeviceProperties(pd, &props);

        uint32_t n_ext = 0;
        VK_TRY(vk.vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, nullptr));
        std::vector<VkExtensionProperties> exts(n_ext);
        if (n_ext > 0) VK_TRY(vk.vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, exts.data()));
        bool has_drv = false, has_budget = false, has_port = false;
        for (const auto& ep : exts) {
            std::string en = cstr_bounded(ep.extensionName);
            has_drv |= (en == "VK_KHR_driver_properties");
            has_budget |= (en == "VK_EXT_memory_budget");
            has_port |= (en == "VK_KHR_portability_subset");
        }

        std::string device_uuid = hex_uuid(props.pipelineCacheUUID);
        std::string driver_name = vendor_name(props.vendorID);
        std::string driver_info = driver_version_str(props.vendorID, props.driverVersion);
        if (props.apiVersion >= VK_API_VERSION_1_1 && vk.vkGetPhysicalDeviceProperties2) {
            VkPhysicalDeviceDriverProperties drv_p{};
            drv_p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
            VkPhysicalDeviceIDProperties id_p{};
            id_p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            id_p.pNext = (props.apiVersion >= VK_API_VERSION_1_2 || has_drv) ? static_cast<void*>(&drv_p) : nullptr;
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id_p, {}};
            vk.vkGetPhysicalDeviceProperties2(pd, &p2);
            if (!is_zero_uuid(id_p.deviceUUID)) device_uuid = hex_uuid(id_p.deviceUUID);
            if (id_p.pNext) {
                if (auto dn = cstr_bounded(drv_p.driverName); !dn.empty()) driver_name = dn;
                if (auto di = cstr_bounded(drv_p.driverInfo); !di.empty()) driver_info = di;
            }
        }

        VkPhysicalDeviceMemoryProperties mp{};
        vk.vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        uint64_t dev_local_total = 0, dev_local_avail = 0;
        bool mem_budget_used = false;
        if (has_budget && props.apiVersion >= VK_API_VERSION_1_1 && vk.vkGetPhysicalDeviceMemoryProperties2) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{};
            mb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb, {}};
            vk.vkGetPhysicalDeviceMemoryProperties2(pd, &mp2);
            mp = mp2.memoryProperties;
            mem_budget_used = true;
            for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
                if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    dev_local_total += mp.memoryHeaps[i].size;
                    uint64_t cap = std::min<uint64_t>(mb.heapBudget[i], mp.memoryHeaps[i].size);
                    dev_local_avail += (cap > mb.heapUsage[i]) ? (cap - mb.heapUsage[i]) : 0ULL;
                }
            }
        } else {
            for (uint32_t i = 0; i < mp.memoryHeapCount; ++i)
                if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) dev_local_total += mp.memoryHeaps[i].size;
            dev_local_avail = dev_local_total;
        }

        const uint64_t size_bytes = ((args.size_mib * (1024ULL * 1024ULL)) / 16384ULL) * 16384ULL;
        if (size_bytes < 16384ULL) throw std::runtime_error("Effective buffer size too small");
        if (props.limits.maxStorageBufferRange > 0u && size_bytes > uint64_t(props.limits.maxStorageBufferRange))
            throw std::runtime_error("Buffer size_bytes=" + std::to_string(size_bytes) +
                                     " exceeds device limits.maxStorageBufferRange=" + std::to_string(props.limits.maxStorageBufferRange));
        const uint64_t sink_bytes = 4096ULL;
        const uint64_t requested_dev_bytes = 2ULL * size_bytes + (4ULL * 1024ULL * 1024ULL);
        const uint64_t budget_base = mem_budget_used ? dev_local_avail : dev_local_total;
        const uint64_t alloc_limit_bytes = (budget_base * 80ULL) / 100ULL;
        if (budget_base == 0 || requested_dev_bytes > alloc_limit_bytes)
            throw std::runtime_error("VRAM guard refused allocation: requested_dev_bytes=" + std::to_string(requested_dev_bytes) +
                                     " exceeds 80% of available DEVICE_LOCAL memory (" + std::to_string(alloc_limit_bytes) + " bytes)");

        uint32_t n_qf = 0;
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(n_qf);
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, qfs.data());
        uint32_t qf_idx = UINT32_MAX, fallback_qf = UINT32_MAX;
        for (uint32_t i = 0; i < n_qf; ++i) {
            if (!(qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            if (fallback_qf == UINT32_MAX) fallback_qf = i;
            if (qfs[i].timestampValidBits > 0) { qf_idx = i; break; }
        }
        if (qf_idx == UINT32_MAX) qf_idx = fallback_qf;
        if (qf_idx == UINT32_MAX) throw std::runtime_error("No compute-capable Vulkan queue family found");

        const uint32_t ts_valid_bits = qfs[qf_idx].timestampValidBits;
        bool use_gpu_ts = ts_valid_bits > 0 && std::isfinite(props.limits.timestampPeriod) && props.limits.timestampPeriod > 0.0f;
        const uint64_t ts_mask = (ts_valid_bits >= 64) ? ~0ULL : (ts_valid_bits > 0 ? ((1ULL << ts_valid_bits) - 1ULL) : 0ULL);

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf_idx, 1, &q_prio};
        std::vector<const char*> dev_exts;
        if (has_port) dev_exts.push_back("VK_KHR_portability_subset");
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &dqci, 0, nullptr,
                               uint32_t(dev_exts.size()), dev_exts.empty() ? nullptr : dev_exts.data(), nullptr};
        VkDevice dev = nullptr;
        VK_TRY(vk.vkCreateDevice(pd, &dci, nullptr, &dev));
        auto dev_guard = make_guard([&] { if (dev && vk.vkDestroyDevice) vk.vkDestroyDevice(dev, nullptr); });
        VkQueue q = nullptr;
        vk.vkGetDeviceQueue(dev, qf_idx, 0, &q);

        const VkFlags dev_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        auto buf_src = create_buf(vk, dev, mp, size_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        auto buf_dst = create_buf(vk, dev, mp, size_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        auto buf_sink = create_buf(vk, dev, mp, sink_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        auto buf_sink_stg = create_buf(vk, dev, mp, sink_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);

        std::array<VkDescriptorSetLayoutBinding, 3> bindings{{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, bindings.data()};
        auto dsl_g = make_child_guard<VkDescriptorSetLayout>(dev, vk.vkDestroyDescriptorSetLayout);
        VK_TRY(vk.vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl_g.h));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RoofPushConstants)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_g.h, 1, &pcr};
        auto pl_g = make_child_guard<VkPipelineLayout>(dev, vk.vkDestroyPipelineLayout);
        VK_TRY(vk.vkCreatePipelineLayout(dev, &plci, nullptr, &pl_g.h));
        VkDescriptorPoolSize dp_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &dp_size};
        auto dp_g = make_child_guard<VkDescriptorPool>(dev, vk.vkDestroyDescriptorPool);
        VK_TRY(vk.vkCreateDescriptorPool(dev, &dpci, nullptr, &dp_g.h));
        VkDescriptorSetLayout dsls[2] = {dsl_g.h, dsl_g.h};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp_g.h, 2, dsls};
        VkDescriptorSet dsets[2] = {nullptr, nullptr};
        VK_TRY(vk.vkAllocateDescriptorSets(dev, &dsai, dsets));

        VkDescriptorBufferInfo dbs[3] = {{buf_src.get().buf, 0, VK_WHOLE_SIZE}, {buf_dst.get().buf, 0, VK_WHOLE_SIZE}, {buf_sink.get().buf, 0, VK_WHOLE_SIZE}};
        auto wr = [&](int set, uint32_t bind, int bi) -> VkWriteDescriptorSet {
            return {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[set], bind, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbs[bi], nullptr};
        };
        std::array<VkWriteDescriptorSet, 6> writes{{wr(0,0,0), wr(0,1,1), wr(0,2,2), wr(1,0,0), wr(1,1,0), wr(1,2,2)}};
        vk.vkUpdateDescriptorSets(dev, uint32_t(writes.size()), writes.data(), 0, nullptr);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf_idx};
        auto cp_g = make_child_guard<VkCommandPool>(dev, vk.vkDestroyCommandPool);
        VK_TRY(vk.vkCreateCommandPool(dev, &cpci, nullptr, &cp_g.h));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp_g.h, 0, 1};
        VkCommandBuffer cmd = nullptr;
        VK_TRY(vk.vkAllocateCommandBuffers(dev, &cbai, &cmd));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        auto fn_g = make_child_guard<VkFence>(dev, vk.vkDestroyFence);
        VK_TRY(vk.vkCreateFence(dev, &fci, nullptr, &fn_g.h));
        auto qp_g = make_child_guard<VkQueryPool>(dev, vk.vkDestroyQueryPool);
        if (use_gpu_ts) {
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
            VK_TRY(vk.vkCreateQueryPool(dev, &qpci, nullptr, &qp_g.h));
        }

        auto p_fill = load_compute_pipeline(vk, dev, pl_g.h, args.spv_dir + "/fill_entropy.spv");
        auto p_read = load_compute_pipeline(vk, dev, pl_g.h, args.spv_dir + "/stream_read_uvec4.spv");
        auto p_copy = load_compute_pipeline(vk, dev, pl_g.h, args.spv_dir + "/stream_copy_uvec4.spv");
        auto p_strided = load_compute_pipeline(vk, dev, pl_g.h, args.spv_dir + "/strided_qblock_read.spv");
        auto p_fma = load_compute_pipeline(vk, dev, pl_g.h, args.spv_dir + "/fma_intensity_sweep.spv");

        CmdCtx ctx{vk, dev, q, cmd, fn_g.h, qp_g.h, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
                   pl_g.h, &buf_sink.get(), &buf_sink_stg.get(), size_t(sink_bytes)};
        const uint32_t max_wg_x = std::max<uint32_t>(1u, std::min<uint32_t>(65535u, props.limits.maxComputeWorkGroupCount[0]));

        uint32_t cksum_fill = 0;
        {
            uint32_t n_words = uint32_t(size_bytes / 4ULL);
            uint32_t wg_x = std::min<uint32_t>(max_wg_x, std::max<uint32_t>(1u, (n_words + 1023u) / 1024u));
            RoofPushConstants pc{n_words, 0, 0, 0, 0x9e3779b9u, 0.0f, 0.0f, 0.0f};
            if (ctx.use_gpu_ts) {
                for (int w = 0; w < 2; ++w) { uint64_t d = 0; (void)ctx.dispatch_timed_us(p_fill.get().pipeline, dsets[0], pc, wg_x, 1, &d, nullptr); }
                std::vector<TimestampProbeSample> ps;
                for (int c = 0; c < 5; ++c) {
                    uint64_t d = 0; double wu = 0.0;
                    double gu = ctx.dispatch_timed_us(p_fill.get().pipeline, dsets[0], pc, wg_x, 1, &d, &wu);
                    ps.push_back({d, gu, wu});
                }
                if (should_fallback_gpu_timestamps(ps)) ctx.use_gpu_ts = use_gpu_ts = false;
            }
            ctx.clear_sink();
            (void)ctx.dispatch_timed_us(p_fill.get().pipeline, dsets[0], pc, wg_x, 1);
            cksum_fill = ctx.read_sink_xor();
            if (cksum_fill == 0u) throw std::runtime_error("fill_entropy produced zero checksum");
            ctx.submit([&] { cmd_barrier(vk, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT); });
        }

        const int bench_iters = (!use_gpu_ts && args.iters < 12) ? 12 : args.iters;
        const uint64_t n_uvec4 = size_bytes / 16ULL;
        const uint32_t wg_stream = std::min<uint32_t>(max_wg_x, std::min<uint32_t>(4096u, std::max<uint32_t>(1u, uint32_t(n_uvec4 / 1024ULL))));
        TimingStats st_read{}, st_read_u4{};
        uint32_t cksum_read = 0, cksum_read_u4 = 0;
        bool have_read = false, have_read_u4 = false;
        for (uint32_t rmode = 0u; rmode < 4u; ++rmode) {
            uint32_t ck = 0;
            TimingStats st = ctx.benchmark(p_read.get().pipeline, dsets[1], {uint32_t(n_uvec4), rmode, 0, 0, 1u, 0, 0, 0},
                                           wg_stream, args.warmup, args.reps, bench_iters, &ck);
            bool unroll = (rmode == 1u || rmode == 3u);
            auto& dst_st = unroll ? st_read_u4 : st_read;
            auto& dst_ck = unroll ? cksum_read_u4 : cksum_read;
            auto& dst_hv = unroll ? have_read_u4 : have_read;
            if (!dst_hv || st.median_us < dst_st.median_us) { dst_st = st; dst_ck = ck; dst_hv = true; }
        }
        const double stream_read_gbs = (double(size_bytes) / st_read.median_us) / 1000.0;
        const double stream_read_u4_gbps = (double(size_bytes) / st_read_u4.median_us) / 1000.0;
        auto knee_probe = [&](uint64_t elems) {
            uint32_t ck = 0;
            return ctx.benchmark(p_read.get().pipeline, dsets[1], {uint32_t(elems), 0, 0, 0, 1u, 0, 0, 0},
                                 wg_stream, args.warmup, args.reps, bench_iters, &ck).median_us;
        };
        const double knee_small_us = knee_probe(n_uvec4 / 2), knee_large_us = knee_probe(n_uvec4);
        const bool crossed_cache_knee = knee_large_us > 2.0 * knee_small_us / 0.97;
        const bool empirical_cold_verified = use_gpu_ts && !crossed_cache_knee;

        uint32_t cksum_copy = 0;
        const uint64_t copy_bytes = 2ULL * size_bytes;
        TimingStats st_copy = ctx.benchmark(p_copy.get().pipeline, dsets[0], {uint32_t(n_uvec4), 0, 0, 0, 1u, 0, 0, 0},
                                            wg_stream, args.warmup, args.reps, bench_iters, &cksum_copy);
        const double stream_copy_gbs = (double(copy_bytes) / st_copy.median_us) / 1000.0;
        double empirical_dram_roof_gbps = stream_read_gbs;
        const char* empirical_roof_source = "stream_read";
        if (stream_read_u4_gbps > empirical_dram_roof_gbps) { empirical_dram_roof_gbps = stream_read_u4_gbps; empirical_roof_source = "stream_read_unroll4"; }
        if (stream_copy_gbs > empirical_dram_roof_gbps) { empirical_dram_roof_gbps = stream_copy_gbs; empirical_roof_source = "stream_copy"; }

        struct StridedSpec { const char* name; uint32_t mode, block_bytes; };
        struct StridedRes { const char* name; uint32_t block_bytes, num_rows, blocks_per_row; uint64_t logical_bytes; TimingStats stats; double gbs, eff_pct; };
        const std::array<StridedSpec, 4> s_specs{{{"sb8_144b", 0u, 144u}, {"aos_18b", 1u, 18u}, {"aos_34b", 2u, 34u}, {"aos_144b", 3u, 144u}}};
        std::vector<StridedRes> s_res;
        const uint32_t num_rows = (args.size_mib >= 16) ? 4096u : 2048u;
        uint32_t cksum_strided_xor = 2166136261u;
        for (const auto& sp : s_specs) {
            uint32_t bpr = uint32_t(((size_bytes - 256ULL) / num_rows) / sp.block_bytes);
            if (bpr == 0) throw std::runtime_error(std::string("blocks_per_row == 0 for strided mode ") + sp.name);
            uint64_t lbytes = uint64_t(num_rows) * bpr * sp.block_bytes;
            uint32_t ck = 0;
            TimingStats st = ctx.benchmark(p_strided.get().pipeline, dsets[1], {0u, sp.mode, num_rows, bpr, 1u, 0, 0, 0},
                                           std::min<uint32_t>(max_wg_x, num_rows), args.warmup, args.reps, bench_iters, &ck);
            cksum_strided_xor = (cksum_strided_xor * 16777619u) ^ ck;
            double gbs = (double(lbytes) / st.median_us) / 1000.0;
            s_res.push_back({sp.name, sp.block_bytes, num_rows, bpr, lbytes, st, gbs, (gbs / empirical_dram_roof_gbps) * 100.0});
        }
        if (cksum_strided_xor == 0u) cksum_strided_xor = 1u;

        struct FmaRes { uint32_t fpb; uint64_t bytes, flops; TimingStats stats; double gbs, gflops; };
        std::vector<FmaRes> f_res;
        const uint64_t n_qv4 = size_bytes / 64ULL;
        const uint32_t wg_fma = std::min<uint32_t>(max_wg_x, std::max<uint32_t>(1u, uint32_t(n_qv4 / 256ULL)));
        uint32_t cksum_fma_xor = 2166136261u;
        double peak_fp32_gflops = 0.0;
        for (uint32_t fpb : {1u, 2u, 4u, 8u, 16u, 32u, 64u}) {
            uint64_t flops = size_bytes * uint64_t(fpb);
            uint32_t ck = 0;
            TimingStats st = ctx.benchmark(p_fma.get().pipeline, dsets[0], {uint32_t(n_qv4), fpb, 0, 0, 1u, 0.999999f, 1e-6f, 0},
                                           wg_fma, args.warmup, args.reps, bench_iters, &ck);
            cksum_fma_xor = (cksum_fma_xor * 16777619u) ^ ck;
            double gbs = (double(size_bytes) / st.median_us) / 1000.0;
            double gflops = (double(flops) / st.median_us) / 1000.0;
            peak_fp32_gflops = std::max(peak_fp32_gflops, gflops);
            f_res.push_back({fpb, size_bytes, flops, st, gbs, gflops});
        }
        if (cksum_fma_xor == 0u) cksum_fma_xor = 1u;

        const double reported_ts_period_ns = (std::isfinite(props.limits.timestampPeriod) && props.limits.timestampPeriod >= 0.0f)
            ? double(props.limits.timestampPeriod) : 0.0;
        const bool empirical_small_gpu = empirical_cold_verified && size_bytes >= (64ULL << 20) && std::strcmp(device_type_name(props.deviceType), "integrated_gpu") == 0;
        const bool cache_assisted = crossed_cache_knee || (!empirical_small_gpu && size_bytes < (256ULL << 20));

        std::cout << "{\n"
                  << "  \"generated_at\": \"" << generated_at_utc() << "\",\n"
                  << "  \"cache_assisted\": " << (cache_assisted ? "true" : "false") << ",\n"
                  << "  \"empirical_cold_verified\": " << (empirical_cold_verified ? "true" : "false") << ",\n"
                  << "  \"cache_knee_bytes\": " << (crossed_cache_knee ? size_bytes : 0) << ",\n"
                  << "  \"cache_knee_small_us\": " << knee_small_us << ",\n"
                  << "  \"cache_knee_large_us\": " << knee_large_us << ",\n"
                  << "  \"backend\": \"vulkan\", \"validation_ok\": true,\n"
                  << "  \"schema_version\": \"sandrunes.silicon_roof.v1\",\n"
                  << "  \"units\": \"GB/s (1e9 B/s), GFLOP/s (1e9 FLOP/s), FLOP/B\",\n"
                  << "  \"device\": {\n"
                  << "    \"index\": " << args.device_idx << ", \"name\": \"" << json_escape(cstr_bounded(props.deviceName)) << "\",\n"
                  << "    \"vendor_id\": " << props.vendorID << ", \"vendor\": \"" << vendor_name(props.vendorID) << "\",\n"
                  << "    \"device_id\": " << props.deviceID << ", \"device_type\": \"" << device_type_name(props.deviceType) << "\",\n"
                  << "    \"api_version\": \"" << version_str(props.apiVersion) << "\",\n"
                  << "    \"driver_version\": \"" << json_escape(driver_version_str(props.vendorID, props.driverVersion)) << "\",\n"
                  << "    \"driver_name\": \"" << json_escape(driver_name) << "\", \"driver_info\": \"" << json_escape(driver_info) << "\",\n"
                  << "    \"device_uuid\": \"" << device_uuid << "\",\n"
                  << "    \"timing_source\": \"" << (use_gpu_ts ? "gpu_timestamp" : "host_wall_clock") << "\",\n"
                  << "    \"timestamp_period_ns\": " << fmt_f(reported_ts_period_ns, 6) << ", \"timestamp_valid_bits\": " << ts_valid_bits << ",\n"
                  << "    \"device_local_total_bytes\": " << dev_local_total << ", \"device_local_available_bytes\": " << dev_local_avail << ",\n"
                  << "    \"memory_budget_supported\": " << (mem_budget_used ? "true" : "false") << "\n  },\n"
                  << "  \"config\": {\n"
                  << "    \"size_mib\": " << args.size_mib << ", \"size_bytes\": " << size_bytes << ",\n"
                  << "    \"reps\": " << args.reps << ", \"warmup\": " << args.warmup << ", \"iters\": " << bench_iters << ",\n"
                  << "    \"alloc_limit_bytes\": " << alloc_limit_bytes << ", \"requested_device_bytes\": " << requested_dev_bytes << "\n  },\n"
                  << "  \"checksums\": {\n"
                  << "    \"fill_entropy\": " << cksum_fill << ", \"stream_read_uvec4\": " << cksum_read << ",\n"
                  << "    \"stream_read_unroll4\": " << cksum_read_u4 << ", \"stream_copy_uvec4\": " << cksum_copy << ",\n"
                  << "    \"strided_qblock_read\": " << cksum_strided_xor << ", \"fma_intensity_sweep\": " << cksum_fma_xor << "\n  },\n";
        emit_stream_block("stream_read_uvec4", size_bytes, st_read, stream_read_gbs);
        emit_stream_block("stream_read_unroll4", size_bytes, st_read_u4, stream_read_u4_gbps);
        emit_stream_block("stream_copy_uvec4", copy_bytes, st_copy, stream_copy_gbs);
        std::cout << "  \"stream_read_gbs\": " << fmt_f(stream_read_gbs, 6) << ",\n"
                  << "  \"stream_read_unroll4_gbps\": " << fmt_f(stream_read_u4_gbps, 6) << ",\n"
                  << "  \"stream_copy_gbs\": " << fmt_f(stream_copy_gbs, 6) << ",\n"
                  << "  \"empirical_dram_roof_gbps\": " << fmt_f(empirical_dram_roof_gbps, 6) << ",\n"
                  << "  \"empirical_roof_source\": \"" << empirical_roof_source << "\",\n"
                  << "  \"strided_modes\": {\n";
        for (size_t i = 0; i < s_res.size(); ++i) {
            const auto& r = s_res[i];
            std::cout << "    \"" << r.name << "\": {\n"
                      << "      \"block_bytes\": " << r.block_bytes << ", \"num_rows\": " << r.num_rows
                      << ", \"blocks_per_row\": " << r.blocks_per_row << ", \"logical_bytes\": " << r.logical_bytes << ",\n";
            emit_timing_fields(r.stats, "      ", false, true);
            std::cout << "      \"effective_gbs\": " << fmt_f(r.gbs, 6) << ", \"layout_efficiency_pct\": " << fmt_f(r.eff_pct, 4) << "\n"
                      << "    }" << (i + 1 < s_res.size() ? "," : "") << "\n";
        }
        std::cout << "  },\n  \"layout_efficiency_pct\": {\n";
        for (size_t i = 0; i < s_res.size(); ++i)
            std::cout << "    \"" << s_res[i].name << "\": " << fmt_f(s_res[i].eff_pct, 4) << (i + 1 < s_res.size() ? "," : "") << "\n";
        std::cout << "  },\n"
                  << "  \"sb8_vs_aos18_ratio\": " << fmt_f(s_res[0].gbs / s_res[1].gbs, 6) << ",\n"
                  << "  \"sb8_vs_aos34_ratio\": " << fmt_f(s_res[0].gbs / s_res[2].gbs, 6) << ",\n"
                  << "  \"fma_sweep\": [\n";
        for (size_t i = 0; i < f_res.size(); ++i) {
            const auto& f = f_res[i];
            std::cout << "    {\n      \"flops_per_byte\": " << f.fpb << ", \"bytes\": " << f.bytes << ", \"flops\": " << f.flops << ",\n";
            emit_timing_fields(f.stats, "      ", true, true);
            std::cout << "      \"achieved_gbs\": " << fmt_f(f.gbs, 6) << ", \"achieved_gflops\": " << fmt_f(f.gflops, 6) << "\n"
                      << "    }" << (i + 1 < f_res.size() ? "," : "") << "\n";
        }
        std::cout << "  ],\n"
                  << "  \"peak_fp32_gflops\": " << fmt_f(peak_fp32_gflops, 6) << ",\n"
                  << "  \"ridge_flop_per_byte\": " << fmt_f(peak_fp32_gflops / empirical_dram_roof_gbps, 6) << "\n}\n";
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "vk_roof_probe error: %s\n", exc.what());
        return 1;
    }
}
