// Standalone zero-header Vulkan 1.1+ true-silicon memory roof & compute-intensity probe.
// Dynamically loads Vulkan at runtime via dlopen() (POSIX) or LoadLibraryA() (Windows)
// and enforces strict VRAM budget guards.

#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
#include <vector>

// =============================================================================
// Minimal Vulkan 1.1/1.2/1.3 C ABI (64-bit LP64/LLP64, zero external headers)
// =============================================================================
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
constexpr uint32_t VK_API_VERSION_1_1 = (0u << 29) | (1u << 22) | (1u << 12) | 0u;
constexpr uint32_t VK_API_VERSION_1_2 = (0u << 29) | (1u << 22) | (2u << 12) | 0u;

constexpr VkStructureType VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
constexpr VkStructureType VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
constexpr VkStructureType VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
constexpr VkStructureType VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
constexpr VkStructureType VK_STRUCTURE_TYPE_SUBMIT_INFO = 4;
constexpr VkStructureType VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5;
constexpr VkStructureType VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8;
constexpr VkStructureType VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO = 11;
constexpr VkStructureType VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12;
constexpr VkStructureType VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
constexpr VkStructureType VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
constexpr VkStructureType VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35;
constexpr VkStructureType VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39;
constexpr VkStructureType VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
constexpr VkStructureType VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
constexpr VkStructureType VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 = 1000059006;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES = 1000071004;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES = 1000196000;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT = 1000237000;

constexpr uint32_t VK_QUEUE_GRAPHICS_BIT = 0x00000001u;
constexpr uint32_t VK_QUEUE_COMPUTE_BIT = 0x00000002u;
constexpr uint32_t VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x00000001u;
constexpr uint32_t VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001u;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002u;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001u;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002u;
constexpr uint32_t VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020u;
constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020u;
constexpr uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1u;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7u;
constexpr uint32_t VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002u;
constexpr uint32_t VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001u;
constexpr uint32_t VK_QUERY_TYPE_TIMESTAMP = 2u;
constexpr uint32_t VK_QUERY_RESULT_64_BIT = 0x00000001u;
constexpr uint32_t VK_QUERY_RESULT_WAIT_BIT = 0x00000002u;
constexpr VkFlags VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT = 0x00000001u;
constexpr VkFlags VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000u;
constexpr VkFlags VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800u;
constexpr VkFlags VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT = 0x00002000u;
constexpr VkFlags VK_ACCESS_SHADER_READ_BIT = 0x00000020u;
constexpr VkFlags VK_ACCESS_SHADER_WRITE_BIT = 0x00000040u;
constexpr VkFlags VK_ACCESS_TRANSFER_READ_BIT = 0x00000800u;
constexpr VkFlags VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000u;

struct VkExtensionProperties {
    char extensionName[256];
    uint32_t specVersion;
};

struct VkApplicationInfo {
    VkStructureType sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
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
    uint32_t maxComputeSharedMemorySize;
    uint32_t maxComputeWorkGroupCount[3];
    uint32_t maxComputeWorkGroupInvocations;
    uint32_t maxComputeWorkGroupSize[3];
    uint32_t subPixelPrecisionBits, subTexelPrecisionBits, mipmapPrecisionBits, maxDrawIndexedIndexValue, maxDrawIndirectCount;
    float maxSamplerLodBias, maxSamplerAnisotropy;
    uint32_t maxViewports, maxViewportDimensions[2];
    float viewportBoundsRange[2];
    uint32_t viewportSubPixelBits;
    size_t minMemoryMapAlignment;
    VkDeviceSize minTexelBufferOffsetAlignment, minUniformBufferOffsetAlignment, minStorageBufferOffsetAlignment;
    int32_t minTexelOffset;
    uint32_t maxTexelOffset;
    int32_t minTexelGatherOffset;
    uint32_t maxTexelGatherOffset;
    float minInterpolationOffset, maxInterpolationOffset;
    uint32_t subPixelInterpolationOffsetBits;
    uint32_t maxFramebufferWidth, maxFramebufferHeight, maxFramebufferLayers;
    VkSampleCountFlags framebufferColorSampleCounts, framebufferDepthSampleCounts, framebufferStencilSampleCounts, framebufferNoAttachmentsSampleCounts;
    uint32_t maxColorAttachments;
    VkSampleCountFlags sampledImageColorSampleCounts, sampledImageIntegerSampleCounts, sampledImageDepthSampleCounts, sampledImageStencilSampleCounts, storageImageSampleCounts;
    uint32_t maxSampleMaskWords;
    VkBool32 timestampComputeAndGraphics;
    float timestampPeriod;
    uint32_t maxClipDistances, maxCullDistances, maxCombinedClipAndCullDistances, discreteQueuePriorities;
    float pointSizeRange[2], lineWidthRange[2], pointSizeGranularity, lineWidthGranularity;
    VkBool32 strictLines, standardSampleLocations;
    VkDeviceSize optimalBufferCopyOffsetAlignment, optimalBufferCopyRowPitchAlignment, nonCoherentAtomSize;
};

struct VkPhysicalDeviceSparseProperties {
    VkBool32 residencyStandard2DBlockShape, residencyStandard2DMultisampleBlockShape, residencyStandard3DBlockShape, residencyAlignedMipSize, residencyNonResidentStrict;
};

struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    VkPhysicalDeviceLimits limits;
    VkPhysicalDeviceSparseProperties sparseProperties;
};

struct VkPhysicalDeviceProperties2 {
    VkStructureType sType;
    void* pNext;
    VkPhysicalDeviceProperties properties;
};

struct VkPhysicalDeviceIDProperties {
    VkStructureType sType;
    void* pNext;
    uint8_t deviceUUID[16];
    uint8_t driverUUID[16];
    uint8_t deviceLUID[8];
    uint32_t deviceNodeMask;
    VkBool32 deviceLUIDValid;
};

struct VkConformanceVersion {
    uint8_t major;
    uint8_t minor;
    uint8_t subminor;
    uint8_t patch;
};

struct VkPhysicalDeviceDriverProperties {
    VkStructureType sType;
    void* pNext;
    uint32_t driverID;
    char driverName[256];
    char driverInfo[256];
    VkConformanceVersion conformanceVersion;
};

struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};

struct VkPhysicalDeviceMemoryProperties2 {
    VkStructureType sType;
    void* pNext;
    VkPhysicalDeviceMemoryProperties memoryProperties;
};

struct VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    VkStructureType sType;
    void* pNext;
    VkDeviceSize heapBudget[16];
    VkDeviceSize heapUsage[16];
};

struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
};

struct VkPhysicalDeviceFeatures { VkBool32 f[55]; };

struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};

struct VkBufferCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};

struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
};

struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    VkFlags stageFlags;
    uint32_t offset;
    uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange* pPushConstantRanges;
};

struct VkShaderModuleCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
};

struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
};

struct VkDescriptorPoolSize { uint32_t type; uint32_t descriptorCount; };
struct VkDescriptorPoolCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    VkStructureType sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkWriteDescriptorSet {
    VkStructureType sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};

struct VkCommandPoolCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex; };
struct VkCommandBufferAllocateInfo { VkStructureType sType; const void* pNext; VkCommandPool commandPool; uint32_t level; uint32_t commandBufferCount; };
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
struct VkQueryPoolCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queryType; uint32_t queryCount; VkFlags pipelineStatistics; };

static std::string safe_getenv(const char* name) {
#if defined(_WIN32)
    DWORD len = GetEnvironmentVariableA(name, nullptr, 0);
    if (len == 0) {
        return {};
    }
    std::string val(static_cast<size_t>(len), '\0');
    DWORD written = GetEnvironmentVariableA(name, val.data(), len);
    if (written == 0 || written >= len) {
        return {};
    }
    val.resize(static_cast<size_t>(written));
    return val;
#else
    const char* v = std::getenv(name);
    return (v && v[0] != '\0') ? std::string(v) : std::string();
#endif
}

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
    VkResult (VKAPI_PTR *vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;
    void (VKAPI_PTR *vkDestroyInstance)(VkInstance, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkEnumerateInstanceExtensionProperties)(const char*, uint32_t*, VkExtensionProperties*) = nullptr;
    void* (VKAPI_PTR *vkGetInstanceProcAddr)(VkInstance, const char*) = nullptr;
    VkResult (VKAPI_PTR *vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*) = nullptr;
    void (VKAPI_PTR *vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*) = nullptr;
    void (VKAPI_PTR *vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*) = nullptr;
    void (VKAPI_PTR *vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*) = nullptr;
    VkResult (VKAPI_PTR *vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*) = nullptr;
    void (VKAPI_PTR *vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2*) = nullptr;
    void (VKAPI_PTR *vkGetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*) = nullptr;
    VkResult (VKAPI_PTR *vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*) = nullptr;
    void (VKAPI_PTR *vkDestroyDevice)(VkDevice, const void*) = nullptr;
    void (VKAPI_PTR *vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
    VkResult (VKAPI_PTR *vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
    void (VKAPI_PTR *vkDestroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
    void (VKAPI_PTR *vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
    VkResult (VKAPI_PTR *vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
    void (VKAPI_PTR *vkFreeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = nullptr;
    VkResult (VKAPI_PTR *vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**) = nullptr;
    void (VKAPI_PTR *vkUnmapMemory)(VkDevice, VkDeviceMemory) = nullptr;
    VkResult (VKAPI_PTR *vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*) = nullptr;
    void (VKAPI_PTR *vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*) = nullptr;
    void (VKAPI_PTR *vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*) = nullptr;
    void (VKAPI_PTR *vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkCreateComputePipelines)(VkDevice, void*, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*) = nullptr;
    void (VKAPI_PTR *vkDestroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*) = nullptr;
    void (VKAPI_PTR *vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*) = nullptr;
    void (VKAPI_PTR *vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*) = nullptr;
    void (VKAPI_PTR *vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) = nullptr;
    VkResult (VKAPI_PTR *vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*) = nullptr;
    VkResult (VKAPI_PTR *vkEndCommandBuffer)(VkCommandBuffer) = nullptr;
    void (VKAPI_PTR *vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline) = nullptr;
    void (VKAPI_PTR *vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
    void (VKAPI_PTR *vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*) = nullptr;
    void (VKAPI_PTR *vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
    void (VKAPI_PTR *vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*) = nullptr;
    void (VKAPI_PTR *vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t) = nullptr;
    void (VKAPI_PTR *vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*) = nullptr;
    void (VKAPI_PTR *vkCmdResetQueryPool)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) = nullptr;
    void (VKAPI_PTR *vkCmdWriteTimestamp)(VkCommandBuffer, VkFlags, VkQueryPool, uint32_t) = nullptr;
    VkResult (VKAPI_PTR *vkCreateQueryPool)(VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*) = nullptr;
    void (VKAPI_PTR *vkDestroyQueryPool)(VkDevice, VkQueryPool, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkGetQueryPoolResults)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkFlags) = nullptr;
    VkResult (VKAPI_PTR *vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*) = nullptr;
    void (VKAPI_PTR *vkDestroyFence)(VkDevice, VkFence, const void*) = nullptr;
    VkResult (VKAPI_PTR *vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) = nullptr;
    VkResult (VKAPI_PTR *vkResetFences)(VkDevice, uint32_t, const VkFence*) = nullptr;
    VkResult (VKAPI_PTR *vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) = nullptr;
    VkResult (VKAPI_PTR *vkQueueWaitIdle)(VkQueue) = nullptr;

    template <typename Fn>
    void load(Fn& out, const char* sym) {
#if defined(_WIN32)
        FARPROC proc = GetProcAddress(lib, sym);
        if (!proc) {
            throw std::runtime_error(std::string("GetProcAddress failed for ") + sym);
        }
        out = reinterpret_cast<Fn>(proc);
#else
        out = reinterpret_cast<Fn>(dlsym(lib, sym));
        if (!out) {
            throw std::runtime_error(std::string("dlsym failed for ") + sym);
        }
#endif
    }

    void init_global() {
        const std::string env_lib = safe_getenv("SANDRUNE_VULKAN_LIB");
#if defined(_WIN32)
        if (!env_lib.empty()) {
            lib = LoadLibraryA(env_lib.c_str());
            if (!lib) {
                const DWORD err = GetLastError();
                throw std::runtime_error(
                    std::string("LoadLibraryA SANDRUNE_VULKAN_LIB='") + env_lib +
                    "' failed (Win32 error " + std::to_string(err) + ")");
            }
        } else {
            std::vector<std::string> candidates;
            candidates.emplace_back("vulkan-1.dll");
            const std::string sdk = safe_getenv("VULKAN_SDK");
            if (!sdk.empty()) {
                candidates.emplace_back(sdk + "\\Bin\\vulkan-1.dll");
            }
            DWORD last_err = 0;
            for (const std::string& name : candidates) {
                lib = LoadLibraryA(name.c_str());
                if (lib) {
                    break;
                }
                last_err = GetLastError();
            }
            if (!lib) {
                throw std::runtime_error(
                    std::string("LoadLibraryA Vulkan loader failed (Win32 error ") + std::to_string(last_err) + ")");
            }
        }
#else
        if (!env_lib.empty()) {
            lib = dlopen(env_lib.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!lib) {
                const char* err = dlerror();
                throw std::runtime_error(
                    std::string("dlopen SANDRUNE_VULKAN_LIB='") + env_lib + "' failed: " + (err ? err : "unknown"));
            }
        } else {
            std::vector<std::string> candidates;
#ifdef __ANDROID__
            // Android NDK exposes the Vulkan loader as libvulkan.so with no .1 soname.
            candidates.emplace_back("libvulkan.so");
#endif
            const std::string sdk = safe_getenv("VULKAN_SDK");
            if (!sdk.empty()) {
                candidates.emplace_back(sdk + "/lib/libvulkan.1.dylib");
                candidates.emplace_back(sdk + "/lib/libvulkan.so.1");
            }
            for (const char* name : {
                     "libvulkan.so.1",
                     "libvulkan.so",
                     "libvulkan.1.dylib",
                     "libvulkan.dylib",
                     "/opt/homebrew/lib/libvulkan.1.dylib",
                     "/usr/local/lib/libvulkan.1.dylib",
                     "libMoltenVK.dylib",
                     "/opt/homebrew/lib/libMoltenVK.dylib",
                     "/usr/local/lib/libMoltenVK.dylib",
                 }) {
                candidates.emplace_back(name);
            }
            std::string last_err;
            for (const std::string& name : candidates) {
                lib = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (lib) {
                    break;
                }
                const char* err = dlerror();
                if (err) {
                    last_err = err;
                }
            }
            if (!lib) {
                throw std::runtime_error(std::string("dlopen Vulkan loader failed: ") + last_err);
            }
        }
#endif
        load(vkCreateInstance, "vkCreateInstance");
        load(vkDestroyInstance, "vkDestroyInstance");
        load(vkEnumerateInstanceExtensionProperties, "vkEnumerateInstanceExtensionProperties");
        load(vkGetInstanceProcAddr, "vkGetInstanceProcAddr");
        load(vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices");
        load(vkGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties");
        load(vkGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties");
        load(vkGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties");
        load(vkEnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties");
        load(vkCreateDevice, "vkCreateDevice");
        load(vkDestroyDevice, "vkDestroyDevice");
        load(vkGetDeviceQueue, "vkGetDeviceQueue");
        load(vkCreateBuffer, "vkCreateBuffer");
        load(vkDestroyBuffer, "vkDestroyBuffer");
        load(vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
        load(vkAllocateMemory, "vkAllocateMemory");
        load(vkFreeMemory, "vkFreeMemory");
        load(vkBindBufferMemory, "vkBindBufferMemory");
        load(vkMapMemory, "vkMapMemory");
        load(vkUnmapMemory, "vkUnmapMemory");
        load(vkCreateShaderModule, "vkCreateShaderModule");
        load(vkDestroyShaderModule, "vkDestroyShaderModule");
        load(vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
        load(vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
        load(vkCreatePipelineLayout, "vkCreatePipelineLayout");
        load(vkDestroyPipelineLayout, "vkDestroyPipelineLayout");
        load(vkCreateComputePipelines, "vkCreateComputePipelines");
        load(vkDestroyPipeline, "vkDestroyPipeline");
        load(vkCreateDescriptorPool, "vkCreateDescriptorPool");
        load(vkDestroyDescriptorPool, "vkDestroyDescriptorPool");
        load(vkAllocateDescriptorSets, "vkAllocateDescriptorSets");
        load(vkUpdateDescriptorSets, "vkUpdateDescriptorSets");
        load(vkCreateCommandPool, "vkCreateCommandPool");
        load(vkDestroyCommandPool, "vkDestroyCommandPool");
        load(vkAllocateCommandBuffers, "vkAllocateCommandBuffers");
        load(vkBeginCommandBuffer, "vkBeginCommandBuffer");
        load(vkEndCommandBuffer, "vkEndCommandBuffer");
        load(vkCmdBindPipeline, "vkCmdBindPipeline");
        load(vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets");
        load(vkCmdPushConstants, "vkCmdPushConstants");
        load(vkCmdDispatch, "vkCmdDispatch");
        load(vkCmdCopyBuffer, "vkCmdCopyBuffer");
        load(vkCmdFillBuffer, "vkCmdFillBuffer");
        load(vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
        load(vkCmdResetQueryPool, "vkCmdResetQueryPool");
        load(vkCmdWriteTimestamp, "vkCmdWriteTimestamp");
        load(vkCreateQueryPool, "vkCreateQueryPool");
        load(vkDestroyQueryPool, "vkDestroyQueryPool");
        load(vkGetQueryPoolResults, "vkGetQueryPoolResults");
        load(vkCreateFence, "vkCreateFence");
        load(vkDestroyFence, "vkDestroyFence");
        load(vkWaitForFences, "vkWaitForFences");
        load(vkResetFences, "vkResetFences");
        load(vkQueueSubmit, "vkQueueSubmit");
        load(vkQueueWaitIdle, "vkQueueWaitIdle");
    }

    void init_instance_ext(VkInstance inst) {
        vkGetPhysicalDeviceProperties2 = reinterpret_cast<decltype(vkGetPhysicalDeviceProperties2)>(
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
        if (!vkGetPhysicalDeviceProperties2) {
            vkGetPhysicalDeviceProperties2 = reinterpret_cast<decltype(vkGetPhysicalDeviceProperties2)>(
                vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2KHR"));
        }
        vkGetPhysicalDeviceMemoryProperties2 = reinterpret_cast<decltype(vkGetPhysicalDeviceMemoryProperties2)>(
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceMemoryProperties2"));
        if (!vkGetPhysicalDeviceMemoryProperties2) {
            vkGetPhysicalDeviceMemoryProperties2 = reinterpret_cast<decltype(vkGetPhysicalDeviceMemoryProperties2)>(
                vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceMemoryProperties2KHR"));
        }
    }
};

#define VK_TRY(expr)                                                                         \
    do {                                                                                     \
        VkResult _r = (expr);                                                                \
        if (_r != VK_SUCCESS) {                                                              \
            throw std::runtime_error(std::string("Vulkan error ") + std::to_string(_r) +     \
                                     " at line " + std::to_string(__LINE__));                \
        }                                                                                    \
    } while (0)

struct RoofPushConstants {
    uint32_t count;
    uint32_t param0;
    uint32_t param1;
    uint32_t param2;
    uint32_t iter_salt;
    float mul;
    float add;
    float pad;
};
static_assert(sizeof(RoofPushConstants) == 32, "RoofPushConstants must stay 32 bytes");

struct GpuBuf {
    VkBuffer buf = nullptr;
    VkDeviceMemory mem = nullptr;
    VkDeviceSize alloc_size = 0;
    VkDeviceSize logical_size = 0;
};

struct BuiltPipeline {
    VkShaderModule module = nullptr;
    VkPipeline pipeline = nullptr;
};

struct VkInstanceGuard {
    VkApi& vk;
    VkInstance h = nullptr;
    explicit VkInstanceGuard(VkApi& v) : vk(v) {}
    VkInstanceGuard(const VkInstanceGuard&) = delete;
    VkInstanceGuard& operator=(const VkInstanceGuard&) = delete;
    ~VkInstanceGuard() {
        if (h && vk.vkDestroyInstance) {
            vk.vkDestroyInstance(h, nullptr);
        }
    }
};

struct VkDeviceGuard {
    VkApi& vk;
    VkDevice h = nullptr;
    explicit VkDeviceGuard(VkApi& v) : vk(v) {}
    VkDeviceGuard(const VkDeviceGuard&) = delete;
    VkDeviceGuard& operator=(const VkDeviceGuard&) = delete;
    ~VkDeviceGuard() {
        if (h && vk.vkDestroyDevice) {
            vk.vkDestroyDevice(h, nullptr);
        }
    }
};

template <typename Handle, typename DestroyFn>
struct VkChildGuard {
    VkDevice dev = nullptr;
    Handle h = nullptr;
    DestroyFn destroy_fn{};
    VkChildGuard(VkDevice d, DestroyFn fn) : dev(d), destroy_fn(fn) {}
    VkChildGuard(const VkChildGuard&) = delete;
    VkChildGuard& operator=(const VkChildGuard&) = delete;
    ~VkChildGuard() {
        if (dev && h && destroy_fn) {
            destroy_fn(dev, h, nullptr);
        }
    }
};

template <typename Handle, typename DestroyFn>
static VkChildGuard<Handle, DestroyFn> make_child_guard(VkDevice dev, DestroyFn fn) {
    return VkChildGuard<Handle, DestroyFn>(dev, fn);
}

struct ScopedGpuBuf {
    VkApi* vk = nullptr;
    VkDevice dev = nullptr;
    GpuBuf data{};
    ScopedGpuBuf() = default;
    ScopedGpuBuf(VkApi& v, VkDevice d) : vk(&v), dev(d) {}
    ScopedGpuBuf(const ScopedGpuBuf&) = delete;
    ScopedGpuBuf& operator=(const ScopedGpuBuf&) = delete;
    ScopedGpuBuf(ScopedGpuBuf&& o) noexcept : vk(o.vk), dev(o.dev), data(o.data) {
        o.vk = nullptr;
        o.dev = nullptr;
        o.data = {};
    }
    ScopedGpuBuf& operator=(ScopedGpuBuf&& o) noexcept {
        if (this != &o) {
            reset();
            vk = o.vk;
            dev = o.dev;
            data = o.data;
            o.vk = nullptr;
            o.dev = nullptr;
            o.data = {};
        }
        return *this;
    }
    ~ScopedGpuBuf() { reset(); }
    void reset() {
        if (vk && dev) {
            if (data.buf && vk->vkDestroyBuffer) vk->vkDestroyBuffer(dev, data.buf, nullptr);
            if (data.mem && vk->vkFreeMemory) vk->vkFreeMemory(dev, data.mem, nullptr);
        }
        data = {};
    }
    const GpuBuf& get() const { return data; }
};

struct ScopedPipeline {
    VkApi* vk = nullptr;
    VkDevice dev = nullptr;
    BuiltPipeline data{};
    ScopedPipeline() = default;
    ScopedPipeline(VkApi& v, VkDevice d) : vk(&v), dev(d) {}
    ScopedPipeline(const ScopedPipeline&) = delete;
    ScopedPipeline& operator=(const ScopedPipeline&) = delete;
    ScopedPipeline(ScopedPipeline&& o) noexcept : vk(o.vk), dev(o.dev), data(o.data) {
        o.vk = nullptr;
        o.dev = nullptr;
        o.data = {};
    }
    ScopedPipeline& operator=(ScopedPipeline&& o) noexcept {
        if (this != &o) {
            reset();
            vk = o.vk;
            dev = o.dev;
            data = o.data;
            o.vk = nullptr;
            o.dev = nullptr;
            o.data = {};
        }
        return *this;
    }
    ~ScopedPipeline() { reset(); }
    void reset() {
        if (vk && dev) {
            if (data.pipeline && vk->vkDestroyPipeline) vk->vkDestroyPipeline(dev, data.pipeline, nullptr);
            if (data.module && vk->vkDestroyShaderModule) vk->vkDestroyShaderModule(dev, data.module, nullptr);
        }
        data = {};
    }
    VkPipeline pipeline() const { return data.pipeline; }
};

struct ScopedMappedMemory {
    VkApi& vk;
    VkDevice dev;
    VkDeviceMemory mem;
    void* ptr = nullptr;
    ScopedMappedMemory(VkApi& v, VkDevice d, VkDeviceMemory m) : vk(v), dev(d), mem(m) {}
    ScopedMappedMemory(const ScopedMappedMemory&) = delete;
    ScopedMappedMemory& operator=(const ScopedMappedMemory&) = delete;
    ~ScopedMappedMemory() {
        if (ptr && vk.vkUnmapMemory) {
            vk.vkUnmapMemory(dev, mem);
        }
    }
};

struct TimingStats {
    std::vector<double> samples;
    double median_us = 0.0;
    double iqr_us = 0.0;
    double p95_us = 0.0;
};

struct ProbeArgs {
    uint32_t device_idx = 0;
    std::string spv_dir;
    uint64_t size_mib = 64;
    int reps = 11;
    int warmup = 3;
    int iters = 3;
};

template <size_t N>
static std::string cstr_bounded(const char (&arr)[N]) {
    return std::string(arr, ::strnlen(arr, sizeof(arr)));
}

struct TimestampProbeSample {
    uint64_t ts_delta;
    double gpu_us;
    double wall_us;
};

static bool should_fallback_gpu_timestamps(const std::vector<TimestampProbeSample>& samples) {
    if (samples.empty()) {
        return false;
    }
    std::vector<double> gpu_vals;
    std::vector<double> wall_vals;
    gpu_vals.reserve(samples.size());
    wall_vals.reserve(samples.size());
    size_t zero_count = 0;
    size_t implausible_count = 0;
    for (const auto& s : samples) {
        gpu_vals.push_back(s.gpu_us);
        wall_vals.push_back(s.wall_us);
        if (s.ts_delta == 0) {
            ++zero_count;
            ++implausible_count;
        } else if (s.wall_us > 150.0 && s.gpu_us < 0.25 * s.wall_us) {
            ++implausible_count;
        }
    }
    std::sort(gpu_vals.begin(), gpu_vals.end());
    std::sort(wall_vals.begin(), wall_vals.end());
    const size_t mid = samples.size() / 2;
    const double med_gpu_us = gpu_vals[mid];
    const double med_wall_us = wall_vals[mid];
    const size_t majority_thresh = (samples.size() * 4 + 4) / 5; // >= 80% (e.g. >= 4 of 5)
    if (zero_count >= majority_thresh) {
        return true;
    }
    if (med_wall_us > 150.0 && med_gpu_us < 0.25 * med_wall_us && implausible_count >= majority_thresh) {
        return true;
    }
    return false;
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
        if (cp <= 0xFFFFu) {
            emit_u16(cp);
        } else {
            uint32_t v = cp - 0x10000u;
            emit_u16(0xD800u + ((v >> 10) & 0x3FFu));
            emit_u16(0xDC00u + (v & 0x3FFu));
        }
    };

    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u || c == 0x7Fu) {
                        emit_u16(c);
                    } else {
                        out += static_cast<char>(c);
                    }
            }
            ++i;
            continue;
        }
        auto is_cont = [](unsigned char b) -> bool {
            return (b & 0xC0u) == 0x80u;
        };
        if (c >= 0xC2u && c <= 0xDFu && i + 1 < n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if (is_cont(c1)) {
                uint32_t cp = (uint32_t(c & 0x1Fu) << 6) | uint32_t(c1 & 0x3Fu);
                emit_cp(cp);
                i += 2;
                continue;
            }
        } else if (c >= 0xE0u && c <= 0xEFu && i + 2 < n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            bool valid_lead = is_cont(c1) && is_cont(c2) &&
                              !(c == 0xE0u && c1 < 0xA0u) &&
                              !(c == 0xEDu && c1 > 0x9Fu);
            if (valid_lead) {
                uint32_t cp = (uint32_t(c & 0x0Fu) << 12) |
                              (uint32_t(c1 & 0x3Fu) << 6) |
                              uint32_t(c2 & 0x3Fu);
                emit_cp(cp);
                i += 3;
                continue;
            }
        } else if (c >= 0xF0u && c <= 0xF4u && i + 3 < n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            bool valid_lead = is_cont(c1) && is_cont(c2) && is_cont(c3) &&
                              !(c == 0xF0u && c1 < 0x90u) &&
                              !(c == 0xF4u && c1 > 0x8Fu);
            if (valid_lead) {
                uint32_t cp = (uint32_t(c & 0x07u) << 18) |
                              (uint32_t(c1 & 0x3Fu) << 12) |
                              (uint32_t(c2 & 0x3Fu) << 6) |
                              uint32_t(c3 & 0x3Fu);
                emit_cp(cp);
                i += 4;
                continue;
            }
        }
        emit_cp(0xFFFDu);
        ++i;
    }
    return out;
}

static double require_finite(double v, const char* label) {
    if (!std::isfinite(v)) {
        throw std::runtime_error(std::string("Non-finite float computed for ") + label);
    }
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
    std::string out;
    out.reserve(32);
    for (int i = 0; i < 16; ++i) {
        out.push_back(hex[(u[i] >> 4) & 0xf]);
        out.push_back(hex[u[i] & 0xf]);
    }
    return out;
}

static bool is_zero_uuid(const uint8_t u[16]) {
    for (int i = 0; i < 16; ++i) {
        if (u[i] != 0) return false;
    }
    return true;
}

static std::string vendor_name(uint32_t vid) {
    switch (vid) {
        case 0: return "cpu";
        case 0x10DE: return "nvidia";
        case 0x1002: return "amd";
        case 0x8086: return "intel";
        case 0x106B: return "apple";
        case 0x5143: return "qualcomm";
        case 0x13B5: return "arm";
        case 0x1010: return "imgtec";
        default: return "other";
    }
}

static std::string device_type_name(uint32_t dt) {
    switch (dt) {
        case 1: return "integrated_gpu";
        case 2: return "discrete_gpu";
        case 3: return "virtual_gpu";
        case 4: return "cpu";
        default: return "other";
    }
}

static std::string version_str(uint32_t v) {
    uint32_t maj = (v >> 22) & 0x7fu;
    uint32_t min = (v >> 12) & 0x3ffu;
    uint32_t pat = v & 0xfffu;
    return std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
}

static std::string driver_version_str(uint32_t vendor_id, uint32_t drv_ver) {
    if (vendor_id == 0x10DEu) {
        uint32_t maj = (drv_ver >> 22) & 0x3ffu;
        uint32_t min = (drv_ver >> 14) & 0xffu;
        uint32_t sub = (drv_ver >> 6) & 0xffu;
        return std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(sub);
    }
    return version_str(drv_ver);
}

static double percentile_sorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) {
        throw std::runtime_error("Empty sample vector");
    }
    if (sorted.size() == 1) {
        return sorted[0];
    }
    double pos = q * double(sorted.size() - 1);
    size_t lo = size_t(std::floor(pos));
    size_t hi = size_t(std::ceil(pos));
    double frac = pos - double(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static TimingStats summarize_samples(std::vector<double> samples) {
    if (samples.empty()) {
        throw std::runtime_error("No timing samples recorded");
    }
    for (double x : samples) {
        require_finite(x, "sample_us");
        if (x <= 0.0) {
            throw std::runtime_error("Observed non-positive timing sample (us <= 0)");
        }
    }
    std::sort(samples.begin(), samples.end());
    double med = percentile_sorted(samples, 0.50);
    double p25 = percentile_sorted(samples, 0.25);
    double p75 = percentile_sorted(samples, 0.75);
    double p95 = percentile_sorted(samples, 0.95);
    TimingStats st;
    st.samples = samples;
    st.median_us = med;
    st.iqr_us = std::max(0.0, p75 - p25);
    st.p95_us = std::max(med, p95);
    return st;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, uint32_t req_flags) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
            return i;
        }
    }
    throw std::runtime_error("No suitable Vulkan memoryType found");
}

static ScopedGpuBuf create_buf(
    VkApi& vk, VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
    VkDeviceSize size, VkFlags usage, VkFlags mem_flags, bool allow_host_fallback
) {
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
            mt = i;
            found = true;
            break;
        }
    }
    if (!found && allow_host_fallback) {
        mt = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        found = true;
    }
    if (!found) {
        throw std::runtime_error("No compatible Vulkan memory type for requested flags");
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
    VK_TRY(vk.vkAllocateMemory(dev, &mai, nullptr, &out.data.mem));
    VK_TRY(vk.vkBindBufferMemory(dev, out.data.buf, out.data.mem, 0));
    return out;
}

static ScopedPipeline load_compute_pipeline(
    VkApi& vk, VkDevice dev, VkPipelineLayout layout, const std::string& spv_path
) {
    std::ifstream ifs(spv_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Cannot open SPIR-V file: " + spv_path);
    }
    std::streamsize sz_raw = ifs.tellg();
    if (sz_raw <= 0 || (sz_raw % 4) != 0) {
        throw std::runtime_error("Invalid SPIR-V size for: " + spv_path);
    }
    size_t sz = size_t(sz_raw);
    ifs.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    if (!ifs.read(reinterpret_cast<char*>(code.data()), sz_raw)) {
        throw std::runtime_error("Failed reading SPIR-V file: " + spv_path);
    }

    ScopedPipeline bp(vk, dev);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, code.data()};
    VK_TRY(vk.vkCreateShaderModule(dev, &smci, nullptr, &bp.data.module));

    VkPipelineShaderStageCreateInfo ssci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        nullptr,
        0,
        VK_SHADER_STAGE_COMPUTE_BIT,
        bp.data.module,
        "main",
        nullptr,
    };
    VkComputePipelineCreateInfo cpci{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        nullptr,
        0,
        ssci,
        layout,
        nullptr,
        -1,
    };
    VK_TRY(vk.vkCreateComputePipelines(dev, nullptr, 1, &cpci, nullptr, &bp.data.pipeline));
    return bp;
}

static uint32_t read_sink_xor(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    const GpuBuf& sink_dev, const GpuBuf& sink_stg, size_t sink_bytes
) {
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    VkMemoryBarrier mb{
        VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        nullptr,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT,
    };
    vk.vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        1,
        &mb,
        0,
        nullptr,
        0,
        nullptr);
    VkBufferCopy copy{0, 0, sink_bytes};
    vk.vkCmdCopyBuffer(cmd, sink_dev.buf, sink_stg.buf, 1, &copy);
    VK_TRY(vk.vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));

    ScopedMappedMemory mapped(vk, dev, sink_stg.mem);
    VK_TRY(vk.vkMapMemory(dev, sink_stg.mem, 0, sink_bytes, 0, &mapped.ptr));
    const uint32_t* words = reinterpret_cast<const uint32_t*>(mapped.ptr);
    size_t n_words = sink_bytes / sizeof(uint32_t);
    bool any_nonzero = false;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n_words; ++i) {
        uint32_t w = words[i];
        if (w != 0u) {
            any_nonzero = true;
        }
        h = (h ^ w) * 16777619u;
    }
    if (!any_nonzero) {
        return 0u;
    }
    return (h == 0u) ? 1u : h;
}

static void clear_sink(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    const GpuBuf& sink_dev, size_t sink_bytes
) {
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    vk.vkCmdFillBuffer(cmd, sink_dev.buf, 0, sink_bytes, 0u);
    VkMemoryBarrier mb{
        VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VK_TRY(vk.vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
}

static void barrier_compute_to_compute(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence
) {
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    VkMemoryBarrier mb{
        VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        nullptr,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT,
    };
    vk.vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        1,
        &mb,
        0,
        nullptr,
        0,
        nullptr);
    VK_TRY(vk.vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
}

static double dispatch_timed_us(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    VkQueryPool qp, bool use_gpu_ts, uint64_t ts_mask, float ts_period_ns,
    VkPipelineLayout layout, VkPipeline pipe, VkDescriptorSet ds,
    const RoofPushConstants& pc, uint32_t wg_x, int iters,
    uint64_t* out_ts_delta = nullptr,
    double* out_wall_us = nullptr
) {
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    if (use_gpu_ts) {
        vk.vkCmdResetQueryPool(cmd, qp, 0, 2);
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, nullptr);
    for (int it = 0; it < iters; ++it) {
        RoofPushConstants iter_pc = pc;
        iter_pc.iter_salt = pc.iter_salt + uint32_t(it);
        vk.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(iter_pc), &iter_pc);
        vk.vkCmdDispatch(cmd, wg_x, 1, 1);
        if (it + 1 < iters) {
            VkMemoryBarrier mb{
                VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                nullptr,
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            vk.vkCmdPipelineBarrier(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mb,
                0,
                nullptr,
                0,
                nullptr);
        }
    }
    if (use_gpu_ts) {
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    }
    VK_TRY(vk.vkEndCommandBuffer(cmd));

    auto wall0 = std::chrono::steady_clock::now();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
    auto wall1 = std::chrono::steady_clock::now();
    const double wall_us = std::chrono::duration<double, std::micro>(wall1 - wall0).count();
    if (out_wall_us) {
        *out_wall_us = wall_us / double(iters);
    }

    if (use_gpu_ts) {
        uint64_t ts[2] = {0, 0};
        VK_TRY(vk.vkGetQueryPoolResults(
            dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        uint64_t delta = (ts[1] - ts[0]) & ts_mask;
        if (out_ts_delta) {
            *out_ts_delta = delta;
        }
        if (delta == 0) {
            if (out_ts_delta) {
                return wall_us / double(iters);
            }
            throw std::runtime_error(
                "GPU timestamp query returned delta == 0 while gpu_timestamp timing is active");
        }
        double ns = double(delta) * double(ts_period_ns);
        return (ns / 1000.0) / double(iters);
    }
    if (out_ts_delta) {
        *out_ts_delta = 0;
    }
    return wall_us / double(iters);
}

static TimingStats benchmark_kernel(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    VkQueryPool qp, bool use_gpu_ts, uint64_t ts_mask, float ts_period_ns,
    VkPipelineLayout layout, VkPipeline pipe, VkDescriptorSet ds,
    const RoofPushConstants& pc, uint32_t wg_x, int warmup, int reps, int iters,
    const GpuBuf& sink_dev, const GpuBuf& sink_stg, size_t sink_bytes, uint32_t* out_checksum
) {
    clear_sink(vk, dev, q, cmd, fence, sink_dev, sink_bytes);
    for (int w = 0; w < warmup; ++w) {
        RoofPushConstants wpc = pc;
        wpc.iter_salt = uint32_t(w + 1);
        (void)dispatch_timed_us(
            vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, ts_period_ns, layout, pipe, ds, wpc, wg_x, 1);
    }
    clear_sink(vk, dev, q, cmd, fence, sink_dev, sink_bytes);
    std::vector<double> samples;
    samples.reserve(size_t(reps));
    for (int r = 0; r < reps; ++r) {
        RoofPushConstants rpc = pc;
        rpc.iter_salt = uint32_t((r + 1) * 100);
        double us = dispatch_timed_us(
            vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, ts_period_ns, layout, pipe, ds, rpc, wg_x, iters);
        samples.push_back(us);
    }
    uint32_t timed_cksum = read_sink_xor(vk, dev, q, cmd, fence, sink_dev, sink_stg, sink_bytes);
    if (timed_cksum == 0u) {
        throw std::runtime_error("Kernel checksum returned 0 (possible dead-code elimination or unexecuted dispatch)");
    }
    // Dedicated single-dispatch validation checksum (clear_sink -> 1 dispatch at iter_salt=1 -> readback)
    // avoids multi-dispatch atomicAdd sum collisions across reps * iters while keeping the timed loop anti-DCE verified.
    clear_sink(vk, dev, q, cmd, fence, sink_dev, sink_bytes);
    RoofPushConstants vpc = pc;
    vpc.iter_salt = 1u;
    (void)dispatch_timed_us(
        vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, ts_period_ns, layout, pipe, ds, vpc, wg_x, 1);
    uint32_t cksum = read_sink_xor(vk, dev, q, cmd, fence, sink_dev, sink_stg, sink_bytes);
    if (cksum == 0u) {
        throw std::runtime_error("Single-dispatch validation checksum returned 0 (possible dead-code elimination)");
    }
    *out_checksum = cksum;
    return summarize_samples(std::move(samples));
}

static long long parse_strict_ll(
    const std::string& s, const char* flag, long long min_val, long long max_val
) {
    if (s.empty() || !(s[0] == '-' || (s[0] >= '0' && s[0] <= '9'))) {
        throw std::runtime_error(std::string("Invalid integer for ") + flag + ": '" + s + "'");
    }
    size_t pos = 0;
    long long v = 0;
    try {
        v = std::stoll(s, &pos, 10);
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("Invalid or out-of-range integer for ") + flag + ": '" + s + "'");
    }
    if (pos != s.size()) {
        throw std::runtime_error(std::string("Trailing junk in integer for ") + flag + ": '" + s + "'");
    }
    if (v < min_val || v > max_val) {
        std::ostringstream msg;
        msg << flag << " value " << v << " out of range [" << min_val << ", " << max_val << "]";
        throw std::runtime_error(msg.str());
    }
    return v;
}

static ProbeArgs parse_args(int argc, char** argv) {
    ProbeArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for ") + flag);
            }
            return argv[++i];
        };
        if (arg == "--device") {
            long long v = parse_strict_ll(
                need_val("--device"), "--device", 0LL,
                static_cast<long long>(std::numeric_limits<uint32_t>::max()));
            a.device_idx = uint32_t(v);
        } else if (arg == "--spv-dir") {
            a.spv_dir = need_val("--spv-dir");
        } else if (arg == "--size-mib") {
            long long v = parse_strict_ll(need_val("--size-mib"), "--size-mib", 4LL, 2048LL);
            a.size_mib = uint64_t(v);
        } else if (arg == "--reps") {
            a.reps = int(parse_strict_ll(need_val("--reps"), "--reps", 3LL, 200LL));
        } else if (arg == "--warmup") {
            a.warmup = int(parse_strict_ll(need_val("--warmup"), "--warmup", 0LL, 50LL));
        } else if (arg == "--iters") {
            a.iters = int(parse_strict_ll(need_val("--iters"), "--iters", 1LL, 64LL));
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }
    if (a.spv_dir.empty()) {
        throw std::runtime_error("--spv-dir is required");
    }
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
    if (!std::strftime(stamp, sizeof stamp, "%Y-%m-%dT%H:%M:%SZ", &utc))
        throw std::runtime_error("invalid UTC time");
    return stamp;
}

int main(int argc, char** argv) {
    try {
        ProbeArgs args = parse_args(argc, argv);

        VkApi vk;
        vk.init_global();

        VkApplicationInfo app{
            VK_STRUCTURE_TYPE_APPLICATION_INFO,
            nullptr,
            "sandrune_vk_roof_probe",
            1,
            "sandrune",
            1,
            VK_API_VERSION_1_1,
        };
        std::vector<const char*> inst_exts;
        VkFlags inst_flags = 0;
        {
            uint32_t n_iext = 0;
            if (vk.vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, nullptr) == VK_SUCCESS && n_iext > 0) {
                std::vector<VkExtensionProperties> iexts(n_iext);
                if (vk.vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, iexts.data()) == VK_SUCCESS) {
                    for (const auto& ep : iexts) {
                        if (cstr_bounded(ep.extensionName) == "VK_KHR_portability_enumeration") {
                            inst_exts.push_back("VK_KHR_portability_enumeration");
                            inst_flags |= 0x00000001u;  // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
                            break;
                        }
                    }
                }
            }
        }
        VkInstanceCreateInfo ici{
            VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            nullptr,
            inst_flags,
            &app,
            0,
            nullptr,
            uint32_t(inst_exts.size()),
            inst_exts.empty() ? nullptr : inst_exts.data(),
        };
        VkInstanceGuard inst_guard(vk);
        VK_TRY(vk.vkCreateInstance(&ici, nullptr, &inst_guard.h));
        VkInstance inst = inst_guard.h;
        vk.init_instance_ext(inst);

        uint32_t n_devs = 0;
        VK_TRY(vk.vkEnumeratePhysicalDevices(inst, &n_devs, nullptr));
        if (n_devs == 0) {
            throw std::runtime_error("No Vulkan physical devices found");
        }
        if (args.device_idx >= n_devs) {
            throw std::runtime_error("Requested --device index out of range");
        }
        std::vector<VkPhysicalDevice> pds(n_devs);
        VK_TRY(vk.vkEnumeratePhysicalDevices(inst, &n_devs, pds.data()));
        VkPhysicalDevice pd = pds[args.device_idx];

        VkPhysicalDeviceProperties props{};
        vk.vkGetPhysicalDeviceProperties(pd, &props);

        uint32_t n_ext = 0;
        VK_TRY(vk.vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, nullptr));
        std::vector<VkExtensionProperties> exts(n_ext);
        if (n_ext > 0) {
            VK_TRY(vk.vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, exts.data()));
        }
        bool has_driver_props_ext = false;
        bool has_mem_budget_ext = false;
        bool has_portability_subset_ext = false;
        for (const auto& ep : exts) {
            std::string ext_name = cstr_bounded(ep.extensionName);
            if (ext_name == "VK_KHR_driver_properties") {
                has_driver_props_ext = true;
            } else if (ext_name == "VK_EXT_memory_budget") {
                has_mem_budget_ext = true;
            } else if (ext_name == "VK_KHR_portability_subset") {
                has_portability_subset_ext = true;
            }
        }

        std::string device_uuid = hex_uuid(props.pipelineCacheUUID);
        std::string driver_name = vendor_name(props.vendorID);
        std::string driver_info = driver_version_str(props.vendorID, props.driverVersion);

        if (props.apiVersion >= VK_API_VERSION_1_1 && vk.vkGetPhysicalDeviceProperties2) {
            VkPhysicalDeviceDriverProperties drv_props{};
            drv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
            drv_props.pNext = nullptr;

            VkPhysicalDeviceIDProperties id_props{};
            id_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            id_props.pNext = (props.apiVersion >= VK_API_VERSION_1_2 || has_driver_props_ext)
                ? static_cast<void*>(&drv_props)
                : nullptr;

            VkPhysicalDeviceProperties2 props2{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                &id_props,
                {},
            };
            vk.vkGetPhysicalDeviceProperties2(pd, &props2);
            if (!is_zero_uuid(id_props.deviceUUID)) {
                device_uuid = hex_uuid(id_props.deviceUUID);
            }
            if (id_props.pNext) {
                std::string dname = cstr_bounded(drv_props.driverName);
                std::string dinfo = cstr_bounded(drv_props.driverInfo);
                if (!dname.empty()) {
                    driver_name = dname;
                }
                if (!dinfo.empty()) {
                    driver_info = dinfo;
                }
            }
        }

        // Memory properties & optional VK_EXT_memory_budget VRAM safety guard.
        VkPhysicalDeviceMemoryProperties mp{};
        vk.vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        uint64_t dev_local_total = 0;
        uint64_t dev_local_avail = 0;
        bool mem_budget_used = false;
        if (has_mem_budget_ext && props.apiVersion >= VK_API_VERSION_1_1 && vk.vkGetPhysicalDeviceMemoryProperties2) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT mbudget{};
            mbudget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            mbudget.pNext = nullptr;
            VkPhysicalDeviceMemoryProperties2 mp2{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                &mbudget,
                {},
            };
            vk.vkGetPhysicalDeviceMemoryProperties2(pd, &mp2);
            mp = mp2.memoryProperties;
            mem_budget_used = true;
            for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
                if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    dev_local_total += mp.memoryHeaps[i].size;
                    uint64_t capped_budget = std::min<uint64_t>(mbudget.heapBudget[i], mp.memoryHeaps[i].size);
                    uint64_t usage = mbudget.heapUsage[i];
                    dev_local_avail += (capped_budget > usage) ? (capped_budget - usage) : 0ULL;
                }
            }
        } else {
            for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
                if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    dev_local_total += mp.memoryHeaps[i].size;
                }
            }
            dev_local_avail = dev_local_total;
        }

        uint64_t raw_size_bytes = args.size_mib * (1024ULL * 1024ULL);
        uint64_t size_bytes = (raw_size_bytes / 16384ULL) * 16384ULL;
        if (size_bytes < 16384ULL) {
            throw std::runtime_error("Effective buffer size too small");
        }
        if (props.limits.maxStorageBufferRange > 0u &&
            size_bytes > uint64_t(props.limits.maxStorageBufferRange)) {
            std::ostringstream msg;
            msg << "Buffer size_bytes=" << size_bytes
                << " exceeds device limits.maxStorageBufferRange=" << props.limits.maxStorageBufferRange
                << " bytes (size_mib=" << args.size_mib
                << "). Retry with smaller --size-mib.";
            throw std::runtime_error(msg.str());
        }
        const uint64_t sink_bytes = 4096ULL;
        const uint64_t requested_dev_bytes = 2ULL * size_bytes + (4ULL * 1024ULL * 1024ULL);
        const uint64_t budget_base = mem_budget_used ? dev_local_avail : dev_local_total;
        const uint64_t alloc_limit_bytes = (budget_base * 80ULL) / 100ULL;
        if (budget_base == 0 || requested_dev_bytes > alloc_limit_bytes) {
            std::ostringstream msg;
            msg << "VRAM guard refused allocation: requested_dev_bytes=" << requested_dev_bytes
                << " exceeds 80% of available DEVICE_LOCAL memory (" << alloc_limit_bytes
                << " bytes; budget_base=" << budget_base
                << ", size_mib=" << args.size_mib << "). Retry with smaller --size-mib.";
            throw std::runtime_error(msg.str());
        }

        // Select queue family: prefer compute + valid timestamps; fallback to any compute queue.
        uint32_t n_qf = 0;
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(n_qf);
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, qfs.data());
        uint32_t qf_idx = UINT32_MAX;
        for (uint32_t i = 0; i < n_qf; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) {
                qf_idx = i;
                break;
            }
        }
        if (qf_idx == UINT32_MAX) {
            for (uint32_t i = 0; i < n_qf; ++i) {
                if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    qf_idx = i;
                    break;
                }
            }
        }
        if (qf_idx == UINT32_MAX) {
            throw std::runtime_error("No compute-capable Vulkan queue family found");
        }
        const uint32_t ts_valid_bits = qfs[qf_idx].timestampValidBits;
        bool use_gpu_ts = (ts_valid_bits > 0 &&
                           std::isfinite(props.limits.timestampPeriod) &&
                           props.limits.timestampPeriod > 0.0f);
        const uint64_t ts_mask = (ts_valid_bits >= 64)
            ? ~0ULL
            : ((ts_valid_bits > 0) ? ((1ULL << ts_valid_bits) - 1ULL) : 0ULL);

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf_idx, 1, &q_prio};
        std::vector<const char*> dev_exts;
        if (has_portability_subset_ext) {
            dev_exts.push_back("VK_KHR_portability_subset");
        }
        VkDeviceCreateInfo dci{
            VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            nullptr,
            0,
            1,
            &dqci,
            0,
            nullptr,
            uint32_t(dev_exts.size()),
            dev_exts.empty() ? nullptr : dev_exts.data(),
            nullptr,
        };
        VkDeviceGuard dev_guard(vk);
        VK_TRY(vk.vkCreateDevice(pd, &dci, nullptr, &dev_guard.h));
        VkDevice dev = dev_guard.h;

        VkQueue q = nullptr;
        vk.vkGetDeviceQueue(dev, qf_idx, 0, &q);

        // Allocate device buffers: src (size_bytes), dst (size_bytes), sink_dev + sink_stg.
        const VkFlags dev_usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        ScopedGpuBuf buf_src_guard = create_buf(vk, dev, mp, size_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        ScopedGpuBuf buf_dst_guard = create_buf(vk, dev, mp, size_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        ScopedGpuBuf buf_sink_guard = create_buf(
            vk, dev, mp, sink_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        ScopedGpuBuf buf_sink_stg_guard = create_buf(
            vk,
            dev,
            mp,
            sink_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            false);
        const GpuBuf& buf_src = buf_src_guard.get();
        const GpuBuf& buf_dst = buf_dst_guard.get();
        const GpuBuf& buf_sink = buf_sink_guard.get();
        const GpuBuf& buf_sink_stg = buf_sink_stg_guard.get();

        // Descriptor layout with 3 storage buffers shared cleanly across all 5 probe shaders.
        std::array<VkDescriptorSetLayoutBinding, 3> bindings{{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo dslci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, uint32_t(bindings.size()), bindings.data()};
        auto dsl_guard = make_child_guard<VkDescriptorSetLayout>(dev, vk.vkDestroyDescriptorSetLayout);
        VK_TRY(vk.vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl_guard.h));
        VkDescriptorSetLayout dsl = dsl_guard.h;

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RoofPushConstants)};
        VkPipelineLayoutCreateInfo plci{
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        auto pipe_layout_guard = make_child_guard<VkPipelineLayout>(dev, vk.vkDestroyPipelineLayout);
        VK_TRY(vk.vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout_guard.h));
        VkPipelineLayout pipe_layout = pipe_layout_guard.h;

        VkDescriptorPoolSize dp_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &dp_size};
        auto dpool_guard = make_child_guard<VkDescriptorPool>(dev, vk.vkDestroyDescriptorPool);
        VK_TRY(vk.vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool_guard.h));
        VkDescriptorPool dpool = dpool_guard.h;

        std::array<VkDescriptorSetLayout, 2> dsls{dsl, dsl};
        VkDescriptorSetAllocateInfo dsai{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 2, dsls.data()};
        VkDescriptorSet dsets[2] = {nullptr, nullptr};
        VK_TRY(vk.vkAllocateDescriptorSets(dev, &dsai, dsets));

        // dsets[0]: binding 0 = src, binding 1 = dst, binding 2 = sink (copy + general)
        // dsets[1]: binding 0 = src, binding 1 = src, binding 2 = sink (strided aliasing uvec4/uint readonly)
        VkDescriptorBufferInfo db_src{buf_src.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo db_dst{buf_dst.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo db_sink{buf_sink.buf, 0, VK_WHOLE_SIZE};
        std::array<VkWriteDescriptorSet, 6> writes{{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_src, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_dst, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[0], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_sink, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_src, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_src, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[1], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_sink, nullptr},
        }};
        vk.vkUpdateDescriptorSets(dev, uint32_t(writes.size()), writes.data(), 0, nullptr);

        VkCommandPoolCreateInfo cpci{
            VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf_idx};
        auto cpool_guard = make_child_guard<VkCommandPool>(dev, vk.vkDestroyCommandPool);
        VK_TRY(vk.vkCreateCommandPool(dev, &cpci, nullptr, &cpool_guard.h));
        VkCommandPool cpool = cpool_guard.h;

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool, 0, 1};
        VkCommandBuffer cmd = nullptr;
        VK_TRY(vk.vkAllocateCommandBuffers(dev, &cbai, &cmd));

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        auto fence_guard = make_child_guard<VkFence>(dev, vk.vkDestroyFence);
        VK_TRY(vk.vkCreateFence(dev, &fci, nullptr, &fence_guard.h));
        VkFence fence = fence_guard.h;

        auto qp_guard = make_child_guard<VkQueryPool>(dev, vk.vkDestroyQueryPool);
        if (use_gpu_ts) {
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
            VK_TRY(vk.vkCreateQueryPool(dev, &qpci, nullptr, &qp_guard.h));
        }
        VkQueryPool qp = qp_guard.h;

        ScopedPipeline p_fill = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/fill_entropy.spv");
        ScopedPipeline p_read = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/stream_read_uvec4.spv");
        ScopedPipeline p_copy = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/stream_copy_uvec4.spv");
        ScopedPipeline p_strided = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/strided_qblock_read.spv");
        ScopedPipeline p_fma = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/fma_intensity_sweep.spv");

        const uint32_t max_wg_x = std::max<uint32_t>(1u, std::min<uint32_t>(65535u, props.limits.maxComputeWorkGroupCount[0]));

        // Initialize src buffer with high-entropy finite FP32 values in [0.5, 1.0) to defeat memory compression.
        // Run warmed calibration fills before deciding whether GPU timestamps synchronize properly; a single
        // cold host-clock spike must not trigger fallback, while consistent zero or <0.25x GPU deltas do.
        uint32_t cksum_fill = 0;
        {
            uint32_t n_words = uint32_t(size_bytes / 4ULL);
            uint32_t wg_x = std::min<uint32_t>(max_wg_x, std::max<uint32_t>(1u, (n_words + 1023u) / 1024u));
            RoofPushConstants pc{n_words, 0, 0, 0, 0x9e3779b9u, 0.0f, 0.0f, 0.0f};
            if (use_gpu_ts) {
                for (int w = 0; w < 2; ++w) {
                    uint64_t warmup_ts_delta = 0;
                    (void)dispatch_timed_us(
                        vk, dev, q, cmd, fence, qp, true, ts_mask, props.limits.timestampPeriod,
                        pipe_layout, p_fill.pipeline(), dsets[0], pc, wg_x, 1, &warmup_ts_delta, nullptr);
                }
                std::vector<TimestampProbeSample> probe_samples;
                probe_samples.reserve(5);
                for (int c = 0; c < 5; ++c) {
                    uint64_t fill_ts_delta = 0;
                    double fill_wall_us = 0.0;
                    const double fill_gpu_us = dispatch_timed_us(
                        vk, dev, q, cmd, fence, qp, true, ts_mask, props.limits.timestampPeriod,
                        pipe_layout, p_fill.pipeline(), dsets[0], pc, wg_x, 1, &fill_ts_delta, &fill_wall_us);
                    probe_samples.push_back(TimestampProbeSample{fill_ts_delta, fill_gpu_us, fill_wall_us});
                }
                if (should_fallback_gpu_timestamps(probe_samples)) {
                    use_gpu_ts = false;
                }
            }
            clear_sink(vk, dev, q, cmd, fence, buf_sink, sink_bytes);
            (void)dispatch_timed_us(
                vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
                pipe_layout, p_fill.pipeline(), dsets[0], pc, wg_x, 1, nullptr, nullptr);
            cksum_fill = read_sink_xor(vk, dev, q, cmd, fence, buf_sink, buf_sink_stg, sink_bytes);
            if (cksum_fill == 0u) {
                throw std::runtime_error("fill_entropy produced zero checksum");
            }
            barrier_compute_to_compute(vk, dev, q, cmd, fence);
        }

        // Control 1: Raw contiguous streaming read roof:
        // - stream_read (rmode=0: 1x low-reg uvec4, rmode=2: 2x uvec2)
        // - stream_read_unroll4 (rmode=1: 4x-unrolled per-WG uvec4, rmode=3: 4x-unrolled grid-stride coalesced uvec4)
        // When host_wall_clock fallback is active, amortize submit+fence latency over >= 12 back-to-back iters.
        const int bench_iters = (!use_gpu_ts && args.iters < 12) ? 12 : args.iters;
        const uint64_t n_uvec4 = size_bytes / 16ULL;
        const uint32_t wg_stream = std::min<uint32_t>(
            max_wg_x, std::min<uint32_t>(4096u, std::max<uint32_t>(1u, uint32_t(n_uvec4 / 1024ULL))));
        TimingStats st_read{};
        uint32_t cksum_read = 0;
        bool have_read = false;
        TimingStats st_read_unroll4{};
        uint32_t cksum_read_unroll4 = 0;
        bool have_read_unroll4 = false;
        for (uint32_t rmode = 0u; rmode < 4u; ++rmode) {
            uint32_t ck_try = 0;
            RoofPushConstants pc_try{uint32_t(n_uvec4), rmode, 0, 0, 1u, 0.0f, 0.0f, 0.0f};
            TimingStats st_try = benchmark_kernel(
                vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
                pipe_layout, p_read.pipeline(), dsets[1], pc_try, wg_stream, args.warmup, args.reps, bench_iters,
                buf_sink, buf_sink_stg, sink_bytes, &ck_try);
            if (rmode == 1u || rmode == 3u) {
                if (!have_read_unroll4 || st_try.median_us < st_read_unroll4.median_us) {
                    st_read_unroll4 = st_try;
                    cksum_read_unroll4 = ck_try;
                    have_read_unroll4 = true;
                }
            } else {
                if (!have_read || st_try.median_us < st_read.median_us) {
                    st_read = st_try;
                    cksum_read = ck_try;
                    have_read = true;
                }
            }
        }
        const double stream_read_gbs = (double(size_bytes) / st_read.median_us) / 1000.0;
        auto knee_probe = [&](uint64_t elements) {
            RoofPushConstants pc{uint32_t(elements), 0, 0, 0, 1u, 0.0f, 0.0f, 0.0f};
            uint32_t checksum = 0;
            return benchmark_kernel(
                vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
                pipe_layout, p_read.pipeline(), dsets[1], pc, wg_stream, args.warmup, args.reps, bench_iters,
                buf_sink, buf_sink_stg, sink_bytes, &checksum).median_us;
        };
        const double knee_small_us = knee_probe(n_uvec4 / 2);
        const double knee_large_us = knee_probe(n_uvec4);
        const bool crossed_cache_knee = knee_large_us > 2.0 * knee_small_us / 0.97;
        const bool empirical_cold_verified = use_gpu_ts && !crossed_cache_knee;
        const double stream_read_unroll4_gbps = (double(size_bytes) / st_read_unroll4.median_us) / 1000.0;

        // Control 2: Raw contiguous uvec4 streaming copy roof (read src + write dst = 2 * size_bytes).
        uint32_t cksum_copy = 0;
        const uint64_t copy_bytes = 2ULL * size_bytes;
        RoofPushConstants pc_copy{uint32_t(n_uvec4), 0, 0, 0, 1u, 0.0f, 0.0f, 0.0f};
        TimingStats st_copy = benchmark_kernel(
            vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
            pipe_layout, p_copy.pipeline(), dsets[0], pc_copy, wg_stream, args.warmup, args.reps, bench_iters,
            buf_sink, buf_sink_stg, sink_bytes, &cksum_copy);
        const double stream_copy_gbs = (double(copy_bytes) / st_copy.median_us) / 1000.0;

        double empirical_dram_roof_gbps = stream_read_gbs;
        const char* empirical_roof_source = "stream_read";
        if (stream_read_unroll4_gbps > empirical_dram_roof_gbps) {
            empirical_dram_roof_gbps = stream_read_unroll4_gbps;
            empirical_roof_source = "stream_read_unroll4";
        }
        if (stream_copy_gbs > empirical_dram_roof_gbps) {
            empirical_dram_roof_gbps = stream_copy_gbs;
            empirical_roof_source = "stream_copy";
        }

        // Control 3: Strided / row-blocked quantized layout access tax.
        struct StridedSpec {
            const char* name;
            uint32_t mode;
            uint32_t block_bytes;
        };
        const std::array<StridedSpec, 4> strided_specs{{
            {"sb8_144b", 0u, 144u},
            {"aos_18b",  1u, 18u},
            {"aos_34b",  2u, 34u},
            {"aos_144b", 3u, 144u},
        }};
        struct StridedResult {
            const char* name;
            uint32_t block_bytes;
            uint32_t num_rows;
            uint32_t blocks_per_row;
            uint64_t logical_bytes;
            TimingStats stats;
            double effective_gbs;
            double efficiency_pct;
        };
        std::vector<StridedResult> strided_results;
        const uint32_t num_rows = (args.size_mib >= 16) ? 4096u : 2048u;
        const uint64_t safe_bytes = size_bytes - 256ULL;
        uint32_t cksum_strided_xor = 2166136261u;
        for (const auto& sp : strided_specs) {
            uint64_t per_row_budget = safe_bytes / num_rows;
            uint32_t blocks_per_row = uint32_t(per_row_budget / sp.block_bytes);
            if (blocks_per_row == 0) {
                throw std::runtime_error(std::string("blocks_per_row == 0 for strided mode ") + sp.name);
            }
            uint64_t logical_bytes = uint64_t(num_rows) * uint64_t(blocks_per_row) * uint64_t(sp.block_bytes);
            uint32_t wg_s = std::min<uint32_t>(max_wg_x, num_rows);
            uint32_t ck = 0;
            RoofPushConstants pc_s{0u, sp.mode, num_rows, blocks_per_row, 1u, 0.0f, 0.0f, 0.0f};
            TimingStats st = benchmark_kernel(
                vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
                pipe_layout, p_strided.pipeline(), dsets[1], pc_s, wg_s, args.warmup, args.reps, bench_iters,
                buf_sink, buf_sink_stg, sink_bytes, &ck);
            cksum_strided_xor = (cksum_strided_xor * 16777619u) ^ ck;
            double eff_gbs = (double(logical_bytes) / st.median_us) / 1000.0;
            double eff_pct = (eff_gbs / empirical_dram_roof_gbps) * 100.0;
            strided_results.push_back({
                sp.name, sp.block_bytes, num_rows, blocks_per_row, logical_bytes, st, eff_gbs, eff_pct});
        }
        if (cksum_strided_xor == 0u) {
            cksum_strided_xor = 1u;
        }

        // Control 4: Compute-to-bandwidth arithmetic intensity knee sweep (FLOP/B = 1..64).
        const std::array<uint32_t, 7> fma_intensities{{1u, 2u, 4u, 8u, 16u, 32u, 64u}};
        struct FmaResult {
            uint32_t flops_per_byte;
            uint64_t bytes;
            uint64_t flops;
            TimingStats stats;
            double achieved_gbs;
            double achieved_gflops;
        };
        std::vector<FmaResult> fma_results;
        const uint64_t n_quad_vec4 = size_bytes / 64ULL;
        const uint32_t wg_fma = std::min<uint32_t>(max_wg_x, std::max<uint32_t>(1u, uint32_t(n_quad_vec4 / 256ULL)));
        uint32_t cksum_fma_xor = 2166136261u;
        double peak_fp32_gflops = 0.0;
        for (uint32_t fpb : fma_intensities) {
            uint64_t total_flops = size_bytes * uint64_t(fpb);
            RoofPushConstants pc_f{uint32_t(n_quad_vec4), fpb, 0u, 0u, 1u, 0.999999f, 1e-6f, 0.0f};
            uint32_t ck = 0;
            TimingStats st = benchmark_kernel(
                vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
                pipe_layout, p_fma.pipeline(), dsets[0], pc_f, wg_fma, args.warmup, args.reps, bench_iters,
                buf_sink, buf_sink_stg, sink_bytes, &ck);
            cksum_fma_xor = (cksum_fma_xor * 16777619u) ^ ck;
            double gbs = (double(size_bytes) / st.median_us) / 1000.0;
            double gflops = (double(total_flops) / st.median_us) / 1000.0;
            peak_fp32_gflops = std::max(peak_fp32_gflops, gflops);
            fma_results.push_back({fpb, size_bytes, total_flops, st, gbs, gflops});
        }
        if (cksum_fma_xor == 0u) {
            cksum_fma_xor = 1u;
        }
        const double ridge_flop_per_byte = peak_fp32_gflops / empirical_dram_roof_gbps;

        const double sb8_gbs = strided_results[0].effective_gbs;
        const double aos18_gbs = strided_results[1].effective_gbs;
        const double aos34_gbs = strided_results[2].effective_gbs;
        const double sb8_vs_aos18 = sb8_gbs / aos18_gbs;
        const double sb8_vs_aos34 = sb8_gbs / aos34_gbs;

        const double reported_ts_period_ns =
            (std::isfinite(props.limits.timestampPeriod) && props.limits.timestampPeriod >= 0.0f)
                ? double(props.limits.timestampPeriod)
                : 0.0;

        // Emit strict machine-readable JSON.
        std::cout << "{\n";
        auto emit_samples = [](const TimingStats &stats) {
            std::cout << "    \"samples_us\": [";
            for (size_t i = 0; i < stats.samples.size(); ++i) {
                std::cout << (i ? ", " : "") << fmt_f(stats.samples[i], 9);
            }
            std::cout << "],\n";
        };
        std::cout << "  \"generated_at\": \"" << generated_at_utc() << "\",\n";
        const bool empirical_small_gpu = empirical_cold_verified && size_bytes >= (64ULL << 20)
            && device_type_name(props.deviceType) == "integrated_gpu";
        const bool cache_assisted = crossed_cache_knee || (!empirical_small_gpu && size_bytes < (256ULL << 20));
        std::cout << "  \"cache_assisted\": " << (cache_assisted ? "true" : "false") << ",\n";
        std::cout << "  \"empirical_cold_verified\": " << (empirical_cold_verified ? "true" : "false") << ",\n";
        std::cout << "  \"cache_knee_bytes\": " << (crossed_cache_knee ? size_bytes : 0) << ",\n";
        std::cout << "  \"cache_knee_small_us\": " << knee_small_us << ",\n";
        std::cout << "  \"cache_knee_large_us\": " << knee_large_us << ",\n";
        std::cout << "  \"backend\": \"vulkan\", \"validation_ok\": true,\n";
        std::cout << "  \"schema_version\": \"sandrunes.silicon_roof.v1\",\n";
        std::cout << "  \"units\": \"GB/s (1e9 B/s), GFLOP/s (1e9 FLOP/s), FLOP/B\",\n";
        std::cout << "  \"device\": {\n";
        std::cout << "    \"index\": " << args.device_idx << ",\n";
        std::cout << "    \"name\": \"" << json_escape(cstr_bounded(props.deviceName)) << "\",\n";
        std::cout << "    \"vendor_id\": " << props.vendorID << ",\n";
        std::cout << "    \"vendor\": \"" << vendor_name(props.vendorID) << "\",\n";
        std::cout << "    \"device_id\": " << props.deviceID << ",\n";
        std::cout << "    \"device_type\": \"" << device_type_name(props.deviceType) << "\",\n";
        std::cout << "    \"api_version\": \"" << version_str(props.apiVersion) << "\",\n";
        std::cout << "    \"driver_version\": \"" << json_escape(driver_version_str(props.vendorID, props.driverVersion)) << "\",\n";
        std::cout << "    \"driver_name\": \"" << json_escape(driver_name) << "\",\n";
        std::cout << "    \"driver_info\": \"" << json_escape(driver_info) << "\",\n";
        std::cout << "    \"device_uuid\": \"" << device_uuid << "\",\n";
        std::cout << "    \"timing_source\": \"" << (use_gpu_ts ? "gpu_timestamp" : "host_wall_clock") << "\",\n";
        std::cout << "    \"timestamp_period_ns\": " << fmt_f(reported_ts_period_ns, 6) << ",\n";
        std::cout << "    \"timestamp_valid_bits\": " << ts_valid_bits << ",\n";
        std::cout << "    \"device_local_total_bytes\": " << dev_local_total << ",\n";
        std::cout << "    \"device_local_available_bytes\": " << dev_local_avail << ",\n";
        std::cout << "    \"memory_budget_supported\": " << (mem_budget_used ? "true" : "false") << "\n";
        std::cout << "  },\n";
        std::cout << "  \"config\": {\n";
        std::cout << "    \"size_mib\": " << args.size_mib << ",\n";
        std::cout << "    \"size_bytes\": " << size_bytes << ",\n";
        std::cout << "    \"reps\": " << args.reps << ",\n";
        std::cout << "    \"warmup\": " << args.warmup << ",\n";
        std::cout << "    \"iters\": " << bench_iters << ",\n";
        std::cout << "    \"alloc_limit_bytes\": " << alloc_limit_bytes << ",\n";
        std::cout << "    \"requested_device_bytes\": " << requested_dev_bytes << "\n";
        std::cout << "  },\n";
        std::cout << "  \"checksums\": {\n";
        std::cout << "    \"fill_entropy\": " << cksum_fill << ",\n";
        std::cout << "    \"stream_read_uvec4\": " << cksum_read << ",\n";
        std::cout << "    \"stream_read_unroll4\": " << cksum_read_unroll4 << ",\n";
        std::cout << "    \"stream_copy_uvec4\": " << cksum_copy << ",\n";
        std::cout << "    \"strided_qblock_read\": " << cksum_strided_xor << ",\n";
        std::cout << "    \"fma_intensity_sweep\": " << cksum_fma_xor << "\n";
        std::cout << "  },\n";
        std::cout << "  \"stream_read_uvec4\": {\n";
        std::cout << "    \"bytes\": " << size_bytes << ",\n";
        emit_samples(st_read);
        std::cout << "    \"median_us\": " << fmt_f(st_read.median_us, 4) << ",\n";
        std::cout << "    \"iqr_us\": " << fmt_f(st_read.iqr_us, 4) << ",\n";
        std::cout << "    \"p95_us\": " << fmt_f(st_read.p95_us, 4) << ",\n";
        std::cout << "    \"gbs\": " << fmt_f(stream_read_gbs, 6) << "\n";
        std::cout << "  },\n";
        std::cout << "  \"stream_read_unroll4\": {\n";
        std::cout << "    \"bytes\": " << size_bytes << ",\n";
        emit_samples(st_read_unroll4);
        std::cout << "    \"median_us\": " << fmt_f(st_read_unroll4.median_us, 4) << ",\n";
        std::cout << "    \"iqr_us\": " << fmt_f(st_read_unroll4.iqr_us, 4) << ",\n";
        std::cout << "    \"p95_us\": " << fmt_f(st_read_unroll4.p95_us, 4) << ",\n";
        std::cout << "    \"gbs\": " << fmt_f(stream_read_unroll4_gbps, 6) << "\n";
        std::cout << "  },\n";
        std::cout << "  \"stream_copy_uvec4\": {\n";
        std::cout << "    \"bytes\": " << copy_bytes << ",\n";
        emit_samples(st_copy);
        std::cout << "    \"median_us\": " << fmt_f(st_copy.median_us, 4) << ",\n";
        std::cout << "    \"iqr_us\": " << fmt_f(st_copy.iqr_us, 4) << ",\n";
        std::cout << "    \"p95_us\": " << fmt_f(st_copy.p95_us, 4) << ",\n";
        std::cout << "    \"gbs\": " << fmt_f(stream_copy_gbs, 6) << "\n";
        std::cout << "  },\n";
        std::cout << "  \"stream_read_gbs\": " << fmt_f(stream_read_gbs, 6) << ",\n";
        std::cout << "  \"stream_read_unroll4_gbps\": " << fmt_f(stream_read_unroll4_gbps, 6) << ",\n";
        std::cout << "  \"stream_copy_gbs\": " << fmt_f(stream_copy_gbs, 6) << ",\n";
        std::cout << "  \"empirical_dram_roof_gbps\": " << fmt_f(empirical_dram_roof_gbps, 6) << ",\n";
        std::cout << "  \"empirical_roof_source\": \"" << empirical_roof_source << "\",\n";
        std::cout << "  \"strided_modes\": {\n";
        for (size_t i = 0; i < strided_results.size(); ++i) {
            const auto& r = strided_results[i];
            std::cout << "    \"" << r.name << "\": {\n";
            std::cout << "      \"block_bytes\": " << r.block_bytes << ",\n";
            std::cout << "      \"num_rows\": " << r.num_rows << ",\n";
            std::cout << "      \"blocks_per_row\": " << r.blocks_per_row << ",\n";
            std::cout << "      \"logical_bytes\": " << r.logical_bytes << ",\n";
            std::cout << "      \"median_us\": " << fmt_f(r.stats.median_us, 4) << ",\n";
            std::cout << "      \"iqr_us\": " << fmt_f(r.stats.iqr_us, 4) << ",\n";
            std::cout << "      \"p95_us\": " << fmt_f(r.stats.p95_us, 4) << ",\n";
            std::cout << "      \"effective_gbs\": " << fmt_f(r.effective_gbs, 6) << ",\n";
            std::cout << "      \"layout_efficiency_pct\": " << fmt_f(r.efficiency_pct, 4) << "\n";
            std::cout << "    }" << (i + 1 < strided_results.size() ? "," : "") << "\n";
        }
        std::cout << "  },\n";
        std::cout << "  \"layout_efficiency_pct\": {\n";
        for (size_t i = 0; i < strided_results.size(); ++i) {
            const auto& r = strided_results[i];
            std::cout << "    \"" << r.name << "\": " << fmt_f(r.efficiency_pct, 4)
                      << (i + 1 < strided_results.size() ? "," : "") << "\n";
        }
        std::cout << "  },\n";
        std::cout << "  \"sb8_vs_aos18_ratio\": " << fmt_f(sb8_vs_aos18, 6) << ",\n";
        std::cout << "  \"sb8_vs_aos34_ratio\": " << fmt_f(sb8_vs_aos34, 6) << ",\n";
        std::cout << "  \"fma_sweep\": [\n";
        for (size_t i = 0; i < fma_results.size(); ++i) {
            const auto& f = fma_results[i];
            std::cout << "    {\n";
            std::cout << "      \"flops_per_byte\": " << f.flops_per_byte << ",\n";
            std::cout << "      \"bytes\": " << f.bytes << ",\n";
            std::cout << "      \"flops\": " << f.flops << ",\n";
            emit_samples(f.stats);
            std::cout << "      \"median_us\": " << fmt_f(f.stats.median_us, 4) << ",\n";
            std::cout << "      \"iqr_us\": " << fmt_f(f.stats.iqr_us, 4) << ",\n";
            std::cout << "      \"p95_us\": " << fmt_f(f.stats.p95_us, 4) << ",\n";
            std::cout << "      \"achieved_gbs\": " << fmt_f(f.achieved_gbs, 6) << ",\n";
            std::cout << "      \"achieved_gflops\": " << fmt_f(f.achieved_gflops, 6) << "\n";
            std::cout << "    }" << (i + 1 < fma_results.size() ? "," : "") << "\n";
        }
        std::cout << "  ],\n";
        std::cout << "  \"peak_fp32_gflops\": " << fmt_f(peak_fp32_gflops, 6) << ",\n";
        std::cout << "  \"ridge_flop_per_byte\": " << fmt_f(ridge_flop_per_byte, 6) << "\n";
        std::cout << "}\n";
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "vk_roof_probe error: %s\n", exc.what());
        return 1;
    }
}
