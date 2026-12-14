// Standalone zero-header Vulkan 1.1+ true-silicon memory roof & compute-intensity probe.
// Dynamically loads libvulkan at runtime via dlopen() and enforces strict VRAM budget guards.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// =============================================================================
// Minimal Vulkan 1.1/1.2/1.3 C ABI (LP64 POSIX, zero external header dependencies)
// =============================================================================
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

struct VkApi {
    void* lib = nullptr;
    VkResult (*vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;
    void (*vkDestroyInstance)(VkInstance, const void*) = nullptr;
    void* (*vkGetInstanceProcAddr)(VkInstance, const char*) = nullptr;
    VkResult (*vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*) = nullptr;
    void (*vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*) = nullptr;
    void (*vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*) = nullptr;
    void (*vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*) = nullptr;
    VkResult (*vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*) = nullptr;
    void (*vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2*) = nullptr;
    void (*vkGetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*) = nullptr;
    VkResult (*vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*) = nullptr;
    void (*vkDestroyDevice)(VkDevice, const void*) = nullptr;
    void (*vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
    VkResult (*vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
    void (*vkDestroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
    void (*vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
    VkResult (*vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
    void (*vkFreeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
    VkResult (*vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = nullptr;
    VkResult (*vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**) = nullptr;
    void (*vkUnmapMemory)(VkDevice, VkDeviceMemory) = nullptr;
    VkResult (*vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*) = nullptr;
    void (*vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
    VkResult (*vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*) = nullptr;
    void (*vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
    VkResult (*vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*) = nullptr;
    void (*vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
    VkResult (*vkCreateComputePipelines)(VkDevice, void*, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*) = nullptr;
    void (*vkDestroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
    VkResult (*vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*) = nullptr;
    void (*vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*) = nullptr;
    VkResult (*vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*) = nullptr;
    void (*vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*) = nullptr;
    VkResult (*vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*) = nullptr;
    void (*vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
    VkResult (*vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) = nullptr;
    VkResult (*vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*) = nullptr;
    VkResult (*vkEndCommandBuffer)(VkCommandBuffer) = nullptr;
    void (*vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline) = nullptr;
    void (*vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
    void (*vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*) = nullptr;
    void (*vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
    void (*vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*) = nullptr;
    void (*vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t) = nullptr;
    void (*vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*) = nullptr;
    void (*vkCmdResetQueryPool)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) = nullptr;
    void (*vkCmdWriteTimestamp)(VkCommandBuffer, VkFlags, VkQueryPool, uint32_t) = nullptr;
    VkResult (*vkCreateQueryPool)(VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*) = nullptr;
    void (*vkDestroyQueryPool)(VkDevice, VkQueryPool, const void*) = nullptr;
    VkResult (*vkGetQueryPoolResults)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkFlags) = nullptr;
    VkResult (*vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*) = nullptr;
    void (*vkDestroyFence)(VkDevice, VkFence, const void*) = nullptr;
    VkResult (*vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) = nullptr;
    VkResult (*vkResetFences)(VkDevice, uint32_t, const VkFence*) = nullptr;
    VkResult (*vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) = nullptr;
    VkResult (*vkQueueWaitIdle)(VkQueue) = nullptr;

    template <typename Fn>
    void load(Fn& out, const char* sym) {
        out = reinterpret_cast<Fn>(dlsym(lib, sym));
        if (!out) {
            throw std::runtime_error(std::string("dlsym failed for ") + sym);
        }
    }

    void init_global() {
        const char* candidates[] = {
            "libvulkan.so.1",
            "libvulkan.so",
            "libvulkan.1.dylib",
            "libMoltenVK.dylib",
        };
        std::string last_err;
        for (const char* name : candidates) {
            lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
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
        load(vkCreateInstance, "vkCreateInstance");
        load(vkDestroyInstance, "vkDestroyInstance");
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

struct TimingStats {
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

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c >= 0x7f) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out += char(c);
                }
        }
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

static GpuBuf create_buf(
    VkApi& vk, VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
    VkDeviceSize size, VkFlags usage, VkFlags mem_flags, bool allow_host_fallback
) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size, usage, 0, 0, nullptr};
    GpuBuf out;
    out.logical_size = size;
    VK_TRY(vk.vkCreateBuffer(dev, &bi, nullptr, &out.buf));
    VkMemoryRequirements mr{};
    vk.vkGetBufferMemoryRequirements(dev, out.buf, &mr);
    out.alloc_size = mr.size;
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
        vk.vkDestroyBuffer(dev, out.buf, nullptr);
        throw std::runtime_error("No compatible Vulkan memory type for requested flags");
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
    VK_TRY(vk.vkAllocateMemory(dev, &mai, nullptr, &out.mem));
    VK_TRY(vk.vkBindBufferMemory(dev, out.buf, out.mem, 0));
    return out;
}

static void destroy_buf(VkApi& vk, VkDevice dev, GpuBuf& b) {
    if (b.buf) vk.vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vk.vkFreeMemory(dev, b.mem, nullptr);
    b = {};
}

static BuiltPipeline load_compute_pipeline(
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

    BuiltPipeline bp{};
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, code.data()};
    VK_TRY(vk.vkCreateShaderModule(dev, &smci, nullptr, &bp.module));

    VkPipelineShaderStageCreateInfo ssci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        nullptr,
        0,
        VK_SHADER_STAGE_COMPUTE_BIT,
        bp.module,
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
    VK_TRY(vk.vkCreateComputePipelines(dev, nullptr, 1, &cpci, nullptr, &bp.pipeline));
    return bp;
}

static void destroy_pipeline(VkApi& vk, VkDevice dev, BuiltPipeline& bp) {
    if (bp.pipeline) vk.vkDestroyPipeline(dev, bp.pipeline, nullptr);
    if (bp.module) vk.vkDestroyShaderModule(dev, bp.module, nullptr);
    bp = {};
}

static uint32_t read_sink_xor(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    const GpuBuf& sink_dev, const GpuBuf& sink_stg, size_t sink_bytes
) {
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    VkBufferCopy copy{0, 0, sink_bytes};
    vk.vkCmdCopyBuffer(cmd, sink_dev.buf, sink_stg.buf, 1, &copy);
    VK_TRY(vk.vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));

    void* ptr = nullptr;
    VK_TRY(vk.vkMapMemory(dev, sink_stg.mem, 0, sink_bytes, 0, &ptr));
    const uint32_t* words = reinterpret_cast<const uint32_t*>(ptr);
    size_t n_words = sink_bytes / sizeof(uint32_t);
    uint32_t xr = 0;
    for (size_t i = 0; i < n_words; ++i) {
        xr ^= words[i];
    }
    vk.vkUnmapMemory(dev, sink_stg.mem);
    return xr;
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

static double dispatch_timed_us(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    VkQueryPool qp, bool use_gpu_ts, uint64_t ts_mask, float ts_period_ns,
    VkPipelineLayout layout, VkPipeline pipe, VkDescriptorSet ds,
    const RoofPushConstants& pc, uint32_t wg_x, int iters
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

    if (use_gpu_ts) {
        uint64_t ts[2] = {0, 0};
        VK_TRY(vk.vkGetQueryPoolResults(
            dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        uint64_t delta = (ts[1] - ts[0]) & ts_mask;
        if (delta > 0) {
            double ns = double(delta) * double(ts_period_ns);
            return (ns / 1000.0) / double(iters);
        }
    }
    double wall_us = std::chrono::duration<double, std::micro>(wall1 - wall0).count();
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
    uint32_t cksum = read_sink_xor(vk, dev, q, cmd, fence, sink_dev, sink_stg, sink_bytes);
    if (cksum == 0u) {
        throw std::runtime_error("Kernel checksum returned 0 (possible dead-code elimination or unexecuted dispatch)");
    }
    *out_checksum = cksum;
    return summarize_samples(std::move(samples));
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
            long v = std::stol(need_val("--device"));
            if (v < 0) throw std::runtime_error("--device must be >= 0");
            a.device_idx = uint32_t(v);
        } else if (arg == "--spv-dir") {
            a.spv_dir = need_val("--spv-dir");
        } else if (arg == "--size-mib") {
            long long v = std::stoll(need_val("--size-mib"));
            if (v < 4 || v > 2048) throw std::runtime_error("--size-mib must be in [4, 2048]");
            a.size_mib = uint64_t(v);
        } else if (arg == "--reps") {
            a.reps = std::stoi(need_val("--reps"));
            if (a.reps < 3 || a.reps > 200) throw std::runtime_error("--reps must be in [3, 200]");
        } else if (arg == "--warmup") {
            a.warmup = std::stoi(need_val("--warmup"));
            if (a.warmup < 0 || a.warmup > 50) throw std::runtime_error("--warmup must be in [0, 50]");
        } else if (arg == "--iters") {
            a.iters = std::stoi(need_val("--iters"));
            if (a.iters < 1 || a.iters > 64) throw std::runtime_error("--iters must be in [1, 64]");
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }
    if (a.spv_dir.empty()) {
        throw std::runtime_error("--spv-dir is required");
    }
    return a;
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
        VkInstanceCreateInfo ici{
            VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
        VkInstance inst = nullptr;
        VK_TRY(vk.vkCreateInstance(&ici, nullptr, &inst));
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
        for (const auto& ep : exts) {
            if (std::strcmp(ep.extensionName, "VK_KHR_driver_properties") == 0) {
                has_driver_props_ext = true;
            } else if (std::strcmp(ep.extensionName, "VK_EXT_memory_budget") == 0) {
                has_mem_budget_ext = true;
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
                if (drv_props.driverName[0] != '\0') {
                    driver_name = drv_props.driverName;
                }
                if (drv_props.driverInfo[0] != '\0') {
                    driver_info = drv_props.driverInfo;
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
        const bool use_gpu_ts = (ts_valid_bits > 0 && props.limits.timestampPeriod > 0.0f);
        const uint64_t ts_mask = (ts_valid_bits >= 64)
            ? ~0ULL
            : ((ts_valid_bits > 0) ? ((1ULL << ts_valid_bits) - 1ULL) : 0ULL);

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf_idx, 1, &q_prio};
        VkDeviceCreateInfo dci{
            VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &dqci, 0, nullptr, 0, nullptr, nullptr};
        VkDevice dev = nullptr;
        VK_TRY(vk.vkCreateDevice(pd, &dci, nullptr, &dev));

        VkQueue q = nullptr;
        vk.vkGetDeviceQueue(dev, qf_idx, 0, &q);

        // Allocate device buffers: src (size_bytes), dst (size_bytes), sink_dev + sink_stg.
        const VkFlags dev_usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        GpuBuf buf_src = create_buf(vk, dev, mp, size_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        GpuBuf buf_dst = create_buf(vk, dev, mp, size_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        GpuBuf buf_sink = create_buf(
            vk, dev, mp, sink_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        GpuBuf buf_sink_stg = create_buf(
            vk,
            dev,
            mp,
            sink_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            false);

        // Descriptor layout with 3 storage buffers shared cleanly across all 5 probe shaders.
        std::array<VkDescriptorSetLayoutBinding, 3> bindings{{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo dslci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, uint32_t(bindings.size()), bindings.data()};
        VkDescriptorSetLayout dsl = nullptr;
        VK_TRY(vk.vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RoofPushConstants)};
        VkPipelineLayoutCreateInfo plci{
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        VkPipelineLayout pipe_layout = nullptr;
        VK_TRY(vk.vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout));

        VkDescriptorPoolSize dp_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &dp_size};
        VkDescriptorPool dpool = nullptr;
        VK_TRY(vk.vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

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
        VkCommandPool cpool = nullptr;
        VK_TRY(vk.vkCreateCommandPool(dev, &cpci, nullptr, &cpool));

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool, 0, 1};
        VkCommandBuffer cmd = nullptr;
        VK_TRY(vk.vkAllocateCommandBuffers(dev, &cbai, &cmd));

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        VkFence fence = nullptr;
        VK_TRY(vk.vkCreateFence(dev, &fci, nullptr, &fence));

        VkQueryPool qp = nullptr;
        if (use_gpu_ts) {
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
            VK_TRY(vk.vkCreateQueryPool(dev, &qpci, nullptr, &qp));
        }

        BuiltPipeline p_fill = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/fill_entropy.spv");
        BuiltPipeline p_read = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/stream_read_uvec4.spv");
        BuiltPipeline p_copy = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/stream_copy_uvec4.spv");
        BuiltPipeline p_strided = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/strided_qblock_read.spv");
        BuiltPipeline p_fma = load_compute_pipeline(vk, dev, pipe_layout, args.spv_dir + "/fma_intensity_sweep.spv");

        const uint32_t max_wg_x = std::max<uint32_t>(1u, std::min<uint32_t>(65535u, props.limits.maxComputeWorkGroupCount[0]));

        // Initialize src buffer with high-entropy finite FP32 values in [0.5, 1.0) to defeat memory compression.
        uint32_t cksum_fill = 0;
        {
            uint32_t n_words = uint32_t(size_bytes / 4ULL);
            uint32_t wg_x = std::min<uint32_t>(max_wg_x, std::max<uint32_t>(1u, (n_words + 1023u) / 1024u));
            RoofPushConstants pc{n_words, 0, 0, 0, 0x9e3779b9u, 0.0f, 0.0f, 0.0f};
            clear_sink(vk, dev, q, cmd, fence, buf_sink, sink_bytes);
            (void)dispatch_timed_us(
                vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
                pipe_layout, p_fill.pipeline, dsets[0], pc, wg_x, 1);
            cksum_fill = read_sink_xor(vk, dev, q, cmd, fence, buf_sink, buf_sink_stg, sink_bytes);
            if (cksum_fill == 0u) {
                throw std::runtime_error("fill_entropy produced zero checksum");
            }
        }

        // Control 1: Raw contiguous uvec4 streaming read roof.
        uint32_t cksum_read = 0;
        const uint64_t n_uvec4 = size_bytes / 16ULL;
        const uint32_t wg_stream = std::min<uint32_t>(max_wg_x, std::max<uint32_t>(1u, uint32_t(n_uvec4 / 1024ULL)));
        RoofPushConstants pc_read{uint32_t(n_uvec4), 0, 0, 0, 1u, 0.0f, 0.0f, 0.0f};
        TimingStats st_read = benchmark_kernel(
            vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
            pipe_layout, p_read.pipeline, dsets[0], pc_read, wg_stream, args.warmup, args.reps, args.iters,
            buf_sink, buf_sink_stg, sink_bytes, &cksum_read);
        const double stream_read_gbs = (double(size_bytes) / st_read.median_us) / 1000.0;

        // Control 2: Raw contiguous uvec4 streaming copy roof (read src + write dst = 2 * size_bytes).
        uint32_t cksum_copy = 0;
        const uint64_t copy_bytes = 2ULL * size_bytes;
        RoofPushConstants pc_copy{uint32_t(n_uvec4), 0, 0, 0, 1u, 0.0f, 0.0f, 0.0f};
        TimingStats st_copy = benchmark_kernel(
            vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
            pipe_layout, p_copy.pipeline, dsets[0], pc_copy, wg_stream, args.warmup, args.reps, args.iters,
            buf_sink, buf_sink_stg, sink_bytes, &cksum_copy);
        const double stream_copy_gbs = (double(copy_bytes) / st_copy.median_us) / 1000.0;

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
        uint32_t cksum_strided_xor = 0;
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
                pipe_layout, p_strided.pipeline, dsets[1], pc_s, wg_s, args.warmup, args.reps, args.iters,
                buf_sink, buf_sink_stg, sink_bytes, &ck);
            cksum_strided_xor ^= ck;
            double eff_gbs = (double(logical_bytes) / st.median_us) / 1000.0;
            double eff_pct = (eff_gbs / stream_read_gbs) * 100.0;
            strided_results.push_back({
                sp.name, sp.block_bytes, num_rows, blocks_per_row, logical_bytes, st, eff_gbs, eff_pct});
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
        uint32_t cksum_fma_xor = 0;
        double peak_fp32_gflops = 0.0;
        for (uint32_t fpb : fma_intensities) {
            uint64_t total_flops = size_bytes * uint64_t(fpb);
            RoofPushConstants pc_f{uint32_t(n_quad_vec4), fpb, 0u, 0u, 1u, 0.999999f, 1e-6f, 0.0f};
            uint32_t ck = 0;
            TimingStats st = benchmark_kernel(
                vk, dev, q, cmd, fence, qp, use_gpu_ts, ts_mask, props.limits.timestampPeriod,
                pipe_layout, p_fma.pipeline, dsets[0], pc_f, wg_fma, args.warmup, args.reps, args.iters,
                buf_sink, buf_sink_stg, sink_bytes, &ck);
            cksum_fma_xor ^= ck;
            double gbs = (double(size_bytes) / st.median_us) / 1000.0;
            double gflops = (double(total_flops) / st.median_us) / 1000.0;
            peak_fp32_gflops = std::max(peak_fp32_gflops, gflops);
            fma_results.push_back({fpb, size_bytes, total_flops, st, gbs, gflops});
        }
        const double ridge_flop_per_byte = peak_fp32_gflops / stream_read_gbs;

        const double sb8_gbs = strided_results[0].effective_gbs;
        const double aos18_gbs = strided_results[1].effective_gbs;
        const double aos34_gbs = strided_results[2].effective_gbs;
        const double sb8_vs_aos18 = sb8_gbs / aos18_gbs;
        const double sb8_vs_aos34 = sb8_gbs / aos34_gbs;

        // Emit strict machine-readable JSON.
        std::cout << "{\n";
        std::cout << "  \"schema_version\": \"sandrunes.silicon_roof.v1\",\n";
        std::cout << "  \"units\": \"GB/s (1e9 B/s), GFLOP/s (1e9 FLOP/s), FLOP/B\",\n";
        std::cout << "  \"device\": {\n";
        std::cout << "    \"index\": " << args.device_idx << ",\n";
        std::cout << "    \"name\": \"" << json_escape(props.deviceName) << "\",\n";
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
        std::cout << "    \"timestamp_period_ns\": " << fmt_f(double(props.limits.timestampPeriod), 6) << ",\n";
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
        std::cout << "    \"iters\": " << args.iters << ",\n";
        std::cout << "    \"alloc_limit_bytes\": " << alloc_limit_bytes << ",\n";
        std::cout << "    \"requested_device_bytes\": " << requested_dev_bytes << "\n";
        std::cout << "  },\n";
        std::cout << "  \"checksums\": {\n";
        std::cout << "    \"fill_entropy\": " << cksum_fill << ",\n";
        std::cout << "    \"stream_read_uvec4\": " << cksum_read << ",\n";
        std::cout << "    \"stream_copy_uvec4\": " << cksum_copy << ",\n";
        std::cout << "    \"strided_qblock_read\": " << cksum_strided_xor << ",\n";
        std::cout << "    \"fma_intensity_sweep\": " << cksum_fma_xor << "\n";
        std::cout << "  },\n";
        std::cout << "  \"stream_read_uvec4\": {\n";
        std::cout << "    \"bytes\": " << size_bytes << ",\n";
        std::cout << "    \"median_us\": " << fmt_f(st_read.median_us, 4) << ",\n";
        std::cout << "    \"iqr_us\": " << fmt_f(st_read.iqr_us, 4) << ",\n";
        std::cout << "    \"p95_us\": " << fmt_f(st_read.p95_us, 4) << ",\n";
        std::cout << "    \"gbs\": " << fmt_f(stream_read_gbs, 6) << "\n";
        std::cout << "  },\n";
        std::cout << "  \"stream_copy_uvec4\": {\n";
        std::cout << "    \"bytes\": " << copy_bytes << ",\n";
        std::cout << "    \"median_us\": " << fmt_f(st_copy.median_us, 4) << ",\n";
        std::cout << "    \"iqr_us\": " << fmt_f(st_copy.iqr_us, 4) << ",\n";
        std::cout << "    \"p95_us\": " << fmt_f(st_copy.p95_us, 4) << ",\n";
        std::cout << "    \"gbs\": " << fmt_f(stream_copy_gbs, 6) << "\n";
        std::cout << "  },\n";
        std::cout << "  \"stream_read_gbs\": " << fmt_f(stream_read_gbs, 6) << ",\n";
        std::cout << "  \"stream_copy_gbs\": " << fmt_f(stream_copy_gbs, 6) << ",\n";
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

        destroy_pipeline(vk, dev, p_fma);
        destroy_pipeline(vk, dev, p_strided);
        destroy_pipeline(vk, dev, p_copy);
        destroy_pipeline(vk, dev, p_read);
        destroy_pipeline(vk, dev, p_fill);
        if (qp) vk.vkDestroyQueryPool(dev, qp, nullptr);
        vk.vkDestroyFence(dev, fence, nullptr);
        vk.vkDestroyCommandPool(dev, cpool, nullptr);
        vk.vkDestroyDescriptorPool(dev, dpool, nullptr);
        vk.vkDestroyPipelineLayout(dev, pipe_layout, nullptr);
        vk.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        destroy_buf(vk, dev, buf_sink_stg);
        destroy_buf(vk, dev, buf_sink);
        destroy_buf(vk, dev, buf_dst);
        destroy_buf(vk, dev, buf_src);
        vk.vkDestroyDevice(dev, nullptr);
        vk.vkDestroyInstance(inst, nullptr);
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "vk_roof_probe error: %s\n", exc.what());
        return 1;
    }
}
