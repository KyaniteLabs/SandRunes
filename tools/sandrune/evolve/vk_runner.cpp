// Standalone zero-header Vulkan 1.3 compute runner & ABBA hardware bench for Sandrune-Evolve.
// Loads Vulkan dynamically via dlopen() (POSIX) or LoadLibraryA() (Windows) and enforces strict VRAM allocation guards.

#include <algorithm>
#include <array>
#include <cctype>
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
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

// =============================================================================
// Minimal Vulkan 1.3 C ABI (64-bit LP64/LLP64, zero external header dependencies)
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
constexpr uint32_t VK_API_VERSION_1_3 = (0u << 29) | (1u << 22) | (3u << 12) | 0u;
constexpr uint32_t VK_API_VERSION_1_1 = (1u << 22) | (1u << 12);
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
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES = 49;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES = 51;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = 53;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES = 1000225000;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = 1000225001;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES = 1000225002;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR = 1000269000;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR = 1000269001;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR = 1000269002;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR = 1000269003;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR = 1000269004;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000;

constexpr uint32_t VK_QUEUE_COMPUTE_BIT = 0x00000002;
constexpr uint32_t VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002;
constexpr uint32_t VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020;
constexpr uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1;
constexpr uint32_t VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR = 0x00000040;
constexpr uint32_t VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT = 0x00000002;
constexpr uint32_t VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002;
constexpr uint32_t VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001;
constexpr uint32_t VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT = 0x00000004;
constexpr uint32_t VK_QUERY_TYPE_TIMESTAMP = 2;
constexpr uint32_t VK_QUERY_RESULT_64_BIT = 0x00000001;
constexpr uint32_t VK_QUERY_RESULT_WAIT_BIT = 0x00000002;
constexpr uint32_t VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800;
constexpr uint32_t VK_PIPELINE_STAGE_ALL_COMMANDS_BIT = 0x00010000;
constexpr uint32_t VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000;
constexpr uint32_t VK_ACCESS_SHADER_WRITE_BIT = 0x00000040;
constexpr uint32_t VK_ACCESS_SHADER_READ_BIT = 0x00000020;
constexpr uint32_t VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000;
constexpr uint32_t VK_ACCESS_TRANSFER_READ_BIT = 0x00000800;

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

struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};

struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
};

struct VkPhysicalDeviceFeatures { VkBool32 f[55]; };
struct VkPhysicalDeviceFeatures2 {
    VkStructureType sType;
    void* pNext;
    VkPhysicalDeviceFeatures features;
};

struct VkPhysicalDeviceVulkan11Features {
    VkStructureType sType;
    void* pNext;
    VkBool32 storageBuffer16BitAccess, uniformAndStorageBuffer16BitAccess, storagePushConstant16, storageInputOutput16;
    VkBool32 multiview, multiviewGeometryShader, multiviewTessellationShader;
    VkBool32 variablePointersStorageBuffer, variablePointers;
    VkBool32 protectedMemory, samplerYcbcrConversion, shaderDrawParameters;
};

struct VkPhysicalDeviceVulkan12Features {
    VkStructureType sType;
    void* pNext;
    VkBool32 samplerMirrorClampToEdge, drawIndirectCount, storageBuffer8BitAccess, uniformAndStorageBuffer8BitAccess;
    VkBool32 storagePushConstant8, shaderBufferInt64Atomics, shaderSharedInt64Atomics, shaderFloat16, shaderInt8;
    VkBool32 descriptorIndexing, shaderInputAttachmentArrayDynamicIndexing, shaderUniformTexelBufferArrayDynamicIndexing;
    VkBool32 shaderStorageTexelBufferArrayDynamicIndexing, shaderUniformBufferArrayNonUniformIndexing, shaderSampledImageArrayNonUniformIndexing;
    VkBool32 shaderStorageBufferArrayNonUniformIndexing, shaderStorageImageArrayNonUniformIndexing, shaderInputAttachmentArrayNonUniformIndexing;
    VkBool32 shaderUniformTexelBufferArrayNonUniformIndexing, shaderStorageTexelBufferArrayNonUniformIndexing;
    VkBool32 descriptorBindingUniformBufferUpdateAfterBind, descriptorBindingSampledImageUpdateAfterBind, descriptorBindingStorageImageUpdateAfterBind;
    VkBool32 descriptorBindingStorageBufferUpdateAfterBind, descriptorBindingUniformTexelBufferUpdateAfterBind, descriptorBindingStorageTexelBufferUpdateAfterBind;
    VkBool32 descriptorBindingUpdateUnusedWhilePending, descriptorBindingPartiallyBound, descriptorBindingVariableDescriptorCount;
    VkBool32 runtimeDescriptorArray, samplerFilterMinmax, scalarBlockLayout, imagelessFramebuffer, uniformBufferStandardLayout;
    VkBool32 shaderSubgroupExtendedTypes, separateDepthStencilLayouts, hostQueryReset, timelineSemaphore, bufferDeviceAddress;
    VkBool32 bufferDeviceAddressCaptureReplay, bufferDeviceAddressMultiDevice, vulkanMemoryModel, vulkanMemoryModelDeviceScope;
    VkBool32 vulkanMemoryModelAvailabilityVisibilityChains, shaderOutputViewportIndex, shaderOutputLayer, subgroupBroadcastDynamicId;
};

struct VkPhysicalDeviceVulkan13Features {
    VkStructureType sType;
    void* pNext;
    VkBool32 robustImageAccess, inlineUniformBlock, descriptorBindingInlineUniformBlockUpdateAfterBind;
    VkBool32 pipelineCreationCacheControl, privateData, shaderDemoteToHelperInvocation, shaderTerminateInvocation;
    VkBool32 subgroupSizeControl, computeFullSubgroups, synchronization2, textureCompressionASTC_HDR, shaderZeroInitializeWorkgroupMemory;
    VkBool32 dynamicRendering, shaderIntegerDotProduct, maintenance4;
};

struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    VkStructureType sType;
    void* pNext;
    VkBool32 cooperativeMatrix;
    VkBool32 cooperativeMatrixRobustBufferAccess;
};

struct VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
    VkStructureType sType;
    void* pNext;
    VkBool32 pipelineExecutableInfo;
};

struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    VkStructureType sType;
    void* pNext;
    uint32_t requiredSubgroupSize;
};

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

struct VkSpecializationMapEntry {
    uint32_t constantID;
    uint32_t offset;
    size_t size;
};

struct VkSpecializationInfo {
    uint32_t mapEntryCount;
    const VkSpecializationMapEntry* pMapEntries;
    size_t dataSize;
    const void* pData;
};

struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t stage;
    VkShaderModule module;
    const char* pName;
    const VkSpecializationInfo* pSpecializationInfo;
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

struct VkPipelineInfoKHR {
    VkStructureType sType;
    const void* pNext;
    VkPipeline pipeline;
};

struct VkPipelineExecutablePropertiesKHR {
    VkStructureType sType;
    void* pNext;
    VkFlags stages;
    char name[256];
    char description[256];
    uint32_t subgroupSize;
};

struct VkPipelineExecutableInfoKHR {
    VkStructureType sType;
    const void* pNext;
    VkPipeline pipeline;
    uint32_t executableIndex;
};

union VkPipelineExecutableStatisticValueKHR {
    VkBool32 b32;
    int64_t i64;
    uint64_t u64;
    double f64;
};

struct VkPipelineExecutableStatisticKHR {
    VkStructureType sType;
    void* pNext;
    char name[256];
    char description[256];
    uint32_t format;
    VkPipelineExecutableStatisticValueKHR value;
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

// Function pointer table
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
    void (VKAPI_PTR *vkGetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*) = nullptr;
    void (VKAPI_PTR *vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*) = nullptr;
    void (VKAPI_PTR *vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*) = nullptr;
    VkResult (VKAPI_PTR *vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*) = nullptr;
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
    VkResult (VKAPI_PTR *vkGetPipelineExecutablePropertiesKHR)(VkDevice, const VkPipelineInfoKHR*, uint32_t*, VkPipelineExecutablePropertiesKHR*) = nullptr;
    VkResult (VKAPI_PTR *vkGetPipelineExecutableStatisticsKHR)(VkDevice, const VkPipelineExecutableInfoKHR*, uint32_t*, VkPipelineExecutableStatisticKHR*) = nullptr;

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
                if (lib) break;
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
                if (lib) break;
                const char* err = dlerror();
                if (err) last_err = err;
            }
            if (!lib) throw std::runtime_error(std::string("dlopen Vulkan loader failed: ") + last_err);
        }
#endif
        load(vkCreateInstance, "vkCreateInstance");
        load(vkDestroyInstance, "vkDestroyInstance");
        load(vkEnumerateInstanceExtensionProperties, "vkEnumerateInstanceExtensionProperties");
        load(vkGetInstanceProcAddr, "vkGetInstanceProcAddr");
        load(vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices");
        load(vkGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties");
        load(vkGetPhysicalDeviceFeatures2, "vkGetPhysicalDeviceFeatures2");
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
        vkGetPipelineExecutablePropertiesKHR = reinterpret_cast<decltype(vkGetPipelineExecutablePropertiesKHR)>(
            vkGetInstanceProcAddr(inst, "vkGetPipelineExecutablePropertiesKHR"));
        vkGetPipelineExecutableStatisticsKHR = reinterpret_cast<decltype(vkGetPipelineExecutableStatisticsKHR)>(
            vkGetInstanceProcAddr(inst, "vkGetPipelineExecutableStatisticsKHR"));
    }
};

#define VK_TRY(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) { throw std::runtime_error(std::string("Vulkan error ") + std::to_string(_r) + " at line " + std::to_string(__LINE__)); } } while(0)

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

// =============================================================================
// IEEE-754 Half + GGML Quantization Layouts (exact match to ggml-common.h / types.glsl)
// =============================================================================
static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t m = (mant >> shift) + ((mant & round_bit) && ((mant & (round_bit - 1)) || ((mant >> shift) & 1)));
        return uint16_t(sign | m);
    }
    if (exp >= 31) return uint16_t(sign | 0x7bffu);
    uint32_t round_bit = 0x1000u;
    uint32_t m = mant >> 13;
    if ((mant & round_bit) && ((mant & (round_bit - 1)) || (m & 1))) {
        m++;
        if (m == 0x400u) { m = 0; exp++; if (exp >= 31) return uint16_t(sign | 0x7bffu); }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (m & 0x3ffu));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = std::ldexp(float(mant), -24);
            return (sign ? -v : v);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

#pragma pack(push, 1)
struct BlockQ4_0 { uint16_t d; uint8_t qs[16]; }; // 18 B, 32 weights
struct BlockQ8_0 { uint16_t d; int8_t qs[32]; };  // 34 B, 32 weights
struct BlockQ2_K { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; }; // 84 B, 256 weights
struct BlockQ3_K { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; }; // 110 B, 256 weights
struct BlockQ4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; }; // 144 B, 256 weights
struct BlockQ5_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; }; // 176 B, 256 weights
struct BlockQ6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; }; // 210 B, 256 weights
struct BlockIQ4_XS { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; }; // 136 B, 256 weights
struct BlockQ8_1x4 { uint16_t ds[8]; int8_t qs[128]; }; // 144 B, 128 weights (4 x (d,s), then 4 x 32 qs)
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18);
static_assert(sizeof(BlockQ8_0) == 34);
static_assert(sizeof(BlockQ2_K) == 84);
static_assert(sizeof(BlockQ3_K) == 110);
static_assert(sizeof(BlockQ4_K) == 144);
static_assert(sizeof(BlockQ5_K) == 176);
static_assert(sizeof(BlockQ6_K) == 210);
static_assert(sizeof(BlockIQ4_XS) == 136);
static_assert(sizeof(BlockQ8_1x4) == 144);

static constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static void dequant_row(const std::string& qtype, const uint8_t* row_ptr, int K, std::vector<double>& out) {
    if (K <= 0) {
        throw std::runtime_error("Invalid K <= 0 in dequant_row");
    }
    out.resize(size_t(K));
    if (qtype == "f32") {
        for (int i = 0; i < K; ++i) {
            float value;
            std::memcpy(&value, row_ptr + size_t(i) * sizeof(value), sizeof(value));
            out[i] = double(value);
        }
    } else if (qtype == "f16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row_ptr);
        for (int i = 0; i < K; ++i) out[i] = double(f16_to_f32(p[i]));
    } else if (qtype == "q4_0") {
        const BlockQ4_0* b = reinterpret_cast<const BlockQ4_0*>(row_ptr);
        for (int ib = 0; ib < K / 32; ++ib) {
            double d = double(f16_to_f32(b[ib].d));
            for (int j = 0; j < 16; ++j) {
                out[ib * 32 + j]      = (double(b[ib].qs[j] & 0xF) - 8.0) * d;
                out[ib * 32 + j + 16] = (double(b[ib].qs[j] >> 4)  - 8.0) * d;
            }
        }
    } else if (qtype == "q8_0") {
        const BlockQ8_0* b = reinterpret_cast<const BlockQ8_0*>(row_ptr);
        for (int ib = 0; ib < K / 32; ++ib) {
            double d = double(f16_to_f32(b[ib].d));
            for (int j = 0; j < 32; ++j) out[ib * 32 + j] = double(b[ib].qs[j]) * d;
        }
    } else if (qtype == "q2_K") {
        if (K <= 0 || (K % 256) != 0) {
            throw std::runtime_error("K must be positive and divisible by 256 for q2_K");
        }
        const BlockQ2_K* b = reinterpret_cast<const BlockQ2_K*>(row_ptr);
        for (int ib = 0; ib < K / 256; ++ib) {
            const double d = double(f16_to_f32(b[ib].d));
            const double dmin = double(f16_to_f32(b[ib].dmin));
            const uint8_t* q = b[ib].qs;
            int is = 0;
            int idx = ib * 256;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = b[ib].scales[is++];
                    double dl = d * double(sc & 0xFu);
                    double ml = dmin * double(sc >> 4u);
                    for (int l = 0; l < 16; ++l) {
                        out[idx++] = dl * double((q[l] >> shift) & 3u) - ml;
                    }
                    sc = b[ib].scales[is++];
                    dl = d * double(sc & 0xFu);
                    ml = dmin * double(sc >> 4u);
                    for (int l = 0; l < 16; ++l) {
                        out[idx++] = dl * double((q[l + 16] >> shift) & 3u) - ml;
                    }
                    shift += 2;
                }
                q += 32;
            }
        }
    } else if (qtype == "q3_K") {
        if (K <= 0 || (K % 256) != 0) {
            throw std::runtime_error("K must be positive and divisible by 256 for q3_K");
        }
        const BlockQ3_K* b = reinterpret_cast<const BlockQ3_K*>(row_ptr);
        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        for (int ib = 0; ib < K / 256; ++ib) {
            const double d_all = double(f16_to_f32(b[ib].d));
            const uint8_t* q = b[ib].qs;
            const uint8_t* hm = b[ib].hmask;
            uint8_t m = 1u;

            uint32_t aux[4] = {0, 0, 0, 0};
            std::memcpy(aux, b[ib].scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

            int is = 0;
            int idx = ib * 256;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    double dl = d_all * double(int(scales[is++]) - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int qv = int((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                        out[idx++] = dl * double(qv);
                    }
                    dl = d_all * double(int(scales[is++]) - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int qv = int((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                        out[idx++] = dl * double(qv);
                    }
                    shift += 2;
                    m = uint8_t(m << 1);
                }
                q += 32;
            }
        }
    } else if (qtype == "q4_K") {
        const BlockQ4_K* b = reinterpret_cast<const BlockQ4_K*>(row_ptr);
        for (int ib = 0; ib < K / 256; ++ib) {
            double d = double(f16_to_f32(b[ib].d));
            double dmin = double(f16_to_f32(b[ib].dmin));
            int is = 0;
            for (int n = 0; n < 4; ++n) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is++, b[ib].scales, &sc1, &m1);
                get_scale_min_k4(is++, b[ib].scales, &sc2, &m2);
                double d1 = d * sc1, mm1 = dmin * m1;
                double d2 = d * sc2, mm2 = dmin * m2;
                const uint8_t* q = b[ib].qs + n * 32;
                for (int l = 0; l < 32; ++l) {
                    out[ib * 256 + n * 64 + l]      = d1 * double(q[l] & 0xF) - mm1;
                    out[ib * 256 + n * 64 + l + 32] = d2 * double(q[l] >> 4)  - mm2;
                }
            }
        }
    } else if (qtype == "q5_K") {
        const BlockQ5_K* b = reinterpret_cast<const BlockQ5_K*>(row_ptr);
        for (int ib = 0; ib < K / 256; ++ib) {
            double d = double(f16_to_f32(b[ib].d));
            double dmin = double(f16_to_f32(b[ib].dmin));
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int n = 0; n < 4; ++n) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is++, b[ib].scales, &sc1, &m1);
                get_scale_min_k4(is++, b[ib].scales, &sc2, &m2);
                double d1 = d * sc1, mm1 = dmin * m1;
                double d2 = d * sc2, mm2 = dmin * m2;
                const uint8_t* q = b[ib].qs + n * 32;
                for (int l = 0; l < 32; ++l) {
                    int h1 = (b[ib].qh[l] & u1) ? 16 : 0;
                    int h2 = (b[ib].qh[l] & u2) ? 16 : 0;
                    out[ib * 256 + n * 64 + l]      = d1 * double((q[l] & 0xF) + h1) - mm1;
                    out[ib * 256 + n * 64 + l + 32] = d2 * double((q[l] >> 4)  + h2) - mm2;
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    } else if (qtype == "q6_K") {
        if (K <= 0 || (K % 256) != 0) {
            throw std::runtime_error("K must be positive and divisible by 256 for q6_K");
        }
        const BlockQ6_K* b = reinterpret_cast<const BlockQ6_K*>(row_ptr);
        for (int ib = 0; ib < K / 256; ++ib) {
            const double d = double(f16_to_f32(b[ib].d));
            const uint8_t* ql = b[ib].ql;
            const uint8_t* qh = b[ib].qh;
            const int8_t* sc = b[ib].scales;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = int((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = int((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = int((ql[l +  0] >>   4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = int((ql[l + 32] >>   4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    out[ib * 256 + n + l +  0] = d * double(sc[is + 0]) * double(q1);
                    out[ib * 256 + n + l + 32] = d * double(sc[is + 2]) * double(q2);
                    out[ib * 256 + n + l + 64] = d * double(sc[is + 4]) * double(q3);
                    out[ib * 256 + n + l + 96] = d * double(sc[is + 6]) * double(q4);
                }
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    } else if (qtype == "iq4_xs") {
        if (K <= 0 || (K % 256) != 0) {
            throw std::runtime_error("K must be positive and divisible by 256 for iq4_xs");
        }
        const BlockIQ4_XS* b = reinterpret_cast<const BlockIQ4_XS*>(row_ptr);
        for (int ib = 0; ib < K / 256; ++ib) {
            const double d = double(f16_to_f32(b[ib].d));
            const uint8_t* qs = b[ib].qs;
            int idx = ib * 256;
            for (int sb = 0; sb < 8; ++sb) {
                const int ls = int((b[ib].scales_l[sb / 2] >> (4 * (sb % 2))) & 0xFu) |
                               int(((b[ib].scales_h >> (2 * sb)) & 3u) << 4u);
                const double dl = d * double(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    out[idx + j]      = dl * double(kvalues_iq4nl[qs[j] & 0xFu]);
                    out[idx + j + 16] = dl * double(kvalues_iq4nl[qs[j] >> 4u]);
                }
                idx += 32;
                qs += 16;
            }
        }
    } else {
        throw std::runtime_error("Unsupported quant_type for host dequant: " + qtype);
    }
}

static size_t quant_row_bytes(const std::string& qtype, int K) {
    if (qtype == "f16")  return size_t(K) * 2;
    if (qtype == "f32")  return size_t(K) * 4;
    if (qtype == "q4_0") return size_t(K / 32) * sizeof(BlockQ4_0);
    if (qtype == "q8_0") return size_t(K / 32) * sizeof(BlockQ8_0);
    if (qtype == "q2_K") {
        if (K <= 0 || (K % 256) != 0) {
            throw std::runtime_error("K must be positive and divisible by 256 for q2_K");
        }
        return size_t(K / 256) * sizeof(BlockQ2_K);
    }
    if (qtype == "q3_K") {
        if (K <= 0 || (K % 256) != 0) {
            throw std::runtime_error("K must be positive and divisible by 256 for q3_K");
        }
        return size_t(K / 256) * sizeof(BlockQ3_K);
    }
    if (qtype == "q4_K") return size_t(K / 256) * sizeof(BlockQ4_K);
    if (qtype == "q5_K") return size_t(K / 256) * sizeof(BlockQ5_K);
    if (qtype == "q6_K") {
        if (K <= 0 || (K % 256) != 0) {
            throw std::runtime_error("K must be positive and divisible by 256 for q6_K");
        }
        return size_t(K / 256) * sizeof(BlockQ6_K);
    }
    if (qtype == "iq4_xs") {
        if (K <= 0 || (K % 256) != 0) {
            throw std::runtime_error("K must be positive and divisible by 256 for iq4_xs");
        }
        return size_t(K / 256) * sizeof(BlockIQ4_XS);
    }
    throw std::runtime_error("Unsupported quant_type: " + qtype);
}

static void generate_a_host(const std::string& qtype, int M, int K, uint32_t seed, std::vector<uint8_t>& out_bytes) {
    if (M <= 0 || K <= 0) throw std::runtime_error("M and K must be > 0");
    if ((qtype == "q2_K" || qtype == "q3_K" || qtype == "q4_K" || qtype == "q5_K" || qtype == "q6_K" || qtype == "iq4_xs") && (K % 256 != 0)) {
        throw std::runtime_error("K must be divisible by 256 for " + qtype);
    }
    if ((qtype == "q4_0" || qtype == "q8_0") && (K % 32 != 0)) {
        throw std::runtime_error("K must be divisible by 32 for " + qtype);
    }
    size_t rbytes = quant_row_bytes(qtype, K);
    out_bytes.resize(size_t(M) * rbytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> dist_byte(0, 255);
    std::uniform_int_distribution<int> dist_sc(0, 15);
    std::uniform_real_distribution<float> dist_d(0.005f, 0.035f);

    if (qtype == "f32") {
        for (size_t i = 0; i < size_t(M) * K; ++i) {
            float value = (int(dist_byte(rng)) - 128) / 128.0f;
            std::memcpy(out_bytes.data() + i * sizeof(value), &value, sizeof(value));
        }
    } else if (qtype == "f16") {
        uint16_t* p = reinterpret_cast<uint16_t*>(out_bytes.data());
        for (size_t i = 0; i < size_t(M) * K; ++i) {
            float v = (int(dist_byte(rng)) - 128) / 128.0f;
            p[i] = f32_to_f16(v);
        }
    } else if (qtype == "q4_0") {
        BlockQ4_0* b = reinterpret_cast<BlockQ4_0*>(out_bytes.data());
        for (size_t i = 0; i < size_t(M) * (K / 32); ++i) {
            b[i].d = f32_to_f16(((i % 7 == 0) ? -1.0f : 1.0f) * dist_d(rng));
            for (int j = 0; j < 16; ++j) b[i].qs[j] = uint8_t(dist_byte(rng));
        }
    } else if (qtype == "q8_0") {
        BlockQ8_0* b = reinterpret_cast<BlockQ8_0*>(out_bytes.data());
        for (size_t i = 0; i < size_t(M) * (K / 32); ++i) {
            b[i].d = f32_to_f16(((i % 5 == 0) ? -1.0f : 1.0f) * dist_d(rng) * 0.5f);
            for (int j = 0; j < 32; ++j) b[i].qs[j] = int8_t(int(dist_byte(rng)) - 128);
        }
    } else if (qtype == "q2_K") {
        BlockQ2_K* b = reinterpret_cast<BlockQ2_K*>(out_bytes.data());
        for (size_t i = 0; i < size_t(M) * (K / 256); ++i) {
            for (int s = 0; s < 16; ++s) b[i].scales[s] = uint8_t(dist_sc(rng) | (dist_sc(rng) << 4));
            for (int j = 0; j < 64; ++j) b[i].qs[j] = uint8_t(dist_byte(rng));
            b[i].d = f32_to_f16(dist_d(rng) * 0.25f);
            b[i].dmin = f32_to_f16(dist_d(rng) * 0.2f);
        }
    } else if (qtype == "q3_K") {
        BlockQ3_K* b = reinterpret_cast<BlockQ3_K*>(out_bytes.data());
        for (size_t i = 0; i < size_t(M) * (K / 256); ++i) {
            for (int j = 0; j < 32; ++j) b[i].hmask[j] = uint8_t(dist_byte(rng));
            for (int j = 0; j < 64; ++j) b[i].qs[j] = uint8_t(dist_byte(rng));
            for (int s = 0; s < 12; ++s) b[i].scales[s] = uint8_t(dist_byte(rng));
            b[i].d = f32_to_f16(dist_d(rng) * 0.1f);
        }
    } else if (qtype == "q4_K") {
        BlockQ4_K* b = reinterpret_cast<BlockQ4_K*>(out_bytes.data());
        for (size_t i = 0; i < size_t(M) * (K / 256); ++i) {
            b[i].d = f32_to_f16(dist_d(rng) * 0.25f);
            b[i].dmin = f32_to_f16(dist_d(rng) * 0.2f);
            for (int s = 0; s < 12; ++s) b[i].scales[s] = uint8_t(dist_sc(rng) | (dist_sc(rng) << 4));
            for (int j = 0; j < 128; ++j) b[i].qs[j] = uint8_t(dist_byte(rng));
        }
    } else if (qtype == "q5_K") {
        BlockQ5_K* b = reinterpret_cast<BlockQ5_K*>(out_bytes.data());
        for (size_t i = 0; i < size_t(M) * (K / 256); ++i) {
            b[i].d = f32_to_f16(dist_d(rng) * 0.2f);
            b[i].dmin = f32_to_f16(dist_d(rng) * 0.15f);
            for (int s = 0; s < 12; ++s) b[i].scales[s] = uint8_t(dist_sc(rng) | (dist_sc(rng) << 4));
            for (int j = 0; j < 32; ++j) b[i].qh[j] = uint8_t(dist_byte(rng));
            for (int j = 0; j < 128; ++j) b[i].qs[j] = uint8_t(dist_byte(rng));
        }
    } else if (qtype == "q6_K") {
        std::uniform_int_distribution<int> dist_sc_q6(-16, 15);
        BlockQ6_K* b = reinterpret_cast<BlockQ6_K*>(out_bytes.data());
        for (size_t i = 0; i < size_t(M) * (K / 256); ++i) {
            for (int j = 0; j < 128; ++j) b[i].ql[j] = uint8_t(dist_byte(rng));
            for (int j = 0; j < 64; ++j) b[i].qh[j] = uint8_t(dist_byte(rng));
            for (int s = 0; s < 16; ++s) b[i].scales[s] = int8_t(dist_sc_q6(rng));
            b[i].d = f32_to_f16(dist_d(rng) * 0.1f);
        }
    } else if (qtype == "iq4_xs") {
        std::uniform_int_distribution<uint32_t> dist_u16(0, 65535);
        BlockIQ4_XS* b = reinterpret_cast<BlockIQ4_XS*>(out_bytes.data());
        for (size_t i = 0; i < size_t(M) * (K / 256); ++i) {
            b[i].d = f32_to_f16(dist_d(rng) * 0.005f);
            b[i].scales_h = uint16_t(dist_u16(rng));
            for (int s = 0; s < 4; ++s) b[i].scales_l[s] = uint8_t(dist_byte(rng));
            for (int j = 0; j < 128; ++j) b[i].qs[j] = uint8_t(dist_byte(rng));
        }
    }
}

static void generate_b_host(
    const std::string& btype, int N, int padded_N, int K, uint32_t seed,
    std::vector<uint8_t>& out_bytes, std::vector<double>& out_f64
) {
    std::mt19937 rng(seed ^ 0x9e3779b9u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    out_f64.assign(size_t(N) * K, 0.0);

    if (btype == "f16") {
        out_bytes.assign(size_t(padded_N) * K * 2, 0);
        uint16_t* p = reinterpret_cast<uint16_t*>(out_bytes.data());
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                float v = dist(rng);
                // Inject subnormal/edge probe safely in first row without blowing f16acc range
                if (n == 0 && k == 17) v = std::ldexp(1.0f, -12);
                uint16_t h = f32_to_f16(v);
                p[size_t(n) * K + k] = h;
                out_f64[size_t(n) * K + k] = double(f16_to_f32(h));
            }
        }
    } else if (btype == "f32") {
        out_bytes.assign(size_t(padded_N) * K * sizeof(float), 0);
        float* p = reinterpret_cast<float*>(out_bytes.data());
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                float v = dist(rng);
                if (n == 0 && k == 17) v = std::ldexp(1.0f, -12);
                p[size_t(n) * K + k] = v;
                out_f64[size_t(n) * K + k] = double(v);
            }
        }
    } else if (btype == "q8_1_x4") {
        if (K % 128 != 0) {
            throw std::runtime_error("q8_1_x4 requires K divisible by 128, got K=" + std::to_string(K));
        }
        int nb128 = K / 128;
        out_bytes.assign(size_t(padded_N) * nb128 * sizeof(BlockQ8_1x4), 0);
        for (int n = 0; n < N; ++n) {
            BlockQ8_1x4* bx4 = reinterpret_cast<BlockQ8_1x4*>(out_bytes.data() + size_t(n) * nb128 * sizeof(BlockQ8_1x4));
            for (int outer = 0; outer < nb128; ++outer) {
                for (int inner = 0; inner < 4; ++inner) {
                    int base_k = outer * 128 + inner * 32;
                    float vals[32];
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        vals[j] = dist(rng);
                        amax = std::max(amax, std::abs(vals[j]));
                    }
                    float d = amax / 127.0f;
                    float d_inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
                    int sum_q = 0;
                    for (int j = 0; j < 32; ++j) {
                        int q = int(std::lround(vals[j] * d_inv));
                        q = std::max(-127, std::min(127, q));
                        bx4[outer].qs[inner * 32 + j] = int8_t(q);
                        sum_q += q;
                    }
                    uint16_t dh = f32_to_f16(d);
                    uint16_t sh = f32_to_f16(float(sum_q) * d);
                    bx4[outer].ds[inner * 2 + 0] = dh;
                    bx4[outer].ds[inner * 2 + 1] = sh;
                    double dd = double(f16_to_f32(dh));
                    for (int j = 0; j < 32; ++j) {
                        if (base_k + j < K) {
                            out_f64[size_t(n) * K + base_k + j] = double(bx4[outer].qs[inner * 32 + j]) * dd;
                        }
                    }
                }
            }
        }
    } else {
        throw std::runtime_error("Unsupported btype: " + btype);
    }
}

// =============================================================================
// Push Constant Structs (exact match to ggml-vulkan-push-constants.h)
// =============================================================================
struct VkMatMatPushConstants {
    uint32_t M, N, K;
    uint32_t stride_a, stride_b, stride_d;
    uint32_t batch_stride_a, batch_stride_b, batch_stride_d;
    uint32_t base_work_group_z, num_batches, k_split;
    uint32_t ne02, ne12, broadcast2, broadcast3, padded_N;
    uint32_t k_units_per_tile, work_units_per_group, groups_with_extra_unit;
    uint32_t k_units_mp, blocks_m_mp, blocks_n_mp;
    uint32_t ne12_mp, broadcast2_mp, broadcast3_mp;
    uint32_t div_Ls0, div_Ls1;
};
static_assert(sizeof(VkMatMatPushConstants) == 112);

static void init_fastdiv_values(uint32_t d, uint32_t& mp, uint32_t& L) {
    L = 0;
    while (L < 32 && (uint32_t(1) << L) < d) {
        L++;
    }
    mp = uint32_t((uint64_t(1) << 32) * ((uint64_t(1) << L) - d) / d + 1);
}

struct VkMatVecPushConstants {
    uint32_t ncols, stride_a, stride_b, stride_d;
    uint32_t batch_stride_a, batch_stride_b, batch_stride_d;
    uint32_t fusion_flags, base_work_group_y;
    uint32_t ne02, ne12, broadcast2, broadcast3;
};
static_assert(sizeof(VkMatVecPushConstants) == 52);

struct PipelineSpec {
    std::string spv_path;
    std::vector<uint32_t> specs;
    std::vector<std::pair<uint32_t, uint32_t>> spec_map;
    uint32_t wg_denom_0 = 32;
    uint32_t wg_denom_1 = 32;
    uint32_t wg_denom_2 = 1;
    uint32_t required_subgroup_size = 0;
    bool require_full_subgroups = false;
};

struct BuiltPipeline {
    VkShaderModule module = nullptr;
    VkPipelineLayout layout = nullptr;
    VkPipeline pipeline = nullptr;
    VkDescriptorSetLayout dsl = nullptr;
    uint32_t reg_count = 0;
    bool has_reg_count = false;
    uint32_t shmem_bytes = 0;
    bool has_shmem_bytes = false;
    uint32_t stack_bytes = 0;
    bool has_stack_bytes = false;
    uint32_t spill_count = 0;
    bool has_spill_count = false;
    uint32_t fill_count = 0;
    bool has_fill_count = false;
    uint32_t dispatch_width = 0;
    bool has_dispatch_width = false;
    uint64_t local_mem_bytes = 0;
    bool has_local_mem_bytes = false;
    uint64_t binary_size = 0;
    bool has_binary_size = false;
    uint32_t subgroup_size = 0;
};

struct ParityStats {
    bool ok = false;
    double nmse = 1.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    int nan_inf = 0;
    int checked_elems = 0;
};

struct VramTracker {
    VkApi* vk = nullptr;
    VkDevice dev = nullptr;
    uint64_t max_bytes = 0;
    uint64_t cur_bytes = 0;
    uint64_t peak_bytes = 0;

    VkDeviceMemory alloc_guarded(VkDeviceSize sz, uint32_t mem_type) {
        if (cur_bytes >= max_bytes || sz > max_bytes - cur_bytes) {
            std::ostringstream oss;
            oss << "VRAM guard triggered: requested=" << (sz / 1048576.0)
                << " MiB + current=" << (cur_bytes / 1048576.0)
                << " MiB > max=" << (max_bytes / 1048576.0) << " MiB";
            throw std::runtime_error(oss.str());
        }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sz, mem_type};
        VkDeviceMemory mem = nullptr;
        VK_TRY(vk->vkAllocateMemory(dev, &ai, nullptr, &mem));
        cur_bytes += sz;
        peak_bytes = std::max(peak_bytes, cur_bytes);
        return mem;
    }

    void free_tracked(VkDeviceMemory mem, VkDeviceSize sz) {
        if (mem) {
            vk->vkFreeMemory(dev, mem, nullptr);
            cur_bytes = (cur_bytes >= sz) ? (cur_bytes - sz) : 0;
        }
    }
};

struct GpuBuf {
    VkBuffer buf = nullptr;
    VkDeviceMemory mem = nullptr;
    VkDeviceSize alloc_size = 0;
    VkDeviceSize logical_size = 0;
};

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, uint32_t req_flags) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
            return i;
        }
    }
    throw std::runtime_error("No suitable Vulkan memoryType found");
}

static void destroy_buf(VkApi& vk, VkDevice dev, VramTracker& vt, GpuBuf& b) {
    if (b.buf) vk.vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vt.free_tracked(b.mem, b.alloc_size);
    b = {};
}

struct ScopedGpuBuf {
    VkApi* vk = nullptr;
    VkDevice dev = nullptr;
    VramTracker* vt = nullptr;
    GpuBuf data{};
    ScopedGpuBuf() = default;
    ScopedGpuBuf(VkApi& v, VkDevice d, VramTracker& tracker) : vk(&v), dev(d), vt(&tracker) {}
    ScopedGpuBuf(const ScopedGpuBuf&) = delete;
    ScopedGpuBuf& operator=(const ScopedGpuBuf&) = delete;
    ScopedGpuBuf(ScopedGpuBuf&& o) noexcept : vk(o.vk), dev(o.dev), vt(o.vt), data(o.data) {
        o.vk = nullptr;
        o.dev = nullptr;
        o.vt = nullptr;
        o.data = {};
    }
    ScopedGpuBuf& operator=(ScopedGpuBuf&& o) noexcept {
        if (this != &o) {
            reset();
            vk = o.vk;
            dev = o.dev;
            vt = o.vt;
            data = o.data;
            o.vk = nullptr;
            o.dev = nullptr;
            o.vt = nullptr;
            o.data = {};
        }
        return *this;
    }
    ~ScopedGpuBuf() { reset(); }
    void reset() {
        if (vk && dev && vt) {
            destroy_buf(*vk, dev, *vt, data);
        }
        data = {};
    }
};

static ScopedGpuBuf create_buf(
    VkApi& vk, VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
    VramTracker& vt, VkDeviceSize size, VkFlags usage, VkFlags mem_flags
) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size, usage, 0, 0, nullptr};
    ScopedGpuBuf out(vk, dev, vt);
    out.data.logical_size = size;
    VK_TRY(vk.vkCreateBuffer(dev, &bi, nullptr, &out.data.buf));
    VkMemoryRequirements mr{};
    vk.vkGetBufferMemoryRequirements(dev, out.data.buf, &mr);
    out.data.alloc_size = mr.size;
    uint32_t mt = find_mem_type(mp, mr.memoryTypeBits, mem_flags);
    out.data.mem = vt.alloc_guarded(mr.size, mt);
    VK_TRY(vk.vkBindBufferMemory(dev, out.data.buf, out.data.mem, 0));
    return out;
}

static void upload_device_buf_replicated(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    const VkPhysicalDeviceMemoryProperties& mp, VramTracker& vt,
    GpuBuf& dst_dev, const void* src_data, size_t bytes,
    size_t slots, VkDeviceSize slot_stride
) {
    ScopedGpuBuf stg = create_buf(vk, dev, mp, vt, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* ptr = nullptr;
    VK_TRY(vk.vkMapMemory(dev, stg.data.mem, 0, bytes, 0, &ptr));
    std::memcpy(ptr, src_data, bytes);
    vk.vkUnmapMemory(dev, stg.data.mem);

    std::vector<VkBufferCopy> copies;
    copies.reserve(slots);
    for (size_t s = 0; s < slots; ++s) {
        copies.push_back(VkBufferCopy{0, VkDeviceSize(s) * slot_stride, bytes});
    }

    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    vk.vkCmdCopyBuffer(cmd, stg.data.buf, dst_dev.buf, uint32_t(copies.size()), copies.data());
    VK_TRY(vk.vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
    stg.reset();
}

static void upload_device_buf(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    const VkPhysicalDeviceMemoryProperties& mp, VramTracker& vt,
    GpuBuf& dst_dev, const void* src_data, size_t bytes
) {
    upload_device_buf_replicated(vk, dev, q, cmd, fence, mp, vt, dst_dev, src_data, bytes, 1, 0);
}

static void poison_device_buf(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    GpuBuf& dst_dev, size_t bytes
) {
    VkDeviceSize fill_bytes = ((bytes + 3) & ~size_t(3));
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    vk.vkCmdFillBuffer(cmd, dst_dev.buf, 0, fill_bytes, 0x7fc00000u);  // quiet NaN
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT};
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VK_TRY(vk.vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
}

static void download_device_buf(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    const VkPhysicalDeviceMemoryProperties& mp, VramTracker& vt,
    GpuBuf& src_dev, void* dst_data, size_t bytes
) {
    ScopedGpuBuf stg = create_buf(vk, dev, mp, vt, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    VkBufferCopy copy{0, 0, bytes};
    vk.vkCmdCopyBuffer(cmd, src_dev.buf, stg.data.buf, 1, &copy);
    VK_TRY(vk.vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));

    void* ptr = nullptr;
    VK_TRY(vk.vkMapMemory(dev, stg.data.mem, 0, bytes, 0, &ptr));
    std::memcpy(dst_data, ptr, bytes);
    vk.vkUnmapMemory(dev, stg.data.mem);
    stg.reset();
}

static void destroy_pipeline(VkApi& vk, VkDevice dev, BuiltPipeline& bp) {
    if (bp.pipeline) vk.vkDestroyPipeline(dev, bp.pipeline, nullptr);
    if (bp.layout)   vk.vkDestroyPipelineLayout(dev, bp.layout, nullptr);
    if (bp.dsl)      vk.vkDestroyDescriptorSetLayout(dev, bp.dsl, nullptr);
    if (bp.module)   vk.vkDestroyShaderModule(dev, bp.module, nullptr);
    bp = {};
}

struct ScopedPipeline : BuiltPipeline {
    VkApi* vk = nullptr;
    VkDevice dev = nullptr;
    ScopedPipeline() = default;
    ScopedPipeline(VkApi& v, VkDevice d) : vk(&v), dev(d) {}
    ScopedPipeline(const ScopedPipeline&) = delete;
    ScopedPipeline& operator=(const ScopedPipeline&) = delete;
    ScopedPipeline(ScopedPipeline&& o) noexcept : BuiltPipeline(o), vk(o.vk), dev(o.dev) {
        static_cast<BuiltPipeline&>(o) = {};
        o.vk = nullptr;
        o.dev = nullptr;
    }
    ScopedPipeline& operator=(ScopedPipeline&& o) noexcept {
        if (this != &o) {
            reset();
            static_cast<BuiltPipeline&>(*this) = static_cast<const BuiltPipeline&>(o);
            vk = o.vk;
            dev = o.dev;
            static_cast<BuiltPipeline&>(o) = {};
            o.vk = nullptr;
            o.dev = nullptr;
        }
        return *this;
    }
    ~ScopedPipeline() { reset(); }
    void reset() {
        if (vk && dev) {
            destroy_pipeline(*vk, dev, *this);
        }
        static_cast<BuiltPipeline&>(*this) = {};
    }
};

static ScopedPipeline build_pipeline(
    VkApi& vk, VkDevice dev, const PipelineSpec& ps,
    uint32_t num_bindings, uint32_t pc_size,
    bool has_exec_stats, bool has_sg_ctrl, uint32_t sg_min, uint32_t sg_max,
    const std::vector<GpuBuf*>& buffers, std::vector<VkDescriptorSet>& out_ds, VkDescriptorPool dpool,
    size_t pool_slots, VkDeviceSize aligned_a_bytes, VkDeviceSize logical_a_bytes
) {
    std::ifstream ifs(ps.spv_path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open SPV: " + ps.spv_path);
    size_t sz = size_t(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint32_t> code((sz + 3) / 4);
    ifs.read(reinterpret_cast<char*>(code.data()), sz);

    ScopedPipeline bp(vk, dev);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, code.data()};
    VK_TRY(vk.vkCreateShaderModule(dev, &smci, nullptr, &bp.module));

    std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
    for (uint32_t i = 0; i < num_bindings; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, num_bindings, bindings.data()};
    VK_TRY(vk.vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &bp.dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &bp.dsl, 1, &pcr};
    VK_TRY(vk.vkCreatePipelineLayout(dev, &plci, nullptr, &bp.layout));

    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint32_t> spec_values;
    if (!ps.spec_map.empty()) {
        entries.reserve(ps.spec_map.size());
        spec_values.reserve(ps.spec_map.size());
        for (size_t i = 0; i < ps.spec_map.size(); ++i) {
            entries.push_back({ps.spec_map[i].first, uint32_t(i * sizeof(uint32_t)), sizeof(uint32_t)});
            spec_values.push_back(ps.spec_map[i].second);
        }
    } else {
        entries.resize(ps.specs.size());
        spec_values = ps.specs;
        for (size_t i = 0; i < ps.specs.size(); ++i) {
            entries[i] = {uint32_t(i), uint32_t(i * sizeof(uint32_t)), sizeof(uint32_t)};
        }
    }
    VkSpecializationInfo si{uint32_t(entries.size()), entries.data(), spec_values.size() * sizeof(uint32_t), spec_values.data()};

    VkFlags stage_flags = 0;
    if (has_sg_ctrl && ps.require_full_subgroups) {
        stage_flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        nullptr,
        ps.required_subgroup_size
    };
    const void* stage_pnext = nullptr;
    if (has_sg_ctrl && ps.required_subgroup_size > 0 &&
        ps.required_subgroup_size >= sg_min && ps.required_subgroup_size <= sg_max) {
        stage_pnext = &rsg;
    }
    VkPipelineShaderStageCreateInfo ssci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        stage_pnext,
        stage_flags,
        VK_SHADER_STAGE_COMPUTE_BIT,
        bp.module,
        "main",
        &si
    };
    VkFlags pipe_flags = has_exec_stats ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, pipe_flags, ssci, bp.layout, nullptr, -1};
    VK_TRY(vk.vkCreateComputePipelines(dev, nullptr, 1, &cpci, nullptr, &bp.pipeline));

    out_ds.assign(pool_slots, nullptr);
    std::vector<VkDescriptorSetLayout> dsls(pool_slots, bp.dsl);
    VkDescriptorSetAllocateInfo dsai{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, uint32_t(pool_slots), dsls.data()
    };
    VK_TRY(vk.vkAllocateDescriptorSets(dev, &dsai, out_ds.data()));

    std::vector<VkDescriptorBufferInfo> dbi(pool_slots * size_t(num_bindings));
    std::vector<VkWriteDescriptorSet> writes(pool_slots * size_t(num_bindings));
    for (size_t s = 0; s < pool_slots; ++s) {
        for (uint32_t i = 0; i < num_bindings; ++i) {
            const size_t idx = s * size_t(num_bindings) + size_t(i);
            if (i == 0u) {
                dbi[idx] = {buffers[0]->buf, VkDeviceSize(s) * aligned_a_bytes, logical_a_bytes};
            } else {
                dbi[idx] = {buffers[i]->buf, 0, buffers[i]->logical_size};
            }
            writes[idx] = {
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, out_ds[s], i, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi[idx], nullptr
            };
        }
    }
    vk.vkUpdateDescriptorSets(dev, uint32_t(writes.size()), writes.data(), 0, nullptr);

    if (has_exec_stats && vk.vkGetPipelineExecutablePropertiesKHR && vk.vkGetPipelineExecutableStatisticsKHR) {
        VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, bp.pipeline};
        uint32_t ec = 0;
        if (vk.vkGetPipelineExecutablePropertiesKHR(dev, &pinfo, &ec, nullptr) == VK_SUCCESS && ec > 0) {
            std::vector<VkPipelineExecutablePropertiesKHR> props(ec);
            for (auto& p : props) p.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
            vk.vkGetPipelineExecutablePropertiesKHR(dev, &pinfo, &ec, props.data());
            bp.subgroup_size = props[0].subgroupSize;

            VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, bp.pipeline, 0};
            uint32_t sc = 0;
            if (vk.vkGetPipelineExecutableStatisticsKHR(dev, &einfo, &sc, nullptr) == VK_SUCCESS && sc > 0) {
                std::vector<VkPipelineExecutableStatisticKHR> stats(sc);
                for (auto& s : stats) s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
                vk.vkGetPipelineExecutableStatisticsKHR(dev, &einfo, &sc, stats.data());
                auto stat_to_u64 = [](const VkPipelineExecutableStatisticKHR& st) -> uint64_t {
                    switch (st.format) {
                        case 0: return uint64_t(st.value.b32);
                        case 1: return (st.value.i64 >= 0) ? uint64_t(st.value.i64) : 0ULL;
                        case 2: return st.value.u64;
                        case 3: return (st.value.f64 >= 0.0) ? uint64_t(st.value.f64) : 0ULL;
                        default: return st.value.u64;
                    }
                };
                for (const auto& s : stats) {
                    uint64_t v = stat_to_u64(s);
                    if (std::strcmp(s.name, "Register Count") == 0 || std::strcmp(s.name, "GPRs") == 0 ||
                        std::strcmp(s.name, "VGPRs") == 0 ||
                        std::strcmp(s.name, "GRF count") == 0 || std::strcmp(s.name, "Max live registers") == 0) {
                        bp.reg_count = uint32_t(v);
                        bp.has_reg_count = true;
                    } else if (std::strcmp(s.name, "Shared Memory Size") == 0 || std::strcmp(s.name, "LDS Size") == 0 ||
                               std::strcmp(s.name, "Workgroup Memory Size") == 0) {
                        bp.shmem_bytes = uint32_t(v);
                        bp.has_shmem_bytes = true;
                    } else if (std::strcmp(s.name, "Stack Size") == 0 || std::strcmp(s.name, "Spills") == 0 ||
                               std::strcmp(s.name, "Scratch Memory Size") == 0 || std::strcmp(s.name, "Scratch Size") == 0) {
                        bp.stack_bytes = uint32_t(v);
                        bp.has_stack_bytes = true;
                    } else if (std::strcmp(s.name, "Spill Count") == 0 || std::strcmp(s.name, "Spilled VGPRs") == 0) {
                        bp.spill_count = uint32_t(v);
                        bp.has_spill_count = true;
                    } else if (std::strcmp(s.name, "Fill Count") == 0) {
                        bp.fill_count = uint32_t(v);
                        bp.has_fill_count = true;
                    } else if (std::strcmp(s.name, "Max dispatch width") == 0) {
                        bp.dispatch_width = uint32_t(v);
                        bp.has_dispatch_width = true;
                    } else if (std::strcmp(s.name, "Local Memory Size") == 0) {
                        bp.local_mem_bytes = v;
                        bp.has_local_mem_bytes = true;
                    } else if (std::strcmp(s.name, "Binary Size") == 0 || std::strcmp(s.name, "Code size") == 0 ||
                               std::strcmp(s.name, "Code Size") == 0 || std::strcmp(s.name, "Shader Size") == 0) {
                        bp.binary_size = v;
                        bp.has_binary_size = true;
                    }
                }
            }
        }
    }
    return bp;
}

static ParityStats verify_parity(
    const std::string& qtype, const std::vector<uint8_t>& a_bytes,
    const std::vector<double>& b_f64, const std::vector<float>& gpu_out,
    int M, int N, int K
) {
    ParityStats ps;
    for (float v : gpu_out) {
        if (!std::isfinite(v)) ps.nan_inf++;
    }
    if (ps.nan_inf > 0) {
        ps.ok = false;
        return ps;
    }

    size_t rbytes = quant_row_bytes(qtype, K);
    std::vector<int> rows;
    if (M <= 256 || N <= 8 || size_t(M) * size_t(N) <= 65536) {
        rows.reserve(M);
        for (int r = 0; r < M; ++r) rows.push_back(r);
    } else {
        // Stratified sample covering first 64, last 64, and evenly strided interior rows
        for (int r = 0; r < 64; ++r) rows.push_back(r);
        int step = std::max(1, (M - 128) / 96);
        for (int r = 64; r < M - 64; r += step) rows.push_back(r);
        for (int r = M - 64; r < M; ++r) rows.push_back(r);
    }

    std::vector<int> cols;
    if (N <= 64 || size_t(M) * size_t(N) <= 65536) {
        cols.reserve(N);
        for (int c = 0; c < N; ++c) cols.push_back(c);
    } else {
        for (int c = 0; c < 16; ++c) cols.push_back(c);
        int step_n = std::max(1, (N - 32) / 16);
        for (int c = 16; c < N - 16; c += step_n) cols.push_back(c);
        for (int c = N - 16; c < N; ++c) cols.push_back(c);
    }

    std::vector<double> a_row;
    double err_sq = 0.0, ref_sq = 0.0;
    for (int r : rows) {
        dequant_row(qtype, a_bytes.data() + size_t(r) * rbytes, K, a_row);
        for (int c : cols) {
            const double* brow = b_f64.data() + size_t(c) * K;
            double acc = 0.0, sum_abs = 0.0;
            for (int k = 0; k < K; ++k) {
                const double product = a_row[k] * brow[k];
                acc += product;
                sum_abs += std::abs(product);
            }
            double got = double(gpu_out[size_t(c) * M + r]);
            double diff = std::abs(got - acc);
            err_sq += diff * diff;
            ref_sq += acc * acc;
            ps.max_abs = std::max(ps.max_abs, diff);
            // FP16 dequantization error scales with the terms even when they cancel.
            const double scale = std::max({1e-6, std::abs(acc), std::ldexp(sum_abs, -8)});
            double rel = diff / scale;
            ps.max_rel = std::max(ps.max_rel, rel);
            ps.checked_elems++;
        }
    }
    ps.nmse = (ref_sq > 0.0) ? (err_sq / ref_sq) : err_sq;
    ps.ok = (ps.nan_inf == 0) && (ps.nmse < 5e-4) && (ps.max_rel < 0.05);
    return ps;
}

static bool is_implausible_gpu_timestamp(uint64_t diff, double gpu_us, double wall_us) {
    return diff == 0 || !std::isfinite(gpu_us) || gpu_us <= 0.0 ||
           (wall_us > 150.0 && gpu_us < 0.25 * wall_us);
}

static double time_parity_dispatch_us(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    VkQueryPool qp, float ts_period, bool use_gpu_ts, uint64_t ts_mask,
    const BuiltPipeline& bp, VkDescriptorSet ds,
    const void* pc_data, uint32_t pc_size,
    uint32_t wg0, uint32_t wg1, uint32_t wg2
) {
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    if (use_gpu_ts) {
        vk.vkCmdResetQueryPool(cmd, qp, 0, 2);
    }
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bp.pipeline);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bp.layout, 0, 1, &ds, 0, nullptr);
    vk.vkCmdPushConstants(cmd, bp.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc_data);
    if (use_gpu_ts) {
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
    }
    vk.vkCmdDispatch(cmd, wg0, wg1, wg2);
    if (use_gpu_ts) {
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
    }
    VK_TRY(vk.vkEndCommandBuffer(cmd));

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    auto t0 = std::chrono::steady_clock::now();
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
    auto t1 = std::chrono::steady_clock::now();
    const double wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    if (use_gpu_ts) {
        uint64_t ts[2] = {0, 0};
        VK_TRY(vk.vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        uint64_t diff = (ts[1] - ts[0]) & ts_mask;
        double gpu_us = (double(diff) * double(ts_period)) / 1000.0;
        if (is_implausible_gpu_timestamp(diff, gpu_us, wall_us)) {
            throw std::runtime_error("GPU timestamp delta was zero or implausible");
        }
        return gpu_us;
    }
    return wall_us;
}

static void record_persistent_batch_cmd(
    VkApi& vk, VkCommandBuffer cmd,
    VkQueryPool qp, bool use_gpu_ts,
    const BuiltPipeline& bp, const std::vector<VkDescriptorSet>& ds_slots,
    const void* pc_data, uint32_t pc_size,
    uint32_t wg0, uint32_t wg1, uint32_t wg2,
    int iters,
    size_t slot_offset = 0
) {
    VkCommandBufferBeginInfo cbi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        nullptr,
        VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
        nullptr
    };
    VK_TRY(vk.vkBeginCommandBuffer(cmd, &cbi));
    if (use_gpu_ts) {
        vk.vkCmdResetQueryPool(cmd, qp, 0, 2);
    }
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bp.pipeline);
    vk.vkCmdPushConstants(cmd, bp.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc_data);
    if (ds_slots.size() == 1u) {
        vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bp.layout, 0, 1, &ds_slots[0], 0, nullptr);
    }
    if (use_gpu_ts) {
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
    }
    // Match ggml-vulkan's unserialized back-to-back node dispatch model (single-dispatch parity already verified).
    for (int it = 0; it < iters; ++it) {
        if (ds_slots.size() > 1u) {
            VkDescriptorSet slot_ds = ds_slots[(slot_offset + size_t(it)) % ds_slots.size()];
            vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bp.layout, 0, 1, &slot_ds, 0, nullptr);
        }
        vk.vkCmdDispatch(cmd, wg0, wg1, wg2);
    }
    if (use_gpu_ts) {
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
    }
    VK_TRY(vk.vkEndCommandBuffer(cmd));
}

static double run_recorded_batch_us(
    VkApi& vk, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fence,
    VkQueryPool qp, float ts_period, bool use_gpu_ts, uint64_t ts_mask, int iters,
    bool check_plausibility = false
) {
    VK_TRY(vk.vkResetFences(dev, 1, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    auto t0 = std::chrono::steady_clock::now();
    VK_TRY(vk.vkQueueSubmit(q, 1, &si, fence));
    VK_TRY(vk.vkWaitForFences(dev, 1, &fence, 1, ~0ULL));
    auto t1 = std::chrono::steady_clock::now();

    double wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    if (use_gpu_ts) {
        uint64_t ts[2] = {0, 0};
        VK_TRY(vk.vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        uint64_t diff = (ts[1] - ts[0]) & ts_mask;
        double gpu_us = (double(diff) * double(ts_period)) / 1000.0;
        bool invalid = check_plausibility
            ? is_implausible_gpu_timestamp(diff, gpu_us, wall_us)
            : (diff == 0 || !std::isfinite(gpu_us) || gpu_us <= 0.0);
        if (invalid) {
            throw std::runtime_error("GPU timestamp delta was zero or implausible");
        }
        return gpu_us / double(iters);
    }
    return wall_us / double(iters);
}

static int parse_strict_int(const std::string& s, const char* flag) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) {
        throw std::runtime_error(std::string("Invalid integer for ") + flag + ": " + s);
    }
    size_t pos = 0;
    long long v = std::stoll(s, &pos, 10);
    if (pos != s.size() || v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        throw std::runtime_error(std::string("Invalid integer for ") + flag + ": " + s);
    }
    return int(v);
}

static uint32_t parse_strict_u32(const std::string& s, const char* flag) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0])) || s[0] == '-') {
        throw std::runtime_error(std::string("Invalid uint32 for ") + flag + ": " + s);
    }
    size_t pos = 0;
    unsigned long long v = 0;
    try {
        v = std::stoull(s, &pos, 10);
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("Invalid uint32 for ") + flag + ": " + s);
    }
    if (pos != s.size() || v > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string("Invalid uint32 for ") + flag + ": " + s);
    }
    return uint32_t(v);
}

static std::vector<std::pair<uint32_t, uint32_t>> parse_spec_map(const std::string& raw_m, const char* flag) {
    if (raw_m.empty() || raw_m.back() == ',') {
        throw std::runtime_error(std::string("Empty token in ") + flag + ": " + raw_m);
    }
    std::vector<std::pair<uint32_t, uint32_t>> out;
    std::unordered_set<uint32_t> seen_ids;
    std::stringstream ss(raw_m);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) {
            throw std::runtime_error(std::string("Empty token in ") + flag + ": " + raw_m);
        }
        size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= tok.size()) {
            throw std::runtime_error(std::string("Invalid ") + flag + " token (expected id=val): " + tok);
        }
        std::string id_flag = std::string(flag) + " id";
        std::string val_flag = std::string(flag) + " val";
        uint32_t sid = parse_strict_u32(tok.substr(0, eq), id_flag.c_str());
        uint32_t sval = parse_strict_u32(tok.substr(eq + 1), val_flag.c_str());
        if (!seen_ids.insert(sid).second) {
            throw std::runtime_error(std::string("Duplicate constant ID in ") + flag + ": " + std::to_string(sid));
        }
        out.push_back({sid, sval});
    }
    return out;
}

static double parse_strict_double(const std::string& s, const char* flag) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) {
        throw std::runtime_error(std::string("Invalid float for ") + flag + ": " + s);
    }
    size_t pos = 0;
    double v = std::stod(s, &pos);
    if (pos != s.size() || !std::isfinite(v)) {
        throw std::runtime_error(std::string("Invalid float for ") + flag + ": " + s);
    }
    return v;
}

static std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(parse_strict_u32(tok, "csv"));
    }
    return out;
}

static void parse_wg3(const std::string& s, uint32_t& x, uint32_t& y, uint32_t& z) {
    auto v = parse_csv_u32(s);
    if (v.size() != 3 || v[0] == 0 || v[1] == 0 || v[2] == 0) {
        throw std::runtime_error("Expected 3 positive comma-separated ints, got: " + s);
    }
    x = v[0]; y = v[1]; z = v[2];
}

static std::string json_escape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += char(c);
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 0x20u) {
            out += ' ';
        } else {
            out += char(c);
        }
    }
    return out;
}

static double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static std::pair<double, double> bootstrap_ci95_speedup(
    const std::vector<double>& sa, const std::vector<double>& sb, uint32_t ci_seed = 1234u
) {
    if (sa.empty() || sa.size() != sb.size()) return {0.0, 0.0};
    std::mt19937 rng(ci_seed);
    std::uniform_int_distribution<size_t> dist(0, sa.size() - 1);
    const size_t n = sa.size();
    std::vector<double> spds;
    spds.reserve(1000);
    std::vector<double> ba(n), bb(n);
    for (int b = 0; b < 1000; ++b) {
        for (size_t idx_i = 0; idx_i < n; ++idx_i) {
            size_t pick = dist(rng);
            ba[idx_i] = sa[pick];
            bb[idx_i] = sb[pick];
        }
        double ma = median_vec(ba);
        double mb = median_vec(bb);
        double spd = (ma > 0.0 && mb > 0.0) ? ((ma - mb) / mb * 100.0) : 0.0;
        spds.push_back(spd);
    }
    std::sort(spds.begin(), spds.end());
    return {spds[25], spds[std::min(spds.size() - 1, size_t(975))]};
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
    std::string mode = "eval";
    std::string op = "mul_mm";  // "mul_mm" | "mul_mat_vecq" | "mul_mat_vec_fp"
    std::string quant_type = "q4_K";
    std::string b_type_arg = "";
    int M = 4096, N = 512, K = 14336;
    double max_vram_mib = 150.0;
    int device_index = 0;
    std::string device_match = "";
    std::string expected_device_uuid;
    int warmup = 3;
    int iters = 10;
    int rounds = 6;
    double auto_min_leg_ms = 0.0;
    int cold_pool_mib = 0;
    uint32_t seed = 42;

    PipelineSpec spec_a, spec_b;
    bool has_b = false;
    bool has_b_override = false;

    try {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + flag);
                return argv[++i];
            };
            if (a == "--mode") mode = need("--mode");
            else if (a == "--op") op = need("--op");
            else if (a == "--quant") quant_type = need("--quant");
            else if (a == "--b-type") b_type_arg = need("--b-type");
            else if (a == "--m") M = parse_strict_int(need("--m"), "--m");
            else if (a == "--n") N = parse_strict_int(need("--n"), "--n");
            else if (a == "--k") K = parse_strict_int(need("--k"), "--k");
            else if (a == "--max-vram-mib") max_vram_mib = parse_strict_double(need("--max-vram-mib"), "--max-vram-mib");
            else if (a == "--device-index") device_index = parse_strict_int(need("--device-index"), "--device-index");
            else if (a == "--device-match") device_match = need("--device-match");
            else if (a == "--device-uuid") expected_device_uuid = need("--device-uuid");
            else if (a == "--warmup") warmup = parse_strict_int(need("--warmup"), "--warmup");
            else if (a == "--iters") iters = parse_strict_int(need("--iters"), "--iters");
            else if (a == "--rounds") rounds = parse_strict_int(need("--rounds"), "--rounds");
            else if (a == "--auto-min-leg-ms") auto_min_leg_ms = parse_strict_double(need("--auto-min-leg-ms"), "--auto-min-leg-ms");
            else if (a == "--cold-pool-mib") cold_pool_mib = parse_strict_int(need("--cold-pool-mib"), "--cold-pool-mib");
            else if (a == "--seed") seed = parse_strict_u32(need("--seed"), "--seed");
            else if (a == "--spv" || a == "--spv-a") spec_a.spv_path = need(a.c_str());
            else if (a == "--spec") spec_a.specs = parse_csv_u32(need("--spec"));
            else if (a == "--spec-map") {
                spec_a.spec_map = parse_spec_map(need("--spec-map"), "--spec-map");
            }
            else if (a == "--wg-denoms") parse_wg3(need("--wg-denoms"), spec_a.wg_denom_0, spec_a.wg_denom_1, spec_a.wg_denom_2);
            else if (a == "--req-sg") spec_a.required_subgroup_size = parse_strict_u32(need("--req-sg"), "--req-sg");
            else if (a == "--full-sg") spec_a.require_full_subgroups = (parse_strict_int(need("--full-sg"), "--full-sg") != 0);
            else if (a == "--spv-b") { spec_b.spv_path = need("--spv-b"); has_b = true; }
            else if (a == "--spec-b") { spec_b.specs = parse_csv_u32(need("--spec-b")); has_b_override = true; }
            else if (a == "--spec-map-b") {
                spec_b.spec_map = parse_spec_map(need("--spec-map-b"), "--spec-map-b");
                has_b_override = true;
            }
            else if (a == "--wg-denoms-b") { parse_wg3(need("--wg-denoms-b"), spec_b.wg_denom_0, spec_b.wg_denom_1, spec_b.wg_denom_2); has_b_override = true; }
            else if (a == "--req-sg-b") { spec_b.required_subgroup_size = parse_strict_u32(need("--req-sg-b"), "--req-sg-b"); has_b_override = true; }
            else if (a == "--full-sg-b") { spec_b.require_full_subgroups = (parse_strict_int(need("--full-sg-b"), "--full-sg-b") != 0); has_b_override = true; }
            else throw std::runtime_error("Unknown arg: " + a);
        }
    } catch (const std::exception& e) {
        std::cerr << "{\"error\":\"" << json_escape(e.what()) << "\"}\n";
        return 2;
    }

    if (mode != "eval" && mode != "abba" && mode != "aa") {
        std::cerr << "{\"error\":\"--mode must be eval, abba, or aa\"}\n";
        return 2;
    }
    if (warmup < 0 || iters < 1 || rounds < 1 || !std::isfinite(auto_min_leg_ms) || auto_min_leg_ms < 0.0) {
        std::cerr << "{\"error\":\"Invalid warmup/iters/rounds/auto-min-leg-ms\"}\n";
        return 2;
    }
    if (!std::isfinite(max_vram_mib) || max_vram_mib < 0.0 || max_vram_mib >= 1048576.0) {
        std::cerr << "{\"error\":\"Invalid --max-vram-mib (expected finite value in [0, 1048576))\"}\n";
        return 2;
    }
    if (cold_pool_mib < 0 || cold_pool_mib > 16384) {
        std::cerr << "{\"error\":\"Invalid --cold-pool-mib (expected 0..16384)\"}\n";
        return 2;
    }
    if (spec_a.spv_path.empty()) {
        std::cerr << "{\"error\":\"--spv required\"}\n";
        return 2;
    }
    if (mode == "abba" && !has_b) {
        std::cerr << "{\"error\":\"--spv-b required in abba mode\"}\n";
        return 2;
    }
    if (mode == "aa") {
        if (has_b || has_b_override) {
            bool same_spec = (has_b &&
                              spec_b.spv_path == spec_a.spv_path &&
                              spec_b.specs == spec_a.specs &&
                              spec_b.spec_map == spec_a.spec_map &&
                              spec_b.wg_denom_0 == spec_a.wg_denom_0 &&
                              spec_b.wg_denom_1 == spec_a.wg_denom_1 &&
                              spec_b.wg_denom_2 == spec_a.wg_denom_2 &&
                              spec_b.required_subgroup_size == spec_a.required_subgroup_size &&
                              spec_b.require_full_subgroups == spec_a.require_full_subgroups);
            if (!same_spec) {
                std::cerr << "{\"error\":\"--mode aa requires identical A and B pipeline specs (or omit --spv-b)\"}\n";
                return 2;
            }
        } else {
            spec_b = spec_a;
            has_b = true;
        }
    }

    try {
        VkApi vk;
        vk.init_global();

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "sandrune-evolve-runner", 1, "sandrune", 1, VK_API_VERSION_1_3};
        bool has_iext_props2 = false;
        bool has_iext_portability = false;
        {
            uint32_t n_iext = 0;
            if (vk.vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, nullptr) == VK_SUCCESS && n_iext > 0) {
                std::vector<VkExtensionProperties> iexts(n_iext);
                if (vk.vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, iexts.data()) == VK_SUCCESS) {
                    for (const auto& ep : iexts) {
                        if (std::strcmp(ep.extensionName, "VK_KHR_get_physical_device_properties2") == 0) has_iext_props2 = true;
                        if (std::strcmp(ep.extensionName, "VK_KHR_portability_enumeration") == 0) has_iext_portability = true;
                    }
                }
            }
        }
        std::vector<const char*> inst_exts;
        VkFlags inst_flags = 0;
        if (has_iext_props2) inst_exts.push_back("VK_KHR_get_physical_device_properties2");
        if (has_iext_portability) {
            inst_exts.push_back("VK_KHR_portability_enumeration");
            inst_flags |= 0x00000001u;  // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        }
        VkInstanceCreateInfo ici{
            VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, inst_flags, &app, 0, nullptr,
            uint32_t(inst_exts.size()), inst_exts.empty() ? nullptr : inst_exts.data()
        };
        VkInstanceGuard inst_guard(vk);
        if (vk.vkCreateInstance(&ici, nullptr, &inst_guard.h) != VK_SUCCESS) {
            app.apiVersion = VK_API_VERSION_1_2;
            inst_exts.clear();
            if (has_iext_portability) inst_exts.push_back("VK_KHR_portability_enumeration");
            ici.enabledExtensionCount = uint32_t(inst_exts.size());
            ici.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();
            VK_TRY(vk.vkCreateInstance(&ici, nullptr, &inst_guard.h));
        }
        VkInstance inst = inst_guard.h;
        vk.init_instance_ext(inst);

        uint32_t pd_count = 0;
        VK_TRY(vk.vkEnumeratePhysicalDevices(inst, &pd_count, nullptr));
        if (pd_count == 0) throw std::runtime_error("No Vulkan physical devices found");
        std::vector<VkPhysicalDevice> pds(pd_count);
        VK_TRY(vk.vkEnumeratePhysicalDevices(inst, &pd_count, pds.data()));

        VkPhysicalDevice pd = nullptr;
        VkPhysicalDeviceProperties pd_props{};
        if (!device_match.empty()) {
            for (auto cand : pds) {
                vk.vkGetPhysicalDeviceProperties(cand, &pd_props);
                if (std::string(pd_props.deviceName).find(device_match) != std::string::npos) {
                    pd = cand;
                    break;
                }
            }
            if (!pd) throw std::runtime_error("No device matching: " + device_match);
        } else {
            if (device_index < 0 || uint32_t(device_index) >= pd_count) throw std::runtime_error("device_index out of range");
            pd = pds[device_index];
            vk.vkGetPhysicalDeviceProperties(pd, &pd_props);
        }

        // Match vk_roof_probe's physical device UUID for independent calibration.
        struct DeviceID {
            VkStructureType sType;
            void *pNext;
            uint8_t uuid[16], driver[16], luid[8];
            uint32_t mask, valid;
        } id{};
        id.sType = VkStructureType(1000071004);
        struct Properties2 {
            VkStructureType sType;
            void *pNext;
            VkPhysicalDeviceProperties properties;
        } props2{VkStructureType(1000059001), &id, {}};
        using GetProps2 = void (VKAPI_PTR *)(VkPhysicalDevice, Properties2 *);
        auto get_props = reinterpret_cast<GetProps2>(vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
        if (!get_props) {
            get_props = reinterpret_cast<GetProps2>(vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2KHR"));
        }
        const uint8_t *uuid = pd_props.pipelineCacheUUID;
        if (get_props && pd_props.apiVersion >= VK_API_VERSION_1_1) {
            get_props(pd, &props2);
            if (std::any_of(id.uuid, id.uuid + 16, [](uint8_t b) { return b != 0; })) uuid = id.uuid;
        }
        std::string device_uuid;
        for (unsigned i = 0; i < 16; ++i) {
            const uint8_t byte = uuid[i];
            device_uuid += "0123456789abcdef"[byte >> 4];
            device_uuid += "0123456789abcdef"[byte & 15];
        }
        if (!expected_device_uuid.empty() && expected_device_uuid != device_uuid) {
            throw std::runtime_error("selected Vulkan device UUID differs from the probed profile");
        }

        uint32_t ext_count = 0;
        vk.vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> ext_props(ext_count);
        vk.vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, ext_props.data());
        auto has_ext = [&](const char* name) {
            for (const auto& e : ext_props) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };

        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, nullptr, 0};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, nullptr, 0, 0};
        VkPhysicalDeviceVulkan13Features vk13_feat{};
        vk13_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceVulkan12Features vk12_feat{};
        vk12_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features vk11_feat{};
        vk11_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

        const uint32_t eff_api = std::min(app.apiVersion, pd_props.apiVersion);
        void* next_ptr = nullptr;
        if (has_ext("VK_KHR_pipeline_executable_properties")) { exec_feat.pNext = next_ptr; next_ptr = &exec_feat; }
        if (has_ext("VK_KHR_cooperative_matrix")) { cm_feat.pNext = next_ptr; next_ptr = &cm_feat; }
        if (eff_api >= VK_API_VERSION_1_3) { vk13_feat.pNext = next_ptr; next_ptr = &vk13_feat; }
        if (eff_api >= VK_API_VERSION_1_2) {
            vk12_feat.pNext = next_ptr;
            vk11_feat.pNext = &vk12_feat;
            next_ptr = &vk11_feat;
        }
        f2.pNext = next_ptr;
        vk.vkGetPhysicalDeviceFeatures2(pd, &f2);
        // Explicitly disable robustBufferAccess (VkPhysicalDeviceFeatures::f[0]) before vkCreateDevice
        // to match ggml-vulkan.cpp and prevent Honeykrisp software bounds-check penalties (~2.10x).
        f2.features.f[0] = 0;
        cm_feat.cooperativeMatrixRobustBufferAccess = 0;

        uint32_t qf_count = 0;
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
        uint32_t comp_qf = UINT32_MAX;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) { comp_qf = i; break; }
        }
        if (comp_qf == UINT32_MAX) {
            for (uint32_t i = 0; i < qf_count; ++i) {
                if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { comp_qf = i; break; }
            }
        }
        if (comp_qf == UINT32_MAX) throw std::runtime_error("No compute queue family");
        const uint32_t ts_valid_bits = qfs[comp_qf].timestampValidBits;
        bool use_gpu_ts = (ts_valid_bits > 0 && std::isfinite(pd_props.limits.timestampPeriod) && pd_props.limits.timestampPeriod > 0.0f);
        const uint64_t ts_mask = (ts_valid_bits >= 64) ? ~0ULL : ((ts_valid_bits > 0) ? ((1ULL << ts_valid_bits) - 1ULL) : 0ULL);

        std::vector<const char*> dev_exts;
        for (const char* cand : {
                "VK_KHR_portability_subset",
                "VK_KHR_16bit_storage",
                "VK_KHR_8bit_storage",
                "VK_KHR_shader_float16_int8",
                "VK_KHR_vulkan_memory_model",
                "VK_KHR_cooperative_matrix",
                "VK_KHR_shader_integer_dot_product",
                "VK_EXT_subgroup_size_control",
                "VK_KHR_pipeline_executable_properties"}) {
            if (has_ext(cand)) dev_exts.push_back(cand);
        }

        float qprio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, comp_qf, 1, &qprio};
        VkDeviceCreateInfo dci{
            VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0,
            1, &dqci, 0, nullptr,
            uint32_t(dev_exts.size()), dev_exts.data(), nullptr
        };
        VkDeviceGuard dev_guard(vk);
        VK_TRY(vk.vkCreateDevice(pd, &dci, nullptr, &dev_guard.h));
        VkDevice dev = dev_guard.h;

        VkQueue q = nullptr;
        vk.vkGetDeviceQueue(dev, comp_qf, 0, &q);

        VkPhysicalDeviceMemoryProperties mp{};
        vk.vkGetPhysicalDeviceMemoryProperties(pd, &mp);

        VramTracker vt;
        vt.vk = &vk;
        vt.dev = dev;
        vt.max_bytes = uint64_t(max_vram_mib * 1048576.0);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, comp_qf};
        auto cmd_pool_guard = make_child_guard<VkCommandPool>(dev, vk.vkDestroyCommandPool);
        VK_TRY(vk.vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool_guard.h));
        VkCommandPool cmd_pool = cmd_pool_guard.h;
        VkCommandBuffer cmds[3] = {nullptr, nullptr, nullptr};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool, 0, 3};
        VK_TRY(vk.vkAllocateCommandBuffers(dev, &cbai, cmds));
        VkCommandBuffer cmd = cmds[0];
        VkCommandBuffer cmd_a = cmds[1];
        VkCommandBuffer cmd_b = cmds[2];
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

        // Generate inputs & allocate device buffers under strict VRAM guard
        std::vector<uint8_t> a_host, b_host;
        std::vector<double> b_f64;
        generate_a_host(quant_type, M, K, seed, a_host);

        uint32_t padded_n = (op == "mul_mm") ? std::max(uint32_t(N), std::max(spec_a.wg_denom_1, spec_b.wg_denom_1)) : uint32_t(N);
        if (op == "mul_mm" && (N % padded_n != 0)) {
            uint32_t align_n = std::max(spec_a.wg_denom_1, spec_b.wg_denom_1);
            padded_n = ((uint32_t(N) + align_n - 1) / align_n) * align_n;
        }
        std::string btype = b_type_arg.empty()
            ? ((op == "mul_mat_vecq") ? "q8_1_x4" : ((op == "mul_mat_vec_fp") ? "f32" : "f16"))
            : b_type_arg;
        generate_b_host(btype, N, int(padded_n), K, seed, b_host, b_f64);

        const size_t a_bytes = a_host.size();
        const size_t b_bytes = b_host.size();
        const size_t d_bytes = size_t(M) * size_t(N) * sizeof(float);
        const VkDeviceSize ssbo_align = std::max<VkDeviceSize>(16ULL, pd_props.limits.minStorageBufferOffsetAlignment);
        const VkDeviceSize aligned_a_bytes = ((VkDeviceSize(a_bytes) + ssbo_align - 1ULL) / ssbo_align) * ssbo_align;
        size_t pool_slots = 1;
        if (cold_pool_mib > 0) {
            constexpr size_t kMaxColdPoolSlots = 2048;
            const uint64_t target_cold_bytes = uint64_t(cold_pool_mib) * 1024ULL * 1024ULL;
            const uint64_t wanted_u64 = (target_cold_bytes + uint64_t(a_bytes) - 1ULL) / uint64_t(a_bytes);
            const size_t wanted_slots = (wanted_u64 > uint64_t(kMaxColdPoolSlots)) ? kMaxColdPoolSlots : size_t(wanted_u64);
            const uint64_t staging_peak = uint64_t(std::max({a_bytes, b_bytes, d_bytes}));
            const uint64_t overhead_bytes = 4ULL * 1024ULL * 1024ULL;
            const uint64_t reserved_bytes = uint64_t(b_bytes) + uint64_t(d_bytes) + staging_peak + overhead_bytes;
            size_t max_slots_vram = 1;
            if (vt.max_bytes > reserved_bytes && aligned_a_bytes > 0) {
                const uint64_t avail_for_a = vt.max_bytes - reserved_bytes;
                const uint64_t fit = avail_for_a / uint64_t(aligned_a_bytes);
                max_slots_vram = (fit > uint64_t(kMaxColdPoolSlots)) ? kMaxColdPoolSlots : std::max<size_t>(1, size_t(fit));
            }
            const size_t max_slots = std::min<size_t>(kMaxColdPoolSlots, max_slots_vram);
            pool_slots = std::max<size_t>(1, std::min<size_t>(max_slots, wanted_slots));
        }
        const VkDeviceSize buf_a_total_bytes = (pool_slots > 1) ? (VkDeviceSize(pool_slots) * aligned_a_bytes) : VkDeviceSize(a_bytes);
        const uint64_t cold_pool_allocated_bytes = uint64_t(a_bytes) * uint64_t(pool_slots);
        constexpr uint64_t kColdDramThresholdBytes = 256ULL << 20;

        ScopedGpuBuf buf_a = create_buf(vk, dev, mp, vt, buf_a_total_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        ScopedGpuBuf buf_b = create_buf(vk, dev, mp, vt, b_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        ScopedGpuBuf buf_d = create_buf(vk, dev, mp, vt, d_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        ScopedGpuBuf buf_aux = create_buf(vk, dev, mp, vt, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        upload_device_buf_replicated(vk, dev, q, cmd, fence, mp, vt, buf_a.data, a_host.data(), a_bytes, pool_slots, aligned_a_bytes);
        upload_device_buf(vk, dev, q, cmd, fence, mp, vt, buf_b.data, b_host.data(), b_bytes);

        const uint32_t max_desc_sets = uint32_t(2u * pool_slots + 4u);
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_desc_sets * 5u};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, max_desc_sets, 1, &dps};
        auto dpool_guard = make_child_guard<VkDescriptorPool>(dev, vk.vkDestroyDescriptorPool);
        VK_TRY(vk.vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool_guard.h));
        VkDescriptorPool dpool = dpool_guard.h;

        bool has_exec_stats = (exec_feat.pipelineExecutableInfo != 0);
        bool has_sg_ctrl = (vk13_feat.subgroupSizeControl != 0);
        uint32_t sg_min = 32, sg_max = 32;
        if (has_sg_ctrl) {
            struct VkSubgroupSizeCtrlPropsLocal {
                VkStructureType sType;
                void* pNext;
                uint32_t minSubgroupSize;
                uint32_t maxSubgroupSize;
                uint32_t maxComputeWorkgroupSubgroups;
                VkFlags requiredSubgroupSizeStages;
            } sg_ctrl_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, nullptr, 32, 32, 0, 0};
            struct VkPhysProps2Local {
                VkStructureType sType;
                void* pNext;
                VkPhysicalDeviceProperties properties;
            } p2{VkStructureType(1000059001), &sg_ctrl_props, {}};
            typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceProperties2Local)(VkPhysicalDevice, VkPhysProps2Local*);
            auto pfn_p2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2Local>(
                vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
            if (pfn_p2) {
                pfn_p2(pd, &p2);
                if (sg_ctrl_props.minSubgroupSize > 0 && sg_ctrl_props.maxSubgroupSize >= sg_ctrl_props.minSubgroupSize) {
                    sg_min = sg_ctrl_props.minSubgroupSize;
                    sg_max = sg_ctrl_props.maxSubgroupSize;
                }
            }
        }

        std::vector<GpuBuf*> bind_bufs;
        uint32_t num_bindings = 0, pc_size = 0;
        VkMatMatPushConstants pc_mm{};
        VkMatVecPushConstants pc_mv{};
        const void* pc_ptr = nullptr;

        if (op == "mul_mm") {
            num_bindings = 4;
            bind_bufs = {&buf_a.data, &buf_b.data, &buf_d.data, &buf_aux.data};
            pc_size = sizeof(VkMatMatPushConstants);
            pc_mm.M = uint32_t(M);
            pc_mm.N = uint32_t(N);
            pc_mm.K = uint32_t(K);
            pc_mm.stride_a = uint32_t(K);
            pc_mm.stride_b = uint32_t(K);
            pc_mm.stride_d = uint32_t(M);
            pc_mm.batch_stride_a = uint32_t(M) * uint32_t(K);
            pc_mm.batch_stride_b = uint32_t(N) * uint32_t(K);
            pc_mm.batch_stride_d = uint32_t(M) * uint32_t(N);
            pc_mm.num_batches = 1;
            pc_mm.k_split = uint32_t(K);
            pc_mm.ne02 = 1; pc_mm.ne12 = 1; pc_mm.broadcast2 = 1; pc_mm.broadcast3 = 1;
            pc_mm.padded_N = padded_n;
            uint32_t ne12_L = 0, b2_L = 0, b3_L = 0;
            init_fastdiv_values(pc_mm.ne12, pc_mm.ne12_mp, ne12_L);
            init_fastdiv_values(pc_mm.broadcast2, pc_mm.broadcast2_mp, b2_L);
            init_fastdiv_values(pc_mm.broadcast3, pc_mm.broadcast3_mp, b3_L);
            pc_mm.div_Ls1 = ne12_L | (b2_L << 8) | (b3_L << 16);
            pc_ptr = &pc_mm;
        } else {
            num_bindings = 5;
            bind_bufs = {&buf_a.data, &buf_b.data, &buf_d.data, &buf_aux.data, &buf_aux.data};
            pc_size = sizeof(VkMatVecPushConstants);
            pc_mv.ncols = uint32_t(K);
            pc_mv.stride_a = uint32_t(K);
            pc_mv.stride_b = uint32_t(K);
            pc_mv.stride_d = uint32_t(M);
            pc_mv.batch_stride_a = uint32_t(M) * uint32_t(K);
            pc_mv.batch_stride_b = uint32_t(K);
            pc_mv.batch_stride_d = uint32_t(M);
            pc_mv.fusion_flags = 0;
            pc_mv.base_work_group_y = 0;
            pc_mv.ne02 = 1; pc_mv.ne12 = 1; pc_mv.broadcast2 = 1; pc_mv.broadcast3 = 1;
            pc_ptr = &pc_mv;
        }

        auto calc_wgs = [&](const PipelineSpec& ps) {
            uint32_t e0 = uint32_t(M);
            uint32_t e1 = (op == "mul_mm") ? uint32_t(N) : 1u;
            uint32_t e2 = 1u;
            uint32_t w0 = (e0 + ps.wg_denom_0 - 1) / ps.wg_denom_0;
            uint32_t w1 = (e1 + ps.wg_denom_1 - 1) / ps.wg_denom_1;
            uint32_t w2 = (e2 + ps.wg_denom_2 - 1) / ps.wg_denom_2;
            return std::array<uint32_t, 3>{w0, w1, w2};
        };

        std::vector<VkDescriptorSet> ds_a, ds_b;
        ScopedPipeline pipe_a = build_pipeline(vk, dev, spec_a, num_bindings, pc_size, has_exec_stats, has_sg_ctrl, sg_min, sg_max, bind_bufs, ds_a, dpool, pool_slots, aligned_a_bytes, VkDeviceSize(a_bytes));
        auto wgs_a = calc_wgs(spec_a);

        // Parity run A on slot 0 (poison destination buffer with NaN first to catch missing writes);
        // probe timestamp usability once up front so timed rounds never mix GPU and CPU clocks.
        poison_device_buf(vk, dev, q, cmd, fence, buf_d.data, d_bytes);
        if (use_gpu_ts) {
            try {
                time_parity_dispatch_us(vk, dev, q, cmd, fence, qp, pd_props.limits.timestampPeriod, true, ts_mask, pipe_a, ds_a[0], pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2]);
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("GPU timestamp") != std::string::npos) {
                    use_gpu_ts = false;
                } else {
                    throw;
                }
            }
        } else {
            time_parity_dispatch_us(vk, dev, q, cmd, fence, qp, pd_props.limits.timestampPeriod, false, ts_mask, pipe_a, ds_a[0], pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2]);
        }
        std::vector<float> out_a(size_t(M) * N, 0.0f);
        download_device_buf(vk, dev, q, cmd, fence, mp, vt, buf_d.data, out_a.data(), d_bytes);
        ParityStats par_a = verify_parity(quant_type, a_host, b_f64, out_a, M, N, K);

        auto opt_u32_json = [](bool present, uint64_t val) -> std::string {
            return present ? std::to_string(val) : "null";
        };
        auto scale_effective_iters = [&](VkCommandBuffer probe_cmd, int cur_iters) -> int {
            if (auto_min_leg_ms <= 0.0 || cur_iters >= 512) return cur_iters;
            double probe_per_iter_us = run_recorded_batch_us(
                vk, dev, q, probe_cmd, fence, qp, pd_props.limits.timestampPeriod, use_gpu_ts, ts_mask, cur_iters);
            double leg_ms = (probe_per_iter_us * double(cur_iters)) / 1000.0;
            if (probe_per_iter_us <= 0.0 || leg_ms >= auto_min_leg_ms) return cur_iters;
            double raw_needed = std::ceil((auto_min_leg_ms * 1000.0) / probe_per_iter_us);
            int target = (raw_needed >= 512.0) ? 512 : int(raw_needed);
            return std::min(512, std::max(cur_iters, target));
        };

        double gflops_work = 2.0 * double(M) * double(N) * double(K);

        if (mode == "eval") {
            int effective_iters = int(((size_t(iters) + pool_slots - 1) / pool_slots) * pool_slots);
            record_persistent_batch_cmd(vk, cmd_a, qp, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2], effective_iters);
            if (use_gpu_ts) {
                try {
                    run_recorded_batch_us(vk, dev, q, cmd_a, fence, qp, pd_props.limits.timestampPeriod, true, ts_mask, effective_iters, true);
                } catch (const std::runtime_error& e) {
                    if (std::string(e.what()).find("GPU timestamp") != std::string::npos) {
                        use_gpu_ts = false;
                        record_persistent_batch_cmd(vk, cmd_a, qp, false, pipe_a, ds_a, pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2], effective_iters);
                    } else {
                        throw;
                    }
                }
            }
            const size_t target_iters = scale_effective_iters(cmd_a, effective_iters);
            const int scaled = int(((target_iters + pool_slots - 1) / pool_slots) * pool_slots);
            if (scaled != effective_iters) {
                effective_iters = scaled;
                record_persistent_batch_cmd(vk, cmd_a, qp, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2], effective_iters);
            }
            size_t slot_cursor = 0;
            for (int w = 0; w < warmup; ++w) {
                if (pool_slots > 1) {
                    record_persistent_batch_cmd(vk, cmd_a, qp, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2], effective_iters, slot_cursor);
                    slot_cursor = (slot_cursor + size_t(effective_iters)) % pool_slots;
                }
                run_recorded_batch_us(vk, dev, q, cmd_a, fence, qp, pd_props.limits.timestampPeriod, use_gpu_ts, ts_mask, effective_iters);
            }
            std::vector<double> samples;
            for (int r = 0; r < rounds; ++r) {
                if (pool_slots > 1) {
                    record_persistent_batch_cmd(vk, cmd_a, qp, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2], effective_iters, slot_cursor);
                    slot_cursor = (slot_cursor + size_t(effective_iters)) % pool_slots;
                }
                samples.push_back(run_recorded_batch_us(vk, dev, q, cmd_a, fence, qp, pd_props.limits.timestampPeriod, use_gpu_ts, ts_mask, effective_iters));
            }
            const size_t visited_slots = std::min<size_t>(pool_slots, size_t(rounds) * size_t(effective_iters));
            const uint64_t cold_pool_bytes = uint64_t(a_bytes) * uint64_t(visited_slots);
            const bool cache_assisted = (cold_pool_bytes < kColdDramThresholdBytes);
            double med = median_vec(samples);
            double gflops = (med > 0.0) ? (gflops_work / (med * 1e3)) : 0.0;
            std::cout << "{"
                      << "\"mode\":\"eval\""
                      << ",\"effective_iters\":" << effective_iters
                      << ",\"generated_at\":\"" << generated_at_utc() << "\""
                      << ",\"device_uuid\":\"" << device_uuid << "\""
                      << ",\"device_name\":\"" << json_escape(pd_props.deviceName) << "\""
                      << ",\"vendor_id\":" << pd_props.vendorID
                      << ",\"max_shmem_bytes\":" << pd_props.limits.maxComputeSharedMemorySize
                      << ",\"timestamp_period\":" << pd_props.limits.timestampPeriod
                      << ",\"timing_source\":\"" << (use_gpu_ts ? "gpu_timestamp" : "host_wall_clock") << "\""
                      << ",\"vram_peak_mib\":" << (double(vt.peak_bytes) / 1048576.0)
                      << ",\"cold_pool_mib\":" << cold_pool_mib
                      << ",\"cold_pool_slots\":" << pool_slots
                      << ",\"cold_pool_visited_slots\":" << visited_slots
                      << ",\"cold_pool_allocated_bytes\":" << cold_pool_allocated_bytes
                      << ",\"cold_pool_bytes\":" << cold_pool_bytes
                      << ",\"cache_assisted\":" << (cache_assisted ? "true" : "false")
                      << ",\"parity_ok\":" << (par_a.ok ? "true" : "false")
                      << ",\"nmse\":" << par_a.nmse
                      << ",\"max_abs\":" << par_a.max_abs
                      << ",\"max_rel\":" << par_a.max_rel
                      << ",\"nan_inf\":" << par_a.nan_inf
                      << ",\"checked_elems\":" << par_a.checked_elems
                      << ",\"reg_count\":" << opt_u32_json(pipe_a.has_reg_count, pipe_a.reg_count)
                      << ",\"shmem_bytes\":" << opt_u32_json(pipe_a.has_shmem_bytes, pipe_a.shmem_bytes)
                      << ",\"stack_bytes\":" << opt_u32_json(pipe_a.has_stack_bytes, pipe_a.stack_bytes)
                      << ",\"spill_count\":" << opt_u32_json(pipe_a.has_spill_count, pipe_a.spill_count)
                      << ",\"fill_count\":" << opt_u32_json(pipe_a.has_fill_count, pipe_a.fill_count)
                      << ",\"dispatch_width\":" << opt_u32_json(pipe_a.has_dispatch_width, pipe_a.dispatch_width)
                      << ",\"local_mem_bytes\":" << opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes)
                      << ",\"binary_size\":" << opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size)
                      << ",\"median_us\":" << med
                      << ",\"gflops\":" << gflops
                      << ",\"samples_us\":[";
            for (size_t i = 0; i < samples.size(); ++i) std::cout << (i ? "," : "") << samples[i];
            std::cout << "]}\n";
        } else {
            ScopedPipeline pipe_b = build_pipeline(vk, dev, spec_b, num_bindings, pc_size, has_exec_stats, has_sg_ctrl, sg_min, sg_max, bind_bufs, ds_b, dpool, pool_slots, aligned_a_bytes, VkDeviceSize(a_bytes));
            auto wgs_b = calc_wgs(spec_b);

            poison_device_buf(vk, dev, q, cmd, fence, buf_d.data, d_bytes);
            if (use_gpu_ts) {
                try {
                    time_parity_dispatch_us(vk, dev, q, cmd, fence, qp, pd_props.limits.timestampPeriod, true, ts_mask, pipe_b, ds_b[0], pc_ptr, pc_size, wgs_b[0], wgs_b[1], wgs_b[2]);
                } catch (const std::runtime_error& e) {
                    if (std::string(e.what()).find("GPU timestamp") != std::string::npos) {
                        use_gpu_ts = false;
                    } else {
                        throw;
                    }
                }
            } else {
                time_parity_dispatch_us(vk, dev, q, cmd, fence, qp, pd_props.limits.timestampPeriod, false, ts_mask, pipe_b, ds_b[0], pc_ptr, pc_size, wgs_b[0], wgs_b[1], wgs_b[2]);
            }
            std::vector<float> out_b(size_t(M) * N, 0.0f);
            download_device_buf(vk, dev, q, cmd, fence, mp, vt, buf_d.data, out_b.data(), d_bytes);
            ParityStats par_b = verify_parity(quant_type, a_host, b_f64, out_b, M, N, K);

            double max_ab_diff = 0.0;
            double max_out_abs = 0.0;
            for (size_t i = 0; i < out_a.size(); ++i) {
                double da = double(out_a[i]);
                double db = double(out_b[i]);
                max_out_abs = std::max(max_out_abs, std::max(std::abs(da), std::abs(db)));
                if (!std::isfinite(da) || !std::isfinite(db)) {
                    max_ab_diff = std::numeric_limits<double>::infinity();
                } else {
                    max_ab_diff = std::max(max_ab_diff, std::abs(da - db));
                }
            }
            double ab_tol = (op == "mul_mat_vecq" || op == "mul_mat_vec_fp") ? std::max(1e-3, 1e-4 * max_out_abs) : std::max(0.05, 5e-3 * max_out_abs);
            bool ab_parity_ok = par_a.ok && par_b.ok && std::isfinite(max_ab_diff) && (max_ab_diff <= ab_tol);

            // Pre-record 2 persistent command buffers (A and B) once before warmup
            int effective_iters = int(((size_t(iters) + pool_slots - 1) / pool_slots) * pool_slots);
            record_persistent_batch_cmd(vk, cmd_a, qp, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2], effective_iters);
            record_persistent_batch_cmd(vk, cmd_b, qp, use_gpu_ts, pipe_b, ds_b, pc_ptr, pc_size, wgs_b[0], wgs_b[1], wgs_b[2], effective_iters);
            if (use_gpu_ts) {
                try {
                    run_recorded_batch_us(vk, dev, q, cmd_a, fence, qp, pd_props.limits.timestampPeriod, true, ts_mask, effective_iters, true);
                } catch (const std::runtime_error& e) {
                    if (std::string(e.what()).find("GPU timestamp") != std::string::npos) {
                        use_gpu_ts = false;
                        record_persistent_batch_cmd(vk, cmd_a, qp, false, pipe_a, ds_a, pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2], effective_iters);
                        record_persistent_batch_cmd(vk, cmd_b, qp, false, pipe_b, ds_b, pc_ptr, pc_size, wgs_b[0], wgs_b[1], wgs_b[2], effective_iters);
                    } else {
                        throw;
                    }
                }
            }
            const size_t target_iters = scale_effective_iters(cmd_a, effective_iters);
            const int scaled = int(((target_iters + pool_slots - 1) / pool_slots) * pool_slots);
            if (scaled != effective_iters) {
                effective_iters = scaled;
                record_persistent_batch_cmd(vk, cmd_a, qp, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2], effective_iters);
                record_persistent_batch_cmd(vk, cmd_b, qp, use_gpu_ts, pipe_b, ds_b, pc_ptr, pc_size, wgs_b[0], wgs_b[1], wgs_b[2], effective_iters);
            }

            // Warmup interleaved using rotating cold slots when pool_slots > 1
            size_t slot_cursor = 0;
            auto run_leg_a = [&]() -> double {
                if (pool_slots > 1) {
                    record_persistent_batch_cmd(vk, cmd_a, qp, use_gpu_ts, pipe_a, ds_a, pc_ptr, pc_size, wgs_a[0], wgs_a[1], wgs_a[2], effective_iters, slot_cursor);
                    slot_cursor = (slot_cursor + size_t(effective_iters)) % pool_slots;
                }
                return run_recorded_batch_us(vk, dev, q, cmd_a, fence, qp, pd_props.limits.timestampPeriod, use_gpu_ts, ts_mask, effective_iters);
            };
            std::vector<bool> seen_b(pool_slots, false);
            size_t visited_b = 0;
            bool measuring = false;
            auto run_leg_b = [&]() -> double {
                const size_t start_slot = slot_cursor;
                if (pool_slots > 1) {
                    record_persistent_batch_cmd(vk, cmd_b, qp, use_gpu_ts, pipe_b, ds_b, pc_ptr, pc_size, wgs_b[0], wgs_b[1], wgs_b[2], effective_iters, slot_cursor);
                    slot_cursor = (slot_cursor + size_t(effective_iters)) % pool_slots;
                }
                const double sample = run_recorded_batch_us(vk, dev, q, cmd_b, fence, qp, pd_props.limits.timestampPeriod, use_gpu_ts, ts_mask, effective_iters);
                if (measuring) {
                    for (size_t i = 0; i < size_t(effective_iters) && i < pool_slots && visited_b < pool_slots; ++i) {
                        const size_t slot = (start_slot + i) % pool_slots;
                        visited_b += !seen_b[slot];
                        seen_b[slot] = true;
                    }
                }
                return sample;
            };
            for (int w = 0; w < warmup; ++w) {
                run_leg_a();
                run_leg_b();
            }

            measuring = true;
            // Interleaved ABBA (even rounds) / BAAB (odd rounds)
            std::vector<double> samples_a, samples_b;
            for (int r = 0; r < rounds; ++r) {
                double ta1 = 0.0, tb1 = 0.0, tb2 = 0.0, ta2 = 0.0;
                if ((r % 2) == 0) {
                    ta1 = run_leg_a();
                    tb1 = run_leg_b();
                    tb2 = run_leg_b();
                    ta2 = run_leg_a();
                } else {
                    tb1 = run_leg_b();
                    ta1 = run_leg_a();
                    ta2 = run_leg_a();
                    tb2 = run_leg_b();
                }
                samples_a.push_back(0.5 * (ta1 + ta2));
                samples_b.push_back(0.5 * (tb1 + tb2));
            }
            const size_t visited_slots = visited_b;
            const uint64_t cold_pool_bytes = uint64_t(a_bytes) * uint64_t(visited_slots);
            const bool cache_assisted = (cold_pool_bytes < kColdDramThresholdBytes);
            double med_a = median_vec(samples_a);
            double med_b = median_vec(samples_b);
            double speedup_pct = (med_a > 0.0 && med_b > 0.0) ? ((med_a - med_b) / med_b * 100.0) : 0.0;
            double gflops_a = (med_a > 0.0) ? (gflops_work / (med_a * 1e3)) : 0.0;
            double gflops_b = (med_b > 0.0) ? (gflops_work / (med_b * 1e3)) : 0.0;
            auto ci95 = bootstrap_ci95_speedup(samples_a, samples_b);
            double ci95_low_pct = ci95.first;
            double ci95_high_pct = ci95.second;
            double ci95_width_pct = ci95_high_pct - ci95_low_pct;
            double aa_noise_floor_pct = (mode == "aa")
                ? std::max({std::abs(speedup_pct), std::abs(ci95_low_pct), std::abs(ci95_high_pct)})
                : 0.0;

            std::cout << "{"
                      << "\"mode\":\"" << mode << "\""
                      << ",\"effective_iters\":" << effective_iters
                      << ",\"baab_alternation\":true"
                      << ",\"aa_noise_floor_pct\":" << aa_noise_floor_pct
                      << ",\"ci95_low_pct\":" << ci95_low_pct
                      << ",\"ci95_high_pct\":" << ci95_high_pct
                      << ",\"ci95_width_pct\":" << ci95_width_pct
                      << ",\"generated_at\":\"" << generated_at_utc() << "\""
                      << ",\"device_uuid\":\"" << device_uuid << "\""
                      << ",\"device_name\":\"" << json_escape(pd_props.deviceName) << "\""
                      << ",\"vendor_id\":" << pd_props.vendorID
                      << ",\"timing_source\":\"" << (use_gpu_ts ? "gpu_timestamp" : "host_wall_clock") << "\""
                      << ",\"vram_peak_mib\":" << (double(vt.peak_bytes) / 1048576.0)
                      << ",\"cold_pool_mib\":" << cold_pool_mib
                      << ",\"cold_pool_slots\":" << pool_slots
                      << ",\"cold_pool_visited_slots\":" << visited_slots
                      << ",\"cold_pool_allocated_bytes\":" << cold_pool_allocated_bytes
                      << ",\"cold_pool_bytes\":" << cold_pool_bytes
                      << ",\"candidate_cold_pool_bytes\":" << cold_pool_bytes
                      << ",\"cache_assisted\":" << (cache_assisted ? "true" : "false")
                      << ",\"ab_parity_ok\":" << (ab_parity_ok ? "true" : "false")
                      << ",\"max_ab_diff\":" << (std::isfinite(max_ab_diff) ? max_ab_diff : 1e30)
                      << ",\"speedup_pct\":" << speedup_pct
                      << ",\"a\":{\"parity_ok\":" << (par_a.ok ? "true" : "false") << ",\"nmse\":" << par_a.nmse
                      << ",\"reg_count\":" << opt_u32_json(pipe_a.has_reg_count, pipe_a.reg_count) << ",\"shmem_bytes\":" << opt_u32_json(pipe_a.has_shmem_bytes, pipe_a.shmem_bytes)
                      << ",\"stack_bytes\":" << opt_u32_json(pipe_a.has_stack_bytes, pipe_a.stack_bytes) << ",\"spill_count\":" << opt_u32_json(pipe_a.has_spill_count, pipe_a.spill_count)
                      << ",\"fill_count\":" << opt_u32_json(pipe_a.has_fill_count, pipe_a.fill_count)
                      << ",\"dispatch_width\":" << opt_u32_json(pipe_a.has_dispatch_width, pipe_a.dispatch_width)
                      << ",\"local_mem_bytes\":" << opt_u32_json(pipe_a.has_local_mem_bytes, pipe_a.local_mem_bytes)
                      << ",\"binary_size\":" << opt_u32_json(pipe_a.has_binary_size, pipe_a.binary_size)
                      << ",\"median_us\":" << med_a << ",\"gflops\":" << gflops_a << "}"
                      << ",\"b\":{\"parity_ok\":" << (par_b.ok ? "true" : "false") << ",\"nmse\":" << par_b.nmse
                      << ",\"reg_count\":" << opt_u32_json(pipe_b.has_reg_count, pipe_b.reg_count) << ",\"shmem_bytes\":" << opt_u32_json(pipe_b.has_shmem_bytes, pipe_b.shmem_bytes)
                      << ",\"stack_bytes\":" << opt_u32_json(pipe_b.has_stack_bytes, pipe_b.stack_bytes) << ",\"spill_count\":" << opt_u32_json(pipe_b.has_spill_count, pipe_b.spill_count)
                      << ",\"fill_count\":" << opt_u32_json(pipe_b.has_fill_count, pipe_b.fill_count)
                      << ",\"dispatch_width\":" << opt_u32_json(pipe_b.has_dispatch_width, pipe_b.dispatch_width)
                      << ",\"local_mem_bytes\":" << opt_u32_json(pipe_b.has_local_mem_bytes, pipe_b.local_mem_bytes)
                      << ",\"binary_size\":" << opt_u32_json(pipe_b.has_binary_size, pipe_b.binary_size)
                      << ",\"median_us\":" << med_b << ",\"gflops\":" << gflops_b << "}"
                      << ",\"samples_a_us\":[";
            for (size_t i = 0; i < samples_a.size(); ++i) std::cout << (i ? "," : "") << samples_a[i];
            std::cout << "],\"samples_b_us\":[";
            for (size_t i = 0; i < samples_b.size(); ++i) std::cout << (i ? "," : "") << samples_b[i];
            std::cout << "]}\n";
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "{\"error\":\"" << json_escape(e.what()) << "\"}\n";
        return 1;
    }
}
