/* Minimal hand-rolled Vulkan 1.0 declarations for the experimental backend.
 * Kept in-tree so the crate stays dependency-free and does not require
 * vulkan headers at build time. Only the compute/transfer subset is declared. */
#ifndef TINYASR_VK_MIN_H
#define TINYASR_VK_MIN_H

#include <stdint.h>
#include <stddef.h>

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;

#define VK_SUCCESS 0
#define VK_NOT_READY 1
#define VK_TIMEOUT 2

typedef struct VkInstance_T* VkInstance;
typedef struct VkPhysicalDevice_T* VkPhysicalDevice;
typedef struct VkDevice_T* VkDevice;
typedef struct VkQueue_T* VkQueue;
typedef struct VkCommandBuffer_T* VkCommandBuffer;
typedef void* VkAllocationCallbacks;
typedef uint64_t VkBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkShaderModule;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkQueryPool;

#define VK_MAX_MEMORY_TYPES 32
#define VK_MAX_MEMORY_HEAPS 16

typedef struct {
    uint32_t sType; const void* pNext;
    const char* pApplicationName; uint32_t applicationVersion;
    const char* pEngineName; uint32_t engineVersion; uint32_t apiVersion;
} VkApplicationInfo;
#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
} VkInstanceCreateInfo;
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueFamilyIndex; uint32_t queueCount; const float* pQueuePriorities;
} VkDeviceQueueCreateInfo;
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
} VkDeviceCreateInfo;
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 3

typedef struct {
    uint32_t sType; const void* pNext;
    uint32_t waitSemaphoreCount; const void* pWaitSemaphores; const void* pWaitDstStageMask;
    uint32_t commandBufferCount; const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount; const void* pSignalSemaphores;
} VkSubmitInfo;
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4

typedef struct {
    uint32_t sType; const void* pNext;
    VkDeviceSize allocationSize; uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO 5

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
} VkFenceCreateInfo;
#define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO 8
#define VK_FENCE_CREATE_SIGNALED_BIT 1

typedef struct {
    uint32_t sType; const void* pNext; VkDeviceMemory memory;
    VkDeviceSize offset; VkDeviceSize size;
} VkMappedMemoryRange;
#define VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE 6
#define VK_WHOLE_SIZE (~0ull)

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queryType; uint32_t queryCount; VkFlags pipelineStatistics;
} VkQueryPoolCreateInfo;
#define VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO 11
#define VK_QUERY_TYPE_TIMESTAMP 2u
#define VK_QUERY_RESULT_64_BIT 1u
#define VK_QUERY_RESULT_WAIT_BIT 2u

typedef struct {
    char extensionName[256];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct {
    uint32_t sType; void* pNext; VkFlags shaderIntegerDotProduct;
} VkPhysicalDeviceShaderIntegerDotProductFeatures;
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES 1000280000u

typedef struct {
    uint32_t sType; void* pNext; uint32_t features[55];
} VkPhysicalDeviceFeatures2;
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 1000059000u

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    VkDeviceSize size; VkFlags usage; uint32_t sharingMode;
    uint32_t queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices;
} VkBufferCreateInfo;
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    size_t codeSize; const uint32_t* pCode;
} VkShaderModuleCreateInfo;
#define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO 16

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t stage; VkShaderModule module; const char* pName; const void* pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;
#define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18

typedef struct {
    VkFlags stageFlags; uint32_t offset; uint32_t size;
} VkPushConstantRange;

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges;
} VkPipelineLayoutCreateInfo;
#define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO 30

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout; VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;
#define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO 29

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t bindingCount; const void* pBindings;
} VkDescriptorSetLayoutCreateInfo;
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32

typedef struct {
    uint32_t binding; uint32_t descriptorType; uint32_t descriptorCount;
    VkFlags stageFlags; const void* pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
    uint32_t type; uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t maxSets; uint32_t poolSizeCount; const VkDescriptorPoolSize* pPoolSizes;
} VkDescriptorPoolCreateInfo;
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO 33

typedef struct {
    uint32_t sType; const void* pNext;
    VkDescriptorPool descriptorPool; uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
} VkDescriptorSetAllocateInfo;
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO 34

typedef struct {
    uint64_t buffer; VkDeviceSize offset; VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
    uint32_t sType; const void* pNext;
    VkDescriptorSet dstSet; uint32_t dstBinding; uint32_t dstArrayElement;
    uint32_t descriptorCount; uint32_t descriptorType;
    const void* pImageInfo; const VkDescriptorBufferInfo* pBufferInfo; const void* pTexelBufferView;
} VkWriteDescriptorSet;
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET 35

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO 39
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 2

typedef struct {
    uint32_t sType; const void* pNext;
    VkCommandPool commandPool; uint32_t level; uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO 40
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags; const void* pInheritanceInfo;
} VkCommandBufferBeginInfo;
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO 42
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 1

typedef struct {
    uint32_t sType; const void* pNext;
    VkFlags srcAccessMask; VkFlags dstAccessMask;
} VkMemoryBarrier;
#define VK_STRUCTURE_TYPE_MEMORY_BARRIER 46

typedef struct {
    VkDeviceSize srcOffset; VkDeviceSize dstOffset; VkDeviceSize size;
} VkBufferCopy;

typedef struct {
    VkDeviceSize size; VkDeviceSize alignment; uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
    VkFlags propertyFlags; uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size; VkFlags flags;
} VkMemoryHeap;

typedef struct {
    uint32_t memoryTypeCount; VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
    VkFlags queueFlags; uint32_t queueCount;
    uint32_t timestampValidBits; uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

/* constants */
#define VK_QUEUE_GRAPHICS_BIT 1u
#define VK_QUEUE_COMPUTE_BIT 2u
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 1u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 2u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 4u
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT 8u
#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT 1u
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT 2u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 32u
#define VK_SHARING_MODE_EXCLUSIVE 0u
#define VK_SHADER_STAGE_COMPUTE_BIT 32u
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7u
#define VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT 1u
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 2048u
#define VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT 8192u
#define VK_PIPELINE_STAGE_TRANSFER_BIT 4096u
#define VK_PIPELINE_STAGE_HOST_BIT 16384u
#define VK_ACCESS_SHADER_READ_BIT 32u
#define VK_ACCESS_SHADER_WRITE_BIT 64u
#define VK_ACCESS_TRANSFER_READ_BIT 2048u
#define VK_ACCESS_TRANSFER_WRITE_BIT 4096u
#define VK_ACCESS_HOST_READ_BIT 8192u
#define VK_ACCESS_HOST_WRITE_BIT 16384u
#define VK_PIPELINE_BIND_POINT_COMPUTE 1u
#define VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT 1u
#define VK_API_VERSION_1_0 ((1u << 22) | (0u << 12) | 0u)

#endif
